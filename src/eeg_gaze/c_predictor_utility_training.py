"""Fresh predictor training for C, preserving each reused A/B reference protocol.

Importing this module never opens EEG, constructs a network, or starts a job.
Only an explicit ``run_job`` invocation trains. The caller supplies the frozen
training arm and REAL outer validation; test data has no place in this API.
An interrupted partial epoch is replayed from the last complete checkpoint.
Completed jobs retain selected weights and predictions, not optimizer states.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time
from datetime import datetime, timezone
from importlib.metadata import version

import numpy as np
import torch

from .regression_metrics import regression_metrics
from .training_state import atomic_torch_save, capture_rng, restore_rng


PREDICTORS = ("pyramidal_cnn", "sf_raw", "tcnet_no_tcn")
SF_MINIMUM_30_ARMS = (
    *(f"synthetic_g{i}" for i in range(1, 5)),
    *(f"real_plus_g{i}" for i in range(1, 5)),
    "synthetic_pool", "real_plus_pool", "real_plus_half_g3", "real_plus_half_g4",
)
SCHEMA_VERSION = 1
FLAGS = {"test_arrays_accessed": False, "test_evaluated": False,
         "calibration_performed": False, "previous_eeg_weights_loaded": False}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def settings_for(predictor, root):
    """Return the frozen seed-11 protocol, without data access or CUDA work.

    Pyramidal's *actual* 500/10 run is authoritative; the generic A script's
    default patience 20 does not describe that reused baseline.
    """
    _require(predictor in PREDICTORS, "Unknown C predictor")
    root = Path(root)
    settings = dict(
        predictor=predictor, seed=11, max_epochs=500, patience=10,
        min_delta=0.0, minimum_epochs=0, preprocessing="raw",
        effective_batch_size=64, micro_batch_size=64, validation_batch_size=64,
        cpu_threads=4, num_workers=0, learning_rate=1e-4,
        betas=[0.9, 0.999], scheduler=None, amp=False, amp_dtype="float16",
        amp_init_scale=128.0, pin_memory=False, shuffle_train=True,
        drop_last=False, pixels_per_mm=2.0, channels=128, time_samples=500,
        cudnn_deterministic=True, cudnn_benchmark=False, tf32=False,
    )
    if predictor == "pyramidal_cnn":
        source = root / (
            "artifacts/part_a_development/runs/pyramidal_cnn/seed_11/"
            "cnn_baseline_500_10_20261022T234702234155Z/run.json")
        record = _read_json(source)
        _require(record["max_epochs"] == 500 and record["early_stopping_patience"] == 10,
                 "Actual pyramidal baseline stopping policy changed")
        settings.update(optimizer="KerasAdam", epsilon=1e-7, weight_decay=0.0,
                        gradient_clip_norm=None, report_checkpoint="last",
                        initialization="fresh_random")
    elif predictor == "sf_raw":
        config = _read_json(root / "configs/part_b_protocol.json")
        _require(config["experiments"]["sf_raw"]["preprocessing"] == "raw",
                 "Spatial-filter baseline preprocessing changed")
        train, profile = config["training"], config["profiles"]["full"]
        settings.update(optimizer=train["optimizer"], learning_rate=train["learning_rate"],
                        weight_decay=train["weight_decay"], epsilon=1e-8,
                        gradient_clip_norm=train["gradient_clip_norm"],
                        effective_batch_size=train["batch_size"],
                        micro_batch_size=train["batch_size"],
                        validation_batch_size=train["batch_size"],
                        max_epochs=profile["max_epochs"], patience=profile["patience"],
                        report_checkpoint="best", initialization="fresh_random")
    else:
        config = _read_json(root / "configs/research_route1_direct_full_v2.json")
        _require(config["preprocessing"] == "raw", "TCNet reference preprocessing changed")
        settings.update(config["training"])
        settings.update(max_epochs=config["profiles"]["full"]["max_epochs"],
                        patience=config["profiles"]["full"]["patience"],
                        validation_batch_size=config["training"]["micro_batch_size"],
                        epsilon=1e-8, pin_memory=True, report_checkpoint="best",
                        initialization="fresh_common_image_pretrained_encoder",
                        model_spec=config["experiments"][predictor])
    _validate_settings(settings)
    return settings


def with_minimum_epochs(settings, minimum_epochs, *, arm):
    """Apply the authorized SF-only floor without changing legacy settings.

    Non-improvement is counted from epoch one. The stop gate first opens at
    epoch 30; it does not add a new ten-epoch wait after that boundary. Best
    checkpoint selection still considers every epoch, including epochs 1..29.
    The completed real-duplication control keeps its original zero-floor policy.
    """
    result = copy.deepcopy(settings)
    result["minimum_epochs"] = minimum_epochs
    _validate_settings(result)
    _validate_floor_arm(result, arm)
    return result


def _validate_floor_arm(settings, arm):
    if settings.get("minimum_epochs", 0):
        _require(settings.get("predictor") == "sf_raw" and arm in SF_MINIMUM_30_ARMS,
                 "Minimum 30 epochs is authorized only for SF synthetic arms, not real_duplicate")


def _stopping_reached(settings, epoch, stale):
    return (epoch >= settings["max_epochs"]
            or (epoch >= settings.get("minimum_epochs", 0)
                and stale >= settings["patience"]))


def _validate_settings(settings):
    _require(settings["predictor"] in PREDICTORS, "Unknown predictor protocol")
    _require(settings["seed"] == 11 and settings["max_epochs"] == 500
             and settings["patience"] == 10, "Only frozen seed11/500/10 is registered")
    _require(settings["preprocessing"] == "raw" and settings["scheduler"] is None
             and settings["min_delta"] == 0.0,
             "The legacy raw/strict-improvement policy must be preserved")
    floor = settings["minimum_epochs"]
    _require(type(floor) is int and (floor == 0 or (floor == 30 and settings["predictor"] == "sf_raw")),
             "Only SF may use the authorized minimum of 30 epochs; other predictors retain zero")
    _require(settings["effective_batch_size"] == 64 and settings["num_workers"] == 0
             and settings["channels"] == 128 and settings["time_samples"] == 500,
             "Invalid raw EEG batch/input protocol")
    is_tc = settings["predictor"] == "tcnet_no_tcn"
    _require(settings["micro_batch_size"] == (8 if is_tc else 64)
             and settings["validation_batch_size"] == (8 if is_tc else 64)
             and settings["amp"] is is_tc, "Precision/microbatch protocol changed")
    _require(settings["report_checkpoint"] == (
        "last" if settings["predictor"] == "pyramidal_cnn" else "best"),
        "Selected checkpoint must match the reused reference")
    _require(settings["learning_rate"] == 1e-4 and settings["betas"] == [0.9, 0.999],
             "Optimizer learning rate/betas differ from the reference")
    is_a = settings["predictor"] == "pyramidal_cnn"
    _require(settings["optimizer"] == ("KerasAdam" if is_a else "AdamW")
             and settings["epsilon"] == (1e-7 if is_a else 1e-8)
             and settings["weight_decay"] == (0.0 if is_a else 0.0005)
             and settings["gradient_clip_norm"] == (None if is_a else 5.0),
             "Optimizer/gradient protocol changed")
    _require(settings["amp_init_scale"] == 128.0 and settings["amp_dtype"] == "float16"
             and settings["pin_memory"] is is_tc and settings["cpu_threads"] == 4
             and settings["shuffle_train"] is True and settings["drop_last"] is False
             and settings["pixels_per_mm"] == 2.0, "Runtime/data protocol changed")
    _require(settings["cudnn_deterministic"] is True
             and settings["cudnn_benchmark"] is False and settings["tf32"] is False,
             "Deterministic runtime settings changed")
    if is_tc:
        _require(settings["model_spec"] == {
            "family": "eegvit_tcnet", "pretrained": True,
            "temporal_frontend": False, "token_layout": "compressed"},
            "TCNet architecture/image-initialization policy changed")


def runtime(settings):
    """Read the required CUDA runtime. No model construction or pilot occurs."""
    _validate_settings(settings)
    _require(torch.cuda.is_available(), "CUDA is required; CPU fallback is disabled")
    return dict(python=platform.python_version(), numpy=str(np.__version__),
                torch=str(torch.__version__), transformers=version("transformers"),
                safetensors=version("safetensors"), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
                vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                cpu_threads=settings["cpu_threads"], amp=settings["amp"],
                amp_dtype=settings["amp_dtype"], cudnn_deterministic=True,
                cudnn_benchmark=False, tf32=False,
                resume_claim="Epoch-boundary states restored; bitwise CUDA replay unverified")


def _seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def build_model(predictor, settings, asset_dir):
    """Fresh construction only: no existing EEG checkpoint is accepted here."""
    if predictor == "pyramidal_cnn":
        from .paper_cnns import build_cnn
        return build_cnn("pyramidal_cnn")
    if predictor == "sf_raw":
        from .part_b_models import build_model as build_sf
        return build_sf("spatial_filter_cnn", channels=128, time_samples=500)
    _require(predictor == "tcnet_no_tcn", "Unknown model")
    from .research_route1_models import build_route1_model
    return build_route1_model(settings["model_spec"], channels=128, samples=500,
                              asset_dir=Path(asset_dir))


def _optimizer(model, settings):
    if settings["optimizer"] == "KerasAdam":
        from .keras_adam import KerasAdam
        return KerasAdam(model.parameters(), lr=settings["learning_rate"],
                         betas=tuple(settings["betas"]), eps=settings["epsilon"])
    return torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                             betas=tuple(settings["betas"]), eps=settings["epsilon"],
                             weight_decay=settings["weight_decay"])


class _RawView(torch.utils.data.Dataset):
    def __init__(self, source):
        self.source = source
        self.subject_ids = tuple(source.subject_ids)
        _require(len(source) > 0 and len(self.subject_ids) == len(source)
                 and all(isinstance(s, str) and s for s in self.subject_ids),
                 "Dataset needs one subject ID per sample")

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        eeg, target = self.source[index]
        eeg, target = np.asarray(eeg), np.asarray(target)
        _require(eeg.shape == (128, 500) and target.shape == (2,), "Invalid raw XY sample shape")
        _require(eeg.dtype == np.float32 and target.dtype == np.float32,
                 "Datasets must supply original-unit float32 EEG and XY")
        _require(np.isfinite(eeg).all() and np.isfinite(target).all(), "Nonfinite dataset sample")
        # A copy prevents PyTorch from wrapping read-only mmap backing storage.
        return torch.from_numpy(eeg.copy()), torch.from_numpy(target.copy())


class _ActiveClock:
    """Exclude time inside the caller's persisted cooling checks from timings."""
    def __init__(self, cooling=None, device="cuda"):
        self.cooling = cooling
        self.device = device
        self.excluded_seconds = 0.0
        self.start = time.perf_counter()

    def check(self):
        if self.cooling is None:
            return
        if self.device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            self.cooling.check()
        finally:
            self.excluded_seconds += time.perf_counter() - started

    def seconds(self):
        return time.perf_counter() - self.start - self.excluded_seconds


def _predict(model, eeg, predictor):
    if predictor == "pyramidal_cnn":
        return model(eeg.unsqueeze(1))
    result = model(eeg)
    return result["xy"] if predictor == "sf_raw" else result


def _train_epoch(model, loader, optimizer, scaler, settings, clock, *, device="cuda"):
    model.train()
    total_squared, count, skipped, attempted = 0.0, 0, 0, 0
    for eeg, target in loader:
        clock.check()  # Never cool in the middle of an accumulated optimizer step.
        optimizer.zero_grad(set_to_none=True)
        effective_count = len(target)
        for offset in range(0, effective_count, settings["micro_batch_size"]):
            x = eeg[offset:offset + settings["micro_batch_size"]].to(device, non_blocking=True)
            y = target[offset:offset + settings["micro_batch_size"]].to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=settings["amp"]):
                predicted = _predict(model, x, settings["predictor"])
            _require(predicted.shape == y.shape, "Unexpected training output shape")
            if settings["predictor"] == "tcnet_no_tcn":
                summed = (predicted.float() - y.float()).square().sum()
                loss = summed / (effective_count * 2)
            elif settings["predictor"] == "pyramidal_cnn":
                loss = torch.nn.functional.mse_loss(predicted, y)
                summed = loss.detach() * (len(y) * 2)
            else:
                loss = (predicted - y).square().mean()
                summed = loss.detach() * (len(y) * 2)
            _require(bool(torch.isfinite(loss)), "Nonfinite training loss")
            scaler.scale(loss).backward()
            total_squared += float(summed.detach())
            count += len(y)
        scaler.unscale_(optimizer)
        clip = settings["gradient_clip_norm"]
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip,
                                           error_if_nonfinite=not settings["amp"])
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += int(scaler.get_scale() < old_scale)
        attempted += 1
        if settings["predictor"] == "pyramidal_cnn":
            model.apply_constraints()
    _require(count == len(loader.dataset) and attempted > 0, "An epoch lost/repeated training rows")
    _require(skipped < attempted, "All optimizer steps overflowed")
    return dict(train_mse_px2=total_squared / (count * 2), training_samples_seen=count,
                optimizer_steps_attempted=attempted, optimizer_steps_skipped_amp=skipped,
                optimizer_steps=attempted - skipped)


def _evaluate(model, loader, settings, clock, *, device="cuda"):
    model.eval()
    predicted, targets = [], []
    with torch.no_grad():
        for eeg, target in loader:
            clock.check()
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=settings["amp"]):
                result = _predict(model, eeg.to(device, non_blocking=True), settings["predictor"])
            _require(result.shape == target.shape and bool(torch.isfinite(result).all()),
                     "Invalid validation prediction")
            predicted.append(result.float().cpu().numpy())
            targets.append(target.numpy())
    prediction, target = np.concatenate(predicted), np.concatenate(targets)
    _require(len(prediction) == len(loader.dataset), "Validation omitted/repeated rows")
    metrics = regression_metrics(prediction, target, pixels_per_mm=settings["pixels_per_mm"],
                                 subject_ids=loader.dataset.subject_ids)
    return metrics, prediction, target


def _validate_history(checkpoint, binding):
    """Reject changed contracts, impossible stopping histories, or lost updates."""
    _require(checkpoint.get("schema_version") == SCHEMA_VERSION
             and checkpoint.get("binding") == binding, "Resume binding/schema changed")
    _require(all(checkpoint.get(k) is False for k in FLAGS), "Checkpoint violates C scope")
    settings = binding["settings"]
    _validate_floor_arm(settings, binding.get("caller", {}).get("arm"))
    epoch, history = checkpoint["epoch"], checkpoint["history"]
    _require(type(epoch) is int and 1 <= epoch <= settings["max_epochs"]
             and [row["epoch"] for row in history] == list(range(1, epoch + 1)),
             "Invalid complete-epoch history")
    best, best_epoch, stale, steps, skipped = math.inf, 0, 0, 0, 0
    expected_steps = math.ceil(binding["train_count"] / settings["effective_batch_size"])
    for row in history:
        value = row["validation_metrics"]["mse_px2"]
        _require(math.isfinite(value) and value >= 0, "Invalid validation metric")
        if value < best:
            best, best_epoch, stale = value, row["epoch"], 0
        else:
            stale += 1
        _require(not (_stopping_reached(settings, row["epoch"], stale) and row["epoch"] < epoch),
                 "History continues past early stopping")
        _require(row["training_samples_seen"] == binding["train_count"]
                 and row["validation_samples_seen"] == binding["validation_count"],
                 "History sample counts changed")
        skip = row["optimizer_steps_skipped_amp"]
        _require(type(skip) is int and 0 <= skip < expected_steps
                 and row["optimizer_steps_attempted"] == expected_steps
                 and row["optimizer_steps"] == expected_steps - skip,
                 "Optimizer update counters disagree")
        _require(settings["amp"] or skip == 0, "FP32 run reports AMP skips")
        for key in ("train_mse_px2", "train_seconds", "validation_seconds", "epoch_seconds"):
            _require(math.isfinite(row[key]) and row[key] >= 0, "Invalid epoch statistic")
        steps += expected_steps - skip
        skipped += skip
    _require(checkpoint["best_validation_mse"] == best and checkpoint["best_epoch"] == best_epoch
             and checkpoint["stale_epochs"] == stale
             and checkpoint["best_validation_metrics"] == history[best_epoch - 1]["validation_metrics"],
             "Best-checkpoint statistics disagree with history")
    finished = _stopping_reached(settings, epoch, stale)
    _require(checkpoint["training_finished"] is finished
             and checkpoint["optimizer_steps"] == steps
             and checkpoint["optimizer_steps_skipped_amp"] == skipped,
             "Stopping/update totals disagree")
    _require(checkpoint["transform"] == {"mode": "raw", "fitted": False},
             "Legacy raw preprocessing changed")


def _cpu_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def _write_predictions(path, predicted, targets, subjects, source_indices=None):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("wb") as stream:
            arrays = dict(predicted_xy=np.asarray(predicted, dtype=np.float32),
                          targets_xy=np.asarray(targets, dtype=np.float32),
                          subject_ids=np.asarray(subjects, dtype=str))
            if source_indices is not None:
                indices = np.asarray(source_indices)
                _require(indices.shape == (len(targets),) and indices.dtype.kind in "iu",
                         "Validation source indices must be one integer per row")
                arrays["source_indices"] = indices.astype(np.int64)
            np.savez(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def verify_completed(destination, expected_binding):
    """Verify a completed result without constructing a predictor or reading EEG."""
    destination = Path(destination)
    report = _read_json(destination / "report.json")
    _require(report.get("status") == "completed" and report["binding"] == expected_binding,
             "Completed job binding changed")
    _validate_history(report, expected_binding)
    expected_artifacts = {"selected.pt", "validation_predictions.npz"}
    _require(set(report["artifact_sha256"]) == expected_artifacts,
             "Completed artifact registry changed")
    for name, digest in report["artifact_sha256"].items():
        _require(_sha256(destination / name) == digest, f"Completed artifact changed: {name}")
    with np.load(destination / "validation_predictions.npz", allow_pickle=False) as arrays:
        required = {"predicted_xy", "targets_xy", "subject_ids"}
        _require(required <= set(arrays.files) <= required | {"source_indices"},
                 "Unexpected prediction archive")
        _require(arrays["predicted_xy"].shape == (expected_binding["validation_count"], 2)
                 and arrays["targets_xy"].shape == arrays["predicted_xy"].shape,
                 "Completed prediction dimensions disagree")
        _require(arrays["subject_ids"].tolist() == expected_binding["validation_subject_ids"],
                 "Completed prediction subject order changed")
        if "validation_source_indices" in expected_binding:
            _require("source_indices" in arrays.files
                     and arrays["source_indices"].tolist() == expected_binding["validation_source_indices"],
                     "Completed validation source indices changed")
        metrics = regression_metrics(arrays["predicted_xy"], arrays["targets_xy"],
                                     pixels_per_mm=2.0, subject_ids=arrays["subject_ids"].tolist())
    selected_epoch = (report["epoch"] if expected_binding["settings"]["report_checkpoint"] == "last"
                      else report["best_epoch"])
    _require(report["selected_epoch"] == selected_epoch
             and report["metrics"] == metrics
             and metrics == report["history"][selected_epoch - 1]["validation_metrics"],
             "Completed predictions do not match selected epoch/metrics")
    return report


def _prune_completed_resume(destination, report):
    """Remove only this verified job's newly produced ephemeral optimizer state."""
    destination = Path(destination).resolve()
    _require(report["ephemeral_artifacts"] == ["last.pt"], "Unexpected cleanup registry")
    target = destination / "last.pt"
    _require(target.resolve().parent == destination and target.name == "last.pt",
             "Resume cleanup escaped the job directory")
    if target.exists():
        target.unlink()


def run_job(*, predictor, train_data, validation_data, destination, settings,
            binding, asset_dir, cooling=None):
    """Train one fresh seed-11 arm, or resume/verify that exact frozen job.

    ``binding`` is the caller's complete immutable data/code/asset contract.
    Datasets return (float32[128,500], float32[2]) and expose subject_ids.
    ``cooling.check()`` belongs to the shared queue and may perform its rest.
    """
    _validate_settings(settings)
    _require(predictor == settings["predictor"], "Predictor/settings mismatch")
    _validate_floor_arm(settings, binding.get("arm"))
    _require(getattr(train_data, "split", None) == "train"
             and getattr(validation_data, "split", None) == "validation",
             "Only outer TRAIN and real VALIDATION datasets are accepted; never TEST")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    train_view, validation_view = _RawView(train_data), _RawView(validation_data)
    _require(not set(train_view.subject_ids) & set(validation_view.subject_ids),
             "Outer validation subjects overlap training subjects")
    env = runtime(settings)
    complete_binding = dict(caller=copy.deepcopy(binding), settings=copy.deepcopy(settings),
                            environment=env, train_count=len(train_view),
                            validation_count=len(validation_view),
                            train_subject_ids=sorted(set(train_view.subject_ids)),
                            validation_subject_ids=list(validation_view.subject_ids))
    source_indices = getattr(validation_data, "source_indices", None)
    if source_indices is None:
        source_indices = getattr(validation_data, "indices", None)
    if source_indices is not None:
        indices = np.asarray(source_indices)
        _require(indices.shape == (len(validation_view),) and indices.dtype.kind in "iu",
                 "Validation source indices shape/type changed")
        complete_binding["validation_source_indices"] = indices.astype(np.int64).tolist()
    report_path = destination / "report.json"
    if report_path.exists():
        report = verify_completed(destination, complete_binding)
        _prune_completed_resume(destination, report)
        print(f"SKIP verified completed: {predictor} / {destination.name}", flush=True)
        return report
    job_path = destination / "job.json"
    if job_path.exists():
        _require(_read_json(job_path)["binding"] == complete_binding,
                 "Existing job binding changed before a complete epoch")
    else:
        _require(not (destination / "last.pt").exists(), "Unbound checkpoint already exists")
        _write_json(job_path, dict(schema_version=SCHEMA_VERSION, binding=complete_binding,
                                   status="registered", **FLAGS))
    _seed_all(settings["seed"], settings["cpu_threads"])
    clock = _ActiveClock(cooling)
    model = optimizer = scaler = checkpoint = None
    try:
        model = build_model(predictor, settings, asset_dir).to("cuda")
        optimizer = _optimizer(model, settings)
        scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"],
                                      init_scale=settings["amp_init_scale"])
        generators = {"train": torch.Generator().manual_seed(settings["seed"]),
                      "validation": torch.Generator().manual_seed(settings["seed"] + 1)}
        train_loader = torch.utils.data.DataLoader(
            train_view, batch_size=settings["effective_batch_size"], shuffle=True,
            num_workers=0, generator=generators["train"],
            pin_memory=settings["pin_memory"], drop_last=False)
        validation_loader = torch.utils.data.DataLoader(
            validation_view, batch_size=settings["validation_batch_size"], shuffle=False,
            num_workers=0, generator=generators["validation"],
            pin_memory=settings["pin_memory"], drop_last=False)
        last_path = destination / "last.pt"
        history, best, best_epoch, stale = [], math.inf, 0, 0
        best_weights = best_metrics = best_predictions = None
        start_epoch, updates, skipped_total = 0, 0, 0
        if last_path.exists():
            checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
            _validate_history(checkpoint, complete_binding)
            _require(checkpoint["scheduler"] is None, "Unexpected scheduler state")
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            restore_rng(checkpoint["rng"], generators)
            history, best = checkpoint["history"], checkpoint["best_validation_mse"]
            best_epoch, stale = checkpoint["best_epoch"], checkpoint["stale_epochs"]
            best_weights, best_metrics = checkpoint["best_model"], checkpoint["best_validation_metrics"]
            best_predictions = checkpoint["best_predictions"]
            start_epoch = checkpoint["epoch"]
            updates, skipped_total = checkpoint["optimizer_steps"], checkpoint["optimizer_steps_skipped_amp"]
        finished = bool(checkpoint and checkpoint["training_finished"])
        for epoch in (() if finished else range(start_epoch + 1, settings["max_epochs"] + 1)):
            began = clock.seconds()
            training = _train_epoch(model, train_loader, optimizer, scaler, settings, clock)
            trained = clock.seconds()
            metrics, predictions, targets = _evaluate(model, validation_loader, settings, clock)
            evaluated = clock.seconds()
            value = metrics["mse_px2"]
            if value < best:
                best, best_epoch, stale, best_metrics = value, epoch, 0, metrics
                if settings["report_checkpoint"] == "best":
                    best_weights = _cpu_state(model)
                    best_predictions = torch.from_numpy(predictions.copy())
            else:
                stale += 1
            updates += training["optimizer_steps"]
            skipped_total += training["optimizer_steps_skipped_amp"]
            row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"], **training,
                       validation_metrics=metrics, validation_samples_seen=len(validation_view),
                       train_seconds=trained - began, validation_seconds=evaluated - trained,
                       epoch_seconds=evaluated - began)
            next_history = [*history, row]
            finished = _stopping_reached(settings, epoch, stale)
            # The previous checkpoint remains authoritative until this atomic save.
            checkpoint = dict(
                schema_version=SCHEMA_VERSION, binding=complete_binding, epoch=epoch,
                model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=None,
                scaler=scaler.state_dict(), rng=capture_rng(generators),
                transform={"mode": "raw", "fitted": False},
                best_model=best_weights, best_predictions=best_predictions,
                last_predictions=torch.from_numpy(predictions.copy()),
                validation_targets=torch.from_numpy(targets.copy()),
                best_epoch=best_epoch, best_validation_metrics=best_metrics,
                best_validation_mse=best, stale_epochs=stale, history=next_history,
                optimizer_steps=updates, optimizer_steps_skipped_amp=skipped_total,
                training_finished=finished, **FLAGS)
            atomic_torch_save(checkpoint, last_path)
            history = next_history
            _write_json(destination / "progress.json", dict(
                status="trained" if finished else "running", predictor=predictor,
                epoch=epoch, best_epoch=best_epoch, stale_epochs=stale,
                validation_mse_px2=value, optimizer_steps=updates, **FLAGS))
            print(f"{predictor} | {destination.name} | epoch {epoch}/500 | "
                  f"val RMSE {metrics['coordinate_rmse_mm']:.3f} mm | "
                  f"stale {stale}/10 | minimum {settings['minimum_epochs']} | "
                  f"active {row['epoch_seconds']:.1f}s", flush=True)
            if finished:
                break
        _require(checkpoint is not None and checkpoint["training_finished"], "Training did not finish")
        _validate_history(checkpoint, complete_binding)
        last = settings["report_checkpoint"] == "last"
        selected_epoch = checkpoint["epoch"] if last else checkpoint["best_epoch"]
        selected_weights = checkpoint["model"] if last else checkpoint["best_model"]
        predicted = checkpoint["last_predictions"] if last else checkpoint["best_predictions"]
        metrics = checkpoint["history"][selected_epoch - 1]["validation_metrics"]
        atomic_torch_save(dict(schema_version=SCHEMA_VERSION, binding=complete_binding,
                              model=selected_weights, epoch=selected_epoch,
                              validation_metrics=metrics, **FLAGS), destination / "selected.pt")
        _write_predictions(destination / "validation_predictions.npz", predicted.cpu().numpy(),
                           checkpoint["validation_targets"].cpu().numpy(), validation_view.subject_ids,
                           source_indices=source_indices)
        # Keep metadata/history for validation; do not serialize optimizer/tensor state to JSON.
        report = {key: checkpoint[key] for key in (
            "schema_version", "binding", "epoch", "transform", "best_epoch",
            "best_validation_metrics", "best_validation_mse", "stale_epochs", "history",
            "optimizer_steps", "optimizer_steps_skipped_amp", "training_finished", *FLAGS)}
        report.update(status="completed", predictor=predictor, selected_epoch=selected_epoch,
                      selected_checkpoint_policy=settings["report_checkpoint"], metrics=metrics,
                      training_steps=updates, seed=settings["seed"],
                      training_seconds=sum(row["train_seconds"] for row in history),
                      validation_seconds=sum(row["validation_seconds"] for row in history),
                      epoch_active_seconds=sum(row["epoch_seconds"] for row in history),
                      current_invocation_active_seconds=clock.seconds(),
                      current_invocation_cooling_check_seconds=clock.excluded_seconds,
                      parameter_count=sum(p.numel() for p in model.parameters()),
                      timing_policy="Epoch times exclude cooling; include loading and validation. "
                                    "Checkpoint writes/setup/replayed partial epochs are not in epoch sums.",
                      completed_at_utc=datetime.now(timezone.utc).isoformat(),
                      ephemeral_artifacts=["last.pt"],
                      artifact_sha256={name: _sha256(destination / name) for name in (
                          "selected.pt", "validation_predictions.npz")})
        _write_json(report_path, report)
        verified = verify_completed(destination, complete_binding)
        _prune_completed_resume(destination, verified)
        return verified
    finally:
        model = optimizer = scaler = checkpoint = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
