"""C70: exactly five Zuna head-only epochs, then full real-only fine-tuning.

Isolated from all historical code/checkpoints. Numerical loops are reused;
phase-specific trainability, module modes, optimizer state and resume are explicit.
"""
from __future__ import annotations

import copy
import hashlib
import gc
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import c_predictor_utility_training as raw
from . import c_population_training as population
from .c_predictor_utility_training import (
    SCHEMA_VERSION, _require, _read_json, _sha256, _write_json,
    _RawView, _ActiveClock, _seed_all, _optimizer, _train_epoch, _evaluate,
    _cpu_state, _write_predictions, _prune_completed_resume,
    build_model,
)
from .regression_metrics import regression_metrics
from .training_state import atomic_torch_save, capture_rng, restore_rng

PREDICTORS = (*raw.PREDICTORS, population.PREDICTOR)
FLAGS = {**raw.FLAGS, "previous_eeg_weights_loaded": True}
ARMS = ("zuna_targeted_additional_epoch002_head5_to_real",)
HEADS = {"pyramidal_cnn": "output", "sf_raw": "readout",
         "tcnet_no_tcn": "head", "population_readout": "head"}


def phase_for(epoch, settings):
    return "head_only" if epoch <= settings["head_epochs"] else "full_finetune"


def phase_epoch(epoch, settings):
    return epoch if phase_for(epoch, settings) == "head_only" else epoch-settings["head_epochs"]


def _stopping_reached(settings, epoch, stale):
    if epoch <= settings["head_epochs"]:
        return False
    full_epoch = epoch-settings["head_epochs"]
    return (full_epoch >= settings["full_max_epochs"] or
            (full_epoch >= settings["full_minimum_epochs"] and stale >= settings["patience"]))


def configure_phase(model, settings, phase):
    _require(phase in ("head_only", "full_finetune"), "Unknown phase")
    prefix = HEADS[settings["predictor"]] + "."
    head = getattr(model, HEADS[settings["predictor"]])
    names = [n for n, _ in model.named_parameters() if n.startswith(prefix)]
    _require(names and len(names) < len(list(model.named_parameters())), "Head/backbone partition invalid")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(phase == "full_finetune" or name.startswith(prefix))
        parameter.grad = None
    return head


def phase_optimizer(model, settings, phase):
    head = configure_phase(model, settings, phase)
    lr = settings["head_learning_rate"] if phase == "head_only" else settings["learning_rate"]
    return _optimizer(head if phase == "head_only" else model, {**settings, "learning_rate": lr})


class PhaseView(torch.nn.Module):
    """Only used by the existing numerical loop; saved keys remain those of model.

    model.train() inside that loop must NOT reactivate backbone BN or dropout.
    """
    def __init__(self, model, predictor, phase):
        super().__init__()
        self.model, self.predictor, self.phase = model, predictor, phase

    def train(self, mode=True):
        self.training = mode
        if mode and self.phase == "head_only":
            self.model.eval()
            getattr(self.model, HEADS[self.predictor]).train(True)
        else:
            self.model.train(mode)
        return self

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    def apply_constraints(self):
        # Pyramidal CNN's historical method is a no-op; retain loop semantics.
        return self.model.apply_constraints()


def backbone_digest(model, predictor):
    """Check frozen parameters AND buffers without keeping a second whole model."""
    prefix = HEADS[predictor] + "."
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not name.startswith(prefix):
            value = tensor.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(str((value.shape, value.dtype)).encode())
            digest.update(value.tobytes())
    return digest.hexdigest()



def original_settings(settings):
    original = copy.deepcopy(settings)
    fixed = dict(head_epochs=5, head_learning_rate=1e-4, full_max_epochs=500,
                 phase_transition="fresh_optimizer_and_scaler_keep_epoch5_weights",
                 head_module=HEADS[settings["predictor"]], frozen_backbone_mode="eval",
                 selection_scope="full_finetune_only")
    for key, expected in fixed.items():
        _require(original.pop(key) == expected, "Changed head-warmup setting: " + key)
    _require(original.pop("full_minimum_epochs") == (30 if settings["predictor"] == "sf_raw" else 0),
             "Full-stage minimum differs")
    _require(original["max_epochs"] == 505, "Five head epochs plus at most 500 full epochs")
    original["max_epochs"] = 500
    _require(original.pop("finetune_stage") == "zuna_head5_to_real", "Wrong fine-tuning stage")
    _require(original.pop("optimizer_start") == "fresh", "Source optimizer must not be resumed")
    _require(original["learning_rate"] == 1e-5, "Fine-tuning requires lr=1e-5")
    _require(original["initialization"] == "selected_synthetic_eeg_checkpoint", "EEG warm start required")
    original["learning_rate"] = 1e-4
    original["initialization"] = ("fresh_common_image_pretrained_encoder"
        if original["predictor"] == "tcnet_no_tcn" else "fresh_random")
    if original["predictor"] == population.PREDICTOR:
        _require(original["preprocessing_fit"] == "preserve_source_synthetic_transform",
                 "Population scale and anchor coordinates must be preserved")
        original["preprocessing_fit"] = "current_arm_training_only"
    return original


def settings_for(predictor, root):
    from .c_full_augmentation_training import settings_for as prior_settings
    settings = prior_settings(predictor, root)
    settings.update(learning_rate=1e-5, initialization="selected_synthetic_eeg_checkpoint",
                    finetune_stage="zuna_head5_to_real", optimizer_start="fresh",
                    head_epochs=5, head_learning_rate=1e-4, max_epochs=505, full_max_epochs=500,
                    full_minimum_epochs=30 if predictor == "sf_raw" else 0,
                    phase_transition="fresh_optimizer_and_scaler_keep_epoch5_weights",
                    head_module=HEADS[predictor], frozen_backbone_mode="eval",
                    selection_scope="full_finetune_only")
    if predictor == population.PREDICTOR:
        settings["preprocessing_fit"] = "preserve_source_synthetic_transform"
    _validate_settings(settings)
    return settings


def _validate_settings(settings):
    original = original_settings(settings)
    engine = population if settings["predictor"] == population.PREDICTOR else raw
    engine._validate_settings(original)
    _require(settings["minimum_epochs"] == (30 if settings["predictor"] == "sf_raw" else 0),
             "Preserve SF minimum 30 and other predictors' original stopping rules")


def _validate_arm(settings, caller, train_count=None):
    _validate_settings(settings)
    _require(caller.get("arm") in ARMS, "Only four Zuna head-warmup jobs are registered")
    _require(caller.get("source", {}).get("predictor") == settings["predictor"],
             "Warm-start source predictor differs")
    _require(caller.get("source", {}).get("generator") == "zuna_targeted_additional_epoch002"
             and caller["source"]["source_arm"] == "synthetic_zuna_targeted_additional_epoch002",
             "Head-warmup accepts Zuna S100 only")
    if train_count is not None:
        _require(train_count == 13793, "Second stage must use all real TRAIN rows only")


def runtime(settings):
    _validate_settings(settings)
    engine = population if settings["predictor"] == population.PREDICTOR else raw
    return engine.runtime(original_settings(settings))


def validate_source(report, source, settings):
    _require(report.get("status") == "completed" and report.get("training_finished") is True,
             "Source synthetic training is incomplete")
    _require(report["predictor"] == source["predictor"] == settings["predictor"],
             "Source predictor mismatch")
    _require(report["binding"]["settings"] == original_settings(settings),
             "Source architecture/training settings differ")
    _require(report["binding"]["caller"]["arm"] == source["source_arm"]
             and report["binding"]["caller"]["signature"] == source["source_signature"]
             and source["source_arm"] == "synthetic_" + source["generator"],
             "Only the registered synthetic-only checkpoint is allowed")
    _require(report["binding"]["train_count"] == 13793 and report["seed"] == 11
             and report["selected_epoch"] == source["selected_epoch"]
             and report["artifact_sha256"]["selected.pt"] == source["checkpoint_sha256"],
             "Source checkpoint epoch/digest differs")
    _require(all(report.get(k) is v for k, v in raw.FLAGS.items()),
             "Source violates original synthetic-only experiment scope")


def source_transform(report, predictor):
    if predictor != population.PREDICTOR:
        value = {"mode": "raw", "fitted": False}
        _require(report["transform"] == value, "Source raw transform changed")
        return value
    value = copy.deepcopy(report["transform"])
    _require(value == report["binding"]["transform"], "Source transform bindings differ")
    scale, anchors = np.asarray(value["rms_scale"]), np.asarray(value["anchors"])
    _require(scale.shape == (128,) and np.isfinite(scale).all() and (scale > 0).all()
             and anchors.shape == (25, 2) and np.isfinite(anchors).all(),
             "Invalid source population scale/anchors")
    _require(value["fit_count"] == value["anchor_fit_count"] == 13793
             and all(x["kind"] == "synthetic" for x in value["fit_scale_sources"])
             and value["test_arrays_accessed"] is value["test_evaluated"] is False,
             "Population transform must come from source synthetic TRAIN")
    return value


def initialize_from_source(model, path, source, report):
    _require(_sha256(path) == source["checkpoint_sha256"], "Source weights changed before load")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _require(payload["schema_version"] == SCHEMA_VERSION
             and payload["binding"] == report["binding"]
             and payload["epoch"] == report["selected_epoch"]
             and payload["validation_metrics"] == report["metrics"]
             and all(payload.get(k) is v for k, v in raw.FLAGS.items()),
             "Selected weight payload does not match its verified report")
    model.load_state_dict(payload["model"], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    # No source optimizer, RNG, stale counter or epoch is restored here.
    del payload


def _validate_history(checkpoint, binding):
    """Reject changed contracts, impossible stopping histories, or lost updates."""
    _require(checkpoint.get("schema_version") == SCHEMA_VERSION
             and checkpoint.get("binding") == binding, "Resume binding/schema changed")
    _require(all(checkpoint.get(k) is v for k, v in FLAGS.items()), "Checkpoint violates C scope")
    settings = binding["settings"]
    _validate_arm(settings, binding.get("caller", {}), binding["train_count"])
    epoch, history = checkpoint["epoch"], checkpoint["history"]
    _require(type(epoch) is int and 1 <= epoch <= settings["max_epochs"]
             and [row["epoch"] for row in history] == list(range(1, epoch + 1)),
             "Invalid complete-epoch history")
    best, best_epoch, stale, steps, skipped = math.inf, 0, 0, 0, 0
    expected_steps = math.ceil(binding["train_count"] / settings["effective_batch_size"])
    for row in history:
        phase = phase_for(row["epoch"], settings)
        _require(row["phase"] == phase and row["phase_epoch"] == phase_epoch(row["epoch"], settings),
                 "Resume phase/history mismatch")
        _require(row["lr"] == (settings["head_learning_rate"] if phase == "head_only" else settings["learning_rate"]),
                 "History learning rate mismatch")
        _require(row["backbone_unchanged"] is (True if phase == "head_only" else None),
                 "Frozen-backbone verification missing")
        if row["epoch"] == settings["head_epochs"] + 1:
            best, best_epoch, stale = math.inf, 0, 0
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
    _require(checkpoint["phase"] == phase_for(epoch, settings)
             and isinstance(checkpoint["frozen_backbone_sha256"], str)
             and len(checkpoint["frozen_backbone_sha256"]) == 64, "Checkpoint phase/frozen digest invalid")
    finished = _stopping_reached(settings, epoch, stale)
    _require(checkpoint["training_finished"] is finished
             and checkpoint["optimizer_steps"] == steps
             and checkpoint["optimizer_steps_skipped_amp"] == skipped,
             "Stopping/update totals disagree")
    _require(checkpoint["transform"] == binding["transform"],
             "Legacy raw preprocessing changed")


def _verify_raw_completed(destination, expected_binding):
    """Verify a completed result without constructing a predictor or reading EEG."""
    destination = Path(destination)
    report = _read_json(destination / "report.json")
    _require(report.get("status") == "completed" and report["binding"] == expected_binding,
             "Completed job binding changed")
    _require(report.get("training_finished") is True, "Completed run is not finished")
    _validate_history(report, expected_binding)
    expected_artifacts = {"selected.pt", "validation_predictions.npz"}
    if expected_binding["settings"]["predictor"] == population.PREDICTOR:
        expected_artifacts.add("transform.json")
        _require(_read_json(destination / "transform.json") == expected_binding["transform"],
                 "Preserved population transform changed")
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


def verify_completed(destination, expected_binding):
    _validate_arm(expected_binding["settings"], expected_binding["caller"],
                  expected_binding["train_count"])
    return _verify_raw_completed(destination, expected_binding)


def run_job(*, predictor, train_data, validation_data, destination, settings,
            binding, source_checkpoint, source_report, asset_dir=None, cooling=None):
    _validate_arm(settings, binding, len(train_data))
    validate_source(source_report, binding["source"], settings)
    return _run_raw_job(predictor=predictor, train_data=train_data,
        validation_data=validation_data, destination=destination, settings=settings,
        binding=binding, source_checkpoint=source_checkpoint, source_report=source_report,
        asset_dir=asset_dir, cooling=cooling)


def _run_raw_job(*, predictor, train_data, validation_data, destination, settings,
            binding, source_checkpoint, source_report, asset_dir, cooling=None):
    """Fine-tune one synthetic predictor on real TRAIN, with isolated resume.

    ``binding`` is the caller's complete immutable data/code/asset contract.
    Datasets return (float32[128,500], float32[2]) and expose subject_ids.
    ``cooling.check()`` belongs to the shared queue and may perform its rest.
    """
    _validate_settings(settings)
    _require(predictor == settings["predictor"], "Predictor/settings mismatch")
    _validate_arm(settings, binding, len(train_data))
    _require(getattr(train_data, "split", None) == "train"
             and getattr(validation_data, "split", None) == "validation",
             "Only outer TRAIN and real VALIDATION datasets are accepted; never TEST")
    destination = Path(destination)
    _require(destination.resolve() != Path(source_checkpoint).resolve().parent,
             "Destination must never overwrite the source weights")
    destination.mkdir(parents=True, exist_ok=True)
    transform = source_transform(source_report, predictor)
    if predictor == population.PREDICTOR:
        train_view = population._ScaledView(train_data, transform)
        validation_view = population._ScaledView(validation_data, transform)
        transform_path = destination / "transform.json"
        if transform_path.exists():
            _require(_read_json(transform_path) == transform, "Warm-start transform changed")
        else:
            _write_json(transform_path, transform)
    else:
        train_view, validation_view = _RawView(train_data), _RawView(validation_data)
    _require(not set(train_view.subject_ids) & set(validation_view.subject_ids),
             "Outer validation subjects overlap training subjects")
    env = runtime(settings)
    complete_binding = dict(caller=copy.deepcopy(binding), settings=copy.deepcopy(settings),
                            environment=env, transform=copy.deepcopy(transform), train_count=len(train_view),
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
        model = (population.build_model(predictor, settings, transform)
                 if predictor == population.PREDICTOR else build_model(predictor, settings, asset_dir))
        if not (destination / "last.pt").exists():
            initialize_from_source(model, source_checkpoint, binding["source"], source_report)
        model = model.to("cuda")
        current_phase = "head_only"
        frozen_digest = None
        optimizer = None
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
            current_phase = checkpoint["phase"]
            frozen_digest = checkpoint["frozen_backbone_sha256"]
            optimizer = phase_optimizer(model, settings, current_phase)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scaler.load_state_dict(checkpoint["scaler"])
            restore_rng(checkpoint["rng"], generators)
            history, best = checkpoint["history"], checkpoint["best_validation_mse"]
            best_epoch, stale = checkpoint["best_epoch"], checkpoint["stale_epochs"]
            best_weights, best_metrics = checkpoint["best_model"], checkpoint["best_validation_metrics"]
            best_predictions = checkpoint["best_predictions"]
            start_epoch = checkpoint["epoch"]
            updates, skipped_total = checkpoint["optimizer_steps"], checkpoint["optimizer_steps_skipped_amp"]
        if checkpoint is None:
            optimizer = phase_optimizer(model, settings, current_phase)
            frozen_digest = backbone_digest(model, predictor)
        elif current_phase == "head_only":
            _require(backbone_digest(model, predictor) == frozen_digest, "Resumed frozen backbone changed")
        finished = bool(checkpoint and checkpoint["training_finished"])
        for epoch in (() if finished else range(start_epoch + 1, settings["max_epochs"] + 1)):
            wanted_phase = phase_for(epoch, settings)
            if wanted_phase != current_phase:
                _require(epoch == settings["head_epochs"] + 1, "Unexpected stage transition")
                optimizer = phase_optimizer(model, settings, wanted_phase)
                scaler = torch.amp.GradScaler("cuda", enabled=settings["amp"], init_scale=settings["amp_init_scale"])
                best, best_epoch, stale = math.inf, 0, 0
                best_weights = best_metrics = best_predictions = None
                current_phase = wanted_phase
            began = clock.seconds()
            train_epoch = population._train_epoch if predictor == population.PREDICTOR else _train_epoch
            phase_model = PhaseView(model, predictor, current_phase)
            training = train_epoch(phase_model, train_loader, optimizer, scaler, settings, clock)
            del phase_model
            if current_phase == "head_only":
                _require(backbone_digest(model, predictor) == frozen_digest,
                         "Head-only training changed backbone weights or buffers")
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
            row = dict(epoch=epoch, phase=current_phase, phase_epoch=phase_epoch(epoch, settings),
                       backbone_unchanged=True if current_phase == "head_only" else None,
                       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       lr=optimizer.param_groups[0]["lr"], **training,
                       validation_metrics=metrics, validation_samples_seen=len(validation_view),
                       train_seconds=trained - began, validation_seconds=evaluated - trained,
                       epoch_seconds=evaluated - began)
            next_history = [*history, row]
            finished = _stopping_reached(settings, epoch, stale)
            # The previous checkpoint remains authoritative until this atomic save.
            checkpoint = dict(
                schema_version=SCHEMA_VERSION, binding=complete_binding, epoch=epoch,
                phase=current_phase, frozen_backbone_sha256=frozen_digest,
                model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=None,
                scaler=scaler.state_dict(), rng=capture_rng(generators),
                transform=copy.deepcopy(transform),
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
                epoch=epoch, phase=current_phase, phase_epoch=phase_epoch(epoch, settings),
                best_epoch=best_epoch, stale_epochs=stale,
                validation_mse_px2=value, optimizer_steps=updates, **FLAGS))
            phase_limit = settings["head_epochs"] if current_phase == "head_only" else settings["full_max_epochs"]
            print(f"{predictor} | {destination.name} | {current_phase} {phase_epoch(epoch, settings)}/{phase_limit} | total epoch {epoch}/505 | "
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
            "schema_version", "binding", "epoch", "phase", "frozen_backbone_sha256", "transform", "best_epoch",
            "best_validation_metrics", "best_validation_mse", "stale_epochs", "history",
            "optimizer_steps", "optimizer_steps_skipped_amp", "training_finished", *FLAGS)}
        report.update(status="completed", predictor=predictor, selected_epoch=selected_epoch,
                      selected_checkpoint_policy=settings["report_checkpoint"], metrics=metrics,
                      training_steps=updates, seed=settings["seed"],
                      source_selected_epoch=source_report["selected_epoch"],
                      source_validation_metrics=source_report["metrics"],
                      source_optimizer_restored=False, all_parameters_trainable=True,
                      head_only_epochs=5, full_finetune_epochs=checkpoint["epoch"]-5,
                      head_module=HEADS[predictor], selection_scope="full_finetune_only",
                      head_trainable_parameters=history[0]["trainable_parameters"],
                      frozen_backbone_verified_all_head_epochs=True,
                      second_stage_real_samples=13793, second_stage_synthetic_samples=0,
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
                          "selected.pt", "validation_predictions.npz",
                          *(("transform.json",) if predictor == population.PREDICTOR else ()))})
        _write_json(report_path, report)
        verified = verify_completed(destination, complete_binding)
        _prune_completed_resume(destination, verified)
        return verified
    finally:
        model = optimizer = scaler = checkpoint = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
