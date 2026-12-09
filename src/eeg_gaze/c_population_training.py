"""Population-readout C training with arm-local, train-only RMS and anchors.

This version leaves all completed A/B/C source contracts unchanged. The
checkpoint loop below is adapted from c_predictor_utility_training; common
numerical and persistence helpers are imported without altering their globals.
Importing this module does not read signals, construct models, or train.
"""
from __future__ import annotations

import copy
import gc
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from .c_predictor_utility_training import (
    FLAGS, SCHEMA_VERSION, _require, _read_json, _sha256, _write_json,
    _ActiveClock, _optimizer, _evaluate, _seed_all, _cpu_state,
    _write_predictions, _prune_completed_resume, _stopping_reached,
)
from .c_generator_training import _signature
from .development_data import CHANNEL_NAMES
from .part_b_data import _fit_positions
from .regression_metrics import regression_metrics
from .training_state import atomic_torch_save, capture_rng, restore_rng
from .research_route4_direct_full_training import runtime as _historical_runtime
from .research_route4_models import build_route4_model

PREDICTOR = 'population_readout'
MODEL_CONFIG = 'configs/research_route4_direct_full_v2.json'
QUANTILES = [0.05, 0.275, 0.5, 0.725, 0.95]


def settings_for(predictor, root):
    _require(predictor == PREDICTOR, 'Only population_readout is registered')
    config = _read_json(Path(root) / MODEL_CONFIG)
    _require(config['preprocessing'] == 'train_rms'
             and config['population_head']['quantiles'] == QUANTILES
             and config['population_head']['continuous_residual'] is True,
             'Historical population preprocessing/head policy changed')
    settings = dict(config['training'])
    settings.update(predictor=PREDICTOR, seed=11, max_epochs=500, patience=10,
        minimum_epochs=0, min_delta=0.0, preprocessing='train_rms',
        validation_batch_size=8, epsilon=1e-8, betas=[0.9, 0.999],
        scheduler=None, pin_memory=True, shuffle_train=True, drop_last=False,
        pixels_per_mm=2.0, channels=128, time_samples=500,
        cudnn_deterministic=True, cudnn_benchmark=False, tf32=False,
        report_checkpoint='best', initialization='fresh_random',
        model_spec={**config['model_defaults'], 'variant': 'population',
                    'population_residual': True},
        preprocessing_fit='current_arm_training_only', max_scale_fit_samples=512,
        anchor_quantiles=QUANTILES)
    _require(config['profiles']['full']['max_epochs'] == settings['max_epochs']
             and config['profiles']['full']['patience'] == settings['patience'],
             'Historical population stopping policy changed')
    _validate_settings(settings)
    return settings


def _validate_settings(settings):
    expected = dict(predictor=PREDICTOR, seed=11, max_epochs=500, patience=10,
        minimum_epochs=0, min_delta=0.0, preprocessing='train_rms',
        optimizer='AdamW', learning_rate=1e-4, weight_decay=0.0005,
        gradient_clip_norm=5.0, effective_batch_size=64, micro_batch_size=8,
        validation_batch_size=8, amp=True, amp_dtype='float16', amp_init_scale=128.0,
        cpu_threads=4, num_workers=0, epsilon=1e-8, betas=[0.9, 0.999],
        scheduler=None, pin_memory=True, shuffle_train=True, drop_last=False,
        pixels_per_mm=2.0, channels=128, time_samples=500,
        cudnn_deterministic=True, cudnn_benchmark=False, tf32=False,
        report_checkpoint='best', initialization='fresh_random',
        model_spec=dict(width=64, embedding_dim=128, dropout=0.1,
                        kernels=[31, 15, 7], variant='population', population_residual=True),
        preprocessing_fit='current_arm_training_only', max_scale_fit_samples=512,
        anchor_quantiles=QUANTILES)
    _require(settings == expected, 'Population protocol differs from the registered reference')


def runtime(settings):
    _validate_settings(settings)
    return _historical_runtime(settings)


def _training_targets(view):
    """Read only arm labels; never decode all EEG just to fit 25 anchors."""
    result = []
    for position in range(len(view)):
        source = view.source_selection(position)
        if source['kind'] == 'real':
            xy = view._real_train.target_xy(source['row'])
        else:
            xy = view._xy[source['row']]
        result.append(xy)
    values = np.asarray(result, dtype=np.float64)
    _require(values.shape == (len(view), 2) and np.isfinite(values).all(),
             'Malformed current-arm target coordinates')
    return values


def fit_transform(view, binding):
    """Same Route4 algorithm: <=512 balanced RMS windows, all FIT XY quantiles.

    Real/synthetic source identity is recorded for every scale-fit window.
    Synthetic-only arms never read real EEG or use real-only fitted statistics.
    """
    _require(getattr(view, 'split', None) == 'train'
             and tuple(view.channel_names) == CHANNEL_NAMES,
             'Population transform requires current TRAIN, not validation/test')
    positions = _fit_positions(view, 512)
    squares, count = np.zeros(128, dtype=np.float64), 0
    for position in positions:
        eeg, _ = view[position]
        values = np.asarray(eeg, dtype=np.float64)
        _require(values.shape == (128, 500) and np.isfinite(values).all(), 'Invalid scale-fit EEG')
        squares += np.einsum('ct,ct->c', values, values)
        count += values.shape[1]
    coordinates = np.quantile(_training_targets(view), QUANTILES, axis=0)
    state = dict(schema_version=1, preprocessing='train_rms',
        rms_scale=np.maximum(np.sqrt(squares / count), 1e-8).tolist(),
        rms_floor=1e-8, demean=False, resampling=False,
        channels=list(CHANNEL_NAMES), time_samples=500, sampling_hz=500,
        fit_partition_sha256=_signature(binding), fit_count=len(view),
        fit_subjects=sorted(set(view.subject_ids)), fit_scale_positions=list(positions),
        fit_scale_sources=[view.source_selection(i) for i in positions],
        fit_scale_subject_ids=[view.subject_ids[i] for i in positions],
        fit_selection='subject-balanced quotas; evenly spaced arm-order rows',
        anchors=[[float(x), float(y)] for x in coordinates[:, 0] for y in coordinates[:, 1]],
        anchor_quantiles=QUANTILES, anchor_fit_count=len(view),
        anchor_source='Current arm training XY only; real labels or synthetic generation conditions',
        test_arrays_accessed=False, test_evaluated=False)
    validate_transform(state, view, binding)
    return state


def validate_transform(state, view, binding):
    _require(state['fit_partition_sha256'] == _signature(binding)
             and state['fit_count'] == state['anchor_fit_count'] == len(view)
             and state['fit_subjects'] == sorted(set(view.subject_ids))
             and state['preprocessing'] == 'train_rms'
             and state['channels'] == list(CHANNEL_NAMES)
             and state['time_samples'] == state['sampling_hz'] == 500
             and state['demean'] is state['resampling'] is False
             and state['test_arrays_accessed'] is state['test_evaluated'] is False
             and state['anchor_quantiles'] == QUANTILES,
             'Population transform scope/partition differs')
    positions = list(_fit_positions(view, 512))
    _require(state['fit_scale_positions'] == positions
             and state['fit_scale_sources'] == [view.source_selection(i) for i in positions]
             and state['fit_scale_subject_ids'] == [view.subject_ids[i] for i in positions],
             'Population scale-fit row provenance differs')
    scale = np.asarray(state['rms_scale'], dtype=np.float64)
    anchors = np.asarray(state['anchors'], dtype=np.float64)
    _require(scale.shape == (128,) and np.isfinite(scale).all() and (scale > 0).all()
             and anchors.shape == (25, 2) and np.isfinite(anchors).all(),
             'Invalid population scale/anchors')
    xs, ys = set(anchors[:, 0]), set(anchors[:, 1])
    _require(len(xs) == len(ys) == 5
             and set(map(tuple, anchors)) == {(x, y) for x in xs for y in ys},
             'Training labels do not produce a complete 5x5 anchor grid')


class _ScaledView(torch.utils.data.Dataset):
    """Apply the same arm-fitted scale to its training and real validation."""
    def __init__(self, source, transform):
        self.source = source
        self.subject_ids = tuple(source.subject_ids)
        self.scale = np.asarray(transform['rms_scale'], dtype=np.float32)[:, None]
        _require(len(source) > 0 and len(self.subject_ids) == len(source), 'Invalid dataset metadata')

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        eeg, target = self.source[index]
        _require(eeg.dtype == target.dtype == np.float32
                 and eeg.shape == (128, 500) and target.shape == (2,), 'Invalid input sample')
        values = np.ascontiguousarray(eeg / self.scale, dtype=np.float32)
        _require(np.isfinite(values).all() and np.isfinite(target).all(), 'Nonfinite input')
        return torch.from_numpy(values), torch.from_numpy(target.copy())


def build_model(predictor, settings, transform):
    _require(predictor == PREDICTOR, 'Unknown predictor')
    model = build_route4_model({**settings['model_spec'], 'rms_scale': transform['rms_scale']},
        channels=128, samples=500, anchors=transform['anchors'])
    _require(sum(p.numel() for p in model.parameters()) == 494491,
             'Population architecture parameter count changed')
    return model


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
                predicted = model(x)
            _require(predicted.shape == y.shape, "Unexpected training output shape")
            summed = (predicted.float() - y.float()).square().sum()
            loss = summed / (effective_count * 2)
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
    _require(count == len(loader.dataset) and attempted > 0, "An epoch lost/repeated training rows")
    _require(skipped < attempted, "All optimizer steps overflowed")
    return dict(train_mse_px2=total_squared / (count * 2), training_samples_seen=count,
                optimizer_steps_attempted=attempted, optimizer_steps_skipped_amp=skipped,
                optimizer_steps=attempted - skipped)


def _validate_history(checkpoint, binding):
    """Reject changed contracts, impossible stopping histories, or lost updates."""
    _require(checkpoint.get("schema_version") == SCHEMA_VERSION
             and checkpoint.get("binding") == binding, "Resume binding/schema changed")
    _require(all(checkpoint.get(k) is False for k in FLAGS), "Checkpoint violates C scope")
    settings = binding["settings"]
    _validate_settings(settings)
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
    _require(checkpoint["transform"] == binding["transform"],
             "Population arm-fitted preprocessing changed")


def verify_completed(destination, expected_binding):
    """Verify a completed result without constructing a predictor or reading EEG."""
    destination = Path(destination)
    report = _read_json(destination / "report.json")
    _require(report.get("status") == "completed" and report["binding"] == expected_binding,
             "Completed job binding changed")
    _validate_history(report, expected_binding)
    expected_artifacts = {"selected.pt", "validation_predictions.npz", "transform.json"}
    _require(set(report["artifact_sha256"]) == expected_artifacts,
             "Completed artifact registry changed")
    for name, digest in report["artifact_sha256"].items():
        _require(_sha256(destination / name) == digest, f"Completed artifact changed: {name}")
    _require(_read_json(destination / "transform.json") == expected_binding["transform"],
             "Saved population preprocessing changed")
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


def run_job(*, predictor, train_data, validation_data, destination, settings,
            binding, cooling=None):
    """Train one fresh seed-11 arm, or resume/verify that exact frozen job.

    ``binding`` is the caller's complete immutable data/code/asset contract.
    Datasets return (float32[128,500], float32[2]) and expose subject_ids.
    ``cooling.check()`` belongs to the shared queue and may perform its rest.
    """
    _validate_settings(settings)
    _require(predictor == settings["predictor"], "Predictor/settings mismatch")
    _require(getattr(train_data, "split", None) == "train"
             and getattr(validation_data, "split", None) == "validation",
             "Only outer TRAIN and real VALIDATION datasets are accepted; never TEST")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    transform_path = destination / "transform.json"
    if transform_path.exists():
        transform = _read_json(transform_path)
        validate_transform(transform, train_data, binding)
    else:
        _require(not (destination / "job.json").exists()
                 and not (destination / "last.pt").exists()
                 and not (destination / "report.json").exists(), "Missing bound population transform")
        print(f"Fitting TRAIN-only RMS and anchors: {destination.name}", flush=True)
        transform = fit_transform(train_data, binding)
        _write_json(transform_path, transform)
    train_view = _ScaledView(train_data, transform)
    validation_view = _ScaledView(validation_data, transform)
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
        model = build_model(predictor, settings, transform).to("cuda")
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
                          "selected.pt", "validation_predictions.npz", "transform.json")})
        _write_json(report_path, report)
        verified = verify_completed(destination, complete_binding)
        _prune_completed_resume(destination, verified)
        return verified
    finally:
        model = optimizer = scaler = checkpoint = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
