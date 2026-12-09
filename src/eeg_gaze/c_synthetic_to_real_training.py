"""Versioned synthetic-to-real fine-tuning; original completed experiments stay immutable.

Numerical loops retain their established predictor-specific behavior. Only the
warm start, lower learning rate and real-only second stage change. No work at import.
"""
from __future__ import annotations

import copy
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
    _cpu_state, _write_predictions, _prune_completed_resume, _stopping_reached,
    build_model,
)
from .regression_metrics import regression_metrics
from .training_state import atomic_torch_save, capture_rng, restore_rng

PREDICTORS = (*raw.PREDICTORS, population.PREDICTOR)
FLAGS = {**raw.FLAGS, "previous_eeg_weights_loaded": True}
ARMS = ("g8_memory_epoch032_to_real", "zuna_targeted_additional_epoch002_to_real")


def original_settings(settings):
    original = copy.deepcopy(settings)
    _require(original.pop("finetune_stage") == "synthetic_to_real", "Wrong fine-tuning stage")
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
                    finetune_stage="synthetic_to_real", optimizer_start="fresh")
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
    _require(caller.get("arm") in ARMS, "Only eight synthetic-to-real jobs are registered")
    _require(caller.get("source", {}).get("predictor") == settings["predictor"],
             "Warm-start source predictor differs")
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
            train_epoch = population._train_epoch if predictor == population.PREDICTOR else _train_epoch
            training = train_epoch(model, train_loader, optimizer, scaler, settings, clock)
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
                      source_selected_epoch=source_report["selected_epoch"],
                      source_validation_metrics=source_report["metrics"],
                      source_optimizer_restored=False, all_parameters_trainable=True,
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
