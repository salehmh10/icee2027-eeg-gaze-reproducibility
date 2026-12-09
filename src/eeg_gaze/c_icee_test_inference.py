"""Inference-only adapters for the explicitly released, frozen ICEE roster.

Import, metadata preparation, and synthetic benchmarking never open test rows.
Only ``load_test`` can issue the test view, after checking the new ICEE release.
No optimizer, fitted transform, checkpoint selection, clipping or calibration
is part of this module. The legacy A/B and development release guards remain
unchanged.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from .development_data import DevelopmentDataset


OUTPUT = "artifacts/c_icee_frozen_test_v1"
SUBJECTS = ("EP88", "EP93", "EP94", "EP97")
COUNTS = {"train": 13793, "validation": 3009, "test": 2779}
PREDICTORS = ("pyramidal_cnn", "sf_raw", "tcnet_no_tcn", "population_readout")
SOURCE_FILES = (
    "src/eeg_gaze/c_icee_test_inference.py",
    "src/eeg_gaze/development_data.py",
    "src/eeg_gaze/data/io.py",
    "src/eeg_gaze/research_final_data.py",
    "src/eeg_gaze/paper_cnns.py",
    "src/eeg_gaze/part_b_models.py",
    "src/eeg_gaze/research_route1_models.py",
    "src/eeg_gaze/research_route4_models.py",
    "src/eeg_gaze/regression_metrics.py",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _stamp(path):
    value = Path(path).stat()
    return value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_ino


def _digest(path):
    before = _stamp(path)
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    _require(_stamp(path) == before, f"File changed while hashing: {path}")
    return digest.hexdigest()


def _path(root, relative):
    value = Path(relative)
    _require(not value.is_absolute() and ".." not in value.parts, "Expected a safe project-relative path")
    result = (Path(root) / value).resolve()
    _require(result.is_relative_to(Path(root).resolve()), "Path escaped project root")
    return result


def prepare_data_contract(root):
    """Copy already recorded archive identity; no archive/header/row access."""
    source = _read(Path(root) / "artifacts/research_final_test_v2/prepared.json")
    data = source["data"]
    required = ("archive_path", "archive_sha256", "split_dir", "validation_sha256")
    _require(all(name in data for name in required), "Legacy data identity is incomplete")
    return {name: data[name] for name in required}


def _release_guard(root, manifest, release):
    directory = Path(root) / OUTPUT
    manifest_path, release_path = directory / "frozen_manifest.json", directory / "test_release.json"
    _require(manifest == _read(manifest_path), "Passed ICEE manifest differs from the frozen file")
    _require(release == _read(release_path), "Passed ICEE release differs from the persisted file")
    _require(release.get("authorization") == "explicit_user_icee_test_run"
             and release.get("frozen_manifest_sha256") == _digest(manifest_path)
             and release.get("test_for_selection") is False,
             "Test requires the explicit CLI release bound to this frozen ICEE manifest")
    _require(manifest.get("test_arrays_accessed") is False
             and manifest.get("test_evaluated") is False,
             "ICEE preparation must have been frozen before this evaluation")
    config = manifest["config"]
    _require(all(config["expected_counts"].get(key) == value for key, value in COUNTS.items())
             and tuple(config["test_subjects"]) == SUBJECTS
             and config["pixels_per_mm"] == 2.0,
             "ICEE test identity, row counts or units changed")
    return tuple((path, _stamp(path)) for path in (manifest_path, release_path))


class IceeTestDataset(DevelopmentDataset):
    """Original raw-row representation with immutable ICEE release stamps."""

    def __init__(self, *args, guard_files, **kwargs):
        super().__init__(*args, **kwargs)
        self._guard_files = tuple(guard_files)
        self._closed = False

    def _ensure_maps(self):
        _require(not self._closed, "ICEE test dataset has been closed")
        for path, expected in self._guard_files:
            _require(_stamp(path) == expected, "Frozen ICEE authorization changed while test was open")
        super()._ensure_maps()

    def close(self):
        super().close()
        self._closed = True


def load_test(root, manifest, release):
    """Open only the authorized 2,779 rows; never called by preparation/check.

    Returns a lazy Dataset whose items are raw float32 EEG (128, 500) and XY
    pixels (2,). ``subject_ids``, ``indices`` and ``target_xy`` preserve exact
    source-row alignment. Calling this function is restricted to explicit run.
    """
    guard_files = _release_guard(root, manifest, release)  # Before array/header I/O.
    from .development_data import (
        PROTOCOL_ID, _manifest_metadata, _member_headers, _verified_archive_hash,
        _stat_key, load_development_split,
    )
    from .research_final_data import _validated_partitions

    data = manifest["data"]
    directory = _path(root, data["split_dir"])
    certificate_path = directory / "validation.json"
    _require(_digest(certificate_path) == data["validation_sha256"], "Split certificate changed")
    proof = load_development_split(data["archive_path"], directory, "validation")
    try:
        _require(proof.archive_sha256 == data["archive_sha256"], "Raw archive identity changed")
        certificate = _read(certificate_path)
        payload = (directory / "split_manifest.json").read_bytes()
        _require(hashlib.sha256(payload).hexdigest()
                 == certificate["input_artifact_sha256"]["split_manifest.json"],
                 "Frozen split manifest changed")
        policy, rows = _manifest_metadata(payload)
        _require(policy.get("protocol_id") == PROTOCOL_ID
                 and policy.get("archive_sha256") == data["archive_sha256"],
                 "Split protocol/archive binding changed")
        index_path = directory / "split_indices.npz"
        with np.load(index_path, allow_pickle=False) as stored:
            _require(set(stored.files) == {"train", "validation", "test", "excluded"},
                     "Unexpected split index partitions")
            partitions = {name: np.array(stored[name], copy=True) for name in stored.files}
        _require(_digest(index_path) == certificate["input_artifact_sha256"]["split_indices.npz"],
                 "Frozen source index partitions changed")
        _validated_partitions(policy, rows, partitions, certificate, COUNTS)
        indices = partitions["test"]
        subjects = tuple(rows[int(index)]["subject_id"] for index in indices)
        _require(tuple(sorted(set(subjects))) == SUBJECTS, "Unexpected test subjects")
        stored_ids = tuple(rows[int(index)]["stored_label_id"] for index in indices)
        archive = Path(data["archive_path"]).resolve()
        stat = _verified_archive_hash(archive, data["archive_sha256"])
        descriptors = _member_headers(archive)
        _require(list(descriptors["EEG.npy"]["shape"]) == certificate["archive_schema"]["shape"]
                 and descriptors["EEG.npy"]["shape"][0] == len(rows)
                 and _stat_key(archive) == stat, "Raw archive schema changed")
        _require(_release_guard(root, manifest, release) == guard_files,
                 "ICEE release changed while opening test")
        return IceeTestDataset(archive, "test", indices, subjects, stored_ids,
                              descriptors, data["archive_sha256"], stat, guard_files=guard_files)
    finally:
        proof.close()


def _checkpoint_and_transform(root, job):
    """Check immutable evidence and load model tensors; never read EEG/XY."""
    import torch

    path = _path(root, job["checkpoint_path"])
    _require(_digest(path) == job["checkpoint_sha256"], "Frozen checkpoint SHA256 changed")
    before = _stamp(path)
    # Full-real LAST files also contain old optimizer state. Read-only tensor
    # mapping avoids materializing those unused tensors for inference.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    _require(_stamp(path) == before and isinstance(checkpoint, dict), "Checkpoint changed during load")
    _require(isinstance(checkpoint.get("model"), dict)
             and checkpoint.get("epoch") == job["selected_epoch"], "Selected checkpoint epoch/payload differs")
    _require(checkpoint.get("test_arrays_accessed") is False
             and checkpoint.get("test_evaluated") is False,
             "Checkpoint was not a development-only selected weight")
    report_path = _path(root, job["report_path"])
    _require(_digest(report_path) == job["report_sha256"], "Frozen source report changed")
    report = _read(report_path)
    _require(report.get("status") == "completed" and report.get("selected_epoch") == job["selected_epoch"],
             "Source report does not describe the selected completed checkpoint")
    _require(report.get("predictor") == job["predictor"] and report.get("seed") == job["seed"],
             "Source report predictor/seed differs from the frozen job")
    if "selected_checkpoint_policy" in report:
        expected_policy = "last" if job["predictor"] == "pyramidal_cnn" else "best"
        _require(report["selected_checkpoint_policy"] == expected_policy,
                 "Source report changed its historical checkpoint selection policy")
    binding = report.get("payload_binding", report.get("binding"))
    _require(binding is not None and checkpoint.get("binding") == binding,
             "Checkpoint binding disagrees with its frozen source report")
    transform = report.get("transform", binding.get("transform"))
    _require(isinstance(transform, dict), "Missing training-only transform")
    if job["predictor"] == "population_readout":
        _require(transform.get("preprocessing") == "train_rms"
                 and transform.get("demean") is False and transform.get("resampling") is False
                 and transform.get("test_arrays_accessed") is False
                 and transform.get("test_evaluated") is False,
                 "Population transform must be the original training-only RMS/anchors")
        scale = np.asarray(transform["rms_scale"], dtype=np.float32)
        anchors = np.asarray(transform["anchors"], dtype=np.float32)
        _require(scale.shape == (128,) and np.isfinite(scale).all() and (scale > 0).all()
                 and anchors.shape == (25, 2) and np.isfinite(anchors).all(), "Invalid frozen scale/anchors")
        for name, values in (("rms_scale", scale), ("head.anchors", anchors)):
            _require(name in checkpoint["model"]
                     and torch.equal(checkpoint["model"][name], torch.from_numpy(values)),
                     f"Population fixed buffer differs from original transform: {name}")
    else:
        _require(transform == {"mode": "raw", "fitted": False}, "Raw predictor transform changed")
    return checkpoint, transform


def _construct_model(predictor, checkpoint, transform):
    """Reconstruct full architecture, then strictly restore every weight/buffer."""
    import torch

    if predictor == "pyramidal_cnn":
        from .paper_cnns import build_cnn
        model = build_cnn("pyramidal_cnn")
    elif predictor == "sf_raw":
        from .part_b_models import build_model
        model = build_model("spatial_filter_cnn", channels=128, time_samples=500)
    elif predictor == "tcnet_no_tcn":
        from .research_route1_models import build_route1_model
        # Only the full, trained EEG checkpoint is used. Scratch construction
        # has exactly the same architecture and avoids unrelated ImageNet I/O.
        model = build_route1_model(
            {"family": "eegvit_tcnet", "pretrained": False,
             "temporal_frontend": False, "token_layout": "compressed"},
            channels=128, samples=500, asset_dir=None)
    else:
        _require(predictor == "population_readout", "Unsupported predictor")
        from .research_route4_models import build_route4_model
        model = build_route4_model(
            {"width": 64, "embedding_dim": 128, "dropout": 0.1, "kernels": [31, 15, 7],
             "variant": "population", "population_residual": True, "rms_scale": transform["rms_scale"]},
            channels=128, samples=500, anchors=transform["anchors"])
        original = dict(model.named_buffers())
        _require(torch.equal(original["proxy_matrix"], checkpoint["model"]["proxy_matrix"]),
                 "Population ocular proxy matrix differs from frozen training scaling")
    model.load_state_dict(checkpoint["model"], strict=True)
    return model


def _runtime(predictor, device, batch_size):
    import torch

    _require(predictor in PREDICTORS, "Unknown ICEE predictor")
    target = torch.device(device)
    _require(target.type in ("cuda", "cpu"), "Unsupported inference device")
    if target.type == "cuda":
        _require(torch.cuda.is_available(), "CUDA is unavailable; no automatic CPU fallback")
    _require(torch.get_default_dtype() == torch.float32, "Inference requires float32 construction")
    amp = predictor in ("tcnet_no_tcn", "population_readout")
    _require(not amp or target.type == "cuda", "TCNet/Population require original CUDA float16 AMP")
    expected_batch = 8 if amp else 64
    _require(batch_size in (None, expected_batch), "Keep the original inference batch size/precision")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return target, expected_batch, amp


def _batch_eeg(data, start, stop, transform):
    rows = [np.asarray(data[index][0]) for index in range(start, stop)]
    _require(all(row.shape == (128, 500) and row.dtype == np.float32
                 and np.isfinite(row).all() for row in rows), "Invalid raw EEG inference row")
    values = np.stack(rows)
    if transform.get("preprocessing") == "train_rms":
        values = values / np.asarray(transform["rms_scale"], dtype=np.float32)[None, :, None]
    return np.ascontiguousarray(values, dtype=np.float32)


def _predict(model, tensor, predictor):
    if predictor == "pyramidal_cnn":
        return model(tensor.unsqueeze(1))
    value = model(tensor)
    return value["xy"] if predictor == "sf_raw" else value


def infer_job(root, job, data, device="cuda", batch_size=None):
    """Return (float32 predictions in original XY pixels, elapsed seconds).

    ``data`` belongs to the caller; this function never opens a data source.
    Its test view must come from ``load_test``. Synthetic fixtures are allowed
    for code checks. Every job uses its own original population transform.
    """
    import torch

    started = time.perf_counter()
    predictor = job["predictor"]
    target, batch_size, amp = _runtime(predictor, device, batch_size)
    _require(len(data) > 0, "Cannot infer an empty dataset")
    model = checkpoint = None
    try:
        checkpoint, transform = _checkpoint_and_transform(root, job)
        with torch.random.fork_rng(devices=[]):
            model = _construct_model(predictor, checkpoint, transform)
        checkpoint = None
        model.to(device=target, dtype=torch.float32).eval()
        predictions = np.empty((len(data), 2), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(data), batch_size):
                stop = min(start + batch_size, len(data))
                inputs = torch.from_numpy(_batch_eeg(data, start, stop, transform)).to(target)
                with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=amp):
                    result = _predict(model, inputs, predictor)
                _require(result.shape == (stop - start, 2) and bool(torch.isfinite(result).all()),
                         "Malformed/nonfinite frozen model predictions")
                predictions[start:stop] = result.float().cpu().numpy()
        _require(np.isfinite(predictions).all(), "Nonfinite prediction array")
        return predictions, time.perf_counter() - started
    finally:
        model = checkpoint = None
        gc.collect()
        if target.type == "cuda":
            torch.cuda.empty_cache()


def synthetic_benchmark(root, job, max_batches=8, device="cuda", batch_size=None):
    """Time inference on deterministic random input, without any EEG file I/O.

    Does not train or evaluate accuracy. Uses the frozen checkpoint and its
    own transform, original batch/precision, two warmups and bounded batches.
    ``estimated_test_seconds`` includes model load/setup plus 2,779 rows.
    """
    import torch

    _require(type(max_batches) is int and 1 <= max_batches <= 32, "Benchmark requires 1..32 batches")
    started = time.perf_counter()
    predictor = job["predictor"]
    target, batch_size, amp = _runtime(predictor, device, batch_size)
    model = checkpoint = None
    try:
        checkpoint, transform = _checkpoint_and_transform(root, job)
        with torch.random.fork_rng(devices=[]):
            model = _construct_model(predictor, checkpoint, transform)
        checkpoint = None
        model.to(device=target, dtype=torch.float32).eval()
        values = np.random.default_rng(1607).normal(0, 10, (batch_size, 128, 500)).astype(np.float32)
        if transform.get("preprocessing") == "train_rms":
            values /= np.asarray(transform["rms_scale"], dtype=np.float32)[None, :, None]
        setup_seconds = time.perf_counter() - started
        durations = []
        with torch.inference_mode():
            for index in range(2 + max_batches):
                if target.type == "cuda":
                    torch.cuda.synchronize(target)
                began = time.perf_counter()
                inputs = torch.from_numpy(values.copy()).to(target)
                with torch.autocast(device_type=target.type, dtype=torch.float16, enabled=amp):
                    result = _predict(model, inputs, predictor)
                output = result.float().cpu().numpy()
                _require(output.shape == (batch_size, 2) and np.isfinite(output).all(),
                         "Invalid synthetic benchmark output")
                if target.type == "cuda":
                    torch.cuda.synchronize(target)
                if index >= 2:
                    durations.append(time.perf_counter() - began)
        per_batch = float(np.median(durations))
        return {"predictor": predictor, "input": "deterministic_random_no_real_or_test_data",
                "test_arrays_accessed": False, "test_evaluated": False,
                "training_started": False, "batch_size": batch_size, "amp": amp,
                "timed_batches": max_batches, "warmup_batches": 2,
                "setup_seconds": setup_seconds, "median_batch_seconds": per_batch,
                "estimated_test_seconds": setup_seconds + math.ceil(2779 / batch_size) * per_batch,
                "device": str(target), "gpu": torch.cuda.get_device_name(target) if target.type == "cuda" else None,
                "total_benchmark_seconds": time.perf_counter() - started}
    finally:
        model = checkpoint = None
        gc.collect()
        if target.type == "cuda":
            torch.cuda.empty_cache()
