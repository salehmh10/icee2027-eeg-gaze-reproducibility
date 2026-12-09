"""Read-only source registry for the approved 132 + 8 ICEE evaluations.

This module reads JSON provenance and file metadata only. It never imports a
model library, opens a checkpoint, reads an EEG/prediction array, evaluates a
model, restores an archive, or writes a file. Actual checkpoint hashing and
freezing are deliberately delegated to the caller.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


SCHEMA_VERSION = 1
PROTOCOL_ID = "c_icee_test_140_v1"
PREDICTORS = ("pyramidal_cnn", "sf_raw", "tcnet_no_tcn", "population_readout")
SEEDS = (11, 22, 33)
MAIN_ARMS = (
    "real_only_r100", "real_only_r10", "real_only_r20", "real_only_r30",
    "real_only_r50", "synthetic_g8_memory_epoch032",
    "mixed_r10_g8_memory_epoch032", "mixed_r20_g8_memory_epoch032",
    "mixed_r30_g8_memory_epoch032", "g8_memory_epoch032_head5_to_real",
    "real_head5_to_real",
)
SUPPLEMENTAL_ARMS = (
    "real_plus_g8_memory_epoch032", "mixed_r50_g8_memory_epoch032",
)
PREPARED_SOURCES = "reports/replication84_setup_20261205/prepared_sources.json"
REPLICATION_SUMMARY = "artifacts/c_replication84_v1/summary.json"
ARCHIVE_MANIFESTS = (
    "reports/external_transfer_part3_20261205/verified_manifest.json",
    "reports/storage_plan_20261114/transfer_20261114_primary_manifest.json",
    "reports/storage_archive_after_bplus_20261103/migration_20261104_summary.json",
)


class SourceRegistryError(ValueError):
    """The declared source provenance is inconsistent or incomplete."""


def _require(condition, message):
    if not condition:
        raise SourceRegistryError(message)


def _digest(value, label):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value),
             f"Missing/invalid SHA256: {label}")
    return value


def _relative(value):
    _require(isinstance(value, str) and value, "Expected a relative source path")
    text = value.replace("\\", "/")
    path = PurePosixPath(text)
    _require(not path.is_absolute() and ":" not in text
             and ".." not in path.parts, f"Unsafe source path: {value}")
    return path.as_posix()


class _Metadata:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.values = {}
        self.hashes = {}

    def path(self, relative):
        path = self.root / _relative(relative)
        _require(path.resolve().is_relative_to(self.root), "Source escapes repository")
        return path

    def read(self, relative):
        relative = _relative(relative)
        _require(relative.endswith(".json"), "Only JSON metadata may be read")
        if relative not in self.values:
            raw = self.path(relative).read_bytes()
            self.values[relative] = json.loads(raw.decode("utf-8-sig"))
            self.hashes[relative] = hashlib.sha256(raw).hexdigest()
        return self.values[relative]

    def verify(self, relative, expected):
        self.read(relative)
        _require(self.hashes[_relative(relative)] == _digest(expected, relative),
                 f"Source metadata SHA256 mismatch: {relative}")


def _key(row, default_seed=None):
    seed = row.get("seed", default_seed)
    _require(type(seed) is int, "Source summary lacks a declared seed")
    return row["predictor"], seed, row["arm"]


def _index_rows(rows, default_seed=None):
    indexed = {}
    for row in rows:
        key = _key(row, default_seed)
        _require(key not in indexed, f"Duplicate source summary entry: {key}")
        indexed[key] = row
    return indexed


def _historical_family(arm):
    if arm in ("real_only_r10", "real_only_r20", "real_only_r30"):
        return "c_ratio_utility_v1"
    if arm == "real_only_r50":
        return "c_g8_real_control_utility_v1"
    if arm == "synthetic_g8_memory_epoch032":
        return "c_g8_predictor_utility_v1"
    if arm == "g8_memory_epoch032_head5_to_real":
        return "c_g8_head_warmup_v1"
    if arm == "real_plus_g8_memory_epoch032":
        return "c_full_augmentation_utility_v1"
    if arm == "mixed_r50_g8_memory_epoch032":
        return "c_g8_extended_ratio_utility_v1"
    _require(arm in MAIN_ARMS and arm.startswith("mixed_r"),
             f"No historical source mapping for {arm}")
    return "c_g8_ratio_utility_v1"


def _archive_index(meta):
    by_path, by_hash, used = defaultdict(list), defaultdict(list), []
    for manifest_path in ARCHIVE_MANIFESTS:
        if not meta.path(manifest_path).is_file():
            continue
        document = meta.read(manifest_path)
        proof_path = manifest_path
        if manifest_path.endswith("transfer_20261114_primary_manifest.json"):
            proof_path = manifest_path.replace("_manifest.json", "_summary.json")
            proof = meta.read(proof_path)
            _require(proof.get("status") == "completed"
                     and proof.get("all_copies_sha256_verified") is True
                     and proof.get("second_pass_sha256_verified") is True
                     and proof.get("transfer_id") == document.get("transfer_id")
                     and proof.get("files") == len(document.get("files", [])),
                     "Primary archive verification is incomplete")
        elif manifest_path.endswith("verified_manifest.json"):
            _require(document.get("all_file_copies_verified") is True,
                     "PART3 archive verification is incomplete")
        else:
            _require(document.get("status") == "completed"
                     and document.get("all_destinations_sha256_verified") is True,
                     "Historical archive verification is incomplete")
        used.append(manifest_path)
        for row in document.get("files", []):
            relative = row.get("relative", row.get("relative_path", row.get("path")))
            if not isinstance(relative, str) or not relative.lower().endswith(".pt"):
                continue
            relative = _relative(relative)
            digest = _digest(row.get("sha256"), f"{manifest_path}: {relative}")
            destination = row.get("destination")
            _require(isinstance(destination, str) and destination,
                     f"Missing archive destination: {relative}")
            destination = destination.replace("\\", "/")
            _require(destination.lower().endswith(relative.lower()),
                     f"Archive destination/relative path mismatch: {relative}")
            size = row.get("bytes")
            _require(type(size) is int and size > 0, f"Invalid archive size: {relative}")
            candidate = {
                "manifest_path": manifest_path,
                "manifest_sha256": meta.hashes[manifest_path],
                "verification_metadata_path": proof_path,
                "verification_metadata_sha256": meta.hashes[proof_path],
                "relative_path": relative,
                "archive_root": destination[:-len(relative)].rstrip("/"),
                "archive_path": destination,
                "expected_sha256": digest,
                "bytes": size,
                "verification_scope": "recorded_transfer_manifest_not_rehashed_now",
            }
            by_path[relative.lower()].append(candidate)
            by_hash[digest].append(candidate)
    return by_path, by_hash, used


def _report_job(meta, predictor, seed, arm, replication, prepared, summaries):
    policy = "last" if predictor == "pyramidal_cnn" else "best"
    if arm == "real_only_r100":
        row = prepared[(predictor, seed)]
        report_path = _relative(row["report_path"])
        meta.verify(report_path, row["report_sha256"])
        report = meta.read(report_path)
        checkpoint = _relative(row["checkpoint_path"])
        checkpoint_hash = _digest(row["checkpoint_sha256"], checkpoint)
        _require(report.get("source_kind") == "historical_real"
                 and report.get("train_count") == 13793, "Wrong real100 source")
        _require(report.get("artifact_sha256", {}).get("selected.pt") == checkpoint_hash,
                 "Normalized historical source hash differs")
        _require(report["selected_epoch"] == row["selected_epoch"], "Real source epoch differs")
        original_path = _relative(report["original_checkpoint_path"])
        # Normalized artifact_sha256 uses the logical name selected.pt, but the
        # physical historical/prepared files are last.pt or best.pt.
        _require(PurePosixPath(checkpoint).name == policy + ".pt",
                 "Wrong physical historical checkpoint selector")
        provenance = PREPARED_SOURCES
        source_kind = "historical_real"
    else:
        key = predictor, seed, arm
        if key in replication:
            row = replication[key]
            provenance = REPLICATION_SUMMARY
        else:
            _require(seed == 11, f"Missing C71 source: {key}")
            family = _historical_family(arm)
            provenance = f"artifacts/{family}/summary.json"
            if provenance not in summaries:
                parent = meta.read(provenance)
                _require(parent.get("status") == "completed", f"Incomplete {provenance}")
                # These historical queues are explicitly seed-11 only; their
                # individual training reports below must independently agree.
                summaries[provenance] = _index_rows(parent["results"], default_seed=11)
            _require(key in summaries[provenance], f"Missing historical summary source: {key}")
            row = summaries[provenance][key]
        report_path = _relative(row["report_path"])
        report_hash = row.get("report_sha256", row.get("training_report_sha256"))
        if report_hash is None:
            relative_report = str(PurePosixPath(report_path).relative_to(
                PurePosixPath(provenance).parent))
            report_hash = meta.read(provenance).get("artifact_sha256", {}).get(relative_report)
        meta.verify(report_path, report_hash)
        report = meta.read(report_path)
        _require(report.get("selected_checkpoint_policy") == policy,
                 f"Checkpoint policy differs: {report_path}")
        _require(report["binding"]["settings"]["report_checkpoint"] == policy,
                 f"Bound checkpoint policy differs: {report_path}")
        expected_epoch = report["epoch"] if policy == "last" else report["best_epoch"]
        _require(report["selected_epoch"] == expected_epoch == row["selected_epoch"],
                 f"Selected epoch differs: {report_path}")
        caller = report["binding"]["caller"]
        _require(caller.get("arm") == arm and caller.get("seed") == seed,
                 f"Bound source arm/seed differs: {report_path}")
        checkpoint = str(PurePosixPath(report_path).parent / "selected.pt")
        checkpoint_hash = _digest(report.get("artifact_sha256", {}).get("selected.pt"), checkpoint)
        original_path, source_kind = checkpoint, "c_training"
    _require(report.get("status") == "completed" and report.get("predictor") == predictor
             and report.get("seed") == seed, f"Source identity/status differs: {report_path}")
    _require(report.get("test_arrays_accessed") is False and report.get("test_evaluated") is False,
             f"Source has unexpected test-access provenance: {report_path}")
    group = "supplemental" if arm in SUPPLEMENTAL_ARMS else "main"
    return {
        "job_id": f"{group}__{arm}__{predictor}__seed_{seed}",
        "group": group, "predictor": predictor, "arm": arm, "seed": seed,
        "source_kind": source_kind,
        "checkpoint_path": checkpoint,
        "original_checkpoint_path": original_path,
        "source_report_path": report_path,
        "source_report_sha256": meta.hashes[report_path],
        "expected_source_report_sha256": meta.hashes[report_path],
        "expected_checkpoint_sha256": checkpoint_hash,
        "checkpoint_policy": policy,
        "selected_epoch": report["selected_epoch"],
        "provenance_manifest_path": provenance,
        "provenance_manifest_sha256": meta.hashes[provenance],
    }


def build_registry(root):
    """Return all 140 source bindings and a separate, non-frozen availability audit.

    Raises SourceRegistryError on missing/contradictory provenance or hashes.
    A missing checkpoint is reported, never silently omitted or substituted.
    Job identifiers depend only on group/arm/predictor/seed, not current disk
    availability. No external drive is accessed. The caller must hash any
    present checkpoint before declaring its contents verified/frozen.
    """
    meta = _Metadata(root)
    prepared_document = meta.read(PREPARED_SOURCES)
    _require(prepared_document.get("status") == "prepared", "Real sources are not prepared")
    prepared = {(row["predictor"], row["seed"]): row
                for row in prepared_document["sources"]}
    _require(len(prepared) == len(prepared_document["sources"]) == 12,
             "Expected twelve unique prepared real sources")
    _require(set(prepared) == {(p, s) for p in PREDICTORS for s in SEEDS},
             "Prepared real source roster differs")
    replication_document = meta.read(REPLICATION_SUMMARY)
    _require(replication_document.get("status") == "completed", "C71 is not complete")
    replication = _index_rows(replication_document["results"])
    _require(len(replication) == 84, "Expected 84 C71 results")
    archive_by_path, archive_by_hash, archive_used = _archive_index(meta)
    jobs, availability, summaries = [], [], {}
    for arm in (*MAIN_ARMS, *SUPPLEMENTAL_ARMS):
        for predictor in PREDICTORS:
            for seed in ((11,) if arm in SUPPLEMENTAL_ARMS else SEEDS):
                job = _report_job(meta, predictor, seed, arm, replication, prepared, summaries)
                candidates = []
                for path in {job["checkpoint_path"], job["original_checkpoint_path"]}:
                    for candidate in archive_by_path.get(path.lower(), []):
                        _require(candidate["expected_sha256"] == job["expected_checkpoint_sha256"],
                                 f"Archive/source hash disagreement: {path}")
                        if candidate not in candidates:
                            candidates.append(candidate)
                candidates.sort(key=lambda item: (item["archive_path"], item["manifest_path"]))
                size_values = {c["bytes"] for c in candidates}
                _require(len(size_values) <= 1, f"Archive byte counts disagree: {job['job_id']}")
                local = meta.path(job["checkpoint_path"])
                present = local.is_file()
                size = next(iter(size_values)) if size_values else None
                if present:
                    actual_size = local.stat().st_size
                    _require(actual_size > 0, f"Empty checkpoint file: {local}")
                    _require(size is None or size == actual_size,
                             f"Checkpoint byte count differs from archive: {local}")
                    size = actual_size
                job["checkpoint_bytes"] = size
                job["archive_candidates"] = candidates
                # Only exact-hash alternatives already documented by an archive
                # manifest are advertised. No guessed latest/best replacement.
                duplicates = []
                for candidate in archive_by_hash.get(job["expected_checkpoint_sha256"], []):
                    relative = candidate["relative_path"]
                    path = meta.path(relative)
                    if relative != job["checkpoint_path"] and path.is_file():
                        duplicates.append({"path": relative,
                                           "expected_sha256": job["expected_checkpoint_sha256"],
                                           "bytes": path.stat().st_size,
                                           "manifest_path": candidate["manifest_path"],
                                           "actual_hash_verified": False})
                state = {
                    "job_id": job["job_id"], "group": job["group"],
                    "predictor": predictor, "arm": arm, "seed": seed,
                    "checkpoint_path": job["checkpoint_path"],
                    "checkpoint_exists": present, "checkpoint_bytes": size,
                    "expected_checkpoint_sha256": job["expected_checkpoint_sha256"],
                    "actual_checkpoint_hash_verified": False,
                    "archive_candidates": candidates,
                    "documented_local_duplicate_candidates": duplicates,
                }
                jobs.append(job)
                availability.append(state)
    _require(len(jobs) == len({j["job_id"] for j in jobs}) == 140, "Wrong evaluation roster")
    missing = [row for row in availability if not row["checkpoint_exists"]]
    groups = Counter(j["group"] for j in jobs)
    _require(groups == {"main": 132, "supplemental": 8}, "Wrong group sizes")
    return {
        "schema_version": SCHEMA_VERSION, "protocol_id": PROTOCOL_ID,
        "jobs": jobs,
        "counts": {"total": len(jobs), **dict(groups),
                   "local_checkpoints": len(jobs) - len(missing),
                   "missing_checkpoints": len(missing),
                   "missing_without_archive_candidate": sum(not row["archive_candidates"] for row in missing),
                   "missing_known_bytes": sum(row["checkpoint_bytes"] or 0 for row in missing),
                   "missing_unknown_size": sum(row["checkpoint_bytes"] is None for row in missing)},
        "availability": availability, "missing_checkpoints": missing,
        "archive_manifests_used": archive_used,
        "metadata_sha256": dict(sorted(meta.hashes.items())),
        "checkpoint_hashes_actually_verified": False,
        "test_arrays_accessed": False, "test_evaluated": False,
        "training_started": False, "files_written": False,
    }
