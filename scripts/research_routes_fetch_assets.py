"""Explicit manual download of the two Route 1 ViT assets; never load a model.

Prepared by text inspection only; this script has not been executed. A future
invocation with --manual-run authorizes network transfer. The first invocation
resolves one upstream commit and records it before downloading. Repeating the
same command resumes that pinned commit, even if upstream main has changed.

The configured asset directory receives config.json, model.safetensors, and
download_provenance.json. Only a manifest with status='verified' is ready for
the separate Route 1 registration command. The queue can read its 40-character
upstream_revision. This helper never edits the route registration itself.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = "google/vit-base-patch16-224"
ENDPOINT = "https://huggingface.co"
FILENAMES = ("config.json", "model.safetensors")
MANIFEST_NAME = "download_provenance.json"
REGISTRY = ROOT / "artifacts/research_routes_v1/route1/assets.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(value, dict), f"Expected a JSON object: {path}")
    return value


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_hex(value: object, length: int) -> bool:
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is not None


def write_manifest(path: Path, value: dict) -> None:
    """Atomically replace only this helper's validated pending manifest."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".download_provenance_", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def fingerprint(path: Path) -> dict:
    require(path.is_file() and not path.is_symlink(), f"Expected a regular local file: {path}")
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    # Non-LFS metadata identifies a Git blob, not the raw file's SHA-1.
    git_blob = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    consumed = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            consumed += len(block)
            sha256.update(block)
            git_blob.update(block)
    require(consumed == size, f"File changed while hashing: {path}")
    return {"size": size, "sha256": sha256.hexdigest(), "git_blob_sha1": git_blob.hexdigest()}


def verify_file(path: Path, expected: dict) -> dict:
    observed = fingerprint(path)
    require(observed["size"] == expected["size"], f"Size mismatch; file retained untouched: {path}")
    if expected["lfs_sha256"] is not None:
        # The LFS git_blob_sha1 identifies its POINTER, not the weight bytes.
        require(observed["sha256"] == expected["lfs_sha256"],
                f"LFS SHA-256 mismatch; file retained untouched: {path}")
    else:
        require(observed["git_blob_sha1"] == expected["git_blob_sha1"],
                f"Git blob mismatch; file retained untouched: {path}")
    return observed


def validate_manifest(manifest: dict, directory: Path, revision: str | None) -> None:
    require(manifest.get("schema_version") == 1
            and manifest.get("repository") == REPOSITORY
            and manifest.get("directory") == str(directory)
            and manifest.get("endpoint") == ENDPOINT,
            "Existing download manifest is for a different asset contract; it will not be overwritten")
    require(manifest.get("status") in ("pending", "verified"), "Invalid download manifest status")
    require(is_hex(manifest.get("upstream_revision"), 40), "Missing pinned upstream commit")
    if revision is not None:
        require(revision == manifest["upstream_revision"],
                "Requested commit differs from the existing pin; no files will be overwritten")
    metadata = manifest.get("expected_files")
    require(isinstance(metadata, dict) and set(metadata) == set(FILENAMES),
            "Manifest must describe exactly config.json and model.safetensors")
    for name in FILENAMES:
        item = metadata[name]
        require(isinstance(item, dict), f"Invalid metadata for {name}")
        require(type(item.get("size")) is int and item["size"] > 0, f"Invalid byte size for {name}")
        require(is_hex(item.get("git_blob_sha1"), 40), f"Missing Git blob identity for {name}")
        require(item.get("lfs_sha256") is None or is_hex(item["lfs_sha256"], 64),
                f"Invalid LFS checksum for {name}")
    require(is_hex(metadata["model.safetensors"]["lfs_sha256"], 64),
            "Upstream LFS SHA-256 is required for model.safetensors")
    actual = manifest.get("files")
    require(isinstance(actual, dict) and set(actual) <= set(FILENAMES)
            and all(is_hex(value, 64) for value in actual.values()), "Invalid completed-file hashes")
    if manifest["status"] == "verified":
        require(set(actual) == set(FILENAMES), "Verified manifest lacks completed-file hashes")


def create_pinned_manifest(directory: Path, revision: str | None) -> dict:
    from huggingface_hub import HfApi

    requested = revision or "main"
    print(f"Resolving {REPOSITORY} at {requested}; metadata only...", flush=True)
    info = HfApi(endpoint=ENDPOINT, token=False).model_info(
        REPOSITORY, revision=requested, files_metadata=True, timeout=60, token=False,
    )
    commit = str(info.sha).lower()
    require(is_hex(commit, 40), "Hub did not return an immutable 40-character commit")
    if revision is not None:
        require(commit == revision, "Hub resolved a different commit than requested")
    siblings = {item.rfilename: item for item in (info.siblings or [])}
    require(set(FILENAMES) <= set(siblings), "Pinned revision does not contain both required assets")
    expected = {}
    for name in FILENAMES:
        item = siblings[name]
        lfs = item.lfs
        sha = None if lfs is None else str(lfs.sha256).lower()
        size = item.size if lfs is None else lfs.size
        if item.size is not None and lfs is not None:
            require(item.size == size, f"Inconsistent upstream size metadata for {name}")
        expected[name] = {
            "size": size,
            "git_blob_sha1": str(item.blob_id).lower(),
            "lfs_sha256": sha,
        }
    manifest = {
        "schema_version": 1,
        "repository": REPOSITORY,
        "endpoint": ENDPOINT,
        "directory": str(directory),
        "requested_revision": requested,
        "upstream_revision": commit,
        "status": "pending",
        "created_at_utc": utc_now(),
        "origin": "Explicit user-run public Hugging Face download; no model code or pickle loaded",
        "huggingface_hub_version": version("huggingface_hub"),
        "expected_files": expected,
        "files": {},
    }
    validate_manifest(manifest, directory, revision)
    return manifest


def verify_registered_assets(directory: Path, manifest: dict) -> None:
    """An existing registration permits verification, never repair/overwrite."""
    record = read_json(REGISTRY)
    require(manifest["status"] == "verified", "Registered assets require a verified download manifest")
    require(record.get("repository") == REPOSITORY
            and record.get("directory") == str(directory)
            and record.get("upstream_revision") == manifest["upstream_revision"]
            and record.get("files") == manifest["files"],
            "Download provenance differs from registered assets; nothing will be overwritten")
    for name in FILENAMES:
        observed = verify_file(directory / name, manifest["expected_files"][name])
        require(observed["sha256"] == record["files"][name], f"Registered asset changed: {name}")


def publish_exclusive(staged: Path, destination: Path, expected: dict) -> dict:
    """Publish complete verified bytes without overwriting an existing file.

    Staging and destination are on the same volume. An exclusive hard-link
    creation is atomic; unlinking the staging name then leaves a regular local
    destination file. If interrupted between these operations, both names
    refer to the already complete bytes and a rerun simply verifies them.
    """
    observed = verify_file(staged, expected)
    try:
        os.link(staged, destination)
    except FileExistsError:
        return verify_file(destination, expected)
    except OSError as exc:
        raise OSError(
            f"Cannot publish verified file without overwriting; complete staging file retained: {staged}"
        ) from exc
    staged.unlink()
    return observed


def run(revision: str | None) -> dict:
    # Set these before importing the hub so its ordinary HTTP partial files
    # are retained. hf_transfer would otherwise discard partial downloads.
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from filelock import FileLock
    from huggingface_hub import hf_hub_download

    config = read_json(ROOT / "configs/research_route1.json")
    require(config.get("asset_repository") == REPOSITORY, "Unexpected configured asset repository")
    directory = (ROOT / config["asset_dir"]).resolve()
    permitted = (ROOT / "assets/research_routes").resolve()
    require(directory.is_relative_to(permitted) and directory != permitted,
            "Configured asset directory must be inside this project's assets/research_routes")
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / MANIFEST_NAME

    # OS-backed lock is released after interruption; its file may safely stay.
    with FileLock(str(directory / ".asset-download.lock"), timeout=0):
        if REGISTRY.exists():
            require(manifest_path.is_file(),
                    "Assets are already registered without download provenance. "
                    "Keep that registration; this helper will not replace or relabel it.")
            manifest = read_json(manifest_path)
            validate_manifest(manifest, directory, revision)
            verify_registered_assets(directory, manifest)
            print("Registered assets verified; no download or manifest change.", flush=True)
        else:
            if manifest_path.exists():
                manifest = read_json(manifest_path)
                validate_manifest(manifest, directory, revision)
            else:
                manifest = create_pinned_manifest(directory, revision)
                # Pin before the first byte of either asset is downloaded.
                write_manifest(manifest_path, manifest)

            verified_before = manifest["status"] == "verified"
            staging = directory / ".download_staging"
            require(staging.resolve().is_relative_to(directory), "Staging directory escapes asset directory")
            for name in FILENAMES:
                destination = directory / name
                expected = manifest["expected_files"][name]
                if destination.exists():
                    observed = verify_file(destination, expected)
                else:
                    require(not verified_before,
                            f"Previously verified file is missing; no automatic repair: {destination}")
                    require(not destination.is_symlink(), f"Refusing a broken destination symlink: {destination}")
                    staging.mkdir(parents=True, exist_ok=True)
                    staged = staging / name
                    require(not staged.is_symlink(), f"Refusing a staging symlink: {staged}")
                    if not staged.exists():
                        print(
                            f"Downloading/resuming {name}: {expected['size'] / 1_000_000:.1f} MB "
                            f"at commit {manifest['upstream_revision']}...", flush=True,
                        )
                        returned = Path(hf_hub_download(
                            repo_id=REPOSITORY, filename=name,
                            revision=manifest["upstream_revision"],
                            local_dir=staging, cache_dir=staging / ".hub_cache",
                            endpoint=ENDPOINT, token=False, force_download=False,
                            local_files_only=False,
                        ))
                        require(returned.resolve() == staged.resolve(), "Unexpected hub download destination")
                    observed = publish_exclusive(staged, destination, expected)
                previous = manifest["files"].get(name)
                require(previous is None or previous == observed["sha256"],
                        f"Existing provenance hash differs; file retained: {destination}")
                if previous is None:
                    manifest["files"][name] = observed["sha256"]
                    write_manifest(manifest_path, manifest)
                print(f"Verified {name}: SHA-256 {observed['sha256']}", flush=True)
            if not verified_before:
                manifest["status"] = "verified"
                manifest["verified_at_utc"] = utc_now()
                write_manifest(manifest_path, manifest)

        return {
            "status": "verified",
            "repository": REPOSITORY,
            "upstream_revision": manifest["upstream_revision"],
            "manifest": str(manifest_path),
            "files": manifest["files"],
            "registration_performed": False,
            "model_loaded": False,
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual-run", action="store_true", required=True,
                        help="Explicitly authorize this asset download; no training is performed.")
    parser.add_argument("--revision", help="Optional immutable 40-hex upstream commit; otherwise pin main once.")
    args = parser.parse_args()
    if args.revision is not None:
        args.revision = args.revision.lower()
        if not is_hex(args.revision, 40):
            parser.error("--revision must be a full 40-character commit, not a moving branch/tag")
    try:
        result = run(args.revision)
    except KeyboardInterrupt:
        print("Interrupted. Keep staging files; rerun the same command to resume the pinned download.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Asset setup stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("No registered/final asset is overwritten. Partial files are retained for inspection/resume.", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
