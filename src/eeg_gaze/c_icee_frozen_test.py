"""Immutable ICEE roster and explicit, resumable inference. Never trains a model.

Preparation/check/restore/benchmark do not open test arrays. Only ``run`` releases
the fixed 140 evaluations, after ALL weights and provenance pass verification.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
import time

OUTPUT = Path('artifacts/c_icee_frozen_test_v1')
PROTOCOL = 'c_icee_frozen_test_v1_20261207'
PREDICTORS = ('pyramidal_cnn', 'sf_raw', 'tcnet_no_tcn', 'population_readout')
SEEDS = (11, 22, 33)
MAIN_ARMS = ('real_only_r100', 'synthetic_g8_memory_epoch032',
             'real_only_r10', 'mixed_r10_g8_memory_epoch032',
             'real_only_r20', 'mixed_r20_g8_memory_epoch032',
             'real_only_r30', 'mixed_r30_g8_memory_epoch032', 'real_only_r50',
             'g8_memory_epoch032_head5_to_real', 'real_head5_to_real')
SUPPLEMENTAL_ARMS = ('real_plus_g8_memory_epoch032', 'mixed_r50_g8_memory_epoch032')
SUBJECTS = ('EP88', 'EP93', 'EP94', 'EP97')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def environment_versions():
    return {'python': sys.version.split()[0], **{name: version(name) for name in
            ('numpy', 'torch', 'transformers')}}


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def digest(path):
    path = Path(path)
    before = path.stat()
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    after = path.stat()
    require((before.st_size, before.st_mtime_ns, before.st_ctime_ns) ==
            (after.st_size, after.st_mtime_ns, after.st_ctime_ns), f'File changed while hashing: {path}')
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload, *, exclusive=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if exclusive:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        return
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def local_path(root, relative):
    path = (Path(root) / relative).resolve()
    require(path.is_relative_to(Path(root).resolve()), f'Path outside project: {relative}')
    return path


@contextmanager
def queue_lock(out):
    """OS lock releases on process death; a stale file cannot block resumption."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'run.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError('Another ICEE preparation/evaluation is active') from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def validate_roster(jobs):
    expected = {('main', p, a, s) for p in PREDICTORS for a in MAIN_ARMS for s in SEEDS}
    expected |= {('supplemental', p, a, 11) for p in PREDICTORS for a in SUPPLEMENTAL_ARMS}
    supplied = [(j['group'], j['predictor'], j['arm'], j['seed']) for j in jobs]
    require(len(jobs) == 140 and len(set(supplied)) == 140 and set(supplied) == expected,
            'Roster must be exactly 132 main plus 8 seed-11 supplemental evaluations')
    require(len({j['job_id'] for j in jobs}) == 140, 'Duplicate job identity')
    for job in jobs:
        policy = 'last' if job['predictor'] == 'pyramidal_cnn' else 'best'
        require(job['checkpoint_policy'] == policy, 'Checkpoint selection policy changed')
        require(isinstance(job['seed'], int) and not isinstance(job['seed'], bool), 'Invalid seed')
        require(job['selected_epoch'] >= 1, 'Missing selected epoch')
        value = job.get('checkpoint_sha256', job.get('expected_checkpoint_sha256', ''))
        require(isinstance(value, str) and len(value) == 64
                and all(c in '0123456789abcdef' for c in value), 'Missing frozen checkpoint hash')
        require(all(c.isalnum() or c in '_-.' for c in job['job_id']), 'Unsafe job ID')


def _source_files(root):
    """Bind inference implementations without freezing unrelated training changes."""
    files = [
        'scripts/c_74_icee_frozen_test.py',
        'src/eeg_gaze/c_icee_frozen_test.py', 'src/eeg_gaze/c_icee_test_sources.py',
        'src/eeg_gaze/c_icee_test_inference.py', 'src/eeg_gaze/development_data.py',
        'src/eeg_gaze/data/io.py',
        'src/eeg_gaze/paper_cnns.py', 'src/eeg_gaze/part_b_models.py',
        'src/eeg_gaze/research_route1_models.py', 'src/eeg_gaze/research_route4_models.py',
        'src/eeg_gaze/research_final_data.py', 'src/eeg_gaze/regression_metrics.py',
        'src/eeg_gaze/research_ensemble_scoring.py',
        'configs/part_a_protocol.json', 'configs/part_a_cnn_models.json',
        'configs/c_replication84_v1.json', 'configs/c_full_augmentation_utility_v1.json',
    ]
    return {p: digest(root / p) for p in files}


def _data_contract(root):
    old_path = root / 'artifacts/research_final_test_v2/prepared.json'
    old = read_json(old_path)
    data = {key: old['data'][key] for key in
            ('archive_path', 'archive_sha256', 'split_dir', 'validation_sha256')}
    split = local_path(root, data['split_dir'])
    certificate = read_json(split / 'validation.json')
    require(digest(split / 'validation.json') == data['validation_sha256'], 'Split certificate differs')
    require(certificate['sample_counts']['test'] == 2779, 'Test size differs')
    paths = {str((split / n).relative_to(root)).replace('\\', '/'): h
             for n, h in certificate['input_artifact_sha256'].items()}
    paths[str((split / 'validation.json').relative_to(root)).replace('\\', '/')] = data['validation_sha256']
    # Opaque byte checks only: split metadata may embed coordinates; do not decode it here.
    for name, expected in paths.items():
        require(digest(root / name) == expected, f'Data metadata changed: {name}')
    return data, paths, {str(old_path.relative_to(root)).replace('\\', '/'): digest(old_path)}


def freeze(root):
    root = Path(root).resolve()
    out = root / OUTPUT
    with queue_lock(out):
        path = out / 'frozen_manifest.json'
        if path.exists():
            return check(root)
        from .c_icee_test_sources import build_registry
        registry = build_registry(root)
        jobs = []
        for original in registry['jobs']:
            job = original.copy()
            job['checkpoint_sha256'] = job.pop('expected_checkpoint_sha256')
            job['report_path'] = job.pop('source_report_path')
            job['report_sha256'] = job.pop('source_report_sha256')
            job.pop('checkpoint_exists', None)
            job['job_id'] = f"{job['predictor']}__{job['arm']}__seed_{job['seed']}"
            jobs.append(job)
        order = {a: i for i, a in enumerate(MAIN_ARMS + SUPPLEMENTAL_ARMS)}
        jobs.sort(key=lambda j: (order[j['arm']], PREDICTORS.index(j['predictor']), j['seed']))
        validate_roster(jobs)
        verification = []
        for i, job in enumerate(jobs, 1):
            weight = local_path(root, job['checkpoint_path'])
            present = weight.is_file()
            if present:
                print(f"Freeze {i}/140: {job['job_id']}", flush=True)
                require(digest(weight) == job['checkpoint_sha256'],
                        f"Checkpoint differs from selected source: {job['job_id']}")
            verification.append({'job_id': job['job_id'], 'local_hash_verified': present})
        data, data_files, provenance = _data_contract(root)
        provenance.update(registry['metadata_sha256'])
        manifest = {
            'schema_version': 1, 'protocol_id': PROTOCOL, 'frozen_at_utc': now(),
            'test_arrays_accessed': False, 'test_evaluated': False,
            'training_performed': False, 'calibration_performed': False,
            'config': {'expected_counts': {'train': 13793, 'validation': 3009, 'test': 2779},
                       'test_subjects': list(SUBJECTS), 'pixels_per_mm': 2.0,
                       'metric': 'coordinate_rmse_mm', 'seed_sd_ddof': 1,
                       'seed_policy': 'three separate estimators; no prediction ensemble',
                       'checkpoint_policy': {'pyramidal_cnn': 'last', 'others': 'best'},
                       'batch_policy': {'pyramidal_cnn': 64, 'sf_raw': 64,
                                        'tcnet_no_tcn': 8, 'population_readout': 8},
                       'primary_count': 132, 'supplemental_count': 8},
            'generator': {'bank': 'g8_memory_epoch032', 'version': 'G8 v2 memory',
                          'rows': 13793, 'sampler': 'Euler', 'steps': 100},
            'scope_note': 'Only approved ICEE arms. No fitting, calibration, clipping or test-driven selection.',
            'previous_test_use': 'This same held-out split was previously evaluated in A/B; '
                                 'it is not a never-observed holdout. This new C roster is frozen before C test evaluation.',
            'data': data, 'data_metadata_sha256': data_files,
            'environment_versions': environment_versions(),
            'source_sha256': _source_files(root), 'provenance_sha256': provenance,
            'jobs': jobs,
        }
        manifest['signature'] = canonical_hash(manifest)
        write_json(path, manifest, exclusive=True)
        write_json(out / 'freeze_verification.json', {
            'frozen_manifest_sha256': digest(path), 'verified_at_utc': now(),
            'weights': verification, 'test_arrays_accessed': False, 'test_evaluated': False})
        return check(root, verify_weights=False)


def load_manifest(root):
    path = Path(root) / OUTPUT / 'frozen_manifest.json'
    manifest = read_json(path)
    payload = {k: v for k, v in manifest.items() if k != 'signature'}
    require(canonical_hash(payload) == manifest['signature'], 'Frozen manifest signature differs')
    require(manifest['protocol_id'] == PROTOCOL and manifest['test_evaluated'] is False,
            'Unexpected protocol or post-test selection')
    validate_roster(manifest['jobs'])
    require(manifest['config']['test_subjects'] == list(SUBJECTS)
            and manifest['config']['expected_counts']['test'] == 2779
            and manifest['config']['pixels_per_mm'] == 2.0, 'Frozen evaluation contract differs')
    return manifest


def check(root, *, verify_weights=True):
    """Verify bytes/metadata only. Never import the test loader or open arrays."""
    root = Path(root).resolve()
    manifest = load_manifest(root)
    require(manifest['environment_versions'] == environment_versions(),
            'Frozen Python/library versions changed')
    for group in ('source_sha256', 'data_metadata_sha256', 'provenance_sha256'):
        for relative, expected in manifest[group].items():
            require(digest(local_path(root, relative)) == expected, f'Frozen source changed: {relative}')
    missing = []
    total_bytes = 0
    for i, job in enumerate(manifest['jobs'], 1):
        require(digest(local_path(root, job['report_path'])) == job['report_sha256'],
                f"Source report changed: {job['job_id']}")
        path = local_path(root, job['checkpoint_path'])
        if not path.is_file():
            missing.append({'job_id': job['job_id'], 'checkpoint_path': job['checkpoint_path'],
                            'checkpoint_sha256': job['checkpoint_sha256'],
                            'archive_candidates': job.get('archive_candidates', [])})
        else:
            total_bytes += path.stat().st_size
            if verify_weights:
                if i == 1 or i % 10 == 0:
                    print(f'Verify frozen weights: {i}/140', flush=True)
                require(digest(path) == job['checkpoint_sha256'], f"Frozen weight changed: {job['job_id']}")
    archive_exists = Path(manifest['data']['archive_path']).is_file()
    result = {'status': 'ready' if not missing and archive_exists else 'waiting_for_files',
              'total_evaluations': 140, 'main': 132, 'supplemental_seed11': 8,
              'available_weights': 140 - len(missing), 'missing_weights': missing,
              'available_checkpoint_gib': total_bytes / 1024**3,
              'raw_archive_exists': archive_exists, 'checkpoint_hashes_checked': verify_weights,
              'test_arrays_accessed': False, 'test_evaluated': False,
              'frozen_manifest_sha256': digest(root / OUTPUT / 'frozen_manifest.json')}
    write_json(root / OUTPUT / 'preflight.json', result)
    return result


def restore(root, archive_root):
    """Copy only missing, exact hash-bound files; never change/delete archived files."""
    root, archive_root = Path(root).resolve(), Path(archive_root).resolve()
    require(archive_root.is_dir(), 'Archive root is unavailable')
    out = root / OUTPUT
    with queue_lock(out):
        manifest = load_manifest(root)
        restored = []
        for job in manifest['jobs']:
            destination = local_path(root, job['checkpoint_path'])
            if destination.exists():
                require(digest(destination) == job['checkpoint_sha256'], 'Existing checkpoint differs; not overwritten')
                continue
            relative = Path(job['checkpoint_path'])
            candidates = [archive_root / relative]
            candidates += [archive_root / name / relative for name in (
                'eeg-gaze-conditioned-diffusion_PART3', 'eeg-gaze-conditioned-diffusion_PART2',
                'eeg-gaze-conditioned-diffusion')]
            source = next((p for p in candidates if p.is_file()
                           and p.resolve().is_relative_to(archive_root)), None)
            if source is None:
                continue
            require(digest(source) == job['checkpoint_sha256'], f'Archive checksum differs: {source}')
            require(shutil.disk_usage(root).free > source.stat().st_size + 1024**3,
                    'Insufficient space to restore checkpoint with 1 GiB margin')
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + '.icee_restore.tmp')
            shutil.copyfile(source, temporary)
            require(digest(temporary) == job['checkpoint_sha256'], 'Restored copy checksum differs')
            os.replace(temporary, destination)
            restored.append(job['job_id'])
            print(f"RESTORED exact frozen weight: {job['job_id']}", flush=True)
        write_json(out / 'restored_weights.json', {'restored': restored, 'at_utc': now()})
        return check(root)


def completed_record(root, out, job, manifest_hash):
    path = out / 'runs' / job['job_id'] / 'record.json'
    if not path.exists():
        return None
    record = read_json(path)
    require(record['status'] == 'completed' and record['job_sha256'] == canonical_hash(job)
            and record['job'] == job and record['frozen_manifest_sha256'] == manifest_hash,
            'Completed record binding changed')
    require(canonical_hash({k: v for k, v in record.items() if k != 'record_sha256'})
            == record.get('record_sha256'), 'Completed record contents changed')
    prediction = path.parent / 'predictions.npz'
    require(digest(prediction) == record['prediction_sha256'], 'Completed prediction changed')
    return record


def build_summary(records):
    grouped = defaultdict(list)
    for row in records:
        job = row['job']
        grouped[(job['group'], job['predictor'], job['arm'])].append(row)
    output = {'main': [], 'supplemental': [], 'metric': 'coordinate_rmse_mm',
              'evaluation_set': '2779 real test windows; EP88 EP93 EP94 EP97',
              'calibration_performed': False, 'sd_ddof': 1}
    for group, predictor, arm in grouped:
        values = grouped[(group, predictor, arm)]
        seeds = sorted(v['job']['seed'] for v in values)
        require(seeds == ([11, 22, 33] if group == 'main' else [11]),
                f'Incomplete or duplicate seeds for {predictor}/{arm}')
        scores = [v['metrics']['coordinate_rmse_mm'] for v in values]
        require(all(math.isfinite(x) for x in scores), 'Nonfinite metric')
        subjects = sorted(values[0]['metrics']['per_subject'])
        require(all(sorted(v['metrics']['per_subject']) == subjects for v in values),
                'Per-subject identities differ across seeds')
        result = {'predictor': predictor, 'arm': arm, 'seeds': seeds, 'n_seeds': len(seeds),
                  'coordinate_rmse_mm_mean': statistics.mean(scores),
                  'coordinate_rmse_mm_sd': statistics.stdev(scores) if len(scores) > 1 else None,
                  'per_seed': {str(v['job']['seed']): v['metrics']['coordinate_rmse_mm'] for v in values},
                  'per_subject': {}}
        for subject in subjects:
            scores_s = [v['metrics']['per_subject'][subject]['coordinate_rmse_mm'] for v in values]
            result['per_subject'][subject] = {
                'coordinate_rmse_mm_mean': statistics.mean(scores_s),
                'coordinate_rmse_mm_sd': statistics.stdev(scores_s) if len(scores_s) > 1 else None}
        output[group].append(result)
    return output


def summarize(root):
    root = Path(root).resolve()
    manifest = load_manifest(root)
    out = root / OUTPUT
    manifest_hash = digest(out / 'frozen_manifest.json')
    records = [completed_record(root, out, j, manifest_hash) for j in manifest['jobs']]
    require(all(r is not None for r in records), 'All 140 evaluations must finish before final summary')
    summary = build_summary(records)
    require(len(summary['main']) == 44 and len(summary['supplemental']) == 8, 'Summary roster differs')
    summary.update(status='completed', frozen_manifest_sha256=manifest_hash,
                   completed_evaluations=140, test_evaluated=True, training_performed=False)
    write_json(out / 'summary.json', summary)
    lines = ['# Frozen ICEE test results', '',
             'Coordinate RMSE (mm), 2779 real test windows; no calibration.',
             'Main rows: mean ± sample SD over seeds 11, 22, 33. No seed ensembles.', '',
             '| Predictor | Arm | RMSE (mm) | EP88 | EP93 | EP94 | EP97 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for group in ('main', 'supplemental'):
        if group == 'supplemental':
            lines += ['', 'Supplemental: seed 11 only.', '', lines[6], lines[7]]
        for row in summary[group]:
            text = f"{row['coordinate_rmse_mm_mean']:.3f}"
            if row['n_seeds'] > 1:
                text += f" ± {row['coordinate_rmse_mm_sd']:.3f}"
            cells = [row['predictor'], row['arm'], text]
            cells += [f"{row['per_subject'][s]['coordinate_rmse_mm_mean']:.3f}" for s in SUBJECTS]
            lines.append('| ' + ' | '.join(cells) + ' |')
    (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def run(root):
    root = Path(root).resolve()
    out = root / OUTPUT
    with queue_lock(out):
        preflight = check(root)
        require(preflight['status'] == 'ready',
                f"Test NOT opened: {len(preflight['missing_weights'])} frozen weights unavailable. "
                'Restore them from the archive; no models will be retrained or substituted.')
        manifest = load_manifest(root)
        manifest_hash = digest(out / 'frozen_manifest.json')
        previous = [completed_record(root, out, j, manifest_hash) for j in manifest['jobs']]
        if all(r is not None for r in previous):
            print('All 140 frozen evaluations complete. No test inference restarted.', flush=True)
            return summarize(root)
        import numpy as np
        import torch
        require(torch.cuda.is_available(), 'CUDA unavailable; no silent CPU fallback')
        require(shutil.disk_usage(root).free >= 1024**3, 'Need 1 GiB free for outputs')
        from .c_icee_test_inference import load_test, infer_job
        from .research_ensemble_scoring import score_prediction
        release_path = out / 'test_release.json'
        release = {'authorization': 'explicit_user_icee_test_run',
                   'frozen_manifest_sha256': manifest_hash, 'test_for_selection': False}
        if release_path.exists():
            require(read_json(release_path) == release, 'Test release binding differs')
        else:
            write_json(release_path, release, exclusive=True)
        data = load_test(root, manifest, release)
        try:
            subjects = np.asarray(data.subject_ids, dtype=str)
            indices = np.asarray(data.indices, dtype=np.int64)
            targets = np.stack([data.target_xy(i, dtype=np.float32) for i in range(len(data))])
            require(len(data) == 2779 and sorted(set(subjects)) == list(SUBJECTS), 'Test identity differs')
            alignment = canonical_hash({'indices': indices.tolist(), 'subjects': subjects.tolist(),
                                        'targets': targets.tolist()})
            for i, (job, cached) in enumerate(zip(manifest['jobs'], previous), 1):
                if cached is not None:
                    require(cached['alignment_sha256'] == alignment, 'Cached test alignment differs')
                    print(f"[{i}/140] SKIP verified {job['job_id']}", flush=True)
                    continue
                # Recheck immediately before loading to catch changes during a long queue.
                require(digest(local_path(root, job['checkpoint_path'])) == job['checkpoint_sha256'],
                        'Frozen checkpoint changed during queue')
                print(f"[{i}/140] PREDICT {job['job_id']}", flush=True)
                prediction, elapsed = infer_job(root, job, data, device='cuda')
                metrics = score_prediction(prediction, targets, subjects.tolist(), pixels_per_mm=2.0)
                destination = out / 'runs' / job['job_id']
                destination.mkdir(parents=True, exist_ok=True)
                array_path = destination / 'predictions.npz'
                temporary = array_path.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, predicted_xy=prediction, targets_xy=targets,
                                        source_indices=indices, subject_ids=subjects)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, array_path)
                record = {'status': 'completed', 'job': job, 'job_sha256': canonical_hash(job),
                          'frozen_manifest_sha256': manifest_hash, 'alignment_sha256': alignment,
                          'prediction_sha256': digest(array_path), 'metrics': metrics,
                          'elapsed_seconds': elapsed, 'finished_at_utc': now(),
                          'training_performed': False, 'calibration_performed': False,
                          'environment_versions': environment_versions(),
                          'gpu': torch.cuda.get_device_name(),
                          'test_evaluated': True, 'test_arrays_accessed': True}
                record['record_sha256'] = canonical_hash(record)
                write_json(destination / 'record.json', record, exclusive=True)
                print(f"  test coordinate RMSE: {metrics['coordinate_rmse_mm']:.4f} mm; {elapsed:.1f} s", flush=True)
                write_json(out / 'progress.json', {'completed': i, 'total': 140,
                           'frozen_manifest_sha256': manifest_hash, 'last_job': job['job_id']})
        finally:
            data.close()
        return summarize(root)


def benchmark(root):
    """Same-shape synthetic noise only, four already trained models, no real EEG."""
    from .c_icee_test_inference import synthetic_benchmark
    manifest = load_manifest(root)
    results = []
    for predictor in PREDICTORS:
        job = next(j for j in manifest['jobs'] if j['predictor'] == predictor
                   and j['arm'] == 'real_only_r100' and j['seed'] == 11)
        results.append(synthetic_benchmark(root, job))
    result = {'benchmark': results, 'input': 'synthetic independent noise; no real EEG or labels',
              'test_arrays_accessed': False, 'test_evaluated': False, 'at_utc': now()}
    write_json(Path(root) / OUTPUT / 'benchmark.json', result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'check', 'restore', 'benchmark', 'run', 'summarize'))
    parser.add_argument('--archive-root', type=Path)
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if args.command == 'restore':
        parser.error('--archive-root is required for restore') if args.archive_root is None else None
        result = restore(root, args.archive_root)
    else:
        result = globals()[args.command](root)
    compact = {k: v for k, v in result.items() if k not in ('jobs', 'main', 'supplemental', 'missing_weights')}
    if 'missing_weights' in result:
        compact['missing_weight_count'] = len(result['missing_weights'])
        compact['missing_details'] = str(root / OUTPUT / 'preflight.json')
    print(json.dumps(compact, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
