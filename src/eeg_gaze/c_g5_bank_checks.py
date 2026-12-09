"""Check all G5 bank signals using the frozen full-bank quality protocol.

Reuse verified real feature caches; never regenerate signals or train a model.
Only the new banks are scanned. The old TRAIN reference is descriptive, not
an independent test of generalization. New files live in a versioned directory.
"""
from pathlib import Path
import platform
import shutil
import time

import numpy as np
import scipy

from . import c_synthetic_bank_evaluation as quality
from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _utc, _queue_lock
from .c_generator_validation import _cached_report
from .c_generator_data import load_generator_split, load_normalization
from .c_generator_training_data import _load_role_metadata
from .c_predictor_utility import _path, _conditions

BANK_ROOT = 'artifacts/c_synthetic_g5_banks_v1/n13793'
OLD_CHECKS = 'artifacts/c_synthetic_bank_evaluation_v1/n13793'
OUTPUT = 'artifacts/c_g5_bank_checks_v1'
PRODUCTION_SIGNATURE = '9eff8177c019ab671dd7748a792051a9c78a36405205e18bcbc2c1ef9855a59d'
BANKS = dict(g5_response74='g5_response_epoch_074_euler_100',
             g5_base82='g5_base_epoch_082_euler_100',
             g5_base40='g5_base_epoch_040_euler_100')
CODE = ('src/eeg_gaze/c_g5_bank_checks.py', 'scripts/c_18_check_g5_banks.py',
        'src/eeg_gaze/c_synthetic_bank_evaluation.py',
        'src/eeg_gaze/c_generator_validation_metrics.py',
        'src/eeg_gaze/c_generator_validation.py')


def binder(root, consumed):
    def bind(relative, expected=None):
        path = _path(root, relative)
        if relative not in consumed:
            before = path.stat()
            consumed[relative] = _sha(path)
            after = path.stat()
            _require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                     f'Input changed while hashing: {relative}')
        _require(expected is None or consumed[relative] == expected, f'Input changed: {relative}')
        return consumed[relative]
    return bind


def read_training_features(root, signature):
    """Read completed chunks without updating the old cache's progress file."""
    parts = {key: [] for key in quality.FEATURE_KEYS}
    sums = dict(correlation_sum=np.zeros((128, 128)),
                correlation_count=np.zeros((128, 128), dtype=np.int64))
    for start in range(0, 9656, 256):
        path = root / OLD_CHECKS / 'features/train' / f'chunk_{start:08d}.npz'
        meta = _read(path.with_suffix('.json'))
        _require(meta['identity'] == dict(signature=signature, role='train', start=start,
                                        end=min(start + 256, 9656)) and _sha(path) == meta['sha256'],
                 'Incomplete or changed real feature cache')
        with np.load(path, allow_pickle=False) as src:
            for key in parts:
                parts[key].append(src[key].copy())
            for key in sums:
                sums[key] += src[key]
    return dict(**{key: np.concatenate(value) for key, value in parts.items()}, **sums)


def preflight(root):
    root = Path(root).resolve()
    consumed = {}
    bind = binder(root, consumed)
    for rel in (BANK_ROOT, OLD_CHECKS):
        for name in ('manifest.json', 'summary.json'):
            bind(f'{rel}/{name}')
    manifest, done = (_read(root / BANK_ROOT / n) for n in ('manifest.json', 'summary.json'))
    generation = manifest['contract']
    _require(manifest['signature'] == done['signature'] == _signature(generation) == PRODUCTION_SIGNATURE
             and done['status'] == 'completed' and done['total_samples'] == 41379
             and done['samples_per_model'] == generation['samples_per_model'] == 13793
             and [b['candidate'] for b in done['banks']] == list(BANKS.values()),
             'Expected three completed, frozen G5 banks')
    print('Checking checksums of all three G5 banks...', flush=True)
    for rel, digest in done['artifact_sha256'].items():
        bind(f'{BANK_ROOT}/{rel}', digest)
    for rel, digest in generation['code_sha256'].items():
        bind(rel, digest)
    old_manifest = _read(root / OLD_CHECKS / 'manifest.json')
    old_done = _read(root / OLD_CHECKS / 'summary.json')
    old = old_manifest['contract']
    _require(old_manifest['signature'] == old_done['signature'] == _signature(old)
             and old_done['status'] == 'completed'
             and old['conditions_sha256'] == done['artifact_sha256']['conditions.npz'],
             'Real reference and new bank conditions differ')
    for rel, digest in old['code_sha256'].items():
        bind(rel, digest)
    for rel, digest in old['consumed_sha256'].items():
        if rel.startswith(quality.PREVIOUS + '/real_') or rel == quality.PREVIOUS + '/summary.json':
            bind(rel, digest)
    # Bind each cache metadata plus its independently recorded payload checksum.
    for path in sorted((root / OLD_CHECKS / 'features/train').glob('chunk_*.json')):
        bind(path.relative_to(root).as_posix())
        meta = _read(path)
        _require(meta['identity']['signature'] == old_manifest['signature'], 'Wrong real feature cache')
        bind(path.with_suffix('.npz').relative_to(root).as_posix(), meta['sha256'])
    spec = load_generator_split(root)
    norm = load_normalization(root, 'artifacts/c_generator_normalization_v1')
    roles, _ = _load_role_metadata(spec)
    conditions = _conditions(root / BANK_ROOT)
    quality.validate_conditions(conditions, spec, roles['train'], norm, 13793)
    for rel, digest in spec.input_sha256.items():
        bind(rel, digest)
    for name in ('normalization.json', 'manifest.json'):
        rel = 'artifacts/c_generator_normalization_v1/' + name
        bind(rel, generation['consumed_sha256'][rel])
    banks = []
    for (alias, name), result, selected in zip(BANKS.items(), done['banks'], generation['candidates']):
        saved, schema = (_read(root / BANK_ROOT / name / n) for n in ('result.json', 'bank.json'))
        identity = dict(signature=PRODUCTION_SIGNATURE, candidate=name,
            conditions_sha256=done['artifact_sha256']['conditions.npz'], checkpoint_sha256=selected['sha256'])
        _require(result == dict(candidate=name, **saved) and saved['status'] == 'completed'
                 and saved['identity'] == schema['identity'] == identity
                 and saved['shape'] == schema['shape'] == [13793, 128, 500]
                 and saved['dtype'] == schema['dtype'] == 'float32'
                 and saved['units'] == schema['units'] == 'original_archive_eeg_units'
                 and saved['eeg_sha256'] == done['artifact_sha256'][f'{name}/eeg.npy'],
                 'G5 bank identity, units, count or dtype differs')
        banks.append(dict(generator=alias, candidate=name, eeg_path=f'{BANK_ROOT}/{name}/eeg.npy',
                          eeg_sha256=saved['eeg_sha256']))
    for rel in CODE:
        bind(rel)
    return dict(schema_version=1, production_signature=PRODUCTION_SIGNATURE, bank_root=BANK_ROOT,
        banks=banks, conditions_sha256=done['artifact_sha256']['conditions.npz'],
        old_checks_signature=old_manifest['signature'], config=old['config'],
        reference_panel=old['reference_panel'], consumed_sha256=consumed,
        code_sha256={rel: consumed[rel] for rel in CODE},
        runtime=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__))


def run(root):
    from threadpoolctl import threadpool_limits
    root = Path(root).resolve()
    contract = preflight(root)
    signature = _signature(contract)
    output = root / OUTPUT
    with _queue_lock(output):
        path = output / 'manifest.json'
        expected = dict(signature=signature, contract=contract)
        if path.exists():
            _require(_read(path) == expected, 'Existing quality contract changed')
        else:
            _require(not any(p.name != 'queue.lock' for p in output.iterdir()), 'Unbound check output')
            atomic_json(path, expected)
        if (output / 'summary.json').exists():
            saved = _read(output / 'summary.json')
            _require(saved['signature'] == signature and saved['status'] == 'completed', 'Bad check summary')
            for rel, digest in saved['artifact_sha256'].items():
                _require(_sha(_path(output, rel)) == digest, f'Quality output changed: {rel}')
            print('G5 signal checks already complete; reused without extraction.', flush=True)
            return saved
        _require(shutil.disk_usage(output).free > 1024**3, 'Need 1 GiB free for feature caches')
        for rel in CODE:
            target = output / 'source_snapshot' / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copy2(root / rel, target)
            _require(_sha(target) == contract['code_sha256'][rel], 'Quality snapshot changed')
        began = time.monotonic()
        stamps = {rel: ((s := (root / rel).stat()).st_size, s.st_mtime_ns)
                  for rel in contract['consumed_sha256']}
        with threadpool_limits(limits=4):
            spec = load_generator_split(root)
            roles, _ = _load_role_metadata(spec)
            conditions = _conditions(root / BANK_ROOT)
            panel, config = contract['reference_panel'], contract['config']
            probe_rows = quality.choose_probe(conditions, panel, config['panel_seed'])
            previous_probe = _read(root / OLD_CHECKS / 'probe_selection.json')
            _require(probe_rows.tolist() == previous_probe['bank_rows'], 'Probe selection differs')
            components = dict(zip(panel['subject_indices'], panel['bootstrap_component_ids']))
            with np.load(root / quality.PREVIOUS / 'real_features.npz', allow_pickle=False) as src:
                real_probe = {k: src[k].copy() for k in src.files}
            with np.load(root / quality.PREVIOUS / 'real_panel.npz', allow_pickle=False) as src:
                real_gaze = src['xy'].copy()
            training = read_training_features(root, contract['old_checks_signature'])
            conditions['_train_subjects'] = np.array([spec.subject_to_index[s] for s in spec.train_subject_ids])
            conditions['_train_stimulus'] = roles['train'].stimulus_indices
            reports = []
            for entry in contract['banks']:
                name = entry['candidate']
                print(f'Evaluating {name}: 13793 samples; no training.', flush=True)
                def compute():
                    eeg = np.load(root / entry['eeg_path'], mmap_mode='r', allow_pickle=False)
                    try:
                        _require(eeg.shape == (13793, 128, 500) and eeg.dtype == np.float32, 'Invalid bank header')
                        def batches(start, end):
                            for a in range(start, end, config['feature_batch_size']):
                                b = min(a + config['feature_batch_size'], end)
                                yield eeg[a:b], conditions['xy_pixels'][a:b]
                        generated = quality.cached_features(output / 'features' / name, signature=signature,
                            role=name, count=13793, batch_reader=batches, weights=np.ones(13793, dtype=np.int64),
                            probe_rows=probe_rows, chunk_size=config['cache_chunk_size'])
                    finally:
                        eeg._mmap.close()
                    return dict(candidate=name, **quality.evaluate_bank(training, generated, conditions,
                        probe_rows, real_probe, real_gaze, panel, components, config))
                reports.append(_cached_report(output / name, 'report', dict(signature=signature, candidate=name), compute))
            reference = _read(root / OLD_CHECKS / 'summary.json')
            quality._write_reports(output, [*reference['candidates'], *reports],
                                   reference['reused_real_vs_real'], spec.subject_to_index)
        for rel, stamp in stamps.items():
            stat = (root / rel).stat()
            _require((stat.st_size, stat.st_mtime_ns) == stamp, f'Input changed: {rel}')
        issues = []
        for row in reports:
            checks = row['exact_duplicates_and_repeated_conditions']
            if checks['repeated_rows_beyond_first'] or checks['exact_train_hash_matches']:
                issues.append(row['candidate'] + ': exact duplicate or exact TRAIN match')
            if row['signal_integrity']['flat_channel_windows']:
                issues.append(row['candidate'] + ': flat channel windows')
        files = ['comparison.csv', 'per_subject.csv', 'report.md'] + [f'{n}/report.json' for n in BANKS.values()]
        saved = dict(status='completed', signature=signature, candidates=reports,
            integrity_passed=not issues, integrity_issues=issues, samples_checked=41379,
            real_reference_recomputed=False, training_steps=0, generated_samples=0,
            outer_validation_accessed=False, outer_test_accessed=False,
            elapsed_seconds=time.monotonic()-began, completed_at_utc=_utc(),
            artifact_sha256={rel: _sha(output / rel) for rel in files})
        atomic_json(output / 'summary.json', saved)
        print(f'G5 checks complete: integrity_passed={saved["integrity_passed"]}', flush=True)
        return saved
