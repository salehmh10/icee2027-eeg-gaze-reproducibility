"""Independent, immutable contracts for the two manually invoked research routes.

Importing this module performs no work. No test-split entry point exists. Old
Part A/B files and artifacts are dependencies to read, never destinations.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'artifacts/research_routes_v1'
DATA_CONFIG = ROOT / 'configs/research_routes_data.json'
ROUTES = ('route1', 'route4')
FLAGS = {'test_arrays_accessed': False, 'test_evaluated': False}
STAGE_NAMES = {
    1: 'prepare', 2: 'baseline', 3: 'models', 4: 'controls',
    5: 'group_cv', 6: 'repeat_finalists', 7: 'summarize',
}
NEW_MODULES = ('common', 'data', 'training', 'workflow', 'diagnostics')
LEGACY_DEPENDENCIES = (
    'src/eeg_gaze/development_data.py', 'src/eeg_gaze/part_b_data.py',
    'src/eeg_gaze/part_b_models.py', 'src/eeg_gaze/regression_metrics.py',
    'src/eeg_gaze/training_state.py', 'src/eeg_gaze/data/io.py',
    'src/eeg_gaze/data/split_validation.py', 'src/eeg_gaze/data/clean_split.py',
    'src/eeg_gaze/data/deduplicate.py',
)
_DIGEST_CACHE = {}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    path = Path(path).resolve()
    before = path.stat()
    fingerprint = (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_ino)
    cached = _DIGEST_CACHE.get(path)
    if cached is not None and cached[0] == fingerprint:
        return cached[1]
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    after = path.stat()
    require(fingerprint == (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_ino),
            f'File changed while hashing: {path}')
    result = h.hexdigest()
    _DIGEST_CACHE[path] = (fingerprint, result)
    return result


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True, allow_nan=False).encode('ascii')).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def freeze_json(path, value):
    path = Path(path)
    if path.exists():
        require(read_json(path) == value, f'Frozen evidence differs; do not overwrite: {path}')
    else:
        write_json(path, value)


def config_path(route):
    require(route in ROUTES, 'Unknown research route')
    return ROOT / f'configs/research_{route}.json'


def route_dir(route):
    config_path(route)
    return BASE / route


def source_hashes(route):
    require(route in ROUTES, 'Unknown route source registry')
    names = [
        'configs/research_routes_data.json', f'configs/research_{route}.json',
        'requirements-research-routes.txt', f'src/eeg_gaze/research_{route}_models.py',
        'scripts/research_routes_preflight.py',
        f'provenance/research_routes/{route}_{"sources" if route == "route1" else "design"}.json',
        *[f'src/eeg_gaze/research_routes_{name}.py' for name in NEW_MODULES
          if name != 'diagnostics' or route == 'route4'],
        *[f'scripts/r{route[-1]}_{stage:02d}_{name}.py' for stage, name in STAGE_NAMES.items()],
        *LEGACY_DEPENDENCIES,
    ]
    if route == 'route1':
        names.extend(['scripts/c_00_to_c_02.ps1', 'scripts/research_routes_fetch_assets.py'])
    return {name: digest(ROOT / name) for name in names}


def snapshot_sources(destination, hashes):
    for relative, expected in hashes.items():
        source = ROOT / relative
        payload = source.read_bytes()
        require(hashlib.sha256(payload).hexdigest() == expected, 'Source changed during snapshot')
        target = Path(destination) / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)


def verify_a0_metadata():
    """Recheck independent certificates without decoding EEG or gaze fields."""
    from .development_data import _manifest_metadata, _REQUIRED_PROOFS
    data = read_json(DATA_CONFIG)
    split = (ROOT / data['split_dir']).resolve()
    cert_path = split / 'validation.json'
    require(digest(cert_path) == data['validation_sha256'], 'A0 certificate SHA256 changed')
    cert = read_json(cert_path)
    require(cert.get('status') == 'passed' and cert.get('accepted_for_training') is True
            and cert.get('require_unambiguous_subject_identity') is True,
            'A0 strict identity audit must have passed')
    require(cert.get('source_check', {}).get('source_values_verified') is True,
            'Independent source-value verification is required')
    require(cert['archive_sha256'] == data['archive_sha256'], 'Source archive binding changed')
    proofs = cert['input_artifact_sha256']
    require(_REQUIRED_PROOFS <= proofs.keys(), 'Required A0 proof omitted')
    for name, expected in proofs.items():
        require(Path(name).name == name and digest(split / name) == expected,
                f'A0 proof changed: {name}')
    audit = ROOT / 'src/eeg_gaze/data'
    require(digest(audit / 'split_validation.py') == cert['validator_code_sha256'],
            'A0 validator changed')
    require(set(cert['builder_code_sha256']) == {'clean_split.py', 'deduplicate.py'},
            'Unexpected A0 builder registry')
    for name, expected in cert['builder_code_sha256'].items():
        require(digest(audit / name) == expected, f'A0 builder changed: {name}')
    payload = (split / 'split_manifest.json').read_bytes()
    require(hashlib.sha256(payload).hexdigest() == proofs['split_manifest.json'],
            'A0 manifest changed while reading')
    policy, rows = _manifest_metadata(payload)
    require(policy['protocol_id'] == data['a0_protocol_id']
            and policy.get('require_unambiguous_subject_identity') is True,
            'Unsupported identity policy')
    require(policy['archive_sha256'] == data['archive_sha256']
            and Path(policy['archive_path']).resolve() == Path(data['archive_path']).resolve(),
            'Source path/hash differs from frozen A0')
    require(policy['exact_split_status'] == cert['exact_split_status'] == 'unverified',
            'Do not claim historical paper split recovery')
    require(policy['code_sha256'] == cert['builder_code_sha256']['clean_split.py']
            and policy['deduplication_code_sha256'] == cert['builder_code_sha256']['deduplicate.py'],
            'A0 builder provenance differs')
    for name, expected in policy['input_artifact_sha256'].items():
        require(proofs.get(name) == expected, 'Manifest/certificate proof disagreement')
    require([r['sample_index'] for r in rows] == list(range(len(rows)))
            and len(rows) == cert['archive_schema']['shape'][0], 'Noncanonical archive row coverage')
    selected = {}
    for role in ('train', 'validation'):
        part = [r for r in rows if r['split'] == role]
        require(len(part) == data[f'{role}_sample_count'] == cert['sample_counts'][role],
                f'Unexpected {role} sample count')
        require({r['subject_id'] for r in part} == set(data[f'{role}_subjects']),
                f'Unexpected {role} identities')
        for r in part:
            subject, component = r['subject_id'], r['component_id']
            require(r['status'] == 'retained' and r['candidate_subject_ids'] == [subject]
                    and policy['subject_to_split'][subject] == role
                    and policy['component_to_split'][component] == role
                    and subject in policy['subject_components'][component],
                    f'Unverified or ambiguous identity in {role}')
        selected[role] = part
    require(not {r['subject_id'] for r in selected['train']} &
            {r['subject_id'] for r in selected['validation']}, 'Development identities overlap')
    return data, cert, policy, selected


def partition(rows):
    indices = [r['sample_index'] for r in rows]
    subjects = [r['subject_id'] for r in rows]
    components = [r['component_id'] for r in rows]
    require(indices and indices == sorted(set(indices)), 'Invalid partition row order')
    return {'indices': indices, 'subject_ids': subjects, 'component_ids': components,
            'sample_count': len(indices), 'row_binding_sha256': canonical_hash([indices, subjects, components])}


def assign_folds(groups, counts, *, folds, seed):
    """Greedy component-balanced allocation, using row counts and IDs, never XY."""
    require(folds == 3 and len(groups) >= folds, 'Exactly three nonempty folds are registered')
    order = sorted(groups, key=lambda g: (-counts[g],
                   hashlib.sha256(f'{seed}:{g}'.encode('utf-8')).hexdigest(), g))
    assignments, sizes = [[] for _ in range(folds)], [0] * folds
    for group in order:
        target = min(range(folds), key=lambda i: (sizes[i], len(assignments[i]), i))
        assignments[target].append(group)
        sizes[target] += counts[group]
    require(all(assignments) and len(set().union(*map(set, assignments))) == len(groups),
            'CV fold coverage failed')
    return [sorted(values) for values in assignments]


def prepared_payload(route):
    config = read_json(config_path(route))
    require(config['route'] == route and config['reporting']['no_test'] is True,
            'Unsupported route configuration')
    data, certificate, policy, rows = verify_a0_metadata()
    train = rows['train']
    components = {r['component_id'] for r in train}
    groups = {g: sorted(policy['subject_components'][g]) for g in sorted(components)}
    require(all(set(s) <= set(data['train_subjects']) for s in groups.values())
            and sum(map(len, groups.values())) == len(data['train_subjects'])
            and set().union(*map(set, groups.values())) == set(data['train_subjects']),
            'Source components do not partition original train identities')
    inner = set(data['inner_validation_subjects'])
    require(inner < set(data['train_subjects'])
            and all(set(s) <= inner or not set(s) & inner for s in groups.values()),
            'Inner holdout divides a conservative source component')
    parts = {'train': partition(train), 'validation': partition(rows['validation']),
             'inner_fit': partition([r for r in train if r['subject_id'] not in inner]),
             'inner_validation': partition([r for r in train if r['subject_id'] in inner])}
    counts = {g: sum(r['component_id'] == g for r in train) for g in groups}
    folds = assign_folds(groups, counts, folds=data['cv_folds'], seed=data['cv_assignment_seed'])
    for index, heldout in enumerate(folds):
        parts[f'cv_{index}_fit'] = partition([r for r in train if r['component_id'] not in heldout])
        parts[f'cv_{index}_validation'] = partition([r for r in train if r['component_id'] in heldout])
    for left, right in [('train', 'validation'), ('inner_fit', 'inner_validation'),
                        *[(f'cv_{f}_fit', f'cv_{f}_validation') for f in range(3)]]:
        for key in ('indices', 'subject_ids', 'component_ids'):
            require(not set(parts[left][key]) & set(parts[right][key]), f'{key} overlap in {left}/{right}')
    route1_binding = None
    if route == 'route4':
        # Route 4 cannot be prepared or trained ahead of the completed route 1.
        from .research_routes_workflow import verify_route_completion
        verify_route_completion('route1')
        route1_binding = digest(route_dir('route1') / 'summary.json')
    return {'schema_version': 1, 'status': 'prepared', 'route': route,
            'protocol_id': config['protocol_id'], 'data': data,
            'config_sha256': digest(config_path(route)), 'data_config_sha256': digest(DATA_CONFIG),
            'code_sha256': source_hashes(route), 'a0_proof_sha256': certificate['input_artifact_sha256'],
            'source_components': groups, 'fold_validation_components': folds,
            'partitions': parts, 'route1_summary_sha256': route1_binding,
            'raw_eeg_decoded': False, 'target_arrays_decoded': False,
            'archive_hash_recomputed_here': False, **FLAGS}


def prepare(route):
    result = prepared_payload(route)
    freeze_json(route_dir(route) / 'prepared.json', result)
    return result


def load_prepared(route):
    path = route_dir(route) / 'prepared.json'
    require(path.is_file(), f'Run r{route[-1]}_01_prepare.py manually first')
    value = read_json(path)
    require(value == prepared_payload(route), 'Frozen route preparation/code/data/gate changed')
    return value


def register_assets(revision):
    require(re.fullmatch(r'[0-9a-fA-F]{40}', revision or '') is not None,
            'Record the actual 40-character upstream commit of your local weights')
    config = read_json(config_path('route1'))
    folder = (ROOT / config['asset_dir']).resolve()
    files = ('config.json', 'model.safetensors')
    require(all((folder / name).is_file() for name in files),
            f'No download is performed. Supply config.json and model.safetensors in {folder}')
    model_config = read_json(folder / 'config.json')
    expected = {'model_type': 'vit', 'hidden_size': 768, 'num_hidden_layers': 12,
                'num_attention_heads': 12, 'intermediate_size': 3072,
                'num_channels': 3, 'image_size': 224, 'patch_size': 16}
    require(all(model_config.get(k) == v for k, v in expected.items()), 'Expected original ViT-Base configuration')
    result = {'repository': config['asset_repository'], 'upstream_revision': revision.lower(),
              'directory': str(folder), 'files': {name: digest(folder / name) for name in files},
              'origin_note': 'Local files supplied by user; content bound by hashes, not downloaded by this workflow.'}
    provenance_path = folder / 'download_provenance.json'
    if provenance_path.is_file():
        origin = read_json(provenance_path)
        require(origin.get('status') == 'verified'
                and origin.get('repository') == result['repository']
                and origin.get('upstream_revision') == result['upstream_revision']
                and Path(origin['directory']).resolve() == folder
                and origin.get('files') == result['files'],
                'Downloaded assets do not match pinned local provenance')
        result['download_provenance_sha256'] = digest(provenance_path)
        result['origin_note'] = 'Fetched by the separately invoked manual C0 helper; training uses verified local files only.'
    freeze_json(route_dir('route1') / 'assets.json', result)
    return result


def verified_assets(route, spec):
    if route != 'route1' or not spec.get('pretrained', False):
        return None, None
    path = route_dir('route1') / 'assets.json'
    require(path.exists(), 'Register local pretrained weights in R1 stage 1 before pretrained runs')
    record = read_json(path)
    config = read_json(config_path('route1'))
    folder = (ROOT / config['asset_dir']).resolve()
    require(record['directory'] == str(folder) and record['repository'] == config['asset_repository']
            and set(record['files']) == {'config.json', 'model.safetensors'}, 'Unexpected local asset registry')
    for name, expected in record['files'].items():
        require(digest(folder / name) == expected, f'Pretrained asset changed: {name}')
    if 'download_provenance_sha256' in record:
        require(digest(folder / 'download_provenance.json') == record['download_provenance_sha256'],
                'Pinned asset download provenance changed')
    return folder, digest(path)


def partition_names(profile, fold=None):
    if profile in ('paper', 'screen'):
        require(fold is None, 'Inner runs do not take a fold')
        return 'inner_fit', 'inner_validation'
    if profile == 'full':
        require(fold is None, 'Full development runs do not take a fold')
        return 'train', 'validation'
    require(profile == 'cv' and isinstance(fold, int) and not isinstance(fold, bool)
            and fold in range(3), 'Only registered development profiles and folds are allowed')
    return f'cv_{fold}_fit', f'cv_{fold}_validation'


def run_dir(route, profile, experiment, seed, fold=None):
    config = read_json(config_path(route))
    require(profile in config['profiles'] and experiment in config['experiments']
            and seed in config['profiles'][profile]['seeds'], 'Unregistered run identity')
    partition_names(profile, fold)
    path = route_dir(route) / 'runs' / profile
    if profile == 'cv':
        path = path / f'fold_{fold}'
    return path / experiment / f'seed_{seed}'


def verify_run(route, profile, experiment, seed, fold=None):
    directory = run_dir(route, profile, experiment, seed, fold)
    record = read_json(directory / 'run.json')
    identity = {'route': route, 'profile': profile, 'experiment': experiment, 'seed': seed, 'fold': fold}
    require(all(record.get(k) == v for k, v in identity.items()) and record.get('status') == 'completed',
            f'Run is incomplete or misplaced: {directory}')
    require(all(record.get(k) is False for k in FLAGS), 'Run violates sealed-test policy')
    binding = record['binding']
    require(all(binding.get(k) == v for k, v in identity.items()), 'Checkpoint run identity differs')
    config = read_json(config_path(route))
    prepared = read_json(route_dir(route) / 'prepared.json')
    train_name, val_name = partition_names(profile, fold)
    expected_settings = {**config['training'], **config['profiles'][profile]}
    require(record['settings'] == binding['settings'] == expected_settings, 'Training settings changed')
    require(record['environment'] == binding['environment']
            and record['environment']['amp'] == expected_settings['amp'], 'Environment binding differs')
    require(binding['fit_partition_sha256'] == prepared['partitions'][train_name]['row_binding_sha256']
            and binding['validation_partition_sha256'] == prepared['partitions'][val_name]['row_binding_sha256'],
            'Run partitions differ from preparation')
    require(record['train_samples'] == prepared['partitions'][train_name]['sample_count']
            and record['validation_samples'] == prepared['partitions'][val_name]['sample_count'],
            'Run sample counts differ from preparation')
    require(binding['code_sha256'] == source_hashes(route)
            and binding['config_sha256'] == digest(config_path(route))
            and binding['prepared_sha256'] == digest(route_dir(route) / 'prepared.json'),
            f'Run provenance changed: {directory}')
    for kind in ('best', 'last'):
        require(digest(directory / f'{kind}.pt') == record[f'{kind}_checkpoint_sha256'],
                f'Checkpoint bytes changed: {directory}/{kind}.pt')
    require(digest(directory / 'transform.json') == binding['transform_sha256'], 'Transform changed')
    _, asset_hash = verified_assets(route, read_json(config_path(route))['experiments'][experiment])
    require(binding['assets_sha256'] == asset_hash, 'Run asset binding changed')
    history, epoch = record['history'], record['last_complete_epoch']
    require(1 <= epoch <= expected_settings['max_epochs']
            and [r['epoch'] for r in history] == list(range(1, epoch + 1)),
            'Incomplete epoch history')
    best = record['best_epoch']
    require(1 <= best <= epoch and history[best - 1]['validation_metrics'] == record['best_validation_metrics'],
            'Best-checkpoint metrics do not match history')
    require(math.isfinite(record['best_validation_metrics']['mse_px2']), 'Nonfinite selection score')
    running_best, stale, first_best = math.inf, 0, None
    for row in history:
        metrics = row['validation_metrics']
        value = metrics['mse_px2']
        require(math.isfinite(value) and value >= 0 and math.isfinite(row['train_mse_px2'])
                and row['training_samples_seen'] == record['train_samples']
                and metrics['sample_count'] == record['validation_samples'], 'Invalid epoch evidence')
        require(math.isclose(metrics['coordinate_rmse_mm'], math.sqrt(value) / 2, rel_tol=1e-10, abs_tol=1e-10),
                'Displayed RMSE does not match coordinate MSE')
        if value < running_best:
            running_best, stale, first_best = value, 0, row['epoch']
        else:
            stale += 1
        patience = expected_settings['patience']
        require(not (patience is not None and stale >= patience and row['epoch'] < epoch),
                'Run continued past registered early stopping')
    require(first_best == best and running_best == record['best_validation_mse']
            and record['stale_epochs'] == stale, 'Best epoch/stopping counters disagree with history')
    require(record['last_epoch_validation_metrics'] == history[-1]['validation_metrics'],
            'Last epoch metrics differ')
    require(epoch == expected_settings['max_epochs']
            or (expected_settings['patience'] is not None and stale >= expected_settings['patience']),
            'Run is marked completed before its stopping rule')
    return record


def record_binding(directory):
    directory = Path(directory)
    return {'path': directory.relative_to(ROOT).as_posix(),
            **{f'{name}_sha256': digest(directory / name) for name in ('run.json', 'best.pt', 'last.pt')}}


@contextmanager
def exclusive_run():
    """OS locks release on Ctrl+C; also respect the active legacy B CUDA lock."""
    from contextlib import ExitStack

    @contextmanager
    def hold(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a+b') as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as exc:
                    raise RuntimeError('Another research/Part B command is running; wait for it to finish.') from exc
                try:
                    yield
                finally:
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    yield
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    with ExitStack() as stack:
        stack.enter_context(hold(ROOT / 'artifacts/part_b_development/manual_gpu.lock'))
        stack.enter_context(hold(BASE / 'manual_run.lock'))
        yield
