"""Matched additional-epoch20 panels; frozen G7 DDIM250 and historical metrics.

No training, no test set, no production bank, no changes to frozen modules.
Two 500-case panels reuse exactly the original validation conditions and noise.
"""
from pathlib import Path
import shutil
import time
import numpy as np

from . import c_generator_g7_sampling as sampling
from . import c_generator_g7_finetune as finetune
from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_g7_evaluation import evaluate
from .c_generator_g6_validation import write_comparison, COLUMNS
from .c_generator_g5_validation import _metric_values
from .c_synthetic_banks import write_bank, original_units, _array_sha

OUTPUT = 'artifacts/c_generator_g7_finetune_validation_v1'
CODE = tuple(dict.fromkeys((*sampling.CODE, *finetune.CODE,
    'scripts/c_34_validate_g7_finetunes.py',
    'src/eeg_gaze/c_generator_g7_finetune_validation.py')))
CHECKPOINT = 'milestone_epoch_020.pt'
BASE_PANEL = 'artifacts/c_generator_g7_sampling_v1/validation/best_denoising'


def preflight(root):
    """Hash/provenance checks only; no model, inference or raw archive decoding."""
    root = Path(root).resolve()
    _require((root / finetune.OUTPUT / 'summary.json').is_file(),
             'Complete both G7 fine-tunes before sampling')
    base = sampling.preflight(root)
    config, binding = finetune._prepare(root)
    manifest = _read(root / finetune.OUTPUT / 'manifest.json')
    trained, signature = manifest['contract'], manifest['signature']
    _require(_signature(trained) == signature and
             {k: trained[k] for k in binding} == binding, 'Fine-tune provenance changed')
    for path, digest in trained['code_sha256'].items():
        _require(_sha(root / finetune.OUTPUT / 'source_snapshot' / path) == digest,
                 'Fine-tune source snapshot changed')
    done = _read(root / finetune.OUTPUT / 'summary.json')
    _require(done['status'] == 'completed' and done['signature'] == signature
             and [a['arm'] for a in done['arms']] == list(finetune.ARMS),
             'Both fine-tunes must be complete')
    consumed = dict(base['consumed_sha256'])
    bind = lambda path, expected=None: sampling._bind(root, consumed, path, expected)
    for name in ('manifest.json', 'summary.json'):
        bind(f'{finetune.OUTPUT}/{name}')
    base_done = _read(root / BASE_PANEL / 'summary.json')
    base_manifest = _read(root / BASE_PANEL / 'manifest.json')
    _require(_signature(base_manifest['contract']) == base_manifest['signature'] == base_done['signature']
             and base_done['status'] == 'completed'
             and base_manifest['contract']['expected_noise_sha256'] == base['expected_noise_sha256']
             and base_manifest['contract']['evaluation_reference'] == base['evaluation_reference']
             and base_manifest['contract']['checkpoint_sha256'] == finetune.BASE_SHA,
             'Original G7 comparison panel differs')
    for name in ('manifest.json', 'summary.json', 'comparison.json'):
        bind(f'{BASE_PANEL}/{name}', base_done['artifact_sha256'].get(name))
    candidates = []
    for arm, recorded in zip(finetune.ARMS, done['arms']):
        result_path = f'{finetune.OUTPUT}/{arm}/result.json'
        bind(result_path, done['artifact_sha256'][f'{arm}/result.json'])
        result = _read(root / result_path)
        _require(result == recorded and result['status'] == 'completed'
                 and result['signature'] == signature and result['arm'] == arm
                 and result['completed_epochs'] == 20 and result['optimizer_updates'] == 48280
                 and result['base_checkpoint_sha256'] == finetune.BASE_SHA,
                 'Unequal or incomplete fine-tune budget')
        path = f'{finetune.OUTPUT}/{arm}/{CHECKPOINT}'
        digest = bind(path, result['artifact_sha256'][CHECKPOINT])
        candidates.append(dict(base, arm=arm, training_signature=signature,
            checkpoint=path, checkpoint_sha256=digest, epoch=20, base_epoch=99,
            base_checkpoint_sha256=finetune.BASE_SHA,
            candidate=f'g7_{arm}_additional020_ddim250',
            checkpoint_selection='Prespecified matched additional epoch20 in both arms',
            epoch_interpretation='20 additional epochs after G7 epoch99'))
    codes = {p: _sha(root / p) for p in CODE}
    for c in candidates:
        c['consumed_sha256'] = dict(consumed)
        c['code_sha256'] = dict(codes)
    _require(len({c['checkpoint_sha256'] for c in candidates}) == 2, 'Duplicate branch checkpoints')
    required = 1024**3 + 2 * 500 * 128 * 500 * 4
    _require(shutil.disk_usage(root).free >= required, 'Need 1.24 GiB free for samples and evaluation')
    return dict(schema_version=1, output=OUTPUT, candidates=candidates,
        code_sha256=codes, consumed_sha256=consumed,
        estimate=sampling.estimate(base_done['bank']['generation_seconds'], 1000),
        rest_seconds=0, optimizer_updates=0, inner_test_accessed=False,
        outer_validation_accessed=False, outer_test_accessed=False,
        comparison_reference=f'{BASE_PANEL}/comparison.json')


def _verify(root, contract):
    for path, digest in {**contract['code_sha256'], **contract['consumed_sha256']}.items():
        _require(_sha(root / path) == digest, f'Frozen sampling input changed: {path}')


def _load_model(root, contract, subject_count, *, device='cuda'):
    import torch
    from .c_generator_g7_model import build_g7
    _require(_sha(root / contract['checkpoint']) == contract['checkpoint_sha256'], 'Checkpoint changed')
    saved = torch.load(root / contract['checkpoint'], map_location='cpu', weights_only=True)
    for key, expected in dict(signature=contract['training_signature'], arm=contract['arm'],
            epoch=20, base_epoch=99, base_checkpoint_sha256=finetune.BASE_SHA).items():
        _require(saved.get(key) == expected, f'Fine-tune checkpoint metadata differs: {key}')
    model = build_g7(subject_count, contract['training_contract']['architectures']['g7'])
    model.load_state_dict(saved['model'], strict=True)
    return model.to(device=device, dtype=torch.float32).eval()


def _generate(root, destination, contract, signature):
    import torch
    from .c_generator_pilot import _runtime_identity, cosine_alpha_bar
    from .c_generator_g4_validation import sample_ddim_batch
    from .c_generator_validation import _atomic_npz
    torch.set_num_threads(contract['training_contract']['config']['cpu_threads'])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    _require(torch.cuda.is_available(), 'CUDA required; no CPU fallback')
    _require(_runtime_identity('cuda') == contract['training_contract']['runtime'], 'G7 runtime changed')
    conditions, normalization = sampling._load_conditions(root, contract)
    labels, meta_path = destination / 'conditions.npz', destination / 'conditions.json'
    if meta_path.exists():
        meta = _read(meta_path)
        _require(meta['signature'] == signature and _sha(labels) == meta['sha256'], 'Conditions changed')
    else:
        _atomic_npz(labels, conditions)
        atomic_json(meta_path, dict(signature=signature, sha256=_sha(labels)))
    initial = torch.randn((500, 128, 500),
        generator=torch.Generator('cpu').manual_seed(20261111)).numpy()
    _require(_array_sha(initial) == contract['expected_noise_sha256'], 'Shared validation noise differs')
    model = schedule = None
    last_log = time.monotonic()

    def make_batch(start, end):
        nonlocal model, schedule
        if model is None:
            model = _load_model(root, contract, len(normalization['subject_to_index']))
            schedule = cosine_alpha_bar('cuda')
        noise = initial[start:end]
        torch.cuda.synchronize()
        began = time.monotonic()
        generated = sample_ddim_batch(model, alpha_bar=schedule, initial=noise,
            gaze=conditions['xy_normalized'][start:end], subjects=conditions['subject_index'][start:end],
            device='cuda', sampling_steps=250)
        torch.cuda.synchronize()
        return original_units(generated, normalization), time.monotonic() - began, _array_sha(noise)

    def progress(done, cached, fresh_rows, fresh_seconds):
        nonlocal last_log
        if done == 500 or time.monotonic() - last_log >= 30:
            remaining = (500 - done) * fresh_seconds / fresh_rows if fresh_rows else None
            atomic_json(destination / 'progress.json', dict(phase='sampling', saved_samples=done,
                total_samples=500, estimated_remaining_compute_seconds=remaining, updated_at_utc=_utc()))
            print(f'{contract["arm"]}: {done}/500 saved', flush=True)
            last_log = time.monotonic()
    try:
        bank = write_bank(destination / 'bank', identity=dict(signature=signature, candidate=contract['candidate']),
            count=500, batch_size=4, make_batch=make_batch, progress=progress)
        model = schedule = initial = None
        torch.cuda.empty_cache()
        print(f'{contract["arm"]}: evaluating 500 saved signals.', flush=True)
        evaluate(root, destination, contract, signature, bank, conditions)
        _verify(root, contract)
        names = ('bank/eeg.npy', 'bank/bank.json', 'bank/result.json', 'conditions.npz', 'conditions.json',
                 'features.npz', 'features.json', 'report.json', 'comparison.csv', 'comparison.json')
        result = dict(status='completed', signature=signature, arm=contract['arm'], additional_epoch=20,
            base_epoch=99, bank=bank, optimizer_updates=0, predictor_consistency_evaluated=False,
            artifact_sha256={name: _sha(destination / name) for name in names}, completed_at_utc=_utc())
        atomic_json(destination / 'summary.json', result)
        atomic_json(destination / 'progress.json', dict(phase='completed', saved_samples=500, total_samples=500))
        return result
    finally:
        del model, schedule, initial
        torch.cuda.empty_cache()


def run(root):
    root = Path(root).resolve()
    contract = preflight(root)
    signature = _signature(contract)
    output = root / OUTPUT
    _require(output.resolve().is_relative_to(root) and not output.is_symlink(), 'Unsafe validation output')
    with _queue_lock(output):
        manifest = output / 'manifest.json'
        if manifest.exists():
            _require(_read(manifest) == dict(signature=signature, contract=contract),
                     'Existing validation protocol changed; preserve its files')
        else:
            _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound validation output')
            for path in contract['code_sha256']:
                target = output / 'source_snapshot' / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / path, target)
            atomic_json(manifest, dict(signature=signature, contract=contract))
        for path, digest in contract['code_sha256'].items():
            _require(_sha(output / 'source_snapshot' / path) == digest, 'Validation snapshot changed')
        done = sampling._completed(output, signature)
        if done:
            print('Both 500-case panels already complete; no inference repeated.', flush=True)
            return done
        rows = [dict(r, historical_result_reused=True)
                for r in _read(root / contract['comparison_reference'])['rows']]
        results, artifacts = [], {}
        try:
            for index, c in enumerate(contract['candidates'], 1):
                destination = output / c['arm']
                _require(destination.resolve().is_relative_to(output.resolve()) and not destination.is_symlink(),
                         'Unsafe branch output')
                destination.mkdir(exist_ok=True)
                candidate_signature = _signature(c)
                result = sampling._completed(destination, candidate_signature)
                if result is None:
                    print(f'[{index}/2] {c["arm"]}: additional epoch20, 500 samples, DDIM250.', flush=True)
                    result = _generate(root, destination, c, candidate_signature)
                results.append(result)
                report = _read(destination / 'report.json')['report']
                rows.append(dict(id=c['candidate'], model=f'g7_{c["arm"]}', epoch=20,
                    sampler='DDIM', steps=250, **_metric_values(report['metrics'], report['gaze_moments']),
                    historical_result_reused=False))
                for name in ('summary.json', *result['artifact_sha256']):
                    artifacts[f'{c["arm"]}/{name}'] = _sha(destination / name)
                atomic_json(output / 'progress.json', dict(status='running', completed_arms=index, total_arms=2))
            _require(len({r['id'] for r in rows}) == len(rows) and all(set(r) == set(COLUMNS) for r in rows),
                     'Comparison IDs or columns differ')
            write_comparison(output, rows)
            _verify(root, contract)
            artifacts.update({name: _sha(output / name) for name in ('comparison.csv', 'comparison.json')})
            result = dict(status='completed', signature=signature, arms=results,
                synthetic_sample_count=1000, optimizer_updates=0, automatic_winner_selection=False,
                predictor_consistency_evaluated=False, inner_test_accessed=False,
                outer_validation_accessed=False, outer_test_accessed=False,
                epoch_interpretation='For fine-tune rows, epoch20 means 20 additional epochs after original G7 epoch99.',
                limitations=['Development validation panel, not the held-out test set or predictor RMSE.',
                             'Historical rows retain their own samplers and step counts.'],
                artifact_sha256=artifacts, completed_at_utc=_utc())
            atomic_json(output / 'summary.json', result)
            atomic_json(output / 'progress.json', dict(status='completed', completed_arms=2, total_arms=2))
            print(f'Both panels and comparison complete: {output}', flush=True)
            return result
        except BaseException as exc:
            atomic_json(output / 'progress.json', dict(status='interrupted' if isinstance(exc, KeyboardInterrupt)
                else 'failed', completed_arms=len(results), total_arms=2, error=f'{type(exc).__name__}: {exc}'))
            raise
