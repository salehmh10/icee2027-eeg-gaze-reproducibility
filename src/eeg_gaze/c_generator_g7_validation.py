"""Three distinct G7 checkpoints on the common 500-case development panel.

Shortlist from completed 100-case monitoring, then recommend one checkpoint
using a declared two-group mean-rank rule on the 500-case results. This is a
development choice, not evidence of downstream gaze-prediction improvement.
"""
from pathlib import Path
import math
import shutil

from . import c_generator_g7_sampling as sampling
from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_g5_validation import _metric_values
from .c_generator_g6_validation import write_comparison, COLUMNS

OUTPUT = 'artifacts/c_generator_g7_validation_v1'
CODE = ('src/eeg_gaze/c_generator_g7_validation.py', 'scripts/c_30_validate_g7.py',
        'scripts/c_31_generate_g7_bank.py')
SIGNAL = ('spectral.mean_psd_log_rmse_db', 'spectral.normalized_psd_shape_log_rmse_db',
          'amplitude.mean_absolute_relative_channel_std_error',
          'channel_correlation.off_diagonal_mean_absolute_error')
CONDITION = ('gaze_association.within_subject_feature_correlation_mae',
             'subject_fingerprint.macro_standardized_rmse')
POLICY = dict(signal_metrics=list(SIGNAL), conditioning_metrics=list(CONDITION),
              metric_direction='lower_is_better', within_group='mean ascending rank; exact ties use average ranks',
              signal_weight=0.5, conditioning_weight=0.5,
              tiebreak='lower denoising validation loss, then earlier epoch',
              scope='Development signal/condition proxies; not gaze-predictor accuracy or significance')


def _metric(metrics, path):
    value = metrics
    for key in path.split('.'):
        value = value[key]
    _require(isinstance(value, (int, float)) and math.isfinite(value), f'Nonfinite selection metric: {path}')
    return float(value)


def rank_candidates(candidates):
    _require(len(candidates) >= 1 and len({c['epoch'] for c in candidates}) == len(candidates),
             'Selection requires distinct checkpoint epochs')
    values = {key: [_metric(c['metrics'], key) for c in candidates] for key in SIGNAL + CONDITION}
    result = []
    for index, candidate in enumerate(candidates):
        ranks = {key: 1 + sum(v < numbers[index] for v in numbers)
                 + (sum(v == numbers[index] for v in numbers) - 1) / 2
                 for key, numbers in values.items()}
        signal = sum(ranks[key] for key in SIGNAL) / len(SIGNAL)
        condition = sum(ranks[key] for key in CONDITION) / len(CONDITION)
        loss = candidate['validation_loss']
        _require(isinstance(loss, (int, float)) and math.isfinite(loss), 'Invalid validation loss')
        result.append(dict(checkpoint=candidate['checkpoint'], epoch=candidate['epoch'],
            validation_loss=loss, signal_rank=signal, conditioning_rank=condition,
            selection_score=(signal + condition) / 2,
            metric_values={key: values[key][index] for key in values}))
    return sorted(result, key=lambda c: (c['selection_score'], c['validation_loss'], c['epoch']))


def choose_shortlist(candidates, best_epoch):
    """Prefer epochs >=30; keep the global denoising best; fill to three uniquely."""
    _require(len(candidates) >= 3, 'At least three retained checkpoints with monitoring are required')
    pool = [c for c in candidates if c['epoch'] >= 30 or c['epoch'] == best_epoch]
    if len(pool) < 3:
        pool = candidates
    ranked = rank_candidates(pool)
    best = next((c for c in ranked if c['epoch'] == best_epoch), None)
    _require(best is not None, 'Best denoising checkpoint lacks monitoring evidence')
    selected = [dict(best, shortlist_reason='best_denoising_validation_loss')]
    for key, reason in (('signal_rank', 'best_remaining_signal_rank'),
                        ('conditioning_rank', 'best_remaining_conditioning_rank')):
        remaining = [c for c in ranked if c['epoch'] not in {s['epoch'] for s in selected}]
        chosen = min(remaining, key=lambda c: (c[key], c['selection_score'], c['validation_loss'], c['epoch']))
        selected.append(dict(chosen, shortlist_reason=reason))
    return selected


def preflight(root):
    root = Path(root).resolve()
    _, training_signature, result = sampling._training(root)
    monitored, consumed = [], {}
    history = {r['epoch']: r for r in result['history']}
    for name in result['quality_reports']:
        relative = f'{sampling.TRAINING}/g7/quality/{name}'
        digest = result['artifact_sha256'][f'quality/{name}']
        sampling._bind(root, consumed, relative, digest)
        report = _read(root / relative)
        epoch = report['epoch']
        _require(report['signature'] == training_signature, 'Monitoring belongs to another G7 run')
        filename = ('best_denoising.pt' if epoch == result['best_denoising_epoch']
                    else f'milestone_epoch_{epoch:03d}.pt')
        recorded = {**result['artifact_sha256'], **result['checkpoint_sha256']}
        if filename in recorded:
            monitored.append(dict(checkpoint=filename, epoch=epoch, metrics=report['metrics'],
                                  validation_loss=history[epoch]['validation_velocity_mse']))
    shortlist = choose_shortlist(monitored, result['best_denoising_epoch'])
    contracts = [sampling.preflight(root, c['checkpoint'], mode='validation') for c in shortlist]
    _require(len({c['checkpoint_sha256'] for c in contracts}) == 3, 'Shortlist repeats the same weights')
    for c in contracts:
        consumed.update(c['consumed_sha256'])
        consumed.update(c['code_sha256'])
    # Enough for three original-unit panels plus features and an I/O margin.
    required = sum(0 if (sampling.output_path(root, c['checkpoint'], 'validation') / 'bank/eeg.npy').exists()
                   else 500 * 128 * 500 * 4 for c in shortlist) + 1024**3
    _require(shutil.disk_usage(root).free >= required, 'Insufficient space for three validation panels')
    return dict(schema_version=1, training_signature=training_signature, shortlist=shortlist,
                sampling_contracts=contracts, selection_policy=POLICY, consumed_sha256=consumed,
                code_sha256={path: _sha(root / path) for path in CODE},
                panel_count_per_checkpoint=500, total_synthetic_samples=1500,
                optimizer_updates=0, test_data_accessed=False)


def _verify(root, contract):
    for path, digest in {**contract['consumed_sha256'], **contract['code_sha256']}.items():
        _require(_sha(root / path) == digest, f'G7 validation input changed: {path}')


def _completed_queue(root, output, signature):
    result = sampling._completed(output, signature)
    if result:
        for path, digest in result['sample_artifact_sha256'].items():
            _require(_sha(root / path) == digest, f'Candidate evaluation changed: {path}')
    return result


def run(root):
    root = Path(root).resolve()
    contract = preflight(root)
    signature = _signature(contract)
    output = root / OUTPUT
    with _queue_lock(output):
        manifest = output / 'manifest.json'
        if manifest.exists():
            _require(_read(manifest) == dict(signature=signature, contract=contract), 'G7 shortlist protocol changed')
        else:
            _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound validation queue output')
            for path in CODE:
                target = output / 'source_snapshot' / path
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(root / path, target)
            atomic_json(manifest, dict(signature=signature, contract=contract))
        for path, digest in contract['code_sha256'].items():
            _require(_sha(output / 'source_snapshot' / path) == digest, 'G7 validation source snapshot changed')
        done = _completed_queue(root, output, signature)
        if done:
            print('All three G7 panels are complete; no inference repeated.', flush=True)
            return done
        reports, ranking_input, sample_artifacts = [], [], {}
        for index, (item, bound) in enumerate(zip(contract['shortlist'], contract['sampling_contracts']), 1):
            print(f'[{index}/3] G7 epoch {item["epoch"]}: 500 samples, DDIM250.', flush=True)
            result = sampling.run(root, item['checkpoint'], mode='validation')
            _require(result['signature'] == _signature(bound) and result['epoch'] == item['epoch'],
                     'Sampler used a different checkpoint/protocol')
            directory = Path(result['output'])
            report = _read(directory / 'report.json')['report']
            reports.append(report)
            ranking_input.append(dict(checkpoint=item['checkpoint'], epoch=item['epoch'],
                                      validation_loss=item['validation_loss'], metrics=report['metrics']))
            for name in ('manifest.json', 'summary.json', 'report.json', 'bank/result.json'):
                path = directory / name
                sample_artifacts[path.relative_to(root).as_posix()] = _sha(path)
            atomic_json(output / 'progress.json', dict(completed_candidates=index, total_candidates=3,
                                                      updated_at_utc=_utc()))
        ranking = rank_candidates(ranking_input)
        selection = dict(signature=signature, status='selected', checkpoint=ranking[0]['checkpoint'],
            epoch=ranking[0]['epoch'], ranking=ranking, policy=POLICY, panel_count_per_checkpoint=500,
            selection_basis='500-case signal/condition metrics, not denoising loss alone',
            predictor_consistency_evaluated=False)
        atomic_json(output / 'selection.json', selection)
        historical = contract['sampling_contracts'][0]['evaluation_reference']['historical_comparison']
        rows = [dict(row, historical_result_reused=True) for row in _read(root / historical)['rows']]
        rows += [dict(id=r['id'], model='g7', epoch=r['epoch'], sampler='DDIM', steps=250,
                      **_metric_values(r['metrics'], r['gaze_moments']), historical_result_reused=False)
                 for r in reports]
        _require(len({r['id'] for r in rows}) == len(rows) and all(set(r) == set(COLUMNS) for r in rows),
                 'Comparison row schema differs')
        write_comparison(output, rows)
        _verify(root, contract)
        result = dict(signature=signature, status='completed', shortlist=contract['shortlist'],
            candidates=reports, selected_checkpoint=selection['checkpoint'], selected_epoch=selection['epoch'],
            synthetic_sample_count=1500, training_steps=0, sample_artifact_sha256=sample_artifacts,
            artifact_sha256={name: _sha(output / name) for name in ('selection.json', 'comparison.csv', 'comparison.json')},
            completed_at_utc=_utc(), predictor_consistency_evaluated=False,
            selection_is_development_recommendation=True)
        atomic_json(output / 'summary.json', result)
        print(f'Selected G7 checkpoint: {selection["checkpoint"]}, epoch {selection["epoch"]}.', flush=True)
        return result


def selected_bank(root, *, hourly_rest=True, preflight_only=False):
    root = Path(root).resolve()
    output = root / OUTPUT
    _require((output / 'summary.json').exists(), 'Complete the three-checkpoint G7 evaluation first')
    manifest = _read(output / 'manifest.json')
    _require(_signature(manifest['contract']) == manifest['signature'], 'G7 queue manifest changed')
    _verify(root, manifest['contract'])
    done = _completed_queue(root, output, manifest['signature'])
    selection = _read(output / 'selection.json')
    _require(selection['signature'] == manifest['signature'] and selection['checkpoint'] == done['selected_checkpoint']
             and selection['epoch'] == done['selected_epoch'], 'Selected checkpoint evidence differs')
    checkpoint = selection['checkpoint']
    contract = sampling.preflight(root, checkpoint, mode='production', hourly_rest=hourly_rest)
    timing = sampling.estimate(contract['validation_evidence']['generation_seconds'], 13793, hourly_rest=hourly_rest)
    if preflight_only:
        return dict(status='ready', checkpoint=checkpoint, epoch=selection['epoch'], samples=13793,
                    timing=timing, generated_samples=0, optimizer_updates=0)
    result = sampling.run(root, checkpoint, mode='production', hourly_rest=hourly_rest)
    atomic_json(Path(result['output']) / 'selection_provenance.json',
                dict(selection=selection, source=f'{OUTPUT}/selection.json', source_sha256=_sha(output / 'selection.json')))
    return result
