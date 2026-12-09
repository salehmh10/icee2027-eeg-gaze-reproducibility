"""Compare existing G8 development banks with frozen historical signal metrics.

No generation, training, test evaluation, predictor use or weight selection.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))


def run(root=ROOT):
    import numpy as np
    from threadpoolctl import threadpool_limits
    from eeg_gaze import c_generator_g8_sampling as sampling
    from eeg_gaze.c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
    from eeg_gaze.c_generator_control import atomic_json
    from eeg_gaze.c_generator_validation import _cached_npz, _cached_report
    from eeg_gaze.c_generator_g6_validation import extract_bank_features, write_comparison
    from eeg_gaze.c_generator_g5_validation import gaze_moment_diagnostics, _metric_values
    from eeg_gaze.c_generator_validation_metrics import compare_features
    root = Path(root).resolve()
    output = root/'artifacts/c_generator_g8_validation_v1'
    baseline = root/'artifacts/c_generator_validation_v1'
    reference = _read(baseline/'manifest.json')
    _require(_signature(reference['contract']) == reference['signature'], 'Reference manifest changed')
    parent = reference['contract']
    consumed = {}

    def bind(path, expected=None):
        path = Path(path)
        digest = _sha(path)
        _require(expected is None or digest == expected, f'Comparison input changed: {path}')
        consumed[path.relative_to(root).as_posix()] = digest

    bind(baseline/'manifest.json')
    for name in ('real_features','real_panel'):
        meta = _read(baseline/f'{name}.json')
        _require(meta['identity'] == dict(signature=reference['signature'],role=name), 'Reference cache identity differs')
        bind(baseline/f'{name}.json')
        bind(baseline/f'{name}.npz',meta['sha256'])
    with np.load(baseline/'real_panel.npz',allow_pickle=False) as stored:
        panel = {k:stored[k].copy() for k in ('xy','subject_index','source_index')}
    _require(panel['source_index'].tolist() == parent['panel']['source_indices']
             and panel['subject_index'].tolist() == parent['panel']['subject_indices'], 'Reference panel order differs')
    with np.load(baseline/'real_features.npz',allow_pickle=False) as stored:
        real = {k:stored[k].copy() for k in stored.files}
    historical = {}
    for folder in ('c_generator_g7_validation_v1','c_generator_g7_finetune_validation_v1'):
        path = root/'artifacts'/folder
        manifest, summary = _read(path/'manifest.json'), _read(path/'summary.json')
        _require(_signature(manifest['contract']) == manifest['signature'] == summary['signature']
                 and summary['status'] == 'completed', 'Historical validation certificate differs')
        bind(path/'manifest.json'); bind(path/'summary.json')
        bind(path/'comparison.json', summary['artifact_sha256']['comparison.json'])
        for row in _read(path/'comparison.json')['rows']:
            clean = dict(row,historical_result_reused=True)
            if row['id'] in historical:
                _require(historical[row['id']] == clean, 'Historical duplicate rows disagree')
            historical[row['id']] = clean
    contracts = sampling.preflight(root,'all','best_flow.pt',hourly_rest=True)
    sources = []
    for contract in contracts:
        directory = sampling.output_path(root,contract['variant'],'best_flow.pt')
        manifest = _read(directory/'manifest.json')
        _require(manifest == dict(signature=_signature(contract),contract=contract), 'Generated panel protocol differs')
        completed = sampling._verify_completed(directory,manifest['signature'])
        _require(completed is not None and completed['bank']['samples'] == 500
                 and completed['bank']['units'] == 'original_archive_eeg_units', 'Expected complete original-unit 500 panel')
        for key in ('normalization_sha256','split_input_sha256'):
            _require(contract['training_contract'][key] == parent[key], 'Evaluation normalization/split differs')
        for filename in ('manifest.json','summary.json',*completed['artifact_sha256']):
            bind(directory/filename, completed['artifact_sha256'].get(filename))
        with np.load(directory/'conditions.npz',allow_pickle=False) as stored:
            for a,b in (('source_index','source_index'),('subject_index','subject_index'),('xy_normalized','xy')):
                _require(np.array_equal(stored[a],panel[b]), 'Compared gaze/identity/source rows differ')
        sources.append(dict(variant=contract['variant'],epoch=contract['epoch'],directory=directory.relative_to(root).as_posix(),
            sampling_signature=manifest['signature'],bank_sha256=completed['bank']['eeg_sha256'],
            checkpoint_sha256=contract['checkpoint_sha256'],generation_seconds=completed['bank']['generation_seconds']))
    code = ('scripts/c_38_compare_g8.py','src/eeg_gaze/c_generator_validation_metrics.py',
            'src/eeg_gaze/c_generator_g5_validation.py','src/eeg_gaze/c_generator_g6_validation.py',
            'src/eeg_gaze/c_generator_validation.py','src/eeg_gaze/c_generator_g8_sampling.py')
    contract = dict(schema_version=1,reference_signature=reference['signature'],config=parent['config'],
        panel=parent['panel'],sources=sources,consumed_sha256=consumed,code_sha256={p:_sha(root/p) for p in code},
        new_signal_generation=False,training_steps=0,test_accessed=False,predictor_evaluation=False,
        novelty_evaluation=False,automatic_winner_selection=False)
    signature = _signature(contract)
    with _queue_lock(output):
        manifest_path = output/'manifest.json'
        expected = dict(signature=signature,contract=contract)
        if manifest_path.exists():
            _require(_read(manifest_path) == expected, 'Existing comparison protocol differs')
        else:
            _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Unbound evaluation output')
            atomic_json(manifest_path,expected)
        reports = []
        config = parent['config']
        with threadpool_limits(limits=config['cpu_threads']):
            for item in sources:
                name = item['variant']
                print(f'{name}: extracting existing 500 signals and computing unchanged development metrics.',flush=True)
                destination = output/name
                identity = lambda role: dict(signature=signature,role=name+'/'+role,bank_sha256=item['bank_sha256'])
                features = _cached_npz(destination,'features',identity('features'),
                    lambda:extract_bank_features(root/item['directory']/'bank/eeg.npy',batch_size=config['feature_batch_size']))
                def calculate():
                    metrics = compare_features(real,features,panel['xy'],panel['subject_index'],
                        permutations=config['permutations'],bootstrap=config['bootstrap'],seed=config['statistics_seed'],
                        bootstrap_groups=np.asarray(parent['panel']['bootstrap_component_ids']))
                    return dict(id=f'{name}_epoch_{item["epoch"]:03d}_euler_100',model=name,epoch=item['epoch'],
                        sampler='Euler',steps=100,metrics=metrics,
                        gaze_moments=gaze_moment_diagnostics(real,features,panel['xy'],panel['subject_index']),
                        generation_seconds=item['generation_seconds'],checkpoint_sha256=item['checkpoint_sha256'])
                report = _cached_report(destination,'report',identity('report'),calculate)
                reports.append(report)
                print(name,_metric_values(report['metrics'],report['gaze_moments']),flush=True)
                del features
        rows = list(historical.values()) + [dict(id=r['id'],model=r['model'],epoch=r['epoch'],sampler='Euler',steps=100,
            **_metric_values(r['metrics'],r['gaze_moments']),historical_result_reused=False) for r in reports]
        write_comparison(output,rows)
        for path,digest in {**consumed,**contract['code_sha256']}.items():
            _require(_sha(root/path) == digest,f'Comparison input changed: {path}')
        files = [p for p in output.rglob('*') if p.is_file() and p.name not in ('summary.json','queue.lock','manifest.json')]
        summary = dict(status='completed',signature=signature,candidates=reports,panel_count=500,subject_count=20,
            comparison=rows,training_steps=0,generated_signals=0,test_accessed=False,predictor_consistency_evaluated=False,
            automatic_winner_selection=False,completed_at_utc=_utc(),artifact_sha256={p.relative_to(output).as_posix():_sha(p) for p in files})
        atomic_json(output/'summary.json',summary)
        return summary


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--existing-banks-only',action='store_true',required=True)
    parser.parse_args()
    run()
