"""G6-only small-panel queue and comparison against verified G1--G5 results.

Reuse the existing journaled G6 sampler and prior feature definitions. All
new feature extraction receives original EEG units (no second inversion).
100-case monitoring selected the three candidates; the shared 500-case panel
is still development data. No gaze decoder is trained or evaluated here.
"""
from pathlib import Path
import csv
import io
import shutil
import time
import numpy as np

from . import c_generator_g6_sampling as sampling
from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _sha, _signature, _queue_lock, _utc
from .c_generator_validation import _cached_npz, _cached_report, _atomic_text
from .c_generator_g5_validation import gaze_moment_diagnostics, _metric_values

CONFIG = 'configs/c_generator_g6_validation_v1.json'
OUTPUT = 'artifacts/c_generator_g6_validation_v1'
PREVIOUS = 'artifacts/c_generator_validation_v1'
G5 = 'artifacts/c_generator_g5_validation_v1'
CODE = (CONFIG, 'scripts/c_24_validate_g6.py', 'src/eeg_gaze/c_generator_g6_validation.py',
        'src/eeg_gaze/c_generator_validation_metrics.py', 'src/eeg_gaze/c_generator_validation.py',
        'src/eeg_gaze/c_generator_g5_validation.py')
COLUMNS = ('id', 'model', 'epoch', 'sampler', 'steps', 'psd_rmse_db', 'amplitude_error_percent',
           'channel_correlation_mae', 'subject_feature_rmse', 'identity_nearest_percent',
           'bandpower_gaze_correlation_mae', 'signed_mean_gaze_correlation_mae',
           'amplitude_gaze_correlation_mae', 'within_subject_variance_ratio', 'historical_result_reused')


def _config(root):
    config = _read(root/CONFIG)
    expected = dict(schema_version=1, panel_count=500, sampling_steps=100, batch_size=4,
                    precision='float32', sampler='flow_explicit_euler', initial_seed=20261111,
                    rest_seconds=0, training_steps=0)
    _require(all(type(config.get(k)) is type(v) and config[k] == v for k,v in expected.items()),
             'Expected three 500-case FP32 Euler100 panels, without training/rests')
    _require([(c['epoch'], c['file']) for c in config['candidates']] ==
             [(30,'milestone_epoch_030.pt'), (48,'best_flow.pt'), (58,'terminal.pt')],
             'G6 shortlist differs from the completed-run monitoring decision')
    return config


def preflight(root):
    """Verify checkpoint/cache identities; no model construction or generation."""
    import torch
    root = Path(root).resolve()
    config = _config(root)
    contracts = []
    for item in config['candidates']:
        contract = sampling.preflight(root, item['file'], mode='validation', hourly_rest=False)
        saved = torch.load(root/contract['checkpoint'], map_location='cpu', weights_only=True)
        _require(saved['epoch'] == item['epoch'] and saved['variant'] == 'g6' and
                 saved['signature'] == contract['training_signature'] and
                 saved['architecture'] == contract['training_contract']['architecture'] and
                 saved['reference_sha256'] == contract['reference_sha256'] and
                 saved['objective'] == 'conditional_linear_path_flow_matching', 'G6 checkpoint metadata differs')
        del saved
        contracts.append(contract)
    _require(len({c['checkpoint_sha256'] for c in contracts}) == 3, 'Shortlist contains duplicate weights')
    shared = ('training_signature','source_conditions','expected_noise_sha256','normalization_sha256')
    _require(all(all(c[k] == contracts[0][k] for k in shared) for c in contracts), 'Panel contracts differ')
    consumed = {}
    def bind(relative, expected=None):
        value = _sha(root/relative)
        _require(expected is None or value == expected, f'Frozen input changed: {relative}')
        consumed[relative] = value
        return value
    for c in contracts:
        for path, digest in {**c['consumed_sha256'], **c['code_sha256']}.items():
            bind(path,digest)
    old = _read(root/PREVIOUS/'manifest.json')
    _require(_signature(old['contract']) == old['signature'], 'Original validation manifest changed')
    bind(f'{PREVIOUS}/manifest.json')
    for name in ('real_features','train_features'):
        meta = _read(root/PREVIOUS/f'{name}.json')
        _require(meta['identity'] == dict(signature=old['signature'],role=name), 'Feature-cache role changed')
        bind(f'{PREVIOUS}/{name}.json')
        bind(f'{PREVIOUS}/{name}.npz',meta['sha256'])
    prior = _read(root/G5/'manifest.json')
    done = _read(root/G5/'summary.json')
    _require(_signature(prior['contract']) == prior['signature'] == done['signature'] and
             done['status'] == 'completed', 'G5 comparison is not complete or changed')
    _require(done['panel'] == old['contract']['panel'], 'Historical comparison uses different panel')
    for path,digest in prior['contract']['dependency_code_sha256'].items():
        bind(path,digest)
    for name in ('manifest.json','summary.json'):
        bind(f'{G5}/{name}')
    bind(f'{G5}/comparison.json',done['artifact_sha256']['comparison.json'])
    reference = _read(root/G5/'comparison.json')
    _require(len({r['id'] for r in reference['rows']}) == len(reference['rows']), 'Duplicate historical row ID')
    return dict(schema_version=1,config=config,candidates=contracts,
        source_validation_contract=old['contract'],historical_comparison=f'{G5}/comparison.json',
        consumed_sha256=consumed,code_sha256={p:_sha(root/p) for p in CODE},
        scope='Known-person inner-validation development; three500-case banks; no test or production',
        predictor_consistency_evaluated=False,training_steps=0,automatic_winner_selection=False)


def extract_bank_features(bank_path, *, batch_size=32):
    """The G6 sampler stores original units; do NOT invert normalization again."""
    from .c_generator_validation_metrics import extract_features
    eeg = np.load(bank_path, mmap_mode='r', allow_pickle=False)
    try:
        _require(eeg.shape == (500,128,500) and eeg.dtype == np.float32, 'Invalid validation bank shape/dtype')
        pieces = [extract_features(eeg[start:start+batch_size]) for start in range(0,len(eeg),batch_size)]
        return {key:np.concatenate([piece[key] for piece in pieces]) for key in pieces[0]}
    finally:
        eeg._mmap.close()


def comparison_rows(historical, candidates):
    rows = [dict(r,historical_result_reused=True) for r in historical]
    for candidate in candidates:
        rows.append(dict(id=candidate['id'],model='g6',epoch=candidate['epoch'],sampler='Euler',steps=100,
            **_metric_values(candidate['metrics'],candidate['gaze_moments']),historical_result_reused=False))
    _require(len({r['id'] for r in rows}) == len(rows), 'Duplicate comparison ID')
    _require(all(set(r) == set(COLUMNS) for r in rows), 'Missing or unknown comparison columns')
    return rows


def write_comparison(output, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    _atomic_text(output/'comparison.csv',stream.getvalue(),encoding='utf-8-sig')
    atomic_json(output/'comparison.json',dict(rows=rows,amplitude_and_identity_units='percent',
        identity_nearest_percent_is_not_gaze_accuracy=True,
        variance_ratio_definition='within-person standardized log-band feature variance; target near1',
        automatic_winner_selection=False))


def _verify(root, contract):
    for path,digest in {**contract['consumed_sha256'],**contract['code_sha256']}.items():
        _require(_sha(root/path) == digest, f'Frozen input changed: {path}')
    for candidate in contract['candidates']:
        sampling._verify_bindings(root,candidate['training_contract'])


def _completed(root, output, signature):
    path = output/'summary.json'
    if not path.exists():
        return None
    saved = _read(path)
    _require(saved['signature'] == signature and saved['status'] == 'completed', 'Completed queue differs')
    for relative,digest in saved['artifact_sha256'].items():
        _require(_sha(output/relative) == digest, f'Completed result changed: {relative}')
    for relative,digest in saved['sample_artifact_sha256'].items():
        _require(_sha(root/relative) == digest, f'Sampled bank changed: {relative}')
    return saved


def run(root):
    from threadpoolctl import threadpool_limits
    from .c_generator_validation_metrics import compare_features, novelty_diagnostics
    root = Path(root).resolve()
    print('G6: verifying three checkpoints and cached validation references; no training.',flush=True)
    contract = preflight(root)
    output = root/OUTPUT
    signature = _signature(contract)
    with _queue_lock(output):
        manifest = output/'manifest.json'
        if manifest.exists():
            previous = _read(manifest)
            _require(previous['signature'] == signature and previous['contract'] == contract,
                     'Validation queue contract changed; preserve previous results')
        else:
            _require({p.name for p in output.iterdir()} == {'queue.lock'}, 'Output exists without manifest')
            for relative in CODE:
                target = output/'source_snapshot'/relative
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/relative,target)
            atomic_json(manifest,dict(signature=signature,contract=contract,created_at_utc=_utc()))
        for relative,digest in contract['code_sha256'].items():
            _require(_sha(output/'source_snapshot'/relative) == digest, 'Queue source snapshot changed')
        done = _completed(root,output,signature)
        if done:
            print('All three G6 panels are complete; no generation repeated.',flush=True)
            return done
        parent = contract['source_validation_contract']
        load = lambda p: _load_npz(root/p)
        real,train = load(f'{PREVIOUS}/real_features.npz'),load(f'{PREVIOUS}/train_features.npz')
        panel = load(contract['candidates'][0]['source_conditions'])
        _require(panel['source_index'].tolist() == parent['panel']['source_indices'] and
                 panel['subject_index'].tolist() == parent['panel']['subject_indices'], 'Panel row order differs')
        stats = dict(permutations=parent['config']['permutations'],bootstrap=parent['config']['bootstrap'],
                     seed=parent['config']['statistics_seed'],
                     bootstrap_groups=np.asarray(parent['panel']['bootstrap_component_ids']))
        candidates, sample_artifacts = [], {}
        started = time.monotonic()
        try:
            with threadpool_limits(limits=parent['config']['cpu_threads']):
                for index,(item,bound) in enumerate(zip(contract['config']['candidates'],contract['candidates']),1):
                    print(f'[{index}/3] G6 epoch{item["epoch"]}:500 samples, Euler100.',flush=True)
                    # Reuse previously committed chunks if c23 or this queue was interrupted.
                    result = sampling.run(root,item['file'],mode='validation',hourly_rest=False)
                    _require(result['signature'] == _signature(bound) and result['epoch'] == item['epoch'],
                             'Sampler used a different checkpoint/protocol')
                    directory = Path(result['output']).resolve()
                    _require(directory.is_relative_to(root), 'Sample output escaped project')
                    labels = _load_npz(directory/'conditions.npz')
                    for generated_key,real_key in (('source_index','source_index'),('subject_index','subject_index'),
                                                   ('xy_normalized','xy')):
                        _require(np.array_equal(labels[generated_key],panel[real_key]), 'Generated label order differs')
                    _require(result['bank']['units'] == 'original_archive_eeg_units', 'Unexpected bank units')
                    candidate_id = result['candidate']
                    destination = output/candidate_id
                    identity = lambda role: dict(signature=signature,role=candidate_id+'/'+role,
                                                  bank_sha256=result['bank']['eeg_sha256'])
                    features = _cached_npz(destination,'features',identity('features'),
                        lambda:extract_bank_features(directory/'bank/eeg.npy',batch_size=parent['config']['feature_batch_size']))
                    def evaluate():
                        metrics = compare_features(real,features,panel['xy'],panel['subject_index'],**stats)
                        novelty = novelty_diagnostics(train,real,features,train_subjects=train['subjects'],
                            subjects=panel['subject_index'],train_stimulus=train['stimulus'],
                            stimulus=np.asarray(parent['panel']['stimulus_indices']),
                            bootstrap=stats['bootstrap'],seed=stats['seed']+3,bootstrap_groups=stats['bootstrap_groups'])
                        return dict(id=candidate_id,model='g6',epoch=item['epoch'],sampler='Euler',steps=100,
                            checkpoint_sha256=bound['checkpoint_sha256'],metrics=metrics,novelty=novelty,
                            gaze_moments=gaze_moment_diagnostics(real,features,panel['xy'],panel['subject_index']),
                            generation_seconds=result['bank']['generation_seconds'],bank_directory=str(directory))
                    report = _cached_report(destination,'report',identity('report'),evaluate)
                    candidates.append(report)
                    for relative in ('bank/eeg.npy','bank/bank.json','bank/result.json','conditions.npz',
                                     'conditions.json','manifest.json','summary.json'):
                        path = directory/relative
                        sample_artifacts[path.relative_to(root).as_posix()] = _sha(path)
                    atomic_json(output/'progress.json',dict(signature=signature,completed_candidates=index,
                        total_candidates=3,last_candidate=candidate_id,updated_at_utc=_utc()))
                    print(f'[{index}/3] Evaluated: PSD={report["metrics"]["spectral"]["mean_psd_log_rmse_db"]:.4f} dB.',flush=True)
                    del features
                historical = _read(root/contract['historical_comparison'])['rows']
                rows = comparison_rows(historical,candidates)
                write_comparison(output,rows)
            _verify(root,contract)
            report = dict(signature=signature,status='completed',candidates=candidates,comparison=rows,
                synthetic_sample_count=1500,panel_count_per_checkpoint=500,training_steps=0,
                predictor_consistency_evaluated=False,automatic_winner_selection=False,
                scheduled_rest_seconds=0,inner_test_accessed=False,outer_test_accessed=False,
                current_invocation_after_preflight_seconds=time.monotonic()-started,
                sample_artifact_sha256=sample_artifacts,completed_at_utc=_utc(),
                limitations=['Development panel, not a final test; checkpoints shortlisted using100-case monitoring.',
                    'Gaze/identity feature associations are not gaze-predictor accuracy.',
                    'One generated signal per condition; variance across conditions is not repeated-condition diversity.',
                    'Nearest-TRAIN spectral distance does not prove or disprove waveform memorization.',
                    'Historical G1-G4 samplers/evaluation counts differ; G5 and G6 both use Euler100.'])
            report['artifact_sha256'] = {p.relative_to(output).as_posix():_sha(p) for p in output.rglob('*')
                if p.is_file() and p.name not in ('summary.json','manifest.json','queue.lock','progress.json','failure.json')}
            atomic_json(output/'summary.json',report)
            print(f'G6 validation complete: {output / "summary.json"}',flush=True)
            return report
        except BaseException as exc:
            atomic_json(output/'failure.json',dict(signature=signature,type=type(exc).__name__,message=str(exc),
                updated_at_utc=_utc(),resume='Rerun the same command; committed banks and reports are reused.'))
            raise


def _load_npz(path):
    with np.load(path,allow_pickle=False) as stored:
        return {k:stored[k].copy() for k in stored.files}
