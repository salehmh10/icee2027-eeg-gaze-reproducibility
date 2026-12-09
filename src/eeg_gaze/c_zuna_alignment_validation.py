"""Same-noise inner-validation monitoring and final 500-window comparisons."""
from __future__ import annotations

import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .c_generator_control import atomic_json
from .c_generator_training import _read, _sha, _signature, _require, _utc
from .c_zuna_data import export_original_units
from .c_zuna_sampling import PANEL, G8, NORMALIZATION, load_npz, chunk_features, euler_from_noise, load_model
from .c_zuna_training import runtime
from .c_synthetic_banks import initial_noise, write_bank, _array_sha
from .c_generator_validation_metrics import compare_features
from .c_generator_g5_validation import gaze_moment_diagnostics
from .c_g8_sampler_diagnostics import distribution_report
from .c_zuna_alignment_reference import random_seed


def monitor_rows(subjects,config):
    selected = []
    for value in np.unique(subjects):
        rows = np.flatnonzero(subjects == value)
        rng = np.random.default_rng(random_seed(config['seed'],10,int(value)))
        _require(len(rows) >= config['monitor_per_subject'],'Insufficient canonical panel rows')
        selected.extend(rng.choice(rows,config['monitor_per_subject'],replace=False).tolist())
    return np.sort(np.asarray(selected,dtype=np.int64))


def subset(features,rows):
    return {k:v[rows] for k,v in features.items()}


def panel_context(root,contract,rows):
    conditions = subset(load_npz(root/contract['base']['source_conditions']),rows)
    real = subset(load_npz(root/PANEL/'real_features.npz'),rows)
    pc = _read(root/PANEL/'manifest.json')['contract']
    groups = np.asarray(pc['panel']['bootstrap_component_ids'])[rows]
    return conditions,real,pc,groups


def describe(real,fake,conditions,pc,groups,*,full,reference_gaze=None):
    kwargs = dict(permutations=pc['config']['permutations'] if full else 0,
                  bootstrap=pc['config']['bootstrap'] if full else 0,
                  seed=pc['config']['statistics_seed'],bootstrap_groups=groups,
                  reference_gaze=reference_gaze)
    metrics = compare_features(real,fake,conditions['xy_normalized'],conditions['subject_index'],**kwargs)
    moments = gaze_moment_diagnostics(real,fake,conditions['xy_normalized'],conditions['subject_index'],reference_gaze=reference_gaze)
    dispersion = distribution_report(real,fake,conditions['subject_index'],pc['panel']['subject_to_index'])
    row = dict(channel_mae=metrics['channel_correlation']['off_diagonal_mean_absolute_error'],
               subject_rmse=metrics['subject_fingerprint']['macro_standardized_rmse'],
               nearest_subject_fraction=metrics['subject_fingerprint']['same_panel_strict_nearest_subject_fraction'],
               psd_rmse_db=metrics['spectral']['mean_psd_log_rmse_db'],
               psd_shape_db=metrics['spectral']['normalized_psd_shape_log_rmse_db'],
               mean_gaze_mae=moments['mean']['correlation_mae'],
               amplitude_gaze_mae=moments['std']['correlation_mae'],
               bandpower_gaze_mae=metrics['gaze_association']['within_subject_feature_correlation_mae'],
               macro_amplitude_error_percent=100*metrics['subject_cluster_bootstrap']['macro_subject_amplitude_relative_error']['estimate'])
    for band in ('alpha','beta'):
        b = metrics['spectral']['bands'][band]
        row[band+'_absolute_relative_power_error'] = abs(b['compared_mean_power']/b['real_mean_power']-1)
    return dict(metrics=metrics,gaze_moments=moments,dispersion=dispersion,summary=row)


def selection_metrics(candidate,baseline,config):
    g = config['guards']
    required = ('channel_mae','subject_rmse','psd_rmse_db','psd_shape_db','mean_gaze_mae',
                'alpha_absolute_relative_power_error','beta_absolute_relative_power_error')
    _require(all(candidate[k] is not None and baseline[k] is not None
                 and np.isfinite(candidate[k]) and np.isfinite(baseline[k]) for k in required),'Nonfinite/undefined selection diagnostic')
    limits = dict(psd_rmse_db=baseline['psd_rmse_db']+g['psd_rmse_additive_db'],
                  psd_shape_db=baseline['psd_shape_db']+g['psd_shape_additive_db'],
                  mean_gaze_mae=baseline['mean_gaze_mae']*g['mean_gaze_error_factor'])
    for band in ('alpha','beta'):
        key = band+'_absolute_relative_power_error'
        limits[key] = baseline[key]+g['alpha_beta_absolute_relative_error_slack']
    failed = [k for k,limit in limits.items() if candidate[k] > limit]
    score = .5*(candidate['channel_mae']/max(baseline['channel_mae'],1e-12)
                + candidate['subject_rmse']/max(baseline['subject_rmse'],1e-12))
    return dict(eligible=not failed,score=float(score),failed_guards=failed,limits=limits,
                improved_both_primary_metrics=all(candidate[k] < baseline[k] for k in ('channel_mae','subject_rmse')))


def choose_candidate(history):
    eligible = [r for r in history if r['quality']['eligible']]
    return min(eligible,key=lambda r:(r['quality']['score'],r['epoch'])) if eligible else None


def cached_baseline(root,contract,train,output,rows,cooling):
    folder = output/('baseline_500' if len(rows) == 500 else 'baseline_monitor')
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(signature=_signature(contract),canonical_rows=rows.tolist())
    path = folder/'report.json'
    if path.exists():
        result = _read(path)
        _require(result['identity'] == identity,'Baseline selection panel changed')
        _require(_sha(folder/'features.npz') == result['features_sha256'],'Baseline feature cache changed')
        return result
    conditions,real,pc,groups = panel_context(root,contract,rows)
    bank = np.load(root/contract['baseline_bank']/'eeg.npy',mmap_mode='r',allow_pickle=False)
    try:
        fake = chunk_features(rows,transform=lambda i:bank[i],boundary=cooling.check)
    finally:
        bank._mmap.close()
    with threadpool_limits(limits=train['cpu_threads']):
        result = dict(identity=identity,**describe(real,fake,conditions,pc,groups,full=len(rows)==500))
    np.savez(folder/'features.npz',**fake)
    result['features_sha256'] = _sha(folder/'features.npz')
    atomic_json(path,result)
    return result


def evaluate_checkpoint(root,contract,train,output,arm,epoch,model,rows,cooling,boundary):
    c = contract['config']
    checkpoint = output/arm/f'epoch_{epoch:03d}.pt'
    folder = output/arm/(f'monitor_epoch_{epoch:03d}' if len(rows) != 500 else f'final_epoch_{epoch:03d}')
    folder.mkdir(parents=True,exist_ok=True)
    identity = dict(signature=_signature(contract),arm=arm,epoch=epoch,checkpoint_sha256=_sha(checkpoint),canonical_rows=rows.tolist())
    result_path = folder/'report.json'
    if result_path.exists():
        result = _read(result_path)
        _require(result['identity'] == identity,'Evaluation checkpoint/panel changed')
        for relative,digest in result['sha256'].items():
            _require(_sha(folder/relative) == digest,'Committed evaluation changed')
        return result
    conditions,real,pc,groups = panel_context(root,contract,rows)
    baseline = cached_baseline(root,contract,train,output,rows,cooling)
    norm = _read(root/NORMALIZATION)
    device = next(model.parameters()).device
    model.eval()
    last_log = [time.monotonic()]
    def batch(start,end):
        noise = np.concatenate([initial_noise(c['evaluation_initial_seed'],int(row),int(row)+1,time_samples=256)
                                for row in rows[start:end]])*train['noise_sigma']
        torch.cuda.synchronize()
        began = time.monotonic()
        native = euler_from_noise(model,torch.from_numpy(noise).to(device),
            torch.from_numpy(conditions['xy_normalized'][start:end]).to(device),
            torch.from_numpy(conditions['subject_index'][start:end]).to(device),steps=c['evaluation_steps'])
        original = export_original_units(native.cpu().numpy(),norm,train)
        torch.cuda.synchronize()
        return original,time.monotonic()-began,_array_sha(noise)
    def progress(done,cached,fresh_rows,fresh_seconds):
        cooling.flush()
        if done == len(rows) or time.monotonic()-last_log[0] >= 30:
            print(f'{arm} epoch {epoch}: validation {done}/{len(rows)} saved',flush=True)
            last_log[0] = time.monotonic()
    bank = write_bank(folder/'bank',identity=identity,count=len(rows),batch_size=c['batch_size'],
                      make_batch=batch,progress=progress,before_batch=boundary)
    array = np.load(folder/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
    try:
        fake = chunk_features(array,boundary=boundary)
    finally:
        array._mmap.close()
    with threadpool_limits(limits=train['cpu_threads']):
        report = describe(real,fake,conditions,pc,groups,full=len(rows)==500)
    np.savez(folder/'features.npz',**fake)
    np.savez(folder/'conditions.npz',**conditions)
    result = dict(identity=identity,**report,selection=selection_metrics(report['summary'],baseline['summary'],c),
                  generation_seconds=bank['generation_seconds'],sample_count=len(rows),
                  scope='inner-VALIDATION development only; no estimator or coordinate error',
                  sha256={'bank/eeg.npy':bank['eeg_sha256'],'features.npz':_sha(folder/'features.npz'),
                          'conditions.npz':_sha(folder/'conditions.npz')},test_accessed=False)
    atomic_json(result_path,result)
    return result


def monitor_epoch(root,contract,train,output,arm,epoch,model,cooling,boundary):
    subjects = load_npz(root/contract['base']['source_conditions'])['subject_index']
    rows = monitor_rows(subjects,contract['config'])
    _require(len(rows) == 100,'Monitor must have 100 fixed canonical rows')
    return evaluate_checkpoint(root,contract,train,output,arm,epoch,model,rows,cooling,boundary)


def paired_subject_differences(real,first,second,subjects,groups,*,seed,replicates=1999):
    """Negative = second better; paired cluster bootstrap, fixed real scales.

    Channel error here is macro per-subject MAE, not the pooled primary MAE.
    """
    floor = max(float(np.median(real['bandpower'][real['bandpower'] > 0]))*1e-12,1e-30)
    logs = [10*np.log10(np.maximum(f['bandpower'].astype(float),floor)).reshape(len(subjects),-1)
            for f in (real,first,second)]
    scale = logs[0].std(0)
    scale = np.maximum(scale,max(float(np.median(scale))*.01,1e-6))
    ids = np.unique(subjects)
    deltas = dict(subject_fingerprint=[],macro_subject_channel_mae=[],macro_subject_amplitude_relative_error=[])
    components = []
    for sid in ids:
        mask = subjects == sid
        component = np.unique(groups[mask])
        _require(len(component) == 1,'Identity cluster mismatch')
        components.append(component[0])
        rmean = logs[0][mask].mean(0)
        rmse = [float(np.sqrt(np.mean(((v[mask].mean(0)-rmean)/scale)**2))) for v in logs[1:]]
        off = ~np.eye(real['correlation'].shape[1],dtype=bool)
        r = real['correlation'][mask].mean(0)
        corr = [float(np.abs(f['correlation'][mask].mean(0)-r)[off].mean()) for f in (first,second)]
        rstd = real['std'][mask].mean(0)
        valid = rstd > 1e-12
        amp = [float(np.abs(f['std'][mask].mean(0)[valid]/rstd[valid]-1).mean()) for f in (first,second)]
        for key,values in zip(deltas,(rmse,corr,amp)):
            deltas[key].append(values[1]-values[0])
    _,inverse = np.unique(components,return_inverse=True)
    count = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(count),size=(replicates,len(count)))
    result = {}
    for key,values in deltas.items():
        sums = np.bincount(inverse,weights=values)
        boot = sums[draws].sum(1)/count[draws].sum(1)
        result[key] = dict(mean_difference=float(np.mean(values)),percentile_95=np.quantile(boot,[.025,.975]).tolist())
    return dict(differences=result,independent_identity_components=len(count),subjects=len(ids),
                replicates=replicates,direction='second minus first; negative favors second',
                limitations='Descriptive development comparison, fixed real feature scale, no multiplicity correction or held-out inference.')


def final_evaluation(root,contract,train,output,cooling,arm):
    c,signature = contract['config'],_signature(contract)
    arms = ('control','targeted') if arm == 'both' else (arm,)
    for name in arms:
        _require((output/name/'result.json').exists(),f'Complete {name} training before final evaluation')
    completion = output/f'evaluation_complete_{arm}.json'
    if completion.exists():
        complete = _read(completion)
        _require(complete['signature'] == signature,'Completed evaluation signature differs')
        for relative,digest in complete['sha256'].items():
            _require(_sha(output/relative) == digest,'Completed comparison artifact changed')
        print('Final comparison already complete; no generation or evaluation repeated.',flush=True)
        return complete['result']
    rows = np.arange(500,dtype=np.int64)
    conditions,real,pc,groups = panel_context(root,contract,rows)
    reports = {'zuna_epoch_017':cached_baseline(root,contract,train,output,rows,cooling)}
    feature_sets = {'zuna_epoch_017':load_npz(output/'baseline_500/features.npz')}
    for name in arms:
        done = _read(output/name/'result.json')
        _require(done['identity']['signature'] == signature and done['status'] == 'completed','Arm result binding differs')
        for relative,digest in done['sha256'].items():
            _require(_sha(output/name/relative) == digest,'Arm file changed before evaluation')
        epoch = done['selected_epoch']
        if epoch is None:
            reports[name] = dict(status='no_checkpoint_passed_guards',no_final_generation=True)
            continue
        cooling.check()
        device = runtime(dict(train,seed=c['seed']))
        model = load_model(root,contract['base'],train,device)
        try:
            saved = torch.load(output/name/f'epoch_{epoch:03d}.pt',map_location='cpu',weights_only=True)
            _require(saved['identity'] == done['identity'],'Selected checkpoint binding differs')
            model.load_trainable_state(saved['adapters'])
            del saved
            reports[name] = evaluate_checkpoint(root,contract,train,output,name,epoch,model,rows,cooling,cooling.check)
            feature_sets[name] = load_npz(output/name/f'final_epoch_{epoch:03d}'/'features.npz')
        finally:
            del model
            torch.cuda.empty_cache()
    with threadpool_limits(limits=train['cpu_threads']):
        bank = np.load(root/G8/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
        try:
            features = chunk_features(bank,boundary=cooling.check)
        finally:
            bank._mmap.close()
        reports['g8_memory_epoch_032'] = describe(real,features,conditions,pc,groups,full=True)
        reference = load_npz(root/PANEL/'real_reference_features.npz')
        ref_gaze = load_npz(root/PANEL/'real_reference_panel.npz')['xy']
        reports['real_vs_disjoint_real'] = describe(real,reference,conditions,pc,groups,full=True,reference_gaze=ref_gaze)
        paired = {}
        if 'targeted' in feature_sets:
            for comparator in ('zuna_epoch_017','control'):
                if comparator in feature_sets:
                    paired[f'targeted_minus_{comparator}'] = paired_subject_differences(real,feature_sets[comparator],feature_sets['targeted'],
                        conditions['subject_index'],groups,seed=random_seed(c['seed'],11))
    result = dict(status='completed',signature=signature,arms=list(arms),reports=reports,paired_differences=paired,
                  test_accessed=False,predictor_evaluated=False,production_bank_replaced=False,
                  interpretation='Development signal/condition diagnostics only; no automatic scientific winner, coordinate error or predictor utility.',completed_at_utc=_utc())
    atomic_json(output/f'comparison_{arm}.json',result)
    lines = ['**مقایسهٔ فاین‌تیون زونا**','','مجموعه: ۵۰۰ شرط اعتبارسنجی داخلی؛ ۲۰ شناسه و ۱۸ گروه هویتی محافظه‌کارانه.',
             'این مقایسه نتیجهٔ TEST یا سود آموزش تخمین‌گر نیست؛ خطای مختصات محاسبه نشده است.','',
             '| مدل | خطای کانال | خطای الگوی فرد | خطای PSD، دسی‌بل | خطای رابطهٔ میانگین با نگاه |',
             '|---|---:|---:|---:|---:|']
    for name,report in reports.items():
        if 'summary' in report:
            s = report['summary']
            lines.append(f'| {name} | {s["channel_mae"]:.5f} | {s["subject_rmse"]:.5f} | {s["psd_rmse_db"]:.4f} | {s["mean_gaze_mae"]:.5f} |')
        else:
            lines.append(f'| {name} | هیچ وزنی از کنترل افت کیفیت عبور نکرد | — | — | — |')
    lines += ['','برای انتخاب اولیه از پنل ۱۰۰تایی استفاده شده است. این پنل و پنل نهایی هر دو دادهٔ توسعه‌اند.',
              'مقادیر کامل، پراکندگی تک‌تک افراد و اختلاف‌های بوت‌استرپ زوجی در پروندهٔ JSON همراه آمده‌اند.',
              'هیچ مدل یا بانک قبلی جایگزین نشده است.']
    (output/f'comparison_{arm}_FA.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    summary = dict(status='completed',report=str(output/f'comparison_{arm}_FA.md'),
                   metrics=str(output/f'comparison_{arm}.json'),test_accessed=False)
    committed = [output/f'comparison_{arm}.json',output/f'comparison_{arm}_FA.md',
                 *(output/name/'result.json' for name in arms)]
    for name in arms:
        epoch = _read(output/name/'result.json')['selected_epoch']
        if epoch is not None:
            folder = output/name/f'final_epoch_{epoch:03d}'
            committed.extend(folder/p for p in ('report.json','features.npz','conditions.npz','bank/eeg.npy'))
    atomic_json(completion,dict(signature=signature,result=summary,
        sha256={p.relative_to(output).as_posix():_sha(p) for p in committed}))
    return summary
