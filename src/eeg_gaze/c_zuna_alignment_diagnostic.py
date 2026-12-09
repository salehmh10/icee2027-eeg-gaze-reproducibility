"""Post-hoc diagnostic panels for rejected ZUNA alignment checkpoints.

This does NOT override the original acceptance rule or select a production
winner. Reuse the 100 committed monitor rows and generate only 400 missing rows
per arm, at the matched additional epoch chosen BEFORE inspecting new outputs.
"""
from __future__ import annotations

from pathlib import Path
import shutil
import signal
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .c_generator_control import atomic_json,CoolingBudget
from .c_generator_training import _read,_sha,_signature,_require,_utc,_queue_lock
from .c_zuna_alignment import preflight as alignment_preflight
from .c_zuna_alignment_validation import (evaluate_checkpoint,cached_baseline,panel_context,
    paired_subject_differences)
from .c_zuna_sampling import load_npz,load_model,euler_from_noise,NORMALIZATION
from .c_zuna_training import runtime
from .c_zuna_data import export_original_units
from .c_synthetic_banks import write_bank,initial_noise,_array_sha

OUTPUT = 'artifacts/c_zuna_alignment_diagnostic_v1'
CODE = ('src/eeg_gaze/c_zuna_alignment_diagnostic.py','scripts/c_61_diagnose_zuna_alignment.py')
EPOCH = 2


def row_plan(canonical_subjects,source_conditions,monitor):
    rows = np.asarray(monitor['identity']['canonical_rows'],dtype=np.int64)
    _require(rows.shape == (100,) and len(np.unique(rows)) == 100
             and min(rows) >= 0 and max(rows) < 500,'Invalid committed monitor addresses')
    for key in ('source_index','subject_index','xy_normalized'):
        _require(np.array_equal(canonical_subjects[key][rows],source_conditions[key]),
                 f'Monitor/canonical conditions differ: {key}')
    return rows,np.setdiff1d(np.arange(500,dtype=np.int64),rows)


def merge_rows(start,end,old_rows,old,fresh_rows,fresh):
    """Exact archive-unit copies; never apply inverse normalization again."""
    old_lookup = {int(row):i for i,row in enumerate(old_rows)}
    fresh_lookup = {int(row):i for i,row in enumerate(fresh_rows)}
    _require(set(old_lookup).isdisjoint(fresh_lookup)
             and set(old_lookup)|set(fresh_lookup) == set(range(len(old_rows)+len(fresh_rows))),
             'Missing, duplicate or foreign canonical rows')
    return np.stack([old[old_lookup[r]] if r in old_lookup else fresh[fresh_lookup[r]]
                     for r in range(start,end)]).astype(np.float32,copy=False)


def noise_for_rows(rows,train,config):
    return np.concatenate([initial_noise(config['evaluation_initial_seed'],int(row),int(row)+1,time_samples=256)
                           for row in rows])*train['noise_sigma']


def preflight(root):
    parent,train = alignment_preflight(root)
    parent_output = root/parent['config']['output']
    manifest = _read(parent_output/'manifest.json')
    _require(manifest['contract'] == parent and manifest['signature'] == _signature(parent),'Alignment parent changed')
    consumed = {}
    def bind(path,expected=None):
        digest = _sha(path)
        _require(expected is None or digest == expected,f'Changed completed source: {path}')
        consumed[path.relative_to(root).as_posix()] = digest
    bind(parent_output/'manifest.json')
    completion = _read(parent_output/'evaluation_complete_both.json')
    _require(completion['signature'] == _signature(parent),'Parent evaluation signature differs')
    for relative,digest in completion['sha256'].items():
        bind(parent_output/relative,digest)
    chosen = {}
    canonical = load_npz(root/parent['base']['source_conditions'])
    for arm in ('control','targeted'):
        result = _read(parent_output/arm/'result.json')
        _require(result['status'] == 'completed' and result['completed_epochs'] == 3
                 and result['selected_epoch'] is None
                 and result['selection_status'] == 'no_checkpoint_passed_guards',
                 'This diagnostic is specifically for the completed rejected experiment')
        for relative,digest in result['sha256'].items():
            bind(parent_output/arm/relative,digest)
        history = _read(parent_output/arm/'history.json')
        if arm == 'targeted':
            best = min(history,key=lambda row:(row['quality']['score'],row['epoch']))
            _require(best['epoch'] == EPOCH,'Predeclared post-hoc epoch differs from monitor-score minimum')
        folder = parent_output/arm/f'monitor_epoch_{EPOCH:03d}'
        report = _read(folder/'report.json')
        cond = load_npz(folder/'conditions.npz')
        old_rows,fresh_rows = row_plan(canonical,cond,report)
        chosen[arm] = dict(epoch=EPOCH,checkpoint=f'{parent["config"]["output"]}/{arm}/epoch_{EPOCH:03d}.pt',
                           checkpoint_sha256=result['sha256'][f'epoch_{EPOCH:03d}.pt'],
                           original_identity=result['identity'],source_monitor=folder.relative_to(root).as_posix(),
                           reused_rows=old_rows.tolist(),fresh_rows=fresh_rows.tolist(),
                           original_guard_decision=report['selection'])
    _require(chosen['control']['reused_rows'] == chosen['targeted']['reused_rows'],'Monitor panels differ across arms')
    contract = dict(config=dict(parent['config'],output=OUTPUT),base=parent['base'],
        baseline_bank=parent['baseline_bank'],baseline_bank_sha256=parent['baseline_bank_sha256'],
        parent_alignment_signature=_signature(parent),parent_output=parent['config']['output'],
        candidates=chosen,consumed_sha256=consumed,
        code_sha256={**parent['code_sha256'],**{p:_sha(root/p) for p in CODE}},
        purpose='User-requested post-hoc diagnostic only; rejected checkpoints remain rejected under original monitor rule.',
        selection='Targeted additional epoch 2 minimizes the existing 100-row primary score before new generation; control uses the same epoch and 4828 updates.',
        evaluation_scope='Canonical 500 inner-VALIDATION rows; 100 reused development rows plus 400 previously ungenerated rows per checkpoint; not untouched TEST.',
        optimizer_updates=0,predictor_evaluated=False,test_accessed=False)
    return contract,train


def verify_inputs(root,contract):
    for relative,digest in {**contract['consumed_sha256'],**contract['code_sha256']}.items():
        _require(_sha(root/relative) == digest,f'Bound diagnostic input changed: {relative}')


def initialize(root,contract):
    output = root/OUTPUT
    path = output/'manifest.json'
    signature = _signature(contract)
    if path.exists():
        old = _read(path)
        _require(old['signature'] == signature and old['contract'] == contract,'Diagnostic run binding changed')
    else:
        _require(not any(p.name != 'queue.lock' for p in output.iterdir()),'Unbound diagnostic directory not empty')
        for relative in CODE:
            target = output/'source_snapshot'/relative
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/relative,target)
        for arm,info in contract['candidates'].items():
            destination = output/arm/f'epoch_{EPOCH:03d}.pt'
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(root/info['checkpoint'],destination)
        atomic_json(path,dict(signature=signature,contract=contract,created_at_utc=_utc()))
    for arm,info in contract['candidates'].items():
        _require(_sha(output/arm/f'epoch_{EPOCH:03d}.pt') == info['checkpoint_sha256'],'Copied checkpoint differs')
    return output


def produce(root,contract,train,output,arm,model,cooling):
    info,c = contract['candidates'][arm],contract['config']
    conditions = load_npz(root/contract['base']['source_conditions'])
    old_rows,fresh_rows = np.asarray(info['reused_rows']),np.asarray(info['fresh_rows'])
    norm = _read(root/NORMALIZATION)
    device = next(model.parameters()).device
    full_identity = dict(signature=_signature(contract),arm=arm,epoch=EPOCH,
        checkpoint_sha256=info['checkpoint_sha256'],canonical_rows=list(range(500)))
    fresh_identity = dict(parent=full_identity,canonical_rows=fresh_rows.tolist())
    fresh_folder = output/arm/'fresh_400'
    last_log = [time.monotonic()]
    def batch(start,end):
        rows = fresh_rows[start:end]
        noise = noise_for_rows(rows,train,c)
        torch.cuda.synchronize()
        began = time.monotonic()
        native = euler_from_noise(model,torch.from_numpy(noise).to(device),
            torch.from_numpy(conditions['xy_normalized'][rows]).to(device),
            torch.from_numpy(conditions['subject_index'][rows]).to(device),steps=100)
        original = export_original_units(native.cpu().numpy(),norm,train)
        torch.cuda.synchronize()
        return original,time.monotonic()-began,_array_sha(noise)
    def progress(done,cached,fresh_count,seconds):
        cooling.flush()
        left = (400-done)*seconds/fresh_count if fresh_count else None
        atomic_json(output/'progress.json',dict(arm=arm,fresh_saved=done,fresh_total=400,
            reused_samples=100,remaining_generation_seconds_current_arm=left,updated_at_utc=_utc()))
        if done == 400 or time.monotonic()-last_log[0] >= 30:
            suffix = '' if left is None else f'; current arm ~{left/60:.1f} min generation remaining'
            print(f'{arm} epoch 2: {done}/400 new, 100 reused{suffix}',flush=True)
            last_log[0] = time.monotonic()
    fresh_result = write_bank(fresh_folder/'bank',identity=fresh_identity,count=400,batch_size=4,
                              make_batch=batch,progress=progress,before_batch=cooling.check)
    old = np.load(root/info['source_monitor']/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
    fresh = np.load(fresh_folder/'bank/eeg.npy',mmap_mode='r',allow_pickle=False)
    elapsed = np.zeros(500,dtype=np.float64)
    for start in range(0,400,4):
        commit = _read(fresh_folder/'bank/commits'/f'{start:08d}.json')
        elapsed[fresh_rows[start:start+4]] = commit['generation_seconds']/4
    def merge(start,end):
        return (merge_rows(start,end,old_rows,old,fresh_rows,fresh),float(elapsed[start:end].sum()),
                _array_sha(noise_for_rows(np.arange(start,end),train,c)))
    try:
        full = write_bank(output/arm/f'final_epoch_{EPOCH:03d}'/'bank',identity=full_identity,count=500,
                          batch_size=4,make_batch=merge,before_batch=cooling.check)
    finally:
        old._mmap.close()
        fresh._mmap.close()
    _require(abs(full['generation_seconds']-fresh_result['generation_seconds']) < .01,'Generation timing accounting differs')
    return dict(reused=100,new=400,full=500,new_generation_seconds=fresh_result['generation_seconds'])


def report(root,contract,train,output,cooling):
    rows = np.arange(500)
    conditions,real,pc,groups = panel_context(root,contract,rows)
    baseline = cached_baseline(root,contract,train,output,rows,cooling)
    parent = _read(root/contract['parent_output']/'comparison_both.json')
    reports = {'zuna_epoch_017':baseline,
               'g8_memory_epoch_032':parent['reports']['g8_memory_epoch_032'],
               'real_vs_disjoint_real':parent['reports']['real_vs_disjoint_real']}
    features = {'zuna_epoch_017':load_npz(output/'baseline_500/features.npz')}
    for arm in ('control','targeted'):
        folder = output/arm/f'final_epoch_{EPOCH:03d}'
        reports[arm] = _read(folder/'report.json')
        features[arm] = load_npz(folder/'features.npz')
    with threadpool_limits(limits=train['cpu_threads']):
        paired = {f'targeted_minus_{name}':paired_subject_differences(real,features[name],features['targeted'],
                   conditions['subject_index'],groups,seed=20261125) for name in ('zuna_epoch_017','control')}
    result = dict(status='completed',signature=_signature(contract),reports=reports,paired_differences=paired,
        selection='Post-hoc diagnostic; no original acceptance rule was changed.',
        original_monitor_decisions={k:v['original_guard_decision'] for k,v in contract['candidates'].items()},
        new_generated_samples=800,reused_samples=200,evaluation_samples_per_arm=500,
        optimizer_updates=0,test_accessed=False,predictor_evaluated=False,production_bank_replaced=False,
        evaluation_scope=contract['evaluation_scope'],completed_at_utc=_utc())
    atomic_json(output/'comparison.json',result)
    lines = ['**بررسی تشخیصی ۵۰۰ نمونهٔ زونا پس از فاین‌تیون**','',
        'هر دو وزن مربوط به دورهٔ اضافهٔ دوم‌اند: ۴۸۲۸ به‌روزرسانی از وزن پایهٔ دورهٔ ۱۷.',
        'دورهٔ دوم هدفمند پیش از تولید جدید، از روی کمترین امتیاز ترکیبی در پنل ۱۰۰تایی تعیین شد؛ شاهد همان بودجه را دارد.',
        'هر دو در پایش اولیه رد شده‌اند. این بررسی تشخیصی، قاعدهٔ پذیرش قبلی را تغییر نمی‌دهد.',
        'مجموعهٔ ارزیابی: همان ۵۰۰ شرط اعتبارسنجی داخلی، ۲۰ شناسه و ۱۸ گروه محافظه‌کارانهٔ هویتی.',
        'برای هر وزن، ۱۰۰ خروجی قبلی بدون تغییر استفاده و فقط ۴۰۰ خروجی تازه تولید شد. تمام ردیف‌ها همان بذر و Euler100 را دارند.','',
        '| حالت | خطای کانال | خطای الگوی فرد | خطای PSD، دسی‌بل | خطای دامنهٔ متوسط افراد، درصد | رابطهٔ میانگین با نگاه |',
        '|---|---:|---:|---:|---:|---:|']
    for name,r in reports.items():
        s = r['summary']
        lines.append(f'| {name} | {s["channel_mae"]:.5f} | {s["subject_rmse"]:.5f} | {s["psd_rmse_db"]:.4f} | {s["macro_amplitude_error_percent"]:.2f} | {s["mean_gaze_mae"]:.5f} |')
    lines += ['','| حالت | اختلاف توان آلفا با واقعی، درصد | اختلاف توان بتا با واقعی، درصد | نزدیک‌ترین الگوی فرد در همین پنل، درصد |',
              '|---|---:|---:|---:|']
    for name,r in reports.items():
        b = r['metrics']['spectral']['bands']
        delta = [100*(b[k]['compared_mean_power']/b[k]['real_mean_power']-1) for k in ('alpha','beta')]
        lines.append(f'| {name} | {delta[0]:+.2f} | {delta[1]:+.2f} | {100*r["summary"]["nearest_subject_fraction"]:.0f} |')
    lines += ['','نزدیک‌ترین الگوی فرد، دقت طبقه‌بندی مستقل نیست؛ تغییرات درون فرد، تغییر نگاه را هم شامل می‌شود.',
        'مقایسه با شاهد، اثر اهداف کمکی را در همان تعداد به‌روزرسانی بررسی می‌کند. این بررسی پس از مشاهدهٔ پایش اولیه طراحی شده است.',
        'پنل توسعهٔ تکرارشده، TEST مستقل نیست. خطای مختصات و سود آموزش تخمین‌گر اندازه‌گیری نشده‌اند.',
        'بوت‌استرپ زوجی و جدول تک‌تک افراد در comparison.json ثبت شده‌اند. خطای کانال در بوت‌استرپ، میانگین خطای درون فرد است و با خطای تجمیع‌شدهٔ جدول یکسان نیست.']
    (output/'REPORT_FA.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    paths = [output/'comparison.json',output/'REPORT_FA.md']
    for arm in ('control','targeted'):
        folder = output/arm/f'final_epoch_{EPOCH:03d}'
        paths.extend(folder/p for p in ('report.json','bank/eeg.npy','conditions.npz','features.npz'))
    complete = dict(status='completed',signature=_signature(contract),report=str(output/'REPORT_FA.md'),
                    sha256={p.relative_to(output).as_posix():_sha(p) for p in paths},new_generated_samples=800,
                    optimizer_updates=0,test_accessed=False)
    atomic_json(output/'result.json',complete)
    return complete


def run(root,command='run'):
    root = Path(root).resolve()
    contract,train = preflight(root)
    if command == 'check':
        return dict(status='ready',signature=_signature(contract),epoch=EPOCH,new_samples_per_arm=400,
                    reused_samples_per_arm=100,optimizer_updates=0,test_accessed=False,
                    estimate_minutes_including_rest=[70,90],output=str(root/OUTPUT))
    cancelled = [False]
    handler = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT,lambda *_:cancelled.__setitem__(0,True))
    try:
        with _queue_lock(root/'artifacts/c_zuna_gpu_lock'),_queue_lock(root/OUTPUT):
            output = initialize(root,contract)
            if (output/'result.json').exists():
                result = _read(output/'result.json')
                _require(result['signature'] == _signature(contract),'Diagnostic result binding changed')
                for path,digest in result['sha256'].items():
                    _require(_sha(output/path) == digest,'Diagnostic result changed')
                return result
            cooling = CoolingBudget(output/'cooling.json',3600,600,cancelled=lambda:cancelled[0])
            try:
                for arm in ('targeted','control'):
                    report_path = output/arm/f'final_epoch_{EPOCH:03d}'/'report.json'
                    if report_path.exists():
                        prior = _read(report_path)
                        _require(prior['identity']['signature'] == _signature(contract),'Completed panel signature differs')
                        for path,digest in prior['sha256'].items():
                            _require(_sha(report_path.parent/path) == digest,'Completed diagnostic panel changed')
                        print(f'{arm}: verified existing 500-row panel, no regeneration.',flush=True)
                        continue
                    cooling.check()
                    device = runtime(train)
                    model = load_model(root,contract['base'],train,device)
                    try:
                        saved = torch.load(output/arm/f'epoch_{EPOCH:03d}.pt',map_location='cpu',weights_only=True)
                        _require(saved['identity'] == contract['candidates'][arm]['original_identity']
                                 and saved['epoch'] == EPOCH and saved['optimizer_updates'] == 4828,'Diagnostic checkpoint metadata differs')
                        model.load_trainable_state(saved['adapters'])
                        del saved
                        model.eval()
                        produce(root,contract,train,output,arm,model,cooling)
                        evaluate_checkpoint(root,contract,train,output,arm,EPOCH,model,np.arange(500),cooling,cooling.check)
                    finally:
                        del model
                        torch.cuda.empty_cache()
                verify_inputs(root,contract)
                return report(root,contract,train,output,cooling)
            except KeyboardInterrupt:
                return dict(status='paused',resume='Run the same diagnostic command; committed rows are retained.')
            finally:
                cooling.finish()
    finally:
        signal.signal(signal.SIGINT,handler)
