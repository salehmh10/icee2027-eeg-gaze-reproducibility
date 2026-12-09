"""Resumable CPU signal audit, never model inference/training/generation.

Feature chunks are immutable, identity-bound and checksum-verified. Streaming
within-window correlation/covariance sums are saved atomically in one state
file. A killed process loses at most one chunk's extraction; committed chunks
and the previous complete matrix state remain intact. Default real access is
generator inner TRAIN only; full estimator TRAIN is an explicit separate run.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from threadpoolctl import threadpool_limits

from . import c_full_bank_signal_inputs as inputs
from . import c_full_bank_signal_metrics as metrics
from .c_generator_control import atomic_json
from .c_generator_training import _read, _sha, _signature, _utc, _queue_lock
from .c_generator_validation import _atomic_npz, _cached_npz, _cached_report, _atomic_text

CONFIG = 'configs/c_full_bank_signal_audit_v1.json'
OUTPUT = 'artifacts/c_full_bank_signal_audit_v1'
CODE = (CONFIG, 'scripts/c_69_audit_full_banks.py',
        'src/eeg_gaze/c_full_bank_signal_audit.py', 'src/eeg_gaze/c_full_bank_signal_inputs.py',
        'src/eeg_gaze/c_full_bank_signal_metrics.py', 'src/eeg_gaze/c_generator_validation_metrics.py',
        'src/eeg_gaze/c_generator_validation.py', 'src/eeg_gaze/c_generator_training.py',
        'src/eeg_gaze/c_generator_control.py', 'src/eeg_gaze/c_generator_data.py',
        'src/eeg_gaze/development_data.py', 'scripts/c_14_train_ratios_compatible.py')
GRID = tuple(f'{v}_{h}' for v in ('top','middle','bottom') for h in ('left','center','right'))+('offscreen',)
TRANSIENT = {'correlation', 'correlation_valid', 'covariance'}
GIB = 1024**3


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _config(root):
    c = _read(root/CONFIG)
    require(c['schema_version'] == 1 and c['output'] == OUTPUT and c['banks'] == ['g8','zuna'], 'Audit configuration identity differs')
    require((c['training_steps'],c['model_inferences'],c['generated_samples']) == (0,0,0)
            and c['outer_validation_access'] is c['outer_test_access'] is False, 'Audit cannot train or access held-out outer data')
    require(c['cpu_threads'] in range(1,9) and c['batch_size'] in range(1,65)
            and c['chunk_size'] in range(32,1025) and c['minimum_group_rows'] >= 5, 'Invalid bounded audit settings')
    return c


def _contract(root, include_full_estimator_train):
    c = _config(root)
    source = inputs.preflight(root, include_full_estimator_train=include_full_estimator_train, verify_eeg_hashes=False)
    return dict(schema_version=1, config=c, inputs=source,
                code_sha256={p:_sha(root/p) for p in CODE},
                scope='Full production banks; descriptive TRAIN fidelity, no predictor utility evaluation',
                source_units='original_archive_eeg_units; physical microvolt unit not asserted',
                matrix_definition='Average within-window covariance (divisor 500) and valid channel correlations',
                temporal_lags_samples=list(metrics.AUTOCORRELATION_LAGS),
                temporal_lags_ms=[2*v for v in metrics.AUTOCORRELATION_LAGS],
                PSD_hz=[2,44], synthetic_up_sampling_note='Zuna bank already resampled 256->500 Hz; no inverse normalization is repeated')


def _destination(root, full):
    return root/OUTPUT/('with_full_estimator_train' if full else 'matched_train')


def check(root, include_full_estimator_train=False):
    root=Path(root).resolve(); contract=_contract(root, include_full_estimator_train)
    destination=_destination(root,include_full_estimator_train)
    expected=1.6 if not include_full_estimator_train else 2.3
    free=shutil.disk_usage(root).free/GIB
    return dict(status='ready' if free>=expected else 'insufficient_estimated_output_space',
                output=str(destination), signature=_signature(contract),
                datasets={k:v['count'] for k,v in contract['inputs']['datasets'].items()},
                cpu_threads=contract['config']['cpu_threads'], estimated_additional_disk_GiB=expected,
                free_disk_GiB=round(free,2), access_policy=contract['inputs']['access_policy'],
                EEG_rows_decoded=0, training_started=False, model_inferences=0,
                completed=(destination/'summary.json').exists(),
                note='Metadata/header-only readiness. Full input hashes are verified before decoding during run.')


def _array_digest(arrays):
    h=hashlib.sha256()
    for key in sorted(arrays):
        if key=='payload_sha256': continue
        value=np.asarray(arrays[key]); require(value.dtype.kind!='O','Object arrays forbidden')
        h.update(key.encode());h.update(value.dtype.str.encode());h.update(str(value.shape).encode())
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def save_state(path, state):
    payload={**state,'payload_sha256':np.array(_array_digest(state))}
    needed=sum(v.nbytes for v in payload.values())+1024*1024
    if shutil.disk_usage(path.parent).free < needed:
        raise OSError(28,'Not enough space for the next atomic matrix-state file; previous state is unchanged.')
    _atomic_npz(path,payload)


def load_state(path, identity):
    with np.load(path,allow_pickle=False) as z: value={k:z[k] for k in z.files}
    require(str(value['payload_sha256']) == _array_digest(value),'Streaming state checksum differs; do not discard the cache')
    require(str(value['identity'])==identity,'Streaming state belongs to another protocol')
    return {k:v for k,v in value.items() if k!='payload_sha256'}


def empty_state(identity, subjects, channels, mode_count):
    groups=np.array([s+'|'+g for s in sorted(set(map(str,subjects))) for g in GRID])
    pairs=channels*(channels-1)//2
    return dict(identity=np.array(identity),end=np.array(0),groups=groups,channels=np.array(channels),
        corr_sum=np.zeros((mode_count,len(groups),pairs)),corr_weight=np.zeros((mode_count,len(groups),pairs)),
        cov_sum=np.zeros((mode_count,len(groups),pairs+channels)),weight_sum=np.zeros((mode_count,len(groups))),
        row_count=np.zeros((mode_count,len(groups)),dtype=np.int64),feature_seconds=np.array(0.))


def accumulate(state, extended, xy, subjects, weights):
    channels=int(state['channels']); upper=np.triu_indices(channels,1)
    corr=extended['correlation'][:,upper[0],upper[1]].astype(np.float64)
    cov_upper=np.triu_indices(channels,0)
    cov=extended['covariance'][:,cov_upper[0],cov_upper[1]].astype(np.float64)
    good=extended['correlation_valid'][:,upper[0]] & extended['correlation_valid'][:,upper[1]]
    group_keys=np.char.add(np.char.add(np.asarray(subjects).astype(str),'|'),metrics.screen_grid(xy))
    indices={str(v):i for i,v in enumerate(state['groups'])}
    weights=np.asarray(weights,dtype=float)
    require(weights.shape==(len(xy),len(state['weight_sum'])) and np.isfinite(weights).all()
            and (weights>=0).all(),'Invalid streaming weights')
    for key in np.unique(group_keys):
        require(str(key) in indices,'Unexpected person or gaze region')
        selected=group_keys==key; g=indices[str(key)]
        for mode in range(weights.shape[1]):
            w=weights[selected,mode]
            state['row_count'][mode,g]+=int(np.count_nonzero(w))
            state['corr_sum'][mode,g]+=np.sum(corr[selected]*good[selected]*w[:,None],axis=0)
            state['corr_weight'][mode,g]+=np.sum(good[selected]*w[:,None],axis=0)
            state['cov_sum'][mode,g]+=np.sum(cov[selected]*w[:,None],axis=0)
            state['weight_sum'][mode,g]+=w.sum()


def real_half_weights(meta, seed):
    split=metrics.matched_real_halves(meta['xy_pixels'],meta['subject_id'],
        recording_groups=meta.get('recording_id'),seed=seed)
    n=len(meta['source_index']); weights=np.zeros((n,2))
    left=np.zeros(n,bool); right=np.zeros(n,bool)
    left[split['left_indices']]=True;right[split['right_indices']]=True
    subjects=meta['subject_id']; grids=metrics.screen_grid(meta['xy_pixels'])
    for row in split['strata']:
        if row['both_present']:
            selected=(subjects==row['subject'])&(grids==row['grid'])
            target=min(row['left_rows'],row['right_rows'])
            weights[selected&left,0]=target/row['left_rows']
            weights[selected&right,1]=target/row['right_rows']
    require(weights.sum(axis=0).min()>0,'Recording-block real reference has no common strata')
    info={k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in split.items()}
    info.update(weighting='Equal total weight per common person x 9-grid stratum; zero weight for unmatched strata',
                retained_rows=[int(np.count_nonzero(weights[:,i])) for i in (0,1)],
                weight_sums=weights.sum(axis=0).tolist(), limitations='Descriptive grouped reference; not independent replicates or exact continuous-gaze matches')
    return weights, info


def dataset_weights(name, meta, real_meta, counts, half_weights):
    if name=='real_train':
        return np.column_stack(([counts[int(i)] for i in meta['source_index']],np.ones(len(meta['source_index'])),half_weights))
    if name in ('g8','zuna'):
        return np.column_stack((np.ones(len(meta['source_index'])),[1/counts[int(i)] for i in meta['source_index']]))
    return np.ones((len(meta['source_index']),2))


def cache_dataset(root, contract, destination, name, weights, *, batch_reader=None, metadata_override=None, channels=128):
    """Bounded extraction. Injectable reader is for isolated fixture tests only."""
    cfg=contract['config']; source=contract['inputs']; signature=_signature(contract)
    meta=inputs.metadata(root,source,name) if metadata_override is None else metadata_override
    count=len(meta['source_index']); directory=destination/'features'/name; directory.mkdir(parents=True,exist_ok=True)
    identity=_signature(dict(signature=signature,name=name,weights_sha256=hashlib.sha256(np.ascontiguousarray(weights).tobytes()).hexdigest()))
    state_path=directory/'matrix_state.npz'
    state=load_state(state_path,identity) if state_path.exists() else empty_state(identity,meta['subject_id'],channels,weights.shape[1])
    require(0<=int(state['end'])<=count and (int(state['end'])%cfg['chunk_size']==0 or int(state['end'])==count),'Bad resume row boundary')
    parts={}; metadata_parts={}; last_log=time.monotonic(); fresh_rows=0; fresh_seconds=0.
    for start in range(0,count,cfg['chunk_size']):
        end=min(start+cfg['chunk_size'],count); cache_name=f'chunk_{start:08d}'
        cache_identity=dict(signature=signature,name=name,start=start,end=end)
        advanced=end<=int(state['end'])
        built=None
        if not advanced:
            require(start==int(state['end']),'Noncontiguous matrix-state progress')
            began=time.monotonic(); batch_parts={}; batch_meta={}; seen=0
            reader=(inputs.batches(root,source,name,start,end,cfg['batch_size']) if batch_reader is None else batch_reader(start,end))
            try:
                for eeg,info in reader:
                    n=len(eeg); require(n>0 and seen+n<=end-start,'Reader returned extra rows')
                    require(np.array_equal(info['source_index'],meta['source_index'][start+seen:start+seen+n])
                            and np.array_equal(info['subject_id'],meta['subject_id'][start+seen:start+seen+n]),'Reader row alignment differs')
                    features=metrics.extract_extended(eeg)
                    accumulate(state,features,info['xy_pixels'],info['subject_id'],weights[start+seen:start+seen+n])
                    for key,value in features.items():
                        if key not in TRANSIENT: batch_parts.setdefault(key,[]).append(value)
                    for key,value in info.items():
                        if value is not None: batch_meta.setdefault(key,[]).append(np.asarray(value))
                    seen+=n
            finally:
                if hasattr(reader,'close'):reader.close()
            require(seen==end-start,'Reader returned an incomplete chunk')
            built={key:np.concatenate(value) for key,value in batch_parts.items()}
            built.update({'meta_'+key:np.concatenate(value) for key,value in batch_meta.items()})
            elapsed=time.monotonic()-began
        def builder():
            require(built is not None,'Committed matrix state is missing its feature chunk')
            return built
        piece=_cached_npz(directory,cache_name,cache_identity,builder)
        if built is not None:
            require(set(piece)==set(built) and all(np.array_equal(piece[k],built[k]) for k in piece),'Recovered feature chunk differs from original input')
            state['end']=np.array(end);state['feature_seconds']+=elapsed
            save_state(state_path,state)
            fresh_rows+=end-start;fresh_seconds+=elapsed
        for key,value in piece.items():
            require(len(value)==end-start,'Malformed feature-cache row count')
            target=metadata_parts if key.startswith('meta_') else parts
            target.setdefault(key[5:] if key.startswith('meta_') else key,[]).append(value)
        if end==count or time.monotonic()-last_log>=15:
            eta=(count-end)*fresh_seconds/fresh_rows if fresh_rows else None
            atomic_json(destination/'progress.json',dict(stage='features',dataset=name,saved_rows=end,total_rows=count,
                feature_only_remaining_seconds=eta,updated_at_utc=_utc()))
            suffix=f'; feature ETA ~{eta/60:.1f} min' if eta is not None else '; verified cache'
            print(f'{name}: features {end}/{count}{suffix}',flush=True);last_log=time.monotonic()
    return ({k:np.concatenate(v) for k,v in parts.items()},
            {k:np.concatenate(v) for k,v in metadata_parts.items()},state)


def matrix_comparison(real_state, fake_state, real_mode, fake_mode, minimum_rows=10):
    require(int(real_state['channels'])==int(fake_state['channels']),'Matrix channel mismatch')
    def selectors(state,kind,key):
        subjects=np.array([str(v).split('|')[0] for v in state['groups']])
        grids=np.array([str(v).split('|')[1] for v in state['groups']])
        if kind=='global':return np.ones(len(subjects),bool)
        if kind=='person':return subjects==key
        if kind=='grid':return grids==key
        return state['groups']==key
    def item(kind,key):
        rm=selectors(real_state,kind,key);fm=selectors(fake_state,kind,key)
        rn=float(real_state['weight_sum'][real_mode,rm].sum());fn=float(fake_state['weight_sum'][fake_mode,fm].sum())
        rrows=int(real_state['row_count'][real_mode,rm].sum());frows=int(fake_state['row_count'][fake_mode,fm].sum())
        if min(rrows,frows)<minimum_rows:return dict(available=False,real_rows=rrows,compared_rows=frows,real_weight=rn,compared_weight=fn)
        rc=real_state['corr_weight'][real_mode,rm].sum(0);fc=fake_state['corr_weight'][fake_mode,fm].sum(0)
        r=np.divide(real_state['corr_sum'][real_mode,rm].sum(0),rc,out=np.zeros_like(rc),where=rc>0)
        f=np.divide(fake_state['corr_sum'][fake_mode,fm].sum(0),fc,out=np.zeros_like(fc),where=fc>0)
        valid=(rc>0)&(fc>0)
        rv=real_state['cov_sum'][real_mode,rm].sum(0)/rn;fv=fake_state['cov_sum'][fake_mode,fm].sum(0)/fn
        cu=np.triu_indices(int(real_state['channels']),0)
        symmetry=np.where(cu[0]==cu[1],1.,2.)
        denominator=np.sqrt(np.sum(symmetry*rv**2))
        return dict(available=True,real_rows=rrows,compared_rows=frows,real_weight=rn,compared_weight=fn,valid_undirected_channel_pairs=int(valid.sum()),
            correlation_mae=float(np.abs(f[valid]-r[valid]).mean()) if valid.any() else None,
            covariance_mae_original_units_squared=float(np.sum(symmetry*np.abs(fv-rv))/symmetry.sum()),
            covariance_relative_frobenius=float(np.sqrt(np.sum(symmetry*(fv-rv)**2))/denominator) if denominator>1e-12 else None,
            covariance_scope='Complete within-window covariance matrix including diagonal; symmetric-pair multiplicity retained')
    keys=sorted(set(map(str,real_state['groups']))|set(map(str,fake_state['groups'])))
    subjects=sorted({v.split('|')[0] for v in keys})
    return dict(global_metrics=item('global',None),per_subject={s:item('person',s) for s in subjects},
                per_grid={g:item('grid',g) for g in GRID},per_subject_grid={k:item('joint',k) for k in keys})


def channel_arrays(real, fake, rm, fm, rw, fw):
    """Readable feature maps and associations; all scale/floors come from real."""
    output={};floor=metrics._power_floor(real,weights=rw)
    for key in ('mean','std','rms','psd','bandpower','peak_abs','absolute_quantiles'):
        r=metrics.weighted_moments(real[key],rw);f=metrics.weighted_moments(fake[key],fw)
        for label,values in (('real_mean',r['mean']),('compared_mean',f['mean']),('real_variance',r['variance']),('compared_variance',f['variance'])):
            output[key+'_'+label]=values
    for label,feat,meta,w in (('real',real,rm,rw),('compared',fake,fm,fw)):
        valid=feat['autocorrelation_valid'];values=feat['autocorrelation'].astype(np.float64)
        vw=valid*np.asarray(w)[:,None,None];total=vw.sum(0)
        mean=np.divide((vw*values).sum(0),total,out=np.zeros_like(total),where=total>0)
        variance=np.divide((vw*(values-mean)**2).sum(0),total,out=np.zeros_like(total),where=total>0)
        output['autocorrelation_'+label+'_mean']=mean
        output['autocorrelation_'+label+'_variance']=variance
        output['autocorrelation_'+label+'_valid_weight']=total
        output['autocorrelation_'+label+'_valid']=total>0
        gaze=metrics.conditional_gaze_statistics(feat,meta['xy_pixels'],meta['subject_id'],weights=w,power_floor=floor)
        for family,values in gaze.items():
            for statistic,array in values.items():output[f'gaze_{label}_{family}_{statistic}']=array
    output['channel_names']=np.array(inputs.CHANNEL_NAMES[:real['mean'].shape[1]])
    output['power_floor']=np.array(floor)
    return output


def _compare(real,fake,rm,fm,rs,fs,rw,fw,rmode,fmode,cfg):
    report=metrics.grouped_comparison(real,fake,rm['xy_pixels'],fm['xy_pixels'],rm['subject_id'],fm['subject_id'],
        real_weights=rw,compared_weights=fw,minimum_rows=cfg['minimum_group_rows'])
    report['channel_matrices']=matrix_comparison(rs,fs,rmode,fmode,cfg['minimum_group_rows'])
    for metric in ('psd_rmse_db','psd_shape_rmse_db'):
        vals=[v[metric] for v in report['per_subject'].values() if v.get('available') and metric in v]
        report.setdefault('equal_subject_macro',{})[metric]=float(np.mean(vals)) if vals else None
    report['interpretation']='Descriptive feature mismatch; not gaze prediction accuracy, waveform reconstruction, causal connectivity or proof of memorization.'
    return report


def _write_human_report(destination, summary, reports):
    lines=['بررسی کامل بانک‌های G8 نسخهٔ دوم و زونای هدفمند',
        'این گزارش ویژگی‌های سیگنالی بانک‌های موجود را بررسی می‌کند؛ خروجی تخمین‌گر یا دقت نگاه نیست.',
        'واحد دامنه همان واحد آرشیو است؛ واحد میکروولت بدون تأیید مستقل ادعا نمی‌شود.',
        'طیف: ۲ تا ۴۴ هرتز. خودهم‌بستگی: فاصله‌های ۲، ۱۰، ۲۰، ۵۰ و ۱۰۰ میلی‌ثانیه.',
        'هم‌بستگی/کوواریانس: میانگین ماتریس درون هر پنجره، با مدیریت کانال‌های ثابت.',
        'مرجع اصلی: ۹۶۵۶ ردیف آموزش داخلی مولد، وزن‌خورده مطابق ۱۳۷۹۳ شرط هر بانک.',
        'دو دید: توزیع واقعی بانک مصرف‌شده در آموزش؛ و وزن مساوی به هر شرط منبع یکتا.',
        'شرط تکراری، مشاهدهٔ واقعی مستقل یا موج هدفِ جفت‌شده نیست.',
        'افراد بانک، افراد TRAIN هستند؛ اختلافشان علت مستقیم خطای افراد اعتبارسنجی بیرونی را اثبات نمی‌کند.',
        'پنل‌های تاریخی ۵۰۰تایی اعتبارسنجی داخلی تغییر نکرده‌اند و این گزارش جایگزین شاهد خارج از TRAIN نیست.',
        'هیچ آموزش، تولید داده، اجرای تخمین‌گر، کالیبراسیون یا دسترسی به اعتبارسنجی/تست بیرونی انجام نشده است.',
        'خواندن تست داخلی مولد در این اجرا: '+str(summary['access_policy']['generator_inner_test']),
        '', 'نتایج اصلی؛ کمتر بودن خطا لزوماً به معنی سود بیشتر برای تخمین‌گر نیست:',
        'مقایسه | خطای طیف dB | خطای همبستگی کانال | اختلاف رابطه میانگین سیگنال و نگاه x | y']
    for name,r in reports.items():
        g=r['global'];m=r['channel_matrices']['global_metrics'];q=g.get('gaze',{}).get('mean',{})
        lines.append(f'{name} | {g.get("psd_rmse_db")} | {m.get("correlation_mae")} | {q.get("x",{}).get("correlation_mae")} | {q.get("y",{}).get("correlation_mae")}')
    for name in ('g8_bank_weighted','zuna_bank_weighted'):
        if name not in reports:continue
        report=reports[name]
        for kind,label in (('per_subject','هر فرد'),('per_grid','هر ناحیه')):
            lines.extend(['',name+' — '+label,'گروه | تعداد واقعی یکتا | تعداد مصنوعی | خطای طیف dB | خطای همبستگی کانال | اختلاف نگاه x | اختلاف نگاه y'])
            for group,row in report[kind].items():
                if not row.get('available'):
                    lines.append(f'{group} | نمونه ناکافی: واقعی {row.get("real_rows")}, مصنوعی {row.get("compared_rows")}')
                    continue
                matrix=report['channel_matrices'][kind].get(group,{})
                gaze=row.get('gaze',{}).get('mean',{})
                lines.append(f'{group} | {row["real_rows"]} | {row["compared_rows"]} | {row.get("psd_rmse_db")} | {matrix.get("correlation_mae")} | {gaze.get("x",{}).get("correlation_mae")} | {gaze.get("y",{}).get("correlation_mae")}')
    lines.extend(['','گزارش‌های JSON شامل کل، هر فرد، هر ناحیه و هر فرد×ناحیه‌اند. سلول‌های کم‌نمونه با تعداد و وضعیت unavailable نگه داشته می‌شوند.',
        'فایل channel_maps.npz نقشهٔ ویژگی هر کانال/باند و رابطهٔ جداگانهٔ x و y را نگه می‌دارد.',
        'واقعی در برابر واقعی: دو بخش جدا از نظر گروه ثبت، با وزن برابر در نواحی مشترک فرد×نگاه؛ اختلاف نگاه پیوسته ممکن است باقی بماند و استقلال آماری ادعا نمی‌شود.',
        'نتیجهٔ تکرار شرط فقط تنوع میان دو تولید را توصیف می‌کند و درست‌بودن آن تنوع را ثابت نمی‌کند.',
        'هیچ انتخاب خودکار مولد، عبور/رد خودکار یا ادعای معنی‌داری آماری انجام نشده است.'])
    _atomic_text(destination/'REPORT_FA.txt','\n'.join(lines)+'\n')


def write_figures(destination,reports):
    """Scientific plots generated by the user's run, from cached scalar reports."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    available=[name for name in ('g8_bank_weighted','zuna_bank_weighted') if name in reports]
    if len(available)!=2:return []
    specs=[('PSD error (dB)',lambda r,g:r['per_grid'][g].get('psd_rmse_db')),
           ('Channel-correlation MAE',lambda r,g:r['channel_matrices']['per_grid'][g].get('correlation_mae')),
           ('Mean-signal / gaze-x mismatch',lambda r,g:r['per_grid'][g].get('gaze',{}).get('mean',{}).get('x',{}).get('correlation_mae')),
           ('Mean-signal / gaze-y mismatch',lambda r,g:r['per_grid'][g].get('gaze',{}).get('mean',{}).get('y',{}).get('correlation_mae'))]
    fig,axes=plt.subplots(4,2,figsize=(10,14),layout='constrained')
    for row,(title,getter) in enumerate(specs):
        values=[]
        for name in available:
            result=[]
            for g in GRID[:9]:
                try:v=getter(reports[name],g)
                except KeyError:v=None
                result.append(float(v) if v is not None else np.nan)
            values.append(np.array(result).reshape(3,3))
        finite=np.concatenate([v[np.isfinite(v)] for v in values]);upper=max(float(finite.max()),1e-8) if finite.size else 1.
        for col,value in enumerate(values):
            ax=axes[row,col];im=ax.imshow(value,cmap='YlOrRd',vmin=0,vmax=upper)
            for (iy,ix),v in np.ndenumerate(value):
                ax.text(ix,iy,f'{v:.3f}' if np.isfinite(v) else 'n/a',ha='center',va='center',fontsize=12,
                        color='white' if np.isfinite(v) and v>upper*.72 else 'black')
            ax.set_xticks(range(3),['Left','Center','Right']);ax.set_yticks(range(3),['Top','Middle','Bottom'])
            ax.set_title(('G8 v2' if col==0 else 'Zuna targeted')+'\n'+title,fontsize=11)
            ax.tick_params(length=0)
        fig.colorbar(im,ax=axes[row,:],shrink=.75)
    fig.suptitle('Full-bank signal diagnostics by measured gaze region\nMatched generator-TRAIN reference; lower mismatch is better',fontsize=15)
    fig.supxlabel('13,793 synthetic rows per bank; 9,656 unique real TRAIN references weighted by source-condition multiplicity.\nThese are signal diagnostics, not gaze-estimator accuracy.',fontsize=9)
    paths=[]
    for ext in ('png','svg'):
        path=destination/f'spatial_signal_diagnostics.{ext}';fig.savefig(path,dpi=160,facecolor='white');paths.append(path)
    plt.close(fig)
    return paths


def run(root, include_full_estimator_train=False):
    root=Path(root).resolve(); contract=_contract(root,include_full_estimator_train)
    destination=_destination(root,include_full_estimator_train);signature=_signature(contract);cfg=contract['config']
    with _queue_lock(destination), threadpool_limits(limits=cfg['cpu_threads']):
        began=time.monotonic();manifest=destination/'manifest.json'
        if manifest.exists():require(_read(manifest)['contract']==contract,'Inputs, code or scope changed; old output is protected')
        else:
            needed=(1.6 if not include_full_estimator_train else 2.3)*GIB
            if shutil.disk_usage(root).free<needed:raise OSError(28,'Insufficient estimated space for new audit features/state; see check output')
            atomic_json(manifest,dict(signature=signature,contract=contract,created_at_utc=_utc()))
            for path,digest in contract['code_sha256'].items():
                out=destination/'source_snapshot'/path;out.parent.mkdir(parents=True,exist_ok=True)
                out.write_bytes((root/path).read_bytes());require(_sha(out)==digest,'Code snapshot mismatch')
        summary_path=destination/'summary.json'
        if summary_path.exists():
            saved=_read(summary_path);require(saved['signature']==signature,'Completed audit identity differs')
            for path,digest in saved['artifact_sha256'].items():require(_sha(destination/path)==digest,'Completed report changed')
            print('SKIP verified completed audit; no signals reprocessed.',flush=True)
            return {k:v for k,v in saved.items() if k!='artifact_sha256'}
        source=contract['inputs'];rm=inputs.metadata(root,source,'real_train');gm=inputs.metadata(root,source,'g8')
        counts=Counter(map(int,gm['source_index']));half,half_info=real_half_weights(rm,cfg['seed'])
        atomic_json(destination/'real_reference_halves.json',half_info)
        weights={}; data={};metadata={};states={}
        for name in source['dataset_order']:
            meta=inputs.metadata(root,source,name)
            weights[name]=dataset_weights(name,meta,rm,counts,half)
            print(f'Extract/check {name}: {source["datasets"][name]["count"]} windows; CPU only.',flush=True)
            data[name],metadata[name],states[name]=cache_dataset(root,contract,destination,name,weights[name])
        reports={};real=data['real_train'];rm=metadata['real_train'];rs=states['real_train']
        jobs=[('real_vs_real','real_train','real_train',2,3)]
        for name in ('g8','zuna'):
            jobs.extend([(name+'_bank_weighted','real_train',name,0,0),(name+'_condition_balanced','real_train',name,1,1)])
            if include_full_estimator_train:jobs.append((name+'_vs_full_estimator_train','real_estimator_train',name,0,0))
        for index,(name,rname,fname,rmode,fmode) in enumerate(jobs,1):
            print(f'Statistics {index}/{len(jobs)}: {name}; person and gaze groups.',flush=True)
            atomic_json(destination/'progress.json',dict(stage='statistics',comparison=name,index=index,total=len(jobs),updated_at_utc=_utc()))
            rw=weights[rname][:,rmode];fw=weights[fname][:,fmode]
            report=_cached_report(destination/'comparisons',name,dict(signature=signature,comparison=name),lambda:
                _compare(data[rname],data[fname],metadata[rname],metadata[fname],states[rname],states[fname],rw,fw,rmode,fmode,cfg))
            reports[name]=report
            _cached_npz(destination/'comparisons'/name,'channel_maps',dict(signature=signature,comparison=name),lambda:
                channel_arrays(data[rname],data[fname],metadata[rname],metadata[fname],rw,fw))
        for name in ('g8','zuna'):
            def repeat_report():
                report=metrics.repeated_condition_report(data[name],metadata[name]['source_index'],xy=metadata[name]['xy_pixels'],subjects=metadata[name]['subject_id'])
                hashes=data[name]['waveform_sha256']; unique,frequencies=np.unique(hashes,return_counts=True)
                report.update(exact_real_train_waveform_matches=int(np.isin(hashes,real['waveform_sha256']).sum()),
                    generated_duplicate_rows_beyond_first=int(np.sum(frequencies-1)),unique_generated_waveforms=len(unique),
                    exact_hash_limitation='No exact match does not rule out near-copying; pair feature distances are not reconstruction errors.')
                return report
            _cached_report(destination/'comparisons',name+'_repeated_conditions',dict(signature=signature,bank=name),repeat_report)
        summary=dict(status='completed',signature=signature,finished_at_utc=_utc(),current_invocation_seconds=time.monotonic()-began,
            datasets={k:v['count'] for k,v in source['datasets'].items()},access_policy=source['access_policy'],
            training_started=False,model_inferences=0,generated_samples=0,
            comparison_names=list(reports),output=str(destination))
        _write_human_report(destination,summary,reports)
        figures=write_figures(destination,reports)
        files=[p for p in (destination/'comparisons').rglob('*') if p.is_file() and p.suffix in ('.json','.npz')]+figures
        files.extend([destination/'REPORT_FA.txt',destination/'real_reference_halves.json'])
        summary['artifact_sha256']={p.relative_to(destination).as_posix():_sha(p) for p in files}
        atomic_json(summary_path,summary);atomic_json(destination/'progress.json',dict(stage='completed',updated_at_utc=_utc()))
        return {k:v for k,v in summary.items() if k!='artifact_sha256'}
