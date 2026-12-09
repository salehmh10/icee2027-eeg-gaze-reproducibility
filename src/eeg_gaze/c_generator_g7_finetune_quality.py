"""Reuse one sampled panel for signal, identity, gaze and diversity diagnostics."""
import numpy as np
from scipy.signal import welch

from .c_generator_control import atomic_json
from .c_generator_training import _read, _require, _utc
from .c_generator_quality import (sample_ddim, quality_metrics, _within_subject_correlations, BANDS)


def extra_metrics(real, fake, gaze, subjects):
    """Descriptive variation across panel rows, not fixed-condition diversity."""
    features = []
    for eeg in (real, fake):
        frequencies, psd = welch(eeg,fs=500.,window='hann',nperseg=250,noverlap=125,
                                 detrend='constant',scaling='density',axis=-1)
        bands=[]
        for name,low,high in BANDS:
            keep=(frequencies>=low) & ((frequencies<=high) if name=='gamma' else (frequencies<high))
            bands.append(10*np.log10(np.maximum(psd[...,keep].sum(-1)*2.,1e-12)))
        features.append(np.stack(bands,-1).reshape(len(eeg),-1))
    reference_scale=features[0].std(0)
    reference_scale=np.maximum(reference_scale,max(float(np.median(reference_scale))*.01,1e-6))
    variances=[]
    for feature in features:
        centered=feature.copy()
        for subject in np.unique(subjects):
            keep=subjects==subject; centered[keep]-=centered[keep].mean(0)
        variances.append(float(np.mean((centered/reference_scale)**2)))
    moments={}
    for name,operation in (('mean',np.mean),('std',np.std)):
        a,valid=_within_subject_correlations(operation(real,axis=-1),gaze,subjects)
        b,_=_within_subject_correlations(operation(fake,axis=-1),gaze,subjects)
        moments[name+'_gaze_correlation_mae']=float(np.abs(a[valid]-b[valid]).mean()) if valid.any() else None
    return dict(within_subject_log_band_variance_ratio=variances[1]/variances[0] if variances[0]>0 else None,
        **moments,interpretation='Across-window, within-subject feature variation includes different gaze conditions; not repeated-condition diversity or predictor accuracy.')


def quality(model,epoch,panel,data,alpha_bar,config,device,destination,signature,boundary):
    import torch
    directory=destination/'quality';directory.mkdir(exist_ok=True)
    path=directory/f'epoch_{epoch:03d}.json'
    sources=data.validation.source_indices[panel].tolist()
    sampling=dict(method='ddim_velocity',eta=0.,steps=config['quality']['sampling_steps'],
        noise_seed=config['quality']['sampling_seed'],batch_size=config['batch_size'],precision='float32',signal_clipping=False)
    if path.exists():
        previous=_read(path)
        _require(previous['signature']==signature and previous['epoch']==epoch
                 and previous['source_indices']==sources and previous['sampling']==sampling,'Quality panel binding changed')
        return previous
    print(f'{destination.name}: quality panel {epoch}, 100 windows, DDIM250.',flush=True)
    batch=data.validation.get_batch(panel)
    def safe_boundary():
        torch.cuda.synchronize();boundary()
    fake=sample_ddim(model,alpha_bar=alpha_bar,gaze=batch['xy'],subjects=batch['subject_index'],device=device,
        batch_size=config['batch_size'],seed=config['quality']['sampling_seed'],
        sampling_steps=config['quality']['sampling_steps'],cooling=safe_boundary)
    mean=np.asarray(data.normalization['eeg_mean'],dtype=np.float64)[None,:,None]
    std=np.asarray(data.normalization['eeg_std'],dtype=np.float64)[None,:,None]
    real=batch['eeg'].astype(np.float64)*std+mean;fake=fake.astype(np.float64)*std+mean
    metrics=quality_metrics(real,fake,batch['xy'],batch['subject_index'])
    metrics['sampling']=sampling
    metrics['additional_diagnostics']=extra_metrics(real,fake,batch['xy'],batch['subject_index'])
    metrics['automatic_checkpoint_selection']=False
    report=dict(signature=signature,epoch=epoch,source_indices=sources,sampling=sampling,
        metrics=metrics,created_at_utc=_utc(),interpretation=config['quality']['purpose'])
    atomic_json(path,report)
    return report
