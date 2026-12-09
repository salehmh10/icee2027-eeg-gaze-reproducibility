"""Prepare immutable local copies of the eight archived real-only inputs.

Preparation reads checkpoint metadata on CPU; it never builds a model, decodes
EEG, evaluates predictions or starts training. Historical originals are read-only.
"""
from pathlib import Path
import gc
import os
import shutil

import torch
from .c_generator_training import _read, _sha, _require, _utc
from .c_generator_control import atomic_json

CACHE = 'assets/c_replication84_v1/real_sources'


def prepare(root, config):
    root = Path(root).resolve()
    rows = []
    for entry in config['real_sources']:
        p, seed = entry['predictor'], entry['seed']
        target = root/entry['checkpoint_path']
        expected = entry['checkpoint_sha256']
        if not target.exists():
            source = Path(entry['archive_path'])
            _require(source.is_file() and _sha(source)==expected, 'Archived source missing/changed: '+str(source))
            _require(target.resolve().is_relative_to((root/CACHE).resolve()), 'Unsafe cache destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name+'.copying')
            _require(not temporary.exists(), 'Unfinished source copy retained: '+str(temporary))
            with source.open('rb') as src, temporary.open('xb') as dst:
                shutil.copyfileobj(src, dst, 8*1024**2)
                dst.flush(); os.fsync(dst.fileno())
            _require(_sha(temporary)==expected, 'Copied input digest differs')
            temporary.rename(target)
        _require(_sha(target)==expected, 'Local source checkpoint changed')
        run = _read(root/entry['run_path'])
        reference = _read(root/entry['prediction_record'])
        _require(_sha(root/entry['run_path'])==entry['run_sha256']
                 and _sha(root/entry['prediction_record'])==entry['prediction_record_sha256'],
                 'Historical source metadata changed')
        _require(run['status']=='completed' and run['seed']==seed
                 and reference['status']=='completed' and reference['split']=='validation',
                 'Real source is not completed validation-only reference')
        payload = torch.load(target,map_location='cpu',weights_only=True,mmap=True)
        epoch = run['last_complete_epoch'] if p=='pyramidal_cnn' else run['best_epoch']
        _require(payload['epoch']==epoch and payload['binding']['seed']==seed
                 and payload.get('test_arrays_accessed') is False and payload.get('test_evaluated') is False,
                 'Source epoch/seed/test scope differs')
        train_count = run.get('train_samples',run.get('train_count'))
        _require(train_count==13793, 'Real source did not use all real TRAIN')
        transform = {'mode':'raw','fitted':False}
        if p=='population_readout':
            path=root/entry['transform_path']
            _require(_sha(path)==entry['transform_sha256']==payload['binding']['transform_sha256'],
                     'Source RMS/anchor binding differs')
            transform = _read(path)
        # Metadata-only architecture comparison with the already-trained G8 model.
        template = root/config['g8_shape_templates'][p]['original_path']
        if not template.exists():
            template = Path(config['g8_shape_templates'][p]['archive_path'])
        _require(template.is_file() and _sha(template)==config['g8_shape_templates'][p]['sha256'],
                 'Pinned architecture template unavailable')
        other = torch.load(template,map_location='cpu',weights_only=True,mmap=True)
        shapes = lambda state: {k:(tuple(v.shape),str(v.dtype)) for k,v in state.items()}
        _require(shapes(payload['model'])==shapes(other['model']), 'Historical/new model layouts differ')
        report = dict(status='completed',source_kind='historical_real',predictor=p,seed=seed,
            selected_epoch=epoch,train_count=13793,metrics=reference['metrics'],transform=transform,
            payload_binding=payload['binding'],artifact_sha256={'selected.pt':expected},
            original_checkpoint_path=entry['original_checkpoint_path'],
            original_run_path=entry['run_path'],original_run_sha256=entry['run_sha256'],
            source_optimizer_will_be_restored=False,source_weights_shape_verified=True,
            test_arrays_accessed=False,test_evaluated=False)
        report_path=root/entry['normalized_report_path']
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if report_path.exists():
            _require(_read(report_path)==report, 'Existing normalized source differs')
        else:
            atomic_json(report_path,report)
        rows.append(dict(predictor=p,seed=seed,checkpoint_path=entry['checkpoint_path'],
            checkpoint_sha256=expected,report_path=entry['normalized_report_path'],
            report_sha256=_sha(report_path),selected_epoch=epoch))
        del payload,other
        gc.collect()
        print(f'Prepared immutable real source: {p} / seed {seed}',flush=True)
    output=root/'reports/replication84_setup_20261205'
    output.mkdir(parents=True,exist_ok=True)
    result=dict(status='prepared',prepared_at_utc=_utc(),sources=rows,
                training_started=False,models_constructed=0,eeg_rows_decoded=0)
    atomic_json(output/'prepared_sources.json',result)
    return result
