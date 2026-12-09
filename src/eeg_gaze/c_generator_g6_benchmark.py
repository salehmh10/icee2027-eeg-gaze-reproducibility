"""Explicit bounded G6 speed probe; no optimizer, data decoding or weight saving."""
from pathlib import Path
import math
import statistics
import time


def estimate(config, base_seconds, auxiliary_seconds, validation_seconds, seconds_per_sample):
    batches = math.ceil(9656/config['batch_size'])
    auxiliary_batches = math.ceil(batches/config['distribution']['every_batches'])
    epoch = batches*base_seconds + auxiliary_batches*max(0., auxiliary_seconds-base_seconds)
    epoch += math.ceil(2051/config['validation_batch_size'])*validation_seconds
    result = {}
    for epochs in (30, 40, 60, 100):
        # Includes validation and conservative quality budget, including final/best panels.
        panels = epochs//10 + 2
        seconds = epochs*epoch + panels*100*seconds_per_sample*.5
        result[str(epochs)] = dict(compute_hours_lower=seconds*1.1/3600,
            compute_hours_upper=seconds*1.5/3600,
            hours_with_rests_lower=seconds*1.1/3600*7/6,
            hours_with_rests_upper=seconds*1.5/3600*7/6)
    return dict(epoch_compute_seconds_without_io=epoch, training_by_epoch_count=result,
        generation={str(n): dict(compute_minutes_lower=n*seconds_per_sample*1.1/60,
                    compute_minutes_upper=n*seconds_per_sample*1.4/60,
                    minutes_with_rests_lower=n*seconds_per_sample*1.1/60*7/6,
                    minutes_with_rests_upper=n*seconds_per_sample*1.4/60*7/6) for n in (500, 1500, 13793)},
        assumptions=['Actual G6 CUDA timing; eight-step auxiliary fully active on every scheduled batch.',
                     'Training range adds 10-50% for I/O, optimizer, checkpointing and laptop thermal variation.',
                     'Generation range adds 10-40%; batch four, FP32 Euler100.',
                     '30 epochs is a milestone; earliest patience stop is epoch40 under the reset-through30 policy.',
                     'Feature-scale setup and source verification add several minutes; no convergence-time guarantee.'])


def benchmark(root):
    import torch
    from .c_generator_g6_training import _prepare, _runtime_settings, _build, _weight_digest
    from .c_generator_g6_distribution import signal_features, distribution_regularization
    from .c_generator_g5_model import flow_sample
    from .c_generator_pilot import _runtime_identity
    from .c_generator_control import atomic_json
    from .c_generator_training import _utc, _require
    root = Path(root).resolve()
    config, binding = _prepare(root)
    _runtime_settings(config)
    model, geometry = _build(root, config, binding, 20, torch.device('cuda'))
    geometry = geometry.to('cuda')
    generator = torch.Generator(device='cuda').manual_seed(20261113)
    eeg = torch.randn((4,128,500), device='cuda', generator=generator)
    noise = torch.randn(eeg.shape, device='cuda', generator=generator)
    gaze = torch.tensor([[-.5, 0.], [-.49, .01], [.5, 0.], [.49, -.01]], device='cuda')
    subjects = torch.zeros(4, dtype=torch.long, device='cuda')
    t = torch.full((4,), .75, device='cuda')
    x = .25*noise + .75*eeg
    scale = signal_features(eeg, geometry).std(0).clamp_min(.05).detach()
    initial = _weight_digest(model.state_dict())
    report = dict(status='completed', created_at_utc=_utc(), runtime=_runtime_identity('cuda'),
        architecture=config['architecture'], parameters=sum(p.numel() for p in model.parameters()),
        optimizer_updates=0, eeg_rows_read=0, code_sha256=binding['code_sha256'], timings={})
    for auxiliary, warmup, measured in ((False,2,5), (True,1,3)):
        name = 'flow_plus_auxiliary' if auxiliary else 'flow_only'
        model.train()
        times = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(warmup+measured):
            model.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            tick = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.float16):
                prediction = model(x,t,gaze,subjects)
            loss = (prediction.float()-(eeg-noise)).square().mean()
            if auxiliary:
                loss = loss + config['distribution']['weight']*distribution_regularization(
                    model,eeg,gaze,subjects,scale,geometry,generator=generator,
                    steps=config['distribution']['rollout_steps'])
            (loss*config['amp_initial_scale']).backward()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-tick
            _require(bool(torch.stack([torch.isfinite(p.grad).all() for p in model.parameters()
                                      if p.grad is not None]).all()), 'Nonfinite G6 benchmark gradient')
            if i >= warmup:
                times.append(elapsed)
            print(f'G6 benchmark {name} {i+1}/{warmup+measured}: {elapsed:.4f}s; zero optimizer updates.',flush=True)
            del loss, prediction
        report['timings'][name] = dict(median_seconds=statistics.median(times),
            min_seconds=min(times), max_seconds=max(times), warmup_passes=warmup, measured_passes=measured,
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    model.zero_grad(set_to_none=True)
    model.eval()
    forward = []
    with torch.inference_mode():
        for i in range(6):
            torch.cuda.synchronize()
            tick = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.float16):
                value = model(x,t,gaze,subjects)
            torch.cuda.synchronize()
            if i >= 2:
                forward.append(time.perf_counter()-tick)
        torch.cuda.synchronize()
        tick = time.perf_counter()
        generated = flow_sample(model, noise, gaze, subjects, steps=100)
        torch.cuda.synchronize()
        sample_seconds = time.perf_counter()-tick
    report['timings']['validation_batch_seconds'] = statistics.median(forward)
    report['timings']['euler100_batch4_seconds'] = sample_seconds
    report['timings']['euler100_seconds_per_sample'] = sample_seconds/4
    _require(bool(torch.isfinite(generated).all()), 'Nonfinite random-weight benchmark sampling')
    _require(_weight_digest(model.state_dict()) == initial, 'Benchmark changed model weights')
    report['estimate'] = estimate(config, report['timings']['flow_only']['median_seconds'],
        report['timings']['flow_plus_auxiliary']['median_seconds'], statistics.median(forward), sample_seconds/4)
    path = root/'artifacts/c_generator_g6_benchmark_v1/result.json'
    report['report_path'] = str(path)
    atomic_json(path,report)
    return report
