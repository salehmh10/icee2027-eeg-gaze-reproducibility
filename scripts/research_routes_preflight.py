"""Optional, explicitly authorized CUDA check with synthetic tensors only.

This file was prepared without running it. Invoke later after preparation and
local asset registration. It cannot open EEG, gaze targets, or the test set.
One model is checked, never a route queue. Output timing excludes real data,
full-epoch validation and disk checkpoints and is not a training-time claim.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    import argparse
    import time
    import torch
    from eeg_gaze.research_routes_common import (
        FLAGS, config_path, digest, exclusive_run, load_prepared, read_json,
        require, route_dir, verified_assets, write_json,
    )
    from eeg_gaze.research_routes_training import (
        build_model, make_optimizer, runtime, seed_all, settings_for,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manual-run', action='store_true', required=True)
    parser.add_argument('--route', choices=('route1', 'route4'), required=True)
    parser.add_argument('--experiment', required=True)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--profile', choices=('screen', 'paper'), default='screen',
                        help='Check research AMP or the separate fixed-epoch FP32 paper settings.')
    args = parser.parse_args()
    with exclusive_run():
        prepared = load_prepared(args.route)
        config = read_json(config_path(args.route))
        require(args.experiment in config['experiments'], 'Unknown experiment')
        require(args.profile != 'paper' or (args.route == 'route1'
                and args.experiment in config['paper_experiments']),
                'Paper settings are only registered for the Route 1 EEGViT references')
        settings = settings_for(config, args.profile)
        env = runtime(settings)
        seed_all(args.seed, settings['cpu_threads'])
        spec = config['experiments'][args.experiment]
        asset_dir, asset_hash = verified_assets(args.route, spec)
        transform = {'rms_scale': [1.0] * 128,
                     'anchors': [[float(x), float(y)] for x in (0, 100, 200, 300, 400)
                                 for y in (0, 100, 200, 300, 400)]}
        model = build_model(args.route, spec, config, transform, asset_dir).to('cuda')
        optimizer, _ = make_optimizer(model, config, args.profile, settings, spec)
        scaler = torch.amp.GradScaler('cuda', enabled=settings['amp'], init_scale=settings['amp_init_scale'])
        micro = settings['micro_batch_size']
        x = torch.randn(micro, 128, 500, device='cuda')
        y = torch.randn(micro, 2, device='cuda') * 100 + 300
        durations, skipped = [], 0
        torch.cuda.reset_peak_memory_stats()
        model.train()
        for _ in range(20):
            torch.cuda.synchronize()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=settings['amp']):
                prediction = model(x)
            require(prediction.shape == y.shape, 'Wrong synthetic output shape')
            loss = (prediction.float() - y).square().mean()
            require(bool(torch.isfinite(loss)), 'Nonfinite synthetic objective')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip = settings.get('gradient_clip_norm')
            if clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=not settings['amp'])
            if not settings['amp']:
                require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()),
                        'Nonfinite synthetic gradients without AMP')
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            if scaler.get_scale() < old_scale:
                skipped += 1
            else:
                durations.append(time.perf_counter() - start)
            if len(durations) == 4:
                break
        require(len(durations) == 4, 'AMP did not reach four finite synthetic updates; review precision/settings')
        result = {'kind': 'synthetic_only', 'route': args.route, 'experiment': args.experiment,
                  'profile': args.profile, 'seed': args.seed, 'settings': settings,
                  'environment': env, 'prepared_sha256': digest(route_dir(args.route) / 'prepared.json'),
                  'assets_sha256': asset_hash, 'parameter_count': sum(p.numel() for p in model.parameters()),
                  'microbatch_shape': list(x.shape), 'step_seconds_including_warmup': durations,
                  'amp_overflow_steps_before_success': skipped,
                  'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                  'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
                  'real_training_started': False, 'real_data_loaded': False, **FLAGS}
        output = route_dir(args.route) / 'preflight' / f'{args.profile}_{args.experiment}.json'
        write_json(output, result)
        print(f'Synthetic check saved: {output}\nReal data were not loaded.', flush=True)


if __name__ == '__main__':
    main()
