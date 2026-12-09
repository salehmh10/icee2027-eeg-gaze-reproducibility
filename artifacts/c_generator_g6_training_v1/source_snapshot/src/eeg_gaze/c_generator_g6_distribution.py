"""TRAIN-scaled feature energy score on two independent conditional rollouts.

Unlike endpoint regression or a two-row variance target, the energy score has
an explicit repulsion term. Its expectation is a proper distribution score in
the fixed feature space. This is NOT a proof of waveform fidelity: features are
lossy and the eight-step training rollout approximates the 100-step sampler.
Each target is a TRAIN observation at its own unchanged measured XY and ID.
No held-out examples, fitted decoder, nearest-waveform pairing or ID smoothing.
"""
from __future__ import annotations

import math
import torch
from torch.utils.checkpoint import checkpoint

from .c_generator_g5_response import fixed_features

FEATURE_VERSION = 'g6_fixed_statistics_and_all_channel_correlations_v1'


def feature_groups(channels):
    return (channels, channels, 5*channels, 10, channels*(channels-1)//2)


def signal_features(eeg, geometry=None):
    with torch.autocast(device_type=eeg.device.type, enabled=False):
        base = fixed_features(eeg.float(), geometry=geometry)
        centered = eeg.float() - eeg.float().mean(-1, keepdim=True)
        standardized = centered / (centered.square().mean(-1, keepdim=True) + 1e-8).sqrt()
        correlation = standardized @ standardized.transpose(-1, -2) / eeg.shape[-1]
        row, col = torch.triu_indices(eeg.shape[1], eeg.shape[1], offset=1, device=eeg.device)
        return torch.cat((base, correlation[:, row, col]), 1)


def balanced_features(features, scale, channels):
    sizes = feature_groups(channels)
    if features.shape[-1] != sum(sizes) or scale.shape != (sum(sizes),):
        raise ValueError('G6 feature-scale shape mismatch')
    # Each family has equal total squared weight regardless of feature count.
    values = (features.float() / scale.float().clamp_min(.05)).split(sizes, -1)
    return torch.cat([v / math.sqrt(n * len(sizes)) for v, n in zip(values, sizes)], -1)


def feature_energy_score(real, first, second):
    if real.shape != first.shape or first.shape != second.shape or real.ndim != 2:
        raise ValueError('Energy score requires three matching [B,F] feature arrays')
    distance = lambda a, b: torch.linalg.vector_norm(a-b, dim=-1)
    return (.5 * (distance(first, real) + distance(second, real) - distance(first, second))).mean()


def differentiable_rollout(model, noise, gaze, subjects, steps):
    """AMP Euler path from independent noise, checkpointed to bound GPU memory.

    Checkpoint the complete update so backprop also traverses its state input.
    Bind each time value as a default argument: late-bound loop closures would
    silently recompute earlier updates using the final time during backward.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError('Positive rollout step count required')
    state = noise.float()
    for index in range(steps):
        t = torch.full((len(noise),), index/steps, device=noise.device)

        def update(current, condition, identity, time_value=t):
            with torch.autocast(device_type=current.device.type, dtype=torch.float16,
                                enabled=current.device.type == 'cuda'):
                velocity = model(current, time_value, condition, identity)
            return current + velocity.float() / steps

        state = checkpoint(update, state, gaze, subjects, use_reentrant=False, preserve_rng_state=True)
    return state


def distribution_regularization(model, eeg, gaze, subjects, scale, geometry, *, generator, steps=8):
    """One randomly selected TRAIN condition, two independently generated signals.

    Random row selection is independent of its measured condition. The caller
    keeps a separate checkpointed RNG so this never changes flow noise/batches.
    The retained real row supplies only feature statistics to the objective;
    the rollout starts from noise and sees only gaze and subject ID.
    """
    row = torch.randint(len(eeg), (1,), device=eeg.device, generator=generator)
    condition, identity = gaze[row].repeat(2, 1), subjects[row].repeat(2)
    noise = torch.randn((2, *eeg.shape[1:]), device=eeg.device, generator=generator)
    fake = differentiable_rollout(model, noise, condition, identity, steps)
    real_features = signal_features(eeg[row].detach(), geometry).detach()
    fake_features = signal_features(fake, geometry)
    real_features = balanced_features(real_features, scale, eeg.shape[1])
    fake_features = balanced_features(fake_features, scale, eeg.shape[1])
    return feature_energy_score(real_features, fake_features[:1], fake_features[1:])


def auxiliary_weight(config, epoch):
    ramp = max(0., min(1., (epoch-config['warmup_epochs']) / config['ramp_epochs']))
    return config['weight'] * ramp


def auxiliary_due(config, epoch, cursor):
    return auxiliary_weight(config, epoch) > 0 and cursor % config['every_batches'] == 0
