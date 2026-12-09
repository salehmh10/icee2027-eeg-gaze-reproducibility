"""Differentiable native-256-Hz statistics and subject-conditional joint MMD.

No file access, fitted statistics, RNG or optimizer updates occur on import.
TRAIN supplies all frozen scales/floors/bandwidths. Only the caller selects IDs.
"""
from __future__ import annotations

from contextlib import nullcontext
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .c_generator_validation_metrics import BANDS


def native_features(eeg, normalization, data_scale=0.1):
    """Original archive units, one inverse normalization, periodic Hann Welch.

    The native half-second FFT is 128 points, hop 64, density scaling at 256 Hz.
    This matches the historical half-second/2-Hz Welch definition at native rate.
    """
    if eeg.ndim != 3 or eeg.shape[-1] != 256 or eeg.shape[1] < 2 or len(eeg) < 1:
        raise ValueError('Expected nonempty floating EEG [B,C>=2,256]')
    if not eeg.is_floating_point() or not math.isfinite(data_scale) or data_scale <= 0:
        raise ValueError('Invalid EEG dtype/data scale')
    with torch.autocast(device_type=eeg.device.type, enabled=False):
        mean = torch.as_tensor(normalization['eeg_mean'], device=eeg.device, dtype=torch.float32)
        std = torch.as_tensor(normalization['eeg_std'], device=eeg.device, dtype=torch.float32)
        if mean.shape != (eeg.shape[1],) or std.shape != mean.shape:
            raise ValueError('Frozen normalization shape differs')
        x = eeg.float() / data_scale * std[None, :, None] + mean[None, :, None]
        temporal_mean = x.mean(-1)
        centered = x - temporal_mean[..., None]
        temporal_std = x.std(-1, correction=0)
        # Finite zero derivative for constant channels; never sqrt(0) backward.
        norm = torch.linalg.vector_norm(centered, dim=-1, keepdim=True).clamp_min(1e-12)
        unit = centered / norm
        corr = (unit @ unit.transpose(-1, -2)).clamp(-1., 1.)
        upper = torch.triu_indices(x.shape[1], x.shape[1], offset=1, device=x.device)
        r = corr[:, upper[0], upper[1]]
        segments = x.unfold(-1, 128, 64)
        segments = segments - segments.mean(-1, keepdim=True)
        window = torch.hann_window(128, periodic=True, device=x.device, dtype=torch.float32)
        fft = torch.fft.rfft(segments * window, dim=-1)
        density = fft.abs().square() / (256. * window.square().sum())
        factor = torch.full((65,), 2., device=x.device)
        factor[0] = factor[-1] = 1.
        density = (density * factor).mean(-2)
        powers = []
        for name, low, high in BANDS:
            first = math.ceil(low / 2.)
            last = math.floor(high / 2.) + 1 if name == 'gamma' else math.ceil(high / 2.)
            powers.append(density[..., first:last].sum(-1) * 2.)
        return dict(r=r, std=temporal_std, mean=temporal_mean,
                    bandpower=torch.stack(powers, -1))


def moment_vector(raw, amplitude_floor, power_floor):
    """Equal-sized families: log amplitude, five log bands, signed mean."""
    return torch.cat((torch.log10(torch.maximum(raw['std'], amplitude_floor))[..., None],
                      torch.log10(torch.maximum(raw['bandpower'], power_floor)),
                      raw['mean'][..., None]), -1).flatten(1)


def squared_distances(a, b):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]:
        raise ValueError('Expected feature matrices with matching dimensions')
    return (a.square().sum(1)[:, None] + b.square().sum(1)[None, :] - 2 * a @ b.T).clamp_min(0)


def rbf(a, b, bandwidth, scales):
    distance = squared_distances(a, b)
    return torch.stack([torch.exp(-distance / (2 * bandwidth * scale)) for scale in scales]).mean(0)


def joint_mmd(real, fake, real_gaze, fake_gaze, *, bandwidth, gaze_bandwidth, scales):
    """Unbiased U-statistic with independent real/fake draws; may be negative.

    Bandwidths are squared-distance scales. Feature kernels multiply the gaze
    kernel, matching joint distributions instead of discarding the gaze labels.
    """
    if min(len(real), len(fake)) < 2:
        raise ValueError('Unbiased MMD requires at least two rows in each set')
    if real_gaze.shape != (len(real), 2) or fake_gaze.shape != (len(fake), 2):
        raise ValueError('Each feature row requires its own gaze')
    def kernel(a, b, ga, gb):
        return rbf(a, b, bandwidth, scales) * rbf(ga, gb, gaze_bandwidth, scales)
    rr = kernel(real, real, real_gaze, real_gaze)
    ff = kernel(fake, fake, fake_gaze, fake_gaze)
    rf = kernel(real, fake, real_gaze, fake_gaze)
    n, m = len(real), len(fake)
    return ((rr.sum() - rr.diagonal().sum()) / (n * (n-1))
            + (ff.sum() - ff.diagonal().sum()) / (m * (m-1)) - 2 * rf.mean())


class AlignmentLoss(nn.Module):
    def __init__(self, reference, normalization, *, data_scale=0.1, scales=(.25, 1., 4.)):
        super().__init__()
        self.data_scale, self.scales = data_scale, tuple(scales)
        if not self.scales or any(not math.isfinite(s) or s <= 0 for s in self.scales):
            raise ValueError('Kernel scales must be positive')
        for key in ('r_center', 'r_scale', 'a_center', 'a_scale', 'amplitude_floor',
                    'power_floor', 'bandwidth_r', 'bandwidth_a', 'bandwidth_gaze'):
            tensor = torch.as_tensor(reference[key], dtype=torch.float32).detach().clone()
            if not torch.isfinite(tensor).all():
                raise ValueError(f'Nonfinite reference: {key}')
            if key not in ('r_center', 'a_center') and not (tensor > 0).all():
                raise ValueError(f'Nonpositive reference: {key}')
            self.register_buffer(key, tensor)
        for key in ('eeg_mean', 'eeg_std'):
            self.register_buffer(key, torch.as_tensor(normalization[key], dtype=torch.float32).clone())

    def features(self, eeg):
        with torch.autocast(device_type=eeg.device.type, enabled=False):
            raw = native_features(eeg, dict(eeg_mean=self.eeg_mean, eeg_std=self.eeg_std), self.data_scale)
            a = moment_vector(raw, self.amplitude_floor, self.power_floor)
            return dict(r=(raw['r'] - self.r_center) / self.r_scale / math.sqrt(self.r_center.numel()),
                        a=(a - self.a_center) / self.a_scale / math.sqrt(self.a_center.numel()))

    def forward(self, fake_eeg, fake_gaze, fake_subjects, real_r, real_a, real_gaze, real_subjects):
        ids = torch.unique(fake_subjects)
        if len(ids) != 1 or not torch.all(real_subjects == ids[0]):
            raise ValueError('Each auxiliary comparison must contain one identical subject ID')
        with torch.autocast(device_type=fake_eeg.device.type, enabled=False):
            fake = self.features(fake_eeg)
            return {key: joint_mmd(real.float(), fake[key], real_gaze.float(), fake_gaze.float(),
                                  bandwidth=getattr(self, 'bandwidth_' + key),
                                  gaze_bandwidth=self.bandwidth_gaze, scales=self.scales)
                    for key, real in (('r', real_r), ('a', real_a))}


def differentiable_euler(model, initial, gaze, subjects, *, steps, mixed_precision=True,
                         checkpoint_steps=True, boundary=lambda: None):
    """ZUNA t=1 -> 0, subtract velocity. FP32 state; full trajectory gradient.

    Each complete Euler update is checkpointed; neither state nor condition is
    detached. Time is bound per closure so backward recomputes the correct step.
    The caller retains model.train() for nested backbone checkpointing.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError('Positive integer step count required')
    if initial.ndim != 3 or gaze.shape != (len(initial), 2) or subjects.shape != (len(initial),):
        raise ValueError('Noise/condition shapes differ')
    if subjects.dtype != torch.long:
        raise ValueError('Subject IDs must be long integers')
    state = initial.float()
    for index in range(steps):
        t = torch.full((len(state),), 1 - index / steps, device=state.device, dtype=torch.float32)
        def update(current, given_gaze, identity, time=t):
            context = torch.autocast(device_type=current.device.type, dtype=torch.bfloat16) if mixed_precision else nullcontext()
            with context:
                velocity = model(current, time, given_gaze, identity)
            if velocity.shape != current.shape:
                raise ValueError('Velocity shape differs')
            return current.float() - velocity.float() / steps
        state = (checkpoint(update, state, gaze, subjects, use_reentrant=False)
                 if checkpoint_steps and torch.is_grad_enabled() else update(state, gaze, subjects))
        boundary()
    return state
