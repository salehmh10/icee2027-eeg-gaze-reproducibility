"""Differentiable clean-reconstruction penalties; no model or data access.

The original velocity objective is retained. Auxiliary terms supervise the
clean observation that actually produced x_t, only at moderate/low noise.
This is a reconstruction surrogate, not a proper generated-distribution score
or a guarantee of conditional fidelity/diversity. Sampling diagnostics remain
necessary. No per-example amplitude normalization is applied to the PSD loss.
"""
from __future__ import annotations

import torch
from torch import nn


def clean_from_velocity(noisy, velocity, alpha_bar):
    a = alpha_bar.float().reshape(-1, 1, 1)
    return a.sqrt() * noisy.float() - (1 - a).sqrt() * velocity.float()


class SignalPenalty(nn.Module):
    """FP32 multi-resolution Welch, absolute amplitude and cross-channel loss."""

    def __init__(self, normalization, config):
        super().__init__()
        self.config = dict(config)
        mean = torch.as_tensor(normalization['eeg_mean'], dtype=torch.float32)
        std = torch.as_tensor(normalization['eeg_std'], dtype=torch.float32)
        if (mean.ndim != 1 or len(mean) < 2 or std.shape != mean.shape
                or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                or not (std > 0).all()):
            raise ValueError('Finite frozen channel mean/std required')
        self.register_buffer('mean', mean[None, :, None])
        self.register_buffer('std', std[None, :, None])
        self.register_buffer('off_diagonal', ~torch.eye(len(mean), dtype=torch.bool))
        low, high = config['frequency_range_hz']
        for length in config['welch_lengths']:
            if type(length) is not int or not 2 <= length <= 500:
                raise ValueError('Invalid Welch length')
            self.register_buffer(f'window_{length}', torch.hann_window(length, periodic=True))
            frequencies = torch.fft.rfftfreq(length, d=1/config['sample_rate'])
            self.register_buffer(f'keep_{length}', (frequencies >= low) & (frequencies <= high))

    def psd(self, original, length):
        """Scipy-compatible one-sided Welch density, Hann, 50% overlap."""
        windows = original.unfold(-1, length, length//2)
        windows = windows - windows.mean(-1, keepdim=True)
        taper = getattr(self, f'window_{length}')
        power = torch.fft.rfft(windows * taper, dim=-1).abs().square()
        power = power / (self.config['sample_rate'] * taper.square().sum())
        # The even-length Nyquist bin must not be doubled.
        factors = torch.full((power.shape[-1],), 2., device=power.device)
        factors[0] = 1.
        if length % 2 == 0:
            factors[-1] = 1.
        return (power * factors).mean(-2)

    def _amplitude_correlation(self, original):
        centered = original - original.mean(-1, keepdim=True)
        variance_floor = self.std.square() * self.config['normalized_variance_floor']
        scale = (centered.square().mean(-1, keepdim=True) + variance_floor).sqrt()
        standardized = centered / scale
        correlation = standardized @ standardized.transpose(-1, -2) / original.shape[-1]
        return scale.squeeze(-1), correlation[:, self.off_diagonal]

    def forward(self, estimated_normalized, real_normalized, alpha_bar):
        if (estimated_normalized.shape != real_normalized.shape or real_normalized.ndim != 3
                or real_normalized.shape[1:] != (self.std.shape[1], 500)
                or alpha_bar.numel() != len(real_normalized)):
            raise ValueError('Matching [batch,channels,500] windows and noise levels required')
        with torch.autocast(device_type=estimated_normalized.device.type, enabled=False):
            predicted = estimated_normalized.float() * self.std + self.mean
            target = real_normalized.detach().float() * self.std + self.mean
            alpha = alpha_bar.detach().float().reshape(-1)
            gate = alpha * (alpha >= self.config['minimum_alpha_bar'])
            psd_losses = []
            floor = self.std.square() * self.config['normalized_variance_floor'] / self.config['sample_rate']
            for length in self.config['welch_lengths']:
                keep = getattr(self, f'keep_{length}')
                real_psd = self.psd(target, length)[..., keep]
                estimated_psd = self.psd(predicted, length)[..., keep]
                log_difference = torch.log10(estimated_psd + floor) - torch.log10(real_psd + floor)
                psd_losses.append(log_difference.square().mean((1, 2)))
            real_scale, real_corr = self._amplitude_correlation(target)
            predicted_scale, predicted_corr = self._amplitude_correlation(predicted)
            amplitude = (torch.log10(predicted_scale) - torch.log10(real_scale)).square().mean(1)
            spatial = (predicted_corr - real_corr).square().mean(1)
            return dict(psd=(torch.stack(psd_losses).mean(0) * gate).mean(),
                        amplitude=(amplitude * gate).mean(),
                        correlation=(spatial * gate).mean(), gate_mean=gate.mean())


def objective(prediction, noisy, clean, noise, alpha_bar, *, arm, epoch, penalty):
    """One forward pass in either branch; no extra random draws or rollouts."""
    if arm not in ('control', 'spectral_spatial'):
        raise ValueError('Unknown paired fine-tune arm')
    alpha = alpha_bar.reshape(-1, 1, 1).float()
    target = alpha.sqrt() * noise.float() - (1-alpha).sqrt() * clean.float()
    velocity = (prediction.float()-target).square().mean()
    zero = velocity.detach().new_zeros(())
    terms = dict(psd=zero, amplitude=zero, correlation=zero, gate_mean=zero)
    ramp = min(1., max(0., epoch / penalty.config['ramp_epochs']))
    auxiliary = zero
    if arm == 'spectral_spatial':
        terms = penalty(clean_from_velocity(noisy, prediction, alpha_bar), clean, alpha_bar)
        auxiliary = ramp * sum(penalty.config[key+'_weight'] * terms[key]
                               for key in ('psd', 'amplitude', 'correlation'))
    total = velocity + auxiliary
    return total, dict(velocity=velocity, auxiliary=auxiliary, total=total, **terms)
