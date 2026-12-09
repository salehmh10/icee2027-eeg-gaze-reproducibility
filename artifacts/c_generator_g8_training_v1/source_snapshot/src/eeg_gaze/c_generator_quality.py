"""Small, fixed validation-panel diagnostics for Part C generator milestones.

This module never fits a model, selects source rows, or reads test data. Its
caller supplies the frozen inner-validation panel. Reports are descriptive:
they are neither gaze-prediction accuracy nor a final quality certification.
There is deliberately no composite score or automatic checkpoint selection.

Sampling uses DDIM, eta=0, on a reduced timestep grid, with a velocity head:
Song, Meng and Ermon, https://arxiv.org/abs/2010.02502 (ICLR 2021).
The sampler is a cheap, consistent monitoring protocol; it does not establish
the quality of a later full-length DDPM or other production sampler.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from numbers import Integral

import numpy as np
from scipy.signal import welch
import torch


BANDS = (("delta", 1.0, 4.0), ("theta", 4.0, 8.0),
         ("alpha", 8.0, 13.0), ("beta", 13.0, 30.0),
         ("gamma", 30.0, 45.0))


def _positive_integer(value: object, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def ddim_velocity_step(x: torch.Tensor, velocity: torch.Tensor,
                       alpha_bar_t: torch.Tensor,
                       alpha_bar_previous: torch.Tensor) -> torch.Tensor:
    """One deterministic DDIM step; previous alpha_bar=1 ends at clean x0.

    For x_t=a*x0+s*epsilon and v=a*epsilon-s*x0, x0=a*x_t-s*v
    and epsilon=s*x_t+a*v. No clipping or stochastic noise is introduced.
    """
    alpha, sigma = alpha_bar_t.sqrt(), (1.0 - alpha_bar_t).sqrt()
    x0 = alpha * x - sigma * velocity
    epsilon = sigma * x + alpha * velocity
    return (alpha_bar_previous.sqrt() * x0
            + (1.0 - alpha_bar_previous).sqrt() * epsilon)


def sample_ddim(model: torch.nn.Module, *, alpha_bar: torch.Tensor,
                gaze: np.ndarray, subjects: np.ndarray, channels: int = 128,
                time_samples: int = 500, device: str | torch.device,
                batch_size: int = 4, seed: int = 20261104,
                sampling_steps: int = 100,
                cooling: Callable[[], None] | None = None) -> np.ndarray:
    """Generate with a private CPU RNG, restoring the model's prior mode.

    Each batch starts from slices of the same pre-drawn noise panel. Model
    weights are used as supplied; no optimizer or AMP-scaler state is touched.
    Full float32 inference avoids inheriting a training autocast context.
    """
    batch_size = _positive_integer(batch_size, "batch_size")
    channels = _positive_integer(channels, "channels")
    time_samples = _positive_integer(time_samples, "time_samples")
    sampling_steps = _positive_integer(sampling_steps, "sampling_steps", 2)
    seed = _positive_integer(seed, "seed", 0)
    gaze = np.asarray(gaze, dtype=np.float32)
    subjects = np.asarray(subjects)
    if gaze.ndim != 2 or gaze.shape[1] != 2 or gaze.shape[0] < 1:
        raise ValueError("gaze must be a nonempty [N, 2] panel")
    if (subjects.shape != (len(gaze),) or subjects.dtype.kind not in "iu"
            or np.any(subjects < 0) or not np.isfinite(gaze).all()):
        raise ValueError("Finite gaze and nonnegative integer subject indices are required")
    schedule = torch.as_tensor(alpha_bar).detach().to(device="cpu", dtype=torch.float64)
    if (schedule.ndim != 1 or len(schedule) < sampling_steps
            or not torch.isfinite(schedule).all() or torch.any(schedule <= 0)
            or torch.any(schedule >= 1) or torch.any(schedule[1:] >= schedule[:-1])):
        raise ValueError("alpha_bar must be finite, strictly decreasing and in (0, 1)")
    device = torch.device(device)
    schedule = schedule.to(device=device, dtype=torch.float32)
    steps = np.rint(np.linspace(len(schedule) - 1, 0, sampling_steps)).astype(np.int64)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    initial = torch.randn((len(gaze), channels, time_samples), generator=rng,
                          device="cpu", dtype=torch.float32)
    output = np.empty(initial.shape, dtype=np.float32)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            for start in range(0, len(gaze), batch_size):
                end = min(start + batch_size, len(gaze))
                x = initial[start:end].to(device)
                g = torch.as_tensor(gaze[start:end], dtype=torch.float32, device=device)
                s = torch.as_tensor(subjects[start:end], dtype=torch.long, device=device)
                for index, timestep in enumerate(steps):
                    t = torch.full((end - start,), int(timestep), device=device,
                                   dtype=torch.long)
                    velocity = model(x, t, g, s)
                    if velocity.shape != x.shape or not torch.isfinite(velocity).all():
                        raise ValueError("Quality sampler received an invalid model output")
                    previous = (schedule[int(steps[index + 1])]
                                if index + 1 < len(steps) else schedule.new_tensor(1.0))
                    x = ddim_velocity_step(x, velocity.float(), schedule[int(timestep)],
                                           previous)
                    if cooling is not None:
                        cooling()
                if not torch.isfinite(x).all():
                    raise ValueError("Quality sampler produced nonfinite EEG")
                output[start:end] = x.cpu().numpy()
    finally:
        model.train(was_training)
    return output


def _within_subject_correlations(features: np.ndarray, gaze: np.ndarray,
                                 subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Correlations after removing each subject's panel mean; no fitted predictor."""
    centered_features = features.copy()
    centered_gaze = gaze.astype(np.float64, copy=True)
    for subject in np.unique(subjects):
        rows = subjects == subject
        centered_features[rows] -= centered_features[rows].mean(axis=0)
        centered_gaze[rows] -= centered_gaze[rows].mean(axis=0)
    feature_norm = np.sqrt(np.sum(centered_features ** 2, axis=0))
    gaze_norm = np.sqrt(np.sum(centered_gaze ** 2, axis=0))
    denominator = gaze_norm[:, None] * feature_norm[None, :]
    valid = denominator > 1e-12
    correlation = np.zeros_like(denominator)
    np.divide(centered_gaze.T @ centered_features, denominator,
              out=correlation, where=valid)
    return np.clip(correlation, -1.0, 1.0), valid


def _mean_channel_correlation(eeg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average per-window correlations; avoid conflating window DC shifts."""
    total = np.zeros((eeg.shape[1], eeg.shape[1]), dtype=np.float64)
    counts = np.zeros_like(total)
    for window in eeg:
        centered = window - window.mean(axis=-1, keepdims=True)
        norm = np.sqrt(np.sum(centered ** 2, axis=-1))
        valid_channel = norm > np.finfo(np.float64).tiny
        scaled = np.zeros_like(centered)
        np.divide(centered, norm[:, None], out=scaled, where=valid_channel[:, None])
        valid = valid_channel[:, None] & valid_channel[None, :]
        total += np.clip(scaled @ scaled.T, -1.0, 1.0)
        counts += valid
    result = np.zeros_like(total)
    np.divide(total, counts, out=result, where=counts > 0)
    return result, counts > 0


def quality_metrics(real_eeg: np.ndarray, generated_eeg: np.ndarray,
                    gaze: np.ndarray, subjects: np.ndarray) -> dict:
    """Compare distributions/conditional features in ORIGINAL EEG units.

    Pairing is by condition, not by an asserted target waveform realization.
    Welch uses 500 Hz, Hann windows of 250 samples, 125 overlap, constant
    detrending and density scaling. Thus frequencies are spaced by 2 Hz;
    the delta band contains only the 2 Hz bin and is a coarse diagnostic.
    """
    real = np.asarray(real_eeg, dtype=np.float64)
    fake = np.asarray(generated_eeg, dtype=np.float64)
    gaze = np.asarray(gaze, dtype=np.float64)
    subjects = np.asarray(subjects)
    if (real.ndim != 3 or real.shape != fake.shape or real.shape[0] < 2
            or real.shape[1] < 2 or real.shape[2] != 500):
        raise ValueError("Matching EEG panels [N>=2, C>=2, 500] are required")
    if (gaze.shape != (len(real), 2) or subjects.shape != (len(real),)
            or subjects.dtype.kind not in "iu" or np.any(subjects < 0)
            or not all(np.isfinite(x).all() for x in (real, fake, gaze))):
        raise ValueError("Panels must be finite, with matching gaze and integer subjects")
    frequencies, real_psd = welch(real, fs=500.0, window="hann", nperseg=250,
                                  noverlap=125, detrend="constant", scaling="density",
                                  axis=-1)
    _, fake_psd = welch(fake, fs=500.0, window="hann", nperseg=250,
                       noverlap=125, detrend="constant", scaling="density", axis=-1)
    keep = (frequencies >= 1.0) & (frequencies <= 45.0)
    positive = real_psd[:, :, keep]
    positive = positive[positive > 0]
    power_floor = max(float(np.median(positive)) * 1e-12 if positive.size else 0.0,
                      np.finfo(np.float64).tiny)
    real_mean = real_psd.mean(axis=0)[:, keep]
    fake_mean = fake_psd.mean(axis=0)[:, keep]
    log = lambda values: 10.0 * np.log10(np.maximum(values, power_floor))
    real_shape = real_mean / np.maximum(real_mean.sum(axis=1, keepdims=True), power_floor)
    fake_shape = fake_mean / np.maximum(fake_mean.sum(axis=1, keepdims=True), power_floor)
    # Shape is dimensionless; use a dimensionless floor, independent of EEG units.
    shape_error = (10.0 * np.log10(np.maximum(fake_shape, 1e-12))
                   - 10.0 * np.log10(np.maximum(real_shape, 1e-12)))
    real_band, fake_band, per_band = [], [], {}
    for name, low, high in BANDS:
        bins = ((frequencies >= low) & (frequencies < high)
                if name != "gamma" else (frequencies >= low) & (frequencies <= high))
        real_power = real_psd[:, :, bins].sum(axis=-1) * 2.0
        fake_power = fake_psd[:, :, bins].sum(axis=-1) * 2.0
        real_log, fake_log = log(real_power), log(fake_power)
        real_band.append(real_log)
        fake_band.append(fake_log)
        per_band[name] = {
            "frequency_bins_hz": frequencies[bins].tolist(),
            "real_mean_power": float(real_power.mean()),
            "generated_mean_power": float(fake_power.mean()),
            "channel_mean_log_power_mae_db": float(np.mean(np.abs(
                fake_log.mean(axis=0) - real_log.mean(axis=0))))}
    real_features = np.stack(real_band, axis=-1).reshape(len(real), -1)
    fake_features = np.stack(fake_band, axis=-1).reshape(len(real), -1)
    real_std, fake_std = real.std(axis=-1).mean(axis=0), fake.std(axis=-1).mean(axis=0)
    std_floor = max(float(np.median(real_std)) * 1e-12, np.finfo(np.float64).tiny)
    ratios = fake_std / np.maximum(real_std, std_floor)
    real_corr, valid_real = _mean_channel_correlation(real)
    fake_corr, valid_fake = _mean_channel_correlation(fake)
    valid_pairs = valid_real & valid_fake & ~np.eye(real.shape[1], dtype=bool)
    ids, counts = np.unique(subjects, return_counts=True)
    real_means = np.stack([real_features[subjects == value].mean(axis=0) for value in ids])
    fake_means = np.stack([fake_features[subjects == value].mean(axis=0) for value in ids])
    feature_scale = real_features.std(axis=0)
    scale_floor = max(float(np.median(feature_scale)) * 0.01, 1e-6)
    feature_scale = np.maximum(feature_scale, scale_floor)
    distances = np.sqrt(np.mean(((fake_means[:, None, :] - real_means[None, :, :])
                                 / feature_scale) ** 2, axis=-1))
    correct = distances.diagonal()
    # Ties count as ambiguous rather than arbitrarily selecting the first ID.
    if len(ids) > 1:
        wrong = distances[~np.eye(len(ids), dtype=bool)].reshape(len(ids), len(ids) - 1)
        top1 = float(np.mean(correct < wrong.min(axis=1)))
        margin = float(np.mean(wrong.mean(axis=1) - correct))
    else:
        top1, margin = None, None
    real_gaze_corr, real_gaze_valid = _within_subject_correlations(real_features, gaze, subjects)
    fake_gaze_corr, _ = _within_subject_correlations(fake_features, gaze, subjects)
    gaze_error = (float(np.mean(np.abs(fake_gaze_corr[real_gaze_valid]
                                      - real_gaze_corr[real_gaze_valid])))
                  if real_gaze_valid.any() else None)
    return {
        "panel_sample_count": int(len(real)), "channel_count": int(real.shape[1]),
        "subject_panel_counts": {str(int(value)): int(count) for value, count in zip(ids, counts)},
        "spectral": {"mean_psd_log_rmse_db": float(np.sqrt(np.mean((log(fake_mean) - log(real_mean)) ** 2))),
                     "normalized_psd_shape_log_rmse_db": float(np.sqrt(np.mean(shape_error ** 2))),
                     "bands": per_band, "psd_floor_original_units_squared_per_hz": power_floor},
        "amplitude": {"real_mean_temporal_std": float(real_std.mean()),
                      "generated_mean_temporal_std": float(fake_std.mean()),
                      "mean_channel_std_ratio": float(ratios.mean()),
                      "mean_absolute_relative_channel_std_error": float(np.mean(np.abs(ratios - 1.0)))},
        "channel_correlation": {"off_diagonal_mean_absolute_error":
                                float(np.mean(np.abs(fake_corr[valid_pairs] - real_corr[valid_pairs])))
                                if valid_pairs.any() else None,
                                "valid_directed_pair_count": int(valid_pairs.sum()),
                                "total_directed_pair_count": int(real.shape[1] * (real.shape[1] - 1))},
        "subject_fingerprint": {"macro_standardized_rmse": float(correct.mean()),
                                "same_panel_strict_nearest_subject_fraction": top1,
                                "mean_wrong_minus_correct_distance": margin,
                                "real_feature_scale_floor_db": scale_floor},
        "gaze_association": {"within_subject_feature_correlation_mae": gaze_error,
                             "valid_real_feature_axis_pairs": int(real_gaze_valid.sum()),
                             "real_mean_absolute_correlation": float(np.mean(np.abs(real_gaze_corr[real_gaze_valid])))
                             if real_gaze_valid.any() else None,
                             "generated_mean_absolute_correlation": float(np.mean(np.abs(fake_gaze_corr[real_gaze_valid])))
                             if real_gaze_valid.any() else None},
        "limitations": ["Small repeated validation panel; descriptive monitoring, not final evaluation.",
                        "No waveform-by-waveform target error is used.",
                        "Subject nearest-feature fraction is not held-out identity-classification accuracy.",
                        "Gaze-feature correlations are not gaze-prediction accuracy or causal evidence.",
                        "Five windows per subject give noisy conditional summaries.",
                        "Welch resolution is 2 Hz; delta has only one frequency bin."]}


def evaluate_quality(model: torch.nn.Module, *, alpha_bar: torch.Tensor,
                     real_eeg: np.ndarray, gaze: np.ndarray, subjects: np.ndarray,
                     normalization: Mapping, device: str | torch.device,
                     batch_size: int = 4, seed: int = 20261104,
                     sampling_steps: int = 100,
                     cooling: Callable[[], None] | None = None) -> dict:
    """Sample and report a supplied normalized panel in original EEG units."""
    real = np.asarray(real_eeg, dtype=np.float32)
    if real.ndim != 3 or tuple(real.shape[1:]) != (128, 500) or not np.isfinite(real).all():
        raise ValueError("real_eeg must be a finite normalized [N, 128, 500] panel")
    mean = np.asarray(normalization["eeg_mean"], dtype=np.float64)
    std = np.asarray(normalization["eeg_std"], dtype=np.float64)
    if (mean.shape != (128,) or std.shape != (128,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError("128 finite channel means and positive standard deviations are required")
    if len(real) != len(gaze) or len(real) < 2:
        raise ValueError("At least two matching real EEG and condition rows are required")
    generated = sample_ddim(model, alpha_bar=alpha_bar, gaze=gaze, subjects=subjects,
                            device=device, batch_size=batch_size, seed=seed,
                            sampling_steps=sampling_steps, cooling=cooling)
    report = quality_metrics(real.astype(np.float64) * std[None, :, None] + mean[None, :, None],
                             generated.astype(np.float64) * std[None, :, None] + mean[None, :, None],
                             gaze, subjects)
    report["sampling"] = {"method": "ddim_velocity", "eta": 0.0, "steps": int(sampling_steps),
                          "noise_seed": int(seed), "batch_size": int(batch_size),
                          "precision": "float32", "signal_clipping": False,
                          "reference": "https://arxiv.org/abs/2010.02502"}
    report["automatic_checkpoint_selection"] = False
    return report
