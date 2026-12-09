"""Full-grid velocity samplers for the frozen Part C generators.

The DDPM transition matches the earlier resting-EEG production sampler:
predict clean EEG from velocity, use the fixed posterior mean/variance, and
add fresh Gaussian noise except at timestep zero. There is no signal clipping.
The earlier project maintained a CUDA RNG stream for a complete subject/state
shard. Here the caller supplies initial noise and an independent per-batch
reverse seed, so resumed batches have reproducible reverse-noise streams.

DDIM uses the unchanged deterministic transition in c_generator_quality.
This module never loads weights/data, builds an optimizer, or schedules work.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral

import numpy as np
import torch

from .c_generator_quality import ddim_velocity_step


def _schedule(alpha_bar) -> torch.Tensor:
    values = torch.as_tensor(alpha_bar).detach().to(device="cpu", dtype=torch.float64)
    if (values.ndim != 1 or len(values) < 2 or not torch.isfinite(values).all()
            or torch.any(values <= 0) or torch.any(values >= 1)
            or torch.any(values[1:] >= values[:-1])):
        raise ValueError("alpha_bar must be finite, strictly decreasing, one-dimensional and in (0, 1)")
    return values


def ddpm_coefficients(alpha_bar) -> dict[str, torch.Tensor]:
    """Return CPU float32 schedule/coefficient tensors from supplied cumulative alphas.

    All coefficient algebra is performed in float64. In particular beta_t is
    derived as 1-alpha_bar_t/alpha_bar_(t-1), using alpha_bar_(-1)=1. This keeps
    the reverse process tied to the exact cumulative schedule supplied by the
    caller rather than independently reconstructing a cosine/beta schedule.
    """
    values = _schedule(alpha_bar)
    previous = torch.cat((values.new_ones(1), values[:-1]))
    alphas = values / previous
    betas = 1.0 - alphas
    denominator = 1.0 - values
    coef_x0 = betas * previous.sqrt() / denominator
    coef_xt = alphas.sqrt() * (1.0 - previous) / denominator
    variance = betas * (1.0 - previous) / denominator
    coef_x0[0], coef_xt[0], variance[0] = 1.0, 0.0, 0.0
    result = {"alpha_bar": values.float(), "coef_x0": coef_x0.float(),
              "coef_xt": coef_xt.float(), "posterior_variance": variance.float()}
    if any(not torch.isfinite(value).all() for value in result.values()):
        raise ValueError("alpha_bar produces nonfinite float32 reverse coefficients")
    # Float32 inference cannot represent a schedule that rounds onto 0 or 1.
    actual = result["alpha_bar"]
    if (torch.any(actual <= 0) or torch.any(actual >= 1)
            or torch.any(actual[1:] >= actual[:-1])):
        raise ValueError("alpha_bar must remain strictly decreasing and in (0, 1) at float32 precision")
    return result


def sample_batch(model: torch.nn.Module, *, alpha_bar, initial: np.ndarray,
                 gaze: np.ndarray, subjects: np.ndarray, method: str,
                 reverse_seed: int, device: str | torch.device,
                 progress: Callable[[], None] | None = None) -> np.ndarray:
    """Sample one supplied-noise batch on every timestep; return float32 [B,C,T].

    ``method`` is ``ddpm`` (fixed posterior variance) or ``ddim`` (eta=0).
    The private device-local generator consumes reverse noise only for DDPM
    timesteps above zero. Global RNG states and caller arrays are untouched.
    The prior model mode is restored on success and on sampling/callback errors.
    """
    if method not in ("ddpm", "ddim"):
        raise ValueError("method must be 'ddpm' or 'ddim'")
    if (isinstance(reverse_seed, bool) or not isinstance(reverse_seed, Integral)
            or reverse_seed < 0 or reverse_seed > 2**64 - 1):
        raise ValueError("reverse_seed must be an integer in [0, 2**64-1]")
    initial = np.asarray(initial)
    gaze = np.asarray(gaze, dtype=np.float32)
    subjects = np.asarray(subjects)
    if (initial.dtype != np.float32 or initial.ndim != 3 or min(initial.shape) < 1
            or not np.isfinite(initial).all()):
        raise ValueError("initial must be a nonempty finite float32 [B,C,T] array")
    if (gaze.shape != (len(initial), 2) or not np.isfinite(gaze).all()
            or subjects.shape != (len(initial),) or subjects.dtype.kind not in "iu"
            or np.any(subjects < 0) or np.any(subjects > np.iinfo(np.int64).max)):
        raise ValueError("Finite [B,2] gaze and nonnegative int64-compatible [B] subjects are required")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable or None")
    device = torch.device(device)
    coefficients = {key: value.to(device=device)
                    for key, value in ddpm_coefficients(alpha_bar).items()}
    schedule = coefficients["alpha_bar"]
    x = torch.as_tensor(initial, dtype=torch.float32, device=device).clone()
    g = torch.as_tensor(gaze, dtype=torch.float32, device=device)
    s = torch.as_tensor(subjects.astype(np.int64, copy=False), dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(int(reverse_seed)) if method == "ddpm" else None
    previous_mode = model.training
    model.eval()
    try:
        with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=False):
            for index in reversed(range(len(schedule))):
                timestep = torch.full((len(initial),), index, dtype=torch.long, device=device)
                velocity = model(x, timestep, g, s)
                if (not isinstance(velocity, torch.Tensor) or velocity.shape != x.shape
                        or velocity.device != x.device or not velocity.is_floating_point()
                        or not torch.isfinite(velocity).all()):
                    raise ValueError("Sampler received an invalid model output")
                velocity = velocity.float()
                if method == "ddim":
                    previous = schedule[index - 1] if index > 0 else schedule.new_tensor(1.0)
                    x = ddim_velocity_step(x, velocity, schedule[index], previous)
                else:
                    clean = schedule[index].sqrt() * x - (1.0 - schedule[index]).sqrt() * velocity
                    mean = coefficients["coef_x0"][index] * clean + coefficients["coef_xt"][index] * x
                    if index > 0:
                        noise = torch.randn(x.shape, generator=rng, device=device, dtype=torch.float32)
                        x = mean + coefficients["posterior_variance"][index].sqrt() * noise
                    else:
                        x = mean
                if not torch.isfinite(x).all():
                    raise ValueError("Sampler produced nonfinite EEG")
                if progress is not None:
                    progress()
            return x.cpu().numpy().copy()
    finally:
        model.train(previous_mode)
