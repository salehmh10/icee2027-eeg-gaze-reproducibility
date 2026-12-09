"""Deterministic FP32 ODE solvers for the separately launched G8 sampler study.

Euler deliberately retains the arithmetic and time construction of the frozen
G5/G6/G8 production sampler. Heun is the explicit trapezoidal predictor-corrector:
two field evaluations per step, including the last corrector at time one. No
randomness, clipping, normalization, guidance or model fitting happens here.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

from .c_generator_models import _integer


def function_evaluations(method: str, steps: int) -> int:
    """Return the exact field-evaluation budget, validating both arguments."""
    steps = _integer(steps, "steps")
    if not isinstance(method, str) or method not in ("euler", "heun"):
        raise ValueError("method must be 'euler' or 'heun'")
    return steps * (1 if method == "euler" else 2)


def _validate(model, noise, gaze, subjects, boundary):
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if boundary is not None and not callable(boundary):
        raise TypeError("boundary must be callable or None")
    if (not isinstance(noise, torch.Tensor) or noise.ndim != 3
            or any(size < 1 for size in noise.shape) or not noise.is_floating_point()):
        raise ValueError("noise must be a nonempty floating-point [B,C,T] tensor")
    if (not isinstance(gaze, torch.Tensor) or tuple(gaze.shape) != (noise.shape[0], 2)
            or not gaze.is_floating_point()):
        raise ValueError("gaze must be floating-point [B,2]")
    if (not isinstance(subjects, torch.Tensor) or tuple(subjects.shape) != (noise.shape[0],)
            or subjects.dtype != torch.long):
        raise ValueError("subjects must be torch.long [B]")
    if gaze.device != noise.device or subjects.device != noise.device:
        raise ValueError("Sampling inputs must be on the same device")
    if not torch.isfinite(noise).all() or not torch.isfinite(gaze).all():
        raise ValueError("Sampling noise and gaze must be finite")
    for tensor in (*model.parameters(), *model.buffers()):
        if tensor.device != noise.device:
            raise ValueError("Model parameters, buffers and sampling inputs must share a device")
        if tensor.is_floating_point() and tensor.dtype != torch.float32:
            raise ValueError("sample_flow requires FP32 model parameters and floating-point buffers")


def _velocity(model, state, time, gaze, subjects):
    velocity = model(state, time, gaze, subjects)
    if (not isinstance(velocity, torch.Tensor) or velocity.shape != state.shape
            or not velocity.is_floating_point()):
        raise ValueError("Flow model must return a floating-point velocity with the state's shape")
    if velocity.device != state.device:
        raise ValueError("Flow velocity must be on the state's device")
    # A single final finiteness reduction avoids a host/device synchronization
    # at every field evaluation, as in the frozen production Euler sampler.
    return velocity.float()


@torch.inference_mode()
def sample_flow(model: nn.Module, noise: torch.Tensor, gaze: torch.Tensor,
                subjects: torch.Tensor, *, method: str, steps: int,
                boundary: Callable[[], None] | None = None) -> torch.Tensor:
    """Integrate a supplied noise tensor from time zero to one without gradients.

    Inputs are never mutated. Floating inputs are converted to FP32, matching
    the frozen Euler sampler; the model itself must already have FP32 weights.
    ``boundary`` runs once after each complete numerical step, not after each
    Heun field evaluation. The original model training flag is restored on all
    exits. Heun's provisional state is evaluated at ``(index + 1) / steps``;
    there is no last-step Euler shortcut, so its budget is exactly ``2*steps``.
    """
    function_evaluations(method, steps)
    steps = int(steps)
    _validate(model, noise, gaze, subjects, boundary)
    was_training = model.training
    model.eval()
    try:
        state = noise.detach().to(dtype=torch.float32).clone()
        condition = gaze.to(dtype=torch.float32)
        dt = 1. / steps
        with torch.autocast(device_type=noise.device.type, enabled=False):
            for index in range(steps):
                time = torch.full((noise.shape[0],), index / steps,
                                  device=noise.device, dtype=torch.float32)
                first = _velocity(model, state, time, condition, subjects)
                if method == "euler":
                    # Preserve the exact frozen production update order.
                    state = state + dt * first
                else:
                    provisional = state + dt * first
                    next_time = torch.full((noise.shape[0],), (index + 1) / steps,
                                           device=noise.device, dtype=torch.float32)
                    second = _velocity(model, provisional, next_time, condition, subjects)
                    state = state + (dt / 2.) * (first + second)
                if boundary is not None:
                    boundary()
        if not torch.isfinite(state).all():
            raise FloatingPointError("Flow integration produced nonfinite EEG")
        return state
    finally:
        model.train(was_training)
