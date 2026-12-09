"""Bounded, visible recovery of a numerical failure in one G8 training batch.

No EEG is opened and no training runs on import.  A retry replays every random
stream and model buffer from the batch boundary; it never skips a sample or
updates the optimizer.  A successful call performs exactly one optimizer step.
The caller owns the batch cursor, checkpoint, and persistence of ``policy``.

The closure must only build the loss, not change parameters or optimizer state.
It receives ``float16``, ``bfloat16``, or ``float32`` and must apply that precision
to *both* the main prediction and any differentiable auxiliary rollout.
"""
from __future__ import annotations

import math
import random
from collections.abc import Mapping

import numpy as np
import torch


class NumericRecoveryError(RuntimeError):
    """The batch failed safely before an optimizer update; diagnostics are JSON-safe."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        self.safe_to_checkpoint = True
        super().__init__(
            "Same-batch numerical recovery exhausted without an optimizer update: "
            f"{diagnostics['reason']} (precision={diagnostics['precision']}, "
            f"attempts={diagnostics['attempts']})"
        )


def _snapshot(model, generators):
    streams = list(generators.values()) if isinstance(generators, Mapping) else list(generators)
    # get_rng_state_all would initialize CUDA: never do so for a CPU-only check.
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    return dict(
        python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
        cuda=cuda, generators=[(g, g.get_state().clone()) for g in streams],
        buffers=[(name, value.detach().clone()) for name, value in model.named_buffers()],
    )


def _restore(model, state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda'] is not None:
        torch.cuda.set_rng_state_all(state['cuda'])
    for generator, value in state['generators']:
        generator.set_state(value)
    current = dict(model.named_buffers())
    if set(current) != {name for name, _ in state['buffers']}:
        raise RuntimeError('The loss closure changed the model buffer structure')
    with torch.no_grad():
        for name, value in state['buffers']:
            current[name].copy_(value)


def _gradients(model):
    gradients = [(name, parameter.grad) for name, parameter in model.named_parameters()
                 if parameter.grad is not None]
    if not gradients:
        raise RuntimeError('No parameter gradients were produced by the loss closure')
    if any(gradient.is_sparse for _, gradient in gradients):
        raise ValueError('G8 numerical recovery expects dense gradients')
    devices = {gradient.device for _, gradient in gradients}
    if len(devices) != 1:
        raise ValueError('G8 numerical recovery expects a model on one device')
    finite = torch.stack([torch.isfinite(gradient).all() for _, gradient in gradients])
    if not bool(finite.all().item()):
        failed = [name for (name, _), valid in zip(gradients, finite.cpu().tolist()) if not valid]
        return gradients, None, failed
    # FP32 reduction can itself overflow even if *every* gradient is finite.
    # Double-precision norms keep FP32 gradient magnitudes and their sum safe.
    norms = torch.stack([torch.linalg.vector_norm(gradient.detach(), dtype=torch.float64)
                         for _, gradient in gradients])
    norm = float(torch.linalg.vector_norm(norms).item())
    return gradients, norm, []


def _values(loss, values):
    if not isinstance(loss, torch.Tensor) or loss.numel() != 1:
        raise ValueError('The closure loss must be a scalar tensor')
    if not isinstance(values, (tuple, list)) or len(values) != 4:
        raise ValueError('The closure must return four detached scalar loss values')
    result = []
    for value in values:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1 or value.requires_grad:
                raise ValueError('Reported loss values must be detached scalars')
            value = value.item()
        result.append(float(value))
    return tuple(result)


def stable_step(model, optimizer, scaler, closure, generators, *, max_norm, policy,
                event_callback=None, cancelled=None):
    """Return ``(four_loss_floats, diagnostics)`` after exactly one safe update.

    ``policy`` is a mutable, checkpointed dict. Defaults are ``mode=float16``,
    ``min_scale=1``, ``max_attempts=8``, and ``bf16_supported=False``. Float16
    failures halve the public scaler scale down to min_scale; a further failure
    switches the persistent mode to BF16 when supported, otherwise FP32. A BF16
    failure gets one FP32 attempt. FP32 failure stops safely without an update.

    Cancellation/exception before optimizer.step restores entry RNG and buffers
    and clears gradients. The caller must defer OS interruption during the
    optimizer update, as its existing safe-batch signal handler does. An error
    *inside* optimizer.step cannot be rolled back here and must never be saved
    as a completed batch by the caller.
    """
    defaults = dict(mode='float16', min_scale=1.0, max_attempts=8, bf16_supported=False)
    for key, value in defaults.items():
        policy.setdefault(key, value)
    if policy['mode'] not in ('float16', 'bfloat16', 'float32'):
        raise ValueError('Unknown numerical recovery precision')
    if policy['mode'] == 'bfloat16' and not policy['bf16_supported']:
        raise ValueError('Checkpoint requests BF16 on an unsupported device')
    if not math.isfinite(float(max_norm)) or max_norm <= 0:
        raise ValueError('max_norm must be finite and positive')
    if not math.isfinite(float(policy['min_scale'])) or policy['min_scale'] < 1:
        raise ValueError('min_scale must be finite and at least one')
    if type(policy['max_attempts']) is not int or policy['max_attempts'] < 1:
        raise ValueError('max_attempts must be a positive integer')
    entry = _snapshot(model, generators)
    retries = []
    step_started = False
    try:
        for attempt in range(1, policy['max_attempts'] + 1):
            _restore(model, entry)
            optimizer.zero_grad(set_to_none=True)
            if cancelled is not None and cancelled():
                raise KeyboardInterrupt('Cancelled before a numerical recovery attempt')
            precision = policy['mode']
            scale = float(scaler.get_scale()) if precision == 'float16' else 1.0
            if not math.isfinite(scale) or scale < policy['min_scale']:
                raise ValueError('The saved gradient scale is invalid for the recovery policy')
            loss, values = closure(precision)
            values = _values(loss, values)
            # Calling scale initializes its public state even when the loss is
            # nonfinite and backward must not run. update(new_scale=...) can
            # then reset the public per-optimizer bookkeeping safely.
            scaled = scaler.scale(loss) if precision == 'float16' else loss
            reason, bad_names, norm = None, [], None
            gradients = None
            if not bool(torch.isfinite(loss.detach()).all().item()) or not all(map(math.isfinite, values)):
                reason = 'nonfinite_loss'
            else:
                scaled.backward()
                if precision == 'float16':
                    scaler.unscale_(optimizer)
                gradients, norm, bad_names = _gradients(model)
                if bad_names:
                    reason = 'nonfinite_gradients'
                elif not math.isfinite(norm):
                    reason = 'nonfinite_double_precision_gradient_norm'
                else:
                    # The divisor is evaluated in Python float64; multiplication
                    # by a coefficient <= 1 cannot overflow a finite gradient.
                    coefficient = min(1.0, float(max_norm) / (norm + 1e-6))
                    with torch.no_grad():
                        for _, gradient in gradients:
                            gradient.mul_(coefficient)
                    if cancelled is not None and cancelled():
                        raise KeyboardInterrupt('Cancelled before the optimizer update')
                    diagnostics = dict(attempts=attempt, precision=precision, scale=scale,
                                       grad_norm_before_clip=norm, retries=list(retries),
                                       optimizer_updates=1)
                    step_started = True
                    if precision == 'float16':
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    return values, diagnostics

            next_mode, next_scale = precision, scale
            if precision == 'float16':
                if scale > policy['min_scale']:
                    next_scale = max(float(policy['min_scale']), scale / 2.0)
                else:
                    next_mode = 'bfloat16' if policy['bf16_supported'] else 'float32'
                scaler.update(new_scale=next_scale)
            elif precision == 'bfloat16':
                next_mode = 'float32'
            terminal = precision == 'float32' or attempt == policy['max_attempts']
            event = dict(event='numeric_retry' if not terminal else 'numeric_failure', attempt=attempt,
                         precision=precision, scale=scale, reason=reason,
                         nonfinite_parameter_names=bad_names,
                         next_precision=None if terminal else next_mode,
                         next_scale=None if terminal else next_scale,
                         optimizer_updates=0, same_batch=True)
            retries.append(event)
            _restore(model, entry)
            optimizer.zero_grad(set_to_none=True)
            if event_callback is not None:
                event_callback(event)
            if terminal:
                raise NumericRecoveryError(dict(attempts=attempt, precision=precision,
                                                scale=scale, reason=reason, retries=list(retries),
                                                optimizer_updates=0, rng_restored=True))
            policy['mode'] = next_mode
            # Release the previous graph before the next same-batch attempt.
            del loss, scaled, gradients
    except BaseException as error:
        if not step_started:
            _restore(model, entry)
            optimizer.zero_grad(set_to_none=True)
        if isinstance(error, KeyboardInterrupt):
            error.safe_to_checkpoint = not step_started
        raise
