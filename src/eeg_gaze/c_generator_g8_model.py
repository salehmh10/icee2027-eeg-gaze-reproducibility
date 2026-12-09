"""Additive G8 extensions that retain every G6 state-dictionary key and shape.

Both variants predict the same raw-EEG velocity field as G6. They change no
normalization, loss, sampler or data split. New state is exclusively under
``g8_*`` names. Zero output gates make a freshly warm-started model exactly
G6; the branch weights begin receiving gradients after those gates open.
"""
from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .c_generator_g6_model import MultiTokenGazeFlowGenerator, _CrossAttention
from .c_generator_models import _integer, _real


_BASE_KEYS = {
    'channels', 'time_samples', 'width', 'heads', 'depth', 'patch_size',
    'interaction_rank', 'subject_bias_bound', 'dropout', 'use_geometry',
    'activation_checkpointing', 'gaze_tokens', 'band_width', 'band_heads',
    'band_every', 'sample_rate',
}


def _run(model, module, *args):
    if model.activation_checkpointing and model.training and torch.is_grad_enabled():
        return checkpoint(module, *args, use_reentrant=False, preserve_rng_state=True)
    return module(*args)


def _forward_extensions(model, x, t, gaze, subject_ids):
    """Use the unmodified G6 preparation, blocks and overlapping decoder."""
    model._validate(x, t, gaze, subject_ids)
    patches = x.reshape(x.shape[0], model.channels, model.patch_count, model.patch_size)
    tokens = model.patch_embedding(patches)
    tokens = tokens + model.electrode_embedding.to(tokens.dtype) + model.temporal_embedding.to(tokens.dtype)
    context, global_gaze, gaze_tokens = model.condition_encoder(t, gaze, subject_ids)
    bands = model.band_stem(x, model.electrode_embedding, context)
    bias = model.spatial_condition(gaze, subject_ids)
    if model.use_geometry:
        bias = bias - F.softplus(model.geometry_strength)[None, :, None, None] * model.geometry_distances
    for index, block in enumerate(model.blocks):
        bands = model._g8_before_block(index, tokens, bands)
        tokens = _run(model, block, tokens, context, global_gaze, bias, gaze_tokens, bands)
        tokens = model._g8_after_block(index, tokens)
    return model._decode(tokens, x)


class _BandStateUpdate(nn.Module):
    """Read temporal tokens per electrode, then mix electrodes via rank R."""

    def __init__(self, channels, width, band_width, band_heads, spatial_rank):
        super().__init__()
        self.band_norm = nn.LayerNorm(band_width)
        self.temporal_norm = nn.LayerNorm(width)
        self.temporal_read = _CrossAttention(band_width, width, band_heads)
        self.spatial_read = nn.Parameter(torch.randn(spatial_rank, channels) * .02)
        self.spatial_write = nn.Parameter(torch.randn(channels, spatial_rank) * .02)
        self.spatial_norm = nn.LayerNorm(band_width)
        self.spatial_projection = nn.Linear(band_width, band_width)
        self.output_norm = nn.LayerNorm(band_width)
        self.output = nn.Sequential(nn.Linear(band_width, 2 * band_width), nn.SiLU(),
                                    nn.Linear(2 * band_width, band_width))

    def forward(self, tokens, bands):
        b, c, n, w = tokens.shape
        k, bw = bands.shape[-2:]
        temporal = self.temporal_read(
            self.band_norm(bands).reshape(b * c, k, bw),
            self.temporal_norm(tokens).reshape(b * c, n, w),
        ).reshape_as(bands)
        updated = self.spatial_norm(bands + temporal)
        # A rank-R channel mixer without constructing a C by C attention map.
        read = self.spatial_read.softmax(dim=-1)
        write = self.spatial_write.softmax(dim=-1)
        summaries = torch.einsum('rc,bckw->brkw', read, updated)
        mixed = torch.einsum('cr,brkw->bckw', write, summaries)
        return self.output(self.output_norm(temporal + self.spatial_projection(mixed)))


class PersistentSpectralGazeFlowGenerator(MultiTokenGazeFlowGenerator):
    """A persistent band state, updated immediately before each G6 band reader."""

    model_name = 'g8_spectral'

    def __init__(self, num_subjects, *, spatial_rank=8, update_scale=.1, **base):
        super().__init__(num_subjects, **base)
        rank = _integer(spatial_rank, 'spatial_rank')
        if rank > self.channels:
            raise ValueError('spatial_rank must not exceed the electrode count')
        scale = _real(update_scale, 'update_scale')
        if not 0 < scale <= 1:
            raise ValueError('update_scale must be in (0, 1]')
        indices = [i for i, block in enumerate(self.blocks) if block.use_bands]
        if not indices:
            raise ValueError('g8_spectral requires at least one G6 band-reading block')
        band_width = self.band_stem.norm.normalized_shape[0]
        band_heads = base.get('band_heads', 4)
        self.g8_spectral_scale = scale
        self.g8_spectral_slots = {index: slot for slot, index in enumerate(indices)}
        self.g8_spectral_gate = nn.Parameter(torch.zeros(len(indices)))
        self.g8_spectral_updates = nn.ModuleDict({
            str(index): _BandStateUpdate(self.channels, self.width, band_width, band_heads, rank)
            for index in indices
        })

    def _g8_before_block(self, index, tokens, bands):
        if index not in self.g8_spectral_slots:
            return bands
        delta = _run(self, self.g8_spectral_updates[str(index)], tokens, bands)
        gate = self.g8_spectral_gate[self.g8_spectral_slots[index]].tanh()
        # Carry this state into later blocks, rather than restarting at the stem.
        return bands + self.g8_spectral_scale * gate * delta

    def _g8_after_block(self, index, tokens):
        return tokens

    def forward(self, x, t, gaze, subject_ids):
        return _forward_extensions(self, x, t, gaze, subject_ids)


class _MemoryProcessor(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = _CrossAttention(width, width, heads)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, memory):
        normalized = self.attention_norm(memory)
        memory = memory + self.attention(normalized, normalized)
        return memory + self.mlp(self.mlp_norm(memory))


class _SharedMemory(nn.Module):
    """Per-example latent workspace; no state is retained between forwards."""

    def __init__(self, width, heads, memory_tokens, memory_width, memory_heads, process_depth):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, memory_tokens, memory_width) * .02)
        self.query_norm = nn.LayerNorm(memory_width)
        self.token_norm = nn.LayerNorm(width)
        self.read = _CrossAttention(memory_width, width, memory_heads)
        self.process = nn.ModuleList([_MemoryProcessor(memory_width, memory_heads)
                                      for _ in range(process_depth)])
        self.memory_norm = nn.LayerNorm(memory_width)
        self.write = _CrossAttention(width, memory_width, heads)

    def forward(self, tokens):
        b, c, n, w = tokens.shape
        flattened = self.token_norm(tokens).reshape(b, c * n, w)
        queries = self.queries.expand(b, -1, -1)
        memory = queries + self.read(self.query_norm(queries), flattened)
        for block in self.process:
            memory = block(memory)
        return self.write(flattened, self.memory_norm(memory)).reshape_as(tokens)


class SharedMemoryGazeFlowGenerator(MultiTokenGazeFlowGenerator):
    """One read/process/write branch with the full G6 token path as bypass.

    ``insert_after`` is one-based, and defaults to the middle G6 block.
    """

    model_name = 'g8_memory'

    def __init__(self, num_subjects, *, memory_tokens=32, memory_width=128,
                 memory_heads=4, process_depth=1, insert_after=None, **base):
        super().__init__(num_subjects, **base)
        count = _integer(memory_tokens, 'memory_tokens')
        width = _integer(memory_width, 'memory_width')
        heads = _integer(memory_heads, 'memory_heads')
        depth = _integer(process_depth, 'process_depth')
        position = max(1, self.depth // 2) if insert_after is None else _integer(insert_after, 'insert_after')
        if width % heads:
            raise ValueError('memory_width must be divisible by memory_heads')
        if position > self.depth:
            raise ValueError('insert_after must name an existing G6 block (one-based)')
        self.g8_memory_insert_after = position
        self.g8_memory_gate = nn.Parameter(torch.zeros(()))
        self.g8_memory = _SharedMemory(self.width, base.get('heads', 6), count, width, heads, depth)

    def _g8_before_block(self, index, tokens, bands):
        return bands

    def _g8_after_block(self, index, tokens):
        if index + 1 != self.g8_memory_insert_after:
            return tokens
        delta = _run(self, self.g8_memory, tokens)
        return tokens + self.g8_memory_gate.tanh() * delta

    def forward(self, x, t, gaze, subject_ids):
        return _forward_extensions(self, x, t, gaze, subject_ids)


def build_g8(num_subjects, variant, config: Mapping | None = None, *,
             electrode_coordinates=None, extension: Mapping | None = None):
    """Build a fresh extension; use ``load_g6_weights`` explicitly to warm-start."""
    if config is not None and not isinstance(config, Mapping):
        raise TypeError('config must be a mapping or None')
    if extension is not None and not isinstance(extension, Mapping):
        raise TypeError('extension must be a mapping or None')
    options, extra = dict(config or {}), dict(extension or {})
    if any(not isinstance(key, str) for key in (*options, *extra)):
        raise TypeError('config and extension keys must be strings')
    if set(options) - _BASE_KEYS:
        raise ValueError(f'Unknown G6 base settings: {sorted(set(options) - _BASE_KEYS)}')
    variants = {
        'g8_spectral': (PersistentSpectralGazeFlowGenerator, {'spatial_rank', 'update_scale'}),
        'g8_memory': (SharedMemoryGazeFlowGenerator, {
            'memory_tokens', 'memory_width', 'memory_heads', 'process_depth', 'insert_after'}),
    }
    if not isinstance(variant, str) or variant not in variants:
        raise ValueError('variant must be g8_spectral or g8_memory')
    cls, allowed = variants[variant]
    if set(extra) - allowed:
        raise ValueError(f'Unknown {variant} extension settings: {sorted(set(extra) - allowed)}')
    return cls(num_subjects, electrode_coordinates=electrode_coordinates, **options, **extra)


def load_g6_weights(model, state_dict: Mapping):
    """Load all inherited G6 state, permitting only missing ``g8_*`` keys.

    Validate the entire mapping before mutating any weights. No prefix stripping,
    shape filtering, dtype conversion, optimizer restore, or file I/O is done.
    The returned PyTorch incompatible-keys object lists the new, unloaded state.
    """
    if not isinstance(model, MultiTokenGazeFlowGenerator):
        raise TypeError('model must extend MultiTokenGazeFlowGenerator')
    if not isinstance(state_dict, Mapping) or any(not isinstance(key, str) for key in state_dict):
        raise TypeError('state_dict must be a string-keyed mapping')
    expected = model.state_dict()
    if not any(key.startswith('g8_') for key in expected):
        raise TypeError('model must have g8_ extension state; plain G6 is not supported')
    missing = set(expected) - set(state_dict)
    unexpected = set(state_dict) - set(expected)
    missing_base = sorted(key for key in missing if not key.startswith('g8_'))
    if missing_base or unexpected:
        raise RuntimeError(f'Invalid G6 state: missing base keys={missing_base}; unexpected keys={sorted(unexpected)}')
    for key, value in state_dict.items():
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f'G6 state value is not a tensor: {key}')
        target = expected[key]
        if value.shape != target.shape:
            raise RuntimeError(f'G6 state shape mismatch for {key}: {tuple(value.shape)} != {tuple(target.shape)}')
        if value.dtype != target.dtype:
            raise RuntimeError(f'G6 state dtype mismatch for {key}: {value.dtype} != {target.dtype}')
    result = model.load_state_dict(state_dict, strict=False)
    if set(result.missing_keys) != missing or result.unexpected_keys:
        raise RuntimeError('G6 state load did not match the validated key mapping')
    return result
