"""G6: continuous multi-token gaze routing into electrode/time and band features.

Fresh conditional flow model. G5's factorized backbone, overlap decoder and
bounded identity/gaze spatial bias are reused without loading learned weights.
Frequency features use the entire 1-second window, never a 25-sample patch.
No classifier-free guidance, teacher, discretized gaze labels or new split.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .c_generator_g5_model import GazeResponseFlowGenerator, _FlowConditions, _FlowBlock, flow_sample
from .c_generator_g5_response import BANDS


class _TokenConditions(_FlowConditions):
    def __init__(self, subjects, width, token_count):
        super().__init__(subjects, width)
        self.token_count, self.width = token_count, width
        self.gaze_tokens = nn.Sequential(nn.Linear(18, width), nn.SiLU(),
                                         nn.Linear(width, token_count * width))
        self.slots = nn.Parameter(torch.randn(1, token_count, width) * .02)

    def forward(self, t, gaze, subjects):
        context, global_gaze = super().forward(t, gaze, subjects)
        angles = gaze.float()[:, :, None] * self.gaze_frequencies[None, None, :]
        encoded = torch.cat((gaze.float(), angles.sin().flatten(1), angles.cos().flatten(1)), 1)
        tokens = self.gaze_tokens(encoded).reshape(-1, self.token_count, self.width) + self.slots
        return context, global_gaze, tokens


class _CrossAttention(nn.Module):
    def __init__(self, query_width, condition_width, heads):
        super().__init__()
        self.width, self.heads = query_width, heads
        self.q = nn.Linear(query_width, query_width)
        self.kv = nn.Linear(condition_width, query_width * 2)
        self.output = nn.Linear(query_width, query_width)

    def forward(self, queries, conditions):
        b, n, w = queries.shape
        q = self.q(queries).reshape(b, n, self.heads, w // self.heads).transpose(1, 2)
        k, v = self.kv(conditions).reshape(b, -1, 2, self.heads, w // self.heads).unbind(2)
        attended = F.scaled_dot_product_attention(q, k.transpose(1, 2), v.transpose(1, 2))
        return self.output(attended.transpose(1, 2).reshape(b, n, w))


class _BandStem(nn.Module):
    def __init__(self, channels, samples, sample_rate, width, backbone_width):
        super().__init__()
        frequencies = torch.fft.rfftfreq(samples, 1. / sample_rate)
        masks = torch.stack([(frequencies >= lo) & ((frequencies <= hi) if i == len(BANDS)-1
                             else (frequencies < hi)) for i, (lo, hi) in enumerate(BANDS)])
        if not masks.any(1).all():
            raise ValueError('Full window must resolve all configured frequency bands')
        self.register_buffer('masks', masks.float())
        self.spectral = nn.Linear(2 * len(frequencies), width)
        self.band_embedding = nn.Parameter(torch.randn(1, 1, len(BANDS), width) * .02)
        self.electrode = nn.Linear(backbone_width, width)
        self.context = nn.Linear(backbone_width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, electrodes, context):
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.rfft(x.float(), dim=-1, norm='ortho')
            masked = spectrum[:, :, None, :] * self.masks[None, None]
            features = torch.cat((masked.real, masked.imag), -1)
        # Phase-bearing complex components are retained in these learned summaries.
        projected = self.spectral(features)
        return self.norm(projected + self.band_embedding.to(projected.dtype) +
                         self.electrode(electrodes) + self.context(context)[:, None, None, :])


class _RoutingBlock(_FlowBlock):
    def __init__(self, width, heads, dropout, band_width, band_heads, use_bands):
        super().__init__(width, heads, dropout)
        self.token_norm = nn.LayerNorm(width)
        self.gaze_attention = _CrossAttention(width, width, heads)
        self.gaze_gate = nn.Parameter(torch.tensor(math.atanh(.1)))
        self.use_bands = use_bands
        if use_bands:
            self.band_norm = nn.LayerNorm(band_width)
            self.band_gaze_attention = _CrossAttention(band_width, width, band_heads)
            self.band_query = nn.Linear(width, band_width)
            self.band_read = _CrossAttention(band_width, band_width, band_heads)
            self.band_output = nn.Linear(band_width, width)
            self.band_gate = nn.Parameter(torch.tensor(math.atanh(.1)))

    def forward(self, x, context, global_gaze, spatial_bias, gaze_tokens, bands):
        x = super().forward(x, context, global_gaze, spatial_bias)
        b, c, n, w = x.shape
        routed = self.gaze_attention(self.token_norm(x).reshape(b, c*n, w), gaze_tokens)
        x = x + self.gaze_gate.tanh() * routed.reshape(b, c, n, w)
        if self.use_bands:
            bw = bands.shape[-1]
            conditioned = bands + self.band_gaze_attention(
                self.band_norm(bands).reshape(b, -1, bw), gaze_tokens).reshape_as(bands)
            read = self.band_read(self.band_query(self.token_norm(x)).reshape(b*c, n, bw),
                                  conditioned.reshape(b*c, len(BANDS), bw))
            x = x + self.band_gate.tanh() * self.band_output(read).reshape(b, c, n, w)
        return x


class MultiTokenGazeFlowGenerator(GazeResponseFlowGenerator):
    model_name = 'g6'

    def __init__(self, num_subjects, *, gaze_tokens=6, band_width=64, band_heads=4,
                 band_every=2, sample_rate=500, **kwargs):
        if type(gaze_tokens) is not int or not 4 <= gaze_tokens <= 8:
            raise ValueError('Use four to eight distinct continuous gaze tokens')
        if any(type(v) is not int or v <= 0 for v in (band_width, band_heads, band_every, sample_rate)):
            raise ValueError('Band parameters must be positive integers')
        if band_width % band_heads:
            raise ValueError('band_width must be divisible by band_heads')
        super().__init__(num_subjects, **kwargs)
        self.condition_encoder = _TokenConditions(num_subjects, self.width, gaze_tokens)
        self.band_stem = _BandStem(self.channels, self.time_samples, sample_rate, band_width, self.width)
        heads, dropout = kwargs.get('heads', 6), kwargs.get('dropout', 0.)
        self.blocks = nn.ModuleList([_RoutingBlock(self.width, heads, dropout, band_width, band_heads,
                                                  (i+1) % band_every == 0) for i in range(self.depth)])

    def forward(self, x, t, gaze, subject_ids):
        self._validate(x, t, gaze, subject_ids)
        patches = x.reshape(x.shape[0], self.channels, self.patch_count, self.patch_size)
        tokens = self.patch_embedding(patches)
        tokens = tokens + self.electrode_embedding.to(tokens.dtype) + self.temporal_embedding.to(tokens.dtype)
        context, global_gaze, gaze_tokens = self.condition_encoder(t, gaze, subject_ids)
        bands = self.band_stem(x, self.electrode_embedding, context)
        bias = self.spatial_condition(gaze, subject_ids)
        if self.use_geometry:
            bias = bias - F.softplus(self.geometry_strength)[None, :, None, None] * self.geometry_distances
        for block in self.blocks:
            args = (tokens, context, global_gaze, bias, gaze_tokens, bands)
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                tokens = checkpoint(block, *args, use_reentrant=False, preserve_rng_state=True)
            else:
                tokens = block(*args)
        return self._decode(tokens, x)


def build_g6(num_subjects, config: Mapping | None = None, *, electrode_coordinates=None):
    options = dict(config or {})
    allowed = {'channels', 'time_samples', 'width', 'heads', 'depth', 'patch_size', 'interaction_rank',
               'subject_bias_bound', 'dropout', 'use_geometry', 'activation_checkpointing',
               'gaze_tokens', 'band_width', 'band_heads', 'band_every', 'sample_rate'}
    if set(options) - allowed:
        raise ValueError(f'Unknown G6 settings: {sorted(set(options)-allowed)}')
    return MultiTokenGazeFlowGenerator(num_subjects, electrode_coordinates=electrode_coordinates, **options)
