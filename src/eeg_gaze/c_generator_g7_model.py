"""G7: G2 U-Net with joint condition tokens and a conditional transformer middle.

This is an architecture-only experiment, trained from scratch. The unchanged
caller supplies the velocity target and diffusion schedule. No clean EEG, gaze
class, pretrained vision weights, spatial electrode grid or auxiliary loss is
used here. All 128 electrodes remain in the input/output; temporal attention
operates on learned convolutional features, not individual electrode tokens.
"""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from .c_generator_models import ConditionalUNet1D, _integer


class JointConditionTokens(nn.Module):
    """Six continuous gaze views plus one identity token; jointly mixed once.

Each gaze token sees both coordinates and all four Fourier frequencies. The
six slots are learned views, not six gaze bins. Retaining raw xy avoids making
the representation purely periodic. These conditions are independent of the
EEG and diffusion time; their interaction with EEG occurs in cross-attention.
"""

    def __init__(self, num_subjects, width, subject_width, heads, ff_multiplier):
        super().__init__()
        self.width = width
        self.register_buffer('frequencies', torch.tensor([1., 2., 4., 8.]))
        self.gaze_projection = nn.Sequential(
            nn.Linear(18, width), nn.SiLU(), nn.Linear(width, 6 * width))
        self.subject_embedding = nn.Embedding(num_subjects, subject_width)
        self.subject_projection = nn.Linear(subject_width, width)
        self.slot_embedding = nn.Parameter(torch.empty(1, 7, width))
        nn.init.normal_(self.slot_embedding, std=0.02)
        self.mixer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * ff_multiplier,
            dropout=0.0, activation='gelu', batch_first=True, norm_first=True)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, gaze, subject_ids):
        # Trigonometry stays float32 under AMP; the linear layers follow AMP.
        xy = gaze.float()
        angles = math.pi * xy[:, :, None] * self.frequencies.float()[None, None, :]
        features = torch.cat((xy, angles.sin().flatten(1), angles.cos().flatten(1)), dim=-1)
        features = features.to(dtype=self.gaze_projection[0].weight.dtype)
        gaze_tokens = self.gaze_projection(features).reshape(-1, 6, self.width)
        subject_token = self.subject_projection(self.subject_embedding(subject_ids))[:, None, :]
        tokens = torch.cat((gaze_tokens, subject_token), dim=1)
        tokens = tokens + self.slot_embedding.to(dtype=tokens.dtype)
        return self.output_norm(self.mixer(tokens))


class ConditionCrossAttention(nn.Module):
    """EEG tokens supply queries; seven joint condition tokens supply keys/values."""

    def __init__(self, width, condition_width, heads):
        super().__init__()
        self.query_norm = nn.LayerNorm(width)
        self.context_norm = nn.LayerNorm(condition_width)
        self.attention = nn.MultiheadAttention(
            width, heads, kdim=condition_width, vdim=condition_width,
            dropout=0.0, batch_first=True)
        # Nonzero initialization lets the new condition path learn immediately.
        self.gate = nn.Parameter(torch.tensor(math.atanh(0.1)))

    def forward(self, tokens, context):
        query, key_value = self.query_norm(tokens), self.context_norm(context)
        attended, _ = self.attention(query, key_value, key_value, need_weights=False)
        return tokens + self.gate.tanh().to(dtype=tokens.dtype) * attended


class ConditionalMiddleBlock(nn.Module):
    """Full temporal self-attention, condition cross-attention, and token MLP.

No classification token or pooling is used: every EEG feature token survives.
Diffusion time reaches this middle through the surrounding G2 residual blocks.
"""

    def __init__(self, width, condition_width, heads, ff_multiplier):
        super().__init__()
        self.self_norm = nn.LayerNorm(width)
        self.self_attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        self.self_gate = nn.Parameter(torch.tensor(math.atanh(0.1)))
        self.cross_attention = ConditionCrossAttention(width, condition_width, heads)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width * ff_multiplier), nn.GELU(),
                                nn.Linear(width * ff_multiplier, width))
        self.ff_gate = nn.Parameter(torch.tensor(math.atanh(0.1)))

    def forward(self, tokens, context):
        normalized = self.self_norm(tokens)
        attended, _ = self.self_attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + self.self_gate.tanh().to(dtype=tokens.dtype) * attended
        tokens = self.cross_attention(tokens, context)
        return tokens + self.ff_gate.tanh().to(dtype=tokens.dtype) * self.ff(self.ff_norm(tokens))


class ConditionalTokenUNet1D(ConditionalUNet1D):
    """G2 base, cross-attention at level 2 both ways, two middle blocks.

For 500 samples the padded resolutions are 504,252,126,63. Cross-attention
therefore operates at 126 (encoder), 63 (both middle blocks), and 126 (decoder).
The existing global time/gaze/subject scale-shift residual conditioning stays.
"""

    def __init__(self, num_subjects, *, channels=128, time_samples=500,
                 num_timesteps=1000, widths=(64, 128, 256, 256), condition_dim=256,
                 subject_embedding_dim=128, residual_blocks=2, attention_levels=(2, 3),
                 attention_heads=4, dropout=0.0, token_width=256,
                 middle_blocks=2, ff_multiplier=2):
        if len(widths) != 4:
            raise ValueError('G7 requires four U-Net levels')
        token_width = _integer(token_width, 'token_width')
        middle_blocks = _integer(middle_blocks, 'middle_blocks')
        ff_multiplier = _integer(ff_multiplier, 'ff_multiplier')
        attention_heads = _integer(attention_heads, 'attention_heads')
        if token_width % attention_heads or widths[2] % attention_heads:
            raise ValueError('Condition and cross-attention widths must divide into heads')
        if dropout != 0.0:
            raise ValueError('G7 v1 uses zero dropout throughout')
        super().__init__(num_subjects, adaptive=True, channels=channels,
                         time_samples=time_samples, num_timesteps=num_timesteps,
                         widths=widths, condition_dim=condition_dim,
                         subject_embedding_dim=subject_embedding_dim,
                         residual_blocks=residual_blocks, attention_levels=attention_levels,
                         attention_heads=attention_heads, dropout=dropout)
        self.model_name = 'g7'
        # Replace, rather than accidentally retaining, the old middle attention.
        self.mid_attention = nn.Identity()
        self.condition_tokens = JointConditionTokens(
            num_subjects, token_width, subject_embedding_dim, attention_heads, ff_multiplier)
        self.down_cross_attention = ConditionCrossAttention(widths[2], token_width, attention_heads)
        self.up_cross_attention = ConditionCrossAttention(widths[2], token_width, attention_heads)
        middle_length = (self.time_samples + self.pad_multiple - 1) // self.pad_multiple
        self.middle_position = nn.Parameter(torch.empty(1, middle_length, widths[-1]))
        nn.init.normal_(self.middle_position, std=0.02)
        self.middle_blocks = nn.ModuleList([
            ConditionalMiddleBlock(widths[-1], token_width, attention_heads, ff_multiplier)
            for _ in range(middle_blocks)])

    def forward(self, x, timesteps, gaze, subject_ids):
        self._check_inputs(x, timesteps, gaze, subject_ids)
        global_condition = self.condition_encoder(timesteps, gaze, subject_ids)
        context = self.condition_tokens(gaze, subject_ids)
        h = self.input_projection(F.pad(x, (0, (-self.time_samples) % self.pad_multiple)))
        skips = []
        for level, blocks in enumerate(self.down_blocks):
            for block in blocks:
                h = block(h, global_condition)
            h = self.down_attention[level](h)
            if level == 2:
                h = self.down_cross_attention(h.transpose(1, 2), context).transpose(1, 2)
            skips.append(h)
            if level < len(self.downsample):
                h = self.downsample[level](h)
        h = self.mid1(h, global_condition)
        tokens = h.transpose(1, 2) + self.middle_position.to(dtype=h.dtype)
        for block in self.middle_blocks:
            tokens = block(tokens, context)
        h = self.mid2(tokens.transpose(1, 2), global_condition)
        for reverse_level, blocks in enumerate(self.up_blocks):
            h = torch.cat((h, skips.pop()), dim=1)
            for block in blocks:
                h = block(h, global_condition)
            h = self.up_attention[reverse_level](h)
            if reverse_level == 1:  # Original level 2, after the first upsample.
                h = self.up_cross_attention(h.transpose(1, 2), context).transpose(1, 2)
            if reverse_level < len(self.upsample):
                h = self.upsample[reverse_level](h)
        return self.output_projection(h)[..., :self.time_samples]


def build_g7(num_subjects, config):
    """Build without file reads, checkpoints, pretrained weights or training."""
    if not isinstance(config, Mapping):
        raise TypeError('G7 configuration must be a mapping')
    allowed = {'channels', 'time_samples', 'num_timesteps', 'widths', 'condition_dim',
               'subject_embedding_dim', 'residual_blocks', 'attention_levels',
               'attention_heads', 'dropout', 'token_width', 'middle_blocks', 'ff_multiplier'}
    if set(config) - allowed:
        raise ValueError(f'Unknown G7 settings: {sorted(set(config) - allowed)}')
    return ConditionalTokenUNet1D(num_subjects, **dict(config))
