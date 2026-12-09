"""Gaze/identity-conditioned adaptation of the pinned ZUNA1.1 decoder.

The original DecoderBlock, norms, FFN, time embedding and self-attention are
used directly. Only cross-attention execution (SDPA, non-spatial condition
tokens), the outer forward, and the new condition/LoRA parameters are local.
No observed EEG encoder or sample-wise target statistics enter generation.
"""
from __future__ import annotations

from dataclasses import fields
import importlib
import json
import math
from pathlib import Path
import sys
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

REVISION = '10b9d6c8285ab808685f079f586bdafe3ad2c9a3'
COMMIT = 'c7b0195252e197bf0d1f9a0cebbb602ed0b69284'
WEIGHT_SHA = '295fcddb42ab4623dc1346fba12176798d97ab95389c666907e32cbce23f7f33'
ASSET = f'assets/zuna/{REVISION}'
VENDOR = f'provenance/reference_sources/zuna_{COMMIT}'


def upstream(root):
    folder = Path(root) / VENDOR / 'src/zuna/inference/AY2l/lingua'
    if not folder.is_dir():
        raise FileNotFoundError('Run scripts/c_57_download_zuna.py first')
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    base = importlib.import_module('lingua.transformer')
    cross = importlib.import_module('apps.AY2latent_bci.xattn')
    for module in (base, cross):
        if not Path(module.__file__).resolve().is_relative_to(folder.resolve()):
            raise RuntimeError('A different lingua package was already imported')
    return base, cross


def condition_cross_sdpa(self, xq, xkv, freq_cis=None, tok_idx=None,
                         cross_tok_idx=None, mask=None, attn_impl='sdpa'):
    """Same projections/QK norm/scaling as upstream; no EEG RoPE on gaze tokens."""
    if mask is not None or self.rope_dim != 0:
        raise ValueError('Condition cross-attention requires separate batches and non-spatial tokens')
    batch, nq, _ = xq.shape
    nk = xkv.shape[1]
    q = self.wq(xq.to(self.wq.weight.dtype)).view(batch, nq, self.n_heads, self.head_dim)
    k = self.wk(xkv.to(self.wk.weight.dtype)).view(batch, nk, self.n_kv_heads, self.head_dim)
    v = self.wv(xkv.to(self.wv.weight.dtype)).view(batch, nk, self.n_kv_heads, self.head_dim)
    if self.do_QK_norm:
        q, k = self.q_norm(q), self.k_norm(k)
    if self.heads_per_group != 1:
        k = k.repeat_interleave(self.heads_per_group, dim=2)
        v = v.repeat_interleave(self.heads_per_group, dim=2)
    output = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                            v.transpose(1, 2), dropout_p=0.0)
    return self.wo(output.transpose(1, 2).contiguous().view(batch, nq, -1))


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.a = nn.Parameter(torch.empty(rank, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scaling = alpha / rank

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.a), self.b) * self.scaling


class ConditionEncoder(nn.Module):
    def __init__(self, subjects, gaze_tokens=6, latent_dim=32, t_dim=64):
        super().__init__()
        self.gaze_tokens, self.latent_dim = gaze_tokens, latent_dim
        self.register_buffer('frequencies', math.pi * torch.tensor([1., 2., 4., 8.]))
        self.gaze = nn.Sequential(nn.Linear(18, 128), nn.SiLU(), nn.Linear(128, gaze_tokens * latent_dim))
        self.slots = nn.Parameter(torch.randn(gaze_tokens, latent_dim) * 0.02)
        self.subject = nn.Embedding(subjects, t_dim)
        nn.init.normal_(self.subject.weight, std=0.02)
        self.subject_token = nn.Linear(t_dim, latent_dim)
        self.global_gaze = nn.Sequential(nn.Linear(18, 128), nn.SiLU(), nn.Linear(128, t_dim))
        self.global_subject = nn.Sequential(nn.Linear(t_dim, t_dim), nn.SiLU(), nn.Linear(t_dim, t_dim))
        for layer in (self.global_gaze[-1], self.global_subject[-1]):
            nn.init.normal_(layer.weight, std=0.001)
            nn.init.zeros_(layer.bias)

    def forward(self, gaze, subject):
        angles = gaze.float()[:, :, None] * self.frequencies[None, None, :]
        f = torch.cat((gaze.float(), angles.sin().flatten(1), angles.cos().flatten(1)), dim=1)
        identity = self.subject(subject)
        tokens = self.gaze(f).reshape(-1, self.gaze_tokens, self.latent_dim) + self.slots
        tokens = torch.cat((tokens, self.subject_token(identity)[:, None, :]), dim=1)
        context = self.global_gaze(f) + self.global_subject(identity)
        return tokens, context[:, None, :]


class DecoderBackbone(nn.Module):
    """Parameter-identical layout to upstream DecoderTransformer (APE disabled)."""
    def __init__(self, base, cross, settings):
        super().__init__()
        accepted = {f.name for f in fields(cross.DecoderArgs)}
        args = cross.DecoderArgs(**{k: v for k, v in settings.items() if k in accepted})
        self.rope_embeddings = base.RotaryEmbedding(args.rope_theta, args.head_dim,
                                                    args.max_seqlen, args.rope_dim)
        self.layers = nn.ModuleList([cross.DecoderBlock(args) for _ in range(args.n_layers)])
        self.tok_embeddings = nn.Linear(settings['input_dim'], args.dim)
        self.t_embedder = cross.FourierConditioner(args.t_dim, std=0.02)
        self.encoder_proj = nn.Linear(settings['encoder_output_dim'], args.dim)
        self.norm = cross.AdaRMSNorm(args.t_dim, args.dim, eps=args.norm_eps)
        self.output = nn.Linear(args.dim, settings['input_dim'], bias=False)


def tokenize(x):
    """Upstream coarse-time A: [time chunk, electrode, 32 fine samples]."""
    b, c, t = x.shape
    if t % 32:
        raise ValueError('Time length must be divisible by 32')
    return x.reshape(b, c, t // 32, 32).permute(0, 2, 1, 3).reshape(b, -1, 32)


def untokenize(x, channels=128):
    b, seq, fine = x.shape
    if fine != 32 or seq % channels:
        raise ValueError('Invalid EEG token layout')
    return x.reshape(b, seq // channels, channels, fine).permute(0, 2, 1, 3).reshape(b, channels, -1)


class ConditionalZuna(nn.Module):
    def __init__(self, root, config, positions, *, load_weights=True, tiny_settings=None):
        super().__init__()
        base, cross = upstream(root)
        settings = (tiny_settings if tiny_settings is not None else
                    json.loads((Path(root) / ASSET / 'config.json').read_text())['model'])
        if settings['ape_dim'] != 0 or settings['input_dim'] != 32:
            raise ValueError('Unsupported pretrained configuration')
        self.decoder = DecoderBackbone(base, cross, settings)
        self.loaded_parameter_count = 0
        if load_weights:
            from safetensors import safe_open
            weights = Path(root) / ASSET / 'model-00001-of-00001.safetensors'
            with safe_open(weights, framework='pt', device='cpu') as f:
                state = {k.removeprefix('model.decoder.'): f.get_tensor(k)
                         for k in f.keys() if k.startswith('model.decoder.')}
            if not state:
                raise ValueError('Pinned checkpoint contains no model.decoder.* weights')
            # Never ignore mismatches or silently leave pretrained blocks random.
            self.decoder.load_state_dict(state, strict=True)
            self.loaded_parameter_count = sum(t.numel() for t in state.values())
            del state
        self.decoder.requires_grad_(False)
        rank, alpha = config['lora_rank'], config['lora_alpha']
        for block in self.decoder.layers:
            block.cross_attention.rope_dim = 0
            block.cross_attention.forward = MethodType(condition_cross_sdpa, block.cross_attention)
            for attention in (block.attention, block.cross_attention):
                for name in ('wq', 'wk', 'wv', 'wo'):
                    setattr(attention, name, LoRALinear(getattr(attention, name), rank, alpha))
            for name in ('w1', 'w2', 'w3'):
                setattr(block.feed_forward, name, LoRALinear(getattr(block.feed_forward, name), rank, alpha))
            for name in ('cross_attention_x_norm', 'cross_attention_y_norm', 'attention_norm', 'ffn_norm'):
                getattr(block, name).requires_grad_(True)
        for name in ('norm', 'tok_embeddings', 'output', 'encoder_proj'):
            getattr(self.decoder, name).requires_grad_(True)
        self.conditions = ConditionEncoder(config['num_subjects'], config['gaze_tokens'],
                                           settings['encoder_output_dim'])
        self.register_buffer('positions', torch.as_tensor(positions, dtype=torch.long))
        self.activation_checkpointing = config['activation_checkpointing']
        self.channels = config['channels']
        self.noise_sigma = config['noise_sigma']
        self.expected_samples = config['time_samples']

    def forward(self, x, time, gaze, subject):
        if x.ndim != 3 or x.shape[1:] != (self.channels, self.expected_samples):
            raise ValueError('Expected B x 128 x 256 EEG, not packed documents')
        if gaze.shape != (len(x), 2) or subject.shape != (len(x),):
            raise ValueError('Condition batch shapes do not match EEG')
        tokens, global_condition = self.conditions(gaze, subject)
        h = self.decoder.tok_embeddings(tokenize(x))
        context = self.decoder.t_embedder(time.float().reshape(-1, 1)).unsqueeze(1) + global_condition
        kv = self.decoder.encoder_proj(tokens)
        frequencies = self.decoder.rope_embeddings.freqs_cis
        for block in self.decoder.layers:
            def run(h, kv, context, block=block):
                return block(h, kv, context, frequencies, tok_idx=self.positions, attn_impl='sdpa')
            if self.training and self.activation_checkpointing and torch.is_grad_enabled():
                h = checkpoint(run, h, kv, context, use_reentrant=False)
            else:
                h = run(h, kv, context)
        result = self.decoder.output(self.decoder.norm(h, context))
        return untokenize(result.float(), self.channels)

    def trainable_state(self):
        return {k: p.detach().cpu().clone() for k, p in self.named_parameters() if p.requires_grad}

    def load_trainable_state(self, state):
        expected = {k: p for k, p in self.named_parameters() if p.requires_grad}
        if expected.keys() != state.keys():
            raise ValueError('Adapter checkpoint parameter set differs')
        with torch.no_grad():
            for key, parameter in expected.items():
                if parameter.shape != state[key].shape:
                    raise ValueError(f'Adapter shape mismatch: {key}')
                parameter.copy_(state[key])

    def parameter_summary(self):
        return dict(loaded_pretrained_values=self.loaded_parameter_count,
                    total_parameters=sum(p.numel() for p in self.parameters()),
                    trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))


@torch.no_grad()
def sample(model, gaze, subject, *, steps=50, generator=None, boundary=lambda: None):
    """Explicit Euler, noise -> EEG. No real EEG input. Does not save any bank."""
    if steps < 1:
        raise ValueError('Sampling steps must be positive')
    if model.training:
        raise ValueError('Call model.eval() before sampling')
    x = torch.randn((len(gaze), model.channels, model.expected_samples), device=gaze.device,
                    generator=generator) * model.noise_sigma
    for step in range(steps):
        boundary()
        # ZUNA uses t=1 at noise, t=0 at data, velocity=noise-data.
        # This is the opposite time/sign convention to G8.
        t = torch.full((len(gaze),), 1.0 - step / steps, device=gaze.device)
        x = x - model(x, t, gaze, subject) / steps
    return x
