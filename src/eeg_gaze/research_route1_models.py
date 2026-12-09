"""Route 1 EEGViT models, with an explicit offline initialization contract.

Construction is deliberately separate from data access and training. Inputs
are floating tensors [B, 128, 500]; outputs are unconstrained [B, 2] screen
coordinates in pixels. No preprocessing, unit conversion, split selection,
training, asset download, or inference takes place on module import.

The original EEGViT frontend follows Table 2 of arXiv:2308.00454v1. The TCNet
frontend is a paper-derived adaptation of arXiv:2404.15311v2: its author file
was discoverable but its contents could not be retrieved during this review.
It must not be described as verified author-code parity. Implementation
choices and paper/code disagreements are recorded in
``provenance/research_routes/route1_sources.json``.

Pretrained and scratch variants instantiate the SAME architecture, head,
dropout, and positional-embedding policy. Only encoder/final LayerNorm/CLS
initialization changes. Pretrained image patch projections, image positional
embeddings, and the ImageNet classifier are never transferred. Positional
embeddings are explicitly reinitialized; no interpolation is performed.

This code has been statically reviewed only. The user has not yet authorized
imports, construction, tests, benchmarks, or training of these new routes.
"""

from __future__ import annotations

from numbers import Integral, Real
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm


_CHANNELS = 128
_SAMPLES = 500
_WIDTH = 768
_HEADS = 12
_LAYERS = 12
_MLP_WIDTH = 3072
_INITIALIZER_STD = 0.02
_HEAD_DROPOUT = 0.1
_BN_EPS = 1e-5
_BN_MOMENTUM = 0.1
_SUPPORTED_SPEC_KEYS = {
    "family", "pretrained", "temporal_frontend", "token_layout",
    "tcn_dropout", "attention_backend",
}


def _check_dimensions(channels: int, samples: int) -> None:
    for name, value, expected in (
        ("channels", channels, _CHANNELS), ("samples", samples, _SAMPLES)
    ):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
        if value != expected:
            raise ValueError(
                f"Route 1 requires {expected} {name}, got {value}. "
                "Do not insert a zero reference channel or silently resample."
            )


def _normalize_spec(spec: dict) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise TypeError("spec must be a dict")
    unexpected = set(spec) - _SUPPORTED_SPEC_KEYS
    if unexpected:
        raise ValueError(f"Unknown Route 1 model fields: {sorted(unexpected)}")
    family = spec.get("family")
    if family not in ("eegvit", "eegvit_tcnet", "spatial_filter"):
        raise ValueError(f"Unsupported Route 1 family: {family!r}")
    pretrained = spec.get("pretrained", False)
    temporal = spec.get("temporal_frontend", family == "eegvit_tcnet")
    if type(pretrained) is not bool or type(temporal) is not bool:
        raise TypeError("pretrained and temporal_frontend must be booleans")
    layout = spec.get(
        "token_layout", "compressed" if family == "eegvit_tcnet" else "original"
    )
    if layout not in ("original", "compressed"):
        raise ValueError("token_layout must be 'original' or 'compressed'")
    backend = spec.get("attention_backend", "sdpa")
    if backend not in ("sdpa", "eager"):
        raise ValueError("attention_backend must be 'sdpa' or 'eager'")
    dropout = spec.get("tcn_dropout", 0.75)
    if isinstance(dropout, bool) or not isinstance(dropout, Real):
        raise TypeError("tcn_dropout must be a real number")
    if not 0.0 <= float(dropout) < 1.0:
        raise ValueError("tcn_dropout must be finite and in [0, 1)")
    if family != "eegvit_tcnet":
        if temporal:
            raise ValueError("temporal_frontend=True requires family='eegvit_tcnet'")
        if "tcn_dropout" in spec:
            raise ValueError("tcn_dropout is meaningful only for eegvit_tcnet")
    elif layout != "compressed":
        raise ValueError(
            "TCNet supports only compressed tokens. Changing its spatial "
            "kernel would also change parameter count and is not an isolated "
            "token-count control. Use compressed EEGViT for the pooling control."
        )
    if family == "spatial_filter" and (pretrained or layout != "original"):
        raise ValueError("spatial_filter has no pretrained or token-layout variant")
    if family == "eegvit_tcnet" and not temporal and "tcn_dropout" in spec:
        raise ValueError("The no-TCN control does not use tcn_dropout")
    normalized = {
        "family": family,
        "pretrained": pretrained,
        "temporal_frontend": temporal,
        "token_layout": layout,
        "attention_backend": backend,
    }
    if family == "eegvit_tcnet" and temporal:
        normalized["tcn_dropout"] = float(dropout)
    return normalized


def _check_input(x: torch.Tensor) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError("EEG input must be a torch.Tensor")
    if x.ndim != 3 or tuple(x.shape[1:]) != (_CHANNELS, _SAMPLES):
        raise ValueError(f"Expected EEG [B, 128, 500], got {tuple(x.shape)}")
    if x.shape[0] < 1 or not x.is_floating_point():
        raise ValueError("EEG input must have a nonempty batch and floating dtype")


class _SpatialFilterAdapter(nn.Module):
    """Adapt the established Part B baseline's dict output to the Route API."""

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__()
        from .part_b_models import SpatialFilterCNN

        self.backbone = SpatialFilterCNN(channels=_CHANNELS, time_samples=_SAMPLES)
        self.model_spec = dict(spec)
        self.route1_metadata = {
            "model_spec": dict(spec),
            "output_units": "screen_pixels",
            "implementation": "existing_part_b_spatial_filter_cnn",
            "pretrained": False,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_input(x)
        return self.backbone(x)["xy"]


class _CausalConv1d(nn.Module):
    """Left padding only: length is preserved without seeing future samples."""

    def __init__(self, in_width: int, out_width: int, dilation: int) -> None:
        super().__init__()
        self.left_padding = 2 * dilation  # (kernel_size - 1) * dilation
        conv = nn.Conv1d(in_width, out_width, kernel_size=3, dilation=dilation)
        nn.init.normal_(conv.weight, mean=0.0, std=0.01)
        nn.init.zeros_(conv.bias)
        self.conv = weight_norm(conv, name="weight", dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.left_padding, 0)))


class _TemporalResidualBlock(nn.Module):
    """Bai-style two-convolution block; unspecified TCNet details are explicit."""

    def __init__(
        self, in_width: int, out_width: int, dilation: int, dropout: float
    ) -> None:
        super().__init__()
        self.main = nn.Sequential(
            _CausalConv1d(in_width, out_width, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
            _CausalConv1d(out_width, out_width, dilation),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.skip = (
            nn.Identity() if in_width == out_width
            else nn.Conv1d(in_width, out_width, kernel_size=1)
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.main(x) + self.skip(x))


class _EEGViTFrontend(nn.Module):
    def __init__(self, compressed: bool) -> None:
        super().__init__()
        self.compressed = compressed
        self.temporal = nn.Conv2d(
            1, 256, kernel_size=(1, 36), stride=(1, 36),
            padding=(0, 2), bias=False,
        )
        # The author code's positional False is eps=0, not affine=False.
        # Paper Table 2 leaves eps unspecified; use an explicit stable eps.
        self.norm = nn.BatchNorm2d(256, eps=_BN_EPS, momentum=_BN_MOMENTUM)
        self.spatial = nn.Conv2d(
            256, _WIDTH, kernel_size=(8, 1), stride=(8, 1), groups=256
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.spatial(self.norm(self.temporal(x.unsqueeze(1))))
        # [B, 768, 16, 14]. Pool only the spatial patch axis in the compact
        # experiment; frontend parameters and the 14 temporal bins are kept.
        if self.compressed:
            features = features.mean(dim=2, keepdim=True)
        return features.flatten(2).transpose(1, 2)


class _TCNetFrontend(nn.Module):
    """Paper-derived TCN -> temporal bridge -> spatial collapse -> pointwise."""

    def __init__(self, temporal_frontend: bool, dropout: float) -> None:
        super().__init__()
        if temporal_frontend:
            self.temporal = nn.Sequential(
                _TemporalResidualBlock(_CHANNELS, 64, 1, dropout),
                _TemporalResidualBlock(64, 128, 2, dropout),
                _TemporalResidualBlock(128, 256, 4, dropout),
            )
        else:
            # A learned instantaneous adapter keeps the subsequent bridge
            # dimensions identical. This removes temporal TCN context, but is
            # not a parameter-matched or pure identity control.
            self.temporal = nn.Conv1d(_CHANNELS, 256, kernel_size=1)
        self.bridge_temporal = nn.Conv2d(
            1, 256, kernel_size=(1, 36), stride=(1, 36),
            padding=(0, 2), bias=False,
        )
        self.norm = nn.BatchNorm2d(256, eps=_BN_EPS, momentum=_BN_MOMENTUM)
        self.activation = nn.ReLU()
        self.bridge_spatial = nn.Conv2d(
            256, _WIDTH, kernel_size=(256, 1), stride=(256, 1)
        )
        # Section 3.2 specifies a Conv1d patch projection; the exact kernel
        # and bias are not given. This explicit 768->768, k=1 interpretation
        # also corresponds to the pointwise layer mentioned in Section 4.2.
        self.pointwise = nn.Conv1d(_WIDTH, _WIDTH, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.temporal(x).unsqueeze(1)  # [B, 1, 256, 500]
        features = self.activation(self.norm(self.bridge_temporal(features)))
        features = self.bridge_spatial(features).squeeze(2)  # [B, 768, 14]
        return self.pointwise(features).transpose(1, 2)


class _SDPASelfAttention(nn.Module):
    """Reuse the HF ViT Q/K/V parameters with PyTorch's SDPA computation.

    This keeps state-dict names and learned functions, while avoiding the
    full eager attention-probability tensor in the existing HF 4.40.2 stack.
    No attention maps, pruning, or head masks are exposed by this route.
    """

    def __init__(self, original: nn.Module) -> None:
        super().__init__()
        self.query = original.query
        self.key = original.key
        self.value = original.value
        self.num_attention_heads = original.num_attention_heads
        self.attention_head_size = original.attention_head_size
        self.all_head_size = original.all_head_size
        self.dropout = original.dropout

    def forward(
        self, hidden_states: torch.Tensor, head_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
    ) -> tuple[torch.Tensor]:
        if head_mask is not None or output_attentions:
            raise ValueError("Route 1 SDPA does not support head masks/attention maps")
        batch, length, _ = hidden_states.shape

        def split_heads(projection: nn.Module) -> torch.Tensor:
            return projection(hidden_states).reshape(
                batch, length, self.num_attention_heads, self.attention_head_size
            ).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            split_heads(self.query), split_heads(self.key), split_heads(self.value),
            dropout_p=self.dropout.p if self.training else 0.0,
            is_causal=False,
        )
        return (attended.transpose(1, 2).contiguous().reshape(
            batch, length, self.all_head_size
        ),)


def _new_vit_config() -> Any:
    from transformers import ViTConfig

    # Match the original Google ViT-Base encoder. Dropout is the same for
    # scratch/pretrained, unlike the two separate original author classes.
    return ViTConfig(
        hidden_size=_WIDTH, num_hidden_layers=_LAYERS,
        num_attention_heads=_HEADS, intermediate_size=_MLP_WIDTH,
        hidden_act="gelu", hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, initializer_range=_INITIALIZER_STD,
        layer_norm_eps=1e-12, qkv_bias=True,
        num_channels=3, image_size=224, patch_size=16,
    )


def _local_asset_directory(asset_dir: Path | None) -> Path:
    if asset_dir is None:
        raise ValueError("pretrained=True requires an explicit local asset_dir")
    directory = Path(asset_dir).expanduser().resolve(strict=True)
    if not directory.is_dir() or not (directory / "config.json").is_file():
        raise FileNotFoundError("asset_dir must contain a local ViT config.json")
    if not any((directory / name).is_file() for name in (
        "model.safetensors", "model.safetensors.index.json"
    )):
        raise FileNotFoundError(
            "Local safetensors weights are required; pickle weights and "
            "automatic downloads are not accepted"
        )
    return directory


class Route1ViT(nn.Module):
    """Shared encoder and regression head for all EEGViT initialization controls."""

    def __init__(self, spec: dict[str, Any], asset_dir: Path | None) -> None:
        super().__init__()
        from transformers import ViTModel

        self.model_spec = dict(spec)
        is_tcnet = spec["family"] == "eegvit_tcnet"
        self.patch_tokens = 14 if spec["token_layout"] == "compressed" else 224
        self.frontend = (
            _TCNetFrontend(spec["temporal_frontend"], spec.get("tcn_dropout", 0.75))
            if is_tcnet else _EEGViTFrontend(spec["token_layout"] == "compressed")
        )
        # Construct the same random encoder first for both variants. Keep
        # only used modules, so the unused ImageNet patch embedder/pooler do
        # not remain as trainable parameters or consume checkpoint space.
        image_model = ViTModel(_new_vit_config(), add_pooling_layer=False)
        self.encoder = image_model.encoder
        self.layernorm = image_model.layernorm
        del image_model
        self.cls_token = nn.Parameter(torch.empty(1, 1, _WIDTH))
        self.position_embeddings = nn.Parameter(
            torch.empty(1, self.patch_tokens + 1, _WIDTH)
        )
        self.head = nn.Sequential(
            nn.Linear(_WIDTH, 1000), nn.Dropout(_HEAD_DROPOUT), nn.Linear(1000, 2)
        )
        # Draw the variable-sized position table last, so the compact-token
        # control also retains the same shared-weight initialization per seed.
        nn.init.normal_(self.cls_token, mean=0.0, std=_INITIALIZER_STD)
        nn.init.normal_(self.position_embeddings, mean=0.0, std=_INITIALIZER_STD)
        self.route1_metadata: dict[str, Any] = {
            "model_spec": dict(spec),
            "input_shape": [_CHANNELS, _SAMPLES],
            "output_units": "screen_pixels",
            "patch_tokens": self.patch_tokens,
            "sequence_tokens": self.patch_tokens + 1,
            "position_policy": "random_normal_0_0.02_no_transfer_no_interpolation",
            "transferred_modules": [],
            "asset_directory": None,
            "encoder_dropout": 0.0,
            "head_dropout": _HEAD_DROPOUT,
            "batchnorm_eps": _BN_EPS,
            "author_code_parity": "unresolved_paper_derived" if is_tcnet else "documented_adaptation",
        }
        if spec["pretrained"]:
            self._load_local_encoder(_local_asset_directory(asset_dir))
        if spec["attention_backend"] == "sdpa":
            for block in self.encoder.layer:
                block.attention.attention = _SDPASelfAttention(block.attention.attention)

    def _load_local_encoder(self, directory: Path) -> None:
        from transformers import ViTConfig, ViTModel

        config = ViTConfig.from_pretrained(str(directory), local_files_only=True)
        expected = _new_vit_config()
        for name in (
            "hidden_size", "num_hidden_layers", "num_attention_heads",
            "intermediate_size", "hidden_act", "layer_norm_eps", "qkv_bias",
            "hidden_dropout_prob", "attention_probs_dropout_prob", "num_channels",
        ):
            if getattr(config, name) != getattr(expected, name):
                raise ValueError(f"Local asset is not the expected ViT-Base: {name}")
        for name, size in (("image_size", 224), ("patch_size", 16)):
            value = getattr(config, name)
            if value != size and value != [size, size] and value != (size, size):
                raise ValueError(f"Unexpected local ViT {name}: {value!r}")
        # Loading the source must not alter the caller's random stream. New
        # frontend/head/positions therefore share initialization between
        # paired scratch/pretrained runs given the same external seed.
        with torch.random.fork_rng(devices=[]):
            source, loading = ViTModel.from_pretrained(
                str(directory), config=config, add_pooling_layer=False,
                local_files_only=True, use_safetensors=True,
                output_loading_info=True,
            )
        if loading.get("missing_keys") or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError(f"Incomplete/incompatible local ViT assets: {loading}")
        unexpected = set(loading.get("unexpected_keys", []))
        allowed_unused = {"classifier.weight", "classifier.bias"}
        if unexpected - allowed_unused:
            raise RuntimeError(f"Unexpected local ViT checkpoint keys: {sorted(unexpected)}")
        self.encoder.load_state_dict(source.encoder.state_dict(), strict=True)
        self.layernorm.load_state_dict(source.layernorm.state_dict(), strict=True)
        if tuple(source.embeddings.cls_token.shape) != (1, 1, _WIDTH):
            raise RuntimeError("Unexpected local ViT CLS-token shape")
        with torch.no_grad():
            self.cls_token.copy_(source.embeddings.cls_token)
        self.route1_metadata["asset_directory"] = str(directory)
        self.route1_metadata["transferred_modules"] = ["encoder", "layernorm", "cls_token"]
        self.route1_metadata["unused_source_keys"] = sorted(unexpected)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _check_input(x)
        patches = self.frontend(x)
        if tuple(patches.shape[1:]) != (self.patch_tokens, _WIDTH):
            raise RuntimeError("Frontend token shape differs from registered architecture")
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1) + self.position_embeddings
        encoded = self.encoder(tokens, return_dict=True).last_hidden_state
        return self.head(self.layernorm(encoded)[:, 0])


def build_route1_model(
    spec: dict, *, channels: int, samples: int, asset_dir: Path | None
) -> nn.Module:
    """Build a registered Route 1 model, never downloading assets.

    Required ``family``: ``eegvit``, ``eegvit_tcnet``, or ``spatial_filter``.
    Optional ``pretrained`` defaults False. ``token_layout`` is ``original``
    (224 tokens) or ``compressed`` (14); TCNet requires compressed. EEGViT's
    compressed layout averages spatial patches without changing frontend
    weights; its shorter positional table is the only parameter-count change.
    ``temporal_frontend`` defaults True for TCNet, False otherwise. Setting it
    False in TCNet uses an instantaneous 128->256 projection. ``tcn_dropout``
    defaults 0.75 and may be set only for an active TCNet. ``attention_backend``
    defaults ``sdpa``; ``eager`` retains the library implementation.

    Pretrained construction requires local config.json and safetensors for
    google/vit-base-patch16-224. Their identities/hashes must be bound by the
    caller's asset audit; this shape check alone does not prove provenance.
    """
    _check_dimensions(channels, samples)
    normalized = _normalize_spec(spec)
    if normalized["family"] == "spatial_filter":
        return _SpatialFilterAdapter(normalized)
    if normalized["pretrained"]:
        # Fail before allocating the encoder when local assets are absent.
        asset_dir = _local_asset_directory(asset_dir)
    return Route1ViT(normalized, asset_dir)
