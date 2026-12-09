"""Five ViT2EEG Table 5 baselines, ported from EEGEyeNet's TF reference.

Paper: arXiv:2308.00454v1, Appendix A.2 / Table 5 (page 8).
Reference: ardkastrati/EEGEyeNet commit
d4d72097c6698a3a95d0a957025f43d86d5127c7, DL_Models/tf_models.
The paper's 128-channel input overrides the reference's 129-channel input.
Unspecified layer details follow the TensorFlow implementation, not its
non-equivalent PyTorch port. See configs/part_a_cnn_models.json for provenance.

Reference code copyright (c) 2021 Ard Kastrati, MIT License. Permission is
hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions: The above copyright
notice and this permission notice shall be included in all copies or
substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS",
WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


BN_EPSILON = 1e-3
# Keras momentum weights the OLD estimate; PyTorch weights the NEW estimate.
BN_MOMENTUM = 0.01
MODEL_NAMES = ("cnn", "pyramidal_cnn", "eegnet", "inception_time", "xception")


class _KerasBatchNorm:
    """Keras BN semantics: both normalization and moving variance are biased.

    PyTorch's native BN updates running_var with an unbiased sample estimate;
    Keras uses the population estimate. TensorFlow 2.4.1 explicitly removes
    Bessel's correction even on its fused path (layers/normalization.py).
    The inherited PyTorch buffers/parameters keep checkpoint names stable.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input_dim(x)
        original_dtype = x.dtype
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        shape = (1, self.num_features) + (1,) * (x.ndim - 2)
        if self.training:
            axes = (0,) + tuple(range(2, x.ndim))
            variance, mean = torch.var_mean(work, dim=axes, correction=0)
            with torch.no_grad():
                self.num_batches_tracked.add_(1)
                self.running_mean.mul_(1 - self.momentum).add_(mean.detach(),
                                                              alpha=self.momentum)
                self.running_var.mul_(1 - self.momentum).add_(variance.detach(),
                                                             alpha=self.momentum)
        else:
            mean, variance = self.running_mean, self.running_var
        scale = torch.rsqrt(variance + self.eps) * self.weight
        offset = self.bias - mean * scale
        return (work * scale.reshape(shape) + offset.reshape(shape)).to(original_dtype)


class _KerasBatchNorm1d(_KerasBatchNorm, nn.BatchNorm1d):
    pass


class _KerasBatchNorm2d(_KerasBatchNorm, nn.BatchNorm2d):
    pass


def _bn(channels: int, *, spatial: bool = False) -> nn.Module:
    cls = _KerasBatchNorm2d if spatial else _KerasBatchNorm1d
    return cls(channels, eps=BN_EPSILON, momentum=BN_MOMENTUM)


class _SameConv1d(nn.Conv1d):
    """TensorFlow SAME padding, including its asymmetric even-kernel rule."""

    def __init__(self, in_channels: int, out_channels: int, kernel: int,
                 *, groups: int = 1):
        super().__init__(in_channels, out_channels, kernel, groups=groups, bias=False)
        self.same_left = (kernel - 1) // 2
        self.same_right = kernel - 1 - self.same_left

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.same_left, self.same_right)))


class _SameMaxPool1d(nn.Module):
    def __init__(self, kernel: int):
        super().__init__()
        self.kernel = kernel

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        left = (self.kernel - 1) // 2
        return F.max_pool1d(F.pad(x, (left, self.kernel - 1 - left),
                                  value=float("-inf")), self.kernel, stride=1)


class _TemporalConv2d(nn.Conv2d):
    def __init__(self, in_channels: int, out_channels: int, kernel: int,
                 *, groups: int = 1):
        super().__init__(in_channels, out_channels, (1, kernel),
                         groups=groups, bias=False)
        self.same_left = (kernel - 1) // 2
        self.same_right = kernel - 1 - self.same_left

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(F.pad(x, (self.same_left, self.same_right, 0, 0)))


def _depthwise(module: nn.Module, multiplier: int = 1) -> nn.Module:
    # Keras Glorot fans for a depthwise kernel differ from grouped Conv fans.
    module._keras_depth_multiplier = multiplier
    return module


def _initialize_reference(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Linear)):
        multiplier = getattr(module, "_keras_depth_multiplier", None)
        if multiplier is None:
            nn.init.xavier_uniform_(module.weight)
        else:
            kernel_area = math.prod(module.kernel_size)
            bound = math.sqrt(6.0 / (kernel_area * (module.in_channels + multiplier)))
            nn.init.uniform_(module.weight, -bound, bound)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class _PaperCNN(nn.Module):
    def _check_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or tuple(x.shape[1:]) != (1, 128, 500):
            raise ValueError("Expected input shape (batch, 1, 128, 500)")

    @torch.no_grad()
    def apply_constraints(self) -> None:
        """Call after every optimizer.step(); only EEGNet has a constraint."""


class _InceptionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.bottleneck = nn.Conv1d(channels, 16, 1, bias=False)
        self.branches = nn.ModuleList(_SameConv1d(16, 16, k) for k in (64, 32, 16))
        self.pool_branch = nn.Sequential(_SameMaxPool1d(3),
                                         nn.Conv1d(channels, 16, 1, bias=False))
        self.norm = _bn(64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        reduced = self.bottleneck(x)
        branches = [branch(reduced) for branch in self.branches]
        branches.append(self.pool_branch(x))
        return F.relu(self.norm(torch.cat(branches, dim=1)))


class _ConvFamily(_PaperCNN):
    def __init__(self, name: str):
        super().__init__()
        self.model_name = name
        self.depth = {"cnn": 12, "pyramidal_cnn": 6,
                      "inception_time": 12, "xception": 18}[name]
        self.use_residual = name != "pyramidal_cnn"
        self.blocks = nn.ModuleList()
        self.shortcuts = nn.ModuleList()
        channels = 128
        residual_channels = channels
        for depth in range(self.depth):
            if name == "cnn":
                out = 16
                block = nn.Sequential(_SameConv1d(channels, out, 64), _bn(out),
                                      nn.ReLU(), _SameMaxPool1d(2))
            elif name == "pyramidal_cnn":
                out = 16 * (depth + 1)
                # Table 5 does not specify pooling; follow TF stride=2, VALID.
                block = nn.Sequential(_SameConv1d(channels, out, 16), _bn(out),
                                      nn.ReLU(), nn.MaxPool1d(2, stride=2))
            elif name == "inception_time":
                out = 64
                block = _InceptionBlock(channels)
            else:
                out = 64
                block = nn.Sequential(
                    _depthwise(_SameConv1d(channels, channels, 40, groups=channels)),
                    nn.Conv1d(channels, out, 1, bias=False), _bn(out), nn.ReLU())
            self.blocks.append(block)
            if self.use_residual and depth % 3 == 2:
                self.shortcuts.append(nn.Sequential(
                    nn.Conv1d(residual_channels, out, 1, bias=False), _bn(out)))
                residual_channels = out
            channels = out
        self.output = nn.Linear(channels, 2)
        self.apply(_initialize_reference)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        x = x[:, 0]
        residual = x
        for depth, block in enumerate(self.blocks):
            x = block(x)
            if self.use_residual and depth % 3 == 2:
                x = F.relu(x + self.shortcuts[depth // 3](residual))
                residual = x
        return self.output(x.mean(dim=-1))


class _EEGNet(_PaperCNN):
    def __init__(self):
        super().__init__()
        self.model_name = "eegnet"
        self.temporal = _TemporalConv2d(1, 16, 256)
        self.temporal_norm = _bn(16, spatial=True)
        self.spatial = _depthwise(nn.Conv2d(16, 64, (128, 1),
                                            groups=16, bias=False), multiplier=4)
        self.spatial_norm = _bn(64, spatial=True)
        self.pool1 = nn.AvgPool2d((1, 16), stride=(1, 16))
        self.dropout1 = nn.Dropout(0.5)
        self.separable_depthwise = _depthwise(_TemporalConv2d(64, 64, 64, groups=64))
        self.separable_pointwise = nn.Conv2d(64, 256, 1, bias=False)
        self.separable_norm = _bn(256, spatial=True)
        self.pool2 = nn.AvgPool2d((1, 6), stride=(1, 6))
        self.dropout2 = nn.Dropout(0.5)
        self.output = nn.Linear(256 * (500 // 16 // 6), 2)
        self.apply(_initialize_reference)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        x = self.temporal_norm(self.temporal(x))
        x = F.elu(self.spatial_norm(self.spatial(x)))
        x = self.dropout1(self.pool1(x))
        x = self.separable_pointwise(self.separable_depthwise(x))
        x = F.elu(self.separable_norm(x))
        x = self.dropout2(self.pool2(x))
        # Match Keras channels-last Flatten feature order.
        x = x.permute(0, 2, 3, 1).reshape(x.shape[0], -1)
        return self.output(x)

    @torch.no_grad()
    def apply_constraints(self) -> None:
        # TF DepthwiseConv2D max_norm(1.), default axis=0 in its (H,W,I,D)
        # kernel, is the spatial-height norm for every input/multiplier pair.
        weight = self.spatial.weight
        norm = weight.square().sum(dim=2, keepdim=True).sqrt()
        weight.mul_(norm.clamp(max=1.0) / (norm + 1e-7))


def build_cnn(name: str) -> nn.Module:
    """Build an untrained baseline; input B,1,128,500 and output B,2.

    No data, checkpoints, network resources or global random seeds are accessed.
    Set the caller's seed before construction. Training code must call
    ``model.apply_constraints()`` after each optimizer update.
    """
    if name == "eegnet":
        return _EEGNet()
    if name in MODEL_NAMES:
        return _ConvFamily(name)
    raise ValueError(f"Unknown CNN baseline {name!r}; expected one of {MODEL_NAMES}")
