"""Minimal mock of mlx.nn for structure validation when MLX is not installed.

Uses numpy as the array backend. Provides just enough to let module trees be
constructed, parameters inspected, and forward passes executed with numpy arrays.
No GPU acceleration -- this is purely for testing and CI.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Base Module
# ---------------------------------------------------------------------------

class Module:
    """Minimal nn.Module stand-in.  Tracks sub-modules and parameters."""

    def __init__(self) -> None:
        self._modules: dict[str, Module] = {}
        self._params: dict[str, np.ndarray] = {}

    def __setattr__(self, name: str, value: Any) -> None:
        if isinstance(value, Module):
            object.__getattribute__(self, "_modules")[name] = value
        elif isinstance(value, np.ndarray):
            object.__getattribute__(self, "_params")[name] = value
        object.__setattr__(self, name, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def parameters(self) -> list[np.ndarray]:
        params = list(self._params.values())
        for mod in self._modules.values():
            params.extend(mod.parameters())
        return params


# ---------------------------------------------------------------------------
# Linear
# ---------------------------------------------------------------------------

class Linear(Module):
    """y = x @ W^T + b"""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        scale = 1.0 / math.sqrt(in_features)
        self.weight = np.random.uniform(-scale, scale, (out_features, in_features)).astype(np.float32)
        self.bias_enabled = bias
        if bias:
            self.bias_param = np.zeros(out_features, dtype=np.float32)
        else:
            self.bias_param = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = x @ self.weight.T
        if self.bias_param is not None:
            out = out + self.bias_param
        return out


# ---------------------------------------------------------------------------
# Normalization layers
# ---------------------------------------------------------------------------

class LayerNorm(Module):
    """Layer normalization over the last dimension."""

    def __init__(self, dims: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dims = dims
        self.eps = eps
        self.weight = np.ones(dims, dtype=np.float32)
        self.bias_param = np.zeros(dims, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        mean = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        x_norm = (x - mean) / np.sqrt(var + self.eps)
        return x_norm * self.weight + self.bias_param


class RMSNorm(Module):
    """Root-mean-square layer normalization."""

    def __init__(self, dims: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.dims = dims
        self.eps = eps
        self.weight = np.ones(dims, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + self.eps)
        return (x / rms) * self.weight


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

class GELU(Module):
    """Gaussian Error Linear Unit (approximate)."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class SiLU(Module):
    """Sigmoid Linear Unit (swish)."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return x * (1.0 / (1.0 + np.exp(-x)))


# ---------------------------------------------------------------------------
# Conv1d — depthwise-only, for Mamba conv
# ---------------------------------------------------------------------------

class Conv1d(Module):
    """Minimal 1-D convolution (groups == in_channels only, i.e. depthwise)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        bias: bool = True,
        groups: int = 1,
        padding: int = 0,
    ) -> None:
        super().__init__()
        assert groups == in_channels, "Mock Conv1d only supports depthwise (groups==in_channels)"
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.padding = padding
        scale = 1.0 / math.sqrt(kernel_size)
        # weight shape: (out_channels, 1, kernel_size) for depthwise
        self.weight = np.random.uniform(-scale, scale, (out_channels, 1, kernel_size)).astype(np.float32)
        self.bias_enabled = bias
        if bias:
            self.bias_param = np.zeros(out_channels, dtype=np.float32)
        else:
            self.bias_param = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        # x: (B, C, L)
        B, C, L = x.shape
        if self.padding > 0:
            x = np.pad(x, ((0, 0), (0, 0), (self.padding, self.padding)), mode="constant")
        L_padded = x.shape[2]
        out_len = L_padded - self.kernel_size + 1
        out = np.zeros((B, C, out_len), dtype=x.dtype)
        for k in range(self.kernel_size):
            out += x[:, :, k:k + out_len] * self.weight[:, 0, k][None, :, None]
        if self.bias_param is not None:
            out = out + self.bias_param[None, :, None]
        return out


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

class Embedding(Module):
    """Lookup table."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.weight = np.random.randn(num_embeddings, embedding_dim).astype(np.float32) * 0.02

    def __call__(self, indices: np.ndarray) -> np.ndarray:
        return self.weight[indices]
