"""
Exactly nested GPT variant.

This file is deliberately separate from nanochat.gpt so the upstream dense model
stays easy to compare against. The dense prefix, if configured, is shared by all
submodels. Exact prefix nesting starts at the first NestedBlock.
"""

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE, get_dist_info, print0
from nanochat.flash_attention import flash_attn
from nanochat.gpt import Block as DenseBlock
from nanochat.gpt import Linear
from nanochat.optim import DistMuonAdamW, MuonAdamW


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
    window_pattern: str = "SSSL"
    nested_block_heads: int = 1
    nested_block_head_counts: tuple[int, ...] | None = None
    n_dense_prefix_layers: int = 0
    nested_norm_type: str = "prefix_rmsnorm"  # prefix_rmsnorm | group_rmsnorm | blockwise_rmsnorm | derf
    rmsnorm_groups_per_block: int = 1
    rmsnorm_sequence_block_size: int = 1024
    bridge_type: str = "none"  # none | block_diag | orthogonal_block_diag | block_lower_triangular
    derf_alpha_init: float = 1.0
    derf_shift_init: float = 0.0
    escalation_router: bool = False
    escalation_router_hidden: int = 256
    escalation_small_kfront: int = 1
    escalation_lam_mode: str = "quantile"
    escalation_rho_target: float = 0.15
    escalation_lam_ema_momentum: float = 0.99
    escalation_otsu_bins: int = 256
    escalation_pass_rate_min: float = 0.5
    escalation_pass_rate_max: float = 0.98


@dataclass(frozen=True)
class NestedLayout:
    K: int
    block_dims: tuple[int, ...]
    head_dim: int
    block_heads: tuple[int, ...]
    prefix_dims: tuple[int, ...]
    prefix_heads: tuple[int, ...]

    @property
    def is_uniform(self) -> bool:
        return all(dim == self.block_dims[0] for dim in self.block_dims)

    @property
    def block_dim(self) -> int:
        assert self.is_uniform, "block_dim is only defined for uniform nested layouts."
        return self.block_dims[0]

    @property
    def heads_per_block(self) -> int:
        assert all(heads == self.block_heads[0] for heads in self.block_heads)
        return self.block_heads[0]

    def dim_for(self, kfront: int) -> int:
        return self.prefix_dims[kfront - 1]

    def heads_for(self, kfront: int) -> int:
        return self.prefix_heads[kfront - 1]

    @classmethod
    def from_config(cls, config: GPTConfig) -> "NestedLayout":
        assert config.n_kv_head == config.n_head, "Nested GPT does not support GQA."
        head_dim = config.n_embd // config.n_head
        assert head_dim * config.n_head == config.n_embd
        if config.nested_block_head_counts:
            block_heads = tuple(int(x) for x in config.nested_block_head_counts)
            assert all(x >= 1 for x in block_heads), "nested block head counts must be positive."
            assert sum(block_heads) == config.n_head, "nested block head counts must sum to n_head."
        else:
            assert config.n_head % config.nested_block_heads == 0
            assert config.nested_block_heads >= 1
            K = config.n_head // config.nested_block_heads
            block_heads = (config.nested_block_heads,) * K
        block_dims = tuple(heads * head_dim for heads in block_heads)
        assert all(dim >= 24 for dim in block_dims), "each block dim must be >= 24 for smear/VE gates."
        prefix_dims = []
        prefix_heads = []
        running_dim = 0
        running_heads = 0
        for heads, dim in zip(block_heads, block_dims):
            running_heads += heads
            running_dim += dim
            prefix_heads.append(running_heads)
            prefix_dims.append(running_dim)
        assert 0 <= config.n_dense_prefix_layers <= config.n_layer
        return cls(
            K=len(block_heads),
            block_dims=block_dims,
            head_dim=head_dim,
            block_heads=block_heads,
            prefix_dims=tuple(prefix_dims),
            prefix_heads=tuple(prefix_heads),
        )


def rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))


class RMSNorm(nn.Module):
    def forward(self, x):
        return rms_norm(x)


class PrefixRMSNorm(nn.Module):
    """RMSNorm each nested residual block independently."""

    def __init__(self, block_dims: tuple[int, ...]):
        super().__init__()
        self.K = len(block_dims)
        self.block_dims = tuple(block_dims)
        self.uniform_block_dim = self.block_dims[0] if all(d == self.block_dims[0] for d in self.block_dims) else None
        self.prefix_dims = tuple(sum(self.block_dims[: i + 1]) for i in range(self.K))

    def forward(self, x, kfront: Optional[int] = None):
        K_eff = self.K if kfront is None else kfront
        assert x.size(-1) == self.prefix_dims[K_eff - 1]
        shape = x.shape
        if self.uniform_block_dim is not None:
            x = x.view(*shape[:-1], K_eff, self.uniform_block_dim)
            return rms_norm(x).reshape(shape)
        chunks = x.split(self.block_dims[:K_eff], dim=-1)
        return torch.cat([rms_norm(chunk) for chunk in chunks], dim=-1)


class GroupRMSNorm(nn.Module):
    """RMSNorm groups inside each nested block; groups never cross prefixes."""

    def __init__(self, block_dims: tuple[int, ...], groups_per_block: int):
        super().__init__()
        assert groups_per_block >= 1
        assert all(dim % groups_per_block == 0 for dim in block_dims)
        self.K = len(block_dims)
        self.block_dims = tuple(block_dims)
        self.groups_per_block = groups_per_block
        self.group_dims = tuple(dim // groups_per_block for dim in self.block_dims)
        self.uniform_block_dim = self.block_dims[0] if all(d == self.block_dims[0] for d in self.block_dims) else None
        self.prefix_dims = tuple(sum(self.block_dims[: i + 1]) for i in range(self.K))

    def forward(self, x, kfront: Optional[int] = None):
        K_eff = self.K if kfront is None else kfront
        assert x.size(-1) == self.prefix_dims[K_eff - 1]
        shape = x.shape
        if self.uniform_block_dim is not None:
            group_dim = self.group_dims[0]
            x = x.view(*shape[:-1], K_eff, self.groups_per_block, group_dim)
            return rms_norm(x).reshape(shape)
        chunks = []
        for chunk, group_dim in zip(x.split(self.block_dims[:K_eff], dim=-1), self.group_dims[:K_eff]):
            chunk_shape = chunk.shape
            chunk = chunk.view(*chunk_shape[:-1], self.groups_per_block, group_dim)
            chunks.append(rms_norm(chunk).reshape(chunk_shape))
        return torch.cat(chunks, dim=-1)


class BlockwiseRMSNorm(nn.Module):
    """RMSNorm independent sequence blocks, e.g. positions 0-1023 and 1024-2047."""

    def __init__(self, prefix_dims: tuple[int, ...], sequence_block_size: int):
        super().__init__()
        assert sequence_block_size >= 1
        self.K = len(prefix_dims)
        self.prefix_dims = tuple(prefix_dims)
        self.sequence_block_size = sequence_block_size

    def _norm_block(self, x):
        return F.rms_norm(x, (x.size(-2), x.size(-1)))

    def forward(self, x, kfront: Optional[int] = None):
        K_eff = self.K if kfront is None else kfront
        assert x.size(-1) == self.prefix_dims[K_eff - 1]
        T = x.size(-2)
        C = x.size(-1)
        block_size = self.sequence_block_size
        full_T = (T // block_size) * block_size
        if full_T == T:
            shape = x.shape
            x = x.view(*shape[:-2], T // block_size, block_size, C)
            return self._norm_block(x).reshape(shape)
        chunks = []
        if full_T > 0:
            prefix_shape = (*x.shape[:-2], full_T // block_size, block_size, C)
            prefix = x[..., :full_T, :].view(prefix_shape)
            chunks.append(self._norm_block(prefix).reshape(*x.shape[:-2], full_T, C))
        chunks.append(self._norm_block(x[..., full_T:, :]))
        return torch.cat(chunks, dim=-2)


class DynamicErf(nn.Module):
    """Residual-stream Derf transform, sliced by prefix for submodels."""

    def __init__(self, n_embd: int, alpha_init: float = 1.0, shift_init: float = 0.0):
        super().__init__()
        self.n_embd = n_embd
        self.alpha_init = alpha_init
        self.shift_init = shift_init
        self.alpha = nn.Parameter(torch.empty(1))
        self.shift = nn.Parameter(torch.empty(1))
        self.weight = nn.Parameter(torch.empty(n_embd))
        self.bias = nn.Parameter(torch.empty(n_embd))

    def reset_parameters(self):
        with torch.no_grad():
            self.alpha.fill_(self.alpha_init)
            self.shift.fill_(self.shift_init)
            self.weight.fill_(1.0)
            self.bias.zero_()

    def forward(self, x, kfront: Optional[int] = None):
        n = x.size(-1)
        weight = self.weight[:n].to(dtype=x.dtype)
        bias = self.bias[:n].to(dtype=x.dtype)
        alpha = self.alpha.to(dtype=x.dtype)
        shift = self.shift.to(dtype=x.dtype)
        return weight * torch.erf(alpha * x + shift) + bias


def make_resid_norm(config: GPTConfig, layout: NestedLayout):
    if config.nested_norm_type == "prefix_rmsnorm":
        return PrefixRMSNorm(layout.block_dims)
    if config.nested_norm_type == "group_rmsnorm":
        return GroupRMSNorm(layout.block_dims, config.rmsnorm_groups_per_block)
    if config.nested_norm_type == "blockwise_rmsnorm":
        return BlockwiseRMSNorm(layout.prefix_dims, config.rmsnorm_sequence_block_size)
    if config.nested_norm_type == "derf":
        return DynamicErf(config.n_embd, config.derf_alpha_init, config.derf_shift_init)
    raise ValueError(f"unknown nested_norm_type: {config.nested_norm_type}")


class BlockTriangularLinear(nn.Module):
    """Block-lower-triangular linear layer with only live weights stored.

    The forward pass materializes the implied dense lower-triangular matrix so
    the projection is one GEMM. This avoids launching one small GEMM per nested
    row block while still keeping optimizer state only for live weights.
    """

    def __init__(self, in_block_sizes: list[int], out_block_sizes: list[int]):
        super().__init__()
        assert len(in_block_sizes) == len(out_block_sizes)
        self.K = len(in_block_sizes)
        self.in_block_sizes = list(in_block_sizes)
        self.out_block_sizes = list(out_block_sizes)
        self.in_prefix_sizes = []
        running = 0
        for size in self.in_block_sizes:
            running += size
            self.in_prefix_sizes.append(running)
        self.in_features = self.in_prefix_sizes[-1]
        self.out_features = sum(self.out_block_sizes)
        self.row_blocks = nn.ParameterList([
            nn.Parameter(torch.empty(self.out_block_sizes[i], self.in_prefix_sizes[i]))
            for i in range(self.K)
        ])

    def forward(self, x, kfront: Optional[int] = None):
        K_eff = self.K if kfront is None else kfront
        assert 1 <= K_eff <= self.K
        in_features = self.in_prefix_sizes[K_eff - 1]
        if x.size(-1) != in_features:
            assert x.size(-1) >= in_features
            x = x[..., :in_features]
        rows = []
        for i in range(K_eff):
            row = self.row_blocks[i].to(dtype=x.dtype)
            pad_cols = in_features - row.size(1)
            if pad_cols:
                row = F.pad(row, (0, pad_cols))
            rows.append(row)
        weight = torch.cat(rows, dim=0)
        return F.linear(x, weight)

    def num_alive_params(self):
        return sum(p.numel() for p in self.row_blocks)


class _EscalationMomentHead(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 256, output_bias: float = 0.0):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, output_dim)
        self.output_bias = output_bias
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.fc.weight, a=5 ** 0.5)
        if self.fc.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.fc.weight)
            bound = fan_in ** -0.5 if fan_in > 0 else 0.0
            nn.init.uniform_(self.fc.bias, -bound, bound)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, self.output_bias)

    def forward(self, x):
        x = x.float()
        return self.out(F.gelu(self.fc(x)))


class EscalationRouter(nn.Module):
    def __init__(self, input_dim: int, suffix_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.mean_head = _EscalationMomentHead(input_dim, suffix_dim, hidden_dim)
        self.var_head = _EscalationMomentHead(input_dim, suffix_dim, hidden_dim, output_bias=-10.0)
        self.residual_head = _EscalationMomentHead(input_dim, 1, hidden_dim, output_bias=-9.0)

    def reset_parameters(self):
        self.mean_head.reset_parameters()
        self.var_head.reset_parameters()
        self.residual_head.reset_parameters()

    def forward(self, x):
        x = x.float()
        return {
            "m_hat": self.mean_head(x),
            "v_hat": F.softplus(self.var_head(x)),
            "c": self.residual_head(x).squeeze(-1),
        }


class DenseKVCache:
    """Minimal KV cache for one contiguous set of heads."""

    def __init__(self, batch_size, num_heads, seq_len, head_dim, num_layers, device, dtype):
        self.batch_size = batch_size
        self.max_seq_len = seq_len
        self.n_layers = num_layers
        self.n_heads = num_heads
        self.head_dim = head_dim
        self.k_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.v_cache = torch.zeros(num_layers, batch_size, seq_len, num_heads, head_dim, device=device, dtype=dtype)
        self.cache_seqlens = torch.zeros(batch_size, dtype=torch.int32, device=device)
        self.prev_embedding = None

    def get_pos(self):
        return self.cache_seqlens[0].item()

    def get_layer_cache(self, layer_idx):
        return self.k_cache[layer_idx], self.v_cache[layer_idx]

    def advance(self, num_tokens):
        self.cache_seqlens += num_tokens


class NestedDecodeCache:
    """Two-level decode cache: dense prefix KV and compact suffix KV."""

    def __init__(self, config: GPTConfig, layout: NestedLayout, batch_size, seq_len, device, dtype,
                 small_kfront: int = 1):
        assert batch_size == 1, "nested routed decode currently supports batch_size=1."
        assert 1 <= small_kfront < layout.K
        self.small_kfront = small_kfront
        self.prefix_heads = layout.heads_for(small_kfront)
        self.total_heads = config.n_head
        self.suffix_heads = self.total_heads - self.prefix_heads
        self.head_dim = layout.head_dim
        self.n_layers = config.n_layer
        self.prefix = DenseKVCache(
            batch_size=batch_size,
            num_heads=self.prefix_heads,
            seq_len=seq_len,
            head_dim=self.head_dim,
            num_layers=self.n_layers,
            device=device,
            dtype=dtype,
        )
        self.suffix_k_cache = torch.zeros(
            self.n_layers, batch_size, seq_len, self.suffix_heads, self.head_dim,
            device=device, dtype=dtype,
        )
        self.suffix_v_cache = torch.zeros_like(self.suffix_k_cache)
        self.suffix_positions = torch.full((seq_len,), -1, dtype=torch.int32, device=device)
        self.suffix_seqlen = 0
        self.pending_suffix_slot = None
        self.full_prev_embedding = None

    def prefix_pos(self):
        return self.prefix.get_pos()

    def current_position(self):
        return self.prefix.get_pos() - 1

    def begin_escalation(self, actual_position: int):
        assert self.pending_suffix_slot is None
        assert self.suffix_seqlen < self.suffix_positions.numel()
        self.pending_suffix_slot = self.suffix_seqlen
        self.suffix_positions[self.pending_suffix_slot] = int(actual_position)
        return self.pending_suffix_slot

    def suffix_attention_len(self):
        if self.pending_suffix_slot is not None:
            return self.pending_suffix_slot + 1
        return self.suffix_seqlen

    def get_suffix_layer_cache(self, layer_idx):
        return self.suffix_k_cache[layer_idx], self.suffix_v_cache[layer_idx]

    def finish_escalation(self):
        assert self.pending_suffix_slot == self.suffix_seqlen
        self.suffix_seqlen += 1
        self.pending_suffix_slot = None

    def cancel_escalation(self):
        assert self.pending_suffix_slot == self.suffix_seqlen
        self.suffix_positions[self.pending_suffix_slot] = -1
        self.pending_suffix_slot = None


class BlockDiagonalBridge(nn.Module):
    def __init__(self, block_dims: tuple[int, ...]):
        super().__init__()
        self.K = len(block_dims)
        self.block_dims = tuple(block_dims)
        self.prefix_dims = tuple(sum(self.block_dims[: i + 1]) for i in range(self.K))
        self.blocks = nn.ParameterList([
            nn.Parameter(torch.empty(dim, dim)) for dim in self.block_dims
        ])

    def reset_parameters(self):
        with torch.no_grad():
            for block in self.blocks:
                nn.init.eye_(block)

    def row_params(self):
        return list(enumerate(self.blocks))

    def forward(self, x, kfront: Optional[int] = None):
        K_eff = self.K if kfront is None else kfront
        n = self.prefix_dims[K_eff - 1]
        if x.size(-1) != n:
            assert x.size(-1) >= n
            x = x[..., :n]
        weight = torch.block_diag(*(self.blocks[i].to(dtype=x.dtype) for i in range(K_eff)))
        return F.linear(x, weight)


class OrthogonalBlockDiagonalBridge(BlockDiagonalBridge):
    """Block-diagonal bridge whose blocks are Cayley transforms of skew matrices."""

    def reset_parameters(self):
        with torch.no_grad():
            for block in self.blocks:
                nn.init.zeros_(block)

    def _orthogonal(self, raw, dtype):
        a = raw.float() - raw.float().T
        eye = torch.eye(a.size(0), device=a.device, dtype=a.dtype)
        q = torch.linalg.solve(eye - a, eye + a)
        return q.to(dtype=dtype)

    def forward(self, x, kfront: Optional[int] = None):
        K_eff = self.K if kfront is None else kfront
        n = self.prefix_dims[K_eff - 1]
        if x.size(-1) != n:
            assert x.size(-1) >= n
            x = x[..., :n]
        weight = torch.block_diag(*(self._orthogonal(self.blocks[i], x.dtype) for i in range(K_eff)))
        return F.linear(x, weight)


class BlockLowerTriangularBridge(nn.Module):
    def __init__(self, block_dims: tuple[int, ...]):
        super().__init__()
        self.block_dims = tuple(block_dims)
        self.proj = BlockTriangularLinear(list(block_dims), list(block_dims))

    def reset_parameters(self):
        with torch.no_grad():
            for i, row in enumerate(self.proj.row_blocks):
                row.zero_()
                start = sum(self.block_dims[:i])
                width = self.block_dims[i]
                row[:, start:start + width].copy_(torch.eye(width, device=row.device, dtype=row.dtype))

    def row_params(self):
        return list(enumerate(self.proj.row_blocks))

    def forward(self, x, kfront: Optional[int] = None):
        return self.proj(x, kfront=kfront)


def make_bridge(config: GPTConfig, layout: NestedLayout):
    if config.bridge_type == "none":
        return None
    if config.bridge_type == "block_diag":
        return BlockDiagonalBridge(layout.block_dims)
    if config.bridge_type == "orthogonal_block_diag":
        return OrthogonalBlockDiagonalBridge(layout.block_dims)
    if config.bridge_type == "block_lower_triangular":
        return BlockLowerTriangularBridge(layout.block_dims)
    raise ValueError(f"unknown bridge_type: {config.bridge_type}")


def has_ve(layer_idx: int, n_layer: int):
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], dim=3)


def _single_token_attention(q, k, v, window_size, current_position: int | None = None,
                            key_positions: torch.Tensor | None = None):
    """SDPA for one-token decode, with optional sparse absolute key positions."""
    assert q.size(1) == 1
    if key_positions is not None:
        assert current_position is not None
        keep = key_positions <= current_position
        window = window_size[0]
        if window >= 0:
            keep = keep & ((current_position - key_positions) <= window)
        k = k[:, keep, :, :]
        v = v[:, keep, :, :]
    else:
        window = window_size[0]
        if window >= 0 and window + 1 < k.size(1):
            k = k[:, -(window + 1):, :, :]
            v = v[:, -(window + 1):, :, :]
    y = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        is_causal=False,
    )
    return y.transpose(1, 2)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig, layout: NestedLayout, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.K = layout.K
        self.block_dims = layout.block_dims
        self.head_dim = layout.head_dim
        self.prefix_heads = layout.prefix_heads
        self.c_q = BlockTriangularLinear(list(layout.block_dims), list(layout.block_dims))
        self.c_k = BlockTriangularLinear(list(layout.block_dims), list(layout.block_dims))
        self.c_v = BlockTriangularLinear(list(layout.block_dims), list(layout.block_dims))
        self.c_proj = BlockTriangularLinear(list(layout.block_dims), list(layout.block_dims))
        self.q_norm = RMSNorm()
        self.k_norm = RMSNorm()
        self.ve_gate_channels = 12
        self.ve_gate = Linear(self.ve_gate_channels, config.n_head, bias=False) if has_ve(layer_idx, config.n_layer) else None

    def forward(self, x, ve, cos_sin, window_size, kv_cache, kfront: Optional[int] = None):
        B, T, _ = x.shape
        K_eff = self.K if kfront is None else kfront
        n_head = self.prefix_heads[K_eff - 1]
        q = self.c_q(x, K_eff).view(B, T, n_head, self.head_dim)
        k = self.c_k(x, K_eff).view(B, T, n_head, self.head_dim)
        v = self.c_v(x, K_eff).view(B, T, n_head, self.head_dim)
        if ve is not None:
            ve = ve.view(B, T, n_head, self.head_dim)
            gate_w = self.ve_gate.weight[:n_head].to(dtype=x.dtype)
            gate = 3 * torch.sigmoid(F.linear(x[..., :self.ve_gate_channels], gate_w))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = self.q_norm(q) * 1.2, self.k_norm(k) * 1.2
        if kv_cache is None:
            y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        else:
            k_cache, v_cache = kv_cache.get_layer_cache(self.layer_idx)
            y = flash_attn.flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k, v=v,
                cache_seqlens=kv_cache.cache_seqlens,
                causal=True, window_size=window_size,
            )
            if self.layer_idx == kv_cache.n_layers - 1:
                kv_cache.advance(T)
        y = y.contiguous().view(B, T, n_head * self.head_dim)
        return self.c_proj(y, K_eff)

    def forward_nested_decode_full(self, x, ve, cos_sin, window_size, cache: NestedDecodeCache):
        B, T, _ = x.shape
        assert B == 1 and T == 1
        n_head = self.prefix_heads[-1]
        prefix_heads = cache.prefix_heads
        q = self.c_q(x, self.K).view(B, T, n_head, self.head_dim)
        k = self.c_k(x, self.K).view(B, T, n_head, self.head_dim)
        v = self.c_v(x, self.K).view(B, T, n_head, self.head_dim)
        if ve is not None:
            ve = ve.view(B, T, n_head, self.head_dim)
            gate_w = self.ve_gate.weight[:n_head].to(dtype=x.dtype)
            gate = 3 * torch.sigmoid(F.linear(x[..., :self.ve_gate_channels], gate_w))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = self.q_norm(q) * 1.2, self.k_norm(k) * 1.2

        q_prefix = q[:, :, :prefix_heads, :]
        prefix_k_cache, prefix_v_cache = cache.prefix.get_layer_cache(self.layer_idx)
        prefix_len = cache.prefix_pos()
        y_prefix = _single_token_attention(
            q_prefix,
            prefix_k_cache[:, :prefix_len, :, :],
            prefix_v_cache[:, :prefix_len, :, :],
            window_size,
        )

        q_suffix = q[:, :, prefix_heads:, :]
        k_suffix = k[:, :, prefix_heads:, :]
        v_suffix = v[:, :, prefix_heads:, :]
        suffix_k_cache, suffix_v_cache = cache.get_suffix_layer_cache(self.layer_idx)
        suffix_slot = cache.pending_suffix_slot
        assert suffix_slot is not None
        suffix_k_cache[:, suffix_slot:suffix_slot + 1, :, :] = k_suffix
        suffix_v_cache[:, suffix_slot:suffix_slot + 1, :, :] = v_suffix
        suffix_len = cache.suffix_attention_len()
        key_positions = cache.suffix_positions[:suffix_len]
        y_suffix = _single_token_attention(
            q_suffix,
            suffix_k_cache[:, :suffix_len, :, :],
            suffix_v_cache[:, :suffix_len, :, :],
            window_size,
            current_position=cache.current_position(),
            key_positions=key_positions,
        )

        y = torch.cat([y_prefix, y_suffix], dim=2).contiguous().view(B, T, n_head * self.head_dim)
        return self.c_proj(y, self.K)


class MLP(nn.Module):
    def __init__(self, layout: NestedLayout):
        super().__init__()
        self.c_fc = BlockTriangularLinear(list(layout.block_dims), [4 * b for b in layout.block_dims])
        self.c_proj = BlockTriangularLinear([4 * b for b in layout.block_dims], list(layout.block_dims))

    def forward(self, x, kfront: Optional[int] = None):
        return self.c_proj(F.relu(self.c_fc(x, kfront)).square(), kfront)


class NestedBlock(nn.Module):
    def __init__(self, config: GPTConfig, layout: NestedLayout, layer_idx: int):
        super().__init__()
        self.attn_norm = make_resid_norm(config, layout)
        self.mlp_norm = make_resid_norm(config, layout)
        self.attn = CausalSelfAttention(config, layout, layer_idx)
        self.mlp = MLP(layout)
        self.bridge = make_bridge(config, layout)

    def reset_bridge(self):
        if self.bridge is not None:
            self.bridge.reset_parameters()

    def forward(self, x, ve, cos_sin, window_size, kv_cache, kfront: Optional[int] = None):
        x = x + self.attn(self.attn_norm(x, kfront), ve, cos_sin, window_size, kv_cache, kfront)
        x = x + self.mlp(self.mlp_norm(x, kfront), kfront)
        if self.bridge is not None:
            x = self.bridge(x, kfront)
        return x


class GPT(nn.Module):
    def __init__(self, config: GPTConfig, pad_vocab_size_to: int = 64):
        super().__init__()
        self.config = config
        self.layout = NestedLayout.from_config(config)
        self.window_sizes = self._compute_window_sizes(config)
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} for efficiency")
        self.padded_vocab_size = padded_vocab_size
        dense_layers = config.n_dense_prefix_layers
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "embed_norm": make_resid_norm(config, self.layout),
            "dense_prefix": nn.ModuleList([DenseBlock(config, i) for i in range(dense_layers)]),
            "h": nn.ModuleList([
                NestedBlock(config, self.layout, i)
                for i in range(dense_layers, config.n_layer)
            ]),
            "ln_f": make_resid_norm(config, self.layout),
        })
        self.lm_head = Linear(config.n_embd, padded_vocab_size, bias=False)
        self.router_head = None
        if config.escalation_router:
            router_kfront = int(config.escalation_small_kfront)
            assert 1 <= router_kfront < self.layout.K
            small_dim = self.layout.dim_for(router_kfront)
            suffix_dim = self.layout.dim_for(self.layout.K) - small_dim
            self.router_head = EscalationRouter(
                small_dim,
                suffix_dim,
                config.escalation_router_hidden,
            )
            self.register_buffer("escalation_lam", torch.tensor(float("nan"), dtype=torch.float32))
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        head_dim = self.layout.head_dim
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(padded_vocab_size, kv_dim)
            for i in range(config.n_layer) if has_ve(i, config.n_layer)
        })
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        for module in self.modules():
            if isinstance(module, DynamicErf):
                module.reset_parameters()
        if self.router_head is not None:
            self.router_head.reset_parameters()
        if hasattr(self, "escalation_lam"):
            self.escalation_lam.fill_(float("nan"))
        nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        n_embd = self.config.n_embd
        s = 3 ** 0.5 * n_embd ** -0.5
        for block in self.transformer.dense_prefix:
            nn.init.uniform_(block.attn.c_q.weight, -s, s)
            nn.init.uniform_(block.attn.c_k.weight, -s, s)
            nn.init.uniform_(block.attn.c_v.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            nn.init.zeros_(block.mlp.c_proj.weight)
        for block in self.transformer.h:
            for module in (block.attn.c_q, block.attn.c_k, block.attn.c_v):
                self._init_btl_uniform(module, scale=1.0)
            self._init_btl_zero(block.attn.c_proj)
            self._init_btl_uniform(block.mlp.c_fc, scale=0.4)
            self._init_btl_zero(block.mlp.c_proj)
            block.reset_bridge()
        n_layer = self.config.n_layer
        for i in range(n_layer):
            self.resid_lambdas.data[i] = 1.15 - (0.10 * i / max(n_layer - 1, 1))
            self.x0_lambdas.data[i] = 0.20 - (0.15 * i / max(n_layer - 1, 1))
        nn.init.zeros_(self.smear_lambda)
        nn.init.constant_(self.backout_lambda, 0.2)
        nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02)
        for ve in self.value_embeds.values():
            nn.init.uniform_(ve.weight, -s, s)
        for block in list(self.transformer.dense_prefix) + list(self.transformer.h):
            if block.attn.ve_gate is not None:
                nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02)
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, self.layout.head_dim)
        self.cos, self.sin = cos, sin
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)
            for ve in self.value_embeds.values():
                ve.to(dtype=COMPUTE_DTYPE)

    @staticmethod
    def _init_btl_uniform(module: BlockTriangularLinear, scale: float):
        for i, p in enumerate(module.row_blocks):
            nn.init.uniform_(p, -(3.0 / module.in_prefix_sizes[i]) ** 0.5 * scale,
                             (3.0 / module.in_prefix_sizes[i]) ** 0.5 * scale)

    @staticmethod
    def _init_btl_zero(module: BlockTriangularLinear):
        for p in module.row_blocks:
            nn.init.zeros_(p)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000, device=None):
        device = self.transformer.wte.weight.device if device is None else device
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        return cos.to(COMPUTE_DTYPE)[None, :, None, :], sin.to(COMPUTE_DTYPE)[None, :, None, :]

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(c in "SL" for c in pattern)
        long_window = config.sequence_len
        short_window = -(-long_window // 4 // 128) * 128
        table = {"L": (long_window, 0), "S": (short_window, 0)}
        window_sizes = [table[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        window_sizes[-1] = (long_window, 0)
        return window_sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def _all_btl_modules(self):
        return [m for m in self.modules() if isinstance(m, BlockTriangularLinear)]

    def num_alive_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def num_logical_parameters(self):
        n = self.num_alive_parameters()
        for module in self._all_btl_modules():
            n += module.in_features * module.out_features - module.num_alive_params()
        return n

    def estimate_flops(self, kfront: Optional[int] = None):
        if kfront is not None and kfront < self.layout.K:
            dim = self.layout.dim_for(kfront)
            matrix_params = self.lm_head.weight[:, :dim].numel()
            matrix_params += sum(p.numel() for p in self.transformer.dense_prefix.parameters() if p.ndim >= 2)
            for module in self._all_btl_modules():
                matrix_params += sum(p.numel() for p in module.row_blocks[:kfront])
            h, q, t = self.layout.heads_for(kfront), self.layout.head_dim, self.config.sequence_len
            attn_flops = 0
            for window_size in self.window_sizes:
                window = window_size[0]
                effective_seq = t if window < 0 else min(window, t)
                attn_flops += 12 * h * q * effective_seq
            return 6 * matrix_params + attn_flops
        nparams = self.num_alive_parameters()
        value_embeds = sum(ve.weight.numel() for ve in self.value_embeds.values())
        norm_params = sum(p.numel() for n, p in self.named_parameters() if ".norm" in n or "ln_f" in n or "embed_norm" in n)
        nparams_exclude = (
            self.transformer.wte.weight.numel() + value_embeds + norm_params
            + self.resid_lambdas.numel() + self.x0_lambdas.numel()
            + self.smear_gate.weight.numel() + self.smear_lambda.numel() + self.backout_lambda.numel()
        )
        h, q, t = self.config.n_head, self.layout.head_dim, self.config.sequence_len
        attn_flops = 0
        for window_size in self.window_sizes:
            window = window_size[0]
            effective_seq = t if window < 0 else min(window, t)
            attn_flops += 12 * h * q * effective_seq
        return 6 * (nparams - nparams_exclude) + attn_flops

    def num_scaling_params(self):
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        value_embeds = sum(p.numel() for p in self.value_embeds.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        matrices = sum(p.numel() for p in list(self.transformer.dense_prefix.parameters()) + list(self.transformer.h.parameters()) if p.ndim >= 2)
        scalars = sum(p.numel() for p in self.parameters()) - wte - value_embeds - lm_head - matrices
        total = wte + value_embeds + lm_head + matrices + scalars
        assert total == self.num_alive_parameters()
        return {"wte": wte, "value_embeds": value_embeds, "lm_head": lm_head,
                "transformer_matrices": matrices, "scalars": scalars, "total": total}

    def setup_optimizer(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02,
                        weight_decay=0.0, scalar_lr=0.5):
        model_dim = self.config.n_embd
        ddp, rank, local_rank, world_size = get_dist_info()
        K = self.layout.K
        row_params: dict[int, list[nn.Parameter]] = {i: [] for i in range(K)}
        row_param_ids = set()
        for module in self._all_btl_modules():
            for i, p in enumerate(module.row_blocks):
                row_params[i].append(p)
                row_param_ids.add(id(p))
        for block in self.transformer.h:
            if block.bridge is not None and hasattr(block.bridge, "row_params"):
                for i, p in block.bridge.row_params():
                    if id(p) not in row_param_ids:
                        row_params[i].append(p)
                        row_param_ids.add(id(p))
        dense_matrix_params = [p for p in self.transformer.dense_prefix.parameters() if p.ndim >= 2]
        nested_other_matrices = [
            block.attn.ve_gate.weight for block in self.transformer.h
            if block.attn.ve_gate is not None
        ]
        matrix_params = dense_matrix_params + nested_other_matrices
        norm_params = []
        for module in [self.transformer.embed_norm, self.transformer.ln_f, *self.transformer.h]:
            for p in module.parameters():
                if p.ndim < 2 and id(p) not in row_param_ids:
                    norm_params.append(p)
        embedding_params = list(self.transformer.wte.parameters())
        value_embeds_params = list(self.value_embeds.parameters())
        lm_head_params = list(self.lm_head.parameters())
        router_params = list(self.router_head.parameters()) if self.router_head is not None else []
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        smear_params = [self.smear_gate.weight, self.smear_lambda, self.backout_lambda]
        accounted = embedding_params + value_embeds_params + lm_head_params + router_params + resid_params + x0_params + smear_params + norm_params + matrix_params
        accounted += [p for values in row_params.values() for p in values]
        assert len(accounted) == len({id(p) for p in accounted}) == len(list(self.parameters()))
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling AdamW LR by 1/sqrt({model_dim}/768) = {dmodel_lr_scale:.6f}")
        param_groups = [
            dict(kind="adamw", params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=embedding_params, lr=embedding_lr * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
            dict(kind="adamw", params=value_embeds_params, lr=embedding_lr * dmodel_lr_scale * 0.5, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.01),
            dict(kind="adamw", params=resid_params, lr=scalar_lr * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
            dict(kind="adamw", params=x0_params, lr=scalar_lr, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind="adamw", params=smear_params, lr=0.2, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
        ]
        if router_params:
            param_groups.append(dict(kind="adamw", params=router_params, lr=matrix_lr * dmodel_lr_scale,
                                     betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0))
        if norm_params:
            param_groups.append(dict(kind="adamw", params=norm_params, lr=scalar_lr * 0.1, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0))
        for shape in sorted({p.shape for p in matrix_params}):
            params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(kind="muon", params=params, lr=matrix_lr, momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=weight_decay))
        for i in range(K):
            # Row block i is used by prefixes i+1..K. Scale its Muon group by
            # 1/sqrt(i+1) so prefix updates stay calibrated. nanochat.optim also
            # applies its own matrix aspect-ratio factor inside the Muon step.
            lr_i = matrix_lr / ((i + 1) ** 0.5)
            for shape in sorted({p.shape for p in row_params[i]}):
                params = [p for p in row_params[i] if p.shape == shape]
                param_groups.append(dict(kind="muon", params=params, lr=lr_i, momentum=0.95, ns_steps=5, beta2=0.9,
                                         weight_decay=weight_decay, nested_row_block=i))
        Factory = DistMuonAdamW if ddp else MuonAdamW
        optimizer = Factory(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def forward_hidden(self, idx, kv_cache=None, kfront: Optional[int] = None):
        K = self.layout.K
        kfront = K if kfront is None else kfront
        assert 1 <= kfront <= K
        if kv_cache is not None:
            assert getattr(kv_cache, "n_heads", self.layout.heads_for(kfront)) == self.layout.heads_for(kfront)
        B, T = idx.shape
        assert T <= self.cos.size(1)
        assert idx.device == self.cos.device
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0 + T], self.sin[:, T0:T0 + T]
        sub_n = self.layout.dim_for(kfront)
        x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
        if self.config.n_dense_prefix_layers == 0 and kfront < K:
            x = x[..., :sub_n].contiguous()
            x = self.transformer.embed_norm(x, kfront=kfront)
        else:
            x = self.transformer.embed_norm(x, kfront=K)
        if kv_cache is None:
            assert T > 1, "Training forward pass should have T > 1"
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:
            x_pre_smear = kv_cache.prev_embedding
            kv_cache.prev_embedding = x[:, -1:, :]
            if T > 1:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
                x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
            elif x_pre_smear is not None:
                gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
                x = x + gate * x_pre_smear
        x0 = x
        backout_layer = self.config.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.transformer.dense_prefix):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache)
            if i == backout_layer:
                x_backout = x
        x = x[..., :sub_n].contiguous()
        x0_sub = x0[..., :sub_n].contiguous()
        offset = self.config.n_dense_prefix_layers
        for j, block in enumerate(self.transformer.h):
            i = offset + j
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0_sub
            ve = None
            if str(i) in self.value_embeds:
                ve = self.value_embeds[str(i)](idx).to(x.dtype)[..., :sub_n]
            x = block(x, ve, cos_sin, self.window_sizes[i], kv_cache, kfront)
            if i == backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout[..., :sub_n]
        return self.transformer.ln_f(x, kfront=kfront)

    def logits_from_hidden(self, hidden, kfront: Optional[int] = None):
        K = self.layout.K
        kfront = K if kfront is None else kfront
        n = self.layout.dim_for(kfront)
        x = hidden[..., :n]
        logits = F.linear(x, self.lm_head.weight[:, :n].to(dtype=x.dtype))
        logits = logits[..., :self.config.vocab_size].float()
        return 15 * torch.tanh(logits / 15)

    def split_logits_from_hidden(self, hidden, small_kfront: int = 1, float_logits: bool = True):
        """Return (big_logits, small_logits) using one GEMM per LM-head piece."""
        K = self.layout.K
        assert 1 <= small_kfront <= K
        small_n = self.layout.dim_for(small_kfront)
        full_n = self.layout.dim_for(K)
        weight = self.lm_head.weight.to(dtype=hidden.dtype)
        raw_small = F.linear(hidden[..., :small_n], weight[:, :small_n])
        if small_n == full_n:
            raw_big = raw_small
        else:
            raw_delta = F.linear(hidden[..., small_n:full_n], weight[:, small_n:full_n])
            raw_big = raw_small + raw_delta
        raw_small = raw_small[..., :self.config.vocab_size]
        raw_big = raw_big[..., :self.config.vocab_size]
        logits_big = 15 * torch.tanh(raw_big / 15)
        logits_small = 15 * torch.tanh(raw_small / 15)
        if float_logits:
            logits_big = logits_big.float()
            logits_small = logits_small.float()
        return logits_big, logits_small

    def router_predictions_from_hidden(self, hidden, small_kfront: int = 1):
        assert self.router_head is not None, "escalation router is not enabled for this model."
        small_n = self.layout.dim_for(small_kfront)
        return self.router_head(hidden[..., :small_n].detach())

    def assemble_router_score(self, router_pred: dict[str, torch.Tensor], logits_small,
                              small_kfront: int = 1, suffix_weight=None, suffix_weight_sq=None,
                              compute_dtype: Optional[torch.dtype] = None):
        K = self.layout.K
        small_n = self.layout.dim_for(small_kfront)
        full_n = self.layout.dim_for(K)
        compute_dtype = torch.float32 if compute_dtype is None else compute_dtype
        if suffix_weight is None:
            suffix_weight = self.lm_head.weight[:self.config.vocab_size, small_n:full_n].detach().to(dtype=compute_dtype)
        else:
            suffix_weight = suffix_weight.detach().to(dtype=compute_dtype)
        if suffix_weight_sq is None:
            suffix_weight_sq = suffix_weight.square()
        else:
            suffix_weight_sq = suffix_weight_sq.detach().to(dtype=compute_dtype)

        q = F.softmax(logits_small.detach().to(dtype=compute_dtype), dim=-1)
        m_hat = router_pred["m_hat"].to(dtype=compute_dtype)
        v_hat = router_pred["v_hat"].to(dtype=compute_dtype)
        raw_c = router_pred["c"].to(dtype=compute_dtype)

        zeta = F.linear(m_hat, suffix_weight)
        a = torch.matmul(q, suffix_weight)
        b = torch.matmul(q, suffix_weight_sq)
        s = (b - a.square()).clamp_min(0.0)
        q_zeta = (q * zeta).sum(dim=-1)
        mean_term = 0.5 * ((q * zeta.square()).sum(dim=-1) - q_zeta.square()).clamp_min(0.0)
        uncertainty_term = 0.5 * (v_hat * s).sum(dim=-1).clamp_min(0.0)
        residual = F.softplus(raw_c)
        d_hat = (mean_term + uncertainty_term + residual).clamp_min(0.0)
        return {
            "d_hat": d_hat,
            "mean_term": mean_term,
            "uncertainty_term": uncertainty_term,
            "residual": residual,
            "s": s,
        }

    def router_from_hidden(self, hidden, small_kfront: int = 1, logits_small=None,
                           return_components: bool = False):
        router_pred = self.router_predictions_from_hidden(hidden, small_kfront=small_kfront)
        if logits_small is None:
            logits_small = self.logits_from_hidden(hidden, kfront=small_kfront)
        components = self.assemble_router_score(
            router_pred,
            logits_small,
            small_kfront=small_kfront,
        )
        if return_components:
            components.update(router_pred)
            return components
        return components["d_hat"]

    def loss_from_hidden(self, hidden, targets, kfront: Optional[int] = None, loss_reduction="mean"):
        logits = self.logits_from_hidden(hidden, kfront)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                               ignore_index=-1, reduction=loss_reduction)

    def losses_from_hidden(self, hidden, targets, kfronts: Optional[list[int]] = None):
        K = self.layout.K
        kfronts = list(range(1, K + 1)) if kfronts is None else list(kfronts)
        if (
            self.layout.is_uniform
            and getattr(self, "use_triton_prefix_ce", True)
            and kfronts == list(range(1, K + 1))
            and hidden.is_cuda
        ):
            try:
                from nanochat.prefix_ce_triton import prefix_ce_losses
                return prefix_ce_losses(
                    hidden,
                    self.lm_head.weight.to(dtype=hidden.dtype),
                    targets,
                    K,
                    self.layout.block_dim,
                    self.config.vocab_size,
                    softcap=15.0,
                )
            except Exception as e:
                if not hasattr(self, "_prefix_ce_triton_warned"):
                    print0(f"Triton prefix CE unavailable, falling back to PyTorch CE: {e}")
                    self._prefix_ce_triton_warned = True
        return torch.stack([self.loss_from_hidden(hidden, targets, kfront=k) for k in kfronts])

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction="mean",
                kfront: Optional[int] = None, return_hidden: bool = False):
        hidden = self.forward_hidden(idx, kv_cache=kv_cache, kfront=kfront)
        if return_hidden:
            assert targets is None
            return hidden
        if targets is not None:
            return self.loss_from_hidden(hidden, targets, kfront=kfront, loss_reduction=loss_reduction)
        return self.logits_from_hidden(hidden, kfront=kfront)

    def init_nested_decode_cache(self, batch_size: int, seq_len: int, small_kfront: int = 1):
        assert self.config.n_dense_prefix_layers == 0, "routed decode v0 only supports dense_prefix_layers=0."
        dtype = self.transformer.wte.weight.dtype
        if self.get_device().type == "cuda":
            dtype = COMPUTE_DTYPE
        return NestedDecodeCache(
            self.config,
            self.layout,
            batch_size=batch_size,
            seq_len=seq_len,
            device=self.get_device(),
            dtype=dtype,
            small_kfront=small_kfront,
        )

    def _full_pre_smear_embedding(self, idx):
        x = self.transformer.wte(idx).to(COMPUTE_DTYPE)
        return self.transformer.embed_norm(x, kfront=self.layout.K)

    def _forward_hidden_escalated_token(self, idx, cache: NestedDecodeCache, full_pre_smear):
        assert idx.shape[0] == 1 and idx.shape[1] == 1
        K = self.layout.K
        T0 = cache.current_position()
        cos_sin = self.cos[:, T0:T0 + 1], self.sin[:, T0:T0 + 1]
        x = full_pre_smear
        if cache.full_prev_embedding is not None:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, :, :24]))
            x = x + gate * cache.full_prev_embedding
        x0 = x
        backout_layer = self.config.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = x + block.attn.forward_nested_decode_full(
                block.attn_norm(x, K),
                ve,
                cos_sin,
                self.window_sizes[i],
                cache,
            )
            x = x + block.mlp(block.mlp_norm(x, K), K)
            if block.bridge is not None:
                x = block.bridge(x, K)
            if i == backout_layer:
                x_backout = x
        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        return self.transformer.ln_f(x, kfront=K)

    @torch.inference_mode()
    def routed_decode_step(self, idx, cache: NestedDecodeCache, lam: float, mode: str = "routed",
                           random_rate: float = 0.0, rng: torch.Generator | None = None):
        assert mode in {"big", "small", "routed", "oracle", "random"}
        assert idx.shape == (1, 1)
        small_kfront = cache.small_kfront
        full_pre_smear = self._full_pre_smear_embedding(idx)
        prefix_hidden = self.forward_hidden(idx, kv_cache=cache.prefix, kfront=small_kfront)
        logits_small = self.logits_from_hidden(prefix_hidden, kfront=small_kfront)[:, -1, :]
        router_score = None
        router_components = None
        if self.router_head is not None:
            router_components = self.router_from_hidden(
                prefix_hidden,
                small_kfront=small_kfront,
                logits_small=logits_small[:, None, :],
                return_components=True,
            )
            router_score = router_components["d_hat"][:, -1]
        decision = "small"
        keep_suffix = False
        if mode == "big":
            keep_suffix = True
        elif mode == "routed":
            assert router_score is not None
            keep_suffix = bool((router_score > lam).item())
        elif mode == "random":
            assert rng is not None
            keep_suffix = bool((torch.rand((), device=idx.device, generator=rng) < random_rate).item())
        elif mode == "oracle":
            keep_suffix = True

        logits = logits_small
        divergence = None
        if keep_suffix:
            cache.begin_escalation(cache.current_position())
            full_hidden = self._forward_hidden_escalated_token(idx, cache, full_pre_smear)
            logits_big, logits_small_from_full = self.split_logits_from_hidden(full_hidden, small_kfront=small_kfront)
            logits_big = logits_big[:, -1, :]
            if mode == "oracle":
                from nanochat.nested_objectives import token_divergence
                divergence = token_divergence(logits_big[:, None, :], logits_small_from_full[:, -1:, :])[:, 0]
                keep_suffix = bool((divergence > lam).item())
            if keep_suffix:
                cache.finish_escalation()
                logits = logits_big
                decision = "big"
            else:
                cache.cancel_escalation()
                logits = logits_small
        cache.full_prev_embedding = full_pre_smear.detach()
        return logits, {
            "decision": decision,
            "router_score": None if router_score is None else router_score.detach(),
            "router_mean_term": None if router_components is None else router_components["mean_term"][:, -1].detach(),
            "router_uncertainty_term": None if router_components is None else router_components["uncertainty_term"][:, -1].detach(),
            "router_residual": None if router_components is None else router_components["residual"][:, -1].detach(),
            "divergence": divergence,
            "suffix_seqlen": cache.suffix_seqlen,
            "prefix_pos": cache.prefix_pos(),
        }

    @torch.inference_mode()
    def routed_generate(self, tokens, max_tokens, lam: float, mode: str = "routed",
                        temperature=1.0, top_k=None, seed=42, small_kfront: int = 1,
                        random_rate: float = 0.0):
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = torch.Generator(device=device)
        rng.manual_seed(seed)
        cache = self.init_nested_decode_cache(1, len(tokens) + max_tokens + 1, small_kfront=small_kfront)
        logits = None
        stats = []
        for token in tokens:
            idx = torch.tensor([[token]], dtype=torch.long, device=device)
            logits, info = self.routed_decode_step(idx, cache, lam, mode=mode, random_rate=random_rate, rng=rng)
            stats.append(info)
        for _ in range(max_tokens):
            sample_logits = logits
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(sample_logits, min(top_k, sample_logits.size(-1)))
                sample_logits = sample_logits.masked_fill(sample_logits < v[:, [-1]], -float("inf"))
            if temperature > 0:
                next_ids = torch.multinomial(F.softmax(sample_logits / temperature, dim=-1), 1, generator=rng)
            else:
                next_ids = torch.argmax(sample_logits, dim=-1, keepdim=True)
            yield next_ids.item(), stats[-1]
            logits, info = self.routed_decode_step(next_ids, cache, lam, mode=mode, random_rate=random_rate, rng=rng)
            stats.append(info)

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = torch.Generator(device=device) if temperature > 0 else None
        if rng is not None:
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device)
        for _ in range(max_tokens):
            logits = self.forward(ids)[:, -1, :]
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            if temperature > 0:
                next_ids = torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            yield next_ids.item()
