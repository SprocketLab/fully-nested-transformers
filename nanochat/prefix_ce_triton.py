"""Triton all-prefix LM-head cross entropy for nested GPT.

The logits for prefix k are additive over residual blocks:

    z_k = sum_{i <= k} h_i @ W_i.T

This module computes all prefix CE losses without materializing K full logit
tensors. The forward pass fuses block contributions, softcap, logsumexp, and CE.
The backward pass recomputes prefix probabilities one residual block at a time
and uses GEMMs for the two large gradient contractions.
"""

from __future__ import annotations

import torch


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _load_triton():
    import triton
    import triton.language as tl

    return triton, tl


try:
    triton, tl = _load_triton()
except Exception:  # pragma: no cover - depends on CUDA/triton environment
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _prefix_ce_fwd_kernel(
        hidden,
        weight,
        targets,
        loss_sums,
        max_buf,
        target_buf,
        denom_buf,
        N: tl.constexpr,
        C: tl.constexpr,
        K: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        V: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        SOFTCAP: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BD)
        row_mask = rows < N
        target = tl.load(targets + rows, mask=row_mask, other=-1)
        valid = target >= 0

        for k in tl.static_range(0, K):
            tl.store(max_buf + k * N + rows, tl.full((BLOCK_M,), -float("inf"), tl.float32), mask=row_mask)
            tl.store(target_buf + k * N + rows, tl.zeros((BLOCK_M,), tl.float32), mask=row_mask)
            tl.store(denom_buf + k * N + rows, tl.zeros((BLOCK_M,), tl.float32), mask=row_mask)

        for v_start in tl.range(0, V, BLOCK_V):
            vocab = v_start + tl.arange(0, BLOCK_V)
            vocab_mask = vocab < V
            acc = tl.zeros((BLOCK_M, BLOCK_V), tl.float32)
            for k in tl.static_range(0, K):
                h = tl.load(
                    hidden + rows[:, None] * C + k * D + offs_d[None, :],
                    mask=row_mask[:, None] & (offs_d[None, :] < D),
                    other=0.0,
                )
                w = tl.load(
                    weight + vocab[None, :] * C + k * D + offs_d[:, None],
                    mask=vocab_mask[None, :] & (offs_d[:, None] < D),
                    other=0.0,
                )
                acc += tl.dot(h, w)
                capped = SOFTCAP * (2.0 * tl.sigmoid(2.0 * acc / SOFTCAP) - 1.0)
                capped = tl.where(vocab_mask[None, :], capped, -float("inf"))
                max_ptrs = max_buf + k * N + rows
                prev_max = tl.load(max_ptrs, mask=row_mask, other=-float("inf"))
                next_max = tl.maximum(prev_max, tl.max(capped, axis=1))
                denom_ptrs = denom_buf + k * N + rows
                prev_denom = tl.load(denom_ptrs, mask=row_mask, other=0.0)
                denom_add = tl.sum(tl.exp(capped - next_max[:, None]), axis=1)
                next_denom = prev_denom * tl.exp(prev_max - next_max) + denom_add
                tl.store(max_ptrs, next_max, mask=row_mask)
                tl.store(denom_ptrs, next_denom, mask=row_mask)
                is_target = vocab[None, :] == target[:, None]
                target_ptrs = target_buf + k * N + rows
                prev_target = tl.load(target_ptrs, mask=row_mask, other=0.0)
                target_add = tl.sum(tl.where(is_target & valid[:, None], capped, 0.0), axis=1)
                tl.store(target_ptrs, prev_target + target_add, mask=row_mask)

        for k in tl.static_range(0, K):
            maxv = tl.load(max_buf + k * N + rows, mask=row_mask, other=0.0)
            denom = tl.load(denom_buf + k * N + rows, mask=row_mask, other=1.0)
            targetv = tl.load(target_buf + k * N + rows, mask=row_mask, other=0.0)
            loss = tl.log(denom) + maxv - targetv
            loss = tl.where(valid, loss, 0.0)
            tl.atomic_add(loss_sums + k, tl.sum(loss, axis=0), sem="relaxed")


    @triton.jit
    def _prefix_ce_add_signal_kernel(
        hidden,
        weight,
        targets,
        grad_losses,
        max_buf,
        denom_buf,
        signal,
        valid_count,
        N: tl.constexpr,
        C: tl.constexpr,
        K: tl.constexpr,
        D: tl.constexpr,
        BD: tl.constexpr,
        V: tl.constexpr,
        PREFIX_INDEX: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_V: tl.constexpr,
        SOFTCAP: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_v = tl.program_id(1)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        vocab = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        offs_d = tl.arange(0, BD)
        row_mask = rows < N
        vocab_mask = vocab < V
        target = tl.load(targets + rows, mask=row_mask, other=-1)
        valid = target >= 0

        acc = tl.zeros((BLOCK_M, BLOCK_V), tl.float32)
        for k in tl.static_range(0, PREFIX_INDEX + 1):
            h = tl.load(
                hidden + rows[:, None] * C + k * D + offs_d[None, :],
                mask=row_mask[:, None] & (offs_d[None, :] < D),
                other=0.0,
            )
            w = tl.load(
                weight + vocab[None, :] * C + k * D + offs_d[:, None],
                mask=vocab_mask[None, :] & (offs_d[:, None] < D),
                other=0.0,
            )
            acc += tl.dot(h, w)

        capped = SOFTCAP * (2.0 * tl.sigmoid(2.0 * acc / SOFTCAP) - 1.0)
        maxv = tl.load(max_buf + PREFIX_INDEX * N + rows, mask=row_mask, other=0.0)
        denom = tl.load(denom_buf + PREFIX_INDEX * N + rows, mask=row_mask, other=1.0)
        prob = tl.exp(capped - maxv[:, None]) / denom[:, None]
        one_hot = vocab[None, :] == target[:, None]
        grad = prob - tl.where(one_hot, 1.0, 0.0)
        softcap_grad = 1.0 - (capped / SOFTCAP) * (capped / SOFTCAP)
        scale = tl.load(grad_losses + PREFIX_INDEX) / valid_count
        grad = grad * softcap_grad * scale
        grad = tl.where(valid[:, None] & vocab_mask[None, :], grad, 0.0)
        old = tl.load(
            signal + rows[:, None] * V + vocab[None, :],
            mask=row_mask[:, None] & vocab_mask[None, :],
            other=0.0,
        )
        tl.store(
            signal + rows[:, None] * V + vocab[None, :],
            old + grad,
            mask=row_mask[:, None] & vocab_mask[None, :],
        )


class _PrefixCELoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, K: int, block_dim: int, vocab_size: int, softcap: float):
        if triton is None:
            raise RuntimeError("triton is not available")
        if not hidden.is_cuda or not weight.is_cuda or not targets.is_cuda:
            raise RuntimeError("prefix CE Triton path requires CUDA tensors")
        if hidden.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise RuntimeError(f"unsupported hidden dtype for Triton prefix CE: {hidden.dtype}")
        if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise RuntimeError(f"unsupported weight dtype for Triton prefix CE: {weight.dtype}")

        original_shape = hidden.shape
        hidden_flat = hidden.reshape(-1, hidden.size(-1)).contiguous()
        targets_flat = targets.reshape(-1).contiguous()
        weight = weight.contiguous()
        N, C = hidden_flat.shape
        assert C == K * block_dim
        assert weight.size(1) == C
        assert vocab_size <= weight.size(0)
        valid_count = int((targets_flat >= 0).sum().item())
        if valid_count <= 0:
            raise RuntimeError("prefix CE Triton path requires at least one valid target")

        loss_sums = torch.zeros((K,), device=hidden.device, dtype=torch.float32)
        max_buf = torch.empty((K, N), device=hidden.device, dtype=torch.float32)
        target_buf = torch.empty((K, N), device=hidden.device, dtype=torch.float32)
        denom_buf = torch.empty((K, N), device=hidden.device, dtype=torch.float32)
        block_m = 16
        block_v = 32
        bd = _next_power_of_2(block_dim)
        grid = (triton.cdiv(N, block_m),)
        _prefix_ce_fwd_kernel[grid](
            hidden_flat,
            weight,
            targets_flat,
            loss_sums,
            max_buf,
            target_buf,
            denom_buf,
            N,
            C,
            K,
            block_dim,
            bd,
            vocab_size,
            BLOCK_M=block_m,
            BLOCK_V=block_v,
            SOFTCAP=softcap,
        )
        ctx.save_for_backward(hidden_flat, weight, targets_flat, max_buf, denom_buf)
        ctx.K = K
        ctx.block_dim = block_dim
        ctx.vocab_size = vocab_size
        ctx.softcap = softcap
        ctx.valid_count = valid_count
        ctx.original_shape = original_shape
        ctx.block_m = block_m
        ctx.block_v = block_v
        ctx.bd = bd
        return loss_sums / valid_count

    @staticmethod
    def backward(ctx, grad_losses):
        hidden, weight, targets, max_buf, denom_buf = ctx.saved_tensors
        K = ctx.K
        D = ctx.block_dim
        V = ctx.vocab_size
        N, C = hidden.shape
        grad_losses = grad_losses.contiguous().float()
        grad_hidden = torch.empty_like(hidden)
        grad_weight = torch.zeros_like(weight)
        grid = (triton.cdiv(N, ctx.block_m), triton.cdiv(V, ctx.block_v))

        signal = torch.zeros((N, V), device=hidden.device, dtype=hidden.dtype)
        for i in range(K - 1, -1, -1):
            _prefix_ce_add_signal_kernel[grid](
                hidden,
                weight,
                targets,
                grad_losses,
                max_buf,
                denom_buf,
                signal,
                float(ctx.valid_count),
                N,
                C,
                K,
                D,
                ctx.bd,
                V,
                PREFIX_INDEX=i,
                BLOCK_M=ctx.block_m,
                BLOCK_V=ctx.block_v,
                SOFTCAP=ctx.softcap,
            )
            start, end = i * D, (i + 1) * D
            weight_i = weight[:V, start:end].to(dtype=hidden.dtype)
            grad_hidden[:, start:end] = signal @ weight_i
            grad_weight[:V, start:end] = (signal.T @ hidden[:, start:end]).to(dtype=grad_weight.dtype)

        return grad_hidden.reshape(ctx.original_shape), grad_weight, None, None, None, None, None


def prefix_ce_losses(hidden, weight, targets, K: int, block_dim: int, vocab_size: int, softcap: float = 15.0):
    """Return mean CE loss for each prefix as a length-K tensor."""
    return _PrefixCELoss.apply(hidden, weight, targets, K, block_dim, vocab_size, softcap)


def is_available() -> bool:
    return triton is not None
