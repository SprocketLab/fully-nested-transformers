"""Training objectives for nanochat.gpt_nested.

Default path: weighted cross entropy over all prefixes.
Experimental paths are intentionally labeled and kept small so they can be
reworked without touching the nested model itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F


WEIGHTED_LOSS_MODES = ("weighted_ce", "main_ce", "weighted_sum", "weighted_sum_warmdown")
EXPERIMENTAL_KL_MODES = ("adjacent_kl", "xl_ce_adjacent_kl", "xl_ce_adjacent_kl_plus_prefix_ce")
LOSS_ABLATION_MODES = (
    "big_ce_small_kl",
    "big_ce_small_kl_warmdown",
    "big_ce_small_kl_fast_warmdown",
    "big_ce_small_kl_early_warmdown",
    "big_ce_small_kl_pulse",
    "big_ce_small_kl_frontload",
    "big_ce_small_kl_midload",
    "big_ce_small_kl_pcgrad",
    "big_ce_small_kl_pcgrad_global",
    "big_ce_small_kl_pcgrad_hidden",
    "big_ce_small_kl_pcgrad_hidden_manual",
    "big_ce_small_kl_pcgrad_hidden_manual_compiled",
    "big_ce_small_kl_pcgrad_cap025",
    "big_ce_small_kl_pcgrad_cap050",
    "big_ce_small_kl_pcgrad_late_ramp",
    "big_ce_small_kl_pcgrad_warmdown",
    "big_ce_small_kl_pcgrad_fast_warmdown",
    "big_ce_small_kl_pcgrad_cap025_fast_warmdown",
    "big_ce_small_kl_pcgrad_cap050_fast_warmdown",
    "big_ce_small_kl_pcgrad_early_warmdown",
    "big_ce_small_kl_pcgrad_cap025_early_warmdown",
    "big_ce_small_kl_pcgrad_cap050_early_warmdown",
    "big_ce_small_kl_pcgrad_pulse",
    "big_ce_small_kl_pcgrad_cap025_pulse",
    "big_ce_small_kl_pcgrad_cap050_pulse",
    "big_ce_small_kl_pcgrad_frontload",
    "big_ce_small_kl_pcgrad_cap025_frontload",
    "big_ce_small_kl_pcgrad_cap050_frontload",
    "big_ce_small_kl_cew2_pcgrad_cap025_frontload",
    "big_ce_small_kl_cew4_pcgrad_cap025_frontload",
    "big_ce_small_kl_cew2_pcgrad_cap025_fast_warmdown",
    "big_ce_small_kl_pcgrad_midload",
    "big_ce_small_kl_pcgrad_cap025_midload",
    "big_ce_small_kl_pcgrad_cap050_midload",
    "big_ce_small_kl_agree",
    "big_ce_small_kl_agree_cap025",
    "big_ce_small_kl_agree_cap050",
    "big_ce_small_kl_agree_fast_warmdown",
    "big_ce_small_kl_agree_cap025_fast_warmdown",
    "big_ce_small_kl_agree_cap050_fast_warmdown",
    "big_ce_small_kl_agree_frontload",
    "big_ce_small_kl_agree_cap025_frontload",
    "big_ce_small_kl_agree_cap050_frontload",
    "big_ce_small_kl_cew2_agree_cap025_frontload",
    "big_ce_small_kl_cew4_agree_cap025_frontload",
    "big_ce_small_ce",
    "big_ce_small_ce_warmdown",
    "big_ce_small_ce_fast_warmdown",
    "big_ce_small_ce_early_warmdown",
    "big_ce_small_ce_pulse",
    "big_ce_small_ce_frontload",
    "big_ce_small_ce_midload",
    "big_ce_small_ce_pcgrad",
    "big_ce_small_ce_pcgrad_cap025",
    "big_ce_small_ce_pcgrad_cap050",
    "big_ce_small_ce_pcgrad_warmdown",
    "big_ce_small_ce_pcgrad_fast_warmdown",
    "big_ce_small_ce_pcgrad_cap025_fast_warmdown",
    "big_ce_small_ce_pcgrad_cap050_fast_warmdown",
    "big_ce_small_ce_pcgrad_early_warmdown",
    "big_ce_small_ce_pcgrad_cap025_early_warmdown",
    "big_ce_small_ce_pcgrad_cap050_early_warmdown",
    "big_ce_small_ce_pcgrad_pulse",
    "big_ce_small_ce_pcgrad_cap025_pulse",
    "big_ce_small_ce_pcgrad_cap050_pulse",
    "big_ce_small_ce_pcgrad_frontload",
    "big_ce_small_ce_pcgrad_cap025_frontload",
    "big_ce_small_ce_pcgrad_cap050_frontload",
    "big_ce_small_ce_cew2_pcgrad_cap025_frontload",
    "big_ce_small_ce_pcgrad_midload",
    "big_ce_small_ce_pcgrad_cap025_midload",
    "big_ce_small_ce_pcgrad_cap050_midload",
    "big_ce_small_ce_agree",
    "big_ce_small_ce_agree_cap025",
    "big_ce_small_ce_agree_cap050",
    "big_ce_small_ce_agree_fast_warmdown",
    "big_ce_small_ce_agree_cap025_fast_warmdown",
    "big_ce_small_ce_agree_cap050_fast_warmdown",
    "big_ce_small_ce_agree_frontload",
    "big_ce_small_ce_agree_cap025_frontload",
    "big_ce_small_ce_agree_cap050_frontload",
    "big_ce_small_ce_cew2_agree_cap025_frontload",
)
EXPERIMENTAL_PCGRAD_MODES = ("symmetric_pcgrad", "ordered_pcgrad", "filtration_pcgrad", "adjacent_kl_pcgrad")
ESCALATION_MODES = ("escalation_v0",)
NESTED_OBJECTIVE_MODES = (
    WEIGHTED_LOSS_MODES + EXPERIMENTAL_KL_MODES + LOSS_ABLATION_MODES
    + EXPERIMENTAL_PCGRAD_MODES + ESCALATION_MODES
)
K4_LABELS = ("S", "M", "L", "XL")


@dataclass(frozen=True)
class NestedObjectiveConfig:
    mode: str = "weighted_ce"
    lambda_nested: float = 0.1
    task_weights: dict[str, float] | None = None
    sub_loss_alpha: float = 0.1
    sub_loss_min_alpha: float = 0.0
    kl_tau: float = 2.0
    kl_beta: float = 0.1


def nested_task_labels(K: int) -> list[str]:
    return list(K4_LABELS) if K == 4 else [f"k{i}" for i in range(1, K + 1)]


def parse_task_weights(value: str | None, labels: list[str]) -> dict[str, float] | None:
    if not value:
        return None
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if len(parts) != len(labels):
        raise ValueError(f"expected {len(labels)} task weights, got {len(parts)}")
    weights = {label: float(weight) for label, weight in zip(labels, parts)}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("nested task weights must sum to a positive value")
    return {label: weight / total for label, weight in weights.items()}


def nested_task_weights(
    K: int,
    lambda_nested: float,
    labels: list[str] | None = None,
    override: dict[str, float] | None = None,
) -> dict[str, float]:
    labels = labels or nested_task_labels(K)
    if override is not None:
        missing = set(labels) - set(override)
        if missing:
            raise ValueError(f"task weight override missing labels: {sorted(missing)}")
        return {label: float(override[label]) for label in labels}
    if K == 1:
        return {labels[0]: 1.0}
    if not (0.0 <= lambda_nested <= 1.0):
        raise ValueError(f"lambda_nested must be in [0, 1], got {lambda_nested}")
    weights = {label: lambda_nested / (K - 1) for label in labels}
    weights[labels[-1]] = 1.0 - lambda_nested
    return weights


def _labels_for_kfronts(model, kfronts: Iterable[int] | None = None):
    K = model.layout.K
    kfronts = list(range(1, K + 1)) if kfronts is None else list(kfronts)
    labels = nested_task_labels(K)
    return kfronts, {k: labels[k - 1] for k in kfronts}


def compute_nested_losses(model, idx, targets, kfronts: Iterable[int] | None = None):
    kfronts, label_by_k = _labels_for_kfronts(model, kfronts)
    hidden = model(idx, return_hidden=True)
    if hasattr(model, "losses_from_hidden"):
        loss_values = model.losses_from_hidden(hidden, targets, kfronts=kfronts)
        return {label_by_k[k]: loss_values[i] for i, k in enumerate(kfronts)}
    return {label_by_k[k]: model.loss_from_hidden(hidden, targets, kfront=k) for k in kfronts}


def compute_nested_logits(model, idx, kfronts: Iterable[int] | None = None):
    kfronts, label_by_k = _labels_for_kfronts(model, kfronts)
    hidden = model(idx, return_hidden=True)
    logits = {}
    for k in kfronts:
        logits[label_by_k[k]] = model.logits_from_hidden(hidden, kfront=k)
    return logits


def _weighted_ce_loss(losses: dict[str, torch.Tensor], weights: dict[str, float]):
    loss = None
    for label, task_loss in losses.items():
        term = weights[label] * task_loss
        loss = term if loss is None else loss + term
    return loss


def _warmdown_alpha(step: int, total_steps: int, start: float, end: float):
    if total_steps <= 0:
        return start
    progress = min(1.0, max(0.0, step / total_steps))
    return start + progress * (end - start)


def _fast_warmdown_alpha(step: int, total_steps: int, start: float, end: float):
    if total_steps <= 0:
        return start
    progress = min(1.0, max(0.0, 2.0 * step / total_steps))
    return start + progress * (end - start)


def _early_warmdown_alpha(step: int, total_steps: int, start: float, end: float):
    if total_steps <= 0:
        return start
    progress = min(1.0, max(0.0, 4.0 * step / total_steps))
    return start + progress * (end - start)


def _pulse_alpha(step: int, total_steps: int, peak: float, floor: float):
    if total_steps <= 0:
        return floor
    progress = min(1.0, max(0.0, step / total_steps))
    if progress < 0.10:
        return floor
    if progress < 0.20:
        return floor + ((progress - 0.10) / 0.10) * (peak - floor)
    if progress < 0.50:
        return peak
    if progress < 0.75:
        return peak + ((progress - 0.50) / 0.25) * (floor - peak)
    return floor


def _frontload_alpha(step: int, total_steps: int, peak: float, floor: float):
    if total_steps <= 0:
        return peak
    progress = min(1.0, max(0.0, step / total_steps))
    return peak if progress < 0.25 else floor


def _midload_alpha(step: int, total_steps: int, peak: float, floor: float):
    if total_steps <= 0:
        return floor
    progress = min(1.0, max(0.0, step / total_steps))
    return peak if 0.25 <= progress < 0.50 else floor


def _late_ramp_alpha(step: int, total_steps: int, peak: float, floor: float):
    if total_steps <= 0:
        return floor
    progress = min(1.0, max(0.0, step / total_steps))
    if progress < 0.40:
        return floor
    if progress < 0.80:
        return floor + ((progress - 0.40) / 0.40) * (peak - floor)
    return peak


def _pcgrad_aux_norm_cap(mode: str) -> float | None:
    if "_cap025" in mode:
        return 0.25
    if "_cap050" in mode:
        return 0.50
    return None


def _big_ce_weight(mode: str) -> float:
    if "_cew4" in mode:
        return 4.0
    if "_cew2" in mode:
        return 2.0
    return 1.0


def _adjacent_kl(student_logits, teacher_logits, targets, tau: float):
    student = F.log_softmax(student_logits / tau, dim=-1)
    teacher = F.softmax(teacher_logits.detach() / tau, dim=-1)
    kl_by_token = F.kl_div(student, teacher, reduction="none").sum(dim=-1) * (tau * tau)
    valid = targets != -1
    if valid.any():
        return kl_by_token[valid].mean()
    return kl_by_token.mean()


def token_divergence(logits_p, logits_q, chunk_size: int = 256, compute_dtype: torch.dtype = torch.float32):
    """Exact tokenwise forward KL KL(p || q), chunked over sequence length."""
    assert logits_p.shape == logits_q.shape
    B, T, _ = logits_p.shape
    if chunk_size <= 0:
        chunk_size = T
    chunks = []
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        logp = F.log_softmax(logits_p[:, start:end, :].to(dtype=compute_dtype), dim=-1)
        logq = F.log_softmax(logits_q[:, start:end, :].to(dtype=compute_dtype), dim=-1)
        p = logp.exp()
        chunks.append((p * (logp - logq)).sum(dim=-1).float().clamp_min(0.0))
    return torch.cat(chunks, dim=1).reshape(B, T)


def _valid_mean(values, valid):
    valid_f = valid.to(dtype=values.dtype)
    denom = valid_f.sum().clamp_min(1.0)
    return (values * valid_f).sum() / denom


def _unwrap_model(model):
    base = model
    seen = set()
    while True:
        if id(base) in seen:
            return base
        seen.add(id(base))
        if hasattr(base, "module"):
            base = base.module
            continue
        if hasattr(base, "_orig_mod"):
            base = base._orig_mod
            continue
        return base


def _distributed_mean_scalar(value: torch.Tensor):
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
        value /= dist.get_world_size()
    return value


def _distributed_gather_flat(values: torch.Tensor):
    if not (dist.is_available() and dist.is_initialized()):
        return values
    world_size = dist.get_world_size()
    local_count = torch.tensor([values.numel()], device=values.device, dtype=torch.long)
    counts_t = [torch.zeros_like(local_count) for _ in range(world_size)]
    dist.all_gather(counts_t, local_count)
    counts = [int(count.item()) for count in counts_t]
    max_count = max(counts)
    if max_count == 0:
        return values.new_empty((0,), dtype=values.dtype)
    padded = values.new_zeros((max_count,))
    if values.numel() > 0:
        padded[:values.numel()] = values
    gathered = [values.new_empty((max_count,)) for _ in range(world_size)]
    dist.all_gather(gathered, padded)
    return torch.cat([chunk[:count] for chunk, count in zip(gathered, counts) if count > 0], dim=0)


def _batch_pass_rate(d_values: torch.Tensor, lam: torch.Tensor):
    if d_values.numel() == 0:
        return torch.zeros((), device=lam.device, dtype=torch.float32)
    return (d_values < lam).float().mean()


def _safe_quantile(values: torch.Tensor, q: float):
    q = max(0.0, min(1.0, float(q)))
    if values.numel() == 0:
        return torch.ones((), device=values.device, dtype=torch.float32)
    return torch.quantile(values.float(), q)


def _otsu_log_threshold(values: torch.Tensor, n_bins: int):
    if values.numel() == 0:
        return torch.zeros((), device=values.device, dtype=torch.float32)
    x = torch.log(values.float().clamp_min(0.0) + 1e-8)
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return torch.zeros((), device=values.device, dtype=torch.float32)
    x_min = x.min()
    x_max = x.max()
    if not bool(torch.isfinite(x_min).item() and torch.isfinite(x_max).item()) or float((x_max - x_min).item()) < 1e-7:
        return x.median()
    n_bins = max(2, int(n_bins))
    hist = torch.histc(x, bins=n_bins, min=float(x_min.item()), max=float(x_max.item())).float()
    total = hist.sum()
    if float(total.item()) <= 1.0:
        return x.median()
    bin_width = (x_max - x_min) / n_bins
    centers = x_min + (torch.arange(n_bins, device=x.device, dtype=torch.float32) + 0.5) * bin_width
    cum_count = torch.cumsum(hist, dim=0)
    cum_sum = torch.cumsum(hist * centers, dim=0)
    rest_count = total - cum_count
    rest_sum = cum_sum[-1] - cum_sum
    valid = (cum_count > 0) & (rest_count > 0)
    mean_left = cum_sum / cum_count.clamp_min(1.0)
    mean_right = rest_sum / rest_count.clamp_min(1.0)
    between = cum_count * rest_count * (mean_left - mean_right).square()
    between = torch.where(valid, between, torch.full_like(between, -1.0))
    split_idx = torch.argmax(between)
    return x_min + (split_idx.float() + 1.0) * bin_width


def _clamp_lam_to_pass_rate(d_values: torch.Tensor, lam: torch.Tensor, pass_rate_min: float, pass_rate_max: float):
    pass_rate = _batch_pass_rate(d_values, lam)
    clamped_low = torch.zeros((), device=d_values.device, dtype=torch.float32)
    clamped_high = torch.zeros_like(clamped_low)
    if d_values.numel() == 0:
        return lam.float(), pass_rate, clamped_low, clamped_high
    if float(pass_rate.item()) < pass_rate_min:
        lam = _safe_quantile(d_values, pass_rate_min)
        pass_rate = _batch_pass_rate(d_values, lam)
        clamped_low.fill_(1.0)
    elif float(pass_rate.item()) > pass_rate_max:
        lam = _safe_quantile(d_values, pass_rate_max)
        pass_rate = _batch_pass_rate(d_values, lam)
        clamped_high.fill_(1.0)
    return lam.float(), pass_rate, clamped_low, clamped_high


def _log_hist_valley_metrics(d_values: torch.Tensor, lam: torch.Tensor, n_bins: int):
    zero = torch.zeros((), device=lam.device, dtype=torch.float32)
    if d_values.numel() == 0 or float(lam.detach().float().item()) <= 0.0:
        return {
            "lam_valley_depth": zero,
            "lam_valley_density": zero,
            "lam_left_peak_density": zero,
            "lam_right_peak_density": zero,
        }
    x = torch.log(d_values.float().clamp_min(0.0) + 1e-8)
    x = x[torch.isfinite(x)]
    if x.numel() < 2:
        return {
            "lam_valley_depth": zero,
            "lam_valley_density": zero,
            "lam_left_peak_density": zero,
            "lam_right_peak_density": zero,
        }
    x_min = x.min()
    x_max = x.max()
    if float((x_max - x_min).item()) < 1e-7:
        one = torch.ones((), device=lam.device, dtype=torch.float32)
        return {
            "lam_valley_depth": one,
            "lam_valley_density": one,
            "lam_left_peak_density": one,
            "lam_right_peak_density": one,
        }
    n_bins = max(2, int(n_bins))
    hist = torch.histc(x, bins=n_bins, min=float(x_min.item()), max=float(x_max.item())).float()
    total = hist.sum().clamp_min(1.0)
    hist = hist / total
    lam_x = torch.log(lam.detach().float().to(device=x.device).clamp_min(1e-8))
    pos = ((lam_x - x_min) / (x_max - x_min) * n_bins).floor().long()
    idx = int(pos.clamp(0, n_bins - 1).item())
    valley = hist[idx]
    left_peak = hist[:idx + 1].max()
    right_peak = hist[idx:].max()
    peak_ref = torch.minimum(left_peak, right_peak).clamp_min(1.0 / total)
    return {
        "lam_valley_depth": (valley / peak_ref).to(device=lam.device, dtype=torch.float32),
        "lam_valley_density": valley.to(device=lam.device, dtype=torch.float32),
        "lam_left_peak_density": left_peak.to(device=lam.device, dtype=torch.float32),
        "lam_right_peak_density": right_peak.to(device=lam.device, dtype=torch.float32),
    }


@torch.no_grad()
def _adaptive_escalation_lam(model, hidden, valid, small_kfront: int, chunk_size: int,
                             lam_mode: str, rho_target: float, ema_momentum: float,
                             otsu_bins: int, pass_rate_min: float, pass_rate_max: float):
    d_chunks = []
    T = valid.size(1)
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        valid_chunk = valid[:, start:end]
        if not bool(valid_chunk.any().item()):
            continue
        logits_big, logits_small = model.split_logits_from_hidden(
            hidden[:, start:end, :],
            small_kfront=small_kfront,
        )
        d = token_divergence(logits_big.detach(), logits_small.detach(), chunk_size=chunk_size)
        d_chunks.append(d[valid_chunk].float().detach())
        del logits_big, logits_small, d

    base = _unwrap_model(model)
    lam_tensor = getattr(base, "escalation_lam", None)
    if d_chunks:
        d_values = _distributed_gather_flat(torch.cat(d_chunks).float())
    else:
        d_values = hidden.new_empty((0,), dtype=torch.float32)

    metrics = {
        "lam_otsu": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_otsu_pass_rate": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_batch_pass_rate": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_pass_rate": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_clamped_low": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_clamped_high": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_ema_clamped_low": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_ema_clamped_high": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_clamped": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "lam_mode_otsu_log": torch.tensor(1.0 if lam_mode == "otsu_log" else 0.0, device=hidden.device),
    }

    if d_values.numel() > 0 and lam_mode == "otsu_log":
        otsu_x = _otsu_log_threshold(d_values, otsu_bins)
        lam_candidate = torch.exp(otsu_x).float()
        metrics["lam_otsu"] = lam_candidate.to(device=hidden.device, dtype=torch.float32)
        metrics["lam_otsu_pass_rate"] = _batch_pass_rate(d_values, lam_candidate).to(device=hidden.device)
        lam_batch, batch_pass, clamped_low, clamped_high = _clamp_lam_to_pass_rate(
            d_values,
            lam_candidate,
            pass_rate_min,
            pass_rate_max,
        )
        metrics["lam_clamped_low"] = clamped_low.to(device=hidden.device)
        metrics["lam_clamped_high"] = clamped_high.to(device=hidden.device)
    elif d_values.numel() > 0:
        rho = 0.15 if rho_target is None else float(rho_target)
        q = max(0.0, min(1.0, 1.0 - rho))
        lam_batch = _safe_quantile(d_values, q)
        batch_pass = _batch_pass_rate(d_values, lam_batch)
        metrics["lam_otsu"] = lam_batch.to(device=hidden.device, dtype=torch.float32)
        metrics["lam_otsu_pass_rate"] = batch_pass.to(device=hidden.device)
    elif lam_tensor is not None and bool(torch.isfinite(lam_tensor.detach()).item()):
        lam_batch = lam_tensor.detach().float().to(device=hidden.device)
        batch_pass = torch.zeros((), device=hidden.device, dtype=torch.float32)
    else:
        lam_batch = torch.ones((), device=hidden.device, dtype=torch.float32)
        batch_pass = torch.zeros((), device=hidden.device, dtype=torch.float32)
    metrics["lam_batch_pass_rate"] = batch_pass.to(device=hidden.device, dtype=torch.float32)

    if lam_tensor is None:
        return float(lam_batch.item()), lam_batch.detach(), metrics

    lam_batch_for_buffer = lam_batch.to(device=lam_tensor.device, dtype=lam_tensor.dtype)
    current = float(lam_tensor.detach().float().item())
    if not torch.isfinite(lam_tensor.detach()).item() or current <= 0:
        lam_tensor.copy_(lam_batch_for_buffer)
    else:
        lam_tensor.mul_(float(ema_momentum)).add_(lam_batch_for_buffer, alpha=1.0 - float(ema_momentum))

    lam_train = lam_tensor.detach().float().to(device=hidden.device)
    if lam_mode == "quantile" and d_values.numel() > 0:
        lam_train = lam_batch.detach().float().to(device=hidden.device)
    elif d_values.numel() > 0:
        lam_train, pass_rate, ema_low, ema_high = _clamp_lam_to_pass_rate(
            d_values,
            lam_train,
            pass_rate_min,
            pass_rate_max,
        )
        metrics["lam_ema_clamped_low"] = ema_low.to(device=hidden.device)
        metrics["lam_ema_clamped_high"] = ema_high.to(device=hidden.device)
        if float((ema_low + ema_high).item()) > 0.0:
            lam_tensor.copy_(lam_train.to(device=lam_tensor.device, dtype=lam_tensor.dtype))
    metrics["lam_pass_rate"] = _batch_pass_rate(d_values, lam_train).to(device=hidden.device, dtype=torch.float32)
    metrics["lam_clamped"] = torch.clamp(
        metrics["lam_clamped_low"] + metrics["lam_clamped_high"]
        + metrics["lam_ema_clamped_low"] + metrics["lam_ema_clamped_high"],
        max=1.0,
    )
    metrics.update(_log_hist_valley_metrics(d_values, lam_train, otsu_bins))
    return float(lam_train.item()), lam_batch.detach(), metrics


def _kl_cdf_metrics(valid_d):
    thresholds = (
        ("0p01", 0.01),
        ("0p03", 0.03),
        ("0p1", 0.1),
        ("0p3", 0.3),
        ("1", 1.0),
        ("3", 3.0),
        ("10", 10.0),
    )
    return {f"d_frac_lt_{label}": (valid_d < threshold).float().mean() for label, threshold in thresholds}


def _d_over_lam_distribution_metrics(valid_d: torch.Tensor, lam: float):
    ratio = valid_d.float() / max(lam, 1e-12)
    metrics = {
        "d_over_lam_frac_lt_0p01": (ratio < 0.01).float().mean(),
        "d_over_lam_frac_0p01_0p1": ((ratio >= 0.01) & (ratio < 0.1)).float().mean(),
        "d_over_lam_frac_0p1_1": ((ratio >= 0.1) & (ratio < 1.0)).float().mean(),
        "d_over_lam_frac_1_10": ((ratio >= 1.0) & (ratio <= 10.0)).float().mean(),
        "d_over_lam_frac_gt_10": (ratio > 10.0).float().mean(),
    }
    quantiles = torch.tensor([0.1, 0.5, 0.9], device=ratio.device, dtype=torch.float32)
    q10, q50, q90 = torch.quantile(ratio.float(), quantiles)
    metrics["d_over_lam_p10"] = q10
    metrics["d_over_lam_p50"] = q50
    metrics["d_over_lam_p90"] = q90
    return metrics


def _pearson_bimodality_metrics(valid_d: torch.Tensor):
    x = torch.log(valid_d.float().clamp_min(0.0) + 1e-8)
    centered = x - x.mean()
    m2 = centered.square().mean()
    zero = torch.zeros((), device=valid_d.device, dtype=torch.float32)
    if valid_d.numel() < 4 or float(m2.item()) <= 1e-12:
        return {
            "logd_skewness": zero,
            "logd_kurtosis": zero,
            "logd_pearson_bimodality": zero,
        }
    m3 = centered.pow(3).mean()
    m4 = centered.pow(4).mean()
    skewness = m3 / m2.pow(1.5).clamp_min(1e-12)
    kurtosis = m4 / m2.square().clamp_min(1e-12)
    bc = (skewness.square() + 1.0) / kurtosis.clamp_min(1e-12)
    return {
        "logd_skewness": skewness.float(),
        "logd_kurtosis": kurtosis.float(),
        "logd_pearson_bimodality": bc.float(),
    }


def _logd_gmm_metrics(valid_d: torch.Tensor):
    zero = torch.zeros((), device=valid_d.device, dtype=torch.float32)
    one = torch.ones((), device=valid_d.device, dtype=torch.float32)
    if valid_d.numel() < 8:
        return {
            "logd_gmm_polarization": zero,
            "logd_gmm_weight_high": zero,
            "logd_gmm_posterior_ambiguity": one,
            "logd_gmm_overlap": one,
            "logd_gmm_mu_low": zero,
            "logd_gmm_mu_high": zero,
        }
    x = torch.log(valid_d.float().clamp_min(0.0) + 1e-8)
    x = x[torch.isfinite(x)]
    if x.numel() < 8:
        return {
            "logd_gmm_polarization": zero,
            "logd_gmm_weight_high": zero,
            "logd_gmm_posterior_ambiguity": one,
            "logd_gmm_overlap": one,
            "logd_gmm_mu_low": zero,
            "logd_gmm_mu_high": zero,
        }
    q = torch.tensor([0.25, 0.75], device=x.device, dtype=torch.float32)
    mu = torch.quantile(x, q)
    var0 = x.var(unbiased=False).clamp_min(1e-6)
    var = torch.stack([var0, var0])
    log_pi = x.new_full((2,), -0.6931471805599453)
    resp = x.new_full((x.numel(), 2), 0.5)
    log_2pi = x.new_tensor(1.8378770664093453)
    for _ in range(8):
        log_prob = -0.5 * ((x[:, None] - mu[None, :]).square() / var[None, :]
                           + var.log()[None, :] + log_2pi) + log_pi[None, :]
        resp = torch.softmax(log_prob, dim=1)
        nk = resp.sum(dim=0).clamp_min(1e-6)
        mu = (resp * x[:, None]).sum(dim=0) / nk
        var = (resp * (x[:, None] - mu[None, :]).square()).sum(dim=0) / nk
        var = var.clamp_min(1e-6)
        log_pi = (nk / nk.sum()).clamp_min(1e-6).log()
    order = torch.argsort(mu)
    low = order[0]
    high = order[1]
    mu_low = mu[low]
    mu_high = mu[high]
    var_low = var[low]
    var_high = var[high]
    weight_high = log_pi.exp()[high]
    pooled = (0.5 * (var_low + var_high)).sqrt().clamp_min(1e-6)
    separation = (mu_high - mu_low) / pooled
    ambiguity = torch.minimum(resp[:, low], resp[:, high]).mean()
    overlap = torch.sqrt((2.0 * var_low.sqrt() * var_high.sqrt()) / (var_low + var_high).clamp_min(1e-12))
    overlap = overlap * torch.exp(-(mu_high - mu_low).square() / (4.0 * (var_low + var_high).clamp_min(1e-12)))
    return {
        "logd_gmm_polarization": separation.float(),
        "logd_gmm_weight_high": weight_high.float(),
        "logd_gmm_posterior_ambiguity": ambiguity.float(),
        "logd_gmm_overlap": overlap.clamp(0.0, 1.0).float(),
        "logd_gmm_mu_low": mu_low.float(),
        "logd_gmm_mu_high": mu_high.float(),
    }


def _van_der_eijk_pattern_agreement(pattern: torch.Tensor):
    K = pattern.numel()
    zero = torch.zeros((), device=pattern.device, dtype=torch.float32)
    if K < 3:
        return zero
    p = pattern.float()
    TU = zero.clone()
    TDU = zero.clone()
    for j in range(1, K - 1):
        left = p[:j]
        right = p[j + 1:]
        left_ones = left.sum()
        right_ones = right.sum()
        left_zeros = left.numel() - left_ones
        right_zeros = right.numel() - right_ones
        if float(p[j].item()) > 0.5:
            TU = TU + left_ones * right_zeros + left_zeros * right_ones
        else:
            TDU = TDU + left_ones * right_ones
    denom = (K - 2) * (TU + TDU)
    if float(denom.item()) <= 0.0:
        U = zero
    else:
        U = ((K - 2) * TU - (K - 1) * TDU) / denom
    S = p.sum()
    A = U * (1.0 - (S - 1.0) / max(K - 1, 1))
    if float(S.item()) == 1.0:
        A = torch.ones((), device=pattern.device, dtype=torch.float32)
    return A.float()


def _van_der_eijk_metrics(valid_d: torch.Tensor, lam: float, n_bins: int = 31):
    zero = torch.zeros((), device=valid_d.device, dtype=torch.float32)
    if valid_d.numel() == 0 or lam <= 0.0:
        return {
            "logd_van_der_eijk_a": zero,
            "logd_van_der_eijk_polarization": zero,
        }
    x = torch.log(valid_d.float().clamp_min(0.0) / max(lam, 1e-12) + 1e-8)
    x = x.clamp(-6.0, 6.0)
    hist = torch.histc(x, bins=int(n_bins), min=-6.0, max=6.0).float()
    total = hist.sum().clamp_min(1.0)
    remainder = hist
    agreement = zero.clone()
    for _ in range(int(n_bins)):
        pattern = (remainder > 0).float()
        if float(pattern.max().item()) <= 0.0:
            break
        layer_agreement = _van_der_eijk_pattern_agreement(pattern)
        nonzero = remainder[remainder > 0]
        if nonzero.numel() == 0:
            break
        layer_height = nonzero.min()
        layer = pattern * layer_height
        agreement = agreement + (layer.sum() / total) * layer_agreement
        remainder = (remainder - layer).clamp_min(0.0)
    return {
        "logd_van_der_eijk_a": agreement.float(),
        "logd_van_der_eijk_polarization": ((1.0 - agreement) * 0.5).float(),
    }


def _pearson_corr(x: torch.Tensor, y: torch.Tensor):
    if x.numel() < 2:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    x = x.float()
    y = y.float()
    x = x - x.mean()
    y = y - y.mean()
    denom = x.square().sum().sqrt() * y.square().sum().sqrt()
    return (x * y).sum() / denom.clamp_min(1e-12)


def _spearman_corr(x: torch.Tensor, y: torch.Tensor):
    if x.numel() < 2:
        return torch.zeros((), device=x.device, dtype=torch.float32)
    rx = torch.argsort(torch.argsort(x.float())).float()
    ry = torch.argsort(torch.argsort(y.float())).float()
    return _pearson_corr(rx, ry)


def _escalation_metrics(d, d_hat, valid, lam: float, components: dict[str, torch.Tensor] | None = None):
    with torch.no_grad():
        valid_d = d[valid]
        valid_d_hat = d_hat[valid]
        if valid_d.numel() == 0:
            zero = torch.zeros((), device=d.device, dtype=torch.float32)
            empty = {
                "oracle_escalation_rate": zero,
                "router_escalation_rate": zero,
                "middle_mass": zero,
                "d_mean": zero,
                "d_median": zero,
                "d_over_lam_mean": zero,
                "router_mae": zero,
                "router_spearman": zero,
                "router_pearson": zero,
                "d_frac_lt_0p01": zero,
                "d_frac_lt_0p03": zero,
                "d_frac_lt_0p1": zero,
                "d_frac_lt_0p3": zero,
                "d_frac_lt_1": zero,
                "d_frac_lt_3": zero,
                "d_frac_lt_10": zero,
                "d_over_lam_frac_lt_0p01": zero,
                "d_over_lam_frac_0p01_0p1": zero,
                "d_over_lam_frac_0p1_1": zero,
                "d_over_lam_frac_1_10": zero,
                "d_over_lam_frac_gt_10": zero,
                "d_over_lam_p10": zero,
                "d_over_lam_p50": zero,
                "d_over_lam_p90": zero,
            }
            for name in ("mean_term", "uncertainty_term", "residual"):
                empty[f"router_{name}_mean"] = zero
                empty[f"router_{name}_corr"] = zero
            return empty
        metrics = {
            "oracle_escalation_rate": (valid_d >= lam).float().mean(),
            "router_escalation_rate": (valid_d_hat > lam).float().mean(),
            "middle_mass": ((valid_d >= 0.1 * lam) & (valid_d <= 10.0 * lam)).float().mean(),
            "d_mean": valid_d.float().mean(),
            "d_median": valid_d.float().median(),
            "d_over_lam_mean": (valid_d.float() / max(lam, 1e-12)).mean(),
            "router_mae": (valid_d_hat.float() - valid_d.float()).abs().mean(),
            "router_spearman": _spearman_corr(valid_d_hat, valid_d),
            "router_pearson": _pearson_corr(valid_d_hat, valid_d),
        }
        if components is not None:
            for name in ("mean_term", "uncertainty_term", "residual"):
                value = components.get(name)
                if value is None:
                    continue
                valid_value = value[valid].float()
                metrics[f"router_{name}_mean"] = valid_value.mean()
                metrics[f"router_{name}_corr"] = _pearson_corr(valid_value, valid_d.float())
        metrics.update(_kl_cdf_metrics(valid_d.float()))
        metrics.update(_d_over_lam_distribution_metrics(valid_d.float(), lam))
        return metrics


def _router_kl_metrics(d, d_hat, valid, components: dict[str, torch.Tensor] | None = None,
                       include_rank: bool = False):
    with torch.no_grad():
        valid_d = d[valid]
        valid_d_hat = d_hat[valid]
        if valid_d.numel() == 0:
            zero = torch.zeros((), device=d.device, dtype=torch.float32)
            empty = {
                "small_kl_mean": zero,
                "small_kl_median": zero,
                "router_mae": zero,
                "router_spearman": zero,
                "router_pearson": zero,
                "router_bias": zero,
                "router_dhat_mean": zero,
                "router_dhat_median": zero,
                "d_frac_lt_0p01": zero,
                "d_frac_lt_0p03": zero,
                "d_frac_lt_0p1": zero,
                "d_frac_lt_0p3": zero,
                "d_frac_lt_1": zero,
                "d_frac_lt_3": zero,
                "d_frac_lt_10": zero,
            }
            for name in ("mean_term", "uncertainty_term", "residual"):
                empty[f"router_{name}_mean"] = zero
                empty[f"router_{name}_corr"] = zero
            return empty
        metrics = {
            "small_kl_mean": valid_d.float().mean(),
            "small_kl_median": valid_d.float().median(),
            "router_mae": (valid_d_hat.float() - valid_d.float()).abs().mean(),
            "router_spearman": _spearman_corr(valid_d_hat, valid_d) if include_rank else valid_d.new_zeros(()),
            "router_pearson": _pearson_corr(valid_d_hat, valid_d),
            "router_bias": (valid_d_hat.float() - valid_d.float()).mean(),
            "router_dhat_mean": valid_d_hat.float().mean(),
            "router_dhat_median": valid_d_hat.float().median(),
        }
        if components is not None:
            for name in ("mean_term", "uncertainty_term", "residual"):
                value = components.get(name)
                if value is None:
                    continue
                valid_value = value[valid].float()
                metrics[f"router_{name}_mean"] = valid_value.mean()
                metrics[f"router_{name}_corr"] = _pearson_corr(valid_value, valid_d.float())
        metrics.update(_kl_cdf_metrics(valid_d.float()))
        return metrics


def _escalation_v0_none_bf16_backward(model, idx, targets, alpha: float, beta: float,
                                      small_kfront: int, chunk_size: int, loss_scale: float,
                                      router_gamma_m: float = 1.0, router_gamma_v: float = 0.1,
                                      pcgrad_protect_big: bool = False):
    hidden = model(idx, return_hidden=True)
    base = _unwrap_model(model)
    labels = nested_task_labels(base.layout.K)
    valid = targets != -1
    zero = torch.zeros((), device=hidden.device, dtype=torch.float32)
    if not bool(valid.any().item()):
        logits_big = model.logits_from_hidden(hidden, kfront=base.layout.K)
        loss = F.cross_entropy(
            logits_big.reshape(-1, logits_big.size(-1)),
            targets.reshape(-1),
            ignore_index=-1,
            reduction="mean",
        )
        (loss * loss_scale).backward()
        return loss.detach(), {
            labels[-1]: loss.detach(),
            "big_ce": loss.detach(),
            "small_kl": zero,
            "distill": zero,
            "router_total": zero,
            "router_scalar": zero,
            "router_mean": zero,
            "router_var": zero,
        }, {"lam_mode_none": torch.ones_like(zero)}

    router_pred = model.router_predictions_from_hidden(hidden, small_kfront=small_kfront)
    small_n = base.layout.dim_for(small_kfront)
    full_n = base.layout.dim_for(base.layout.K)
    suffix_dim = full_n - small_n
    router_dtype = hidden.dtype if hidden.is_cuda else torch.float32
    suffix_weight = base.lm_head.weight[:base.config.vocab_size, small_n:full_n].detach().to(dtype=router_dtype)
    suffix_weight_sq = suffix_weight.square()
    denom = valid.to(dtype=torch.float32).sum().clamp_min(1.0)
    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    ce_total = torch.zeros_like(total_loss)
    distill_total = torch.zeros_like(total_loss)
    router_total = torch.zeros_like(total_loss)
    router_scalar_total = torch.zeros_like(total_loss)
    router_mean_total = torch.zeros_like(total_loss)
    router_var_total = torch.zeros_like(total_loss)
    pcgrad_conflicts = torch.zeros_like(total_loss)
    pcgrad_chunks = torch.zeros_like(total_loss)
    pcgrad_cos_total = torch.zeros_like(total_loss)
    pcgrad_coeff_total = torch.zeros_like(total_loss)
    d_chunks = []
    d_hat_chunks = []
    component_chunks = {"mean_term": [], "uncertainty_term": [], "residual": []}
    valid_chunks = []
    params = [p for p in model.parameters() if p.requires_grad] if pcgrad_protect_big else None

    T = targets.size(1)
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        h_chunk = hidden[:, start:end, :]
        y_chunk = targets[:, start:end]
        valid_chunk = valid[:, start:end]
        logits_big, logits_small = model.split_logits_from_hidden(
            h_chunk,
            small_kfront=small_kfront,
            float_logits=False,
        )
        ce_sum = F.cross_entropy(
            logits_big.reshape(-1, logits_big.size(-1)),
            y_chunk.reshape(-1),
            ignore_index=-1,
            reduction="sum",
        )
        d = token_divergence(
            logits_big.detach(),
            logits_small,
            chunk_size=chunk_size,
            compute_dtype=router_dtype,
        )
        valid_f = valid_chunk.to(dtype=torch.float32)
        distill_sum = (d * valid_f).sum()
        pred_chunk = {
            "m_hat": router_pred["m_hat"][:, start:end, :],
            "v_hat": router_pred["v_hat"][:, start:end, :],
            "c": router_pred["c"][:, start:end],
        }
        router_components = model.assemble_router_score(
            pred_chunk,
            logits_small,
            small_kfront=small_kfront,
            suffix_weight=suffix_weight,
            suffix_weight_sq=suffix_weight_sq,
            compute_dtype=router_dtype,
        )
        d_hat = router_components["d_hat"]
        scalar_loss = ((d_hat.float() - d.detach()).square() * valid_f).sum() / denom
        h_e = h_chunk[..., small_n:full_n].detach().float()
        mean_loss = (
            (pred_chunk["m_hat"].float() - h_e).square() * valid_f.unsqueeze(-1)
        ).sum() / (denom * max(1, suffix_dim))
        r2_target = (h_e - pred_chunk["m_hat"].detach().float()).square()
        var_loss = (
            (pred_chunk["v_hat"].float() - r2_target).square() * valid_f.unsqueeze(-1)
        ).sum() / (denom * max(1, suffix_dim))
        router_loss = scalar_loss + float(router_gamma_m) * mean_loss + float(router_gamma_v) * var_loss
        ce_loss = ce_sum.float() / denom
        distill_loss = float(alpha) * distill_sum.float() / denom
        router_weighted_loss = float(beta) * router_loss
        chunk_loss = ce_loss + distill_loss + router_weighted_loss
        retain_graph = end < T
        if pcgrad_protect_big:
            ce_grads = torch.autograd.grad(
                ce_loss * loss_scale,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            ce_grads = [None if g is None else g.detach() for g in ce_grads]
            aux_grads = torch.autograd.grad(
                distill_loss * loss_scale,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            aux_grads = [None if g is None else g.detach() for g in aux_grads]
            with torch.no_grad():
                dot = _dot(aux_grads, ce_grads)
                ce_norm_sq = _dot(ce_grads, ce_grads).clamp_min(1e-12)
                aux_norm_sq = _dot(aux_grads, aux_grads).clamp_min(1e-12)
                pcgrad_chunks += 1.0
                pcgrad_cos_total += dot / (ce_norm_sq.sqrt() * aux_norm_sq.sqrt()).clamp_min(1e-12)
                if float(dot.item()) < 0.0:
                    pcgrad_conflicts += 1.0
                    pcgrad_coeff_total += (-dot / ce_norm_sq).detach()
            aux_grads = _project_conflicts(aux_grads, [ce_grads])
            total_grads = _add_scaled(ce_grads, aux_grads, 1.0)
            _set_grads(params, total_grads)
            del ce_grads, aux_grads, total_grads
            (router_weighted_loss * loss_scale).backward(retain_graph=retain_graph)
        else:
            (chunk_loss * loss_scale).backward(retain_graph=retain_graph)
        with torch.no_grad():
            total_loss += chunk_loss.detach()
            ce_total += ce_sum.detach().float() / denom
            distill_total += distill_sum.detach().float() / denom
            router_total += router_loss.detach()
            router_scalar_total += scalar_loss.detach()
            router_mean_total += mean_loss.detach()
            router_var_total += var_loss.detach()
            d_chunks.append(d.detach())
            d_hat_chunks.append(d_hat.detach())
            for name in component_chunks:
                component_chunks[name].append(router_components[name].detach())
            valid_chunks.append(valid_chunk.detach())
        del logits_big, logits_small, d, router_components

    d_all = torch.cat(d_chunks, dim=1)
    d_hat_all = torch.cat(d_hat_chunks, dim=1)
    valid_all = torch.cat(valid_chunks, dim=1)
    components_all = {name: torch.cat(chunks, dim=1) for name, chunks in component_chunks.items()}
    metrics = _router_kl_metrics(d_all, d_hat_all, valid_all, components=components_all)
    metrics["lam_mode_none"] = torch.ones((), device=hidden.device, dtype=torch.float32)
    metrics["bf16_router_train"] = torch.tensor(
        1.0 if router_dtype == torch.bfloat16 else 0.0,
        device=hidden.device,
        dtype=torch.float32,
    )
    metrics["pcgrad_protect_big"] = torch.tensor(
        1.0 if pcgrad_protect_big else 0.0,
        device=hidden.device,
        dtype=torch.float32,
    )
    metrics["pcgrad_router_excluded"] = torch.tensor(
        1.0 if pcgrad_protect_big else 0.0,
        device=hidden.device,
        dtype=torch.float32,
    )
    if pcgrad_protect_big:
        chunks = pcgrad_chunks.clamp_min(1.0)
        conflicts = pcgrad_conflicts.clamp_min(1.0)
        metrics["pcgrad_conflict_rate"] = (pcgrad_conflicts / chunks).detach()
        metrics["pcgrad_mean_cosine"] = (pcgrad_cos_total / chunks).detach()
        metrics["pcgrad_mean_projection_coeff"] = (pcgrad_coeff_total / conflicts).detach()
    return total_loss.detach(), {
        labels[-1]: ce_total.detach(),
        "big_ce": ce_total.detach(),
        "small_kl": distill_total.detach(),
        "distill": distill_total.detach(),
        "router_total": router_total.detach(),
        "router_scalar": router_scalar_total.detach(),
        "router_mean": router_mean_total.detach(),
        "router_var": router_var_total.detach(),
    }, metrics


def _escalation_v0_backward(model, idx, targets, lam: float, alpha: float, beta: float,
                            small_kfront: int, chunk_size: int, loss_scale: float,
                            lam_mode: str = "quantile", rho_target: float | None = None,
                            ema_momentum: float = 0.99, otsu_bins: int = 256,
                            pass_rate_min: float = 0.5, pass_rate_max: float = 0.98,
                            router_gamma_m: float = 1.0, router_gamma_v: float = 0.1):
    hidden = model(idx, return_hidden=True)
    valid = targets != -1
    lam_batch = None
    lam_ema = lam
    lam_stats = {}
    no_lam = lam_mode == "none"
    if lam_mode not in ("fixed", "none"):
        lam, lam_batch, lam_stats = _adaptive_escalation_lam(
            model,
            hidden,
            valid,
            small_kfront=small_kfront,
            chunk_size=chunk_size,
            lam_mode=lam_mode,
            rho_target=rho_target,
            ema_momentum=ema_momentum,
            otsu_bins=otsu_bins,
            pass_rate_min=pass_rate_min,
            pass_rate_max=pass_rate_max,
        )
        lam_ema = float(getattr(_unwrap_model(model), "escalation_lam", lam_batch).detach().float().item())
    router_pred = model.router_predictions_from_hidden(hidden, small_kfront=small_kfront)
    base = _unwrap_model(model)
    small_n = base.layout.dim_for(small_kfront)
    full_n = base.layout.dim_for(base.layout.K)
    suffix_dim = full_n - small_n
    suffix_weight = base.lm_head.weight[:base.config.vocab_size, small_n:full_n].detach().float()
    suffix_weight_sq = suffix_weight.square()
    denom = valid.to(dtype=torch.float32).sum().clamp_min(1.0)
    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    ce_total = torch.zeros_like(total_loss)
    distill_total = torch.zeros_like(total_loss)
    router_total = torch.zeros_like(total_loss)
    router_scalar_total = torch.zeros_like(total_loss)
    router_mean_total = torch.zeros_like(total_loss)
    router_var_total = torch.zeros_like(total_loss)
    d_chunks = []
    d_hat_chunks = []
    component_chunks = {"mean_term": [], "uncertainty_term": [], "residual": []}
    valid_chunks = []

    T = targets.size(1)
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        h_chunk = hidden[:, start:end, :]
        y_chunk = targets[:, start:end]
        valid_chunk = valid[:, start:end]
        logits_big, logits_small = model.split_logits_from_hidden(h_chunk, small_kfront=small_kfront)
        ce_sum = F.cross_entropy(
            logits_big.reshape(-1, logits_big.size(-1)),
            y_chunk.reshape(-1),
            ignore_index=-1,
            reduction="sum",
        )
        d = token_divergence(logits_big.detach(), logits_small, chunk_size=chunk_size)
        valid_f_for_kl = valid_chunk.to(dtype=d.dtype)
        if no_lam:
            distill_sum = (d * valid_f_for_kl).sum()
        else:
            mask = (d.detach() < lam).to(dtype=d.dtype) * valid_f_for_kl
            distill_sum = (mask * d).sum()
        pred_chunk = {
            "m_hat": router_pred["m_hat"][:, start:end, :],
            "v_hat": router_pred["v_hat"][:, start:end, :],
            "c": router_pred["c"][:, start:end],
        }
        router_components = model.assemble_router_score(
            pred_chunk,
            logits_small,
            small_kfront=small_kfront,
            suffix_weight=suffix_weight,
            suffix_weight_sq=suffix_weight_sq,
        )
        d_hat = router_components["d_hat"]
        valid_f = valid_chunk.to(dtype=d_hat.dtype)
        scalar_loss = ((d_hat - d.detach()).square() * valid_f).sum() / denom
        h_e = h_chunk[..., small_n:full_n].detach().float()
        mean_loss = (
            (pred_chunk["m_hat"].float() - h_e).square() * valid_f.unsqueeze(-1)
        ).sum() / (denom * max(1, suffix_dim))
        r2_target = (h_e - pred_chunk["m_hat"].detach().float()).square()
        var_loss = (
            (pred_chunk["v_hat"].float() - r2_target).square() * valid_f.unsqueeze(-1)
        ).sum() / (denom * max(1, suffix_dim))
        router_loss = scalar_loss + float(router_gamma_m) * mean_loss + float(router_gamma_v) * var_loss
        chunk_loss = ce_sum.float() / denom + alpha * distill_sum.float() / denom + beta * router_loss
        retain_graph = end < T
        (chunk_loss * loss_scale).backward(retain_graph=retain_graph)

        with torch.no_grad():
            total_loss += chunk_loss.detach()
            ce_total += ce_sum.detach().float() / denom
            distill_total += distill_sum.detach().float() / denom
            router_total += router_loss.detach()
            router_scalar_total += scalar_loss.detach()
            router_mean_total += mean_loss.detach()
            router_var_total += var_loss.detach()
            d_chunks.append(d.detach())
            d_hat_chunks.append(d_hat.detach())
            for name in component_chunks:
                component_chunks[name].append(router_components[name].detach())
            valid_chunks.append(valid_chunk.detach())
        del logits_big, logits_small, d, router_components

    d_all = torch.cat(d_chunks, dim=1)
    d_hat_all = torch.cat(d_hat_chunks, dim=1)
    valid_all = torch.cat(valid_chunks, dim=1)
    components_all = {name: torch.cat(chunks, dim=1) for name, chunks in component_chunks.items()}
    if no_lam:
        metrics = _router_kl_metrics(d_all, d_hat_all, valid_all, components=components_all)
        metrics["lam_mode_none"] = torch.ones((), device=hidden.device, dtype=torch.float32)
    else:
        metrics = _escalation_metrics(d_all, d_hat_all, valid_all, lam, components=components_all)
        metrics["lam"] = torch.tensor(lam, device=hidden.device, dtype=torch.float32)
        metrics["lam_ema"] = torch.tensor(lam_ema, device=hidden.device, dtype=torch.float32)
    metrics["rho_target"] = torch.tensor(float(rho_target or 0.0), device=hidden.device, dtype=torch.float32)
    if lam_batch is not None:
        metrics["lam_batch"] = lam_batch.to(device=hidden.device, dtype=torch.float32)
    metrics.update(lam_stats)
    return total_loss.detach(), {
        "big_ce": ce_total.detach(),
        "small_kl": distill_total.detach(),
        "distill": distill_total.detach(),
        "router_total": router_total.detach(),
        "router_scalar": router_scalar_total.detach(),
        "router_mean": router_mean_total.detach(),
        "router_var": router_var_total.detach(),
    }, metrics


def _set_grads(params, grads):
    for p, g in zip(params, grads):
        if g is None:
            continue
        g = g.detach()
        if p.grad is None:
            p.grad = g
        else:
            p.grad.add_(g)


def _dot(grads_a, grads_b):
    total = None
    for ga, gb in zip(grads_a, grads_b):
        if ga is None or gb is None:
            continue
        term = torch.dot(ga.float().reshape(-1), gb.float().reshape(-1))
        total = term if total is None else total + term
    if total is None:
        device = next(g.device for g in grads_a if g is not None)
        return torch.zeros((), device=device)
    return total


def _add_scaled(dst, src, scale: float):
    out = []
    for a, b in zip(dst, src):
        if a is None and b is None:
            out.append(None)
        elif a is None:
            out.append(b.detach() * scale)
        elif b is None:
            out.append(a)
        else:
            out.append(a + b.detach() * scale)
    return out


def _project_conflicts(grads, refs):
    projected = list(grads)
    for ref in refs:
        dot = _dot(projected, ref)
        if dot.item() >= 0:
            continue
        denom = _dot(ref, ref).clamp_min(1e-12)
        projected = _add_scaled(projected, ref, float((-dot / denom).item()))
    return projected


def _pcgrad_backward(losses, weights, params, mode: str):
    labels = list(losses)
    if mode == "filtration_pcgrad":
        ref_label = labels[-1]
        ref_grads = torch.autograd.grad(losses[ref_label], params, retain_graph=True, allow_unused=True)
        ref_grads = [None if g is None else g.detach() * weights[ref_label] for g in ref_grads]
        total = list(ref_grads)
        aux_labels = labels[:-1]
        for i, label in enumerate(aux_labels):
            grads = torch.autograd.grad(losses[label], params, retain_graph=(i != len(aux_labels) - 1),
                                        allow_unused=True)
            grads = [None if g is None else g.detach() * weights[label] for g in grads]
            grads = _project_conflicts(grads, [ref_grads])
            total = _add_scaled(total, grads, 1.0)
            del grads
        _set_grads(params, total)
        return

    raw = []
    for label in labels:
        grads = torch.autograd.grad(losses[label], params, retain_graph=True, allow_unused=True)
        raw.append([None if g is None else g.detach() * weights[label] for g in grads])
    projected = []
    for i, grads in enumerate(raw):
        if mode == "symmetric_pcgrad":
            refs = [raw[j] for j in range(len(raw)) if j != i]
        elif mode == "ordered_pcgrad":
            refs = raw[i + 1:]
        elif mode == "filtration_pcgrad":
            refs = [raw[-1]]
        else:
            raise ValueError(f"unknown PCGrad mode: {mode}")
        projected.append(_project_conflicts(grads, refs))
    total = [None for _ in params]
    for grads in projected:
        total = _add_scaled(total, grads, 1.0)
    _set_grads(params, total)


def _cross_entropy_from_logits(logits, targets):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1),
                           ignore_index=-1, reduction="mean")


def _pcgrad_pair_stats(ce_grads, aux_grads):
    dot = _dot(aux_grads, ce_grads)
    ce_norm_sq = _dot(ce_grads, ce_grads).clamp_min(1e-12)
    aux_norm_sq = _dot(aux_grads, aux_grads).clamp_min(1e-12)
    conflict = dot < 0.0
    cosine = dot / (ce_norm_sq.sqrt() * aux_norm_sq.sqrt()).clamp_min(1e-12)
    coeff = torch.where(conflict, -dot / ce_norm_sq, torch.zeros_like(dot))
    return dot, ce_norm_sq, aux_norm_sq, conflict, cosine, coeff


def _cap_aux_grads(aux_grads, ce_norm_sq, cap: float | None):
    if cap is None:
        return aux_grads, None
    with torch.no_grad():
        aux_norm_after = _dot(aux_grads, aux_grads).clamp_min(1e-12).sqrt()
        max_aux_norm = ce_norm_sq.sqrt() * float(cap)
        if float(aux_norm_after.item()) <= float(max_aux_norm.item()):
            return aux_grads, None
        cap_scale = float((max_aux_norm / aux_norm_after).item())
    return [None if g is None else g * cap_scale for g in aux_grads], cap_scale


def _big_ce_small_aux_global_pcgrad_backward(model, hidden, targets, labels, mode: str,
                                             aux_weight: float, chunk_size: int,
                                             loss_scale: float):
    small_kfront = 1
    valid = targets != -1
    denom = valid.to(dtype=torch.float32).sum().clamp_min(1.0)
    compute_dtype = hidden.dtype if hidden.is_cuda else torch.float32
    params = [p for p in model.parameters() if p.requires_grad]
    big_ce_weight = _big_ce_weight(mode)
    pcgrad_aux_norm_cap = _pcgrad_aux_norm_cap(mode)
    zero = torch.zeros((), device=hidden.device, dtype=torch.float32)

    ce_graph = zero
    aux_graph = zero
    ce_big_total = torch.zeros_like(zero)
    aux_total = torch.zeros_like(zero)
    small_kl_total = torch.zeros_like(zero)

    T = targets.size(1)
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        h_chunk = hidden[:, start:end, :]
        y_chunk = targets[:, start:end]
        valid_f = valid[:, start:end].to(dtype=torch.float32)
        logits_big, logits_small = model.split_logits_from_hidden(
            h_chunk,
            small_kfront=small_kfront,
            float_logits=False,
        )
        ce_big_sum = F.cross_entropy(
            logits_big.reshape(-1, logits_big.size(-1)),
            y_chunk.reshape(-1),
            ignore_index=-1,
            reduction="sum",
        )
        ce_big = ce_big_sum.float() / denom
        d = token_divergence(
            logits_big.detach(),
            logits_small,
            chunk_size=chunk_size,
            compute_dtype=compute_dtype,
        )
        aux_unweighted = (d * valid_f).sum().float() / denom
        ce_graph = ce_graph + ce_big
        aux_graph = aux_graph + aux_unweighted
        with torch.no_grad():
            ce_big_total += ce_big.detach()
            aux_total += aux_unweighted.detach()
            small_kl_total += aux_unweighted.detach()
        del logits_big, logits_small, d

    ce_obj = big_ce_weight * ce_graph
    aux_obj = float(aux_weight) * aux_graph
    ce_grads = torch.autograd.grad(
        ce_obj * loss_scale,
        params,
        retain_graph=True,
        allow_unused=True,
    )
    ce_grads = [None if g is None else g.detach() for g in ce_grads]
    aux_grads = torch.autograd.grad(
        aux_obj * loss_scale,
        params,
        retain_graph=False,
        allow_unused=True,
    )
    aux_grads = [None if g is None else g.detach() for g in aux_grads]
    with torch.no_grad():
        _, ce_norm_sq, _, conflict, cosine, coeff = _pcgrad_pair_stats(ce_grads, aux_grads)
    aux_grads = _project_conflicts(aux_grads, [ce_grads])
    aux_grads, cap_scale = _cap_aux_grads(aux_grads, ce_norm_sq, pcgrad_aux_norm_cap)
    total_grads = _add_scaled(ce_grads, aux_grads, 1.0)
    _set_grads(params, total_grads)
    del ce_grads, aux_grads, total_grads

    losses = {
        labels[-1]: ce_big_total.detach(),
        "big_ce": ce_big_total.detach(),
        "aux": aux_total.detach(),
        "small_kl": small_kl_total.detach(),
        "distill": aux_total.detach(),
        "aux_weight": torch.tensor(aux_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_protect_big": torch.ones((), device=hidden.device, dtype=torch.float32),
        "big_ce_weight": torch.tensor(big_ce_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_conflict_rate": conflict.float().detach(),
        "pcgrad_mean_cosine": cosine.detach(),
        "pcgrad_mean_projection_coeff": coeff.detach(),
        "pcgrad_aux_norm_cap": torch.tensor(
            0.0 if pcgrad_aux_norm_cap is None else pcgrad_aux_norm_cap,
            device=hidden.device,
            dtype=torch.float32,
        ),
        "pcgrad_agree_filter": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_cap_rate": torch.tensor(
            1.0 if cap_scale is not None else 0.0,
            device=hidden.device,
            dtype=torch.float32,
        ),
        "pcgrad_mean_cap_scale": torch.tensor(
            0.0 if cap_scale is None else cap_scale,
            device=hidden.device,
            dtype=torch.float32,
        ),
        "pcgrad_global": torch.ones((), device=hidden.device, dtype=torch.float32),
        "pcgrad_hidden": torch.zeros((), device=hidden.device, dtype=torch.float32),
    }
    return (ce_obj + aux_obj).detach(), losses


def _big_ce_small_aux_hidden_pcgrad_backward(model, hidden, targets, labels, mode: str,
                                             aux_weight: float, chunk_size: int,
                                             loss_scale: float):
    small_kfront = 1
    valid = targets != -1
    denom = valid.to(dtype=torch.float32).sum().clamp_min(1.0)
    compute_dtype = hidden.dtype if hidden.is_cuda else torch.float32
    base = _unwrap_model(model)
    head_params = [base.lm_head.weight] if base.lm_head.weight.requires_grad else []
    big_ce_weight = _big_ce_weight(mode)
    zero = torch.zeros((), device=hidden.device, dtype=torch.float32)

    ce_graph = zero
    aux_graph = zero
    ce_big_total = torch.zeros_like(zero)
    aux_total = torch.zeros_like(zero)
    small_kl_total = torch.zeros_like(zero)

    T = targets.size(1)
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        h_chunk = hidden[:, start:end, :]
        y_chunk = targets[:, start:end]
        valid_f = valid[:, start:end].to(dtype=torch.float32)
        logits_big, logits_small = model.split_logits_from_hidden(
            h_chunk,
            small_kfront=small_kfront,
            float_logits=False,
        )
        ce_big_sum = F.cross_entropy(
            logits_big.reshape(-1, logits_big.size(-1)),
            y_chunk.reshape(-1),
            ignore_index=-1,
            reduction="sum",
        )
        ce_big = ce_big_sum.float() / denom
        d = token_divergence(
            logits_big.detach(),
            logits_small,
            chunk_size=chunk_size,
            compute_dtype=compute_dtype,
        )
        aux_unweighted = (d * valid_f).sum().float() / denom
        ce_graph = ce_graph + ce_big
        aux_graph = aux_graph + aux_unweighted
        with torch.no_grad():
            ce_big_total += ce_big.detach()
            aux_total += aux_unweighted.detach()
            small_kl_total += aux_unweighted.detach()
        del logits_big, logits_small, d

    ce_obj = big_ce_weight * ce_graph
    aux_obj = float(aux_weight) * aux_graph
    grad_inputs = [hidden] + head_params
    ce_grads = torch.autograd.grad(
        ce_obj * loss_scale,
        grad_inputs,
        retain_graph=True,
        allow_unused=True,
    )
    aux_grads = torch.autograd.grad(
        aux_obj * loss_scale,
        grad_inputs,
        retain_graph=False,
        allow_unused=True,
    )
    ce_hidden = ce_grads[0].detach() if ce_grads[0] is not None else torch.zeros_like(hidden)
    aux_hidden = aux_grads[0].detach() if aux_grads[0] is not None else torch.zeros_like(hidden)
    ce_head_grads = [None if g is None else g.detach() for g in ce_grads[1:]]
    aux_head_grads = [None if g is None else g.detach() for g in aux_grads[1:]]

    with torch.no_grad():
        hidden_dot = torch.dot(aux_hidden.float().reshape(-1), ce_hidden.float().reshape(-1))
        hidden_ce_norm_sq = torch.dot(ce_hidden.float().reshape(-1), ce_hidden.float().reshape(-1)).clamp_min(1e-12)
        hidden_aux_norm_sq = torch.dot(aux_hidden.float().reshape(-1), aux_hidden.float().reshape(-1)).clamp_min(1e-12)
        hidden_conflict = hidden_dot < 0.0
        hidden_cosine = hidden_dot / (hidden_ce_norm_sq.sqrt() * hidden_aux_norm_sq.sqrt()).clamp_min(1e-12)
        hidden_coeff = torch.where(hidden_conflict, -hidden_dot / hidden_ce_norm_sq, torch.zeros_like(hidden_dot))
    if bool(hidden_conflict.item()):
        aux_hidden = aux_hidden + ce_hidden * float(hidden_coeff.item())

    if head_params:
        aux_head_grads = _project_conflicts(aux_head_grads, [ce_head_grads])
        total_head_grads = _add_scaled(ce_head_grads, aux_head_grads, 1.0)
        _set_grads(head_params, total_head_grads)
        del ce_head_grads, aux_head_grads, total_head_grads

    total_hidden_grad = ce_hidden + aux_hidden
    hidden.backward(total_hidden_grad)
    del ce_hidden, aux_hidden, total_hidden_grad

    losses = {
        labels[-1]: ce_big_total.detach(),
        "big_ce": ce_big_total.detach(),
        "aux": aux_total.detach(),
        "small_kl": small_kl_total.detach(),
        "distill": aux_total.detach(),
        "aux_weight": torch.tensor(aux_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_protect_big": torch.ones((), device=hidden.device, dtype=torch.float32),
        "big_ce_weight": torch.tensor(big_ce_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_conflict_rate": hidden_conflict.float().detach(),
        "pcgrad_mean_cosine": hidden_cosine.detach(),
        "pcgrad_mean_projection_coeff": hidden_coeff.detach(),
        "pcgrad_aux_norm_cap": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_agree_filter": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_cap_rate": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_mean_cap_scale": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_global": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_hidden": torch.ones((), device=hidden.device, dtype=torch.float32),
    }
    return (ce_obj + aux_obj).detach(), losses


def _hidden_manual_pcgrad_chunk_compiled(
    h_chunk,
    y_chunk,
    valid_chunk,
    weight_vocab,
    denom,
    big_ce_weight: float,
    aux_weight: float,
    loss_scale: float,
    small_n: int,
    full_n: int,
):
    h_small = h_chunk[..., :small_n]
    h_suffix = h_chunk[..., small_n:full_n]
    raw_small = F.linear(h_small, weight_vocab[:, :small_n])
    raw_delta = F.linear(h_suffix, weight_vocab[:, small_n:full_n])
    raw_big = raw_small + raw_delta
    logits_big = 15 * torch.tanh(raw_big / 15)
    logits_small = 15 * torch.tanh(raw_small / 15)

    logp = F.log_softmax(logits_big, dim=-1)
    logq = F.log_softmax(logits_small, dim=-1)
    p = logp.exp()
    q = logq.exp()
    valid_f = valid_chunk.to(dtype=torch.float32)
    y_safe = y_chunk.clamp_min(0)
    nll = -logp.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1).float()
    ce_big = (nll * valid_f).sum().float() / denom
    raw_kl = (p * (logp - logq)).sum(dim=-1)
    kl_values = raw_kl.float().clamp_min(0.0)
    aux_unweighted = (kl_values * valid_f).sum().float() / denom

    one_hot = torch.zeros_like(p)
    one_hot.scatter_(-1, y_safe.unsqueeze(-1), 1.0)
    grad_big = (p - one_hot) * valid_f.unsqueeze(-1)
    grad_big = grad_big * (float(big_ce_weight) * float(loss_scale))
    grad_big = (grad_big / denom).to(dtype=logits_big.dtype)
    tanh_big_grad = (1.0 - (logits_big / 15.0).square()).to(dtype=grad_big.dtype)
    grad_raw_big = grad_big * tanh_big_grad

    kl_mask = (valid_chunk & (raw_kl > 0)).to(dtype=q.dtype).unsqueeze(-1)
    grad_small = (q - p) * kl_mask
    grad_small = grad_small * (float(aux_weight) * float(loss_scale))
    grad_small = (grad_small / denom).to(dtype=logits_small.dtype)
    tanh_small_grad = (1.0 - (logits_small / 15.0).square()).to(dtype=grad_small.dtype)
    grad_raw_small = grad_small * tanh_small_grad

    ce_hidden_chunk = torch.matmul(grad_raw_big, weight_vocab[:, :full_n])
    aux_hidden_small_chunk = torch.matmul(grad_raw_small, weight_vocab[:, :small_n])

    grad_big_flat = grad_raw_big.reshape(-1, weight_vocab.size(0))
    grad_small_flat = grad_raw_small.reshape(-1, weight_vocab.size(0))
    h_small_flat = h_small.reshape(-1, small_n)
    h_suffix_flat = h_suffix.reshape(-1, full_n - small_n)
    ce_head_small = grad_big_flat.t().matmul(h_small_flat)
    ce_head_suffix = grad_big_flat.t().matmul(h_suffix_flat)
    aux_head_small = grad_small_flat.t().matmul(h_small_flat)

    return (
        ce_hidden_chunk,
        aux_hidden_small_chunk,
        ce_head_small,
        ce_head_suffix,
        aux_head_small,
        ce_big,
        aux_unweighted,
    )


_hidden_manual_pcgrad_chunk_compiled = torch.compile(
    _hidden_manual_pcgrad_chunk_compiled,
    dynamic=False,
)


def _big_ce_small_aux_hidden_manual_compiled_pcgrad_backward(model, hidden, targets, labels, mode: str,
                                                             aux_weight: float, chunk_size: int,
                                                             loss_scale: float):
    small_kfront = 1
    valid = targets != -1
    denom = valid.to(dtype=torch.float32).sum().clamp_min(1.0)
    base = _unwrap_model(model)
    small_n = base.layout.dim_for(small_kfront)
    full_n = base.layout.dim_for(base.layout.K)
    vocab_size = base.config.vocab_size
    weight = base.lm_head.weight
    head_params = [weight] if weight.requires_grad else []
    big_ce_weight = _big_ce_weight(mode)
    zero = torch.zeros((), device=hidden.device, dtype=torch.float32)

    ce_hidden = torch.zeros_like(hidden)
    aux_hidden = torch.zeros_like(hidden)
    ce_head_grad = torch.zeros_like(weight) if head_params else None
    aux_head_grad = torch.zeros_like(weight) if head_params else None
    ce_big_total = torch.zeros_like(zero)
    aux_total = torch.zeros_like(zero)
    small_kl_total = torch.zeros_like(zero)

    T = targets.size(1)
    with torch.no_grad():
        weight_vocab = weight.to(dtype=hidden.dtype)[:vocab_size]
        for start in range(0, T, chunk_size):
            end = min(T, start + chunk_size)
            (
                ce_hidden_chunk,
                aux_hidden_small_chunk,
                ce_head_small,
                ce_head_suffix,
                aux_head_small,
                ce_big,
                aux_unweighted,
            ) = _hidden_manual_pcgrad_chunk_compiled(
                hidden[:, start:end, :],
                targets[:, start:end],
                valid[:, start:end],
                weight_vocab,
                denom,
                big_ce_weight,
                aux_weight,
                loss_scale,
                small_n,
                full_n,
            )

            ce_hidden[:, start:end, :full_n].add_(ce_hidden_chunk)
            aux_hidden[:, start:end, :small_n].add_(aux_hidden_small_chunk)
            if head_params:
                ce_head_grad[:vocab_size, :small_n].add_(ce_head_small)
                ce_head_grad[:vocab_size, small_n:full_n].add_(ce_head_suffix)
                aux_head_grad[:vocab_size, :small_n].add_(aux_head_small)

            ce_big_total += ce_big.detach()
            aux_total += aux_unweighted.detach()
            small_kl_total += aux_unweighted.detach()

        hidden_dot = torch.dot(aux_hidden.float().reshape(-1), ce_hidden.float().reshape(-1))
        hidden_ce_norm_sq = torch.dot(ce_hidden.float().reshape(-1), ce_hidden.float().reshape(-1)).clamp_min(1e-12)
        hidden_aux_norm_sq = torch.dot(aux_hidden.float().reshape(-1), aux_hidden.float().reshape(-1)).clamp_min(1e-12)
        hidden_conflict = hidden_dot < 0.0
        hidden_cosine = hidden_dot / (hidden_ce_norm_sq.sqrt() * hidden_aux_norm_sq.sqrt()).clamp_min(1e-12)
        hidden_coeff = torch.where(hidden_conflict, -hidden_dot / hidden_ce_norm_sq, torch.zeros_like(hidden_dot))
        if bool(hidden_conflict.item()):
            aux_hidden.add_(ce_hidden, alpha=float(hidden_coeff.item()))

        if head_params:
            aux_head_grads = _project_conflicts([aux_head_grad], [[ce_head_grad]])
            total_head_grads = _add_scaled([ce_head_grad], aux_head_grads, 1.0)
            _set_grads(head_params, total_head_grads)
            del aux_head_grads, total_head_grads

        total_hidden_grad = ce_hidden + aux_hidden
    hidden.backward(total_hidden_grad)
    del ce_hidden, aux_hidden, total_hidden_grad

    losses = {
        labels[-1]: ce_big_total.detach(),
        "big_ce": ce_big_total.detach(),
        "aux": aux_total.detach(),
        "small_kl": small_kl_total.detach(),
        "distill": aux_total.detach(),
        "aux_weight": torch.tensor(aux_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_protect_big": torch.ones((), device=hidden.device, dtype=torch.float32),
        "big_ce_weight": torch.tensor(big_ce_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_conflict_rate": hidden_conflict.float().detach(),
        "pcgrad_mean_cosine": hidden_cosine.detach(),
        "pcgrad_mean_projection_coeff": hidden_coeff.detach(),
        "pcgrad_aux_norm_cap": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_agree_filter": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_cap_rate": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_mean_cap_scale": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_global": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_hidden": torch.ones((), device=hidden.device, dtype=torch.float32),
        "pcgrad_hidden_manual": torch.ones((), device=hidden.device, dtype=torch.float32),
        "pcgrad_hidden_manual_compiled": torch.ones((), device=hidden.device, dtype=torch.float32),
    }
    return (big_ce_weight * ce_big_total + float(aux_weight) * aux_total).detach(), losses


def _big_ce_small_aux_hidden_manual_pcgrad_backward(model, hidden, targets, labels, mode: str,
                                                    aux_weight: float, chunk_size: int,
                                                    loss_scale: float):
    small_kfront = 1
    valid = targets != -1
    denom = valid.to(dtype=torch.float32).sum().clamp_min(1.0)
    compute_dtype = hidden.dtype if hidden.is_cuda else torch.float32
    base = _unwrap_model(model)
    small_n = base.layout.dim_for(small_kfront)
    full_n = base.layout.dim_for(base.layout.K)
    vocab_size = base.config.vocab_size
    weight = base.lm_head.weight
    head_params = [weight] if weight.requires_grad else []
    big_ce_weight = _big_ce_weight(mode)
    zero = torch.zeros((), device=hidden.device, dtype=torch.float32)

    ce_hidden = torch.zeros_like(hidden)
    aux_hidden = torch.zeros_like(hidden)
    ce_head_grad = torch.zeros_like(weight) if head_params else None
    aux_head_grad = torch.zeros_like(weight) if head_params else None
    ce_big_total = torch.zeros_like(zero)
    aux_total = torch.zeros_like(zero)
    small_kl_total = torch.zeros_like(zero)

    T = targets.size(1)
    with torch.no_grad():
        weight_compute = weight.to(dtype=hidden.dtype)
        weight_vocab = weight_compute[:vocab_size]
        for start in range(0, T, chunk_size):
            end = min(T, start + chunk_size)
            h_chunk = hidden[:, start:end, :]
            h_small = h_chunk[..., :small_n]
            h_suffix = h_chunk[..., small_n:full_n]
            y_chunk = targets[:, start:end]
            valid_chunk = valid[:, start:end]
            valid_f = valid_chunk.to(dtype=torch.float32)

            raw_small = F.linear(h_small, weight_compute[:, :small_n])
            raw_delta = F.linear(h_suffix, weight_compute[:, small_n:full_n])
            raw_small = raw_small[..., :vocab_size]
            raw_big = (raw_small + raw_delta[..., :vocab_size])
            logits_big = 15 * torch.tanh(raw_big / 15)
            logits_small = 15 * torch.tanh(raw_small / 15)

            logp = F.log_softmax(logits_big.detach().to(dtype=compute_dtype), dim=-1)
            logq = F.log_softmax(logits_small.to(dtype=compute_dtype), dim=-1)
            p = logp.exp()
            q = logq.exp()
            y_safe = y_chunk.clamp_min(0)
            nll = -logp.gather(-1, y_safe.unsqueeze(-1)).squeeze(-1).float()
            ce_big = (nll * valid_f).sum().float() / denom
            raw_kl = (p * (logp - logq)).sum(dim=-1)
            kl_values = raw_kl.float().clamp_min(0.0)
            aux_unweighted = (kl_values * valid_f).sum().float() / denom

            ce_big_total += ce_big.detach()
            aux_total += aux_unweighted.detach()
            small_kl_total += aux_unweighted.detach()

            grad_big = p.to(dtype=logits_big.dtype).clone().reshape(-1, p.size(-1))
            y_flat = y_chunk.reshape(-1)
            valid_flat = y_flat != -1
            if bool(valid_flat.any().item()):
                rows = torch.arange(y_flat.numel(), device=y_flat.device)[valid_flat]
                grad_big[rows, y_flat[valid_flat]] -= 1
            grad_big[~valid_flat] = 0
            grad_big = grad_big.reshape_as(logits_big)
            grad_big = grad_big * (float(big_ce_weight) * float(loss_scale))
            grad_big = (grad_big / denom).to(dtype=logits_big.dtype)
            tanh_big_grad = (1.0 - (logits_big / 15.0).square()).to(dtype=grad_big.dtype)
            grad_raw_big = grad_big * tanh_big_grad

            kl_mask = (valid_chunk & (raw_kl > 0)).to(dtype=q.dtype).unsqueeze(-1)
            grad_small = (q - p) * kl_mask
            grad_small = grad_small * (float(aux_weight) * float(loss_scale))
            grad_small = (grad_small / denom).to(dtype=logits_small.dtype)
            tanh_small_grad = (1.0 - (logits_small / 15.0).square()).to(dtype=grad_small.dtype)
            grad_raw_small = grad_small * tanh_small_grad

            ce_hidden[:, start:end, :full_n].add_(torch.matmul(grad_raw_big, weight_vocab[:, :full_n]))
            aux_hidden[:, start:end, :small_n].add_(torch.matmul(grad_raw_small, weight_vocab[:, :small_n]))

            if head_params:
                grad_big_flat = grad_raw_big.reshape(-1, vocab_size)
                grad_small_flat = grad_raw_small.reshape(-1, vocab_size)
                h_small_flat = h_small.reshape(-1, small_n)
                h_suffix_flat = h_suffix.reshape(-1, full_n - small_n)
                ce_head_grad[:vocab_size, :small_n].add_(grad_big_flat.t().matmul(h_small_flat))
                ce_head_grad[:vocab_size, small_n:full_n].add_(grad_big_flat.t().matmul(h_suffix_flat))
                aux_head_grad[:vocab_size, :small_n].add_(grad_small_flat.t().matmul(h_small_flat))

            del raw_small, raw_delta, raw_big, logits_big, logits_small
            del logp, logq, p, q, raw_kl, y_safe, nll, grad_big, grad_small
            del grad_raw_big, grad_raw_small

        hidden_dot = torch.dot(aux_hidden.float().reshape(-1), ce_hidden.float().reshape(-1))
        hidden_ce_norm_sq = torch.dot(ce_hidden.float().reshape(-1), ce_hidden.float().reshape(-1)).clamp_min(1e-12)
        hidden_aux_norm_sq = torch.dot(aux_hidden.float().reshape(-1), aux_hidden.float().reshape(-1)).clamp_min(1e-12)
        hidden_conflict = hidden_dot < 0.0
        hidden_cosine = hidden_dot / (hidden_ce_norm_sq.sqrt() * hidden_aux_norm_sq.sqrt()).clamp_min(1e-12)
        hidden_coeff = torch.where(hidden_conflict, -hidden_dot / hidden_ce_norm_sq, torch.zeros_like(hidden_dot))
        if bool(hidden_conflict.item()):
            aux_hidden.add_(ce_hidden, alpha=float(hidden_coeff.item()))

        if head_params:
            aux_head_grads = _project_conflicts([aux_head_grad], [[ce_head_grad]])
            total_head_grads = _add_scaled([ce_head_grad], aux_head_grads, 1.0)
            _set_grads(head_params, total_head_grads)
            del aux_head_grads, total_head_grads

        total_hidden_grad = ce_hidden + aux_hidden
    hidden.backward(total_hidden_grad)
    del ce_hidden, aux_hidden, total_hidden_grad

    losses = {
        labels[-1]: ce_big_total.detach(),
        "big_ce": ce_big_total.detach(),
        "aux": aux_total.detach(),
        "small_kl": small_kl_total.detach(),
        "distill": aux_total.detach(),
        "aux_weight": torch.tensor(aux_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_protect_big": torch.ones((), device=hidden.device, dtype=torch.float32),
        "big_ce_weight": torch.tensor(big_ce_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_conflict_rate": hidden_conflict.float().detach(),
        "pcgrad_mean_cosine": hidden_cosine.detach(),
        "pcgrad_mean_projection_coeff": hidden_coeff.detach(),
        "pcgrad_aux_norm_cap": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_agree_filter": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_cap_rate": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_mean_cap_scale": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_global": torch.zeros((), device=hidden.device, dtype=torch.float32),
        "pcgrad_hidden": torch.ones((), device=hidden.device, dtype=torch.float32),
        "pcgrad_hidden_manual": torch.ones((), device=hidden.device, dtype=torch.float32),
    }
    return (big_ce_weight * ce_big_total + float(aux_weight) * aux_total).detach(), losses


def _big_ce_small_aux_backward(model, idx, targets, labels, mode: str, aux_weight: float,
                               step: int, total_steps: int, sub_loss_min_alpha: float,
                               chunk_size: int, loss_scale: float):
    hidden = model(idx, return_hidden=True)
    K = model.layout.K
    small_kfront = 1
    valid = targets != -1
    denom = valid.to(dtype=torch.float32).sum().clamp_min(1.0)
    use_kl = mode.startswith("big_ce_small_kl")
    pcgrad_protect_big = "_pcgrad" in mode or "_agree" in mode
    agree_filter = "_agree" in mode
    pcgrad_aux_norm_cap = _pcgrad_aux_norm_cap(mode)
    big_ce_weight = _big_ce_weight(mode)
    if mode.endswith("_midload"):
        aux_weight = _midload_alpha(step, total_steps, aux_weight, sub_loss_min_alpha)
    elif mode.endswith("_late_ramp"):
        aux_weight = _late_ramp_alpha(step, total_steps, aux_weight, sub_loss_min_alpha)
    elif mode.endswith("_frontload"):
        aux_weight = _frontload_alpha(step, total_steps, aux_weight, sub_loss_min_alpha)
    elif mode.endswith("_pulse"):
        aux_weight = _pulse_alpha(step, total_steps, aux_weight, sub_loss_min_alpha)
    elif mode.endswith("_early_warmdown"):
        aux_weight = _early_warmdown_alpha(step, total_steps, aux_weight, sub_loss_min_alpha)
    elif mode.endswith("_fast_warmdown"):
        aux_weight = _fast_warmdown_alpha(step, total_steps, aux_weight, sub_loss_min_alpha)
    elif mode.endswith("_warmdown"):
        aux_weight = _warmdown_alpha(step, total_steps, aux_weight, sub_loss_min_alpha)
    aux_weight = float(aux_weight)
    compute_dtype = hidden.dtype if hidden.is_cuda else torch.float32
    if "_pcgrad_hidden_manual_compiled" in mode:
        return _big_ce_small_aux_hidden_manual_compiled_pcgrad_backward(
            model,
            hidden,
            targets,
            labels,
            mode=mode,
            aux_weight=aux_weight,
            chunk_size=chunk_size,
            loss_scale=loss_scale,
        )
    if "_pcgrad_hidden_manual" in mode:
        return _big_ce_small_aux_hidden_manual_pcgrad_backward(
            model,
            hidden,
            targets,
            labels,
            mode=mode,
            aux_weight=aux_weight,
            chunk_size=chunk_size,
            loss_scale=loss_scale,
        )
    if "_pcgrad_global" in mode:
        return _big_ce_small_aux_global_pcgrad_backward(
            model,
            hidden,
            targets,
            labels,
            mode=mode,
            aux_weight=aux_weight,
            chunk_size=chunk_size,
            loss_scale=loss_scale,
        )
    if "_pcgrad_hidden" in mode:
        return _big_ce_small_aux_hidden_pcgrad_backward(
            model,
            hidden,
            targets,
            labels,
            mode=mode,
            aux_weight=aux_weight,
            chunk_size=chunk_size,
            loss_scale=loss_scale,
        )
    params = [p for p in model.parameters() if p.requires_grad] if pcgrad_protect_big else None

    total_loss = torch.zeros((), device=hidden.device, dtype=torch.float32)
    ce_big_total = torch.zeros_like(total_loss)
    aux_total = torch.zeros_like(total_loss)
    small_kl_total = torch.zeros_like(total_loss)
    small_ce_total = torch.zeros_like(total_loss)
    pcgrad_conflicts = torch.zeros_like(total_loss)
    pcgrad_chunks = torch.zeros_like(total_loss)
    pcgrad_cos_total = torch.zeros_like(total_loss)
    pcgrad_coeff_total = torch.zeros_like(total_loss)
    pcgrad_cap_applied = torch.zeros_like(total_loss)
    pcgrad_cap_scale_total = torch.zeros_like(total_loss)

    T = targets.size(1)
    for start in range(0, T, chunk_size):
        end = min(T, start + chunk_size)
        h_chunk = hidden[:, start:end, :]
        y_chunk = targets[:, start:end]
        valid_chunk = valid[:, start:end]
        valid_f = valid_chunk.to(dtype=torch.float32)
        logits_big, logits_small = model.split_logits_from_hidden(
            h_chunk,
            small_kfront=small_kfront,
            float_logits=False,
        )
        ce_big_sum = F.cross_entropy(
            logits_big.reshape(-1, logits_big.size(-1)),
            y_chunk.reshape(-1),
            ignore_index=-1,
            reduction="sum",
        )
        ce_big = ce_big_sum.float() / denom
        if use_kl:
            d = token_divergence(
                logits_big.detach(),
                logits_small,
                chunk_size=chunk_size,
                compute_dtype=compute_dtype,
            )
            aux_unweighted = (d * valid_f).sum().float() / denom
            small_kl = aux_unweighted
            small_ce = torch.zeros_like(aux_unweighted)
        else:
            ce_small_sum = F.cross_entropy(
                logits_small.reshape(-1, logits_small.size(-1)),
                y_chunk.reshape(-1),
                ignore_index=-1,
                reduction="sum",
            )
            aux_unweighted = ce_small_sum.float() / denom
            small_ce = aux_unweighted
            with torch.no_grad():
                d = token_divergence(
                    logits_big.detach(),
                    logits_small.detach(),
                    chunk_size=chunk_size,
                    compute_dtype=compute_dtype,
                )
                small_kl = (d * valid_f).sum().float() / denom
        aux = aux_weight * aux_unweighted
        chunk_loss = big_ce_weight * ce_big + aux
        retain_graph = end < T
        if pcgrad_protect_big:
            ce_grads = torch.autograd.grad(
                big_ce_weight * ce_big * loss_scale,
                params,
                retain_graph=True,
                allow_unused=True,
            )
            ce_grads = [None if g is None else g.detach() for g in ce_grads]
            aux_grads = torch.autograd.grad(
                aux * loss_scale,
                params,
                retain_graph=retain_graph,
                allow_unused=True,
            )
            aux_grads = [None if g is None else g.detach() for g in aux_grads]
            cap_scale = None
            with torch.no_grad():
                dot = _dot(aux_grads, ce_grads)
                ce_norm_sq = _dot(ce_grads, ce_grads).clamp_min(1e-12)
                aux_norm_sq = _dot(aux_grads, aux_grads).clamp_min(1e-12)
                pcgrad_chunks += 1.0
                pcgrad_cos_total += dot / (ce_norm_sq.sqrt() * aux_norm_sq.sqrt()).clamp_min(1e-12)
                if float(dot.item()) < 0.0:
                    pcgrad_conflicts += 1.0
                    pcgrad_coeff_total += (-dot / ce_norm_sq).detach()
            aux_dropped = agree_filter and float(dot.item()) < 0.0
            if aux_dropped:
                aux_grads = [None for _ in aux_grads]
            else:
                aux_grads = _project_conflicts(aux_grads, [ce_grads])
            if pcgrad_aux_norm_cap is not None and not aux_dropped:
                with torch.no_grad():
                    aux_norm_after = _dot(aux_grads, aux_grads).clamp_min(1e-12).sqrt()
                    max_aux_norm = ce_norm_sq.sqrt() * float(pcgrad_aux_norm_cap)
                    if float(aux_norm_after.item()) > float(max_aux_norm.item()):
                        cap_scale = float((max_aux_norm / aux_norm_after).item())
                        pcgrad_cap_applied += 1.0
                        pcgrad_cap_scale_total += cap_scale
                if cap_scale is not None:
                    aux_grads = [None if g is None else g * cap_scale for g in aux_grads]
            total_grads = _add_scaled(ce_grads, aux_grads, 1.0)
            _set_grads(params, total_grads)
            del ce_grads, aux_grads, total_grads
        else:
            (chunk_loss * loss_scale).backward(retain_graph=retain_graph)
        with torch.no_grad():
            total_loss += chunk_loss.detach()
            ce_big_total += ce_big.detach()
            aux_total += aux_unweighted.detach()
            small_kl_total += small_kl.detach()
            small_ce_total += small_ce.detach()
        del logits_big, logits_small

    losses = {
        labels[-1]: ce_big_total.detach(),
        "big_ce": ce_big_total.detach(),
        "aux": aux_total.detach(),
        "small_kl": small_kl_total.detach(),
        "aux_weight": torch.tensor(aux_weight, device=hidden.device, dtype=torch.float32),
        "pcgrad_protect_big": torch.tensor(
            1.0 if pcgrad_protect_big else 0.0,
            device=hidden.device,
            dtype=torch.float32,
        ),
        "big_ce_weight": torch.tensor(big_ce_weight, device=hidden.device, dtype=torch.float32),
    }
    if pcgrad_protect_big:
        chunks = pcgrad_chunks.clamp_min(1.0)
        conflicts = pcgrad_conflicts.clamp_min(1.0)
        losses["pcgrad_conflict_rate"] = (pcgrad_conflicts / chunks).detach()
        losses["pcgrad_mean_cosine"] = (pcgrad_cos_total / chunks).detach()
        losses["pcgrad_mean_projection_coeff"] = (pcgrad_coeff_total / conflicts).detach()
        losses["pcgrad_aux_norm_cap"] = torch.tensor(
            0.0 if pcgrad_aux_norm_cap is None else pcgrad_aux_norm_cap,
            device=hidden.device,
            dtype=torch.float32,
        )
        losses["pcgrad_agree_filter"] = torch.tensor(
            1.0 if agree_filter else 0.0,
            device=hidden.device,
            dtype=torch.float32,
        )
        losses["pcgrad_cap_rate"] = (pcgrad_cap_applied / chunks).detach()
        cap_count = pcgrad_cap_applied.clamp_min(1.0)
        losses["pcgrad_mean_cap_scale"] = (pcgrad_cap_scale_total / cap_count).detach()
    if use_kl:
        losses["distill"] = aux_total.detach()
    else:
        losses[labels[0]] = small_ce_total.detach()
        losses["small_ce"] = small_ce_total.detach()
    return total_loss.detach(), losses


def _adjacent_kl_pcgrad_backward(model, idx, targets, labels, params, kl_beta: float,
                                 kl_tau: float, loss_scale: float):
    hidden = model(idx, return_hidden=True)
    K = model.layout.K
    main_logits = model.logits_from_hidden(hidden, kfront=K)
    main_loss = _cross_entropy_from_logits(main_logits, targets)
    main_grads = torch.autograd.grad(main_loss, params, retain_graph=True, allow_unused=True)
    main_grads = [None if g is None else g.detach() * loss_scale for g in main_grads]
    total = list(main_grads)
    losses = {labels[-1]: main_loss.detach()}
    logged_loss = main_loss.detach()
    del main_logits

    for k in range(1, K):
        student_logits = model.logits_from_hidden(hidden, kfront=k)
        with torch.no_grad():
            teacher_logits = model.logits_from_hidden(hidden, kfront=k + 1)
        kl = _adjacent_kl(student_logits, teacher_logits, targets, kl_tau)
        losses[f"{labels[k - 1]}_to_{labels[k]}_kl"] = kl.detach()
        aux_grads = torch.autograd.grad(kl, params, retain_graph=(k != K - 1), allow_unused=True)
        aux_grads = [None if g is None else g.detach() * (kl_beta * loss_scale) for g in aux_grads]
        aux_grads = _project_conflicts(aux_grads, [main_grads])
        total = _add_scaled(total, aux_grads, 1.0)
        logged_loss = logged_loss + kl_beta * kl.detach()
        del student_logits, teacher_logits, kl, aux_grads

    _set_grads(params, total)
    return logged_loss, losses


def nested_objective_backward(
    model,
    idx,
    targets,
    *,
    mode: str = "weighted_ce",
    lambda_nested: float = 0.1,
    task_weights: dict[str, float] | None = None,
    step: int = 0,
    total_steps: int = 0,
    sub_loss_alpha: float = 0.1,
    sub_loss_min_alpha: float = 0.0,
    kl_tau: float = 2.0,
    kl_beta: float = 0.1,
    loss_scale: float = 1.0,
    escalation_lam: float | None = None,
    escalation_alpha: float = 1.0,
    escalation_beta: float = 0.1,
    escalation_small_kfront: int = 1,
    escalation_lam_mode: str = "quantile",
    escalation_rho_target: float | None = 0.15,
    escalation_lam_ema_momentum: float = 0.99,
    escalation_otsu_bins: int = 256,
    escalation_pass_rate_min: float = 0.5,
    escalation_pass_rate_max: float = 0.98,
    escalation_router_gamma_m: float = 1.0,
    escalation_router_gamma_v: float = 0.1,
    escalation_pcgrad: bool = False,
    divergence_chunk_size: int = 256,
):
    if mode not in NESTED_OBJECTIVE_MODES:
        raise ValueError(f"unknown nested objective mode: {mode}")
    labels = nested_task_labels(model.layout.K)
    weights = nested_task_weights(model.layout.K, lambda_nested, labels, task_weights)

    if mode == "main_ce":
        losses = compute_nested_losses(model, idx, targets, kfronts=[model.layout.K])
        loss = losses[labels[-1]]
        (loss * loss_scale).backward()
        metrics = {}
    elif mode in LOSS_ABLATION_MODES:
        aux_weight = sub_loss_alpha if (
            mode.endswith("_warmdown") or mode.endswith("_pulse") or mode.endswith("_frontload")
            or mode.endswith("_midload") or mode.endswith("_late_ramp")
        ) else kl_beta
        loss, losses = _big_ce_small_aux_backward(
            model,
            idx,
            targets,
            labels,
            mode=mode,
            aux_weight=aux_weight,
            step=step,
            total_steps=total_steps,
            sub_loss_min_alpha=sub_loss_min_alpha,
            chunk_size=divergence_chunk_size,
            loss_scale=loss_scale,
        )
        metrics = {}
    elif mode == "adjacent_kl_pcgrad":
        params = [p for p in model.parameters() if p.requires_grad]
        loss, losses = _adjacent_kl_pcgrad_backward(
            model, idx, targets, labels, params, kl_beta, kl_tau, loss_scale
        )
        metrics = {}
    elif mode == "escalation_v0":
        if escalation_lam_mode == "fixed" and (
            escalation_lam is None or escalation_lam <= 0
        ):
            raise ValueError("escalation_v0 fixed mode requires a positive escalation_lam")
        if escalation_lam_mode == "none":
            loss, losses, metrics = _escalation_v0_none_bf16_backward(
                model,
                idx,
                targets,
                alpha=escalation_alpha,
                beta=escalation_beta,
                small_kfront=escalation_small_kfront,
                chunk_size=divergence_chunk_size,
                loss_scale=loss_scale,
                router_gamma_m=escalation_router_gamma_m,
                router_gamma_v=escalation_router_gamma_v,
                pcgrad_protect_big=escalation_pcgrad,
            )
        else:
            loss, losses, metrics = _escalation_v0_backward(
                model,
                idx,
                targets,
                lam=1.0 if escalation_lam is None else escalation_lam,
                alpha=escalation_alpha,
                beta=escalation_beta,
                small_kfront=escalation_small_kfront,
                chunk_size=divergence_chunk_size,
                loss_scale=loss_scale,
                lam_mode=escalation_lam_mode,
                rho_target=escalation_rho_target,
                ema_momentum=escalation_lam_ema_momentum,
                otsu_bins=escalation_otsu_bins,
                pass_rate_min=escalation_pass_rate_min,
                pass_rate_max=escalation_pass_rate_max,
                router_gamma_m=escalation_router_gamma_m,
                router_gamma_v=escalation_router_gamma_v,
            )
    else:
        losses = compute_nested_losses(model, idx, targets)
        metrics = {}
        if mode in ("weighted_ce", "weighted_sum"):
            loss = _weighted_ce_loss(losses, weights)
            (loss * loss_scale).backward()
        elif mode == "weighted_sum_warmdown":
            alpha = _warmdown_alpha(step, total_steps, sub_loss_alpha, sub_loss_min_alpha)
            sub_labels = labels[:-1]
            sub_loss = sum(losses[label] for label in sub_labels) / max(1, len(sub_labels))
            loss = (1.0 - alpha) * losses[labels[-1]] + alpha * sub_loss
            (loss * loss_scale).backward()
        elif mode in EXPERIMENTAL_KL_MODES:
            logits = compute_nested_logits(model, idx)
            loss = losses[labels[-1]]
            if mode == "xl_ce_adjacent_kl_plus_prefix_ce":
                loss = loss + _weighted_ce_loss({k: losses[k] for k in labels[:-1]}, weights)
            for small, large in zip(labels[:-1], labels[1:]):
                loss = loss + kl_beta * _adjacent_kl(logits[small], logits[large], targets, kl_tau)
            (loss * loss_scale).backward()
        else:
            params = [p for p in model.parameters() if p.requires_grad]
            loss = _weighted_ce_loss(losses, weights)
            scaled_weights = {label: weight * loss_scale for label, weight in weights.items()}
            _pcgrad_backward(losses, scaled_weights, params, mode)

    return {
        "loss": loss.detach(),
        "losses": {label: value.detach() for label, value in losses.items()},
        "metrics": {label: value.detach() for label, value in metrics.items()},
        "weights": weights,
        "mode": mode,
    }
