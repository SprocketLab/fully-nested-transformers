"""
Train the exactly nested GPT.

This mirrors scripts.base_train, but keeps nested-specific choices in a separate
entrypoint: weighted CE over prefixes by default, optional dense shared prefix,
optional prefix-safe bridges, and no FP8 path.
"""

import argparse
import gc
import json
import math
import os
import time
from dataclasses import asdict

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import torch
import torch.distributed as dist
import torch._dynamo
import wandb

torch._dynamo.config.cache_size_limit = 128
torch._dynamo.config.recompile_limit = 128

from nanochat.checkpoint_manager import load_checkpoint, save_checkpoint
from nanochat.common import (
    COMPUTE_DTYPE,
    COMPUTE_DTYPE_REASON,
    DummyWandb,
    autodetect_device_type,
    compute_cleanup,
    compute_init,
    get_base_dir,
    get_peak_flops,
    is_ddp_initialized,
    print0,
    print_banner,
)
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.flash_attention import HAS_FA3
from nanochat.gpt_nested import GPT, GPTConfig
from nanochat.nested_objectives import (
    NESTED_OBJECTIVE_MODES,
    nested_objective_backward,
    nested_task_labels,
    parse_task_weights,
    token_divergence,
)
from nanochat.tokenizer import get_token_bytes, get_tokenizer

print_banner()


parser = argparse.ArgumentParser(description="Pretrain nested base model")
parser.add_argument("--run", type=str, default="dummy")
parser.add_argument("--wandb-project", type=str, default="nanochat")
parser.add_argument("--device-type", type=str, default="")
parser.add_argument("--compile", action="store_true", help="compile the model with torch.compile")
parser.add_argument("--depth", type=int, default=20)
parser.add_argument("--aspect-ratio", type=int, default=64)
parser.add_argument("--head-dim", type=int, default=128)
parser.add_argument("--max-seq-len", type=int, default=2048)
parser.add_argument("--window-pattern", type=str, default="SSSL")
parser.add_argument("--nested-k", type=int, default=-1, help="-1 = one nested block per attention head")
parser.add_argument("--nested-block-head-counts", type=str, default="", help="Comma-separated per-block head counts; overrides --nested-k.")
parser.add_argument("--dense-prefix-layers", type=int, default=0)
parser.add_argument("--nested-norm-type", choices=["prefix_rmsnorm", "group_rmsnorm", "blockwise_rmsnorm", "derf"], default="prefix_rmsnorm")
parser.add_argument("--rmsnorm-groups-per-block", type=int, default=1)
parser.add_argument("--rmsnorm-sequence-block-size", type=int, default=1024)
parser.add_argument("--bridge-type", choices=["none", "block_diag", "orthogonal_block_diag", "block_lower_triangular"], default="none")
parser.add_argument("--num-iterations", type=int, default=-1)
parser.add_argument("--target-flops", type=float, default=-1.0)
parser.add_argument("--target-param-data-ratio", type=float, default=12)
parser.add_argument("--device-batch-size", type=int, default=32)
parser.add_argument("--total-batch-size", type=int, default=-1)
parser.add_argument("--embedding-lr", type=float, default=0.3)
parser.add_argument("--unembedding-lr", type=float, default=0.008)
parser.add_argument("--weight-decay", type=float, default=0.28)
parser.add_argument("--matrix-lr", type=float, default=0.02)
parser.add_argument("--scalar-lr", type=float, default=0.5)
parser.add_argument("--warmup-steps", type=int, default=40)
parser.add_argument("--warmdown-ratio", type=float, default=0.65)
parser.add_argument("--final-lr-frac", type=float, default=0.05)
parser.add_argument("--resume-from-step", type=int, default=-1)
parser.add_argument("--nested-loss-mode", choices=NESTED_OBJECTIVE_MODES, default="big_ce_small_kl_pcgrad_hidden_manual_compiled")
parser.add_argument("--lambda-nested", type=float, default=0.1)
parser.add_argument("--nested-task-weights", type=str, default="")
parser.add_argument("--sub-loss-alpha", type=float, default=0.1)
parser.add_argument("--sub-loss-min-alpha", type=float, default=0.0)
parser.add_argument("--kl-tau", type=float, default=2.0)
parser.add_argument("--kl-beta", type=float, default=0.15)
parser.add_argument("--escalation-lam", type=float, default=-1.0, help="Fixed router threshold when --escalation-rho-target <= 0; <0 calibrates p85 once before training.")
parser.add_argument("--escalation-calibration-steps", type=int, default=4)
parser.add_argument("--escalation-alpha", type=float, default=1.0)
parser.add_argument("--escalation-beta", type=float, default=0.1)
parser.add_argument("--escalation-small-kfront", type=int, default=1)
parser.add_argument("--escalation-lam-mode", choices=["fixed", "quantile", "otsu_log", "none"], default="quantile")
parser.add_argument("--escalation-rho-target", type=float, default=0.15)
parser.add_argument("--escalation-lam-ema-momentum", type=float, default=0.99)
parser.add_argument("--escalation-otsu-bins", type=int, default=256)
parser.add_argument("--escalation-pass-rate-min", type=float, default=0.5)
parser.add_argument("--escalation-pass-rate-max", type=float, default=0.98)
parser.add_argument("--escalation-router-gamma-m", type=float, default=1.0)
parser.add_argument("--escalation-router-gamma-v", type=float, default=0.1)
parser.add_argument("--escalation-pcgrad", action="store_true", help="Project escalation auxiliary gradients against CE_big gradients.")
parser.add_argument("--divergence-chunk-size", type=int, default=512)
parser.add_argument("--eval-every", type=int, default=250)
parser.add_argument("--eval-tokens", type=int, default=80 * 524288)
parser.add_argument("--eval-kfront", type=str, default="all")
parser.add_argument("--save-every", type=int, default=-1)
parser.add_argument("--skip-final-checkpoint", action="store_true")
parser.add_argument("--skip-final-optimizer-checkpoint", action="store_true")
parser.add_argument("--model-tag", type=str, default=None)
args = parser.parse_args()
user_config = vars(args).copy()


device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
master_process = ddp_rank == 0
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
gpu_peak_flops = float("inf")
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

wandb_run = DummyWandb() if args.run == "dummy" or not master_process else wandb.init(
    project=args.wandb_project, name=args.run, config=user_config
)

from nanochat.flash_attention import USE_FA3
if USE_FA3:
    print0("Using Flash Attention 3.")
else:
    print0("WARNING: using SDPA fallback.")
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"FA3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}.")
    if args.window_pattern != "L":
        print0("SDPA fallback has no efficient sliding-window attention; consider --window-pattern L.")


tokenizer = get_tokenizer()
token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
print0(f"Vocab size: {vocab_size:,}")


def build_model_meta(depth, nested_block_head_counts_arg=None):
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    nested_block_head_counts = None
    if nested_block_head_counts_arg is None:
        nested_block_head_counts_arg = args.nested_block_head_counts
    if nested_block_head_counts_arg:
        counts_arg = nested_block_head_counts_arg.replace("-", ",").replace(":", ",")
        nested_block_head_counts = tuple(int(x) for x in counts_arg.split(",") if x.strip())
        assert sum(nested_block_head_counts) == num_heads, "nested block head counts must sum to n_head"
        nested_block_heads = nested_block_head_counts[0]
    else:
        nested_k = num_heads if args.nested_k == -1 else args.nested_k
        assert num_heads % nested_k == 0, "nested_k must divide n_head"
        nested_block_heads = num_heads // nested_k
    config = GPTConfig(
        sequence_len=args.max_seq_len,
        vocab_size=vocab_size,
        n_layer=depth,
        n_head=num_heads,
        n_kv_head=num_heads,
        n_embd=model_dim,
        window_pattern=args.window_pattern,
        nested_block_heads=nested_block_heads,
        nested_block_head_counts=nested_block_head_counts,
        n_dense_prefix_layers=args.dense_prefix_layers,
        nested_norm_type=args.nested_norm_type,
        rmsnorm_groups_per_block=args.rmsnorm_groups_per_block,
        rmsnorm_sequence_block_size=args.rmsnorm_sequence_block_size,
        bridge_type=args.bridge_type,
        escalation_router=args.nested_loss_mode == "escalation_v0",
        escalation_small_kfront=args.escalation_small_kfront,
        escalation_lam_mode=args.escalation_lam_mode,
        escalation_rho_target=args.escalation_rho_target,
        escalation_lam_ema_momentum=args.escalation_lam_ema_momentum,
        escalation_otsu_bins=args.escalation_otsu_bins,
        escalation_pass_rate_min=args.escalation_pass_rate_min,
        escalation_pass_rate_max=args.escalation_pass_rate_max,
    )
    with torch.device("meta"):
        return GPT(config)


model = build_model_meta(args.depth)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device)
model.init_weights()
orig_model = model

base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"nested_d{args.depth}_k{model.layout.K}"
checkpoint_base_dir = os.environ.get("NANOCHAT_CHECKPOINT_BASE_DIR")
if checkpoint_base_dir:
    checkpoint_dir = os.path.join(checkpoint_base_dir, output_dirname)
    print0(f"Using checkpoint override directory: {checkpoint_dir}")
else:
    checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
resuming = args.resume_from_step != -1
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(
        checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank
    )
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data

if args.compile:
    model = torch.compile(model, dynamic=False)


def get_scaling_params(m):
    counts = m.num_scaling_params()
    return counts["transformer_matrices"] + counts["lm_head"]


param_counts = model.num_scaling_params()
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts["total"]
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")
num_scaling_params = get_scaling_params(model)
target_tokens = int(args.target_param_data_ratio * num_scaling_params)
d12_ref = build_model_meta(12, nested_block_head_counts_arg="")
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref)
B_REF = 2 ** 19

total_batch_size = args.total_batch_size
if total_batch_size == -1:
    predicted_batch_size = B_REF * (target_tokens / D_REF) ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size))
    print0(f"Auto-computed total batch size: {total_batch_size:,} tokens")
batch_lr_scale = (total_batch_size / B_REF) ** 0.5
if batch_lr_scale != 1.0:
    print0(f"Scaling LRs by {batch_lr_scale:.4f}")
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)

optimizer = model.setup_optimizer(
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)
if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data

# Nested objectives may use torch.autograd.grad for experimental PCGrad modes.
# Keep this path simple for now; bf16/fp32 need no scaler, and fp16 is not a
# target for the clean nested training script.
scaler = None
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
    tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device,
    resume_state_dict=dataloader_resume_state_dict,
)
build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
    tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device
)
x, y, dataloader_state_dict = next(train_loader)


@torch.no_grad()
def calibrate_escalation_lam(eval_model, first_batch, steps: int):
    steps = max(1, steps)
    chunks = []
    xb, yb, state = first_batch
    eval_model.eval()
    for i in range(steps):
        hidden = eval_model(xb, return_hidden=True)
        logits_big, logits_small = eval_model.split_logits_from_hidden(
            hidden, small_kfront=args.escalation_small_kfront
        )
        d = token_divergence(logits_big, logits_small, chunk_size=args.divergence_chunk_size)
        valid = yb != -1
        if valid.any():
            chunks.append(d[valid].float().detach().cpu())
        del hidden, logits_big, logits_small, d
        xb, yb, state = next(train_loader)
    if not chunks:
        raise RuntimeError("could not calibrate escalation lam: no valid tokens")
    lam = torch.quantile(torch.cat(chunks), 0.85).item()
    eval_model.train()
    return lam, (xb, yb, state)


if args.nested_loss_mode == "escalation_v0" and args.escalation_lam_mode == "none":
    print0(
        "Escalation router KL mode enabled: loss = CE_big + alpha * KL(stopgrad(big)||small) "
        "+ beta * structured_router_loss; no lambda, clipping, or polarization metrics. "
        "The no-lambda path trains KL/router on every token with bf16 router assembly."
    )
    if args.escalation_pcgrad:
        print0(
            "Escalation PCGrad enabled: KL/distillation gradients are projected to preserve CE_big; "
            "router loss is trained outside PCGrad."
        )
elif args.nested_loss_mode == "escalation_v0" and args.escalation_lam_mode != "fixed":
    print0(
        f"Adaptive escalation_lam enabled: mode={args.escalation_lam_mode}, "
        f"rho_target={args.escalation_rho_target:.3f}, "
        f"ema_momentum={args.escalation_lam_ema_momentum:.4f}, "
        f"pass_rate_clamp=[{args.escalation_pass_rate_min:.3f}, {args.escalation_pass_rate_max:.3f}]"
    )
elif args.nested_loss_mode == "escalation_v0" and args.escalation_lam <= 0:
    args.escalation_lam, (x, y, dataloader_state_dict) = calibrate_escalation_lam(
        model, (x, y, dataloader_state_dict), args.escalation_calibration_steps
    )
    user_config["escalation_lam"] = args.escalation_lam
    print0(f"Calibrated escalation_lam p85: {args.escalation_lam:.8f}")
    if master_process and not isinstance(wandb_run, DummyWandb):
        wandb_run.config.update({"escalation_lam": args.escalation_lam}, allow_val_change=True)

assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    num_iterations = args.num_iterations
elif args.target_flops > 0:
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
else:
    num_iterations = target_tokens // total_batch_size
total_tokens = total_batch_size * num_iterations
print0(f"Training iterations: {num_iterations:,}")
print0(f"Total training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_tokens / num_scaling_params:.2f}")
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")


def get_lr_multiplier(it):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < args.warmup_steps:
        return (it + 1) / args.warmup_steps
    if it <= num_iterations - warmdown_iters:
        return 1.0
    progress = (num_iterations - it) / warmdown_iters
    return progress + (1 - progress) * args.final_lr_frac


def get_muon_momentum(it):
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        return 0.85 + (0.97 - 0.85) * it / 400
    if it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    return 0.97


def get_weight_decay(it):
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))


def parse_eval_kfronts():
    if args.eval_kfront == "all":
        return list(range(1, orig_model.layout.K + 1))
    return [int(x) for x in args.eval_kfront.split(",") if x.strip()]


@torch.no_grad()
def evaluate_nested_bpb(eval_model, batches, steps, kfronts):
    totals = {
        k: [torch.tensor(0.0, dtype=torch.float32, device=device), torch.tensor(0, dtype=torch.int64, device=device)]
        for k in kfronts
    }
    batch_iter = iter(batches)
    max_kfront = max(kfronts)
    for _ in range(steps):
        xb, yb = next(batch_iter)
        hidden = eval_model(xb, return_hidden=True, kfront=max_kfront)
        yflat = yb.reshape(-1)
        valid = yflat >= 0
        ysafe = torch.where(valid, yflat, torch.zeros_like(yflat))
        num_bytes = torch.where(valid, token_bytes[ysafe], torch.zeros_like(yflat, dtype=token_bytes.dtype))
        for k in kfronts:
            loss2d = eval_model.loss_from_hidden(hidden, yb, kfront=k, loss_reduction="none").reshape(-1)
            totals[k][0] += (loss2d * (num_bytes > 0)).sum()
            totals[k][1] += num_bytes.sum()
    if dist.is_initialized():
        for total_nats, total_bytes in totals.values():
            dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
    return {
        k: (total_nats.item() / (math.log(2) * total_bytes.item()) if total_bytes.item() else float("inf"))
        for k, (total_nats, total_bytes) in totals.items()
    }


if not resuming:
    step = 0
    val_bpb = None
    min_val_bpb = float("inf")
    smooth_train_loss = 0.0
    total_training_time = 0.0
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]

tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size
assert total_batch_size % world_tokens_per_fwdbwd == 0
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
task_weights = parse_task_weights(args.nested_task_weights, nested_task_labels(orig_model.layout.K))
labels = nested_task_labels(orig_model.layout.K)

while True:
    last_step = step == num_iterations
    flops_so_far = num_flops_per_token * total_batch_size * step

    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
        bpbs = evaluate_nested_bpb(model, build_val_loader(), eval_steps, parse_eval_kfronts())
        val_bpb = bpbs[orig_model.layout.K]
        min_val_bpb = min(min_val_bpb, val_bpb)
        print0(f"Step {step:05d} | " + " | ".join(f"val/bpb_k{k}: {v:.6f}" for k, v in bpbs.items()))
        wandb_run.log({"step": step, "val/bpb": val_bpb, **{f"val/bpb_k{k}": v for k, v in bpbs.items()}})
        model.train()

    should_save_checkpoint = last_step or (
        step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0
    )
    if last_step and args.skip_final_checkpoint:
        should_save_checkpoint = False
        print0(f"Skipping final checkpoint at step {step} because --skip-final-checkpoint is set")
    if should_save_checkpoint:
        if last_step and args.skip_final_optimizer_checkpoint:
            optimizer_checkpoint = None
            print0(f"Skipping final optimizer checkpoint at step {step}; saving model and metadata only")
        else:
            optimizer_checkpoint = optimizer.state_dict()
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(),
            optimizer_checkpoint,
            {
                "step": step,
                "val_bpb": val_bpb,
                "model_config": model_config_kwargs,
                "user_config": user_config,
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "num_iterations": num_iterations,
                "num_flops_per_token": num_flops_per_token,
                "num_scaling_params": num_scaling_params,
                "target_tokens": target_tokens,
                "total_tokens": total_tokens,
                "tokens_seen": total_batch_size * step,
                "planned_training_flops": num_flops_per_token * total_tokens,
                "total_training_flops": flops_so_far,
                "dataloader_state_dict": dataloader_state_dict,
                "loop_state": {
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                },
            },
            rank=ddp_rank,
        )

    if last_step:
        break

    synchronize()
    t0 = time.time()
    train_loss = None
    for _ in range(grad_accum_steps):
        if scaler is not None:
            with torch.amp.autocast(device_type=device_type, enabled=False):
                info = nested_objective_backward(
                    model, x, y, mode=args.nested_loss_mode, lambda_nested=args.lambda_nested,
                    task_weights=task_weights, step=step, total_steps=num_iterations,
                    sub_loss_alpha=args.sub_loss_alpha, sub_loss_min_alpha=args.sub_loss_min_alpha,
                    kl_tau=args.kl_tau, kl_beta=args.kl_beta,
                    escalation_lam=args.escalation_lam,
                    escalation_alpha=args.escalation_alpha,
                    escalation_beta=args.escalation_beta,
                    escalation_small_kfront=args.escalation_small_kfront,
                    escalation_lam_mode=args.escalation_lam_mode,
                    escalation_rho_target=args.escalation_rho_target,
                    escalation_lam_ema_momentum=args.escalation_lam_ema_momentum,
                    escalation_otsu_bins=args.escalation_otsu_bins,
                    escalation_pass_rate_min=args.escalation_pass_rate_min,
                    escalation_pass_rate_max=args.escalation_pass_rate_max,
                    escalation_router_gamma_m=args.escalation_router_gamma_m,
                    escalation_router_gamma_v=args.escalation_router_gamma_v,
                    escalation_pcgrad=args.escalation_pcgrad,
                    divergence_chunk_size=args.divergence_chunk_size,
                    loss_scale=1.0 / grad_accum_steps,
                )
        else:
            info = nested_objective_backward(
                model, x, y, mode=args.nested_loss_mode, lambda_nested=args.lambda_nested,
                task_weights=task_weights, step=step, total_steps=num_iterations,
                sub_loss_alpha=args.sub_loss_alpha, sub_loss_min_alpha=args.sub_loss_min_alpha,
                kl_tau=args.kl_tau, kl_beta=args.kl_beta,
                escalation_lam=args.escalation_lam,
                escalation_alpha=args.escalation_alpha,
                escalation_beta=args.escalation_beta,
                escalation_small_kfront=args.escalation_small_kfront,
                escalation_lam_mode=args.escalation_lam_mode,
                escalation_rho_target=args.escalation_rho_target,
                escalation_lam_ema_momentum=args.escalation_lam_ema_momentum,
                escalation_otsu_bins=args.escalation_otsu_bins,
                escalation_pass_rate_min=args.escalation_pass_rate_min,
                escalation_pass_rate_max=args.escalation_pass_rate_max,
                escalation_router_gamma_m=args.escalation_router_gamma_m,
                escalation_router_gamma_v=args.escalation_router_gamma_v,
                escalation_pcgrad=args.escalation_pcgrad,
                divergence_chunk_size=args.divergence_chunk_size,
                loss_scale=1.0 / grad_accum_steps,
            )
        train_loss = info["loss"]
        x, y, dataloader_state_dict = next(train_loader)

    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group["kind"] == "muon":
            group["momentum"] = get_muon_momentum(step)
            group["weight_decay"] = get_weight_decay(step)
    if scaler is not None:
        scaler.unscale_(optimizer)
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    synchronize()
    dt = time.time() - t0

    train_loss_f = train_loss.item()
    smooth_train_loss = 0.9 * smooth_train_loss + 0.1 * train_loss_f
    debiased = smooth_train_loss / (1 - 0.9 ** (step + 1))
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt
    epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    metric_str = ""
    esc_metrics = info.get("metrics", {})
    if esc_metrics:
        if "lam" in esc_metrics:
            metric_str = (
                " | esc:"
                f" lam={esc_metrics['lam'].item():.4g}"
                f" ema={esc_metrics.get('lam_ema', esc_metrics['lam']).item():.4g}"
                f" batch={esc_metrics.get('lam_batch', esc_metrics['lam']).item():.4g}"
                f" otsu={esc_metrics.get('lam_otsu', esc_metrics['lam']).item():.4g}"
                f" opass={esc_metrics.get('lam_otsu_pass_rate', esc_metrics['oracle_escalation_rate']).item():.3f}"
                f" pass={esc_metrics.get('lam_pass_rate', esc_metrics['oracle_escalation_rate']).item():.3f}"
                f" clamp={esc_metrics.get('lam_clamped', esc_metrics['oracle_escalation_rate'].new_zeros(())).item():.0f}"
                f" valley={esc_metrics.get('lam_valley_depth', esc_metrics['oracle_escalation_rate'].new_zeros(())).item():.3f}"
                f" oracle={esc_metrics['oracle_escalation_rate'].item():.3f}"
                f" router={esc_metrics['router_escalation_rate'].item():.3f}"
                f" d<0.1={esc_metrics['d_frac_lt_0p1'].item():.3f}"
                f" middle={esc_metrics['middle_mass'].item():.3f}"
                f" mae={esc_metrics['router_mae'].item():.4g}"
                f" spr={esc_metrics.get('router_spearman', esc_metrics['router_mae'].new_zeros(())).item():.3f}"
                f" comp=({esc_metrics.get('router_mean_term_mean', esc_metrics['router_mae'].new_zeros(())).item():.3g},"
                f"{esc_metrics.get('router_uncertainty_term_mean', esc_metrics['router_mae'].new_zeros(())).item():.3g},"
                f"{esc_metrics.get('router_residual_mean', esc_metrics['router_mae'].new_zeros(())).item():.3g})"
                f" d/lam={esc_metrics['d_over_lam_mean'].item():.3f}"
            )
        else:
            metric_str = (
                " | klrouter:"
                f" kl={esc_metrics['small_kl_mean'].item():.4g}"
                f" kl50={esc_metrics['small_kl_median'].item():.4g}"
                f" dhat={esc_metrics['router_dhat_mean'].item():.4g}"
                f" bias={esc_metrics['router_bias'].item():+.3g}"
                f" mae={esc_metrics['router_mae'].item():.4g}"
                f" spr={esc_metrics.get('router_spearman', esc_metrics['router_mae'].new_zeros(())).item():.3f}"
                f" pear={esc_metrics.get('router_pearson', esc_metrics['router_mae'].new_zeros(())).item():.3f}"
                f" d<0.1={esc_metrics['d_frac_lt_0p1'].item():.3f}"
                f" comp=({esc_metrics.get('router_mean_term_mean', esc_metrics['router_mae'].new_zeros(())).item():.3g},"
                f"{esc_metrics.get('router_uncertainty_term_mean', esc_metrics['router_mae'].new_zeros(())).item():.3g},"
                f"{esc_metrics.get('router_residual_mean', esc_metrics['router_mae'].new_zeros(())).item():.3g})"
            )
    print0(f"step {step:05d}/{num_iterations:05d} | loss: {debiased:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch}{metric_str}")
    if step % 100 == 0:
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "train/loss": debiased,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/mode": args.nested_loss_mode,
            **{f"train/loss_{label}": value.item() for label, value in info["losses"].items()},
            **{f"train/escalation_{label}": value.item() for label, value in info.get("metrics", {}).items()},
        })
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1
    if first_step_of_run:
        gc.collect()
        gc.freeze()
        gc.disable()
    elif step % 5000 == 0:
        gc.collect()

print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time / 60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")
wandb_run.finish()
compute_cleanup()
