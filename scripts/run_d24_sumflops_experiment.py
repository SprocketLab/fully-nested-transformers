#!/usr/bin/env python3
"""Run the d24 dense-vs-nested summed-FLOP experiment on a local multi-GPU host.

This is intended for a machine with the repo, data cache, and 8x A100 40GB.
It trains standard-data dense baselines first, sums their final training FLOPs
from checkpoint metadata, then trains the d24 nested model to that FLOP budget.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run d24 dense/nested summed-FLOP workflow")
    parser.add_argument("--nproc-per-node", type=int, default=8)
    parser.add_argument("--device-batch-size", type=int, default=8)
    parser.add_argument("--eval-device-batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--aspect-ratio", type=int, default=64)
    parser.add_argument("--target-param-data-ratio", type=float, default=12.0)
    parser.add_argument("--total-batch-size", type=int, default=-1, help="-1 lets the trainer choose the standard batch size")
    parser.add_argument("--eval-tokens", type=int, default=16_777_216)
    parser.add_argument("--core-max-per-task", type=int, default=-1)
    parser.add_argument("--checkpoint-base-dir", type=Path, default=Path("saved_checkpoints/base_checkpoints"))
    parser.add_argument("--small-depth", type=int, default=9)
    parser.add_argument("--large-depth", type=int, default=23)
    parser.add_argument("--small-tag", type=str, default="d9_dense")
    parser.add_argument("--large-tag", type=str, default="d23_dense")
    parser.add_argument("--nested-tag", type=str, default="d24_stairformer")
    parser.add_argument("--kl-beta", type=float, default=0.15)
    parser.add_argument("--kl-tau", type=float, default=2.0)
    parser.add_argument("--dry-run", action="store_true", help="print commands without running them")
    parser.add_argument("--force-retrain", action="store_true", help="train even if final metadata already exists")
    parser.add_argument("--skip-core-eval", action="store_true")
    return parser.parse_args()


def torchrun(args: argparse.Namespace, module: str) -> list[str]:
    return [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={args.nproc_per_node}",
        "-m",
        module,
        "--",
    ]


def run(cmd: list[str], env: dict[str, str], dry_run: bool) -> None:
    print("$ " + shlex.join(cmd), flush=True)
    if not dry_run:
        subprocess.run(cmd, check=True, env=env)


def latest_meta(checkpoint_base_dir: Path, tag: str) -> tuple[Path, dict] | None:
    checkpoint_dir = checkpoint_base_dir / tag
    metas = sorted(checkpoint_dir.glob("meta_*.json"))
    if not metas:
        return None
    meta_path = metas[-1]
    with meta_path.open("r", encoding="utf-8") as f:
        return meta_path, json.load(f)


def require_meta(checkpoint_base_dir: Path, tag: str) -> tuple[Path, dict]:
    meta = latest_meta(checkpoint_base_dir, tag)
    if meta is None:
        raise FileNotFoundError(f"no meta_*.json found for {tag} under {checkpoint_base_dir}")
    return meta


def training_flops(meta: dict) -> float:
    if "total_training_flops" in meta:
        return float(meta["total_training_flops"])
    if {"num_flops_per_token", "total_batch_size", "step"} <= meta.keys():
        return float(meta["num_flops_per_token"]) * float(meta["total_batch_size"]) * float(meta["step"])
    raise KeyError("metadata does not contain total_training_flops or enough fields to reconstruct it")


def dense_train_cmd(args: argparse.Namespace, depth: int, tag: str) -> list[str]:
    return torchrun(args, "scripts.base_train") + [
        f"--depth={depth}",
        f"--aspect-ratio={args.aspect_ratio}",
        f"--head-dim={args.head_dim}",
        f"--max-seq-len={args.max_seq_len}",
        "--window-pattern=L",
        f"--device-batch-size={args.device_batch_size}",
        f"--target-param-data-ratio={args.target_param_data_ratio}",
        f"--total-batch-size={args.total_batch_size}",
        "--eval-every=999999",
        f"--eval-tokens={args.eval_tokens}",
        "--core-metric-every=-1",
        "--sample-every=-1",
        "--save-every=-1",
        "--skip-final-optimizer-checkpoint",
        f"--run={tag}",
        f"--model-tag={tag}",
    ]


def nested_train_cmd(args: argparse.Namespace, target_flops: str) -> list[str]:
    return torchrun(args, "scripts.base_train_nested") + [
        "--compile",
        "--depth=24",
        f"--aspect-ratio={args.aspect_ratio}",
        f"--head-dim={args.head_dim}",
        f"--max-seq-len={args.max_seq_len}",
        "--window-pattern=L",
        "--nested-k=2",
        "--nested-block-head-counts=6-18",
        "--dense-prefix-layers=0",
        "--bridge-type=none",
        "--nested-norm-type=prefix_rmsnorm",
        "--rmsnorm-groups-per-block=1",
        "--rmsnorm-sequence-block-size=1024",
        "--nested-loss-mode=big_ce_small_kl_pcgrad_hidden_manual_compiled",
        f"--kl-beta={args.kl_beta}",
        f"--kl-tau={args.kl_tau}",
        f"--device-batch-size={args.device_batch_size}",
        f"--target-param-data-ratio={args.target_param_data_ratio}",
        f"--target-flops={target_flops}",
        f"--total-batch-size={args.total_batch_size}",
        "--eval-every=999999",
        f"--eval-tokens={args.eval_tokens}",
        "--save-every=-1",
        "--skip-final-optimizer-checkpoint",
        f"--run={args.nested_tag}",
        f"--model-tag={args.nested_tag}",
    ]


def core_eval_cmd(args: argparse.Namespace, tag: str, step: str, nested_kfront: int | None = None) -> list[str]:
    cmd = torchrun(args, "scripts.base_eval") + [
        "--eval=core",
        f"--model-tag={tag}",
        f"--step={step}",
        f"--max-per-task={args.core_max_per_task}",
        f"--device-batch-size={args.eval_device_batch_size}",
        f"--split-tokens={args.eval_tokens}",
    ]
    if nested_kfront is not None:
        cmd.append(f"--nested-kfront={nested_kfront}")
    return cmd


def train_or_reuse(args: argparse.Namespace, env: dict[str, str], tag: str, cmd: list[str]) -> tuple[Path, dict] | None:
    if not args.force_retrain:
        meta = latest_meta(args.checkpoint_base_dir, tag)
        if meta is not None:
            print(f"Reusing existing checkpoint metadata for {tag}: {meta[0]}", flush=True)
            return meta
    run(cmd, env, args.dry_run)
    if args.dry_run:
        return None
    return require_meta(args.checkpoint_base_dir, tag)


def main() -> None:
    args = parse_args()
    args.checkpoint_base_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.setdefault("NANOCHAT_DTYPE", "bfloat16")
    env.setdefault("NANOCHAT_ATTENTION_IMPL", "sdpa")
    env["NANOCHAT_CHECKPOINT_BASE_DIR"] = str(args.checkpoint_base_dir)

    small_meta = train_or_reuse(
        args,
        env,
        args.small_tag,
        dense_train_cmd(args, args.small_depth, args.small_tag),
    )
    large_meta = train_or_reuse(
        args,
        env,
        args.large_tag,
        dense_train_cmd(args, args.large_depth, args.large_tag),
    )

    if args.dry_run and (small_meta is None or large_meta is None):
        target_flops = "<dense_small_total_training_flops+dense_large_total_training_flops>"
    else:
        assert small_meta is not None and large_meta is not None
        small_flops = training_flops(small_meta[1])
        large_flops = training_flops(large_meta[1])
        target_flops = f"{small_flops + large_flops:.12e}"
        print(f"dense_small_total_training_flops={small_flops:.12e}", flush=True)
        print(f"dense_large_total_training_flops={large_flops:.12e}", flush=True)
        print(f"nested_target_flops={target_flops}", flush=True)

    nested_meta = train_or_reuse(args, env, args.nested_tag, nested_train_cmd(args, target_flops))

    if args.skip_core_eval:
        return

    eval_specs: list[tuple[str, str, int | None]] = []
    if args.dry_run and small_meta is None:
        eval_specs.append((args.small_tag, "<final_step>", None))
    else:
        assert small_meta is not None
        eval_specs.append((args.small_tag, str(small_meta[1]["step"]), None))
    if args.dry_run and large_meta is None:
        eval_specs.append((args.large_tag, "<final_step>", None))
    else:
        assert large_meta is not None
        eval_specs.append((args.large_tag, str(large_meta[1]["step"]), None))
    if args.dry_run and nested_meta is None:
        eval_specs.append((args.nested_tag, "<final_step>", None))
        eval_specs.append((args.nested_tag, "<final_step>", 1))
    else:
        assert nested_meta is not None
        nested_step = str(nested_meta[1]["step"])
        eval_specs.append((args.nested_tag, nested_step, None))
        eval_specs.append((args.nested_tag, nested_step, 1))

    for tag, step, nested_kfront in eval_specs:
        run(core_eval_cmd(args, tag, step, nested_kfront=nested_kfront), env, args.dry_run)


if __name__ == "__main__":
    main()
