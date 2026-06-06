#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train SRS models, save their Score-MLP checkpoints, then run selective mixing.

This driver relies on the environment-gated checkpoint hook in
ts_benchmark.baselines.deep_forecasting_model_base.DeepForecastingModelBase.
It trains the selected SRS models for each requested horizon, collects the
freshly saved .pth files, and passes them to srs_selective_mix_compress.py via
--checkpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
TFB_ROOT = SCRIPT_DIR.parent
ETTH1_SCRIPT_DIR = TFB_ROOT / "scripts" / "multivariate_forecast" / "ETTh1_script"
SELECTIVE_SCRIPT = SCRIPT_DIR / "srs_selective_mix_compress.py"

SRS_SCRIPT_BY_MODEL = {
    "PatchTST_SRS": "PatchTST_SRS.sh",
    "Crossformer_SRS": "Crossformer_SRS.sh",
    "PatchMLP_SRS": "PatchMLP_SRS.sh",
    "xPatch_SRS": "xPatch_SRS.sh",
}


def parse_csv(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_horizons(raw: str) -> List[int]:
    return [int(x) for x in parse_csv(raw)]


def read_script_commands(script_path: Path, horizon: int) -> List[List[str]]:
    commands: List[List[str]] = []
    for line in script_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or not line.startswith("python "):
            continue
        parts = shlex.split(line)
        if "--strategy-args" not in parts:
            continue
        strategy_args = json.loads(parts[parts.index("--strategy-args") + 1])
        if int(strategy_args.get("horizon")) == horizon:
            commands.append(parts)
    return commands


def newest_checkpoint(checkpoint_dir: Path, model: str, since: float) -> Optional[Path]:
    candidates = [
        p
        for p in checkpoint_dir.glob(f"{model}*.pth")
        if p.is_file() and p.stat().st_mtime >= since
    ]
    if not candidates:
        candidates = [p for p in checkpoint_dir.glob(f"{model}*.pth") if p.is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def train_one_model(model: str, horizon: int, checkpoint_dir: Path, dry_run: bool) -> Path:
    script = ETTH1_SCRIPT_DIR / SRS_SCRIPT_BY_MODEL[model]
    commands = read_script_commands(script, horizon)
    if not commands:
        raise ValueError(f"No training command found for {model}, horizon={horizon} in {script}")

    latest: Optional[Path] = None
    for cmd in commands:
        env = os.environ.copy()
        env["SRS_CHECKPOINT_DIR"] = str(checkpoint_dir)
        env["SRS_CHECKPOINT_TAG"] = f"h{horizon}"
        since = time.time()
        printable = " ".join(shlex.quote(x) for x in cmd)
        if dry_run:
            print(f"DRY-RUN train {model} h{horizon}: {printable}")
            continue
        subprocess.run(cmd, cwd=str(TFB_ROOT), env=env, check=True)
        latest = newest_checkpoint(checkpoint_dir, model, since)
        if latest is None:
            raise RuntimeError(f"Training finished but no checkpoint was saved for {model}, horizon={horizon}")
    if dry_run:
        return checkpoint_dir / f"{model}_h{horizon}_DRY_RUN.pth"
    if latest is None:
        raise RuntimeError(f"No checkpoint collected for {model}, horizon={horizon}")
    return latest


def add_optional(cmd: List[str], name: str, value: Optional[object]) -> None:
    if value is not None:
        cmd.extend([name, str(value)])


def run_selective_mix(
    args: argparse.Namespace,
    horizon: int,
    score_models: Sequence[str],
    checkpoint_map: Dict[str, Path],
) -> None:
    checkpoints_arg = ",".join(f"{model}={checkpoint_map[model]}" for model in score_models)
    output_dir = Path(args.output_dir)
    if len(args.horizons_list) > 1:
        output_dir = output_dir / f"h{horizon}"

    cmd = [
        sys.executable,
        str(SELECTIVE_SCRIPT),
        "--dataset",
        args.dataset,
        "--score-models",
        ",".join(score_models),
        "--checkpoints",
        checkpoints_arg,
        "--predict-models",
        args.predict_models,
        "--lossless-codec",
        args.lossless_codec,
        "--lossless-gzip-level",
        str(args.lossless_gzip_level),
        "--lossy-codec",
        args.lossy_codec,
        "--lossy-strength",
        str(args.lossy_strength),
        "--lossy-error-mode",
        args.lossy_error_mode,
        "--lossy-wavelet",
        args.lossy_wavelet,
        "--horizons",
        str(horizon),
        "--output-dir",
        str(output_dir),
    ]
    add_optional(cmd, "--top-percent", args.top_percent)
    add_optional(cmd, "--score-threshold", args.score_threshold)
    if args.dry_run_selective:
        cmd.append("--dry-run")

    printable = " ".join(shlex.quote(x) for x in cmd)
    if args.dry_run:
        print(f"DRY-RUN selective h{horizon}: {printable}")
        return
    subprocess.run(cmd, cwd=str(TFB_ROOT), check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train SRS checkpoints, then run selective mixed compression.")
    parser.add_argument("--dataset", default="ETTh1.csv")
    parser.add_argument("--score-models", default="PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS")
    parser.add_argument("--predict-models", default="corresponding")
    parser.add_argument("--horizons", default="96")
    parser.add_argument("--checkpoint-dir", default=str(SCRIPT_DIR / "result" / "trained_checkpoints"))
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR / "result"))
    parser.add_argument("--top-percent", type=float, default=None)
    parser.add_argument("--score-threshold", type=float, default=None)
    parser.add_argument("--lossless-codec", default="gzip", choices=["gzip", "lz4", "snappy", "gorilla"])
    parser.add_argument("--lossless-gzip-level", type=int, default=6)
    parser.add_argument(
        "--lossy-codec",
        default="dct_trunc",
        choices=["dct_trunc", "fft_trunc", "dwt_trunc", "paa", "pla_sliding", "rdp_simplification", "zfp", "sz"],
    )
    parser.add_argument("--lossy-strength", type=float, default=0.05)
    parser.add_argument("--lossy-error-mode", default="absolute", choices=["absolute", "relative_range"])
    parser.add_argument("--lossy-wavelet", default="db4")
    parser.add_argument("--dry-run", action="store_true", help="Print training and selective commands without running them.")
    parser.add_argument("--dry-run-selective", action="store_true", help="Train models, but pass --dry-run to selective script.")
    args = parser.parse_args()

    score_models = parse_csv(args.score_models)
    unknown = [m for m in score_models if m not in SRS_SCRIPT_BY_MODEL]
    if unknown:
        raise ValueError(f"Unknown SRS score model(s): {unknown}")
    if args.top_percent is None and args.score_threshold is None:
        raise ValueError("Set at least one of --top-percent or --score-threshold.")

    args.horizons_list = parse_horizons(args.horizons)
    base_checkpoint_dir = Path(args.checkpoint_dir)

    for horizon in args.horizons_list:
        checkpoint_dir = base_checkpoint_dir / f"h{horizon}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_map: Dict[str, Path] = {}
        for model in score_models:
            checkpoint_map[model] = train_one_model(model, horizon, checkpoint_dir, args.dry_run)
            print(f"{model} h{horizon} checkpoint: {checkpoint_map[model]}")
        run_selective_mix(args, horizon, score_models, checkpoint_map)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

'''

python SRS_Selective_Mix_Compress_Scripts/train_then_selective_mix.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
  --predict-models corresponding \
  --horizons 96 \
  --top-percent 20 \
  --lossless-codec gzip \
  --lossless-gzip-level 6 \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --output-dir SRS_Selective_Mix_Compress_Scripts/result

--------------

python SRS_Selective_Mix_Compress_Scripts/train_then_selective_mix.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS \
  --predict-models PatchTST \
  --horizons 96 \
  --top-percent 20 \
  --lossless-codec gzip \
  --lossless-gzip-level 6 \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --output-dir SRS_Selective_Mix_Compress_Scripts/result

'''