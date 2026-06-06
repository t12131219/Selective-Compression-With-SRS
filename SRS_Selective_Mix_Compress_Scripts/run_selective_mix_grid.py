#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run a parameter grid over srs_selective_mix_compress.py.

This driver expands multiple score models, compression codecs, top-percent
values, and lossy-strength values into repeated calls to the selective-mix
script. It is intended for sweeping compression settings after SRS checkpoints
are already available.

Example:
  python SRS_Selective_Mix_Compress_Scripts/run_selective_mix_grid.py \
    --dataset ETTh1.csv \
    --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
    --checkpoints PatchTST_SRS=path/to/patchtst.pth,Crossformer_SRS=path/to/crossformer.pth \
    --lossy-codecs dct_trunc,fft_trunc,paa \
    --top-percents 10,20,30 \
    --lossy-strengths 0.01,0.05,0.1 \
    --horizons 96
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
TFB_ROOT = SCRIPT_DIR.parent
SELECTIVE_SCRIPT = SCRIPT_DIR / "srs_selective_mix_compress.py"

SRS_MODELS = ("PatchTST_SRS", "Crossformer_SRS", "PatchMLP_SRS", "xPatch_SRS")
PREDICT_MODELS_BY_SCORE = {
    "PatchTST_SRS": ("PatchTST", "PatchTST_SRS"),
    "Crossformer_SRS": ("Crossformer", "Crossformer_SRS"),
    "PatchMLP_SRS": ("PatchMLP", "PatchMLP_SRS"),
    "xPatch_SRS": ("xPatch", "xPatch_SRS"),
}
LOSSLESS_CODECS = ("gzip", "lz4", "snappy", "gorilla")
LOSSY_CODECS = (
    "dct_trunc",
    "fft_trunc",
    "dwt_trunc",
    "paa",
    "pla_sliding",
    "rdp_simplification",
    "tdsam",
    "zfp",
    "sz",
)
LOSSY_STRENGTH_SEMANTICS = ("native", "compression_level", "fidelity_level")


def parse_str_list(raw: Optional[str]) -> List[str]:
    if raw is None:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_float_list(raw: Optional[str]) -> List[float]:
    return [float(x) for x in parse_str_list(raw)]


def parse_checkpoint_map(raw: Optional[str]) -> Dict[str, str]:
    if not raw:
        return {}
    mapping: Dict[str, str] = {}
    for item in parse_str_list(raw):
        if "=" not in item:
            raise ValueError("--checkpoints items must use MODEL=/path/to/checkpoint.pth")
        model, path = item.split("=", 1)
        model = model.strip()
        if model not in SRS_MODELS:
            raise ValueError(f"Unknown SRS model in --checkpoints: {model}")
        mapping[model] = path.strip()
    return mapping


def slug(value: object) -> str:
    return str(value).replace(".", "p").replace("-", "m").replace("/", "_")


def predict_models_for_group(models: Sequence[str], raw_predict_models: str) -> Optional[str]:
    if raw_predict_models == "corresponding":
        return "corresponding"

    requested = parse_str_list(raw_predict_models)
    allowed_by_model = [set(PREDICT_MODELS_BY_SCORE[model]) for model in models]
    common_allowed = set.intersection(*allowed_by_model)
    selected = [model for model in requested if model in common_allowed]
    return ",".join(selected) if selected else None


def model_groups(models: Sequence[str], mode: str, raw_predict_models: str) -> List[Tuple[str, List[str], str]]:
    if mode == "grouped" and raw_predict_models != "corresponding":
        grouped_predict_models = predict_models_for_group(models, raw_predict_models)
        if grouped_predict_models is None and len(models) > 1:
            return model_groups(models, "separate", raw_predict_models)

    if mode == "grouped":
        predict_models = predict_models_for_group(models, raw_predict_models)
        if predict_models is None:
            raise ValueError(
                f"--predict-models {raw_predict_models!r} has no compatible model for "
                f"--score-models {','.join(models)}"
            )
        return [("models_" + "_".join(models), list(models), predict_models)]
    if mode == "separate":
        groups: List[Tuple[str, List[str], str]] = []
        for model in models:
            predict_models = predict_models_for_group([model], raw_predict_models)
            if predict_models is None:
                raise ValueError(
                    f"--predict-models {raw_predict_models!r} has no compatible model for {model}."
                )
            groups.append((model, [model], predict_models))
        return groups
    raise ValueError(f"Unsupported --model-run-mode: {mode}")


def add_optional(cmd: List[str], name: str, value: Optional[object]) -> None:
    if value is not None:
        cmd.extend([name, str(value)])


def checkpoint_arg_for(models: Sequence[str], checkpoints: Dict[str, str]) -> Optional[str]:
    if not checkpoints:
        return None
    missing = [model for model in models if model not in checkpoints]
    if missing:
        raise ValueError(f"Missing checkpoint(s) for selected model(s): {','.join(missing)}")
    return ",".join(f"{model}={checkpoints[model]}" for model in models)


def partial_checkpoint_arg_for(models: Sequence[str], checkpoints: Dict[str, str]) -> Optional[str]:
    selected = [model for model in models if model in checkpoints]
    if not selected:
        return None
    return ",".join(f"{model}={checkpoints[model]}" for model in selected)


def build_command(
    args: argparse.Namespace,
    models: Sequence[str],
    predict_models: str,
    lossless_codec: str,
    lossy_codec: str,
    top_percent: Optional[float],
    lossy_strength: float,
    output_dir: Path,
    generated_prefix: str,
) -> List[str]:
    cmd = [
        sys.executable,
        str(SELECTIVE_SCRIPT),
        "--dataset",
        args.dataset,
        "--output-dir",
        str(output_dir),
        "--generated-prefix",
        generated_prefix,
        "--score-models",
        ",".join(models),
        "--predict-models",
        predict_models,
        "--lossless-codec",
        lossless_codec,
        "--lossless-gzip-level",
        str(args.lossless_gzip_level),
        "--lossy-codec",
        lossy_codec,
        "--lossy-strength",
        str(lossy_strength),
        "--lossy-strength-semantics",
        args.lossy_strength_semantics,
        "--lossy-error-mode",
        args.lossy_error_mode,
        "--lossy-wavelet",
        args.lossy_wavelet,
        "--horizons",
        args.horizons,
        "--seed",
        str(args.seed),
    ]

    checkpoints_arg = (
        partial_checkpoint_arg_for(models, args.checkpoint_map)
        if args.train_srs
        else checkpoint_arg_for(models, args.checkpoint_map)
    )
    if checkpoints_arg:
        cmd.extend(["--checkpoints", checkpoints_arg])
    if top_percent is not None:
        cmd.extend(["--top-percent", str(top_percent)])
    add_optional(cmd, "--score-threshold", args.score_threshold)
    add_optional(cmd, "--segment-len", args.segment_len)
    add_optional(cmd, "--srs-hidden-size", args.srs_hidden_size)
    add_optional(cmd, "--srs-patch-num", args.srs_patch_num)
    add_optional(cmd, "--predict-patience", args.predict_patience)
    add_optional(cmd, "--predict-num-epochs", args.predict_num_epochs)
    if args.train_srs:
        cmd.append("--train-srs")
        cmd.extend(["--train-srs-models", args.train_srs_models or ",".join(models)])
    add_optional(cmd, "--srs-checkpoint-dir", args.srs_checkpoint_dir)
    add_optional(cmd, "--srs-patience", args.srs_patience)
    add_optional(cmd, "--srs-num-epochs", args.srs_num_epochs)
    if args.dry_run_selective:
        cmd.append("--dry-run")
    return cmd


def iter_runs(args: argparse.Namespace) -> Iterable[Dict[str, object]]:
    for group_name, models, predict_models in model_groups(
        args.score_models,
        args.model_run_mode,
        args.predict_models,
    ):
        for lossless_codec, lossy_codec, top_percent, lossy_strength in itertools.product(
            args.lossless_codecs,
            args.lossy_codecs,
            args.top_percents,
            args.lossy_strengths,
        ):
            prefix = (
                f"{args.generated_prefix}_{slug(group_name)}"
                f"_{lossless_codec}_{lossy_codec}"
                f"_p{slug(top_percent)}_s{slug(lossy_strength)}"
            )
            run_dir = Path(args.output_dir)
            if args.separate_output_dirs:
                run_dir = run_dir / prefix
            yield {
                "group_name": group_name,
                "models": models,
                "predict_models": predict_models,
                "lossless_codec": lossless_codec,
                "lossy_codec": lossy_codec,
                "top_percent": top_percent,
                "lossy_strength": lossy_strength,
                "output_dir": run_dir,
                "generated_prefix": prefix,
            }


def write_summary(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_index",
        "status",
        "returncode",
        "elapsed_s",
        "group_name",
        "score_models",
        "predict_models",
        "lossless_codec",
        "lossy_codec",
        "top_percent",
        "lossy_strength",
        "lossy_strength_semantics",
        "train_srs",
        "train_srs_models",
        "output_dir",
        "generated_prefix",
        "command",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Grid runner for srs_selective_mix_compress.py.")
    parser.add_argument("--dataset", default="ETTh1.csv")
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR / "result" / "grid_runs"))
    parser.add_argument("--generated-prefix", default="srs_mix_grid")
    parser.add_argument("--score-models", default="PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS")
    parser.add_argument("--model-run-mode", default="grouped", choices=["grouped", "separate"])
    parser.add_argument("--checkpoints", default=None, help="Comma-separated MODEL=/path/to/checkpoint.pth entries.")
    parser.add_argument("--predict-models", default="corresponding")
    parser.add_argument("--horizons", default="96")
    parser.add_argument("--top-percents", "--op-percents", dest="top_percents", default="20")
    parser.add_argument("--score-threshold", type=float, default=None, help="Softmax-normalized threshold in [0, 1].")
    parser.add_argument("--lossless-codecs", default="gzip", help=f"Choices: {','.join(LOSSLESS_CODECS)}")
    parser.add_argument("--lossless-gzip-level", type=int, default=6)
    parser.add_argument("--lossy-codecs", default="dct_trunc", help=f"Choices: {','.join(LOSSY_CODECS)}")
    parser.add_argument("--lossy-strengths", default="0.05")
    parser.add_argument("--lossy-strength-semantics", default="native", choices=LOSSY_STRENGTH_SEMANTICS)
    parser.add_argument("--lossy-error-mode", default="absolute", choices=["absolute", "relative_range"])
    parser.add_argument("--lossy-wavelet", default="db4")
    parser.add_argument("--segment-len", type=int, default=None)
    parser.add_argument("--srs-hidden-size", type=int, default=None)
    parser.add_argument("--srs-patch-num", type=int, default=None)
    parser.add_argument("--train-srs", action="store_true", help="Pass --train-srs to srs_selective_mix_compress.py.")
    parser.add_argument("--train-srs-models", default=None, help="Comma-separated SRS models to train. Defaults to the current grid run's score models.")
    parser.add_argument("--srs-checkpoint-dir", default=None, help="Directory used by srs_selective_mix_compress.py to collect trained checkpoints.")
    parser.add_argument("--srs-patience", type=int, default=None, help="Override patience in SRS training commands.")
    parser.add_argument("--srs-num-epochs", type=int, default=None, help="Override num_epochs in SRS training commands.")
    parser.add_argument("--predict-patience", type=int, default=None)
    parser.add_argument("--predict-num-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--separate-output-dirs", action="store_true", help="Write each run into its own output subdirectory.")
    parser.add_argument("--continue-on-error", action="store_true", help="Keep running later combinations if one command fails.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument("--dry-run-selective", action="store_true", help="Pass --dry-run to srs_selective_mix_compress.py.")
    parser.add_argument("--summary-csv", default=None)
    args = parser.parse_args()

    args.score_models = parse_str_list(args.score_models)
    unknown_models = [m for m in args.score_models if m not in SRS_MODELS]
    if unknown_models:
        raise ValueError(f"Unknown score model(s): {unknown_models}")
    args.lossless_codecs = parse_str_list(args.lossless_codecs)
    unknown_lossless = [c for c in args.lossless_codecs if c not in LOSSLESS_CODECS]
    if unknown_lossless:
        raise ValueError(f"Unknown lossless codec(s): {unknown_lossless}")
    args.lossy_codecs = parse_str_list(args.lossy_codecs)
    unknown_lossy = [c for c in args.lossy_codecs if c not in LOSSY_CODECS]
    if unknown_lossy:
        raise ValueError(f"Unknown lossy codec(s): {unknown_lossy}")
    args.top_percents = parse_float_list(args.top_percents)
    args.lossy_strengths = parse_float_list(args.lossy_strengths)
    args.checkpoint_map = parse_checkpoint_map(args.checkpoints)
    if args.train_srs_models:
        unknown_train_models = [m for m in parse_str_list(args.train_srs_models) if m not in SRS_MODELS]
        if unknown_train_models:
            raise ValueError(f"Unknown train SRS model(s): {unknown_train_models}")

    if args.score_threshold is not None and not 0.0 <= args.score_threshold <= 1.0:
        raise ValueError("--score-threshold uses softmax-normalized scores and must be in [0, 1].")
    if not args.top_percents and args.score_threshold is None:
        raise ValueError("Set --top-percents/--op-percents or --score-threshold.")
    if not args.lossy_strengths:
        raise ValueError("Set at least one --lossy-strengths value.")

    runs = list(iter_runs(args))
    summary_path = Path(args.summary_csv) if args.summary_csv else Path(args.output_dir) / "grid_run_summary.csv"
    summary_rows: List[Dict[str, object]] = []

    print(f"Prepared {len(runs)} selective-mix run(s).")
    for i, run in enumerate(runs, start=1):
        output_dir = Path(run["output_dir"])
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_command(
            args,
            run["models"],  # type: ignore[arg-type]
            str(run["predict_models"]),
            str(run["lossless_codec"]),
            str(run["lossy_codec"]),
            run["top_percent"],  # type: ignore[arg-type]
            float(run["lossy_strength"]),
            output_dir,
            str(run["generated_prefix"]),
        )
        printable = " ".join(shlex.quote(x) for x in cmd)
        print(f"[{i}/{len(runs)}] {printable}")

        start = time.perf_counter()
        status = "dry-run"
        returncode = 0
        if not args.dry_run:
            completed = subprocess.run(cmd, cwd=str(TFB_ROOT))
            returncode = int(completed.returncode)
            status = "ok" if returncode == 0 else "failed"
        elapsed = time.perf_counter() - start

        summary_rows.append(
            {
                "run_index": i,
                "status": status,
                "returncode": returncode,
                "elapsed_s": f"{elapsed:.3f}",
                "group_name": run["group_name"],
                "score_models": ",".join(run["models"]),  # type: ignore[arg-type]
                "predict_models": run["predict_models"],
                "lossless_codec": run["lossless_codec"],
                "lossy_codec": run["lossy_codec"],
                "top_percent": run["top_percent"],
                "lossy_strength": run["lossy_strength"],
                "lossy_strength_semantics": args.lossy_strength_semantics,
                "train_srs": args.train_srs,
                "train_srs_models": args.train_srs_models or ",".join(run["models"]),  # type: ignore[arg-type]
                "output_dir": str(output_dir),
                "generated_prefix": run["generated_prefix"],
                "command": printable,
            }
        )
        write_summary(summary_path, summary_rows)

        if returncode != 0 and not args.continue_on_error:
            print(f"Stopped after failed run {i}. Summary: {summary_path}", file=sys.stderr)
            return returncode

    print(f"Saved grid summary: {summary_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)


'''

python SRS_Selective_Mix_Compress_Scripts/run_selective_mix_grid.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
  --checkpoints PatchTST_SRS=/path/patchtst.pth,Crossformer_SRS=/path/crossformer.pth,PatchMLP_SRS=/path/patchmlp.pth,xPatch_SRS=/path/xpatch.pth \
  --predict-models PatchTST,Crossformer,PatchMLP,xPatch \
  --lossless-codecs gzip \
  --lossy-codecs dct_trunc,fft_trunc,paa \
  --top-percents 10,20,30 \
  --lossy-strengths 0.01,0.05,0.1 \
  --horizons 96

  ------------

python SRS_Selective_Mix_Compress_Scripts/run_selective_mix_grid.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS,Crossformer_SRS \
  --lossy-codecs dct_trunc,paa \
  --top-percents 10,20 \
  --lossy-strengths 0.01,0.05 \
  --horizons 96 \
  --dry-run

  
  ------------
python SRS_Selective_Mix_Compress_Scripts/run_selective_mix_grid.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
  --predict-models PatchTST,Crossformer,PatchMLP,xPatch \
  --lossless-codecs gzip \
  --lossy-codecs dct_trunc,fft_trunc,paa \
  --top-percents 10,20,30 \
  --lossy-strengths 0.01,0.05,0.1 \
  --horizons 96
'''
