#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run selective mixed compression experiments driven by SRS score MLPs.

The script can:
  1. Optionally launch the ETTh1 SRS training scripts.
  2. Load scorer_select MLP weights from SRS checkpoints when available.
  3. Select top-N-percent segments, segments above a score threshold, or both.
  4. Reconstruct only the TFB train split with:
       - all lossless compression
       - all lossy compression
       - random mixed selection
       - SRS-score mixed selection
  5. Run TFB forecasting models on CSV files whose train split is reconstructed
     and whose test split remains the original uncompressed data.
  6. Write TFB-like metric summaries and compression-benchmark-like rows.

Example:
  python SRS_Selective_Mix_Compress_Scripts/srs_selective_mix_compress.py \
    --dataset ETTh1.csv \
    --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
    --checkpoints PatchTST_SRS=checkpoints/PatchTST_SRS_h96.pth \
    --top-percent 20 \
    --predict-models corresponding \
    --horizons 96
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import os
import random
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
TFB_ROOT = SCRIPT_DIR.parent
BENCHMARK_DIR = TFB_ROOT / "Compress_Test_Sripts"
CONFIG_DIR = TFB_ROOT / "config"
if str(BENCHMARK_DIR) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_DIR))

from forecasting_compression_benchmark import (  # noqa: E402
    codec_dct_keep_ratio,
    codec_dwt_keep_ratio,
    codec_fft_keep_ratio,
    codec_gorilla_values,
    codec_gzip,
    codec_lz4,
    codec_paa,
    codec_rdp_simplification,
    codec_sliding_pla,
    codec_snappy,
    codec_sz,
    codec_zfp,
    reconstruction_metrics,
)


SRS_SCRIPT_BY_MODEL = {
    "PatchTST_SRS": "PatchTST_SRS.sh",
    "Crossformer_SRS": "Crossformer_SRS.sh",
    "PatchMLP_SRS": "PatchMLP_SRS.sh",
    "xPatch_SRS": "xPatch_SRS.sh",
}

CORRESPONDING_MODELS = {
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
KEEP_RATIO_LOSSY_CODECS = ("dct_trunc", "fft_trunc", "dwt_trunc", "paa")
ERROR_BOUND_LOSSY_CODECS = ("pla_sliding", "rdp_simplification", "tdsam", "zfp", "sz")
LOSSY_STRENGTH_SEMANTICS = ("native", "compression_level", "fidelity_level")

BASE_SCRIPT_BY_MODEL = {
    "PatchTST": "PatchTST.sh",
    "Crossformer": "Crossformer.sh",
    "PatchMLP": "PatchMLP.sh",
    "xPatch": "xPatch.sh",
    "PatchTST_SRS": "PatchTST_SRS.sh",
    "Crossformer_SRS": "Crossformer_SRS.sh",
    "PatchMLP_SRS": "PatchMLP_SRS.sh",
    "xPatch_SRS": "xPatch_SRS.sh",
}


@dataclass
class Segment:
    column: str
    start: int
    end: int
    score: float
    threshold_score: float


@dataclass
class ForecastSeries:
    name: str
    value_col: str
    row_index: np.ndarray


@dataclass
class ScorerMLP:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray
    source: str

    @property
    def patch_len(self) -> int:
        return int(self.w1.shape[1])

    def score_patch(self, patch: np.ndarray) -> float:
        x = np.asarray(patch, dtype=np.float32).reshape(1, -1)
        h = np.maximum(0.0, x @ self.w1.T + self.b1)
        out = h @ self.w2.T + self.b2
        return float(np.max(out))

    def threshold_score_patch(self, patch: np.ndarray) -> float:
        x = np.asarray(patch, dtype=np.float32).reshape(1, -1)
        h = np.maximum(0.0, x @ self.w1.T + self.b1)
        out = h @ self.w2.T + self.b2
        shifted = out - np.max(out, axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        return float(np.max(probs))


def parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


TIME_COLUMN_NAMES = {"date", "time", "timestamp", "datetime"}


def first_existing_column(df: pd.DataFrame, names: Sequence[str]) -> Optional[str]:
    lower_to_actual = {str(c).lower(): str(c) for c in df.columns}
    for name in names:
        if name.lower() in lower_to_actual:
            return lower_to_actual[name.lower()]
    return None


def forecasting_series_specs(df: pd.DataFrame) -> List[ForecastSeries]:
    value_col = first_existing_column(df, ["data", "value", "target", "y"])
    series_col = first_existing_column(df, ["cols", "series", "series_id", "unique_id", "item_id"])

    if value_col and series_col and pd.api.types.is_numeric_dtype(df[value_col]):
        specs: List[ForecastSeries] = []
        for series_name, group in df.groupby(series_col, sort=True):
            specs.append(ForecastSeries(str(series_name), str(value_col), group.index.to_numpy()))
        if specs:
            return specs

    if value_col and pd.api.types.is_numeric_dtype(df[value_col]):
        return [ForecastSeries(str(value_col), str(value_col), df.index.to_numpy())]

    ignored = set(TIME_COLUMN_NAMES)
    if series_col:
        ignored.add(series_col.lower())
    numeric_cols = [
        str(c)
        for c in df.select_dtypes(include=[np.number]).columns
        if str(c).lower() not in ignored
    ]
    if not numeric_cols:
        raise ValueError("No numeric forecasting series found after ignoring date/time columns.")
    return [ForecastSeries(col, col, df.index.to_numpy()) for col in numeric_cols]


def value_columns(series_specs: Sequence[ForecastSeries]) -> List[str]:
    return sorted({spec.value_col for spec in series_specs})


def newest_report(save_dir: Path, since: float) -> Optional[Path]:
    reports = [p for p in save_dir.glob("test_report*.csv") if p.stat().st_mtime >= since]
    if not reports:
        reports = list(save_dir.glob("test_report*.csv"))
    return max(reports, key=lambda p: p.stat().st_mtime) if reports else None


def load_strategy_args(config_path: str) -> Dict[str, Any]:
    path = CONFIG_DIR / config_path
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    return dict(config["evaluation_config"]["strategy_args"])


def scalar_config_value(config_value: Any, series_name: str) -> Any:
    if isinstance(config_value, dict):
        if series_name in config_value:
            return config_value[series_name]
        if "__default__" in config_value:
            return config_value["__default__"]
        raise ValueError(f"Config value for {series_name} is missing and no __default__ is set.")
    return config_value


def tfb_series_length(df: pd.DataFrame) -> int:
    series_col = first_existing_column(df, ["cols", "series", "series_id", "unique_id", "item_id"])
    if series_col:
        return int(df[series_col].value_counts().max())
    return int(len(df))


def train_rows_for_tfb_split(df: pd.DataFrame, tv_ratio: float) -> Tuple[pd.DataFrame, int, int]:
    series_len = tfb_series_length(df)
    train_len = int(float(tv_ratio) * series_len)
    if train_len <= 0 or train_len >= series_len:
        raise ValueError(f"Invalid TFB train/test split: train_len={train_len}, series_len={series_len}")

    series_col = first_existing_column(df, ["cols", "series", "series_id", "unique_id", "item_id"])
    if series_col:
        train_mask = df.groupby(series_col).cumcount() < train_len
        train_df = df.loc[train_mask].copy()
    else:
        train_df = df.iloc[:train_len].copy()
    return train_df, train_len, series_len


def merge_reconstructed_train(
    original_df: pd.DataFrame,
    train_reconstructed: pd.DataFrame,
    series_specs: Sequence[ForecastSeries],
) -> pd.DataFrame:
    merged = original_df.copy()
    cols = value_columns(series_specs)
    merged.loc[train_reconstructed.index, cols] = train_reconstructed[cols]
    return merged


def load_torch_checkpoint(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise ValueError(
            f"Checkpoint not found: {path}. "
            "Pass a real trained SRS checkpoint path, or omit --checkpoint to run with the fallback scorer."
        )
    import torch

    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
        return obj
    raise TypeError(f"Unsupported checkpoint object type: {type(obj)!r}")


def find_scorer_from_state_dict(state: Dict[str, Any]) -> ScorerMLP:
    arrays: Dict[str, np.ndarray] = {}
    for key, value in state.items():
        if "scorer_select" not in key:
            continue
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        arrays[key] = np.asarray(value)

    candidates: List[Tuple[str, str, str, str]] = []
    for key in arrays:
        if not key.endswith("scorer_select.0.weight"):
            continue
        prefix = key[: -len("0.weight")]
        k_b1 = prefix + "0.bias"
        k_w2 = prefix + "2.weight"
        k_b2 = prefix + "2.bias"
        if k_b1 in arrays and k_w2 in arrays and k_b2 in arrays:
            candidates.append((key, k_b1, k_w2, k_b2))

    if not candidates:
        raise ValueError("No scorer_select MLP weights found in checkpoint.")

    # Prefer the first scorer in the checkpoint. PatchMLP_SRS may have several branches;
    # choosing one keeps the selector deterministic and easy to compare.
    k_w1, k_b1, k_w2, k_b2 = sorted(candidates)[0]
    return ScorerMLP(arrays[k_w1], arrays[k_b1], arrays[k_w2], arrays[k_b2], k_w1)


def initialized_scorer(patch_len: int, hidden_size: int, patch_num: int, seed: int) -> ScorerMLP:
    rng = np.random.default_rng(seed)
    scale1 = 1.0 / math.sqrt(max(1, patch_len))
    scale2 = 1.0 / math.sqrt(max(1, hidden_size))
    return ScorerMLP(
        rng.normal(0.0, scale1, size=(hidden_size, patch_len)).astype(np.float32),
        np.zeros(hidden_size, dtype=np.float32),
        rng.normal(0.0, scale2, size=(patch_num, hidden_size)).astype(np.float32),
        np.zeros(patch_num, dtype=np.float32),
        "random_initialized_no_checkpoint",
    )


def load_scorer(args: argparse.Namespace, checkpoint: Optional[str], score_model: str) -> ScorerMLP:
    if checkpoint:
        scorer = find_scorer_from_state_dict(load_torch_checkpoint(Path(checkpoint)))
        scorer.source = str(checkpoint) + "::" + scorer.source
        return scorer
    seed = args.seed + sorted(SRS_SCRIPT_BY_MODEL).index(score_model)
    return initialized_scorer(args.segment_len, args.srs_hidden_size, args.srs_patch_num, seed)


def make_lossless_codec(name: str, level: int) -> Tuple[Callable[[np.ndarray], bytes], Callable[[bytes], np.ndarray], str]:
    if name == "gzip":
        return (*codec_gzip(level), f"level={level}")
    if name == "lz4":
        return (*codec_lz4(), "default")
    if name == "snappy":
        return (*codec_snappy(), "default")
    if name == "gorilla":
        return (*codec_gorilla_values(), "values-only,f64")
    raise ValueError(f"Unsupported lossless codec: {name}")


def lossy_error_bound(payload: np.ndarray, strength: float, error_mode: str) -> float:
    if error_mode == "absolute":
        return float(strength)
    if error_mode == "relative_range":
        data_range = float(np.nanmax(payload) - np.nanmin(payload)) if len(payload) else 0.0
        if not np.isfinite(data_range) or data_range <= 0.0:
            data_range = 1.0
        return float(strength) * data_range
    raise ValueError(f"Unsupported lossy error mode: {error_mode}")


def effective_lossy_strength(name: str, strength: float, semantics: str) -> float:
    if semantics == "native":
        return float(strength)
    if semantics == "compression_level":
        if name in KEEP_RATIO_LOSSY_CODECS:
            return max(1e-12, 1.0 - float(strength))
        return float(strength)
    if semantics == "fidelity_level":
        if name in ERROR_BOUND_LOSSY_CODECS:
            return max(0.0, 1.0 - float(strength))
        return float(strength)
    raise ValueError(f"Unsupported lossy strength semantics: {semantics}")


def lossy_strength_setting(semantics: str, requested: float, effective: float) -> str:
    if semantics == "native":
        return ""
    return f",strength_semantics={semantics},requested_strength={requested:g},effective_strength={effective:g}"


def serialize_npz(**arrays: Any) -> bytes:
    bio = io.BytesIO()
    np.savez_compressed(bio, **arrays)
    return bio.getvalue()


def deserialize_npz(blob: bytes) -> Dict[str, np.ndarray]:
    bio = io.BytesIO(blob)
    with np.load(bio, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def tdsam_key_indices(x: np.ndarray, lambda_val: float) -> np.ndarray:
    n = len(x)
    if n == 0:
        return np.asarray([], dtype=np.int32)
    if n == 1:
        return np.asarray([0], dtype=np.int32)

    threshold = max(0.0, float(lambda_val))
    key_indices = [0, n - 1]
    for i in range(1, n - 1):
        is_peak = x[i] > (x[i - 1] + threshold) and x[i] > (x[i + 1] + threshold)
        is_valley = x[i] < (x[i - 1] - threshold) and x[i] < (x[i + 1] - threshold)
        high_curvature = abs(x[i + 1] - 2 * x[i] + x[i - 1]) > threshold
        if is_peak or is_valley or high_curvature:
            key_indices.append(i)
    return np.asarray(sorted(set(key_indices)), dtype=np.int32)


def codec_tdsam(lambda_val: float):
    def enc(x: np.ndarray) -> bytes:
        x64 = np.asarray(x, dtype=np.float64).reshape(-1)
        idx = tdsam_key_indices(x64, lambda_val)
        vals = x64[idx].astype(np.float64) if len(idx) else np.asarray([], dtype=np.float64)
        return serialize_npz(
            n=np.asarray([len(x64)], dtype=np.int64),
            lambda_val=np.asarray([float(lambda_val)], dtype=np.float64),
            idx=idx,
            vals=vals,
        )

    def dec(blob: bytes) -> np.ndarray:
        d = deserialize_npz(blob)
        n = int(d["n"][0])
        if n == 0:
            return np.asarray([], dtype=np.float64)
        idx = d["idx"].astype(np.int64)
        vals = d["vals"].astype(np.float64)
        if len(idx) == 0:
            return np.zeros(n, dtype=np.float64)
        if len(idx) == 1:
            return np.full(n, vals[0], dtype=np.float64)
        return np.interp(np.arange(n), idx, vals).astype(np.float64)

    return enc, dec


def make_lossy_codec(
    name: str,
    strength: float,
    payload: np.ndarray,
    error_mode: str,
    wavelet: str,
    strength_semantics: str,
) -> Tuple[Callable[[np.ndarray], bytes], Callable[[bytes], np.ndarray], str]:
    codec_strength = effective_lossy_strength(name, strength, strength_semantics)
    strength_note = lossy_strength_setting(strength_semantics, strength, codec_strength)
    if name == "dct_trunc":
        return (*codec_dct_keep_ratio(codec_strength), f"keep_ratio={codec_strength:g}{strength_note}")
    if name == "fft_trunc":
        return (*codec_fft_keep_ratio(codec_strength), f"keep_ratio={codec_strength:g}{strength_note}")
    if name == "dwt_trunc":
        return (*codec_dwt_keep_ratio(codec_strength, wavelet), f"keep_ratio={codec_strength:g},wavelet={wavelet}{strength_note}")
    if name == "paa":
        block = max(1, int(round(1.0 / max(codec_strength, 1e-12))))
        return (*codec_paa(block), f"block={block},approx_keep_ratio={codec_strength:g}{strength_note}")
    if name == "pla_sliding":
        eps = lossy_error_bound(payload, codec_strength, error_mode)
        return (*codec_sliding_pla(eps), f"abs_eps={eps:.6g},{error_mode}={codec_strength:g}{strength_note}")
    if name == "rdp_simplification":
        eps = lossy_error_bound(payload, codec_strength, error_mode)
        return (*codec_rdp_simplification(eps), f"abs_eps={eps:.6g},{error_mode}={codec_strength:g}{strength_note}")
    if name == "tdsam":
        eps = lossy_error_bound(payload, codec_strength, error_mode)
        return (*codec_tdsam(eps), f"lambda={eps:.6g},{error_mode}={codec_strength:g}{strength_note}")
    if name == "zfp":
        eps = lossy_error_bound(payload, codec_strength, error_mode)
        return (*codec_zfp(eps), f"tolerance={eps:.6g},{error_mode}={codec_strength:g}{strength_note}")
    if name == "sz":
        eps = lossy_error_bound(payload, codec_strength, error_mode)
        return (*codec_sz(eps), f"abs_error_bound={eps:.6g},{error_mode}={codec_strength:g}{strength_note}")
    raise ValueError(f"Unsupported lossy codec: {name}")


def segment_scores(
    df: pd.DataFrame,
    series_specs: Sequence[ForecastSeries],
    scorer: ScorerMLP,
    segment_len: int,
) -> List[Segment]:
    segments: List[Segment] = []
    for spec in series_specs:
        values = df.loc[spec.row_index, spec.value_col].to_numpy(dtype=np.float64)
        for start in range(0, len(values), segment_len):
            end = min(start + segment_len, len(values))
            patch = np.empty(segment_len, dtype=np.float64)
            patch[: end - start] = values[start:end]
            patch[end - start :] = values[end - 1] if end > start else 0.0
            segments.append(
                Segment(
                    spec.name,
                    start,
                    end,
                    scorer.score_patch(patch),
                    scorer.threshold_score_patch(patch),
                )
            )
    return segments


def select_segments(
    segments: Sequence[Segment],
    top_percent: Optional[float],
    threshold: Optional[float],
) -> Dict[Tuple[str, int, int], bool]:
    if not segments:
        return {}
    chosen = np.zeros(len(segments), dtype=bool)
    scores = np.asarray([s.score for s in segments], dtype=np.float64)
    if top_percent is not None:
        k = int(math.ceil(len(segments) * max(0.0, min(100.0, top_percent)) / 100.0))
        if k > 0:
            idx = np.argsort(scores)[-k:]
            chosen[idx] = True
    if threshold is not None:
        threshold_scores = np.asarray([s.threshold_score for s in segments], dtype=np.float64)
        chosen |= threshold_scores >= threshold
    if top_percent is None and threshold is None:
        raise ValueError("At least one of --top-percent or --score-threshold must be set.")
    return {(s.column, s.start, s.end): bool(chosen[i]) for i, s in enumerate(segments)}


def randomize_selection(selection: Dict[Tuple[str, int, int], bool], seed: int) -> Dict[Tuple[str, int, int], bool]:
    keys = list(selection.keys())
    count = sum(selection.values())
    rng = random.Random(seed)
    picked = set(rng.sample(keys, min(count, len(keys))))
    return {k: k in picked for k in keys}


def parse_checkpoint_map(raw: Optional[str]) -> Dict[str, str]:
    if not raw:
        return {}
    mapping: Dict[str, str] = {}
    for item in parse_str_list(raw):
        if "=" not in item:
            raise ValueError("--checkpoints items must use MODEL=/path/to/checkpoint.pth")
        model, path = item.split("=", 1)
        model = model.strip()
        if model not in SRS_SCRIPT_BY_MODEL:
            raise ValueError(f"Unknown SRS model in --checkpoints: {model}")
        mapping[model] = path.strip()
    return mapping


def resolve_score_models(args: argparse.Namespace) -> List[str]:
    if args.score_models:
        models = parse_str_list(args.score_models)
    else:
        models = [args.score_model]
    unknown = [m for m in models if m not in SRS_SCRIPT_BY_MODEL]
    if unknown:
        raise ValueError(f"Unknown SRS score model(s): {unknown}")
    return models


def resolve_predict_models(score_model: str, raw: str) -> List[str]:
    allowed = set(CORRESPONDING_MODELS[score_model])
    if raw == "corresponding":
        return list(CORRESPONDING_MODELS[score_model])
    models = parse_str_list(raw)
    mixed = [m for m in models if m not in allowed]
    if mixed:
        allowed_text = ",".join(CORRESPONDING_MODELS[score_model])
        raise ValueError(
            f"{score_model} scorer cannot be mixed with {mixed}. "
            f"Allowed prediction models: {allowed_text}"
        )
    return models


def compress_reconstruct(
    df: pd.DataFrame,
    series_specs: Sequence[ForecastSeries],
    segments: Sequence[Segment],
    selection: Dict[Tuple[str, int, int], bool],
    mode: str,
    lossless_name: str,
    lossless_level: int,
    lossy_name: str,
    lossy_strength: float,
    lossy_error_mode: str,
    lossy_wavelet: str,
    lossy_strength_semantics: str,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    out = df.copy()
    lossless_enc, lossless_dec, lossless_setting = make_lossless_codec(lossless_name, lossless_level)
    lossy_settings: List[str] = []

    original_bytes = 0
    compressed_bytes = 0
    compress_time = 0.0
    decompress_time = 0.0

    for spec in series_specs:
        values = df.loc[spec.row_index, spec.value_col].to_numpy(dtype=np.float64)
        recon = values.copy()
        col_segments = [s for s in segments if s.column == spec.name]
        if mode == "all_lossless":
            selected = col_segments
            rest: List[Segment] = []
        elif mode == "all_lossy":
            selected = []
            rest = col_segments
        else:
            selected = [s for s in col_segments if selection[(s.column, s.start, s.end)]]
            rest = [s for s in col_segments if not selection[(s.column, s.start, s.end)]]

        codec_groups: List[
            Tuple[List[Segment], Callable[[np.ndarray], bytes], Callable[[bytes], np.ndarray], str]
        ] = []
        if selected:
            codec_groups.append((selected, lossless_enc, lossless_dec, lossless_setting))
        if rest:
            payload_for_factory = np.concatenate([values[s.start : s.end] for s in rest]).astype(np.float64)
            lossy_enc, lossy_dec, lossy_setting = make_lossy_codec(
                lossy_name,
                lossy_strength,
                payload_for_factory,
                lossy_error_mode,
                lossy_wavelet,
                lossy_strength_semantics,
            )
            lossy_settings.append(lossy_setting)
            codec_groups.append((rest, lossy_enc, lossy_dec, lossy_setting))

        for group, enc, dec, _setting in codec_groups:
            if not group:
                continue
            payload = np.concatenate([values[s.start : s.end] for s in group]).astype(np.float64)
            original_bytes += int(payload.nbytes)
            t0 = time.perf_counter()
            blob = enc(payload)
            t1 = time.perf_counter()
            decoded = dec(blob).reshape(-1)
            t2 = time.perf_counter()
            compressed_bytes += len(blob)
            compress_time += t1 - t0
            decompress_time += t2 - t1
            offset = 0
            for s in group:
                n = s.end - s.start
                recon[s.start : s.end] = decoded[offset : offset + n]
                offset += n
        out.loc[spec.row_index, spec.value_col] = recon

    original = np.concatenate(
        [df.loc[spec.row_index, spec.value_col].to_numpy(dtype=np.float64) for spec in series_specs]
    )
    recovered = np.concatenate(
        [out.loc[spec.row_index, spec.value_col].to_numpy(dtype=np.float64) for spec in series_specs]
    )
    rmse, mae, max_abs_error = reconstruction_metrics(original, recovered)
    ratio = original_bytes / compressed_bytes if compressed_bytes else None
    return out, {
        "algorithm": mode,
        "lossless_algorithm": lossless_name,
        "lossless_setting": lossless_setting,
        "lossy_algorithm": lossy_name,
        "lossy_setting": ";".join(sorted(set(lossy_settings))) if lossy_settings else "",
        "lossy_strength": lossy_strength,
        "lossy_strength_semantics": lossy_strength_semantics,
        "lossy_error_mode": lossy_error_mode,
        "original_bytes": original_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": ratio,
        "compress_time_s": compress_time,
        "decompress_time_s": decompress_time,
        "compress_bw_MB_s": original_bytes / compress_time / 1e6 if compress_time > 0 else None,
        "decompress_bw_MB_s": original_bytes / decompress_time / 1e6 if decompress_time > 0 else None,
        "rmse": rmse,
        "mae": mae,
        "max_abs_error": max_abs_error,
        "lossless_segment_count": sum(selection.values()) if mode in ("srs_mix", "random_mix") else (len(segments) if mode == "all_lossless" else 0),
        "total_segment_count": len(segments),
    }


def read_script_commands(script_path: Path, horizons: Sequence[int]) -> List[List[str]]:
    commands: List[List[str]] = []
    wanted = {int(h) for h in horizons}
    for line in script_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or not line.startswith("python "):
            continue
        parts = shlex.split(line)
        horizon = None
        if "--strategy-args" in parts:
            raw = parts[parts.index("--strategy-args") + 1]
            horizon = int(json.loads(raw).get("horizon"))
        if horizon is None or horizon in wanted:
            commands.append(parts)
    return commands


def set_arg(parts: List[str], name: str, value: str) -> List[str]:
    parts = list(parts)
    if name in parts:
        parts[parts.index(name) + 1] = value
    else:
        parts.extend([name, value])
    return parts


def override_model_hyper_params(
    parts: List[str],
    patience: Optional[int] = None,
    num_epochs: Optional[int] = None,
) -> List[str]:
    if patience is None and num_epochs is None:
        return list(parts)

    parts = list(parts)
    if "--model-hyper-params" in parts:
        idx = parts.index("--model-hyper-params") + 1
        params = json.loads(parts[idx]) if parts[idx] != "None" else {}
    else:
        idx = len(parts) + 1
        params = {}
        parts.extend(["--model-hyper-params", "{}"])

    if patience is not None:
        params["patience"] = int(patience)
    if num_epochs is not None:
        params["num_epochs"] = int(num_epochs)

    parts[idx] = json.dumps(params, separators=(",", ":"))
    return parts


def run_tfb_commands(
    model: str,
    data_name: str,
    original_data_name: str,
    save_path: str,
    horizons: Sequence[int],
    dry_run: bool,
    patience: Optional[int] = None,
    num_epochs: Optional[int] = None,
) -> List[Dict[str, Any]]:
    script = TFB_ROOT / "scripts" / "multivariate_forecast" / "ETTh1_script" / BASE_SCRIPT_BY_MODEL[model]
    rows: List[Dict[str, Any]] = []
    for cmd in read_script_commands(script, horizons):
        cmd = override_model_hyper_params(cmd, patience=patience, num_epochs=num_epochs)
        config_path = cmd[cmd.index("--config-path") + 1] if "--config-path" in cmd else "rolling_forecast_config.json"
        strategy_args = json.loads(cmd[cmd.index("--strategy-args") + 1]) if "--strategy-args" in cmd else {}
        config_strategy_args = load_strategy_args(config_path)
        if "train_ratio_in_tv" in config_strategy_args:
            strategy_args["train_ratio_in_tv"] = scalar_config_value(
                config_strategy_args["train_ratio_in_tv"],
                original_data_name,
            )
        cmd = set_arg(cmd, "--data-name-list", data_name)
        cmd = set_arg(cmd, "--strategy-args", json.dumps(strategy_args, separators=(",", ":")))
        cmd = set_arg(cmd, "--save-path", save_path)
        if dry_run:
            print("DRY-RUN:", " ".join(shlex.quote(x) for x in cmd))
            continue
        since = time.time()
        subprocess.run(cmd, cwd=str(TFB_ROOT), check=True)
        report = newest_report(TFB_ROOT / "result" / save_path, since)
        if report:
            rows.extend(read_tfb_report(report, model, data_name, save_path))
    return rows


def read_tfb_report(path: Path, model: str, data_name: str, save_path: str) -> List[Dict[str, Any]]:
    df = pd.read_csv(path)
    model_cols = [c for c in df.columns if c not in ("strategy_args", "metric_name")]
    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        for col in model_cols:
            rows.append(
                {
                    "data_name": data_name,
                    "predict_model": model,
                    "save_path": save_path,
                    "report_file": str(path),
                    "strategy_args": row.get("strategy_args"),
                    "metric_name": row.get("metric_name"),
                    "metric_value": row.get(col),
                    "tfb_model_column": col,
                }
            )
    return rows


def write_tfb_like_metric_files(rows: Sequence[Dict[str, Any]], out_dir: Path) -> None:
    for row in rows:
        metric_dir = out_dir / "tfb_like_metrics" / row["data_name"] / row["predict_model"]
        
        metric_dir.mkdir(parents=True, exist_ok=True)
        path = metric_dir / "metrics.csv"
        existing = path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not existing:
                writer.writerow(["metric_name", "metric_value", "save_path", "report_file"])
            writer.writerow([row["metric_name"], row["metric_value"], row["save_path"], row["report_file"]])


def strategy_horizon(strategy_args: Any) -> Optional[int]:
    if not isinstance(strategy_args, str) or not strategy_args:
        return None
    try:
        parsed = json.loads(strategy_args)
    except json.JSONDecodeError:
        return None
    horizon = parsed.get("horizon")
    return int(horizon) if horizon is not None else None


def combine_compression_and_tfb_results(
    compression_rows: Sequence[Dict[str, Any]],
    report_rows: Sequence[Dict[str, Any]],
) -> pd.DataFrame:
    compression_df = pd.DataFrame(compression_rows)
    if compression_df.empty:
        return compression_df
    if not report_rows:
        return compression_df

    report_df = pd.DataFrame(report_rows).copy()
    report_df["horizon"] = report_df["strategy_args"].map(strategy_horizon)
    report_df["tfb_metric_name"] = "tfb_" + report_df["metric_name"].astype(str)

    index_cols = [
        "data_name",
        "predict_model",
        "horizon",
        "save_path",
        "report_file",
        "strategy_args",
        "tfb_model_column",
    ]
    tfb_wide = (
        report_df.pivot_table(
            index=index_cols,
            columns="tfb_metric_name",
            values="metric_value",
            aggfunc="first",
        )
        .reset_index()
        .rename(columns={"data_name": "generated_dataset"})
    )
    tfb_wide.columns.name = None

    return compression_df.merge(tfb_wide, on="generated_dataset", how="left")


def write_combined_results_csv(compression_csv: Path, report_csv: Path, combined_csv: Path) -> None:
    compression_df = pd.read_csv(compression_csv)
    report_df = pd.read_csv(report_csv)
    combined = combine_compression_and_tfb_results(
        compression_df.to_dict("records"),
        report_df.to_dict("records"),
    )
    combined.to_csv(combined_csv, index=False)


def result_tag(args: argparse.Namespace) -> str:
    return (
        f"{args.generated_prefix}_{Path(args.dataset).stem}_paired"
        f"_{args.lossless_codec}_{args.lossy_codec}_s{args.lossy_strength}"
        f"_p{args.top_percent}_t{args.score_threshold}"
    ).replace(".", "p")


def newest_checkpoint(checkpoint_dir: Path, model: str, since: float) -> Optional[Path]:
    candidates = [
        p
        for p in checkpoint_dir.glob(f"*{model}*.pth")
        if p.is_file() and p.stat().st_mtime >= since
    ]
    if not candidates:
        candidates = [p for p in checkpoint_dir.glob(f"*{model}*.pth") if p.is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def maybe_train_srs(args: argparse.Namespace) -> Dict[str, str]:
    if not args.train_srs:
        return {}

    trained_checkpoints: Dict[str, str] = {}
    checkpoint_root = Path(args.srs_checkpoint_dir)
    train_models = parse_str_list(args.train_srs_models)

    for model in train_models:
        script = TFB_ROOT / "scripts" / "multivariate_forecast" / "ETTh1_script" / SRS_SCRIPT_BY_MODEL[model]
        for cmd in read_script_commands(script, args.horizons):
            cmd = override_model_hyper_params(cmd, patience=args.srs_patience, num_epochs=args.srs_num_epochs)
            if args.dry_run:
                print("DRY-RUN:", " ".join(shlex.quote(x) for x in cmd))
            else:
                horizon = args.horizons[0]
                if "--strategy-args" in cmd:
                    strategy_args = json.loads(cmd[cmd.index("--strategy-args") + 1])
                    if strategy_args.get("horizon") is not None:
                        horizon = int(strategy_args["horizon"])
                checkpoint_dir = checkpoint_root / f"h{horizon}"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                env = os.environ.copy()
                env["SRS_CHECKPOINT_DIR"] = str(checkpoint_dir)
                env["SRS_CHECKPOINT_TAG"] = f"h{horizon}"
                since = time.time()
                subprocess.run(cmd, cwd=str(TFB_ROOT), env=env, check=True)
                latest = newest_checkpoint(checkpoint_dir, model, since)
                if latest is None:
                    raise ValueError(
                        f"SRS training finished but no checkpoint was found for {model} at horizon={horizon} in {checkpoint_dir}"
                    )
                trained_checkpoints[model] = str(latest)
                print(f"Collected trained SRS checkpoint for {model} h{horizon}: {latest}")
    return trained_checkpoints


def main() -> int:
    parser = argparse.ArgumentParser(description="SRS selective mixed compression experiment runner.")
    parser.add_argument("--dataset", default="ETTh1.csv", help="CSV name under TFB-master/dataset/forecasting.")
    parser.add_argument("--output-dir", default=str(SCRIPT_DIR / "result"), help="Directory for summaries.")
    parser.add_argument("--generated-prefix", default="srs_mix", help="Prefix for generated forecasting CSVs.")
    parser.add_argument("--score-model", default="PatchTST_SRS", choices=sorted(SRS_SCRIPT_BY_MODEL), help="Single SRS scorer owner; kept for backward compatibility.")
    parser.add_argument("--score-models", default=None, help="Comma-separated SRS scorer owners. Each scorer is only paired with its corresponding model family.")
    parser.add_argument("--checkpoint", default=None, help="Single checkpoint for --score-model.")
    parser.add_argument("--checkpoints", default=None, help="Comma-separated MODEL=/path/to/checkpoint.pth entries for --score-models.")
    parser.add_argument("--top-percent", type=float, default=None, help="Select top N percent by score.")
    parser.add_argument("--score-threshold", type=float, default=None, help="Select segments with softmax(score) >= X. Valid range: 0 to 1.")
    parser.add_argument("--segment-len", type=int, default=16, help="Segment length; checkpoint scorer input width overrides this.")
    parser.add_argument("--srs-hidden-size", type=int, default=64, help="Fallback scorer hidden size without checkpoint.")
    parser.add_argument("--srs-patch-num", type=int, default=64, help="Fallback scorer output size without checkpoint.")
    parser.add_argument("--lossless-codec", default="gzip", choices=LOSSLESS_CODECS, help="Lossless codec used for selected/high-score segments.")
    parser.add_argument("--lossless-gzip-level", type=int, default=6, help="gzip level, only used when --lossless-codec gzip.")
    parser.add_argument("--lossy-codec", default="dct_trunc", choices=LOSSY_CODECS, help="Lossy codec used for unselected/low-score segments.")
    parser.add_argument("--lossy-strength", type=float, default=0.05, help="Lossy strength value. Interpretation depends on --lossy-strength-semantics.")
    parser.add_argument("--lossy-strength-semantics", default="native", choices=LOSSY_STRENGTH_SEMANTICS, help="native keeps codec defaults; compression_level makes larger values compress more; fidelity_level makes larger values preserve more.")
    parser.add_argument("--lossy-error-mode", default="absolute", choices=["absolute", "relative_range"], help="How to interpret --lossy-strength for pla/rdp/tdsam/zfp/sz.")
    parser.add_argument("--lossy-wavelet", default="db4", help="Wavelet name for --lossy-codec dwt_trunc.")
    parser.add_argument("--predict-models", default="corresponding", help="'corresponding' or comma-separated models from the same family as the active scorer.")
    parser.add_argument("--horizons", default="96", help="Comma-separated horizons to run from the ETTh1 scripts.")
    parser.add_argument("--train-srs", action="store_true", help="Run SRS training scripts before compression.")
    parser.add_argument("--train-srs-models", default="PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS")
    parser.add_argument("--srs-checkpoint-dir", default=str(SCRIPT_DIR / "result" / "trained_checkpoints"), help="Directory used to collect freshly trained SRS checkpoints.")
    parser.add_argument("--srs-patience", type=int, default=None, help="Override patience in SRS training commands.")
    parser.add_argument("--srs-num-epochs", type=int, default=None, help="Override num_epochs in SRS training commands.")
    parser.add_argument("--predict-patience", type=int, default=None, help="Override patience in forecasting commands on generated datasets.")
    parser.add_argument("--predict-num-epochs", type=int, default=None, help="Override num_epochs in forecasting commands on generated datasets.")
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--dry-run", action="store_true", help="Print TFB commands without running them.")
    parser.add_argument("--combine-only", action="store_true", help="Only merge an existing compression-results CSV and TFB long-report CSV.")
    parser.add_argument("--compression-results-csv", default=None, help="Existing compression-results CSV for --combine-only.")
    parser.add_argument("--tfb-report-csv", default=None, help="Existing TFB long-report CSV for --combine-only.")
    parser.add_argument("--combined-output-csv", default=None, help="Output CSV path for combined compression and TFB results.")
    args = parser.parse_args()

    args.horizons = [int(x) for x in parse_str_list(args.horizons)]
    if args.score_threshold is not None and not 0.0 <= args.score_threshold <= 1.0:
        raise ValueError("--score-threshold uses softmax-normalized scores and must be in [0, 1].")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag_for_outputs = result_tag(args)
    if args.combine_only:
        compression_csv = Path(args.compression_results_csv) if args.compression_results_csv else out_dir / f"{tag_for_outputs}_compression_results.csv"
        report_csv = Path(args.tfb_report_csv) if args.tfb_report_csv else out_dir / f"{tag_for_outputs}_tfb_report_long.csv"
        combined_csv = Path(args.combined_output_csv) if args.combined_output_csv else out_dir / f"{tag_for_outputs}_combined_results.csv"
        write_combined_results_csv(compression_csv, report_csv, combined_csv)
        print(f"Saved combined results: {combined_csv}")
        return 0

    score_models = resolve_score_models(args)
    checkpoint_map = parse_checkpoint_map(args.checkpoints)
    if args.checkpoint:
        if args.score_models and len(score_models) != 1:
            raise ValueError("--checkpoint can only be used with one score model. Use --checkpoints for multiple models.")
        checkpoint_map[score_models[0]] = args.checkpoint

    checkpoint_map.update(maybe_train_srs(args))
    if args.train_srs and not args.dry_run:
        missing = [model for model in score_models if model not in checkpoint_map]
        if missing:
            raise ValueError(
                "SRS training completed but no checkpoints were available for: "
                + ",".join(missing)
            )

    data_path = TFB_ROOT / "dataset" / "forecasting" / args.dataset
    df = pd.read_csv(data_path)
    series_specs = forecasting_series_specs(df)
    base_strategy_args = load_strategy_args("rolling_forecast_config.json")
    tv_ratio = scalar_config_value(base_strategy_args["tv_ratio"], args.dataset)
    train_df, tfb_train_len, tfb_series_len = train_rows_for_tfb_split(df, tv_ratio)
    train_series_specs = forecasting_series_specs(train_df)

    compression_rows: List[Dict[str, Any]] = []
    report_rows: List[Dict[str, Any]] = []
    generated_names: List[str] = []

    for score_model in score_models:
        predict_models = resolve_predict_models(score_model, args.predict_models)
        scorer = load_scorer(args, checkpoint_map.get(score_model), score_model)
        segment_len = scorer.patch_len
        segments = segment_scores(train_df, train_series_specs, scorer, segment_len)
        srs_selection = select_segments(segments, args.top_percent, args.score_threshold)
        random_selection = randomize_selection(srs_selection, args.seed)

        tag = (
            f"{args.generated_prefix}_{Path(args.dataset).stem}_{score_model}"
            f"_{args.lossless_codec}_{args.lossy_codec}_s{args.lossy_strength}"
            f"_p{args.top_percent}_t{args.score_threshold}"
        ).replace(".", "p")
        variants = [
            ("all_lossless", {}),
            ("all_lossy", {}),
            ("random_mix", random_selection),
            ("srs_mix", srs_selection),
        ]

        for variant, selection in variants:
            train_reconstructed, metrics = compress_reconstruct(
                train_df,
                train_series_specs,
                segments,
                selection,
                variant,
                args.lossless_codec,
                args.lossless_gzip_level,
                args.lossy_codec,
                args.lossy_strength,
                args.lossy_error_mode,
                args.lossy_wavelet,
                args.lossy_strength_semantics,
            )
            reconstructed = merge_reconstructed_train(df, train_reconstructed, series_specs)
            generated_name = f"{tag}_{variant}.csv"
            generated_path = TFB_ROOT / "dataset" / "forecasting" / generated_name
            reconstructed.to_csv(generated_path, index=False)
            generated_names.append(generated_name)
            metrics.update(
                {
                    "dataset": args.dataset,
                    "generated_dataset": generated_name,
                    "score_model": score_model,
                    "corresponding_predict_models": ",".join(predict_models),
                    "scorer_source": scorer.source,
                    "top_percent": args.top_percent,
                    "score_threshold": args.score_threshold,
                    "segment_len": segment_len,
                    "tfb_tv_ratio": tv_ratio,
                    "tfb_train_len": tfb_train_len,
                    "tfb_series_len": tfb_series_len,
                    "compression_scope": "tfb_train_split_only",
                    "forecast_metric_actual_source": "original_uncompressed_test_split",
                    "lossless_codec": args.lossless_codec,
                    "lossy_codec": args.lossy_codec,
                    "lossy_strength_semantics": args.lossy_strength_semantics,
                    "status": "ok",
                    "family": "selective_mix" if "mix" in variant else variant,
                }
            )
            compression_rows.append(metrics)

            for model in predict_models:
                save_path = f"SelectiveMix/{Path(generated_name).stem}/{model}"
                report_rows.extend(
                    run_tfb_commands(
                        model,
                        generated_name,
                        args.dataset,
                        save_path,
                        args.horizons,
                        args.dry_run,
                        patience=args.predict_patience,
                        num_epochs=args.predict_num_epochs,
                    )
                )

    compression_csv = out_dir / f"{tag_for_outputs}_compression_results.csv"
    pd.DataFrame(compression_rows).to_csv(compression_csv, index=False)

    report_csv = out_dir / f"{tag_for_outputs}_tfb_report_long.csv"
    pd.DataFrame(report_rows).to_csv(report_csv, index=False)
    write_tfb_like_metric_files(report_rows, out_dir)

    combined_csv = out_dir / f"{tag_for_outputs}_combined_results.csv"
    combine_compression_and_tfb_results(compression_rows, report_rows).to_csv(combined_csv, index=False)

    manifest = {
        "dataset": args.dataset,
        "score_models": score_models,
        "generated_datasets": generated_names,
        "compression_results": str(compression_csv),
        "tfb_report_long": str(report_csv),
        "combined_results": str(combined_csv),
        "checkpoints": checkpoint_map,
        "model_pairing": CORRESPONDING_MODELS,
        "compression_scope": "tfb_train_split_only",
        "forecast_metric_actual_source": "original_uncompressed_test_split",
        "tfb_tv_ratio": tv_ratio,
        "tfb_train_len": tfb_train_len,
        "tfb_series_len": tfb_series_len,
        "lossless_codec": args.lossless_codec,
        "lossless_gzip_level": args.lossless_gzip_level,
        "lossy_codec": args.lossy_codec,
        "lossy_strength": args.lossy_strength,
        "lossy_strength_semantics": args.lossy_strength_semantics,
        "lossy_error_mode": args.lossy_error_mode,
        "lossy_wavelet": args.lossy_wavelet,
    }
    manifest_path = out_dir / f"{tag_for_outputs}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Saved compression results: {compression_csv}")
    print(f"Saved TFB report summary: {report_csv}")
    print(f"Saved combined results: {combined_csv}")
    print(f"Saved manifest: {manifest_path}")
    if any(row["scorer_source"] == "random_initialized_no_checkpoint" for row in compression_rows):
        print("WARNING: no checkpoint was provided; SRS scores came from a random initialized scorer.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)


'''

python SRS_Selective_Mix_Compress_Scripts/srs_selective_mix_compress.py \
  --dataset ETTh1.csv \
  --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
  --checkpoints PatchTST_SRS=/temp/PatchTST_SRS_checkpoint.pth,Crossformer_SRS=/temp/Crossformer_SRS_checkpoint.pth \
  --top-percent 20 \
  --lossless-codec gzip \
  --lossless-gzip-level 6 \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --lossy-error-mode absolute \
  --predict-models corresponding \
  --horizons 96

  --------------
python SRS_Selective_Mix_Compress_Scripts/srs_selective_mix_compress.py \
  --dataset ETTh1.csv \
  --score-model PatchTST_SRS \
  --checkpoint /path/to/PatchTST_SRS_checkpoint.pth \
  --top-percent 20 \
  --predict-models PatchTST \
  --lossless-codec gzip \
  --lossless-gzip-level 6 \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --horizons 96 \
  --output-dir SRS_Selective_Mix_Compress_Scripts/result

  --------------
python SRS_Selective_Mix_Compress_Scripts/srs_selective_mix_compress.py \
  --dataset ETTh1.csv \
  --score-model PatchTST_SRS \
  --checkpoint /temp/PatchTST_SRS_checkpoint.pth \
  --top-percent 20 \
  --predict-models PatchTST \
  --lossless-codec gzip \
  --lossless-gzip-level 6 \
  --lossy-codec dct_trunc \
  --lossy-strength 0.05 \
  --horizons 96 \
  --output-dir SRS_Selective_Mix_Compress_Scripts/result

---------------
python SRS_Selective_Mix_Compress_Scripts/srs_selective_mix_compress.py \
    --dataset ETTh1.csv \
    --score-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
    --top-percent 20  \
    --predict-models PatchTST,Crossformer,PatchMLP,xPatch  \
    --train-srs   \
    --train-srs-models PatchTST_SRS,Crossformer_SRS,PatchMLP_SRS,xPatch_SRS \
    --lossless-codec gzip \
    --lossless-gzip-level 6 \
    --lossy-codec dct_trunc \
    --lossy-strength 0.05 \
    --srs-patience 10  \
    --srs-num-epochs 50 \
    --predict-patience 5 \
    --predict-num-epochs 20

'''
