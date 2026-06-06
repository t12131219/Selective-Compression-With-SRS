#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark lossy/lossless compression algorithms on TFB forecasting CSV data.

Algorithms covered:
  Lossy: SZ (optional backend), ZFP/zfpy (optional), FFT truncation, DCT truncation,
         DWT/wavelet thresholding (optional pywavelets), PLA, line simplification/RDP, PAA.
  Lossless: Gorilla (gorillacompression), gzip, LZ4, snappy.

Default behavior:
  - Reads CSV files under TFB-master/dataset/forecasting.
  - Supports wide multivariate data (date + many numeric columns).
  - Supports long multivariate data (date,data,cols), benchmarking each cols group.
  - Supports long univariate data (date,data), benchmarking the data column.
  - Writes one aggregate CSV.
  - Reports compression ratio, compression/decompression time, compression/decompression bandwidth,
    compressed bytes, RMSE/MAE/max error where reconstruction is available.

Install optional dependencies as needed:
  pip install numpy pandas scipy lz4 python-snappy gorillacompression PyWavelets zfpy

Examples:
  python TFB-master/Compress_Test_Sripts/forecasting_compression_benchmark.py
  python TFB-master/Compress_Test_Sripts/forecasting_compression_benchmark.py --input TFB-master/dataset/forecasting/ETTh1.csv --columns HUFL
  python TFB-master/Compress_Test_Sripts/forecasting_compression_benchmark.py --max-files 20 --max-series-per-file 3
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.fft import dct, idct, rfft, irfft


Array = np.ndarray


@dataclass
class BenchResult:
    column: str
    algorithm: str
    family: str
    setting: str
    status: str
    original_bytes: int
    compressed_bytes: Optional[int]
    compression_ratio: Optional[float]
    compress_time_s: Optional[float]
    decompress_time_s: Optional[float]
    compress_bw_MB_s: Optional[float]
    decompress_bw_MB_s: Optional[float]
    rmse: Optional[float]
    mae: Optional[float]
    max_abs_error: Optional[float]
    notes: str = ""


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(',') if x.strip()]


def as_float_array(x: Sequence[float], dtype: str = "float64") -> Array:
    return np.asarray(x, dtype=np.dtype(dtype)).reshape(-1)


def serialize_npz(**arrays: Any) -> bytes:
    bio = io.BytesIO()
    np.savez_compressed(bio, **arrays)
    return bio.getvalue()


def deserialize_npz(blob: bytes) -> Dict[str, Array]:
    bio = io.BytesIO(blob)
    with np.load(bio, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def pack_pickle(obj: Any) -> bytes:
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)


def unpack_pickle(blob: bytes) -> Any:
    return pickle.loads(blob)


def reconstruction_metrics(x: Array, y: Optional[Array]) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if y is None:
        return None, None, None
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(len(x), len(y))
    if n == 0:
        return None, None, None
    err = x[:n].astype(np.float64) - y[:n].astype(np.float64)
    return float(np.sqrt(np.mean(err * err))), float(np.mean(np.abs(err))), float(np.max(np.abs(err)))


def median_timing(fn: Callable[[], Any], repeat: int) -> Tuple[float, Any]:
    times: List[float] = []
    last = None
    for _ in range(max(1, repeat)):
        t0 = time.perf_counter()
        last = fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return float(np.median(times)), last


def run_codec(
    column: str,
    x: Array,
    algorithm: str,
    family: str,
    setting: str,
    encode: Callable[[Array], bytes],
    decode: Callable[[bytes], Optional[Array]],
    repeat: int,
    notes: str = "",
) -> BenchResult:
    original_bytes = int(x.nbytes)
    try:
        compress_time, blob = median_timing(lambda: encode(x), repeat)
        compressed_bytes = len(blob)
        decompress_time, y = median_timing(lambda: decode(blob), repeat)
        rmse, mae, maxae = reconstruction_metrics(x, y)
        ratio = original_bytes / compressed_bytes if compressed_bytes else None
        cbw = original_bytes / compress_time / 1e6 if compress_time > 0 else None
        dbw = original_bytes / decompress_time / 1e6 if decompress_time > 0 else None
        return BenchResult(column, algorithm, family, setting, "ok", original_bytes, compressed_bytes,
                           ratio, compress_time, decompress_time, cbw, dbw, rmse, mae, maxae, notes)
    except Exception as e:
        return BenchResult(column, algorithm, family, setting, "skip/error", original_bytes, None, None,
                           None, None, None, None, None, None, None, f"{notes} {type(e).__name__}: {e}".strip())


# ------------------------- lossless codecs -------------------------

def codec_gzip(level: int = 6):
    def enc(x: Array) -> bytes:
        return gzip.compress(np.ascontiguousarray(x).tobytes(), compresslevel=level)
    def dec(blob: bytes) -> Array:
        raw = gzip.decompress(blob)
        return np.frombuffer(raw, dtype=x_dtype_global()).copy()
    return enc, dec


_GLOBAL_DTYPE = np.dtype("float64")
def x_dtype_global() -> np.dtype:
    return _GLOBAL_DTYPE


def codec_lz4():
    import lz4.frame
    def enc(x: Array) -> bytes:
        return lz4.frame.compress(np.ascontiguousarray(x).tobytes())
    def dec(blob: bytes) -> Array:
        return np.frombuffer(lz4.frame.decompress(blob), dtype=x_dtype_global()).copy()
    return enc, dec


def codec_snappy():
    import snappy
    def enc(x: Array) -> bytes:
        return snappy.compress(np.ascontiguousarray(x).tobytes())
    def dec(blob: bytes) -> Array:
        return np.frombuffer(snappy.decompress(blob), dtype=x_dtype_global()).copy()
    return enc, dec


def codec_gorilla_values():
    import gorillacompression as gc
    def enc(x: Array) -> bytes:
        content = gc.ValuesEncoder.encode_all([float(v) for v in x])
        # Include nb_values/float_format metadata in the measured payload.
        return pack_pickle(content)
    def dec(blob: bytes) -> Array:
        content = unpack_pickle(blob)
        vals = gc.ValuesDecoder.decode_all(content)
        return np.asarray(vals, dtype=x_dtype_global())
    return enc, dec


# ------------------------- lossy transform codecs -------------------------

def codec_fft_keep_ratio(ratio: float):
    def enc(x: Array) -> bytes:
        coeff = rfft(x.astype(np.float64))
        n = len(x)
        k = max(1, int(math.ceil(len(coeff) * ratio)))
        # Keep the largest-magnitude coefficients; include indices.
        idx = np.argpartition(np.abs(coeff), -k)[-k:].astype(np.int32)
        val = coeff[idx].astype(np.complex128)
        return serialize_npz(n=np.asarray([n], dtype=np.int64), idx=idx, val=val)
    def dec(blob: bytes) -> Array:
        d = deserialize_npz(blob)
        n = int(d["n"][0])
        m = n // 2 + 1
        coeff = np.zeros(m, dtype=np.complex128)
        coeff[d["idx"].astype(np.int64)] = d["val"]
        return irfft(coeff, n=n)
    return enc, dec


def codec_dct_keep_ratio(ratio: float):
    def enc(x: Array) -> bytes:
        coeff = dct(x.astype(np.float64), norm="ortho")
        n = len(x)
        k = max(1, int(math.ceil(n * ratio)))
        idx = np.argpartition(np.abs(coeff), -k)[-k:].astype(np.int32)
        val = coeff[idx].astype(np.float64)
        return serialize_npz(n=np.asarray([n], dtype=np.int64), idx=idx, val=val)
    def dec(blob: bytes) -> Array:
        d = deserialize_npz(blob)
        n = int(d["n"][0])
        coeff = np.zeros(n, dtype=np.float64)
        coeff[d["idx"].astype(np.int64)] = d["val"]
        return idct(coeff, norm="ortho")
    return enc, dec


def codec_dwt_keep_ratio(ratio: float, wavelet: str = "db4"):
    import pywt
    def enc(x: Array) -> bytes:
        coeffs = pywt.wavedec(x.astype(np.float64), wavelet=wavelet, mode="periodization")
        arr, slices = pywt.coeffs_to_array(coeffs)
        n = len(x)
        k = max(1, int(math.ceil(arr.size * ratio)))
        idx = np.argpartition(np.abs(arr), -k)[-k:].astype(np.int32)
        val = arr[idx].astype(np.float64)
        meta = {"n": n, "shape": arr.shape, "slices": slices, "wavelet": wavelet}
        return pack_pickle({"meta": meta, "idx": idx, "val": val})
    def dec(blob: bytes) -> Array:
        obj = unpack_pickle(blob)
        meta, idx, val = obj["meta"], obj["idx"], obj["val"]
        arr = np.zeros(meta["shape"], dtype=np.float64)
        arr[idx] = val
        coeffs = pywt.array_to_coeffs(arr, meta["slices"], output_format="wavedec")
        y = pywt.waverec(coeffs, wavelet=meta["wavelet"], mode="periodization")
        return np.asarray(y[:meta["n"]], dtype=np.float64)
    return enc, dec


# ------------------------- lossy point/segment codecs -------------------------

def codec_paa(block_size: int):
    def enc(x: Array) -> bytes:
        n = len(x)
        b = max(1, int(block_size))
        m = int(math.ceil(n / b))
        padded = np.empty(m * b, dtype=np.float64)
        padded[:n] = x
        padded[n:] = x[-1] if n else 0.0
        means = padded.reshape(m, b).mean(axis=1).astype(np.float64)
        return serialize_npz(n=np.asarray([n], dtype=np.int64), block=np.asarray([b], dtype=np.int64), means=means)
    def dec(blob: bytes) -> Array:
        d = deserialize_npz(blob)
        n = int(d["n"][0]); b = int(d["block"][0])
        return np.repeat(d["means"], b)[:n].astype(np.float64)
    return enc, dec


def interpolate_from_keypoints(n: int, idx: Array, vals: Array) -> Array:
    idx = np.asarray(idx, dtype=np.int64)
    vals = np.asarray(vals, dtype=np.float64)
    order = np.argsort(idx)
    idx = idx[order]; vals = vals[order]
    return np.interp(np.arange(n), idx, vals).astype(np.float64)


def codec_sliding_pla(eps: float):
    def enc(x: Array) -> bytes:
        n = len(x)
        if n <= 2:
            idx = np.arange(n, dtype=np.int32)
            vals = x.astype(np.float64)
            return serialize_npz(n=np.asarray([n], dtype=np.int64), idx=idx, vals=vals)
        key_idx = [0]
        i = 0
        while i < n - 1:
            j = i + 1
            best = j
            while j < n:
                t = np.arange(i, j + 1)
                y = x[i] + (x[j] - x[i]) * ((t - i) / max(1, (j - i)))
                if np.max(np.abs(x[i:j + 1] - y)) <= eps:
                    best = j
                    j += 1
                else:
                    break
            if best == i:
                best = i + 1
            key_idx.append(best)
            i = best
        idx = np.asarray(sorted(set(key_idx)), dtype=np.int32)
        vals = x[idx].astype(np.float64)
        return serialize_npz(n=np.asarray([n], dtype=np.int64), idx=idx, vals=vals)
    def dec(blob: bytes) -> Array:
        d = deserialize_npz(blob)
        return interpolate_from_keypoints(int(d["n"][0]), d["idx"], d["vals"])
    return enc, dec


def rdp_indices(x: Array, eps: float) -> Array:
    # Ramer-Douglas-Peucker on points (t, x[t]) using vertical distance to the line.
    n = len(x)
    if n <= 2:
        return np.arange(n, dtype=np.int32)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True; keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        t = np.arange(s, e + 1)
        y = x[s] + (x[e] - x[s]) * ((t - s) / (e - s))
        err = np.abs(x[s:e + 1] - y)
        local = int(np.argmax(err))
        maxerr = float(err[local])
        if maxerr > eps:
            p = s + local
            keep[p] = True
            stack.append((s, p))
            stack.append((p, e))
    return np.flatnonzero(keep).astype(np.int32)


def codec_rdp_simplification(eps: float):
    def enc(x: Array) -> bytes:
        idx = rdp_indices(x.astype(np.float64), eps)
        vals = x[idx].astype(np.float64)
        return serialize_npz(n=np.asarray([len(x)], dtype=np.int64), idx=idx, vals=vals)
    def dec(blob: bytes) -> Array:
        d = deserialize_npz(blob)
        return interpolate_from_keypoints(int(d["n"][0]), d["idx"], d["vals"])
    return enc, dec


# ------------------------- optional SZ/ZFP wrappers -------------------------

def codec_zfp(eps: float):
    # zfpy API: compress_numpy(array, tolerance=...), decompress_numpy(blob)
    import zfpy
    def enc(x: Array) -> bytes:
        return zfpy.compress_numpy(np.ascontiguousarray(x.astype(np.float64)), tolerance=float(eps))
    def dec(blob: bytes) -> Array:
        return np.asarray(zfpy.decompress_numpy(blob), dtype=np.float64).reshape(-1)
    return enc, dec


def codec_sz(eps: float):
    """Try common Python SZ bindings first. If unavailable, this codec will be skipped."""
    try:
        import pysz  # type: ignore
    except Exception as e:
        raise ImportError("No supported SZ Python binding found. Install pysz with: pip install pysz") from e

    modern_api = all(hasattr(pysz, name) for name in ("sz", "szConfig", "szErrorBoundMode"))

    def enc(x: Array) -> bytes:
        # Different pysz versions expose different APIs. Try common names.
        arr = np.ascontiguousarray(x.astype(np.float64))
        if modern_api:
            config = pysz.szConfig()
            config.errorBoundMode = pysz.szErrorBoundMode.ABS
            config.absErrorBound = float(eps)
            compressed, _ratio = pysz.sz.compress(arr, config)
            return serialize_npz(
                payload=np.asarray(compressed, dtype=np.uint8),
                shape=np.asarray(arr.shape, dtype=np.int64),
                dtype=np.asarray([arr.dtype.str]),
            )
        if hasattr(pysz, "compress"):
            return pysz.compress(arr, error_bound=float(eps))
        if hasattr(pysz, "SZ"):
            return pysz.SZ(error_bound=float(eps)).compress(arr)
        raise AttributeError("Unsupported pysz API")

    def dec(blob: bytes) -> Array:
        if modern_api:
            packed = deserialize_npz(blob)
            dtype = np.dtype(str(packed["dtype"][0]))
            shape = tuple(int(v) for v in packed["shape"])
            decompressed, _config = pysz.sz.decompress(packed["payload"].astype(np.uint8), dtype.type, shape)
            return np.asarray(decompressed, dtype=np.float64).reshape(-1)
        if hasattr(pysz, "decompress"):
            try:
                return np.asarray(pysz.decompress(blob), dtype=np.float64).reshape(-1)
            except TypeError:
                return np.asarray(pysz.decompress(blob, dtype=np.float64), dtype=np.float64).reshape(-1)
        if hasattr(pysz, "SZ"):
            return np.asarray(pysz.SZ(error_bound=float(eps)).decompress(blob), dtype=np.float64).reshape(-1)
        raise AttributeError("Unsupported pysz API")

    return enc, dec


# ------------------------- benchmark orchestration -------------------------

def make_algorithm_plan(x: Array, args: argparse.Namespace) -> List[Tuple[str, str, str, Callable[[], Tuple[Callable[[Array], bytes], Callable[[bytes], Optional[Array]]]], str]]:
    data_range = float(np.nanmax(x) - np.nanmin(x)) if len(x) else 0.0
    if data_range == 0 or not np.isfinite(data_range):
        data_range = 1.0
    eps_abs = [max(0.0, r * data_range) for r in args.error_bounds]

    plan = []

    # Lossless codecs.
    plan.append(("gzip", "lossless", f"level={args.gzip_level}", lambda: codec_gzip(args.gzip_level), "stdlib gzip/DEFLATE on raw float bytes"))
    plan.append(("lz4", "lossless", "default", codec_lz4, "requires lz4"))
    plan.append(("snappy", "lossless", "default", codec_snappy, "requires python-snappy"))
    plan.append(("gorilla", "lossless", "values-only,f64", codec_gorilla_values, "requires gorillacompression; values-only mode"))

    # Lossy transform/representation codecs.
    for r in args.lossy_ratios:
        plan.append(("fft_trunc", "lossy", f"keep_ratio={r:g}", lambda r=r: codec_fft_keep_ratio(r), "keeps largest rFFT coefficients"))
        plan.append(("dct_trunc", "lossy", f"keep_ratio={r:g}", lambda r=r: codec_dct_keep_ratio(r), "keeps largest DCT coefficients"))
        plan.append(("dwt_trunc", "lossy", f"keep_ratio={r:g},wavelet={args.wavelet}", lambda r=r: codec_dwt_keep_ratio(r, args.wavelet), "requires PyWavelets; keeps largest wavelet coefficients"))
        # PAA block size chosen from ratio: roughly retain ratio * n means.
        block = max(1, int(round(1.0 / max(r, 1e-12))))
        plan.append(("paa", "lossy", f"block={block},approx_keep_ratio={r:g}", lambda block=block: codec_paa(block), "stores per-block means"))

    for eps in eps_abs:
        rel = eps / data_range
        plan.append(("pla_sliding", "lossy", f"abs_eps={eps:.6g},rel_range={rel:g}", lambda eps=eps: codec_sliding_pla(eps), "sliding-window piecewise linear approximation"))
        plan.append(("rdp_simplification", "lossy", f"abs_eps={eps:.6g},rel_range={rel:g}", lambda eps=eps: codec_rdp_simplification(eps), "Ramer-Douglas-Peucker line simplification"))
        plan.append(("zfp", "lossy", f"tolerance={eps:.6g}", lambda eps=eps: codec_zfp(eps), "requires zfpy"))
        plan.append(("sz", "lossy", f"abs_error_bound={eps:.6g}", lambda eps=eps: codec_sz(eps), "requires SZ/SZ3 Python binding; wrapper may need adaptation"))

    return plan


def parse_name_list(s: Optional[str]) -> Optional[List[str]]:
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def discover_csv_files(input_path: Optional[str], input_dir: str, pattern: str, max_files: Optional[int]) -> List[Path]:
    root = Path(input_path) if input_path else Path(input_dir)
    if root.is_file():
        files = [root]
    elif root.is_dir():
        files = sorted(root.glob(pattern))
    else:
        raise FileNotFoundError(f"Input path not found: {root}")
    files = [p for p in files if p.suffix.lower() == ".csv"]
    if max_files is not None:
        files = files[:max(0, max_files)]
    if not files:
        raise FileNotFoundError(f"No CSV files found under {root} with pattern {pattern!r}")
    return files


def first_existing_column(df: pd.DataFrame, names: Sequence[str]) -> Optional[str]:
    lower_to_actual = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower_to_actual:
            return str(lower_to_actual[name.lower()])
    return None


def iter_forecasting_series(
    path: Path,
    selected: Optional[List[str]],
    dtype: str,
    max_series_per_file: Optional[int],
) -> Iterable[Tuple[str, str, Array]]:
    df = pd.read_csv(path)
    if df.empty:
        return

    value_col = first_existing_column(df, ["data", "value", "target", "y"])
    series_col = first_existing_column(df, ["cols", "series", "series_id", "unique_id", "item_id"])
    date_col = first_existing_column(df, ["date", "time", "timestamp", "datetime"])
    emitted = 0

    # TFB forecasting long multivariate format, for example: date,data,cols.
    if value_col and series_col and pd.api.types.is_numeric_dtype(df[value_col]):
        grouped = df.groupby(series_col, sort=True)
        for series_name, group in grouped:
            series_name = str(series_name)
            if selected and series_name not in selected:
                continue
            x = as_float_array(group[value_col].to_numpy(), dtype=dtype)
            yield series_name, "long_multivariate", x
            emitted += 1
            if max_series_per_file is not None and emitted >= max_series_per_file:
                break
        return

    # Long univariate format, commonly date,data.
    if value_col and pd.api.types.is_numeric_dtype(df[value_col]):
        if selected and value_col not in selected and "data" not in selected:
            return
        x = as_float_array(df[value_col].to_numpy(), dtype=dtype)
        yield str(value_col), "long_univariate", x
        return

    # Wide multivariate format, for example: date,HUFL,HULL,MUFL,...
    ignored = {c for c in [date_col, series_col] if c}
    numeric_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns if str(c) not in ignored]
    if selected:
        missing = [c for c in selected if c not in numeric_cols]
        if missing:
            raise ValueError(f"{path}: selected columns/series not found: {missing}")
        numeric_cols = selected
    if not numeric_cols:
        raise ValueError(f"{path}: no numeric forecasting series found")

    for col in numeric_cols:
        x = as_float_array(df[col].to_numpy(), dtype=dtype)
        yield col, "wide_multivariate" if len(numeric_cols) > 1 else "wide_univariate", x
        emitted += 1
        if max_series_per_file is not None and emitted >= max_series_per_file:
            break


def bench_column(column: str, x: Array, args: argparse.Namespace) -> List[BenchResult]:
    global _GLOBAL_DTYPE
    _GLOBAL_DTYPE = x.dtype
    results: List[BenchResult] = []
    plan = make_algorithm_plan(x, args)
    for algorithm, family, setting, factory, notes in plan:
        try:
            encode, decode = factory()
        except Exception as e:
            results.append(BenchResult(column, algorithm, family, setting, "skip/unavailable", int(x.nbytes), None, None,
                                       None, None, None, None, None, None, None, f"{notes}; {type(e).__name__}: {e}"))
            continue
        res = run_codec(column, x, algorithm, family, setting, encode, decode, args.repeat, notes)
        results.append(res)
        if args.verbose:
            if res.status == "ok":
                print(f"[{column}] {algorithm:18s} {setting:28s} ratio={res.compression_ratio:.3f} c={res.compress_time_s:.6f}s d={res.decompress_time_s:.6f}s rmse={res.rmse}")
            else:
                print(f"[{column}] {algorithm:18s} {setting:28s} {res.status}: {res.notes}")
    return results


def main() -> int:
    script_root = Path(__file__).resolve().parents[1]
    default_input_dir = script_root / "dataset" / "forecasting"
    default_output = script_root / "result" / "forecasting_compression_benchmark_results.csv"

    parser = argparse.ArgumentParser(description="Benchmark lossy/lossless compression algorithms for TFB forecasting CSV data.")
    parser.add_argument("--input", default=None, help="Input CSV file or directory. Default: TFB-master/dataset/forecasting")
    parser.add_argument("--input-dir", default=str(default_input_dir), help="Directory used when --input is omitted")
    parser.add_argument("--pattern", default="*.csv", help="CSV glob pattern when input is a directory")
    parser.add_argument("--output", default=str(default_output), help="Output CSV path")
    parser.add_argument("--columns", default=None, help="Comma-separated wide-table columns or long-table series names to benchmark; default: all series")
    parser.add_argument("--max-files", type=int, default=None, help="Optional cap on number of CSV files")
    parser.add_argument("--max-series-per-file", type=int, default=None, help="Optional cap on series benchmarked per CSV file")
    parser.add_argument("--min-length", type=int, default=2, help="Skip series shorter than this after removing non-finite values")
    parser.add_argument("--dtype", default="float64", choices=["float64", "float32"], help="Numeric dtype used for benchmark payload")
    parser.add_argument("--repeat", type=int, default=3, help="Median of N runs for compression/decompression timing")
    parser.add_argument("--lossy-ratios", default="0.01,0.05,0.1", help="Coefficient/segment keep ratios for FFT/DCT/DWT/PAA")
    parser.add_argument("--error-bounds", default="0.001,0.01,0.05", help="Relative-to-range error bounds for PLA/RDP/SZ/ZFP")
    parser.add_argument("--wavelet", default="db4", help="Wavelet for DWT codec if PyWavelets is installed")
    parser.add_argument("--gzip-level", type=int, default=6, help="gzip compression level, 1-9")
    parser.add_argument("--verbose", action="store_true", help="Print progress")
    args = parser.parse_args()

    args.lossy_ratios = parse_float_list(args.lossy_ratios)
    args.error_bounds = parse_float_list(args.error_bounds)
    selected = parse_name_list(args.columns)
    files = discover_csv_files(args.input, args.input_dir, args.pattern, args.max_files)

    all_results: List[BenchResult] = []
    series_meta: Dict[str, Dict[str, str]] = {}
    for path in files:
        rel_path = os.path.relpath(path, script_root)
        if args.verbose:
            print(f"\nReading {rel_path}")
        for series_name, series_format, values in iter_forecasting_series(path, selected, args.dtype, args.max_series_per_file):
            values = values[np.isfinite(values)]
            if len(values) < args.min_length:
                if args.verbose:
                    print(f"[{rel_path}/{series_name}] skip: length {len(values)} < min_length {args.min_length}")
                continue
            label = f"{rel_path}::{series_name}"
            series_meta[label] = {
                "dataset": rel_path,
                "series": series_name,
                "series_format": series_format,
                "series_length": str(len(values)),
            }
            all_results.extend(bench_column(label, values, args))

    if not all_results:
        print("No series were benchmarked. Check --input/--columns/--min-length.")
        return 1

    out = pd.DataFrame([r.__dict__ for r in all_results])
    meta_df = pd.DataFrame.from_dict(series_meta, orient="index")
    if not meta_df.empty:
        out = out.join(meta_df, on="column")
        ordered = ["dataset", "series", "series_format", "series_length"]
        out = out[ordered + [c for c in out.columns if c not in ordered]]
    sort_cols = ["dataset", "series", "status", "family", "algorithm", "setting"] if "dataset" in out.columns else ["column", "status", "family", "algorithm", "setting"]
    out = out.sort_values(sort_cols, kind="stable")
    output_parent = os.path.dirname(os.path.abspath(args.output))
    if output_parent:
        os.makedirs(output_parent, exist_ok=True)
    out.to_csv(args.output, index=False)

    ok = out[out["status"] == "ok"].copy()
    print(f"Saved benchmark results to: {args.output}")
    print(f"Benchmarked {len(series_meta)} series from {len(files)} CSV file(s).")
    if not ok.empty:
        show_cols = ["dataset", "series", "algorithm", "family", "setting", "compression_ratio", "compress_time_s", "decompress_time_s", "compress_bw_MB_s", "decompress_bw_MB_s", "rmse", "max_abs_error"]
        show_cols = [c for c in show_cols if c in ok.columns]
        with pd.option_context("display.max_rows", 80, "display.max_columns", None, "display.width", 220):
            print(ok[show_cols].to_string(index=False))
    skipped = out[out["status"] != "ok"]
    if not skipped.empty:
        print("\nSkipped/unavailable algorithms:")
        print(skipped[["algorithm", "setting", "notes"]].drop_duplicates().to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

'''

python TFB-master/Compress_Test_Sripts/forecasting_compression_benchmark.py \
  --input TFB-master/dataset/forecasting/ETTh1.csv \
  --columns HUFL \
  --output TFB-master/result/forecasting_compression_benchmark_results.csv \
  --repeat 3 \
  --lossy-ratios 0.01,0.05,0.1 \
  --error-bounds 0.001,0.01,0.05

python TFB-master/Compress_Test_Sripts/forecasting_compression_benchmark.py \
  --max-files 10 \
  --max-series-per-file 2 \
  --repeat 1

python Compress_Test_Sripts/forecasting_compression_benchmark.py \
  --input dataset/forecasting/ETTh1.csv \
  --output Compress_Test_Sripts/result/ETTh1_compression_results.csv \
  --repeat 3

'''
