from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import csv
import copy
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

os.environ.setdefault("MPLCONFIGDIR", f"/tmp/{os.environ.get('USER', str(os.getuid()))}_matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import numpy as np
from astropy.visualization import ZScaleInterval
from PIL import Image, ImageDraw, ImageFont
import torch

from data_filtering.sam_input_scaling import (
    anscombe_single as display_anscombe_single,
    current_sam_zscore as display_sam_zscore,
    lupton_single as display_lupton_single,
)

DEFAULT_CELLECT_ROOT = Path(__file__).resolve().parents[2]
CELLECT_ROOT = Path(os.environ.get("CELLECT_ROOT", str(DEFAULT_CELLECT_ROOT))).expanduser().resolve()
if str(CELLECT_ROOT) not in sys.path:
    sys.path.insert(0, str(CELLECT_ROOT))

from eval.datasets import (  # noqa: E402
    DEFAULT_HSC_RAW_BANDS,
    DEFAULT_HSC_COADD_FITS_ROOT,
    DEFAULT_HSC_DENOISED_FITS_ROOT,
    DEFAULT_HSC_NOISY_FITS_ROOT,
    DEFAULT_HSC_WEIGHT_ROOT,
    DEFAULT_HSC_RAW_ROOT,
    DEFAULT_JWST_NIRCAM_ROOT,
    DEFAULT_MESSIER_ROOT,
    DEFAULT_ZTF_BANDS,
    DEFAULT_ZTF_CUT_ORIGIN_DIR,
    DEFAULT_ZTF_FIELD,
    DEFAULT_ZTF_ROOT,
    DEFAULT_ZTF_TILE_SIZE,
    FrameRef,
    HscImageAccess,
    HscRawAccess,
    JwstNircamAccess,
    MessierAccess,
    ZtfAccess,
)
from eval.datasets.parallel_load import ParallelLoad
from eval.datasets.array_cache import ArrayCache
from eval.hsctiles.browser_masks import decode_masks, overlay_masks
from eval.hsctiles.browser_confidence import confidence_maps, confidence_overlay_uint8, confidence_display_options
from eval.datasets.base import patch_sort_key  # noqa: E402
from eval.eval_utils import (  # noqa: E402
    detection_rows,
    draw_ellipses,
    infer_cellect,
    load_cellect_model,
    make_training_rgb,
    select_band_outputs,
    write_detection_regions,
    zscale_gray,
)
from utils.source_snr import SourceSnrConfig, angular_aperture_config, filter_snr_rows, measure_source_snrs, measure_source_snrs_both  # noqa: E402


DEFAULT_ROOT = DEFAULT_HSC_RAW_ROOT
DEFAULT_BANDS = DEFAULT_HSC_RAW_BANDS
DEFAULT_CHECKPOINT = Path("/data/czh23/ckpts/sam_anscombe_0803/epoch_0030.pt")


PAGES_DIR = Path(__file__).with_name("pages")
HTML_PATH = PAGES_DIR / "index.html"
ASSETS_DIR = CELLECT_ROOT / "eval" / "assets"
_SNR_LOG_LOCK = threading.Lock()


def _log_snr(ref: FrameRef, context: str, methods: str, stage: str, status: str,
             n_sources: int, *, seconds: float | None = None,
             log_path: Path | None = None, **details: Any) -> None:
    fields = [f"[snr] {time.strftime('%Y-%m-%dT%H:%M:%S')}", f"context={context}",
              f"token={ref.token}", f"candidate={ref.candidate_id}",
              f"worker={threading.current_thread().name}", f"methods={methods}",
              f"sources={n_sources}", f"stage={stage}", f"status={status}"]
    if seconds is not None:
        fields.append(f"elapsed={seconds:.3f}s")
    fields.extend(f"{key}={value}" for key, value in details.items())
    # Keep each message intact when multiple export workers finish together.
    line = " ".join(fields)
    with _SNR_LOG_LOCK:
        print(line, flush=True)
        if log_path is not None:
            try:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
            except OSError as exc:
                print(f"[snr] unable to append log {log_path}: {exc}", file=sys.stderr, flush=True)


def _slug_text(text: str, *, fallback: str = "run") -> str:
    clean = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in str(text).strip())
    clean = "_".join(part for part in clean.split("_") if part)
    return clean or fallback


def _session_name(run_name: str, stamp: str) -> str:
    run_name = str(run_name or "").strip()
    if not run_name:
        return stamp
    return f"{_slug_text(run_name)}_{stamp}"


def _parse_tile_xy(tile_id: str) -> tuple[int, int] | None:
    match = re.fullmatch(r"x(\d+)_y(\d+)", str(tile_id))
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def _tile_id_candidates(text: str, y: int | None = None) -> list[str]:
    raw = str(text or "").strip()
    values: list[tuple[int, int]] = []
    match = re.fullmatch(r"x(\d+)_y(\d+)", raw)
    if match:
        values.append((int(match.group(1)), int(match.group(2))))
    elif "," in raw:
        parts = [part.strip() for part in raw.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            values.append((int(parts[0]), int(parts[1])))
    elif y is not None and raw:
        values.append((int(raw), int(y)))
    out: list[str] = []
    for x_value, y_value in values:
        for candidate in (f"x{x_value}_y{y_value}", f"x{x_value:03d}_y{y_value:03d}"):
            if candidate not in out:
                out.append(candidate)
    if raw and raw not in out:
        out.insert(0, raw)
    return out


def _tile_heat_color(count: int) -> tuple[int, int, int]:
    count = int(count)
    if count <= 0:
        return (178, 181, 176)
    level = min(15, max(1, count))
    t = (level - 1) / 14.0 if level > 1 else 0.0
    if t <= 0.5:
        u = t / 0.5
        c0 = np.array([35, 165, 95], dtype=np.float32)
        c1 = np.array([245, 225, 40], dtype=np.float32)
    else:
        u = (t - 0.5) / 0.5
        c0 = np.array([245, 225, 40], dtype=np.float32)
        c1 = np.array([215, 55, 45], dtype=np.float32)
    color = np.rint((1.0 - u) * c0 + u * c1).astype(int)
    return int(color[0]), int(color[1]), int(color[2])


def load_html() -> bytes:
    return HTML_PATH.read_bytes()


def display_gray(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    try:
        lo, hi = ZScaleInterval().get_limits(finite)
    except Exception:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = np.clip((np.nan_to_num(arr, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    return np.flipud(np.rint(255.0 * scaled).astype(np.uint8))


def _finite_stats(image: np.ndarray) -> tuple[np.ndarray, float, float]:
    arr = np.asarray(image, dtype=np.float32)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return finite, 0.0, 1.0
    lo = float(np.min(finite))
    hi = float(np.max(finite))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        hi = lo + 1.0
    return finite, lo, hi


def _percentile_or_default(values: np.ndarray, pct: float, default: float) -> float:
    if values.size == 0:
        return float(default)
    pct = min(100.0, max(0.0, float(pct)))
    value = float(np.percentile(values, pct))
    return value if np.isfinite(value) else float(default)


def _display_limits(
    image: np.ndarray,
    *,
    custom: bool,
    low_pct: float,
    high_pct: float,
    low_value: float | None,
    high_value: float | None,
    default_low: float | None = None,
    default_high: float | None = None,
) -> tuple[float, float]:
    finite, image_min, image_max = _finite_stats(image)
    if custom:
        lo = float(low_value) if low_value is not None and np.isfinite(low_value) else _percentile_or_default(finite, low_pct, image_min)
        hi = float(high_value) if high_value is not None and np.isfinite(high_value) else _percentile_or_default(finite, high_pct, image_max)
    else:
        lo = image_min if default_low is None else float(default_low)
        hi = image_max if default_high is None else float(default_high)
    if not np.isfinite(lo):
        lo = image_min
    if not np.isfinite(hi):
        hi = image_max
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def _normalize_between(image: np.ndarray, lo: float, hi: float) -> np.ndarray:
    safe = np.nan_to_num(np.asarray(image, dtype=np.float32), nan=float(lo), posinf=float(hi), neginf=float(lo))
    return np.clip((safe - float(lo)) / max(float(hi) - float(lo), 1e-6), 0.0, 1.0).astype(np.float32)


def _display_scaled_plane(
    image: np.ndarray,
    *,
    display_scaling: str,
    scale_custom: bool = False,
    scale_low_pct: float = 0.0,
    scale_high_pct: float = 100.0,
    scale_low_value: float | None = None,
    scale_high_value: float | None = None,
    log_a: float = 1000.0,
    lupton_stretch: float = 0.5,
    lupton_q: float = 20.0,
    anscombe_scale: float = 1000.0,
) -> np.ndarray:
    mode = str(display_scaling or "zscale").strip().lower().replace("_", "-")
    arr = np.asarray(image, dtype=np.float32)
    finite, image_min, image_max = _finite_stats(arr)
    if mode == "zscale":
        try:
            lo, hi = ZScaleInterval().get_limits(finite)
        except Exception:
            lo, hi = image_min, image_max
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            lo, hi = image_min, image_max
        return _normalize_between(arr, lo, hi)
    if mode == "zmax":
        lo, hi = _display_limits(
            arr,
            custom=scale_custom,
            low_pct=scale_low_pct,
            high_pct=scale_high_pct,
            low_value=scale_low_value,
            high_value=scale_high_value,
        )
        return _normalize_between(arr, lo, hi)
    if mode == "asinh":
        _z, stats = display_sam_zscore(arr)
        default_low = float(stats.get("zscore_median", stats.get("median", image_min)))
        lo, hi = _display_limits(
            arr,
            custom=scale_custom,
            low_pct=scale_low_pct,
            high_pct=scale_high_pct,
            low_value=scale_low_value,
            high_value=scale_high_value,
            default_low=default_low,
            default_high=image_max,
        )
        x = _normalize_between(arr, lo, hi)
        return np.clip(np.arcsinh(10.0 * x) / 3.0, 0.0, 1.0).astype(np.float32)
    if mode == "log":
        lo, hi = _display_limits(
            arr,
            custom=scale_custom,
            low_pct=scale_low_pct,
            high_pct=scale_high_pct,
            low_value=scale_low_value,
            high_value=scale_high_value,
            default_low=image_min,
            default_high=image_max,
        )
        x = _normalize_between(arr, lo, hi)
        a = float(log_a) if np.isfinite(float(log_a)) and float(log_a) > 0.0 else 1000.0
        return np.clip(np.log1p(a * x) / np.log1p(a), 0.0, 1.0).astype(np.float32)
    if mode == "lupton":
        _z, stats = display_sam_zscore(arr)
        default_low = float(stats.get("zscore_median", stats.get("median", image_min)))
        lo, hi = _display_limits(
            arr,
            custom=scale_custom,
            low_pct=scale_low_pct,
            high_pct=scale_high_pct,
            low_value=scale_low_value,
            high_value=scale_high_value,
            default_low=default_low,
            default_high=image_max,
        )
        clipped = np.clip(np.nan_to_num(arr, nan=lo, posinf=hi, neginf=lo), lo, hi)
        plane, _stats = display_lupton_single(clipped, minimum=lo, stretch=lupton_stretch, q=lupton_q)
        return np.clip(np.nan_to_num(plane, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0).astype(np.float32)
    if mode == "anscombe":
        base = np.clip(np.nan_to_num(arr, nan=image_min, posinf=image_max, neginf=image_min), image_min, image_max)
        plane, _stats = display_anscombe_single(base, scale=anscombe_scale, clip=False)
        lo, hi = _display_limits(
            plane,
            custom=scale_custom,
            low_pct=scale_low_pct,
            high_pct=scale_high_pct,
            low_value=None,
            high_value=None,
        )
        return _normalize_between(plane, lo, hi)
    if mode == "square":
        lo, hi = _display_limits(
            arr,
            custom=scale_custom,
            low_pct=scale_low_pct,
            high_pct=scale_high_pct,
            low_value=scale_low_value,
            high_value=scale_high_value,
        )
        x = np.maximum(np.nan_to_num(arr, nan=lo, posinf=hi, neginf=lo) - lo, 0.0)
        y = x * x
        return np.clip(y / max((hi - lo) * (hi - lo), 1e-6), 0.0, 1.0).astype(np.float32)
    raise ValueError(f"unknown display scaling: {display_scaling}")


def _smooth_float_image(image: np.ndarray, sigma: float) -> np.ndarray:
    sigma = float(sigma)
    arr = np.asarray(image, dtype=np.float32)
    if sigma <= 0.0:
        return arr
    finite = np.isfinite(arr)
    fill = float(np.nanmedian(arr[finite])) if np.any(finite) else 0.0
    arr = np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill).astype(np.float32, copy=False)
    radius = max(1, int(np.ceil(2.0 * sigma)))
    axis = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (axis / sigma) ** 2)
    kernel /= np.sum(kernel)

    def convolve_axis(values: np.ndarray, axis_index: int) -> np.ndarray:
        pad = [(0, 0)] * values.ndim
        pad[axis_index] = (radius, radius)
        padded = np.pad(values, pad, mode="reflect")
        return np.apply_along_axis(lambda line: np.convolve(line, kernel, mode="valid"), axis_index, padded)

    out = convolve_axis(arr, 1)
    out = convolve_axis(out, 0)
    return out.astype(np.float32, copy=False)


def _boxcar_float_image(image: np.ndarray, radius: int) -> np.ndarray:
    radius = int(radius)
    arr = np.asarray(image, dtype=np.float32)
    if radius <= 0:
        return arr
    finite = np.isfinite(arr)
    fill = float(np.nanmedian(arr[finite])) if np.any(finite) else 0.0
    arr = np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill).astype(np.float32, copy=False)
    size = 2 * radius + 1
    padded = np.pad(arr, ((radius, radius), (radius, radius)), mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    total = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    return (total / float(size * size)).astype(np.float32, copy=False)


def _tophat_float_image(image: np.ndarray, radius: int) -> np.ndarray:
    radius = int(radius)
    arr = np.asarray(image, dtype=np.float32)
    if radius <= 0:
        return arr
    finite = np.isfinite(arr)
    fill = float(np.nanmedian(arr[finite])) if np.any(finite) else 0.0
    arr = np.nan_to_num(arr, nan=fill, posinf=fill, neginf=fill).astype(np.float32, copy=False)
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    mask = ((xx * xx + yy * yy) <= radius * radius).astype(np.float32)
    denom = float(mask.sum())
    padded = np.pad(arr, ((radius, radius), (radius, radius)), mode="reflect")
    out = np.zeros_like(arr, dtype=np.float32)
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            weight = float(mask[dy, dx])
            if weight:
                out += weight * padded[dy : dy + arr.shape[0], dx : dx + arr.shape[1]]
    return (out / denom).astype(np.float32, copy=False)


def _display_filter_image(
    image: np.ndarray,
    *,
    smooth_mode: str = "none",
    smooth_sigma: float = 1.0,
    smooth_radius: int = 1,
) -> np.ndarray:
    mode = str(smooth_mode or "none").replace("_", "-").lower()
    if mode in {"", "none", "off"}:
        return np.asarray(image, dtype=np.float32)
    if mode == "gaussian":
        return _smooth_float_image(image, float(smooth_sigma))
    if mode == "boxcar":
        return _boxcar_float_image(image, int(smooth_radius))
    if mode == "tophat":
        return _tophat_float_image(image, int(smooth_radius))
    raise ValueError(f"unknown smoothing mode: {smooth_mode}")


def _png_bytes(rgb_or_gray: np.ndarray) -> bytes:
    arr = np.asarray(rgb_or_gray)
    handle = io.BytesIO()
    if arr.ndim == 2:
        image = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    else:
        image = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    image.save(handle, format="PNG", optimize=True)
    return handle.getvalue()


def _overlay_png_bytes(image: np.ndarray, rows: list[dict[str, float]], *, draw_centers: bool, invert_background: bool = False) -> bytes:
    rgb = draw_ellipses(
        image,
        rows,
        color="cyan",
        draw_centers=draw_centers,
        point_color="blue",
        invert_background=invert_background,
    )
    arr = np.clip(np.rint(np.flipud(rgb) * 255.0), 0, 255).astype(np.uint8)
    return _png_bytes(arr)


def _overlay_uint8(image: np.ndarray, rows: list[dict[str, float]], *, draw_centers: bool, invert_background: bool = False) -> np.ndarray:
    rgb = draw_ellipses(
        image,
        rows,
        color="cyan",
        draw_centers=draw_centers,
        point_color="blue",
        invert_background=invert_background,
    )
    return np.clip(np.rint(np.flipud(rgb) * 255.0), 0, 255).astype(np.uint8)


def _input_overlay_channel(scaled: np.ndarray, scaling: str) -> tuple[int, np.ndarray] | None:
    label = str(scaling).replace("_", "-").lower()
    arr = np.asarray(scaled, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] <= 0:
        return None
    if "log-lupton" in label or "lupton" in label:
        idx = min(2, arr.shape[0] - 1)
        return idx, arr[idx]
    if "anscombe" in label or "zscore" in label:
        return 0, arr[0]
    return None


def _input_shape_overlay_png_bytes(
    scaled: np.ndarray,
    rows: list[dict[str, float]],
    *,
    scaling: str,
    clip_threshold: float,
    draw_centers: bool,
    invert_background: bool = False,
    use_row_colors: bool = False,
) -> bytes:
    selection = _input_overlay_channel(scaled, scaling)
    if selection is None:
        gray = display_gray(np.asarray(scaled[0] if np.asarray(scaled).ndim == 3 else scaled))
        if invert_background:
            gray = 255 - gray
        return _png_bytes(gray)
    channel_idx, channel = selection
    rgb = draw_ellipses(
        channel,
        rows,
        color=None if use_row_colors else "cyan",
        draw_centers=draw_centers,
        point_color=None if use_row_colors else "blue",
        invert_background=invert_background,
        input_scaled_background=True,
        input_scaling=scaling,
        input_channel_index=channel_idx,
        input_clip_threshold=float(clip_threshold),
    )
    arr = np.clip(np.rint(np.flipud(rgb) * 255.0), 0, 255).astype(np.uint8)
    return _png_bytes(arr)


def _input_display_png_bytes(
    scaled: np.ndarray,
    *,
    scaling: str,
    clip_threshold: float,
    invert_background: bool = False,
) -> bytes:
    return _input_shape_overlay_png_bytes(
        scaled,
        [],
        scaling=scaling,
        clip_threshold=float(clip_threshold),
        draw_centers=False,
        invert_background=invert_background,
    )


def _input_shape_overlay_uint8(
    scaled: np.ndarray,
    rows: list[dict[str, float]],
    *,
    scaling: str,
    clip_threshold: float,
    draw_centers: bool,
    smooth_mode: str = "none",
    smooth_sigma: float = 1.0,
    smooth_radius: int = 1,
    invert_background: bool = False,
    use_row_colors: bool = False,
) -> np.ndarray:
    selection = _input_overlay_channel(scaled, scaling)
    if selection is None:
        gray = display_gray(np.asarray(scaled[0] if np.asarray(scaled).ndim == 3 else scaled))
        if invert_background:
            gray = 255 - gray
        return np.repeat(gray[..., None], 3, axis=2)
    channel_idx, channel = selection
    channel = _display_filter_image(
        channel,
        smooth_mode=smooth_mode,
        smooth_sigma=smooth_sigma,
        smooth_radius=smooth_radius,
    )
    rgb = draw_ellipses(
        channel,
        rows,
        color=None if use_row_colors else "cyan",
        draw_centers=draw_centers,
        point_color=None if use_row_colors else "blue",
        invert_background=invert_background,
        input_scaled_background=True,
        input_scaling=scaling,
        input_channel_index=channel_idx,
        input_clip_threshold=float(clip_threshold),
    )
    return np.clip(np.rint(np.flipud(rgb) * 255.0), 0, 255).astype(np.uint8)


def _input_display_uint8(
    scaled: np.ndarray,
    *,
    scaling: str,
    clip_threshold: float,
    smooth_mode: str = "none",
    smooth_sigma: float = 1.0,
    smooth_radius: int = 1,
    invert_background: bool = False,
) -> np.ndarray:
    return _input_shape_overlay_uint8(
        scaled,
        [],
        scaling=scaling,
        clip_threshold=float(clip_threshold),
        draw_centers=False,
        smooth_mode=smooth_mode,
        smooth_sigma=smooth_sigma,
        smooth_radius=smooth_radius,
        invert_background=invert_background,
    )


def _display_input_uint8(
    image: np.ndarray,
    *,
    display_scaling: str,
    scale_custom: bool = False,
    scale_low_pct: float = 0.0,
    scale_high_pct: float = 100.0,
    scale_low_value: float | None = None,
    scale_high_value: float | None = None,
    smooth_mode: str = "none",
    smooth_sigma: float = 1.0,
    smooth_radius: int = 1,
    invert_background: bool = False,
) -> np.ndarray:
    plane = _display_scaled_plane(
        image,
        display_scaling=display_scaling,
        scale_custom=scale_custom,
        scale_low_pct=scale_low_pct,
        scale_high_pct=scale_high_pct,
        scale_low_value=scale_low_value,
        scale_high_value=scale_high_value,
    )
    plane = _display_filter_image(
        plane,
        smooth_mode=smooth_mode,
        smooth_sigma=smooth_sigma,
        smooth_radius=smooth_radius,
    )
    gray = np.clip(np.rint(np.nan_to_num(plane, nan=0.0, posinf=1.0, neginf=0.0) * 255.0), 0, 255).astype(np.uint8)
    if invert_background:
        gray = 255 - gray
    return np.repeat(np.flipud(gray)[..., None], 3, axis=2)


def _display_input_shape_overlay_uint8(
    image: np.ndarray,
    rows: list[dict[str, float]],
    *,
    display_scaling: str,
    scale_custom: bool = False,
    scale_low_pct: float = 0.0,
    scale_high_pct: float = 100.0,
    scale_low_value: float | None = None,
    scale_high_value: float | None = None,
    draw_centers: bool,
    smooth_mode: str = "none",
    smooth_sigma: float = 1.0,
    smooth_radius: int = 1,
    invert_background: bool = False,
    use_row_colors: bool = False,
) -> np.ndarray:
    plane = _display_scaled_plane(
        image,
        display_scaling=display_scaling,
        scale_custom=scale_custom,
        scale_low_pct=scale_low_pct,
        scale_high_pct=scale_high_pct,
        scale_low_value=scale_low_value,
        scale_high_value=scale_high_value,
    )
    plane = _display_filter_image(
        plane,
        smooth_mode=smooth_mode,
        smooth_sigma=smooth_sigma,
        smooth_radius=smooth_radius,
    )
    rgb = draw_ellipses(
        plane,
        rows,
        color=None if use_row_colors else "cyan",
        draw_centers=draw_centers,
        point_color=None if use_row_colors else "blue",
        invert_background=invert_background,
        input_scaled_background=True,
        input_scaling="zscore-no-upper",
        input_channel_index=0,
        input_clip_threshold=1.0,
    )
    return np.clip(np.rint(np.flipud(rgb) * 255.0), 0, 255).astype(np.uint8)


def _draw_centers_on_uint8(image_rgb: np.ndarray, rows: list[dict[str, float]], *, radius: int = 5) -> np.ndarray:
    arr = np.asarray(image_rgb).copy()
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    height, width = arr.shape[:2]
    pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil)
    color = (0, 90, 255)
    for row in rows:
        x = int(round(float(row.get("x", 0.0))))
        y = height - 1 - int(round(float(row.get("y", 0.0))))
        if x < 0 or x >= width or y < 0 or y >= height:
            continue
        draw.line((x - radius, y, x + radius, y), fill=color, width=1)
        draw.line((x, y - radius, x, y + radius), fill=color, width=1)
    return np.asarray(pil, dtype=np.uint8)


def detection_export_title(candidate_id: str, count: int, mode: str = 'detected', *, input_shape=False) -> str:
    if mode == 'detected':
        return f'Detected: {int(count)}'
    if mode == 'none':
        return ''
    if mode == 'full':
        return f'{candidate_id} {"input shape " if input_shape else ""}detections={int(count)}'
    raise ValueError('export title mode must be detected, full, or none')


def export_title_options(mode='detected', font_size=22.) -> dict[str, Any]:
    detection_export_title('', 0, mode)
    font_size = float(font_size)
    if not np.isfinite(font_size) or not 4 <= font_size <= 256:
        raise ValueError('export title font size must be between 4 and 256 pixels at width 512')
    return dict(mode=mode, font_size_at_512=font_size)


def _export_title_font(size: int):
    candidates = [os.environ.get('CELLECT_EXPORT_FONT', ''),
        str(Path.home()/'.local/share/fonts/Arial.ttf'), 'Arial.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf', 'DejaVuSans.ttf']
    for path in candidates:
        if not path:
            continue
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def titled_export_image(image_rgb: np.ndarray, title: str, *, min_image_size: int = 512,
                       font_size: float = 22.) -> Image.Image:
    """Title font scales with image width; science pixels are never rescaled down.

    At 512px, 22px matches 14pt when four images fill an 18.4-inch reference
    figure. The shorter count-only title has the same header height for all counts.
    """
    export_title_options(font_size=font_size)
    arr = np.asarray(image_rgb)
    if arr.ndim == 2:
        pil = Image.fromarray(arr.astype(np.uint8), mode="L").convert("RGB")
    else:
        pil = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
    scale = max(1, int(np.ceil(float(min_image_size) / float(max(pil.size)))))
    if scale > 1:
        pil = pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST)
    if not title:
        return pil
    pixels = max(1, int(round(float(font_size)*pil.width/512.)))
    font = _export_title_font(pixels)
    pad = max(4, int(round(pixels*.35)))
    # Detailed titles can wrap; never silently reduce their font size.
    probe = ImageDraw.Draw(pil)
    lines = []
    line = ''
    for char in str(title):
        if char == '\n' or (line and probe.textlength(line+char,font=font)>pil.width-2*pad):
            lines.append(line);line=''
            if char=='\n':continue
        line += char
    lines.append(line)
    line_h = int(np.ceil(pixels*1.20))
    title_h = 2*pad+len(lines)*line_h
    canvas = Image.new("RGB", (pil.width, pil.height + title_h), "white")
    canvas.paste(pil, (0, title_h))
    draw = ImageDraw.Draw(canvas)
    for index, line in enumerate(lines):
        bbox = draw.textbbox((0,0),line,font=font)
        x = (pil.width-(bbox[2]-bbox[0]))/2-bbox[0]
        y = pad+index*line_h+(line_h-(bbox[3]-bbox[1]))/2-bbox[1]
        draw.text((x,y),line,fill=(20,20,20),font=font)
    return canvas


def _save_titled_png(path: Path, image_rgb: np.ndarray, title: str, *, min_image_size: int = 512,
                     font_size: float = 22.) -> None:
    canvas = titled_export_image(image_rgb,title,min_image_size=min_image_size,font_size=font_size)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


_SNR_PLOT_LOCK = threading.Lock()


def _save_snr_overlay_png(
    path: Path,
    image: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    title: str,
    threshold: float = 5.0,
) -> None:
    # Matplotlib has global state; only rendering is serialized, not SNR work.
    with _SNR_PLOT_LOCK:
        _save_snr_overlay_png_locked(path, image, rows, title=title, threshold=threshold)


def _save_snr_overlay_png_locked(
    path: Path,
    image: np.ndarray,
    rows: list[dict[str, Any]],
    *,
    title: str,
    threshold: float = 5.0,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as patheffects
    from matplotlib.patches import Ellipse

    arr = np.asarray(image, dtype=np.float32)
    height, width = arr.shape
    fig, ax = plt.subplots(figsize=(width / 100.0, height / 100.0), dpi=100)
    ax.imshow(zscale_gray(arr), origin="lower", cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    for row in sorted(rows, key=lambda item: abs(float(item.get("major", 1.0)) * float(item.get("minor", 1.0))), reverse=True):
        snr = float(row.get("snr", float("nan")))
        bad = bool(int(row.get("snr_bad", 0))) or not np.isfinite(snr)
        color = "0.65" if bad else ("lime" if snr > float(threshold) else "red")
        x = float(row.get("x", 0.0))
        y = float(row.get("y", 0.0))
        major = max(abs(float(row.get("major", 1.0))), 1.0)
        minor = max(abs(float(row.get("minor", 1.0))), 1.0)
        theta = float(row.get("theta", 0.0))
        if abs(theta) > 2.0 * np.pi:
            theta = np.deg2rad(theta)
        ax.add_patch(
            Ellipse(
                (x, y),
                width=2.0 * major,
                height=2.0 * minor,
                angle=float(np.rad2deg(theta)),
                fill=False,
                edgecolor=color,
                linewidth=1.1,
                alpha=0.95,
            )
        )
        label = "bad" if bad else f"{snr:.1f}"
        ax.text(
            x + 4.0,
            y + 4.0,
            label,
            color=color,
            fontsize=7,
            fontweight="bold",
            path_effects=[patheffects.withStroke(linewidth=1.6, foreground="black")],
        )
    ax.set_title(title, fontsize=10)
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 0.94)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


from eval.datasets.jwst_fields import (CosmosAccess, AbellAccess, DEFAULT_COSMOS_ROOT, DEFAULT_ABELL_PLAN, JWST_DATASETS)


def dataset_label(dataset_id: str) -> str:
    return {
        "hsc_raw": "HSC raw tiles",
        "sitian": "Sitian",
        "hsc_image": "HSC coadd/noisy/denoised",
        "ztf": "ZTF",
        "jwst": "JWST NIRCam fields",
        "jwst_cosmos": "COSMOS 1727 / 5893",
        "jwst_abell": "Abell 2744 half coadd",
    }.get(str(dataset_id), str(dataset_id))


def make_access(dataset_id: str, args: argparse.Namespace, tract: str):
    def path_arg(name: str, default: Path) -> Path:
        value = getattr(args, name, None)
        return Path(default if value is None else value)

    dataset_id = str(dataset_id)
    if dataset_id == "hsc_raw":
        return HscRawAccess(Path(args.root), tract)
    if dataset_id == "hsc_image":
        return HscImageAccess(
            path_arg('hsc_image_root', Path('/data/czh23/direct_zarr_v4_anscombe')),
            tract,
            weight_root=path_arg("hsc_weight_root", DEFAULT_HSC_WEIGHT_ROOT),
            coadd_weight_root=path_arg("hsc_coadd_weight_root", DEFAULT_HSC_WEIGHT_ROOT),
            variant_weight_root=path_arg("hsc_variant_weight_root", DEFAULT_HSC_WEIGHT_ROOT),
            coadd_fits_root=path_arg("hsc_coadd_fits_root", DEFAULT_HSC_COADD_FITS_ROOT),
            noisy_fits_root=path_arg("hsc_noisy_fits_root", DEFAULT_HSC_NOISY_FITS_ROOT),
            denoised_fits_root=path_arg("hsc_denoised_fits_root", DEFAULT_HSC_DENOISED_FITS_ROOT),
            sources=getattr(args, "hsc_sources", None),
            grid_mode=getattr(args, "hsc_grid_mode", "fits"),
            tile_stride=getattr(args, 'hsc_tile_stride', 368),
            cutout_plan=getattr(args, 'hsc_cutout_plan', None),
        )
    if dataset_id == "sitian":
        return MessierAccess(Path(args.messier_root), tract, selection_mode=str(args.messier_tile_mode))
    if dataset_id == "ztf":
        return ZtfAccess(
            Path(args.ztf_root),
            tract,
            ccd=str(args.ztf_ccd),
            tile_size=int(args.ztf_tile_size),
            cut_origin_dir=Path(args.ztf_cut_origin_dir) if args.ztf_cut_origin_dir else None,
        )
    if dataset_id == "jwst_cosmos":
        return CosmosAccess(path_arg("cosmos_root", DEFAULT_COSMOS_ROOT), tile_size=int(getattr(args, "jwst_tile_size", 512)),
                            lazy_browser=True, parent_cache_mb=getattr(args, "cosmos_parent_cache_mb", 320),
                            image_workers=getattr(args, "image_workers", 4))
    if dataset_id == "jwst_abell":
        return AbellAccess(path_arg("abell_plan", DEFAULT_ABELL_PLAN), tile_size=int(getattr(args, "jwst_tile_size", 512)))
    if dataset_id == "jwst":
        return JwstNircamAccess(
            Path(getattr(args, "jwst_root", DEFAULT_JWST_NIRCAM_ROOT)),
            "default",
            tile_size=int(getattr(args, "jwst_tile_size", 512)),
        )
    raise KeyError(f"unknown dataset: {dataset_id}")


class BrowserState:
    def __init__(
        self,
        args: argparse.Namespace,
        *,
        tract: str,
        patches: list[str],
        bands: list[str],
        n_tiles: int | None,
        all_tiles: bool,
        frames_per_tile: int | None = None,
        tiles_per_page: int | None = None,
        run_name: str = "",
        stamp: str | None = None,
    ) -> None:
        self.run_name = str(run_name or "")
        self.stamp = str(stamp or time.strftime("%Y%m%d_%H%M%S"))
        self.session_name = _session_name(self.run_name, self.stamp)
        self.dataset_id = str(getattr(args, "dataset", "hsc_raw"))
        self.args_tile_selection_mode = str(args.messier_tile_mode) if self.dataset_id == "sitian" else "default"
        self.access = make_access(self.dataset_id, args, tract)
        self.root = Path(getattr(self.access, "root", args.root)).expanduser().resolve()
        self.tract = str(tract)
        self.patches = sorted([str(value) for value in patches], key=patch_sort_key)
        self.patch = self.patches[0]
        self.bands = [str(value) for value in bands]
        if self.dataset_id == "sitian":
            default_n_tiles = int(args.messier_n_tiles)
            default_frames_per_tile = 1
        elif self.dataset_id == "ztf":
            default_n_tiles = int(args.ztf_n_tiles)
            default_frames_per_tile = int(args.ztf_frames_per_tile)
        elif self.dataset_id in JWST_DATASETS:
            default_n_tiles = int(args.jwst_n_tiles)
            default_frames_per_tile = 1
        else:
            default_n_tiles = int(args.n_tiles)
            default_frames_per_tile = int(args.frames_per_tile)
        self.n_tiles_requested = None if all_tiles else int(n_tiles if n_tiles is not None else default_n_tiles)
        self.all_tiles = bool(all_tiles)
        if self.dataset_id == "jwst_cosmos":
            self.all_tiles = True
            self.n_tiles_requested = None
        self.frames_per_tile = max(1, int(frames_per_tile if frames_per_tile is not None else default_frames_per_tile))
        if self.dataset_id in JWST_DATASETS:
            self.frames_per_tile = 1
        self.tiles_per_page = max(1, int(tiles_per_page if tiles_per_page is not None else args.tiles_per_page))
        self.detect_batch_size = max(1, int(args.detect_batch_size))
        self.seed = int(args.seed)
        self.visit = int(args.visit) if args.visit is not None else None
        self.frame_rank = int(args.frame_rank)
        self.strict_visit = bool(args.strict_visit)
        self.checkpoint = Path(args.checkpoint).expanduser().resolve()
        self.config = Path(args.config).expanduser().resolve() if args.config else None
        self.device_name = str(args.device)
        self.amp = str(args.amp)
        self.scaling_mode = str(args.scaling_mode)
        self.clip_threshold = float(args.clip_threshold)
        self.log_a = float(args.log_a)
        self.log_high_percentile = float(args.log_high_percentile)
        self.lupton_stretch = float(args.lupton_stretch)
        self.lupton_q = float(args.lupton_q)
        self.anscombe_clip = bool(args.anscombe_clip)
        self.anscombe_scale = float(args.anscombe_scale)
        if self.dataset_id in JWST_DATASETS and hasattr(self.access, "read_scaled_frame") and getattr(args, "jwst_input_scaling", "training_parent") == "training_parent":
            self.scaling_mode = "zscore-log-lupton-rgb"
            self.clip_threshold = 5.0
            self.log_a = 1000.0
        self.confidence_threshold = float(args.confidence_threshold)
        self.heatmap_threshold = self._validate_heatmap_threshold(getattr(args, 'heatmap_threshold', .5))
        config_path = self.config or self.checkpoint.parent / 'run_config.json'
        try:
            config = json.loads(config_path.read_text())
            self.proposal_mode = config.get('args', config).get('proposal_mode', 'auto')
        except (OSError, ValueError):
            self.proposal_mode = 'auto'
        if self.proposal_mode == 'heatmap':
            self.confidence_threshold = self.heatmap_threshold
        self.confidence_score = str(args.confidence_score)
        self.nms_radius = int(getattr(args, "active_nms_radius", args.nms_radius))
        self.center_refinement = str(args.center_refinement)
        self.center_refinement_radius = int(args.center_refinement_radius)
        self.shape_overlay_centers = bool(args.shape_overlay_centers)
        self.session_dir = Path(args.session_dir).expanduser().resolve()
        self.export_dir = Path(args.export_dir).expanduser().resolve()
        self.selected: set[str] = set()
        self.warnings: list[str] = []
        self.bands_by_patch: dict[str, list[str]] = {}
        self.selected_tiles_by_patch: dict[str, list[str]] = {}
        self.frame_slots_by_patch: dict[str, dict[str, int]] = {}
        self.refs_by_patch: dict[str, list[FrameRef]] = {}
        self.ref_by_token: dict[str, FrameRef] = {}
        self.input_png_by_token: dict[str, bytes] = {}
        self.detect_png_by_token: dict[str, bytes] = {}
        self.input_shape_png_by_token: dict[str, bytes] = {}
        self.detect_rows_by_token: dict[str, list[dict[str, float]]] = {}
        self._detection_revision = 0
        self.confidence_paths_by_token: dict[str, Path] = {}
        self._confidence_cache = ArrayCache(32 * 1024**2)
        self.snr_rows_by_token_method: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.snr_config = SourceSnrConfig()
        self.snr_workers = max(1, int(getattr(args, "snr_workers", 4)))
        self.snr_aperture_diameter_arcsec = getattr(args, "snr_aperture_diameter_arcsec", None)
        if self.snr_aperture_diameter_arcsec is not None and (not np.isfinite(self.snr_aperture_diameter_arcsec) or self.snr_aperture_diameter_arcsec <= 0):
            raise ValueError("--snr-aperture-diameter-arcsec must be positive")
        self._snr_load = ParallelLoad(self.snr_workers, "source-snr")
        self._snr_scale_cache = {}
        self.tile_map_png_by_patch: dict[str, bytes] = {}
        self._model_by_bands: dict[tuple[str, ...], tuple[torch.nn.Module, dict[str, Any]]] = {}
        self._model_lock = threading.Lock()
        self._frame_cache = ArrayCache(int(getattr(args, "browser_cache_mb", 128)) * 1024**2)
        self._mask_cache = ArrayCache(128 * 1024**2)
        self.image_workers = max(1, int(getattr(args, "image_workers", 4)))
        self.export_workers = max(1, int(getattr(args, "export_workers", 4)))
        self.export_title_mode = getattr(args, 'export_title_mode', 'detected')
        self.export_title_font_size = float(getattr(args, 'export_title_font_size', 22.))
        export_title_options(self.export_title_mode, self.export_title_font_size)
        self._export_lock = threading.Lock()
        self._export_progress_lock = threading.Lock()
        self._export_progress = {"stage": "idle", "completed": 0, "total": 0}
        self._detect_progress_lock = threading.Lock()
        self._detect_progress = {"stage": "idle", "completed": 0, "total": 0}
        self._image_load = ParallelLoad(self.image_workers, "image-read")
        self._scale_load = ParallelLoad(getattr(args, "scaling_workers", 2), "image-scale")
        if hasattr(self.access, "_parent_load"):
            self.access._parent_load = ParallelLoad(self._scale_load.workers, "parent-scaling")
        self._mask_lock = threading.RLock()
        self.make_masks = bool(getattr(args, "make_masks", True))
        self.mask_chunk_size = int(getattr(args, "mask_chunk_size", 32))
        self.mask_threshold = float(getattr(args, "mask_threshold", 0.0))
        self.mask_box_scale = float(getattr(args, "mask_box_scale", 1.0))
        self.mask_selection = str(getattr(args, "mask_selection", "pred_iou"))
        self.jwst_input_scaling = str(getattr(args, "jwst_input_scaling", "training_parent"))
        for patch in self.patches:
            self.selected_tiles_by_patch[patch] = self._choose_tiles(patch, self.seed + 1009 * len(self.selected_tiles_by_patch))
        self._tile_pages_by_patch = {}
        if self.dataset_id == "jwst_cosmos":
            self._tile_pages_by_patch = {p: self.access.browse_pages(p, self._bands_for_patch(p), self.tiles_per_page)
                                         for p in self.patches}
        self._build_refs()
        self._build_tile_maps()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._write_manifest()

    def _choose_tiles(self, patch: str, seed: int) -> list[str]:
        bands = self._usable_bands_for_patch(patch)
        self.bands_by_patch[patch] = bands
        if not bands:
            self.warnings.append(f"{patch}: no requested bands are available; page will be empty")
            return []
        try:
            tiles = self.access.choose_tiles(
                patch,
                bands,
                n_tiles=self.n_tiles_requested,
                all_tiles=self.all_tiles,
                seed=seed,
                mode=self.args_tile_selection_mode,
            )
        except Exception as exc:
            self.warnings.append(f"{patch}: tile selection failed: {exc}")
            print(f"WARNING: {patch}: tile selection failed: {exc}", flush=True)
            traceback.print_exc()
            return []
        if not tiles:
            self.warnings.append(f"{patch}: no common tiles for available bands {bands}; page will be empty")
        return tiles

    def _usable_bands_for_patch(self, patch: str) -> list[str]:
        if self.dataset_id in JWST_DATASETS and hasattr(self.access, "image_file"):
            usable = []
            for band in self.bands:
                try:
                    self.access.image_file(band, patch)
                except Exception as exc:
                    self.warnings.append(f"{patch}: skip unavailable {band}: {exc}")
                    print(f"WARNING: {patch}: skip unavailable {band}: {exc}", flush=True)
                    continue
                usable.append(band)
            return usable
        if self.dataset_id in {"hsc_raw", "ztf"} and hasattr(self.access, "valid_tiles_for_band"):
            usable = []
            for band in self.bands:
                try:
                    valid = self.access.valid_tiles_for_band(band, patch)
                except Exception as exc:
                    self.warnings.append(f"{patch}: skip unavailable {band}: {exc}")
                    print(f"WARNING: {patch}: skip unavailable {band}: {exc}", flush=True)
                    continue
                if valid:
                    usable.append(band)
                else:
                    self.warnings.append(f"{patch}: skip empty {band}")
                    print(f"WARNING: {patch}: skip empty {band}", flush=True)
            return usable
        return list(self.bands)

    def _bands_for_patch(self, patch: str | None = None) -> list[str]:
        return self.bands_by_patch.get(str(patch or self.patch), list(self.bands))

    def _tile_slot_count(self, patch: str, tile_id: str) -> int:
        return self.access.tile_slot_count(
            patch,
            tile_id,
            self._bands_for_patch(patch),
            frames_per_tile=self.frames_per_tile,
            visit=self.visit,
        )

    def _build_refs(self) -> None:
        token = 0
        for patch in self.patches:
            refs: list[FrameRef] = []
            self.frame_slots_by_patch[patch] = {}
            bands = self._bands_for_patch(patch)
            for tile_id in self.selected_tiles_by_patch[patch]:
                slot_count = self._tile_slot_count(patch, tile_id)
                self.frame_slots_by_patch[patch][tile_id] = slot_count
                for frame_slot in range(slot_count):
                    for band in bands:
                        try:
                            ref = self.access.make_ref(
                                token=f"P{token:05d}",
                                patch=patch,
                                band=band,
                                tile_id=tile_id,
                                frame_slot=frame_slot,
                                frame_rank=self.frame_rank,
                                frames_per_tile=self.frames_per_tile,
                                visit=self.visit,
                                strict_visit=self.strict_visit,
                            )
                        except Exception as exc:
                            message = f"{patch} {tile_id} slot {frame_slot + 1}: skip {band}: {exc}"
                            self.warnings.append(message)
                            print(f"WARNING: {message}", flush=True)
                            continue
                        refs.append(ref)
                        self.ref_by_token[ref.token] = ref
                        token += 1
            self.refs_by_patch[patch] = refs

    def _all_map_tile_ids(self, patch: str) -> list[str]:
        if self.dataset_id in JWST_DATASETS:
            return list(self.selected_tiles_by_patch.get(patch, []))
        if self.dataset_id in ({"hsc_raw", "ztf"} | JWST_DATASETS) and hasattr(self.access, "valid_tiles_for_band"):
            try:
                sets = [self.access.valid_tiles_for_band(band, patch) for band in self._bands_for_patch(patch)]
                if sets:
                    return sorted(
                        set.intersection(*sets),
                        key=lambda text: tuple(int(v) for v in re.findall(r"\d+", text)),
                    )
            except Exception as exc:
                print(f"WARNING: failed to collect full tile map for {patch}; using selected tiles only: {exc}", flush=True)
        return list(self.selected_tiles_by_patch.get(patch, []))

    def _tile_map_counts(self, patch: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tile_id in self._all_map_tile_ids(patch):
            counts[tile_id] = 0
        for tile_id, slot_count in self.frame_slots_by_patch.get(patch, {}).items():
            counts[tile_id] = int(slot_count)
        return counts

    def _make_tile_map_png(self, patch: str) -> bytes:
        counts = self._tile_map_counts(patch)
        parsed = {tile_id: xy for tile_id, xy in ((tile_id, _parse_tile_xy(tile_id)) for tile_id in counts) if xy is not None}
        if not parsed:
            return (ASSETS_DIR / "blank.png").read_bytes()

        xs = sorted({xy[0] for xy in parsed.values()})
        ys = sorted({xy[1] for xy in parsed.values()})
        x_index = {value: idx for idx, value in enumerate(xs)}
        y_index = {value: idx for idx, value in enumerate(ys)}
        nx = len(xs)
        ny = len(ys)
        cell = max(34, min(58, int(900 / max(nx, ny, 1))))
        left = 58
        right = 78
        top = 56
        bottom = 54
        width = left + nx * cell + right
        height = top + ny * cell + bottom
        image = Image.new("RGB", (width, height), (246, 246, 243))
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default()
        title = f"{dataset_label(self.dataset_id)} {self.tract}/{patch}: selected groups per tile"
        if self.dataset_id == "jwst_cosmos":
            title = f"COSMOS {patch}: all tiles (coverage not pre-scanned)"
        draw.text((left, 16), title, fill=(25, 25, 25), font=font)

        for tile_id, (tx, ty) in parsed.items():
            ix = x_index[tx]
            iy = y_index[ty]
            # Show tile y increasing upward, matching astronomical tile-map convention.
            py = ny - 1 - iy
            x0 = left + ix * cell
            y0 = top + py * cell
            count = int(counts.get(tile_id, 0))
            color = _tile_heat_color(count)
            draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=color, outline=(92, 92, 88), width=1)
            text = str(count)
            bbox = draw.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            draw.text((x0 + (cell - tw) / 2, y0 + (cell - th) / 2), text, fill=(10, 10, 10), font=font)

        for tx in xs:
            ix = x_index[tx]
            x = left + ix * cell + cell / 2
            label = str(tx)
            bbox = draw.textbbox((0, 0), label, font=font)
            draw.text((x - (bbox[2] - bbox[0]) / 2, top + ny * cell + 8), label, fill=(35, 35, 35), font=font)
        for ty in ys:
            iy = y_index[ty]
            py = ny - 1 - iy
            y = top + py * cell + cell / 2
            label = str(ty)
            bbox = draw.textbbox((0, 0), label, font=font)
            draw.text((left - 10 - (bbox[2] - bbox[0]), y - (bbox[3] - bbox[1]) / 2), label, fill=(35, 35, 35), font=font)
        draw.text((left + nx * cell / 2 - 26, height - 24), "tile x", fill=(35, 35, 35), font=font)
        draw.text((10, top + ny * cell / 2 - 8), "tile y", fill=(35, 35, 35), font=font)

        cb_x0 = left + nx * cell + 26
        cb_y0 = top
        cb_w = 22
        cb_h = ny * cell
        for j in range(cb_h):
            t = 1.0 - j / max(1, cb_h - 1)
            level = int(round(t * 15))
            color = _tile_heat_color(level)
            draw.line((cb_x0, cb_y0 + j, cb_x0 + cb_w, cb_y0 + j), fill=color)
        draw.rectangle((cb_x0, cb_y0, cb_x0 + cb_w, cb_y0 + cb_h), outline=(60, 60, 60), width=1)
        draw.text((cb_x0 + cb_w + 6, cb_y0 - 2), "15+", fill=(35, 35, 35), font=font)
        draw.text((cb_x0 + cb_w + 6, cb_y0 + cb_h - 10), "0", fill=(35, 35, 35), font=font)

        path = self.session_dir / f"tile_map_{_slug_text(str(patch), fallback='patch')}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        image.save(path)
        return path.read_bytes()

    def _build_tile_maps(self) -> None:
        for patch in self.patches:
            self.tile_map_png_by_patch[patch] = self._make_tile_map_png(patch)

    @property
    def refs(self) -> list[FrameRef]:
        return self.refs_by_patch.get(self.patch, [])

    @property
    def selected_tiles(self) -> list[str]:
        return self.selected_tiles_by_patch.get(self.patch, [])

    @property
    def n_pages(self) -> int:
        if self.patch in getattr(self, "_tile_pages_by_patch", {}):
            return max(1, len(self._tile_pages_by_patch[self.patch]))
        return max(1, int(np.ceil(len(self.selected_tiles) / self.tiles_per_page)))

    def _page_tile_ids(self, page_index):
        page_index = max(0, min(page_index, self.n_pages - 1))
        pages = getattr(self, "_tile_pages_by_patch", {}).get(self.patch)
        if pages is not None:
            return pages[page_index] if pages else []
        start = page_index * self.tiles_per_page
        return self.selected_tiles[start:start+self.tiles_per_page]

    def _inference_parameters(self):
        return {name: getattr(self, name) for name in (
            "scaling_mode", "clip_threshold", "log_a", "log_high_percentile",
            "lupton_stretch", "lupton_q", "anscombe_clip", "anscombe_scale",
            "jwst_input_scaling", "confidence_threshold", "confidence_score",
            "nms_radius", "center_refinement", "center_refinement_radius",
            "mask_box_scale", "mask_threshold", "amp")} | {
            "mask_branch": "checkpoint_training_multimask",
            "mask_selection": self.mask_selection,
            "proposal_mode": getattr(self, 'proposal_mode', 'auto'),
            "heatmap_threshold": getattr(self, 'heatmap_threshold', .5)}

    def _write_manifest(self) -> None:
        payload = {
            "root": str(self.root),
            "dataset": self.dataset_id,
            "dataset_label": dataset_label(self.dataset_id),
            "run_name": self.run_name,
            "session_name": self.session_name,
            "tract": self.tract,
            "patches": self.patches,
            "bands": self.bands,
            "bands_by_patch": self.bands_by_patch,
            "tile_size": int(getattr(self.access, "tile_size", 256)),
            "n_tiles_by_patch": {patch: len(values) for patch, values in self.selected_tiles_by_patch.items()},
            "frames_per_tile": self.frames_per_tile,
            "tiles_per_page": self.tiles_per_page,
            "detect_batch_size": self.detect_batch_size,
            "n_candidates_by_patch": {patch: len(values) for patch, values in self.refs_by_patch.items()},
            "selected_tile_ids_by_patch": self.selected_tiles_by_patch,
            "checkpoint": str(self.checkpoint),
            "image_workers": self.image_workers,
            "export_workers": self.export_workers,
            "export_title_mode": self.export_title_mode,
            "export_title_font_size": self.export_title_font_size,
            "snr_workers": self.snr_workers,
            "snr_aperture_diameter_arcsec": self._snr_default_diameter(),
            "snr_log_path": str(self.session_dir / "snr.log"),
            "scaling_workers": self._scale_load.workers,
            "make_masks": self.make_masks,
            "inference_parameters": self._inference_parameters(),
            "scaling_mode": self.scaling_mode,
            "visit": self.visit,
            "note": (
                f"{dataset_label(self.dataset_id)} frames; detection uses stored RGB in {self.access.root}."
                if self.dataset_id == "hsc_image" and self.access.grid_mode == "zarr"
                else f"{dataset_label(self.dataset_id)} frames; HSC image detection uses FITS crops with scaling={self.scaling_mode}."
                if self.dataset_id == "hsc_image"
                else f"{dataset_label(self.dataset_id)} frames; detection scaling={'training parent RGB (4096)' if hasattr(self.access, 'read_scaled_frame') and self.jwst_input_scaling == 'training_parent' else self.scaling_mode}."
            ),
        }
        (self.session_dir / "browser_manifest.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    def state_payload(self) -> dict[str, Any]:
        return {
            "proposal_mode": getattr(self, 'proposal_mode', 'auto'),
            "heatmap_threshold": getattr(self, 'heatmap_threshold', .5),
            "heatmap_default_threshold": .5,
            "root": str(self.root),
            "dataset": self.dataset_id,
            "dataset_label": dataset_label(self.dataset_id),
            "run_name": self.run_name,
            "session_name": self.session_name,
            "tract": self.tract,
            "started": True,
            "patches": self.patches,
            "patch": self.patch,
            "bands": self._bands_for_patch(self.patch),
            "requested_bands": self.bands,
            "tile_size": int(getattr(self.access, "tile_size", 256)),
            "n_tiles": len(self.selected_tiles),
            "frames_per_tile": self.frames_per_tile,
            "tiles_per_page": self.tiles_per_page,
            "detect_batch_size": self.detect_batch_size,
            "nms_radius": self.nms_radius,
            "n_candidates": len(self.refs),
            "n_selected": len(self.selected),
            "n_pages": self.n_pages,
            "checkpoint_name": self.checkpoint.name,
            "image_workers": self.image_workers,
            "export_workers": self.export_workers,
            "export_title_mode": self.export_title_mode,
            "export_title_font_size": self.export_title_font_size,
            "snr_workers": self.snr_workers,
            "snr_aperture_diameter_arcsec": self._snr_default_diameter(),
            "snr_log_path": str(self.session_dir / "snr.log"),
            "export_progress": self.export_status(),
            "scaling_workers": self._scale_load.workers,
            "make_masks": self.make_masks,
            "scaling_mode": self.scaling_mode,
            "visit": self.visit,
            "session_dir": str(self.session_dir),
            "export_dir": str(self.export_dir),
            "warnings": self.warnings[-20:],
        }

    def set_patch(self, patch: str) -> None:
        if patch not in self.refs_by_patch:
            raise KeyError(f"unknown patch: {patch}")
        self.patch = patch

    def _tile_summary(self, tile_id: str) -> dict[str, Any]:
        refs = [ref for ref in self.refs if ref.tile_id == tile_id]
        if not refs:
            raise KeyError(f"tile is not loaded in current patch: {tile_id}")
        ref = refs[0]
        index = self.selected_tiles.index(tile_id)
        page = index // self.tiles_per_page
        if self.patch in getattr(self, "_tile_pages_by_patch", {}):
            page = next(i for i, ids in enumerate(self._tile_pages_by_patch[self.patch]) if tile_id in ids)
        return {
            "tile_id": tile_id,
            "tile_index": int(ref.tile_index),
            "x0": int(ref.x0),
            "y0": int(ref.y0),
            "x1": int(ref.x1),
            "y1": int(ref.y1),
            "page": int(page),
            "page_display": int(page + 1),
            "n_pages": int(self.n_pages),
        }

    def find_tile(self, mode: str, x: Any, y: Any = None) -> dict[str, Any]:
        mode = str(mode)
        if mode == "tile_xy":
            candidates = _tile_id_candidates(str(x), int(y) if y not in (None, "") else None)
            tile_id = next((value for value in candidates if value in self.selected_tiles), candidates[0])
            if tile_id not in self.selected_tiles:
                raise KeyError(
                    f"{' or '.join(candidates)} is not loaded in current patch; use max/all tiles if it was not sampled"
                )
            return self._tile_summary(tile_id)
        if mode == "pixel_xy":
            x = int(x)
            y = int(y)
            matches = []
            seen: set[str] = set()
            for ref in self.refs:
                if ref.tile_id in seen:
                    continue
                seen.add(ref.tile_id)
                if int(ref.x0) <= x < int(ref.x1) and int(ref.y0) <= y < int(ref.y1):
                    matches.append(ref.tile_id)
            if not matches:
                raise KeyError(
                    f"no loaded tile contains pixel ({x}, {y}) in current patch; use max/all tiles if it was not sampled"
                )
            matches = sorted(matches, key=lambda tile_id: self.selected_tiles.index(tile_id))
            return self._tile_summary(matches[0])
        raise ValueError(f"unknown search mode: {mode}")

    def page_payload(self, page_index: int) -> dict[str, Any]:
        page_index = max(0, min(page_index, self.n_pages - 1))
        tile_ids = set(self._page_tile_ids(page_index))
        refs = []
        for ref in self.refs:
            if ref.tile_id in tile_ids:
                row = ref.to_dict()
                row["selected"] = ref.token in self.selected
                row["image_url"] = f"/image/{ref.token}.png"
                row["input_image_url"] = f"/image/{ref.token}.png?input=1&v={len(self.input_png_by_token)}"
                # PNGs are disposable render caches. Cached native detections
                # remain valid after threshold-only decoding, including N=0.
                row["detected"] = ref.token in self.detect_rows_by_token
                row["detection_revision"] = getattr(self, '_detection_revision', 0)
                row["detect_image_url"] = f"/image/{ref.token}.png?detect=1&v={row['detection_revision']}"
                row["input_shape_detected"] = row['detected']
                row["input_shape_image_url"] = f"/image/{ref.token}.png?input_shape=1&detect=1&v={row['detection_revision']}"
                row["n_detections"] = len(self.detect_rows_by_token.get(ref.token, ()))
                row["confidence_detected"] = ref.token in self.confidence_paths_by_token
                row["confidence_image_url"] = f"/image/{ref.token}.png?detect=1&confidence=1&shape=0"
                refs.append(row)
        return {"page": page_index, "n_pages": self.n_pages, "bands": self._bands_for_patch(self.patch),
                "tile_ids": sorted(tile_ids), "candidates": refs,
                "n_detected_images": sum(row['detected'] for row in refs),
                "n_detections": sum(row['n_detections'] for row in refs)}

    def set_selected(self, tokens: list[str], selected: bool) -> None:
        for token in tokens:
            if token not in self.ref_by_token:
                raise KeyError(f"unknown token: {token}")
            if selected:
                self.selected.add(token)
            else:
                self.selected.discard(token)

    def selected_refs(self) -> list[FrameRef]:
        return [ref for ref in self.refs if ref.token in self.selected]

    @staticmethod
    def _normalize_snr_method(method: str) -> str:
        normalized = str(method or "ap2").strip().lower().replace("_", "-")
        return "kron" if normalized in {"kron", "kron-snr"} else "ap2"

    def _log_snr(self, *args: Any, **kwargs: Any) -> None:
        session_dir = getattr(self, "session_dir", None)
        _log_snr(*args, log_path=Path(session_dir) / "snr.log" if session_dir is not None else None, **kwargs)

    def _snr_default_diameter(self):
        override = getattr(self, "snr_aperture_diameter_arcsec", None)
        if override is not None:
            return float(override)
        dataset = getattr(self, "dataset_id", "")
        return .3 if dataset.startswith("jwst") else 6. if dataset.startswith("ztf") else 2. if dataset.startswith("hsc") else None

    def _snr_config_for_ref(self, ref):
        diameter = self._snr_default_diameter()
        if diameter is None:
            return self.snr_config  # Legacy utilities/Messier retain explicit pixel settings.
        dataset = self.dataset_id
        if dataset.startswith("jwst"):
            key = (ref.patch, tuple(self._bands_for_patch(ref.patch)))
            scale = self._snr_scale_cache.get(key)
            if scale is None:
                # NIRCam band images can have native grids of different scales;
                # detections are on the adapter's common reference-band grid.
                active = self.access._present_bands(ref.patch, list(key[1]))
                band = self.access._reference_band(ref.patch, active)
                wcs = self.access._wcs_for(band, ref.patch)
                scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix))) * 3600.)
                self._snr_scale_cache[key] = scale
        elif dataset.startswith("hsc"):
            scale = .168  # Standard HSC tract/warp and Zarr patch grid.
        else:
            scale = float(self.access.pixel_scale_arcsec)
        return angular_aperture_config(self.snr_config, pixel_scale_arcsec=scale, diameter_arcsec=diameter)

    def _snr_rows_for_token(self, token: str, method: str) -> list[dict[str, Any]]:
        method = self._normalize_snr_method(method)
        key = (str(token), method)
        cached = self.snr_rows_by_token_method.get(key)
        if cached is not None:
            self._log_snr(self.ref_by_token[token], "view", method, "total", "cached",
                     len(cached), seconds=0.0, cache="hit")
            return cached
        if token not in self.detect_rows_by_token:
            return []
        ref = self.ref_by_token[token]
        image = self._detection_image_for_ref(ref)
        rows, _timings = self._measure_snr_rows_for_ref(
            ref, image, self.detect_rows_by_token[token], methods=(method,), context="view")
        return rows[method]

    def _measure_snr_rows_for_ref(self, ref: FrameRef, image: np.ndarray,
                                  detect_rows: list[dict[str, Any]], *,
                                  methods: tuple[str, ...] = ("ap2", "kron"),
                                  context: str = "export") -> tuple[dict[str, Any], dict[str, float]]:
        loader = getattr(self, "_snr_load", None)
        compute = lambda: self._measure_snr_rows_for_ref_impl(ref, image, detect_rows, methods=methods, context=context)
        return loader.run((ref.token, id(detect_rows), methods), compute) if loader else compute()

    def _measure_snr_rows_for_ref_impl(self, ref: FrameRef, image: np.ndarray,
                                  detect_rows: list[dict[str, Any]], *,
                                  methods: tuple[str, ...] = ("ap2", "kron"),
                                  context: str = "export") -> tuple[dict[str, Any], dict[str, float]]:
        config = self._snr_config_for_ref(ref)
        cached = {method: (self.snr_rows_by_token_method.get((ref.token, method))
                           if self.detect_rows_by_token.get(ref.token) is detect_rows else None)
                  for method in methods}
        missing = [method for method, value in cached.items() if value is None]
        costs: dict[str, float] = {}
        for method, value in cached.items():
            if value is not None:
                self._log_snr(ref, context, method, "total", "cached", len(value),
                         seconds=0.0, cache="hit")
        if not missing:
            return cached, costs
        method_label = ",".join(missing)
        if not detect_rows:
            for method in missing:
                cached[method] = []
            self._log_snr(ref, context, method_label, "total", "skipped", 0,
                     seconds=0.0, cache="miss", reason="no_detections")
        else:
            self._log_snr(ref, context, method_label, "total", "start", len(detect_rows),
                     cache="miss", shape=f"{image.shape[0]}x{image.shape[1]}",
                     background_box=config.background_box,
                     aperture_radius_pixels=config.aperture_radius,
                     aperture_diameter_arcsec=config.aperture_diameter_arcsec,
                     pixel_scale_arcsec=config.pixel_scale_arcsec,
                     annulus_pixels=f"{config.annulus_inner_radius:.3f}:{config.annulus_outer_radius:.3f}",
                     noise_model="blank_aperture_RMS(ap2),global_pixel_RMS(kron)")
            started = time.perf_counter()

            def progress(stage: str, status: str, seconds: float | None) -> None:
                if status == "done":
                    costs[f"snr_{stage}"] = seconds
                self._log_snr(ref, context, method_label, stage, status, len(detect_rows),
                         seconds=seconds, cache="miss")

            try:
                if len(missing) == 2:
                    cached.update(measure_source_snrs_both(image, detect_rows,
                        config=config, progress=progress))
                else:
                    method = missing[0]
                    cached[method] = measure_source_snrs(image, detect_rows, method=method,
                        config=config, progress=progress)[0]
            except Exception as exc:
                self._log_snr(ref, context, method_label, "total", "error", len(detect_rows),
                         seconds=time.perf_counter() - started, error=repr(exc))
                raise
            self._log_snr(ref, context, method_label, "total", "done", len(detect_rows),
                     seconds=time.perf_counter() - started,
                     background=f"{costs.get('snr_background', 0):.3f}s",
                     ap2=f"{costs.get('snr_ap2', 0):.3f}s",
                     kron=f"{costs.get('snr_kron', 0):.3f}s")
        if self.detect_rows_by_token.get(ref.token) is detect_rows:
            for method, value in cached.items():
                self.snr_rows_by_token_method[(ref.token, method)] = value
        return cached, costs

    def _snr_filtered_rows(self, token: str, method: str, threshold: float) -> list[dict[str, Any]]:
        return filter_snr_rows(self._snr_rows_for_token(token, method), threshold=float(threshold))

    def prepare_snr_page(self, page_index: int, method: str, threshold: float = 5.0) -> dict[str, Any]:
        method = self._normalize_snr_method(method)
        threshold = float(threshold)
        refs_by_key = self._refs_by_tile_slot()
        tokens: list[str] = []
        for tile_id, frame_slot in self._page_tile_slots(page_index):
            per_band = refs_by_key.get((tile_id, frame_slot), {})
            for band in self._bands_for_patch(self.patch):
                ref = per_band.get(band)
                if ref is not None and ref.token in self.detect_rows_by_token:
                    tokens.append(ref.token)
        n_sources = 0
        n_bad = 0
        by_token: dict[str, dict[str, Any]] = {}
        workers = min(max(1, getattr(self, "snr_workers", 1)), max(1, len(tokens)))
        # Parallelize ordinary browser SNR too; the shared loader also bounds
        # concurrent image requests and exports and deduplicates equal requests.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="browser-snr") as pool:
            prepared = list(pool.map(lambda token: self._snr_rows_for_token(token, method), tokens))
        for token, rows in zip(tokens, prepared):
            good_rows = [
                row for row in rows
                if int(row.get("snr_bad", 0)) == 0 and np.isfinite(float(row.get("snr", float("nan")))) and float(row.get("snr", float("nan"))) >= threshold
            ]
            bad_rows = [row for row in rows if int(row.get("snr_bad", 0)) != 0 or not np.isfinite(float(row.get("snr", float("nan"))))]
            n_sources += len(good_rows)
            n_bad += len(bad_rows)
            by_token[token] = {
                "method": method,
                "threshold": threshold,
                "sources": int(len(good_rows)),
                "bad": int(len(bad_rows)),
                "total": int(len(rows)),
            }
        return {
            "stage": "done",
            "method": method,
            "threshold": threshold,
            "n_images": len(tokens),
            "workers": workers,
            "aperture_diameter_arcsec": self._snr_default_diameter(),
            "n_sources": int(n_sources),
            "n_bad": int(n_bad),
            "by_token": by_token,
        }

    def _raw_image_for_ref(self, ref):
        return self._image_load.cached(self._frame_cache, ("raw", ref.token),
            lambda: np.asarray(self.access.read_frame(ref), dtype=np.float32))

    def _detection_image_for_ref(self, ref: FrameRef) -> np.ndarray:
        reader = getattr(self.access, "read_detection_frame", None)
        if not callable(reader):
            return self._raw_image_for_ref(ref)
        return self._image_load.cached(self._frame_cache, ("detection", ref.token),
            lambda: np.asarray(reader(ref), dtype=np.float32))

    def _scaled_input_for_ref(self, ref: FrameRef, image=None) -> np.ndarray:
        key = ("scaled", ref.token, self.scaling_mode, self.clip_threshold, self.log_a,
               self.log_high_percentile, self.lupton_stretch, self.lupton_q,
               self.anscombe_clip, self.anscombe_scale, self.jwst_input_scaling)
        cached = self._frame_cache.get(key)
        if cached is not None:
            return cached
        reader = getattr(self.access, "read_scaled_frame", None)
        stored = self.dataset_id == "hsc_image" and getattr(self.access, "grid_mode", None) == "zarr"
        if callable(reader) and (stored or self.dataset_id in JWST_DATASETS and self.jwst_input_scaling == "training_parent"):
            factory = lambda: np.asarray(reader(ref), dtype=np.float32)
        else:
            # Resolve dependencies before acquiring a scaling slot. Raw requests
            # never wait behind the expensive 4096-parent scaling computation.
            if image is None:
                image = self._detection_image_for_ref(ref)
            def factory():
                rgb=make_training_rgb(
                    image, repair_nan=False, mode=self.scaling_mode, clip_threshold=self.clip_threshold,
                    log_a=self.log_a, log_high_percentile=self.log_high_percentile,
                    lupton_stretch=self.lupton_stretch, lupton_q=self.lupton_q,
                    anscombe_clip=self.anscombe_clip, anscombe_scale=self.anscombe_scale)
                if self.dataset_id in JWST_DATASETS:
                    rgb[...,~np.isfinite(image)]=0
                return rgb
        return self._scale_load.cached(self._frame_cache, key, factory)

    def _prepare_detection_inputs(self, refs):
        # At most one detection batch is queued. Only CPU reading/scaling is
        # parallelized; encoder and mask decoder keep their existing execution.
        def prepare(ref):
            raw = self._detection_image_for_ref(ref)
            return raw, self._scaled_input_for_ref(ref, raw)
        with ThreadPoolExecutor(max_workers=self.image_workers, thread_name_prefix="fits-input") as pool:
            return list(pool.map(prepare, refs))

    def _store_masks(self, model, band_outputs, rows, ref, *, cache_key=None):
        if not self.make_masks:
            return
        valid = None
        if self.dataset_id in ("jwst_cosmos", "jwst_abell"):
            valid = self.access.input_valid_mask(ref)
        masks = decode_masks(model, band_outputs, rows, device=torch.device(self.device_name),
            amp=self.amp, width=ref.width, height=ref.height, chunk_size=self.mask_chunk_size,
            threshold=self.mask_threshold, box_scale=self.mask_box_scale, valid_mask=valid, selection=self.mask_selection)
        self._mask_cache.put(ref.token if cache_key is None else cache_key, masks)
        self._attach_mask_quality(rows, masks)
        return masks

    @staticmethod
    def _attach_mask_quality(rows, masks):
        for row, score, stability, area in zip(rows, masks['selected_pred_iou'], masks['stability_score'], masks['selected_area']):
            row.update(mask_pred_iou=float(score), mask_stability=float(stability), mask_area=int(area))

    def _mask_filtered_rows(self, token, rows, pred_iou=.8, stability=.9):
        if not (np.isfinite(pred_iou) and np.isfinite(stability) and 0<=pred_iou<=1 and 0<=stability<=1):
            raise ValueError('Mask Filter thresholds must be finite numbers between 0 and 1')
        # Decoder metrics are float32; compare boundaries at the same precision.
        pred_iou,stability=float(np.float32(pred_iou)),float(np.float32(stability))
        original=self.detect_rows_by_token[token]
        if original and any('mask_stability' not in row for row in original):
            self._attach_mask_quality(original, self._masks_for_token(token))
        keep={(row['x'],row['y']) for row in original
              if row.get('mask_area',0)>0 and np.isfinite(row.get('mask_pred_iou',np.nan))
              and np.isfinite(row.get('mask_stability',np.nan))
              and row['mask_pred_iou']>=pred_iou and row['mask_stability']>=stability}
        return [row for row in rows if (row['x'],row['y']) in keep]

    def _store_confidence(self, band_outputs, ref, valid):
        maps = confidence_maps(band_outputs, width=ref.width, height=ref.height,
                               valid_mask=valid, score_mode=self.confidence_score)
        heatmap=maps['logits'].shape[0]==1
        self.proposal_mode='heatmap' if heatmap else 'ordinal'
        target = self.session_dir / 'confidence' / f'{ref.candidate_id}_confidence.npz'
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.with_suffix('.npz.tmp').open('wb') as handle:
            extra = {key: band_outputs[key].detach().float().cpu().numpy()[0]
                     for key in ('offset', 'shape') if heatmap and key in band_outputs}
            np.savez_compressed(handle, **maps, **extra, score_mode=self.confidence_score,
                checkpoint=str(self.checkpoint), token=ref.token,
                confidence_threshold=self.confidence_threshold, nms_radius=self.nms_radius,
                x0=ref.x0, y0=ref.y0, orientation='lower-origin; y increases upward',
                proposal_mode=self.proposal_mode,
                display_kind='heatmap' if heatmap else 'ordinal',
                score_definition='sigmoid(logits[0])' if heatmap else self.confidence_score,
                labels_definition=('legacy display bins at [0.1,0.25,0.5,0.75]; browser uses continuous score'
                    if heatmap else 'argmax of all confidence classes before threshold/NMS'))
        target.with_suffix('.npz.tmp').replace(target)
        self.confidence_paths_by_token[ref.token] = target
        self._confidence_cache.put(ref.token, maps['score'] if heatmap else maps['labels'])

    @staticmethod
    def _validate_heatmap_threshold(value):
        value = float(value)
        if not np.isfinite(value) or not 0 < value <= 1:
            raise ValueError('Heatmap threshold must be finite and greater than 0, up to 1')
        return value

    def _heatmap_rows(self, ref, threshold):
        """Decode cached native logits/offsets/shapes; no encoder or new dedup."""
        threshold = self._validate_heatmap_threshold(threshold)
        path = self.confidence_paths_by_token[ref.token]
        with np.load(path) as saved:
            if saved['logits'].shape[0] != 1 or not all(k in saved for k in ('offset', 'shape')):
                raise RuntimeError('Cached heatmap lacks offset/shape; run Detect again')
            outputs = {name: torch.from_numpy(saved[key].copy())[None]
                       for name, key in [('confidence', 'logits'), ('offset', 'offset'), ('shape', 'shape')]}
            valid = saved['valid'].astype(bool)
        return detection_rows(outputs, threshold=threshold, nms_radius=self.nms_radius,
            confidence_score='heatmap', center_refinement=self.center_refinement,
            center_refinement_radius=self.center_refinement_radius,
            width=ref.width, height=ref.height, valid_mask=valid)

    def set_heatmap_threshold(self, threshold, page_index=None):
        threshold = self._validate_heatmap_threshold(threshold)
        if getattr(self, 'proposal_mode', '') != 'heatmap':
            raise ValueError('Heatmap threshold is available only for heatmap checkpoints')
        if not self._export_lock.acquire(blocking=False):
            raise RuntimeError('Export is running; change the heatmap threshold after export completes')
        try:
            with self._mask_lock:
                tokens = list(self.detect_rows_by_token)
                visible = set(tokens)
                if page_index is not None:
                    slots = set(self._page_tile_slots(int(page_index)))
                    visible = {ref.token for ref in self.refs if (ref.tile_id,ref.frame_slot) in slots}
                if threshold == getattr(self, 'heatmap_threshold', .5):
                    return dict(heatmap_threshold=threshold, n_redecoded=0, n_requires_detect=0,
                        n_images=sum(t in visible for t in tokens),
                        n_detections=sum(len(self.detect_rows_by_token[t]) for t in tokens if t in visible))
                # Decode first, then commit the new preview in one locked step.
                decoded = {}
                missing = []
                for token in tokens:
                    if token not in visible:
                        continue
                    try:
                        decoded[token] = self._heatmap_rows(self.ref_by_token[token], threshold)
                    except (KeyError, RuntimeError):
                        missing.append(token)
                self.heatmap_threshold = self.confidence_threshold = threshold
                for token in list(self.detect_rows_by_token):
                    if token in decoded:
                        self.detect_rows_by_token[token] = decoded[token]
                    else:
                        self.detect_rows_by_token.pop(token, None)
                    self.detect_png_by_token.pop(token, None)
                    self.input_shape_png_by_token.pop(token, None)
                    for method in ('ap2', 'kron'):
                        self.snr_rows_by_token_method.pop((token, method), None)
                self._mask_cache = ArrayCache(self._mask_cache.max_bytes)
                self._detection_revision = getattr(self, '_detection_revision', 0) + 1
                self._write_manifest()
                print(f'[heatmap] threshold={threshold:g} redecoded={len(decoded)} deferred={len(set(tokens)-visible)}',flush=True)
                return dict(heatmap_threshold=threshold, n_redecoded=len(decoded), n_requires_detect=len(missing),
                            n_images=len(decoded), n_detections=sum(len(rows) for rows in decoded.values()),
                            n_deferred=len(set(tokens)-visible))
        finally:
            self._export_lock.release()

    def _heatmap_variant_masks(self, ref, rows, threshold):
        key = ('heatmap_export', ref.token, threshold)
        masks = self._mask_cache.get(key)
        if masks is None:
            model, _ = self._load_model([ref.band])
            image = torch.from_numpy(self._scaled_input_for_ref(ref)[None,None])
            outputs = infer_cellect(model=model, image_tensor=image, device=torch.device(self.device_name), amp=self.amp)
            masks = self._store_masks(model, select_band_outputs(outputs, 0), rows, ref, cache_key=key)
        if masks is not None:
            self._attach_mask_quality(rows, masks)
        return masks

    def _confidence_for_token(self, token):
        labels = self._confidence_cache.get(token)
        if labels is None:
            path = self.confidence_paths_by_token.get(token)
            if path is None:
                raise RuntimeError('Run Detect to generate the confidence map')
            with np.load(path) as stored:
                heatmap=stored['logits'].shape[0]==1
                labels=stored['score'].astype(np.float32) if heatmap else stored['labels']
            self._confidence_cache.put(token, labels)
        return labels

    def _masks_for_token(self, token):
        if not self.make_masks:
            raise RuntimeError("Mask decoding disabled; restart without --no-make-masks")
        with self._mask_lock:
            masks = self._mask_cache.get(token)
            if masks is None:
                # Only needed after bounded CPU mask-cache eviction. No embeddings
                # are kept on the GPU between requests.
                if token not in self.detect_rows_by_token:
                    raise RuntimeError("Run Detect before Show Masks")
                ref = self.ref_by_token[token]
                model, _ = self._load_model([ref.band])
                tensor = torch.from_numpy(self._scaled_input_for_ref(ref)[None,None])
                outputs = infer_cellect(model=model, image_tensor=tensor, device=torch.device(self.device_name), amp=self.amp)
                masks = self._store_masks(model, select_band_outputs(outputs, 0), self.detect_rows_by_token[token], ref)
            if masks is None:
                raise RuntimeError("Mask result exceeds cache capacity")
            return masks

    def _mask_overlay(self, arr, token, rows=None):
        selected = None
        if rows is not None:
            centers = {(r['x'], r['y']) for r in rows}
            selected = [i for i,r in enumerate(self.detect_rows_by_token[token]) if (r['x'],r['y']) in centers]
        return overlay_masks(arr, self._masks_for_token(token), selected)

    def mask_png(self, token):
        # Export is deliberately independent of the active View controls.
        base = _display_input_uint8(self._detection_image_for_ref(self.ref_by_token[token]), display_scaling="zscale")
        return _png_bytes(self._mask_overlay(base, token))

    def save_selected_masks(self, out_dir=None):
        target = Path(out_dir or self.session_dir)
        paths = []
        if not self.make_masks:
            return paths
        for ref in self.selected_refs():
            if ref.token not in self.detect_rows_by_token:
                continue
            target.mkdir(parents=True, exist_ok=True)
            path = target / f"{ref.candidate_id}_mask_overlay.png"
            path.write_bytes(self.mask_png(ref.token))
            paths.append(str(path))
        return paths

    def _scaled_input_for_token(self, token: str) -> np.ndarray:
        return self._scaled_input_for_ref(self.ref_by_token[token])

    def scale_stats(self, token: str) -> dict[str, Any]:
        if token not in self.ref_by_token:
            raise KeyError(f"unknown token: {token}")
        image = self._detection_image_for_ref(self.ref_by_token[token])
        finite, image_min, image_max = _finite_stats(image)
        percentiles = [0.0, 50.0, 90.0, 95.0, 99.5, 99.9, 99.95, 99.99, 100.0]
        values = {str(p): _percentile_or_default(finite, p, image_min if p <= 50 else image_max) for p in percentiles}
        try:
            zlo, zhi = ZScaleInterval().get_limits(finite)
        except Exception:
            zlo, zhi = image_min, image_max
        if not np.isfinite(zlo) or not np.isfinite(zhi) or zhi <= zlo:
            zlo, zhi = image_min, image_max
        return {
            "token": token,
            "min": image_min,
            "max": image_max,
            "zscale_min": float(zlo),
            "zscale_max": float(zhi),
            "percentiles": values,
            "finite_fraction": float(finite.size / np.asarray(image).size) if np.asarray(image).size else 0.0,
        }

    def image_png(
        self,
        token: str,
        *,
        detect: bool = False,
        input_image: bool = False,
        input_shape: bool = False,
        show_shape: bool = True,
        show_center: bool = False,
        show_masks: bool = False,
        show_confidence: bool = False,
        smooth_mode: str = "none",
        smooth_sigma: float = 1.0,
        smooth_radius: int = 1,
        invert_background: bool = False,
        display_scaling: str = "zscale",
        scale_custom: bool = False,
        scale_low_pct: float = 0.0,
        scale_high_pct: float = 100.0,
        scale_low_value: float | None = None,
        scale_high_value: float | None = None,
        snr_filter: bool = False,
        snr_method: str = "ap2",
        snr_threshold: float = 5.0,
        mask_filter: bool = False,
        mask_pred_iou: float = .8,
        mask_stability: float = .9,
    ) -> bytes:
        use_input = bool(input_image or input_shape)
        if detect and token in self.detect_rows_by_token:
            rows = self._snr_filtered_rows(token, snr_method, snr_threshold) if bool(snr_filter) else self.detect_rows_by_token[token]
            if mask_filter:
                rows = self._mask_filtered_rows(token, rows, mask_pred_iou, mask_stability)
            if use_input:
                scaled = self._scaled_input_for_token(token)
                if show_shape:
                    arr = _input_shape_overlay_uint8(
                        scaled,
                        rows,
                        scaling=self.scaling_mode,
                        clip_threshold=self.clip_threshold,
                        draw_centers=show_center,
                        smooth_mode=smooth_mode,
                        smooth_sigma=smooth_sigma,
                        smooth_radius=smooth_radius,
                        invert_background=invert_background,
                        use_row_colors=bool(snr_filter),
                    )
                else:
                    arr = _input_display_uint8(
                        scaled,
                        scaling=self.scaling_mode,
                        clip_threshold=self.clip_threshold,
                        smooth_mode=smooth_mode,
                        smooth_sigma=smooth_sigma,
                        smooth_radius=smooth_radius,
                        invert_background=invert_background,
                    )
                    if show_center:
                        arr = _draw_centers_on_uint8(arr, rows)
                if show_confidence:
                    arr = confidence_overlay_uint8(arr, self._confidence_for_token(token))
                if show_masks:
                    arr = self._mask_overlay(arr, token, rows if snr_filter or mask_filter else None)
                return _png_bytes(arr)
            image = _display_filter_image(
                self._detection_image_for_ref(self.ref_by_token[token]),
                smooth_mode=smooth_mode,
                smooth_sigma=smooth_sigma,
                smooth_radius=smooth_radius,
            )
            if show_shape:
                arr = _display_input_shape_overlay_uint8(
                    image,
                    rows,
                    display_scaling=display_scaling,
                    scale_custom=scale_custom,
                    scale_low_pct=scale_low_pct,
                    scale_high_pct=scale_high_pct,
                    scale_low_value=scale_low_value,
                    scale_high_value=scale_high_value,
                    draw_centers=show_center,
                    invert_background=invert_background,
                    use_row_colors=bool(snr_filter),
                )
            else:
                arr = _display_input_uint8(
                    image,
                    display_scaling=display_scaling,
                    scale_custom=scale_custom,
                    scale_low_pct=scale_low_pct,
                    scale_high_pct=scale_high_pct,
                    scale_low_value=scale_low_value,
                    scale_high_value=scale_high_value,
                    invert_background=invert_background,
                )
                if show_center:
                    arr = _draw_centers_on_uint8(arr, rows)
            if show_confidence:
                arr = confidence_overlay_uint8(arr, self._confidence_for_token(token))
            if show_masks:
                arr = self._mask_overlay(arr, token, rows if snr_filter or mask_filter else None)
            return _png_bytes(arr)
        if input_image or input_shape:
            return _png_bytes(
                _input_display_uint8(
                    self._scaled_input_for_token(token),
                    scaling=self.scaling_mode,
                    clip_threshold=self.clip_threshold,
                    smooth_mode=smooth_mode,
                    smooth_sigma=smooth_sigma,
                    smooth_radius=smooth_radius,
                    invert_background=invert_background,
                )
            )
        image = _display_filter_image(
            self._raw_image_for_ref(self.ref_by_token[token]),
            smooth_mode=smooth_mode,
            smooth_sigma=smooth_sigma,
            smooth_radius=smooth_radius,
        )
        return _png_bytes(
            _display_input_uint8(
                image,
                display_scaling=display_scaling,
                scale_custom=scale_custom,
                scale_low_pct=scale_low_pct,
                scale_high_pct=scale_high_pct,
                scale_low_value=scale_low_value,
                scale_high_value=scale_high_value,
                invert_background=invert_background,
            )
        )

    def raw_image_png(self, token: str) -> bytes:
        image = self._raw_image_for_ref(self.ref_by_token[token])
        return _png_bytes(display_gray(image))

    def _load_model(self, bands: list[str] | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
        key = tuple(str(band) for band in (bands or self._bands_for_patch(self.patch)))
        with self._model_lock:
            if key not in self._model_by_bands:
                device = torch.device(self.device_name)
                model, cfg = load_cellect_model(
                    self.checkpoint,
                    self.config,
                    device,
                    list(key),
                    dynamic_image_size=True,
                )
                self.proposal_mode=getattr(getattr(model,'decoder',None),'proposal_mode','ordinal')
                if self.proposal_mode=='heatmap':
                    self.confidence_score='heatmap'
                    self.confidence_threshold=self.heatmap_threshold
                    self.nms_radius=1
                model._browser_mask_config = dict(cfg or {})
                self._model_by_bands[key] = (model, dict(cfg or {}))
            model, cfg = self._model_by_bands[key]
            return model, dict(cfg or {})

    def _page_tile_slots(self, page_index: int) -> list[tuple[str, int]]:
        tile_ids = self._page_tile_ids(page_index)
        slot_counts = self.frame_slots_by_patch.get(self.patch, {})
        return [(tile_id, frame_slot) for tile_id in tile_ids for frame_slot in range(int(slot_counts.get(tile_id, 0)))]

    def _refs_by_tile_slot(self) -> dict[tuple[str, int], dict[str, FrameRef]]:
        refs_by_key: dict[tuple[str, int], dict[str, FrameRef]] = {}
        for ref in self.refs:
            refs_by_key.setdefault((ref.tile_id, ref.frame_slot), {})[ref.band] = ref
        return refs_by_key

    def _detect_tile_slot(
        self,
        tile_id: str,
        frame_slot: int,
        refs_by_key: dict[tuple[str, int], dict[str, FrameRef]] | None = None,
    ) -> dict[str, int]:
        return self._detect_tile_slots([(tile_id, frame_slot)], refs_by_key)

    @staticmethod
    def _select_sample_outputs(outputs: dict[str, torch.Tensor], sample_idx: int) -> dict[str, torch.Tensor]:
        selected = {}
        for key, value in outputs.items():
            if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] > sample_idx:
                selected[key] = value[sample_idx : sample_idx + 1]
            else:
                selected[key] = value
        return selected

    def _detect_tile_slots(
        self,
        slots: list[tuple[str, int]],
        refs_by_key: dict[tuple[str, int], dict[str, FrameRef]] | None = None,
        *,
        mask_sink: dict[str, Any] | None = None,
        report_progress: bool = True,
    ) -> dict[str, int]:
        # All encoder/decoder calls share the mask lock. CPU export threads
        # never run inference or create their own model/CUDA context.
        if report_progress:
            self._set_detect_progress("waiting_for_model", completed=0, total=len(slots), started=time.perf_counter())
        with self._mask_lock:
            return self._detect_tile_slots_locked(slots, refs_by_key, mask_sink=mask_sink, report_progress=report_progress)

    def _detect_tile_slots_locked(
        self,
        slots: list[tuple[str, int]],
        refs_by_key: dict[tuple[str, int], dict[str, FrameRef]] | None = None,
        *,
        mask_sink: dict[str, Any] | None = None,
        report_progress: bool = True,
    ) -> dict[str, int]:
        set_progress = self._set_detect_progress if report_progress else lambda *args, **kwargs: None
        started = time.perf_counter()
        refs_by_key = refs_by_key or self._refs_by_tile_slot()
        pending: list[tuple[str, int, dict[str, FrameRef]]] = []
        for tile_id, frame_slot in slots:
            per_band = refs_by_key.get((tile_id, frame_slot), {})
            patch = next(iter(per_band.values())).patch if per_band else self.patch
            bands = [band for band in self._bands_for_patch(patch) if band in per_band]
            if not bands:
                continue
            # Threshold changes defer off-page images. Recover those detections
            # from raw cached outputs rather than running the encoder again.
            if getattr(self, 'proposal_mode', '') == 'heatmap':
                for band in bands:
                    ref = per_band[band]
                    if ref.token not in self.detect_rows_by_token and ref.token in self.confidence_paths_by_token:
                        try:
                            self.detect_rows_by_token[ref.token] = self._heatmap_rows(ref,self.heatmap_threshold)
                        except (KeyError, RuntimeError):
                            pass
            if all(per_band[band].token in self.detect_rows_by_token for band in bands):
                continue
            pending.append((tile_id, frame_slot, {band: per_band[band] for band in bands}))
        if pending:
            total = sum(len(item[2]) for item in pending)
            completed = 0
            set_progress("loading_model", completed=0, total=total, started=started)
            device = torch.device(self.device_name)
            grouped: dict[tuple[str, ...], list[tuple[str, int, dict[str, FrameRef]]]] = {}
            for item in pending:
                grouped.setdefault(tuple(item[2]), []).append(item)
            for bands_key, group_items in grouped.items():
                bands = list(bands_key)
                try:
                    model, _cfg = self._load_model(bands)
                except Exception as exc:
                    message = f"detection skipped for bands {bands}: {exc}"
                    self.warnings.append(message)
                    print(f"WARNING: {message}", flush=True)
                    continue
                for start in range(0, len(group_items), self.detect_batch_size):
                    chunk = group_items[start : start + self.detect_batch_size]
                    try:
                        set_progress("preparing_inputs", completed=completed, total=total, started=started)
                        raw_by_sample: list[list[np.ndarray]] = []
                        scaled_by_sample = []
                        refs = [per_band[band] for _, _, per_band in chunk for band in bands]
                        prepared = self._prepare_detection_inputs(refs)
                        for offset in range(0, len(prepared), len(bands)):
                            sample = prepared[offset:offset + len(bands)]
                            raw_by_sample.append([value[0] for value in sample])
                            scaled_by_sample.append([value[1] for value in sample])
                        tensor = torch.from_numpy(np.stack(scaled_by_sample, axis=0).astype(np.float32, copy=False))
                        set_progress("inference", completed=completed, total=total, started=started)
                        outputs = infer_cellect(model=model, image_tensor=tensor, device=device, amp=self.amp)
                        set_progress("decoding_masks", completed=completed, total=total, started=started)
                        for sample_idx, (_tile_id, _frame_slot, per_band) in enumerate(chunk):
                            sample_outputs = self._select_sample_outputs(outputs, sample_idx)
                            for band_idx, band in enumerate(bands):
                                ref = per_band[band]
                                band_outputs = select_band_outputs(sample_outputs, band_idx)
                                self._store_confidence(band_outputs, ref,
                                    np.isfinite(raw_by_sample[sample_idx][band_idx]))
                                rows = detection_rows(
                                    band_outputs,
                                    threshold=self.confidence_threshold,
                                    nms_radius=self.nms_radius,
                                    confidence_score=self.confidence_score,
                                    center_refinement=self.center_refinement,
                                    center_refinement_radius=self.center_refinement_radius,
                                    width=ref.width,
                                    height=ref.height,
                                    valid_mask=np.isfinite(raw_by_sample[sample_idx][band_idx]),
                                )
                                masks = self._store_masks(model, band_outputs, rows, ref)
                                if mask_sink is not None and masks is not None:
                                    mask_sink[ref.token] = masks
                                self.detect_rows_by_token[ref.token] = rows
                                for method in ("ap2", "kron"):
                                    self.snr_rows_by_token_method.pop((ref.token, method), None)
                                self.detect_png_by_token[ref.token] = _overlay_png_bytes(
                                    raw_by_sample[sample_idx][band_idx],
                                    rows,
                                    draw_centers=self.shape_overlay_centers,
                                )
                                self.input_shape_png_by_token[ref.token] = _input_shape_overlay_png_bytes(
                                    scaled_by_sample[sample_idx][band_idx],
                                    rows,
                                    scaling=self.scaling_mode,
                                    clip_threshold=self.clip_threshold,
                                    draw_centers=self.shape_overlay_centers,
                                )
                                completed += 1
                                set_progress("decoding_masks", completed=completed, total=total, started=started)
                    except Exception as exc:
                        chunk_ids = ", ".join(f"{tile_id}/slot{slot + 1}" for tile_id, slot, _ in chunk)
                        message = f"detection failed for bands {bands} on {chunk_ids}: {type(exc).__name__}: {exc}"
                        self.warnings.append(message)
                        print(f"WARNING: {message}", flush=True)
                        traceback.print_exc()
        total_images = 0
        requested_images = 0
        total_detections = 0
        for tile_id, frame_slot in slots:
            per_band = refs_by_key.get((tile_id, frame_slot), {})
            patch = next(iter(per_band.values())).patch if per_band else self.patch
            bands = [band for band in self._bands_for_patch(patch) if band in per_band]
            if not bands:
                continue
            requested_images += len(bands)
            total_images += sum(per_band[band].token in self.detect_rows_by_token for band in bands)
            total_detections += sum(len(self.detect_rows_by_token.get(per_band[band].token, ())) for band in bands)
        failed = requested_images - total_images
        self._detection_revision = getattr(self, '_detection_revision', 0) + 1
        set_progress("failed" if failed else "done", completed=total_images,
                                  total=requested_images, started=started)
        return {"n_images": total_images, "n_detections": total_detections,
                "n_failed_images": failed, "elapsed_seconds": time.perf_counter() - started,
                "errors": self.warnings[-3:] if failed else []}

    def _set_detect_progress(self, stage: str, **fields) -> None:
        # Separate from the inference lock: HTTP polling must stay responsive.
        if not hasattr(self, "_detect_progress_lock"):
            self._detect_progress_lock = threading.Lock()
        progress = dict(stage=stage, **fields)
        with self._detect_progress_lock:
            self._detect_progress = progress
        elapsed = time.perf_counter() - fields.get("started", time.perf_counter())
        line = (f"[detect] stage={stage} images={fields.get('completed', 0)}/"
                f"{fields.get('total', 0)} elapsed={elapsed:.2f}s")
        print(line, flush=True)
        session = getattr(self, "session_dir", None)
        if session is not None:
            with (session / "detect.log").open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def detect_status(self) -> dict[str, Any]:
        with self._detect_progress_lock:
            progress = dict(self._detect_progress)
        started = progress.pop("started", None)
        if started is not None:
            progress["elapsed_seconds"] = time.perf_counter() - started
        return progress

    def detect_page(self, page_index: int) -> dict[str, Any]:
        refs_by_key = self._refs_by_tile_slot()
        return self._detect_tile_slots(self._page_tile_slots(page_index), refs_by_key)

    def write_selection_csv(self, out_dir: Path | None = None, *, refs: list[FrameRef] | None = None) -> Path:
        refs = self.selected_refs() if refs is None else refs
        if not refs:
            raise RuntimeError("no selected candidates")
        target_dir = (out_dir or self.session_dir).expanduser().resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / "selection.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            rows = [ref.to_dict() for ref in refs]
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return path

    def _export_ref(self, ref: FrameRef, detect_rows: list[dict[str, Any]], masks: Any,
                    write_png: bool, confidence_view=None, title_options=None, export_variant=None) -> tuple[dict[str, Any], dict[str, float]]:
        """CPU-only export of one candidate; masks are pinned by the producer."""
        started = last = time.perf_counter()
        timings: dict[str, float] = {}
        title_options = title_options or export_title_options(
            getattr(self,'export_title_mode','detected'),getattr(self,'export_title_font_size',22.))

        def mark(stage: str) -> None:
            nonlocal last
            now = time.perf_counter()
            timings[stage] = now - last
            last = now

        image = self._raw_image_for_ref(ref)
        detection_image = self._detection_image_for_ref(ref)
        mark("read")
        export_root = Path(export_variant['root']) if export_variant else self.export_dir
        out_dir = export_root / ref.tract / ref.patch / ref.band / ref.tile_id
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = ref.candidate_id
        npz_path = out_dir / f"{stem}.npz"
        np.savez_compressed(npz_path, image=image)
        png_path = out_dir / f"{stem}.png"
        detect_png_path = out_dir / f"{stem}_detect_overlay.png"
        input_shape_png_path = out_dir / f"{stem}_input_shape_overlay.png"
        ap2_snr_png_path = out_dir / f"{stem}_ap2_snr_overlay.png"
        kron_snr_png_path = out_dir / f"{stem}_kron_snr_overlay.png"
        detect_csv_path = out_dir / f"{stem}_detections.csv"
        detect_reg_path = out_dir / f"{stem}_detections.reg"
        detect_parent_reg_path = out_dir / f"{stem}_detections_parent.reg"
        mask_png_path = out_dir / f"{stem}_mask_overlay.png"
        mask_npz_path = out_dir / f"{stem}_masks.npz"
        if masks is not None:
            np.savez_compressed(mask_npz_path, **masks)
        confidence_source = getattr(self, 'confidence_paths_by_token', {}).get(ref.token)
        confidence_is_heatmap=confidence_source is not None and np.issubdtype(
            self._confidence_for_token(ref.token).dtype,np.floating)
        confidence_npz_path = out_dir / f'{stem}_confidence.npz'
        confidence_png_path = out_dir / f'{stem}_confidence_overlay.png'
        if confidence_source is not None:
            if export_variant:
                with np.load(confidence_source) as saved:
                    arrays = {key:saved[key] for key in saved.files}
                arrays['confidence_threshold'] = np.asarray(export_variant['threshold'])
                np.savez_compressed(confidence_npz_path, **arrays)
            else:
                shutil.copyfile(confidence_source, confidence_npz_path)
            if write_png:
                confidence_png_path.write_bytes(self.image_png(ref.token, detect=True,
                    show_shape=False, show_confidence=True,
                    **confidence_display_options(confidence_view)))
        mark('confidence')
        if write_png:
            Image.fromarray(display_gray(image), mode="L").convert("RGB").save(png_path)
        fieldnames = sorted({key for item in detect_rows for key in item}) if detect_rows else [
            "x",
            "y",
            "score",
            "major",
            "minor",
            "theta",
        ]
        with detect_csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(detect_rows)
        # REG is mandatory, independent of PNG/mask export and source count.
        # These are the same final offset-corrected rows as the CSV snapshot.
        reg_metadata = dict(candidate=stem, checkpoint=str(self.checkpoint),
                            dataset=ref.dataset, tract=ref.tract, patch=ref.patch,
                            band=ref.band, tile_id=ref.tile_id)
        if export_variant:
            reg_metadata.update(export_variant=export_variant['name'],
                                heatmap_threshold=export_variant['threshold'])
        write_detection_regions(detect_reg_path, detect_rows,
                                metadata={**reg_metadata, 'coordinate_frame': 'tile'})
        write_detection_regions(detect_parent_reg_path, detect_rows, x0=ref.x0, y0=ref.y0,
                                metadata={**reg_metadata, 'coordinate_frame': 'parent_grid'})
        mark("raw_npz_png_csv")
        if write_png and masks is not None:
            base = _display_input_uint8(detection_image, display_scaling="zscale")
            mask_png_path.write_bytes(_png_bytes(overlay_masks(base, masks)))
        mark("mask_png")
        if write_png:
            overlay = _overlay_uint8(detection_image, detect_rows, draw_centers=self.shape_overlay_centers)
            _save_titled_png(
                detect_png_path,
                overlay,
                detection_export_title(ref.candidate_id,len(detect_rows),title_options['mode']),
                min_image_size=512,
                font_size=title_options['font_size_at_512'],
            )
            scaled = self._scaled_input_for_ref(ref)
            input_overlay = _input_shape_overlay_uint8(
                scaled,
                detect_rows,
                scaling=self.scaling_mode,
                clip_threshold=self.clip_threshold,
                draw_centers=self.shape_overlay_centers,
            )
            _save_titled_png(
                input_shape_png_path,
                input_overlay,
                detection_export_title(ref.candidate_id,len(detect_rows),title_options['mode'],input_shape=True),
                min_image_size=512,
                font_size=title_options['font_size_at_512'],
            )
            mark("detection_pngs")
            cached_snr, snr_costs = self._measure_snr_rows_for_ref(ref, detection_image, detect_rows)
            timings.update(snr_costs)
            mark("snr_measurement")
            for method, snr_png_path, label in (
                ("ap2", ap2_snr_png_path, f"Aperture diameter {self._snr_default_diameter()} arcsec" if self._snr_default_diameter() is not None else "AP2"),
                ("kron", kron_snr_png_path, "Kron"),
            ):
                snr_rows = cached_snr[method]
                plot_started = time.perf_counter()
                _save_snr_overlay_png(
                    snr_png_path,
                    detection_image,
                    snr_rows,
                    title=f"{ref.candidate_id} {label} SNR, red<5 green>5 gray=bad",
                    threshold=5.0,
                )
                self._log_snr(ref, "export", method, "plot", "done", len(snr_rows),
                         seconds=time.perf_counter() - plot_started)
        mark("snr_pngs")
        row = {
            **ref.to_dict(),
            "npz_path": str(npz_path),
            "png_path": str(png_path) if write_png else "",
            "detect_png_path": str(detect_png_path) if write_png else "",
            "input_shape_png_path": str(input_shape_png_path) if write_png else "",
            "ap2_snr_png_path": str(ap2_snr_png_path) if write_png else "",
            "kron_snr_png_path": str(kron_snr_png_path) if write_png else "",
            "detect_csv_path": str(detect_csv_path),
            "detect_reg_path": str(detect_reg_path),
            "detect_parent_reg_path": str(detect_parent_reg_path),
            "detection_reg_coordinates": "DS9 image, floating final centers; parent_grid adds ref.x0/y0; both one-based",
            "mask_png_path": str(mask_png_path) if write_png and masks is not None else "",
            "mask_npz_path": str(mask_npz_path) if masks is not None else "",
            "confidence_npz_path": str(confidence_npz_path) if confidence_source is not None else "",
            "confidence_png_path": str(confidence_png_path) if write_png and confidence_source is not None else "",
            "confidence_view": confidence_display_options(confidence_view),
            "confidence_display_kind": 'heatmap' if confidence_is_heatmap else 'ordinal',
            "confidence_value_range": [0.,1.] if confidence_is_heatmap else [0,4],
            "confidence_classes": {} if confidence_is_heatmap else {str(k): v for k, v in {0:'background (transparent)', 1:'blue', 2:'green', 3:'yellow', 4:'red'}.items()},
            "export_subdir": str(out_dir),
            "n_detections": len(detect_rows),
            "export_title_options": title_options,
            "inference_parameters": self._inference_parameters(),
            "checkpoint": str(self.checkpoint),
        }
        if export_variant:
            row['export_variant'] = export_variant['name']
            row['heatmap_threshold'] = export_variant['threshold']
            row['inference_parameters'] = {**row['inference_parameters'],
                                           'confidence_threshold':export_variant['threshold'],
                                           'heatmap_threshold':export_variant['threshold']}
        (out_dir / f"{stem}.json").write_text(json.dumps(row, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        mark("metadata")
        timings["total"] = time.perf_counter() - started
        return row, timings

    def export_status(self) -> dict[str, Any]:
        with self._export_progress_lock:
            status = dict(self._export_progress)
            if status["stage"] in {"preparing", "exporting"}:
                status["elapsed_seconds"] = time.perf_counter() - self._export_started
            return status

    def _set_export_progress(self, **changes: Any) -> None:
        with self._export_progress_lock:
            self._export_progress.update(changes)

    def export_selected(self, write_png: bool = True, *, workers: int | None = None,
                        confidence_view=None, title_mode=None, title_font_size=None) -> dict[str, Any]:
        if not self._export_lock.acquire(blocking=False):
            raise RuntimeError("an export is already running; see /api/export_status")
        try:
            # Pin the patch, selection and view before any worker/inference wait.
            # Navigation and new selections apply only to the next export.
            active_refs = list(self.refs_by_patch[self.patch])
            selected = set(self.selected)
            refs = [ref for ref in active_refs if ref.token in selected]
            refs_by_key = {}
            for ref in active_refs:
                refs_by_key.setdefault((ref.tile_id, ref.frame_slot), {})[ref.band] = ref
            options = dict(workers=workers, confidence_view=copy.deepcopy(confidence_view),
                           title_mode=title_mode, title_font_size=title_font_size,
                           refs_snapshot=refs, refs_by_key_snapshot=refs_by_key)
            heatmap = getattr(self, 'proposal_mode', '') == 'heatmap' or self.confidence_score == 'heatmap'
            if not heatmap:
                return self._export_selected_single(write_png, **options)
            final = self._validate_heatmap_threshold(getattr(self, 'heatmap_threshold', .5))
            reports = []
            for name, threshold in [('default', .5), ('final', final)]:
                tag = format(threshold, '.8g').replace('.', 'p')
                root = self.export_dir / f'{name}_{tag}'
                variant = dict(name=name, threshold=threshold, root=str(root))
                print(f'[export] version={name} heatmap_threshold={threshold:g} root={root}',flush=True)
                self._set_export_progress(variant=name, heatmap_threshold=threshold)
                report = self._export_selected_single(write_png, export_variant=variant, **options)
                reports.append({**variant, **report})
            selection_csv = self.write_selection_csv(self.export_dir, refs=refs)
            # Publish only a complete pair. The two versions keep independent
            # files, masks, SNR tables and manifests, without changing preview.
            rows = []
            for report in reports:
                rows.extend(json.loads(line) for line in (Path(report['root'])/'export_manifest.jsonl').read_text().splitlines())
            target = self.export_dir/'export_manifest.jsonl'
            temporary = target.with_suffix('.jsonl.tmp')
            temporary.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows))
            temporary.replace(target)
            result = dict(out_dir=str(self.export_dir), selection_csv=str(selection_csv),
                n_exported=len(refs), n_versions=2, n_version_exports=len(rows), versions=reports,
                n_detections=reports[-1]['n_detections'], workers=reports[-1]['workers'],
                elapsed_seconds=sum(r['elapsed_seconds'] for r in reports))
            (self.export_dir/'export_versions.json').write_text(json.dumps(result,indent=2)+'\n')
            self._set_export_progress(stage='done',completed=len(rows),total=len(rows),variant='both',
                                      elapsed_seconds=result['elapsed_seconds'])
            return result
        finally:
            self._export_lock.release()

    def _export_selected_single(self, write_png: bool = True, *, workers: int | None = None,
                        confidence_view=None, title_mode=None, title_font_size=None, export_variant=None,
                        refs_snapshot=None, refs_by_key_snapshot=None) -> dict[str, Any]:
        workers = self.export_workers if workers is None else int(workers)
        if workers < 1:
            raise ValueError("export workers must be at least 1")
        title_options = export_title_options(
            getattr(self,'export_title_mode','detected') if title_mode is None else title_mode,
            getattr(self,'export_title_font_size',22.) if title_font_size is None else title_font_size)
        export_root = Path(export_variant['root']) if export_variant else self.export_dir
        started = time.perf_counter()
        self._export_started = started
        timings: list[dict[str, Any]] = []
        detect_seconds = 0.0
        regenerated_masks = 0
        completed = 0
        pending = {}
        try:
            # Snapshot selection and patch before doing any asynchronous work.
            refs = self.selected_refs() if refs_snapshot is None else refs_snapshot
            if not refs:
                raise RuntimeError("no selected candidates")
            refs_by_key = self._refs_by_tile_slot() if refs_by_key_snapshot is None else refs_by_key_snapshot
            workers = min(workers, len(refs))
            self._set_export_progress(stage="preparing", completed=0, total=len(refs),
                                      workers=workers, elapsed_seconds=0.0, error=None)
            export_root.mkdir(parents=True, exist_ok=True)
            selection_csv = self.write_selection_csv(export_root, refs=refs)
            by_slot: dict[tuple[str, int], list[tuple[int, FrameRef]]] = {}
            for index, ref in enumerate(refs):
                by_slot.setdefault((ref.tile_id, ref.frame_slot), []).append((index, ref))
            slots = sorted(by_slot)
            band_count = max(len(refs_by_key.get(slot, {})) for slot in slots)
            chunk_size = min(self.detect_batch_size, max(1, (2 * workers) // max(1, band_count)))
            manifest: list[Any] = [None] * len(refs)

            def collect_done(block: bool = False) -> None:
                nonlocal completed
                if not pending:
                    return
                done, _ = wait(pending, timeout=None if block else 0,
                               return_when=FIRST_COMPLETED)
                for future in done:
                    index, ref = pending.pop(future)
                    row, costs = future.result()
                    manifest[index] = row
                    timings.append({"index": index, "token": ref.token, "seconds": costs})
                    completed += 1
                    self._set_export_progress(completed=completed,
                                              elapsed_seconds=time.perf_counter() - started)
                    print(f"[export] {completed}/{len(refs)} {ref.candidate_id} "
                          f"total={costs['total']:.2f}s snr={costs.get('snr_measurement', 0):.2f}s", flush=True)

            print(f"[export] start candidates={len(refs)} workers={workers} "
                  f"max_pending={2 * workers}", flush=True)
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="browser-export") as pool:
                for start in range(0, len(slots), chunk_size):
                    while len(pending) >= 2 * workers:
                        collect_done(block=True)
                    chunk = slots[start:start + chunk_size]
                    mask_sink: dict[str, Any] = {}
                    detect_started = time.perf_counter()
                    # Capture masks while inference is locked; later LRU eviction
                    # cannot cause a worker to re-run the encoder/mask decoder.
                    with self._mask_lock:
                        self._detect_tile_slots(chunk, refs_by_key, mask_sink=mask_sink, report_progress=False)
                        jobs = []
                        for slot in chunk:
                            for index, ref in by_slot[slot]:
                                if ref.token not in self.detect_rows_by_token:
                                    raise RuntimeError(f"detection failed for {ref.candidate_id}; see server log")
                                masks = None
                                rows = self.detect_rows_by_token[ref.token]
                                alternate = export_variant and export_variant['threshold'] != getattr(self, 'heatmap_threshold', .5)
                                if alternate:
                                    rows = self._heatmap_rows(ref, export_variant['threshold'])
                                if write_png and self.make_masks:
                                    masks = self._heatmap_variant_masks(ref, rows, export_variant['threshold']) if alternate else mask_sink.get(ref.token)
                                    if masks is None:
                                        if self._mask_cache.get(ref.token) is None:
                                            regenerated_masks += 1
                                        masks = self._masks_for_token(ref.token)
                                # Quality metrics may be attached by another
                                # request later; CPU workers own their row dicts.
                                jobs.append((index, ref, copy.deepcopy(rows), masks))
                    detect_seconds += time.perf_counter() - detect_started
                    self._set_export_progress(stage="exporting", elapsed_seconds=time.perf_counter() - started)
                    for index, ref, rows, masks in jobs:
                        while len(pending) >= 2 * workers:
                            collect_done(block=True)
                        arguments = (ref, rows, masks, write_png, confidence_view, title_options)
                        future = pool.submit(self._export_ref, *arguments, **({'export_variant':export_variant} if export_variant else {}))
                        pending[future] = (index, ref)
                        collect_done()
                    # Only the bounded queue retains this chunk's masks.
                    jobs.clear()
                    mask_sink.clear()
                while pending:
                    collect_done(block=True)
            target = export_root / "export_manifest.jsonl"
            temp = target.with_suffix(".jsonl.tmp")
            with temp.open("w", encoding="utf-8") as handle:
                for row in manifest:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            temp.replace(target)
            elapsed = time.perf_counter() - started
            report = {"workers": workers, "n_exported": len(manifest), "elapsed_seconds": elapsed,
                      "export_title_options": title_options,
                      "detection_and_mask_seconds": detect_seconds,
                      "regenerated_cached_masks": regenerated_masks,
                      "cpu_stage_seconds_sum": {key: sum(item["seconds"].get(key, 0) for item in timings)
                          for key in ("read", "raw_npz_png_csv", "mask_png", "detection_pngs",
                                      "snr_measurement", "snr_background", "snr_ap2", "snr_kron",
                                      "snr_pngs", "metadata", "total")},
                      "candidates": sorted(timings, key=lambda item: item["index"])}
            (export_root / "export_timings.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            self._set_export_progress(stage="done", elapsed_seconds=elapsed)
            cpu_times = report["cpu_stage_seconds_sum"]
            print(f"[export] done candidates={len(manifest)} workers={workers} wall={elapsed:.2f}s "
                  f"detection_and_masks={detect_seconds:.2f}s "
                  f"snr_compute_sum={cpu_times['snr_measurement']:.2f}s "
                  f"snr_plot_sum={cpu_times['snr_pngs']:.2f}s", flush=True)
            return {"n_exported": len(manifest), "out_dir": str(export_root),
                    "selection_csv": str(selection_csv), "workers": workers, "elapsed_seconds": elapsed,
                    "timings_path": str(export_root / "export_timings.json"),
                    "n_detections": sum(int(row["n_detections"]) for row in manifest)}
        except Exception as exc:
            for future in pending:
                future.cancel()
            self._set_export_progress(stage="error", error=str(exc),
                                      elapsed_seconds=time.perf_counter() - started)
            raise
