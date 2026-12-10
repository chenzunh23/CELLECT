"""Checkpoint loading and display helpers for SWIMS SAM-CELLECT inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from astropy.visualization import ZScaleInterval

from sam_backbone import build_sam_cellect2d, prompt_ir_kwargs_from_state_dict


def _read_config(path: Path) -> dict:
    payload = json.loads(path.read_text())
    args = dict(payload.get("args", {}))
    args["_top"] = payload
    return args


def _strip_module_prefix(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key[7:] if str(key).startswith("module.") else key: value for key, value in state.items()}


def _checkpoint_variant(checkpoint: Path) -> str:
    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    if isinstance(ckpt, dict):
        if ckpt.get("model_variant"):
            return str(ckpt["model_variant"])
        if isinstance(ckpt.get("args"), dict) and ckpt["args"].get("model_variant"):
            return str(ckpt["args"]["model_variant"])
    if isinstance(state, dict):
        first_key = next(iter(state), "")
        if str(first_key).startswith(("encoder.", "module.encoder.")):
            return "sam_per_band"
    return ""


def _make_model(cfg: dict, checkpoint: Path, device: torch.device, bands: Sequence[str]) -> torch.nn.Module:
    top = cfg.get("_top", {})
    variant = _checkpoint_variant(checkpoint) or str(top.get("model_variant") or cfg.get("model_variant", "sam_per_band"))
    if variant != "sam_per_band":
        raise ValueError(f"{checkpoint} is model_variant={variant!r}; this visualizer expects sam_per_band checkpoints")

    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    film_from_state = isinstance(state, dict) and any(
        "decoder.denoised_film." in str(key) for key in state
    )
    style_from_state = isinstance(state, dict) and any(
        "encoder.style_router." in str(key) or "encoder.image_encoder.style_adapters." in str(key)
        for key in state
    )
    style_enabled = bool(
        top.get("sam_encoder_style_prompt", cfg.get("sam_encoder_style_prompt", False))
        or style_from_state
    )
    base_channels = int(top.get("base_channels") or cfg.get("base_channels", 32))
    model = build_sam_cellect2d(
        str(top.get("sam_model_type") or cfg.get("sam_model_type", "vit_b")),
        checkpoint=None,
        num_bands=len(bands),
        image_size=512,
        patch_size=16,
        seg_classes=int(top.get("seg_classes") or cfg.get("seg_classes", 2)),
        confidence_levels=5,
        embedding_dim=int(cfg.get("embedding_dim", 64)),
        shape_channels=3,
        decoder_channels=(base_channels * 8, base_channels * 4, base_channels * 2, base_channels),
        use_cen=bool(top.get("sam_cen_enabled", not bool(cfg.get("disable_sam_cen", False)))),
        cen_input_image=True,
        cen_width=max(2, base_channels // 4),
        decoder_denoised_film=bool(
            top.get("sam_decoder_film", cfg.get("sam_decoder_film", False)) or film_from_state
        ),
        encoder_style_prompt=style_enabled,
        style_prompt_dim=int(top.get("style_prompt_dim", cfg.get("style_prompt_dim", 32))),
        style_prompt_layers=tuple(top.get("style_prompt_layers", cfg.get("style_prompt_layers", (2, 5, 8)))),
        style_adapter_dim=int(top.get("style_adapter_dim", cfg.get("style_adapter_dim", 32))),
        style_router_temperature=float(
            top.get("style_router_temperature", cfg.get("style_router_temperature", 1.0))
        ),
        candidate_count=int(cfg.get("matcher_candidate_count", 5)),
        shape_feature_dim=6,
        enable_matchers=False,
        astro_preprocess_in_model=False,
        **prompt_ir_kwargs_from_state_dict(state),
    ).to(device)

    incompatible = model.load_state_dict(_strip_module_prefix(state), strict=False)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        print(
            f"[load] {checkpoint.name}: missing={len(incompatible.missing_keys)} "
            f"unexpected={len(incompatible.unexpected_keys)}",
            flush=True,
        )
    model.eval()
    return model


def _band_outputs(outputs: dict[str, torch.Tensor], band_idx: int) -> dict[str, torch.Tensor]:
    selected: dict[str, torch.Tensor] = {}
    for key, value in outputs.items():
        if not torch.is_tensor(value):
            continue
        if value.ndim >= 5:
            selected[key] = value[:, band_idx]
        else:
            selected[key] = value
    return selected


def _instance_rgb(label: int) -> np.ndarray:
    palette = np.asarray(
        [
            (0.00, 0.76, 0.94),
            (0.95, 0.18, 0.65),
            (1.00, 0.82, 0.12),
            (0.16, 0.72, 0.33),
            (0.18, 0.38, 1.00),
            (0.95, 0.22, 0.14),
            (0.90, 0.56, 0.12),
            (0.58, 0.32, 0.90),
        ],
        dtype=np.float32,
    )
    return palette[(int(label) - 1) % len(palette)]


def _zscale_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(image)
    if not bool(finite.any()):
        return np.zeros_like(image, dtype=np.float32)

    finite_values = image[finite]
    try:
        interval = ZScaleInterval()
        lo, hi = interval.get_limits(finite_values)
    except Exception:
        lo, hi = np.nanpercentile(finite_values, [0.5, 99.5])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(finite_values)), float(np.nanmax(finite_values))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros_like(image, dtype=np.float32)
    return np.clip((image - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
