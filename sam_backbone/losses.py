from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from utils.train_ops_utils import flatten_per_band_outputs as _flatten_per_band_outputs
from .mask_supervision import (instance_prompts, combine_prompts, partial_targets, prepare_mask_coverage,
                               partial_bce_dice, area_ratio_penalty, mask_iou_targets)

from .mask_metrics import GROUP_STAT_KEYS, group_statistics
from .mask_memory import recompute_mask_blocks
from .mask_moments import catalog_targets, moment_loss, native_ellipticity, prepare_moment_targets

MaskTimingFn = Callable[[str, float, Dict[str, float]], float]
_MASK_LOSS_BLOCK_ELEMENTS = 4 * 1024**2


def _mark_mask_timing(
    timing_fn: Optional[MaskTimingFn],
    label: str,
    start: float,
    **stats: float,
) -> float:
    if timing_fn is None:
        return start
    return timing_fn(label, start, stats)


def prompt_pred_ratio(epoch_index: int, weights: object) -> float:
    start = int(getattr(weights, "mask_prompt_gt_epochs"))
    end = int(getattr(weights, "mask_prompt_pred_epoch"))
    if int(epoch_index) < start:
        return 0.0
    if int(epoch_index) >= end:
        return 1.0
    return float(int(epoch_index) - start) / max(float(end - start), 1.0)


def mask_outer_weight_for_epoch(epoch_index: int, weights: object) -> float:
    """Return the effective outer mask-loss weight for this epoch.

    ``mask_loss_warmup_epochs=N`` disables SAM mask decoder supervision for
    epochs ``0..N-1`` and enables the configured mask weight from epoch ``N``.
    This is intentionally epoch-derived so checkpoints do not need optimizer
    state to recover the transition behavior.
    """

    warmup_epochs = max(0, int(getattr(weights, "mask_loss_warmup_epochs", 0)))
    if int(epoch_index) < warmup_epochs:
        return 0.0
    return float(getattr(weights, "mask_outer_weight", 0.0))


def _prompt_sample_limit(candidate_count: int, max_per_sample: int, fraction: float) -> int:
    if int(candidate_count) <= 0 or float(fraction) <= 0.0:
        return 0
    base = int(candidate_count)
    if int(max_per_sample) > 0:
        base = min(base, int(max_per_sample))
    if float(fraction) >= 1.0:
        return base
    return max(1, min(base, int(round(float(base) * float(fraction)))))


def _random_subset_rows(tensor: Tensor, count: int) -> Tensor:
    if int(count) <= 0:
        return tensor[:0]
    if tensor.shape[0] <= int(count):
        return tensor
    indices = torch.randperm(tensor.shape[0], device=tensor.device)[: int(count)]
    return tensor[indices]


def _sample_chw_nearest(map_chw: Tensor, centers_xy: Tensor) -> Tensor:
    if centers_xy.numel() == 0:
        return map_chw.new_zeros((0, int(map_chw.shape[0])))
    h, w = int(map_chw.shape[-2]), int(map_chw.shape[-1])
    x = centers_xy[:, 0].round().long().clamp(0, w - 1)
    y = centers_xy[:, 1].round().long().clamp(0, h - 1)
    return map_chw[:, y, x].transpose(0, 1)


def _sample_hw_nearest(map_hw: Tensor, centers_xy: Tensor) -> Tensor:
    if centers_xy.numel() == 0:
        return map_hw.new_zeros((0,))
    h, w = int(map_hw.shape[-2]), int(map_hw.shape[-1])
    x = centers_xy[:, 0].round().long().clamp(0, w - 1)
    y = centers_xy[:, 1].round().long().clamp(0, h - 1)
    return map_hw[y, x]


def _boxes_from_centers_shapes(
    centers_xy: Tensor,
    shapes: Tensor,
    *,
    image_size: Tuple[int, int],
    ellipse_sigma: float,
) -> Tensor:
    if centers_xy.numel() == 0:
        return centers_xy.new_zeros((0, 4))
    h, w = int(image_size[0]), int(image_size[1])
    major = shapes[:, 0].abs().clamp_min(1.0) * float(ellipse_sigma)
    minor = shapes[:, 1].abs().clamp_min(1.0) * float(ellipse_sigma)
    theta = shapes[:, 2] if shapes.shape[1] >= 3 else shapes.new_zeros((shapes.shape[0],))
    cos_t = torch.cos(theta).abs()
    sin_t = torch.sin(theta).abs()
    half_w = torch.sqrt((major * cos_t) ** 2 + (minor * sin_t) ** 2).clamp_min(1.5)
    half_h = torch.sqrt((major * sin_t) ** 2 + (minor * cos_t) ** 2).clamp_min(1.5)
    x0 = (centers_xy[:, 0] - half_w).clamp(0, w - 1)
    y0 = (centers_xy[:, 1] - half_h).clamp(0, h - 1)
    x1 = (centers_xy[:, 0] + half_w).clamp(0, w - 1)
    y1 = (centers_xy[:, 1] + half_h).clamp(0, h - 1)
    return torch.stack([x0, y0, x1, y1], dim=1)


def _mask_grid_centers(
    mask_hw: Tuple[int, int],
    image_hw: Tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Tensor, Tensor]:
    """Return floating native-pixel (y, x) centers of the mask grid.

    This is the inverse sampling convention of bilinear align_corners=False:
    native = (mask_index + 0.5) * native_size / mask_size - 0.5.
    Keep geometry at least FP32 under AMP; never round subpixel centers.
    """
    mh, mw = mask_hw
    h, w = image_hw
    dtype = torch.float64 if dtype == torch.float64 else torch.float32
    y = (torch.arange(mh, device=device, dtype=dtype) + 0.5) * (float(h) / mh) - 0.5
    x = (torch.arange(mw, device=device, dtype=dtype) + 0.5) * (float(w) / mw) - 0.5
    return y, x


def _ellipse_targets_lowres(
    centers_xy: Tensor,
    shapes: Tensor,
    *,
    mask_hw: Tuple[int, int],
    image_hw: Tuple[int, int],
    ellipse_sigma: float,
) -> Tensor:
    n = int(centers_xy.shape[0])
    mh, mw = int(mask_hw[0]), int(mask_hw[1])
    if n == 0:
        return centers_xy.new_zeros((0, mh, mw))
    y, x = _mask_grid_centers((mh, mw), image_hw,
        device=centers_xy.device, dtype=centers_xy.dtype)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    # Rotate in native coordinates: scaling axes before rotation is incorrect
    # when the horizontal and vertical resize factors differ.
    centers = centers_xy.to(dtype=x.dtype)
    native_shapes = shapes.to(dtype=x.dtype)
    cx, cy = centers.unbind(-1)
    major = native_shapes[:, 0].abs().clamp_min(1.0) * float(ellipse_sigma)
    minor = native_shapes[:, 1].abs().clamp_min(1.0) * float(ellipse_sigma)
    theta = native_shapes[:, 2] if shapes.shape[1] >= 3 else x.new_zeros((n,))
    dx = xx.unsqueeze(0) - cx[:, None, None]
    dy = yy.unsqueeze(0) - cy[:, None, None]
    cos_t = torch.cos(theta)[:, None, None]
    sin_t = torch.sin(theta)[:, None, None]
    xr = cos_t * dx + sin_t * dy
    yr = -sin_t * dx + cos_t * dy
    dist = (xr / major[:, None, None].clamp_min(1e-3)) ** 2 + (yr / minor[:, None, None].clamp_min(1e-3)) ** 2
    return (dist <= 1.0).to(dtype=centers_xy.dtype)


def _soft_stability_score(
    logits: Tensor,
    *,
    mask_threshold: float = 0.0,
    threshold_offset: float = 1.0,
    temperature: float = 10.0,
) -> Tensor:
    """Differentiable surrogate for SAM AMG's stability score."""

    temp = float(temperature)
    high = torch.sigmoid(temp * (logits - (float(mask_threshold) + float(threshold_offset))))
    low = torch.sigmoid(temp * (logits - (float(mask_threshold) - float(threshold_offset))))
    return high.sum(dim=(-1, -2)) / low.sum(dim=(-1, -2)).clamp_min(1e-6)


def _zero_mask_losses(anchor: Tensor) -> Dict[str, Tensor]:
    zero = anchor.sum() * 0.0
    return {
        "total": zero,
        "gt_total": zero,
        "pred_total": zero,
        "dice": zero,
        "bce": zero,
        "centroid": zero,
        "moment": zero,
        "outside": zero,
        "area": zero,
        "max_area": zero,
        "pred_iou": zero,
        "stability": zero,
        "prompts": zero,
        "gt_prompts": zero,
        "pred_prompts": zero,
        "supervised_prompts": zero,
        "group_stats": anchor.new_zeros(len(GROUP_STAT_KEYS), dtype=torch.float64),
    }


def _any_mask_component_enabled(weights: object) -> bool:
    return any(
        float(getattr(weights, name, default)) > 0.0
        for name, default in (
            ("mask_dice", 0.0),
            ("mask_bce", 0.0),
            ("mask_centroid", 0.0),
            ("mask_moment", 0.0),
            ("mask_outside", 0.0),
            ("mask_min_area", 0.0),
            ("mask_max_area", 0.1),
            ("mask_pred_iou", 0.1),
            ("mask_stability", 0.1),
        )
    )


def _build_gt_prompt_tensors(
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    device: torch.device,
    max_gt_per_sample: int,
    sample_fraction: float,
) -> Optional[Dict[str, Tensor]]:
    confidence = outputs["confidence"]
    if confidence.ndim != 5:
        return None
    batch_size, band_count = int(confidence.shape[0]), int(confidence.shape[1])
    prompt_batch: List[Tensor] = []
    centers_all: List[Tensor] = []
    shapes_all: List[Tensor] = []
    ids_all: List[Tensor] = []
    weights_all: List[Tensor] = []
    band_centers = batch["band_centers"]  # type: ignore[index]
    band_shape = batch["band_shape"].to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
    band_center_only = batch["band_center_only_mask"].to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
    for b in range(batch_size):
        for band in range(band_count):
            centers = band_centers[b][band].to(device=device, dtype=torch.float32)
            if centers.numel() == 0:
                continue
            band_ids = batch.get("band_ids")
            input_ids = band_ids[b][band] if band_ids is not None else None
            ids = input_ids.to(device=device) if input_ids is not None else torch.full((len(centers),), -1, device=device)
            keep_count = _prompt_sample_limit(centers.shape[0], int(max_gt_per_sample), float(sample_fraction))
            chosen = _random_subset_rows(torch.arange(len(centers), device=device), keep_count)
            centers, ids = centers[chosen], ids[chosen]
            if centers.numel() == 0:
                continue
            flat_idx = b * band_count + band
            shapes = _sample_chw_nearest(band_shape[b, band], centers)
            # Dense shape pixels can belong to a different overlapping source.
            if "band_shape_source_ids" in batch:
                shape_ids = batch["band_shape_source_ids"][b][band].tolist()
                if shape_ids:
                    by_id = {int(sid): j for j, sid in enumerate(shape_ids)}
                    # Map catalog IDs on the input (normally CPU) before
                    # sampling with the existing device RNG. One gather replaces
                    # a D2H list conversion and individual source assignments.
                    source_ids = input_ids.tolist() if input_ids is not None else [-1] * len(band_centers[b][band])
                    rows = torch.tensor([by_id.get(int(sid), -1) for sid in source_ids],
                                        device=device, dtype=torch.long)[chosen]
                    values = batch["band_shape_source_values"][b][band].to(device=device, dtype=shapes.dtype)
                    shapes = torch.where(rows[:, None] >= 0, values[rows.clamp_min(0)], shapes)
            center_only = _sample_hw_nearest(band_center_only[b, band], centers).to(dtype=torch.float32)
            weights = torch.where(
                center_only > 0,
                centers.new_full((centers.shape[0],), 0.2),
                centers.new_ones((centers.shape[0],)),
            )
            prompt_batch.append(torch.full((centers.shape[0],), flat_idx, device=device, dtype=torch.long))
            centers_all.append(centers)
            shapes_all.append(shapes)
            ids_all.append(ids)
            weights_all.append(weights)
    if not centers_all:
        return None
    centers = torch.cat(centers_all, dim=0)
    shapes = torch.cat(shapes_all, dim=0)
    return {
        "batch_indices": torch.cat(prompt_batch, dim=0),
        "centers": centers,
        "prompt_shapes": shapes,
        "target_shapes": shapes,
        "weights": torch.cat(weights_all, dim=0),
        "source_ids": torch.cat(ids_all, dim=0),
        "mask_target_weights": centers.new_ones((centers.shape[0],)),
    }


def _build_pred_prompt_tensors(
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    device: torch.device,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool,
    debug_ordinal_expectation: bool,
    center_refinement: str,
    center_refinement_radius: int,
    max_pred_per_sample: int,
    sample_fraction: float,
    unmatched_weight: float,
    detach_prompt_shapes: bool,
    detect_centers_fn: Callable[..., List[Tensor | np.ndarray]],
    debug_timer: Optional[Callable[[str], None]] = None,
) -> Optional[Dict[str, Tensor]]:
    if outputs["confidence"].ndim != 5:
        return None
    flat_outputs = _flatten_per_band_outputs({key:outputs[key] for key in ('confidence','shape','offset') if key in outputs})
    heatmap_anchors = None
    if 'offset' in flat_outputs:
        from .heatmap import decode
        found=decode(flat_outputs,threshold if 0<threshold<=1 else .5,nms_radius=int(nms_radius))
        heatmap_anchors=[row['anchor_xy'] for row in found]
        pred_list=[row['xy'] for row in found]
    else:
        pred_list = detect_centers_fn(
        flat_outputs,
        threshold=threshold,
        nms_radius=nms_radius,
        confidence_score=confidence_score,
        use_ordinal_expectation=use_ordinal_expectation,
        debug_ordinal_expectation=debug_ordinal_expectation,
        center_refinement=center_refinement,
        center_refinement_radius=center_refinement_radius,
        merge_close_centers=False,
        )
    if debug_timer is not None:
        debug_timer("mask.pred.detect_centers")
    flat_shape_pred = flat_outputs["shape"]
    flat_clean = batch["band_clean_mask"].reshape(-1, *batch["band_clean_mask"].shape[2:]).to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
    flat_shape_target = batch["band_shape"].reshape(-1, *batch["band_shape"].shape[2:]).to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
    prompt_batch: List[Tensor] = []
    centers_all: List[Tensor] = []
    prompt_shapes_all: List[Tensor] = []
    target_shapes_all: List[Tensor] = []
    weights_all: List[Tensor] = []
    mask_target_weights_all: List[Tensor] = []
    for flat_idx, pred_item in enumerate(pred_list):
        if isinstance(pred_item, Tensor):
            centers = pred_item.to(device=device, dtype=torch.float32).reshape(-1, 2)
        else:
            centers = torch.as_tensor(np.asarray(pred_item, dtype=np.float32), device=device).reshape(-1, 2)
        if centers.numel() == 0:
            continue
        keep_count = _prompt_sample_limit(centers.shape[0], int(max_pred_per_sample), float(sample_fraction))
        if heatmap_anchors is None:
            centers = _random_subset_rows(centers, keep_count)
            sample_centers=centers
        else:
            selected=_random_subset_rows(torch.cat([centers,heatmap_anchors[flat_idx]],1),keep_count)
            centers,sample_centers=selected[:,:2],selected[:,2:]
        if centers.numel() == 0:
            continue
        prompt_shapes = _sample_chw_nearest(flat_shape_pred[flat_idx], sample_centers)
        if bool(detach_prompt_shapes):
            prompt_shapes = prompt_shapes.detach()
        clean_at_center = _sample_hw_nearest(flat_clean[flat_idx], centers).to(dtype=torch.bool)
        target_shapes_clean = _sample_chw_nearest(flat_shape_target[flat_idx], centers)
        target_shapes = torch.where(clean_at_center[:, None], target_shapes_clean, prompt_shapes.detach())
        weights = torch.where(
            clean_at_center,
            centers.new_ones((centers.shape[0],)),
            centers.new_full((centers.shape[0],), float(unmatched_weight)),
        )
        prompt_batch.append(torch.full((centers.shape[0],), flat_idx, device=device, dtype=torch.long))
        centers_all.append(centers)
        prompt_shapes_all.append(prompt_shapes)
        target_shapes_all.append(target_shapes)
        weights_all.append(weights)
        mask_target_weights_all.append(clean_at_center.to(dtype=torch.float32))
    if not centers_all:
        return None
    if debug_timer is not None:
        debug_timer("mask.pred.pack_prompts")
    return {
        "batch_indices": torch.cat(prompt_batch, dim=0),
        "centers": torch.cat(centers_all, dim=0),
        "prompt_shapes": torch.cat(prompt_shapes_all, dim=0),
        "target_shapes": torch.cat(target_shapes_all, dim=0),
        "weights": torch.cat(weights_all, dim=0),
        "mask_target_weights": torch.cat(mask_target_weights_all, dim=0),
    }


def _sam_mask_loss_for_prompts(
    model: nn.Module,
    outputs: Dict[str, Tensor],
    prompts: Dict[str, Tensor],
    *,
    weights: object,
    image_hw: Tuple[int, int],
    ellipse_sigma: float,
    debug_timing: Optional[MaskTimingFn] = None,
    timing_prefix: str = "mask",
    batch: Optional[Dict[str, object]] = None,
    return_selection: bool = False,
) -> Dict[str, Tensor]:
    if prompts["centers"].numel() == 0:
        return _zero_mask_losses(outputs["confidence"])
    t_phase = time.perf_counter()
    boxes = None
    if not bool(getattr(weights, "mask_prompt_center_only", False)):
        boxes = _boxes_from_centers_shapes(
            prompts["centers"],
            prompts["prompt_shapes"],
            image_size=image_hw,
            ellipse_sigma=ellipse_sigma,
        )
    t_phase = _mark_mask_timing(
        debug_timing,
        f"{timing_prefix}.boxes",
        t_phase,
        prompts=float(prompts["centers"].shape[0]),
        center_only=float(bool(getattr(weights, "mask_prompt_center_only", False))),
    )
    masks, iou_predictions = model.forward_sam_masks(
        outputs["image_embeddings"],
        prompts["batch_indices"],
        prompts["centers"],
        boxes,
        multimask_output=bool(getattr(weights, "mask_multimask")),
        chunk_size=int(getattr(weights, "mask_prompt_chunk_size")),
        output_size=image_hw if bool(getattr(model, "dynamic_image_size", False)) else None,
    )
    t_phase = _mark_mask_timing(
        debug_timing,
        f"{timing_prefix}.forward_sam_masks",
        t_phase,
        prompts=float(prompts["centers"].shape[0]),
        chunk_size=float(int(getattr(weights, "mask_prompt_chunk_size"))),
    )
    if masks.numel() == 0:
        return _zero_mask_losses(outputs["confidence"])
    n, decoded_k, mh, mw = masks.shape
    iou_predictions = iou_predictions.to(device=masks.device, dtype=torch.float32)
    if iou_predictions.ndim != 2 or iou_predictions.shape[0] != n:
        raise ValueError(f"SAM iou predictions must have shape [N, K], got {tuple(iou_predictions.shape)}")
    if iou_predictions.shape[1] != decoded_k:
        raise ValueError(
            f"SAM iou predictions and masks disagree: iou={tuple(iou_predictions.shape)} masks={tuple(masks.shape)}"
        )

    # Catalogue matching is one-to-one across the entire image, including
    # predicted prompts in separate blocks. Resolve identities before slicing.
    bands = int(outputs['confidence'].shape[1]) if outputs['confidence'].ndim == 5 else 1
    match_moments = float(getattr(weights, 'mask_moment', 0.0)) > 0
    match_area = float(getattr(weights, 'mask_min_area')) > 0
    moment_targets = catalog_targets(
        prompts, batch if match_moments or match_area else None, bands=bands,
        match_radius=float(getattr(weights, 'mask_moment_match_radius', 3.0)),
        require_eligibility=match_moments, match_non_hsc=match_moments,
    )
    t_phase = _mark_mask_timing(debug_timing, f'{timing_prefix}.catalog_targets', t_phase)
    pixel_batch = {key: batch[key].to(device=masks.device, non_blocking=True)
                   for key in ('band_valid_mask', 'band_trusted_background')
                   if batch is not None and key in batch}
    coverage_maps = prepare_mask_coverage(pixel_batch, image_hw=image_hw, mask_hw=(mh, mw), device=masks.device)

    def evaluate(mask_block, iou_block, prompt_block, target_block):
        return _mask_prompt_terms(
            mask_block, iou_block, prompt_block, target_block, weights=weights,
            image_hw=image_hw, ellipse_sigma=ellipse_sigma, pixel_batch=pixel_batch, coverage_maps=coverage_maps,
            batch=batch, return_selection=return_selection, debug_timing=debug_timing,
            timing_prefix=timing_prefix,
        )

    # Bound live pixel intermediates even when mandatory instances exceed the
    # sampling cap. Only per-prompt scalars reach the global reduction below.
    # Predicted-IoU selection evaluates pixel losses only on the winner.
    # Calibration of the other candidates already streams at native resolution.
    selection = str(getattr(weights, "mask_selection", "pred_iou")).lower()
    loss_candidates = 1 if selection == "pred_iou" else decoded_k
    block_size = max(1, _MASK_LOSS_BLOCK_ELEMENTS // (mh * mw * loss_candidates))
    blocks = []
    grad_enabled = torch.is_grad_enabled() and (masks.requires_grad or iou_predictions.requires_grad)
    # Budget 32 FP32 planes per evaluated candidate for the pixel losses.
    recompute = (grad_enabled and n > block_size
                 and recompute_mask_blocks(masks, n * mh * mw * loss_candidates * 128, 2 << 30))
    # SplitBackward assembles the full gradient once for all blocks.
    for index, (mask_block, iou_block) in enumerate(zip(masks.split(block_size), iou_predictions.split(block_size))):
        span = slice(index * block_size, (index + 1) * block_size)
        block_prompts = {key: value[span] for key, value in prompts.items()}
        block_targets = {key: value[span] for key, value in moment_targets.items()}
        args = mask_block, iou_block, block_prompts, block_targets
        if recompute and span.stop < n:
            terms = checkpoint(evaluate, *args, use_reentrant=False)
        else:
            terms = evaluate(*args)
        blocks.append(terms)
    selected = (blocks[0] if len(blocks) == 1 else
                {key: torch.cat([part[key] for part in blocks]) for key in blocks[0]})
    labelled = selected.pop('labelled')
    instance_quality = selected.pop('quality')
    bce_eligible = selected.pop('bce_eligible')
    moment_active = selected.pop('moment_active')
    prompt_weights = prompts['weights'].float().clamp_min(0)
    valid_prompt = prompt_weights > 0
    supervision_scale = float(getattr(weights, 'mask_supervision_weight', 0.2))
    moment_quality = torch.where(labelled, instance_quality, torch.ones_like(instance_quality))
    zero = masks.sum(dtype=torch.float32) * 0.0
    geom_weights = prompt_weights * valid_prompt.to(dtype=prompt_weights.dtype)
    geom_denom = geom_weights.sum().clamp_min(1.0)
    moment_weights=geom_weights*moment_active*moment_quality
    moment_denom=(geom_weights*moment_active).sum().clamp_min(1.0)
    # Retain q=0.25 as absolute reliability; dividing by sum(q) would cancel it.
    dice_weights = prompt_weights * labelled * instance_quality * supervision_scale
    bce_weights = prompt_weights * bce_eligible * instance_quality * supervision_scale
    dice_denom = (prompt_weights * labelled).sum().clamp_min(1.0)
    bce_denom = (prompt_weights * bce_eligible).sum().clamp_min(1.0)
    iou_weights = prompt_weights * labelled * instance_quality
    component_weights = {
        'dice': (dice_weights, dice_denom, float(weights.mask_dice)),
        'bce': (bce_weights, bce_denom, float(weights.mask_bce)),
        'centroid': (geom_weights, geom_denom, float(weights.mask_centroid)),
        'moment': (moment_weights, moment_denom, float(getattr(weights, 'mask_moment', 0.0))),
        'outside': (geom_weights, geom_denom, float(weights.mask_outside)),
        'area': (geom_weights, geom_denom, float(weights.mask_min_area)),
        'max_area': (geom_weights, geom_denom, float(getattr(weights, 'mask_max_area', 0.1))),
        'pred_iou': (iou_weights, dice_denom, float(getattr(weights, 'mask_pred_iou', 0.1))),
        'stability': (geom_weights, geom_denom, float(getattr(weights, 'mask_stability', 0.1))),
    }
    out = {key: (selected[key] * reliability).sum() / denom if weight > 0 else zero
           for key, (reliability, denom, weight) in component_weights.items()}
    total = sum(out[key] * weight if weight > 0 else zero
                for key, (_, _, weight) in component_weights.items())
    out["total"] = total
    out["prompts"] = valid_prompt.sum().to(dtype=prompt_weights.dtype)
    kinds = prompts.get('source_kind', torch.zeros(n, device=masks.device, dtype=torch.long))
    out['gt_prompts'] = ((kinds != 1) & valid_prompt).sum().to(prompt_weights.dtype)
    out['pred_prompts'] = ((kinds == 1) & valid_prompt).sum().to(prompt_weights.dtype)
    out['supervised_prompts'] = (labelled & valid_prompt).sum().to(prompt_weights.dtype)
    with torch.no_grad():
        per_prompt = prompt_weights.new_zeros(n)
        for key, (q, denom, weight) in component_weights.items():
            if weight > 0:
                per_prompt += weight * selected[key].detach() * q.detach() / denom.detach()
        out['gt_total'] = per_prompt[kinds != 1].sum()
        out['pred_total'] = per_prompt[kinds == 1].sum()
    out['group_stats'] = group_statistics(selected, kinds, prompt_weights, labelled,
                                          bce_eligible, instance_quality, supervision_scale,
                                          moment_active=moment_active)
    if return_selection:
        out['selected_indices'] = selected['selected_indices']
        if 'candidate_true_ious' in selected:
            out['candidate_true_ious'] = selected['candidate_true_ious']
            out['candidate_pred_ious'] = selected['candidate_pred_ious']
            out['iou_labelled'] = labelled & valid_prompt
    if debug_timing is not None:
        _mark_mask_timing(debug_timing, f"{timing_prefix}.reduce", t_phase, valid_prompts=float(out["prompts"]))
    return out


def _mask_prompt_terms(
    masks, iou_predictions, prompts, moment_targets, *, weights, image_hw,
    ellipse_sigma, pixel_batch, coverage_maps, batch, return_selection, debug_timing, timing_prefix,
):
    """Compute unreduced loss terms for one block of masks, in prompt order."""
    n, decoded_k, mh, mw = masks.shape
    t_phase = time.perf_counter()
    selection = str(getattr(weights, "mask_selection", "pred_iou")).lower()
    if selection == "pred_iou":
        # The winner is independent of mask losses. Work on only that mask,
        # but retain ALL candidates for detached GT-IoU calibration below.
        early_best = iou_predictions.detach().argmax(dim=1)
        if decoded_k > 1:
            row = torch.arange(n, device=masks.device)
            logits = masks[row, early_best][:, None].float()
        else:
            logits = masks.float()
    elif selection == "loss":
        early_best = None
        logits = masks.float()
    else:
        raise ValueError(f"Unknown mask_selection={selection!r}; expected 'pred_iou' or 'loss'.")

    weight_dice = float(getattr(weights, "mask_dice")) > 0.0
    weight_bce = float(getattr(weights, "mask_bce")) > 0.0
    weight_centroid = float(getattr(weights, "mask_centroid")) > 0.0
    weight_moment = float(getattr(weights, 'mask_moment', 0.0)) > 0.0
    weight_outside = float(getattr(weights, "mask_outside")) > 0.0
    weight_min_area = float(getattr(weights, "mask_min_area")) > 0.0
    weight_max_area = float(getattr(weights, "mask_max_area", 0.1)) > 0.0
    weight_pred_iou = float(getattr(weights, "mask_pred_iou", 0.1)) > 0.0
    weight_stability = float(getattr(weights, "mask_stability", 0.1)) > 0.0

    needs_prob = weight_dice or weight_centroid or weight_outside or weight_min_area or weight_max_area or weight_moment
    needs_target = weight_outside
    prob = torch.sigmoid(logits) if needs_prob else None
    t_phase = _mark_mask_timing(
        debug_timing,
        f"{timing_prefix}.prob",
        t_phase,
        prompts=float(n),
        multimask=float(decoded_k),
        loss_candidates=float(logits.shape[1]),
        mask_h=float(mh),
        mask_w=float(mw),
    )
    prompt_weights = prompts["weights"].to(dtype=logits.dtype).clamp_min(0.0)
    valid_prompt = prompt_weights > 0
    positive, negative, valid, instance_quality, labelled = partial_targets(
        prompts, pixel_batch, image_hw=image_hw, mask_hw=(mh, mw), device=logits.device, coverage_maps=coverage_maps)
    t_phase = _mark_mask_timing(debug_timing,f'{timing_prefix}.partial_targets',t_phase)
    # Probability outside the observed image/valid coverage has no area or moment.
    if prob is not None:
        prob = prob * valid[:, None]
    outside_scale = float(getattr(weights, "mask_outside_kron_scale", 1.5))
    if outside_scale <= 0:
        raise ValueError("mask_outside_kron_scale must be positive")
    target = (
        _ellipse_targets_lowres(
            prompts["centers"],
            prompts["target_shapes"].detach(),
            mask_hw=(mh, mw),
            image_hw=image_hw,
            ellipse_sigma=ellipse_sigma * outside_scale,
        )
        if needs_target
        else None
    )
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.target", t_phase, needs_target=float(needs_target))

    if weight_bce or weight_dice:
        bce, dice, bce_eligible = partial_bce_dice(
            logits, positive, negative, labelled, valid=valid)
    else:
        bce = dice = logits.new_zeros((n, int(logits.shape[1])))
        bce_eligible = torch.zeros(n, device=logits.device, dtype=torch.bool)
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.bce", t_phase, enabled=float(weight_bce))

    prob_sum = prob.sum(dim=(-1, -2)) if needs_prob and prob is not None else None
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.prob_sum", t_phase, enabled=float(needs_prob))

    target_inter = None
    if target is not None and prob is not None and weight_outside:
        target_expanded = target[:, None, :, :]
        target_inter = (prob * target_expanded).sum(dim=(-1, -2))
    t_phase = _mark_mask_timing(
        debug_timing,
        f"{timing_prefix}.target_inter",
        t_phase,
        enabled=float(target is not None and prob is not None and weight_outside),
    )

    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.dice", t_phase, enabled=float(weight_dice))

    if weight_outside:
        assert target is not None and prob is not None and prob_sum is not None and target_inter is not None
        outside = (prob_sum - target_inter) / prob_sum.clamp_min(1e-6)
    else:
        outside = logits.new_zeros((n, int(logits.shape[1])))
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.outside", t_phase, enabled=float(weight_outside))

    full_area_scale = float(image_hw[0] * image_hw[1]) / float(mh * mw)
    area_full = prob_sum * full_area_scale if needs_prob and prob_sum is not None else None
    if weight_stability:
        soft_stability = _soft_stability_score(
            logits,
            mask_threshold=0.0,
            threshold_offset=float(getattr(weights, "mask_stability_score_offset", 1.0)),
            temperature=float(getattr(weights, "mask_stability_temperature", 10.0)),
        )
    else:
        soft_stability = None
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.stability_score", t_phase, enabled=float(weight_stability))

    if weight_min_area:
        assert area_full is not None
        lower = float(getattr(weights, "mask_area_ratio_lower", 0.05))
        upper = float(getattr(weights, "mask_area_ratio_upper", 2.0))
        target_shapes = prompts["target_shapes"].to(device=logits.device, dtype=logits.dtype).detach()
        hsc=moment_targets['is_hsc'];matched_hsc=hsc & moment_targets['matched']
        target_shapes=torch.where(matched_hsc[:,None],moment_targets['shapes'],target_shapes)
        area_centers=torch.where(matched_hsc[:,None],moment_targets['centers'],prompts['centers'])
        shape_major = target_shapes[:, 0].abs().clamp_min(1.0) * float(ellipse_sigma)
        shape_minor = target_shapes[:, 1].abs().clamp_min(1.0) * float(ellipse_sigma)
        shape_area = math.pi * shape_major * shape_minor
        # At a cutout/coverage boundary constrain only the visible Kron area.
        kron = _ellipse_targets_lowres(area_centers, target_shapes,
            mask_hw=(mh, mw), image_hw=image_hw, ellipse_sigma=ellipse_sigma)
        angle = target_shapes[:, 2]
        half_w = ((shape_major*angle.cos())**2+(shape_minor*angle.sin())**2).sqrt()
        half_h = ((shape_major*angle.sin())**2+(shape_minor*angle.cos())**2).sqrt()
        cx, cy = area_centers.unbind(-1)
        clipped = (cx-half_w < 0) | (cy-half_h < 0) | (cx+half_w >= image_hw[1]) | (cy+half_h >= image_hw[0])
        clipped |= ((kron*(1-valid)).sum((-1, -2)) > 0)
        visible_area = (kron*valid).sum((-1, -2))*full_area_scale
        shape_area = torch.where(clipped, visible_area.clamp_min(1), shape_area)
        area_ratio = area_full / shape_area[:, None].clamp_min(1.0)
        area_loss = area_ratio_penalty(area_ratio, lower, upper)
        hsc_lower=float(getattr(weights,'mask_hsc_area_ratio_lower',.25))
        hsc_upper=float(getattr(weights,'mask_hsc_area_ratio_upper',2.))
        area_loss=torch.where(hsc[:,None],area_ratio_penalty(area_ratio,hsc_lower,hsc_upper),area_loss)
    else:
        area_loss = logits.new_zeros((n, int(logits.shape[1])))
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.min_area", t_phase, enabled=float(weight_min_area))

    if weight_centroid:
        assert prob is not None and prob_sum is not None
        y_coords, x_coords = _mask_grid_centers((mh, mw), image_hw,
            device=logits.device, dtype=logits.dtype)
        x_coords = x_coords.view(1, 1, 1, mw)
        y_coords = y_coords.view(1, 1, mh, 1)
        cx = (prob * x_coords).sum(dim=(-1, -2)) / prob_sum.clamp_min(1e-6)
        cy = (prob * y_coords).sum(dim=(-1, -2)) / prob_sum.clamp_min(1e-6)
        dx = cx - prompts['centers'][:, 0, None]
        dy = cy - prompts['centers'][:, 1, None]
        axes = prompts['target_shapes'][:, :2].detach().abs().clamp_min(1)
        radius = (axes[:, 0]*axes[:, 1]).sqrt()
        centroid = torch.linalg.vector_norm(torch.stack((dx, dy), dim=-1), dim=-1)/radius[:, None]
    else:
        centroid = logits.new_zeros((n, int(logits.shape[1])))
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.centroid", t_phase, enabled=float(weight_centroid))

    if weight_moment:
        prepared_moments=prepare_moment_targets(moment_targets,image_hw=image_hw,valid=valid,
            labelled=labelled,prompts=prompts,batch=batch)
        t_phase = _mark_mask_timing(debug_timing,f'{timing_prefix}.moment_targets',t_phase)
        # Coverage is per IMAGE; gather only each bounded native-moment chunk.
        native_valid=(pixel_batch['band_valid_mask'].reshape(-1,*image_hw)
                      if 'band_valid_mask' in pixel_batch else
                      torch.ones((1,*image_hw),device=logits.device,dtype=torch.bool))
        coverage_indices=(prompts['batch_indices'] if 'band_valid_mask' in pixel_batch else
                          torch.zeros(n,device=logits.device,dtype=torch.long))
        candidates=torch.where(prepared_moments[1] & valid_prompt if early_best is not None
                               else prepared_moments[1])[0]
        predicted_e=logits[...,0,0,None].expand(-1,-1,2)*0.
        if len(candidates):
            predicted_e=predicted_e.index_copy(0,candidates,
                native_ellipticity(logits[candidates],native_valid,image_hw,
                                  coverage_indices=coverage_indices[candidates]))
        t_phase = _mark_mask_timing(debug_timing,f'{timing_prefix}.moment_native',t_phase,
                                   prompts=float(len(candidates)),candidates=float(logits.shape[1]))
        moments,moment_active=moment_loss(prob,moment_targets,image_hw=image_hw,valid=valid,
            labelled=labelled,prompts=prompts,batch=batch,prediction_e=predicted_e,prepared=prepared_moments)
    else:
        moments=logits.new_zeros((n,int(logits.shape[1])))
        moment_active=torch.zeros(n,device=logits.device,dtype=torch.bool)
    moment_quality=torch.where(labelled,instance_quality,torch.ones_like(instance_quality))
    t_phase = _mark_mask_timing(debug_timing,f'{timing_prefix}.moment',t_phase,enabled=float(weight_moment))

    max_area_ratio = float(getattr(weights, "mask_max_area_ratio", 0.5))
    if max_area_ratio <= 0.0:
        raise ValueError("mask_max_area_ratio must be in (0, 1]; use >=1 to disable large-mask filtering.")
    if weight_max_area and max_area_ratio < 1.0:
        assert area_full is not None
        max_area_px = float(image_hw[0] * image_hw[1]) * max_area_ratio
        max_area_loss = F.relu(area_full - max_area_px) / max(max_area_px, 1.0)
    else:
        max_area_loss = torch.zeros_like(area_loss)
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.max_area", t_phase, enabled=float(weight_max_area))

    target_ious = None
    if weight_pred_iou:
        target_ious = mask_iou_targets(masks, prompts, labelled & valid_prompt,
            image_hw=image_hw, batch=pixel_batch)
        # Calibrate all candidates, including those not selected for mask loss.
        # Unlabelled prompts never train the quality head toward an arbitrary
        # threshold. Keep them in the graph with zero gradient for DDP.
        pred_iou_loss = (iou_predictions - target_ious).square() * labelled[:, None]
    else:
        pred_iou_loss = logits.new_zeros((n, int(logits.shape[1])))
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.pred_iou", t_phase, enabled=float(weight_pred_iou))

    if weight_stability:
        assert soft_stability is not None
        stability_thresh = float(getattr(weights, "mask_stability_score_thresh", 0.95))
        stability_loss = F.relu(stability_thresh - soft_stability) / max(stability_thresh, 1e-6)
    else:
        stability_loss = logits.new_zeros((n, int(logits.shape[1])))
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.quality_losses", t_phase)

    supervision_scale = float(getattr(weights, 'mask_supervision_weight', 0.2))
    if selection == "pred_iou":
        best = early_best
    else:
        target_factor = supervision_scale * instance_quality[:, None]
        selection_score = (
            (float(getattr(weights, "mask_dice")) * dice * target_factor * labelled[:, None] if weight_dice else 0.0)
            + (float(getattr(weights, "mask_bce")) * bce * target_factor if weight_bce else 0.0)
            + (float(getattr(weights, "mask_centroid")) * centroid if weight_centroid else 0.0)
            + (float(getattr(weights, 'mask_moment', 0.)) * moments * moment_quality[:,None] if weight_moment else 0.0)
            + (float(getattr(weights, "mask_outside")) * outside if weight_outside else 0.0)
            + (float(getattr(weights, "mask_min_area")) * area_loss if weight_min_area else 0.0)
            + (float(getattr(weights, "mask_max_area", 0.1)) * max_area_loss if weight_max_area else 0.0)
            + (float(getattr(weights, "mask_stability", 0.1)) * stability_loss if weight_stability else 0.0)
        )
        best = torch.argmin(selection_score.detach(), dim=1)
    t_phase = _mark_mask_timing(debug_timing, f"{timing_prefix}.selection", t_phase, mode=float(selection == "loss"))

    if selection == 'pred_iou':
        def chosen(values: Tensor) -> Tensor:
            return values[:, 0]
    else:
        row = torch.arange(n, device=logits.device)
        def chosen(values: Tensor) -> Tensor:
            return values[row, best]

    selected = {
        "dice": chosen(dice),
        "bce": chosen(bce),
        "centroid": chosen(centroid),
        "moment": chosen(moments),
        "outside": chosen(outside),
        "area": chosen(area_loss),
        "max_area": chosen(max_area_loss),
        "pred_iou": pred_iou_loss.mean(dim=1),
        "stability": chosen(stability_loss),
    }

    selected.update(labelled=labelled, quality=instance_quality, bce_eligible=bce_eligible,
                    moment_active=moment_active)
    if return_selection:
        selected['selected_indices'] = best.detach()
        if target_ious is not None:
            selected['candidate_true_ious'] = target_ious
            selected['candidate_pred_ious'] = iou_predictions.detach()
    return selected


def sam_prompt_mask_losses(
    model: nn.Module,
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    weights: object,
    device: torch.device,
    epoch_index: int,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool,
    debug_ordinal_expectation: bool,
    center_refinement: str,
    center_refinement_radius: int,
    ellipse_sigma: float,
    detect_centers_fn: Callable[..., List[np.ndarray]],
    debug_timing: Optional[MaskTimingFn] = None,
) -> Dict[str, Tensor]:
    if (
        mask_outer_weight_for_epoch(epoch_index, weights) <= 0.0
        or not _any_mask_component_enabled(weights)
        or not hasattr(model, "forward_sam_masks")
        or "image_embeddings" not in outputs
    ):
        return _zero_mask_losses(outputs["confidence"])
    image_hw = tuple(int(v) for v in outputs["confidence"].shape[-2:])
    pred_ratio = prompt_pred_ratio(epoch_index, weights)
    mandatory = instance_prompts(batch, outputs, device)
    gt = _build_gt_prompt_tensors(outputs, batch, device=device,
        max_gt_per_sample=0, sample_fraction=1.0) if pred_ratio < 1 else None
    pred = None
    if pred_ratio > 0:
        pred = _build_pred_prompt_tensors(outputs, batch, device=device,
            threshold=threshold, nms_radius=nms_radius, confidence_score=confidence_score,
            use_ordinal_expectation=use_ordinal_expectation,
            debug_ordinal_expectation=debug_ordinal_expectation,
            center_refinement=center_refinement, center_refinement_radius=center_refinement_radius,
            max_pred_per_sample=0, sample_fraction=1.0,
            unmatched_weight=float(getattr(weights, 'mask_unmatched_prompt')),
            detach_prompt_shapes=bool(getattr(weights, 'detach_mask_prompt_shapes', False)),
            detect_centers_fn=detect_centers_fn)
    prompts = combine_prompts(mandatory, gt, pred, pred_ratio=pred_ratio,
        max_gt=int(getattr(weights, 'mask_max_gt_per_sample', 128)),
        max_pred=int(getattr(weights, 'mask_max_pred_per_sample', 128)))
    if prompts is None:
        return _zero_mask_losses(outputs['confidence'])
    return _sam_mask_loss_for_prompts(model, outputs, prompts, weights=weights,
        image_hw=image_hw, ellipse_sigma=ellipse_sigma, batch=batch,
        debug_timing=debug_timing, timing_prefix='mask')


__all__ = ["mask_outer_weight_for_epoch", "prompt_pred_ratio", "sam_prompt_mask_losses"]
