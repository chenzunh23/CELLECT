"""Losses, post-processing, and epoch/evaluation helpers for AstroCELLECT training."""

from __future__ import annotations

from utils.detection_postprocess import (
    _confidence_score_at_centers,
    ORDINAL_EXPECTATION_THRESHOLD,
    ORDINAL_EXPECTATION_MERGE_RADIUS,
    _centroid_level4_peaks,
    _merge_close_centers_by_score,
    _compute_detection_peak_maps,
    en_deduplicate_centers,
    detect_centers_with_en,
    detect_centers_with_ex_link,
    _link_one_multiband_item,
    detect_centers_tensors,
    detect_centers,
    detect_centers_with_scores,
    build_cellect_style_segmentation,
    _as_center_array,
    build_adjacent_mutual_link_components,
)
from utils.detection_metadata import sample_band_name, valid_predictions
from utils.hang_debug import watch_training_hangs

import json
import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial

from utils.gradient_debug import gradient_probe_losses
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from astro_cellect2d import ordinal_confidence_loss
from astro_match_eval import matcher_classification_loss as vectorized_matcher_classification_loss
from sam_backbone.losses import mask_outer_weight_for_epoch, prompt_pred_ratio, sam_prompt_mask_losses
from sam_backbone.mask_metrics import GROUP_STAT_KEYS, finish_group_metrics
from utils.eval_metrics_utils import (
    _accumulate_link_metrics,
    _centers_from_confidence_target,
    _connected_components_bool,
    _ellipse_mask_np,
    _evaluate_link_components,
    _finalize_detection_totals,
    _init_candidate_stats_bucket,
    _init_detection_totals,
    _max_iou_with_labeled_mask,
    _merge_detection_totals,
    _min_distance_to_points,
    _update_candidate_stats_bucket,
)
from utils.train_ops_utils import (
    unwrap_model,
    model_forward_with_batch_context,
    binary_segmentation_logits as _binary_segmentation_logits,
    count_points_in_masks as _count_points_in_masks,
    flatten_band_centers as _flatten_band_centers,
    flatten_band_masks as _flatten_band_masks,
    flatten_per_band_outputs as _flatten_per_band_outputs,
    sample_embeddings_at_centers as _sample_embeddings_at_centers,
    sample_map_at_centers as _sample_map_at_centers,
    shape_regression_loss_map,
)


def _autocast_context(device: torch.device, amp_dtype: Optional[torch.dtype]):
    if amp_dtype is not None and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=amp_dtype)
    return nullcontext()


@dataclass(frozen=True)
class LossWeights:
    """CELLECT constants carried into the 2D astronomy training loop."""

    segmentation_binary: Tuple[float, float] = (1.0, 32.0)
    segmentation_outer_weight: float = 1.0
    segmentation_loss_stride: int = 1
    confidence_outer_weight: float = 1.0
    confidence_pos_weight: float = 32.0
    confidence_loss_mode: str = "ordinal_legacy"
    confidence_ce_weights: Tuple[float, ...] = (1.0, 4.0, 8.0, 16.0, 32.0)
    confidence_cumulative_weight: float = 0.0
    style_router_loss_weight: float = 0.0
    small_shape_loss_weight: float = 0.0
    small_shape_area_min: float = 20.0
    small_shape_area_tau: float = 5.0
    small_shape_ordinal_threshold: float = 2.0
    small_shape_scope: str = "ignore"
    shape_outer_weight: float = 1.0
    shape_loss_mode: str = "source_center"
    shape_center_size: int = 3
    shape_geometry_loss: str = "legacy_area_ratio"
    center_position: float = 1.0
    shape_angle_weight: float = 4.0
    triplet_margin: float = 0.3
    triplet_outer_weight: float = 10.0
    matcher_outer_weight: float = 10.0
    mask_outer_weight: float = 0.0
    mask_loss_warmup_epochs: int = 0
    mask_dice: float = 1.0
    mask_bce: float = 1.0
    mask_supervision_weight: float = 0.2
    mask_outside_kron_scale: float = 1.5
    mask_centroid: float = 0.03
    mask_moment: float = 0.3
    mask_moment_match_radius: float = 3.0
    mask_hsc_area_ratio_lower: float = 0.25
    mask_hsc_area_ratio_upper: float = 2.0
    mask_outside: float = 0.5
    mask_min_area: float = 0.1
    mask_max_area: float = 0.1
    mask_pred_iou: float = 0.1
    mask_stability: float = 0.1
    mask_unmatched_prompt: float = 0.2
    center_only_shape_factor: float = 0.2
    heatmap_loss: str = 'soft_bce'
    heatmap_sigma: float = 1.5
    heatmap_sigma_mode: str = 'fixed'
    heatmap_sigma_min: float = 2/3
    heatmap_sigma_max: float = 8/3
    heatmap_boundary_tolerance: float = .05
    heatmap_psf_ee_root: str = ''
    offset_center_size: int = 5
    offset_loss_weight: float = 1.
    mask_min_area_px: float = 15.0
    mask_area_ratio_lower: float = 0.05
    mask_area_ratio_upper: float = 2.0
    mask_max_area_ratio: float = 0.5
    mask_pred_iou_thresh: float = 0.8
    mask_stability_score_thresh: float = 0.95
    mask_stability_score_offset: float = 1.0
    mask_stability_temperature: float = 10.0
    mask_prompt_gt_epochs: int = 5
    mask_prompt_pred_epoch: int = 30
    mask_max_gt_per_sample: int = 128
    mask_max_pred_per_sample: int = 128
    mask_prompt_chunk_size: int = 128
    mask_multimask: bool = True
    mask_selection: str = "pred_iou"
    detach_mask_prompt_shapes: bool = False
    mask_prompt_center_only: bool = False


def active_mask_loss_keys(weights: LossWeights) -> Tuple[str, ...]:
    """Mask loss component keys with positive weights."""

    pairs = (
        ("dice", float(weights.mask_dice)),
        ("bce", float(weights.mask_bce)),
        ("centroid", float(weights.mask_centroid)),
        ("moment", float(weights.mask_moment)),
        ("outside", float(weights.mask_outside)),
        ("area", float(weights.mask_min_area)),
        ("max_area", float(weights.mask_max_area)),
        ("pred_iou", float(weights.mask_pred_iou)),
        ("stability", float(weights.mask_stability)),
    )
    return tuple(key for key, weight in pairs if weight > 0.0)


def _sam_proposal_modules(model: nn.Module) -> List[nn.Module]:
    modules: List[nn.Module] = []
    decoder = getattr(model, "decoder", None)
    if isinstance(decoder, nn.Module):
        modules.append(decoder)
    for name in ("confidence_head", "shape_refine", "shape_head", "cen", "CEN"):
        module = getattr(model, name, None)
        if isinstance(module, nn.Module):
            modules.append(module)
    return modules


def hard_ce_confidence_loss(
    logits: Tensor,
    target: Tensor,
    *,
    class_weights: Sequence[float],
    ignore_index: int = -100,
    weight: Optional[Tensor] = None,
) -> Tensor:
    """Weighted 5-class CE for mutually exclusive confidence levels."""
    ce, _ = _hard_ce_confidence_terms(
        logits, target, class_weights=class_weights, ignore_index=ignore_index, weight=weight,
    )
    return ce


def _hard_ce_confidence_terms(
    logits: Tensor,
    target: Tensor,
    *,
    class_weights: Sequence[float],
    ignore_index: int = -100,
    weight: Optional[Tensor] = None,
    include_cumulative: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    """Return CE and optional cumulative BCE on exactly the same supervision."""

    if logits.ndim != 4:
        raise ValueError("logits must be [B,L,H,W]")
    if target.ndim != 3:
        raise ValueError("target must be [B,H,W]")
    levels = int(logits.shape[1])
    if len(class_weights) != levels:
        raise ValueError(f"confidence CE weights must have {levels} values, got {len(class_weights)}")
    if include_cumulative and levels != 5:
        raise ValueError("cumulative confidence BCE requires five confidence logits (levels 0–4)")

    valid = target != ignore_index
    if weight is not None:
        if weight.shape != target.shape:
            raise ValueError("weight must have the same shape as target")
        weight = weight.to(device=logits.device, dtype=logits.dtype).clamp_min(0.0)
        valid = valid & (weight > 0)
    if not bool(valid.any()):
        zero = logits.sum() * 0.0
        return zero, zero if include_cumulative else None

    safe_target = torch.where(valid, target, torch.zeros_like(target)).long()
    ce_weights = torch.as_tensor(tuple(float(v) for v in class_weights), device=logits.device, dtype=torch.float32)
    z = logits.float()
    per_pixel = F.cross_entropy(z, safe_target, weight=ce_weights, reduction="none").to(dtype=logits.dtype)
    if weight is not None:
        denominator = weight[valid].sum().clamp_min(1.0)
        ce = (per_pixel * weight)[valid].sum() / denominator
    else:
        ce = per_pixel[valid].mean()
    if not include_cumulative:
        return ce, None

    # q_i = sum_{j>=i} softmax(z)_j. Its logit is the difference of the
    # upper/lower log masses; use this instead of logit(q_i) near 0 and 1.
    lower = torch.logcumsumexp(z[:, :-1], dim=1)
    upper = torch.logcumsumexp(z[:, 1:].flip((1,)), dim=1).flip((1,))
    thresholds = torch.arange(1, levels, device=logits.device).view(1, -1, 1, 1)
    events = (safe_target[:, None] >= thresholds).to(dtype=z.dtype)
    cumulative = F.binary_cross_entropy_with_logits(upper - lower, events, reduction="none").mean(dim=1)
    cumulative = cumulative * ce_weights[safe_target]
    if weight is not None:
        return ce, (cumulative * weight)[valid].sum() / denominator
    return ce, cumulative[valid].mean()


HARD_CE_CONFIDENCE_MODES = {"ce_hard", "hard_ce"}
CONFIDENCE_COMPONENT_KEYS = ("confidence_ce", "confidence_cumulative")


def _active_confidence_components(weights: LossWeights) -> Tuple[str, ...]:
    if weights.confidence_cumulative_weight > 0.0 and weights.confidence_outer_weight > 0.0:
        return CONFIDENCE_COMPONENT_KEYS
    return ()


def _confidence_is_pure_ce(weights: LossWeights) -> bool:
    """Pure CE runs can alias the existing metric without recomputing loss or reductions."""
    return (
        weights.confidence_outer_weight > 0.0
        and weights.confidence_cumulative_weight == 0.0
        and str(weights.confidence_loss_mode).lower() in HARD_CE_CONFIDENCE_MODES
    )


def small_shape_ordinal_suppression_loss(
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    device: torch.device,
    area_min: float,
    area_tau: float,
    ordinal_threshold: float,
    scope: str = "ignore",
) -> Tensor:
    """Suppress high ordinal confidence for tiny predicted shapes in unsupervised regions.

    The predicted area is used only as a detached gate. This prevents early tiny
    ignore-region seeds from becoming confident without encouraging the model to
    escape the penalty by inflating their shapes.
    """

    confidence = outputs["confidence"]
    shape = outputs["shape"]
    if confidence.ndim != 4 or shape.ndim != 4:
        raise ValueError("small_shape_ordinal_suppression_loss expects dense BCHW outputs")
    if shape.shape[1] < 2:
        return confidence.sum() * 0.0

    target = batch["confidence"].to(device=device, dtype=torch.long)  # type: ignore[union-attr]
    scope_key = str(scope).lower()
    valid: Optional[Tensor]
    ignore_mask = batch.get("ignore_mask")
    clean_mask = batch.get("clean_mask")
    conf_weight = batch.get("confidence_weight")
    if scope_key == "ignore":
        valid = (
            ignore_mask.to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
            if ignore_mask is not None
            else None
        )
    elif scope_key == "non_clean":
        valid = (
            ~clean_mask.to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
            if clean_mask is not None
            else None
        )
    elif scope_key == "unweighted":
        valid = (
            conf_weight.to(device=device, dtype=torch.float32) <= 0  # type: ignore[union-attr]
            if conf_weight is not None
            else None
        )
    else:
        raise ValueError(f"small_shape_scope must be ignore, non_clean, or unweighted, got {scope!r}")

    if valid is None:
        if conf_weight is not None:
            valid = conf_weight.to(device=device, dtype=torch.float32) <= 0  # type: ignore[union-attr]
        elif clean_mask is not None:
            valid = ~clean_mask.to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
        else:
            valid = target == -100
    valid = valid & (target <= 0)
    if not bool(valid.any()):
        return confidence.sum() * 0.0

    prob = F.softmax(confidence.float(), dim=1)
    levels = torch.arange(confidence.shape[1], device=device, dtype=prob.dtype).view(1, -1, 1, 1)
    ordinal = (prob * levels).sum(dim=1).to(dtype=confidence.dtype)

    major = shape[:, 0].abs().clamp_min(1e-3)
    minor = shape[:, 1].abs().clamp_min(1e-3)
    area = math.pi * major * minor
    tau = max(float(area_tau), 1e-6)
    small_gate = torch.sigmoid((float(area_min) - area.detach()) / tau).to(dtype=ordinal.dtype)
    score_excess = F.relu(ordinal - float(ordinal_threshold))
    loss_map = small_gate * score_excess
    return loss_map[valid].mean()


def _clear_module_grads(module: nn.Module) -> int:
    cleared = 0
    seen: set[int] = set()
    for param in module.parameters(recurse=True):
        ident = id(param)
        if ident in seen:
            continue
        seen.add(ident)
        if param.grad is not None:
            param.grad = None
            cleared += 1
    return cleared


def clear_sam_proposal_grads(model: nn.Module) -> int:
    """Remove gradients from frozen SAM proposal decoder before optimizer.step()."""

    cleared = 0
    for module in _sam_proposal_modules(unwrap_model(model)):
        cleared += _clear_module_grads(module)
    return cleared


def clear_sam_encoder_grads(model: nn.Module) -> int:
    """Remove gradients from a frozen SAM encoder before optimizer.step()."""

    encoder = getattr(unwrap_model(model), "encoder", None)
    if not isinstance(encoder, nn.Module):
        return 0
    return _clear_module_grads(encoder)


def clear_sam_mask_grads(model: nn.Module) -> int:
    """Skip AdamW decay, momentum and step advancement on inactive mask steps.

    Keep DDP's zero-valued forward anchors, but remove the gradients they create
    after backward. This also applies to interval-skipped mask updates.
    """
    base = unwrap_model(model)
    return sum(_clear_module_grads(module) for name in ("prompt_encoder", "mask_decoder")
               if isinstance(module := getattr(base, name, None), nn.Module))


def clear_named_optimizer_group_grads(optimizer: torch.optim.Optimizer, group_name: str) -> int:
    """Remove gradients from all parameters in a named optimizer group."""

    cleared = 0
    seen: set[int] = set()
    for group in optimizer.param_groups:
        if str(group.get("name", "")) != str(group_name):
            continue
        for param in group.get("params", []):
            if not isinstance(param, torch.Tensor):
                continue
            ident = id(param)
            if ident in seen:
                continue
            seen.add(ident)
            if param.grad is not None:
                param.grad = None
                cleared += 1
    return cleared


class HardTripletLoss(nn.Module):
    """CELLECT/Open-ReID style hard triplet loss with margin 0.3.

    Positives are repeated object IDs, usually the same source appearing in
    overlapping tiles. Negatives can be constrained with group labels; for the
    HSC single-band setup this keeps negatives inside the same 512x512 image.
    """

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, features: Tensor, labels: Tensor, groups: Optional[Tensor] = None) -> Tensor:
        labels = labels.long()
        valid = labels > 0
        if groups is not None:
            groups = groups.long()
            groups = groups[valid]
        features = features[valid]
        labels = labels[valid]
        if features.shape[0] < 4 or torch.unique(labels).numel() < 2:
            return features.sum() * 0.0
        dist = torch.cdist(features, features, p=2)
        same = labels[:, None] == labels[None, :]
        eye = torch.eye(features.shape[0], dtype=torch.bool, device=features.device)
        pos_mask = same & ~eye
        neg_mask = ~same
        if groups is not None:
            same_group = groups[:, None] == groups[None, :]
            neg_mask = neg_mask & same_group
        has_pos = pos_mask.any(dim=1)
        has_neg = neg_mask.any(dim=1)
        keep = has_pos & has_neg
        if not bool(keep.any()):
            return features.sum() * 0.0
        dist_ap = dist.masked_fill(~pos_mask, -1.0).max(dim=1).values[keep]
        dist_an = dist.masked_fill(~neg_mask, float("inf")).min(dim=1).values[keep]
        target = torch.ones_like(dist_an)
        return self.margin_loss(dist_an, dist_ap, target)


def source_center_shape_loss(
    pred_shape: Tensor,
    centers_list: Sequence[Tensor],
    values_list: Sequence[Tensor],
    classes_list: Sequence[Tensor],
    *,
    center_size: int,
    center_only_factor: float,
    angle_weight: float,
    geometry_loss: str,
    source_weights_list: Optional[Sequence[Tensor]] = None,
) -> Tensor:
    """Average within source cores, then take a size/reliability weighted mean."""

    if pred_shape.ndim != 4 or pred_shape.shape[1] < 3:
        raise ValueError(f"pred_shape must be [N,C,H,W] with C>=3, got {tuple(pred_shape.shape)}")
    if center_size <= 0 or center_size % 2 != 1:
        raise ValueError(f"shape center size must be a positive odd integer, got {center_size}")
    n, _channels, h, w = pred_shape.shape
    if not (len(centers_list) == len(values_list) == len(classes_list) == n):
        raise ValueError(
            "source-level shape metadata must contain one entry per prediction: "
            f"predictions={n}, centers={len(centers_list)}, values={len(values_list)}, classes={len(classes_list)}"
        )

    source_centers = []
    source_values = []
    if source_weights_list is not None and len(source_weights_list) != n:
        raise ValueError("source_weights_list must contain one entry per prediction")
    source_classes = []
    source_size_weights = []
    source_batch = []
    for batch_idx, (centers, values, classes) in enumerate(zip(centers_list, values_list, classes_list)):
        if centers.numel() == 0:
            continue
        centers = centers.to(device=pred_shape.device, dtype=torch.float32).reshape(-1, 2)
        values = values.to(device=pred_shape.device, dtype=torch.float32).reshape(-1, 3)
        classes = classes.to(device=pred_shape.device, dtype=torch.long).reshape(-1)
        if not (len(centers) == len(values) == len(classes)):
            raise ValueError("shape source centers, values, and classes must have equal lengths")
        size_weights = (torch.ones(len(centers), device=pred_shape.device) if source_weights_list is None
                        else source_weights_list[batch_idx].to(device=pred_shape.device, dtype=torch.float32).reshape(-1))
        if len(size_weights) != len(centers):
            raise ValueError("shape source weights and centers must have equal lengths")
        source_size_weights.append(size_weights)
        source_centers.append(centers)
        source_values.append(values)
        source_classes.append(classes)
        source_batch.append(torch.full((len(centers),), batch_idx, device=pred_shape.device, dtype=torch.long))

    if not source_centers:
        return pred_shape.sum() * 0.0
    centers = torch.cat(source_centers, dim=0)
    values = torch.cat(source_values, dim=0)
    classes = torch.cat(source_classes, dim=0)
    batch_indices = torch.cat(source_batch, dim=0)
    size_weights = torch.cat(source_size_weights, dim=0)
    valid_sources = (
        torch.isfinite(centers).all(dim=1)
        & torch.isfinite(values).all(dim=1)
        & (centers[:, 0] >= 0.0)
        & (centers[:, 0] < float(w))
        & (centers[:, 1] >= 0.0)
        & (centers[:, 1] < float(h))
        & (values[:, 0] > 0.0)
        & (values[:, 1] > 0.0)
        & torch.isfinite(size_weights) & (size_weights > 0)
    )
    centers = centers[valid_sources]
    values = values[valid_sources]
    classes = classes[valid_sources]
    batch_indices = batch_indices[valid_sources]

    radius = center_size // 2
    offsets_y, offsets_x = torch.meshgrid(
        torch.arange(-radius, radius + 1, device=pred_shape.device),
        torch.arange(-radius, radius + 1, device=pred_shape.device),
        indexing="ij",
    )
    offsets_x = offsets_x.reshape(1, -1)
    offsets_y = offsets_y.reshape(1, -1)
    rounded = centers.round().to(dtype=torch.long)
    rounded[:, 0].clamp_(0, w - 1)
    rounded[:, 1].clamp_(0, h - 1)
    sample_x = rounded[:, 0:1] + offsets_x
    sample_y = rounded[:, 1:2] + offsets_y
    valid_points = (sample_x >= 0) & (sample_x < w) & (sample_y >= 0) & (sample_y < h)
    sample_x = sample_x.clamp(0, w - 1)
    sample_y = sample_y.clamp(0, h - 1)
    pred_hwc = pred_shape.permute(0, 2, 3, 1)
    sampled_pred = pred_hwc[batch_indices[:, None], sample_y, sample_x]
    sampled_target = values[:, None, :].expand_as(sampled_pred)
    point_loss = shape_regression_loss_map(
        sampled_pred.reshape(-1, sampled_pred.shape[-1], 1),
        sampled_target.reshape(-1, sampled_target.shape[-1], 1),
        angle_weight=angle_weight,
        geometry_loss=geometry_loss,
    ).reshape(sampled_pred.shape[:2])
    valid_float = valid_points.to(dtype=point_loss.dtype)
    per_source = (point_loss * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1.0)
    source_weight = size_weights[valid_sources].to(dtype=per_source.dtype)
    source_weight = torch.where(
        classes == 2,
        source_weight * float(max(0.0, center_only_factor)),
        source_weight,
    )
    return (per_source * source_weight).sum() / source_weight.sum().clamp_min(1.0)


def dense_losses(
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    weights: LossWeights,
    device: torch.device,
    center_radius_px: float,
    debug_timer: Optional[Callable[[str], None]] = None,
) -> Dict[str, Tensor]:
    heatmap = outputs["confidence"].shape[1] == 1 and "offset" in outputs
    confidence_loss_mode = str(getattr(weights, "confidence_loss_mode", "ordinal_legacy")).lower()
    cumulative_weight = float(weights.confidence_cumulative_weight)
    if not math.isfinite(cumulative_weight) or cumulative_weight < 0.0:
        raise ValueError("confidence_cumulative_weight must be finite and nonnegative")
    if cumulative_weight and (heatmap or confidence_loss_mode not in HARD_CE_CONFIDENCE_MODES):
        raise ValueError("confidence_cumulative_weight requires the ordinal ce_hard confidence loss")
    if heatmap:
        from sam_backbone.heatmap import dense_losses as heatmap_losses
        return heatmap_losses(outputs,batch,weights)
    conf_target = batch["confidence"].to(device=device, dtype=torch.long)  # type: ignore[union-attr]
    conf_weight = batch.get("confidence_weight")
    if conf_weight is not None:
        # confidence_weight is the single source of truth: clean apertures keep
        # full weight, bright/strict-center-only sources can contribute with a
        # low weight, and ordinary ignore/background remain unconstrained.
        conf_weight = conf_weight.to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
    else:
        clean_mask = batch.get("clean_mask")
        conf_weight = (
            clean_mask.to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            if clean_mask is not None
            else None
        )
    if debug_timer is not None:
        debug_timer("dense.prepare_targets")

    if float(weights.segmentation_outer_weight) <= 0.0 or "seg_logits" not in outputs:
        seg_loss = outputs["confidence"].sum() * 0.0
    else:
        seg_target = (batch["seg"].to(device=device, dtype=torch.long) > 0).long()  # type: ignore[union-attr]
        seg_loss_weight = batch.get("seg_loss_weight")
        if seg_loss_weight is not None:
            seg_loss_weight = seg_loss_weight.to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
        seg_logits = _binary_segmentation_logits(outputs["seg_logits"])
        seg_stride = max(1, int(weights.segmentation_loss_stride))
        if seg_stride > 1:
            seg_logits = F.avg_pool2d(seg_logits, kernel_size=seg_stride, stride=seg_stride)
            seg_target = F.max_pool2d(
                seg_target.unsqueeze(1).to(dtype=torch.float32),
                kernel_size=seg_stride,
                stride=seg_stride,
            ).squeeze(1).to(dtype=torch.long)
            if seg_loss_weight is not None:
                seg_loss_weight = F.max_pool2d(
                    seg_loss_weight.unsqueeze(1),
                    kernel_size=seg_stride,
                    stride=seg_stride,
                ).squeeze(1)
        seg_weight = torch.tensor(weights.segmentation_binary[:2], device=device, dtype=torch.float32)
        per_pixel_seg = F.cross_entropy(seg_logits, seg_target, weight=seg_weight, reduction="none")
        if seg_loss_weight is not None:
            seg_loss_weight = seg_loss_weight.clamp_min(0.0)
            if bool((seg_loss_weight > 0).any()):
                seg_loss = (per_pixel_seg * seg_loss_weight).sum() / seg_loss_weight.sum().clamp_min(1.0)
            else:
                seg_loss = per_pixel_seg.sum() * 0.0
        else:
            seg_loss = per_pixel_seg.mean()
    if debug_timer is not None:
        debug_timer("dense.seg")
    conf_components = {}
    if float(weights.confidence_outer_weight) <= 0.0:
        conf_loss = outputs["confidence"].sum() * 0.0
    else:
        if confidence_loss_mode in {"ordinal", "ordinal_legacy", "cellect"}:
            conf_loss = ordinal_confidence_loss(
                outputs["confidence"],
                conf_target,
                pos_weight=weights.confidence_pos_weight,
                weight=conf_weight,
            )
        elif confidence_loss_mode in HARD_CE_CONFIDENCE_MODES:
            ce, cumulative = _hard_ce_confidence_terms(
                outputs["confidence"],
                conf_target,
                class_weights=weights.confidence_ce_weights,
                weight=conf_weight,
                include_cumulative=bool(cumulative_weight),
            )
            conf_loss = ce
            if cumulative is not None:
                conf_loss = ce + cumulative_weight * cumulative
                conf_components = {"confidence_ce": ce, "confidence_cumulative": cumulative}
        else:
            raise ValueError(
                "confidence_loss_mode must be one of ordinal_legacy or ce_hard, "
                f"got {weights.confidence_loss_mode!r}"
            )
    if debug_timer is not None:
        debug_timer("dense.confidence")
    if float(weights.shape_outer_weight) <= 0.0:
        shape_loss = outputs["shape"].sum() * 0.0
    else:
        shape_loss_mode = str(weights.shape_loss_mode).lower()
        if shape_loss_mode == "source_center":
            shape_loss = source_center_shape_loss(
                outputs["shape"],
                batch["shape_source_centers"],  # type: ignore[arg-type]
                batch["shape_source_values"],  # type: ignore[arg-type]
                batch["shape_source_classes"],  # type: ignore[arg-type]
                source_weights_list=batch.get("shape_source_weights"),
                center_size=int(weights.shape_center_size),
                center_only_factor=float(weights.center_only_shape_factor),
                angle_weight=float(weights.shape_angle_weight),
                geometry_loss=str(weights.shape_geometry_loss),
            )
        elif shape_loss_mode == "dense_pixel":
            shape_target = batch["shape"].to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            shape_weight = batch["shape_weight"].to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
            pseudo_mask = batch.get("pseudo_mask")
            pseudo_bool = (
                pseudo_mask.to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
                if pseudo_mask is not None
                else None
            )
            ignore_mask = batch.get("ignore_mask")
            if ignore_mask is not None:
                ignore_bool = ignore_mask.to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
                if pseudo_bool is not None:
                    ignore_bool = ignore_bool & ~pseudo_bool
                shape_weight = shape_weight * (~ignore_bool).to(dtype=torch.float32)
            center_only_mask = batch.get("center_only_mask")
            if center_only_mask is not None:
                center_only_bool = center_only_mask.to(device=device, dtype=torch.bool)  # type: ignore[union-attr]
                if pseudo_bool is not None:
                    center_only_bool = center_only_bool & ~pseudo_bool
                center_only_factor = shape_weight.new_tensor(float(weights.center_only_shape_factor)).clamp(0.0, 1.0)
                shape_weight = torch.where(center_only_bool, shape_weight * center_only_factor, shape_weight)
            per_pixel_shape = shape_regression_loss_map(
                outputs["shape"],
                shape_target,
                angle_weight=weights.shape_angle_weight,
                geometry_loss=str(weights.shape_geometry_loss),
            )
            if bool((shape_weight > 0).any()):
                shape_loss = (per_pixel_shape * shape_weight).sum() / shape_weight.sum().clamp_min(1.0)
            else:
                shape_loss = per_pixel_shape.mean() * 0.0
        else:
            raise ValueError(f"shape_loss_mode must be source_center or dense_pixel, got {weights.shape_loss_mode!r}")
    if debug_timer is not None:
        debug_timer("dense.shape")
    if weights.center_position > 0.0:
        center_loss = center_localization_loss(outputs, batch["centers"], radius_px=center_radius_px)
    else:
        center_loss = torch.tensor(0.0, device=device)
    if debug_timer is not None:
        debug_timer("dense.center")
    if float(weights.small_shape_loss_weight) > 0.0:
        small_shape_loss = small_shape_ordinal_suppression_loss(
            outputs,
            batch,
            device=device,
            area_min=float(weights.small_shape_area_min),
            area_tau=float(weights.small_shape_area_tau),
            ordinal_threshold=float(weights.small_shape_ordinal_threshold),
            scope=str(weights.small_shape_scope),
        )
    else:
        small_shape_loss = outputs["confidence"].sum() * 0.0
    if debug_timer is not None:
        debug_timer("dense.small_shape")
    total = (
        weights.segmentation_outer_weight * seg_loss
        + weights.confidence_outer_weight * conf_loss
        + weights.shape_outer_weight * shape_loss
        + weights.center_position * center_loss
        + weights.small_shape_loss_weight * small_shape_loss
    )
    if debug_timer is not None:
        debug_timer("dense.total_combine")
    return {
        "total": total,
        "seg": seg_loss,
        "confidence": conf_loss,
        **conf_components,
        "shape": shape_loss,
        "center": center_loss,
        "small_shape": small_shape_loss,
    }


def dense_losses_any(
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    weights: LossWeights,
    device: torch.device,
    center_radius_px: float,
    debug_timer: Optional[Callable[[str], None]] = None,
) -> Dict[str, Tensor]:
    """Dense loss for both fused BCHW outputs and per-band B,C,CHW outputs."""

    per_band = outputs["confidence"].ndim == 5
    if not per_band:
        return dense_losses(
            outputs,
            batch,
            weights=weights,
            device=device,
            center_radius_px=center_radius_px,
            debug_timer=debug_timer,
        )

    flat_outputs = _flatten_per_band_outputs(outputs)
    flat_batch = {
        "confidence": batch["band_confidence"].reshape(-1, *batch["band_confidence"].shape[2:]),  # type: ignore[union-attr]
        "shape": batch["band_shape"].reshape(-1, *batch["band_shape"].shape[2:]),  # type: ignore[union-attr]
        "shape_weight": batch["band_shape_weight"].reshape(-1, *batch["band_shape_weight"].shape[2:]),  # type: ignore[union-attr]
        "clean_mask": batch["band_clean_mask"].reshape(-1, *batch["band_clean_mask"].shape[2:]),  # type: ignore[union-attr]
        "confidence_weight": batch["band_confidence_weight"].reshape(
            -1, *batch["band_confidence_weight"].shape[2:]
        ),  # type: ignore[union-attr]
        "ignore_mask": batch["band_ignore_mask"].reshape(-1, *batch["band_ignore_mask"].shape[2:]),  # type: ignore[union-attr]
        "center_only_mask": batch["band_center_only_mask"].reshape(
            -1, *batch["band_center_only_mask"].shape[2:]
        ),  # type: ignore[union-attr]
        "pseudo_mask": batch["band_pseudo_mask"].reshape(-1, *batch["band_pseudo_mask"].shape[2:]),  # type: ignore[union-attr]
        "centers": _flatten_band_centers(batch["band_centers"]),  # type: ignore[arg-type]
        "shape_source_centers": _flatten_band_centers(batch["band_shape_source_centers"]),  # type: ignore[arg-type]
        "shape_source_values": _flatten_band_centers(batch["band_shape_source_values"]),  # type: ignore[arg-type]
        "shape_source_classes": _flatten_band_centers(batch["band_shape_source_classes"]),  # type: ignore[arg-type]
    }
    if "band_shape_source_weights" in batch:
        flat_batch["shape_source_weights"] = _flatten_band_centers(batch["band_shape_source_weights"])
    if 'offset' in outputs:
        n,b=outputs['confidence'].shape[:2]
        flat_batch.update(
            ids=_flatten_band_centers(batch['band_ids']),
            strict_centers=_flatten_band_centers(batch['band_strict_center_only_centers']),
            strict_ids=_flatten_band_centers(batch['band_strict_center_only_ids']),
            shape_source_ids=_flatten_band_centers(batch['band_shape_source_ids']),
            pu=batch['band_pu_class_mask'].reshape(-1,*batch['band_pu_class_mask'].shape[2:]),
            valid=batch['band_valid_mask'].reshape(-1,*batch['band_valid_mask'].shape[2:]),
            image=batch['image'].reshape(n*b,-1,*batch['image'].shape[-2:]),
            proposal_metadata=[meta for meta in batch.get('proposal_metadata',[{} for _ in range(n)]) for _ in range(b)],
            band_names=[names[j] for names in batch['band_names'] for j in range(b)])
    if "seg_logits" in outputs:
        flat_batch["seg"] = batch["band_seg"].reshape(-1, *batch["band_seg"].shape[2:])  # type: ignore[union-attr]
        flat_batch["seg_loss_weight"] = batch["band_seg_loss_weight"].reshape(
            -1, *batch["band_seg_loss_weight"].shape[2:]
        )  # type: ignore[union-attr]
    losses = dense_losses(
        flat_outputs,
        flat_batch,
        weights=weights,
        device=device,
        center_radius_px=center_radius_px,
        debug_timer=debug_timer,
    )
    style_logit = outputs.get("style_logit")
    if style_logit is None or float(weights.style_router_loss_weight) <= 0.0:
        style_router_loss = outputs["confidence"].sum() * 0.0
    else:
        processing_ids = batch.get("processing_id")
        if processing_ids is None:
            processing_ids = torch.tensor(
                [1 if str(source).lower() == "denoised" else 0 for source in batch.get("dataset_source", [])],
                device=style_logit.device,
                dtype=torch.float32,
            )
        else:
            processing_ids = torch.as_tensor(processing_ids, device=style_logit.device, dtype=torch.float32)
        per_sample = F.binary_cross_entropy_with_logits(
            style_logit.float().reshape(-1),
            processing_ids.reshape(-1),
            reduction="none",
        )
        positive = processing_ids.reshape(-1) > 0.5
        if bool(positive.any()) and bool((~positive).any()):
            style_router_loss = 0.5 * per_sample[positive].mean() + 0.5 * per_sample[~positive].mean()
        else:
            style_router_loss = per_sample.mean()
    losses["style_router"] = style_router_loss
    losses["total"] = losses["total"] + float(weights.style_router_loss_weight) * style_router_loss
    if debug_timer is not None:
        debug_timer("dense.style_router")
    return losses


def center_localization_loss(outputs: Dict[str, Tensor], centers_list: Sequence[Tensor], *, radius_px: float) -> Tensor:
    """Differentiable center-position loss on the top confidence channel.

    The astronomy data has one 2D catalog center shared by all input bands. This
    differs from CELLECT microscopy, where the center is a point in 3D space. For
    each catalog center we take a local window on the highest confidence channel,
    compute a soft-argmax position, and penalize the offset normalized by the
    astrometric matching tolerance, by default 0.5 arcsec / 0.168 arcsec per px.
    """

    conf = outputs["confidence"][:, -1]
    h, w = conf.shape[-2:]
    radius = max(float(radius_px), 1e-6)
    window = max(1, int(math.ceil(radius)))
    losses: List[Tensor] = []
    for b, centers in enumerate(centers_list):
        if centers.numel() == 0:
            continue
        centers_f = centers.to(device=conf.device, dtype=conf.dtype)
        for center in centers_f:
            cx, cy = center[0], center[1]
            xi = int(round(float(cx.detach().cpu())))
            yi = int(round(float(cy.detach().cpu())))
            x0, x1 = max(0, xi - window), min(w, xi + window + 1)
            y0, y1 = max(0, yi - window), min(h, yi + window + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            patch = conf[b, y0:y1, x0:x1]
            prob = F.softmax(patch.reshape(-1), dim=0)
            xs = torch.arange(x0, x1, device=conf.device, dtype=conf.dtype)
            ys = torch.arange(y0, y1, device=conf.device, dtype=conf.dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            pred_x = (prob * xx.reshape(-1)).sum()
            pred_y = (prob * yy.reshape(-1)).sum()
            pred_xy = torch.stack((pred_x, pred_y)) / radius
            target_xy = torch.stack((cx, cy)) / radius
            losses.append(F.smooth_l1_loss(pred_xy, target_xy, reduction="sum"))
    if not losses:
        return conf.sum() * 0.0
    return torch.stack(losses).mean()


def _sample_multiband_sources(
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
) -> List[List[Dict[str, Tensor]]]:
    """Sample per-source features for every item and band.

    Returns a nested list [batch][band] with ``xy``, ``ids``, ``features`` and
    ``shape`` tensors.  This is the training-time bridge from dense UNet maps to
    CELLECT-style EX/EN candidate classification.
    """

    emb = outputs["embedding"]
    shape = outputs["shape"]
    if emb.ndim != 5:
        raise ValueError("multiband source sampling requires outputs with shape [B,C,...]")
    nested_centers: Sequence[Sequence[Tensor]] = batch["band_centers"]  # type: ignore[assignment]
    nested_ids: Sequence[Sequence[Tensor]] = batch["band_ids"]  # type: ignore[assignment]
    sampled: List[List[Dict[str, Tensor]]] = []
    for b in range(emb.shape[0]):
        per_band: List[Dict[str, Tensor]] = []
        for band in range(emb.shape[1]):
            centers = nested_centers[b][band].to(device=emb.device, dtype=torch.float32)
            ids = nested_ids[b][band].to(device=emb.device, dtype=torch.long)
            per_band.append(
                {
                    "xy": centers,
                    "ids": ids,
                    "features": _sample_map_at_centers(emb[b, band], centers),
                    "shape": _sample_map_at_centers(shape[b, band], centers),
                }
            )
        sampled.append(per_band)
    return sampled


def _resolve_band_index(bands: Sequence[str], name: str) -> int:
    """Resolve full band names like HSC-I and short names like I."""

    query = str(name).strip()
    if not query:
        raise ValueError("empty band name")
    for idx, band in enumerate(bands):
        if str(band) == query:
            return idx
    query_upper = query.upper()
    for idx, band in enumerate(bands):
        band_upper = str(band).upper()
        if band_upper == query_upper or band_upper.split("-")[-1] == query_upper:
            return idx
    raise ValueError(f"band {name!r} is not in configured bands {list(bands)}")


def parse_ex_band_pairs(
    bands: Sequence[str],
    *,
    core_band: str,
    pair_specs: Optional[Sequence[str]] = None,
) -> Tuple[Tuple[int, int], ...]:
    """Build directed EX training pairs.

    Default EX pairs are adjacent bands in both directions.  Explicit specs use
    ``src:dst`` or ``src->dst``; ``all`` restores every directed cross-band
    pair and ``core`` uses the legacy core-band-to-all pattern.
    """

    if len(bands) <= 1:
        return tuple()
    specs = [part.strip() for item in (pair_specs or ()) for part in str(item).split(",") if part.strip()]
    if any(spec.lower() == "all" for spec in specs):
        return tuple((src, dst) for src in range(len(bands)) for dst in range(len(bands)) if src != dst)
    if any(spec.lower() == "core" for spec in specs):
        core_idx = _resolve_band_index(bands, core_band)
        return tuple((core_idx, dst) for dst in range(len(bands)) if dst != core_idx)
    pairs: List[Tuple[int, int]] = []
    if specs:
        for spec in specs:
            if "->" in spec:
                src_name, dst_name = spec.split("->", 1)
            elif ":" in spec:
                src_name, dst_name = spec.split(":", 1)
            else:
                raise ValueError(f"EX band pair {spec!r} must use src:dst or src->dst")
            src = _resolve_band_index(bands, src_name)
            dst = _resolve_band_index(bands, dst_name)
            if src == dst:
                raise ValueError(f"EX band pair {spec!r} links a band to itself")
            pair = (src, dst)
            if pair not in pairs:
                pairs.append(pair)
        return tuple(pairs)

    for src in range(len(bands) - 1):
        pairs.append((src, src + 1))
        pairs.append((src + 1, src))
    return tuple(pairs)


def embedding_triplet_loss(
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    loss_fn: HardTripletLoss,
    max_sources_per_group: int = 0,
    negative_scope: str = "tile",
) -> Tensor:
    def _loss_with_optional_source_filter(features: Tensor, labels: Tensor, groups: Tensor) -> Tensor:
        if max_sources_per_group > 0:
            features, labels, groups = _filter_triplet_sources(
                features,
                labels,
                groups,
                max_sources_per_group=max_sources_per_group,
            )
            if features.shape[0] == 0:
                return outputs["embedding"].sum() * 0.0
        if negative_scope == "tile":
            loss_groups: Optional[Tensor] = groups
        elif negative_scope == "batch":
            loss_groups = None
        else:
            raise ValueError(f"unknown triplet negative scope: {negative_scope}")
        return loss_fn(features, labels, groups=loss_groups)

    if outputs["embedding"].ndim == 5:
        sampled = _sample_multiband_sources(outputs, batch)
        features: List[Tensor] = []
        labels: List[Tensor] = []
        groups: List[Tensor] = []
        for batch_idx, per_item in enumerate(sampled):
            for band in per_item:
                if band["features"].numel() == 0:
                    continue
                features.append(band["features"])
                labels.append(band["ids"])
                groups.append(torch.full((band["ids"].shape[0],), batch_idx, dtype=torch.long, device=band["ids"].device))
        if not features:
            return outputs["embedding"].sum() * 0.0
        return _loss_with_optional_source_filter(
            torch.cat(features, dim=0),
            torch.cat(labels, dim=0),
            torch.cat(groups, dim=0),
        )

    features, batch_ids = _sample_embeddings_at_centers(outputs, batch["centers"])  # type: ignore[arg-type]
    labels_list = [ids.to(device=features.device, dtype=torch.long) for ids in batch["ids"]]  # type: ignore[index]
    if not labels_list:
        return outputs["embedding"].sum() * 0.0
    labels = torch.cat(labels_list, dim=0)
    if labels.shape[0] != features.shape[0]:
        return outputs["embedding"].sum() * 0.0
    return _loss_with_optional_source_filter(features, labels, batch_ids)


def _filter_triplet_sources(
    features: Tensor,
    labels: Tensor,
    groups: Tensor,
    *,
    max_sources_per_group: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Limit triplet mining to a random subset of source IDs per image/group.

    The expensive part of hard triplet mining is the all-pairs ``cdist``.  This
    sampler keeps at most ``max_sources_per_group`` unique positive labels inside
    each group, while retaining every feature row for the selected labels.  For
    multi-band data that means G/R/I embeddings of the same source remain
    together, so cross-band positive pairs are not accidentally split.
    """

    if features.shape[0] == 0 or max_sources_per_group <= 0:
        return features, labels, groups
    labels = labels.long()
    groups = groups.long()
    keep = torch.zeros(labels.shape[0], dtype=torch.bool, device=labels.device)
    valid = labels > 0
    all_labels, all_counts = torch.unique(labels[valid], return_counts=True) if bool(valid.any()) else (labels[:0], labels[:0])
    repeated_labels = all_labels[all_counts > 1]
    for group in torch.unique(groups):
        in_group = valid & (groups == group)
        if not bool(in_group.any()):
            continue
        unique_labels = torch.unique(labels[in_group])
        limit = int(max_sources_per_group)
        if unique_labels.numel() > limit:
            priority = unique_labels[torch.isin(unique_labels, repeated_labels)]
            other = unique_labels[~torch.isin(unique_labels, repeated_labels)]
            if priority.numel() >= limit:
                order = torch.randperm(priority.numel(), device=labels.device)[:limit]
                unique_labels = priority[order]
            else:
                take_other = limit - int(priority.numel())
                if other.numel() > take_other:
                    other = other[torch.randperm(other.numel(), device=labels.device)[:take_other]]
                unique_labels = torch.cat([priority, other], dim=0)
        keep |= in_group & torch.isin(labels, unique_labels)
    return features[keep], labels[keep], groups[keep]


@torch.no_grad()
def generate_pu_pseudo_labels(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    output_path: Path,
    band_names: Sequence[str],
    score_percentile_start: float = 99.0,
    score_percentile_end: float = 60.0,
    min_center_distance_px: float = 3.0,
    clean_iou_threshold: float = 0.33,
    axis_ratio_min: float = 0.1,
    nms_radius: int = 1,
    confidence_score: str = "cellect",
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    ellipse_sigma: float = 1.0,
    max_pseudo_per_record_band: int = 512,
    show_progress: bool = True,
) -> Dict[str, object]:
    """Run detection and write high-confidence PU self-training pseudo labels.

    Candidates are thresholded by a percentile schedule from p99 to p60,
    are required to be farther than ``min_center_distance_px`` from existing
    clean/center_only centers, have IoU < ``clean_iou_threshold`` with the clean
    mask, and have ``minor / major > axis_ratio_min``.
    """

    model.eval()
    epoch_number = int(epoch) + 1
    progress = 0.0 if total_epochs <= 1 else min(max(float(epoch) / float(total_epochs - 1), 0.0), 1.0)
    percentile = float(score_percentile_start) + (float(score_percentile_end) - float(score_percentile_start)) * progress
    percentile = float(np.clip(percentile, 0.0, 100.0))
    raw_items: List[Dict[str, object]] = []
    all_scores: List[float] = []

    for batch in tqdm(loader, desc="pu-pseudo-detect", leave=False, disable=not show_progress):
        images = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)  # type: ignore[union-attr]
        outputs = model_forward_with_batch_context(model, images, batch)
        if outputs["seg_logits"].ndim == 5:
            flat_outputs = _flatten_per_band_outputs(outputs)
            detection_items = detect_centers_with_scores(
                flat_outputs,
                threshold=-float("inf"),
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
            )
            batch_size = int(outputs["seg_logits"].shape[0])
            band_count = int(outputs["seg_logits"].shape[1])
            flat_shape = flat_outputs["shape"].detach().cpu()
            for flat_idx, item in enumerate(detection_items):
                rec_idx = flat_idx // band_count
                band_idx = flat_idx % band_count
                if rec_idx >= batch_size:
                    continue
                record_name = str(batch["name"][rec_idx])  # type: ignore[index]
                clean_mask = batch["band_clean_mask"][rec_idx][band_idx].detach().cpu().numpy().astype(bool)  # type: ignore[index]
                clean_label_map, clean_label_areas = _connected_components_bool(clean_mask)
                existing_centers = _centers_from_confidence_target(batch["band_confidence"][rec_idx][band_idx])  # type: ignore[index]
                h, w = clean_mask.shape
                xy = np.asarray(item["xy"], dtype=np.float32)
                score = np.asarray(item["score"], dtype=np.float32)
                for cand_idx, (center_xy, score_value) in enumerate(zip(xy, score)):
                    x, y = float(center_xy[0]), float(center_xy[1])
                    xi, yi = int(round(x)), int(round(y))
                    if xi < 0 or yi < 0 or xi >= w or yi >= h:
                        continue
                    major = float(flat_shape[flat_idx, 0, yi, xi]) if flat_shape.shape[1] >= 1 else 1.5
                    minor = float(flat_shape[flat_idx, 1, yi, xi]) if flat_shape.shape[1] >= 2 else major
                    theta = float(flat_shape[flat_idx, 2, yi, xi]) if flat_shape.shape[1] >= 3 else 0.0
                    axis_ratio = min(abs(minor), abs(major)) / max(abs(minor), abs(major), 1e-6)
                    if not np.isfinite(axis_ratio) or axis_ratio <= float(axis_ratio_min):
                        continue
                    min_dist = _min_distance_to_points(center_xy, existing_centers)
                    if min_dist <= float(min_center_distance_px):
                        continue
                    pred_mask = _ellipse_mask_np((h, w), x, y, major, minor, theta, ellipse_sigma=ellipse_sigma)
                    pred_area = int(pred_mask.sum())
                    if pred_area <= 0:
                        continue
                    clean_iou = _max_iou_with_labeled_mask(pred_mask, clean_label_map, clean_label_areas)
                    if clean_iou >= float(clean_iou_threshold):
                        continue
                    item_dict = {
                        "record": record_name,
                        "band": str(band_names[band_idx]) if band_idx < len(band_names) else f"band{band_idx}",
                        "band_index": int(band_idx),
                        "x": x,
                        "y": y,
                        "score": float(score_value),
                        "major": major,
                        "minor": minor,
                        "theta": theta,
                        "axis_ratio": float(axis_ratio),
                        "min_existing_center_distance_px": min_dist,
                        "clean_iou": clean_iou,
                        "source": "pu_self_training",
                        "epoch": epoch_number,
                    }
                    raw_items.append(item_dict)
                    all_scores.append(float(score_value))
        else:
            detection_items = detect_centers_with_scores(
                outputs,
                threshold=-float("inf"),
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
            )
            shape_cpu = outputs["shape"].detach().cpu()
            for rec_idx, item in enumerate(detection_items):
                record_name = str(batch["name"][rec_idx])  # type: ignore[index]
                clean_mask = batch["clean_mask"][rec_idx].detach().cpu().numpy().astype(bool)  # type: ignore[index]
                clean_label_map, clean_label_areas = _connected_components_bool(clean_mask)
                existing_centers = _centers_from_confidence_target(batch["confidence"][rec_idx])  # type: ignore[index]
                h, w = clean_mask.shape
                xy = np.asarray(item["xy"], dtype=np.float32)
                score = np.asarray(item["score"], dtype=np.float32)
                for center_xy, score_value in zip(xy, score):
                    x, y = float(center_xy[0]), float(center_xy[1])
                    xi, yi = int(round(x)), int(round(y))
                    if xi < 0 or yi < 0 or xi >= w or yi >= h:
                        continue
                    major = float(shape_cpu[rec_idx, 0, yi, xi]) if shape_cpu.shape[1] >= 1 else 1.5
                    minor = float(shape_cpu[rec_idx, 1, yi, xi]) if shape_cpu.shape[1] >= 2 else major
                    theta = float(shape_cpu[rec_idx, 2, yi, xi]) if shape_cpu.shape[1] >= 3 else 0.0
                    axis_ratio = min(abs(minor), abs(major)) / max(abs(minor), abs(major), 1e-6)
                    if not np.isfinite(axis_ratio) or axis_ratio <= float(axis_ratio_min):
                        continue
                    min_dist = _min_distance_to_points(center_xy, existing_centers)
                    if min_dist <= float(min_center_distance_px):
                        continue
                    pred_mask = _ellipse_mask_np((h, w), x, y, major, minor, theta, ellipse_sigma=ellipse_sigma)
                    pred_area = int(pred_mask.sum())
                    if pred_area <= 0:
                        continue
                    clean_iou = _max_iou_with_labeled_mask(pred_mask, clean_label_map, clean_label_areas)
                    if clean_iou >= float(clean_iou_threshold):
                        continue
                    item_dict = {
                        "record": record_name,
                        "band": "__primary__",
                        "band_index": -1,
                        "x": x,
                        "y": y,
                        "score": float(score_value),
                        "major": major,
                        "minor": minor,
                        "theta": theta,
                        "axis_ratio": float(axis_ratio),
                        "min_existing_center_distance_px": min_dist,
                        "clean_iou": clean_iou,
                        "source": "pu_self_training",
                        "epoch": epoch_number,
                    }
                    raw_items.append(item_dict)
                    all_scores.append(float(score_value))

    score_threshold = float(np.percentile(np.asarray(all_scores, dtype=np.float32), percentile)) if all_scores else float("inf")
    by_record: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    kept = 0
    counts_by_record_band: Dict[Tuple[str, str], int] = {}
    for item in sorted(raw_items, key=lambda row: float(row["score"]), reverse=True):
        if float(item["score"]) < score_threshold:
            continue
        key = (str(item["record"]), str(item["band"]))
        count = counts_by_record_band.get(key, 0)
        if count >= int(max_pseudo_per_record_band):
            continue
        counts_by_record_band[key] = count + 1
        record_bucket = by_record.setdefault(str(item["record"]), {})
        band_bucket = record_bucket.setdefault(str(item["band"]), [])
        band_bucket.append(item)
        kept += 1

    payload = {
        "version": 1,
        "epoch": epoch_number,
        "percentile": percentile,
        "score_threshold": score_threshold,
        "raw_candidates": len(raw_items),
        "kept": kept,
        "filters": {
            "min_center_distance_px": float(min_center_distance_px),
            "clean_iou_threshold": float(clean_iou_threshold),
            "axis_ratio_min": float(axis_ratio_min),
            "ellipse_sigma": float(ellipse_sigma),
        },
        "bands": [str(band) for band in band_names],
        "by_record": by_record,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {
        "path": str(output_path),
        "epoch": epoch_number,
        "percentile": percentile,
        "score_threshold": score_threshold,
        "raw_candidates": len(raw_items),
        "kept": kept,
    }


def match_points(pred_xy: np.ndarray, gt_xy: np.ndarray, radius: float) -> Tuple[int, int, int]:
    matched_pred, matched_gt = match_point_indices(pred_xy, gt_xy, radius)
    tp = len(matched_pred)
    fp = len(pred_xy) - tp
    fn = len(gt_xy) - tp
    return tp, fp, fn


def match_point_indices(pred_xy: np.ndarray, gt_xy: np.ndarray, radius: float) -> Tuple[set[int], set[int]]:
    if pred_xy.size == 0:
        return set(), set()
    if gt_xy.size == 0:
        return set(), set()
    dist = np.sqrt(((pred_xy[:, None, :] - gt_xy[None, :, :]) ** 2).sum(axis=2))
    pairs = []
    for i in range(dist.shape[0]):
        j = int(np.argmin(dist[i]))
        if dist[i, j] <= radius:
            pairs.append((float(dist[i, j]), i, j))
    pairs.sort()
    used_pred = set()
    used_gt = set()
    for _d, i, j in pairs:
        if i in used_pred or j in used_gt:
            continue
        used_pred.add(i)
        used_gt.add(j)
    return used_pred, used_gt


def match_clean_and_ordinary_ignore(
    pred_xy: np.ndarray,
    clean_gt_xy: np.ndarray,
    ordinary_ignore_xy: np.ndarray,
    radius: float,
    *,
    clean_region_masks: Sequence[Optional[Tensor]] = (),
) -> Dict[str, int]:
    clean_pred, clean_gt = match_point_indices(pred_xy, clean_gt_xy, radius)
    unmatched_indices = [idx for idx in range(len(pred_xy)) if idx not in clean_pred]
    if unmatched_indices:
        unmatched_pred = pred_xy[np.asarray(unmatched_indices, dtype=np.int64)]
    else:
        unmatched_pred = np.zeros((0, 2), dtype=np.float32)
    ordinary_pred_rel, ordinary_gt = match_point_indices(unmatched_pred, ordinary_ignore_xy, radius)
    ordinary_pred = {unmatched_indices[idx] for idx in ordinary_pred_rel}
    clean_tp = len(clean_pred)
    ordinary_tp = len(ordinary_pred)
    unmatched_after_all = [
        idx for idx in range(len(pred_xy))
        if idx not in clean_pred and idx not in ordinary_pred
    ]
    if unmatched_after_all:
        unmatched_after_all_xy = pred_xy[np.asarray(unmatched_after_all, dtype=np.int64)]
    else:
        unmatched_after_all_xy = np.zeros((0, 2), dtype=np.float32)
    clean_region_fp = _count_points_in_masks(unmatched_after_all_xy, clean_region_masks)
    return {
        "tp": clean_tp,
        "fp": int(len(pred_xy) - clean_tp - ordinary_tp),
        "clean_region_fp": int(clean_region_fp),
        "fn": int(len(clean_gt_xy) - len(clean_gt)),
        "ordinary_ignore_tp": ordinary_tp,
        "ordinary_ignore_fn": int(len(ordinary_ignore_xy) - len(ordinary_gt)),
        "ordinary_ignore_total": int(len(ordinary_ignore_xy)),
    }


def _update_detection_totals(
    totals: Dict[str, object],
    base_model: nn.Module,
    outputs: Dict[str, Tensor],
    batch: Dict[str, object],
    *,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool,
    debug_ordinal_expectation: bool,
    center_refinement: str,
    center_refinement_radius: int,
    match_radius: float,
    use_en_postprocess: bool,
    en_candidate_count: int,
    en_threshold: float,
    use_ex_link_postprocess: bool,
    ex_link_threshold: float,
    ex_band_pairs: Optional[Sequence[Tuple[int, int]]],
    band_names: Sequence[str],
    detection_linking: bool = False,
    collect_candidate_stats: bool = False,
    ignore_mask_during_detection: bool = True,
) -> None:
    per_band_outputs = outputs["confidence"].ndim == 5
    band_count = int(outputs["confidence"].shape[1]) if per_band_outputs else 0
    def _empty_center_list(n: int) -> List[Tensor]:
        return [outputs["confidence"].new_zeros((0, 2), dtype=torch.float32).cpu() for _ in range(n)]

    def _merge_center_lists(*lists: Sequence[Tensor]) -> List[Tensor]:
        max_len = max((len(items) for items in lists), default=0)
        merged: List[Tensor] = []
        for idx in range(max_len):
            pieces = [items[idx].reshape(-1, 2).cpu() for items in lists if idx < len(items) and items[idx].numel()]
            if not pieces:
                merged.append(outputs["confidence"].new_zeros((0, 2), dtype=torch.float32).cpu())
                continue
            centers = torch.cat(pieces, dim=0).to(dtype=torch.float32)
            merged.append(torch.unique(centers, dim=0))
        return merged

    candidate_debug: Dict[str, object] = {}

    if use_en_postprocess and hasattr(base_model, "EN"):
        if bool(collect_candidate_stats):
            candidate_outputs = _flatten_per_band_outputs(outputs) if per_band_outputs else outputs
            _, _, candidate_debug = _compute_detection_peak_maps(
                candidate_outputs,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
            )
        pred_list = detect_centers_with_en(
            base_model,
            outputs,
            threshold=threshold,
            nms_radius=nms_radius,
            confidence_score=confidence_score,
            use_ordinal_expectation=use_ordinal_expectation,
            debug_ordinal_expectation=debug_ordinal_expectation,
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
            match_radius=match_radius,
            candidate_count=en_candidate_count,
            en_threshold=en_threshold,
        )
        gt_list = _flatten_band_centers(batch["band_centers"]) if per_band_outputs else batch["centers"]  # type: ignore[arg-type]
        band_indices = [idx % band_count for idx in range(len(pred_list))] if band_count else [None for _ in pred_list]
        clean_masks = (
            _flatten_band_masks(batch["band_clean_mask"])  # type: ignore[arg-type]
            if per_band_outputs and "band_clean_mask" in batch
            else ([item for item in batch["clean_mask"]] if "clean_mask" in batch else [None for _ in pred_list])  # type: ignore[index]
        )
        background_masks = (
            _flatten_band_masks(batch["band_background_mask"])  # type: ignore[arg-type]
            if per_band_outputs and "band_background_mask" in batch
            else ([item for item in batch["background_mask"]] if "background_mask" in batch else [None for _ in pred_list])  # type: ignore[index]
        )
        ordinary_base = (
            _flatten_band_centers(batch["band_ignore_centers"])  # type: ignore[arg-type]
            if per_band_outputs and "band_ignore_centers" in batch
            else (batch["ignore_centers"] if "ignore_centers" in batch else _empty_center_list(len(pred_list)))  # type: ignore[assignment]
        )
        strict_ignore_list = (
            _flatten_band_centers(batch["band_strict_ignore_centers"])  # type: ignore[arg-type]
            if per_band_outputs and "band_strict_ignore_centers" in batch
            else (batch["strict_ignore_centers"] if "strict_ignore_centers" in batch else _empty_center_list(len(pred_list)))  # type: ignore[assignment]
        )
        ordinary_ignore_list = _merge_center_lists(ordinary_base, strict_ignore_list)
    elif per_band_outputs:
        flat_outputs = _flatten_per_band_outputs(outputs)
        if bool(collect_candidate_stats):
            _, _, candidate_debug = _compute_detection_peak_maps(
                flat_outputs,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
            )
        pred_list = detect_centers(
            flat_outputs,
            threshold=threshold,
            nms_radius=nms_radius,
            confidence_score=confidence_score,
            use_ordinal_expectation=use_ordinal_expectation,
            debug_ordinal_expectation=debug_ordinal_expectation,
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
        )
        gt_list = _flatten_band_centers(batch["band_centers"])  # type: ignore[arg-type]
        band_indices = [idx % band_count for idx in range(len(pred_list))]
        clean_masks = (
            _flatten_band_masks(batch["band_clean_mask"])  # type: ignore[arg-type]
            if "band_clean_mask" in batch
            else [None for _ in pred_list]
        )
        background_masks = (
            _flatten_band_masks(batch["band_background_mask"])  # type: ignore[arg-type]
            if "band_background_mask" in batch
            else [None for _ in pred_list]
        )
        ordinary_base = (
            _flatten_band_centers(batch["band_ignore_centers"])  # type: ignore[arg-type]
            if "band_ignore_centers" in batch
            else _empty_center_list(len(pred_list))
        )
        strict_ignore_list = (
            _flatten_band_centers(batch["band_strict_ignore_centers"])  # type: ignore[arg-type]
            if "band_strict_ignore_centers" in batch
            else _empty_center_list(len(pred_list))
        )
        ordinary_ignore_list = _merge_center_lists(ordinary_base, strict_ignore_list)
    else:
        if bool(collect_candidate_stats):
            _, _, candidate_debug = _compute_detection_peak_maps(
                outputs,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
            )
        pred_list = detect_centers(
            outputs,
            threshold=threshold,
            nms_radius=nms_radius,
            confidence_score=confidence_score,
            use_ordinal_expectation=use_ordinal_expectation,
            debug_ordinal_expectation=debug_ordinal_expectation,
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
        )
        gt_list = batch["centers"]  # type: ignore[assignment]
        band_indices = [None for _ in pred_list]
        clean_masks = [item for item in batch["clean_mask"]] if "clean_mask" in batch else [None for _ in pred_list]  # type: ignore[index]
        background_masks = (
            [item for item in batch["background_mask"]] if "background_mask" in batch else [None for _ in pred_list]  # type: ignore[index]
        )
        ordinary_base = batch["ignore_centers"] if "ignore_centers" in batch else _empty_center_list(len(pred_list))  # type: ignore[assignment]
        strict_ignore_list = batch["strict_ignore_centers"] if "strict_ignore_centers" in batch else _empty_center_list(len(pred_list))  # type: ignore[assignment]
        ordinary_ignore_list = _merge_center_lists(ordinary_base, strict_ignore_list)

    per_band_counts = totals["per_band_counts"]
    assert isinstance(per_band_counts, dict)
    candidate_stats_total = totals.get("candidate_stats") if bool(collect_candidate_stats) else None
    candidate_center_score = candidate_debug.get("center_score")
    candidate_argmax_channel = candidate_debug.get("argmax_channel")
    candidate_spatial_localmax = candidate_debug.get("spatial_localmax")
    candidate_seed = candidate_debug.get("seed_candidates")
    candidate_foreground_gate = candidate_debug.get("foreground_gate")
    candidate_threshold_pass = candidate_debug.get("threshold_pass")
    candidate_final = candidate_debug.get("final_peaks")
    candidate_top_channel = candidate_debug.get("top_channel_argmax")
    candidate_foreground_gate_active = bool(candidate_debug.get("foreground_gate_active", False))
    candidate_effective_threshold = float(candidate_debug.get("effective_threshold", threshold))
    if (
        isinstance(candidate_stats_total, dict)
        and isinstance(candidate_center_score, Tensor)
        and isinstance(candidate_argmax_channel, Tensor)
        and isinstance(candidate_spatial_localmax, Tensor)
        and isinstance(candidate_seed, Tensor)
        and isinstance(candidate_foreground_gate, Tensor)
        and isinstance(candidate_threshold_pass, Tensor)
        and isinstance(candidate_final, Tensor)
    ):
        for map_idx, band_idx in enumerate(band_indices):
            top_channel_map = candidate_top_channel[map_idx] if isinstance(candidate_top_channel, Tensor) else None
            _update_candidate_stats_bucket(
                candidate_stats_total,
                center_score=candidate_center_score[map_idx],
                argmax_channel=candidate_argmax_channel[map_idx],
                top_channel_argmax=top_channel_map,
                spatial_localmax=candidate_spatial_localmax[map_idx],
                seed_candidates=candidate_seed[map_idx],
                foreground_gate=candidate_foreground_gate[map_idx],
                threshold_pass=candidate_threshold_pass[map_idx],
                final_peaks=candidate_final[map_idx],
                foreground_gate_active=candidate_foreground_gate_active,
                threshold=candidate_effective_threshold,
            )
            if bool(collect_candidate_stats) and band_idx is not None and band_names:
                band_name = sample_band_name(batch, map_idx // max(band_count, 1), int(band_idx), band_names)
                band_bucket = per_band_counts.setdefault(
                    band_name,
                    {
                        "tp": 0,
                        "fp": 0,
                        "clean_region_fp": 0,
                        "fn": 0,
                        "ordinary_ignore_tp": 0,
                        "ordinary_ignore_fn": 0,
                        "ordinary_ignore_total": 0,
                        "strict_ignored_pred": 0,
                        **({"candidate_stats": _init_candidate_stats_bucket()} if bool(collect_candidate_stats) else {}),
                    },
                )
                assert isinstance(band_bucket, dict)
                band_candidate_stats = band_bucket.get("candidate_stats")
                if isinstance(band_candidate_stats, dict):
                    _update_candidate_stats_bucket(
                        band_candidate_stats,
                        center_score=candidate_center_score[map_idx],
                        argmax_channel=candidate_argmax_channel[map_idx],
                        top_channel_argmax=top_channel_map,
                        spatial_localmax=candidate_spatial_localmax[map_idx],
                        seed_candidates=candidate_seed[map_idx],
                        foreground_gate=candidate_foreground_gate[map_idx],
                        threshold_pass=candidate_threshold_pass[map_idx],
                        final_peaks=candidate_final[map_idx],
                        foreground_gate_active=candidate_foreground_gate_active,
                        threshold=candidate_effective_threshold,
                    )
    for map_idx, (pred_xy, gt_xy, band_idx, clean_mask, background_mask, ordinary_ignore_xy) in enumerate(zip(
        pred_list, gt_list, band_indices, clean_masks, background_masks, ordinary_ignore_list
    )):
        pred_xy = valid_predictions(pred_xy, batch, map_idx // max(band_count, 1), int(band_idx or 0))
        totals["samples"] = int(totals.get("samples", 0)) + 1
        strict_ignored = 0
        clean_gt_np = gt_xy.numpy().astype(np.float32)
        ordinary_np = ordinary_ignore_xy.numpy().astype(np.float32)
        counts_now = match_clean_and_ordinary_ignore(
            pred_xy,
            clean_gt_np,
            ordinary_np,
            match_radius,
            clean_region_masks=(clean_mask, background_mask),
        )
        totals["tp"] = int(totals["tp"]) + int(counts_now["tp"])
        totals["fp"] = int(totals["fp"]) + int(counts_now["fp"])
        totals["clean_region_fp"] = int(totals["clean_region_fp"]) + int(counts_now["clean_region_fp"])
        totals["fn"] = int(totals["fn"]) + int(counts_now["fn"])
        totals["ordinary_ignore_tp"] = int(totals["ordinary_ignore_tp"]) + int(counts_now["ordinary_ignore_tp"])
        totals["ordinary_ignore_fn"] = int(totals["ordinary_ignore_fn"]) + int(counts_now["ordinary_ignore_fn"])
        totals["ordinary_ignore_total"] = int(totals["ordinary_ignore_total"]) + int(counts_now["ordinary_ignore_total"])
        totals["strict_ignored_pred"] = int(totals["strict_ignored_pred"]) + int(strict_ignored)
        if band_idx is not None and band_names:
            band_name = sample_band_name(batch, map_idx // max(band_count, 1), int(band_idx), band_names)
            counts = per_band_counts.setdefault(
                band_name,
                {
                    "tp": 0,
                    "fp": 0,
                    "clean_region_fp": 0,
                    "fn": 0,
                    "ordinary_ignore_tp": 0,
                    "ordinary_ignore_fn": 0,
                    "ordinary_ignore_total": 0,
                    "strict_ignored_pred": 0,
                    "candidate_stats": _init_candidate_stats_bucket(),
                },
            )
            assert isinstance(counts, dict)
            counts["samples"] = int(counts.get("samples", 0)) + 1
            counts["tp"] = int(counts.get("tp", 0)) + int(counts_now["tp"])
            counts["fp"] = int(counts.get("fp", 0)) + int(counts_now["fp"])
            counts["clean_region_fp"] = int(counts.get("clean_region_fp", 0)) + int(counts_now["clean_region_fp"])
            counts["fn"] = int(counts.get("fn", 0)) + int(counts_now["fn"])
            counts["ordinary_ignore_tp"] = int(counts.get("ordinary_ignore_tp", 0)) + int(counts_now["ordinary_ignore_tp"])
            counts["ordinary_ignore_fn"] = int(counts.get("ordinary_ignore_fn", 0)) + int(counts_now["ordinary_ignore_fn"])
            counts["ordinary_ignore_total"] = int(counts.get("ordinary_ignore_total", 0)) + int(counts_now["ordinary_ignore_total"])
            counts["strict_ignored_pred"] = int(counts.get("strict_ignored_pred", 0)) + int(strict_ignored)

    linking_active = bool(detection_linking and per_band_outputs and band_count > 1)
    totals["linking_enabled"] = bool(totals.get("linking_enabled", False) or linking_active)
    ex_link_active = bool(linking_active and use_ex_link_postprocess and hasattr(base_model, "EX"))
    if linking_active and not ex_link_active:
        nested_band_centers: Sequence[Sequence[Tensor]] = batch["band_centers"]  # type: ignore[assignment]
        nested_band_ids: Sequence[Sequence[Tensor]] = batch["band_ids"]  # type: ignore[assignment]
        merged_centers_list: Sequence[Tensor] = batch["centers"]  # type: ignore[assignment]
        merged_ids_list: Sequence[Tensor] = batch["ids"]  # type: ignore[assignment]
        nested_band_rejected_ids: Optional[Sequence[Sequence[Tensor]]] = batch.get("band_rejected_ids")  # type: ignore[assignment,union-attr]
        link_metrics_total = totals["link_metrics_total"]
        assert isinstance(link_metrics_total, dict)
        for item_idx in range(int(outputs["confidence"].shape[0])):
            item_pred_by_band = [
                pred_list[item_idx * band_count + band_idx]
                for band_idx in range(band_count)
            ]
            components = build_adjacent_mutual_link_components(
                item_pred_by_band,
                match_radius=match_radius,
                band_names=band_names,
            )
            item_metrics = _evaluate_link_components(
                components,
                nested_band_centers[item_idx],
                nested_band_ids[item_idx],
                match_radius=match_radius,
                band_names=band_names,
                merged_centers=merged_centers_list[item_idx],
                merged_ids=merged_ids_list[item_idx],
                band_rejected_ids=(
                    nested_band_rejected_ids[item_idx] if nested_band_rejected_ids is not None else None
                ),
            )
            _accumulate_link_metrics(link_metrics_total, item_metrics)

    if ex_link_active:
        linked_pred_list, components_all = detect_centers_with_ex_link(
            base_model,
            outputs,
            threshold=threshold,
            nms_radius=nms_radius,
            confidence_score=confidence_score,
            use_ordinal_expectation=use_ordinal_expectation,
            debug_ordinal_expectation=debug_ordinal_expectation,
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
            match_radius=match_radius,
            candidate_count=en_candidate_count,
            ex_threshold=ex_link_threshold,
            use_en_postprocess=use_en_postprocess,
            en_threshold=en_threshold,
            band_pairs=ex_band_pairs,
        )
        linked_gt_list = batch["centers"]  # type: ignore[assignment]
        for pred_xy, gt_xy in zip(linked_pred_list, linked_gt_list):
            t, f, n = match_points(pred_xy, gt_xy.numpy().astype(np.float32), match_radius)
            totals["linked_tp"] = int(totals["linked_tp"]) + int(t)
            totals["linked_fp"] = int(totals["linked_fp"]) + int(f)
            totals["linked_fn"] = int(totals["linked_fn"]) + int(n)

        nested_band_centers: Sequence[Sequence[Tensor]] = batch["band_centers"]  # type: ignore[assignment]
        nested_band_ids: Sequence[Sequence[Tensor]] = batch["band_ids"]  # type: ignore[assignment]
        merged_centers_list: Sequence[Tensor] = batch["centers"]  # type: ignore[assignment]
        merged_ids_list: Sequence[Tensor] = batch["ids"]  # type: ignore[assignment]
        nested_band_rejected_ids: Optional[Sequence[Sequence[Tensor]]] = batch.get("band_rejected_ids")  # type: ignore[assignment,union-attr]
        link_metrics_total = totals["link_metrics_total"]
        assert isinstance(link_metrics_total, dict)
        for item_idx, components in enumerate(components_all):
            item_metrics = _evaluate_link_components(
                components,
                nested_band_centers[item_idx],
                nested_band_ids[item_idx],
                match_radius=match_radius,
                band_names=band_names,
                merged_centers=merged_centers_list[item_idx],
                merged_ids=merged_ids_list[item_idx],
                band_rejected_ids=(
                    nested_band_rejected_ids[item_idx] if nested_band_rejected_ids is not None else None
                ),
            )
            _accumulate_link_metrics(link_metrics_total, item_metrics)


@watch_training_hangs
def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    *,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    weights: LossWeights,
    triplet_loss_fn: HardTripletLoss,
    triplet_enabled: bool,
    ex_enabled: bool,
    en_enabled: bool,
    matcher_candidate_count: int,
    matcher_max_anchors_per_band: int,
    triplet_max_sources_per_group: int,
    triplet_negative_scope: str,
    ex_band_pairs: Optional[Sequence[Tuple[int, int]]],
    center_radius_px: float,
    epoch_index: int = 0,
    threshold: float = 2.0,
    nms_radius: int = 1,
    confidence_score: str = "cellect",
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    center_refinement: str = "integer",
    center_refinement_radius: int = 1,
    ellipse_sigma: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
    scheduler_step: Optional[Callable[[], None]] = None,
    global_step_start: int = 0,
    global_step_scale: int = 1,
    iteration_log_interval: int = 0,
    iteration_log_fn: Optional[Callable[[Dict[str, float], int], None]] = None,
    debug_batch_start: int = -1,
    debug_batch_end: int = -1,
    debug_batch_all_ranks: bool = False,
    distributed: bool = False,
    show_progress: bool = True,
    freeze_sam_proposal: bool = False,
    freeze_sam_encoder: bool = False,
    mask_loss_interval: int = 1,
    mask_loss_interval_scale: bool = True,
    gradient_debugger=None,
    adam_state_logger=None,
    prediction_recorder=None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    base_model = unwrap_model(model)
    sums: Dict[str, float] = {
        "total": 0.0,
        "seg": 0.0,
        "confidence": 0.0,
        "shape": 0.0,
        "center": 0.0,
        "offset": 0.0,
        "small_shape": 0.0,
        "style_router": 0.0,
        "triplet": 0.0,
        "ex_class": 0.0,
        "en_class": 0.0,
        "mask": 0.0,
        "mask_gt": 0.0,
        "mask_pred": 0.0,
        "mask_dice": 0.0,
        "mask_bce": 0.0,
        "mask_centroid": 0.0,
        "mask_moment": 0.0,
        "mask_outside": 0.0,
        "mask_area": 0.0,
        "mask_max_area": 0.0,
        "mask_pred_iou": 0.0,
        "mask_stability": 0.0,
        "mask_prompts": 0.0,
        "mask_gt_prompts": 0.0,
        "mask_pred_prompts": 0.0,
        "mask_supervised_prompts": 0.0,
        "mask_active": 0.0,
        "mask_weight_scale": 0.0,
    }
    confidence_components = _active_confidence_components(weights)
    confidence_is_pure_ce = _confidence_is_pure_ce(weights)
    sums.update({key: 0.0 for key in confidence_components})
    sums.update({key: 0. for key in GROUP_STAT_KEYS})
    scalar_metric_keys = tuple(key for key in sums
                               if key not in GROUP_STAT_KEYS and key not in ("mask_active", "mask_weight_scale"))
    # Keep the original weighted metrics, but don't fence CUDA once per scalar
    # (or even once per batch when iteration logging is disabled).
    metric_sums = torch.zeros(len(scalar_metric_keys) + len(GROUP_STAT_KEYS), device=device, dtype=torch.float64)
    count = 0
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    debug_start = int(debug_batch_start)
    debug_end = int(debug_batch_end) if int(debug_batch_end) >= 0 else debug_start
    debug_enabled = debug_start >= 0
    watchdog = getattr(gradient_debugger, 'watchdog', None)

    def _sync_debug(active: bool) -> None:
        if active and device.type == "cuda":
            torch.cuda.synchronize(device)

    def _mem_debug() -> str:
        if device.type != "cuda":
            return ""
        allocated = torch.cuda.memory_allocated(device) / (1024.0**3)
        reserved = torch.cuda.memory_reserved(device) / (1024.0**3)
        peak = torch.cuda.max_memory_allocated(device) / (1024.0**3)
        return f" mem_alloc={allocated:.2f}GiB mem_reserved={reserved:.2f}GiB mem_peak={peak:.2f}GiB"

    def _phase_debug(active: bool, label: str, seconds: float) -> None:
        if watchdog is not None:
            watchdog.mark('after_' + label)
        if active:
            print(
                f"[debug-batch][rank={rank}] epoch={epoch_index} batch={batch_idx} "
                f"{label}={float(seconds):.4f}s{_mem_debug()}",
                flush=True,
            )

    def _make_debug_timer(active: bool) -> Optional[Callable[[str], None]]:
        if not active:
            return None
        last_time = [time.perf_counter()]

        def _timer(label: str) -> None:
            _sync_debug(True)
            now = time.perf_counter()
            _phase_debug(True, label, now - last_time[0])
            last_time[0] = now

        return _timer

    def _batch_debug_summary(batch_obj: Dict[str, object]) -> str:
        names = batch_obj.get("name", [])
        tiles = batch_obj.get("tile_name", [])
        x0 = batch_obj.get("x0", [])
        y0 = batch_obj.get("y0", [])
        parts: List[str] = []
        if isinstance(names, Sequence):
            parts.append(f"names={list(names)}")
        if isinstance(tiles, Sequence):
            parts.append(f"tiles={list(tiles)}")
        if isinstance(x0, Sequence) and isinstance(y0, Sequence):
            parts.append(f"xy0={list(zip(list(x0), list(y0)))}")
        band_centers = batch_obj.get("band_centers")
        if isinstance(band_centers, Sequence):
            counts: List[List[int]] = []
            for item in band_centers:
                if isinstance(item, Sequence):
                    counts.append([int(getattr(centers, "shape", [0])[0]) for centers in item])
            parts.append(f"gt_band_counts={counts}")
        return " ".join(parts)

    data_wait_start = time.perf_counter()
    prompt_ratio = prompt_pred_ratio(epoch_index, weights)
    effective_mask_outer_weight = mask_outer_weight_for_epoch(epoch_index, weights)
    mask_interval = max(1, int(mask_loss_interval))

    def _zero_mask_loss_dict(anchor: Tensor) -> Dict[str, Tensor]:
        zero = anchor.sum() * 0.0
        keys = (
            "total",
            "dice",
            "bce",
            "centroid",
            "moment",
            "outside",
            "area",
            "max_area",
            "pred_iou",
            "stability",
            "prompts",
            "gt_total",
            "pred_total",
            "gt_prompts",
            "pred_prompts",
            "supervised_prompts",
        )
        return {key: zero for key in keys} | {"group_stats": anchor.new_zeros(len(GROUP_STAT_KEYS), dtype=torch.float64)}

    dense_loss = partial(dense_losses_any, weights=weights, device=device, center_radius_px=center_radius_px)
    mask_loss = partial(
        sam_prompt_mask_losses, weights=weights, device=device, epoch_index=epoch_index,
        threshold=threshold, nms_radius=nms_radius, confidence_score=confidence_score,
        use_ordinal_expectation=use_ordinal_expectation, debug_ordinal_expectation=debug_ordinal_expectation,
        center_refinement=center_refinement, center_refinement_radius=center_refinement_radius,
        ellipse_sigma=ellipse_sigma, detect_centers_fn=detect_centers_tensors,
    )
    triplet_loss = partial(embedding_triplet_loss, loss_fn=triplet_loss_fn,
                           max_sources_per_group=triplet_max_sources_per_group, negative_scope=triplet_negative_scope)
    matcher_loss = partial(vectorized_matcher_classification_loss, candidate_count=matcher_candidate_count,
                           offset_scale=center_radius_px, max_anchors_per_band=matcher_max_anchors_per_band)
    ex_loss = partial(matcher_loss, mode="ex", band_pairs=ex_band_pairs)
    en_loss = partial(matcher_loss, mode="en")
    step_scale = max(1, int(global_step_scale))
    progress = tqdm(
        total=len(loader) * step_scale,
        desc="train" if training else "eval",
        leave=False,
        disable=not show_progress,
        unit="global-batch",
    )
    if training and prediction_recorder is not None:
        prediction_recorder.maybe_capture(base_model, epoch=epoch_index, batch_step=0,
            optimizer_step=int(global_step_start)//step_scale, iteration=int(global_step_start),
            device=device, amp_dtype=amp_dtype, forward_fn=model_forward_with_batch_context)
    for batch_idx, batch in enumerate(loader):
        if watchdog is not None:
            watchdog.mark('data_received', epoch=int(epoch_index), batch=int(batch_idx),
                          names=[str(n) for n in batch.get('name', [])][:4])
        optimizer_step = int(global_step_start) // step_scale + int(batch_idx) + 1
        current_step = int(global_step_start) + (int(batch_idx) + 1) * step_scale
        debug_this_batch = debug_enabled and debug_start <= int(batch_idx) <= debug_end
        debug_print = debug_this_batch and (bool(debug_batch_all_ranks) or rank == 0)
        t_after_data = time.perf_counter()
        if debug_this_batch and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        if debug_print:
            print(
                f"[debug-batch][rank={rank}] epoch={epoch_index} batch={batch_idx} "
                f"data_wait={t_after_data - data_wait_start:.4f}s {_batch_debug_summary(batch)}",
                flush=True,
            )

        def _mask_loss_timing(label: str, start: float, stats: Dict[str, float]) -> float:
            _sync_debug(debug_this_batch)
            now = time.perf_counter()
            stat_text = ""
            if stats:
                stat_text = " " + " ".join(f"{key}={float(value):.4g}" for key, value in sorted(stats.items()))
            print(
                f"[debug-mask-loss][rank={rank}] epoch={epoch_index} batch={batch_idx} "
                f"{label}={now - start:.4f}s{stat_text}{_mem_debug()}",
                flush=True,
            )
            return now

        if optimizer is not None and show_progress:
            head_group = next(
                (group for group in optimizer.param_groups if str(group.get("name", "")) == "head"),
                optimizer.param_groups[0],
            )
            progress.set_postfix(head_lr=f"{float(head_group['lr']) / 1e-4:.3g}*1e-4", refresh=False)
        t0 = time.perf_counter()
        image = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
        _sync_debug(debug_this_batch)
        t_transfer = time.perf_counter()
        _phase_debug(debug_print, "h2d", t_transfer - t0)
        with _autocast_context(device, amp_dtype):
            outputs = model_forward_with_batch_context(model, image, batch)
            _sync_debug(debug_this_batch)
            t_forward = time.perf_counter()
            _phase_debug(debug_print, "forward", t_forward - t_transfer)
            losses = dense_loss(outputs, batch, debug_timer=_make_debug_timer(debug_print))
            _sync_debug(debug_this_batch)
            t_dense_loss = time.perf_counter()
            _phase_debug(debug_print, "dense_loss", t_dense_loss - t_forward)
            total = losses["total"]
            mask_active = (
                (not training)
                or mask_interval <= 1
                or ((optimizer_step - 1) % mask_interval == 0)
            )
            if training and float(effective_mask_outer_weight) <= 0.0:
                mask_active = False
            mask_weight_scale = float(mask_interval) if training and mask_active and mask_interval > 1 and bool(mask_loss_interval_scale) else 1.0
            if mask_active:
                mask_losses = mask_loss(base_model, outputs, batch,
                                        debug_timing=_mask_loss_timing if debug_print else None)
            else:
                mask_losses = _zero_mask_loss_dict(outputs["confidence"])
            _sync_debug(debug_this_batch)
            t_mask_loss = time.perf_counter()
            _phase_debug(debug_print, "mask_loss", t_mask_loss - t_dense_loss)
            total = total + float(effective_mask_outer_weight) * float(mask_weight_scale) * mask_losses["total"]
            if training and "embedding" in outputs:
                # Keep the embedding branch visible to DDP when triplet/EX/EN losses are disabled.
                total = total + outputs["embedding"].sum() * 0.0

            extra_debug_timer = _make_debug_timer(debug_print)
            triplet = total.new_tensor(0.0)
            if triplet_enabled:
                triplet = triplet_loss(outputs, batch)
                total = total + weights.triplet_outer_weight * triplet
            if extra_debug_timer is not None:
                extra_debug_timer("extra.triplet")

            ex_class = total.new_tensor(0.0)
            if ex_enabled and hasattr(base_model, "EX") and image.shape[1] > 1:
                ex_class = ex_loss(base_model.EX, outputs, batch)
                total = total + weights.matcher_outer_weight * ex_class
            if extra_debug_timer is not None:
                extra_debug_timer("extra.ex_class")

            en_class = total.new_tensor(0.0)
            if en_enabled and hasattr(base_model, "EN"):
                en_class = en_loss(base_model.EN, outputs, batch)
                total = total + weights.matcher_outer_weight * en_class
            if extra_debug_timer is not None:
                extra_debug_timer("extra.en_class")

        _sync_debug(debug_this_batch)
        t_extra_loss = time.perf_counter()
        _phase_debug(debug_print, "extra_loss", t_extra_loss - t_mask_loss)
        if training:
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            if freeze_sam_proposal:
                clear_sam_proposal_grads(base_model)
            if freeze_sam_encoder:
                clear_sam_encoder_grads(base_model)
            if not mask_active:
                clear_sam_mask_grads(base_model)
            _sync_debug(debug_this_batch)
            t_backward = time.perf_counter()
            _phase_debug(debug_print, "backward", t_backward - t_extra_loss)
            optimizer.step()
            if adam_state_logger is not None:
                adam_state_logger.maybe_log(base_model, optimizer,
                    optimizer_step=optimizer_step, iteration=current_step,
                    epoch=epoch_index, mask_active=mask_active)
            if scheduler_step is not None:
                scheduler_step()
            if gradient_debugger is not None and optimizer_step % gradient_debugger.interval == 0:
                if watchdog is not None:
                    watchdog.mark('gradient_probe')
                probe_losses = partial(
                    gradient_probe_losses, forward=model_forward_with_batch_context,
                    autocast=partial(_autocast_context, device, amp_dtype), device=device, weights=weights,
                    dense_loss=dense_loss, mask_loss=mask_loss, triplet_loss=triplet_loss if triplet_enabled else None,
                    ex_loss=ex_loss if ex_enabled else None, en_loss=en_loss if en_enabled else None,
                    mask_active=mask_active, mask_weight=effective_mask_outer_weight, interval_scale=mask_weight_scale,
                )
                frozen = (('decoder.',) if freeze_sam_proposal else ()) + (('encoder.',) if freeze_sam_encoder else ())
                gradient_debugger.maybe_probe(base_model,optimizer,optimizer_step=optimizer_step,
                    iteration=current_step,epoch=epoch_index,device=device,loss_fn=probe_losses,
                    frozen_prefixes=frozen)
            if prediction_recorder is not None:
                prediction_recorder.maybe_capture(base_model, epoch=epoch_index, batch_step=batch_idx+1,
                    optimizer_step=optimizer_step, iteration=current_step, device=device,
                    amp_dtype=amp_dtype, forward_fn=model_forward_with_batch_context)
            _sync_debug(debug_this_batch)
            t_step = time.perf_counter()
            _phase_debug(debug_print, "step", t_step - t_backward)
        else:
            t_backward = t_extra_loss
            t_step = t_extra_loss

        batch_size = int(image.shape[0])
        count += batch_size
        scalars = {key: losses[key] for key in ("seg", "confidence", "shape", "center", "small_shape", "style_router")}
        scalars.update({key: losses[key] for key in confidence_components})
        scalars.update(total=total, triplet=triplet, ex_class=ex_class, en_class=en_class,
                       offset=losses["offset"] if "offset" in losses else total.new_zeros(()),
                       mask=mask_losses["total"], mask_gt=mask_losses["gt_total"], mask_pred=mask_losses["pred_total"])
        for key in scalar_metric_keys:
            if key not in scalars:
                scalars[key] = mask_losses[key.removeprefix("mask_")]
        scalar_values = torch.stack([scalars[key].detach() for key in scalar_metric_keys]).to(torch.float64)
        n_scalar = len(scalar_metric_keys)
        metric_sums[:n_scalar].add_(scalar_values, alpha=batch_size)
        metric_sums[n_scalar:n_scalar + len(GROUP_STAT_KEYS)].add_(mask_losses["group_stats"].detach())
        sums["mask_active"] += float(mask_active) * batch_size
        sums["mask_weight_scale"] += float(mask_weight_scale) * batch_size
        should_log_iteration = (
            training
            and iteration_log_fn is not None
            and int(iteration_log_interval) > 0
            and (optimizer_step % int(iteration_log_interval) == 0)
        )
        if should_log_iteration:
            local_scalars = dict(zip(scalar_metric_keys, scalar_values.cpu().tolist()))
            group_stats = dict(zip(GROUP_STAT_KEYS, mask_losses["group_stats"].detach().cpu().tolist()))
            local_metrics = {
                "loss/total": local_scalars["total"],
            }
            if float(weights.confidence_outer_weight) > 0.0:
                local_metrics["loss/confidence"] = local_scalars["confidence"]
                for key in confidence_components:
                    local_metrics[f"loss/{key}"] = local_scalars[key]
                if confidence_is_pure_ce:
                    local_metrics["loss/confidence_ce"] = local_scalars["confidence"]
            if float(weights.segmentation_outer_weight) > 0.0:
                local_metrics["loss/seg"] = local_scalars["seg"]
            if float(weights.shape_outer_weight) > 0.0:
                local_metrics["loss/shape"] = local_scalars["shape"]
            if float(weights.center_position) > 0.0:
                local_metrics["loss/center"] = local_scalars["center"]
            if 'offset' in outputs and weights.offset_loss_weight>0:
                local_metrics['loss/offset'] = local_scalars["offset"]
            if float(weights.small_shape_loss_weight) > 0.0:
                local_metrics["loss/small_shape"] = local_scalars["small_shape"]
            if float(weights.style_router_loss_weight) > 0.0:
                local_metrics["loss/style_router"] = local_scalars["style_router"]
                style_alpha = outputs.get("style_alpha")
                if style_alpha is not None:
                    local_metrics["style/alpha_mean"] = float(style_alpha.detach().float().mean())
            if triplet_enabled and float(weights.triplet_outer_weight) > 0.0:
                local_metrics["loss/triplet"] = local_scalars["triplet"]
            if ex_enabled and float(weights.matcher_outer_weight) > 0.0:
                local_metrics["loss/ex_class"] = local_scalars["ex_class"]
            if en_enabled and float(weights.matcher_outer_weight) > 0.0:
                local_metrics["loss/en_class"] = local_scalars["en_class"]
            active_mask_keys = active_mask_loss_keys(weights)
            local_metrics["loss/mask_outer_weight_effective"] = float(effective_mask_outer_weight)
            if float(effective_mask_outer_weight) > 0.0 and active_mask_keys:
                local_metrics["loss/mask"] = local_scalars["mask"]
                local_metrics["loss/mask_weighted"] = float((float(effective_mask_outer_weight) * mask_losses["total"]).detach())
                local_metrics["loss/mask_gt"] = local_scalars["mask_gt"]
                local_metrics["loss/mask_pred"] = local_scalars["mask_pred"]
                for key in active_mask_keys:
                    local_metrics[f"loss/mask_{key}"] = local_scalars[f"mask_{key}"]
                for key in ("mask_prompts", "mask_gt_prompts", "mask_pred_prompts", "mask_supervised_prompts"):
                    local_metrics[f"loss/{key}"] = local_scalars[key]
                local_metrics["loss/mask_active"] = float(mask_active)
                local_metrics["loss/mask_weight_scale"] = float(mask_weight_scale)
                local_metrics.update(group_stats)
            if distributed and dist.is_available() and dist.is_initialized():
                metric_keys = list(local_metrics.keys())
                packed = torch.tensor(
                    [local_metrics[key] if key in GROUP_STAT_KEYS else local_metrics[key] * float(batch_size) for key in metric_keys] + [float(batch_size)],
                    device=device,
                    dtype=torch.float64,
                )
                dist.all_reduce(packed, op=dist.ReduceOp.SUM)
                *values, denom = packed.cpu().tolist()
                denom = denom if denom > 0.0 else 1.0
                local_metrics = {
                    key: value if key in GROUP_STAT_KEYS else value / denom
                    for key, value in zip(metric_keys, values)
                }
            if any(key in local_metrics for key in GROUP_STAT_KEYS):
                grouped = finish_group_metrics({key: local_metrics.pop(key) for key in GROUP_STAT_KEYS}, weights)
                local_metrics.update({f"loss/{key}": value for key, value in grouped.items()})
            if optimizer is not None:
                for group_idx, group in enumerate(optimizer.param_groups):
                    name = str(group.get("name", group_idx))
                    local_metrics[f"lr/{name}"] = float(group["lr"])
                local_metrics["lr"] = float(optimizer.param_groups[0]["lr"])
            local_metrics["prompt/predicted_ratio"] = float(prompt_ratio)
            local_metrics["prompt/gt_ratio"] = float(1.0 - prompt_ratio)
            local_metrics["proposal/frozen"] = float(bool(freeze_sam_proposal))
            local_metrics["proposal/confidence_loss_weight"] = float(weights.confidence_outer_weight)
            local_metrics["proposal/shape_loss_weight"] = float(weights.shape_outer_weight)
            local_metrics["proposal/center_loss_weight"] = float(weights.center_position)
            local_metrics["epoch"] = float(epoch_index)
            local_metrics["iteration"] = float(current_step)
            iteration_log_fn(local_metrics, current_step)
        if watchdog is not None:
            watchdog.mark('before_progress_update')
        progress.update(step_scale)
        _sync_debug(debug_this_batch)
        t_done = time.perf_counter()
        if debug_print:
            print(
                f"[debug-batch][rank={rank}] epoch={epoch_index} batch={batch_idx} "
                f"h2d={t_transfer - t0:.4f}s forward={t_forward - t_transfer:.4f}s "
                f"dense_loss={t_dense_loss - t_forward:.4f}s mask_loss={t_mask_loss - t_dense_loss:.4f}s "
                f"extra_loss={t_extra_loss - t_mask_loss:.4f}s backward={t_backward - t_extra_loss:.4f}s "
                f"step={t_step - t_backward:.4f}s post={t_done - t_step:.4f}s total_iter={t_done - t_after_data:.4f}s "
                f"loss={float(total.detach()):.6g} mask={float(mask_losses['total'].detach()):.6g} "
                f"mask_prompts={float(mask_losses['prompts'].detach()):.1f} "
                f"mask_active={float(mask_active):.0f} mask_scale={float(mask_weight_scale):.3g}{_mem_debug()}",
                flush=True,
            )
        data_wait_start = time.perf_counter()
        if watchdog is not None:
            watchdog.mark('waiting_for_next_batch', next_batch=int(batch_idx)+1)
    progress.close()
    trailing = metric_sums.new_tensor([sums["mask_active"], sums["mask_weight_scale"], count])
    packed = torch.cat((metric_sums, trailing))
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
    *values, count = packed.cpu().tolist()
    sums = dict(zip((*scalar_metric_keys, *GROUP_STAT_KEYS, "mask_active", "mask_weight_scale"), values))
    if confidence_is_pure_ce:
        sums["confidence_ce"] = sums["confidence"]
    return finish_group_metrics({key: val if key in GROUP_STAT_KEYS else val / max(count, 1)
                                 for key, val in sums.items()}, weights)


@torch.no_grad()
def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    weights: LossWeights,
    triplet_loss_fn: HardTripletLoss,
    triplet_enabled: bool,
    ex_enabled: bool,
    en_enabled: bool,
    matcher_candidate_count: int,
    matcher_max_anchors_per_band: int,
    triplet_max_sources_per_group: int,
    triplet_negative_scope: str,
    ex_band_pairs: Optional[Sequence[Tuple[int, int]]],
    center_radius_px: float,
    compute_detection: bool,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool,
    debug_ordinal_expectation: bool,
    center_refinement: str,
    center_refinement_radius: int,
    use_en_postprocess: bool,
    en_threshold: float,
    use_ex_link_postprocess: bool,
    ex_link_threshold: float,
    band_names: Sequence[str],
    detection_linking: bool = False,
    collect_candidate_stats: bool = False,
    ignore_mask_during_detection: bool = True,
    epoch_index: int = 0,
    ellipse_sigma: float = 1.0,
    amp_dtype: Optional[torch.dtype] = None,
    distributed: bool = False,
    show_progress: bool = True,
) -> Tuple[Dict[str, float], Dict[str, object]]:
    model.eval()
    base_model = unwrap_model(model)
    sums: Dict[str, float] = {
        "total": 0.0,
        "seg": 0.0,
        "confidence": 0.0,
        "shape": 0.0,
        "center": 0.0,
        "offset": 0.0,
        "small_shape": 0.0,
        "style_router": 0.0,
        "triplet": 0.0,
        "ex_class": 0.0,
        "en_class": 0.0,
        "mask": 0.0,
        "mask_gt": 0.0,
        "mask_pred": 0.0,
        "mask_dice": 0.0,
        "mask_bce": 0.0,
        "mask_centroid": 0.0,
        "mask_moment": 0.0,
        "mask_outside": 0.0,
        "mask_area": 0.0,
        "mask_max_area": 0.0,
        "mask_pred_iou": 0.0,
        "mask_stability": 0.0,
        "mask_prompts": 0.0,
        "mask_gt_prompts": 0.0,
        "mask_pred_prompts": 0.0,
        "mask_supervised_prompts": 0.0,
    }
    confidence_components = _active_confidence_components(weights)
    sums.update({key: 0.0 for key in confidence_components})
    sums.update({key: 0. for key in GROUP_STAT_KEYS})
    scalar_metric_keys = tuple(key for key in sums if key not in GROUP_STAT_KEYS)
    metric_sums = torch.zeros(len(scalar_metric_keys) + len(GROUP_STAT_KEYS), device=device, dtype=torch.float64)
    count = 0
    det_totals = _init_detection_totals(band_names, collect_candidate_stats=collect_candidate_stats) if compute_detection else None
    effective_mask_outer_weight = mask_outer_weight_for_epoch(epoch_index, weights)
    desc = "val+detect" if compute_detection else "val"
    for batch in tqdm(loader, desc=desc, leave=False, disable=not show_progress):
        image = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
        with _autocast_context(device, amp_dtype):
            outputs = model_forward_with_batch_context(model, image, batch)
            losses = dense_losses_any(outputs, batch, weights=weights, device=device, center_radius_px=center_radius_px)
            total = losses["total"]
            mask_losses = sam_prompt_mask_losses(
                base_model,
                outputs,
                batch,
                weights=weights,
                device=device,
                epoch_index=epoch_index,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
                center_refinement=center_refinement,
                center_refinement_radius=center_refinement_radius,
                ellipse_sigma=ellipse_sigma,
                detect_centers_fn=detect_centers_tensors,
            )
            total = total + float(effective_mask_outer_weight) * mask_losses["total"]

            triplet = total.new_tensor(0.0)
            if triplet_enabled:
                triplet = embedding_triplet_loss(
                    outputs,
                    batch,
                    loss_fn=triplet_loss_fn,
                    max_sources_per_group=triplet_max_sources_per_group,
                    negative_scope=triplet_negative_scope,
                )
                total = total + weights.triplet_outer_weight * triplet

            ex_class = total.new_tensor(0.0)
            if ex_enabled and hasattr(base_model, "EX") and image.shape[1] > 1:
                ex_class = vectorized_matcher_classification_loss(
                    base_model.EX,
                    outputs,
                    batch,
                    mode="ex",
                    candidate_count=matcher_candidate_count,
                    offset_scale=center_radius_px,
                    band_pairs=ex_band_pairs,
                    max_anchors_per_band=matcher_max_anchors_per_band,
                )
                total = total + weights.matcher_outer_weight * ex_class

            en_class = total.new_tensor(0.0)
            if en_enabled and hasattr(base_model, "EN"):
                en_class = vectorized_matcher_classification_loss(
                    base_model.EN,
                    outputs,
                    batch,
                    mode="en",
                    candidate_count=matcher_candidate_count,
                    offset_scale=center_radius_px,
                    max_anchors_per_band=matcher_max_anchors_per_band,
                )
                total = total + weights.matcher_outer_weight * en_class

        if det_totals is not None:
            detection_outputs = {
                key: value.float() if torch.is_floating_point(value) else value
                for key, value in outputs.items()
            }
            _update_detection_totals(
                det_totals,
                base_model,
                detection_outputs,
                batch,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
                center_refinement=center_refinement,
                center_refinement_radius=center_refinement_radius,
                match_radius=center_radius_px,
                use_en_postprocess=use_en_postprocess,
                en_candidate_count=matcher_candidate_count,
                en_threshold=en_threshold,
                use_ex_link_postprocess=use_ex_link_postprocess,
                ex_link_threshold=ex_link_threshold,
                ex_band_pairs=ex_band_pairs,
                band_names=band_names,
                collect_candidate_stats=collect_candidate_stats,
                detection_linking=detection_linking,
                ignore_mask_during_detection=ignore_mask_during_detection,
            )

        batch_size = int(image.shape[0])
        count += batch_size
        scalars = {key: losses[key] for key in ("seg", "confidence", "shape", "center", "small_shape", "style_router")}
        scalars.update({key: losses[key] for key in confidence_components})
        scalars.update(
            total=total,
            triplet=triplet,
            ex_class=ex_class,
            en_class=en_class,
            offset=losses["offset"] if "offset" in losses else total.new_zeros(()),
            mask=mask_losses["total"],
            mask_gt=mask_losses["gt_total"],
            mask_pred=mask_losses["pred_total"],
        )
        for key in scalar_metric_keys:
            if key not in scalars:
                scalars[key] = mask_losses[key.removeprefix("mask_")]
        scalar_values = torch.stack([scalars[key].detach() for key in scalar_metric_keys]).to(torch.float64)
        n_scalar = len(scalar_metric_keys)
        metric_sums[:n_scalar].add_(scalar_values, alpha=batch_size)
        metric_sums[n_scalar:n_scalar + len(GROUP_STAT_KEYS)].add_(mask_losses["group_stats"].detach())

    packed = torch.cat((metric_sums, metric_sums.new_tensor([float(count)])))
    if distributed and dist.is_available() and dist.is_initialized():
        dist.all_reduce(packed, op=dist.ReduceOp.SUM)
        if det_totals is not None:
            gathered: List[Optional[Dict[str, object]]] = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(gathered, det_totals)
            det_totals = _merge_detection_totals(
                [item for item in gathered if isinstance(item, dict)],
                band_names,
            )
    *values, total_count = packed.cpu().tolist()
    sums = dict(zip((*scalar_metric_keys, *GROUP_STAT_KEYS), values))
    count = int(total_count)

    if _confidence_is_pure_ce(weights):
        sums["confidence_ce"] = sums["confidence"]
    dense = finish_group_metrics({key: val if key in GROUP_STAT_KEYS else val / max(count, 1)
                                  for key, val in sums.items()}, weights)
    det = (
        _finalize_detection_totals(
            det_totals,
            band_names=band_names,
            use_ex_link_postprocess=use_ex_link_postprocess,
        )
        if det_totals is not None
        else {}
    )
    return dense, det


@torch.no_grad()
def evaluate_detection(
    model: nn.Module,
    loader: DataLoader,
    *,
    device: torch.device,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    match_radius: float,
    center_refinement: str = "integer",
    center_refinement_radius: int = 1,
    use_en_postprocess: bool = False,
    en_candidate_count: int = 5,
    en_threshold: float = 0.6,
    use_ex_link_postprocess: bool = False,
    ex_link_threshold: float = 0.5,
    ex_band_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    band_names: Sequence[str] = (),
    detection_linking: bool = False,
    collect_candidate_stats: bool = False,
    show_progress: bool = True,
) -> Dict[str, object]:
    model.eval()
    base_model = unwrap_model(model)
    totals = _init_detection_totals(band_names, collect_candidate_stats=collect_candidate_stats)
    for batch in tqdm(loader, desc="detect", leave=False, disable=not show_progress):
        image = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)
        outputs = model_forward_with_batch_context(model, image, batch)
        _update_detection_totals(
            totals,
            base_model,
            outputs,
            batch,
            threshold=threshold,
            nms_radius=nms_radius,
            confidence_score=confidence_score,
            use_ordinal_expectation=use_ordinal_expectation,
            debug_ordinal_expectation=debug_ordinal_expectation,
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
            match_radius=match_radius,
            use_en_postprocess=use_en_postprocess,
            en_candidate_count=en_candidate_count,
            en_threshold=en_threshold,
            use_ex_link_postprocess=use_ex_link_postprocess,
            ex_link_threshold=ex_link_threshold,
            ex_band_pairs=ex_band_pairs,
            band_names=band_names,
            collect_candidate_stats=collect_candidate_stats,
            detection_linking=detection_linking,
        )
    return _finalize_detection_totals(
        totals,
        band_names=band_names,
        use_ex_link_postprocess=use_ex_link_postprocess,
    )
