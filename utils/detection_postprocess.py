"""Peak finding, source linking, and instance segmentation from dense predictions."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from astro_cellect2d import AstroMatchNet2D
from utils.train_ops_utils import (
    cellect_confidence_smooth_2d as _cellect_confidence_smooth_2d,
    cellect_foreground_gate_2d as _cellect_foreground_gate_2d,
    confidence_detection_score as _confidence_detection_score,
    flatten_per_band_outputs as _flatten_per_band_outputs,
    refine_peak_coordinates as _refine_peak_coordinates,
    sample_map_at_centers as _sample_map_at_centers,
    unwrap_model,
)


def _confidence_score_at_centers(outputs: Dict[str, Tensor], centers: Tensor, *, batch_index: int = 0) -> Tensor:
    """Sample CELLECT-smoothed top confidence channel at detected centers."""

    if centers.numel() == 0:
        return outputs["confidence"].new_zeros((0,))
    confidence = outputs["confidence"]
    if confidence.ndim == 5:
        raise ValueError("_confidence_score_at_centers expects one dense band output")
    score_map = _cellect_confidence_smooth_2d(confidence)[batch_index, -1]
    h, w = score_map.shape[-2:]
    xy = torch.round(centers.to(device=score_map.device, dtype=torch.float32)).to(dtype=torch.long)
    x = xy[:, 0].clamp(0, w - 1)
    y = xy[:, 1].clamp(0, h - 1)
    return score_map[y, x]


ORDINAL_EXPECTATION_THRESHOLD = 3.0
ORDINAL_EXPECTATION_MERGE_RADIUS = 3.0


def _centroid_level4_peaks(
    logits: Tensor,
    score: Tensor,
    peaks: Tensor,
    *,
    center_refinement: str,
    center_refinement_radius: int,
) -> Tuple[Tensor, Tensor]:
    """Collapse seeded 8-connected raw argmax==4 regions to geometric centroids.

    Keep the existing score/threshold/local-maximum candidate selection. A
    component needs at least one accepted peak, but its centroid uses ALL its
    level-4 pixels, not only the local maxima. Peaks outside these components
    retain the requested coordinate refinement. Component scores are the
    maximum accepted peak scores, for the subsequent distance deduplication.
    """
    from scipy import ndimage

    y, x = torch.where(peaks)
    coords = _refine_peak_coordinates(
        score, y, x, method=center_refinement, radius=center_refinement_radius)
    peak_scores = score[y, x]
    if not x.numel():
        return coords, peak_scores
    level4 = (logits.argmax(dim=0) == 4).detach().cpu().numpy()
    labels, count = ndimage.label(level4, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return coords, peak_scores
    py, px = y.cpu().numpy(), x.cpu().numpy()
    peak_labels = labels[py, px]
    # Vectorized sums avoid rescanning the image once for every component.
    rows, cols = np.nonzero(level4)
    ids = labels[rows, cols]
    areas = np.bincount(ids, minlength=count + 1)
    sum_x = np.bincount(ids, weights=cols, minlength=count + 1)
    sum_y = np.bincount(ids, weights=rows, minlength=count + 1)
    xy = coords.detach().cpu().numpy().copy()
    scores = peak_scores.detach().float().cpu().numpy()
    keep = []
    first = {}
    for i, label in enumerate(peak_labels):
        if label == 0:
            keep.append(i)
        elif label not in first:
            first[label] = i
            keep.append(i)
            xy[i] = (sum_x[label] / areas[label], sum_y[label] / areas[label])
        else:
            j = first[label]
            scores[j] = max(scores[j], scores[i])
    return (torch.as_tensor(xy[keep], device=score.device, dtype=torch.float32),
            torch.as_tensor(scores[keep], device=score.device, dtype=peak_scores.dtype))


def _merge_close_centers_by_score(
    coords: Tensor,
    scores: Tensor,
    *,
    min_distance: float,
) -> Tuple[Tensor, Tensor]:
    if coords.numel() == 0 or scores.numel() == 0 or float(min_distance) <= 0.0:
        return coords, scores
    if coords.shape[0] != scores.shape[0]:
        raise ValueError("coords and scores must have matching lengths")

    dist2_thresh = float(min_distance) * float(min_distance)
    delta = coords[:, None, :2] - coords[None, :, :2]
    dist2 = (delta * delta).sum(dim=2)
    adjacency = dist2 < dist2_thresh

    visited = torch.zeros(coords.shape[0], dtype=torch.bool, device=coords.device)
    keep_indices: List[int] = []
    for start_idx in range(coords.shape[0]):
        if bool(visited[start_idx]):
            continue
        stack = [int(start_idx)]
        component: List[int] = []
        visited[start_idx] = True
        while stack:
            current = stack.pop()
            component.append(current)
            neighbors = torch.nonzero(adjacency[current] & ~visited, as_tuple=False).flatten()
            for neighbor_idx in neighbors.tolist():
                visited[neighbor_idx] = True
                stack.append(int(neighbor_idx))
        if len(component) == 1:
            keep_indices.append(component[0])
            continue
        comp_idx = torch.as_tensor(component, device=scores.device, dtype=torch.long)
        comp_scores = scores[comp_idx]
        best_local = int(torch.argmax(comp_scores).item())
        keep_indices.append(int(comp_idx[best_local].item()))

    keep = torch.as_tensor(sorted(keep_indices), device=coords.device, dtype=torch.long)
    return coords[keep], scores[keep]


def _compute_detection_peak_maps(
    outputs: Dict[str, Tensor],
    *,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
) -> Tuple[Tensor, Tensor, Dict[str, object]]:
    if outputs['confidence'].shape[1]==1 and 'offset' in outputs:
        score=outputs['confidence'][:,0].float().sigmoid()
        effective=float(threshold) if 0<float(threshold)<=1 else .5
        radius=max(0,int(nms_radius))
        pooled=F.max_pool2d(score[:,None],2*radius+1,1,radius)[:,0] if radius>0 else score
        peaks=(score>effective)&(score==pooled)
        return score,peaks,dict(center_score=score,final_peaks=peaks,
            detection_score_mode='heatmap',effective_threshold=effective,foreground_gate_active=False)
    detection_score_mode = "ordinal_expectation" if use_ordinal_expectation else str(confidence_score)
    effective_threshold = float(ORDINAL_EXPECTATION_THRESHOLD if use_ordinal_expectation else threshold)
    ordinal_expectation_score: Optional[Tensor] = None
    if bool(use_ordinal_expectation) or bool(debug_ordinal_expectation) or detection_score_mode == "ordinal_expectation":
        ordinal_expectation_score = _confidence_detection_score(outputs, "ordinal_expectation")

    if detection_score_mode == "cellect":
        smoothed = _cellect_confidence_smooth_2d(outputs["confidence"])
        argmax_channel = smoothed.argmax(dim=1)
        local_score = smoothed.max(dim=1).values
        center_score = smoothed[:, -1]  # scores of layer 4
        pooled = F.max_pool2d(
            local_score.unsqueeze(1),
            kernel_size=2 * nms_radius + 1,
            stride=1,
            padding=nms_radius,
        ).squeeze(1)
        center_pooled = F.max_pool2d(
            center_score.unsqueeze(1),
            kernel_size=2 * nms_radius + 1,
            stride=1,
            padding=nms_radius,
        ).squeeze(1)
        foreground_gate = (
            _cellect_foreground_gate_2d(outputs["seg_logits"])
            if "seg_logits" in outputs
            else torch.ones_like(center_score, dtype=torch.bool)
        )
        top_channel_argmax = center_score == local_score
        center_pooled_candidates = center_pooled == local_score
        spatial_localmax = pooled == local_score
        seed_candidates = pooled == center_score
        threshold_pass = center_score > effective_threshold
        peaks = seed_candidates & foreground_gate & threshold_pass
        debug: Dict[str, object] = {
            "center_score": center_score,
            "argmax_channel": argmax_channel,
            "top_channel_argmax": top_channel_argmax,
            "center_pooled_candidates": center_pooled_candidates,
            "spatial_localmax": spatial_localmax,
            "seed_candidates": seed_candidates,
            "foreground_gate": foreground_gate,
            "threshold_pass": threshold_pass,
            "final_peaks": peaks,
            "foreground_gate_active": bool("seg_logits" in outputs),
            "detection_score_mode": detection_score_mode,
            "effective_threshold": effective_threshold,
            "ordinal_expectation_threshold": float(ORDINAL_EXPECTATION_THRESHOLD),
            "use_ordinal_expectation": bool(use_ordinal_expectation),
            "debug_ordinal_expectation": bool(debug_ordinal_expectation),
        }
        if ordinal_expectation_score is not None and bool(debug_ordinal_expectation):
            ordinal_expectation_pooled = F.max_pool2d(
                ordinal_expectation_score.unsqueeze(1),
                kernel_size=2 * nms_radius + 1,
                stride=1,
                padding=nms_radius,
            ).squeeze(1)
            ordinal_expectation_seed_candidates = ordinal_expectation_score == ordinal_expectation_pooled
            ordinal_expectation_threshold_pass = ordinal_expectation_score > float(ORDINAL_EXPECTATION_THRESHOLD)
            debug.update(
                {
                    "ordinal_expectation_score": ordinal_expectation_score,
                    "ordinal_expectation_seed_candidates": ordinal_expectation_seed_candidates,
                    "ordinal_expectation_threshold_pass": ordinal_expectation_threshold_pass,
                    "ordinal_expectation_final_peaks": (
                        ordinal_expectation_seed_candidates & foreground_gate & ordinal_expectation_threshold_pass
                    ),
                }
            )
        return center_score, peaks, debug

    center_score = (
        ordinal_expectation_score
        if detection_score_mode == "ordinal_expectation" and ordinal_expectation_score is not None
        else _confidence_detection_score(outputs, detection_score_mode)
    )
    argmax_channel = outputs["confidence"].argmax(dim=1)
    foreground_gate = (
        outputs["seg_logits"].argmax(dim=1) > 0
        if "seg_logits" in outputs
        else torch.ones_like(center_score, dtype=torch.bool)
    )
    pooled = F.max_pool2d(
        center_score.unsqueeze(1),
        kernel_size=2 * nms_radius + 1,
        stride=1,
        padding=nms_radius,
    ).squeeze(1)
    seed_candidates = center_score == pooled
    threshold_pass = center_score > effective_threshold
    peaks = seed_candidates & foreground_gate & threshold_pass
    debug = {
        "center_score": center_score,
        "argmax_channel": argmax_channel,
        "top_channel_argmax": None,
        "spatial_localmax": seed_candidates,
        "center_pooled_candidates": None,
        "seed_candidates": seed_candidates,
        "foreground_gate": foreground_gate,
        "threshold_pass": threshold_pass,
        "final_peaks": peaks,
        "foreground_gate_active": bool("seg_logits" in outputs),
        "detection_score_mode": detection_score_mode,
        "effective_threshold": effective_threshold,
        "ordinal_expectation_threshold": float(ORDINAL_EXPECTATION_THRESHOLD),
        "use_ordinal_expectation": bool(use_ordinal_expectation),
        "debug_ordinal_expectation": bool(debug_ordinal_expectation),
    }
    if ordinal_expectation_score is not None and bool(debug_ordinal_expectation):
        ordinal_expectation_pooled = F.max_pool2d(
            ordinal_expectation_score.unsqueeze(1),
            kernel_size=2 * nms_radius + 1,
            stride=1,
            padding=nms_radius,
        ).squeeze(1)
        ordinal_expectation_seed_candidates = ordinal_expectation_score == ordinal_expectation_pooled
        ordinal_expectation_threshold_pass = ordinal_expectation_score > float(ORDINAL_EXPECTATION_THRESHOLD)
        debug.update(
            {
                "ordinal_expectation_score": ordinal_expectation_score,
                "ordinal_expectation_seed_candidates": ordinal_expectation_seed_candidates,
                "ordinal_expectation_threshold_pass": ordinal_expectation_threshold_pass,
                "ordinal_expectation_final_peaks": (
                    ordinal_expectation_seed_candidates & foreground_gate & ordinal_expectation_threshold_pass
                ),
            }
        )
    return center_score, peaks, debug


@torch.no_grad()
def en_deduplicate_centers(
    en_net: AstroMatchNet2D,
    outputs: Dict[str, Tensor],
    centers_xy: np.ndarray,
    *,
    batch_index: int = 0,
    candidate_count: int = 5,
    offset_scale: float = 1.0,
    same_threshold: float = 0.6,
    strong_threshold: float = 0.9999,
    use_group_mean: bool = True,
) -> np.ndarray:
    """CELLECT-style intra-frame EN post-processing for detected centers.

    CELLECT does not stop at raw confidence local maxima.  During inference it
    samples features at detected centers, finds five nearest same-frame
    neighbors, applies EN, and groups centers when EN says they are the same
    object.  This helper implements the same idea for one 2D band.
    """

    centers = torch.as_tensor(np.asarray(centers_xy, dtype=np.float32), device=outputs["embedding"].device)
    if centers.ndim != 2 or centers.shape[0] <= 1:
        return np.asarray(centers_xy, dtype=np.float32)
    n = centers.shape[0]
    k = min(int(candidate_count), max(n - 1, 1))

    emb_map = outputs["embedding"][batch_index]
    shape_map = outputs["shape"][batch_index]
    features = _sample_map_at_centers(emb_map, centers)
    shapes = _sample_map_at_centers(shape_map, centers)
    center_scores = _confidence_score_at_centers(outputs, centers, batch_index=batch_index)

    dist = torch.cdist(centers, centers, p=2)
    dist.fill_diagonal_(float("inf"))
    nn_dist, nn_idx = torch.topk(dist, k=k, largest=False)
    if k < int(candidate_count):
        pad = int(candidate_count) - k
        nn_idx = torch.cat([nn_idx, nn_idx[:, -1:].repeat(1, pad)], dim=1)
        nn_dist = torch.cat([nn_dist, nn_dist[:, -1:].repeat(1, pad)], dim=1)

    cand_features = features[nn_idx]
    cand_xy = centers[nn_idx]
    offsets = (cand_xy - centers[:, None, :]) / max(float(offset_scale), 1e-6)
    cand_shapes = shapes[nn_idx]
    shape_features = torch.cat([shapes[:, None, :].expand(-1, int(candidate_count), -1), cand_shapes], dim=-1)
    logits = en_net(features, cand_features, offsets, shape_features)
    prob = F.softmax(logits, dim=1)
    cand_prob = prob[:, :-1]
    none_prob = prob[:, -1:]

    suppressed: set[int] = set()
    groups: List[List[int]] = []
    for i in range(n):
        if i in suppressed:
            continue
        group = [i]
        major = float(shapes[i, 0].detach().cpu()) if shapes.shape[1] > 0 else 1.0
        local_radius = max(5.0, 0.6 * max(abs(major), 1.0))
        for j in range(int(candidate_count)):
            candidate = int(nn_idx[i, j].item())
            if candidate == i or candidate in suppressed:
                continue
            same = bool(cand_prob[i, j] > none_prob[i, 0])
            confident = bool(cand_prob[i, j] > strong_threshold)
            moderate_close = bool(cand_prob[i, j] > same_threshold and nn_dist[i, min(j, nn_dist.shape[1] - 1)] < local_radius)
            if same and (confident or moderate_close):
                group.append(candidate)
                suppressed.add(candidate)
        groups.append(group)

    dedup: List[np.ndarray] = []
    centers_cpu = centers.detach().float().cpu().numpy().astype(np.float32)
    scores_cpu = center_scores.detach().float().cpu().numpy()
    for group in groups:
        if use_group_mean and len(group) > 1:
            dedup.append(centers_cpu[group].mean(axis=0))
        else:
            best = max(group, key=lambda idx: float(scores_cpu[idx]))
            dedup.append(centers_cpu[best])
    return np.stack(dedup, axis=0).astype(np.float32) if dedup else np.zeros((0, 2), dtype=np.float32)


@torch.no_grad()
def detect_centers_with_en(
    model: nn.Module,
    outputs: Dict[str, Tensor],
    *,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    match_radius: float = 3.0,
    candidate_count: int = 5,
    en_threshold: float = 0.6,
    center_refinement: str = "integer",
    center_refinement_radius: int = 1,
) -> List[np.ndarray]:
    """Detect centers and optionally apply CELLECT-style EN deduplication."""

    model = unwrap_model(model)
    if outputs["seg_logits"].ndim == 5:
        batch, bands = outputs["seg_logits"].shape[:2]
        flat_outputs = _flatten_per_band_outputs(outputs)
        raw = detect_centers(
            flat_outputs,
            threshold=threshold,
            nms_radius=nms_radius,
            confidence_score=confidence_score,
            use_ordinal_expectation=use_ordinal_expectation,
            debug_ordinal_expectation=debug_ordinal_expectation,
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
        )
        if not hasattr(model, "EN"):
            return raw
        result: List[np.ndarray] = []
        for b in range(batch):
            for band in range(bands):
                idx = b * bands + band
                one = {key: value[b, band].unsqueeze(0) for key, value in outputs.items()}
                result.append(
                    en_deduplicate_centers(
                        model.EN,
                        one,
                        raw[idx],
                        batch_index=0,
                        candidate_count=candidate_count,
                        offset_scale=match_radius,
                        same_threshold=en_threshold,
                    )
                )
        return result

    raw = detect_centers(
        outputs,
        threshold=threshold,
        nms_radius=nms_radius,
        confidence_score=confidence_score,
        use_ordinal_expectation=use_ordinal_expectation,
        debug_ordinal_expectation=debug_ordinal_expectation,
        center_refinement=center_refinement,
        center_refinement_radius=center_refinement_radius,
    )
    if not hasattr(model, "EN"):
        return raw
    return [
        en_deduplicate_centers(
            model.EN,
            outputs,
            centers,
            batch_index=batch_idx,
            candidate_count=candidate_count,
            offset_scale=match_radius,
            same_threshold=en_threshold,
        )
        for batch_idx, centers in enumerate(raw)
    ]


@torch.no_grad()
def detect_centers_with_ex_link(
    model: nn.Module,
    outputs: Dict[str, Tensor],
    *,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    match_radius: float = 3.0,
    candidate_count: int = 5,
    ex_threshold: float = 0.5,
    center_refinement: str = "integer",
    center_refinement_radius: int = 1,
    use_en_postprocess: bool = False,
    en_threshold: float = 0.6,
    max_distance_factor: float = 6.0,
    band_pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[List[np.ndarray], List[List[Dict[str, object]]]]:
    """CELLECT-style cross-band linking after per-band center detection.

    CELLECT uses EX after center extraction: each anchor detection searches its
    five nearest detections in the next frame and the MLP scores candidate links
    using center embedding, position offset, and size/division features.  The
    astronomy variant has no division branch, so EX links detections across
    bands using embedding, position offset, and predicted shape/size.  The
    returned predictions are object-level fused centers, while ``components``
    keeps the per-band members for diagnostics and catalog construction.
    """

    model = unwrap_model(model)
    if outputs["seg_logits"].ndim != 5 or not hasattr(model, "EX"):
        if outputs["seg_logits"].ndim == 5:
            flat_outputs = _flatten_per_band_outputs(outputs)
            raw = detect_centers(
                flat_outputs,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
                center_refinement=center_refinement,
                center_refinement_radius=center_refinement_radius,
            )
            return raw, []
        if use_en_postprocess and hasattr(model, "EN"):
            return (
                detect_centers_with_en(
                    model,
                    outputs,
                    threshold=threshold,
                    nms_radius=nms_radius,
                    confidence_score=confidence_score,
                    use_ordinal_expectation=use_ordinal_expectation,
                    debug_ordinal_expectation=debug_ordinal_expectation,
                    center_refinement=center_refinement,
                    center_refinement_radius=center_refinement_radius,
                    match_radius=match_radius,
                    candidate_count=candidate_count,
                    en_threshold=en_threshold,
                ),
                [],
            )
        return (
            detect_centers(
                outputs,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
                center_refinement=center_refinement,
                center_refinement_radius=center_refinement_radius,
            ),
            [],
        )

    batch, bands = outputs["seg_logits"].shape[:2]
    flat_outputs = _flatten_per_band_outputs(outputs)
    raw = detect_centers(
        flat_outputs,
        threshold=threshold,
        nms_radius=nms_radius,
        confidence_score=confidence_score,
        use_ordinal_expectation=use_ordinal_expectation,
        debug_ordinal_expectation=debug_ordinal_expectation,
        center_refinement=center_refinement,
        center_refinement_radius=center_refinement_radius,
    )
    per_batch: List[List[np.ndarray]] = []
    for batch_idx in range(batch):
        item: List[np.ndarray] = []
        for band_idx in range(bands):
            flat_idx = batch_idx * bands + band_idx
            centers = raw[flat_idx]
            if use_en_postprocess and hasattr(model, "EN"):
                one = {key: value[batch_idx, band_idx].unsqueeze(0) for key, value in outputs.items()}
                centers = en_deduplicate_centers(
                    model.EN,
                    one,
                    centers,
                    batch_index=0,
                    candidate_count=candidate_count,
                    offset_scale=match_radius,
                    same_threshold=en_threshold,
                )
            item.append(np.asarray(centers, dtype=np.float32))
        per_batch.append(item)

    merged: List[np.ndarray] = []
    components_all: List[List[Dict[str, object]]] = []
    for batch_idx, centers_by_band in enumerate(per_batch):
        centers, components = _link_one_multiband_item(
            model.EX,
            outputs,
            centers_by_band,
            batch_index=batch_idx,
            candidate_count=candidate_count,
            offset_scale=match_radius,
            ex_threshold=ex_threshold,
            max_distance_factor=max_distance_factor,
            band_pairs=band_pairs,
        )
        merged.append(centers)
        components_all.append(components)
    return merged, components_all


@torch.no_grad()
def _link_one_multiband_item(
    ex_net: AstroMatchNet2D,
    outputs: Dict[str, Tensor],
    centers_by_band: Sequence[np.ndarray],
    *,
    batch_index: int,
    candidate_count: int,
    offset_scale: float,
    ex_threshold: float,
    max_distance_factor: float,
    band_pairs: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    device = outputs["embedding"].device
    bands = len(centers_by_band)
    node_band: List[int] = []
    node_index: List[int] = []
    node_xy: List[Tensor] = []
    node_feature: List[Tensor] = []
    node_shape: List[Tensor] = []
    node_score: List[Tensor] = []

    for band_idx, centers_np in enumerate(centers_by_band):
        centers = torch.as_tensor(np.asarray(centers_np, dtype=np.float32), device=device)
        if centers.ndim != 2 or centers.shape[0] == 0:
            continue
        emb_map = outputs["embedding"][batch_index, band_idx]
        shape_map = outputs["shape"][batch_index, band_idx]
        one = {key: value[batch_index, band_idx].unsqueeze(0) for key, value in outputs.items()}
        features = _sample_map_at_centers(emb_map, centers)
        shapes = _sample_map_at_centers(shape_map, centers)
        scores = _confidence_score_at_centers(one, centers, batch_index=0)
        for det_idx in range(centers.shape[0]):
            node_band.append(band_idx)
            node_index.append(det_idx)
            node_xy.append(centers[det_idx])
            node_feature.append(features[det_idx])
            node_shape.append(shapes[det_idx])
            node_score.append(scores[det_idx])

    if not node_xy:
        return np.zeros((0, 2), dtype=np.float32), []
    if len(node_xy) == 1 or bands <= 1:
        center = node_xy[0].detach().cpu().numpy()[None].astype(np.float32)
        return center, [
            {
                "members": [(node_band[0], node_index[0])],
                "member_centers": [(node_band[0], node_xy[0].detach().cpu().numpy().astype(np.float32).tolist())],
                "score": float(node_score[0].detach().cpu()),
            }
        ]

    xy = torch.stack(node_xy)
    features = torch.stack(node_feature)
    shapes = torch.stack(node_shape)
    scores = torch.stack(node_score)
    node_band_t = torch.tensor(node_band, dtype=torch.long, device=device)
    k = int(candidate_count)
    edges: List[Tuple[float, float, int, int]] = []
    pair_map: Optional[Dict[int, List[int]]] = None
    if band_pairs is not None:
        pair_map = {}
        for src, dst in band_pairs:
            src_i = int(src)
            dst_i = int(dst)
            if src_i == dst_i:
                continue
            pair_map.setdefault(src_i, [])
            if dst_i not in pair_map[src_i]:
                pair_map[src_i].append(dst_i)

    for anchor in range(xy.shape[0]):
        anchor_band = int(node_band_t[anchor].item())
        if pair_map is None:
            dst_bands = [band for band in range(bands) if band != anchor_band]
        else:
            dst_bands = [band for band in pair_map.get(anchor_band, []) if 0 <= band < bands and band != anchor_band]
        for dst_band in dst_bands:
            other = node_band_t == int(dst_band)
            if not bool(other.any()):
                continue
            candidate_ids = torch.nonzero(other, as_tuple=False).flatten()
            dist = torch.linalg.norm(xy[candidate_ids] - xy[anchor][None, :], dim=1)
            order = torch.argsort(dist)[: min(k, candidate_ids.numel())]
            selected = candidate_ids[order]
            selected_dist = dist[order]
            if selected.numel() == 0:
                continue
            if selected.numel() < k:
                pad = k - int(selected.numel())
                selected = torch.cat([selected, selected[-1:].repeat(pad)], dim=0)
                selected_dist = torch.cat([selected_dist, selected_dist[-1:].repeat(pad)], dim=0)

            cand_features = features[selected].unsqueeze(0)
            cand_xy = xy[selected].unsqueeze(0)
            offsets = (cand_xy - xy[anchor].view(1, 1, 2)) / max(float(offset_scale), 1e-6)
            cand_shapes = shapes[selected].unsqueeze(0)
            shape_features = torch.cat([shapes[anchor].view(1, 1, -1).expand(1, k, -1), cand_shapes], dim=-1)
            ex_was_training = ex_net.training
            if ex_was_training:
                ex_net.eval()
            logits = ex_net(features[anchor].view(1, -1), cand_features, offsets, shape_features)
            if ex_was_training:
                ex_net.train()
            prob = F.softmax(logits, dim=1)[0]
            cand_prob = prob[:k]
            none_prob = prob[k]
            best = int(torch.argmax(cand_prob).item())
            best_node = int(selected[best].item())
            best_score = float(cand_prob[best].detach().cpu())
            best_dist = float(selected_dist[best].detach().cpu())
            major = max(float(abs(shapes[anchor, 0].detach().cpu())) if shapes.shape[1] > 0 else 1.0, 1.0)
            distance_limit = max(float(offset_scale), max_distance_factor * max(major, 1.0))
            if best_score > float(ex_threshold) and cand_prob[best] > none_prob and best_dist <= distance_limit:
                lo, hi = sorted((anchor, best_node))
                edges.append((best_score, best_dist, lo, hi))

    parent = list(range(len(node_xy)))
    component_bands: List[set[int]] = [{band} for band in node_band]

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for score, dist, a, b in sorted(edges, key=lambda item: (-item[0], item[1])):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if component_bands[ra] & component_bands[rb]:
            continue
        parent[rb] = ra
        component_bands[ra] |= component_bands[rb]

    grouped: Dict[int, List[int]] = {}
    for idx in range(len(node_xy)):
        grouped.setdefault(find(idx), []).append(idx)

    components: List[Dict[str, object]] = []
    fused_centers: List[np.ndarray] = []
    for members in grouped.values():
        member_scores = scores[members].detach()
        weights = torch.clamp(member_scores, min=0)
        if not bool((weights > 0).any()):
            weights = torch.ones_like(weights)
        member_xy = xy[members]
        fused = (member_xy * weights[:, None]).sum(dim=0) / weights.sum().clamp_min(1e-6)
        fused_centers.append(fused.detach().cpu().numpy().astype(np.float32))
        components.append(
            {
                "members": [(int(node_band[i]), int(node_index[i])) for i in members],
                "member_centers": [
                    (int(node_band[i]), xy[i].detach().cpu().numpy().astype(np.float32).tolist()) for i in members
                ],
                "center": fused.detach().cpu().numpy().astype(np.float32).tolist(),
                "score": float(member_scores.max().detach().cpu()),
            }
        )

    order = np.argsort([item["score"] for item in components])[::-1] if components else []
    components = [components[int(i)] for i in order]
    fused_array = (
        np.stack([fused_centers[int(i)] for i in order], axis=0).astype(np.float32)
        if len(order) > 0
        else np.zeros((0, 2), dtype=np.float32)
    )
    return fused_array, components


@torch.no_grad()
def detect_centers_tensors(
    outputs: Dict[str, Tensor],
    *,
    threshold: float = 0.0,
    nms_radius: int = 1,
    confidence_score: str = "cellect",
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    center_refinement: str = "integer",
    center_refinement_radius: int = 1,
    merge_close_centers: Optional[bool] = None,
) -> List[Tensor]:
    """Detect level-4 centroids with the existing mode-specific NMS defaults.

    ``nms_radius=1`` is the legacy 3x3 local-max window. Distance merging remains
    enabled by default only for ordinal expectation. Explicitly disabling that
    merge still leaves one centroid per seeded, connected level-4 region.
    """

    if outputs['confidence'].shape[1]==1 and 'offset' in outputs:
        from sam_backbone.heatmap import decode
        return [r['xy'] for r in decode(outputs,threshold if 0<threshold<=1 else .5,nms_radius=int(nms_radius))]
    conf, peaks, _ = _compute_detection_peak_maps(
        outputs,
        threshold=threshold,
        nms_radius=nms_radius,
        confidence_score=confidence_score,
        use_ordinal_expectation=use_ordinal_expectation,
        debug_ordinal_expectation=debug_ordinal_expectation,
    )

    result: List[Tensor] = []
    if merge_close_centers is None:
        merge_close = bool(use_ordinal_expectation or str(confidence_score) == "ordinal_expectation")
    else:
        merge_close = bool(merge_close_centers)
    for b in range(conf.shape[0]):
        coords, peak_scores = _centroid_level4_peaks(
            outputs["confidence"][b], conf[b], peaks[b],
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
        )
        if bool(merge_close) and coords.numel() > 0:
            coords, _peak_scores = _merge_close_centers_by_score(
                coords,
                peak_scores,
                min_distance=float(ORDINAL_EXPECTATION_MERGE_RADIUS),
            )
        result.append(coords.to(dtype=torch.float32))
    return result


@torch.no_grad()
def detect_centers(
    outputs: Dict[str, Tensor],
    *,
    threshold: float = 0.0,
    nms_radius: int = 1,
    confidence_score: str = "cellect",
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    center_refinement: str = "integer",
    center_refinement_radius: int = 1,
    merge_close_centers: Optional[bool] = None,
) -> List[np.ndarray]:
    """Detect center candidates from confidence maps."""

    result_t = detect_centers_tensors(
        outputs,
        threshold=threshold,
        nms_radius=nms_radius,
        confidence_score=confidence_score,
        use_ordinal_expectation=use_ordinal_expectation,
        debug_ordinal_expectation=debug_ordinal_expectation,
        center_refinement=center_refinement,
        center_refinement_radius=center_refinement_radius,
        merge_close_centers=merge_close_centers,
    )
    result: List[np.ndarray] = []
    for coords in result_t:
        result.append(coords.detach().cpu().numpy().astype(np.float32))
    return result


@torch.no_grad()
def detect_centers_with_scores(
    outputs: Dict[str, Tensor],
    *,
    threshold: float = -float("inf"),
    nms_radius: int = 1,
    confidence_score: str = "cellect",
    use_ordinal_expectation: bool = False,
    debug_ordinal_expectation: bool = False,
    center_refinement: str = "integer",
    center_refinement_radius: int = 1,
) -> List[Dict[str, np.ndarray]]:
    """Detect centers and return ``xy`` plus scalar confidence scores."""

    if outputs['confidence'].shape[1]==1 and 'offset' in outputs:
        from sam_backbone.heatmap import decode
        return [{k:v.detach().cpu().numpy().astype(np.float32) for k,v in row.items()}
                for row in decode(outputs,threshold if 0<threshold<=1 else .5,nms_radius=int(nms_radius))]
    conf, peaks, _ = _compute_detection_peak_maps(
        outputs,
        threshold=threshold,
        nms_radius=nms_radius,
        confidence_score=confidence_score,
        use_ordinal_expectation=use_ordinal_expectation,
        debug_ordinal_expectation=debug_ordinal_expectation,
    )

    result: List[Dict[str, np.ndarray]] = []
    merge_close = bool(use_ordinal_expectation or str(confidence_score) == "ordinal_expectation")
    for b in range(conf.shape[0]):
        xy_t, peak_scores = _centroid_level4_peaks(
            outputs["confidence"][b], conf[b], peaks[b],
            center_refinement=center_refinement,
            center_refinement_radius=center_refinement_radius,
        )
        if merge_close:
            xy_t, peak_scores = _merge_close_centers_by_score(
                xy_t, peak_scores, min_distance=float(ORDINAL_EXPECTATION_MERGE_RADIUS))
        xy = xy_t.detach().cpu().numpy().astype(np.float32)
        score = peak_scores.detach().float().cpu().numpy()
        result.append({"xy": xy, "score": score})
    return result


@torch.no_grad()
def build_cellect_style_segmentation(
    outputs: Dict[str, Tensor],
    centers_list: Sequence[np.ndarray | Tensor],
    *,
    ellipse_sigma: float = 1.0,
    min_axis: float = 1.5,
) -> List[Dict[str, np.ndarray]]:
    """Build CELLECT-style dense ``seg`` and per-center ``seg_mask`` outputs.

    CELLECT first detects centers, samples a size estimate at each center, fills
    one instance region per center, and finally intersects that instance map
    with the coarse foreground segmentation.  This is the 2D astronomy version:

    - ``seg`` is the dense argmax class map from ``seg_logits``.
    - ``seg_mask`` stores instance ids 1..N filled from detected centers and
      predicted ellipses, then filtered by ``seg > 0``.

    The model's shape target stores unscaled semi-major/semi-minor axes, while
    the pseudo segmentation label uses ``ellipse_sigma`` times those axes.  The
    same scale is therefore used here to produce instance masks comparable to
    training-time masks.
    """

    seg = outputs["seg_logits"].argmax(dim=1).detach().cpu().numpy().astype(np.int16)
    shape = outputs["shape"].detach().cpu().numpy().astype(np.float32)
    results: List[Dict[str, np.ndarray]] = []

    for batch_idx, centers in enumerate(centers_list):
        if isinstance(centers, Tensor):
            centers_np = centers.detach().cpu().numpy().astype(np.float32)
        else:
            centers_np = np.asarray(centers, dtype=np.float32)
        if centers_np.ndim == 1:
            centers_np = centers_np.reshape((-1, 2)) if centers_np.size else np.zeros((0, 2), dtype=np.float32)

        seg_map = seg[batch_idx]
        h, w = seg_map.shape
        instance = np.zeros((h, w), dtype=np.int32)

        for instance_id, (cx, cy) in enumerate(centers_np[:, :2], start=1):
            if not np.isfinite(cx) or not np.isfinite(cy):
                continue
            xi = int(round(float(cx)))
            yi = int(round(float(cy)))
            if xi < 0 or xi >= w or yi < 0 or yi >= h:
                continue

            major = float(shape[batch_idx, 0, yi, xi]) if shape.shape[1] >= 1 else min_axis
            minor = float(shape[batch_idx, 1, yi, xi]) if shape.shape[1] >= 2 else major
            theta = float(shape[batch_idx, 2, yi, xi]) if shape.shape[1] >= 3 else 0.0
            if not np.isfinite(major):
                major = min_axis
            if not np.isfinite(minor):
                minor = major
            if not np.isfinite(theta):
                theta = 0.0

            a = max(abs(major) * float(ellipse_sigma), float(min_axis))
            b = max(abs(minor) * float(ellipse_sigma), float(min_axis))
            radius = int(math.ceil(max(a, b))) + 2
            y0, y1 = max(0, yi - radius), min(h, yi + radius + 1)
            x0, x1 = max(0, xi - radius), min(w, xi + radius + 1)
            if x0 >= x1 or y0 >= y1:
                continue

            yy, xx = np.mgrid[y0:y1, x0:x1]
            dx = xx.astype(np.float32) - float(cx)
            dy = yy.astype(np.float32) - float(cy)
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)
            xr = cos_t * dx + sin_t * dy
            yr = -sin_t * dx + cos_t * dy
            ellipse = (xr / a) ** 2 + (yr / b) ** 2 <= 1.0
            patch = instance[y0:y1, x0:x1]
            patch[ellipse] = instance_id

        instance[seg_map <= 0] = 0
        results.append({"seg": seg_map.copy(), "seg_mask": instance})

    return results


def _as_center_array(obj: np.ndarray | Tensor) -> np.ndarray:
    if isinstance(obj, Tensor):
        arr = obj.detach().cpu().numpy()
    else:
        arr = np.asarray(obj)
    arr = np.asarray(arr, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return arr.reshape(-1, 2)


def build_adjacent_mutual_link_components(
    pred_by_band: Sequence[np.ndarray | Tensor],
    *,
    match_radius: float,
    band_names: Sequence[str],
) -> List[Dict[str, object]]:
    """Link adjacent-band detections by mutual nearest neighbors.

    Only edges between adjacent bands are considered, e.g. G->R->I->Z->Y.
    A pair is linked when it is within ``match_radius`` and each detection is
    the nearest neighbor of the other in the adjacent band.
    """

    centers_by_band = [_as_center_array(item) for item in pred_by_band]
    parent: Dict[Tuple[int, int], Tuple[int, int]] = {}

    def find(node: Tuple[int, int]) -> Tuple[int, int]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(a: Tuple[int, int], b: Tuple[int, int]) -> None:
        root_a = find(a)
        root_b = find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for band_idx, centers in enumerate(centers_by_band):
        for source_idx in range(int(centers.shape[0])):
            parent.setdefault((band_idx, source_idx), (band_idx, source_idx))

    radius = float(match_radius)
    for band_idx in range(max(0, len(centers_by_band) - 1)):
        left = centers_by_band[band_idx]
        right = centers_by_band[band_idx + 1]
        if left.shape[0] == 0 or right.shape[0] == 0:
            continue
        diff = left[:, None, :2] - right[None, :, :2]
        dist = np.sqrt(np.sum(diff * diff, axis=2))
        nearest_right = np.argmin(dist, axis=1)
        nearest_left = np.argmin(dist, axis=0)
        for left_idx, right_idx in enumerate(nearest_right.tolist()):
            if int(nearest_left[int(right_idx)]) != int(left_idx):
                continue
            if float(dist[int(left_idx), int(right_idx)]) <= radius:
                union((band_idx, int(left_idx)), (band_idx + 1, int(right_idx)))

    groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for node in sorted(parent):
        groups.setdefault(find(node), []).append(node)

    components: List[Dict[str, object]] = []
    for members in groups.values():
        members = sorted(members)
        member_centers = [
            [int(band_idx), centers_by_band[int(band_idx)][int(source_idx), :2].astype(float).tolist()]
            for band_idx, source_idx in members
        ]
        member_band_names = [
            str(band_names[int(band_idx)]) if int(band_idx) < len(band_names) else f"band{int(band_idx)}"
            for band_idx, _source_idx in members
        ]
        ref_band, ref_source = (
            next(((band_idx, source_idx) for band_idx, source_idx in members if int(band_idx) == 2), members[0])
        )
        ref_center = centers_by_band[int(ref_band)][int(ref_source), :2].astype(float).tolist()
        components.append(
            {
                "members": [[int(band_idx), int(source_idx)] for band_idx, source_idx in members],
                "member_centers": member_centers,
                "member_bands": member_band_names,
                "center": ref_center,
                "reference_band": int(ref_band),
                "link_method": "adjacent_mutual_nearest",
            }
        )
    return components
