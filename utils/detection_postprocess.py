"""Peak finding and adjacent-band source linking from dense predictions."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from utils.train_ops_utils import (
    cellect_confidence_smooth_2d as _cellect_confidence_smooth_2d,
    confidence_detection_score as _confidence_detection_score,
    refine_peak_coordinates as _refine_peak_coordinates,
)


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
        foreground_gate = torch.ones_like(center_score, dtype=torch.bool)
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
            "foreground_gate_active": False,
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
    foreground_gate = torch.ones_like(center_score, dtype=torch.bool)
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
        "foreground_gate_active": False,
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
