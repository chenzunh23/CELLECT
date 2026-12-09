"""Evaluation catalogs, prediction visualizations, and W&B epoch metrics."""
from __future__ import annotations

from utils.detection_metadata import sample_band_name, valid_predictions
import csv
import json
from pathlib import Path
from typing import Sequence, Tuple
import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from sam_backbone.losses import prompt_pred_ratio
from astro_train_data import _expand_path
from astro_train_ops import (
    LossWeights,
    active_mask_loss_keys,
    detect_centers,
    detect_centers_with_en,
    detect_centers_with_ex_link,
    model_forward_with_batch_context,
    unwrap_model,
)
from utils.train_eval_utils import (
    as_numpy_centers as _as_numpy_centers,
    as_numpy_ids as _as_numpy_ids,
    as_numpy_mask as _as_numpy_mask,
    band_name as _band_name,
    flat_per_band_outputs as _flat_per_band_outputs,
    format_float as _format_float,
    greedy_point_mapping as _greedy_point_mapping,
    point_in_mask_np as _point_in_mask_np,
    radec_from_wcs as _radec_from_wcs,
    wcs_for_path as _wcs_for_path,
)


@torch.no_grad()
def _write_eval_sources_csv(
    model: nn.Module,
    loader: DataLoader,
    path: Path,
    *,
    device: torch.device,
    fits_hdu: int,
    threshold: float,
    nms_radius: int,
    confidence_score: str,
    use_ordinal_expectation: bool,
    debug_ordinal_expectation: bool,
    center_refinement: str,
    center_refinement_radius: int,
    match_radius: float,
    pixel_scale_arcsec: float,
    use_en_postprocess: bool,
    en_candidate_count: int,
    en_threshold: float,
    use_ex_link_postprocess: bool,
    ex_link_threshold: float,
    ex_band_pairs: Sequence[Tuple[int, int]] | None,
    band_names: Sequence[str],
    show_progress: bool,
) -> int:
    model.eval()
    base_model = unwrap_model(model)
    rows: list[dict[str, object]] = []
    wcs_cache: dict[tuple[str, int], object] = {}
    source_id = 0

    def append_row(
        batch: dict[str, object],
        item_idx: int,
        source_type: str,
        x: float,
        y: float,
        *,
        band_idx: int,
        source_index: int,
        member_count: int = 1,
        member_bands: str = "",
        member_centers: object = "",
        match_info: dict[str, object] | None = None,
    ) -> None:
        nonlocal source_id
        def _mask_at(mask_key: str, band_mask_key: str) -> bool:
            mask_obj: object | None = None
            if band_idx >= 0 and band_mask_key in batch:
                band_masks = batch[band_mask_key]  # type: ignore[index]
                try:
                    mask_obj = band_masks[item_idx, band_idx]  # type: ignore[index]
                except Exception:
                    mask_obj = None
            if mask_obj is None and mask_key in batch:
                masks = batch[mask_key]  # type: ignore[index]
                try:
                    mask_obj = masks[item_idx]  # type: ignore[index]
                except Exception:
                    mask_obj = None
            if mask_obj is None:
                return False
            try:
                mask_np = mask_obj.detach().cpu().numpy().astype(bool)  # type: ignore[attr-defined]
            except Exception:
                mask_np = np.asarray(mask_obj, dtype=bool)
            if mask_np.ndim != 2:
                return False
            xi = int(round(float(x)))
            yi = int(round(float(y)))
            if xi < 0 or yi < 0 or yi >= mask_np.shape[0] or xi >= mask_np.shape[1]:
                return False
            return bool(mask_np[yi, xi])

        image_paths = batch["image_paths"][item_idx]  # type: ignore[index]
        image_path = ""
        if isinstance(image_paths, (list, tuple)) and image_paths:
            safe_band_idx = min(max(int(band_idx), 0), len(image_paths) - 1)
            image_path = str(image_paths[safe_band_idx])
        wcs = _wcs_for_path(image_path, fits_hdu, wcs_cache) if image_path else None
        ra_deg, dec_deg = _radec_from_wcs(wcs, x, y)
        x0 = int(batch["x0"][item_idx])  # type: ignore[index]
        y0 = int(batch["y0"][item_idx])  # type: ignore[index]
        match_info = match_info or {}
        match_x = match_info.get("match_x_local", "")
        match_y = match_info.get("match_y_local", "")
        match_ra_deg = float("nan")
        match_dec_deg = float("nan")
        if match_x != "" and match_y != "":
            match_ra_deg, match_dec_deg = _radec_from_wcs(wcs, float(match_x), float(match_y))
        strict_center_only = _mask_at("strict_center_only_mask", "band_strict_center_only_mask")
        strict_ignored = _mask_at("strict_ignore_mask", "band_strict_ignore_mask")
        ignored = _mask_at("ignore_mask", "band_ignore_mask")
        ordinary_ignored = ignored
        source_id += 1
        rows.append(
            {
                "source_id": source_id,
                "record": batch["name"][item_idx],  # type: ignore[index]
                "tract": batch["tract"][item_idx],  # type: ignore[index]
                "patch": batch["patch"][item_idx],  # type: ignore[index]
                "tile_name": batch["tile_name"][item_idx],  # type: ignore[index]
                "source_type": source_type,
                "source_index": int(source_index),
                "band": sample_band_name(batch, item_idx, band_idx, band_names) if band_idx >= 0 else "",
                "band_index": int(band_idx) if band_idx >= 0 else "",
                "x_local": _format_float(x, 6),
                "y_local": _format_float(y, 6),
                "x_parent": _format_float(float(x0) + float(x), 6),
                "y_parent": _format_float(float(y0) + float(y), 6),
                "ra_deg": _format_float(ra_deg, 10),
                "dec_deg": _format_float(dec_deg, 10),
                "ignored_by_mask": int(ignored),
                "ordinary_ignore": int(ordinary_ignored),
                "strict_center_only": int(strict_center_only),
                "strict_ignore": int(strict_ignored),
                "eval_excluded_by_mask": int(ignored),
                "match_status": match_info.get("match_status", ""),
                "matched_catalog": match_info.get("matched_catalog", ""),
                "matched_source_id": match_info.get("matched_source_id", ""),
                "matched_source_index": match_info.get("matched_source_index", ""),
                "match_distance_pix": match_info.get("match_distance_pix", ""),
                "match_distance_arcsec": match_info.get("match_distance_arcsec", ""),
                "matched_x_local": _format_float(float(match_x), 6) if match_x != "" else "",
                "matched_y_local": _format_float(float(match_y), 6) if match_y != "" else "",
                "matched_x_parent": _format_float(float(x0) + float(match_x), 6) if match_x != "" else "",
                "matched_y_parent": _format_float(float(y0) + float(match_y), 6) if match_y != "" else "",
                "matched_ra_deg": _format_float(match_ra_deg, 10),
                "matched_dec_deg": _format_float(match_dec_deg, 10),
                "member_count": int(member_count),
                "member_bands": member_bands,
                "member_centers": json.dumps(member_centers) if member_centers else "",
                "image_path": image_path,
            }
        )

    def _batch_centers(batch: dict[str, object], item_idx: int, band_idx: int, key: str, band_key: str) -> np.ndarray:
        if band_idx >= 0 and band_key in batch:
            try:
                return _as_numpy_centers(batch[band_key][item_idx][band_idx])  # type: ignore[index]
            except Exception:
                pass
        if key in batch:
            try:
                return _as_numpy_centers(batch[key][item_idx])  # type: ignore[index]
            except Exception:
                pass
        return np.zeros((0, 2), dtype=np.float32)

    def _batch_ids(batch: dict[str, object], item_idx: int, band_idx: int) -> np.ndarray:
        if band_idx >= 0 and "band_ids" in batch:
            try:
                return _as_numpy_ids(batch["band_ids"][item_idx][band_idx])  # type: ignore[index]
            except Exception:
                pass
        if "ids" in batch:
            try:
                return _as_numpy_ids(batch["ids"][item_idx])  # type: ignore[index]
            except Exception:
                pass
        return np.zeros((0,), dtype=np.int64)

    def _batch_mask(batch: dict[str, object], item_idx: int, band_idx: int, key: str, band_key: str) -> np.ndarray | None:
        if band_idx >= 0 and band_key in batch:
            try:
                return _as_numpy_mask(batch[band_key][item_idx, band_idx])  # type: ignore[index]
            except Exception:
                pass
        if key in batch:
            try:
                return _as_numpy_mask(batch[key][item_idx])  # type: ignore[index]
            except Exception:
                pass
        return None

    def _match_infos_for_predictions(
        batch: dict[str, object],
        item_idx: int,
        band_idx: int,
        pred_xy: np.ndarray,
    ) -> list[dict[str, object]]:
        pred_xy = _as_numpy_centers(pred_xy)
        scales = batch.get("pixel_scale_arcsec")
        scale = scales[item_idx] if scales is not None else None
        scale = float(scale) if scale is not None else float(pixel_scale_arcsec)
        clean_xy = _batch_centers(batch, item_idx, band_idx, "centers", "band_centers")
        ordinary_xy = _batch_centers(batch, item_idx, band_idx, "ignore_centers", "band_ignore_centers")
        strict_center_xy = _batch_centers(
            batch,
            item_idx,
            band_idx,
            "strict_center_only_centers",
            "band_strict_center_only_centers",
        )
        strict_ignore_xy = _batch_centers(batch, item_idx, band_idx, "strict_ignore_centers", "band_strict_ignore_centers")
        ordinary_xy = np.unique(
            np.concatenate([ordinary_xy, strict_ignore_xy], axis=0),
            axis=0,
        ).astype(np.float32)
        clean_ids = _batch_ids(batch, item_idx, band_idx)
        clean_mask = _batch_mask(batch, item_idx, band_idx, "clean_mask", "band_clean_mask")
        background_mask = _batch_mask(batch, item_idx, band_idx, "background_mask", "band_background_mask")
        clean_map, clean_dist = _greedy_point_mapping(pred_xy, clean_xy, match_radius)
        unmatched = [idx for idx in range(len(pred_xy)) if idx not in clean_map]
        if unmatched:
            unmatched_xy = pred_xy[np.asarray(unmatched, dtype=np.int64)]
            ordinary_rel_map, ordinary_rel_dist = _greedy_point_mapping(unmatched_xy, ordinary_xy, match_radius)
            ordinary_map = {unmatched[rel_idx]: gt_idx for rel_idx, gt_idx in ordinary_rel_map.items()}
            ordinary_dist = {unmatched[rel_idx]: dist for rel_idx, dist in ordinary_rel_dist.items()}
        else:
            ordinary_map = {}
            ordinary_dist = {}

        infos: list[dict[str, object]] = []
        for pred_idx, xy in enumerate(pred_xy):
            info: dict[str, object] = {
                "match_status": "unmatched",
                "matched_catalog": "",
                "matched_source_id": "",
                "matched_source_index": "",
                "match_distance_pix": "",
                "match_distance_arcsec": "",
                "match_x_local": "",
                "match_y_local": "",
            }
            if pred_idx in clean_map:
                gt_idx = clean_map[pred_idx]
                info["match_status"] = "clean_tp"
                info["matched_catalog"] = "clean"
                info["matched_source_index"] = int(gt_idx)
                if gt_idx < len(clean_ids):
                    info["matched_source_id"] = str(clean_ids[gt_idx])
                info["match_distance_pix"] = _format_float(clean_dist[pred_idx], 6)
                info["match_distance_arcsec"] = _format_float(clean_dist[pred_idx] * scale, 6)
                info["match_x_local"] = float(clean_xy[gt_idx, 0])
                info["match_y_local"] = float(clean_xy[gt_idx, 1])
            elif pred_idx in ordinary_map:
                gt_idx = ordinary_map[pred_idx]
                info["match_status"] = "ordinary_ignore_tp"
                info["matched_catalog"] = "ordinary_ignore"
                info["matched_source_index"] = int(gt_idx)
                info["match_distance_pix"] = _format_float(ordinary_dist[pred_idx], 6)
                info["match_distance_arcsec"] = _format_float(ordinary_dist[pred_idx] * scale, 6)
                info["match_x_local"] = float(ordinary_xy[gt_idx, 0])
                info["match_y_local"] = float(ordinary_xy[gt_idx, 1])
            elif _point_in_mask_np(clean_mask, xy[0], xy[1]) or _point_in_mask_np(background_mask, xy[0], xy[1]):
                info["match_status"] = "fp_clean_background"
            else:
                info["match_status"] = "fp_outside_eval_region"
            infos.append(info)
        return infos

    for batch in tqdm(loader, desc="eval-csv", leave=False, disable=not show_progress):
        image = batch["image"].to(device=device, dtype=torch.float32, non_blocking=True)  # type: ignore[union-attr]
        outputs = model_forward_with_batch_context(model, image, batch)
        per_band_outputs = outputs["confidence"].ndim == 5
        if per_band_outputs and use_ex_link_postprocess and hasattr(base_model, "EX"):
            pred_list, components_all = detect_centers_with_ex_link(
                base_model,
                outputs,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
                match_radius=match_radius,
                candidate_count=en_candidate_count,
                ex_threshold=ex_link_threshold,
                center_refinement=center_refinement,
                center_refinement_radius=center_refinement_radius,
                use_en_postprocess=use_en_postprocess,
                en_threshold=en_threshold,
                band_pairs=ex_band_pairs,
            )
            for item_idx, pred_xy in enumerate(pred_list):
                pred_arr = np.asarray(pred_xy, dtype=np.float32).reshape(-1, 2)
                components = components_all[item_idx] if item_idx < len(components_all) else []
                linked_band_indices: list[int] = []
                for source_index in range(len(pred_arr)):
                    component = components[source_index] if source_index < len(components) else {}
                    members = component.get("members", []) if isinstance(component, dict) else []
                    linked_band_indices.append(int(members[0][0]) if members else 0)
                linked_match_infos = [
                    _match_infos_for_predictions(batch, item_idx, band_idx, pred_arr[idx : idx + 1])[0]
                    for idx, band_idx in enumerate(linked_band_indices)
                ]
                for source_index, xy in enumerate(pred_arr):
                    component = components[source_index] if source_index < len(components) else {}
                    members = component.get("members", []) if isinstance(component, dict) else []
                    band_idx = int(members[0][0]) if members else 0
                    member_centers = component.get("member_centers", "") if isinstance(component, dict) else ""
                    member_band_names = []
                    if isinstance(members, list):
                        member_band_names = [_band_name(int(item[0]), band_names) for item in members]
                    append_row(
                        batch,
                        item_idx,
                        "linked",
                        float(xy[0]),
                        float(xy[1]),
                        band_idx=band_idx,
                        source_index=source_index,
                        member_count=len(members) if members else 1,
                        member_bands=",".join(member_band_names),
                        member_centers=member_centers,
                        match_info=linked_match_infos[source_index],
                    )
            continue

        band_count = int(outputs["confidence"].shape[1]) if per_band_outputs else 0
        if use_en_postprocess and hasattr(base_model, "EN"):
            pred_list = detect_centers_with_en(
                base_model,
                outputs,
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
                match_radius=match_radius,
                candidate_count=en_candidate_count,
                en_threshold=en_threshold,
                center_refinement=center_refinement,
                center_refinement_radius=center_refinement_radius,
            )
        elif per_band_outputs:
            pred_list = detect_centers(
                _flat_per_band_outputs(outputs),
                threshold=threshold,
                nms_radius=nms_radius,
                confidence_score=confidence_score,
                use_ordinal_expectation=use_ordinal_expectation,
                debug_ordinal_expectation=debug_ordinal_expectation,
                center_refinement=center_refinement,
                center_refinement_radius=center_refinement_radius,
            )
        else:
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

        for list_idx, pred_xy in enumerate(pred_list):
            item_idx = list_idx // band_count if band_count else list_idx
            band_idx = list_idx % band_count if band_count else 0
            source_type = "band" if band_count else "fused"
            pred_arr = valid_predictions(pred_xy, batch, item_idx, band_idx)
            match_infos = _match_infos_for_predictions(batch, item_idx, band_idx, pred_arr)
            for source_index, xy in enumerate(pred_arr):
                append_row(
                    batch,
                    item_idx,
                    source_type,
                    float(xy[0]),
                    float(xy[1]),
                    band_idx=band_idx,
                    source_index=source_index,
                    member_bands=sample_band_name(batch, item_idx, band_idx, band_names) if band_count else "",
                    match_info=match_infos[source_index],
                )

    fieldnames = [
        "source_id",
        "record",
        "tract",
        "patch",
        "tile_name",
        "source_type",
        "source_index",
        "band",
        "band_index",
        "x_local",
        "y_local",
        "x_parent",
        "y_parent",
        "ra_deg",
        "dec_deg",
        "ignored_by_mask",
        "ordinary_ignore",
        "strict_center_only",
        "strict_ignore",
        "eval_excluded_by_mask",
        "match_status",
        "matched_catalog",
        "matched_source_id",
        "matched_source_index",
        "match_distance_pix",
        "match_distance_arcsec",
        "matched_x_local",
        "matched_y_local",
        "matched_x_parent",
        "matched_y_parent",
        "matched_ra_deg",
        "matched_dec_deg",
        "member_count",
        "member_bands",
        "member_centers",
        "image_path",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def _write_linking_metrics_json(path: Path, det_metrics: dict[str, object], *, epoch: int | None = None) -> bool:
    link_metrics = det_metrics.get("link_metrics")
    if not isinstance(link_metrics, dict):
        return False
    payload: dict[str, object] = {
        "epoch": epoch,
        "link_metrics": link_metrics,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return True


def _wandb_epoch_loss_metrics(metrics: dict[str, float], active_weights: LossWeights, *, args, ex_enabled, en_enabled) -> dict[str, float]:
    filtered: dict[str, float] = {
        "total": float(metrics["total"]),
    }
    if float(active_weights.confidence_outer_weight) > 0.0 and "confidence" in metrics:
        filtered["confidence"] = float(metrics["confidence"])
        for name in ("confidence_ce", "confidence_cumulative"):
            if name in metrics:
                filtered[name] = float(metrics[name])
    if float(active_weights.segmentation_outer_weight) > 0.0 and "seg" in metrics:
        filtered["seg"] = float(metrics["seg"])
    if float(active_weights.shape_outer_weight) > 0.0 and "shape" in metrics:
        filtered["shape"] = float(metrics["shape"])
    if float(active_weights.center_position) > 0.0 and "center" in metrics:
        filtered["center"] = float(metrics["center"])
    if args.proposal_mode=='heatmap' and active_weights.offset_loss_weight>0 and 'center' in metrics:
        filtered['offset']=float(metrics.get('offset',metrics['center']))
    if float(active_weights.small_shape_loss_weight) > 0.0 and "small_shape" in metrics:
        filtered["small_shape"] = float(metrics["small_shape"])
    if float(active_weights.style_router_loss_weight) > 0.0 and "style_router" in metrics:
        filtered["style_router"] = float(metrics["style_router"])
    if bool(args.enable_triplet) and float(active_weights.triplet_outer_weight) > 0.0 and "triplet" in metrics:
        filtered["triplet"] = float(metrics["triplet"])
    if bool(ex_enabled) and float(active_weights.matcher_outer_weight) > 0.0 and "ex_class" in metrics:
        filtered["ex_class"] = float(metrics["ex_class"])
    if bool(en_enabled) and float(active_weights.matcher_outer_weight) > 0.0 and "en_class" in metrics:
        filtered["en_class"] = float(metrics["en_class"])
    active_mask_keys = active_mask_loss_keys(active_weights)
    if float(active_weights.mask_outer_weight) > 0.0 and active_mask_keys and "mask" in metrics:
        filtered["mask"] = float(metrics["mask"])
        if "mask_gt" in metrics:
            filtered["mask_gt"] = float(metrics["mask_gt"])
        if "mask_pred" in metrics:
            filtered["mask_pred"] = float(metrics["mask_pred"])
        if "mask_prompts" in metrics:
            filtered["mask_prompts"] = float(metrics["mask_prompts"])
        if "mask_gt_prompts" in metrics:
            filtered["mask_gt_prompts"] = float(metrics["mask_gt_prompts"])
        if "mask_pred_prompts" in metrics:
            filtered["mask_pred_prompts"] = float(metrics["mask_pred_prompts"])
        for key in active_mask_keys:
            metric_key = f"mask_{key}"
            if metric_key in metrics:
                filtered[metric_key] = float(metrics[metric_key])
    # Group means are normalized within GT/pred pools (not contributions
    # to the mixed loss). Counts distinguish zero loss from no targets.
    filtered.update({key: float(value) for key, value in metrics.items()
        if key.startswith(("mask_gt_", "mask_pred_")) or key == "mask_actual_pred_fraction"})
    return filtered


def create_prediction_recorder(args, out_dir, *, distributed, world_size):
    prediction_recorder = None
    if args.prediction_trace_script:
        import importlib.util
        spec = importlib.util.spec_from_file_location('external_prediction_trace', _expand_path(args.prediction_trace_script))
        plugin = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plugin)
        trace_error = None
        try:
            prediction_recorder = plugin.Recorder(config=args.prediction_trace_probes,
                output_dir=args.prediction_trace_output or str(out_dir/'prediction_trace'),
                epochs=args.prediction_trace_epochs, start_step=args.prediction_trace_start_step,
                end_step=args.prediction_trace_end_step, interval=args.prediction_trace_interval)
        except Exception as exc:
            trace_error = repr(exc)
        trace_errors = [trace_error]
        if distributed:
            trace_errors = [None] * world_size
            dist.all_gather_object(trace_errors, trace_error)
        if any(trace_errors):raise RuntimeError(f'Prediction trace initialization failed: {trace_errors}')
    return prediction_recorder


def wandb_epoch_metrics(record, *, step, weights, args, ex_enabled, en_enabled, run_detect):
    """Publish epoch metrics using the same loss weights and counts as the local epoch record."""
    predicted = prompt_pred_ratio(record["epoch"], weights)
    metrics = {
        "epoch": int(record["epoch"]),
        "iteration": int(step),
        "prompt/predicted_ratio": predicted,
        "prompt/gt_ratio": 1.0 - predicted,
        "mask/effective_outer_weight": record["mask_effective_outer_weight"],
        "proposal/frozen": float(record["proposal_frozen"]),
        "proposal/encoder_frozen": float(record["encoder_frozen"]),
        "sam_phase2/active": float(record["sam_phase2_active"]),
        "lr/epoch/default": float(record["lr"]),
    }
    for name, value in record["proposal_loss_weights"].items():
        metrics[f"proposal/{name}_loss_weight"] = value
    for split in ("train", "val"):
        active = _wandb_epoch_loss_metrics(record[split], weights, args=args,
                                          ex_enabled=ex_enabled, en_enabled=en_enabled)
        metrics.update({f"{split}/epoch/{key}": value for key, value in active.items()})
    metrics.update({f"lr/epoch/{name}": value for name, value in record["lr_groups"].items()})
    if "lr_schedule" in record:
        metrics["lr_schedule/step_count"] = int(record["lr_schedule"].get("step_count", 0))
    if run_detect:
        detection = record["detection"]
        for band, bucket in {"overall": detection.get("overall", {}), **detection.get("per_band", {})}.items():
            for key, value in bucket.items():
                if isinstance(value, (int, float)):
                    metrics[f"detection/val/{band}/{key}"] = float(value)
    return metrics
