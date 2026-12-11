"""Data, model, optimizer and training lifecycle for the argparse training CLI.

The entry point owns process setup and output locking; this module owns all
pipeline construction and the epoch-boundary resume/checkpoint contract.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from astro_cellect2d import (
    AstroUNet2D,
    FusedEncoderMultiBandAstroCELLECT2D,
    MultiBandAstroCELLECT2D,
)
from sam_backbone import build_sam_cellect2d
from sam_backbone.losses import mask_outer_weight_for_epoch
from astro_train_data import (
    AstroCutoutDataset,
    CutoutRecord,
    _expand_path,
    _record_name_aliases,
    collate_cutouts,
    discover_cutout_records,
    split_records,
)
from astro_train_zarr_data import (
    ZarrChunkBatchIterableDataset,
    ZarrChunkLocalBatchSampler,
    ZarrCutoutDataset,
    discover_zarr_image_records,
    discover_zarr_image_bands,
    zarr_image_input_roots,
    discover_zarr_records,
    zarr_passthrough_batch,
)
from astro_train_ops import (
    LEGACY_LOSS_WEIGHT_KEYS,
    LossWeights,
    run_epoch,
    validate_epoch,
)
from utils.gradient_debug import create_gradient_debugger
from utils.hang_debug import register_worker_stack_dump
from utils.training_reports import (
    _write_eval_sources_csv,
    _write_linking_metrics_json,
    create_prediction_recorder,
    wandb_epoch_metrics,
)
from utils.train_eval_utils import (
    WarmupStepIterationLR,
    HoldCosineEpochLR,
    HoldCosineIterationLR,
    checkpoint_payload as _checkpoint_payload,
    filter_records_by_patches as _filter_records_by_patches,
    parse_patch_specs as _parse_patch_specs,
    record_patch_label as _record_patch_label,
    sam_optimizer_param_groups,
    sync_distributed as _sync_distributed,
    wrap_ddp as _wrap_ddp,
)
from utils.training_resume import (
    atomic_save,
    capture_rng,
    gather_rng,
    records_digest,
    restore_rng,
    restore_training,
    training_state,
)
from utils.training_monitoring import (
    _init_wandb_or_disable,
    _log_training_wandb,
    _finish_wandb_run,
)


def _dataset_source_filter(values: Sequence[str]) -> Optional[set[str]]:
    sources = {str(value).strip().lower() for value in values if str(value).strip()}
    if not sources or "all" in sources or "*" in sources:
        return None
    return sources


def _filter_records_by_dataset_sources(records, values: Sequence[str]):
    sources = _dataset_source_filter(values)
    if sources is None:
        return list(records)
    return [
        rec
        for rec in records
        if str(getattr(rec, "dataset_source", "coadd") or "coadd").lower() in sources
    ]


def _runtime_unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap DDP helper layers while preserving torch.compile runtime wrappers."""

    current = model
    while True:
        if hasattr(current, "module"):
            current = current.module  # type: ignore[assignment]
            continue
        if hasattr(current, "_ddp_wrapped_model"):
            current = current._ddp_wrapped_model  # type: ignore[attr-defined,assignment]
            continue
        return current


def _compile_sam_runtime_model(
    model: nn.Module, args: argparse.Namespace, *, is_main: bool
) -> nn.Module:
    if not bool(getattr(args, "sam_compile", False)):
        return model
    if str(getattr(args, "model_variant", "")) != "sam_per_band":
        if is_main:
            print(
                "WARNING: --sam-compile is only used with --model-variant sam_per_band; ignoring."
            )
        return model
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        raise RuntimeError("--sam-compile requires a PyTorch build with torch.compile")
    kwargs: dict[str, object] = {
        "backend": str(getattr(args, "sam_compile_backend", "inductor")),
        "fullgraph": bool(getattr(args, "sam_compile_fullgraph", False)),
    }
    if bool(getattr(args, "sam_dynamic_image_size", False)):
        kwargs["dynamic"] = True
    mode = str(getattr(args, "sam_compile_mode", "default"))
    if mode and mode != "default":
        kwargs["mode"] = mode
    if is_main:
        print(
            "Compiling SAM runtime model with torch.compile "
            f"(backend={kwargs['backend']}, mode={mode}, fullgraph={kwargs['fullgraph']}). "
            "Checkpoints will still store the uncompiled state_dict."
        )
    return compile_fn(model, **kwargs)


def _compile_sam_mask_decoder_modules(
    model: nn.Module, args: argparse.Namespace, *, is_main: bool
) -> nn.Module:
    if not bool(getattr(args, "sam_compile_mask_decoder", False)):
        return model
    if str(getattr(args, "model_variant", "")) != "sam_per_band":
        if is_main:
            print(
                "WARNING: --sam-compile-mask-decoder is only used with --model-variant sam_per_band; ignoring."
            )
        return model
    compile_fn = getattr(torch, "compile", None)
    if compile_fn is None:
        raise RuntimeError("--sam-compile-mask-decoder requires a PyTorch build with torch.compile")
    kwargs: dict[str, object] = {
        "backend": str(getattr(args, "sam_compile_backend", "inductor")),
        "fullgraph": bool(getattr(args, "sam_compile_fullgraph", False)),
    }
    if bool(getattr(args, "sam_dynamic_image_size", False)):
        kwargs["dynamic"] = True
    mode = str(getattr(args, "sam_compile_mode", "default"))
    if mode and mode != "default":
        kwargs["mode"] = mode
    base_model = _runtime_unwrap_model(model)
    compiled: list[str] = []
    for name in ("prompt_encoder", "mask_decoder"):
        module = getattr(base_model, name, None)
        if isinstance(module, nn.Module):
            setattr(base_model, name, compile_fn(module, **kwargs))
            compiled.append(name)
    if is_main:
        print(
            "Compiling SAM mask-loss decoder modules with torch.compile "
            f"(modules={compiled}, backend={kwargs['backend']}, mode={mode}, fullgraph={kwargs['fullgraph']}).",
            flush=True,
        )
    return model


def build_loss_weights(args) -> LossWeights:
    weights = LossWeights(
        confidence_outer_weight=float(args.confidence_loss_weight),
        confidence_pos_weight=float(args.confidence_pos_weight),
        confidence_loss_mode=str(args.confidence_loss_mode),
        heatmap_loss=args.heatmap_loss,
        heatmap_sigma=args.heatmap_sigma,
        heatmap_sigma_mode=args.heatmap_sigma_mode,
        heatmap_sigma_min=args.heatmap_sigma_min,
        heatmap_sigma_max=args.heatmap_sigma_max,
        heatmap_boundary_tolerance=args.heatmap_boundary_tolerance,
        heatmap_psf_ee_root=args.heatmap_psf_ee_root,
        offset_center_size=args.offset_center_size,
        offset_loss_weight=args.offset_loss_weight,
        confidence_ce_weights=tuple((float(v) for v in args.confidence_ce_weights)),
        confidence_cumulative_weight=float(args.confidence_cumulative_weight),
        style_router_loss_weight=float(args.style_router_loss_weight)
        if bool(args.sam_encoder_style_prompt)
        else 0.0,
        small_shape_loss_weight=float(args.small_shape_loss_weight),
        small_shape_area_min=float(args.small_shape_area_min),
        small_shape_area_tau=float(args.small_shape_area_tau),
        small_shape_ordinal_threshold=float(args.small_shape_ordinal_threshold),
        small_shape_scope=str(args.small_shape_scope),
        shape_outer_weight=float(args.shape_loss_weight),
        shape_loss_mode=str(args.shape_loss_mode),
        shape_center_size=int(args.shape_center_size),
        shape_geometry_loss=str(args.shape_geometry_loss),
        shape_angle_weight=float(args.shape_angle_weight),
        mask_outer_weight=float(args.mask_loss_weight),
        mask_loss_warmup_epochs=int(args.mask_loss_warmup_epochs),
        mask_dice=float(args.mask_dice_weight),
        mask_bce=float(args.mask_bce_weight),
        mask_supervision_weight=float(args.mask_supervision_weight),
        mask_outside_kron_scale=float(args.mask_outside_kron_scale),
        mask_centroid=float(args.mask_centroid_weight),
        mask_moment=float(args.mask_moment_weight),
        mask_moment_match_radius=float(args.mask_moment_match_radius),
        mask_hsc_area_ratio_lower=float(args.mask_hsc_area_ratio_lower),
        mask_hsc_area_ratio_upper=float(args.mask_hsc_area_ratio_upper),
        mask_outside=float(args.mask_outside_weight),
        mask_min_area=float(args.mask_min_area_weight),
        mask_max_area=float(args.mask_max_area_weight),
        mask_pred_iou=float(args.mask_pred_iou_weight),
        mask_stability=float(args.mask_stability_weight),
        mask_unmatched_prompt=float(args.mask_unmatched_prompt_weight),
        center_only_shape_factor=float(args.center_only_shape_factor),
        mask_min_area_px=float(args.mask_min_area_px),
        mask_area_ratio_lower=float(args.mask_area_ratio_lower),
        mask_area_ratio_upper=float(args.mask_area_ratio_upper),
        mask_max_area_ratio=float(args.mask_max_area_ratio),
        mask_pred_iou_thresh=float(args.mask_pred_iou_thresh),
        mask_stability_score_thresh=float(args.mask_stability_score_thresh),
        mask_stability_score_offset=float(args.mask_stability_score_offset),
        mask_stability_temperature=float(args.mask_stability_temperature),
        mask_prompt_gt_epochs=int(args.mask_prompt_gt_epochs),
        mask_prompt_pred_epoch=int(args.mask_prompt_pred_epoch),
        mask_max_gt_per_sample=int(args.mask_max_gt_per_sample),
        mask_max_pred_per_sample=int(args.mask_max_pred_per_sample),
        mask_prompt_chunk_size=int(args.mask_prompt_chunk_size),
        mask_multimask=not bool(args.disable_mask_multimask),
        mask_selection=str(args.mask_selection),
        mask_prompt_center_only=bool(args.mask_prompt_center_only),
    )
    return weights


@dataclass
class DataBundle:
    """Loaders and record provenance; worker-owned Zarr needs no map datasets."""

    train_loader: DataLoader | None = None
    val_loader: DataLoader | None = None
    records: list[CutoutRecord] = field(default_factory=list)
    train_records: list[CutoutRecord] = field(default_factory=list)
    val_records: list[CutoutRecord] = field(default_factory=list)
    train_epoch_setter: object | None = None
    train_ds: AstroCutoutDataset | ZarrCutoutDataset | None = None
    val_ds: AstroCutoutDataset | ZarrCutoutDataset | None = None
    num_val_local: int = 0
    train_patch_specs: set[str] = field(default_factory=set)
    val_patch_specs: set[str] = field(default_factory=set)
    targets_dir: Path | None = None
    image_cache_dir: Path | None = None
    band_reference_root: Path | None = None
    root: Path | None = None
    use_zarr_worker_chunks: bool = False
    common_ds: dict[str, object] = field(default_factory=dict, repr=False)

    def gradient_dataset(self, args):
        """Construct a map dataset only when a gradient probe actually needs it."""
        if self.train_ds is None:
            dataset_cls = ZarrCutoutDataset if args.data_format == "zarr" else AstroCutoutDataset
            self.train_ds = dataset_cls(self.train_records, augment=True, **self.common_ds)
        return self.train_ds


def _make_dataloader(
    dataset,
    args,
    *,
    out_dir,
    rank,
    batch_size,
    shuffle=False,
    sampler=None,
    batch_sampler=None,
    collate_fn=collate_cutouts,
) -> DataLoader:
    """One worker/runtime policy for iterable, chunk-batched and map datasets."""
    kwargs = dict(
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=bool(args.pin_memory),
    )
    if batch_sampler is not None:
        kwargs["batch_sampler"] = batch_sampler
    else:
        kwargs["batch_size"] = batch_size
        if batch_size is not None:
            kwargs.update(shuffle=bool(shuffle and sampler is None), sampler=sampler)
    if int(args.num_workers) > 0:
        kwargs.update(
            persistent_workers=bool(args.persistent_workers),
            prefetch_factor=max(1, int(args.prefetch_factor)),
            multiprocessing_context=args.loader_start_method,
        )
        if args.gradient_debug and args.gradient_debug_hang_timeout > 0:
            kwargs["worker_init_fn"] = partial(
                register_worker_stack_dump,
                output_dir=str(out_dir / "gradient_debug" / "hang_stacks"),
                rank=rank,
            )
    if args.save_optimizer_state:
        kwargs["generator"] = torch.Generator().manual_seed(int(args.seed) + int(rank))
    return DataLoader(dataset, **kwargs)


def _check_chunk_batches(setter, args, *, rank, is_main, worker_owned):
    if setter is None or not is_main:
        return
    label = "worker-owned iterator" if worker_owned else "chunk-local sampler"
    if len(setter) == 0:
        raise ValueError(
            f"Zarr {label} produced 0 batches. batch_size={args.batch_size}, "
            f"zarr_drop_last={args.zarr_drop_last}, "
            f"max_local_chunk_size={setter.max_local_chunk_size()}. "
            "Use a smaller batch size, disable --zarr-drop-last, or regenerate larger chunks."
        )
    incomplete = (
        setter.incomplete_batch_count()
        if worker_owned
        else sum(len(batch) < int(args.batch_size) for batch in setter)
    )
    if incomplete:
        message = (
            f"WARNING: Zarr {label} emits {incomplete} incomplete train batch(es) "
            f"on rank {rank}; batch-size changes can trigger torch.compile recompilation."
        )
        if (args.sam_compile or args.sam_compile_mask_decoder) and not args.zarr_drop_last:
            message += " Add --zarr-drop-last for compile-heavy runs."
        print(message, flush=True)


def build_dataloaders(args, *, root, out_dir, distributed, rank, world_size, is_main) -> DataBundle:
    reference_dir = _expand_path(args.reference_dir) if args.reference_dir else None
    cutout_dir = _expand_path(args.cutout_dir) if args.cutout_dir else None
    band_reference_root = (
        _expand_path(args.band_reference_root) if args.band_reference_root else None
    )
    targets_dir = _expand_path(args.targets_dir) if args.targets_dir else root / "targets"
    if not targets_dir.exists():
        targets_dir = None
    image_cache_dir = _expand_path(args.image_cache_dir) if args.image_cache_dir else None
    eval_patch_specs = _parse_patch_specs(args.eval_patches, args.eval_patches_file)
    train_patch_specs = _parse_patch_specs(args.train_patches, args.train_patches_file)
    val_patch_specs = _parse_patch_specs(args.val_patches, args.val_patches_file)
    explicit_train_val_patches = args.mode == "train" and (
        bool(train_patch_specs) or bool(val_patch_specs)
    )
    discover_max_records = (
        None
        if ((args.mode == "eval" and eval_patch_specs) or explicit_train_val_patches)
        else args.max_records
    )
    if list(args.bands) == ["all"]:
        if args.data_format != "zarr" or not args.zarr_random_image_batches:
            raise ValueError("--bands all requires image-level Zarr")
        args.bands = discover_zarr_image_bands(
            root, hsc_root=args.hsc_zarr_root, space_root=args.space_zarr_root
        )
        if not args.bands:
            raise RuntimeError("No completed image-level stores found")
        if is_main:
            print(f"Discovered filters: {args.bands}")
    if args.data_format == "zarr":
        if reference_dir is not None or cutout_dir is not None or band_reference_root is not None:
            raise ValueError(
                "--reference-dir/--cutout-dir/--band-reference-root are legacy-only options"
            )
        if bool(args.zarr_random_image_batches):
            records = discover_zarr_image_records(
                root,
                bands=args.bands,
                max_records=discover_max_records,
                hsc_root=args.hsc_zarr_root,
                space_root=args.space_zarr_root,
                include_grid_gap_tiles=args.include_grid_gap_tiles,
            )
            if is_main:
                print(
                    "Zarr inputs: "
                    + json.dumps(
                        {
                            k: str(v)
                            for k, v in zarr_image_input_roots(
                                root,
                                hsc_root=args.hsc_zarr_root,
                                space_root=args.space_zarr_root,
                            ).items()
                        }
                    ),
                    flush=True,
                )
                print(
                    f"Using {len(records)} image-level Zarr records for SAM training; "
                    f"batch-size={args.batch_size} counts images."
                )
        else:
            records = discover_zarr_records(
                root,
                bands=args.bands,
                max_records=discover_max_records,
                include_grid_gap_tiles=args.include_grid_gap_tiles,
            )
        if is_main:
            print(
                f"[zarr] include_grid_gap_tiles={args.include_grid_gap_tiles} (before split/sampling)",
                flush=True,
            )
    else:
        records = discover_cutout_records(
            root,
            reference_dir=reference_dir,
            cutout_dir=cutout_dir,
            band_reference_root=band_reference_root,
            bands=args.bands,
            max_records=discover_max_records,
        )
    dataset_sources = (
        args.eval_dataset_sources
        if args.mode == "eval" and args.eval_dataset_sources
        else args.dataset_sources
    )
    if args.mode == "train" and (args.train_dataset_sources or args.val_dataset_sources):
        dataset_sources = ("all",)
    before_source_count = len(records)
    records = _filter_records_by_dataset_sources(records, dataset_sources)
    if not records:
        raise RuntimeError(
            f"No records matched dataset sources {list(dataset_sources)} out of {before_source_count} discovered records"
        )
    if args.mode == "eval" and eval_patch_specs:
        before_count = len(records)
        records = _filter_records_by_patches(records, eval_patch_specs, root, seed=args.seed)
        if args.max_records is not None:
            records = records[: int(args.max_records)]
        if not records:
            raise RuntimeError(
                f"No eval records matched requested patches: {sorted(eval_patch_specs)}"
            )
        if is_main:
            selected_patches = sorted({_record_patch_label(rec, root) for rec in records})
            print(
                f"Eval patch filter selected {len(records)} / {before_count} records "
                f"from patches: {selected_patches}"
            )
    if explicit_train_val_patches:
        all_records = list(records)
        if args.train_dataset_sources:
            all_train_source_records = _filter_records_by_dataset_sources(
                all_records, args.train_dataset_sources
            )
        else:
            all_train_source_records = list(all_records)
        if args.val_dataset_sources:
            all_val_source_records = _filter_records_by_dataset_sources(
                all_records, args.val_dataset_sources
            )
        else:
            all_val_source_records = list(all_records)
        if train_patch_specs:
            train_records = _filter_records_by_patches(
                all_train_source_records,
                train_patch_specs,
                root,
                seed=args.seed,
            )
        elif val_patch_specs:
            val_records_tmp = _filter_records_by_patches(
                all_val_source_records,
                val_patch_specs,
                root,
                seed=args.seed,
            )
            val_names = {rec.name for rec in val_records_tmp}
            train_records = [rec for rec in all_train_source_records if rec.name not in val_names]
        else:
            train_records = list(all_train_source_records)

        if val_patch_specs:
            val_records = _filter_records_by_patches(
                all_val_source_records,
                val_patch_specs,
                root,
                seed=args.seed,
            )
        else:
            train_records, val_records = split_records(
                train_records,
                args.val_fraction,
                args.seed,
                fixed_val_names=args.fixed_val_names,
                patch_val=args.patch_val,
            )

        if args.max_records is not None:
            train_records = train_records[: int(args.max_records)]
        if not train_records:
            raise RuntimeError(
                f"No train records matched requested patches: {sorted(train_patch_specs)}"
            )
        if not val_records:
            raise RuntimeError(
                f"No validation records matched requested patches: {sorted(val_patch_specs)}"
            )
        train_names = {rec.name for rec in train_records}
        val_names = {rec.name for rec in val_records}
        overlap = sorted(train_names & val_names)
        if overlap:
            raise RuntimeError(
                "Train and validation patch filters overlap at the cutout level; "
                f"first overlaps: {overlap[:5]}"
            )
        if is_main:
            train_selected = sorted({_record_patch_label(rec, root) for rec in train_records})
            val_selected = sorted({_record_patch_label(rec, root) for rec in val_records})
            print(
                f"Train patch filter selected {len(train_records)} records from patches: {train_selected}"
            )
            print(
                f"Validation patch filter selected {len(val_records)} records from patches: {val_selected}"
            )
    else:
        # Preserve archived train-source splits. A separate validation source
        # expands the split pool so it can actually contribute validation data.
        split_pool = records
        if args.mode == "train" and args.train_dataset_sources:
            split_sources = list(args.train_dataset_sources)
            if args.val_dataset_sources:
                split_sources.extend(args.val_dataset_sources)
            split_pool = _filter_records_by_dataset_sources(records, split_sources)
        train_records, val_records = split_records(
            split_pool,
            args.val_fraction,
            args.seed,
            fixed_val_names=args.fixed_val_names,
            patch_val=args.patch_val,
        )
        if args.mode == "train":
            if args.train_dataset_sources:
                train_records = _filter_records_by_dataset_sources(
                    train_records, args.train_dataset_sources
                )
            if args.val_dataset_sources:
                val_records = _filter_records_by_dataset_sources(
                    val_records, args.val_dataset_sources
                )
    available_record_names = set()
    for rec in records:
        available_record_names.update(_record_name_aliases(rec))
    missing_fixed_val = sorted(set(args.fixed_val_names) - available_record_names)
    if missing_fixed_val and is_main:
        print(
            f"WARNING: fixed validation tile(s) not found and cannot be forced into val: {missing_fixed_val}"
        )
    if args.mode == "eval":
        train_records = []
        val_records = records
    elif getattr(args, "train_injection_variants", None):
        if args.data_format != "zarr" or not args.zarr_random_image_batches:
            raise ValueError("--train-injection-variants requires single-band Zarr image batches")
        from utils.train_injection_variants import expand_training_variants

        original_count = len(train_records)
        train_records = expand_training_variants(train_records, args.train_injection_variants)
        if is_main:
            print(f"Training uses {original_count} original records and "
                  f"{len(train_records) - original_count} injection variants.", flush=True)
    val_manifest = getattr(args, "val_injection_variants", None)
    val_selection = getattr(args, "val_injected_records", None)
    val_version = getattr(args, "val_injection_version", None)
    selected_only = getattr(args, "val_selected_only", False)
    if val_manifest or val_selection or val_version or selected_only:
        if not (val_selection and args.data_format == "zarr" and args.zarr_random_image_batches):
            raise ValueError("Validation version selection requires single-band Zarr and --val-injected-records")
        if selected_only and args.mode != "eval":
            raise ValueError("--val-selected-only requires --mode eval")
        from utils.train_injection_variants import select_validation_variants, validation_requests
        original_val = val_records
        val_records = select_validation_variants(original_val, val_manifest or [], val_selection,
                                                  default_version=val_version, selected_only=selected_only,
                                                  require_all=(args.mode == "train" or selected_only))
        if is_main:
            from astro_train_zarr_data import _parse_zarr_uri
            from utils.cold_zarr import read_zarr_store_attrs
            original_paths = {rec.name: rec.image_paths for rec in original_val}
            requested = validation_requests(val_selection, val_version)
            selected = []
            versions = {}
            report = []
            for rec in val_records:
                if rec.name not in requested:
                    continue
                version = "base"
                if original_paths[rec.name] != rec.image_paths:
                    selected.append(rec.name)
                    store, _ = _parse_zarr_uri(rec.image_paths[0])
                    if store not in versions:
                        versions[store] = read_zarr_store_attrs(store)["cellect_overlay"]["variant_id"]
                    version = versions[store]
                report.append(f"{rec.name}\t{version}\n")
            print(f"Validation uses {len(selected)} fixed injected and "
                  f"{len(val_records) - len(selected)} original records.", flush=True)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "validation_injected_records.txt").write_text("".join(n + "\n" for n in selected))
            (out_dir / "validation_versions.tsv").write_text("record\tversion\n" + "".join(report))
    if args.proposal_mode == "heatmap" and args.heatmap_sigma_mode == "psf-ee":
        from preprocessing.utils.heatmap_sigma import resolve_sigma
        from astro_train_zarr_data import _parse_zarr_uri
        from utils.cold_zarr import read_zarr_store_attrs

        stores = {
            _parse_zarr_uri(path)[0]
            for rec in train_records + val_records
            for path in rec.image_paths
        }
        for store in sorted(stores):
            meta = read_zarr_store_attrs(store)
            calibration = {
                k: meta.get(k)
                for k in (
                    "confidence_config",
                    "image_fits",
                    "reference_fits",
                    "patch",
                    "dataset",
                )
            }
            for band in meta["bands"]:
                resolve_sigma(
                    json.dumps(calibration, sort_keys=True),
                    band,
                    args.heatmap_psf_ee_root,
                    args.heatmap_sigma_min,
                    args.heatmap_sigma_max,
                )
        if is_main:
            print(
                f"Validated PSF-EE heatmap calibration for {len(stores)} stores",
                flush=True,
            )

    common_ds = dict(
        fits_hdu=args.fits_hdu,
        confidence_levels=5,
        ellipse_sigma=args.ellipse_sigma,
        core_radius=args.core_radius,
        shape_source=args.shape_source,
        source_filter=args.source_filter,
        targets_dir=targets_dir,
        image_cache_dir=image_cache_dir,
        noncoadd_visibility_snr_filter=bool(args.noncoadd_snr_filter),
        noncoadd_visibility_ignore_snr=float(args.noncoadd_snr_ignore_thresh),
        noncoadd_visibility_center_only_snr=float(args.noncoadd_snr_center_only_thresh),
        noncoadd_visibility_ap_radius=float(args.noncoadd_snr_ap_radius),
        noncoadd_visibility_annulus_r_in=float(args.noncoadd_snr_annulus_r_in),
        noncoadd_visibility_annulus_r_out=float(args.noncoadd_snr_annulus_r_out),
        noncoadd_visibility_annulus_exclude_radius=float(args.noncoadd_snr_annulus_exclude_radius),
    )

    use_zarr_worker_chunks = args.data_format == "zarr" and bool(args.zarr_worker_owned_chunks)
    use_zarr_chunk_batches = args.data_format == "zarr" and bool(args.zarr_chunk_local_batches)
    training = args.mode == "train"
    train_ds = val_ds = train_loader = train_epoch_setter = None
    make_loader = partial(_make_dataloader, args=args, out_dir=out_dir, rank=rank)
    shard = dict(
        num_replicas=world_size if distributed and training else 1,
        rank=rank if distributed and training else 0,
    )
    chunk_options = dict(batch_size=args.batch_size, seed=args.seed, **shard)
    train_options = dict(
        shuffle=training,
        drop_last=bool(args.zarr_drop_last),
        shuffle_within_chunk=bool(args.zarr_shuffle_within_chunk),
        equalize_replicas=bool(distributed and training),
    )
    val_options = dict(shuffle=False, drop_last=False, shuffle_within_chunk=False)
    if is_main and args.num_workers > 0:
        print(
            f"DataLoader workers={args.num_workers}, start_method={args.loader_start_method}",
            flush=True,
        )
    if use_zarr_worker_chunks:
        if training:
            train_epoch_setter = ZarrChunkBatchIterableDataset(
                train_records,
                **chunk_options,
                **train_options,
                augment=True,
                multiprocessing_context=args.loader_start_method,
                **common_ds,
            )
            train_epoch_setter.deterministic_augment = bool(args.save_optimizer_state)
            train_loader = make_loader(
                train_epoch_setter, batch_size=None, collate_fn=zarr_passthrough_batch
            )
        val_iter_ds = ZarrChunkBatchIterableDataset(
            val_records,
            **chunk_options,
            **val_options,
            augment=False,
            multiprocessing_context=args.loader_start_method,
            load_eval_ignore_sources=not training or int(args.detect_every) > 0,
            **common_ds,
        )
        val_loader = make_loader(val_iter_ds, batch_size=None, collate_fn=zarr_passthrough_batch)
        num_val_local = int(val_iter_ds.local_sample_count())
    else:
        dataset_cls = ZarrCutoutDataset if args.data_format == "zarr" else AstroCutoutDataset
        if training:
            train_ds = dataset_cls(train_records, augment=True, **common_ds)
        val_ds = dataset_cls(
            val_records,
            augment=False,
            load_eval_ignore_sources=not training or int(args.detect_every) > 0,
            **common_ds,
        )
        if use_zarr_chunk_batches:
            if training:
                train_epoch_setter = ZarrChunkLocalBatchSampler(
                    train_records, **chunk_options, **train_options
                )
                train_loader = make_loader(
                    train_ds,
                    batch_size=args.batch_size,
                    batch_sampler=train_epoch_setter,
                )
            val_batch_sampler = ZarrChunkLocalBatchSampler(
                val_records, **chunk_options, **val_options
            )
            val_loader = make_loader(
                val_ds, batch_size=args.batch_size, batch_sampler=val_batch_sampler
            )
            num_val_local = sum(len(batch) for batch in val_batch_sampler)
        else:
            if training:
                train_epoch_setter = (
                    DistributedSampler(
                        train_ds,
                        num_replicas=world_size,
                        rank=rank,
                        shuffle=True,
                        seed=args.seed,
                    )
                    if distributed
                    else None
                )
                train_loader = make_loader(
                    train_ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    sampler=train_epoch_setter,
                )
            val_loader_ds = (
                Subset(val_ds, list(range(rank, len(val_ds), world_size)))
                if distributed and training
                else val_ds
            )
            val_loader = make_loader(val_loader_ds, batch_size=args.batch_size)
            num_val_local = len(val_loader_ds)
    if use_zarr_worker_chunks or use_zarr_chunk_batches:
        _check_chunk_batches(
            train_epoch_setter,
            args,
            rank=rank,
            is_main=is_main,
            worker_owned=use_zarr_worker_chunks,
        )
    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        records=records,
        train_records=train_records,
        val_records=val_records,
        train_epoch_setter=train_epoch_setter,
        train_ds=train_ds,
        val_ds=val_ds,
        num_val_local=num_val_local,
        train_patch_specs=train_patch_specs,
        val_patch_specs=val_patch_specs,
        targets_dir=targets_dir,
        image_cache_dir=image_cache_dir,
        band_reference_root=band_reference_root,
        root=root,
        use_zarr_worker_chunks=use_zarr_worker_chunks,
        common_ds=common_ds,
    )


def build_model_and_load_weights(
    args, *, checkpoint_model_state, device, weights, distributed, local_rank, is_main
) -> tuple[nn.Module, LossWeights, str]:
    """Infer optional SAM conditioning, load weights once, compile and wrap for training."""
    if args.model_variant == "auto":
        model_variant = "fused_encoder" if len(args.bands) > 1 else "fused"
    else:
        model_variant = args.model_variant
    args.model_variant = model_variant
    if bool(args.sam_prompt_ir) and model_variant != "sam_per_band":
        raise ValueError("--sam-prompt-ir requires --model-variant sam_per_band")
    if bool(args.heatmap_image_fusion) and model_variant != "sam_per_band":
        raise ValueError("--image-fusion requires --model-variant sam_per_band")
    if model_variant == "sam_per_band":
        from sam_backbone.prompt_ir import (
            PromptIRConfig,
            normalize_prompt_ir_stages,
            prompt_ir_kwargs_from_state_dict,
        )

        inferred_prompt = prompt_ir_kwargs_from_state_dict(checkpoint_model_state)
        if args.sam_prompt_ir is None:
            args.sam_prompt_ir = inferred_prompt["decoder_prompt_ir"]
        prompt_config = dict(inferred_prompt.get("prompt_ir_config", {}))
        for option, key in [
            ("sam_prompt_ir_components", "num_prompts"),
            ("sam_prompt_ir_dim", "prompt_dim"),
            ("sam_prompt_ir_size", "prompt_size"),
            ("sam_prompt_ir_scale", "init_scale"),
            ("sam_prompt_ir_image_conditioning", "image_conditioning"),
            ("sam_prompt_ir_image_channels", "image_channels"),
        ]:
            if getattr(args, option) is not None:
                prompt_config[key] = getattr(args, option)
        args.sam_prompt_ir_config = asdict(PromptIRConfig(**prompt_config))
        args.sam_prompt_ir_stages = list(
            normalize_prompt_ir_stages(
                args.sam_prompt_ir_stages
                or inferred_prompt.get("prompt_ir_stages", ("stem", "up1", "up2"))
            )
        )
        if args.sam_prompt_ir_lr is None:
            args.sam_prompt_ir_lr = 5.0 * max(float(args.lr), float(args.sam_encoder_lr))
        if not np.isfinite(args.sam_prompt_ir_lr) or args.sam_prompt_ir_lr < 0:
            raise ValueError("--sam-prompt-ir-lr must be finite and nonnegative")
        if args.sam_encoder_style_prompt is None:
            args.sam_encoder_style_prompt = any(
                "encoder.style_router." in str(key)
                or "encoder.image_encoder.style_adapters." in str(key)
                for key in checkpoint_model_state
            )
        if bool(args.zarr_random_image_batches) and bool(args.sam_encoder_style_prompt):
            if is_main:
                print(
                    "WARNING: disabling --sam-encoder-style-prompt for image-level Zarr training; "
                    "image-level batches contain one band per sample, so the multiband style router is incompatible."
                )
            args.sam_encoder_style_prompt = False
        if args.sam_decoder_film is None:
            args.sam_decoder_film = any(
                "decoder.denoised_film." in str(key) for key in checkpoint_model_state
            )
        if bool(args.sam_encoder_style_prompt) and args.sam_model_type != "vit_b":
            raise ValueError("--sam-encoder-style-prompt currently supports vit_b only")
        if bool(args.sam_encoder_style_prompt) and bool(args.sam_decoder_film):
            raise ValueError(
                "--sam-encoder-style-prompt and --sam-decoder-film cannot be enabled together"
            )
        weights = replace(
            weights,
            style_router_loss_weight=(
                float(args.style_router_loss_weight) if bool(args.sam_encoder_style_prompt) else 0.0
            ),
        )
        model = build_sam_cellect2d(
            args.sam_model_type,
            proposal_mode=args.proposal_mode,
            heatmap_image_fusion=args.heatmap_image_fusion,
            random_init=args.sam_init == "random",
            checkpoint=(
                _expand_path(args.sam_checkpoint)
                if args.sam_checkpoint and not checkpoint_model_state
                else None
            ),
            num_bands=len(args.bands),
            image_size=512,
            patch_size=16,
            seg_classes=args.seg_classes,
            confidence_levels=5,
            embedding_dim=args.embedding_dim,
            shape_channels=3,
            decoder_channels=(
                args.base_channels * 8,
                args.base_channels * 4,
                args.base_channels * 2,
                args.base_channels,
            ),
            use_cen=not args.disable_sam_cen,
            cen_input_image=True,
            cen_width=max(2, args.base_channels // 4),
            decoder_denoised_film=bool(args.sam_decoder_film),
            encoder_style_prompt=bool(args.sam_encoder_style_prompt),
            style_prompt_dim=int(args.style_prompt_dim),
            style_prompt_layers=(2, 5, 8),
            style_adapter_dim=int(args.style_adapter_dim),
            style_router_temperature=float(args.style_router_temperature),
            decoder_prompt_ir=bool(args.sam_prompt_ir),
            prompt_ir_stages=args.sam_prompt_ir_stages,
            prompt_ir_config=args.sam_prompt_ir_config,
            shape_feature_dim=6,
            enable_matchers=False,
            astro_preprocess_in_model=False,
            dynamic_image_size=bool(args.sam_dynamic_image_size),
        ).to(device)
    elif model_variant == "per_band":
        model = MultiBandAstroCELLECT2D(
            num_bands=len(args.bands),
            seg_classes=args.seg_classes,
            confidence_levels=5,
            embedding_dim=args.embedding_dim,
            base_channels=args.base_channels,
            shape_channels=3,
            shape_feature_dim=6,
        ).to(device)
    elif model_variant == "fused_encoder":
        model = FusedEncoderMultiBandAstroCELLECT2D(
            num_bands=len(args.bands),
            seg_classes=args.seg_classes,
            confidence_levels=5,
            embedding_dim=args.embedding_dim,
            base_channels=args.base_channels,
            shape_channels=3,
            shape_feature_dim=6,
        ).to(device)
    else:
        model = AstroUNet2D(
            in_channels=len(args.bands),
            seg_classes=args.seg_classes,
            confidence_levels=5,
            embedding_dim=args.embedding_dim,
            base_channels=args.base_channels,
            shape_channels=3,
        ).to(device)

    if checkpoint_model_state:
        if (
            not args.resume
            and model_variant == "sam_per_band"
            and (
                bool(args.sam_decoder_film)
                or bool(args.sam_encoder_style_prompt)
                or bool(args.sam_prompt_ir)
                or bool(args.heatmap_image_fusion)
            )
        ):
            incompatible = model.load_state_dict(checkpoint_model_state, strict=False)
            allowed_missing_prefixes = []
            if args.heatmap_image_fusion:
                allowed_missing_prefixes.append("decoder.heatmap_image_pyramid.")
            if bool(args.sam_prompt_ir):
                allowed_missing_prefixes.append("decoder.prompt_ir.")
            if bool(args.sam_decoder_film):
                allowed_missing_prefixes.append("decoder.denoised_film.")
            if bool(args.sam_encoder_style_prompt):
                allowed_missing_prefixes.extend(
                    (
                        "encoder.style_router.",
                        "encoder.style_prompt_",
                        "encoder.image_encoder.style_adapters.",
                    )
                )
            invalid_missing = [
                key
                for key in incompatible.missing_keys
                if not str(key).startswith(tuple(allowed_missing_prefixes))
            ]
            if invalid_missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    "Checkpoint is incompatible with the requested SAM conditioning modules: "
                    f"missing={invalid_missing}, unexpected={incompatible.unexpected_keys}"
                )
            if incompatible.missing_keys and is_main:
                print(
                    f"Initialized requested SAM conditioning modules; checkpoint omitted "
                    f"{len(incompatible.missing_keys)} new parameter(s).",
                    flush=True,
                )
        else:
            model.load_state_dict(checkpoint_model_state)
    model = _compile_sam_mask_decoder_modules(model, args, is_main=is_main)
    model = _compile_sam_runtime_model(model, args, is_main=is_main)

    if distributed and args.mode == "train":
        model = _wrap_ddp(model, args, device, local_rank)
        if is_main:
            print(
                f"DDP resolved: static_graph={args._ddp_static_graph_resolved}, "
                f"find_unused_parameters={args._ddp_find_unused_parameters_resolved}",
                flush=True,
            )
    return model, weights, model_variant


def build_optimizer_and_scheduler(model, args, *, steps_per_epoch, device, is_main):
    """Resolve optimizer groups, iteration warmup/drop schedule and phase-2 overrides."""
    model_variant = args.model_variant
    sam_iteration_scheduler = None
    if model_variant != "sam_per_band":
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
    else:
        total_steps = max(1, int(args.epochs) * max(1, steps_per_epoch))
        warmup_steps = max(1, int(round(float(args.sam_warmup_ratio) * float(total_steps))))
        drop_steps = tuple(
            sorted(
                {
                    min(
                        total_steps,
                        max(1, int(round(float(fraction) * float(total_steps)))),
                    )
                    for fraction in args.sam_lr_drop_fractions
                }
            )
        )
        sam_param_groups = sam_optimizer_param_groups(
            model,
            head_lr=float(args.lr),
            encoder_lr=float(args.sam_encoder_lr),
            weight_decay=float(args.weight_decay),
            prompt_ir_lr=args.sam_prompt_ir_lr,
        )
        if is_main and args.sam_prompt_ir:
            group = next(g for g in sam_param_groups if g["name"] == "prompt_ir")
            print(
                f"Source PromptIR: stages={args.sam_prompt_ir_stages}, config={args.sam_prompt_ir_config}, "
                f"parameters={sum(p.numel() for p in group['params'])}, peak_lr={group['lr']:.6g}",
                flush=True,
            )
        use_fused_adamw = bool(args.sam_fused_adamw) and device.type == "cuda"
        if use_fused_adamw:
            try:
                optimizer = torch.optim.AdamW(sam_param_groups, fused=True)
            except TypeError:
                optimizer = torch.optim.AdamW(sam_param_groups)
                use_fused_adamw = False
        else:
            optimizer = torch.optim.AdamW(sam_param_groups)
        schedule = getattr(args, "sam_lr_schedule", "warmup_step")
        if schedule in ("hold_cosine", "hold_cosine_iter"):
            if args.sam_lr_phase2_epoch >= 0 or args.sam_warmup_ratio:
                raise ValueError("hold_cosine requires zero warmup and disabled phase-2 overrides")
            if schedule == "hold_cosine_iter":
                hold = args.sam_lr_hold_steps
                floor = args.sam_lr_floor_step
                sam_iteration_scheduler = HoldCosineIterationLR(
                    optimizer, args.sam_lr_hold_epochs * steps_per_epoch if hold is None else hold,
                    args.sam_lr_floor_epoch * steps_per_epoch if floor is None else floor, args.sam_lr_floor_ratio)
                if is_main:
                    print(f"[LR] synchronized Adam updates: hold through {sam_iteration_scheduler.hold_steps}, "
                          f"reach floor at {sam_iteration_scheduler.floor_step}; "
                          f"initial batches per rank per epoch={steps_per_epoch}", flush=True)
            else:
                sam_iteration_scheduler = HoldCosineEpochLR(
                    optimizer, args.sam_lr_hold_epochs, args.sam_lr_floor_epoch, args.sam_lr_floor_ratio)
        else:
            sam_iteration_scheduler = WarmupStepIterationLR(
                optimizer,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                drop_steps=drop_steps,
                drop_gamma=float(args.sam_lr_drop_gamma),
            )
        if is_main and args.sam_init == "random":
            print(
                f"[SAM] random initialization (Xavier ViT, native prompt/mask/proposal heads); "
                f"linear warmup {warmup_steps}/{total_steps} optimizer updates",
                flush=True,
            )
        scheduler = None
        sam_phase2_lr_overrides: dict[str, float] = {}
        if int(args.sam_lr_phase2_epoch) >= 0:
            if args.sam_head_lr_after is not None:
                sam_phase2_lr_overrides["head"] = float(args.sam_head_lr_after)
                if args.sam_prompt_ir:
                    # Proposal freezing covers its adapters too. Otherwise
                    # retain the chosen prompt/head LR ratio in phase 2.
                    prompt_lr = next(
                        group["base_lr"]
                        for group in sam_param_groups
                        if group["name"] == "prompt_ir"
                    )
                    ratio = float(prompt_lr) / float(args.lr) if float(args.lr) > 0 else 1.0
                    sam_phase2_lr_overrides["prompt_ir"] = float(args.sam_head_lr_after) * ratio
            if args.sam_encoder_lr_after is not None:
                sam_phase2_lr_overrides["encoder"] = float(args.sam_encoder_lr_after)
            if args.sam_decoder_lr_after is not None:
                sam_phase2_lr_overrides["sam_decoder"] = float(args.sam_decoder_lr_after)
    if model_variant != "sam_per_band":
        sam_phase2_lr_overrides = {}

    return optimizer, sam_iteration_scheduler, scheduler, sam_phase2_lr_overrides


class Trainer:
    """Own a training/evaluation run and its monitoring and resume lifecycle."""

    def __init__(
        self,
        args,
        model,
        *,
        data,
        weights,
        device,
        out_dir,
        checkpoint_dir,
        optimizer=None,
        sam_iteration_scheduler=None,
        plateau_scheduler=None,
        sam_phase2_lr_overrides=None,
        amp_dtype=None,
        center_radius_px=None,
        distributed=False,
        rank=0,
        world_size=1,
        is_main=True,
        run=None,
        gradient_debugger=None,
        gradient_run=None,
        adam_state_logger=None,
        prediction_recorder=None,
    ):
        self.args = args
        self.model = model
        self.model_variant = args.model_variant
        self.data = data
        self.weights = weights
        self.device = device
        self.out_dir = Path(out_dir)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.optimizer = optimizer
        self.sam_iteration_scheduler = sam_iteration_scheduler
        self.plateau_scheduler = plateau_scheduler
        self.sam_phase2_lr_overrides = sam_phase2_lr_overrides or {}
        self.amp_dtype = amp_dtype
        self.center_radius_px = (
            center_radius_px
            if center_radius_px is not None
            else float(args.match_radius)
            if args.match_radius is not None
            else float(args.center_tolerance_arcsec) / max(float(args.pixel_scale_arcsec), 1e-12)
        )
        self.distributed = distributed
        self.rank = rank
        self.world_size = world_size
        self.is_main = is_main
        self.backend = dist.get_backend() if distributed else None
        self.run = run
        self.gradient_debugger = gradient_debugger
        self.gradient_run = gradient_run
        self.adam_state_logger = adam_state_logger
        self.prediction_recorder = prediction_recorder
        self.fixed_validation_probes = None
        self.start_epoch = self.global_step = 0
        self.best_val = float("inf")
        self.sam_phase2_applied = False
        self.resume_rng = None
        self.train_state_digest = records_digest(data.train_records + data.val_records)
        self.initial_loader_length = len(data.train_loader) if data.train_loader is not None else 0

    def build_metadata(self, scaling_summary) -> dict:
        metadata = {
            "args": vars(self.args),
            "input_scaling": scaling_summary,
            "zarr_input_roots": {
                k: str(v)
                for k, v in zarr_image_input_roots(
                    self.data.root,
                    hsc_root=self.args.hsc_zarr_root,
                    space_root=self.args.space_zarr_root,
                ).items()
            }
            if self.args.data_format == "zarr"
            else None,
            "loss_weights": asdict(self.weights),
            "mask_inactive_optimizer_policy": "clear_prompt_and_mask_grads_to_none_before_step",
            "num_records": len(self.data.records),
            "num_train": len(self.data.train_records),
            "num_val": len(self.data.val_records),
            "num_val_local": self.data.num_val_local,
            "fixed_val_names": list(self.args.fixed_val_names),
            "val_record_names": [rec.name for rec in self.data.val_records],
            "train_patch_specs": sorted(self.data.train_patch_specs),
            "val_patch_specs": sorted(self.data.val_patch_specs),
            "center_radius_px": self.center_radius_px,
            "confidence_score": str(self.args.confidence_score),
            "use_ordinal_expectation": bool(self.args.use_ordinal_expectation),
            "debug_ordinal_expectation": bool(self.args.debug_ordinal_expectation),
            "debug_detection_metrics": bool(self.args.debug_detection_metrics),
            "center_refinement": str(self.args.center_refinement),
            "center_refinement_radius": int(self.args.center_refinement_radius),
            "targets_dir": str(self.data.targets_dir)
            if self.data.targets_dir is not None
            else None,
            "image_cache_dir": str(self.data.image_cache_dir)
            if self.data.image_cache_dir is not None
            else None,
            "band_reference_root": str(self.data.band_reference_root)
            if self.data.band_reference_root is not None
            else None,
            "model_variant": self.model_variant,
            "sam_model_type": str(self.args.sam_model_type)
            if self.model_variant == "sam_per_band"
            else None,
            "sam_initialization": (
                "xavier_vit"
                if self.args.sam_init == "random"
                else "official_checkpoint"
                if self.args.sam_checkpoint
                else "module_defaults"
            )
            if self.model_variant == "sam_per_band"
            else None,
            "sam_checkpoint": str(_expand_path(self.args.sam_checkpoint))
            if self.model_variant == "sam_per_band" and self.args.sam_checkpoint
            else None,
            "sam_cen_enabled": bool(
                self.model_variant == "sam_per_band" and (not self.args.disable_sam_cen)
            ),
            "sam_decoder_film": bool(
                self.model_variant == "sam_per_band" and self.args.sam_decoder_film
            ),
            "sam_prompt_ir": bool(self.model_variant == "sam_per_band" and self.args.sam_prompt_ir),
            "sam_prompt_ir_stages": getattr(self.args, "sam_prompt_ir_stages", None),
            "sam_prompt_ir_config": getattr(self.args, "sam_prompt_ir_config", None),
            "sam_encoder_style_prompt": bool(
                self.model_variant == "sam_per_band" and self.args.sam_encoder_style_prompt
            ),
            "style_prompt_dim": int(self.args.style_prompt_dim),
            "style_adapter_dim": int(self.args.style_adapter_dim),
            "style_prompt_layers": [2, 5, 8] if bool(self.args.sam_encoder_style_prompt) else [],
            "style_router_temperature": float(self.args.style_router_temperature),
            "style_router_loss_weight": float(self.weights.style_router_loss_weight),
            "sam_astro_preprocess_in_model": bool(False)
            if self.model_variant == "sam_per_band"
            else None,
            "sam_compile": bool(self.model_variant == "sam_per_band" and self.args.sam_compile),
            "sam_compile_backend": str(self.args.sam_compile_backend)
            if self.model_variant == "sam_per_band" and self.args.sam_compile
            else None,
            "sam_compile_mode": str(self.args.sam_compile_mode)
            if self.model_variant == "sam_per_band" and self.args.sam_compile
            else None,
            "sam_compile_fullgraph": bool(self.args.sam_compile_fullgraph)
            if self.model_variant == "sam_per_band" and self.args.sam_compile
            else None,
            "sam_compile_mask_decoder": bool(
                self.model_variant == "sam_per_band" and self.args.sam_compile_mask_decoder
            ),
            "mask_loss_interval": int(self.args.mask_loss_interval),
            "mask_loss_interval_scale": bool(self.args.mask_loss_interval_scale),
            "mask_prompt_backfill": False,
            "mask_iou_supervision": "gt_binary_iou_mse_all_candidates",
            "mask_iou_target_resolution": "input_image_valid_pixels",
            "mask_group_metric_normalization": "sum_numerators_and_denominators_across_batches_and_ranks",
            "sam_lr_schedule": {
                "type": "iteration_warmup_step",
                "head_lr": float(self.args.lr),
                "encoder_lr": float(self.args.sam_encoder_lr),
                "sam_decoder_lr": float(self.args.lr),
                "prompt_ir_lr": float(self.args.sam_prompt_ir_lr)
                if self.args.sam_prompt_ir
                else None,
                **({k: v for k, v in self.sam_iteration_scheduler.state_dict().items()
                    if k not in ("group_base_lrs", "step_index", "epoch")}),
                "phase2_epoch": int(self.args.sam_lr_phase2_epoch),
                "phase2_lr_overrides": dict(self.sam_phase2_lr_overrides),
            }
            if self.sam_iteration_scheduler is not None
            else None,
            "detection_linking": bool(self.args.detection_linking),
            "zarr_image_level": bool(self.args.zarr_random_image_batches),
            "detection_match_radius_pixels": float(self.center_radius_px),
            "single_band_detector": bool(self.args.single_band_detector),
            "seg_classes": int(self.args.seg_classes),
            "distributed": self.distributed,
            "distributed_validation": bool(self.distributed and self.args.mode == "train"),
            "world_size": self.world_size,
            "ddp_progress_step_mode": str(self.args.ddp_progress_step_mode),
            "dist_backend": self.backend,
            "amp": str(self.args.amp),
            "amp_dtype": str(self.amp_dtype).replace("torch.", "")
            if self.amp_dtype is not None
            else None,
            "tf32_enabled": bool(self.device.type == "cuda" and (not bool(self.args.disable_tf32))),
            "detect_every": int(self.args.detect_every),
        }
        metadata["checkpoint_dir"] = str(self.checkpoint_dir)
        return metadata

    def resume(self, saved_training_state, saved_loss_config):
        if saved_training_state is not None:
            if isinstance(saved_loss_config, dict):
                saved_loss_config = {
                    key: value
                    for key, value in saved_loss_config.items()
                    if key not in LEGACY_LOSS_WEIGHT_KEYS
                }
                saved_loss_config.setdefault("confidence_cumulative_weight", 0.0)
            if saved_loss_config != asdict(self.weights):
                raise ValueError(
                    "Full resume requires unchanged loss configuration; use --checkpoint for a new experiment"
                )
            (
                self.start_epoch,
                self.global_step,
                self.best_val,
                self.sam_phase2_applied,
            ) = restore_training(
                saved_training_state,
                self.optimizer,
                self.sam_iteration_scheduler or self.plateau_scheduler,
                device=self.device,
                train_digest=self.train_state_digest,
                loader_length=self.initial_loader_length,
            )
            if (
                self.args.stop_after_epoch is not None
                and self.start_epoch >= self.args.stop_after_epoch
            ):
                raise ValueError("Resume checkpoint is already at or past --stop-after-epoch")
            self.resume_rng = saved_training_state["rng_states"][self.rank]
            if self.is_main:
                print(
                    f"[resume] next epoch={self.start_epoch + 1}, global iteration={self.global_step}; Adam/scheduler/RNG restored",
                    flush=True,
                )
        if self.args.resume:
            _sync_distributed()

    def setup_monitoring(self, metadata, scaling_summary=None):
        if self.is_main:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            metadata["checkpoint_dir"] = str(self.checkpoint_dir)
            configuration = json.dumps(metadata, indent=2)
            (self.out_dir / "run_config.json").write_text(configuration, encoding="utf-8")
            if self.checkpoint_dir.resolve() != self.out_dir.resolve():
                (self.checkpoint_dir / "run_config.json").write_text(
                    configuration, encoding="utf-8"
                )
            self.run = _init_wandb_or_disable(
                self.args, out_dir=self.out_dir, metadata=metadata, is_main=self.is_main
            )
            if (
                self.run is not None
                and self.run.resumed
                and (self.global_step < self.run.starting_step)
            ):
                print(
                    f"[wandb] resumed {self.run.id}; replay still runs locally, but metrics below step {self.run.starting_step} are not re-logged",
                    flush=True,
                )
        self.adam_state_logger = None
        if self.args.adam_state_log and self.is_main:
            from utils.adam_state import AdamStateLogger

            def adam_log(metrics, iteration, epoch):
                _log_training_wandb(
                    self.run,
                    {
                        **{f"adam/{k}": v for k, v in metrics.items()},
                        "iteration": int(iteration),
                        "epoch": int(epoch),
                    },
                    step=int(iteration),
                    commit=False,
                )

            self.adam_state_logger = AdamStateLogger(
                self.out_dir / "adam_state",
                interval=int(self.args.adam_state_log_interval),
                log_fn=adam_log,
            )
            print(
                f"[adam_state] enabled: interval={self.args.adam_state_log_interval} optimizer updates; scopes=encoder,proposal_decoder,mask_decoder; W&B adam/* + local JSONL",
                flush=True,
            )
        self.gradient_debugger, self.gradient_run = create_gradient_debugger(
            self.args,
            self.data.gradient_dataset(self.args) if self.args.gradient_debug else None,
            self.data.train_records,
            collate_cutouts,
            self.out_dir,
            self.run,
            is_main=self.is_main,
        )
        _sync_distributed()
        self.prediction_recorder = create_prediction_recorder(
            self.args,
            self.out_dir,
            distributed=self.distributed,
            world_size=self.world_size,
        )
        from utils.fixed_prediction_probes import FixedValidationProbes
        probe_error = None
        try:
            probe_rng = capture_rng(self.device)
            try:
                self.fixed_validation_probes = FixedValidationProbes(self.args, self.out_dir, self.data)
            finally:
                restore_rng(probe_rng, self.device)
        except Exception as exc:
            probe_error = repr(exc)
        probe_errors = [probe_error]
        if self.distributed:
            probe_errors = [None] * self.world_size
            dist.all_gather_object(probe_errors, probe_error)
        if any(probe_errors):
            raise RuntimeError(f'Fixed validation probe initialization failed: {probe_errors}')
        if self.resume_rng is not None:
            restore_rng(self.resume_rng, self.device)
            self.resume_rng = None

    def evaluate(self):
        dense, det = validate_epoch(
            self.model,
            self.data.val_loader,
            device=self.device,
            weights=self.weights,
            center_radius_px=self.center_radius_px,
            compute_detection=True,
            threshold=self.args.confidence_threshold,
            nms_radius=self.args.nms_radius,
            confidence_score=self.args.confidence_score,
            use_ordinal_expectation=bool(self.args.use_ordinal_expectation),
            debug_ordinal_expectation=bool(self.args.debug_ordinal_expectation),
            center_refinement=self.args.center_refinement,
            center_refinement_radius=self.args.center_refinement_radius,
            band_names=self.args.bands,
            detection_linking=bool(self.args.detection_linking),
            collect_candidate_stats=bool(self.args.debug_detection_metrics),
            ignore_mask_during_detection=bool(self.args.ignore_mask_during_detection),
            epoch_index=0,
            ellipse_sigma=float(self.args.ellipse_sigma),
            amp_dtype=self.amp_dtype,
            distributed=False,
            show_progress=self.is_main,
        )
        from utils.train_ops_utils import model_forward_with_batch_context
        if self.fixed_validation_probes is not None:
            self.fixed_validation_probes.capture(_runtime_unwrap_model(self.model), epoch=0,
                device=self.device, amp_dtype=self.amp_dtype, forward_fn=model_forward_with_batch_context)
        if self.is_main:
            if not self.args.no_eval_sources_csv:
                eval_csv = (
                    _expand_path(self.args.eval_sources_csv)
                    if self.args.eval_sources_csv
                    else self.out_dir / "eval_sources.csv"
                )
                row_count = _write_eval_sources_csv(
                    self.model,
                    self.data.val_loader,
                    eval_csv,
                    device=self.device,
                    fits_hdu=self.args.fits_hdu,
                    threshold=self.args.confidence_threshold,
                    nms_radius=self.args.nms_radius,
                    confidence_score=self.args.confidence_score,
                    use_ordinal_expectation=bool(self.args.use_ordinal_expectation),
                    debug_ordinal_expectation=bool(self.args.debug_ordinal_expectation),
                    center_refinement=self.args.center_refinement,
                    center_refinement_radius=self.args.center_refinement_radius,
                    match_radius=self.center_radius_px,
                    pixel_scale_arcsec=float(self.args.pixel_scale_arcsec),
                    band_names=self.args.bands,
                    show_progress=True,
                )
                det["sources_csv"] = str(eval_csv)
                det["sources_csv_rows"] = row_count
            link_json = (
                _expand_path(self.args.linking_metrics_json)
                if self.args.linking_metrics_json
                else self.out_dir / "linking_metrics.json"
            )
            if _write_linking_metrics_json(link_json, det, epoch=None):
                det["linking_metrics_json"] = str(link_json)
            (self.out_dir / "eval_metrics.json").write_text(
                json.dumps({"dense": dense, "detection": det}, indent=2) + "\n"
            )
            print(json.dumps({"dense": dense, "detection": det}, indent=2))
        _sync_distributed()
        return {"dense": dense, "detection": det}

    def fit(self):
        def _wandb_iteration_log(metrics: dict[str, float], step: int) -> None:
            if self.run is None or not self.is_main:
                return
            payload: dict[str, float | int] = {}
            for key, value in metrics.items():
                if key == "lr":
                    payload["lr/iteration/default"] = value
                elif key.startswith("lr/"):
                    payload[f"lr/iteration/{key.removeprefix('lr/')}"] = value
                else:
                    payload[f"train/iteration/{key}"] = value
            payload["iteration"] = int(step)
            _log_training_wandb(self.run, payload, step=step)

        wandb_iteration_log_fn = (
            _wandb_iteration_log
            if str(self.args.wandb_mode) != "disabled" and int(self.args.wandb_log_interval) > 0
            else None
        )

        def _phase2_active(epoch: int) -> bool:
            return (
                self.model_variant == "sam_per_band"
                and int(self.args.sam_lr_phase2_epoch) >= 0
                and (int(epoch) >= int(self.args.sam_lr_phase2_epoch))
            )

        def _phase2_group_lr(epoch: int, group_name: str) -> float | None:
            if not _phase2_active(epoch):
                return None
            if group_name not in self.sam_phase2_lr_overrides:
                return None
            return float(self.sam_phase2_lr_overrides[group_name])

        def _apply_phase2_lrs(epoch: int) -> bool:
            if (
                self.sam_iteration_scheduler is None
                or self.sam_phase2_applied
                or (not _phase2_active(epoch))
                or (not self.sam_phase2_lr_overrides)
            ):
                return False
            self.sam_iteration_scheduler.set_base_lrs(self.sam_phase2_lr_overrides)
            self.sam_phase2_applied = True
            return True

        def _encoder_frozen(epoch: int) -> bool:
            lr_after = _phase2_group_lr(epoch, "encoder")
            return lr_after is not None and float(lr_after) <= 0.0

        def _proposal_frozen(epoch: int) -> bool:
            old_freeze = (
                self.model_variant == "sam_per_band"
                and int(self.args.freeze_proposal_after_epochs) >= 0
                and (int(epoch) >= int(self.args.freeze_proposal_after_epochs))
            )
            lr_after = _phase2_group_lr(epoch, "head")
            return bool(old_freeze or (lr_after is not None and float(lr_after) <= 0.0))

        def _weights_for_epoch(epoch: int) -> LossWeights:
            if not _proposal_frozen(epoch):
                return self.weights
            return replace(
                self.weights,
                confidence_outer_weight=0.0,
                shape_outer_weight=0.0,
                offset_loss_weight=0.0,
                small_shape_loss_weight=0.0,
                style_router_loss_weight=0.0,
                detach_mask_prompt_shapes=True,
            )

        for epoch in range(self.start_epoch, self.args.stop_after_epoch or self.args.epochs):
            if isinstance(self.sam_iteration_scheduler, HoldCosineEpochLR):
                self.sam_iteration_scheduler.set_epoch(epoch + 1)
            if self.args.save_optimizer_state:
                # Loader RNGs are independent of model RNG. Seed them by epoch
                # so a fresh loader resumes the same sampling/worker seed stream.
                for loader in (self.data.train_loader, self.data.val_loader):
                    generator = getattr(loader, "generator", None)
                    if generator is not None:
                        generator.manual_seed(
                            int(self.args.seed) + self.rank + epoch * self.world_size
                        )
            phase2_started = _apply_phase2_lrs(epoch)
            epoch_weights = _weights_for_epoch(epoch)
            proposal_frozen = _proposal_frozen(epoch)
            encoder_frozen = _encoder_frozen(epoch)
            if phase2_started and self.is_main:
                print(
                    f"SAM phase-2 LR overrides active from epoch {epoch}: {self.sam_phase2_lr_overrides}",
                    flush=True,
                )
            if (
                proposal_frozen
                and self.is_main
                and (
                    int(epoch) == int(self.args.freeze_proposal_after_epochs)
                    or (
                        _phase2_active(epoch)
                        and "head" in self.sam_phase2_lr_overrides
                        and (float(self.sam_phase2_lr_overrides["head"]) <= 0.0)
                        and (int(epoch) == int(self.args.sam_lr_phase2_epoch))
                    )
                )
            ):
                print(
                    f"SAM proposal head frozen from epoch {epoch}: confidence/shape/offset losses disabled and prompt shapes detached.",
                    flush=True,
                )
            if (
                encoder_frozen
                and self.is_main
                and (int(epoch) == int(self.args.sam_lr_phase2_epoch))
            ):
                print(
                    f"SAM encoder frozen from epoch {epoch}: encoder gradients are cleared before optimizer.step().",
                    flush=True,
                )
            if self.data.train_epoch_setter is not None:
                self.data.train_epoch_setter.set_epoch(epoch)
            display_step_scale = (
                self.world_size
                if self.distributed and str(self.args.ddp_progress_step_mode) == "global"
                else 1
            )
            train_metrics = run_epoch(
                self.model,
                self.data.train_loader,
                optimizer=self.optimizer,
                device=self.device,
                weights=epoch_weights,
                center_radius_px=self.center_radius_px,
                epoch_index=epoch,
                threshold=self.args.confidence_threshold,
                nms_radius=self.args.nms_radius,
                confidence_score=self.args.confidence_score,
                use_ordinal_expectation=bool(self.args.use_ordinal_expectation),
                debug_ordinal_expectation=bool(self.args.debug_ordinal_expectation),
                center_refinement=self.args.center_refinement,
                center_refinement_radius=self.args.center_refinement_radius,
                ellipse_sigma=float(self.args.ellipse_sigma),
                amp_dtype=self.amp_dtype,
                scheduler_step=self.sam_iteration_scheduler.step
                if isinstance(self.sam_iteration_scheduler, (WarmupStepIterationLR, HoldCosineIterationLR))
                else None,
                global_step_start=self.global_step,
                global_step_scale=display_step_scale,
                iteration_log_interval=int(self.args.wandb_log_interval),
                iteration_log_fn=wandb_iteration_log_fn,
                debug_batch_start=int(self.args.debug_batch_start),
                debug_batch_end=int(self.args.debug_batch_end),
                debug_batch_all_ranks=bool(self.args.debug_batch_all_ranks),
                distributed=self.distributed,
                show_progress=self.is_main,
                freeze_sam_proposal=proposal_frozen,
                freeze_sam_encoder=encoder_frozen,
                mask_loss_interval=max(1, int(self.args.mask_loss_interval)),
                mask_loss_interval_scale=bool(self.args.mask_loss_interval_scale),
                gradient_debugger=self.gradient_debugger,
                adam_state_logger=self.adam_state_logger,
                prediction_recorder=self.prediction_recorder,
            )
            if isinstance(self.sam_iteration_scheduler, HoldCosineIterationLR):
                self.global_step = self.sam_iteration_scheduler.step_count * display_step_scale
            else:
                self.global_step += len(self.data.train_loader) * display_step_scale
            eval_model = _runtime_unwrap_model(self.model)
            run_detect = (
                int(self.args.detect_every) > 0 and (epoch + 1) % int(self.args.detect_every) == 0
            )
            val_metrics, det_metrics = validate_epoch(
                eval_model,
                self.data.val_loader,
                device=self.device,
                weights=epoch_weights,
                center_radius_px=self.center_radius_px,
                compute_detection=run_detect,
                threshold=self.args.confidence_threshold,
                nms_radius=self.args.nms_radius,
                confidence_score=self.args.confidence_score,
                use_ordinal_expectation=bool(self.args.use_ordinal_expectation),
                debug_ordinal_expectation=bool(self.args.debug_ordinal_expectation),
                center_refinement=self.args.center_refinement,
                center_refinement_radius=self.args.center_refinement_radius,
                band_names=self.args.bands,
                detection_linking=bool(self.args.detection_linking),
                collect_candidate_stats=bool(self.args.debug_detection_metrics),
                ignore_mask_during_detection=bool(self.args.ignore_mask_during_detection),
                epoch_index=epoch,
                ellipse_sigma=float(self.args.ellipse_sigma),
                amp_dtype=self.amp_dtype,
                distributed=self.distributed,
                show_progress=self.is_main,
            )
            from utils.train_ops_utils import model_forward_with_batch_context
            if self.fixed_validation_probes is not None:
                self.fixed_validation_probes.capture(eval_model, epoch=epoch, device=self.device,
                    amp_dtype=self.amp_dtype, forward_fn=model_forward_with_batch_context)
            if not run_detect:
                det_metrics = {
                    "skipped": True,
                    "detect_every": int(self.args.detect_every),
                }
            val_total = float(val_metrics["total"])
            val_total_tensor = torch.tensor([val_total], device=self.device, dtype=torch.float64)
            if self.distributed:
                dist.broadcast(val_total_tensor, src=0)
            if self.plateau_scheduler is not None:
                self.plateau_scheduler.step(float(val_total_tensor.item()))
            checkpoint_rng = gather_rng(self.device) if self.args.save_optimizer_state else None
            if self.is_main:
                lr_groups = {
                    str(group.get("name", idx)): float(group["lr"])
                    for idx, group in enumerate(self.optimizer.param_groups)
                }
                if isinstance(self.sam_iteration_scheduler, HoldCosineIterationLR):
                    lr_groups = self.sam_iteration_scheduler.last_update_lrs()
                effective_mask_outer_weight = mask_outer_weight_for_epoch(epoch, epoch_weights)
                log_line = {
                    "epoch": epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                    "detection": det_metrics,
                    "lr": next(iter(lr_groups.values())),
                    "lr_groups": lr_groups,
                    "mask_effective_outer_weight": effective_mask_outer_weight,
                    "proposal_frozen": proposal_frozen,
                    "encoder_frozen": encoder_frozen,
                    "sam_phase2_active": _phase2_active(epoch),
                    "sam_phase2_lr_overrides": dict(self.sam_phase2_lr_overrides),
                    "proposal_loss_weights": {
                        "confidence": float(epoch_weights.confidence_outer_weight),
                        "shape": float(epoch_weights.shape_outer_weight),
                        "offset": float(epoch_weights.offset_loss_weight)
                        if self.args.proposal_mode == "heatmap"
                        else 0.0,
                        "small_shape": float(epoch_weights.small_shape_loss_weight),
                    },
                }
                if self.sam_iteration_scheduler is not None:
                    log_line["lr_schedule"] = self.sam_iteration_scheduler.state_dict()
                if run_detect:
                    detection_json = (
                        json.dumps({"epoch": int(epoch) + 1, **det_metrics}, indent=2) + "\n"
                    )
                    (
                        self.out_dir / f"detection_metrics_epoch_{int(epoch) + 1:04d}.json"
                    ).write_text(detection_json)
                    (self.out_dir / "detection_metrics_latest.json").write_text(detection_json)
                    link_epoch_json = (
                        self.out_dir / f"linking_metrics_epoch_{int(epoch) + 1:04d}.json"
                    )
                    if _write_linking_metrics_json(link_epoch_json, det_metrics, epoch=int(epoch)):
                        link_latest_json = self.out_dir / "linking_metrics_latest.json"
                        _write_linking_metrics_json(link_latest_json, det_metrics, epoch=int(epoch))
                        det_metrics["linking_metrics_json"] = str(link_epoch_json)
                        det_metrics["linking_metrics_latest_json"] = str(link_latest_json)
                if self.run is not None:
                    epoch_payload = wandb_epoch_metrics(
                        log_line,
                        step=self.global_step,
                        weights=epoch_weights,
                        args=self.args,
                        run_detect=run_detect,
                    )
                    _log_training_wandb(self.run, epoch_payload, step=self.global_step)
                ckpt = _checkpoint_payload(
                    self.model,
                    model_variant=self.model_variant,
                    epoch=epoch,
                    args=self.args,
                    weights=self.weights,
                    center_radius_px=self.center_radius_px,
                    val_metrics=val_metrics,
                    det_metrics=det_metrics,
                )
                if self.args.save_optimizer_state:
                    ckpt["training_state"] = training_state(
                        self.optimizer,
                        self.sam_iteration_scheduler or self.plateau_scheduler,
                        epoch=epoch,
                        global_step=self.global_step,
                        best_val=min(self.best_val, float(val_total_tensor.item())),
                        rng_states=checkpoint_rng,
                        train_digest=self.train_state_digest,
                        loader_length=self.initial_loader_length,
                        phase2_applied=self.sam_phase2_applied,
                    )
                completed_epoch = epoch + 1
                numbered = self.checkpoint_dir / f"epoch_{completed_epoch:04d}.pt"
                keep = completed_epoch in self.args.keep_epoch_checkpoint
                if self.args.ckpt_interval < 0:
                    last = self.checkpoint_dir / "last.pt"
                    atomic_save(ckpt, last)
                    if keep:
                        link_tmp = numbered.with_name(numbered.name + ".link.tmp")
                        link_tmp.unlink(missing_ok=True)
                        os.link(last, link_tmp)
                        link_tmp.replace(numbered)
                elif keep or (
                    self.args.ckpt_interval > 0 and completed_epoch % self.args.ckpt_interval == 0
                ):
                    atomic_save(ckpt, numbered)
                best_updated = False
                if val_metrics["total"] < self.best_val:
                    self.best_val = val_metrics["total"]
                    atomic_save(ckpt, self.checkpoint_dir / "best.pt")
                    best_updated = True
                log_line["best_updated"] = best_updated
                print(json.dumps(log_line, indent=2))
            _sync_distributed()
            stop_file = os.environ.get("CELLECT_STOP_AFTER_EPOCH_FILE")
            if stop_file:
                stop = torch.tensor(self.is_main and Path(stop_file).is_file(), device=self.device)
                if self.distributed:
                    dist.broadcast(stop, src=0)
                if stop.item():
                    if self.is_main:
                        print(f"Handoff requested after checkpoint for epoch {epoch + 1}", flush=True)
                    break

    def train(self):
        return self.fit()

    def close(self, exit_code=0):
        try:
            _finish_wandb_run(self.gradient_run, exit_code=exit_code)
        finally:
            _finish_wandb_run(self.run, exit_code=exit_code)
