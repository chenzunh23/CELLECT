"""
Train and evaluate the 2D CELLECT-style astronomy model on LSST/HSC FITS cutouts.

The dense losses intentionally keep CELLECT's original constants.  Dataset and
training/evaluation logic lives in astro_train_data.py and astro_train_ops.py;
shared orchestration helpers live in utils/ so this file stays focused on CLI,
model construction, and distributed training orchestration.
"""

from __future__ import annotations

from utils.gradient_debug import create_gradient_debugger
from utils.training_config import _parse_training_args, build_arg_parser, configure_proposals, validate_training_args
from utils.training_reports import (
    _write_eval_sources_csv, _write_linking_metrics_json, create_prediction_recorder, wandb_epoch_metrics,
)
from utils.hang_debug import register_worker_stack_dump

import argparse
import fcntl
import json
import os
import random
import wandb
from contextlib import suppress
from functools import partial
from dataclasses import asdict, replace
from pathlib import Path
import sys
from typing import Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler

from astro_cellect2d import AstroUNet2D, FusedEncoderMultiBandAstroCELLECT2D, MultiBandAstroCELLECT2D
from astro_match_eval import parse_ex_band_pairs as parse_matcher_ex_band_pairs
from sam_backbone import build_sam_cellect2d
from sam_backbone.losses import mask_outer_weight_for_epoch
from astro_train_data import (
    AstroCutoutDataset,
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
    HardTripletLoss,
    LossWeights,
    generate_pu_pseudo_labels,
    run_epoch,
    validate_epoch,
)
from utils.train_eval_utils import (
    WarmupStepIterationLR,
    checkpoint_payload as _checkpoint_payload,
    cleanup_distributed as _cleanup_distributed,
    filter_records_by_patches as _filter_records_by_patches,
    is_main as _is_main,
    loader_kwargs as _loader_kwargs,
    parse_patch_specs as _parse_patch_specs,
    record_patch_label as _record_patch_label,
    sam_optimizer_param_groups,
    setup_distributed as _setup_distributed,
    state_dict_cpu_copy as _state_dict_cpu_copy,
    sync_distributed as _sync_distributed,
    wrap_ddp as _wrap_ddp,
)
from utils.training_resume import (
    atomic_save, gather_rng, load_cellect_checkpoint, records_digest, restore_rng,
    restore_training, training_state,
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


def _compile_sam_runtime_model(model: nn.Module, args: argparse.Namespace, *, is_main: bool) -> nn.Module:
    if not bool(getattr(args, "sam_compile", False)):
        return model
    if str(getattr(args, "model_variant", "")) != "sam_per_band":
        if is_main:
            print("WARNING: --sam-compile is only used with --model-variant sam_per_band; ignoring.")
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


def _compile_sam_mask_decoder_modules(model: nn.Module, args: argparse.Namespace, *, is_main: bool) -> nn.Module:
    if not bool(getattr(args, "sam_compile_mask_decoder", False)):
        return model
    if str(getattr(args, "model_variant", "")) != "sam_per_band":
        if is_main:
            print("WARNING: --sam-compile-mask-decoder is only used with --model-variant sam_per_band; ignoring.")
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


def _init_wandb_or_disable(
    args: argparse.Namespace,
    *,
    out_dir: Path,
    metadata: dict[str, object],
    is_main: bool,
):
    if not is_main or str(args.wandb_mode) == "disabled":
        return None
    try:
        run = wandb.init(
            project=str(args.wandb_project),
            entity=str(args.wandb_entity) if args.wandb_entity else None,
            name=str(args.wandb_run_name) if args.wandb_run_name else out_dir.name,
            dir=str(out_dir),
            config=metadata,
            mode=str(args.wandb_mode),
        )
    except Exception as exc:
        if args.wandb_mode == "online" and os.environ.get("WANDB_RESUME", "").lower() == "must":
            raise RuntimeError("W&B could not resume the required run (WANDB_RESUME=must)") from exc
        print(
            "WARNING: wandb initialization failed; continuing with wandb disabled. "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return None
    wandb.define_metric("iteration")
    wandb.define_metric("epoch")
    wandb.define_metric("train/iteration/*", step_metric="iteration")
    wandb.define_metric("lr/iteration/*", step_metric="iteration")
    wandb.define_metric("lr/epoch/*", step_metric="epoch")
    wandb.define_metric("val/epoch/*", step_metric="epoch")
    wandb.define_metric("detection/val/*", step_metric="epoch")
    wandb.define_metric("train/epoch/*", step_metric="epoch")
    wandb.define_metric("adam/*", step_metric="iteration")
    return run


def _log_training_wandb(run, payload, *, step: int, commit: bool | None = None) -> None:
    # W&B resuming an existing run cannot replace already committed steps.
    if run is not None and int(step) >= run.starting_step:
        run.log(payload, step=int(step), commit=commit)


def _finish_wandb_run(run, *, exit_code: int) -> None:
    if run is None:
        return
    try:
        run.finish(exit_code=exit_code)
    except Exception as exc:
        # In particular, a broken terminal must not mask a training exception.
        with suppress(OSError):
            print(f"WARNING: W&B finish failed: {type(exc).__name__}: {exc}", flush=True)


def _lock_checkpoint_output(directory: Path, resume: Path | None):
    """Prevent a new/forked run from overwriting a previous run's weights."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / '.cellect-training.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        occupied = any((directory / name).exists() for name in ('best.pt', 'last.pt', 'run_config.json'))
        occupied = occupied or any(directory.glob('epoch_*.pt'))
        if occupied and (resume is None or resume.resolve().parent != directory.resolve()):
            raise FileExistsError(f'Checkpoint output already belongs to a run: {directory}. '
                                  'Choose a fresh --checkpoint-dir, or resume in place from this directory.')
    except BaseException:
        lock.close()
        raise
    return lock


def _checkpoint_output_directory(args, out_dir: Path) -> Path:
    if args.checkpoint_dir:
        return _expand_path(args.checkpoint_dir)
    root = _expand_path(os.environ.get('CELLECT_CHECKPOINT_ROOT', '/data/czh23/ckpts'))
    if args.mode == 'train' and not out_dir.resolve().is_relative_to(root.resolve()):
        name = args.wandb_run_name or out_dir.name
        if Path(name).name != name or name in ('', '.', '..'):
            raise ValueError('Set --checkpoint-dir explicitly for a non-filename run name')
        return root / name
    return out_dir


def main() -> None:
    args = _parse_training_args()
    validate_training_args(args)
    scaling_summary = None
    if int(os.environ.get('RANK', '0')) == 0:
        if args.data_format == 'zarr':
            from astro_train_zarr_data import log_zarr_scaling
            scaling_summary = log_zarr_scaling(_expand_path(args.root), hsc_root=args.hsc_zarr_root,
                space_root=args.space_zarr_root, bands=args.bands, image_level=args.zarr_random_image_batches)
        else:
            print('[scaling] Training input=legacy FITS; scaling=astro_zscale_preprocess (not Zarr RGB)', flush=True)
    inferred_proposal={'proposal_mode':'ordinal','heatmap_image_fusion':False}
    input_checkpoint = None
    checkpoint_model_state = {}
    saved_training_state = None
    saved_loss_config = None
    if args.checkpoint:
        from sam_backbone.heatmap import proposal_kwargs_from_state_dict
        input_checkpoint = load_cellect_checkpoint(_expand_path(args.checkpoint))
        checkpoint_model_state = input_checkpoint.get('model', input_checkpoint)
        if args.resume:
            saved_training_state = input_checkpoint.get('training_state')
            if saved_training_state is None:
                raise ValueError('Checkpoint has no optimizer training_state; use --checkpoint for weights-only initialization')
            saved_loss_config = input_checkpoint.get('loss_weights')
        inferred_proposal=proposal_kwargs_from_state_dict(checkpoint_model_state)
        saved_args=input_checkpoint.get('args',{})
        if args.resume and saved_args.get("sam_init") == "random" and args.sam_init != "random":
            raise ValueError("Resume this scratch run with --sam-init random and the original LR settings")
        if args.resume and args.sam_init == "random" and saved_args.get("sam_init") != "random":
            raise ValueError("--sam-init random can only resume a checkpoint from a random-init run")
        for name in ('heatmap_loss','heatmap_sigma_mode','heatmap_sigma','heatmap_sigma_min',
                     'heatmap_sigma_max','heatmap_boundary_tolerance','heatmap_psf_ee_root',
                     'offset_center_size','offset_loss_weight'):
            flag='--'+name.replace('_','-')
            if name in saved_args and not any(t==flag or t.startswith(flag+'=') for t in sys.argv[1:]):
                setattr(args,name,saved_args[name])
    configure_proposals(args, inferred_proposal)
    distributed, rank, world_size, local_rank, device, backend = _setup_distributed(args)
    is_main = _is_main(rank)
    run = None
    gradient_run = None
    checkpoint_lock = None
    exit_code = 0
    if device.type == "cuda" and not bool(args.disable_tf32):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
    amp_dtype = torch.bfloat16 if device.type == "cuda" and args.amp == "bf16" else None

    try:
        seed = int(args.seed) + int(rank)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        root = _expand_path(args.root)
        reference_dir = _expand_path(args.reference_dir) if args.reference_dir else None
        cutout_dir = _expand_path(args.cutout_dir) if args.cutout_dir else None
        band_reference_root = _expand_path(args.band_reference_root) if args.band_reference_root else None
        targets_dir = _expand_path(args.targets_dir) if args.targets_dir else (root / "targets")
        if not targets_dir.exists():
            targets_dir = None
        image_cache_dir = _expand_path(args.image_cache_dir) if args.image_cache_dir else None
        out_dir = _expand_path(args.out_dir)
        checkpoint_dir = _checkpoint_output_directory(args, out_dir)
        if is_main:
            if args.mode == 'train':
                checkpoint_lock = _lock_checkpoint_output(checkpoint_dir, _expand_path(args.resume) if args.resume else None)
            out_dir.mkdir(parents=True, exist_ok=True)
        _sync_distributed()

        if args.mode == "eval" and distributed and not is_main:
            _sync_distributed()
            return

        eval_patch_specs = _parse_patch_specs(args.eval_patches, args.eval_patches_file)
        train_patch_specs = _parse_patch_specs(args.train_patches, args.train_patches_file)
        val_patch_specs = _parse_patch_specs(args.val_patches, args.val_patches_file)
        explicit_train_val_patches = args.mode == "train" and (bool(train_patch_specs) or bool(val_patch_specs))
        discover_max_records = None if ((args.mode == "eval" and eval_patch_specs) or explicit_train_val_patches) else args.max_records
        if list(args.bands) == ["all"]:
            if args.data_format != "zarr" or not args.zarr_random_image_batches:
                raise ValueError("--bands all requires image-level Zarr")
            args.bands = discover_zarr_image_bands(root,hsc_root=args.hsc_zarr_root,space_root=args.space_zarr_root)
            if not args.bands:
                raise RuntimeError("No completed image-level stores found")
            if is_main:
                print(f"Discovered filters: {args.bands}")
        if args.data_format == "zarr":
            if reference_dir is not None or cutout_dir is not None or band_reference_root is not None:
                raise ValueError("--reference-dir/--cutout-dir/--band-reference-root are legacy-only options")
            if bool(args.zarr_random_image_batches):
                records = discover_zarr_image_records(root, bands=args.bands, max_records=discover_max_records,
                    hsc_root=args.hsc_zarr_root,space_root=args.space_zarr_root,
                    include_grid_gap_tiles=args.include_grid_gap_tiles)
                if is_main:
                    print('Zarr inputs: '+json.dumps({k:str(v) for k,v in zarr_image_input_roots(
                        root,hsc_root=args.hsc_zarr_root,space_root=args.space_zarr_root).items()}),flush=True)
                    print(
                        f"Using {len(records)} image-level Zarr records for SAM training; "
                        f"batch-size={args.batch_size} counts images."
                    )
            else:
                records = discover_zarr_records(root, bands=args.bands, max_records=discover_max_records,
                                                include_grid_gap_tiles=args.include_grid_gap_tiles)
            if is_main:
                print(f"[zarr] include_grid_gap_tiles={args.include_grid_gap_tiles} (before split/sampling)", flush=True)
        else:
            records = discover_cutout_records(
                root,
                reference_dir=reference_dir,
                cutout_dir=cutout_dir,
                band_reference_root=band_reference_root,
                bands=args.bands,
                max_records=discover_max_records,
            )
        dataset_sources = args.eval_dataset_sources if args.mode == "eval" and args.eval_dataset_sources else args.dataset_sources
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
                raise RuntimeError(f"No eval records matched requested patches: {sorted(eval_patch_specs)}")
            if is_main:
                selected_patches = sorted({_record_patch_label(rec, root) for rec in records})
                print(
                    f"Eval patch filter selected {len(records)} / {before_count} records "
                    f"from patches: {selected_patches}"
                )
        if explicit_train_val_patches:
            all_records = list(records)
            if args.train_dataset_sources:
                all_train_source_records = _filter_records_by_dataset_sources(all_records, args.train_dataset_sources)
            else:
                all_train_source_records = list(all_records)
            if args.val_dataset_sources:
                all_val_source_records = _filter_records_by_dataset_sources(all_records, args.val_dataset_sources)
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
                raise RuntimeError(f"No train records matched requested patches: {sorted(train_patch_specs)}")
            if not val_records:
                raise RuntimeError(f"No validation records matched requested patches: {sorted(val_patch_specs)}")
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
            if args.mode == "train" and (args.train_dataset_sources or args.val_dataset_sources):
                train_source_records = (
                    _filter_records_by_dataset_sources(records, args.train_dataset_sources)
                    if args.train_dataset_sources
                    else list(records)
                )
            else:
                train_source_records = list(records)
            train_records, val_records = split_records(
                train_source_records,
                args.val_fraction,
                args.seed,
                fixed_val_names=args.fixed_val_names,
                patch_val=args.patch_val,
            )
            if args.mode == "train" and args.val_dataset_sources:
                val_source_records = _filter_records_by_dataset_sources(records, args.val_dataset_sources)
                val_names = {rec.name for rec in val_records}
                val_records = [rec for rec in val_source_records if rec.name in val_names]
        available_record_names = set()
        for rec in records:
            available_record_names.update(_record_name_aliases(rec))
        missing_fixed_val = sorted(set(args.fixed_val_names) - available_record_names)
        if missing_fixed_val and is_main:
            print(f"WARNING: fixed validation tile(s) not found and cannot be forced into val: {missing_fixed_val}")
        if args.mode == "eval":
            val_records = records
        if args.proposal_mode=='heatmap' and args.heatmap_sigma_mode=='psf-ee':
            from preprocessing.utils.heatmap_sigma import resolve_sigma
            from astro_train_zarr_data import _parse_zarr_uri
            from utils.cold_zarr import read_zarr_store_attrs
            stores={_parse_zarr_uri(rec.image_paths[0])[0] for rec in train_records+val_records}
            for store in sorted(stores):
                meta=read_zarr_store_attrs(store)
                calibration={k:meta.get(k) for k in ('confidence_config','image_fits','reference_fits','patch','dataset')}
                for band in meta['bands']:
                    resolve_sigma(json.dumps(calibration,sort_keys=True),band,args.heatmap_psf_ee_root,
                        args.heatmap_sigma_min,args.heatmap_sigma_max)
            if is_main:print(f'Validated PSF-EE heatmap calibration for {len(stores)} stores',flush=True)

        center_radius_px = (
            float(args.match_radius)
            if args.match_radius is not None
            else float(args.center_tolerance_arcsec) / max(float(args.pixel_scale_arcsec), 1e-12)
        )
        weights = LossWeights(
            segmentation_binary=tuple(float(v) for v in args.segmentation_class_weights[:2]),
            segmentation_outer_weight=float(args.seg_loss_weight),
            segmentation_loss_stride=max(1, int(args.seg_loss_stride)),
            confidence_outer_weight=float(args.confidence_loss_weight),
            confidence_pos_weight=float(args.confidence_pos_weight),
            confidence_loss_mode=str(args.confidence_loss_mode),
            heatmap_loss=args.heatmap_loss,heatmap_sigma=args.heatmap_sigma,
            heatmap_sigma_mode=args.heatmap_sigma_mode,heatmap_sigma_min=args.heatmap_sigma_min,
            heatmap_sigma_max=args.heatmap_sigma_max,heatmap_boundary_tolerance=args.heatmap_boundary_tolerance,
            heatmap_psf_ee_root=args.heatmap_psf_ee_root,offset_center_size=args.offset_center_size,
            offset_loss_weight=args.offset_loss_weight,
            confidence_ce_weights=tuple(float(v) for v in args.confidence_ce_weights),
            confidence_cumulative_weight=float(args.confidence_cumulative_weight),
            style_router_loss_weight=(
                float(args.style_router_loss_weight) if bool(args.sam_encoder_style_prompt) else 0.0
            ),
            small_shape_loss_weight=float(args.small_shape_loss_weight),
            small_shape_area_min=float(args.small_shape_area_min),
            small_shape_area_tau=float(args.small_shape_area_tau),
            small_shape_ordinal_threshold=float(args.small_shape_ordinal_threshold),
            small_shape_scope=str(args.small_shape_scope),
            shape_outer_weight=float(args.shape_loss_weight),
            shape_loss_mode=str(args.shape_loss_mode),
            shape_center_size=int(args.shape_center_size),
            shape_geometry_loss=str(args.shape_geometry_loss),
            center_position=float(args.center_loss_weight),
            shape_angle_weight=float(args.shape_angle_weight),
            triplet_outer_weight=float(args.triplet_outer_weight),
            matcher_outer_weight=float(args.matcher_outer_weight),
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
        pseudo_label_path = out_dir / "pseudo_labels" / "latest.json" if args.enable_pu_self_training else None
        dataset_cls = ZarrCutoutDataset if args.data_format == "zarr" else AstroCutoutDataset
        if args.data_format == "zarr" and args.enable_pu_self_training:
            raise ValueError("--enable-pu-self-training is not yet supported with --data-format zarr")
        train_ds = dataset_cls(
            train_records,
            augment=True,
            pseudo_label_path=pseudo_label_path,
            pseudo_confidence_weight=args.pu_pseudo_conf_weight,
            pseudo_seg_weight=args.pu_pseudo_seg_weight,
            pseudo_shape_weight=args.pu_pseudo_shape_weight,
            **common_ds,
        )
        val_ds = dataset_cls(
            val_records,
            augment=False,
            load_eval_ignore_sources=args.mode == "eval" or int(args.detect_every) > 0,
            **common_ds,
        )
        pseudo_detect_loader = None
        if args.enable_pu_self_training and is_main and args.mode == "train":
            pseudo_detect_ds = dataset_cls(train_records, augment=False, **common_ds)
            pseudo_kwargs = {
                "batch_size": args.batch_size,
                "shuffle": False,
                "num_workers": args.num_workers,
                "collate_fn": collate_cutouts,
                "pin_memory": bool(args.pin_memory),
            }
            if int(args.num_workers) > 0:
                pseudo_kwargs["persistent_workers"] = bool(args.persistent_workers)
                pseudo_kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
                pseudo_kwargs['multiprocessing_context'] = args.loader_start_method
            pseudo_detect_loader = DataLoader(pseudo_detect_ds, **pseudo_kwargs)
        train_epoch_setter = None
        use_zarr_worker_chunks = args.data_format == "zarr" and bool(args.zarr_worker_owned_chunks)
        use_zarr_chunk_batches = args.data_format == "zarr" and bool(args.zarr_chunk_local_batches)
        if is_main and int(args.num_workers) > 0:
            print(f'DataLoader workers={args.num_workers}, start_method={args.loader_start_method}', flush=True)
        if use_zarr_worker_chunks:
            train_iter_ds = (
                ZarrChunkBatchIterableDataset(
                    train_records,
                    batch_size=args.batch_size,
                    shuffle=args.mode == "train",
                    seed=args.seed,
                    num_replicas=world_size if distributed and args.mode == "train" else 1,
                    rank=rank if distributed and args.mode == "train" else 0,
                    drop_last=bool(args.zarr_drop_last),
                    shuffle_within_chunk=bool(args.zarr_shuffle_within_chunk),
                    equalize_replicas=bool(distributed and args.mode == "train"),
                    augment=True,
                    multiprocessing_context=args.loader_start_method,
                    pseudo_label_path=pseudo_label_path,
                    pseudo_confidence_weight=args.pu_pseudo_conf_weight,
                    pseudo_seg_weight=args.pu_pseudo_seg_weight,
                    pseudo_shape_weight=args.pu_pseudo_shape_weight,
                    **common_ds,
                )
                if args.mode == "train"
                else None
            )
            val_iter_ds = ZarrChunkBatchIterableDataset(
                val_records,
                batch_size=args.batch_size,
                shuffle=False,
                seed=args.seed,
                num_replicas=world_size if distributed and args.mode == "train" else 1,
                rank=rank if distributed and args.mode == "train" else 0,
                drop_last=False,
                shuffle_within_chunk=False,
                augment=False,
                multiprocessing_context=args.loader_start_method,
                load_eval_ignore_sources=args.mode == "eval" or int(args.detect_every) > 0,
                **common_ds,
            )

            def _zarr_iter_loader_kwargs():
                kwargs: dict[str, object] = {
                    "batch_size": None,
                    "num_workers": args.num_workers,
                    "collate_fn": zarr_passthrough_batch,
                    "pin_memory": bool(args.pin_memory),
                }
                if int(args.num_workers) > 0:
                    kwargs["persistent_workers"] = bool(args.persistent_workers)
                    kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
                    kwargs['multiprocessing_context'] = args.loader_start_method
                    if args.gradient_debug and args.gradient_debug_hang_timeout > 0:
                        kwargs['worker_init_fn'] = partial(register_worker_stack_dump,
                            output_dir=str(out_dir/'gradient_debug'/'hang_stacks'), rank=rank)
                if args.save_optimizer_state:
                    kwargs['generator'] = torch.Generator().manual_seed(int(args.seed) + int(rank))
                return kwargs

            train_sampler = None
            train_loader = DataLoader(train_iter_ds, **_zarr_iter_loader_kwargs()) if train_iter_ds is not None else None
            val_loader = DataLoader(val_iter_ds, **_zarr_iter_loader_kwargs())
            train_epoch_setter = train_iter_ds
            if train_iter_ds is not None and is_main:
                train_batches = len(train_iter_ds)
                if train_batches == 0:
                    raise ValueError(
                        "Zarr worker-owned train iterator produced 0 batches. "
                        f"batch_size={int(args.batch_size)}, zarr_drop_last={bool(args.zarr_drop_last)}, "
                        f"max_local_chunk_size={int(train_iter_ds.max_local_chunk_size())}. "
                        "Use batch_size <= the Zarr chunk tile count, disable --zarr-drop-last, "
                        "or regenerate Zarr with a larger --chunk-tiles/CHUNK_TILES."
                    )
                incomplete_train_batches = int(train_iter_ds.incomplete_batch_count())
                if incomplete_train_batches > 0:
                    message = (
                        f"WARNING: worker-owned Zarr chunk iterator will emit {incomplete_train_batches} "
                        f"incomplete train batch(es) on rank {rank}; batch-size changes can trigger "
                        "extra torch.compile recompilation pauses."
                    )
                    if (bool(args.sam_compile) or bool(args.sam_compile_mask_decoder)) and not bool(args.zarr_drop_last):
                        message += " Add --zarr-drop-last for compile-heavy runs."
                    print(message, flush=True)
            num_val_local = int(val_iter_ds.local_sample_count())
        elif use_zarr_chunk_batches:
            train_sampler = (
                ZarrChunkLocalBatchSampler(
                    train_records,
                    batch_size=args.batch_size,
                    shuffle=args.mode == "train",
                    seed=args.seed,
                    num_replicas=world_size if distributed and args.mode == "train" else 1,
                    rank=rank if distributed and args.mode == "train" else 0,
                    drop_last=bool(args.zarr_drop_last),
                    shuffle_within_chunk=bool(args.zarr_shuffle_within_chunk),
                    equalize_replicas=bool(distributed and args.mode == "train"),
                )
                if args.mode == "train"
                else None
            )
            val_batch_sampler = ZarrChunkLocalBatchSampler(
                val_records,
                batch_size=args.batch_size,
                shuffle=False,
                seed=args.seed,
                num_replicas=world_size if distributed and args.mode == "train" else 1,
                rank=rank if distributed and args.mode == "train" else 0,
                drop_last=False,
                shuffle_within_chunk=False,
            )

            def _zarr_loader_kwargs(batch_sampler):
                kwargs: dict[str, object] = {
                    "batch_sampler": batch_sampler,
                    "num_workers": args.num_workers,
                    "collate_fn": collate_cutouts,
                    "pin_memory": bool(args.pin_memory),
                }
                if int(args.num_workers) > 0:
                    kwargs["persistent_workers"] = bool(args.persistent_workers)
                    kwargs["prefetch_factor"] = max(1, int(args.prefetch_factor))
                    kwargs['multiprocessing_context'] = args.loader_start_method
                return kwargs

            train_loader = DataLoader(train_ds, **_zarr_loader_kwargs(train_sampler)) if train_sampler is not None else None
            val_loader = DataLoader(val_ds, **_zarr_loader_kwargs(val_batch_sampler))
            if train_sampler is not None and is_main:
                train_batches = len(train_sampler)
                if train_batches == 0:
                    raise ValueError(
                        "Zarr chunk-local train sampler produced 0 batches. "
                        f"batch_size={int(args.batch_size)}, zarr_drop_last={bool(args.zarr_drop_last)}, "
                        f"max_local_chunk_size={int(train_sampler.max_local_chunk_size())}. "
                        "Use batch_size <= the Zarr chunk tile count, disable --zarr-drop-last, "
                        "or regenerate Zarr with a larger --chunk-tiles/CHUNK_TILES."
                    )
                incomplete_train_batches = sum(1 for batch in train_sampler if len(batch) < int(args.batch_size))
                if incomplete_train_batches > 0:
                    message = (
                        f"WARNING: Zarr chunk-local sampler will emit {incomplete_train_batches} "
                        f"incomplete train batch(es) on rank {rank}; batch-size changes can trigger "
                        "extra torch.compile recompilation pauses."
                    )
                    if (bool(args.sam_compile) or bool(args.sam_compile_mask_decoder)) and not bool(args.zarr_drop_last):
                        message += " Add --zarr-drop-last for compile-heavy runs."
                    print(message, flush=True)
            num_val_local = sum(len(batch) for batch in val_batch_sampler)
            train_epoch_setter = train_sampler
        else:
            train_sampler = (
                DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
                if distributed and args.mode == "train"
                else None
            )
            val_loader_ds = (
                Subset(val_ds, list(range(rank, len(val_ds), world_size)))
                if distributed and args.mode == "train"
                else val_ds
            )
            train_loader = DataLoader(train_ds, **_loader_kwargs(args, shuffle=train_sampler is None, sampler=train_sampler))
            val_loader = DataLoader(val_loader_ds, **_loader_kwargs(args, shuffle=False))
            num_val_local = len(val_loader_ds)
            train_epoch_setter = train_sampler

        if args.model_variant == "auto":
            model_variant = "fused_encoder" if len(args.bands) > 1 or args.enable_en_loss else "fused"
        else:
            model_variant = args.model_variant
        args.model_variant = model_variant
        if bool(args.sam_prompt_ir) and model_variant!='sam_per_band':
            raise ValueError('--sam-prompt-ir requires --model-variant sam_per_band')
        if bool(args.heatmap_image_fusion) and model_variant!='sam_per_band':
            raise ValueError('--image-fusion requires --model-variant sam_per_band')
        if model_variant == "sam_per_band":
            if (
                int(args.sam_lr_phase2_epoch) < 0
                and (
                    args.sam_encoder_lr_after is not None
                    or args.sam_head_lr_after is not None
                    or args.sam_decoder_lr_after is not None
                )
            ):
                raise ValueError(
                    "--sam-*-lr-after requires --sam-lr-phase2-epoch >= 0; otherwise the LR override never activates."
                )
        matcher_variant = model_variant in ("per_band", "fused_encoder", "sam_per_band")
        ex_enabled = matcher_variant and len(args.bands) > 1 and not args.disable_ex_loss
        en_enabled = matcher_variant and bool(args.enable_en_loss)
        en_postprocess_enabled = matcher_variant and (bool(args.use_en_postprocess) or en_enabled)
        ex_link_postprocess_enabled = bool(args.detection_linking) and matcher_variant and len(args.bands) > 1 and bool(args.use_ex_link_postprocess)
        train_detect_ex_link_enabled = bool(args.detection_linking) and ex_enabled and bool(args.train_detect_ex_link)
        ex_band_pairs = (
            parse_matcher_ex_band_pairs(args.bands, core_band=args.ex_core_band, pair_specs=args.ex_band_pairs)
            if ex_enabled
            else tuple()
        )

        if model_variant == "sam_per_band":
            from sam_backbone.prompt_ir import PromptIRConfig, normalize_prompt_ir_stages, prompt_ir_kwargs_from_state_dict
            inferred_prompt=prompt_ir_kwargs_from_state_dict(checkpoint_model_state)
            if args.sam_prompt_ir is None:args.sam_prompt_ir=inferred_prompt['decoder_prompt_ir']
            prompt_config=dict(inferred_prompt.get('prompt_ir_config',{}))
            for option,key in [('sam_prompt_ir_components','num_prompts'),('sam_prompt_ir_dim','prompt_dim'),
                               ('sam_prompt_ir_size','prompt_size'),('sam_prompt_ir_scale','init_scale'),
                               ('sam_prompt_ir_image_conditioning','image_conditioning'),
                               ('sam_prompt_ir_image_channels','image_channels')]:
                if getattr(args,option) is not None:prompt_config[key]=getattr(args,option)
            args.sam_prompt_ir_config=asdict(PromptIRConfig(**prompt_config))
            args.sam_prompt_ir_stages=list(normalize_prompt_ir_stages(args.sam_prompt_ir_stages or
                inferred_prompt.get('prompt_ir_stages',('stem','up1','up2'))))
            if args.sam_prompt_ir_lr is None:
                args.sam_prompt_ir_lr=5.*max(float(args.lr),float(args.sam_encoder_lr))
            if not np.isfinite(args.sam_prompt_ir_lr) or args.sam_prompt_ir_lr<0:
                raise ValueError('--sam-prompt-ir-lr must be finite and nonnegative')
            if args.sam_encoder_style_prompt is None:
                args.sam_encoder_style_prompt = any(
                    "encoder.style_router." in str(key)
                    or "encoder.image_encoder.style_adapters." in str(key)
                    for key in checkpoint_model_state
                )
            if (
                bool(args.zarr_random_image_batches)
                and bool(args.sam_encoder_style_prompt)
            ):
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
                raise ValueError("--sam-encoder-style-prompt and --sam-decoder-film cannot be enabled together")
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
                    if args.sam_checkpoint and input_checkpoint is None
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
                candidate_count=args.matcher_candidate_count,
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
                candidate_count=args.matcher_candidate_count,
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
                candidate_count=args.matcher_candidate_count,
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

        if input_checkpoint is not None:
            if not args.resume and model_variant == "sam_per_band" and (
                bool(args.sam_decoder_film) or bool(args.sam_encoder_style_prompt) or bool(args.sam_prompt_ir)
                or bool(args.heatmap_image_fusion)
            ):
                incompatible = model.load_state_dict(checkpoint_model_state, strict=False)
                allowed_missing_prefixes = []
                if args.heatmap_image_fusion:
                    allowed_missing_prefixes.append('decoder.heatmap_image_pyramid.')
                if bool(args.sam_prompt_ir):
                    allowed_missing_prefixes.append('decoder.prompt_ir.')
                if bool(args.sam_decoder_film):
                    allowed_missing_prefixes.append("decoder.denoised_film.")
                if bool(args.sam_encoder_style_prompt):
                    allowed_missing_prefixes.extend((
                        "encoder.style_router.",
                        "encoder.style_prompt_",
                        "encoder.image_encoder.style_adapters.",
                    ))
                invalid_missing = [
                    key for key in incompatible.missing_keys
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
            if hasattr(model, "EX") and hasattr(model, "EN"):
                if input_checkpoint.get("EX") is not None:
                    model.EX.load_state_dict(input_checkpoint["EX"])
                if input_checkpoint.get("EN") is not None:
                    model.EN.load_state_dict(input_checkpoint["EN"])

        # Retain only the optimizer/RNG payload needed by a full resume.
        del input_checkpoint, checkpoint_model_state
        model = _compile_sam_mask_decoder_modules(model, args, is_main=is_main)
        model = _compile_sam_runtime_model(model, args, is_main=is_main)

        if is_main and distributed:
            print(
                f"DDP enabled: backend={backend}, world_size={world_size}, "
                f"rank={rank}, local_rank={local_rank}, device={device}"
            )

        if args.mode == "eval":
            dense, det = validate_epoch(
                model,
                val_loader,
                device=device,
                weights=weights,
                triplet_loss_fn=HardTripletLoss(weights.triplet_margin),
                triplet_enabled=args.enable_triplet,
                ex_enabled=ex_enabled,
                en_enabled=en_enabled,
                matcher_candidate_count=args.matcher_candidate_count,
                matcher_max_anchors_per_band=args.matcher_max_anchors_per_band,
                triplet_max_sources_per_group=args.triplet_max_sources_per_group,
                triplet_negative_scope=args.triplet_negative_scope,
                ex_band_pairs=ex_band_pairs,
                center_radius_px=center_radius_px,
                compute_detection=True,
                threshold=args.confidence_threshold,
                nms_radius=args.nms_radius,
                confidence_score=args.confidence_score,
                use_ordinal_expectation=bool(args.use_ordinal_expectation),
                debug_ordinal_expectation=bool(args.debug_ordinal_expectation),
                center_refinement=args.center_refinement,
                center_refinement_radius=args.center_refinement_radius,
                use_en_postprocess=en_postprocess_enabled,
                en_threshold=args.en_postprocess_threshold,
                use_ex_link_postprocess=ex_link_postprocess_enabled,
                ex_link_threshold=args.ex_link_threshold,
                band_names=args.bands,
                detection_linking=bool(args.detection_linking),
                collect_candidate_stats=bool(args.debug_detection_metrics),
                ignore_mask_during_detection=bool(args.ignore_mask_during_detection),
                epoch_index=0,
                ellipse_sigma=float(args.ellipse_sigma),
                amp_dtype=amp_dtype,
                distributed=False,
                show_progress=is_main,
            )
            if is_main:
                if not args.no_eval_sources_csv:
                    eval_csv = _expand_path(args.eval_sources_csv) if args.eval_sources_csv else out_dir / "eval_sources.csv"
                    row_count = _write_eval_sources_csv(
                        model,
                        val_loader,
                        eval_csv,
                        device=device,
                        fits_hdu=args.fits_hdu,
                        threshold=args.confidence_threshold,
                        nms_radius=args.nms_radius,
                        confidence_score=args.confidence_score,
                        use_ordinal_expectation=bool(args.use_ordinal_expectation),
                        debug_ordinal_expectation=bool(args.debug_ordinal_expectation),
                        center_refinement=args.center_refinement,
                        center_refinement_radius=args.center_refinement_radius,
                        match_radius=center_radius_px,
                        pixel_scale_arcsec=float(args.pixel_scale_arcsec),
                        use_en_postprocess=en_postprocess_enabled,
                        en_candidate_count=args.matcher_candidate_count,
                        en_threshold=args.en_postprocess_threshold,
                        use_ex_link_postprocess=ex_link_postprocess_enabled,
                        ex_link_threshold=args.ex_link_threshold,
                        ex_band_pairs=ex_band_pairs,
                        band_names=args.bands,
                        show_progress=True,
                    )
                    det["sources_csv"] = str(eval_csv)
                    det["sources_csv_rows"] = row_count
                link_json = _expand_path(args.linking_metrics_json) if args.linking_metrics_json else out_dir / "linking_metrics.json"
                if _write_linking_metrics_json(link_json, det, epoch=None):
                    det["linking_metrics_json"] = str(link_json)
                (out_dir / "eval_metrics.json").write_text(json.dumps({"dense": dense, "detection": det}, indent=2) + "\n")
                print(json.dumps({"dense": dense, "detection": det}, indent=2))
            _sync_distributed()
            return

        if distributed:
            model = _wrap_ddp(model, args, device, local_rank)
            if is_main:
                print(
                    "DDP resolved: "
                    f"static_graph={bool(getattr(args, '_ddp_static_graph_resolved', False))}, "
                    f"find_unused_parameters={bool(getattr(args, '_ddp_find_unused_parameters_resolved', False))}"
                )
        # CELLECT style model
        sam_iteration_scheduler = None
        if model_variant != "sam_per_band":
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)
        else:
            total_steps = max(1, int(args.epochs) * max(1, len(train_loader)))
            warmup_steps = max(1, int(round(float(args.sam_warmup_ratio) * float(total_steps))))
            drop_steps = tuple(
                sorted(
                    {
                        min(total_steps, max(1, int(round(float(fraction) * float(total_steps)))))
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
                group=next(g for g in sam_param_groups if g['name']=='prompt_ir')
                print(f"Source PromptIR: stages={args.sam_prompt_ir_stages}, config={args.sam_prompt_ir_config}, "
                      f"parameters={sum(p.numel() for p in group['params'])}, peak_lr={group['lr']:.6g}",flush=True)
            use_fused_adamw = bool(args.sam_fused_adamw) and device.type == "cuda"
            if use_fused_adamw:
                try:
                    optimizer = torch.optim.AdamW(sam_param_groups, fused=True)
                except TypeError:
                    optimizer = torch.optim.AdamW(sam_param_groups)
                    use_fused_adamw = False
            else:
                optimizer = torch.optim.AdamW(sam_param_groups)
            sam_iteration_scheduler = WarmupStepIterationLR(
                optimizer,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                drop_steps=drop_steps,
                drop_gamma=float(args.sam_lr_drop_gamma),
            )
            if is_main and args.sam_init == "random":
                print(f"[SAM] random initialization (Xavier ViT, native prompt/mask/proposal heads); "
                      f"linear warmup {warmup_steps}/{total_steps} optimizer updates", flush=True)
            scheduler = None
            sam_phase2_lr_overrides: dict[str, float] = {}
            if int(args.sam_lr_phase2_epoch) >= 0:
                if args.sam_head_lr_after is not None:
                    sam_phase2_lr_overrides["head"] = float(args.sam_head_lr_after)
                    if args.sam_prompt_ir:
                        # Proposal freezing covers its adapters too. Otherwise
                        # retain the chosen prompt/head LR ratio in phase 2.
                        ratio=float(args.sam_prompt_ir_lr)/float(args.lr) if float(args.lr)>0 else 1.
                        sam_phase2_lr_overrides['prompt_ir']=float(args.sam_head_lr_after)*ratio
                if args.sam_encoder_lr_after is not None:
                    sam_phase2_lr_overrides["encoder"] = float(args.sam_encoder_lr_after)
                if args.sam_decoder_lr_after is not None:
                    sam_phase2_lr_overrides["sam_decoder"] = float(args.sam_decoder_lr_after)
        if model_variant != "sam_per_band":
            sam_phase2_lr_overrides = {}

        triplet_loss_fn = HardTripletLoss(weights.triplet_margin)

        best_val = float("inf")
        best_state_cpu: dict[str, torch.Tensor] | None = None
        global_step = 0
        start_epoch = 0
        resumed_phase2 = False
        resume_rng = None
        train_state_digest = records_digest(train_records + val_records)
        initial_loader_length = len(train_loader)
        if args.save_optimizer_state and use_zarr_worker_chunks and train_epoch_setter is not None:
            train_epoch_setter.deterministic_augment = True
        if saved_training_state is not None:
            if isinstance(saved_loss_config, dict):
                # Checkpoints written before this optional loss are exact CE-only resumes.
                saved_loss_config = {"confidence_cumulative_weight": 0.0, **saved_loss_config}
            if saved_loss_config != asdict(weights):
                raise ValueError('Full resume requires unchanged loss configuration; use --checkpoint for a new experiment')
            start_epoch, global_step, best_val, resumed_phase2 = restore_training(
                saved_training_state, optimizer, sam_iteration_scheduler or scheduler,
                device=device, train_digest=train_state_digest, loader_length=initial_loader_length)
            if args.stop_after_epoch is not None and start_epoch >= args.stop_after_epoch:
                raise ValueError('Resume checkpoint is already at or past --stop-after-epoch')
            resume_rng = saved_training_state['rng_states'][rank]
            if is_main:
                print(f'[resume] next epoch={start_epoch+1}, global iteration={global_step}; '
                      'Adam/scheduler/RNG restored', flush=True)
        del saved_training_state, saved_loss_config
        # All ranks must accept the checkpoint before rank 0 opens a W&B run.
        if args.resume:
            _sync_distributed()

        metadata = {
            "args": vars(args),
            "input_scaling": scaling_summary,
            'zarr_input_roots':({k:str(v) for k,v in zarr_image_input_roots(root,
                hsc_root=args.hsc_zarr_root,space_root=args.space_zarr_root).items()} if args.data_format=='zarr' else None),
            "loss_weights": asdict(weights),
            "mask_inactive_optimizer_policy": "clear_prompt_and_mask_grads_to_none_before_step",
            "num_records": len(records),
            "num_train": len(train_records),
            "num_val": len(val_records),
            "num_val_local": num_val_local,
            "fixed_val_names": list(args.fixed_val_names),
            "val_record_names": [rec.name for rec in val_records],
            "train_patch_specs": sorted(train_patch_specs),
            "val_patch_specs": sorted(val_patch_specs),
            "center_radius_px": center_radius_px,
            "confidence_score": str(args.confidence_score),
            "use_ordinal_expectation": bool(args.use_ordinal_expectation),
            "debug_ordinal_expectation": bool(args.debug_ordinal_expectation),
            "debug_detection_metrics": bool(args.debug_detection_metrics),
            "center_refinement": str(args.center_refinement),
            "center_refinement_radius": int(args.center_refinement_radius),
            "targets_dir": str(targets_dir) if targets_dir is not None else None,
            "image_cache_dir": str(image_cache_dir) if image_cache_dir is not None else None,
            "band_reference_root": str(band_reference_root) if band_reference_root is not None else None,
            "model_variant": model_variant,
            "sam_model_type": str(args.sam_model_type) if model_variant == "sam_per_band" else None,
            "sam_initialization": (
                ("xavier_vit" if args.sam_init == "random" else
                 "official_checkpoint" if args.sam_checkpoint else "module_defaults")
                if model_variant == "sam_per_band" else None
            ),
            "sam_checkpoint": str(_expand_path(args.sam_checkpoint)) if model_variant == "sam_per_band" and args.sam_checkpoint else None,
            "sam_cen_enabled": bool(model_variant == "sam_per_band" and not args.disable_sam_cen),
            "sam_decoder_film": bool(model_variant == "sam_per_band" and args.sam_decoder_film),
            'sam_prompt_ir':bool(model_variant=='sam_per_band' and args.sam_prompt_ir),
            'sam_prompt_ir_stages':getattr(args,'sam_prompt_ir_stages',None),
            'sam_prompt_ir_config':getattr(args,'sam_prompt_ir_config',None),
            "sam_encoder_style_prompt": bool(model_variant == "sam_per_band" and args.sam_encoder_style_prompt),
            "style_prompt_dim": int(args.style_prompt_dim),
            "style_adapter_dim": int(args.style_adapter_dim),
            "style_prompt_layers": [2, 5, 8] if bool(args.sam_encoder_style_prompt) else [],
            "style_router_temperature": float(args.style_router_temperature),
            "style_router_loss_weight": float(weights.style_router_loss_weight),
            "sam_astro_preprocess_in_model": bool(False) if model_variant == "sam_per_band" else None,
            "sam_compile": bool(model_variant == "sam_per_band" and args.sam_compile),
            "sam_compile_backend": str(args.sam_compile_backend) if model_variant == "sam_per_band" and args.sam_compile else None,
            "sam_compile_mode": str(args.sam_compile_mode) if model_variant == "sam_per_band" and args.sam_compile else None,
            "sam_compile_fullgraph": bool(args.sam_compile_fullgraph) if model_variant == "sam_per_band" and args.sam_compile else None,
            "sam_compile_mask_decoder": bool(model_variant == "sam_per_band" and args.sam_compile_mask_decoder),
            "mask_loss_interval": int(args.mask_loss_interval),
            "mask_loss_interval_scale": bool(args.mask_loss_interval_scale),
            "mask_prompt_backfill": False,
            "mask_iou_supervision": "gt_binary_iou_mse_all_candidates",
            "mask_iou_target_resolution": "input_image_valid_pixels",
            "mask_group_metric_normalization": "sum_numerators_and_denominators_across_batches_and_ranks",
            "sam_lr_schedule": (
                {
                    "type": "iteration_warmup_step",
                    "head_lr": float(args.lr),
                    "encoder_lr": float(args.sam_encoder_lr),
                    "sam_decoder_lr": float(args.lr),
                    'prompt_ir_lr':float(args.sam_prompt_ir_lr) if args.sam_prompt_ir else None,
                    "total_steps": int(sam_iteration_scheduler.total_steps),
                    "warmup_steps": int(sam_iteration_scheduler.warmup_steps),
                    "drop_steps": [int(step) for step in sam_iteration_scheduler.drop_steps],
                    "drop_gamma": float(sam_iteration_scheduler.drop_gamma),
                    "phase2_epoch": int(args.sam_lr_phase2_epoch),
                    "phase2_lr_overrides": dict(sam_phase2_lr_overrides),
                }
                if sam_iteration_scheduler is not None
                else None
            ),
            "detection_linking": bool(args.detection_linking),
            "zarr_image_level": bool(args.zarr_random_image_batches),
            "detection_match_radius_pixels": float(center_radius_px),
            "single_band_detector": bool(args.single_band_detector),
            "seg_classes": int(args.seg_classes),
            "distributed": distributed,
            "distributed_validation": bool(distributed and args.mode == "train"),
            "world_size": world_size,
            "ddp_progress_step_mode": str(args.ddp_progress_step_mode),
            "dist_backend": backend,
            "amp": str(args.amp),
            "amp_dtype": str(amp_dtype).replace("torch.", "") if amp_dtype is not None else None,
            "tf32_enabled": bool(device.type == "cuda" and not bool(args.disable_tf32)),
            "ex_enabled": ex_enabled,
            "ex_band_pairs": [[str(args.bands[src]), str(args.bands[dst])] for src, dst in ex_band_pairs],
            "matcher_max_anchors_per_band": int(args.matcher_max_anchors_per_band),
            "triplet_negative_scope": str(args.triplet_negative_scope),
            "en_enabled": en_enabled,
            "en_postprocess_enabled": en_postprocess_enabled,
            "ex_link_postprocess_enabled": ex_link_postprocess_enabled,
            "train_detect_ex_link_enabled": train_detect_ex_link_enabled,
            "detect_every": int(args.detect_every),
            "ex_link_threshold": float(args.ex_link_threshold),
            "pu_self_training_enabled": bool(args.enable_pu_self_training),
            "pu_self_train_every": int(args.pu_self_train_every),
            "pu_pseudo_label_path": str(pseudo_label_path) if pseudo_label_path is not None else None,
        }
        if is_main:
            metadata["checkpoint_dir"] = str(checkpoint_dir)
            configuration = json.dumps(metadata, indent=2)
            (out_dir / "run_config.json").write_text(configuration, encoding="utf-8")
            if checkpoint_dir.resolve() != out_dir.resolve():
                (checkpoint_dir / "run_config.json").write_text(configuration, encoding="utf-8")
            run = _init_wandb_or_disable(args, out_dir=out_dir, metadata=metadata, is_main=is_main)
            if run is not None and run.resumed and global_step < run.starting_step:
                print(f'[wandb] resumed {run.id}; replay still runs locally, but metrics below '
                      f'step {run.starting_step} are not re-logged', flush=True)
        adam_state_logger = None
        if args.adam_state_log and is_main:
            from utils.adam_state import AdamStateLogger

            def adam_log(metrics, iteration, epoch):
                _log_training_wandb(run, {**{f'adam/{k}': v for k, v in metrics.items()},
                                   'iteration': int(iteration), 'epoch': int(epoch)},
                                   step=int(iteration), commit=False)

            adam_state_logger = AdamStateLogger(out_dir / 'adam_state',
                interval=int(args.adam_state_log_interval), log_fn=adam_log)
            print(f'[adam_state] enabled: interval={args.adam_state_log_interval} optimizer updates; '
                  'scopes=encoder,proposal_decoder,mask_decoder; W&B adam/* + local JSONL', flush=True)
        gradient_debugger, gradient_run = create_gradient_debugger(
            args, train_ds, train_records, collate_cutouts, out_dir, run, is_main=is_main)
        _sync_distributed()

        prediction_recorder = create_prediction_recorder(
            args, out_dir, distributed=distributed, world_size=world_size)
        if resume_rng is not None:
            # Monitoring/plugin setup must not advance the resumed RNG stream.
            restore_rng(resume_rng, device)
            del resume_rng

        def _wandb_iteration_log(metrics: dict[str, float], step: int) -> None:
            if run is None or not is_main:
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
            _log_training_wandb(run, payload, step=step)

        wandb_iteration_log_fn = (
            _wandb_iteration_log
            if str(args.wandb_mode) != "disabled" and int(args.wandb_log_interval) > 0
            else None
        )

        sam_phase2_applied = resumed_phase2

        def _phase2_active(epoch: int) -> bool:
            return (
                model_variant == "sam_per_band"
                and int(args.sam_lr_phase2_epoch) >= 0
                and int(epoch) >= int(args.sam_lr_phase2_epoch)
            )

        def _phase2_group_lr(epoch: int, group_name: str) -> float | None:
            if not _phase2_active(epoch):
                return None
            if group_name not in sam_phase2_lr_overrides:
                return None
            return float(sam_phase2_lr_overrides[group_name])

        def _apply_phase2_lrs(epoch: int) -> bool:
            nonlocal sam_phase2_applied
            if (
                sam_iteration_scheduler is None
                or sam_phase2_applied
                or not _phase2_active(epoch)
                or not sam_phase2_lr_overrides
            ):
                return False
            sam_iteration_scheduler.set_base_lrs(sam_phase2_lr_overrides)
            sam_phase2_applied = True
            return True

        def _encoder_frozen(epoch: int) -> bool:
            lr_after = _phase2_group_lr(epoch, "encoder")
            return lr_after is not None and float(lr_after) <= 0.0

        def _proposal_frozen(epoch: int) -> bool:
            old_freeze = (
                model_variant == "sam_per_band"
                and int(args.freeze_proposal_after_epochs) >= 0
                and int(epoch) >= int(args.freeze_proposal_after_epochs)
            )
            lr_after = _phase2_group_lr(epoch, "head")
            return bool(old_freeze or (lr_after is not None and float(lr_after) <= 0.0))

        def _weights_for_epoch(epoch: int) -> LossWeights:
            if not _proposal_frozen(epoch):
                return weights
            return replace(
                weights,
                confidence_outer_weight=0.0,
                shape_outer_weight=0.0,
                center_position=0.0,
                offset_loss_weight=0.0,
                small_shape_loss_weight=0.0,
                style_router_loss_weight=0.0,
                detach_mask_prompt_shapes=True,
            )

        for epoch in range(start_epoch, args.stop_after_epoch or args.epochs):
            phase2_started = _apply_phase2_lrs(epoch)
            epoch_weights = _weights_for_epoch(epoch)
            proposal_frozen = _proposal_frozen(epoch)
            encoder_frozen = _encoder_frozen(epoch)
            if phase2_started and is_main:
                print(
                    f"SAM phase-2 LR overrides active from epoch {epoch}: "
                    f"{sam_phase2_lr_overrides}",
                    flush=True,
                )
            if (
                proposal_frozen
                and is_main
                and (
                    int(epoch) == int(args.freeze_proposal_after_epochs)
                    or (
                        _phase2_active(epoch)
                        and "head" in sam_phase2_lr_overrides
                        and float(sam_phase2_lr_overrides["head"]) <= 0.0
                        and int(epoch) == int(args.sam_lr_phase2_epoch)
                    )
                )
            ):
                print(
                    f"SAM proposal head frozen from epoch {epoch}: "
                    "confidence/shape/center losses disabled and prompt shapes detached.",
                    flush=True,
                )
            if (
                encoder_frozen
                and is_main
                and int(epoch) == int(args.sam_lr_phase2_epoch)
            ):
                print(
                    f"SAM encoder frozen from epoch {epoch}: encoder gradients are cleared before optimizer.step().",
                    flush=True,
                )
            if train_epoch_setter is not None:
                train_epoch_setter.set_epoch(epoch)
            display_step_scale = (
                world_size
                if distributed and str(args.ddp_progress_step_mode) == "global"
                else 1
            )
            train_metrics = run_epoch(
                model,
                train_loader,
                optimizer=optimizer,
                device=device,
                weights=epoch_weights,
                triplet_loss_fn=triplet_loss_fn,
                triplet_enabled=args.enable_triplet,
                ex_enabled=ex_enabled,
                en_enabled=en_enabled,
                matcher_candidate_count=args.matcher_candidate_count,
                matcher_max_anchors_per_band=args.matcher_max_anchors_per_band,
                triplet_max_sources_per_group=args.triplet_max_sources_per_group,
                triplet_negative_scope=args.triplet_negative_scope,
                ex_band_pairs=ex_band_pairs,
                center_radius_px=center_radius_px,
                epoch_index=epoch,
                threshold=args.confidence_threshold,
                nms_radius=args.nms_radius,
                confidence_score=args.confidence_score,
                use_ordinal_expectation=bool(args.use_ordinal_expectation),
                debug_ordinal_expectation=bool(args.debug_ordinal_expectation),
                center_refinement=args.center_refinement,
                center_refinement_radius=args.center_refinement_radius,
                ellipse_sigma=float(args.ellipse_sigma),
                amp_dtype=amp_dtype,
                scheduler_step=sam_iteration_scheduler.step if sam_iteration_scheduler is not None else None,
                global_step_start=global_step,
                global_step_scale=display_step_scale,
                iteration_log_interval=int(args.wandb_log_interval),
                iteration_log_fn=wandb_iteration_log_fn,
                debug_batch_start=int(args.debug_batch_start),
                debug_batch_end=int(args.debug_batch_end),
                debug_batch_all_ranks=bool(args.debug_batch_all_ranks),
                distributed=distributed,
                show_progress=is_main,
                freeze_sam_proposal=proposal_frozen,
                freeze_sam_encoder=encoder_frozen,
                mask_loss_interval=max(1, int(args.mask_loss_interval)),
                mask_loss_interval_scale=bool(args.mask_loss_interval_scale),
                gradient_debugger=gradient_debugger,
                adam_state_logger=adam_state_logger,
                prediction_recorder=prediction_recorder,
            )
            global_step += len(train_loader) * display_step_scale

            eval_model = _runtime_unwrap_model(model)
            run_detect = int(args.detect_every) > 0 and ((epoch + 1) % int(args.detect_every) == 0)
            val_metrics, det_metrics = validate_epoch(
                eval_model,
                val_loader,
                device=device,
                weights=epoch_weights,
                triplet_loss_fn=triplet_loss_fn,
                triplet_enabled=args.enable_triplet,
                ex_enabled=ex_enabled,
                en_enabled=en_enabled,
                matcher_candidate_count=args.matcher_candidate_count,
                matcher_max_anchors_per_band=args.matcher_max_anchors_per_band,
                triplet_max_sources_per_group=args.triplet_max_sources_per_group,
                triplet_negative_scope=args.triplet_negative_scope,
                ex_band_pairs=ex_band_pairs,
                center_radius_px=center_radius_px,
                compute_detection=run_detect,
                threshold=args.confidence_threshold,
                nms_radius=args.nms_radius,
                confidence_score=args.confidence_score,
                use_ordinal_expectation=bool(args.use_ordinal_expectation),
                debug_ordinal_expectation=bool(args.debug_ordinal_expectation),
                center_refinement=args.center_refinement,
                center_refinement_radius=args.center_refinement_radius,
                use_en_postprocess=en_postprocess_enabled,
                en_threshold=args.en_postprocess_threshold,
                use_ex_link_postprocess=train_detect_ex_link_enabled,
                ex_link_threshold=args.ex_link_threshold,
                band_names=args.bands,
                detection_linking=bool(args.detection_linking),
                collect_candidate_stats=bool(args.debug_detection_metrics),
                ignore_mask_during_detection=bool(args.ignore_mask_during_detection),
                epoch_index=epoch,
                ellipse_sigma=float(args.ellipse_sigma),
                amp_dtype=amp_dtype,
                distributed=distributed,
                show_progress=is_main,
            )
            if not run_detect:
                det_metrics = {"skipped": True, "detect_every": int(args.detect_every)}
            val_total = float(val_metrics["total"])

            val_total_tensor = torch.tensor([val_total], device=device, dtype=torch.float64)
            if distributed:
                dist.broadcast(val_total_tensor, src=0)
            if scheduler is not None:
                scheduler.step(float(val_total_tensor.item()))

            checkpoint_rng = gather_rng(device) if args.save_optimizer_state else None
            if is_main:
                lr_groups = {str(group.get("name", idx)): float(group["lr"]) for idx, group in enumerate(optimizer.param_groups)}
                effective_mask_outer_weight = mask_outer_weight_for_epoch(epoch, epoch_weights)
                log_line = {
                    "epoch": epoch,
                    "train": train_metrics,
                    "val": val_metrics,
                    "detection": det_metrics,
                    "lr": optimizer.param_groups[0]["lr"],
                    "lr_groups": lr_groups,
                    "mask_effective_outer_weight": effective_mask_outer_weight,
                    "proposal_frozen": proposal_frozen,
                    "encoder_frozen": encoder_frozen,
                    "sam_phase2_active": _phase2_active(epoch),
                    "sam_phase2_lr_overrides": dict(sam_phase2_lr_overrides),
                    "proposal_loss_weights": {
                        "confidence": float(epoch_weights.confidence_outer_weight),
                        "shape": float(epoch_weights.shape_outer_weight),
                        "center": float(epoch_weights.center_position),
                        "offset": float(epoch_weights.offset_loss_weight) if args.proposal_mode=='heatmap' else 0.0,
                        "small_shape": float(epoch_weights.small_shape_loss_weight),
                    },
                }
                if sam_iteration_scheduler is not None:
                    log_line["lr_schedule"] = sam_iteration_scheduler.state_dict()
                if run_detect:
                    detection_json = json.dumps({"epoch": int(epoch) + 1, **det_metrics}, indent=2) + "\n"
                    (out_dir / f"detection_metrics_epoch_{int(epoch) + 1:04d}.json").write_text(detection_json)
                    (out_dir / "detection_metrics_latest.json").write_text(detection_json)
                    link_epoch_json = out_dir / f"linking_metrics_epoch_{int(epoch) + 1:04d}.json"
                    if _write_linking_metrics_json(link_epoch_json, det_metrics, epoch=int(epoch)):
                        link_latest_json = out_dir / "linking_metrics_latest.json"
                        _write_linking_metrics_json(link_latest_json, det_metrics, epoch=int(epoch))
                        det_metrics["linking_metrics_json"] = str(link_epoch_json)
                        det_metrics["linking_metrics_latest_json"] = str(link_latest_json)
                if run is not None:
                    epoch_payload = wandb_epoch_metrics(
                        log_line, step=global_step, weights=epoch_weights, args=args,
                        ex_enabled=ex_enabled, en_enabled=en_enabled, run_detect=run_detect,
                    )
                    _log_training_wandb(run, epoch_payload, step=global_step)
                ckpt = _checkpoint_payload(
                    model,
                    model_variant=model_variant,
                    epoch=epoch,
                    args=args,
                    weights=weights,
                    center_radius_px=center_radius_px,
                    val_metrics=val_metrics,
                    det_metrics=det_metrics,
                )
                if args.save_optimizer_state:
                    ckpt['training_state'] = training_state(optimizer, sam_iteration_scheduler or scheduler,
                        epoch=epoch, global_step=global_step, best_val=min(best_val, float(val_total_tensor.item())),
                        rng_states=checkpoint_rng, train_digest=train_state_digest,
                        loader_length=initial_loader_length, phase2_applied=sam_phase2_applied)
                completed_epoch = epoch + 1
                numbered = checkpoint_dir / f"epoch_{completed_epoch:04d}.pt"
                keep = completed_epoch in args.keep_epoch_checkpoint
                if args.ckpt_interval < 0:
                    last = checkpoint_dir / "last.pt"
                    atomic_save(ckpt, last)
                    if keep:
                        # Subsequent atomic replacements of last.pt leave this inode intact.
                        link_tmp = numbered.with_name(numbered.name + ".link.tmp")
                        link_tmp.unlink(missing_ok=True)
                        os.link(last, link_tmp)
                        link_tmp.replace(numbered)
                elif keep or (args.ckpt_interval > 0 and completed_epoch % args.ckpt_interval == 0):
                    atomic_save(ckpt, numbered)
                best_updated = False
                if val_metrics["total"] < best_val:
                    best_val = val_metrics["total"]
                    if model_variant != "sam_per_band" and args.enable_pu_self_training:
                        best_state_cpu = _state_dict_cpu_copy(eval_model)
                    atomic_save(ckpt, checkpoint_dir / "best.pt")
                    best_updated = True
                log_line["best_updated"] = best_updated
                if (
                    model_variant != "sam_per_band"
                    and args.enable_pu_self_training
                    and int(args.pu_self_train_every) > 0
                    and ((epoch + 1) % int(args.pu_self_train_every) == 0)
                ):
                    if best_state_cpu is None:
                        best_state_cpu = _state_dict_cpu_copy(eval_model)
                        atomic_save(ckpt, checkpoint_dir / "best.pt")
                    current_state = _state_dict_cpu_copy(eval_model)
                    eval_model.load_state_dict(best_state_cpu)
                    pseudo_path = out_dir / "pseudo_labels" / f"epoch_{epoch + 1:04d}.json"
                    pseudo_summary = generate_pu_pseudo_labels(
                        eval_model,
                        pseudo_detect_loader,
                        device=device,
                        epoch=epoch,
                        total_epochs=args.epochs,
                        output_path=pseudo_path,
                        band_names=args.bands,
                        score_percentile_start=args.pu_pseudo_score_percentile_start,
                        score_percentile_end=args.pu_pseudo_score_percentile_end,
                        min_center_distance_px=center_radius_px,
                        clean_iou_threshold=args.pu_pseudo_clean_iou_threshold,
                        axis_ratio_min=args.pu_pseudo_axis_ratio_min,
                        nms_radius=args.nms_radius,
                        confidence_score=args.confidence_score,
                        use_ordinal_expectation=bool(args.use_ordinal_expectation),
                        debug_ordinal_expectation=bool(args.debug_ordinal_expectation),
                        ellipse_sigma=args.ellipse_sigma,
                        max_pseudo_per_record_band=args.pu_pseudo_max_per_record_band,
                        show_progress=True,
                    )
                    eval_model.load_state_dict(current_state)
                    latest_path = out_dir / "pseudo_labels" / "latest.json"
                    latest_path.write_text(pseudo_path.read_text(encoding="utf-8"), encoding="utf-8")
                    (out_dir / "pseudo_labels" / "latest_summary.json").write_text(
                        json.dumps(pseudo_summary, indent=2),
                        encoding="utf-8",
                    )
                    log_line["pu_self_training"] = pseudo_summary
                print(json.dumps(log_line, indent=2))
            _sync_distributed()
            if (
                args.enable_pu_self_training
                and model_variant != "sam_per_band"
                and pseudo_label_path is not None
                and args.mode == "train"
                and int(args.pu_self_train_every) > 0
                and ((epoch + 1) % int(args.pu_self_train_every) == 0)
            ):
                train_ds.reload_pseudo_labels(pseudo_label_path)
                train_loader = DataLoader(train_ds, **_loader_kwargs(args, shuffle=train_sampler is None, sampler=train_sampler))
    except BaseException as exc:
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        raise
    finally:
        try:
            _finish_wandb_run(gradient_run, exit_code=exit_code)
            _finish_wandb_run(run, exit_code=exit_code)
        finally:
            try:
                _cleanup_distributed()
            finally:
                if checkpoint_lock is not None:
                    checkpoint_lock.close()


if __name__ == "__main__":
    main()
