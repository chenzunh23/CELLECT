"""Argparse entry point for CELLECT training and evaluation.

Pipeline builders and Trainer remain re-exported here for scripts and callers.
"""

from __future__ import annotations
import fcntl
import os
import random
from pathlib import Path
import sys
import numpy as np
import torch
import wandb  # Compatibility for callers patching astro_train_eval.wandb.init.
from astro_train_data import _expand_path
from utils.training_config import (
    _parse_training_args,
    build_arg_parser,
    configure_proposals,
    validate_training_args,
)
from utils.training_monitoring import (
    _init_wandb_or_disable,
    _log_training_wandb,
    _finish_wandb_run,
)
from utils.train_eval_utils import (
    cleanup_distributed as _cleanup_distributed,
    setup_distributed as _setup_distributed,
    is_main as _is_main,
    sync_distributed as _sync_distributed,
)
from utils.training_resume import load_cellect_checkpoint
from utils.trainer import (
    DataBundle,
    build_dataloaders,
    build_loss_weights,
    build_model_and_load_weights,
    build_optimizer_and_scheduler,
    Trainer,
)

__all__ = [
    "build_arg_parser",
    "_parse_training_args",
    "validate_training_args",
    "configure_proposals",
    "_init_wandb_or_disable",
    "_log_training_wandb",
    "_finish_wandb_run",
    "_checkpoint_output_directory",
    "_lock_checkpoint_output",
    "_setup_distributed",
    "DataBundle",
    "build_dataloaders",
    "build_model_and_load_weights",
    "build_optimizer_and_scheduler",
    "Trainer",
    "main",
    "wandb",
]


def _lock_checkpoint_output(directory: Path, resume: Path | None):
    """Prevent a new/forked run from overwriting a previous run's weights."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = (directory / ".cellect-training.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        occupied = any(
            (directory / name).exists() for name in ("best.pt", "last.pt", "run_config.json")
        )
        occupied = occupied or any(directory.glob("epoch_*.pt"))
        if occupied and (resume is None or resume.resolve().parent != directory.resolve()):
            raise FileExistsError(
                f"Checkpoint output already belongs to a run: {directory}. "
                "Choose a fresh --checkpoint-dir, or resume in place from this directory."
            )
    except BaseException:
        lock.close()
        raise
    return lock


def _checkpoint_output_directory(args, out_dir: Path) -> Path:
    if args.checkpoint_dir:
        return _expand_path(args.checkpoint_dir)
    root = _expand_path(os.environ.get("CELLECT_CHECKPOINT_ROOT", "/data/czh23/ckpts"))
    if args.mode == "train" and not out_dir.resolve().is_relative_to(root.resolve()):
        name = args.wandb_run_name or out_dir.name
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Set --checkpoint-dir explicitly for a non-filename run name")
        return root / name
    return out_dir


def _log_input_scaling(args):
    scaling_summary = None
    if int(os.environ.get("RANK", "0")) == 0:
        if args.data_format == "zarr":
            from astro_train_zarr_data import log_zarr_scaling

            scaling_summary = log_zarr_scaling(
                _expand_path(args.root),
                hsc_root=args.hsc_zarr_root,
                space_root=args.space_zarr_root,
                bands=args.bands,
                image_level=args.zarr_random_image_batches,
            )
        else:
            print(
                "[scaling] Training input=legacy FITS; scaling=astro_zscale_preprocess (not Zarr RGB)",
                flush=True,
            )
    return scaling_summary


def _load_input_checkpoint(args):
    inferred_proposal = {"proposal_mode": "ordinal", "heatmap_image_fusion": False}
    input_checkpoint = None
    checkpoint_model_state = {}
    saved_training_state = None
    saved_loss_config = None
    if args.checkpoint:
        from sam_backbone.heatmap import proposal_kwargs_from_state_dict

        input_checkpoint = load_cellect_checkpoint(_expand_path(args.checkpoint))
        checkpoint_model_state = input_checkpoint.get("model", input_checkpoint)
        if args.resume:
            saved_training_state = input_checkpoint.get("training_state")
            if saved_training_state is None:
                raise ValueError(
                    "Checkpoint has no optimizer training_state; use --checkpoint for weights-only initialization"
                )
            saved_loss_config = input_checkpoint.get("loss_weights")
        inferred_proposal = proposal_kwargs_from_state_dict(checkpoint_model_state)
        saved_args = input_checkpoint.get("args", {})
        if args.resume and saved_args.get("sam_init") == "random" and args.sam_init != "random":
            raise ValueError(
                "Resume this scratch run with --sam-init random and the original LR settings"
            )
        if args.resume and args.sam_init == "random" and saved_args.get("sam_init") != "random":
            raise ValueError(
                "--sam-init random can only resume a checkpoint from a random-init run"
            )
        for name in (
            "heatmap_loss",
            "heatmap_sigma_mode",
            "heatmap_sigma",
            "heatmap_sigma_min",
            "heatmap_sigma_max",
            "heatmap_boundary_tolerance",
            "heatmap_psf_ee_root",
            "offset_center_size",
            "offset_loss_weight",
        ):
            flag = "--" + name.replace("_", "-")
            if name in saved_args and not any(
                t == flag or t.startswith(flag + "=") for t in sys.argv[1:]
            ):
                setattr(args, name, saved_args[name])
    return checkpoint_model_state, saved_training_state, saved_loss_config, inferred_proposal


def main() -> None:
    args = _parse_training_args()
    validate_training_args(args)
    scaling_summary = _log_input_scaling(args)
    checkpoint_model_state, saved_training_state, saved_loss_config, inferred_proposal = (
        _load_input_checkpoint(args)
    )
    configure_proposals(args, inferred_proposal)
    distributed, rank, world_size, local_rank, device, backend = _setup_distributed(args)
    is_main = _is_main(rank)
    if is_main and distributed:
        print(
            f"DDP enabled: backend={backend}, world_size={world_size}, "
            f"rank={rank}, local_rank={local_rank}, device={device}",
            flush=True,
        )
    trainer = None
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
        out_dir = _expand_path(args.out_dir)
        checkpoint_dir = _checkpoint_output_directory(args, out_dir)
        if is_main:
            if args.mode == "train":
                checkpoint_lock = _lock_checkpoint_output(
                    checkpoint_dir, _expand_path(args.resume) if args.resume else None
                )
            out_dir.mkdir(parents=True, exist_ok=True)
        _sync_distributed()
        if args.mode == "eval" and distributed and not is_main:
            _sync_distributed()
            return
        data = build_dataloaders(
            args,
            root=root,
            out_dir=out_dir,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
            is_main=is_main,
        )
        model, weights, _ = build_model_and_load_weights(
            args,
            checkpoint_model_state=checkpoint_model_state,
            device=device,
            weights=build_loss_weights(args),
            distributed=distributed,
            local_rank=local_rank,
            is_main=is_main,
        )
        del checkpoint_model_state
        trainer = Trainer(
            args,
            model,
            data=data,
            weights=weights,
            device=device,
            amp_dtype=amp_dtype,
            out_dir=out_dir,
            checkpoint_dir=checkpoint_dir,
            distributed=distributed,
            rank=rank,
            world_size=world_size,
            is_main=is_main,
        )
        if args.mode == "eval":
            trainer.evaluate()
            return
        (
            trainer.optimizer,
            trainer.sam_iteration_scheduler,
            trainer.plateau_scheduler,
            trainer.sam_phase2_lr_overrides,
        ) = build_optimizer_and_scheduler(
            model,
            args,
            steps_per_epoch=len(data.train_loader),
            device=device,
            is_main=is_main,
        )
        trainer.resume(saved_training_state, saved_loss_config)
        del saved_training_state, saved_loss_config
        trainer.setup_monitoring(trainer.build_metadata(scaling_summary), scaling_summary)
        trainer.fit()
    except BaseException as exc:
        exit_code = 130 if isinstance(exc, KeyboardInterrupt) else 1
        raise
    finally:
        try:
            if trainer is not None:
                trainer.close(exit_code)
        finally:
            try:
                _cleanup_distributed()
            finally:
                if checkpoint_lock is not None:
                    checkpoint_lock.close()


if __name__ == "__main__":
    main()
