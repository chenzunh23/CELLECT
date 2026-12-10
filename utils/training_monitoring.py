"""W&B lifecycle helpers shared by the CLI and Trainer."""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from contextlib import suppress
import wandb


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
    wandb.define_metric("injected_detection/val/*", step_metric="epoch")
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
