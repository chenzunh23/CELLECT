#!/usr/bin/env python3
"""Bounded, read-only-data profiling of the real training loop from a run_config."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import astro_train_eval as train
from utils import trainer as pipeline


class ProfileComplete(Exception):
    pass


class BoundedLoader:
    def __init__(self, loader, device, warmup, steps, profiler, collect_platform_metrics=False):
        self.loader = loader
        self.device = device
        self.warmup = warmup
        self.steps = steps
        self.profiler = profiler
        self.collect_platform_metrics = collect_platform_metrics
        self.waits = []
        self.samples = 0
        self.batch_digest = hashlib.sha256()

    def __len__(self):
        return min(len(self.loader), self.warmup + self.steps)

    def __iter__(self):
        it = iter(self.loader)
        self.iterator = it
        for _ in range(min(self.warmup, len(self))):
            yield next(it)
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        prof = self.profiler
        if prof is not None:
            prof.start()
        if self.collect_platform_metrics:
            torch.cuda.cudart().cudaProfilerStart()
        try:
            t = time.perf_counter()
            for _ in range(len(self) - self.warmup):
                wait = time.perf_counter()
                batch = next(it)
                self.waits.append(time.perf_counter() - wait)
                self.samples += batch["image"].shape[0]
                self.batch_digest.update(repr(tuple(batch.get(k) for k in
                                         ("name", "tile_name", "x0", "y0", "band_names"))).encode())
                yield batch
            if cuda:
                torch.cuda.synchronize(self.device)
            self.seconds = time.perf_counter() - t
            self.peak_bytes = torch.cuda.max_memory_allocated(self.device) if cuda else None
        finally:
            if self.collect_platform_metrics:
                torch.cuda.cudart().cudaProfilerStop()
            if prof is not None:
                prof.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="A fresh output directory")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--epoch-index", type=int, default=3,
                        help="Zero-based prompt/mask curriculum and sampler epoch; not a training resume")
    parser.add_argument("--mask-off", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="CPU is for small smoke tests, not CUDA benchmarking")
    parser.add_argument("--trace", action="store_true", help="Separate run: torch CPU/CUDA trace incurs overhead")
    parser.add_argument("--cuda-profiler-range", action="store_true", help="Mark timing window for external profiler")
    parser.add_argument("--checkpoint", type=Path, help="Optional weights-only initialization")
    parser.add_argument("overrides", nargs=argparse.REMAINDER, help="Training CLI overrides after --")
    p = parser.parse_args()
    if p.warmup < 0 or p.steps < 1 or p.epoch_index < 0:
        parser.error("warmup and epoch-index must be nonnegative; steps must be positive")
    if p.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if p.device == "cpu" and (p.trace or p.cuda_profiler_range):
        parser.error("CUDA tracing requires --device cuda")

    saved = json.loads(p.config.read_text())["args"]
    real_parser = train.build_arg_parser()
    # Ignore fields removed since the historical run; use current defaults for new fields.
    current_keys = vars(real_parser.parse_args([]))
    defaults = {key: val for key, val in saved.items() if key in current_keys}
    real_parser.set_defaults(**defaults)
    overrides = p.overrides[1:] if p.overrides[:1] == ["--"] else p.overrides
    args = real_parser.parse_args(overrides)
    for key, value in {
        "mode": "train", "device": p.device, "out_dir": str(p.output), "wandb_mode": "disabled",
        "checkpoint_dir": str(p.output / "checkpoints"),
        "epochs": max(1, int(args.epochs)), "resume": None,
        "checkpoint": str(p.checkpoint) if p.checkpoint else None,
        "prediction_trace_script": None, "gradient_debug": False, "gradient_debug_probes": None,
        "adam_state_log": False, "save_optimizer_state": False,
    }.items():
        setattr(args, key, value)
    if p.mask_off:
        # Same DDP graph policy and loss configuration, but run within mask warmup.
        args.mask_loss_warmup_epochs = p.epoch_index + 1
    if p.eager or p.device == "cpu":
        args.sam_compile = args.sam_compile_mask_decoder = False

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if rank == 0:
        p.output.mkdir(parents=True, exist_ok=False)
    elif world > 1:
        for _ in range(300):
            if p.output.is_dir():
                break
            time.sleep(0.1)
        else:
            raise RuntimeError("rank 0 did not create profile output")
    run_epoch = pipeline.run_epoch

    def run_bounded(model, loader, **kwargs):
        device = kwargs["device"]
        for epoch_setter in (loader.dataset, loader.sampler, loader.batch_sampler):
            if hasattr(epoch_setter, "set_epoch"):
                epoch_setter.set_epoch(p.epoch_index)
        if len(loader) <= p.warmup:
            raise ValueError("loader too short for requested warmup")
        profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) if p.trace else None
        bounded = BoundedLoader(loader, device, p.warmup, p.steps, profiler, p.cuda_profiler_range)
        kwargs.update(epoch_index=p.epoch_index, show_progress=False)
        completed = False
        shutdown_warning = None
        try:
            metrics = run_epoch(model, bounded, **kwargs)
            completed = True
        finally:
            # A bounded run does not exhaust the worker iterator. Join it before
            # interpreter teardown (not part of the measured window).
            shutdown = getattr(getattr(bounded, "iterator", None), "_shutdown_workers", None)
            if shutdown is not None:
                try:
                    shutdown()
                except RuntimeError as error:
                    # PyTorch can report a SIGABRT from a worker with pending
                    # prefetched batches when the pin-memory pipe closes. Log
                    # this separately only after all training steps succeeded.
                    if not completed or "is killed by signal: Aborted" not in str(error):
                        raise
                    shutdown_warning = str(error)
                    print(f"[profile] post-window worker teardown warning: {error}", flush=True)
        result = {
            "rank": rank, "world_size": world, "epoch_index": p.epoch_index, "device": str(device),
            "steps": len(bounded.waits), "samples": bounded.samples,
            "seconds": bounded.seconds, "samples_per_second": bounded.samples / bounded.seconds,
            "data_wait_seconds": bounded.waits, "peak_allocated_bytes": bounded.peak_bytes,
            "sample_identity_sha256": bounded.batch_digest.hexdigest(),
            "compiled": bool(args.sam_compile), "compiled_mask_decoder": bool(args.sam_compile_mask_decoder),
            "trace_enabled": p.trace, "epoch_metrics_including_warmup": metrics,
            "worker_shutdown_warning": shutdown_warning,
        }
        if profiler is not None:
            profiler.export_chrome_trace(str(p.output / f"trace.rank{rank}.json"))
        (p.output / f"summary.rank{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"[profile] rank={rank} {bounded.samples} samples/{bounded.seconds:.3f}s; "
              f"mask prompts/batch (sample-weighted incl. warmup)={metrics['mask_prompts']:.2f}", flush=True)
        raise ProfileComplete

    parse_training_args = train._parse_training_args
    train._parse_training_args = lambda: args
    pipeline.run_epoch = run_bounded
    try:
        train.main()
    except ProfileComplete:
        return
    finally:
        train._parse_training_args = parse_training_args
        pipeline.run_epoch = run_epoch
    raise RuntimeError("training did not reach the profiling window")


if __name__ == "__main__":
    main()
