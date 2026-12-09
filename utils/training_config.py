"""Command-line settings, archived recipes and validation for CELLECT training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence
import numpy as np
import torch
from astro_train_data import _expand_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train/evaluate AstroCELLECT2D on LSST/HSC FITS cutouts.")
    parser.add_argument("--mode", choices=("train", "eval"), default="train")
    parser.add_argument(
        "--data-format",
        choices=("legacy", "zarr"),
        default="legacy",
        help="Use legacy FITS/NPZ preprocessing or direct patch Zarr stores.",
    )
    parser.add_argument(
        "--zarr-chunk-local-batches",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In Zarr mode, batch samples from the same Zarr chunk and shuffle at chunk level.",
    )
    parser.add_argument(
        "--zarr-worker-owned-chunks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In Zarr mode, shard chunks by DDP rank and DataLoader worker; each worker drains one chunk into batches.",
    )
    parser.add_argument(
        "--zarr-shuffle-within-chunk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="In Zarr chunk-local batching, shuffle sample order inside each chunk.",
    )
    parser.add_argument(
        "--zarr-drop-last",
        action="store_true",
        help="Drop incomplete chunk-local batches in Zarr mode.",
    )
    parser.add_argument(
        "--zarr-random-image-batches",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "In Zarr train/eval modes, use single-band image-level stores. "
            "Batch size then means total images, not multi-band groups."
        ),
    )
    parser.add_argument(
        "--root",
        default="~/segment-anything/lsst_pipeline/output/cutout_magnitude_experiment_grid",
        help="Legacy root containing cutouts/reference_catalogs, or direct Zarr root when --data-format zarr.",
    )
    parser.add_argument("--include-grid-gap-tiles", action=argparse.BooleanOptionalAction, default=False,
                        help="Allow new Zarr gap-fill windows in training/validation or standalone eval. "
                             "Default: keep historical comparison sampling; patch selectors still apply.")
    parser.add_argument("--reference-dir", default=None)
    parser.add_argument('--hsc-zarr-root',default=None,
        help='Optional HSC-only input collection/zarr root for independent image-level Zarr; combine with --space-zarr-root.')
    parser.add_argument('--space-zarr-root',default=None,
        help='Optional COSMOS/Abell input collection/zarr root. Explicit family roots replace --root discovery; originals are read directly.')
    parser.add_argument("--cutout-dir", default=None)
    parser.add_argument(
        "--band-reference-root",
        default=None,
        help="Optional root containing per-band meas catalogs, e.g. catalog/HSC-I/meas-HSC-I-*.fits. "
        "When set, each band uses its own catalog ids/centers for EX/EN training.",
    )
    parser.add_argument(
        "--targets-dir",
        default=None,
        help="Optional directory containing precomputed <tile>.npz dense targets from astro_data_preprocessing.py.",
    )
    parser.add_argument("--detection-linking", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable legacy aligned multiband linking; disabled for independent image-level Zarr.")
    parser.add_argument("--bands", nargs="+", default=("HSC-G", "HSC-R", "HSC-I"),
                        help="Requested filters, or all for image-level Zarr metadata discovery.")
    parser.add_argument("--fits-hdu", type=int, default=1)
    parser.add_argument("--out-dir", default="./output/astro_cellect2d")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument('--resume', default=None, help='Full epoch-boundary resume from a trusted CELLECT checkpoint with training_state. Keep original total epochs and training recipe.')
    parser.add_argument('--checkpoint-dir', help='Directory for checkpoints and a copy of run_config.json; metrics stay in --out-dir. Training defaults to /data/czh23/ckpts/<run name>.')
    parser.add_argument('--recipe-config', help='Use training settings from an archived run_config.json; CLI options take precedence. Run name, outputs and resume are never inherited.')
    parser.add_argument('--save-optimizer-state', action=argparse.BooleanOptionalAction, default=True,
                        help='Include Adam, scheduler, per-rank RNG and completed-epoch progress in all checkpoints.')
    parser.add_argument('--prediction-trace-script', default=None, help='External Python file exporting Recorder; disabled by default.')
    parser.add_argument('--prediction-trace-probes', default=None, help='Prepared fixed-input JSON for the external Recorder.')
    parser.add_argument('--prediction-trace-output', default=None)
    parser.add_argument('--prediction-trace-epochs', nargs='+', type=int, default=[1,6,15,21,30])
    parser.add_argument('--prediction-trace-start-step', type=int, default=1)
    parser.add_argument('--prediction-trace-end-step', type=int, default=None)
    parser.add_argument('--prediction-trace-interval', type=int, default=1)
    parser.add_argument("--wandb-project", default="Astro_CELLECT2D_SAM")
    parser.add_argument('--adam-state-log', action=argparse.BooleanOptionalAction, default=False,
                        help='Log module-level Adam moments and adaptive update summaries to W&B and local JSONL.')
    parser.add_argument('--adam-state-log-interval', type=int, default=100,
                        help='Record Adam summaries every N optimizer updates (independent of world size).')
    parser.add_argument('--gradient-debug', action=argparse.BooleanOptionalAction, default=False,
                        help='Read-only per-dataset gradient norms/angles; separate W&B group=gradient_debug.')
    parser.add_argument('--gradient-debug-interval', type=int, default=500, help='Probe every N optimizer updates.')
    parser.add_argument('--gradient-debug-samples-per-dataset', type=int, default=2,
                        help='Fixed training probes per dataset. 0 traverses every training record at each probe (expensive).')
    parser.add_argument('--gradient-debug-batch-size', type=int, default=1, help='Probe microbatch size; independent of training batch size.')
    parser.add_argument('--gradient-debug-probes', default=None,
                        help='JSON config for fixed named/spatial probes and scene cohorts; also enables gradient debug.')
    parser.add_argument('--gradient-debug-hang-timeout', type=float, default=120,
                        help='Dump local Python stacks after this many seconds without phase progress during gradient-debug training; <=0 disables.')
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default="online",
        help="Weights & Biases logging mode (online, offline, or disabled).",
    )
    parser.add_argument(
        "--wandb-log-interval",
        type=int,
        default=50,
        help="Log training losses/LR/prompt curriculum to wandb every N optimizer iterations. Set <=0 to disable iteration logs.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--stop-after-epoch", type=int, help="Stop after this completed epoch (one-based) without changing the --epochs LR schedule.")
    parser.add_argument("--keep-epoch-checkpoint", type=int, action="append", default=[],
                        help="Keep this completed epoch as a numbered checkpoint, even when also updating last.pt. Repeatable.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument('--loader-start-method', choices=('spawn','forkserver','fork'), default='spawn',
                        help='DataLoader worker start method. spawn avoids inheriting CUDA/W&B threads and finalizers.')
    parser.add_argument("--pin-memory", action="store_true", help="Enable pinned-memory DataLoader transfers to CUDA.")
    parser.add_argument(
        "--persistent-workers",
        action="store_true",
        help="Keep DataLoader worker processes alive across epochs. Only used when --num-workers > 0.",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="DataLoader prefetch factor when --num-workers > 0.",
    )
    parser.add_argument(
        "--debug-batch-start",
        type=int,
        default=-1,
        help="Print detailed per-stage timing starting at this zero-based train batch index. Disabled when <0.",
    )
    parser.add_argument(
        "--debug-batch-end",
        type=int,
        default=-1,
        help="Last zero-based train batch index for --debug-batch-start timing. Defaults to the start batch.",
    )
    parser.add_argument(
        "--debug-batch-all-ranks",
        action="store_true",
        help="Print --debug-batch-start timing from every DDP rank instead of rank 0 only.",
    )
    parser.add_argument(
        "--mask-loss-interval",
        type=int,
        default=1,
        help=(
            "Compute SAM mask loss every N training iterations. Skipped iterations avoid forward_sam_masks. "
            "The mask loss is multiplied by N on active iterations unless --no-mask-loss-interval-scale is set."
        ),
    )
    parser.add_argument(
        "--mask-loss-interval-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scale active intermittent mask-loss steps by --mask-loss-interval to preserve expected mask gradient size.",
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument(
        "--sam-encoder-lr",
        type=float,
        default=2e-5,
        help="Peak learning rate for the SAM encoder when --model-variant sam_per_band.",
    )
    parser.add_argument(
        "--sam-warmup-ratio",
        type=float,
        default=0.01,
        help="Linear warmup fraction of optimizer updates (random init: 0.03, otherwise: 0.01).",
    )
    parser.add_argument(
        "--sam-lr-drop-fractions",
        type=float,
        nargs="+",
        default=(0.70, 0.90),
        help="Fractions of total optimizer iterations where SAM fine-tuning LR is multiplied by --sam-lr-drop-gamma.",
    )
    parser.add_argument(
        "--sam-lr-drop-gamma",
        type=float,
        default=0.1,
        help="Multiplicative LR drop factor for SAM fine-tuning iteration schedule.",
    )
    parser.add_argument(
        "--sam-lr-phase2-epoch",
        type=int,
        default=-1,
        help=(
            "For sam_per_band, override named group base LRs from this epoch onward. "
            "Use with --sam-encoder-lr-after and/or --sam-head-lr-after. "
            "LR=0 freezes that group by clearing gradients before optimizer.step()."
        ),
    )
    parser.add_argument(
        "--sam-encoder-lr-after",
        type=float,
        default=None,
        help="Encoder base LR after --sam-lr-phase2-epoch. Omit to keep --sam-encoder-lr.",
    )
    parser.add_argument(
        "--sam-head-lr-after",
        type=float,
        default=None,
        help=(
            "Proposal head base LR after --sam-lr-phase2-epoch. "
            "This controls the CELLECT confidence/shape decoder, not the SAM mask decoder."
        ),
    )
    parser.add_argument(
        "--sam-decoder-lr-after",
        type=float,
        default=None,
        help="SAM prompt/mask decoder base LR after --sam-lr-phase2-epoch. Omit to keep --lr.",
    )
    parser.add_argument(
        "--sam-fused-adamw",
        action="store_true",
        help=(
            "Use torch AdamW(fused=True) for SAM fine-tuning. Disabled by default because "
            "mask-loss warmup uses a dynamic parameter graph."
        ),
    )
    parser.add_argument(
        "--sam-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Compile --model-variant sam_per_band with torch.compile after checkpoint loading. "
            "Saved checkpoints still use the original uncompiled module state_dict."
        ),
    )
    parser.add_argument("--sam-compile-backend", default="inductor", help="torch.compile backend for --sam-compile.")
    parser.add_argument(
        "--sam-compile-mode",
        choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"),
        default="default",
        help="torch.compile mode for --sam-compile.",
    )
    parser.add_argument(
        "--sam-compile-fullgraph",
        action="store_true",
        help="Pass fullgraph=True to torch.compile for --sam-compile. Default allows graph breaks.",
    )
    parser.add_argument(
        "--sam-compile-mask-decoder",
        action="store_true",
        help=(
            "Also compile SAM prompt_encoder and mask_decoder modules used by forward_sam_masks in mask loss. "
            "Uses the same backend/mode/fullgraph settings as --sam-compile."
        ),
    )
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument(
        "--seg-classes",
        type=int,
        default=2,
        help="Number of segmentation logits in the model. New PU training uses 2; set 3 only for old checkpoints.",
    )
    parser.add_argument(
        "--model-variant",
        choices=("auto", "fused", "per_band", "fused_encoder", "sam_per_band"),
        default="auto",
        help="fused treats bands as channels and outputs one map. per_band runs one shared single-band backbone per band. "
        "fused_encoder runs one multi-band encoder and lightweight per-band heads for EX/EN. "
        "sam_per_band uses the SAM image encoder plus CELLECT-style dense decoder. "
        "auto uses fused_encoder for multi-band data or when EN is enabled.",
    )
    parser.add_argument("--sam-model-type", choices=("vit_b", "vit_l", "vit_h"), default="vit_b")
    parser.add_argument('--proposal-mode',choices=('ordinal','heatmap'),default=None,
        help='Default ordinal; inferred from a heatmap checkpoint when omitted.')
    parser.add_argument('--heatmap-loss',choices=('soft_bce','focal'),default='soft_bce')
    parser.add_argument('--image-fusion','--heatmap-image-fusion',dest='heatmap_image_fusion',
        action=argparse.BooleanOptionalAction,default=None,
        help='Fuse shallow image features into the SAM source decoder for ordinal or heatmap proposals; inferred from checkpoints when omitted.')
    parser.add_argument('--heatmap-sigma-mode',choices=('fixed','psf-ee'),default='fixed')
    parser.add_argument('--heatmap-sigma',type=float,default=1.5)
    parser.add_argument('--heatmap-sigma-min',type=float,default=2/3)
    parser.add_argument('--heatmap-sigma-max',type=float,default=8/3)
    parser.add_argument('--heatmap-boundary-tolerance',type=float,default=.05)
    parser.add_argument('--heatmap-psf-ee-root',default='')
    parser.add_argument('--offset-center-size',type=int,default=5)
    parser.add_argument('--offset-loss-weight',type=float,default=1.)
    parser.add_argument(
        "--sam-init", choices=("pretrained", "random"), default=None,
        help="Initialize SAM from an official checkpoint or train from scratch with Xavier ViT projections.",
    )
    parser.add_argument(
        "--sam-checkpoint",
        default=None,
        help="Official SAM checkpoint for --model-variant sam_per_band. This is separate from --checkpoint.",
    )
    parser.add_argument(
        "--sam-dynamic-image-size",
        action="store_true",
        help=(
            "For sam_per_band inputs up to 512x512, pad only to the nearest patch-size multiple and "
            "dynamically size image/prompt positional encodings and SAM mask outputs. Disabled by default, "
            "which preserves fixed 512x512 SAM padding."
        ),
    )
    parser.add_argument(
        "--disable-sam-cen",
        action="store_true",
        help="Disable the CELLECT-style CEN confidence module in --model-variant sam_per_band.",
    )
    parser.add_argument(
        "--sam-decoder-film",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable zero-initialized decoder FiLM for denoised samples. Coadd/noisy remain on the identity path. "
            "When omitted, this is inferred from --checkpoint and otherwise disabled."
        ),
    )
    parser.add_argument(
        "--sam-encoder-style-prompt",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable image-routed raw/processed prompts in SAM ViT-B blocks 2, 5, and 8. "
            "The router uses image content at inference; dataset labels are only an auxiliary training target."
        ),
    )
    parser.add_argument("--style-prompt-dim", type=int, default=32)
    parser.add_argument('--sam-prompt-ir',action=argparse.BooleanOptionalAction,default=None,
        help='Enable random-initialized, image-conditioned multiscale PromptIR in the source decoder; inferred from checkpoint when omitted.')
    parser.add_argument('--sam-prompt-ir-stages',nargs='+',default=None,
        choices=('neck','stem','up1','up2','up3','up4','refine'),
        help='Default: stem up1 up2. neck adapts only the source-side neck output, not SAM mask embeddings.')
    parser.add_argument('--sam-prompt-ir-components',type=int,default=None)
    parser.add_argument('--sam-prompt-ir-dim',type=int,default=None)
    parser.add_argument('--sam-prompt-ir-size',type=int,default=None)
    parser.add_argument('--sam-prompt-ir-image-conditioning',action=argparse.BooleanOptionalAction,default=None,
        help='Route prompts jointly from decoder and same-scale shallow image features; on for new PromptIR, inferred for checkpoints. No spatial skip.')
    parser.add_argument('--sam-prompt-ir-image-channels',type=int,default=None,
        help='Base width of the shallow image-condition CNN, default 16.')
    parser.add_argument('--sam-prompt-ir-scale',type=float,default=None,
        help='Initial nonzero residual scale, default 0.1; learned afterwards.')
    parser.add_argument('--sam-prompt-ir-lr',type=float,default=None,
        help='Independent PromptIR peak LR; default 5*max(--lr,--sam-encoder-lr). Uses the same warmup/decay schedule.')
    parser.add_argument("--style-adapter-dim", type=int, default=32)
    parser.add_argument("--style-router-temperature", type=float, default=1.0)
    parser.add_argument(
        "--style-router-loss-weight",
        type=float,
        default=0.1,
        help="Balanced denoised-vs-non-denoised auxiliary router loss; effective only with encoder style prompts.",
    )
    parser.add_argument(
        "--single-band-detector",
        action="store_true",
        help=(
            "Run all requested bands through one shared 1-channel detector as independent samples, while keeping "
            "per-band outputs and metrics. This forces --model-variant per_band and disables EX/linking."
        ),
    )
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument(
        "--dataset-sources",
        nargs="*",
        default=("coadd", "denoised"),
        help=(
            "Dataset image variants to load when --root contains multiple variant trees. "
            "Use coadd denoised noisy, or all. Default: coadd denoised."
        ),
    )
    parser.add_argument(
        "--train-dataset-sources",
        nargs="*",
        default=(),
        help="Optional train-only override for --dataset-sources.",
    )
    parser.add_argument(
        "--val-dataset-sources",
        nargs="*",
        default=(),
        help="Optional validation-only override for --dataset-sources.",
    )
    parser.add_argument(
        "--eval-dataset-sources",
        nargs="*",
        default=(),
        help="Optional eval-only override for --dataset-sources.",
    )
    parser.add_argument(
        "--train-patches",
        nargs="*",
        default=(),
        help=(
            "Restrict --mode train training records to patches or source-qualified patches, "
            "e.g. 0,0 9813/0,0 denoised:0,0 noisy:9813/6,1. "
            "Append @group_02 to keep one explicit variant group, or @random to choose one "
            "group per selector using --seed, e.g. denoised:3,4@group_02 or denoised:3,4@random."
        ),
    )
    parser.add_argument(
        "--train-patches-file",
        default=None,
        help=(
            "Optional text file with one train selector per line. Lines may use 0,0, 9813/0,0, "
            "denoised:0,0, denoised:0,0@group_02, or denoised:0,0@random; # comments are ignored."
        ),
    )
    parser.add_argument(
        "--val-patches",
        nargs="*",
        default=(),
        help=(
            "Restrict --mode train validation records to patches or source-qualified patches, "
            "e.g. 6,1, denoised:9813/6,1, or noisy:6,1@group_03."
        ),
    )
    parser.add_argument(
        "--val-patches-file",
        default=None,
        help=(
            "Optional text file with one validation selector per line. Lines may use 6,1, 9813/6,1, "
            "noisy:6,1, noisy:6,1@group_03, or noisy:6,1@random; # comments are ignored."
        ),
    )
    parser.add_argument(
        "--eval-patches",
        nargs="*",
        default=(),
        help=(
            "Restrict --mode eval to specific patches. Accepts 8,8, 9813/8,8, "
            "denoised:8,8, denoised:8,8@group_01, or denoised:8,8@random."
        ),
    )
    parser.add_argument(
        "--eval-patches-file",
        default=None,
        help=(
            "Optional text file with one eval selector per line. Lines may use 8,8, 9813/8,8, "
            "denoised:8,8, denoised:8,8@group_01, or denoised:8,8@random; # comments are ignored."
        ),
    )
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument(
        "--fixed-val-names",
        nargs="*",
        default=("sam_x18204_y20924",),
        help="Tile names that must be placed in the validation set. Default keeps the SAM comparison cutout in validation.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--ellipse-sigma", type=float, default=1.0) # Important: We use the relatively large kron aperture in our latest setting, so sigma should be set to 1.0 instead of 2.0
    parser.add_argument("--core-radius", type=int, default=2)
    parser.add_argument(
        "--shape-source",
        choices=("kron", "sdss", "circular_kron"),
        default="kron",
        help="Pseudo-mask ellipse source: Kron radius plus moment axis ratio, pure Sdss moments, or circular Kron.",
    )
    parser.add_argument(
        "--source-filter",
        choices=("nchild0", "all", "parent", "leaf_child"),
        default="nchild0",
        help="Catalog rows used as center/embedding/eval GT. Default is deblend_nChild==0 leaf sources.",
    )
    parser.add_argument(
        "--noncoadd-snr-filter",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Debug fallback: for noisy/denoised datasets, classify clean GT online by raw-image ap2 annulus SNR. "
            "Default is off because data_preprocessing.sh now writes these targets offline."
        ),
    )
    parser.add_argument("--noncoadd-snr-ignore-thresh", type=float, default=2.0, help="Non-coadd GT below this SNR is moved to ignore.")
    parser.add_argument("--noncoadd-snr-center-only-thresh", type=float, default=3.0, help="Non-coadd GT in [ignore, this) SNR is center-only/low-shape-weight; >= this is normal clean GT.")
    parser.add_argument("--noncoadd-snr-ap-radius", type=float, default=6.0, help="Aperture radius in pixels for non-coadd GT visibility SNR.")
    parser.add_argument("--noncoadd-snr-annulus-r-in", type=float, default=10.0, help="Inner annulus radius in pixels for non-coadd GT visibility SNR.")
    parser.add_argument("--noncoadd-snr-annulus-r-out", type=float, default=15.0, help="Outer annulus radius in pixels for non-coadd GT visibility SNR.")
    parser.add_argument(
        "--noncoadd-snr-annulus-exclude-radius",
        type=float,
        default=6.0,
        help="Exclude pixels within this radius of any clean source center from online non-coadd SNR annuli. Use <=0 to disable.",
    )
    parser.add_argument("--confidence-threshold", type=float, default=None,
                        help="Detection threshold: default 2.0 for ordinal, 0.5 for heatmap.")
    parser.add_argument(
        "--nms-radius",
        type=int,
        default=1,
        help="Local-max suppression radius. CELLECT uses kernel_size=3, equivalent to radius=1.",
    )
    parser.add_argument(
        "--confidence-score",
        choices=("cellect", "raw", "ordinal_prob", "ordinal_expectation", "heatmap"),
        default="cellect",
        help="Score used for center detection. cellect applies DK1 smoothing plus kernel_size=3 local-max logic from CELLECT.",
    )
    parser.add_argument(
        "--use-ordinal-expectation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Override center detection to use ordinal expectation with a fixed threshold of 3.0 and local-max suppression on that score map.",
    )
    parser.add_argument(
        "--debug-ordinal-expectation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add ordinal-expectation candidate maps to astro_train_ops detection debug outputs.",
    )
    parser.add_argument(
        "--debug-detection-metrics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect candidate-stage debug histograms and retention metrics during detection eval. Disabled by default to avoid extra peak-map work.",
    )
    parser.add_argument(
        "--center-refinement",
        choices=("integer", "softargmax"),
        default="integer",
        help="Post-process detected peaks. integer preserves old pixel-grid centers; softargmax returns sub-pixel x/y centers.",
    )
    parser.add_argument(
        "--center-refinement-radius",
        type=int,
        default=1,
        help="Radius of the score-map window used by --center-refinement softargmax.",
    )
    parser.add_argument(
        "--eval-sources-csv",
        default=None,
        help="Path for per-source eval detections with pixel and RA/Dec columns. Default: <out-dir>/eval_sources.csv.",
    )
    parser.add_argument(
        "--linking-metrics-json",
        default=None,
        help="Path for detection-stage adjacent-band linking metrics in --mode eval. Default: <out-dir>/linking_metrics.json.",
    )
    parser.add_argument(
        "--no-eval-sources-csv",
        action="store_true",
        help="Disable writing the per-source CSV in --mode eval.",
    )
    parser.add_argument("--center-tolerance-arcsec", type=float, default=0.5)
    parser.add_argument("--pixel-scale-arcsec", type=float, default=0.168)
    parser.add_argument(
        "--match-radius",
        type=float,
        default=None,
        help="Center matching radius in pixels. Defaults to center_tolerance_arcsec / pixel_scale_arcsec.",
    )
    # Shut down the time consuming center loss by default since confidence map supervision is usually sufficient for good center detection, and the center loss can be a significant bottleneck when training with many small sources.
    parser.add_argument("--center-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--segmentation-class-weights",
        type=float,
        nargs="+",
        default=(1.0, 32.0),
        help="Binary PU segmentation class weights: background foreground. "
        "If three values are supplied for an old command, the third core-class weight is ignored.",
    )
    parser.add_argument(
        "--seg-loss-weight",
        type=float,
        default=None,
        help="Outer weight for segmentation loss. Defaults to 1.0 normally and 0.0 with --detection-only.",
    )
    parser.add_argument(
        "--seg-loss-stride",
        type=int,
        default=1,
        help="Compute segmentation loss on an avg/max-pooled grid with this stride. "
        "Use 2 or 4 when segmentation is only a light regularizer for detector training.",
    )
    parser.add_argument(
        "--confidence-loss-weight",
        type=float,
        default=1.0,
        help="Outer weight for dense confidence loss. Proposal freezing sets this to 0 after the configured epoch.",
    )
    parser.add_argument("--confidence-pos-weight", type=float, default=32.0)
    parser.add_argument(
        "--confidence-loss-mode",
        choices=("ordinal_legacy", "ce_hard"),
        default="ordinal_legacy",
        help="Dense confidence loss. ordinal_legacy keeps the CELLECT ordinal loss; ce_hard uses weighted 5-class CE.",
    )
    parser.add_argument(
        "--confidence-ce-weights",
        type=float,
        nargs=5,
        default=(1.0, 4.0, 8.0, 16.0, 32.0),
        metavar=("W0", "W1", "W2", "W3", "W4"),
        help="Class weights for --confidence-loss-mode ce_hard, ordered by confidence level 0..4.",
    )
    parser.add_argument(
        "--confidence-cumulative-weight",
        type=float,
        default=0.0,
        help="Add this weight times cumulative ordinal BCE to ce_hard; 0 keeps the original CE.",
    )
    parser.add_argument(
        "--small-shape-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Weight for an epoch-0 dense loss that suppresses high ordinal confidence "
            "for tiny predicted shapes in ignore/non-clean regions. Default disables it."
        ),
    )
    parser.add_argument("--small-shape-area-min", type=float, default=20.0)
    parser.add_argument("--small-shape-area-tau", type=float, default=5.0)
    parser.add_argument("--small-shape-ordinal-threshold", type=float, default=2.0)
    parser.add_argument(
        "--small-shape-scope",
        choices=("ignore", "non_clean", "unweighted"),
        default="ignore",
        help="Region where the small-shape ordinal suppression loss is applied.",
    )
    parser.add_argument("--shape-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--shape-loss-mode",
        choices=("source_center", "dense_pixel"),
        default="source_center",
        help=(
            "source_center averages a configurable center neighborhood per source, then averages sources; "
            "dense_pixel reproduces the legacy ellipse-pixel-weighted loss."
        ),
    )
    parser.add_argument(
        "--shape-center-size",
        type=int,
        default=3,
        help="Positive odd side length of the per-source shape supervision core, normally 3 or 5.",
    )
    parser.add_argument(
        "--shape-geometry-loss",
        choices=("legacy_area_ratio", "log_spd"),
        default="legacy_area_ratio",
        help=(
            "Per-location ellipse geometry loss. log_spd uses a matrix-free FP32 Log-Euclidean distance "
            "between ellipse covariance matrices; legacy_area_ratio preserves the previous loss."
        ),
    )
    parser.add_argument(
        "--shape-angle-weight",
        type=float,
        default=4.0,
        help=(
            "Weight for the legacy angular loss 1-cos(2*delta theta). "
            "Ignored by --shape-geometry-loss log_spd."
        ),
    )
    parser.add_argument(
        "--freeze-proposal-after-epochs",
        type=int,
        default=-1,
        help=(
            "For sam_per_band, freeze confidence/shape/CEN proposal heads after this many epochs "
            "and set confidence/shape/center losses to 0. Example: 20 trains epochs 0-19 normally."
        ),
    )
    parser.add_argument(
        "--mask-loss-weight",
        type=float,
        default=0.0,
        help="Outer weight for SAM prompt mask-decoder loss. Set >0 to train point+box prompted masks.",
    )
    parser.add_argument(
        "--mask-loss-warmup-epochs",
        type=int,
        default=0,
        help=(
            "Disable SAM mask loss for the first N epochs, then enable --mask-loss-weight. "
            "N=5 disables epochs 0-4 and enables mask loss from epoch 5."
        ),
    )
    parser.add_argument("--mask-dice-weight", type=float, default=1.0,
                        help="Dice on labelled instances only, restricted to positive mask and trusted sky.")
    parser.add_argument("--mask-bce-weight", type=float, default=1.0,
                        help="Balanced positive-mask / trusted SExtractor-sky BCE; unknown pixels excluded.")
    parser.add_argument("--mask-supervision-weight", type=float, default=0.2,
                        help="Additional BCE/Dice multiplier; instance reliability (normally 0.25) is retained.")
    parser.add_argument("--mask-outside-kron-scale", type=float, default=1.5,
                        help="Kron semi-axis multiplier for outside penalty only; does not resize prompt boxes.")
    parser.add_argument("--mask-centroid-weight", type=float, default=0.03)
    parser.add_argument('--mask-moment-weight',type=float,default=.3,
                        help='Normalized central-moment ellipticity loss; HSC clean/isolated-bright weak prior, labelled JWST GT moments. 0 disables.')
    parser.add_argument('--mask-moment-match-radius',type=float,default=3.,
                        help='Native-pixel radius for unique predicted-prompt/catalog association; GT prompts use exact IDs.')
    parser.add_argument('--mask-hsc-area-ratio-lower',type=float,default=.25,
                        help='HSC-only lower mask/Kron area soft bound; other datasets retain --mask-area-ratio-lower.')
    parser.add_argument('--mask-hsc-area-ratio-upper',type=float,default=2.,
                        help='HSC-only upper mask/Kron area soft bound.')
    parser.add_argument("--mask-outside-weight", type=float, default=0.5)
    parser.add_argument("--mask-min-area-weight", type=float, default=0.1)
    parser.add_argument("--mask-max-area-weight", type=float, default=0.1)
    parser.add_argument("--mask-pred-iou-weight", type=float, default=0.1,
                        help="MSE calibration of every candidate's predicted IoU to its detached GT IoU; labelled instances only.")
    parser.add_argument("--mask-stability-weight", type=float, default=0.1)
    parser.add_argument("--mask-unmatched-prompt-weight", type=float, default=0.2)
    parser.add_argument("--center-only-shape-factor", type=float, default=0.2)
    parser.add_argument("--mask-min-area-px", type=float, default=15.0)
    parser.add_argument(
        "--mask-area-ratio-lower",
        type=float,
        default=0.05,
        help="Lower bound for mask_area / prompted_shape_area used by mask area ratio loss.",
    )
    parser.add_argument(
        "--mask-area-ratio-upper",
        type=float,
        default=2.0,
        help="Upper bound for mask_area / prompted_shape_area used by mask area ratio loss.",
    )
    parser.add_argument("--mask-max-area-ratio", type=float, default=0.5)
    parser.add_argument("--mask-pred-iou-thresh", type=float, default=0.8,
                        help="Legacy compatibility argument; unused by GT-IoU calibration training.")
    parser.add_argument("--mask-stability-score-thresh", type=float, default=0.95)
    parser.add_argument("--mask-stability-score-offset", type=float, default=1.0)
    parser.add_argument("--mask-stability-temperature", type=float, default=10.0)
    parser.add_argument("--mask-prompt-gt-epochs", type=int, default=5)
    parser.add_argument("--mask-prompt-pred-epoch", type=int, default=30)
    parser.add_argument("--mask-prompt-center-only", action="store_true", help="Use center-only prompts for SAM mask loss instead of center + bbox prompts for greater flexibility.")
    parser.add_argument(
        "--mask-max-gt-per-sample",
        type=int,
        default=128,
        help="Total per-image prompt budget in GT phase; labelled instances are mandatory and may exceed it. <=0 is unlimited.",
    )
    parser.add_argument(
        "--mask-max-pred-per-sample",
        type=int,
        default=128,
        help="Total per-image prompt budget in predicted phase; labelled GT instances remain mandatory. <=0 is unlimited.",
    )
    parser.add_argument("--mask-prompt-chunk-size", type=int, default=128)
    parser.add_argument(
        "--mask-selection",
        choices=("pred_iou", "loss"),
        default="pred_iou",
        help=(
            "How to choose among SAM multimask outputs during mask loss. "
            "pred_iou keeps SAM's highest predicted-IoU mask; loss picks the mask with the lowest current mask loss."
        ),
    )
    parser.add_argument(
        "--disable-mask-multimask",
        action="store_true",
        help="Use SAM's single-mask output for mask loss instead of best-of-three multimask supervision.",
    )
    parser.add_argument("--triplet-outer-weight", type=float, default=10.0)
    parser.add_argument("--enable-triplet", action="store_true")
    parser.add_argument(
        "--triplet-max-sources-per-group",
        type=int,
        default=256,
        help="Maximum unique source IDs per image/group used by hard triplet mining. "
        "Set <=0 to use all sources. Dense losses and EX/EN losses are unchanged."
        "IMPORTANT: Sampled based on tile/group even when --triplet-negative-scope is batch.",
    )
    parser.add_argument(
        "--triplet-negative-scope",
        choices=("tile", "batch"),
        default="batch",
        help="Hard-triplet negative mining scope. batch uses all selected sources in the local batch as negatives; "
        "tile keeps the previous behavior and only mines negatives inside each cutout.",
    )
    parser.add_argument(
        "--disable-ex-loss",
        action="store_true",
        help="Disable EX cross-band classification loss. By default EX is trained for per_band multi-band runs.",
    )
    parser.add_argument(
        "--detection-only",
        action="store_true",
        help="Train dense detection only: disable segmentation loss, shape loss, EX loss/linking, while leaving confidence and optional EN active.",
    )
    parser.add_argument(
        "--ex-core-band",
        default="HSC-I",
        help="Core band used only when --ex-band-pairs core is set. Short names like I are accepted.",
    )
    parser.add_argument(
        "--ex-band-pairs",
        nargs="*",
        default=None,
        help="Directed EX training pairs such as HSC-I:HSC-G HSC-I:HSC-R. "
        "Default uses adjacent bidirectional wavelength pairs in --bands order; use 'all' for all directed pairs "
        "or 'core' for the legacy --ex-core-band -> all-other-bands pattern.",
    )
    parser.add_argument(
        "--enable-en-loss",
        action="store_true",
        help="Train EN same-band duplicate/none-of-above classification loss. Useful for single-band duplicate suppression too.",
    )
    parser.add_argument(
        "--use-en-postprocess",
        action="store_true",
        help="Apply CELLECT-style EN same-band deduplication after detect_centers during evaluation/inference.",
    )
    parser.add_argument("--en-postprocess-threshold", type=float, default=0.6)
    parser.add_argument(
        "--use-ex-link-postprocess",
        action="store_true",
        help="Apply CELLECT-style EX cross-band linking after per-band center detection. "
        "When enabled, detection metrics are object-level instead of band-level.",
    )
    parser.add_argument("--ex-link-threshold", type=float, default=0.5)
    parser.add_argument(
        "--detect-every",
        type=int,
        default=5,
        help="During training, run full validation detection every N epochs using the validation forward pass. "
        "Set <=0 to disable train-time detection.",
    )
    parser.add_argument(
        "--train-detect-ex-link",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include EX linking and link_metrics in train-time periodic detection when the model supports EX.",
    )
    parser.add_argument(
        "--ignore-mask-during-detection",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep legacy compatibility flag. Strict masks are treated as low-weight center-only sources, not excluded detections.",
    )
    parser.add_argument(
        "--enable-pu-self-training",
        action="store_true",
        help="Every --pu-self-train-every epochs, run best.pt on the train set and add high-confidence unmatched detections as specially marked pseudo labels.",
    )
    parser.add_argument("--pu-self-train-every", type=int, default=5)
    parser.add_argument("--pu-pseudo-score-percentile-start", type=float, default=99.0)
    parser.add_argument("--pu-pseudo-score-percentile-end", type=float, default=60.0)
    parser.add_argument("--pu-pseudo-clean-iou-threshold", type=float, default=0.33)
    parser.add_argument("--pu-pseudo-axis-ratio-min", type=float, default=0.1)
    parser.add_argument("--pu-pseudo-conf-weight", type=float, default=0.35)
    parser.add_argument("--pu-pseudo-seg-weight", type=float, default=0.25)
    parser.add_argument("--pu-pseudo-shape-weight", type=float, default=0.15)
    parser.add_argument("--pu-pseudo-max-per-record-band", type=int, default=512)
    parser.add_argument("--matcher-candidate-count", type=int, default=5)
    parser.add_argument(
        "--matcher-max-anchors-per-band",
        type=int,
        default=128,
        help="Maximum source anchors per batch item and band for EX/EN classification loss. "
        "Set <=0 to use all anchors.",
    )
    parser.add_argument("--matcher-outer-weight", type=float, default=10.0)
    parser.add_argument(
        "--image-cache-dir",
        default=None,
        help="Optional directory for zscale-preprocessed CHW tensors. Multi-patch caches keep <tract>/<patch>/cutouts.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--amp",
        choices=("off", "bf16"),
        default="bf16",
        help="Automatic mixed precision mode. bf16 is recommended on A800/Hopper/Ampere GPUs.",
    )
    parser.add_argument(
        "--disable-tf32",
        action="store_true",
        help="Disable TF32 matmul/cuDNN acceleration on CUDA devices.",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="Enable DistributedDataParallel. Also auto-enables when launched with torchrun WORLD_SIZE>1.",
    )
    parser.add_argument(
        "--dist-backend",
        choices=("auto", "nccl", "gloo"),
        default="auto",
        help="Distributed backend. auto uses nccl for CUDA and gloo for CPU.",
    )
    parser.add_argument(
        "--ddp-timeout-minutes",
        type=float,
        default=60.0,
        help="Process-group timeout for long rank0-only work such as full validation detection or PU pseudo-label generation.",
    )
    parser.add_argument(
        "--ddp-static-graph",
        choices=("auto", "on", "off"),
        default="auto",
        help=(
            "DDP static_graph mode. auto keeps static graph except when SAM mask-loss warmup "
            "changes which parameters are used."
        ),
    )
    parser.add_argument(
        "--ddp-find-unused-parameters",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly enable/disable unused-parameter search independently of static_graph. When omitted, enables it if static graph is disabled.",
    )
    parser.add_argument(
        "--ddp-progress-step-mode",
        choices=("global", "rank"),
        default="global",
        help=(
            "DDP tqdm/W&B x-axis convention. global advances by world_size per synchronized iteration; "
            "rank restores the original per-rank step count. This does not affect optimization or scheduling."
        ),
    )
    parser.add_argument(
        "--patch-val",
        action="store_true",
        help="Split training and validation by random patch instead of random cutout. This is a coarser split that may better reflect generalization to new sky areas, but results in higher variance.",
    )
    parser.add_argument("--dist-url", default="env://", help="Distributed init method, normally env:// for torchrun.")
    parser.add_argument("--local-rank", type=int, default=0, help="Local rank fallback when LOCAL_RANK is not set.")
    parser.add_argument("--ckpt-interval", type=int, default=-1, help="Epoch interval for saving checkpoints. Set <=0 to disable intermediate checkpoints.")
    return parser


def _parse_training_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Apply archived recipe settings without inheriting run identity or outputs."""
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument('--recipe-config')
    bootstrap.add_argument('--sam-init', choices=('random', 'pretrained'))
    recipe, _ = bootstrap.parse_known_args(argv)
    parser = build_arg_parser()
    saved = {}
    if recipe.recipe_config:
        saved = json.loads(_expand_path(recipe.recipe_config).read_text())['args']
        # Older recipes predate moment supervision and HSC-only area limits.
        # Keep the old loss instead of silently adding today's defaults.
        saved.setdefault('mask_moment_weight', 0.0)
        for bound in ('lower', 'upper'):
            global_key = f'mask_area_ratio_{bound}'
            if global_key in saved:
                saved.setdefault(f'mask_hsc_area_ratio_{bound}', saved[global_key])
        allowed = {action.dest for action in parser._actions} - {
            'mode', 'out_dir', 'checkpoint_dir', 'recipe_config', 'checkpoint', 'resume',
            'stop_after_epoch', 'keep_epoch_checkpoint', 'wandb_run_name', 'wandb_mode',
            'eval_sources_csv', 'linking_metrics_json', 'prediction_trace_output', 'local_rank',
        }
        if recipe.sam_init == "random" and saved.get("sam_init") != "random":
            saved.pop("sam_warmup_ratio", None)
            saved.pop("sam_checkpoint", None)
        parser.set_defaults(**{k: v for k, v in saved.items() if k in allowed})
    if recipe.sam_init == "random" and "sam_warmup_ratio" not in saved:
        parser.set_defaults(sam_warmup_ratio=0.03)
    return parser.parse_args(argv)


def validate_training_args(args: argparse.Namespace) -> None:
    if args.stop_after_epoch is not None and (args.mode != "train" or not 1 <= args.stop_after_epoch <= args.epochs):
        raise ValueError('--stop-after-epoch requires training and an epoch in 1..--epochs')
    if any(args.mode != 'train' or not 1 <= epoch <= (args.stop_after_epoch or args.epochs)
           for epoch in args.keep_epoch_checkpoint):
        raise ValueError('--keep-epoch-checkpoint requires an epoch within the executed training range')
    if not np.isfinite(args.confidence_cumulative_weight) or args.confidence_cumulative_weight < 0:
        raise ValueError('--confidence-cumulative-weight must be finite and nonnegative')
    if args.resume:
        if args.mode != 'train': raise ValueError('--resume requires training mode')
        if args.checkpoint and _expand_path(args.checkpoint).resolve() != _expand_path(args.resume).resolve():
            raise ValueError('--resume and --checkpoint must identify the same file')
        args.checkpoint = args.resume
        args.save_optimizer_state = True
    if args.prediction_trace_script and not args.prediction_trace_probes:
        raise ValueError('--prediction-trace-script requires --prediction-trace-probes')
    if any(e < 1 for e in args.prediction_trace_epochs):
        raise ValueError('Prediction trace epochs are one-based positive integers')
    if not np.isfinite(args.mask_moment_weight) or args.mask_moment_weight<0:
        raise ValueError('--mask-moment-weight must be finite and nonnegative')
    if not np.isfinite(args.mask_moment_match_radius) or args.mask_moment_match_radius<=0:
        raise ValueError('--mask-moment-match-radius must be positive')
    if not (0<args.mask_hsc_area_ratio_lower<args.mask_hsc_area_ratio_upper
            and np.isfinite(args.mask_hsc_area_ratio_upper)):
        raise ValueError('HSC mask area bounds require 0 < lower < upper < infinity')
    if (args.hsc_zarr_root or args.space_zarr_root) and (args.data_format!='zarr' or not args.zarr_random_image_batches):
        raise ValueError('--hsc-zarr-root/--space-zarr-root require --data-format zarr --zarr-random-image-batches')
    if args.gradient_debug_probes:
        args.gradient_debug = True
    if args.adam_state_log and args.adam_state_log_interval < 1:
        raise ValueError('--adam-state-log-interval must be positive')
    if args.gradient_debug:
        if args.mode != 'train':
            raise ValueError('--gradient-debug is a training diagnostic')
        if args.gradient_debug_interval<1 or args.gradient_debug_samples_per_dataset<0 or args.gradient_debug_batch_size<1:
            raise ValueError('Gradient debug requires interval>=1, samples>=0, batch-size>=1')
    if args.seg_loss_weight is None:
        args.seg_loss_weight = 0.0 if args.detection_only else 1.0
    if args.single_band_detector:
        if args.use_ex_link_postprocess or args.train_detect_ex_link or not args.disable_ex_loss:
            print("single-band detector mode: forcing model_variant=per_band and disabling EX loss/linking")
        args.model_variant = "per_band"
        args.disable_ex_loss = True
        args.use_ex_link_postprocess = False
        args.train_detect_ex_link = False
    if args.detection_only:
        args.shape_loss_weight = 0.0
        args.disable_ex_loss = True
        args.use_ex_link_postprocess = False
        args.train_detect_ex_link = False
    if args.zarr_random_image_batches:
        if args.data_format != "zarr":
            raise ValueError("--zarr-random-image-batches requires --data-format zarr")
        args.detection_linking = False
        if args.model_variant == "auto":
            args.model_variant = "sam_per_band"
        elif args.model_variant != "sam_per_band":
            raise ValueError("--zarr-random-image-batches is currently implemented only for --model-variant sam_per_band")
        args.disable_ex_loss = True
        args.use_ex_link_postprocess = False
        args.train_detect_ex_link = False
        args.enable_triplet = False
    if args.model_variant == "sam_per_band":
        args.seg_loss_weight = 0.0
        args.disable_ex_loss = True
        args.enable_en_loss = False
        args.use_en_postprocess = False
        args.use_ex_link_postprocess = False
        args.train_detect_ex_link = False
        args.enable_triplet = False
        args.enable_pu_self_training = False
    if args.adam_state_log and args.model_variant != 'sam_per_band':
        raise ValueError('--adam-state-log currently requires --model-variant sam_per_band')
    if args.sam_init is not None and args.model_variant != "sam_per_band":
        raise ValueError("--sam-init requires --model-variant sam_per_band")
    if args.sam_init == "random":
        if args.sam_checkpoint:
            raise ValueError("--sam-init random conflicts with --sam-checkpoint")
        if args.mode == "train" and args.checkpoint and not args.resume:
            raise ValueError("A fresh random run cannot use --checkpoint; use --resume for a previous random run")
    if args.sam_init == "pretrained" and not args.sam_checkpoint:
        raise ValueError("--sam-init pretrained requires --sam-checkpoint")
    if not 0 <= args.sam_warmup_ratio <= 1:
        raise ValueError("--sam-warmup-ratio must be between 0 and 1")
    if len(args.segmentation_class_weights) < 2:
        raise ValueError("--segmentation-class-weights requires at least background and foreground weights")
    if int(args.seg_classes) < 2:
        raise ValueError("--seg-classes must be >= 2")
    if int(args.shape_center_size) <= 0 or int(args.shape_center_size) % 2 != 1:
        raise ValueError("--shape-center-size must be a positive odd integer, normally 3 or 5")


def configure_proposals(args: argparse.Namespace, inferred_proposal) -> None:
    if args.proposal_mode is None:args.proposal_mode=inferred_proposal['proposal_mode']
    if args.heatmap_image_fusion is None:args.heatmap_image_fusion=inferred_proposal['heatmap_image_fusion']
    if args.confidence_cumulative_weight and (args.proposal_mode != 'ordinal' or args.confidence_loss_mode != 'ce_hard'):
        raise ValueError('--confidence-cumulative-weight requires ordinal proposals and --confidence-loss-mode ce_hard')
    if args.confidence_threshold is None:
        args.confidence_threshold = .5 if args.proposal_mode == 'heatmap' else 2.
    elif args.proposal_mode == 'heatmap':
        # Archived shell commands supplied the ordinal default even for heatmap;
        # that literal used to be ignored unconditionally in heatmap mode.
        if args.confidence_threshold == 2.:
            print('WARNING: legacy heatmap confidence threshold 2.0 maps to 0.5; use [0,1] to override.', flush=True)
            args.confidence_threshold = .5
        elif not 0. <= args.confidence_threshold <= 1.:
            raise ValueError('Heatmap --confidence-threshold must be in [0,1]')
    if args.proposal_mode=='heatmap':
        if args.model_variant!='sam_per_band' or args.data_format!='zarr':
            raise ValueError('Heatmap proposal currently requires sam_per_band and Zarr sparse GT')
        from sam_backbone.heatmap import HeatmapConfig
        HeatmapConfig(sigma=args.heatmap_sigma,boundary_tolerance=args.heatmap_boundary_tolerance,
            offset_size=args.offset_center_size,shape_size=args.shape_center_size)
        if not 0<args.heatmap_sigma_min<=args.heatmap_sigma_max:
            raise ValueError('Invalid heatmap sigma clipping bounds')
        args.confidence_score='heatmap'
        args.use_ordinal_expectation=False
        args.center_loss_weight=0.
        args.small_shape_loss_weight=0.
        args.confidence_loss_mode='heatmap_'+args.heatmap_loss
