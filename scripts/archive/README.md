# Archived One-Off Scripts

This directory holds historical visualization, DS9 REG export, diagnostic, and superseded Zarr-build scripts moved out of `scripts/` to keep the active entry points concise.

- `visualization/` — One-off DS9 REG exporters, overlay/mask visualizers, and early training curve plotters (`export_*.py`, `visualize_*.py`, `apply_snr_post_filter_regions.py`, `convert_sam_labelmap_to_reg.py`, `plot_sam_train_val_curves.py`). Note: `visualize_shrunken_bright_star_masks.py` depends on an older module previously moved to `legacy/data_filtering/`.
- `diagnostics/` — Historical Patch 4,5, calexp bad-score, Kron refit, and scaling debug scripts, plus the June 2026 `helpers/` utilities.
- `legacy_zarr/` — Superseded Sept 2026 shell recipes (`build_jwst_background_grow6.sh`, `build_mixed_zarr_parent20.sh`); active Zarr generation uses `run_generate_zarr.sh`.

Active scripts remaining in `scripts/`:
- `train_mixed_zarr.sh`, `launch_logging.sh`, `launch_november_style.py` — training launchers
- `prepare_mixed_zarr_splits.py` — mixed-Zarr split generation
- `swims_cellect_pipeline.py` — SWIMS FITS inference pipeline
- `reorganize_wandb_val_panels.py` — W&B validation panel helper
- `profile_zarr_training.py`, `summarize_cuda_training_trace.py`, `benchmark_mask_moment_loss.py`, `TRAIN_PROFILE_zh.md` — performance profiling & microbenchmarks
