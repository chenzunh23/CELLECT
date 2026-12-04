# Independent native SAM proposal / mask browser

This server separates detection from segmentation. The native SAM image encoder,
prompt encoder, mask decoder and IoU head are loaded from an official checkpoint
with `strict=True`, frozen, and never shared with the trained detector.

```bash
cd /home/czh23/CELLECT
CUDA_VISIBLE_DEVICES=2 /home/czh23/miniconda3/envs/cellect/bin/python \
  eval/hsctiles/serve_native_sam_browser.py \
  --device cuda:0 --port 8820 \
  --output /home/czh23/analysis/native_sam_browser
```

The browser registers with the existing portal automatically:
`http://127.0.0.1:8800/browser/8820/`. Forward only port 8800. Direct access is
`http://127.0.0.1:8820/`. Use `--portal-port 0` to disable registration.
The first model is loaded on Run; the page and health endpoint do not load models.
The GPU pipeline is serialized while HTTP status, settings and files stay responsive.

## Inputs and scaling

Abell and COSMOS use the current CELLECT FITS dataset adapters and their native
512-pixel browser grids. Select dataset, patch, bands and multiple tiles; aliases
such as `x1y4` and `x001_y004` are accepted. HSC supports the existing FITS cutout
plan and 368-stride grid; tract defaults to 9813 when chosen in the UI. The
`--access-options` JSON can override the existing adapters' path options.

Detection checkpoints receive the same browser `training_parent` input:
z-score/log/Lupton RGB, Q=20, stretch=0.5, final clip=5. HSC uses the public
training-RGB function on its linear detection crop. SExtractor receives linear
native science, no nonlinear scaling and no subtraction of existing galaxy
models. Its own configured background estimator remains active.

DAO also receives linear science, with 64 pixels of **real neighboring context**
on all sides, before retaining centers inside the selected 512×512 tile. Its
background uses mesh32/filter3 and its noise uses the established calibrated
2×2-difference RMS32. No nonlinear scaling, ±5 clipping, PSF asset, trained
checkpoint or SExtractor executable enters DAO detection. The central science
is checked against the native SAM tile before detection.

## DAO fixed multiscale proposals

Select **DAO fixed multiscale · no PSF** in the detector menu. The accepted
2026-11-23 implementation is now a repository module, `dao_proposals.py`, rather
than a runtime import from the analysis directory. Defaults are shared by every
band: **5×5 / sigma0.8 px + 11×11 / sigma2 px**, filtered-sky threshold **4σ**,
and duplicate merge radius **1.5 native pixels**.

The DAO editor supports 1–8 scales. Add/remove a row or change “Number of scales”;
each row has a full odd kernel size (3–63) and a positive Gaussian sigma in native
pixels. Sizes are sorted narrow to wide and duplicate sizes are rejected. The
top-bar threshold is the response divided by measured filtered blank-sky RMS,
not an ordinal score or probability; it can exceed 4. The checkpoint NMS control
is disabled for DAO: use its separate floating-point merge radius.

Merging prioritizes narrow scales, then high scores within each scale. Centers
retain bounded subpixel interpolation; no star-shape fitting or positive-local-
mean gate is added. DAO records scale/anchor/score, noise calibration and input
context provenance in `proposals.json`, and scale metadata in exported CSV.

DAO does **not** measure Kron shapes. For this native-SAM experiment only,
bbox/raw-mask modes use a circular **kernel-support seed**, radius=size/2 pixels,
with the existing box/seed scale multiplier. The UI and source inspector label
this geometry explicitly; `shape_origin=fixed_kernel_support_seed` and
`measured_kron=false` are saved. SExtractor segmentation seeds remain available
only for SExtractor. Center prompting uses the unrounded DAO center directly.

Changing scales, sigma, threshold or merge radius creates a different experiment
group and detector cache. Changing display stretch, band or tile retains the
existing grouping rules. Inactive DAO settings do not split other detectors'
experiments. Background/noise preparation is reused across threshold/scale
changes, and DAO runs do not require either trained detection checkpoint.

Example API configuration fragment:

```json
{
  "detection": {"method": "dao", "threshold": 4.0},
  "dao": {
    "scales": [{"size": 5, "sigma": 0.8}, {"size": 11, "sigma": 2.0}, {"size": 21, "sigma": 4.0}],
    "merge_radius": 1.5
  }
}
```

## Native SAM float inputs

Native SAM now defaults to the **exact float32 training RGB channels**, each
clipped to [-5,5]. The encoder receives these z-score/log/Lupton channels directly:
no uint8 conversion and no additional original RGB mean/std normalization. Resize
uses floating-point interpolation, then the native encoder's padding geometry.
Official image/prompt/mask/IoU weights stay frozen and unchanged.

The explicit `normalization=native_rgb` alternative maps the same channels to a
floating 0–255 range before SAM's original RGB mean/std, also without quantization.
`input_format=legacy_uint8` exists only to reproduce earlier runs. These settings
are part of experiment identity, so they cannot overwrite one another.

The actual float input is archived in `sam_input_float.npz`; its PNG is only a
preview. Old runs lacking input-format settings retain the original uint8 path
when inspected/replayed. Local ZScale or the current Scale Settings are optional
alternative image representations; their float paths also avoid uint8 conversion.

## Detection

Defaults are epoch21 ViT-B checkpoints:

- Confidence Manhattan fusion:
  `sam_vit_b_sky_dense_confidence_fusion_constant_1111/epoch_0021.pt`.
  Ordinal-expectation threshold defaults to 2.0 and can be reduced below 2.
- Heatmap fixed fusion soft-BCE:
  `sam_vit_b_sky_dense_heatmap_fusion_constant_1110/epoch_0021.pt`.
  Threshold defaults to 0.5 and can be reduced, including to 0.05.
- SExtractor: adjustable sigma, analysis sigma, minimum area, deblend levels,
  deblend minimum contrast, CLEAN, background mesh/filter/type, kernel and RMS.
- DAO fixed multiscale: editable scale count, odd kernel sizes and sigmas;
  threshold in filtered-sky sigma and a separate 1.5px default merge radius.

Threshold changes reuse dense checkpoint outputs and rerun native peak decoding,
including the learned offsets and floating softargmax refinement. NMS radius is
configurable (defaults: confidence2, heatmap1). No additional deduplication stage
is applied. Optional detection filters constrain Kron area, axis ratio, SExtractor
FLAGS, or top-K. `top_k=0` keeps every detection.

`--confidence-checkpoint` and `--heatmap-checkpoint` override the defaults.

Saved SExtractor presets are written to `<output>/presets/normal.json` and
`<output>/presets/improved.json`, and are directly selectable in the UI:

| Setting | normal | improved |
|---|---|---|
| Detection / analysis sigma | 1.5 | 2.5 |
| Minimum area | 5 | 3 |
| Deblend levels / minimum contrast | 32 / 0.005 | 64 / 0.00001 |
| CLEAN | Y | N |
| Background mesh / filter | 64 / 3 | 16 / 1 |
| RMS | source-masked mesh64 | plane-cancelling difference32 |
| Filter | Gaussian fitted to library PSF core | same |

The difference calculation is only a noise estimator; the science is unchanged.
It is an empirical covariance/shot-noise proxy, not an exact exposure variance.
For HSC choose Gaussian and supply a measured FWHM in pixels, or load a filter
file. Library PSF kernels are provided for JWST bands.

Configurations can be loaded as local uploads, pasted text, or a server path.
JSON preserves every supported option. Native `.sex` imports preserve the
editable single-band detection settings and `FILTER_NAME`; inherited catalog,
weight and check-image output paths are ignored and listed explicitly. The run
always owns its exact 512-pixel science and RMS geometry. Installed SExtractor
supports at most 64 deblend levels. The effective `.sex`, command, catalogs,
segmentation, RMS and provenance are retained in the cache named in each frame.

## Native SAM prompts and filtering

Default native weights: `/home/czh23/sam_ckpts/sam_vit_b_01ec64.pth`.
ViT-L/H can also be selected with their separate official checkpoints.

- **center**: one positive point at the floating detected center.
- **bbox**: axis-aligned bounds of the rotated predicted Kron ellipse. The
  “also center” control determines whether the center is included too.
- **raw_mask**: a native-grid seed encoded as low-resolution SAM mask logits.
  SExtractor allows either its own segmentation footprint or a Kron ellipse.
  **Checkpoint RPN detections allow Kron only**; DAO uses the explicit circular
  kernel-support seed instead. These restrictions are enforced in UI and API.
  A positive center may optionally accompany the mask.

Kron seeds and boxes share the configurable scale. Raw-mask encoding uses the
same image-resize/pad geometry as the native predictor before reducing to its
256-pixel mask-input grid. Initial logit strength is adjustable. Centers are
never rounded. Stored/exported masks remain on the native science grid, while
PNGs flip the vertical display axis once to use astronomy's lower origin.

With multimask enabled, choose the highest **native predicted IoU** candidate,
then apply the filters. The IoU head's scores are not clamped. Stability is the
area at `mask_threshold + offset` divided by the area at
`mask_threshold - offset`, restricted to real valid pixels. Default offset=1.

Default filters: predicted IoU≥0.8, stability≥0.9, minimum area5, maximum area
ratio0.8. Area-ratio denominator is explicit: valid image area (default), or
the prompt Kron area `pi*max(abs(a)*scale,1)*max(abs(b)*scale,1)`.
Max ratio0 disables the upper bound. Empty masks are always rejected.
Filters affect the mask view, not the independent detection catalog.

Mask output uses instance colors and boundaries without bounding rectangles.
Instances may overlap; packed masks retain all overlaps. The label FITS is a
convenience view in which smaller masks win overlaps.

## Experiment groups, configuration changes and exports

Runs with the same detection and prompt configuration share one experiment
folder. The group identity includes the detector/checkpoint, threshold, NMS and
other detection parameters, active SExtractor or DAO settings, and native SAM/prompt
settings. Display scaling, bands, patch/tile selections and mask quality filters
are browsing settings and do **not** create another experiment folder. Inactive
SExtractor editor values do not split a checkpoint experiment.

The first configuration creates `YYYY-MM/YYYY-MM-DD/run_<timestamp>_<uuid>/`
under `--output` (default `/home/czh23/analysis/native_sam_browser`). Matching
configurations reuse that folder, including after a server restart. It stays
archived under its original creation date. Changing a core detection/prompt
parameter creates a distinct group; returning to a previously used core
configuration reopens its existing group.

Data follows the CELLECT hierarchy inside the group:

```
<dataset>/<tract>/<patch>/<band>/<tile>/
```

New bands/tiles append frame results. Repeating a frame replaces its latest
exports and refreshes its count rather than duplicating the frame. Each frame
retains its own complete configuration so historical bands' source inspection
uses the correct scaling and filters. `manifest.json` contains the accumulated
frame index and latest settings; `config_history.jsonl` logs each request and
configuration revision without creating per-change directories.

Queued requests capture their own configuration, so a later UI edit cannot
change an already queued job. Frames are written into temporary staging and
published with atomic file replacement. Cache hardlinks are never modified in
place. GPU work stays serialized, up to eight evaluation jobs may be queued.

Mask-filter/display-only changes reuse native masks; detector threshold changes
reuse dense model outputs but belong to distinct experiment groups. Older
version1/2 run folders remain readable and unchanged in history. New groups use
schema3; older folders are not destructively merged automatically.

Each completed frame automatically saves:

- image, detection overlay, colored filtered-mask overlay, actual SAM input PNG;
- all detections and mask quality/rejection reasons in JSON and CSV;
- mandatory tile and parent-grid detection REG, and filtered mask polygon REG;
- all selected masks bit-packed with selected 256-pixel logits and quality stats;
- retained-mask indices, label FITS, linear science FITS, and frame manifest.

Parent REG adds the native grid offset; DS9's one-based conversion is applied
exactly once. All CSV centers retain floating precision. No Export click is
needed: a completed Run is already fully exported.

Validation:

```bash
/home/czh23/miniconda3/envs/cellect/bin/python -m unittest \
  eval.tests.test_native_sam_browser -v
```


## Dated archives, shared Scale Settings and single-source inspection

New runs are archived by local date, for example:

```
/home/czh23/analysis/native_sam_browser/
  2026-11/
    2026-11-20/
      run_20261120_.../manifest.json
  _cache/
  presets/
```

Flat historical `run_*/` directories and dated experiment groups are both recognized. Use
`--legacy-output <old-root>` (repeatable) to keep historical outputs in the same
history menu without moving them or changing their original configuration.
The running 8820 service also reads the previous 2026-11-19 output root.

**Scale Settings** reuses CELLECT browser's `_display_input_uint8`,
`_input_display_uint8` and `_display_filter_image`. It provides ZScale, ZMax,
Asinh, Log, Lupton, Anscombe, Square, the complete input RGB, and individual
z-score/log/Lupton channels. Supports custom percentile/value limits, the
original upper-percentile presets, Gaussian/Boxcar/Tophat smoothing and invert.
All image/mask/prompt panels share the full-frame stretch before cropping.
The detector's training input is unaffected by view settings. Native SAM can
explicitly use **Current Scale Settings** as its image; only this option makes
view changes recompute its masks. Other view-only changes reuse masks.

Click a source center (within 12 native pixels) in any frame image, or click a
row in its quality table. The source dialog provides six panels:

1. Source Kron, floating center and the bounding box implied by its prompt shape.
2. SExtractor raw segmentation (explicitly unavailable for checkpoint RPN).
3. Actual center/bbox/raw-mask prompt, with a point only when it was supplied.
4. SAM candidate1.
5. SAM candidate2.
6. SAM candidate3.

Candidate panels show native predicted IoU, stability, area, filter result and
selection status. Selected masks are highlighted; rejected sources can still
be inspected. Native crop size is adjustable from16 to512, with previous/next
source navigation. PNGs use exact native crops and nearest-neighbor display.
The metadata exposes the exact floating coordinates, box and prompt flags.

New multimask runs save all three masks as packed arrays plus candidate quality
metrics. Viewing them requires no additional model inference. Older runs that
saved only the selected mask regenerate three genuine candidates on demand,
using the original weights and verified stored/source inputs; this is queued
without blocking HTTP. A single-mask run's three alternative candidates are
marked as **inspection previews**, since its original mask used token0.
Historical selected masks/configurations are preserved.

The top bar and each frame now show retained masks / generated selected masks,
plus total candidate masks. The manifest stores totals, nonempty masks and
rejected masks separately. Counts stay explicit even when all masks are rejected.


## Online ViT-B / ViT-L / ViT-H segmentation models

The top toolbar's **Native SAM** selector switches the segmentation model online.
It automatically chooses the matching official checkpoint; the advanced settings
still allow an explicit checkpoint path. Available local models are:

| Segmentation model | Official checkpoint | Encoder width |
|---|---|---|
| ViT-B (default) | `sam_vit_b_01ec64.pth` | 768 |
| ViT-L | `sam_vit_l_0b3195.pth` | 1024 |
| ViT-H | `sam_vit_h_4b8939.pth` | 1280 |

All are under `/home/czh23/sam_ckpts/`. Missing official checkpoints are disabled
in the selector. The loader checks the architecture before strict weight loading,
freezes the entire model, discards the previous image embedding and releases the
previous model when switching. The detection checkpoint remains separate.

Model changes participate in the experiment signature and therefore select a
separate directory. Newly created names include `_vit_b_`, `_vit_l_` or `_vit_h_`;
the history menu also shows the model. Switching back to the same model and core
configuration reopens that model's experiment. Scale/band/tile browsing continues
to share its directory as before. Manifests and each frame record the model and
checkpoint; candidate caches are isolated by checkpoint identity.

The input representation is preserved when switching: float32 z-score/log/Lupton
RGB clipped to±5, without uint8 conversion or extra RGB mean/std by default.
Center, bbox and raw-mask prompts and mask-quality filters work with all three
models. With Auto-run enabled after the first Run, selecting a model runs it and
refreshes the result automatically; otherwise select it and press Run + save.


## Per-source quality sorting

Each quality-table column has stacked triangles immediately to the right of its
name: ▲ sorts ascending and ▼ sorts descending. The active triangle is
highlighted. Coordinates support X-then-Y and Y-then-X ordering; predicted IoU,
stability and Kron ratio sort numerically. ID, detection score, mask area,
image-area ratio and retained status can also be sorted. Missing/nonfinite
values stay last, and tied values retain original detector order.

Use **Original order** to reset. The preference is remembered in the browser.
Sorting is a local view operation: it does not start inference, change exported
catalogs, append configuration revisions or create experiment folders. Rows
retain their original source indices. Clicking a sorted row opens that exact
source; Previous/Next in the detail dialog follow the current table order.
