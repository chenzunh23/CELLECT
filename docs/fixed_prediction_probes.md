# Fixed validation and dynamics artifacts

The actual `astro_train_eval.py` → `utils.trainer.Trainer` training lifecycle saves
fixed probes after **every validation**, independently of `--detect-every`. Enabled
by default, including single GPU and DDP (only rank zero forwards an unwrapped
model; all ranks receive failures). Probe evaluation restores every module's
training flag and Python/NumPy/Torch/device RNG; no optimizer/loss/scheduler changes.
Initialization also preserves RNG. No training is started by the renderer.

## Inputs and selection

Use `--fixed-val-probes probes.json`, with the existing November 27 prepared format:

```json
{"probes": [{"id": "halo", "input_npz": "halo.npz", "source": "coadd"}]}
```

Each NPZ contains float-convertible finite `image` [3,H,W] and boolean `valid`
[H,W], with at least one valid pixel. Relative paths resolve against the JSON.
IDs must be unique and path-safe. Additional per-probe metadata is retained in
the manifest. All explicitly configured probes are used; `--fixed-val-count`
only controls the fallback. Configured images are not asserted to belong to val:
their preparation/provenance is the caller's responsibility.

Without that flag, `--prediction-trace-probes` is reused. Without either JSON,
two stable validation records are loaded without augmentation, then held on CPU.
Selection is independent of DDP partitioning: sorted source/parent/input-store
groups are round-robined; within a group, first and last sorted records precede
intermediate records. This encourages different parents/bands and distant tiles,
but is not a science-specific halo/blue selection. `fixed_probes/manifest.json`
records names and input+valid SHA256, and rejects a changed selection on reuse.
`fixed_probes/inputs/` saves the exact frozen tensors for replay. Prepared input
is [band=1,3,H,W] internally; fallback preserves its native band layout.

Disable validation snapshots with `--no-fixed-val-probes-enabled`. This does not
disable requested dynamics artifacts. A launcher example (dry-run first):

```bash
python scripts/launch_november_style.py PRESET --run-name NEW_RUN --gpus 0 -- --fixed-val-probes /absolute/probes.json --fixed-val-max-masks 16
```

The launcher passes these training overrides through; they are not protected run
identity/path flags. The launcher only prints by default; add `--launch` only
when intentionally launching training.

The existing Bash launcher also accepts `FIXED_VAL_PROBES=/absolute/probes.json`,
`FIXED_VAL_MAX_MASKS=16`, and `FIXED_VAL_THRESHOLDS="0.1 0.3 0.5"` environment
variables. Trailing CLI options take precedence. Its `DRY_RUN=1` remains supported.

## Snapshot layout and budgets

Validation: `OUT/fixed_probes/epoch_0001/ID.npz`.
Dynamics: `TRACE_OUTPUT/artifacts/epoch_0001/step_0000001_ID.npz`.
The original external Recorder's schedule and its score/PCA-compatible files are
unchanged. The wrapper intercepts its original `forward_fn` sampling call, adding
**no second image encoder forward**. The supported external contract is the
November 27 Recorder: one ordered forward per `Recorder.probes` entry on rank
zero, with keys `id` and `valid`. Other plugins must provide that same contract;
unknown order/extra calls fail explicitly. Its existing exception broadcast and
RNG/mode restoration cover artifact generation too. Only sampled steps write.

Snapshot arrays include full float32 `confidence` logits, `confidence_level`
(argmax; heatmap's sole channel is always level zero), `score` (sigmoid or
normalized ordinal expectation), the **native detector** `detection_score`, full
`shape`, and `offset` when present. `tN_bandB_centers`, `_scores`, `_anchors`
save all detections, not merely mask-selected ones. Heatmap shapes and sorting
use the detector's original anchor/score, not offset-refined pixels.
The NPZ scalar `metadata` is JSON, including threshold mapping/settings, epoch,
phase, probe ID, cap, prompt mode, and dynamics optimizer/iteration indices.
`input_reference` is relative to the snapshot and points to static `inputs/ID.npz`;
RGB/valid are stored **once**, not every sampled step. Move the entire artifact
tree together. The old external Recorder may independently save its own inputs.

Default debug thresholds are `.1 .3 .5`, plus the production confidence threshold,
all in the detector's native score units. For ordinal `use_ordinal_expectation`,
debug scanning explicitly uses `confidence_score=ordinal_expectation` with the
forced-threshold flag disabled; the production point remains the configured
native threshold; forced-expectation mode additionally includes the actual
`ORDINAL_EXPECTATION_THRESHOLD` constant (currently 3). Metadata distinguishes original and debug settings
and records actual effective thresholds. CELLECT's foreground/argmax gating is
not relaxed by lowering its numerical threshold; this is the real detector.

At the lowest threshold, at most **16 prompts per probe snapshot** are decoded,
highest native score first within band, with bands visited in index order. This
is a bounded diagnostic, not complete instance segmentation. All three SAM
candidate logits and predicted IoUs are saved, plus centers/anchors/native scores/band indices/boxes
and `selected_candidate` (highest predicted IoU). Selection is explicitly a debug
policy, independent of the training mask-selection policy. SAM always receives
`multimask_output=True`. No SAM head means `mask_available=false` and dense-only
output. Zero detections gives empty candidate arrays.

`--fixed-val-max-masks 0` gives dense-only output; increase the finite cap to cover
all desired prompts. There is no unsafe unbounded default. `--fixed-val-thresholds`
changes detection debug, not training. Binary candidate masks can be obtained
offline with `candidate_mask_logits > 0` (or another mask-logit cutoff).
Dense logits/shape/offset support arbitrary new thresholds and NMS/shape debug
offline. Newly introduced prompts require replaying the checkpoint's encoder/mask
decoder; unsaved candidate masks cannot be recovered from dense maps alone.

Mask storage is `prompts × 3 × decoder_height × decoder_width × 4` bytes before
compression. For the 1210 sky checkpoint, 512² input gives 128² candidate logits:
16 prompts × 3 candidates cost **3 MiB**, not 48 MiB. A decoder returning 512²
logits instead would cost 48 MiB for the masks alone. Static RGB costs ~3 MiB
once per probe; dense proposal maps add a separate cost. On four real 1210 e24
probes the complete CPU/FP32 compressed snapshots occupied ~46 MiB per sampled step;
2,081 such samples would be ~93 GiB, before legacy PCA/trace products. Use trace interval/end-step controls,
fewer probes, or a smaller/zero mask cap for long runs. Validation writes one
lightweight PNG per probe by default; `--no-fixed-val-quicklook` disables it.
Dynamics never renders per-step PNGs; use the offline renderer as needed.

```bash
python scripts/render_fixed_probe.py OUT/fixed_probes/epoch_0001/halo.npz --prompt 0 --band 0
```

This CPU-only command writes an adjacent PNG with input, heatmap, confidence
level, raw shape channel, threshold centers and all three masks for one prompt.
It needs NumPy/Matplotlib but no model, checkpoint, CUDA, or live input store.
