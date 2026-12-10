#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
PYTHON=${PYTHON:-/home/czh23/miniconda3/envs/cellect/bin/python}
HSC_ROOT=${HSC_ROOT:-}
SPACE_ROOT=${SPACE_ROOT:-}
ROOT=${ROOT:-${SPACE_ROOT:-${HSC_ROOT:-/data/czh23/analysis/2026-09/2026-09-28/training_zarr_psfee_parent20_lsst_hsc_thresh5/zarr}}}
# No implicit all-field split: use the same explicit train/val lists as legacy runs.
SPLITS=${SPLITS:-}
TRAIN_FILE=${TRAIN_FILE:-${SPLITS:+$SPLITS/train.txt}}
VAL_FILE=${VAL_FILE:-${SPLITS:+$SPLITS/val.txt}}
RESULTS_ROOT=${RESULTS_ROOT:-/data/czh23/analysis/$(date +%Y-%m)/$(date +%F)/training}
OUT=${OUT:-$RESULTS_ROOT/${WANDB_RUN_NAME:-cellect_$(date +%Y%m%d_%H%M%S)}}
CKPT_ROOT=${CKPT_ROOT:-/data/czh23/ckpts}
out_name=$(basename -- "$OUT")
case "${OUT%/}/" in
  "${CKPT_ROOT%/}/") echo 'OUT must identify a run, not the checkpoint root itself.' >&2; exit 2 ;;
  "${CKPT_ROOT%/}/"*) CKPT_OUT=${CKPT_OUT:-$OUT}; OUT="$RESULTS_ROOT/$out_name" ;;
  *) CKPT_OUT=${CKPT_OUT:-${CKPT_ROOT%/}/$out_name} ;;
esac
OUT=${METRICS_OUT:-$OUT}
WANDB_RUN_NAME=${WANDB_RUN_NAME:-$out_name}
# Keep dry runs side-effect free; otherwise capture early launcher errors, too.
if [[ ${DRY_RUN:-0} != 1 ]]; then
  source scripts/launch_logging.sh
  cellect_start_log "$WANDB_RUN_NAME"
fi
SAM_MODEL_TYPE=${SAM_MODEL_TYPE:-vit_b}
NPROC=${NPROC:-1}
MODE=${MODE:-train}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
# Also accept the existing Python CLI spelling after the script name.
SAM_INIT=${SAM_INIT:-pretrained}
forward_args=("$@")
for (( i=0; i<${#forward_args[@]}; i++ )); do
  case "${forward_args[i]}" in
    --sam-init) SAM_INIT=${forward_args[i+1]:-} ;;
    --sam-init=*) SAM_INIT=${forward_args[i]#*=} ;;
    --sam-checkpoint) SAM_CKPT=${forward_args[i+1]:-} ;;
    --sam-checkpoint=*) SAM_CKPT=${forward_args[i]#*=} ;;
    --train-patches-file) TRAIN_FILE=${forward_args[i+1]:-} ;;
    --train-patches-file=*) TRAIN_FILE=${forward_args[i]#*=} ;;
    --val-patches-file|--eval-patches-file) VAL_FILE=${forward_args[i+1]:-} ;;
    --val-patches-file=*|--eval-patches-file=*) VAL_FILE=${forward_args[i]#*=} ;;
  esac
done
if [[ "$MODE" == train && ! -s "$TRAIN_FILE" ]]; then
  echo 'Specify a nonempty TRAIN_FILE or --train-patches-file; no full-field default is selected.' >&2
  exit 1
fi
[[ -s "$VAL_FILE" ]] || { echo 'Specify a nonempty VAL_FILE or --val-patches-file/--eval-patches-file.' >&2; exit 1; }
case "$SAM_INIT" in
  random)
    [[ -z "${SAM_CKPT:-}" ]] || { echo 'Random initialization conflicts with SAM_CKPT/--sam-checkpoint' >&2; exit 2; }
    sam_weights=(--sam-init random)
    warmup_ratio=${SAM_WARMUP_RATIO:-0.03}
    ;;
  pretrained)
    if [[ -z "${SAM_CKPT:-}" ]]; then
      case "$SAM_MODEL_TYPE" in
        vit_b) SAM_CKPT=/home/czh23/sam_ckpts/sam_vit_b_01ec64.pth ;;
        vit_l) SAM_CKPT=/home/czh23/sam_ckpts/sam_vit_l_0b3195.pth ;;
        vit_h) SAM_CKPT=/home/czh23/sam_ckpts/sam_vit_h_4b8939.pth ;;
        *) echo "Unsupported SAM_MODEL_TYPE=$SAM_MODEL_TYPE" >&2; exit 1 ;;
      esac
    fi
    [[ -f "$SAM_CKPT" ]] || { echo "Missing SAM checkpoint: $SAM_CKPT" >&2; exit 1; }
    sam_weights=(--sam-checkpoint "$SAM_CKPT")
    warmup_ratio=${SAM_WARMUP_RATIO:-0}
    ;;
  *) echo 'SAM_INIT must be pretrained or random' >&2; exit 2 ;;
esac
# Baseline: /data/czh23/ckpts/sam_lupton_half_control_0828/run_config.json
# Pin the historical training recipe here instead of inheriting Python defaults.
# Dataset paths/selectors, PSF-EE labels, new mask supervision/geometry, independent
# band evaluation and dynamic-mask DDP handling are intentional current changes.
# "--zarr-drop-last" is disabled to allow for training with special views of large sources.
case "${SAM_LR_SCHEDULE:-warmup_step}" in
  warmup_step) schedule=(--sam-lr-drop-fractions 0.7 0.9 --sam-lr-drop-gamma 0.1
    --sam-lr-phase2-epoch 50 --sam-encoder-lr-after 0 --sam-head-lr-after 0) ;;
  hold_cosine|hold_cosine_iter) schedule=(--sam-lr-schedule "$SAM_LR_SCHEDULE" --sam-lr-phase2-epoch -1
    --sam-lr-hold-epochs "${SAM_LR_HOLD_EPOCHS:-10}" --sam-lr-floor-epoch "${SAM_LR_FLOOR_EPOCH:-50}"
    --sam-lr-floor-ratio "${SAM_LR_FLOOR_RATIO:-0.3333333333333333}") ;;
  *) echo "Unknown SAM_LR_SCHEDULE" >&2; exit 2 ;;
esac
if [[ -n ${SAM_LR_HOLD_STEPS:-} ]]; then schedule+=(--sam-lr-hold-steps "$SAM_LR_HOLD_STEPS"); fi
if [[ -n ${SAM_LR_FLOOR_STEP:-} ]]; then schedule+=(--sam-lr-floor-step "$SAM_LR_FLOOR_STEP"); fi
common=(--mode "$MODE" --data-format zarr --root "$ROOT" --bands all --checkpoint "${CHECKPOINT:-}"
  --dataset-sources all --fits-hdu 1
  --zarr-random-image-batches --zarr-chunk-local-batches --zarr-worker-owned-chunks
  --zarr-shuffle-within-chunk
  --batch-size "${BATCH_SIZE:-20}" --num-workers "${WORKERS:-4}"
  --loader-start-method "${LOADER_START_METHOD:-spawn}"
  --pin-memory --persistent-workers --prefetch-factor 2 --seed "${SEED:-7}"
  --device cuda --amp bf16
  --model-variant sam_per_band --sam-model-type "$SAM_MODEL_TYPE" "${sam_weights[@]}"
  --base-channels 32 --embedding-dim 64 --seg-classes 2
  --no-sam-decoder-film --no-sam-encoder-style-prompt
  --style-prompt-dim 32 --style-adapter-dim 32
  --style-router-temperature 1 --style-router-loss-weight 0.1
  --sam-compile-backend inductor --sam-compile-mode default
  --lr "${LR:-0.0000707}" --sam-encoder-lr "${ENCODER_LR:-0.00001414}"
  --weight-decay 0.1 --sam-warmup-ratio "$warmup_ratio"
  "${schedule[@]}"
  --freeze-proposal-after-epochs -1
  --confidence-loss-mode ce_hard --confidence-loss-weight "${CONFIDENCE_LOSS_WEIGHT:-1}" --confidence-pos-weight 32
  --confidence-ce-weights 1 4 8 16 32
  --confidence-cumulative-weight "${CONFIDENCE_CUMULATIVE_WEIGHT:-0}"
  --confidence-score "${CONFIDENCE_SCORE:-ordinal_expectation}"
  --no-use-ordinal-expectation --no-debug-ordinal-expectation
  --nms-radius "${NMS_RADIUS:-1}" --center-refinement "${CENTER_REFINEMENT:-integer}" --center-refinement-radius "${CENTER_REFINEMENT_RADIUS:-1}"
  --match-radius 3 --center-tolerance-arcsec 0.5 --pixel-scale-arcsec 0.168
  --no-detection-linking --ignore-mask-during-detection
  --shape-loss-weight 0.5 --shape-loss-mode source_center --shape-center-size 3
  --shape-geometry-loss log_spd --shape-angle-weight 4
  --small-shape-loss-weight 0 --small-shape-area-min 20 --small-shape-area-tau 5
  --small-shape-ordinal-threshold 2 --small-shape-scope ignore
  --ellipse-sigma 1 --core-radius 2 --shape-source kron --source-filter nchild0
  --noncoadd-snr-filter --noncoadd-snr-ignore-thresh 2 --noncoadd-snr-center-only-thresh 3
  --noncoadd-snr-ap-radius 6 --noncoadd-snr-annulus-r-in 10
  --noncoadd-snr-annulus-r-out 15 --noncoadd-snr-annulus-exclude-radius 6
  --mask-loss-weight "${MASK_LOSS_WEIGHT:-5}" --mask-loss-warmup-epochs "${MASK_WARMUP_EPOCHS:-3}"
  --mask-loss-interval 1 --mask-loss-interval-scale
  --mask-centroid-weight "${MASK_CENTROID_WEIGHT:-0.03}" --mask-outside-weight 1
  --mask-moment-weight "${MASK_MOMENT_WEIGHT:-0.3}"
  --mask-moment-match-radius "${MASK_MOMENT_MATCH_RADIUS:-3}"
  --mask-hsc-area-ratio-lower 0.25 --mask-hsc-area-ratio-upper 2
  --mask-min-area-weight 1 --mask-max-area-weight 0.1
  --mask-pred-iou-weight "${MASK_PRED_IOU_WEIGHT:-0.2}" --mask-stability-weight 0
  --mask-unmatched-prompt-weight 0.2 --center-only-shape-factor 0.2 --mask-pred-iou-thresh 0.8
  --mask-stability-score-thresh 0.95 --mask-stability-score-offset 1 --mask-stability-temperature 10
  --mask-prompt-gt-epochs "${MASK_GT_EPOCHS:-10}" --mask-prompt-pred-epoch "${MASK_PRED_EPOCH:-${MASK_PRED_EPOCHS:-30}}"
  --mask-selection "${MASK_SELECTION:-pred_iou}"
  --mask-max-gt-per-sample 128 --mask-max-pred-per-sample 128
  --mask-prompt-chunk-size "${MASK_PROMPT_CHUNK_SIZE:-256}"
  # 0930 supervision weights; candidate selection now defaults to pred_iou.
  # Train/val still mix prompts by epoch; unfilled quotas are not backfilled.
  # mask_gt/pred are mixed-loss contributions; *_mean_* are group diagnostics.
  --mask-supervision-weight "${MASK_SUPERVISION_WEIGHT:-1}" --mask-bce-weight "${MASK_BCE_WEIGHT:-2}" --mask-dice-weight "${MASK_DICE_WEIGHT:-2}"
  --mask-outside-kron-scale 1.5 --mask-area-ratio-lower 0.05 --mask-area-ratio-upper 2
  --mask-min-area-px 6 --mask-max-area-ratio 0.8 
  --ddp-static-graph off --ddp-timeout-minutes 60
  --wandb-project Astro_CELLECT2D_SAM --wandb-log-interval 10
  --wandb-run-name "$WANDB_RUN_NAME"
  --wandb-mode "${WANDB_MODE:-online}")
if [[ -n ${DDP_PROGRESS_STEP_MODE:-} ]]; then common+=(--ddp-progress-step-mode "$DDP_PROGRESS_STEP_MODE"); fi
if [[ -n ${CONFIDENCE_THRESHOLD:-} ]]; then common+=(--confidence-threshold "$CONFIDENCE_THRESHOLD"); fi
if [[ -n "$HSC_ROOT" ]]; then common+=(--hsc-zarr-root "$HSC_ROOT"); fi
case "${INCLUDE_GRID_GAP_TILES:-0}" in
  0) common+=(--no-include-grid-gap-tiles) ;;
  1) common+=(--include-grid-gap-tiles) ;;
  *) echo 'INCLUDE_GRID_GAP_TILES must be 0 or 1' >&2; exit 2 ;;
esac
if [[ -n "$SPACE_ROOT" ]]; then common+=(--space-zarr-root "$SPACE_ROOT"); fi
case "${SAM_COMPILE:-1}" in
  1|on|true) common+=(--sam-compile) ;;
  0|off|false) common+=(--no-sam-compile) ;;
  *) echo 'SAM_COMPILE must be 1/0, on/off, or true/false' >&2; exit 1 ;;
esac
if [[ -n ${PROPOSAL_MODE:-} ]]; then
  common+=(--proposal-mode "$PROPOSAL_MODE")
  if [[ "$PROPOSAL_MODE" == heatmap ]]; then
    common+=(--heatmap-loss "${HEATMAP_LOSS:-soft_bce}"
      --heatmap-sigma-mode "${HEATMAP_SIGMA_MODE:-fixed}" --heatmap-sigma "${HEATMAP_SIGMA:-1.5}"
      --heatmap-sigma-min "${HEATMAP_SIGMA_MIN:-0.6666666666666666}"
      --heatmap-sigma-max "${HEATMAP_SIGMA_MAX:-2.6666666666666665}"
      --heatmap-boundary-tolerance "${HEATMAP_BOUNDARY_TOLERANCE:-0.05}"
      --heatmap-psf-ee-root "${HEATMAP_PSF_EE_ROOT:-}"
      --offset-center-size 5 --offset-loss-weight "${OFFSET_LOSS_WEIGHT:-1}"
      --shape-center-size 3)
  fi
fi
# Independent of proposal mode. An omitted switch preserves checkpoint inference.
# IMAGE_FUSION takes precedence over the earlier heatmap-specific alias.
image_fusion=${IMAGE_FUSION:-${HEATMAP_IMAGE_FUSION:-}}
if [[ -n "$image_fusion" ]]; then
  case "$image_fusion" in
    1|on|true) common+=(--image-fusion) ;;
    0|off|false) common+=(--no-image-fusion) ;;
    *) echo 'IMAGE_FUSION must be 1/0, on/off, or true/false' >&2; exit 1 ;;
  esac
fi
case "${ADAM_STATE_LOG:-0}" in
  1|on|true) common+=(--adam-state-log --adam-state-log-interval "${ADAM_STATE_LOG_INTERVAL:-100}") ;;
  0|off|false) ;;
  *) echo 'ADAM_STATE_LOG must be 1/0, on/off, or true/false' >&2; exit 1 ;;
esac
case "${SAVE_OPTIMIZER_STATE:-auto}" in
  1|on|true) common+=(--save-optimizer-state) ;;
  0|off|false) common+=(--no-save-optimizer-state) ;;
  auto) ;;
  *) echo 'SAVE_OPTIMIZER_STATE must be 1/0, on/off, true/false, or auto' >&2; exit 1 ;;
esac
if [[ -n ${RESUME:-} ]]; then common+=(--resume "$RESUME"); fi
if [[ -n ${PREDICTION_TRACE_SCRIPT:-} ]]; then
  common+=(--prediction-trace-script "$PREDICTION_TRACE_SCRIPT"
    --prediction-trace-probes "${PREDICTION_TRACE_PROBES:?Set PREDICTION_TRACE_PROBES}"
    --prediction-trace-start-step "${PREDICTION_TRACE_START_STEP:-1}"
    --prediction-trace-interval "${PREDICTION_TRACE_INTERVAL:-1}")
  read -r -a trace_epochs <<< "${PREDICTION_TRACE_EPOCHS:-1 6 15 21 30}"
  common+=(--prediction-trace-epochs "${trace_epochs[@]}")
  if [[ -n ${PREDICTION_TRACE_END_STEP:-} ]]; then common+=(--prediction-trace-end-step "$PREDICTION_TRACE_END_STEP"); fi
  if [[ -n ${PREDICTION_TRACE_OUTPUT:-} ]]; then common+=(--prediction-trace-output "$PREDICTION_TRACE_OUTPUT"); fi
fi
if [[ ${GRADIENT_DEBUG:-0} == 1 || -n ${GRADIENT_DEBUG_PROBES:-} ]]; then
  common+=(--gradient-debug
    --gradient-debug-interval "${GRADIENT_DEBUG_INTERVAL:-500}"
    --gradient-debug-samples-per-dataset "${GRADIENT_DEBUG_SAMPLES:-2}"
    --gradient-debug-batch-size "${GRADIENT_DEBUG_BATCH_SIZE:-1}")
  if [[ -n ${GRADIENT_DEBUG_PROBES:-} ]]; then
    common+=(--gradient-debug-probes "$GRADIENT_DEBUG_PROBES")
  fi
fi
# Keep old runs unchanged unless explicitly enabled. A new PromptIR checkpoint
# is auto-detected when PROMPT_IR is unset; PROMPT_IR=0 explicitly disables it.
if [[ -n ${PROMPT_IR:-} ]]; then
  case "$PROMPT_IR" in
    1) common+=(--sam-prompt-ir) ;;
    0) common+=(--no-sam-prompt-ir) ;;
    *) echo 'PROMPT_IR must be 0 or 1' >&2; exit 1 ;;
  esac
fi
if [[ -n ${PROMPT_IR_STAGES:-} ]]; then
  read -r -a prompt_ir_stages <<< "$PROMPT_IR_STAGES"
  common+=(--sam-prompt-ir-stages "${prompt_ir_stages[@]}")
fi
if [[ -n ${PROMPT_IR_LR:-} ]]; then common+=(--sam-prompt-ir-lr "$PROMPT_IR_LR"); fi
if [[ -n ${PROMPT_IR_COMPONENTS:-} ]]; then common+=(--sam-prompt-ir-components "$PROMPT_IR_COMPONENTS"); fi
if [[ -n ${PROMPT_IR_DIM:-} ]]; then common+=(--sam-prompt-ir-dim "$PROMPT_IR_DIM"); fi
if [[ -n ${PROMPT_IR_SIZE:-} ]]; then common+=(--sam-prompt-ir-size "$PROMPT_IR_SIZE"); fi
if [[ -n ${PROMPT_IR_SCALE:-} ]]; then common+=(--sam-prompt-ir-scale "$PROMPT_IR_SCALE"); fi
if [[ -n ${PROMPT_IR_IMAGE_CONDITIONING:-} ]]; then
  case "$PROMPT_IR_IMAGE_CONDITIONING" in
    1) common+=(--sam-prompt-ir-image-conditioning) ;;
    0) common+=(--no-sam-prompt-ir-image-conditioning) ;;
    *) echo 'PROMPT_IR_IMAGE_CONDITIONING must be 0 or 1' >&2; exit 1 ;;
  esac
fi
if [[ -n ${PROMPT_IR_IMAGE_CHANNELS:-} ]]; then common+=(--sam-prompt-ir-image-channels "$PROMPT_IR_IMAGE_CHANNELS"); fi
if [[ -n ${DDP_FIND_UNUSED:-} ]]; then
  case "$DDP_FIND_UNUSED" in
    1|on) common+=(--ddp-find-unused-parameters) ;;
    0|off) common+=(--no-ddp-find-unused-parameters) ;;
    auto) ;;
    *) echo 'DDP_FIND_UNUSED must be auto, on/off, or 1/0' >&2; exit 1 ;;
  esac
fi
if [[ "$MODE" == train ]]; then
  common+=(--train-patches-file "$TRAIN_FILE" --val-patches-file "$VAL_FILE"
    --out-dir "$OUT" --checkpoint-dir "$CKPT_OUT" --epochs "${EPOCHS:-60}"
    --detect-every "${DETECT_EVERY:-3}" --ckpt-interval "${CKPT_INTERVAL:-2}")
  if [[ -n ${KEEP_EPOCH_CHECKPOINTS:-} ]]; then
    read -r -a keep_epochs <<< "$KEEP_EPOCH_CHECKPOINTS"
    for keep_epoch in "${keep_epochs[@]}"; do common+=(--keep-epoch-checkpoint "$keep_epoch"); done
  fi
elif [[ "$MODE" == eval ]]; then
  common+=(--eval-patches-file "$VAL_FILE" --out-dir "$OUT/eval"
    --checkpoint "${CHECKPOINT:-$CKPT_OUT/best.pt}")
else
  echo 'MODE must be train or eval' >&2; exit 1
fi
launcher=("$PYTHON")
if [[ -n ${FIXED_VAL_PROBES:-} ]]; then common+=(--fixed-val-probes "$FIXED_VAL_PROBES"); fi
if [[ -n ${FIXED_VAL_MAX_MASKS:-} ]]; then common+=(--fixed-val-max-masks "$FIXED_VAL_MAX_MASKS"); fi
if [[ -n ${FIXED_VAL_THRESHOLDS:-} ]]; then
  read -r -a fixed_probe_thresholds <<< "$FIXED_VAL_THRESHOLDS"
  common+=(--fixed-val-thresholds "${fixed_probe_thresholds[@]}")
fi
if (( NPROC > 1 )); then
  launcher+=(-m torch.distributed.run --standalone --nproc_per_node "$NPROC")
fi
command=("${launcher[@]}" astro_train_eval.py "${common[@]}" "$@")
if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf '%q ' "${command[@]}"; printf '\n'
  exit 0
fi
exec "${command[@]}"
