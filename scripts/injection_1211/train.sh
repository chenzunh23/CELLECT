#!/usr/bin/env bash
set -euo pipefail
family=${1:?Usage: train.sh space or hsc}
shift
data=${DATA_ROOT:?Set DATA_ROOT to the output directory of build_variants.py}
export PYTHON=${PYTHON:-$HOME/miniconda3/envs/cellect/bin/python}
export ROOT="$data/zarr" TRAIN_FILE="$data/splits/${family}_train.txt" VAL_FILE="$data/splits/${family}_val.txt"
export MODE=${MODE:-train}
export FIXED_VAL_THRESHOLDS=${FIXED_VAL_THRESHOLDS:-"1.5 2 2.5"}
export FIXED_VAL_MAX_MASKS=${FIXED_VAL_MAX_MASKS:-16}
unset HSC_ROOT SPACE_ROOT WANDB_RUN_ID WANDB_RESUME
if [[ "$MODE" == train ]]; then unset CHECKPOINT; fi
case "$family" in
  space) export SPACE_ROOT="$ROOT" CUDA_VISIBLE_DEVICES="${SPACE_GPUS:-0,1}" MASK_CENTROID_WEIGHT=0.4 MASK_MOMENT_WEIGHT=0.3 ;;
  hsc) export HSC_ROOT="$ROOT" CUDA_VISIBLE_DEVICES="${HSC_GPUS:-2,3}" MASK_CENTROID_WEIGHT=0.1 MASK_MOMENT_WEIGHT=1.0 ;;
  *) echo "Expected space or hsc" >&2; exit 2 ;;
esac
manifest="$data/variants_manifest.json"
train_args=()
case "$MODE" in
  train)
    [[ -s "$manifest" ]] || { echo "Missing completed injection manifest $manifest" >&2; exit 1; }
    train_args=(--train-injection-variants "$manifest")
    ;;
  eval) : "${CHECKPOINT:?Set CHECKPOINT to the model to evaluate}" ;;
  *) echo "Expected MODE=train or eval" >&2; exit 2 ;;
esac
run=${RUN_NAME:-${family}_vit_b_fusion_injection_$(basename -- "$data")}
export METRICS_OUT="${METRICS_OUT:-$data/training/$run}"
export OUT="$METRICS_OUT" CKPT_OUT="${CKPT_OUT:-${CKPT_ROOT:-/data/czh23/ckpts}/$run}"
export WANDB_RUN_NAME="$run" WANDB_MODE="${WANDB_MODE:-online}"
export NPROC=${NPROC:-2} SAM_MODEL_TYPE=vit_b SAM_INIT=pretrained SAM_WARMUP_RATIO=0
export SAM_CKPT="${SAM_CKPT:-$HOME/sam_ckpts/sam_vit_b_01ec64.pth}" SAM_LR_SCHEDULE="${SAM_LR_SCHEDULE:-hold_cosine_iter}"
export SAM_LR_HOLD_EPOCHS=${SAM_LR_HOLD_EPOCHS:-5} SAM_LR_FLOOR_EPOCH=${SAM_LR_FLOOR_EPOCH:-25} SAM_LR_FLOOR_RATIO=0.3333333333333333
export PROPOSAL_MODE=ordinal IMAGE_FUSION=1 CONFIDENCE_CUMULATIVE_WEIGHT=0.25 PROMPT_IR=0
export CONFIDENCE_SCORE=ordinal_expectation CONFIDENCE_THRESHOLD=2 NMS_RADIUS=1
export LR=0.0000707 ENCODER_LR=0.00001414 EPOCHS=${EPOCHS:-30} BATCH_SIZE=${BATCH_SIZE:-20} WORKERS=4 SEED=7
export SAM_COMPILE=1 CELLECT_FUSED_NATIVE_MOMENT=1
export MASK_GT_EPOCHS=${MASK_GT_EPOCHS:-$EPOCHS} MASK_PRED_EPOCH=${MASK_PRED_EPOCH:-$EPOCHS} MASK_WARMUP_EPOCHS=${MASK_WARMUP_EPOCHS:-2} MASK_BCE_WEIGHT=1 MASK_DICE_WEIGHT=2
export SAVE_OPTIMIZER_STATE=1 ADAM_STATE_LOG=1 CKPT_INTERVAL=${CKPT_INTERVAL:-1} DETECT_EVERY=${DETECT_EVERY:-1}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
val_root=${VAL_INJECTION_ROOT:-$(dirname -- "$data")/validation}
val_manifest=${VAL_INJECTION_MANIFEST:-$val_root/${family}_val_variants.json}
default_records="$val_root/${family}_val_injected.txt"
if [[ -f "$val_root/${family}_val_versions.tsv" ]]; then
  default_records="$val_root/${family}_val_versions.tsv"
  if [[ "$MODE" == eval ]]; then VAL_SELECTED_ONLY=${VAL_SELECTED_ONLY:-1}; fi
fi
val_records=${VAL_INJECTED_RECORDS:-$default_records}
val_args=(--val-injected-records "$val_records")
[[ -s "$val_records" ]] || { echo "Missing validation selection $val_records" >&2; exit 1; }
if [[ -s "$val_manifest" ]]; then
  val_args+=(--val-injection-variants "$val_manifest")
elif [[ ${VAL_INJECTION_VERSION:-} != base ]]; then
  echo "Missing fixed validation manifest $val_manifest" >&2; exit 1
fi
if [[ -n ${VAL_INJECTION_VERSION:-} ]]; then val_args+=(--val-injection-version "$VAL_INJECTION_VERSION"); fi
if [[ ${VAL_SELECTED_ONLY:-0} == 1 ]]; then val_args+=(--val-selected-only); fi
profile="${XDG_CONFIG_HOME:-$HOME/.config}/cellect/wandb-runs/$run"
if [[ $MODE == train && -f $profile ]]; then
  read -r WANDB_BASE_URL WANDB_ENTITY WANDB_RUN_ID < "$profile"
  [[ $WANDB_BASE_URL == https://* && -n $WANDB_ENTITY && $WANDB_RUN_ID =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
  export WANDB_BASE_URL WANDB_ENTITY WANDB_RUN_ID WANDB_MODE=online WANDB_RESUME=allow
  for arg in "$@"; do
    if [[ $arg == --resume || $arg == --resume=* ]]; then export WANDB_RESUME=must; fi
  done
fi
exec bash "${CELLECT_ROOT:-$(cd "$here/../.." && pwd)}/scripts/train_mixed_zarr.sh" "${train_args[@]}" "${val_args[@]}" "$@"
