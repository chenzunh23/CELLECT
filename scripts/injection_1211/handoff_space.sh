#!/usr/bin/env bash
# Run the receiver on Rubin and the sender on the training host, using the same release and deadline.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/workflow.sh"
role=${2:?Expected sender or receiver}
deadline=${3:?Expected earliest handoff as Unix time}
[[ $deadline =~ ^[0-9]+$ ]] || exit 2
family=${4:-space}
case "$family" in
    space) ;;
    hsc) release="$release/hsc" ;;
    *) echo "Expected space or hsc" >&2; exit 2 ;;
esac
name=${family}_${run_id}
poll=${POLL_SECONDS:-60}
signal_dir="$release/handoff_$deadline"
remote_ckpts="/data_500T_SSD/czh23/ckpts/$name"

gpus_free() {
    local indices processes gpu info uuid used
    IFS=, read -ra indices <<< "$gpu_pair"
    processes=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
    for gpu in "${indices[@]}"; do
        info=$(nvidia-smi -i "$gpu" --query-gpu=uuid,memory.used --format=csv,noheader,nounits) || return 1
        IFS=, read -r uuid used <<< "$info"
        [[ $used =~ ^[[:space:]]*[0-9]+$ ]] && (( used <= 256 )) || return 1
        if grep -Fxq "$uuid" <<< "$processes"; then return 1; fi
    done
}

wait_idle_minute() {
    local start=-1
    while true; do
        if gpus_free; then
            if (( start < 0 )); then start=$SECONDS; fi
            if (( SECONDS - start >= 60 )); then return; fi
        else
            start=-1
        fi
        sleep 5
    done
}

if [[ $role == receiver ]]; then
    mkdir -p "$signal_dir"
    exec 9>"$release/watcher.lock"
    flock -x 9
    [[ ! -f $release/$family.done ]] || exit 0
    export SPACE_GPUS=${SPACE_GPUS:-4,5} HSC_GPUS=${HSC_GPUS:-6,7} CKPT_ROOT=/data_500T_SSD/czh23/ckpts
    gpu_pair=$SPACE_GPUS
    if [[ $family == hsc ]]; then
        gpu_pair=$HSC_GPUS
        export FIXED_VAL_PROBES="$HOME/analysis/2026-11/2026-11-27/prediction_dynamics/inputs/hsc.json"
    fi
    echo "$(date -Is) Waiting for $family data and 60 s of idle GPUs $gpu_pair (maximum 256 MiB each)"
    until [[ -d $release/ready ]]; do sleep "$poll"; done
    "$PYTHON" "$here/space_bundle.py" activate --family "$family" --run-id "$run_id" --ready "$release/ready"
    export DATA_ROOT="$release/ready/train_data" VAL_INJECTION_ROOT="$release/ready/validation"
    export SAM_CKPT="$release/ready/sam_vit_b.pth"
    mkdir -p "$remote_ckpts" "$DATA_ROOT/training/$name"
    until (( $(date +%s) >= deadline )); do sleep "$poll"; done
    wait_idle_minute
    date -Is > "$signal_dir/available"
    until [[ -s $signal_dir/checkpoint.sha256 ]]; do sleep "$poll"; done
    read -r digest filename < "$signal_dir/checkpoint.sha256"
    [[ $filename =~ ^epoch_([0-9]{4})\.pt$ ]] || exit 1
    epoch=$((10#${BASH_REMATCH[1]}))
    (cd "$remote_ckpts" && sha256sum --check "$signal_dir/checkpoint.sha256")
    if (( epoch == ${EPOCHS:-30} )); then date -Is > "$release/$family.done"; exit 0; fi
    export RESUME_CKPT="$remote_ckpts/$filename"
    shopt -s nullglob
    saved=("$remote_ckpts"/epoch_[0-9][0-9][0-9][0-9].pt)
    if [[ ${saved[-1]} > $RESUME_CKPT ]]; then RESUME_CKPT=${saved[-1]}; fi
    wait_idle_minute
    train_family "$family" "$release/$family.done"
    exit
fi
[[ $role == sender ]] || exit 2
build=${BUILD_ROOT:-/data/czh23/analysis/2026-12/2026-12-11}
state="$build/.workflow/$run_id"
work="$state/${family}_handoff_$deadline"
mkdir -p "$work"
exec 9>"$state/local_${family}_training.lock"
flock -n 9 || { echo 'Another local space trainer is active'; exit 1; }
export DATA_ROOT="$build/halo_single_v2_$family" VAL_INJECTION_ROOT="$build/survey_validation_space"
export FIXED_VAL_PROBES=${FIXED_VAL_PROBES:-/data/czh23/analysis/2026-12/2026-12-10/fixed_val_probes_1210/sky.json}
export SPACE_GPUS=${SPACE_GPUS:-0,1} RUN_NAME="$name" CKPT_OUT="/data/czh23/ckpts/$name"
export CELLECT_STOP_AFTER_EPOCH_FILE="$work/stop"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
host=${REMOTE_HOST:-czh23@166.111.74.106}
opts=(-i "${SSH_KEY:-$HOME/.ssh/id_rsa5}" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3)
printf -v rshell ' %q' ssh "${opts[@]}"
until [[ -f $state/space.generated ]]; do echo "$(date -Is) Waiting for completed sky validation"; sleep "$poll"; done
shopt -s nullglob
if [[ ! -f $work/local.complete ]]; then
    checkpoints=("$CKPT_OUT"/epoch_[0-9][0-9][0-9][0-9].pt)
    args=()
    if (( ${#checkpoints[@]} )); then args=(--resume "${checkpoints[-1]}"); fi
    if [[ $family == hsc ]]; then
        until ssh "${opts[@]}" "$host" "test -f '$signal_dir/available'"; do sleep "$poll"; done
        if [[ ! -f $work/hsc.stopped && ! -f $state/hsc.done ]]; then
            "$PYTHON" "$here/finish_local_epoch.py" "$CKPT_OUT"
            touch "$work/hsc.stopped"
        fi
    elif [[ ! -f $CELLECT_STOP_AFTER_EPOCH_FILE || ${#checkpoints[@]} == 0 ]]; then
        bash "$here/train.sh" space "${args[@]}" &
        trainer=$!
        while kill -0 "$trainer" 2>/dev/null; do
            if (( $(date +%s) >= deadline )) && ssh "${opts[@]}" "$host" "test -f '$signal_dir/available'"; then
                touch "$CELLECT_STOP_AFTER_EPOCH_FILE"
                break
            fi
            sleep "$poll"
        done
        wait "$trainer"
    fi
    checkpoints=("$CKPT_OUT"/epoch_[0-9][0-9][0-9][0-9].pt)
    (( ${#checkpoints[@]} )) || { echo 'No completed epoch checkpoint'; exit 1; }
    basename -- "${checkpoints[-1]}" > "$work/local.complete"
fi
filename=$(cat "$work/local.complete")
if [[ $family == hsc && ! -f $work/wandb.synced ]]; then
    # The old periodic uploader must finish before Rubin can append to this run.
    if tmux has-session -t "=${HSC_SYNC_SESSION:-halo1211-hsc-wandb}" 2>/dev/null; then
        tmux kill-session -t "=${HSC_SYNC_SESSION:-halo1211-hsc-wandb}"
    fi
    offline=("$DATA_ROOT/training/$name"/wandb/offline-run-*)
    (( ${#offline[@]} == 1 )) || { echo "Expected one HSC offline run" >&2; exit 1; }
    read -r WANDB_BASE_URL entity id < "${XDG_CONFIG_HOME:-$HOME/.config}/cellect/wandb-runs/$name"
    [[ ${offline[0]} == *-"$id" ]] || exit 1
    export WANDB_BASE_URL
    until "${PYTHON%/*}/wandb" sync --include-synced --entity "$entity" --project Astro_CELLECT2D_SAM "${offline[0]}"; do sleep "$poll"; done
    touch "$work/wandb.synced"
fi
until (( $(date +%s) >= deadline )) && ssh "${opts[@]}" "$host" "test -f '$signal_dir/available'"; do sleep "$poll"; done
(cd "$CKPT_OUT" && sha256sum "$filename") > "$work/checkpoint.sha256"
transfer() {
    local -a files=("$CKPT_OUT/$filename")
    [[ ! -f $CKPT_OUT/best.pt ]] || files+=("$CKPT_OUT/best.pt")
    rsync -rt --partial-dir=.rsync-partial -e "$rshell" "${files[@]}" "$host:$remote_ckpts/" || return 1
    local metrics="$DATA_ROOT/training/$name"
    rsync -rt --include='/fixed_probes/***' --include='/adam_state/***' --include='/*metrics*.json' --exclude='*' \
        -e "$rshell" "$metrics/" "$host:$release/ready/train_data/training/$name/" || return 1
    rsync -t -e "$rshell" "$work/checkpoint.sha256" "$host:$signal_dir/checkpoint.pending" || return 1
    ssh "${opts[@]}" "$host" "cd '$remote_ckpts' && sha256sum -c '$signal_dir/checkpoint.pending' && mv '$signal_dir/checkpoint.pending' '$signal_dir/checkpoint.sha256'"
}
until transfer; do echo "$(date -Is) Transfer interrupted, retrying"; sleep "$poll"; done
echo "$(date -Is) Published $filename to Rubin"
