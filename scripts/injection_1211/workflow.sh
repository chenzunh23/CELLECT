# Shared setup for the producer and the space-training watcher.
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export CELLECT_ROOT=${CELLECT_ROOT:-$(cd "$here/../.." && pwd)}
export PYTHON=${PYTHON:-"$HOME/miniconda3/envs/cellect/bin/python"}
export WANDB_MODE=${WANDB_MODE:-offline} LOG_DIR=${LOG_DIR:-"$CELLECT_ROOT/output/debug_logs"}
remote_root=${REMOTE_ROOT:-/data_500T_SSD/czh23/injection_training_1211}
run_id=${1:-}
if [[ ! $run_id =~ ^[[:alnum:]][[:alnum:]_.-]*$ || ! $remote_root =~ ^/[[:alnum:]_./-]+$ ]]; then
    echo "Expected a run ID starting with a letter or digit and an absolute REMOTE_ROOT without spaces." >&2
    exit 2
fi
release="$remote_root/$run_id"

train_family() {
    local family=$1 marker=$2 name="${1}_${run_id}"
    if [[ -f $marker ]]; then echo "$name already completed"; return; fi
    local ckpts="$CKPT_ROOT/$name"
    local -a resume=() saved=()
    shopt -s nullglob
    saved=("$ckpts"/epoch_[0-9][0-9][0-9][0-9].pt)
    if [[ -n ${RESUME_CKPT:-} ]]; then
        resume=(--resume "$RESUME_CKPT")
    elif [[ -f $ckpts/last.pt && ( ${#saved[@]} == 0 || $ckpts/last.pt -nt ${saved[-1]} ) ]]; then
        resume=(--resume "$ckpts/last.pt")
    elif (( ${#saved[@]} )); then
        resume=(--resume "${saved[-1]}")
    fi
    echo "Starting $name ${resume[*]}"
    MODE=train RUN_NAME="$name" CKPT_OUT="$ckpts" bash "$here/train.sh" "$family" "${resume[@]}"
    date -Is > "$marker.tmp"
    mv -- "$marker.tmp" "$marker"
}
