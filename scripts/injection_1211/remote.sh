#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help || $# != 1 ]]; then
    echo "Usage: bash remote.sh RUN_ID   (POLL_SECONDS=60 by default)"
    exit "$(( $# != 1 ))"
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/workflow.sh"
poll=${POLL_SECONDS:-60}
[[ $poll =~ ^[1-9][0-9]*$ && ${DRY_RUN:-0} == 0 ]] || { echo "Expected positive POLL_SECONDS and DRY_RUN=0" >&2; exit 2; }
mkdir -p -- "$release"
exec 9>"$release/watcher.lock"
flock -n 9 || { echo "Watcher or trainer already running for $run_id" >&2; exit 1; }
[[ ! -f "$release/space.done" ]] || { echo "Space training already completed for $run_id"; exit 0; }
while [[ ! -d "$release/ready" ]]; do
    if [[ -d "$release/incoming" ]]; then
        echo "$(date -Is) Waiting for successful rsync and publication ($run_id)"
    else
        echo "$(date -Is) Waiting for sender ($run_id)"
    fi
    sleep "$poll"
done
"$PYTHON" "$here/space_bundle.py" activate --run-id "$run_id" --ready "$release/ready"
export DATA_ROOT="$release/ready/train_data" VAL_INJECTION_ROOT="$release/ready/validation"
export SAM_CKPT="$release/ready/sam_vit_b.pth"
export CKPT_ROOT=${CKPT_ROOT:-/data_500T_SSD/czh23/ckpts}
train_family space "$release/space.done"
