#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help || $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: bash local.sh RUN_ID [all|hsc|space|send-space|send-hsc]   (same ID on remote)"
    exit "$(( $# < 1 || $# > 2 ))"
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/workflow.sh"
stage=${2:-all}
case "$stage" in all|space|hsc|send-space|send-hsc) ;; *) echo "Unknown stage $stage" >&2; exit 2 ;; esac
[[ ${DRY_RUN:-0} == 0 ]] || { echo "DRY_RUN is not a workflow mode; use --help." >&2; exit 2; }
build_root=${BUILD_ROOT:-/data/czh23/analysis/2026-12/2026-12-11}
builders=${INJECTION_TOOLS:-"$HOME/analysis/2026-12/2026-12-10/reproducible_injection"}
state="$build_root/.workflow/$run_id"
mkdir -p -- "$state"
export CKPT_ROOT=${CKPT_ROOT:-/data/czh23/ckpts}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
host=${REMOTE_HOST:-czh23@166.111.74.106}
ssh_opts=(-i "${SSH_KEY:-$HOME/.ssh/id_rsa5}" -o IdentitiesOnly=yes -o BatchMode=yes -o ConnectTimeout=30
          -o ServerAliveInterval=60 -o ServerAliveCountMax=5)
printf -v rsync_ssh ' %q' ssh "${ssh_opts[@]}"

generate() (
    # Both branches can run, with at most one pool of build workers at a time.
    flock -x 8
    if [[ -f "$state/$1.generated" && -s "$DATA_ROOT/variants_manifest.json" &&
          -s "$VAL_INJECTION_ROOT/${1}_val_variants.json" && -s "$VAL_INJECTION_ROOT/${1}_val_injected.txt" ]]; then
        echo "Reusing completed $1 build for $run_id"
        return
    fi
    "$PYTHON" "$builders/build_variants.py" --out "$DATA_ROOT" --family "$1" --round 0 --workers "${BUILD_WORKERS:-32}"
    if [[ $1 == space ]]; then
        "$PYTHON" "$builders/build_validation_survey.py" --out "$VAL_INJECTION_ROOT" --workers "${VAL_WORKERS:-16}"
    else
        "$PYTHON" "$builders/build_selected_views.py" --family hsc --out "$VAL_INJECTION_ROOT" --workers "${VAL_WORKERS:-16}"
    fi
    test -s "$VAL_INJECTION_ROOT/${1}_val_variants.json"
    test -s "$VAL_INJECTION_ROOT/${1}_val_injected.txt"
    touch "$state/$1.generated"
) 8>"$build_root/.injection_build.lock"

send_data() {
    local family=$1
    local receipt="$state/bundle.json" list="$state/files.list0" digest status
    "$PYTHON" "$here/space_bundle.py" prepare --family "$family" --run-id "$run_id" --data "$DATA_ROOT" \
        --validation "$VAL_INJECTION_ROOT" --weight "${SAM_CKPT:-$HOME/sam_ckpts/sam_vit_b_01ec64.pth}" \
        --inventory "$list" --receipt "$receipt"
    digest=$(sha256sum "$receipt"); digest=${digest%% *}
    status=$(ssh "${ssh_opts[@]}" "$host" "mkdir -p '$release' && if test -d '$release/ready'; then sha256sum '$release/ready/bundle.json'; else mkdir -p '$release/incoming/files' && echo pending; fi")
    if [[ $status != pending ]]; then
        [[ ${status%% *} == "$digest" ]] || { echo "Run ID already published with a different package; use a new ID." >&2; return 1; }
        echo "$family package $run_id already delivered"; return
    fi
    # Pin the inventory before the first byte, including across interrupted sends.
    ssh "${ssh_opts[@]}" "$host" "cd '$release' && if test -s inventory.sha256; then grep -Fxq '$digest' inventory.sha256; else echo '$digest' > inventory.tmp && mv inventory.tmp inventory.sha256; fi" || {
        echo "Could not confirm this run's inventory on the receiver. Reuse the same inputs when retrying." >&2; return 1;
    }
    echo "Transferring $run_id to $host:$release/incoming"
    rsync -rlt --omit-dir-times --from0 --files-from="$list" --partial-dir=.rsync-partial --info=progress2,stats1 \
        -e "$rsync_ssh" / "$host:$release/incoming/files/"
    rsync -t -e "$rsync_ssh" "$receipt" "$host:$release/incoming/bundle.json"
    ssh "${ssh_opts[@]}" "$host" "cd '$release' && test ! -e ready && test \"\$(sha256sum incoming/bundle.json | cut -d' ' -f1)\" = '$digest' && mv -T incoming ready"
    echo "$family package ready: $host:$release/ready"
}

branch() (
    local family=$1
    exec 9>"$state/$family.lock"
    flock -n 9 || { echo "$family pipeline already running for $run_id" >&2; exit 1; }
    export DATA_ROOT="$build_root/halo_single_v2_$family"
    if [[ $family == hsc ]]; then
        [[ ! -f "$state/hsc.done" ]] || { echo "HSC training already completed"; exit 0; }
        export VAL_INJECTION_ROOT="$build_root/selected_views_halo_single_v2"
        export FIXED_VAL_PROBES=${FIXED_VAL_PROBES:-"$HOME/analysis/2026-11/2026-11-27/prediction_dynamics/inputs/hsc.json"}
        generate hsc
        train_family hsc "$state/hsc.done"
    else
        export VAL_INJECTION_ROOT="$build_root/survey_validation_space"
        generate space
        send_data space
    fi
)
if [[ $stage == send-space ]]; then
    # The existing producer owns this lock through validation and the initial rsync.
    # Take over the transfer only if the producer did not publish the package.
    exec 9>"$state/space.lock"
    flock -x 9
    [[ -f "$state/space.generated" ]] || { echo 'Sky build did not complete' >&2; exit 1; }
    export DATA_ROOT="$build_root/halo_single_v2_space" VAL_INJECTION_ROOT="$build_root/survey_validation_space"
    while true; do
        if ssh "${ssh_opts[@]}" "$host" "test -d '$release/ready'"; then exit 0; fi
        set +e
        (set -e; send_data space)
        rc=$?
        set -e
        [[ $rc != 0 ]] || exit 0
        sleep 60
    done
fi
if [[ $stage == send-hsc ]]; then
    until [[ -f $state/space.generated && -f $state/hsc.generated ]]; do sleep 15; done
    state="$state/hsc-transfer"
    release="$release/hsc"
    mkdir -p "$state"
    exec 9>"$state/send.lock"
    flock -n 9 || { echo "Another HSC transfer is running"; exit 1; }
    export DATA_ROOT="$build_root/halo_single_v2_hsc" VAL_INJECTION_ROOT="$build_root/selected_views_halo_single_v2"
    while true; do
        set +e
        (set -e; send_data hsc)
        rc=$?
        set -e
        [[ $rc != 0 ]] || break
        # An incomplete transfer can reuse rsync partial files.
        echo "HSC transfer failed; retrying in 60 seconds" >&2
        sleep 60
    done
    exit 0
fi
if [[ $stage != all ]]; then branch "$stage"; exit; fi
# A transfer failure leaves the independent HSC training running, and vice versa.
branch hsc & hsc_pid=$!
branch space & space_pid=$!
rc=0
wait "$space_pid" || { rc=1; echo "Space branch failed. Retry: bash $0 $run_id space" >&2; }
wait "$hsc_pid" || { rc=1; echo "HSC branch failed. Retry: bash $0 $run_id hsc" >&2; }
exit "$rc"
