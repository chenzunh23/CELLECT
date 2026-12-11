#!/usr/bin/env bash
# Activate the two-family handoff for the existing halo1211_v1 build and local trainers.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
run=halo1211_v1
host=${REMOTE_HOST:-czh23@166.111.74.106}
ssh_opts=(-i "${SSH_KEY:-$HOME/.ssh/id_rsa5}" -o BatchMode=yes -o IdentitiesOnly=yes -o ConnectTimeout=30)
printf -v transport ' %q' ssh "${ssh_opts[@]}"
remote() { ssh "${ssh_opts[@]}" "$host" "$@"; }
dir=scripts/injection_1211
probes="$HOME/analysis/2026-11/2026-11-27/prediction_dynamics/inputs"
profile="$HOME/.config/cellect/wandb-runs"
test -s "$profile/hsc_$run"
remote "mkdir -p '$probes' '$profile'"
files=()
while IFS= read -r path; do files+=("$path"); done < <(python3 -c 'import json,sys; print("\n".join(p["input_npz"] for p in json.load(open(sys.argv[1]))["probes"]))' "$probes/hsc.json")
(( ${#files[@]} == 6 ))
rsync -t -c -e "$transport" "$probes/hsc.json" "${files[@]}" "$host:$probes/"
rsync -t -c -e "$transport" "$profile/hsc_$run" "$host:$profile/"
rsync -t -c -e "$transport" "$dir/handoff_space.sh" "$dir/space_bundle.py" "$host:$root/$dir/"
# Keep Rubin's W&B configuration. Its sky probe remains the default, but HSC supplies its own.
remote "cd '$root' && python3 -" <<'PY_REMOTE'
from pathlib import Path
import subprocess
p = Path("scripts/injection_1211/train.sh")
old = "export FIXED_VAL_PROBES=/home/czh23/analysis/2026-12/2026-12-11/sky.json"
new = 'export FIXED_VAL_PROBES="${FIXED_VAL_PROBES:-/home/czh23/analysis/2026-12/2026-12-11/sky.json}"'
s = p.read_text()
if old in s.splitlines():
    tmp = p.with_suffix(".handoff.tmp")
    tmp.write_text(s.replace(old, new))
    tmp.chmod(p.stat().st_mode)
    subprocess.run(["bash", "-n", str(tmp)], check=True)
    tmp.replace(p)
elif new not in s.splitlines():
    raise SystemExit("Unrecognized remote fixed-probe setting")
PY_REMOTE
remote "cd '$root' && ~/miniconda3/envs/cellect/bin/python -c 'import sys; from utils.fixed_prediction_probes import prepared_probes; assert len(prepared_probes(sys.argv[1])) == 6' '$probes/hsc.json'"
# -A would attach the caller. Check for a running session and leave it alone instead.
session() {
    local name=$1 command=$2
    if ! tmux has-session -t "=$name" 2>/dev/null; then
        tmux new-session -d -s "$name" -c "$root" "$command >>output/debug_logs/${name}.log 2>&1"
    fi
}
for family in space hsc; do
    session_name="halo1211-rubin-$family"
    remote "tmux has-session -t '=$session_name' 2>/dev/null || tmux new-session -d -s '$session_name' -c '$root' 'bash $dir/handoff_space.sh $run receiver 0 $family >>output/debug_logs/$session_name.log 2>&1'"
done
session halo1211-send-space "bash $dir/local.sh $run send-space"
session halo1211-send-hsc "bash $dir/local.sh $run send-hsc"
session halo1211-local-space "bash $dir/handoff_space.sh $run sender 0 space"
session halo1211-local-hsc "bash $dir/handoff_space.sh $run sender 0 hsc"
