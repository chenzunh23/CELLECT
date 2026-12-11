"""Hand off an already running torchrun which predates the epoch-stop marker."""
import argparse
import os
from pathlib import Path
import select
import signal
import sys
import time

# Some Conda Python builds omit pidfd_open even when the host supports it.
if not hasattr(os, "pidfd_open") and sys.executable != "/usr/bin/python3":
    os.execv("/usr/bin/python3", ["/usr/bin/python3", __file__, *sys.argv[1:]])

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoints", type=Path)
args = parser.parse_args()
root = args.checkpoints.resolve()
name = root.name

def matches(pid):
    try:
        parts = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
        return (parts[1:3] == ["-m", "torch.distributed.run"] and
                parts[parts.index("--checkpoint-dir") + 1] == str(root) and
                parts[parts.index("--wandb-run-name") + 1] == name)
    except (OSError, ValueError, IndexError, UnicodeError):
        return False

def latest():
    return max(root.glob("epoch_[0-9][0-9][0-9][0-9].pt"), default=None)

pids = [int(p.name) for p in Path("/proc").iterdir() if p.name.isdigit() and matches(p.name)]
if len(pids) != 1:
    raise SystemExit(f"Expected exactly one active {name} torchrun, found {pids}")
pid = pids[0]
fd = os.pidfd_open(pid)
if not matches(pid):
    raise SystemExit("Launcher identity changed")
poll = select.poll()
poll.register(fd, select.POLLIN)
initial = latest()
print(f"Waiting for the next atomic checkpoint after {initial}, launcher {pid}", flush=True)
while latest() == initial:
    if poll.poll(500):
        if latest() != initial:
            break
        raise SystemExit("Trainer exited before the next checkpoint")
# Numbered checkpoint is published before best.pt and before the end-of-epoch DDP barrier.
# Give rank zero time to open any best.pt temporary file and finish that save.
time.sleep(3)
while any(root.glob("*.tmp")):
    if poll.poll(500):
        raise SystemExit("Trainer exited with an unfinished checkpoint")
if not poll.poll(0):
    signal.pidfd_send_signal(fd, signal.SIGTERM)
    if not poll.poll(120000):
        raise SystemExit("Local torchrun did not stop; remote handoff withheld")
print(f"Released local trainer after {latest().name}", flush=True)
