"""Pause this run's local HSC rsync until Rubin has activated the sky dataset."""
import datetime
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

host = "czh23@166.111.74.106"
release = "/data_500T_SSD/czh23/injection_training_1211/halo1211_v1"
destination = f"{host}:{release}/hsc/incoming/files/"
ssh = ["ssh", "-i", str(Path.home() / ".ssh/id_rsa5"), "-o", "IdentitiesOnly=yes",
       "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", host]
# activate() creates these three links only after validating archives and relocating both manifests.
ready = " && ".join("test -e " + shlex.quote(f"{release}/ready/{name}")
                    for name in ("train_data", "validation", "sam_vit_b.pth"))

def log(msg):
    print(datetime.datetime.now().astimezone().isoformat(timespec="seconds"), msg, flush=True)

def is_sender(pid):
    try:
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        return os.path.basename(args[0]) == b"rsync" and args[-1] == destination.encode()
    except OSError:
        return False

def terminate(*_):
    raise SystemExit(0)

for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, terminate)

paused = {}
try:
    while True:
        try:
            status = subprocess.run(ssh + [ready], timeout=18).returncode
        except subprocess.TimeoutExpired:
            status = 255
        if status == 0:
            log("Rubin activated the sky dataset")
            break
        if status != 1:
            log(f"Could not query Rubin (exit {status}); retrying")
        else:
            for p in Path("/proc").iterdir():
                if not p.name.isdecimal():
                    continue
                pid = int(p.name)
                if pid in paused or not is_sender(pid):
                    continue
                try:
                    fd = os.pidfd_open(pid)
                except ProcessLookupError:
                    continue
                if not is_sender(pid):
                    os.close(fd)
                    continue
                paused[pid] = fd
                signal.pidfd_send_signal(fd, signal.SIGSTOP)
                log(f"Paused HSC rsync PID {pid}")
        time.sleep(30)
finally:
    for pid, fd in paused.items():
        try:
            signal.pidfd_send_signal(fd, signal.SIGCONT)
            log(f"Resumed HSC rsync PID {pid}")
        except ProcessLookupError:
            pass
        finally:
            os.close(fd)
