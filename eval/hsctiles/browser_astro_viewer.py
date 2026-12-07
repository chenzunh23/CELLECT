"""Launch fixed-set evaluation and mount its Astro Viewer under the browser."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import urlsplit
import uuid

DEFAULT_BUNDLE = Path.home() / "analysis/2026-12/2026-12-05/astro_viewer_sam"
DEFAULT_SOURCE = Path.home() / "codex-product-backup/src"
PRESETS = {
    "sky_1109": "天基 · Abell Blue 1109 · e21",
    "sky_fusion_1111": "天基 · Image Fusion 1111 · e21",
    "sky_1205": "天基 · Compact 1205 · e21",
    "hsc_1111": "HSC · Mask fixed 1111 · e21",
    "hsc_1205": "HSC · Compact 1205 · e21",
}
PREFIX = "/astro-viewer/"


class AstroViewerBridge:
    def __init__(self, bundle=DEFAULT_BUNDLE, source=DEFAULT_SOURCE):
        self.bundle = Path(bundle).expanduser().resolve()
        self.source = Path(source).expanduser().resolve()
        self.product = self.bundle / "epoch21_comparison"
        self.jobs = {}
        self.handlers = {}
        self.lock = threading.Lock()

    def launch_progress(self):
        path = self.product / "launch_status.json"
        return json.loads(path.read_text()) if path.is_file() else None

    def start(self, payload, state=None):
        choices = payload.get("experiments", list(PRESETS))
        if not isinstance(choices, list) or any(not isinstance(k, str) or k not in PRESETS for k in choices):
            raise ValueError("Unknown Astro Viewer experiment")
        choices = tuple(key for key in PRESETS if key in choices)
        active = None
        if payload.get("active") and state is not None:
            dataset = state.dataset_id
            if dataset not in {"hsc_image", "hsc_raw", "jwst_abell", "jwst_cosmos", "jwst"}:
                raise ValueError("当前数据集没有对应的固定评测集合")
            active = (str(state.checkpoint), "hsc" if dataset.startswith("hsc") else "sky")
        if not (choices or active):
            raise ValueError("至少选择一个实验")
        mock = bool(payload.get("mock"))
        key = choices, active, mock
        with self.lock:
            for job, (previous, child) in self.jobs.items():
                if previous == key and child.poll() is None:
                    return self.status(job)
            directory = self.product / "jobs"
            directory.mkdir(parents=True, exist_ok=True)
            job = uuid.uuid4().hex
            args = [sys.executable, "-B", "-u", str(self.bundle / "epoch_comparison.py"),
                    "--batch", "32", "--status-file", str(directory / f"{job}.json")]
            args.extend(("--experiments", *choices))
            if active:
                args.extend(("--checkpoint", active[0], "--family", active[1]))
            if mock:
                args.append("--mock")
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1")
            env["PYTHONPATH"] = str(self.source) + os.pathsep + env.get("PYTHONPATH", "")
            with (directory / f"{job}.log").open("w") as log:
                process = subprocess.Popen(args, cwd=self.bundle, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
            self.jobs[job] = (key, process)
        return {"job": job, "stage": "planning"}

    def status(self, job):
        if job == "launch":
            state = self.launch_progress()
            if state is None:
                raise ValueError("Astro Viewer launch job not found")
            if state["stage"] == "ready":
                state["url"] = f"{PREFIX}{state['catalog']}/"
            return {"job": job, **state}
        if not re.fullmatch(r"[0-9a-f]{32}", job):
            raise ValueError("Invalid Astro Viewer job")
        path = self.product / "jobs" / f"{job}.json"
        state = json.loads(path.read_text()) if path.is_file() else {"stage": "planning"}
        if job in self.jobs:
            code = self.jobs[job][1].poll()
            if code is not None and state["stage"] not in {"ready", "failed"}:
                state.update(stage="failed", error=f"评测进程退出（{code}），详见 {path.with_suffix('.log')}")
        elif not path.is_file():
            raise ValueError("Astro Viewer job not found")
        if state["stage"] == "ready":
            state["url"] = f"{PREFIX}{state['catalog']}/"
        return {"job": job, **state}

    def serve(self, request):
        url = urlsplit(request.path)
        key, _, route = url.path.removeprefix(PREFIX).partition("/")
        if not re.fullmatch(r"[0-9a-f]{24}", key):
            raise ValueError("Invalid Astro Viewer catalog")
        with self.lock:
            if key not in self.handlers:
                if str(self.source) not in sys.path:
                    sys.path.insert(0, str(self.source))
                from astro_viewer.catalog import Catalog
                from astro_viewer.server import Application, handler

                catalog = Catalog(json.loads((self.product / "catalogs" / f"{key}.json").read_text()))
                application = Application(catalog, self.bundle / "web", self.bundle / "state")
                if len(self.handlers) >= 8:
                    self.handlers.pop(next(iter(self.handlers)))
                self.handlers[key] = handler(application)
            cls = self.handlers[key]
        # Reuse the viewer's normal HTTP handler for this already accepted
        # request. The parent handler still owns the socket and its lifecycle.
        delegate = object.__new__(cls)
        delegate.__dict__ = request.__dict__.copy()
        delegate.path = "/" + route + ("?" + url.query if url.query else "")
        # Older CELLECT portals changed Host in transit. Tile POSTs read
        # catalogued images and can safely use the same read path through them.
        if request.command == "POST" and route == "api/tiles":
            delegate.headers = request.headers.__class__()
            for name, value in request.headers.items():
                if name.lower() != "origin":
                    delegate.headers[name] = value
        callback = delegate.do_POST if request.command == "POST" else delegate.do_GET
        callback()
        request.close_connection = delegate.close_connection
