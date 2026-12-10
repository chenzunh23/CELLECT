"""Read CELLECT's per-store cold Zarr ZIPs without materializing a restore.

The November 17 packer stores lossless representations of *original files*,
not the original arrays as a standard ZipStore. This is a read-only byte
adapter, so legacy truncated chunks and sparse sidecars keep their semantics.
"""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import zipfile

import numpy as np


ARCHIVE_FORMAT = "cellect-cold-zarr-v1"


def is_cold_zarr(path: Path) -> bool:
    return path.name.endswith(".zarr.zip")


def zarr_store_stem(path: Path) -> str:
    return Path(path.stem).stem if is_cold_zarr(path) else path.stem


def iter_zarr_stores(root: Path):
    """Find stores in the same canonical order, regardless of representation."""
    if root.name.endswith(".zarr") or is_cold_zarr(root):
        yield root
        return
    stores = []
    for folder, dirs, files in os.walk(root):
        parent = Path(folder)
        stores.extend(parent / name for name in dirs if name.endswith(".zarr") and not name.startswith("."))
        stores.extend(parent / name for name in files if name.endswith(".zarr.zip") and not name.startswith("."))
        # Incomplete publications and patch assembly scratch are not datasets.
        dirs[:] = [d for d in dirs if not d.endswith(".zarr") and not d.startswith(".") and d != "_parts"]
    canonical = {}
    for store in stores:
        key = str(store)[:-4] if is_cold_zarr(store) else str(store)
        if key in canonical:
            raise ValueError(f"Both raw and cold-archived Zarr are present for {key}; select one representation")
        canonical[key] = store
    yield from (canonical[key] for key in sorted(canonical))


class _ColdArchive:
    def __init__(self, path: Path):
        from numcodecs import get_codec

        self.path = path
        self.zip = zipfile.ZipFile(path)
        try:
            manifest = json.loads(self.zip.read("manifest.json"))
            if manifest["format"] != ARCHIVE_FORMAT:
                raise ValueError(f"Unsupported cold archive format: {manifest['format']!r}")
            self.entries = {e["path"]: e for e in manifest["files"]}
            if len(self.entries) != len(manifest["files"]):
                raise ValueError("Duplicate original file names in cold archive")
            if ".zattrs" not in self.entries or ".zgroup" not in self.entries:
                raise ValueError("Training requires a per-store archive (pack or pack-tree), not an experiment archive")
            self.codec = get_codec(manifest["codec"])
        except Exception:
            self.zip.close()
            raise

    def read(self, key: str):
        entry = self.entries.get(key)
        if entry is None:
            raise FileNotFoundError(f"{self.path}!{key}")

        def component(name):
            # ZIP verifies each member's CRC during read. Original-file SHA256
            # remains a one-time pack/transfer verification, not a training cost.
            member = f"{entry['prefix']}/{name}/0"
            return self.codec.decode(self.zip.read(member))

        size = int(entry["size"])
        encoding = entry["encoding"]
        if not size:
            return b""
        if encoding == "direct":
            output = component("data")
        else:
            dtype = np.dtype(entry["dtype"])
            if dtype.hasobject or size % dtype.itemsize:
                raise ValueError(f"Invalid payload dtype: {self.path}!{key}")
            if encoding == "packbits":
                bits = np.frombuffer(component("bits"), dtype=np.uint8)
                count = size // dtype.itemsize
                if len(bits) != (count + 7) // 8:
                    raise ValueError(f"Invalid packed bit count: {self.path}!{key}")
                output = np.unpackbits(bits, bitorder="little", count=count).astype(dtype, copy=False)
            elif encoding == "rle":
                # Values use the source dtype. The writer chooses u4 lengths
                # unless a *single* run exceeds uint32 capacity.
                values = np.frombuffer(component("values"), dtype=dtype)
                raw_lengths = component("lengths")
                length_dtype = "<u4" if len(raw_lengths) == len(values) * 4 else "<u8"
                lengths = np.frombuffer(raw_lengths, dtype=length_dtype)
                if len(lengths) != len(values) or int(lengths.sum(dtype=np.uint64)) != size // dtype.itemsize:
                    raise ValueError(f"Invalid RLE lengths: {self.path}!{key}")
                output = np.repeat(values, lengths.astype(np.intp, copy=False))
            else:
                raise ValueError(f"Unknown cold archive encoding {encoding!r}: {self.path}!{key}")
        if memoryview(output).nbytes != size:
            raise ValueError(f"Decoded size mismatch: {self.path}!{key}")
        return output


_archive_pid: int | None = None


@lru_cache(maxsize=8)
def _open_archive(path: Path):
    return _ColdArchive(path)


def cold_archive(path: Path):
    global _archive_pid
    pid = os.getpid()
    if _archive_pid != pid:
        # Never seek/read a ZipFile inherited across fork: workers would share
        # its open-file position. Keep codec threads bounded per worker too.
        _open_archive.cache_clear()
        from numcodecs.blosc import set_nthreads
        set_nthreads(1)
        _archive_pid = pid
    return _open_archive(path)


def read_zarr_file(store: Path, relative: str):
    if is_cold_zarr(store):
        return cold_archive(store).read(relative)
    local = store / relative
    if local.is_file():
        return local.read_bytes()
    attrs_path = store / ".zattrs"
    if relative != ".zattrs" and attrs_path.is_file():
        overlay = json.loads(attrs_path.read_bytes()).get("cellect_overlay")
        if overlay:
            if overlay.get("format") != "cellect-zarr-overlay-v1":
                raise ValueError(f"Unsupported Zarr overlay: {store}")
            source = Path(overlay["source"])
            if not source.is_absolute():
                source = store / source
            source = source.resolve()
            if source == store.resolve():
                raise ValueError(f"Self-referencing Zarr overlay: {store}")
            return read_zarr_file(source, relative)
    return local.read_bytes()


def read_zarr_store_attrs(store: Path) -> dict:
    return json.loads(read_zarr_file(Path(store), ".zattrs"))
