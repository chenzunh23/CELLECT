"""Training Zarr discovery and exact-window reads for the browsers."""

from pathlib import Path
import re

import numpy as np

from astro_train_zarr_data import PatchZarrReader
from utils.cold_zarr import iter_zarr_stores, zarr_store_stem


def image_level_root(root: Path, family: str) -> Path:
    root = Path(root).expanduser()
    if (root / "zarr").is_dir():
        root = root / "zarr"
    for base in (root / family / "image_level", root / "image_level"):
        if base.is_dir():
            return base
    return root


def hsc_stores(root: Path):
    base = image_level_root(root, "hsc")
    for path in iter_zarr_stores(base):
        parts = path.relative_to(base).parts
        if len(parts) != 3:
            continue
        source, band, _ = parts
        patch, _, group = zarr_store_stem(path).partition("__")
        attrs = PatchZarrReader(path).attrs
        yield source, band, str(attrs.get("patch") or patch), attrs.get("group") or group, path


def read_rgb(reader, index: int):
    rgb = np.asarray(reader.read_first_axis("images", index), dtype=np.float32)
    if rgb.shape == (1, 3, 512, 512):
        rgb = rgb[0]
    if rgb.shape != (3, 512, 512):
        raise ValueError(f"Expected a 512×512 RGB training tile: {reader.root}, sample {index}")
    return rgb


def exact_index(reader, x: int, y: int, parent_offset=(0, 0)):
    ox, oy = parent_offset
    xs = reader.read_full_small("tile_x0")
    ys = reader.read_full_small("tile_y0")
    indices = np.flatnonzero((xs == x - ox) & (ys == y - oy))
    if len(indices) > 1:
        raise ValueError(f"Ambiguous window ({x}, {y}) in {reader.root}")
    return int(indices[0]) if len(indices) else None


def frame_stores(root: Path, family: str, patch: str, band: str, source: str, visit=None):
    """Yield candidate physical stores for one survey, band and input arm."""
    if family == "cosmos":
        base = root / "cosmos" / "proposal_1727" / "image_level" / "coadd" / band
        prefix = patch.removeprefix("p1727_") + "_"
    elif family == "abell":
        base = image_level_root(root, family) / "half_coadd" / band
        prefix = patch + "__"
    else:
        base = image_level_root(root, family) / ("half_coadd" if source == "coadd" else source) / band
        if not base.is_dir() and source == "coadd":
            base = base.parent.parent / "coadd" / band
        prefix = patch + "__"
    for path in sorted(base.glob(prefix + "*.zarr*")):
        if not (path.name.endswith(".zarr") or path.name.endswith(".zarr.zip")) or not path.exists():
            continue
        stem = zarr_store_stem(path)
        if family == "hsc" and source != "coadd":
            number = re.search(r"(\d+)$", stem.partition("__")[2])
            if number is None or int(number[1]) != int(visit or 0):
                continue
        yield path
