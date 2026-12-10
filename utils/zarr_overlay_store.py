"""Thin, copy-on-write CELLECT Zarr variants over immutable raw/cold stores."""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
from utils.cold_zarr import read_zarr_file, read_zarr_store_attrs

FORMAT = 'cellect-zarr-overlay-v1'


def _atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.tmp-{os.getpid()}')
    temp.write_bytes(payload)
    temp.replace(path)


def create_overlay(source, dest, *, variant_id, provenance=None):
    """Create an unpublished overlay; callers publish only after all targets exist.

    Source stores must remain immutable and available for the variant's lifetime.
    Variant IDs distinguish training identities while retaining patch split keys.
    """
    source, dest = Path(source).resolve(), Path(dest).absolute()
    if not variant_id or '/' in str(variant_id):
        raise ValueError('variant_id must be a nonempty path component')
    if not dest.name.endswith('.zarr'):
        raise ValueError('Thin overlays must use a .zarr directory')
    if source == dest.resolve():
        raise ValueError('An overlay cannot replace its own source')
    attrs = dict(read_zarr_store_attrs(source))
    descriptor = dict(format=FORMAT, source=str(source), variant_id=str(variant_id), provenance=provenance or {})
    if dest.exists():
        existing = read_zarr_store_attrs(dest).get('cellect_overlay')
        if existing != descriptor:
            raise ValueError(f'Existing overlay configuration differs: {dest}')
        return dest
    dest.mkdir(parents=True)
    attrs['cellect_overlay'] = descriptor
    _atomic(dest/'.zgroup', b'{"zarr_format":2}')
    _atomic(dest/'.zattrs', json.dumps(attrs, sort_keys=True).encode())
    return dest


def write_sample(dest, name, idx, value):
    """Persist compressed exact changed pixels relative to the immutable source."""
    from astro_train_zarr_data import PatchZarrReader, _reader
    dest = Path(dest)
    reader = PatchZarrReader(dest)
    meta = reader.meta(name)
    if not 0 <= idx < meta.shape[0]:
        raise IndexError(idx)
    if meta.chunks[1:] != meta.shape[1:]:
        raise ValueError('Overlay sample writing requires full spatial chunks')
    value = np.asarray(value)
    if value.shape != meta.shape[1:]:
        raise ValueError(f'Shape mismatch for {name}: {value.shape} != {meta.shape[1:]}')
    descriptor = read_zarr_store_attrs(dest)['cellect_overlay']
    base = _reader(str(Path(descriptor['source']))).read_first_axis(name, idx)
    target = value.astype(meta.dtype, copy=False)
    # Bitwise comparison preserves NaN payloads and signed zeros exactly.
    before_bytes = base.reshape(-1).view(np.uint8).reshape(-1, meta.dtype.itemsize)
    after_bytes = target.reshape(-1).view(np.uint8).reshape(-1, meta.dtype.itemsize)
    indices = np.flatnonzero(np.any(before_bytes != after_bytes, axis=1))
    patch_path = dest/'.sample_patches'/name/f'{idx}.npz'
    if not len(indices):
        patch_path.unlink(missing_ok=True)
        return
    import io
    buffer = io.BytesIO()
    gaps = np.diff(indices.astype(np.uint64), prepend=np.uint64(0))
    max_gap = int(gaps.max())
    gap_dtype = next(dtype for dtype in (np.uint8, np.uint16, np.uint32, np.uint64)
                     if max_gap <= np.iinfo(dtype).max)
    xor = np.bitwise_xor(before_bytes[indices], after_bytes[indices])
    # Separate byte planes expose unchanged sign/exponent bytes to DEFLATE.
    np.savez_compressed(buffer, encoding=np.array('index-delta-xor-plane-v1'),
                        index_deltas=gaps.astype(gap_dtype), xor_planes=xor.T.copy())
    _atomic(patch_path, buffer.getvalue())



def write_array(dest, name, array):
    """Write a replacement small array (offsets and source/instance sidecars)."""
    array = np.ascontiguousarray(array)
    if array.dtype.hasobject:
        raise ValueError('Object arrays are unsupported')
    meta = dict(zarr_format=2, shape=list(array.shape), chunks=[max(1,n) for n in array.shape],
                dtype=array.dtype.str, compressor=None, fill_value=0, order='C', filters=None)
    _atomic(Path(dest)/name/'.zarray', json.dumps(meta).encode())
    if array.size:
        _atomic(Path(dest)/name/('.'.join('0' for _ in array.shape)), array.tobytes())


def finalize_overlay(dest):
    """Publish the completion marker used by normal CELLECT discovery."""
    dest = Path(dest)
    attrs = read_zarr_store_attrs(dest)
    _atomic(dest.with_name(dest.name+'_manifest.json'), json.dumps(dict(
        output=str(dest.absolute()), format=FORMAT, variant_id=attrs['cellect_overlay']['variant_id'],
        source=attrs['cellect_overlay']['source'])).encode())


def write_fill_array(dest, name, *, shape, chunks, dtype, fill_value=0):
    """Create an explicitly fill-only array without allocating pixel storage."""
    dtype = np.dtype(dtype)
    meta = dict(zarr_format=2, shape=list(shape), chunks=list(chunks), dtype=dtype.str,
                compressor=None, fill_value=fill_value, order='C', filters=None,
                cellect_fill_only=True)
    _atomic(Path(dest)/name/'.zarray', json.dumps(meta).encode())
