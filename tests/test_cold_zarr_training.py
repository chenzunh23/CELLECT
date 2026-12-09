"""Byte fidelity and production loader behavior for cold archive training."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch

from astro_train_zarr_data import (PatchZarrReader, ZarrChunkBatchIterableDataset,
    ZarrChunkLocalBatchSampler, ZarrCutoutDataset, discover_zarr_image_records)
from direct_zarr_preprocessing.zarr_writer import ZarrGroupWriter, encode_fixed_utf8
from utils.cold_zarr import read_zarr_file


try:
    from numcodecs import Blosc
except ImportError:
    Blosc = None


def _archive(source, dest):
    """Write a minimal v1 fixture, forcing all three encoding branches."""
    codec = Blosc(cname='zstd', clevel=3, shuffle=Blosc.BITSHUFFLE)
    entries = []
    with zipfile.ZipFile(dest, 'x') as z:
        for j, p in enumerate(sorted(source.rglob('*'))):
            if not p.is_file():
                continue
            raw = p.read_bytes()
            key = p.relative_to(source).as_posix()
            prefix = f'payload/{j:09d}'
            dtype = '|u1'
            encoding = 'direct'
            parts = {'data': np.frombuffer(raw, dtype)}
            if key.startswith('band_shape/') and not p.name.startswith('.'):
                dtype, encoding = '<f4', 'rle'
                arr = np.frombuffer(raw, dtype)
                starts = np.r_[0, np.flatnonzero(np.diff(arr.view('<u4'))) + 1]
                parts = {'values': arr[starts], 'lengths': np.diff(np.r_[starts, len(arr)]).astype('<u4')}
            elif key.startswith('band_valid_mask/') and not p.name.startswith('.'):
                encoding = 'packbits'
                parts = {'bits': np.packbits(np.frombuffer(raw, dtype), bitorder='little')}
            for name, values in parts.items():
                if len(values):
                    z.writestr(f'{prefix}/{name}/0', codec.encode(values))
            entries.append(dict(path=key, prefix=prefix, size=len(raw), dtype=dtype,
                                encoding=encoding, sha256=sha256(raw).hexdigest()))
        z.writestr('manifest.json', json.dumps(dict(format='cellect-cold-zarr-v1',
            files=entries, codec=codec.get_config())))


def _names(batch):
    return batch['name']


def _check_equal(a, b):
    assert type(a) is type(b)
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0, equal_nan=True)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _check_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _check_equal(x, y)
    else:
        assert a == b


def _cold_store_equivalence_and_worker_batches():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source = root / 'raw/4,5__group_01.zarr'
        dest = root / 'packed/4,5__group_01.zarr.zip'
        dest.parent.mkdir()
        write = ZarrGroupWriter(source, overwrite=False, attrs=dict(
            bands=['HSC-I'], image_level_training=True, dataset_source='noisy',
            format='cellect_direct_patch_zarr', tract='9813', background_method='lsst'))
        manifest = source.with_name(source.name + '_manifest.json')
        manifest.write_text('{}')
        n, h, w = 5, 8, 8
        cube = np.zeros((n, 1, h, w), dtype=np.float32)
        shape_target = np.zeros((n, 1, 3, h, w), np.float32)
        shape_target[:, :, 0, 4, 4] = np.float32(-0.)
        shape_target.view('<u4')[:, :, 1, 4, 4] = 0x7fc00034
        ids = np.zeros((n, 1, h, w), np.int32)
        ids[:, :, 1:5, 1:5] = 100003
        ids[:, :, 3, 3] = 100004
        dense = dict(images=np.repeat(cube[:, :, None], 3, axis=2),
            band_confidence=cube.astype(np.uint8), band_conf_weight=cube + 1,
            band_shape=shape_target, band_shape_weight=cube,
            band_pu_class_mask=np.full(cube.shape, 4, np.uint8),
            band_valid_mask=np.ones(cube.shape, np.uint8), band_segmentation_ids=ids,
            band_segmentation_weight=(ids > 0).astype(np.float32) * .5)
        sparse = dict(tile_x0=np.arange(n), tile_y0=np.zeros(n, np.int16),
            tile_name=encode_fixed_utf8(['grid_gap_r10_c00', 'tile1', 'F115W_grid_gap_r00_c10', 'tile3', 'tile4'], 64),
            source_offsets=np.arange(n+1, dtype=np.int64).repeat(2)[1:-1].reshape(n, 2),
            source_centers=np.full((n, 2), 3., np.float32),
            source_ids=np.full(n, 100004, np.int64),
            shape_source_offsets=np.arange(n+1, dtype=np.int64).repeat(2)[1:-1].reshape(n, 2),
            shape_source_ids=np.full(n, 100004, np.int64),
            shape_source_centers=np.full((n, 2), 3., np.float32),
            shape_source_values=np.full((n, 3), 1., np.float32),
            shape_source_classes=np.ones(n, np.uint8),
            shape_source_weights=np.linspace(.1, .5, n, dtype=np.float32),
            shape_source_moment_eligible=np.ones(n, np.uint8),
            segmentation_overlap_meta=np.array([[4, 0, 100003, -1, 1, 1, 4, 4]]),
            segmentation_overlap_offsets=np.array([0, 2]),
            segmentation_overlap_data=np.array([255, 255], np.uint8),
            segmentation_overlap_weights=np.array([.5], np.float32))
        for name, arr in (dense | sparse).items():
            chunks = ((1 if name == 'band_valid_mask' else 2), *arr.shape[1:]) if name in dense else arr.shape
            write.array(name, shape=arr.shape, chunks=chunks, dtype=arr.dtype).write_full(arr)
        _archive(source, dest)
        for p in source.rglob('*'):
            if p.is_file():
                assert bytes(read_zarr_file(dest, p.relative_to(source).as_posix())) == p.read_bytes()
        for store in (source, dest):
            reader = PatchZarrReader(store)
            with patch.object(reader, '_read_chunk', wraps=reader._read_chunk) as read_chunk:
                for sample in range(n):
                    reader.read_first_axis('images', sample)
                    reader.read_first_axis('band_valid_mask', sample)
                n_image_chunks = sum(call.args[0] == 'images' for call in read_chunk.call_args_list)
                assert n_image_chunks == 3  # valid mask uses five different chunk IDs
        raw = discover_zarr_image_records(source.parent, bands=['HSC-I'])
        packed = discover_zarr_image_records(dest.parent, bands=['HSC-I'])
        for directory in (source.parent, dest.parent):
            compared = discover_zarr_image_records(directory, bands=['HSC-I'],
                                                   include_grid_gap_tiles=False, max_records=2)
            assert [r.tile_name for r in compared] == ['tile1', 'tile3']
        assert raw == [replace(p, image_paths=r.image_paths) for p, r in zip(packed, raw)]
        assert len(discover_zarr_image_records(root, hsc_root=dest, bands=['HSC-I'])) == n
        for a, b in zip(ZarrCutoutDataset(raw), ZarrCutoutDataset(packed)):
            # This is the natural transport-dependent value, not a model input.
            for key in ('image_paths',):
                a.pop(key, None)
                b.pop(key, None)
            _check_equal(a, b)
        for rank in (0, 1):
            loaders = [ZarrChunkLocalBatchSampler(records, batch_size=2, shuffle=True,
                seed=4, rank=rank, num_replicas=2, equalize_replicas=True) for records in (raw, packed)]
            assert list(loaders[0]) == list(loaders[1])
        # The parent has already opened the ZIP. Fork workers must not seek a
        # shared inherited open-file offset when reading their own chunks.
        for records in (raw, packed):
            ds = ZarrChunkBatchIterableDataset(records, batch_size=2, shuffle=True, seed=2)
            batches = list(torch.utils.data.DataLoader(ds, batch_size=None, num_workers=2, collate_fn=_names))
            assert sorted(name for b in batches for name in b) == sorted(rec.name for rec in records)
        with unittest.TestCase().assertRaises(FileNotFoundError):
            read_zarr_file(dest, 'missing')
        assert not PatchZarrReader(dest).has_array('missing')
        dest.with_suffix('').mkdir()
        with unittest.TestCase().assertRaisesRegex(ValueError, 'Both raw and cold-archived'):
            discover_zarr_image_records(dest.parent, bands=['HSC-I'])


@unittest.skipIf(Blosc is None, 'numcodecs is required for archived training')
class ColdZarrTrainingTest(unittest.TestCase):
    def test_equivalence_and_worker_batches(self):
        _cold_store_equivalence_and_worker_batches()
