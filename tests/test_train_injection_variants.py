"""Train-only round expansion through the production dataset and samplers.

Run: PYTHONPATH=. python -m unittest discover -s tests -p test_train_injection_variants.py
Set CELLECT_REAL_VARIANT_SOURCE to a historical image-level store for the optional
real-data smoke test. No model or training process is started.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from astro_train_zarr_data import (PatchZarrReader, ZarrCutoutDataset,
    ZarrChunkLocalBatchSampler, ZarrChunkBatchIterableDataset,
    discover_zarr_image_records)
from preprocessing.utils.zarr_writer import ZarrGroupWriter, encode_fixed_utf8
from utils.train_injection_variants import expand_training_variants, select_validation_variants
from utils.zarr_overlay_store import create_overlay, write_sample, finalize_overlay


def _fixture(root):
    source = root / 'base.zarr'
    writer = ZarrGroupWriter(source, overwrite=False, attrs=dict(
        bands=['HSC-I'], num_samples=3, image_level_training=True,
        dataset_source='noisy', tract='9813', patch='6,2'))
    cube = np.zeros((3, 1, 8, 8), np.float32)
    dense = dict(images=np.repeat(cube[:, :, None], 3, axis=2),
        band_confidence=cube.astype(np.uint8), band_conf_weight=cube + 1,
        band_shape=np.zeros((3,1,3,8,8),np.float32), band_shape_weight=cube,
        band_pu_class_mask=np.full(cube.shape,4,np.uint8))
    small = dict(tile_x0=np.arange(3), tile_y0=np.zeros(3,np.int32),
        tile_name=encode_fixed_utf8(['tile0','tile1','tile2'],16),
        source_offsets=np.zeros((3,2),np.int64),
        source_centers=np.empty((0,2),np.float32), source_ids=np.empty(0,np.int64))
    for name, array in (dense | small).items():
        chunks=(2,*array.shape[1:]) if name in dense else tuple(max(1,n) for n in array.shape)
        writer.array(name,shape=array.shape,chunks=chunks,dtype=array.dtype).write_full(array)
    return source


def _manifest(root, source, indices=(0,2), rounds=2):
    entries=[]
    for number in range(1, rounds+1):
        variant=f'round{number}'
        dest=create_overlay(source,root/f'{variant}.zarr',variant_id=variant)
        reader=PatchZarrReader(source)
        for index in indices:
            image=reader.read_first_axis('images',index)
            image[...,2,2]=number
            write_sample(dest,'images',index,image)
            confidence=reader.read_first_axis('band_confidence',index)
            confidence[...,2,2]=1
            write_sample(dest,'band_confidence',index,confidence)
            pu=reader.read_first_axis('band_pu_class_mask',index)
            pu[...,2,2]=1
            write_sample(dest,'band_pu_class_mask',index,pu)
        finalize_overlay(dest)
        entries.append(dict(source=str(source.resolve()),path=str(dest.resolve()),
                            variant_id=variant,training_indices=list(indices)))
    path=root/'variants.json'
    path.write_text(json.dumps(dict(schema='train_injection_variants_v1',
                                   evaluation='base_only',variants=entries)))
    return path


class TrainInjectionVariantsTest(unittest.TestCase):
    def test_train_only_two_rounds_and_production_loaders(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=_fixture(root)
            records=discover_zarr_image_records(source,bands=['HSC-I'])
            train,val=records[:2],records[2:]
            manifest=_manifest(root,source)
            expanded=expand_training_variants(train,[manifest])
            self.assertEqual(expanded[:2],train)
            self.assertEqual(len(expanded),4)
            self.assertEqual(len({r.name for r in expanded}),4)
            self.assertEqual(val,records[2:])
            self.assertEqual(len(list(ZarrCutoutDataset(val))),1)
            self.assertTrue(all(r.tile_name!='tile2' for r in expanded))
            ds=ZarrCutoutDataset(expanded)
            for index,value in ((0,0),(2,1),(3,2)):
                sample=ds[index]
                self.assertEqual(float(sample['image'][0,0,2,2]),value)
                self.assertEqual(int(sample['band_confidence'][0,2,2]),int(value>0))
            for original in records:
                self.assertEqual(float(ZarrCutoutDataset([original])[0]['image'].sum()),0)
            for shuffle in (False,True):
                sampler=ZarrChunkLocalBatchSampler(expanded,batch_size=2,
                    shuffle=shuffle,seed=3,drop_last=False)
                self.assertEqual(sorted(i for batch in sampler for i in batch),list(range(4)))
                iterable=ZarrChunkBatchIterableDataset(expanded,batch_size=2,
                    shuffle=shuffle,seed=3,drop_last=False)
                names=[name for batch in iterable for name in batch['name']]
                self.assertCountEqual(names,[r.name for r in expanded])
            with self.assertRaisesRegex(ValueError,'Duplicate injection round'):
                expand_training_variants(train,[manifest,manifest])
            # Manifest claims this held-out tile, but expansion only sees train records.
            payload=json.loads(manifest.read_text())
            payload['variants'][0]['training_indices']=[2]
            payload['variants']=payload['variants'][:1]
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,'No changed samples matched'):
                expand_training_variants(train,[manifest])

    def test_fixed_validation_replaces_only_selected_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _fixture(root)
            records = discover_zarr_image_records(source, bands=[])
            entry = json.loads(_manifest(root, source, indices=(1,), rounds=1).read_text())['variants'][0]
            overlay = Path(entry['path'])
            attrs = overlay / '.zattrs'
            doc = json.loads(attrs.read_text())
            doc['compact_injection'] = {'summary': {'changed_indices': [1]}}
            attrs.write_text(json.dumps(doc))
            finalize_overlay(overlay)
            manifest = root / 'fixed.json'
            selection = root / 'selected.txt'
            manifest.write_text(json.dumps(dict(schema='fixed_validation_injections_v1',
                records=[dict(entry, name=records[1].name, index=1)])))
            selection.write_text(records[1].name + '\n')
            fixed = select_validation_variants(records, manifest, selection)
            self.assertEqual([r.name for r in fixed], [r.name for r in records])
            self.assertEqual([fixed[0], fixed[2]], [records[0], records[2]])
            sample = ZarrCutoutDataset(fixed)[1]
            self.assertEqual(float(sample['image'][0,0,2,2]), 1)
            self.assertEqual(int(sample['band_confidence'][0,2,2]), 1)
            with self.assertRaisesRegex(ValueError, 'outside current validation split'):
                select_validation_variants(records[:1], manifest, selection)
            self.assertEqual(select_validation_variants(records[:1], manifest, selection, require_all=False), records[:1])

    def test_explicit_validation_versions_and_paired_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = _fixture(root)
            records = discover_zarr_image_records(source, bands=[])
            variants = json.loads(_manifest(root, source, indices=(1,)).read_text())['variants']
            manifests = []
            for entry in variants:
                target = Path(entry['path'])
                attrs = target / '.zattrs'
                doc = json.loads(attrs.read_text())
                doc['compact_injection'] = {'summary': {'changed_indices': [1]}}
                attrs.write_text(json.dumps(doc))
                finalize_overlay(target)
                path = root / (entry['variant_id'] + '.json')
                path.write_text(json.dumps(dict(schema='fixed_validation_injections_v1',
                    records=[dict(entry, name=records[1].name, index=1)])))
                manifests.append(path)
            selection = root / 'selected.txt'
            selection.write_text(records[1].name)
            with self.assertRaisesRegex(ValueError, 'Select a valid injection version'):
                select_validation_variants(records, manifests, selection)
            for version, value in [('round1', 1), ('round2', 2), ('base', 0)]:
                result = select_validation_variants(records, manifests, selection,
                    default_version=version, selected_only=True)
                self.assertEqual([r.name for r in result], [records[1].name])
                self.assertEqual(float(ZarrCutoutDataset(result)[0]['image'][0, 0, 2, 2]), value)
            selection.write_text(f'{records[0].name}\tbase\n{records[1].name}\tround2\n')
            result = select_validation_variants(records, manifests, selection,
                default_version='round1', selected_only=True)
            self.assertEqual(result[0], records[0])
            self.assertEqual(float(ZarrCutoutDataset(result)[1]['image'][0, 0, 2, 2]), 2)

    def test_xor_exact_bits_legacy_values_and_chained_rounds(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=_fixture(root)
            first=create_overlay(source,root/'r1.zarr',variant_id='r1')
            value=PatchZarrReader(source).read_first_axis('images',0)
            value.reshape(-1).view(np.uint32)[:4]=[0x80000000,0x7fc00001,0x7fc00002,0x7f800000]
            write_sample(first,'images',0,value)
            self.assertEqual(PatchZarrReader(first).read_first_axis('images',0).tobytes(),value.tobytes())
            self.assertEqual(PatchZarrReader(first).read_full_small('images')[0].tobytes(),value.tobytes())
            second=create_overlay(first,root/'r2.zarr',variant_id='r2')
            next_value=value.copy();next_value.reshape(-1)[4]=2.
            write_sample(second,'images',0,next_value)
            self.assertEqual(PatchZarrReader(second).read_first_axis('images',0).tobytes(),next_value.tobytes())
            self.assertEqual(PatchZarrReader(first).read_first_axis('images',0).tobytes(),value.tobytes())
            # Legacy archives retain their original absolute-value encoding.
            legacy=create_overlay(source,root/'legacy.zarr',variant_id='legacy')
            patch=legacy/'.sample_patches/images/0.npz';patch.parent.mkdir(parents=True)
            np.savez_compressed(patch,indices=np.arange(4,dtype=np.uint32),values=value.reshape(-1)[:4])
            self.assertEqual(PatchZarrReader(legacy).read_first_axis('images',0).tobytes(),value.tobytes())
            write_sample(second,'images',0,value)
            self.assertFalse((second/'.sample_patches/images/0.npz').exists())
            self.assertEqual(PatchZarrReader(second).read_full_small('images')[0].tobytes(),value.tobytes())

    @unittest.skipUnless(os.environ.get('CELLECT_REAL_VARIANT_SOURCE'),
                         'set CELLECT_REAL_VARIANT_SOURCE for historical-store smoke test')
    def test_historical_real_store(self):
        source=Path(os.environ['CELLECT_REAL_VARIANT_SOURCE']).resolve()
        records=discover_zarr_image_records(source,bands=[])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            manifest=_manifest(root,source,indices=(0,),rounds=2)
            expanded=expand_training_variants(records[:1],[manifest])
            self.assertEqual(len(expanded),3)
            samples=list(ZarrCutoutDataset(expanded))
            for number in (1,2):
                self.assertEqual(float(samples[number]['image'][0,0,2,2]),number)
                self.assertEqual(int(samples[number]['band_confidence'][0,2,2]),1)
            self.assertEqual(len(records[1:]),len(records)-1)
            sampler=ZarrChunkLocalBatchSampler(expanded,batch_size=2,shuffle=True,seed=4)
            self.assertEqual(sorted(i for batch in sampler for i in batch),[0,1,2])


if __name__=='__main__':
    unittest.main()
