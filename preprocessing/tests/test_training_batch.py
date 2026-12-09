"""Cross-parent sky assembly and production tiling regression checks."""
import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from preprocessing.utils.background_tiles import assemble
from preprocessing.utils.npz_window import mask_window
from preprocessing.utils.inputs import make_tile_specs

class TrainingBatchTests(unittest.TestCase):
    def test_append_only_schedules_selected_jobs_and_keeps_inventory(self):
        from preprocessing import training_batch as batch
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            old=dict(kind='cosmos',name='cosmos_kept')
            noisy=dict(kind='hsc_noisy',name='noisy_new')
            (root/'queue.json').write_text(json.dumps([old]))
            kept=dict(name=old['name'],outputs=['kept.zarr'],samples=99)
            (root/'summary.json').write_text(json.dumps(dict(results=[kept],failures=[])))
            args=SimpleNamespace(output_root=tmp,tile_size=512,workers=1,plan_only=False,append=True)
            def pool(**kwargs):return ThreadPoolExecutor(max_workers=1)
            with patch.object(batch,'plan',return_value=[noisy]),patch.object(batch,'ProcessPoolExecutor',side_effect=pool),patch.object(batch,'run_job',return_value=dict(name=noisy['name'],samples=121)) as job:
                self.assertEqual(batch.run(args),0)
            job.assert_called_once_with(args,noisy)
            self.assertEqual(json.loads((root/'queue.json').read_text()),[old,noisy])
            summary=json.loads((root/'summary.json').read_text())
            self.assertEqual(summary['results'][0],kept)
            self.assertEqual(len(summary['results']),2)
            # Resuming the same selected job must retain full sample/output counts.
            (root/'receipts').mkdir()
            saved=dict(name=noisy['name'],outputs=['noisy.zarr'],samples=121)
            (root/'receipts'/(noisy['name']+'.json')).write_text(json.dumps(dict(result=saved)))
            with patch.object(batch,'plan',return_value=[noisy]),patch.object(batch,'ProcessPoolExecutor',side_effect=pool),patch.object(batch,'run_job',return_value=dict(name=noisy['name'],status='cached')):
                self.assertEqual(batch.run(args),0)
            summary=json.loads((root/'summary.json').read_text())
            self.assertEqual(len(summary['results']),2)
            self.assertEqual(summary['results'][1]['samples'],121)
            self.assertTrue(summary['results'][1]['cache_reused'])

    def test_four_parent_background_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=[]
            for i,(x,y) in enumerate([(0,0),(4,0),(0,4),(4,4)]):
                p=Path(tmp)/f'{i}.npz';a=np.full((4,4),i%2==0,bool)
                np.savez_compressed(p,background_mask=a)
                rows.append(dict(origin_xy=[x,y],shape_yx=[4,4],mask=str(p)))
            out,meta=assemble(rows,2,2,4,4)
            self.assertEqual(len(meta['paths']),4)
            np.testing.assert_array_equal(out,np.tile([True,True,False,False],(4,1)))
            rows.append(dict(origin_xy=[2,2],shape_yx=[4,4],mask=rows[1]['mask']))
            out,meta=assemble(rows,2,2,4,4)
            self.assertFalse(out.any());self.assertEqual(meta['overlap_pixels'],16)
            out,_=assemble(rows,-3,-3,2,2);self.assertFalse(out.any())

    def test_quality_window_matches_full_without_large_allocation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'quality.npz';a=np.random.default_rng(0).integers(0,2,(301,503),dtype=np.uint8)
            np.savez_compressed(p,bad=a)
            np.testing.assert_array_equal(mask_window(p,'bad',a.shape,30,70,209,180),a[70:250,30:239].astype(bool))
            with self.assertRaises(ValueError):mask_window(p,'bad',(99,99),0,0,8,8)

    def test_grid_counts_and_extent(self):
        for n,expected in [(4200,121),(4096,121)]:
            specs=make_tile_specs(parent_origin=(0,0),image_shape=(n,n),tile_size=512,stride=368,compare_origin=None)
            self.assertEqual(len(specs),expected)
            self.assertEqual(max(s.x1 for s in specs),n)
        specs=make_tile_specs(parent_origin=(0,0),image_shape=(4096,4096),tile_size=512,stride=512,compare_origin=None)
        self.assertEqual(len(specs),64)

    def test_gap_fill_preserves_legacy_grid_and_covers_both_axes(self):
        from preprocessing.utils.grid_policy import is_gap_tile
        old = [*range(0,2945,368),3584]
        specs=make_tile_specs(parent_origin=(12,34),image_shape=(4096,4096),
                              tile_size=512,stride=368,compare_origin=None)
        self.assertEqual([s.name for s in specs[:100]],
                         [f'grid_r{i:02d}_c{j:02d}_x{x+12}_y{y+34}'
                          for i,y in enumerate(old) for j,x in enumerate(old)])
        self.assertTrue(all(is_gap_tile(s.name) for s in specs[100:]))
        starts=sorted(old+[3312])
        self.assertEqual({(s.x0-12,s.y0-34) for s in specs},{(x,y) for x in starts for y in starts})
        self.assertLessEqual(max(np.diff(starts)),512)
        # A near-single-tile axis historically aligned only its far edge.
        small=make_tile_specs(parent_origin=(0,0),image_shape=(513,400),
                              tile_size=512,stride=368,compare_origin=None)
        self.assertEqual([(s.x0,s.y0) for s in small],[(1,0),(0,0)])

    def test_generated_store_and_comparison_discovery(self):
        from dataclasses import replace
        from preprocessing.tests.test_segmentation_zarr import labels, task
        from preprocessing.build_image_level_zarr import write_classified_patch
        from astro_train_zarr_data import discover_zarr_image_records
        from utils.training_config import build_arg_parser
        # 38 - 16 = 22: legacy starts [0,22] leave six uncovered pixels.
        image=np.ones((38,38),np.float32)
        lab=labels();lab.dense=np.zeros(image.shape,np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            with patch('preprocessing.build_image_level_zarr._scale_image_chw',return_value=image[None]):
                write_classified_patch(replace(task(tmp),stride=12),image,lab)
            default=build_arg_parser().get_default('include_grid_gap_tiles')
            self.assertIs(default,False)
            all_tiles=discover_zarr_image_records(Path(tmp),bands=[])
            baseline=discover_zarr_image_records(Path(tmp),bands=[],include_grid_gap_tiles=default)
            self.assertEqual([(t.x0,t.y0) for t in baseline],[(0,0),(22,0),(0,22),(22,22)])
            self.assertEqual(len(all_tiles),9)
            observed=np.zeros_like(image,bool)
            for t in all_tiles:
                observed[t.y0:t.y0+16,t.x0:t.x0+16]=True
            self.assertTrue(observed.all())

if __name__=='__main__':unittest.main()
