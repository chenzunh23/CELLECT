"""Threshold-only decoding, cache invalidation and paired export correctness."""
import csv
import json
from pathlib import Path
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from eval.tests.test_browser_parallel_export import make_state
from eval.hsctiles.browser_core import BrowserState


def heatmap_state(root):
    state = make_state(root, 1)
    state.proposal_mode = 'heatmap'
    state.confidence_score = 'heatmap'
    state.confidence_threshold = state.heatmap_threshold = .5
    state.center_refinement = 'integer'
    state.center_refinement_radius = 1
    state.nms_radius = 1
    state.make_masks = False
    state._write_manifest = Mock()
    state.detect_png_by_token = {}
    state.input_shape_png_by_token = {}
    state.input_png_by_token = {}
    state.selected_tiles_by_patch = {'p':[state.refs[0].tile_id]}
    state.tiles_per_page = 1
    state._tile_pages_by_patch = {'p':[[state.refs[0].tile_id]]}
    ref = state.refs[0]
    probability = torch.full((1,1,32,32), .01)
    probability[0,0,6,6] = .8
    probability[0,0,24,24] = .3
    offset = torch.zeros(1,2,32,32)
    offset[0,:,6,6] = torch.tensor([.25,-.2])
    state._store_confidence(dict(confidence=probability.logit(), offset=offset,
                                 shape=torch.ones(1,3,32,32)),ref,np.ones((32,32),bool))
    state.detect_rows_by_token[ref.token] = state._heatmap_rows(ref,.5)
    state._detect_tile_slots = Mock(return_value={})
    return state, ref


class HeatmapThresholdTests(unittest.TestCase):
    def test_paired_export_releases_model_lock_but_freezes_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            state, ref = heatmap_state(tmp)
            state.set_heatmap_threshold(.2)
            entered, release = threading.Event(), threading.Event()
            original = state._export_ref

            def cpu_export(*args, **kwargs):
                entered.set()
                if not release.wait(5):
                    raise RuntimeError('test did not release export')
                return original(*args, **kwargs)

            state._export_ref = cpu_export
            with ThreadPoolExecutor(1) as pool:
                job = pool.submit(state.export_selected, write_png=False)
                try:
                    self.assertTrue(entered.wait(5))
                    acquired = state._mask_lock.acquire(timeout=.5)
                    self.assertTrue(acquired)
                    if acquired:
                        # Same lock used by preview Detect; edits are isolated
                        # from rows already handed to the CPU export worker.
                        state.detect_rows_by_token[ref.token] = state._heatmap_rows(ref, .2)
                        state._mask_lock.release()
                    with self.assertRaisesRegex(RuntimeError, 'Export is running'):
                        state.set_heatmap_threshold(.3)
                    state.selected.clear()
                finally:
                    release.set()
                result = job.result(timeout=5)
            self.assertEqual([v['n_detections'] for v in result['versions']], [1, 2])
            self.assertEqual(state.heatmap_threshold, .2)
            self.assertFalse(state._export_lock.locked())

    def test_adjustment_reuses_logits_and_preserves_float_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            original=state._confidence_for_token(ref.token).copy()
            state.detect_png_by_token[ref.token]=b'stale'
            state.input_shape_png_by_token[ref.token]=b'stale'
            state.snr_rows_by_token_method[(ref.token,'ap2')]=[{'snr':999}]
            old_masks=state._mask_cache
            with patch('eval.hsctiles.browser_core.infer_cellect',side_effect=AssertionError('encoder must not run')):
                result=state.set_heatmap_threshold(.2)
            self.assertEqual(result['n_redecoded'],1)
            self.assertEqual(len(state.detect_rows_by_token[ref.token]),2)
            row=state.detect_rows_by_token[ref.token][0]
            self.assertAlmostEqual(row['x'],6.25)
            self.assertAlmostEqual(row['y'],5.8,places=5)
            self.assertNotIn(ref.token,state.detect_png_by_token)
            self.assertNotIn(ref.token,state.input_shape_png_by_token)
            self.assertNotIn((ref.token,'ap2'),state.snr_rows_by_token_method)
            self.assertIsNot(state._mask_cache,old_masks)
            np.testing.assert_array_equal(state._confidence_for_token(ref.token),original)
            state.set_heatmap_threshold(.5)
            self.assertEqual(len(state.detect_rows_by_token[ref.token]),1)

    def test_page_flags_and_counts_follow_rows_after_png_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            before=state.page_payload(0)
            self.assertTrue(before['candidates'][0]['detected'])
            self.assertEqual(before['n_detections'],1)
            self.assertNotIn(ref.token,state.detect_png_by_token)
            updated=state.set_heatmap_threshold(.2)
            after=state.page_payload(0)
            self.assertEqual(updated['n_detections'],2)
            self.assertTrue(after['candidates'][0]['detected'])
            self.assertTrue(after['candidates'][0]['input_shape_detected'])
            self.assertEqual(after['candidates'][0]['n_detections'],2)
            self.assertEqual(after['n_detections'],2)
            self.assertNotEqual(before['candidates'][0]['detect_image_url'],after['candidates'][0]['detect_image_url'])
            same=state.set_heatmap_threshold(.2)
            self.assertEqual(same['n_images'],1)
            self.assertEqual(same['n_detections'],2)
            state.set_heatmap_threshold(1.)
            empty=state.page_payload(0)
            self.assertTrue(empty['candidates'][0]['detected'])
            self.assertEqual(empty['n_detected_images'],1)
            self.assertEqual(empty['n_detections'],0)

    def test_invalid_values_and_non_heatmap_do_not_change_preview(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            for value in [0,-1,1.1,float('nan'),float('inf')]:
                with self.assertRaises(ValueError):state.set_heatmap_threshold(value)
            self.assertEqual(state.heatmap_threshold,.5)
            state.proposal_mode='ordinal'
            with self.assertRaisesRegex(ValueError,'only for heatmap'):state.set_heatmap_threshold(.2)

    def test_two_export_versions_have_correct_rows_metadata_and_no_preview_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            state.set_heatmap_threshold(.2)
            current=state.detect_rows_by_token[ref.token]
            with patch('eval.hsctiles.browser_core.infer_cellect',side_effect=AssertionError('no encoder for CSV export')):
                result=state.export_selected(write_png=False,workers=1)
            self.assertEqual(result['n_versions'],2)
            self.assertEqual(result['n_detections'],2)
            self.assertEqual([v['n_detections'] for v in result['versions']],[1,2])
            self.assertIs(state.detect_rows_by_token[ref.token],current)
            self.assertEqual(state.heatmap_threshold,.2)
            root=Path(tmp)
            self.assertTrue((root/'selection.csv').exists())
            manifest=[json.loads(line) for line in (root/'export_manifest.jsonl').read_text().splitlines()]
            self.assertEqual([r['export_variant'] for r in manifest],['default','final'])
            for row,threshold,count in zip(manifest,[.5,.2],[1,2]):
                self.assertEqual(row['heatmap_threshold'],threshold)
                self.assertEqual(row['inference_parameters']['confidence_threshold'],threshold)
                with Path(row['detect_csv_path']).open() as f:self.assertEqual(len(list(csv.DictReader(f))),count)
                for key in ['detect_reg_path', 'detect_parent_reg_path']:
                    text = Path(row[key]).read_text()
                    self.assertEqual(sum(s.startswith('point(') for s in text.splitlines()), count)
                    self.assertIn(f'"heatmap_threshold": {threshold}', text)
                    self.assertIn('point(7.250,6.800)', text)
                with np.load(row['confidence_npz_path']) as z:
                    self.assertAlmostEqual(float(z['confidence_threshold']),threshold)
                    self.assertIn('offset',z.files)
                    self.assertIn('shape',z.files)
            self.assertTrue((root/'default_0p5').is_dir())
            self.assertTrue((root/'final_0p2').is_dir())

    def test_default_threshold_still_exports_distinct_default_and_final_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            result=state.export_selected(write_png=False)
            self.assertEqual([v['n_detections'] for v in result['versions']],[1,1])
            self.assertNotEqual(result['versions'][0]['root'],result['versions'][1]['root'])

    def test_selection_is_pinned_across_both_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            single=state._export_selected_single
            def export(*args,**kwargs):
                result=single(*args,**kwargs)
                state.selected.clear()  # Another tab changes selection mid-export.
                return result
            state._export_selected_single=export
            result=state.export_selected(write_png=False)
            self.assertEqual([v['n_exported'] for v in result['versions']],[1,1])
            with Path(result['selection_csv']).open() as f:self.assertEqual(len(list(csv.DictReader(f))),1)

    def test_png_mask_exports_follow_each_versions_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            state.set_heatmap_threshold(.2)
            state.make_masks=True
            def masks(rows):
                n=len(rows)
                return dict(packed=np.full(n,128,np.uint8),offsets=np.arange(n+1,dtype=np.int64),
                    bounds=np.array([[int(r['x']),int(r['y']),int(r['x']),int(r['y'])] for r in rows],np.int32),
                    row_indices=np.arange(n,dtype=np.int32),height=32,width=32,
                    selected_pred_iou=np.ones(n,np.float32),stability_score=np.ones(n,np.float32),selected_area=np.ones(n,np.int64))
            state._masks_for_token=Mock(return_value=masks(state.detect_rows_by_token[ref.token]))
            state._heatmap_variant_masks=Mock(side_effect=lambda ref,rows,threshold:masks(rows))
            result=state.export_selected(write_png=True,workers=1)
            for version,count in zip(result['versions'],[1,2]):
                manifest=Path(version['root'])/'export_manifest.jsonl'
                row=json.loads(manifest.read_text())
                self.assertTrue(Path(row['detect_png_path']).is_file())
                self.assertTrue(Path(row['mask_png_path']).is_file())
                with np.load(row['mask_npz_path']) as z:self.assertEqual(len(z['row_indices']),count)
            self.assertEqual(len(state.detect_rows_by_token[ref.token]),2)

    def test_export_in_progress_rejects_adjustment(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            state._export_lock.acquire()
            try:
                with self.assertRaisesRegex(RuntimeError,'Export is running'):state.set_heatmap_threshold(.2)
            finally:state._export_lock.release()

    def test_old_cached_arrays_are_invalidated_for_redetection(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            path=state.confidence_paths_by_token[ref.token]
            with np.load(path) as z:values={k:z[k] for k in z.files if k!='offset'}
            np.savez_compressed(path,**values)
            result=state.set_heatmap_threshold(.2)
            self.assertEqual(result['n_requires_detect'],1)
            self.assertNotIn(ref.token,state.detect_rows_by_token)

    def test_off_page_redecoding_is_lazy_and_never_reruns_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            state,ref=heatmap_state(tmp)
            state._page_tile_slots=Mock(return_value=[])
            state.warnings=[]
            result=state.set_heatmap_threshold(.2,page_index=0)
            self.assertEqual(result['n_deferred'],1)
            self.assertNotIn(ref.token,state.detect_rows_by_token)
            with patch('eval.hsctiles.browser_core.infer_cellect',side_effect=AssertionError('encoder must not run')):
                result=BrowserState._detect_tile_slots_locked(state,[(ref.tile_id,ref.frame_slot)],state._refs_by_tile_slot())
            self.assertEqual(result['n_detections'],2)


if __name__=='__main__':unittest.main()
