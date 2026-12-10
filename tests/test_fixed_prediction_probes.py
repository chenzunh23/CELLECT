import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
import torch

from utils.fixed_prediction_probes import (PredictionArtifacts, FixedValidationProbes,
    ArtifactTraceRecorder, default_indices, prepared_probes)


def distributed_capture_worker(rank, folder):
    import os
    os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
    import torch.distributed as dist
    dist.init_process_group('gloo', init_method='file://' + folder + '/rendezvous', rank=rank, world_size=2)
    try:
        probe = FixedValidationProbes.__new__(FixedValidationProbes)
        probe.main = rank == 0
        probe.exporter = PredictionArtifacts(settings(fixed_val_quicklook=False), folder)
        probe.probes = [dict(id='distributed', image=torch.zeros(1, 3, 8, 8), valid=np.ones((8, 8), bool))] if rank == 0 else []
        calls = []
        def forward(model, image, batch):
            calls.append(rank)
            return model(image)
        probe.capture(Model(), epoch=0, device=torch.device('cpu'), amp_dtype=None, forward_fn=forward)
        assert calls == ([0] if rank == 0 else [])
        def failing_forward(*args):
            raise ValueError('rank zero probe failure')
        try:
            probe.capture(Model(), epoch=1, device=torch.device('cpu'), amp_dtype=None, forward_fn=failing_forward)
        except RuntimeError as exc:
            assert 'rank zero probe failure' in str(exc)
        else:
            raise AssertionError('probe error was not broadcast')
    finally:
        dist.destroy_process_group()


def settings(**kwargs):
    values = dict(nms_radius=1, confidence_score='cellect', use_ordinal_expectation=False,
        debug_ordinal_expectation=False, center_refinement='integer', center_refinement_radius=1,
        confidence_threshold=.5, fixed_val_thresholds=[.1, .3, .5], fixed_val_max_masks=2,
        mask_prompt_center_only=False, ellipse_sigma=1., mask_prompt_chunk_size=16,
        fixed_val_probes_enabled=True, fixed_val_probes=None, prediction_trace_probes=None)
    return SimpleNamespace(**dict(values, **kwargs))


class Model(torch.nn.Module):
    dynamic_image_size = True
    def forward(self, image):
        torch.rand(1)  # probe must restore this RNG use
        confidence = torch.full((1, 1, 1, 8, 8), -10.)
        confidence[0, 0, 0, 2, 2] = 3.
        confidence[0, 0, 0, 5, 5] = 1.
        return dict(confidence=confidence, shape=torch.ones(1, 1, 3, 8, 8),
            offset=torch.zeros(1, 1, 2, 8, 8), image_embeddings=torch.zeros(1, 1, 2, 2, 2))
    def forward_sam_masks(self, embeddings, bands, xy, boxes, **kwargs):
        return torch.ones(len(xy), 3, 8, 8), torch.tensor([[.2, .9, .3]]).repeat(len(xy), 1)


class ProbeTests(unittest.TestCase):
    def test_cli_accepts_ordinal_native_thresholds_rejects_invalid(self):
        from utils.training_config import _parse_training_args, validate_training_args
        args = _parse_training_args(['--fixed-val-thresholds', '1.5', '2', '2.5'])
        validate_training_args(args)
        self.assertTrue(args.fixed_val_probes_enabled)
        args.fixed_val_thresholds = [float('nan')]
        with self.assertRaises(ValueError):
            validate_training_args(args)
        args.proposal_mode = 'heatmap'
        args.fixed_val_thresholds = [1.5]
        with self.assertRaises(ValueError):
            validate_training_args(args)
    def test_gloo_two_rank_capture_and_error_broadcast(self):
        with tempfile.TemporaryDirectory() as folder:
            torch.multiprocessing.spawn(distributed_capture_worker, args=(folder,), nprocs=2, join=True)
            self.assertTrue((Path(folder)/'epoch_0001/distributed.npz').exists())

    def test_heatmap_shape_uses_anchor_not_refined_center(self):
        with tempfile.TemporaryDirectory() as folder:
            class AnchorModel(Model):
                def forward_sam_masks(self, embeddings, bands, xy, boxes, **kwargs):
                    self.boxes = boxes
                    return super().forward_sam_masks(embeddings, bands, xy, boxes, **kwargs)
            model = AnchorModel()
            outputs = model(None)
            outputs['offset'][0, 0, 0, 2, 2] = 1.
            outputs['shape'][0, 0, 0, 2, 2] = 5.
            outputs['shape'][0, 0, 0, 2, 3] = 1.
            PredictionArtifacts(settings(fixed_val_max_masks=1), folder).save(model, outputs,
                torch.zeros(1, 3, 8, 8), np.ones((8, 8), bool), Path(folder)/'one.npz',
                dict(probe='anchor', phase='validation', epoch=1))
            self.assertGreater(float(model.boxes[0, 2] - model.boxes[0, 0]), 5.)

    def test_ordinal_debug_really_scans_and_includes_effective_production(self):
        with tempfile.TemporaryDirectory() as folder:
            outputs = dict(confidence=torch.randn(1, 5, 8, 8), shape=torch.ones(1, 3, 8, 8))
            target = Path(folder)/'ordinal.npz'
            PredictionArtifacts(settings(use_ordinal_expectation=True, confidence_threshold=.8,
                fixed_val_thresholds=[.1, 3.9], fixed_val_max_masks=0), folder).save(
                torch.nn.Identity(), outputs, torch.zeros(1, 3, 8, 8), np.ones((8, 8), bool), target,
                dict(probe='ordinal', phase='validation', epoch=1))
            with np.load(target) as data:
                meta = json.loads(str(data['metadata']))
                from utils.detection_postprocess import ORDINAL_EXPECTATION_THRESHOLD
                self.assertIn(float(ORDINAL_EXPECTATION_THRESHOLD), meta['thresholds'])
                self.assertEqual(meta['thresholds'], meta['effective_thresholds'])
                self.assertFalse(meta['debug_settings']['use_ordinal_expectation'])
                self.assertFalse(meta['mask_available'])
    def test_outputs_caps_candidates_and_offline_render(self):
        with tempfile.TemporaryDirectory() as folder:
            model = Model()
            exporter = PredictionArtifacts(settings(), folder)
            image = torch.zeros(1, 3, 8, 8)
            target = Path(folder)/'snapshot.npz'
            exporter.save(model, model(image[None]), image, np.ones((8, 8), bool), target,
                          dict(epoch=1, phase='validation', probe='tiny'))
            with np.load(target) as data:
                self.assertEqual(data['candidate_mask_logits'].shape, (2, 3, 8, 8))
                np.testing.assert_array_equal(data['selected_candidate'], [1, 1])
                self.assertIn('shape', data)
                self.assertIn('offset', data)
                self.assertEqual(data['confidence'].dtype, np.float32)
            from scripts.render_fixed_probe import render
            render(target, Path(folder)/'snapshot.png')
            self.assertTrue((Path(folder)/'snapshot.png').exists())

    def test_prepared_validation_preserves_rng_and_module_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder)/'input.npz', image=np.zeros((3, 8, 8)), valid=np.ones((8, 8), bool))
            config = Path(folder)/'config.json'
            config.write_text(json.dumps(dict(probes=[dict(id='test', input_npz='input.npz', source='denoised')])))
            probes = FixedValidationProbes(settings(fixed_val_probes=str(config)), Path(folder)/'out', None)
            model = Model().train()
            state = torch.get_rng_state().clone()
            probes.capture(model, epoch=2, device=torch.device('cpu'), amp_dtype=None,
                forward_fn=lambda m, image, batch: m(image))
            self.assertTrue(model.training)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            self.assertTrue((Path(folder)/'out/fixed_probes/epoch_0003/test.npz').exists())
            config.write_text(json.dumps(dict(probes=[dict(id='../bad', input_npz='input.npz')])))
            with self.assertRaises(ValueError):
                prepared_probes(config)

    def test_external_trace_uses_original_forward_once(self):
        with tempfile.TemporaryDirectory() as folder:
            class Recorder:
                probes = [dict(id='original', valid=np.ones((8, 8), bool))]
                def maybe_capture(self, model, **kwargs):
                    if kwargs['batch_step'] == 4:
                        kwargs['forward_fn'](model, torch.zeros(1, 1, 3, 8, 8), {})
            calls = []
            wrapper = ArtifactTraceRecorder(Recorder(), settings(), folder)
            def forward(model, image, batch):
                calls.append(1)
                return model(image)
            kw = dict(epoch=0, optimizer_step=4, iteration=4, device=torch.device('cpu'), amp_dtype=None, forward_fn=forward)
            wrapper.maybe_capture(Model(), batch_step=3, **kw)
            self.assertFalse(calls)
            wrapper.maybe_capture(Model(), batch_step=4, **kw)
            self.assertEqual(len(calls), 1)
            self.assertTrue((Path(folder)/'artifacts/epoch_0001/step_0000004_original.npz').exists())

    def test_default_spreads_groups_and_is_stable(self):
        records = [SimpleNamespace(name=str(i), dataset_source='coadd', relative_root=str(i//3),
            image_paths=(str(i//3),), x0=i, y0=0) for i in range(6)]
        self.assertEqual(default_indices(records, 4), [0, 3, 2, 5])


if __name__ == '__main__':
    unittest.main()
