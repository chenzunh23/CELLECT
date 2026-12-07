"""Fixed-size fused moments match the checkpointed PyTorch implementation."""

import importlib.util
import unittest
from unittest.mock import patch

import torch

from sam_backbone.mask_moments import native_ellipticity


def fused_available():
    return (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
            and importlib.util.find_spec("triton") is not None)


@unittest.skipUnless(fused_available(), "Hopper and Triton required")
class FusedNativeMomentTests(unittest.TestCase):
    def compare(self, logits, coverage, indices, *, backward=True):
        from sam_backbone.native_moment_triton import fused_native_ellipticity

        z = logits.detach().requires_grad_(backward)
        rz = logits.detach().clone().requires_grad_(backward)
        with patch("sam_backbone.native_moment_triton.fused_native_ellipticity",
                   wraps=fused_native_ellipticity) as spy:
            actual = native_ellipticity(z, coverage, (512, 512), coverage_indices=indices)
            spy.assert_called_once()
        expected = native_ellipticity(rz, coverage, (512, 512), coverage_indices=indices, use_fused=False)
        torch.testing.assert_close(actual, expected, atol=4e-6, rtol=4e-5)
        if backward:
            # Nonzero upstream even for circular and empty outputs. This
            # checks the VJP rather than only an e.square() near zero.
            dy = torch.randn_like(expected)
            ag = torch.autograd.grad(actual, z, dy)[0].float()
            eg = torch.autograd.grad(expected, rz, dy)[0].float()
            atol = 5e-7 if logits.dtype == torch.float32 else 2e-5
            rtol = 5e-4 if logits.dtype == torch.float32 else 1.2e-2
            torch.testing.assert_close(ag, eg, atol=atol, rtol=rtol)
        return actual

    def test_reordered_and_shared_coverage_with_amp(self):
        torch.manual_seed(19)
        z = torch.randn(7, 1, 128, 128, device="cuda")
        valid = torch.rand(3, 512, 512, device="cuda") > 0.19
        valid[1].zero_()
        valid[2, 299:, :] = False
        indices = torch.tensor([2, 0, 1, 0, -1, 0, 1], device="cuda")
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.autocast("cuda", dtype=torch.bfloat16):
                out = self.compare(z.to(dtype), valid, indices)
                self.assertEqual(int(out[indices == 1].count_nonzero()), 0)

    def test_small_edge_sources_and_mass_floor(self):
        torch.manual_seed(4)
        z = torch.full((6, 1, 128, 128), -100., device="cuda")
        valid = torch.zeros(6, 512, 512, dtype=torch.bool, device="cuda")
        z[0, 0, 0, :2] = torch.tensor([0., -1.], device="cuda")
        valid[0, :4, :7] = True
        z[1, 0, -2:, -1] = torch.tensor([-1., 0.], device="cuda")
        valid[1, -7:, -4:] = True
        # Two adjacent pixels across a tile seam, and a single off-center
        # observed pixel (zero trace when mass is not clamped).
        z[2, 0, 6:10, 6:10] = -2.
        valid[2, 29, 29:31] = True
        z[3].zero_()
        valid[3, 499, 510] = True
        z[4].fill_(-23.)
        valid[4, -4:, -4:] = True
        z[5].fill_(-18.)
        valid[5, 250:253, 260:265] = True
        self.compare(z, valid, None)

    def test_unsupported_sizes_and_explicit_opt_out_use_fallback(self):
        z = torch.randn(1, 3, 16, 16, device="cuda")
        valid = torch.ones(1, 64, 64, device="cuda", dtype=torch.bool)
        with patch("sam_backbone.native_moment_triton.fused_native_ellipticity") as spy:
            native_ellipticity(z, valid, (64, 64))
            native_ellipticity(z[:, :1], valid, (64, 64))
            z = torch.randn(1, 1, 128, 128, device="cuda")
            valid = torch.ones(1, 512, 512, device="cuda", dtype=torch.bool)
            native_ellipticity(z, valid, (512, 512), use_fused=False)
            spy.assert_not_called()

    def test_training_loss_and_selected_mask_gradients(self):
        from sam_backbone.losses import _sam_mask_loss_for_prompts
        from sam_backbone.native_moment_triton import fused_native_ellipticity
        from tests.test_instance_mask_training import weights
        from tests.test_mask_moment_optimization import Multi

        torch.manual_seed(15)
        ids = torch.tensor([2**55, 2**55 + 1])
        xy = torch.tensor([[120., 170.], [320., 321.]])
        ellipses = torch.tensor([[9., 5., .7], [14., 3., -.4]])
        coverage = torch.ones(1, 1, 512, 512, device="cuda", dtype=torch.bool)
        coverage[..., :3, :11] = False
        p = dict(centers=xy.cuda(), target_shapes=ellipses.cuda(),
                 prompt_shapes=ellipses.cuda(), weights=torch.ones(2, device="cuda"),
                 batch_indices=torch.zeros(2, device="cuda", dtype=torch.long),
                 source_ids=ids.cuda(), instance_masks=[None, None])
        b = dict(band_names=[["HSC-I"]], band_shape_source_ids=[[ids]],
                 band_shape_source_centers=[[xy]], band_shape_source_values=[[ellipses]],
                 band_shape_source_classes=[[torch.ones(2, dtype=torch.long)]],
                 band_valid_mask=coverage)
        out = dict(confidence=torch.empty(1, 1, 5, 512, 512, device="cuda"),
                   image_embeddings=torch.empty(1, device="cuda"))
        z = torch.randn(2, 3, 128, 128, device="cuda")
        scores = torch.tensor([[2., 1., 0.], [0., 1., 2.]], device="cuda")
        opts = dict(weights=weights(mask_moment=.7, mask_dice=0., mask_bce=0.,
                                    mask_selection="pred_iou", mask_multimask=True),
                    image_hw=(512, 512), ellipse_sigma=1., batch=b, return_selection=True)
        models = [Multi(z,scores), Multi(z,scores)]
        with patch.dict("os.environ", {"CELLECT_FUSED_NATIVE_MOMENT": "1"}), \
                patch("sam_backbone.native_moment_triton.fused_native_ellipticity",
                      wraps=fused_native_ellipticity) as spy:
            fused = _sam_mask_loss_for_prompts(models[0], out, p, **opts)
            spy.assert_called_once()
        with patch.dict("os.environ", {"CELLECT_FUSED_NATIVE_MOMENT": "0"}):
            ref = _sam_mask_loss_for_prompts(models[1], out, p, **opts)
        for key in ("total", "moment", "selected_indices"):
            torch.testing.assert_close(fused[key], ref[key], atol=1e-6, rtol=1e-5)
        self.assertEqual(fused["selected_indices"].tolist(), [0, 2])
        fused["total"].backward()
        ref["total"].backward()
        torch.testing.assert_close(models[0].logits.grad, models[1].logits.grad, atol=1e-7, rtol=5e-4)


if __name__ == "__main__":
    unittest.main()
