"""Compare the sparse GT reduction with the original centered-pixel rule."""

import unittest
from unittest.mock import patch

import torch

from sam_backbone.losses import _sam_mask_loss_for_prompts
from sam_backbone.mask_moments import ellipse_ellipticity, prepare_moment_targets
from tests.test_instance_mask_training import weights


def scalar_reference(targets, *, image_hw, valid, labelled, prompts, batch):
    # Retain the production catalog fallback (including its validity check).
    desired, active = prepare_moment_targets(targets, image_hw=image_hw, valid=valid,
        labelled=labelled, prompts={}, batch=batch)
    desired = torch.where(labelled[:, None], ellipse_ellipticity(targets["shapes"]), desired)
    active = torch.where(labelled, targets["eligible"], active)
    h, w = image_hw
    for i in torch.where(labelled & active)[0].tolist():
        row = prompts["instance_masks"][i]
        if row is None:
            active[i] = False
            continue
        y, x = torch.where(row["mask"].to(desired.device).bool())
        x, y = x + row["x0"], y + row["y0"]
        keep = (0 <= x) & (x < w) & (0 <= y) & (y < h)
        x, y = x[keep], y[keep]
        if batch is not None and "band_valid_mask" in batch:
            coverage = batch["band_valid_mask"].to(desired.device).reshape(-1, h, w)
            keep = coverage[prompts["batch_indices"][i], y, x].bool()
            x, y = x[keep], y[keep]
        if len(x) < 2:
            active[i] = False
            continue
        dx, dy = x.float(), y.float()
        dx, dy = dx - dx.mean(), dy - dy.mean()
        xx, yy, xy = dx.square().mean(), dy.square().mean(), (dx*dy).mean()
        desired[i] = torch.stack((xx - yy, 2*xy)) / (xx + yy).clamp_min(1e-6)
    return desired, active


class SparseGTMoments(unittest.TestCase):
    def check_targets(self, device, *, gpu_inputs=False):
        h, w = 32, 49
        rng = torch.Generator().manual_seed(9)
        row_device = device if gpu_inputs else "cpu"
        rows = [dict(x0=x, y0=y, mask=(torch.rand(5, 7, generator=rng) > .6).to(row_device))
                for x, y in [(-3, -2), (0, 0), (0, 0), (w-3, h-3), (w+1, h-1), (10, 10), (8, 9)]]
        rows[5]["mask"] = torch.tensor([[True]], device=row_device)
        rows += [None, None, None]
        labelled = torch.tensor([True]*8 + [False, False], device=device)
        eligible = torch.tensor([True]*6 + [False, True, True, False], device=device)
        n = len(rows)
        indices = torch.tensor([1,0,1,0,0,1,0,1,0,1], device=device)
        coverage = torch.rand(2, 1, h, w, generator=rng) > .2
        coverage[0, 0, :5, :7] = False  # overlap, different image coverage
        coverage = coverage.to(row_device)
        if device == "cuda" and not gpu_inputs:
            coverage = coverage.pin_memory()
            for row in rows:
                if row is not None:
                    row["mask"] = row["mask"].pin_memory()
        targets = dict(shapes=torch.tensor([[3., 2., .7]]*n, device=device),
                       centers=torch.tensor([[0., 0.]]*8+[[18., 18.]]*2, device=device),
                       eligible=eligible)
        prompts = dict(instance_masks=rows, batch_indices=indices)
        valid = torch.ones(n, 8, 12, device=device)
        for batch in (None, {"band_valid_mask": coverage}):
            params = dict(image_hw=(h,w), valid=valid, labelled=labelled, prompts=prompts, batch=batch)
            expected = scalar_reference(targets, **params)
            actual = prepare_moment_targets(targets, **params)
            torch.testing.assert_close(actual[1], expected[1])
            torch.testing.assert_close(actual[0], expected[0], atol=1e-6, rtol=1e-5)
            self.assertFalse(actual[1][4:8].any())
            self.assertTrue(actual[1][8])
            if batch is not None:
                self.assertFalse(actual[1][1])
                self.assertTrue(actual[1][2])

    def test_cpu_sparse_bboxes(self):
        self.check_targets("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_targets_with_pinned_or_resident_masks(self):
        self.check_targets("cuda")
        self.check_targets("cuda", gpu_inputs=True)

    def test_total_loss_and_gradients_against_scalar_gt(self):
        from tests.test_mask_moment_optimization import Multi
        h, w = 16, 24
        ids = torch.tensor([2**55, 2**55+1])
        centers = torch.tensor([[4., 4.], [5., 5.]])
        shapes = torch.tensor([[4., 2., .5], [3., 1., -.6]])
        instances = [dict(x0=-1,y0=2,mask=torch.ones(3,7,dtype=torch.bool),weight=.25),
                     dict(x0=2,y0=1,mask=torch.tril(torch.ones(7,7,dtype=torch.bool)),weight=1.)]
        p = dict(centers=centers,batch_indices=torch.zeros(2,dtype=torch.long),
                 prompt_shapes=shapes,target_shapes=shapes,weights=torch.ones(2),
                 source_ids=ids,instance_masks=instances)
        valid = torch.ones(1,1,h,w,dtype=torch.bool)
        valid[..., 2, 4] = False
        b = dict(band_names=[["F115W"]],band_shape_source_ids=[[ids]],
                 band_shape_source_centers=[[centers]],band_shape_source_values=[[shapes]],
                 band_shape_source_classes=[[torch.ones(2,dtype=torch.long)]],band_valid_mask=valid)
        torch.manual_seed(10)
        z, scores = torch.randn(2,3,4,6), torch.randn(2,3)
        out = dict(confidence=torch.zeros(1,1,1,h,w),image_embeddings=torch.zeros(1))
        for mode in ("pred_iou", "loss"):
            wts = weights(mask_moment=.7, mask_selection=mode)
            models = [Multi(z,scores), Multi(z,scores)]
            params = dict(weights=wts, image_hw=(h,w), ellipse_sigma=1., batch=b, return_selection=True)
            new = _sam_mask_loss_for_prompts(models[0],out,p,**params)
            with patch("sam_backbone.losses.prepare_moment_targets",side_effect=scalar_reference):
                old = _sam_mask_loss_for_prompts(models[1],out,p,**params)
            for key in ("selected_indices", "total", "moment"):
                torch.testing.assert_close(new[key],old[key],atol=1e-6,rtol=1e-5)
            new["total"].backward()
            old["total"].backward()
            torch.testing.assert_close(models[0].logits.grad,models[1].logits.grad,atol=1e-7,rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
