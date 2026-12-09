from dataclasses import replace
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from astro_train_ops import (
    LossWeights, _hard_ce_confidence_terms, dense_losses, dense_losses_any,
    run_epoch, validate_epoch,
)


CLASS_WEIGHTS = (1., 4., 8., 16., 32.)
CPU = torch.device("cpu")
CE_ONLY = LossWeights(confidence_loss_mode="ce_hard", segmentation_outer_weight=0.,
                      shape_outer_weight=0., center_position=0.)


class CumulativeConfidenceTests(unittest.TestCase):
    def test_weighted_terms_and_gradients_match_probability_reference(self):
        logits = (torch.arange(30).float().view(1, 5, 1, 6).sin() * 1.4).requires_grad_()
        target = torch.tensor([[[2, 4, 0, 3, -100, 1]]])
        weight = torch.tensor([[[.5, 1.2, .4, 0., 3., .1]]])
        ce, cumulative = _hard_ce_confidence_terms(
            logits, target, class_weights=CLASS_WEIGHTS, weight=weight, include_cumulative=True,
        )
        valid = (weight > 0) & (target != -100)
        p = logits.movedim(1, -1)[valid].softmax(dim=-1)
        b = target[valid]
        q = torch.stack([p[:, i:].sum(-1) for i in range(1, 5)], dim=-1)
        events = b[:, None] >= torch.arange(1, 5)
        self.assertEqual(events[0].tolist(), [True, True, False, False])
        sample_weight = weight[valid] * torch.tensor(CLASS_WEIGHTS)[b]
        expected_ce = (-p[torch.arange(len(b)), b].log() * sample_weight).sum() / weight[valid].sum()
        expected_cum = (
            F.binary_cross_entropy(q, events.float(), reduction="none").mean(-1) * sample_weight
        ).sum() / weight[valid].sum()
        torch.testing.assert_close(ce, expected_ce)
        torch.testing.assert_close(cumulative, expected_cum)
        (grad,) = torch.autograd.grad(ce + .25 * cumulative, logits)
        (expected_grad,) = torch.autograd.grad(expected_ce + .25 * expected_cum, logits)
        torch.testing.assert_close(grad, expected_grad, atol=1e-6, rtol=2e-5)
        self.assertTrue((grad.movedim(1, -1)[~valid] == 0).all())

    def test_default_ce_is_bitwise_unchanged_and_skips_auxiliary_work(self):
        logits = torch.arange(15).float().remainder(7).to(torch.bfloat16).view(1, 5, 1, 3).requires_grad_()
        target = torch.tensor([[[0, 2, -100]]])
        weight = torch.tensor([[[.7, .8, 0.]]])
        valid = target != -100
        w = weight.to(logits.dtype)
        reference = F.cross_entropy(logits.float(), target.clamp_min(0), weight=torch.tensor(CLASS_WEIGHTS),
                                    reduction="none").to(logits.dtype)
        reference = (reference * w)[valid].sum() / w[valid].sum().clamp_min(1.)
        with patch("astro_train_ops.F.binary_cross_entropy_with_logits", side_effect=AssertionError("auxiliary executed")):
            losses = dense_losses({"confidence": logits, "shape": logits[:, :3]},
                                  {"confidence": target, "confidence_weight": weight},
                                  weights=CE_ONLY, device=CPU, center_radius_px=3.)
        self.assertNotIn("confidence_cumulative", losses)
        torch.testing.assert_close(losses["confidence"], reference, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(losses["confidence"], logits)[0],
                                   torch.autograd.grad(reference, logits)[0], rtol=0, atol=0)

    def test_extreme_logits_and_all_ignored_have_finite_gradients(self):
        logits = torch.tensor([120., -120., -50., 70., -80.], dtype=torch.bfloat16).view(1, 5, 1, 1).requires_grad_()
        target = torch.tensor([[[4]]])
        ce, cumulative = _hard_ce_confidence_terms(
            logits, target, class_weights=CLASS_WEIGHTS, include_cumulative=True,
        )
        self.assertGreater(float(cumulative.detach()), 100)
        (ce + .25 * cumulative).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        logits.grad = None
        ce, cumulative = _hard_ce_confidence_terms(
            logits, target, class_weights=CLASS_WEIGHTS, weight=torch.zeros_like(target), include_cumulative=True,
        )
        self.assertEqual(float((ce + cumulative).detach()), 0)
        (ce + cumulative).backward()
        self.assertEqual(int(torch.count_nonzero(logits.grad)), 0)

    def test_per_band_objective_uses_stored_weight_and_retains_freeze(self):
        logits = torch.arange(30).float().cos().view(1, 2, 5, 1, 3)
        outputs = {"confidence": logits, "shape": logits[:, :, :3]}
        target = torch.tensor([[[[0, 2, 4]], [[1, 3, 0]]]])
        weight = torch.tensor([[[[0., .5, 1.]], [[1., 1., .2]]]])
        empty = [[torch.empty((0, 2)), torch.empty((0, 2))]]
        batch = dict(band_confidence=target, band_confidence_weight=weight,
                     band_shape=outputs["shape"], band_shape_weight=weight,
                     band_clean_mask=weight > 0, band_ignore_mask=weight == 0,
                     band_center_only_mask=weight == 0, band_pseudo_mask=weight == 0,
                     band_centers=empty, band_shape_source_centers=empty,
                     band_shape_source_values=empty, band_shape_source_classes=empty)
        weights = replace(CE_ONLY, confidence_cumulative_weight=.25, confidence_outer_weight=2.)
        terms = dense_losses_any(outputs, batch, weights=weights, device=CPU, center_radius_px=3.)
        ce, cumulative = _hard_ce_confidence_terms(logits.flatten(0, 1), target.flatten(0, 1),
            class_weights=CLASS_WEIGHTS, weight=weight.flatten(0, 1), include_cumulative=True)
        torch.testing.assert_close(terms["confidence_ce"], ce)
        torch.testing.assert_close(terms["confidence_cumulative"], cumulative)
        torch.testing.assert_close(terms["total"], 2. * (ce + .25 * cumulative))
        frozen = dense_losses_any(outputs, batch, weights=replace(weights, confidence_outer_weight=0.),
                                  device=CPU, center_radius_px=3.)
        self.assertEqual(float(frozen["confidence"]), 0.0)
        self.assertNotIn("confidence_cumulative", frozen)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.z = torch.nn.Parameter(logits.clone())

            def forward(self, _image):
                return {"confidence": self.z, "shape": self.z[:, :, :3]}

        model = Model()
        batch["image"] = torch.zeros((1, 2, 3, 1, 3))
        common = dict(device=CPU, weights=weights, triplet_loss_fn=None, triplet_enabled=False,
                      ex_enabled=False, en_enabled=False, matcher_candidate_count=1,
                      matcher_max_anchors_per_band=1, triplet_max_sources_per_group=1,
                      triplet_negative_scope="all", ex_band_pairs=None, center_radius_px=3.,
                      threshold=2., nms_radius=1, confidence_score="ordinal_expectation",
                      use_ordinal_expectation=False, debug_ordinal_expectation=False,
                      center_refinement="integer", center_refinement_radius=1, show_progress=False)
        logs = []
        train = run_epoch(model, [batch], optimizer=torch.optim.SGD(model.parameters(), lr=0.),
                          iteration_log_interval=1, iteration_log_fn=lambda row, _: logs.append(row), **common)
        val, _ = validate_epoch(model, [batch], compute_detection=False, use_en_postprocess=False,
                                en_threshold=.5, use_ex_link_postprocess=False, ex_link_threshold=.5,
                                band_names=("F115W", "F444W"), **common)
        for key in ("confidence_ce", "confidence_cumulative"):
            self.assertEqual(train[key], float(terms[key]))
            self.assertEqual(val[key], float(terms[key]))
            self.assertEqual(logs[0][f"loss/{key}"], float(terms[key]))

        logs.clear()
        common["weights"] = replace(weights, confidence_cumulative_weight=0.)
        train = run_epoch(model, [batch], optimizer=torch.optim.SGD(model.parameters(), lr=0.),
                          iteration_log_interval=1, iteration_log_fn=lambda row, _: logs.append(row), **common)
        val, _ = validate_epoch(model, [batch], compute_detection=False, use_en_postprocess=False,
                                en_threshold=.5, use_ex_link_postprocess=False, ex_link_threshold=.5,
                                band_names=("F115W", "F444W"), **common)
        for metrics, prefix in ((train, ""), (val, ""), (logs[0], "loss/")):
            self.assertEqual(metrics[f"{prefix}confidence_ce"], metrics[f"{prefix}confidence"])
            self.assertNotIn(f"{prefix}confidence_cumulative", metrics)

    def test_rejects_heatmap_and_legacy(self):
        for mode, out in (("ordinal_legacy", {"confidence": torch.zeros(1, 5, 1, 1)}),
                          ("ce_hard", {"confidence": torch.zeros(1, 1, 1, 1), "offset": True})):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "requires the ordinal ce_hard"):
                dense_losses(out, {}, weights=replace(CE_ONLY, confidence_loss_mode=mode,
                             confidence_cumulative_weight=.25), device=CPU, center_radius_px=3.)

    def test_shell_default_and_opt_in(self):
        from astro_train_eval import build_arg_parser

        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            selector = Path(d) / "patches.txt"
            selector.write_text("4,5\n")
            checkpoint = Path(d) / "sam.pt"
            checkpoint.touch()
            env = dict(os.environ, DRY_RUN="1", NPROC="1", MODE="train", PYTHON=sys.executable,
                       TRAIN_FILE=str(selector), VAL_FILE=str(selector), SAM_CKPT=str(checkpoint))
            env.pop("CONFIDENCE_CUMULATIVE_WEIGHT", None)
            for option, expected in ((None, 0.), ("0.25", .25)):
                if option is not None:
                    env["CONFIDENCE_CUMULATIVE_WEIGHT"] = option
                result = subprocess.run(["bash", "scripts/train_mixed_zarr.sh"], cwd=root, env=env,
                                        text=True, capture_output=True, check=True)
                args = build_arg_parser().parse_args(shlex.split(result.stdout)[2:])
                self.assertEqual(args.confidence_loss_mode, "ce_hard")
                self.assertEqual(args.confidence_cumulative_weight, expected)


if __name__ == "__main__":
    unittest.main()
