import unittest
from unittest.mock import patch

import torch

from astro_train_ops import GROUP_STAT_KEYS, LossWeights, run_epoch


class TrainEpochMetricsTest(unittest.TestCase):
    def test_weighted_epoch_and_iteration_metrics_with_uneven_batches(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, image):
                return {"confidence": image * self.scale}

        def dense(outputs, *_args, **_kwargs):
            value = outputs["confidence"].mean()
            return {key: value * scale for key, scale in (
                ("total", 1.0), ("seg", 0.0), ("confidence", 2.0), ("shape", 3.0),
                ("center", 0.0), ("small_shape", 0.0), ("style_router", 0.0),
            )}

        def mask(_model, outputs, *_args, **_kwargs):
            v = outputs["confidence"].mean()
            result = {key: v * 0.0 for key in (
                "dice", "bce", "centroid", "moment", "outside", "area", "max_area",
                "pred_iou", "stability", "pred_total", "pred_prompts",
            )}
            result.update(total=v, gt_total=v, prompts=v.new_tensor(4.0),
                          gt_prompts=v.new_tensor(4.0), supervised_prompts=v.new_tensor(2.0),
                          group_stats=v.new_zeros(len(GROUP_STAT_KEYS), dtype=torch.float64))
            return result

        model = Model()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        loader = [{"image": torch.full((2, 1, 2, 2), 3.0)}, {"image": torch.full((1, 1, 2, 2), 6.0)}]
        logged = []
        with patch("astro_train_ops.dense_losses_any", side_effect=dense), \
             patch("astro_train_ops.sam_prompt_mask_losses", side_effect=mask):
            metrics = run_epoch(
                model, loader, optimizer=optimizer, device=torch.device("cpu"),
                weights=LossWeights(mask_outer_weight=2.0), triplet_loss_fn=None,
                triplet_enabled=False, ex_enabled=False, en_enabled=False,
                matcher_candidate_count=1, matcher_max_anchors_per_band=1,
                triplet_max_sources_per_group=1, triplet_negative_scope="all",
                ex_band_pairs=None, center_radius_px=1.0, show_progress=False,
                iteration_log_interval=1, iteration_log_fn=lambda m, step: logged.append((m, step)),
            )
        self.assertEqual(metrics["total"], 12.0)
        self.assertEqual(metrics["mask"], 4.0)
        self.assertEqual(metrics["confidence"], 8.0)
        self.assertEqual(metrics["offset"], 0.0)
        self.assertEqual(metrics["mask_prompts"], 4.0)
        self.assertEqual(metrics["mask_active"], 1.0)
        self.assertEqual([m["loss/total"] for m, _ in logged], [9.0, 18.0])
        self.assertEqual([m["loss/mask_weighted"] for m, _ in logged], [6.0, 12.0])
        self.assertEqual([step for _, step in logged], [1, 2])


if __name__ == "__main__":
    unittest.main()
