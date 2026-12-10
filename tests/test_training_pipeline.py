"""Construction and real epoch/resume coverage for the extracted training pipeline."""

from contextlib import redirect_stdout
import copy
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, IterableDataset, TensorDataset

from astro_train_data import CutoutRecord
from astro_train_ops import LEGACY_LOSS_WEIGHT_KEYS, LossWeights
from utils import trainer as pipeline
from utils.training_config import _parse_training_args, configure_proposals, validate_training_args
from utils.training_resume import capture_rng, load_cellect_checkpoint

CPU = torch.device("cpu")


def training_args(*options):
    args = _parse_training_args(
        [
            "--device",
            "cpu",
            "--num-workers",
            "0",
            "--wandb-mode",
            "disabled",
            "--detect-every",
            "0",
            "--no-fixed-val-probes-enabled",
            "--fixed-val-names",
            *options,
        ]
    )
    validate_training_args(args)
    configure_proposals(args, {"proposal_mode": "ordinal", "heatmap_image_fusion": False})
    return args


def records():
    return [
        CutoutRecord(
            name=f"tile-{i}",
            image_paths=(f"zarr:///tmp/input.zarr#{i}",),
            meas_path="",
            x0=0,
            y0=0,
            patch=str(i // 2),
            dataset_source="coadd" if i % 2 == 0 else "denoised",
        )
        for i in range(8)
    ]


class FakeMap(Dataset):
    def __init__(self, records, **kwargs):
        self.records = records
        self.kwargs = kwargs

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return index


class FakeChunks(IterableDataset):
    def __init__(self, records, batch_size, **kwargs):
        self.records = records
        self.batch_size = batch_size
        self.kwargs = kwargs
        self.epoch = 0

    def __len__(self):
        return (len(self.records) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        for i in range(len(self)):
            yield [
                rec.name for rec in self.records[i * self.batch_size : (i + 1) * self.batch_size]
            ]

    def set_epoch(self, epoch):
        self.epoch = epoch

    def local_sample_count(self):
        return len(self.records)

    def incomplete_batch_count(self):
        return int(len(self.records) % self.batch_size != 0)

    def max_local_chunk_size(self):
        return len(self.records)


class DataBuilderTests(unittest.TestCase):
    def test_worker_owned_zarr_constructs_only_iterable_datasets_until_gradient_probe(self):
        args = training_args("--data-format", "zarr", "--batch-size", "2")
        recs = records()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "discover_zarr_records", return_value=recs),
            patch.object(pipeline, "split_records", return_value=(recs[:6], recs[6:])),
            patch.object(pipeline, "ZarrChunkBatchIterableDataset", FakeChunks),
            patch.object(
                pipeline, "ZarrCutoutDataset", side_effect=AssertionError("unused map dataset")
            ),
        ):
            bundle = pipeline.build_dataloaders(
                args,
                root=Path(tmp),
                out_dir=Path(tmp),
                distributed=False,
                rank=0,
                world_size=1,
                is_main=False,
            )
            self.assertIsNone(bundle.train_ds)
            self.assertIsNone(bundle.val_ds)
            self.assertEqual(bundle.train_loader.batch_size, None)
            self.assertEqual(len(list(bundle.train_loader)), 3)
            self.assertEqual(list(bundle.val_loader), [[r.name for r in recs[6:]]])
            self.assertTrue(bundle.train_epoch_setter.deterministic_augment)
            self.assertIsNotNone(bundle.val_loader.generator)
        with patch.object(pipeline, "ZarrCutoutDataset", FakeMap):
            dataset = bundle.gradient_dataset(args)
            self.assertIs(bundle.gradient_dataset(args), dataset)
            self.assertEqual(dataset.records, bundle.train_records)
            self.assertIsNone(bundle.val_ds)

    def test_loader_policy_supports_iterable_batch_sampler_and_distributed_sampler(self):
        args = training_args("--batch-size", "2")
        ds = TensorDataset(torch.arange(6))
        common = dict(
            args=args, out_dir=Path("/tmp"), rank=1, collate_fn=torch.utils.data.default_collate
        )
        sampler = torch.utils.data.DistributedSampler(ds, num_replicas=2, rank=1, shuffle=False)
        loader = pipeline._make_dataloader(ds, batch_size=2, sampler=sampler, **common)
        self.assertEqual(torch.cat([b[0] for b in loader]).tolist(), [1, 3, 5])
        loader = pipeline._make_dataloader(ds, batch_size=2, batch_sampler=[[0, 4], [3]], **common)
        self.assertEqual([b[0].tolist() for b in loader], [[0, 4], [3]])
        iterable = FakeChunks(records()[:2], batch_size=1)
        loader = pipeline._make_dataloader(
            iterable, batch_size=None, **{**common, "collate_fn": list}
        )
        self.assertEqual(len(list(loader)), 2)
        args.num_workers = 2
        args.gradient_debug = True
        args.gradient_debug_hang_timeout = 1
        with patch.object(pipeline, "DataLoader") as factory:
            pipeline._make_dataloader(ds, batch_size=2, **common)
        kw = factory.call_args.kwargs
        self.assertEqual(kw["multiprocessing_context"], args.loader_start_method)
        self.assertEqual(kw["persistent_workers"], args.persistent_workers)
        self.assertEqual(kw["prefetch_factor"], args.prefetch_factor)
        self.assertEqual(kw["pin_memory"], args.pin_memory)
        self.assertEqual(kw["worker_init_fn"].keywords["rank"], 1)
        self.assertEqual(kw["generator"].initial_seed(), args.seed + 1)

    def test_map_dataset_and_independent_source_filters(self):
        args = training_args(
            "--data-format",
            "zarr",
            "--no-zarr-worker-owned-chunks",
            "--no-zarr-chunk-local-batches",
            "--train-dataset-sources",
            "coadd",
            "--val-dataset-sources",
            "denoised",
        )
        recs = records()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "discover_zarr_records", return_value=recs),
            patch.object(pipeline, "split_records", return_value=(recs[:4], recs[4:])) as split,
            patch.object(pipeline, "ZarrCutoutDataset", FakeMap),
        ):
            bundle = pipeline.build_dataloaders(
                args,
                root=Path(tmp),
                out_dir=Path(tmp),
                distributed=False,
                rank=0,
                world_size=1,
                is_main=False,
            )
            self.assertEqual(split.call_args.args[0], recs)
            args.val_dataset_sources = []
            split.return_value = (recs[:4:2], recs[4::2])
            pipeline.build_dataloaders(
                args,
                root=Path(tmp),
                out_dir=Path(tmp),
                distributed=False,
                rank=0,
                world_size=1,
                is_main=False,
            )
            self.assertEqual(split.call_args.args[0], recs[::2])
        self.assertEqual([r.name for r in bundle.train_records], ["tile-0", "tile-2"])
        self.assertEqual([r.name for r in bundle.val_records], ["tile-5", "tile-7"])
        self.assertIs(bundle.train_ds, bundle.train_loader.dataset)
        self.assertIs(bundle.val_ds, bundle.val_loader.dataset)

    def test_explicit_patch_splits_and_chunk_local_loader_use_the_shared_builder(self):
        class BatchSampler:
            def __init__(self, records, batch_size, **kwargs):
                self.records, self.batch_size, self.kwargs = records, batch_size, kwargs

            def __iter__(self):
                return iter(
                    [
                        list(range(i, min(i + self.batch_size, len(self.records))))
                        for i in range(0, len(self.records), self.batch_size)
                    ]
                )

            def __len__(self):
                return (len(self.records) + self.batch_size - 1) // self.batch_size

        args = training_args(
            "--data-format",
            "zarr",
            "--no-zarr-worker-owned-chunks",
            "--train-patches",
            "0",
            "--val-patches",
            "3",
            "--batch-size",
            "2",
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "discover_zarr_records", return_value=records()),
            patch.object(pipeline, "ZarrCutoutDataset", FakeMap),
            patch.object(pipeline, "ZarrChunkLocalBatchSampler", BatchSampler),
        ):
            bundle = pipeline.build_dataloaders(
                args,
                root=Path(tmp),
                out_dir=Path(tmp),
                distributed=False,
                rank=0,
                world_size=1,
                is_main=False,
            )
        self.assertEqual([r.name for r in bundle.train_records], ["tile-0", "tile-1"])
        self.assertEqual([r.name for r in bundle.val_records], ["tile-6", "tile-7"])
        self.assertIs(bundle.train_loader.batch_sampler, bundle.train_epoch_setter)
        self.assertEqual(bundle.num_val_local, 2)
        self.assertIsNotNone(bundle.train_loader.generator)
        self.assertIsNotNone(bundle.val_loader.generator)

    def test_psf_sigma_validation_covers_every_band_store_before_loader_construction(self):
        args = training_args(
            "--model-variant",
            "sam_per_band",
            "--data-format",
            "zarr",
            "--proposal-mode",
            "heatmap",
            "--heatmap-sigma-mode",
            "psf-ee",
        )
        rec = replace(records()[0], image_paths=("zarr:///tmp/a.zarr#0", "zarr:///tmp/b.zarr#0"))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "discover_zarr_records", return_value=[rec]),
            patch.object(pipeline, "split_records", return_value=([rec], [rec])),
            patch.object(pipeline, "ZarrChunkBatchIterableDataset", FakeChunks),
            patch(
                "utils.cold_zarr.read_zarr_store_attrs", return_value={"bands": ["HSC-I"]}
            ) as attrs,
            patch("preprocessing.utils.heatmap_sigma.resolve_sigma") as resolve,
        ):
            pipeline.build_dataloaders(
                args,
                root=Path(tmp),
                out_dir=Path(tmp),
                distributed=False,
                rank=0,
                world_size=1,
                is_main=False,
            )
        self.assertEqual(attrs.call_count, 2)
        self.assertEqual(resolve.call_count, 2)

    def test_eval_builds_only_validation_loader_and_filters_sources(self):
        args = training_args(
            "--mode", "eval", "--data-format", "zarr", "--eval-dataset-sources", "denoised"
        )
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "discover_zarr_records", return_value=records()),
            patch.object(pipeline, "ZarrChunkBatchIterableDataset", FakeChunks),
            patch.object(pipeline, "ZarrCutoutDataset", side_effect=AssertionError("map dataset")),
        ):
            bundle = pipeline.build_dataloaders(
                args,
                root=Path(tmp),
                out_dir=Path(tmp),
                distributed=True,
                rank=0,
                world_size=2,
                is_main=False,
            )
        self.assertIsNone(bundle.train_loader)
        self.assertEqual(bundle.train_records, [])
        self.assertEqual(len(bundle.val_records), 4)
        self.assertEqual(bundle.val_loader.dataset.kwargs["num_replicas"], 1)


class TinySAM(nn.Module):
    def __init__(self, *, film=False, prompt=False):
        super().__init__()
        self.encoder = nn.Linear(2, 2)
        self.decoder = nn.Linear(2, 2)
        self.prompt_encoder = nn.Linear(2, 2)
        self.mask_decoder = nn.Linear(2, 2)
        if film:
            self.decoder.denoised_film = nn.Linear(2, 2)
        if prompt:
            self.decoder.prompt_ir = nn.Linear(2, 2)


class ModelBuilderTests(unittest.TestCase):
    def build(self, args, state, **kwargs):
        return pipeline.build_model_and_load_weights(
            args,
            checkpoint_model_state=state,
            device=CPU,
            weights=LossWeights(),
            distributed=kwargs.get("distributed", False),
            local_rank=0,
            is_main=False,
        )

    def test_sam_checkpoint_is_loaded_once_and_conditioning_is_inferred(self):
        args = training_args("--model-variant", "sam_per_band", "--sam-checkpoint", "/tmp/sam.pth")
        original = TinySAM(film=True)
        with patch.object(
            pipeline, "build_sam_cellect2d", return_value=TinySAM(film=True)
        ) as factory:
            model, weights, variant = self.build(args, original.state_dict())
        self.assertEqual(variant, "sam_per_band")
        self.assertTrue(args.sam_decoder_film)
        self.assertIsNone(factory.call_args.kwargs["checkpoint"])
        for key, value in original.state_dict().items():
            torch.testing.assert_close(model.state_dict()[key], value)
        self.assertEqual(weights.style_router_loss_weight, 0)
        with patch.object(pipeline, "build_sam_cellect2d", return_value=TinySAM()) as factory:
            self.build(args, {})
        self.assertEqual(factory.call_args.kwargs["checkpoint"], Path("/tmp/sam.pth"))

    def test_partial_conditioning_load_allows_only_new_modules_and_resume_is_strict(self):
        args = training_args("--model-variant", "sam_per_band", "--sam-decoder-film")
        state = TinySAM().state_dict()
        with patch.object(
            pipeline, "build_sam_cellect2d", side_effect=lambda *a, **k: TinySAM(film=True)
        ):
            self.build(args, state)
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                self.build(args, {k: v for k, v in state.items() if k != "encoder.weight"})
            args.resume = "last.pt"
            with self.assertRaises(RuntimeError):
                self.build(args, state)

    def test_compile_then_ddp_for_training_only_and_fallback_models_are_retained(self):
        args = training_args("--model-variant", "sam_per_band")
        order = []

        def mark(name):
            def wrapped(model, *a, **kw):
                order.append(name)
                return model

            return wrapped

        with (
            patch.object(pipeline, "build_sam_cellect2d", return_value=TinySAM()),
            patch.object(pipeline, "_compile_sam_mask_decoder_modules", side_effect=mark("mask")),
            patch.object(pipeline, "_compile_sam_runtime_model", side_effect=mark("runtime")),
            patch.object(pipeline, "_wrap_ddp", side_effect=mark("ddp")),
        ):
            self.build(args, {}, distributed=True)
            self.assertEqual(order, ["mask", "runtime", "ddp"])
            order.clear()
            args.mode = "eval"
            self.build(args, {}, distributed=True)
            self.assertEqual(order, ["mask", "runtime"])
        for variant, factory in [
            ("fused", "AstroUNet2D"),
            ("per_band", "MultiBandAstroCELLECT2D"),
            ("fused_encoder", "FusedEncoderMultiBandAstroCELLECT2D"),
        ]:
            args = training_args("--model-variant", variant)
            with patch.object(pipeline, factory, return_value=TinySAM()) as build:
                self.assertEqual(self.build(args, {})[2], variant)
                build.assert_called_once()

    def test_optimizer_groups_schedule_and_phase2_overrides(self):
        args = training_args(
            "--model-variant",
            "sam_per_band",
            "--sam-prompt-ir",
            "--lr",
            ".01",
            "--sam-encoder-lr",
            ".001",
            "--sam-prompt-ir-lr",
            ".05",
            "--epochs",
            "2",
            "--sam-lr-phase2-epoch",
            "1",
            "--sam-head-lr-after",
            ".002",
            "--sam-encoder-lr-after",
            "0",
            "--sam-decoder-lr-after",
            ".003",
        )
        optimizer, iteration, plateau, phase2 = pipeline.build_optimizer_and_scheduler(
            TinySAM(prompt=True), args, steps_per_epoch=4, device=CPU, is_main=False
        )
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertEqual(
            {g["name"] for g in optimizer.param_groups},
            {"head", "encoder", "sam_decoder", "prompt_ir"},
        )
        self.assertEqual(iteration.total_steps, 8)
        self.assertIsNone(plateau)
        self.assertEqual(
            phase2, {"head": 0.002, "encoder": 0.0, "sam_decoder": 0.003, "prompt_ir": 0.01}
        )
        args.model_variant = "fused"
        optimizer, iteration, plateau, phase2 = pipeline.build_optimizer_and_scheduler(
            nn.Linear(2, 1), args, steps_per_epoch=4, device=CPU, is_main=False
        )
        self.assertIsInstance(optimizer, torch.optim.Adam)
        self.assertIsNone(iteration)
        self.assertIsInstance(plateau, torch.optim.lr_scheduler.ReduceLROnPlateau)
        self.assertEqual(phase2, {})


class TinyDense(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(1, 8, 1)

    def forward(self, image):
        dense = self.head(image)
        return {"confidence": dense[:, :5], "shape": dense[:, 5:]}


class TinyTrainingData(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        return {
            "image": torch.full((1, 3, 3), float(index + 1)),
            "confidence": torch.full((3, 3), index % 5, dtype=torch.long),
        }


class TrainerLifecycleTests(unittest.TestCase):
    def make_trainer(self, path, *, stop=None, model=None):
        args = training_args(
            "--model-variant",
            "fused",
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--shape-loss-weight",
            "0",
            "--confidence-loss-mode",
            "ce_hard",
            "--keep-epoch-checkpoint",
            "1",
        )
        args.stop_after_epoch = stop
        model = TinyDense() if model is None else model
        optimizer, iteration, plateau, overrides = pipeline.build_optimizer_and_scheduler(
            model, args, steps_per_epoch=2, device=CPU, is_main=False
        )
        data = TinyTrainingData()
        loader = pipeline._make_dataloader(
            data,
            args,
            out_dir=path,
            rank=0,
            batch_size=2,
            shuffle=True,
            collate_fn=torch.utils.data.default_collate,
        )
        recs = records()
        bundle = pipeline.DataBundle(
            train_loader=loader,
            val_loader=loader,
            records=recs,
            train_records=recs[:4],
            val_records=recs[4:],
            root=path,
        )
        return pipeline.Trainer(
            args,
            model,
            data=bundle,
            weights=pipeline.build_loss_weights(args),
            device=CPU,
            out_dir=path / "metrics",
            checkpoint_dir=path / "weights",
            optimizer=optimizer,
            sam_iteration_scheduler=iteration,
            plateau_scheduler=plateau,
            sam_phase2_lr_overrides=overrides,
        )

    def test_real_epoch_checkpoints_full_legacy_resume_and_monitoring_rng(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            torch.manual_seed(21)
            initial = copy.deepcopy(TinyDense().state_dict())
            uninterrupted = self.make_trainer(path / "whole")
            uninterrupted.model.load_state_dict(initial)
            uninterrupted.setup_monitoring(uninterrupted.build_metadata({"scaling": "stored"}))
            uninterrupted.fit()
            first = self.make_trainer(path / "split", stop=1)
            first.model.load_state_dict(initial)
            first.setup_monitoring(first.build_metadata(None))
            first.fit()
            checkpoint = load_cellect_checkpoint(first.checkpoint_dir / "last.pt")
            self.assertEqual(checkpoint["training_state"]["next_epoch"], 1)
            self.assertEqual(checkpoint["training_state"]["global_step"], 2)
            self.assertEqual(
                os.stat(first.checkpoint_dir / "last.pt").st_ino,
                os.stat(first.checkpoint_dir / "epoch_0001.pt").st_ino,
            )
            self.assertTrue((first.checkpoint_dir / "best.pt").is_file())
            self.assertTrue((first.out_dir / "run_config.json").is_file())
            self.assertEqual(
                json.loads((first.out_dir / "run_config.json").read_text()),
                json.loads((first.checkpoint_dir / "run_config.json").read_text()),
            )
            resumed = self.make_trainer(path / "split")
            resumed.model.load_state_dict(checkpoint["model"])
            saved_loss = {
                **checkpoint["loss_weights"],
                **dict.fromkeys(LEGACY_LOSS_WEIGHT_KEYS, 123),
            }
            del saved_loss["confidence_cumulative_weight"]
            resumed.resume(checkpoint["training_state"], saved_loss)
            self.assertEqual(
                (resumed.start_epoch, resumed.global_step, resumed.best_val),
                (1, 2, checkpoint["val"]["total"]),
            )
            # Monitoring may consume any process RNG. Setup must put it back.
            expected = capture_rng(CPU)

            def noisy_monitoring(*a, **k):
                torch.rand(5)
                random.random()
                np.random.rand()
                return None

            with patch.object(pipeline, "_init_wandb_or_disable", side_effect=noisy_monitoring):
                resumed.setup_monitoring(resumed.build_metadata(None))
            after = capture_rng(CPU)
            torch.testing.assert_close(after["torch"], expected["torch"], rtol=0, atol=0)
            self.assertEqual(after["python"], expected["python"])
            np.testing.assert_array_equal(after["numpy"][1], expected["numpy"][1])
            self.assertIsNone(resumed.resume_rng)
            resumed.fit()
            self.assertEqual(resumed.global_step, 4)
            for a, b in zip(uninterrupted.model.parameters(), resumed.model.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertEqual(
                uninterrupted.plateau_scheduler.state_dict(), resumed.plateau_scheduler.state_dict()
            )
            for a, b in zip(
                uninterrupted.optimizer.state.values(), resumed.optimizer.state.values()
            ):
                for key in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            self.assertEqual(
                load_cellect_checkpoint(first.checkpoint_dir / "epoch_0001.pt")["epoch"], 0
            )
            self.assertNotEqual(
                os.stat(first.checkpoint_dir / "last.pt").st_ino,
                os.stat(first.checkpoint_dir / "epoch_0001.pt").st_ino,
            )
            with self.assertRaisesRegex(ValueError, "unchanged loss"):
                resumed.resume(
                    checkpoint["training_state"], {**saved_loss, "shape_outer_weight": 999.0}
                )
            resumed.close(0)

    def test_sam_phase2_freezes_proposal_and_encoder_and_is_checkpointed(self):
        args = training_args(
            "--model-variant",
            "sam_per_band",
            "--epochs",
            "2",
            "--sam-lr-phase2-epoch",
            "1",
            "--sam-head-lr-after",
            "0",
            "--sam-encoder-lr-after",
            "0",
            "--sam-decoder-lr-after",
            ".001",
        )
        model = TinySAM()
        optimizer, iteration, plateau, overrides = pipeline.build_optimizer_and_scheduler(
            model, args, steps_per_epoch=1, device=CPU, is_main=False
        )
        bundle = pipeline.DataBundle(train_loader=[{}], val_loader=[{}])
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            trainer = pipeline.Trainer(
                args,
                model,
                data=bundle,
                weights=LossWeights(),
                device=CPU,
                out_dir=Path(tmp),
                checkpoint_dir=Path(tmp),
                optimizer=optimizer,
                sam_iteration_scheduler=iteration,
                plateau_scheduler=plateau,
                sam_phase2_lr_overrides=overrides,
            )

            def run(*a, **kw):
                kw["scheduler_step"]()
                return {"total": 1.0}

            with (
                patch.object(pipeline, "run_epoch", side_effect=run) as train,
                patch.object(pipeline, "validate_epoch", return_value=({"total": 1.0}, {})),
            ):
                trainer.fit()
            first, second = [call.kwargs for call in train.call_args_list]
            self.assertFalse(first["freeze_sam_proposal"])
            self.assertFalse(first["freeze_sam_encoder"])
            self.assertTrue(second["freeze_sam_proposal"])
            self.assertTrue(second["freeze_sam_encoder"])
            self.assertEqual(second["weights"].confidence_outer_weight, 0)
            self.assertEqual(second["weights"].offset_loss_weight, 0)
            self.assertTrue(second["weights"].detach_mask_prompt_shapes)
            checkpoint = load_cellect_checkpoint(Path(tmp) / "last.pt")
            self.assertTrue(checkpoint["training_state"]["phase2_applied"])
            self.assertEqual(
                checkpoint["training_state"]["scheduler"]["group_base_lrs"],
                overrides,
            )

    def test_profiler_patches_extracted_runtime_and_keeps_archived_checkpoints_separate(self):
        from scripts import profile_zarr_training as profile

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp)
            trainer = self.make_trainer(path / "unused")
            config = path / "run_config.json"
            config.write_text(json.dumps({"args": vars(trainer.args)}))
            original_parse = profile.train._parse_training_args
            original_epoch = pipeline.run_epoch

            def profile_main():
                args = profile.train._parse_training_args()
                self.assertEqual(args.checkpoint_dir, str(path / "profile" / "checkpoints"))
                pipeline.run_epoch(trainer.model, trainer.data.train_loader, device=CPU)

            def consume_epoch(_model, loader, **kwargs):
                list(loader)
                return {"mask_prompts": 0.0}

            with (
                patch(
                    "sys.argv",
                    [
                        "profile_zarr_training.py",
                        "--config",
                        str(config),
                        "--output",
                        str(path / "profile"),
                        "--device",
                        "cpu",
                        "--warmup",
                        "0",
                        "--steps",
                        "1",
                    ],
                ),
                patch.object(profile.train, "main", side_effect=profile_main),
                patch.object(pipeline, "run_epoch", side_effect=consume_epoch) as epoch,
            ):
                profile.main()
                self.assertIs(pipeline.run_epoch, epoch)
            self.assertIs(profile.train._parse_training_args, original_parse)
            self.assertIs(pipeline.run_epoch, original_epoch)
            result = json.loads((path / "profile" / "summary.rank0.json").read_text())
            self.assertEqual(result["steps"], 1)
            self.assertEqual(result["samples"], 2)

    def test_eval_uses_clean_apis_and_writes_detection_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            trainer = self.make_trainer(Path(tmp))
            trainer.out_dir.mkdir(parents=True)
            trainer.args.mode = "eval"
            with (
                patch.object(
                    pipeline, "validate_epoch", return_value=({"total": 1.0}, {})
                ) as validate,
                patch.object(pipeline, "_write_eval_sources_csv", return_value=3) as csv,
                patch.object(pipeline, "_write_linking_metrics_json", return_value=True),
            ):
                result = trainer.evaluate()
            self.assertEqual(result["detection"]["sources_csv_rows"], 3)
            self.assertTrue((trainer.out_dir / "eval_metrics.json").is_file())
            self.assertFalse(validate.call_args.kwargs["distributed"])
            self.assertNotIn("triplet_loss_fn", validate.call_args.kwargs)
            self.assertNotIn("use_ex_link_postprocess", csv.call_args.kwargs)

    def test_archived_recipe_ignores_removed_keys_and_phase2_validation_is_early(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run_config.json"
            path.write_text(
                json.dumps(
                    {
                        "args": {
                            "enable_triplet": True,
                            "enable_pu_self_training": True,
                            "disable_ex_loss": False,
                            "seg_loss_weight": 9,
                            "batch_size": 3,
                        }
                    }
                )
            )
            args = training_args("--recipe-config", str(path))
        self.assertEqual(args.batch_size, 3)
        for name in (
            "enable_triplet",
            "enable_pu_self_training",
            "disable_ex_loss",
            "seg_loss_weight",
        ):
            self.assertFalse(hasattr(args, name))
        with self.assertRaisesRegex(ValueError, "sam-lr-phase2-epoch"):
            training_args("--sam-head-lr-after", "0")


if __name__ == "__main__":
    unittest.main()
