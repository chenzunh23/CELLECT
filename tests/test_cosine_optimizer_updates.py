"""Check the LR used by each synchronized AdamW update and by its next resumed update."""
import copy
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from astro_train_ops import LossWeights, run_epoch
from tests.test_training_pipeline import TinyDense, training_args
from utils.trainer import build_optimizer_and_scheduler
from utils.train_eval_utils import HoldCosineIterationLR


def test_cosine_update_bounds_and_restore():
    args = training_args("--model-variant", "sam_per_band", "--sam-lr-schedule", "hold_cosine_iter",
                         "--sam-warmup-ratio", "0", "--sam-lr-phase2-epoch", "-1",
                         "--sam-lr-hold-epochs", "1", "--sam-lr-floor-epoch", "3")
    def build():
        return build_optimizer_and_scheduler(TinyDense(), args, steps_per_epoch=2,
                                             device=torch.device("cpu"), is_main=False)[:2]
    opt, sched = build()
    peak = opt.param_groups[0]["lr"]
    assert (sched.hold_steps, sched.floor_step) == (2, 6)
    lrs = []
    for _ in range(7):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
        if sched.step_count == 3:
            state = copy.deepcopy(sched.state_dict())
    assert lrs[:2] == [peak, peak]
    assert peak > lrs[2] > lrs[3] > lrs[4] > lrs[5]
    assert lrs[5:] == pytest.approx([peak/3, peak/3])
    restored_opt, restored = build()
    restored.load_state_dict(state)
    assert restored.step_count == 3
    for expected in lrs[3:]:
        assert restored_opt.param_groups[0]["lr"] == expected
        restored_opt.step()
        restored.step()
    args.sam_lr_hold_steps, args.sam_lr_floor_step = 3, 9
    _, override = build()
    assert (override.hold_steps, override.floor_step) == (3, 9)
    with pytest.raises(ValueError, match="hold_steps"):
        override.load_state_dict(state)


def _ddp_worker(rank, init_file):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + init_file, rank=rank, world_size=2)
    try:
        torch.manual_seed(19)
        model = DistributedDataParallel(TinyDense())
        reference = copy.deepcopy(model.module)
        def optimizer_for(module):
            return torch.optim.AdamW([dict(name="head", params=module.parameters())], lr=.02)
        opt, ref_opt = optimizer_for(model), optimizer_for(reference)
        sched = HoldCosineIterationLR(opt, 1, 3, 1/3)
        x = torch.arange(40, dtype=torch.float32).reshape(40, 1, 1, 1) / 40
        y = (torch.arange(40) % 5).reshape(40, 1, 1)
        batch = dict(image=x.chunk(2)[rank], confidence=y.chunk(2)[rank])
        logged = []
        weights = LossWeights(confidence_loss_mode="ce_hard", shape_outer_weight=0, mask_supervision_weight=0)
        run_epoch(model, [batch]*4, optimizer=opt, scheduler_step=sched.step, device=torch.device("cpu"),
                  center_radius_px=2, weights=weights, distributed=True, show_progress=False,
                  iteration_log_interval=1, iteration_log_fn=lambda metrics, step: logged.append((step, metrics["lr"])))
        assert [step for step, lr in logged] == [1, 2, 3, 4]
        assert [lr for step, lr in logged] == pytest.approx([.02, .02*2/3, .02/3, .02/3])
        assert sched.step_count == 4
        assert int(next(iter(opt.state.values()))["step"]) == 4
        ref_sched = HoldCosineIterationLR(ref_opt, 1, 3, 1/3)
        run_epoch(reference, [dict(image=x, confidence=y)]*4, optimizer=ref_opt, scheduler_step=ref_sched.step,
                  device=torch.device("cpu"), center_radius_px=2, weights=weights, show_progress=False)
        for a, b in zip(model.module.parameters(), reference.parameters()):
            torch.testing.assert_close(a, b)
    finally:
        dist.destroy_process_group()


def test_two_ranks_one_update_per_pair_of_batches(tmp_path):
    mp.spawn(_ddp_worker, args=(str(Path(tmp_path)/"init"),), nprocs=2)
