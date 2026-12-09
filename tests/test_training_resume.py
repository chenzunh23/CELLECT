import copy
import random
import numpy as np
import unittest
from unittest.mock import Mock, patch
import torch
from utils.train_eval_utils import WarmupStepIterationLR
from utils.training_resume import gather_rng, load_cellect_checkpoint, training_state, restore_training


def build():
    model=torch.nn.Linear(3,2)
    optim=torch.optim.AdamW([{'params':list(model.parameters()),'name':'head'}],lr=.01)
    sched=WarmupStepIterationLR(optim,total_steps=8,warmup_steps=2,drop_steps=(5,7),drop_gamma=.1)
    return model,optim,sched


def update(model,optim,sched):
    x=torch.randn(4,3)*(random.random()+np.random.random())
    optim.zero_grad(set_to_none=True);model(x).square().mean().backward();optim.step();sched.step()


def test_full_resume_matches_uninterrupted_adam_and_rng(tmp_path):
    torch.manual_seed(3);random.seed(4);np.random.seed(5)
    model,optim,sched=build()
    for _ in range(3):update(model,optim,sched)
    payload=dict(model=copy.deepcopy(model.state_dict()),training_state=training_state(optim,sched,
        epoch=0,global_step=3,best_val=.5,rng_states=gather_rng(torch.device('cpu')),
        train_digest='fixed',loader_length=3,phase2_applied=False))
    path=tmp_path/'last.pt';torch.save(payload,path)
    for _ in range(3):update(model,optim,sched)
    saved=load_cellect_checkpoint(path);resumed,ro,rs=build();resumed.load_state_dict(saved['model'])
    progress=restore_training(saved['training_state'],ro,rs,device=torch.device('cpu'),train_digest='fixed',loader_length=3)
    assert progress==(1,3,.5,False)
    for _ in range(3):update(resumed,ro,rs)
    for a,b in zip(model.parameters(),resumed.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert sched.state_dict()==rs.state_dict()
    for a,b in zip(optim.state.values(),ro.state.values()):
        for key in ('step','exp_avg','exp_avg_sq'):torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)


def test_resume_rejects_changed_schedule_and_data():
    _,o,s=build();state=training_state(o,s,epoch=0,global_step=0,best_val=1,
        rng_states=gather_rng(torch.device('cpu')),train_digest='fixed',loader_length=3,phase2_applied=False)
    with unittest.TestCase().assertRaisesRegex(ValueError,'same ordered'):
        restore_training(state,o,s,device=torch.device('cpu'),train_digest='other',loader_length=3)
    s.total_steps=9
    with unittest.TestCase().assertRaisesRegex(ValueError,'schedule mismatch'):
        restore_training(state,o,s,device=torch.device('cpu'),train_digest='fixed',loader_length=3)


def test_wandb_resume_keeps_old_steps_and_failure_status():
    from astro_train_eval import _finish_wandb_run, _log_training_wandb

    run = Mock(starting_step=36501)
    _log_training_wandb(run, {'iteration': 36500}, step=36500)
    run.log.assert_not_called()
    _log_training_wandb(run, {'iteration': 36501}, step=36501, commit=False)
    run.log.assert_called_once_with({'iteration': 36501}, step=36501, commit=False)
    run.finish.side_effect = BrokenPipeError
    _finish_wandb_run(run, exit_code=130)
    run.finish.assert_called_once_with(exit_code=130)


def test_wandb_must_not_silently_disable():
    from argparse import Namespace
    from pathlib import Path
    from astro_train_eval import _init_wandb_or_disable

    args = Namespace(wandb_mode='online', wandb_project='test', wandb_entity=None, wandb_run_name=None)
    with patch.dict('os.environ', {'WANDB_RESUME': 'must'}), patch(
            'astro_train_eval.wandb.init', side_effect=RuntimeError('unavailable')):
        with unittest.TestCase().assertRaisesRegex(RuntimeError, 'WANDB_RESUME=must'):
            _init_wandb_or_disable(args, out_dir=Path('/tmp/test'), metadata={}, is_main=True)


def test_recipe_preserves_settings_without_reusing_run_or_outputs(tmp_path):
    import json
    from astro_train_eval import _checkpoint_output_directory, _parse_training_args

    cfg = tmp_path / 'run_config.json'
    cfg.write_text(json.dumps({'args': {'mode': 'eval', 'out_dir': 'old-metrics', 'checkpoint_dir': 'old-ckpts',
        'resume': 'old-last.pt', 'checkpoint': 'old-init.pt', 'wandb_run_name': 'old-run',
        'confidence_cumulative_weight': .25, 'keep_epoch_checkpoint': [99], 'batch_size': 24,
        'mask_area_ratio_lower': .05, 'mask_area_ratio_upper': 2.0}}))
    args = _parse_training_args(['--recipe-config', str(cfg), '--wandb-run-name', 'new-run', '--batch-size', '12'])
    assert args.mode == 'train' and args.wandb_run_name == 'new-run'
    assert not (args.resume or args.checkpoint or args.checkpoint_dir or args.keep_epoch_checkpoint)
    assert args.out_dir != 'old-metrics' and args.confidence_cumulative_weight == .25 and args.batch_size == 12
    assert (args.mask_moment_weight, args.mask_hsc_area_ratio_lower, args.mask_hsc_area_ratio_upper) == (0., .05, 2.)
    with patch.dict('os.environ', {'CELLECT_CHECKPOINT_ROOT': str(tmp_path / 'ckpts')}):
        assert _checkpoint_output_directory(args, tmp_path / 'analysis') == tmp_path / 'ckpts' / 'new-run'
        assert _checkpoint_output_directory(args, tmp_path / 'ckpts' / 'legacy') == tmp_path / 'ckpts' / 'legacy'
        args.mode = 'eval'
        assert _checkpoint_output_directory(args, tmp_path / 'eval') == tmp_path / 'eval'


def test_checkpoint_directory_rejects_parallel_and_fresh_writers(tmp_path):
    from astro_train_eval import _lock_checkpoint_output

    target = tmp_path / 'checkpoints'
    with _lock_checkpoint_output(target, None):
        with unittest.TestCase().assertRaises(BlockingIOError):
            _lock_checkpoint_output(target, None)
        last = target / 'last.pt'
        last.touch()
    with unittest.TestCase().assertRaises(FileExistsError):
        _lock_checkpoint_output(target, None)
    with _lock_checkpoint_output(target, last):
        assert last.is_file()


def test_proposal_detection_controls_are_preserved():
    from astro_train_eval import main

    class ReadyToStart(Exception):
        pass

    for mode, cli, expected_threshold, expected_radius in [
        ('ordinal', [], 2., 1), ('heatmap', [], .5, 1),
        ('heatmap', ['--confidence-threshold', '.15', '--nms-radius', '3'], .15, 3),
    ]:
        argv = ['astro_train_eval.py', '--model-variant', 'sam_per_band', '--data-format', 'zarr',
                '--proposal-mode', mode, *cli]
        with patch('sys.argv', argv), patch('astro_train_eval._setup_distributed', side_effect=ReadyToStart) as setup:
            with unittest.TestCase().assertRaises(ReadyToStart):
                main()
        args = setup.call_args.args[0]
        assert (args.confidence_threshold, args.nms_radius) == (expected_threshold, expected_radius)


if __name__=='__main__':
    from pathlib import Path
    import tempfile
    with tempfile.TemporaryDirectory() as d:test_full_resume_matches_uninterrupted_adam_and_rng(Path(d))
    test_resume_rejects_changed_schedule_and_data()
    test_wandb_resume_keeps_old_steps_and_failure_status()
    test_wandb_must_not_silently_disable()
    with tempfile.TemporaryDirectory() as d:test_recipe_preserves_settings_without_reusing_run_or_outputs(Path(d))
    with tempfile.TemporaryDirectory() as d:test_checkpoint_directory_rejects_parallel_and_fresh_writers(Path(d))
    test_proposal_detection_controls_are_preserved()
    print('7 checkpoint/W&B/proposal CLI tests passed')
