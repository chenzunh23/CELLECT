import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


REPO = Path(__file__).resolve().parents[1]


class TrainingShellTests(unittest.TestCase):
    def test_historical_env_command_and_explicit_cli_precedence(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            for filename in ('train.txt', 'val.txt', 'sam.pth'):
                (path / filename).write_text('dummy\n')
            ckpt_root = path / 'ckpts'
            output_dir = ckpt_root / 'new-run'
            env = {'PATH': os.environ['PATH'], 'ROOT': str(path / 'dataset'),
                   'SAM_CKPT': str(path / 'sam.pth'), 'OUT': str(output_dir),
                   'TRAIN_FILE': str(path / 'train.txt'), 'VAL_FILE': str(path / 'val.txt'),
                   'CKPT_ROOT': str(ckpt_root), 'RESULTS_ROOT': str(path / 'analysis'),
                   'LOG_DIR': str(path / 'debug_logs'), 'DRY_RUN': '1', 'NPROC': '2',
                   'WANDB_RUN_NAME': 'fresh-run', 'BATCH_SIZE': '21', 'LR': '.00008', 'ENCODER_LR': '.00002',
                   'MASK_BCE_WEIGHT': '.9', 'MASK_PRED_IOU_WEIGHT': '.3', 'MASK_GT_EPOCHS': '54',
                   'MASK_PRED_EPOCHS': '60', 'CKPT_INTERVAL': '-1', 'DETECT_EVERY': '4',
                   'PROMPT_IR': '0', 'PROMPT_IR_IMAGE_CONDITIONING': '0', 'ADAM_STATE_LOG': '1',
                   'ADAM_STATE_LOG_INTERVAL': '77', 'SAVE_OPTIMIZER_STATE': '0',
                   'PROPOSAL_MODE': 'ordinal', 'IMAGE_FUSION': '1', 'CONFIDENCE_CUMULATIVE_WEIGHT': '.25',
                   'KEEP_EPOCH_CHECKPOINTS': '21 38', 'CONFIDENCE_THRESHOLD': '2.2', 'NMS_RADIUS': '2'}
            cmd = ['bash', 'scripts/train_mixed_zarr.sh', '--batch-size', '22']
            argv = shlex.split(subprocess.check_output(cmd, cwd=REPO, env=env, text=True))
            for flag, expected in {'--root': env['ROOT'], '--nproc_per_node': '2', '--lr': '.00008',
                                   '--sam-encoder-lr': '.00002', '--mask-bce-weight': '.9',
                                   '--mask-pred-iou-weight': '.3', '--mask-prompt-gt-epochs': '54',
                                   '--mask-prompt-pred-epoch': '60', '--detect-every': '4',
                                   '--ckpt-interval': '-1', '--adam-state-log-interval': '77',
                                   '--checkpoint-dir': str(output_dir), '--out-dir': str(path/'analysis'/'new-run'),
                                   '--confidence-cumulative-weight': '.25', '--confidence-threshold': '2.2',
                                   '--nms-radius': '2', '--wandb-run-name': 'fresh-run'}.items():
                self.assertEqual(argv[argv.index(flag) + 1], expected)
            self.assertEqual([argv[i+1] for i, x in enumerate(argv) if x == '--keep-epoch-checkpoint'], ['21', '38'])
            self.assertEqual([argv[i+1] for i, x in enumerate(argv) if x == '--batch-size'], ['21', '22'])
            for x in ('--no-sam-prompt-ir', '--no-sam-prompt-ir-image-conditioning', '--adam-state-log',
                      '--no-save-optimizer-state', '--image-fusion'):
                self.assertIn(x, argv)
            self.assertFalse((path/'debug_logs').exists())

    def test_console_log_streams_and_keeps_command_status(self):
        with tempfile.TemporaryDirectory() as temp:
            env = {**os.environ, 'AUTO_LOG': '1', 'LOG_FILE': str(Path(temp) / 'runner.log')}
            cmd = ['bash', '-c', 'source scripts/launch_logging.sh; cellect_start_log test; '
                   'exec bash -c "echo stdout-marker; echo stderr-marker >&2; exit 17"']
            proc = subprocess.run(cmd, cwd=REPO, env=env, text=True, capture_output=True)
            self.assertEqual(proc.returncode, 17)
            log = Path(env['LOG_FILE']).read_text()
            for s in ('stdout-marker', 'stderr-marker'):
                self.assertIn(s, proc.stdout)
                self.assertIn(s, log)


if __name__ == '__main__':
    unittest.main()
