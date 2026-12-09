"""Preview or start a fresh training run based on archived November settings."""

import argparse
from datetime import date
import json
import os
from pathlib import Path
import re
import shlex
import sys
from functools import lru_cache


REPO = Path(__file__).resolve().parents[1]
CKPTS = Path('/data/czh23/ckpts')
ANALYSIS = Path('/data/czh23/analysis')
NOV = ANALYSIS / '2026-11'
PRESETS = {
    'hsc-manhattan-1105': 'sam_vit_b_hsc_mahattan_1105',
    'hsc-manhattan-1107': 'sam_vit_b_hsc_manhattan_fixed_1107',
    'hsc-no-mask-1107': 'sam_vit_b_hsc_manhattan_no_mask_1107',
    'hsc-psfee-1108': 'sam_vit_b_hsc_psf_ee_fixed_1108',
    'sky-manhattan-1106': 'sam_vit_b_sky_mahattan_1106',
    'sky-blue-1109': 'sam_vit_b_sky_dense_1109',
    'sky-fusion-1111': 'sam_vit_b_sky_dense_confidence_fusion_constant_1111',
    'hsc-mask-1111': 'sam_vit_b_hsc_mask_fixed_1111',
    'sky-heatmap-fusion-1110': 'sam_vit_b_sky_dense_heatmap_fusion_constant_1110',
    'abell-heatmap-blue-1112': 'sam_vit_b_abell_new_mask_heatmap_blue_1112',
    'sky-heatmap-no-fusion-1113': 'sam_vit_b_sky_dense_heatmap_no_fusion_1113',
    'sky-psfee-ordinal-1114': 'sam_vit_b_sky_psf_ee_fusion_1114',
    'sky-psfee-heatmap-1114': 'sam_vit_b_sky_heatmap_psf_ee_fusion_1114',
    'hsc-heatmap-1116': 'sam_vit_b_hsc_heatmap_normal_weight_1116',
    'sky-focal-1118': 'sam_vit_b_sky_heatmap_focal_fusion_1118',
    'sky-high-encoder-1118': 'sam_vit_b_sky_heatmap_fusion_high_enc_1118',
    'hsc-prediction-1127': 'hsc_prediction_dynamics_1127',
    'sky-prediction-1127': 'sky_prediction_dynamics_1127_2gpu',
}
# Existing, identified mirrors of the same prepared dataset only.
MIRRORS = {
    '/nvme0/zc/scarlet/training_zarr_hsc_manhattan_coordinate_fixed/zarr':
        NOV / '2026-11-09/training_zarr_hsc_manhattan_coordinate_fixed/compressed_zarr',
}


@lru_cache(maxsize=None)
def has_stores(path):
    from utils.cold_zarr import is_cold_zarr, iter_zarr_stores

    if not path.is_dir() and not (is_cold_zarr(path) and path.is_file()):
        return False
    return any(store.is_file() if is_cold_zarr(store) else (store / '.zgroup').is_file()
               for store in iter_zarr_stores(path))


def dataset(value, override=None):
    if override:
        return override.expanduser().resolve()
    p = Path(value.rstrip('/')).expanduser()
    mirror = MIRRORS.get(str(p))
    compressed = p.with_name('compressed_zarr') if p.name == 'zarr' else None
    return next((path for path in (p, mirror, compressed) if path and has_stores(path)), p)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('preset', nargs='?', help='Alias, or name of a checkpoint directory under /data/czh23/ckpts')
    p.add_argument('--list', action='store_true')
    p.add_argument('--list-archived', action='store_true', help='Show all dated November runs with a saved config')
    p.add_argument('--run-name', help='Fresh run name, shared by metrics and checkpoint directories')
    p.add_argument('--gpus', default='0,1')
    p.add_argument('--root', type=Path, help='Explicit replacement Zarr, if using a new dataset or the old one is unavailable')
    p.add_argument('--hsc-root', type=Path)
    p.add_argument('--space-root', type=Path)
    p.add_argument('--train-file', type=Path)
    p.add_argument('--val-file', type=Path)
    p.add_argument('--sam-init', choices=('pretrained', 'random'),
                   help='Override the archived SAM initialization strategy')
    p.add_argument('--sam-checkpoint', type=Path)
    p.add_argument('--psf-ee-root', type=Path)
    p.add_argument('--trace-script', type=Path)
    p.add_argument('--trace-probes', type=Path)
    p.add_argument('--init-from', type=Path, help='Optional weights-only initialization; does not resume optimizer')
    p.add_argument('--wandb-mode', choices=('online', 'offline', 'disabled'), default='offline')
    p.add_argument('--launch', action='store_true', help='Actual launch (default: print and validate only)')
    args, extra = p.parse_known_args()
    if extra and extra.pop(0) != '--':
        p.error('Place overrides for astro_train_eval.py after --')
    if args.list:
        for alias, actual in PRESETS.items():
            print(f'{alias:29} {actual}')
        return
    if args.list_archived:
        for config in sorted(CKPTS.glob('*/run_config.json')):
            if re.search(r'(?:^|_)11(?:0[1-9]|[12][0-9]|30)(?:_|$)', config.parent.name):
                print(config.parent.name)
        return
    if not args.preset or not args.run_name or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', args.run_name):
        p.error('Supply a preset and a fresh --run-name (letters, numbers, dot, hyphen, underscore)')
    gpus = args.gpus.split(',')
    if len(gpus) != len(set(gpus)) or not all(x.isdecimal() for x in gpus):
        p.error('Use distinct comma-separated GPU numbers')
    actual = PRESETS.get(args.preset, args.preset)
    if Path(actual).name != actual or actual in ('.', '..'):
        p.error('Preset must be a directory name, not a path')
    config = CKPTS / actual / 'run_config.json'
    if not config.is_file():
        p.error(f'No archived configuration: {config}')
    source = json.loads(config.read_text())['args']
    if source.get('data_format') != 'zarr':
        p.error('This launcher only supports Zarr training recipes')
    today = date.today()
    output = ANALYSIS / today.strftime('%Y-%m') / today.isoformat() / 'training' / args.run_name
    checkpoint_dir = CKPTS / args.run_name
    if output.exists() or checkpoint_dir.exists():
        p.error(f'Choose a fresh run name: {output} or {checkpoint_dir} already exists')
    sys.path.insert(0, str(REPO))
    paths = {}
    roots = (('--root','root',args.root), ('--hsc-zarr-root','hsc_zarr_root',args.hsc_root),
             ('--space-zarr-root','space_zarr_root',args.space_root))
    split = any(override or source.get(key) for _, key, override in roots[1:])
    for flag, key, override in roots:
        if override is not None or source.get(key):
            # With split roots the common root is not used for store discovery.
            paths[flag] = (Path(override or source[key]).expanduser() if flag == '--root' and split
                           else dataset(source.get(key) or '', override))
    sam_init = args.sam_init or source.get('sam_init')
    if sam_init == 'random' and (args.sam_checkpoint or args.init_from):
        p.error('--sam-init random conflicts with --sam-checkpoint and --init-from')
    for flag, key, override in (('--train-patches-file','train_patches_file',args.train_file),
                               ('--val-patches-file','val_patches_file',args.val_file),
                               ('--sam-checkpoint','sam_checkpoint',args.sam_checkpoint),
                               ('--checkpoint','checkpoint',args.init_from),
                               ('--heatmap-psf-ee-root','heatmap_psf_ee_root',args.psf_ee_root),
                               ('--prediction-trace-script','prediction_trace_script',args.trace_script),
                               ('--prediction-trace-probes','prediction_trace_probes',args.trace_probes)):
        if sam_init == 'random' and flag in ('--sam-checkpoint', '--checkpoint'):
            continue
        if override is not None or source.get(key):
            paths[flag] = Path(override or source[key]).expanduser()
    zarr_flags = {flag for flag, _, _ in roots}
    protected = {'--recipe-config', '--out-dir', '--checkpoint-dir', '--wandb-run-name', '--resume', '--mode',
                 '--wandb-mode', '--checkpoint', *zarr_flags, *paths}
    if any(token.split('=')[0] in protected for token in extra):
        p.error('Use named launcher options for paths and run identity; -- is for training overrides only')
    for flag, path in paths.items():
        if flag == '--root' and split:
            continue
        expected = (has_stores(path) if flag in zarr_flags else
                    path.is_dir() if flag == '--heatmap-psf-ee-root' else path.is_file())
        if not expected:
            p.error(f'{flag}: no usable input at {path}; provide the existing input explicitly')
    argv = [sys.executable]
    if len(gpus) > 1:
        argv += ['-m','torch.distributed.run','--standalone', f'--nproc-per-node={len(gpus)}']
    argv += [str(REPO / 'astro_train_eval.py'), '--recipe-config', str(config),
             '--out-dir', str(output), '--checkpoint-dir', str(checkpoint_dir), '--wandb-run-name', args.run_name,
             '--wandb-mode', args.wandb_mode, '--save-optimizer-state', '--ckpt-interval', '-1']
    if args.sam_init:
        argv += ['--sam-init', args.sam_init]
    for flag, path in paths.items():
        argv += [flag, str(path)]
    argv += extra
    from astro_train_eval import _parse_training_args
    _parse_training_args(argv[argv.index(str(REPO/'astro_train_eval.py')) + 1:])
    print(f'CUDA_VISIBLE_DEVICES={args.gpus} {shlex.join(argv)}', flush=True)
    if args.launch:
        os.chdir(REPO)
        env = {**os.environ, 'CUDA_DEVICE_ORDER':'PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES':args.gpus}
        for key in ('WANDB_RUN_ID', 'WANDB_RESUME'):
            env.pop(key, None)
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            env.setdefault(key, '1')
        os.execve(argv[0], argv, env)


if __name__ == '__main__':
    main()
