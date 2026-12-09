"""Regression coverage for scratch initialization through the production training entry points."""
import json
import os
import shlex
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from sam_backbone.build import SAM_ENCODER_CONFIGS
from sam_backbone.model import build_sam_cellect2d
from utils.training_config import _parse_training_args, validate_training_args


def test_scratch_uses_no_checkpoint_and_preserves_head_initialization():
    # Exercise the actual factory at a small encoder width to keep this test CPU-only.
    cfg = dict(encoder_embed_dim=32, encoder_depth=1, encoder_num_heads=2, encoder_global_attn_indexes=(0,))
    with patch.dict(SAM_ENCODER_CONFIGS, small=cfg), patch("torch.load", side_effect=AssertionError("read weights")):
        def build(seed, random_init):
            torch.manual_seed(seed)
            return build_sam_cellect2d("small", image_size=32, random_init=random_init)

        model = build(7, True)
        scratch = model.encoder.image_encoder
        reference = build(7, False)
        torch.testing.assert_close(model.mask_decoder.mask_tokens.weight, reference.mask_decoder.mask_tokens.weight)
        assert not torch.equal(scratch.patch_embed.proj.weight, reference.encoder.image_encoder.patch_embed.proj.weight)
        assert torch.count_nonzero(scratch.blocks[0].attn.qkv.bias) == 0
        assert torch.count_nonzero(scratch.pos_embed) == 0
        torch.testing.assert_close(scratch.patch_embed.proj.weight, build(7, True).encoder.image_encoder.patch_embed.proj.weight)
        assert not torch.equal(scratch.blocks[0].attn.qkv.weight, build(8, True).encoder.image_encoder.blocks[0].attn.qkv.weight)
        with pytest.raises(ValueError, match="checkpoint"):
            build_sam_cellect2d(random_init=True, checkpoint="old.pth")


def test_old_recipe_can_start_from_scratch(tmp_path):
    path = tmp_path / "run_config.json"
    path.write_text(json.dumps({"args": {"model_variant": "sam_per_band", "sam_checkpoint": "old.pth",
                                         "sam_warmup_ratio": 0.0}}))
    argv = ["--recipe-config", str(path), "--sam-init", "random"]
    args = _parse_training_args(argv)
    validate_training_args(args)
    assert args.sam_checkpoint is None and args.sam_warmup_ratio == 0.03
    assert _parse_training_args(argv + ["--sam-warmup-ratio", ".08"]).sam_warmup_ratio == .08
    for flag in ("--sam-checkpoint", "--checkpoint"):
        with pytest.raises(ValueError, match="checkpoint"):
            validate_training_args(_parse_training_args(argv + [flag, "old.pth"]))


@pytest.mark.parametrize("use_env", [True, False])
def test_scratch_launcher_needs_no_weight_file(tmp_path, use_env):
    splits = tmp_path / "split"
    splits.write_text("patch\n")
    env = {"PATH": os.environ["PATH"], "DRY_RUN": "1", "TRAIN_FILE": str(splits), "VAL_FILE": str(splits)}
    cmd = ["bash", "scripts/train_mixed_zarr.sh"]
    if use_env:
        env["SAM_INIT"] = "random"
    else:
        cmd += ["--sam-init=random"]
    argv = shlex.split(subprocess.check_output(cmd, env=env, text=True, cwd=Path(__file__).resolve().parents[1]))
    args = _parse_training_args(argv[argv.index("astro_train_eval.py") + 1:])
    validate_training_args(args)
    assert args.sam_init == "random" and args.sam_checkpoint is None
    assert args.sam_warmup_ratio == .03
