# 短时训练性能复测

`profile_zarr_training.py` 从旧 run_config 读取设置，复用原训练的模型、数据、
sampler、loss、反向和优化器。仅在独立新目录运行指定步数，不评估、不写
checkpoint、不启用 W&B。默认从 SAM 初始化；`--checkpoint` 可选择已有权重，
不会恢复优化器。`--epoch-index` 设置 sampler 和 mask/prompt curriculum，
不模拟后期 LR 或冻结策略；用于比较时选择第一个 mask 激活的 epoch。

从 CELLECT 根目录运行（目录必须是新的，先确认指定 GPU 空闲）：

```bash
PROFILE_PY=/home/czh23/miniconda3/envs/cellect/bin/python
PROFILE_CONFIG=/data/czh23/ckpts/hsc_prediction_dynamics_1127/run_config.json
PROFILE_OUT=/home/czh23/analysis/2026-12/2026-12-04/zarr_training_profile
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

CUDA_VISIBLE_DEVICES=0 "$PROFILE_PY" -u scripts/profile_zarr_training.py \
  --config "$PROFILE_CONFIG" --output "$PROFILE_OUT/retest_on" \
  --eager --warmup 6 --steps 12
CUDA_VISIBLE_DEVICES=0 "$PROFILE_PY" -u scripts/profile_zarr_training.py \
  --config "$PROFILE_CONFIG" --output "$PROFILE_OUT/retest_off" \
  --eager --warmup 6 --steps 12 --mask-off

CUDA_VISIBLE_DEVICES=0 "$PROFILE_PY" -u scripts/profile_zarr_training.py \
  --config "$PROFILE_CONFIG" --output "$PROFILE_OUT/retest_trace" \
  --eager --warmup 6 --steps 3 --trace
"$PROFILE_PY" scripts/summarize_cuda_training_trace.py "$PROFILE_OUT/retest_trace/trace.rank0.json"
```

- 去掉 `--eager` 可按训练配置测试 compile，注意不同的尾批形状仍可能触发重编译。
- 在 `--` 后传原训练参数，如 `--root ... --batch-size 20`；压缩版与原始版
  逐步对比时保持同一 split、batch、worker、seed，并核对 sample identity 摘要。
- 双卡短测可在脚本名前添加 `-m torch.distributed.run --standalone --nproc_per_node=2`，
  设置 `CUDA_VISIBLE_DEVICES=0,1`。批量是每 rank 的图片数，请预留显存并确认两卡都空闲。
- throughput 与 trace 分开测。CUPTI trace 的 kernel 活跃时间不等于 SM 或 Tensor Core
  利用率；真实硬件计数器需要 Nsight 权限。若管理员已允许，可用 Nsight Systems
  GPU metrics 或 Nsight Compute 的 Tensor pipe 计数器。使用 Nsight 包装时可加
  `--cuda-profiler-range`，按 cudaProfilerStart/Stop 限定测量窗口。

### 预测 mask 二阶矩的融合路径

Hopper CUDA + Triton、单候选、128×128 logits → 512×512、布尔有效区时，
训练默认使用融合二阶矩前后向。CPU、多候选、其他尺寸/设备和确定性模式仍走
原 PyTorch checkpoint 路径。不改变插值、训练标签或 mask 候选选择。
需要做同样本 A/B 或临时回退时，在启动命令前加
`CELLECT_FUSED_NATIVE_MOMENT=0`。首次 Triton 编译不应计入稳态耗时。
