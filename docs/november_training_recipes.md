# CELLECT：11 月训练配方与权重目录

如果要的是用 11 月常用的 `变量=值 bash ...` 写法复现 **12 月的实验配置**，见 [12 月训练：直接用 Bash 变量启动](december_bash_training.md)。

在 Opus 上使用 CELLECT 的 Python 环境。下列入口读取归档实验的 `run_config.json`，继承该次训练的 train/val split、采样、模型、loss 和学习率，**开启一个新实验，不接着旧 W&B run，也不默认从旧训练权重继续**。沿用的是历史配方与当前代码，包含目前的修复和数据加载优化，不保证数值逐步复现历史训练。

## 启动

```bash
cd /home/czh23/CELLECT
PY=/home/czh23/miniconda3/envs/cellect/bin/python

"$PY" scripts/launch_november_style.py --list
"$PY" scripts/launch_november_style.py --list-archived

# 预览并核对输入与输出路径，不占 GPU
"$PY" scripts/launch_november_style.py sky-fusion-1111 \
  --run-name sky_fusion_1111_rerun_$(date +%m%d_%H%M) --gpus 0,1 \
  -- --keep-epoch-checkpoint 21 --keep-epoch-checkpoint 38

# 确认 GPU 空闲后，加 --launch 才真正启动。示例：HSC 1111 Mask Fixed
"$PY" scripts/launch_november_style.py hsc-mask-1111 \
  --run-name hsc_mask_1111_rerun_$(date +%m%d_%H%M) --gpus 2,3 --wandb-mode online --launch \
  -- --keep-epoch-checkpoint 21 --keep-epoch-checkpoint 38
```

- `--gpus 3` 为单卡；`--gpus 2,3` 为双卡。GPU 编号只是示例，不会替你抢占或暂停现有训练。
- `--wandb-mode` 默认 `offline`；`online` 新建一条 W&B 记录。`--init-from /data/czh23/ckpts/.../epoch_0021.pt` 仅用于权重初始化。要恢复同一次训练，应使用该次训练的原命令、原配方及 `--resume /data/czh23/ckpts/<run>/last.pt`，不要用这个新实验入口。
- `--` 后可加训练参数。例：`-- --epochs 45 --keep-epoch-checkpoint 21 --keep-epoch-checkpoint 38`。历史 `epochs` 为 60；如只想先停在 e38、以后还按原学习率计划接着跑，用 `--stop-after-epoch 38`，不要改 `--epochs`。需要每三轮存一份可加 `--ckpt-interval 3`；这会改为周期存档而不是每轮滚动 `last.pt`。
- `--root`、`--hsc-root` / `--space-root`、`--train-file` 和 `--val-file` 是启动器选项，放在 `--` 之前。只自动选择已识别为原数据集的无损压缩 Zarr；不会把历史 Manhattan 标签、PSF-EE 标签或蓝端源选择相互替换。

## 预设怎么选

这里的「Ordinal」指五分类 weighted CE 训练、ordinal expectation 打分。它不是 12 月的 optional cumulative BCE；11 月归档预设不启用 cumulative loss。历史 Ordinal 筛选阈值为 2.0，Heatmap 的为 0.5；训练参数 `--confidence-threshold` 会改变训练期间评估与使用预测 prompt 时的筛选，单纯比较不同展示阈值时请在推理侧设置。

| 预设 | 历史配置的主要区别 | 输入预览 |
| --- | --- | --- |
| `hsc-manhattan-1105` | HSC Manhattan、Ordinal、早期几何 mask 约束 | 原 Zarr 缺失 |
| `hsc-manhattan-1107` | 1107 归档的 `fixed` 配方，Ordinal + mask | 原 Zarr 缺失 |
| `hsc-no-mask-1107` | Ordinal，mask warmup=60；不缩短 warmup 时，60 轮内不训 mask | 通过 |
| `hsc-psfee-1108` | HSC 的 PSF-EE 标签，仍是 Ordinal 输出 | 原 Zarr 缺失 |
| `sky-manhattan-1106` | 早期天基 Manhattan + Ordinal | 原 Zarr 缺失 |
| `sky-blue-1109` | COSMOS/Abell 蓝端数据口径、Ordinal、不做 image fusion | 通过 |
| `sky-fusion-1111` | 天基 Image Fusion、Ordinal、moment mask | 通过 |
| `hsc-mask-1111` | HSC New Mask / Mask Fixed，Ordinal、moment 权重 1、mask/Kron 面积软界 0.25–2 | 通过 |
| `sky-heatmap-fusion-1110` | 天基 Gaussian heatmap + image fusion；soft BCE、固定 σ=1.5 | 通过 |
| `abell-heatmap-blue-1112` | Abell Blue、新 mask、soft BCE heatmap、无 fusion | 通过 |
| `sky-heatmap-no-fusion-1113` | 天基 soft BCE heatmap、固定 σ=1.5、无 fusion | 通过 |
| `sky-psfee-ordinal-1114` | 天基 PSF-EE 标签，Ordinal + fusion | 通过 |
| `sky-psfee-heatmap-1114` | 天基 Heatmap + fusion，使用 PSF-EE 定标 σ | 通过 |
| `hsc-heatmap-1116` | HSC soft BCE heatmap、无 fusion、moment 权重 0.3 | 通过 |
| `sky-focal-1118` | 天基 Heatmap + fusion，用 focal 替代 soft BCE | 通过 |
| `sky-high-encoder-1118` | 天基 soft BCE heatmap + fusion；encoder LR `7.07e-5`，常规组 `1.414e-5` | 通过 |
| `hsc-prediction-1127` / `sky-prediction-1127` | HSC Ordinal / 天基 Heatmap + fusion，保留 prediction dynamics 的 split 与探针 | 均通过 |

`--list-archived` 还会列出其它保存了配置的 11 月目录，例如 `sam_vit_b_abell_orig_1101`、`sam_vit_b_hsc_mask_control_1111`。用完整目录名替代预设即可预览；这些额外配置的历史输入未逐一验证。

找不到原 Zarr 时，先查看预览报出的路径。如果已找到同一套 Zarr 的新位置，或者有意重新生成并接受不同的数据口径，可显式指定：

```bash
"$PY" scripts/launch_november_style.py hsc-manhattan-1105 \
  --run-name hsc_1105_new_data_$(date +%m%d_%H%M) --gpus 2,3 \
  --root /data/czh23/analysis/YYYY-MM/YYYY-MM-DD/your_collection/zarr \
  --train-file /path/to/train.txt --val-file /path/to/val.txt \
  -- --keep-epoch-checkpoint 21
```

仅换磁盘位置且数据、字段与样本名相同，可以保留旧 split；重新生成时请核对标签类型、SNR 阈值、clean/ignore 规则、样本名和 split。换成最新数据并不会复现早期的数据筛选。PSF-EE 也要区分写入 Zarr 的存储标签和训练时用 PSF 标定的 heatmap σ。

## 保存与 Viewer

- `/data/czh23/ckpts/<run>/` 是权重的实际位置，附一份轻量 `run_config.json` 供 Viewer 和重跑查配置。W&B 本地记录、评估指标、prediction trace 等放在 `/data/czh23/analysis/YYYY-MM/YYYY-MM-DD/training/<run>/` 下；Zarr 数据也留在 analysis。终端的 stdout/stderr 如需持久化，可另外捕获到 analysis。
- `last.pt` 是轮换文件，不对应某个永久 epoch；`best.pt` 对应当时验证损失最优的一轮，也不能按文件名推断轮数。未来需要固定 epoch 做 Viewer 对比，启用 `--keep-epoch-checkpoint 21 --keep-epoch-checkpoint 38` 等，选择对应 `epoch_0021.pt` / `epoch_0038.pt`。
- `scripts/train_mixed_zarr.sh` 仍可用：`OUT` 设置结果目录，`CKPT_OUT` 指定权重目录（默认 `/data/czh23/ckpts/$(basename "$OUT")`）。直接运行 `astro_train_eval.py` 则可分别指定 `--out-dir` 和 `--checkpoint-dir`。新实验不得写进旧的有权重目录；同一次 full resume 才允许继续写其权重目录。
- 2026-12-08 迁移的历史权重保留了旧路径的符号链接，原 Viewer 的配置和已生成的缓存不需要重建。HSC 1205 的 e3–e21 权重在迁移前已被覆盖；历史 e21 Viewer 缓存不等于找回 e21 checkpoint。正在写入的实验不纳入这次迁移，停训后再单独归档。
