# 12 月训练：直接用 Bash 变量启动

主入口是 `变量=值 bash scripts/train_mixed_zarr.sh ...`。下面复用 **12 月已经生成的 Zarr 和各自的 split**，不重跑 11 月训练或预处理，也不需要 Python 配方启动器。

## 五组原始配方

| `EXP` | 数据与 split | `IMAGE_FUSION` | `CONFIDENCE_CUMULATIVE_WEIGHT` | `MASK_CENTROID_WEIGHT` / `MASK_MOMENT_WEIGHT` |
| --- | --- | ---: | ---: | --- |
| `space_1205` | 12-05 Compact，space | 0 | 0 | 0.4 / 0.3 |
| `hsc_1205` | 12-05 Compact，hsc | 0 | 0 | 0.1 / 1.0 |
| `space_compact_1207` | 12-07 Compact 1000 SEP7，space | 0 | 0 | 0.4 / 0.3 |
| `space_fusion_1207` | 同一份 12-07 Compact 1000 SEP7，space | 1 | 0.25 | 0.4 / 0.3 |
| `hsc_1208` | 同一份 12-05 Compact，hsc | 1 | 0.25 | 0.1 / 1.0 |

这五组均为 Ordinal（weighted CE，打分用 ordinal expectation），**不是 Gaussian heatmap**。都是 60 轮、每卡 batch 20、双卡、seed 7，主 LR `7.07e-5`、encoder LR `1.414e-5`。两类 `MASK_*_EPOCHS=60` 保留原配方：60 轮之内用 GT prompt。`MASK_WARMUP_EPOCHS=3` 控制 mask loss 前三轮不启用，这是另一件事。

```bash
cd /home/czh23/CELLECT
EXP=space_fusion_1207             # 从上表选择
DRY_RUN=1                         # 核对后改为 0 才训练
GPUS=0,1                          # 先确认选中的两张 GPU 空闲
base=/data/czh23/analysis/2026-12
d05="$base/2026-12-05/compact_injection_training"
d07="$base/2026-12-07/space_compact_1000_sep7"
case "$EXP" in
  space_1205)         data=$d05; family=space; fusion=0; cum=0;    centroid=0.4; moment=0.3 ;;
  hsc_1205)           data=$d05; family=hsc;   fusion=0; cum=0;    centroid=0.1; moment=1.0 ;;
  space_compact_1207) data=$d07; family=space; fusion=0; cum=0;    centroid=0.4; moment=0.3 ;;
  space_fusion_1207)  data=$d07; family=space; fusion=1; cum=0.25; centroid=0.4; moment=0.3 ;;
  hsc_1208)           data=$d05; family=hsc;   fusion=1; cum=0.25; centroid=0.1; moment=1.0 ;;
  *) echo "Unknown EXP: $EXP" >&2; false ;;
esac
hsc_root=; space_root=
if [[ $family == hsc ]]; then hsc_root="$data/zarr"; else space_root="$data/zarr"; fi
run="${EXP}_new_$(date +%m%d_%H%M%S)"

DRY_RUN="$DRY_RUN" CUDA_VISIBLE_DEVICES="$GPUS" NPROC=2 \
ROOT="$data/zarr" HSC_ROOT="$hsc_root" SPACE_ROOT="$space_root" \
TRAIN_FILE="$data/splits/${family}_train.txt" VAL_FILE="$data/splits/${family}_val.txt" \
OUT="/data/czh23/ckpts/$run" WANDB_RUN_NAME="$run" WANDB_MODE=offline \
CHECKPOINT= RESUME= SAM_MODEL_TYPE=vit_b SAM_CKPT=/home/czh23/sam_ckpts/sam_vit_b_01ec64.pth \
SAM_COMPILE=1 CELLECT_FUSED_NATIVE_MOMENT=1 BATCH_SIZE=20 WORKERS=4 SEED=7 \
LR=0.0000707 ENCODER_LR=0.00001414 EPOCHS=60 CKPT_INTERVAL=3 DETECT_EVERY=3 \
PROPOSAL_MODE=ordinal CONFIDENCE_SCORE=ordinal_expectation CONFIDENCE_THRESHOLD=2 \
IMAGE_FUSION="$fusion" CONFIDENCE_CUMULATIVE_WEIGHT="$cum" PROMPT_IR=0 \
MASK_LOSS_WEIGHT=5 MASK_WARMUP_EPOCHS=3 MASK_SELECTION=pred_iou \
MASK_GT_EPOCHS=60 MASK_PRED_EPOCH=60 MASK_BCE_WEIGHT=1 MASK_DICE_WEIGHT=2 \
MASK_PRED_IOU_WEIGHT=0.2 MASK_CENTROID_WEIGHT="$centroid" MASK_MOMENT_WEIGHT="$moment" \
SAVE_OPTIMIZER_STATE=1 ADAM_STATE_LOG=1 ADAM_STATE_LOG_INTERVAL=100 \
bash scripts/train_mixed_zarr.sh
```

这会用归档对应的数据、模型、目标函数和调度开一条**新 run**。W&B 示例为 `offline`；若用 `online` 新建 run，请确保终端没有继承旧的 `WANDB_RUN_ID` / `WANDB_RESUME`。原始 Fusion 的 W&B 首次启动命令中 `--checkpoint` 为空，归档配置里后来的 `last.pt` 属于接续训练，不是原始初始权重。重建原始 e1 轨迹不能承诺逐 bit 一致：历史代码、CUDA/算子与硬件环境也会影响结果。

## 用 Bash 配置回放，与从头训练分开

如果目的是与当前 1207 Fusion 回放采用同一份 **e6 完整训练状态**，保留上面 `space_fusion_1207` 的所有设定，把启动命令的 `RESUME=` 换成 `RESUME=/data/czh23/ckpts/space_blue_cumulative_fusion_1207/epoch_0006.pt`，并设置：

```bash
CKPT_INTERVAL=-1 KEEP_EPOCH_CHECKPOINTS='21 38' WANDB_MODE=disabled
```

在命令末尾直接写 `bash scripts/train_mixed_zarr.sh --stop-after-epoch 38`。仍保持 `EPOCHS=60`，否则调度与存档中的训练状态不一致。`RESUME` 会恢复 Adam、scheduler 和 RNG，在 e6 完成状态后从 e7 起跑；单用 `CHECKPOINT=` 只初始化权重。已有回放正在跑，不要同时另起相同任务。这次回放的实时日志为 `output/debug_logs/train_space_fusion_1207_replay.log`，不同于原 1207 Fusion 的 `train_space_fusion_1207.log` 与 `train_space_fusion_1207_resume.log`。

## 可调参数、存储与日志

- `ROOT`、`HSC_ROOT` / `SPACE_ROOT`、`TRAIN_FILE`、`VAL_FILE` 决定数据与 split；`NPROC`、`BATCH_SIZE`、`WORKERS`、`LR`、`ENCODER_LR`、`SAM_MODEL_TYPE`、`SAM_CKPT` 等直接生效。使用旧写法 `OUT=/data/czh23/ckpts/<run>` 时，权重写进该目录，评估结果仍写入当日 analysis。也可分别设 `CKPT_OUT` 和 `METRICS_OUT`。不要把新 run 指到旧目录。
- `IMAGE_FUSION` 可在 Ordinal 下独立开启；`CONFIDENCE_CUMULATIVE_WEIGHT` 只适用于 Ordinal + weighted CE。若测试 Gaussian heatmap，用 `PROPOSAL_MODE=heatmap HEATMAP_SIGMA_MODE=fixed HEATMAP_SIGMA=1.5 HEATMAP_LOSS=soft_bce CONFIDENCE_THRESHOLD=0.1`；不要在 heatmap 配方中沿用累计 loss。`NMS_RADIUS` 可独立设置。
- `MASK_PRED_EPOCHS` 是仍兼容的旧拼法；两者同时存在时 `MASK_PRED_EPOCH` 优先。`ADAM_STATE_LOG_INTERVAL` 只在 `ADAM_STATE_LOG=1` 时启用。新训练可设 `SAVE_OPTIMIZER_STATE=0` 省空间，但权重不能再用于 full resume；使用 `RESUME` 时必须保留可恢复状态。
- 未提供环境变量接口的 Python 参数仍可写在 `bash scripts/train_mixed_zarr.sh` **后面**，例如 `--mask-hsc-area-ratio-lower 0.3 --batch-size 16`。不用额外写 `--`；同一个参数由命令末尾显式 CLI 覆盖环境生成的值。保留多个固定 epoch 可用 `KEEP_EPOCH_CHECKPOINTS='21 38'`，或分别传 `--keep-epoch-checkpoint 21 --keep-epoch-checkpoint 38`。
- Bash 训练和标准 Zarr 生成默认在 `/home/czh23/CELLECT/output/debug_logs/` 自动写终端日志，运行时首行会给出路径。`LOG_FILE=/path/to/exact.log` 可指定文件（追加）；如果要沿用手动 `2>&1 | tee ...`，请设 `AUTO_LOG=0`，并打开 `set -o pipefail`。`DRY_RUN=1` 不写日志。W&B 本地状态、指标、Zarr 与生成校验 JSON 仍保留在各自的 analysis 数据/结果目录。
- `ZARR_WORKERS=64` 是**生成** Zarr 的并发数，`WORKERS=4` 是**训练** DataLoader 的 worker 数。要预览生成命令可用 `DRY_RUN=1 ZARR_WORKERS=64 bash run_generate_zarr.sh`；如要测试历史天空配方的调度，用原 `zarr_snr57_refresh/run_generate_zarr.sh` 加 `DRY_RUN=1`。复现上面 12 月实验时请直接使用其归档 Zarr，不要先重新生成数据。

### 天基 ViT-B 全随机初始化对照

```bash
CUDA_VISIBLE_DEVICES=0,1 NPROC=2 SAM_INIT=random WANDB_MODE=offline \
WANDB_RUN_NAME=space_blue_ordinal_scratch_warmup \
DATA_ROOT=/data/czh23/analysis/2026-12/2026-12-07/space_compact_1000_sep7 \
bash /home/czh23/analysis/2026-12/2026-12-05/compact_injection_training/train_zarr.sh space
```

此模式从新模型启动，ViT patch 投影及 attention/MLP 线性层使用 Xavier uniform，prompt、mask 与天文检测头使用模块原生初始化。默认前 3% 的 optimizer 更新步数线性 warmup，之后沿用基线的阶梯衰减。可用 `SAM_WARMUP_RATIO` 调节比例。续训时沿用 `SAM_INIT=random` 和原学习率设置，传入 `--resume`。
