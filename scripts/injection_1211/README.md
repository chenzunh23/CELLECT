# 双机注入训练

本机生成 Zarr 和固定验证增量、训练 HSC，并通过 SSH/rsync 交付天基数据。接收机用同一版 CELLECT Git 工作区启动天基训练。两端在 tmux 各执行一条命令，使用相同的批次号。批次号也用于区分 checkpoint 和完成状态。

**接收机 rubin** 可以先启动等待。默认每 60 秒检查一次。

```bash
cd ~/CELLECT
SPACE_GPUS=0,1 POLL_SECONDS=60 bash scripts/injection_1211/remote.sh halo1211_v1
```

**本机** 运行总入口。两个数据构建共用一个生成锁，训练增量默认用 32 个 worker，固定验证集用 16 个。一个 family 生成完成后，即可与另一个 family 的构建并行训练或传输。

```bash
cd ~/CELLECT
HSC_GPUS=2,3 bash scripts/injection_1211/local.sh halo1211_v1
```

- 发送目标默认为 `czh23@166.111.74.106`，密钥为 `~/.ssh/id_rsa5`。支持通过 `REMOTE_HOST`、`SSH_KEY` 修改；SSH 必须能够非交互登录。
- 两端的 `REMOTE_ROOT` 默认为 `/data_500T_SSD/czh23/injection_training_1211`。天基索引引用的基础归档、训练与验证 overlay（含隐藏块）、划分清单和 ViT-B 权重按文件清单直接传输。接收机在 `<REMOTE_ROOT>/<批次号>/incoming` 接收，rsync 成功后发送端将其原子更名为 `ready`。接收机核对批次号、归档与权重大小、索引和 overlay 元数据，重定位路径，然后启动训练。
- 本机使用既有 FITS、标定和生成器，默认生成器目录为 `~/analysis/2026-12/2026-12-10/reproducible_injection`，可设 `INJECTION_TOOLS`。生成数据根目录可设 `BUILD_ROOT`，默认为 `/data/czh23/analysis/2026-12/2026-12-11`。接收机只需要同步后的 CELLECT、训练环境和传来的数据包。
- 本机 HSC 的固定预测样例使用 11 月 27 日的 `hsc.json` 及其 NPZ。远端天基默认从验证 Zarr 选取固定预测样例，注入验证名单由包内的 `ready/validation` 提供。直接运行仓库里的 `train.sh` 时，若验证目录不在 `DATA_ROOT` 的同级 `validation/`，可设置 `VAL_INJECTION_ROOT`。
- 两端默认使用 `~/miniconda3/envs/cellect/bin/python`、离线 W&B、两卡每卡 batch 20、按 optimizer update 的余弦退火。可分别设置 `PYTHON`、`WANDB_MODE`、`SAM_LR_HOLD_STEPS` 和 `SAM_LR_FLOOR_STEP`。训练日志写入各自仓库的 `output/debug_logs`。checkpoint 默认写入本机 `/data/czh23/ckpts/hsc_<批次号>` 和接收机 `/data_500T_SSD/czh23/ckpts/space_<批次号>`。
- 传输中断后，在本机运行 `bash scripts/injection_1211/local.sh halo1211_v1 space` 即可续传。接收脚本可保持运行。只重试地基分支时，将末尾改为 `hsc`。训练中断后按原命令、原批次号重启，脚本会选取该 run 最近保存的 epoch checkpoint 恢复 AdamW 和调度器状态。完成的训练自动跳过。
- 同一批次号用于相同数据和训练配置的重试。若修改数据生成规则，应同时指定新的 `BUILD_ROOT` 和批次号；若仅更换训练方案，使用新的批次号及对应 checkpoint 目录。
