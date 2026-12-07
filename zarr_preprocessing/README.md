# CELLECT Zarr preprocessing

This folder adds a separate packing stage for existing CELLECT legacy
preprocessing outputs. It does not rerun source filtering. It reads:

- `band_targets/<band>/<tile>.npz`
- `band_tile_metadata/<band>/<tile>.npz`
- precomputed zscale `.pt` files under `ZSCALE_ROOT`

and writes one patch-level Zarr v2 directory per dataset source.

Important: Zarr packing preserves whatever source filtering was already written
by `astro_data_preprocessing.py`. It does not apply `USE_BAND_LIMIT_B_FILTER`,
`PU_B_MAG_MIN`, or any PU filter by itself. Those options must be set when
running `data_preprocessing.sh`.

For the SAM comparison tile used in diagnostics, the old behavior with about
298 HSC-I GT sources on patch `9813/4,5`, tile `sam_x18204_y20924`, requires
turning off the per-band limiting-magnitude B filter:

```bash
USE_BAND_LIMIT_B_FILTER=0
PU_B_MAG_MIN=15
PU_B_MAG_MAX=35
MAG_MIN=15
MAG_MAX=35
```

If `USE_BAND_LIMIT_B_FILTER=1`, faint valid sources outside `[m-5,m)` are moved
to ordinary ignore, which was the reason the same SAM tile dropped below the old
GT count. To reproduce the old 298-source behavior and then add sources from the
new remeasurement logic, run legacy preprocessing with the wide fixed B magnitude
range above, then pack the result to Zarr.

## Output schema

Each patch store contains:

- `/images`: `[N, B, H, W]`, `float16` by default
- `/band_confidence`: `[N, B, H, W]`, `uint8`
- `/band_conf_weight`: `[N, B, H, W]`, `float16` by default
- `/band_shape`: `[N, B, 3, H, W]`, optional
- `/band_shape_weight`: `[N, B, H, W]`, optional
- `/source_centers`: ragged flat source centers, `[total_sources, 2]`
- `/source_ids`: ragged flat source ids, `[total_sources]`
- `/source_offsets`: `[N, B + 1]`; for tile `i`, band `b` uses
  `source_offsets[i,b]:source_offsets[i,b+1]`
- `/tile_x0`, `/tile_y0`
- `/tile_name`, `/group`, `/dataset_source`: fixed-width UTF-8 byte arrays

Sidecars:

- `<patch>.zarr_samples.csv`
- `<patch>.zarr_manifest.json`

## Pack all patches

```bash
PREPROCESSED_ROOT=/nvme0/zc/scarlet/preprocessed \
ZSCALE_ROOT=/nvme0/zc/scarlet/cellect_zscale_cache \
ZARR_ROOT=/nvme0/zc/scarlet/preprocessed_zarr \
PATCHES=all \
PACK_COADD=1 \
IMAGE_VARIANTS="denoised noisy" \
PATCH_WORKERS=4 \
ZARR_TILE_WORKERS=4 \
CHUNK_TILES=8 \
OVERWRITE_ZARR=0 \
bash zarr_preprocessing/pack_all_zarr.sh
```

## Rebuild patch 4,5 with the SAM-tile GT convention, then pack Zarr

This command writes to an isolated debug root. It keeps the current refit and PU
logic, but disables the band-limit B filter so the SAM tile keeps the old broad
GT convention rather than the `[m-5,m)` limited convention.

```bash
DEBUG_ROOT=/nvme0/zc/scarlet/debug_patch45_zarr_298gt

RUN_REFIT=1 \
RUN_PREPROCESS=1 \
REUSE_EXISTING_PREPROCESSED=0 \
SKIP_EXISTING_REFIT=1 \
REFIT_CSV_ONLY=0 \
PATCHES="4,5" \
RAW_ROOT=/nvme0/zc/scarlet \
PREP_ROOT="${DEBUG_ROOT}/preprocessed" \
FAST_ROOT="${DEBUG_ROOT}/preprocessed" \
ZSCALE_ROOT="${DEBUG_ROOT}/cellect_zscale_cache" \
REFIT_ROOT=/nvme0/zc/scarlet/refit \
DENOISED_FITS_ROOT=/nvme0/zc/scarlet/denoised_fits \
IMAGE_VARIANTS="denoised noisy" \
REBUILD_IMAGE_VARIANTS=1 \
MAG_MIN=15 \
MAG_MAX=35 \
PU_B_MAG_MIN=15 \
PU_B_MAG_MAX=35 \
USE_BAND_LIMIT_B_FILTER=0 \
PU_REQUIRE_KRON_REFIT_MATCH=1 \
PU_AP2_KRON_ABS_MAX=1.0 \
PU_B_CLOSE_CENTER_ARCSEC=0.5 \
PU_B_AXIS_RATIO_MAX=5 \
PU_CONTAINMENT_THRESHOLD=0.80 \
PU_B_FLAGS="base_SdssShape_flag base_SdssCentroid_flag" \
PREPROCESS_WORKERS=8 \
VARIANT_PREPROCESS_WORKERS=4 \
PREPROCESS_WORKER_THREADS=1 \
OVERWRITE_ZSCALE=1 \
bash data_preprocessing.sh
```

Then pack coadd, denoised, and noisy into patch-level Zarr stores:

```bash
DEBUG_ROOT=/nvme0/zc/scarlet/debug_patch45_zarr_298gt

PREPROCESSED_ROOT="${DEBUG_ROOT}/preprocessed" \
ZSCALE_ROOT="${DEBUG_ROOT}/cellect_zscale_cache" \
ZARR_ROOT="${DEBUG_ROOT}/preprocessed_zarr" \
PATCHES="4,5" \
PACK_COADD=1 \
IMAGE_VARIANTS="denoised noisy" \
PATCH_WORKERS=3 \
ZARR_TILE_WORKERS=4 \
CHUNK_TILES=8 \
IMAGE_DTYPE=float16 \
TARGET_FLOAT_DTYPE=float16 \
INCLUDE_SHAPE=0 \
OVERWRITE_ZARR=1 \
bash zarr_preprocessing/pack_all_zarr.sh
```

For a quick SAM-tile-only Zarr sanity check:

```bash
DEBUG_ROOT=/nvme0/zc/scarlet/debug_patch45_zarr_298gt

PREPROCESSED_ROOT="${DEBUG_ROOT}/preprocessed" \
ZSCALE_ROOT="${DEBUG_ROOT}/cellect_zscale_cache" \
ZARR_ROOT="${DEBUG_ROOT}/preprocessed_zarr_sam_tile" \
PATCHES="4,5" \
PACK_COADD=1 \
IMAGE_VARIANTS="denoised noisy" \
TILE_FILTER="sam_x18204_y20924 group_00_sam_x18204_y20924 group_01_sam_x18204_y20924 group_02_sam_x18204_y20924 group_03_sam_x18204_y20924" \
OVERWRITE_ZARR=1 \
bash zarr_preprocessing/pack_all_zarr.sh
```

Because coadd and variants have different tile names, the full patch command is
usually safer than the mixed `TILE_FILTER` debug command. Coadd uses
`sam_x18204_y20924`; denoised/noisy use `group_XX_sam_x18204_y20924`.

For a single patch or debugging:

```bash
PATCHES="4,5" TILE_FILTER="group_00_grid_r00_c00_x15900_y19900" \
PACK_COADD=0 IMAGE_VARIANTS=denoised OVERWRITE_ZARR=1 \
bash zarr_preprocessing/pack_all_zarr.sh
```

## Inspect a store

```bash
python zarr_preprocessing/inspect_patch_zarr.py \
  /nvme0/zc/scarlet/preprocessed_zarr/denoised/9813/4,5.zarr
```

## Notes

The writer emits standard Zarr v2 metadata and raw uncompressed chunks directly.
This avoids a deadlock observed with the current `zarr==3.1.6` synchronous API
in the `cellect` environment during local-store creation.

## 用冷归档直接训练

训练端支持 CELLECT `cellect-cold-zarr-v1` 的单 store `.zarr.zip` 和
`pack-tree` 分片目录。把原来的 `ROOT`、`HSC_ROOT` 或 `SPACE_ROOT` 换成归档
目录即可，普通 `.zarr` 仍使用原来的读法。可以让 HSC 与 JWST 各用一种格式；同一
目录下同名 `.zarr` 和 `.zarr.zip` 会报错，避免同一数据重复采样。现有按 patch/group
名称选取的 `TRAIN_FILE` / `VAL_FILE` 无需改变；绝对文件路径则不是可移植 selector。

下面是一个**全量**归档的命令模板，先选有足够空间的新输出路径，不要把归档写入源树：

```bash
archive_python=/home/czh23/miniconda3/envs/cellect/bin/python
archive_tool=/home/czh23/analysis/2026-11/2026-11-17/zarr_cold_archive/zarr_archive.py
input_zarr=/path/to/legacy_collection/zarr
packed_zarr=/path/to/output/packed_collection
"$archive_python" "$archive_tool" pack-tree "$input_zarr" "$packed_zarr" \
  --workers 8 --threads 1 --level 4 --resume --log-file "${packed_zarr}.log"

# 保留原实验的训练/验证 selector 和模型配置，换数据根与运行输出。
ROOT="$packed_zarr" TRAIN_FILE=/path/to/train.txt VAL_FILE=/path/to/val.txt \
  OUT=/path/to/new_run bash scripts/train_mixed_zarr.sh
```

只处理源文件的无损字节表示，不重画标签、不丢掉 overlap masks、不改变样本顺序
或 chunk 边界。运行时需 `numcodecs`（仅归档路径使用），按 worker 以一个 Blosc 线程
解码，同一阵列的一块解码数据可复用。ZIP 成员读时校验 CRC；接收归档后仍建议使用
原工具 `verify` 对归档做完整 SHA256 检查。仅支持 `pack` 单 store 和 `pack-tree` 各个
store 的 v1 归档，不把打包了整个实验目录的单个 ZIP 当作 store，也不是通用 ZipStore。

`pack-tree` 按原相对层级写出 `.zarr.zip`；保留训练 split 等外部配置需另行复制。
优先用这些分片验证加载/训练，然后再启动 2 TiB 级归档；内存热缓存的原始文件可能
比压缩版更快，实际收益取决于存储 I/O、worker 数和训练是否已经是 GPU 瓶颈。
