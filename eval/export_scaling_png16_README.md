# Browser scaling → RGB16 PNG

`export_scaling_png16.py` reads the current browser's FITS adapters and shared
scaling functions without loading any checkpoint or using a GPU. It exports
three channels after clipping to **[-5,5]**:

| PNG channel | Scaling |
|---|---|
| R | z-score |
| G | log on the z-score baseline |
| B | Lupton on the z-score baseline |

Abell and HSC now default to **full coadd** (`--coadd full`); `--coadd half`
explicitly reproduces the earlier half-coadd exports. Abell full pixels come
from the prepared `*_full.fits` reference parents, with full-mosaic reprojection
as the fallback; half pixels are never used as a fallback for full mode. The
full/half parent WCS is checked. HSC full reads official `calexp` FITS under
`/data/shared/Subaru`, using the same patch grid as the browser. This export
setting does not change the training/SAM browser's science input. Metadata
records `coadd_profile` and the actual source FITS. Filenames retain the same
selection keys so `--overwrite` replaces earlier half-coadd PNGs as requested.

JWST uses the same `training_parent` normalization procedure as the browser (4096 parent,
not a new normalization of each 512 crop). Current parameters are Q=20,
stretch=0.5, log_a=1000, log percentile99.5. HSC/ZTF use the same prepared,
surface-brightness-normalized native input and shared training RGB function as
the browser. These are three transforms of one observed band, not three filters.

## CLI

From `/home/czh23/CELLECT`, with the `cellect` environment:

```bash
python eval/export_scaling_png16.py \
  --survey abell --tract default --patch x+01_y+00 \
  --band F115W F444W --tile x1y4 x4y5 \
  --output /home/czh23/analysis/2026-11/2026-11-21/scaled_png16
```

The 2026-11-21 full-coadd replacement and specified HSC G/I/Y/NB1010 batch can
be reproduced with
`/home/czh23/analysis/2026-11/2026-11-21/scaled_png16/regenerate_full.py`.
Its `full_regeneration_manifest.json` records replaced sources, image hashes
and unchanged native crop coordinates.

The band/tile lists form all combinations. Other surveys:

```bash
python eval/export_scaling_png16.py --survey cosmos --tract default \
  --patch p1727_P0019 --band F444W --tile x27y38 --output ./png16

python eval/export_scaling_png16.py --survey hsc --tract 9813 \
  --patch 4,5 --band HSC-Y --tile r9c1 --hsc-source coadd --output ./png16

python eval/export_scaling_png16.py --survey ztf --tract 468 \
  --patch q1 --band zr --tile x0y0 --ztf-ccd c03 --frame-index 0 --output ./png16
```

Tile indices are zero based. HSC `r9c1` is an alias for `x001_y009`, with the
browser's 368-stride native FITS grid. JWST uses its 512-stride browser grid.
`--tract` defaults to `default` for JWST, `9813` for HSC, and `468` for ZTF.
`--visit` selects an exact exposure/group; `--frame-index` selects a frame slot.
`--hsc-source` can be `coadd`, `noisy`, or `denoised`.

`--root` overrides that survey/source's image root. `--access-options` accepts a
JSON with browser access roots if several locations need overriding.
Output names include dataset, tract, patch, band, tile, frame and visit, so
different selections are distinct. Existing files require `--overwrite`.

## Numeric format

Default landmarks:

| Scaling value | PNG uint16 code |
|---:|---:|
| -5 | 0 |
| 0 | 16383 |
| +5 | 65535 |

Both sides are linear independently. This preserves the entire negative range
while allocating about three times as many codes to positive values. It is
**not** a single affine mapping: a single slope with zero16383 and +5→65535
would lose values below about -1.67. Quantization step sizes are about0.00030519
for negative values and0.00010172 for positive values. PNG storage itself is
lossless after this quantization.

Default output per selection:

- One true RGB PNG: **16 bits per channel, 48 bits per pixel**, verified from
  the PNG IHDR and an exact integer decode round trip.
- Three grayscale16 PNGs, one per scaling. `--rgb-only` skips these.
- One JSON with scaling, piecewise encoding, source coordinates and SHA256.
- A grayscale16 valid mask only if there are invalid pixels. Invalid scaling
  pixels are encoded at the zero code, not at black.

No titles, margins, interpolation or resampling are added. PNG is flipped once
from native lower origin to normal top-down viewing orientation. Missing pixels
remain identifiable via the optional valid mask.

The PNGs are intended for GPT visual inspection. A vision frontend can resize
or reduce precision during decoding, so RGB16 storage does **not** guarantee
16-bit numerical precision inside GPT-6-Astra/Sol. The three grayscale files
also allow viewing the scaling channels independently. This script does not
change a model's image reader or submit any images to a remote service.

## Numeric read-back (optional)

For local analysis, retain all16 bits using OpenCV and the helper, rather than
a reader that implicitly converts RGB16 to RGB8:

```python
from eval.export_scaling_png16 import read_scaled_png
scaled_chw = read_scaled_png('/path/to/..._rgb16.png')
# float32 [3,H,W], native lower origin, restored to [-5,5].
```

Plainly dividing codes by65535 does not recover the original scaling values.
No additional original-SAM RGB mean/std normalization is involved in this export.

Focused validation:

```bash
python -m unittest eval.tests.test_export_scaling_png16
```
