"""Fused resize-before-sigmoid moments for one 128² mask on a 512² grid."""

import torch
from torch.autograd.function import once_differentiable
import triton
import triton.language as tl


_TILES = 17 * 17


@triton.jit
def _pixels(z, coverage, indices, n_images, tile, row):
    # One cell shares four input logits across 4×4 output pixels. 129 cells
    # include the half-cells outside each edge for align_corners=False.
    cell = tl.arange(0, 64)
    sample = tl.arange(0, 16)
    lx = tile % 17 * 8 + cell % 8 - 1
    ly = tile // 17 * 8 + cell // 8 - 1
    x = 4 * lx[:, None] + 2 + (sample[None, :] % 4)
    y = 4 * ly[:, None] + 2 + (sample[None, :] // 4)
    x0 = tl.maximum(lx, 0)
    x1 = tl.minimum(lx + 1, 127)
    y0 = tl.maximum(ly, 0)
    y1 = tl.minimum(ly + 1, 127)
    a = y0 * 128 + x0
    b = y0 * 128 + x1
    c = y1 * 128 + x0
    d = y1 * 128 + x1
    cell_valid = (lx < 128) & (ly < 128)
    z = z + row * (128 * 128)
    p00 = tl.load(z + a, cell_valid, other=0).to(tl.float32)
    p01 = tl.load(z + b, cell_valid, other=0).to(tl.float32)
    p10 = tl.load(z + c, cell_valid, other=0).to(tl.float32)
    p11 = tl.load(z + d, cell_valid, other=0).to(tl.float32)
    wx = ((sample % 4).to(tl.float32) + 0.5) * 0.25
    wy = ((sample // 4).to(tl.float32) + 0.5) * 0.25
    top = p00[:, None] * (1.0 - wx[None, :]) + p01[:, None] * wx[None, :]
    bot = p10[:, None] * (1.0 - wx[None, :]) + p11[:, None] * wx[None, :]
    value = tl.sigmoid(top * (1.0 - wy[None, :]) + bot * wy[None, :])
    image = tl.load(indices + row).to(tl.int64)
    image = tl.where(image < 0, image + n_images, image)
    image_valid = (0 <= image) & (image < n_images)
    tl.device_assert(image_valid, "coverage index out of range")
    observed = tl.load(coverage + image * (512 * 512) + y * 512 + x,
                       image_valid & (0 <= x) & (x < 512) & (0 <= y) & (y < 512), other=0)
    return value, observed, x, y, a, b, c, d, wx, wy, cell_valid


@triton.jit
def _tiles_forward(z, coverage, indices, n_images, partials):
    tile, row = tl.program_id(0), tl.program_id(1)
    prob, observed, x, y, _, _, _, _, _, _, _ = _pixels(z, coverage, indices, n_images, tile, row)
    p = tl.reshape(tl.where(observed, prob, 0.0), (1024,))
    # Calculate central moments *inside* each tile instead of subtracting
    # two large raw moments for a tight source far from the image center.
    origin_x = tile % 17 * 32 + 13.5
    origin_y = tile // 17 * 32 + 13.5
    dx0 = tl.reshape(x.to(tl.float32) - origin_x, (1024,))
    dy0 = tl.reshape(y.to(tl.float32) - origin_y, (1024,))
    mass = tl.sum(p, 0)
    # A zero-mass tile contributes nothing. The tiny floor only affects
    # subnormal tails, far below the original global 1e-6 mass floor.
    denom = tl.maximum(mass, 1.0e-30)
    cx = tl.div_rn(tl.sum(p * dx0, 0), denom)
    cy = tl.div_rn(tl.sum(p * dy0, 0), denom)
    dx, dy = dx0 - cx, dy0 - cy
    ptr = partials + (row * 289 + tile) * 6
    tl.store(ptr, mass)
    tl.store(ptr + 1, cx + (origin_x - 255.5))
    tl.store(ptr + 2, cy + (origin_y - 255.5))
    tl.store(ptr + 3, tl.sum(p * dx * dx, 0))
    tl.store(ptr + 4, tl.sum(p * dy * dy, 0))
    tl.store(ptr + 5, tl.sum(p * dx * dy, 0))


@triton.jit
def _merge_forward(partials, results):
    row = tl.program_id(0)
    t = tl.arange(0, 512)
    ptr = partials + (row * 289 + t) * 6
    m = tl.load(ptr, t < 289, other=0)
    x = tl.load(ptr + 1, t < 289, other=0)
    y = tl.load(ptr + 2, t < 289, other=0)
    mass = tl.sum(m, 0)
    denom = tl.maximum(mass, 1.0e-6)
    cx = tl.div_rn(tl.sum(m * x, 0), denom)
    cy = tl.div_rn(tl.sum(m * y, 0), denom)
    dx, dy = x - cx, y - cy
    xx = tl.sum(tl.load(ptr + 3, t < 289, other=0) + m * dx * dx, 0) / denom
    yy = tl.sum(tl.load(ptr + 4, t < 289, other=0) + m * dy * dy, 0) / denom
    xy = tl.sum(tl.load(ptr + 5, t < 289, other=0) + m * dx * dy, 0) / denom
    dest = results + row * 6
    tl.store(dest, mass)
    tl.store(dest + 1, cx)
    tl.store(dest + 2, cy)
    tl.store(dest + 3, xx)
    tl.store(dest + 4, yy)
    tl.store(dest + 5, xy)


@triton.jit
def _tiles_backward(z, coverage, indices, n_images, results, grad, dz):
    tile, row = tl.program_id(0), tl.program_id(1)
    prob, observed, x, y, a, b, c, d, wx, wy, cell_valid = _pixels(
        z, coverage, indices, n_images, tile, row)
    values = results + row * 6
    mass = tl.load(values)
    denom = tl.maximum(mass, 1.0e-6)
    unclamped = (mass >= 1.0e-6).to(tl.float32)
    cx, cy = tl.load(values + 1), tl.load(values + 2)
    xx, yy, xy = tl.load(values + 3), tl.load(values + 4), tl.load(values + 5)
    dx = x.to(tl.float32) - 255.5 - cx
    dy = y.to(tl.float32) - 255.5 - cy
    # When mass is not clamped, the weighted sum of centered coordinates
    # vanishes. Keep the centroid derivative correction for tiny masses.
    r = tl.where(unclamped != 0, 0.0, 1.0 - mass / denom)
    rx, ry = r * cx, r * cy
    zx, zy = dx + (1.0 - unclamped) * cx, dy + (1.0 - unclamped) * cy
    gxx, gyy, gxy = tl.load(grad + row * 3), tl.load(grad + row * 3 + 1), tl.load(grad + row * 3 + 2)
    dp = (gxx * (dx * dx - unclamped * xx - 2.0 * rx * zx)
          + gyy * (dy * dy - unclamped * yy - 2.0 * ry * zy)
          + gxy * (dx * dy - unclamped * xy - rx * zy - ry * zx)) / denom
    delta = tl.where(observed, dp * prob * (1.0 - prob), 0.0)
    # Sum all 16 contributions per corner together before the global
    # scatter. Four atomics per cell, not four per native pixel.
    delta_top = delta * (1.0 - wy[None, :])
    delta_bot = delta * wy[None, :]
    dz = dz + row * (128 * 128)
    tl.atomic_add(dz + a, tl.sum(delta_top * (1.0 - wx[None, :]), 1), cell_valid, sem="relaxed")
    tl.atomic_add(dz + b, tl.sum(delta_top * wx[None, :], 1), cell_valid, sem="relaxed")
    tl.atomic_add(dz + c, tl.sum(delta_bot * (1.0 - wx[None, :]), 1), cell_valid, sem="relaxed")
    tl.atomic_add(dz + d, tl.sum(delta_bot * wx[None, :], 1), cell_valid, sem="relaxed")


class _NativeCovariance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, coverage, indices):
        logits = logits.contiguous()
        n = len(logits)
        partials = torch.empty((n, _TILES, 6), dtype=torch.float32, device=logits.device)
        results = torch.empty((n, 6), dtype=torch.float32, device=logits.device)
        with torch.cuda.device(logits.device):
            _tiles_forward[(_TILES, n)](
                logits, coverage, indices, len(coverage), partials, enable_fp_fusion=False)
            _merge_forward[(n,)](partials, results)
        ctx.save_for_backward(logits, coverage, indices, results)
        return results[:, 3:]

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        logits, coverage, indices, results = ctx.saved_tensors
        dz = torch.zeros_like(logits, dtype=torch.float32)
        with torch.cuda.device(logits.device):
            _tiles_backward[(_TILES, len(logits))](
                logits, coverage, indices, len(coverage), results, grad.contiguous(), dz,
                enable_fp_fusion=False)
        return dz.to(logits.dtype), None, None


def fused_native_ellipticity(logits, coverage, coverage_indices):
    """The caller checks shape, device and bool coverage for this fast path."""
    if coverage_indices is None:
        coverage_indices = torch.arange(len(logits), device=logits.device, dtype=torch.long)
    cov = _NativeCovariance.apply(logits, coverage.contiguous(), coverage_indices.contiguous())
    xx, yy, xy = cov.unbind(1)
    trace = (xx + yy).clamp_min(1e-6)
    return torch.stack(((xx - yy) / trace, 2 * xy / trace), dim=-1)[:, None]
