#!/usr/bin/env python3
"""Fixed-kernel DAO-inspired proposals; no PSF, star fitting, or deblending.

Promoted unchanged from the accepted 2026-11-23 analysis implementation:
analysis/2026-11/2026-11-23/dao_fixed_multiscale_proposals/proposals.py.

API: find_proposals(raw, background, rms, valid=..., blank=...). The two
Gaussian widths are global hyperparameters in native pixels, never inferred
from a survey/band/PSF. Sizes refer to the complete square kernel support.
Input is linear science, not stretched display pixels. Each zero-sum response
is calibrated by measured source-masked blank-sky scatter, allowing correlated
coadd noise. Float centers use bounded parabolic interpolation of the response.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy import ndimage as ndi
from astropy.stats import sigma_clipped_stats

@dataclass(frozen=True)
class KernelSpec:
    size: int
    sigma: float

DEFAULT_KERNELS = (KernelSpec(5, .8), KernelSpec(11, 2.))

def make_kernel(spec):
    if spec.size < 3 or spec.size % 2 != 1 or not np.isfinite(spec.sigma) or spec.sigma <= 0:
        raise ValueError('Kernel requires odd size >=3 and finite sigma >0')
    yy, xx = np.mgrid[:spec.size, :spec.size]
    radius = spec.size // 2
    gaussian = np.exp(-((xx-radius)**2 + (yy-radius)**2)/(2*spec.sigma**2))
    centered = gaussian - gaussian.mean()
    denom = np.sum(centered**2)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError('Degenerate kernel')
    # Same amplitude convention as DAO: subtract DC, fit unit-peak Gaussian.
    return centered / denom

def merge_candidates(candidates, radius=1.5):
    """Strict narrow-scale-first, then high-score-first greedy suppression.

    Radius is a center-distance duplicate rule; no masks or source deblending.
    Spatial bins reproduce the all-previous-centers rule exactly.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('merge radius must be finite and positive')
    ordered = sorted(candidates, key=lambda r: (r['scale_index'], -r['score'], r['y'], r['x']))
    kept, suppressed, bins = [], [], {}
    for row in ordered:
        bx, by = math.floor(row['x']/radius), math.floor(row['y']/radius)
        adjacent = (old for dx in (-1,0,1) for dy in (-1,0,1)
                    for old in bins.get((bx+dx, by+dy), ()))
        hit = next((old for old in adjacent
                    if np.hypot(row['x']-old['x'], row['y']-old['y']) < radius), None)
        if hit is not None:
            suppressed.append(dict(row, suppressed_by_candidate=hit['candidate_id'],
                                   duplicate_distance=float(np.hypot(row['x']-hit['x'],row['y']-hit['y']))))
            continue
        selected = dict(row, id=len(kept)+1)
        kept.append(selected)
        bins.setdefault((bx,by), []).append(selected)
    return kept, suppressed

def _subpixel(response, yy, xx):
    # A 3-point quadratic at a local maximum; no Gaussian/source-shape fit.
    mid = response[yy,xx]
    shifts = []
    for left,right in ((response[yy,xx-1],response[yy,xx+1]),
                       (response[yy-1,xx],response[yy+1,xx])):
        denominator = left - 2*mid + right
        shift = .5*(left-right)/denominator if denominator < 0 else 0.
        shifts.append(float(shift) if np.isfinite(shift) and abs(shift) <= .5 else 0.)
    return float(xx+shifts[0]), float(yy+shifts[1])

def find_proposals(raw, background, rms, *, valid=None, blank=None, threshold=4.,
                   kernels=DEFAULT_KERNELS, merge_radius=1.5, negative=False,
                   return_responses=False):
    """Return merged/individual candidates and noise calibration.

    background/rms/blank are prepared by the existing image-background step.
    Require at least 128 valid blank pixels per scale; fail rather than silently
    calibrating on a crowded image. Zero/negative local means are never rejected.
    Integer anchors and fractional float centers are both preserved.
    """
    raw, background, rms = [np.asarray(a) for a in (raw, background, rms)]
    if raw.ndim != 2 or background.shape != raw.shape or rms.shape != raw.shape:
        raise ValueError('raw/background/rms must have the same 2-D shape')
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError('threshold must be finite and >0')
    if not kernels or any(a.size >= b.size for a,b in zip(kernels,kernels[1:])):
        raise ValueError('Kernel sizes must be ordered strictly narrow to wide')
    valid = np.ones(raw.shape,bool) if valid is None else np.asarray(valid,bool)
    if valid.shape != raw.shape:
        raise ValueError('valid mask shape differs from raw')
    valid = valid & np.isfinite(raw) & np.isfinite(background) & np.isfinite(rms) & (rms>0)
    if blank is None or np.shape(blank) != raw.shape:
        raise ValueError('Provide a source-masked blank-sky mask matching the input')
    blank = np.asarray(blank,bool) & valid
    image = np.zeros_like(raw, dtype=np.float64)
    np.divide(raw-background, rms, out=image, where=valid)
    if negative:
        image *= -1
    all_rows, calibrations, responses, individual = [], [], {}, []
    for index, spec in enumerate(kernels):
        kernel = make_kernel(spec)
        response = ndi.convolve(image, kernel, mode='constant', cval=0.)
        support = np.ones(kernel.shape,bool)
        sky = ndi.binary_erosion(blank, structure=support, border_value=0)
        if sky.sum() < 128:
            raise ValueError(f'{spec.size}x{spec.size}: too few fully supported blank pixels')
        mean, median, noise = map(float, sigma_clipped_stats(response[sky],sigma=3,maxiters=8))
        if not np.isfinite(noise) or noise <= 0:
            raise ValueError('Invalid filtered blank-sky RMS')
        score = response/noise
        # Include support for the fractional-center 3x3 interpolation. Invalid
        # input/outer padding must never seed a partial-convolution proposal.
        eligible = ndi.binary_erosion(valid, np.ones((spec.size+2,spec.size+2),bool),border_value=0)
        maxima = ndi.maximum_filter(score,size=3,mode='constant',cval=-np.inf)
        peaks = eligible & (score>=threshold) & (score==maxima)
        rows=[]
        for yy,xx in zip(*np.nonzero(peaks)):
            x,y = _subpixel(response,yy,xx)
            row=dict(x=x,y=y,anchor_x=int(xx),anchor_y=int(yy),score=float(score[yy,xx]),
                     scale_index=index,kernel_size=spec.size,kernel_sigma=spec.sigma,
                     response=float(response[yy,xx]),peak_standardized=float(image[yy,xx]),
                     local_mean_standardized=float(image[yy-1:yy+2,xx-1:xx+2].mean()),
                     candidate_id=f's{index}_y{yy}_x{xx}')
            rows.append(row)
        all_rows.extend(rows);individual.append(rows)
        calibrations.append(dict(scale_index=index,**asdict(spec),kernel_sum=float(kernel.sum()),
                                 kernel_l2=float(np.linalg.norm(kernel)),blank_pixels=int(sky.sum()),
                                 filtered_blank_mean=mean,filtered_blank_median=median,
                                 filtered_blank_rms=noise,threshold=threshold,
                                 effective_response_threshold=threshold*noise,
                                 candidates=len(rows)))
        if return_responses:
            responses[f'core{spec.size}']=score
    merged,suppressed=merge_candidates(all_rows,merge_radius)
    return dict(proposals=merged,individual=individual,suppressed=suppressed,
                calibration=calibrations,responses=responses)
