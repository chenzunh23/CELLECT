"""Browser adapter for the accepted fixed, band-independent DAO proposals.

Detection uses linear science plus the established difference-RMS/background32
preparation. No PSF assets, SExtractor subprocess, or trained detector is used.
Native SAM receives the selected 512px core; only proposal finding uses context.
"""
from __future__ import annotations
import copy
import hashlib
import math
from pathlib import Path
import numpy as np
from astropy.stats import SigmaClip
from photutils.background import Background2D, MedianBackground
from .dao_proposals import KernelSpec, make_kernel, find_proposals
from .sextractor_detection import difference_rms_map

DEFAULT_CONFIG = dict(scales=[dict(size=5, sigma=.8), dict(size=11, sigma=2.)], merge_radius=1.5)
CONTEXT = 64
MAX_SCALES = 8
MAX_KERNEL_SIZE = 63

def validate(config):
    if not isinstance(config, dict) or set(config)-set(DEFAULT_CONFIG):
        raise ValueError('Unsupported DAO configuration keys')
    cfg = {**copy.deepcopy(DEFAULT_CONFIG), **config}
    scales = cfg['scales']
    if not isinstance(scales,list) or not 1<=len(scales)<=MAX_SCALES:
        raise ValueError(f'DAO requires 1..{MAX_SCALES} scales')
    normalized=[]
    for row in scales:
        if not isinstance(row,dict) or set(row)!={'size','sigma'}:
            raise ValueError('Each DAO scale requires size and sigma')
        try:size,sigma=float(row['size']),float(row['sigma'])
        except (ValueError,TypeError):raise ValueError('DAO size/sigma must be numeric')
        if not math.isfinite(size) or size!=int(size) or int(size)%2!=1 or not 3<=size<=MAX_KERNEL_SIZE:
            raise ValueError(f'DAO kernel size must be odd, 3..{MAX_KERNEL_SIZE}')
        if not math.isfinite(sigma) or sigma<=0:
            raise ValueError('DAO Gaussian sigma must be finite and >0')
        size=int(size)
        with np.errstate(all='ignore'):
            make_kernel(KernelSpec(size,sigma))
        normalized.append(dict(size=size,sigma=sigma))
    normalized.sort(key=lambda r:r['size'])
    if len({r['size'] for r in normalized})!=len(normalized):
        raise ValueError('DAO scales must have distinct kernel sizes')
    cfg['scales']=normalized
    try:radius=float(cfg['merge_radius'])
    except (ValueError,TypeError):raise ValueError('DAO merge radius must be numeric')
    if not math.isfinite(radius) or radius<=0:
        raise ValueError('DAO merge radius must be finite and >0')
    cfg['merge_radius']=radius
    return cfg

def identity():
    # Include the actual image-noise helper implementation in cache identity.
    paths=[Path(__file__),Path(__file__).with_name('dao_proposals.py'),
           Path(__file__).with_name('sextractor_detection.py')]
    digest=hashlib.sha256()
    for path in paths:digest.update(path.read_bytes())
    return dict(method='dao',implementation_sha256=digest.hexdigest(),context=CONTEXT,
                background_box=32,rms_box=32,psf_input=False)

def prepare(raw,valid):
    raw=np.asarray(raw,np.float32);valid=np.asarray(valid,bool)&np.isfinite(raw)
    if raw.ndim!=2 or valid.shape!=raw.shape or valid.sum()<128:
        raise ValueError('DAO requires a 2-D image and sufficient valid science')
    # Masked differences outside true FITS coverage remain invalid, never zeros.
    science=np.where(valid,raw,np.nan).astype(np.float32)
    rms,_,blank,noise=difference_rms_map(science,valid,32)
    background=Background2D(np.where(valid,raw,0.),32,mask=~valid,filter_size=3,
        bkg_estimator=MedianBackground(),sigma_clip=SigmaClip(sigma=3.,maxiters=8),exclude_percentile=80.)
    arrays=dict(raw=science,valid=valid,rms=rms,blank=blank,
                background32=np.asarray(background.background,np.float32))
    return arrays,dict(noise=noise,background=dict(box=32,filter_size=3,sigma_clip=3.,maxiters=8),
                       science_scaled=False,galaxy_model_subtracted=False,psf_input=False)

def detect(arrays,config,threshold,*,core_origin=(CONTEXT,CONTEXT),core_shape=(512,512)):
    cfg=validate(config)
    result=find_proposals(arrays['raw'],arrays['background32'],arrays['rms'],valid=arrays['valid'],
        blank=arrays['blank'],threshold=threshold,kernels=tuple(KernelSpec(**r) for r in cfg['scales']),
        merge_radius=cfg['merge_radius'])
    ox,oy=core_origin;h,w=core_shape
    def core(rows):
        return [dict(r,x=r['x']-ox,y=r['y']-oy,anchor_x=r['anchor_x']-ox,anchor_y=r['anchor_y']-oy)
                for r in rows if ox<=r['x']<ox+w and oy<=r['y']<oy+h]
    rows=core(result['proposals'])
    for i,row in enumerate(rows,1):
        # Browser prompt geometry only: this is NOT a measured Kron ellipse.
        radius=row['kernel_size']/2.
        row.update(id=i,major=radius,minor=radius,theta=0.,flags=0,
                   shape_origin='fixed_kernel_support_seed',measured_kron=False)
    provenance=dict(config=cfg,threshold=float(threshold),calibration=result['calibration'],
        expanded_shape=list(arrays['raw'].shape),core_origin=list(core_origin),core_shape=list(core_shape),
        per_scale_core_candidates=[len(core(r)) for r in result['individual']],
        per_scale_core_retained=[sum(r['scale_index']==i for r in rows) for i in range(len(cfg['scales']))],
        suppressed_core=core(result['suppressed']),
        merge_order='narrow size first, then descending response/RMS score; distance < merge_radius',
        score_definition='zero-sum Gaussian response / measured filtered blank-sky RMS; not photometric SNR',
        seed_definition='circular kernel-support seed, radius=kernel_size/2 native pixels; not measured Kron',
        psf_input=False,star_shape_fit=False,positive_mean_gate=False)
    return rows,provenance
