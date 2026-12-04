"""Per-band isolated donor products; no nesting and no post-cleanup step four.

Screening and regularization are deliberately separate. Failed raw sources
never enter cleanup. The only three cleanup operations are main component,
hole filling, and optional floating-mask Gaussian thresholding. No final
component selection, second filling, closing, or collision recheck is applied.
"""
from pathlib import Path
from dataclasses import dataclass,asdict
import numpy as np
from scipy import ndimage as ndi
from .reliable_body import component_metrics


@dataclass(frozen=True)
class FootprintCleanup:
    gaussian_sigma: float = 1.
    gaussian_min_raw_area: int = 100
    gaussian_threshold: float = .5

    def __post_init__(self):
        if not np.isfinite(self.gaussian_sigma) or self.gaussian_sigma<0:
            raise ValueError('Invalid binary-mask Gaussian sigma')
        if int(self.gaussian_min_raw_area)!=self.gaussian_min_raw_area or self.gaussian_min_raw_area<0:
            raise ValueError('Invalid raw area limit')
        if not np.isfinite(self.gaussian_threshold) or not 0<self.gaussian_threshold<1:
            raise ValueError('Invalid Gaussian binary threshold')

    def metadata(self):
        return dict(asdict(self),version='per_band_source_footprint_v3',
            cleanup=['largest_8_connected_component','fill_holes_once','optional_float_gaussian_then_threshold'],
            gaussian_comparison='raw_area > 100 by default; before component removal and filling',
            post_cleanup_component_fill_or_collision_check=False,nesting=False,
            source_acceptance='at least one independently qualified clean band; no all-band intersection',
            no_repair_of_failed_sources=True)


def regularize_accepted_mask(raw_mask,*,qualified,config=FootprintCleanup()):
    """Do ONLY the three approved operations, on an already-qualified mask."""
    if not qualified:raise ValueError('Rejected sources must not undergo mask regularization')
    raw=np.asarray(raw_mask,bool)
    if raw.ndim!=2 or not raw.any():raise ValueError('An accepted nonempty 2-D mask is required')
    metric,main=component_metrics(raw)
    padding=max(1,int(np.ceil(4*config.gaussian_sigma))+1)
    work=np.pad(main,padding)
    work=ndi.binary_fill_holes(work,structure=np.ones((3,3),bool))
    filled_area=int(work.sum())
    smoothed=metric['total_area']>config.gaussian_min_raw_area and config.gaussian_sigma>0
    if smoothed:
        work=ndi.gaussian_filter(work.astype(np.float32),config.gaussian_sigma,
            mode='constant',cval=0,truncate=4)>=config.gaussian_threshold
    output=work[padding:-padding,padding:-padding].copy()
    # Deliberately do not take a component, fill holes, close, clip to support,
    # or examine other objects here. This is the user's disabled fourth step.
    return output,dict(raw_area=metric['total_area'],main_area=metric['largest_area'],
        main_fraction=metric['largest_fraction'],filled_area=filled_area,
        gaussian_applied=bool(smoothed),regularized_area=int(output.sum()),
        post_cleanup_step4=False,nesting=False)


def retained_band_union(rows):
    """Band-qualified rows -> exact source IDs and available-band membership."""
    sources={}
    for row in rows:
        if row['retained']:
            sources.setdefault(str(row['source_id']),set()).add(row['band'])
    return {key:sorted(value) for key,value in sources.items()}


def write_source_footprint(path,*,raw,background,valid,footprint,raw3,target,
                           header,source_id,band,origin_xy,center_xy,sigma_ref,
                           metadata=None):
    """SourceAware-inspired native-grid archive, NOT a denoised flux truth.

    TARGET is the regularized 3-sigma morphology; FOOTPRINT separately retains
    deeper support. TEMPLATE uses positive residual in FOOTPRINT (unit sum);
    TEMPLATE3 uses TARGET. Signed residual and sky grids remain available.
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    arrays=[np.asarray(a) for a in [raw,background,valid,footprint,raw3,target]]
    shape=arrays[0].shape
    if len(shape)!=2 or any(a.shape!=shape for a in arrays):raise ValueError('Footprint array geometry mismatch')
    raw,background,valid,footprint,raw3,target=arrays
    if not target.any():raise ValueError('Cannot export an empty morphology target')
    ox,oy=map(int,origin_xy);wcs=WCS(header).celestial
    local=wcs.slice((slice(oy,oy+shape[0]),slice(ox,ox+shape[1])))
    wh=local.to_header(relax=True);yy,xx=np.indices(shape)
    ra,dec=local.pixel_to_world_values(xx,yy)
    residual=(raw-background).astype(np.float32)
    support=footprint.astype(bool)&valid.astype(bool)&np.isfinite(residual)
    flux=np.where(support,np.maximum(residual,0),0).astype(np.float32)
    total=float(flux.sum(dtype=np.float64))
    if total<=0:raise ValueError('No positive support flux for diagnostic template')
    core=np.where(target&valid,np.maximum(residual,0),0).astype(np.float32)
    core_sum=float(core.sum(dtype=np.float64))
    primary=fits.Header()
    primary['SRCID']=str(source_id);primary['FILTER']=band
    primary['CUTX0']=ox;primary['CUTY0']=oy
    primary['CATX']=float(center_xy[0]-ox);primary['CATY']=float(center_xy[1]-oy)
    primary['SIGREF']=float(sigma_ref);primary['POSFLUX']=total
    primary['TMPLDOM']='FOOTPRINT';primary['DENOISED']=False;primary['PSFINCL']=True
    primary['NESTING']=False;primary['POSTCHK']=False
    primary['COMMENT']='Native full-coadd pixels [y,x], NumPy0, lower origin; no rotate/resample.'
    primary['COMMENT']='TEMPLATE is unit-sum positive observed residual, not intrinsic/denoised flux truth.'
    primary['COMMENT']='TARGET is regularized RAW3; FOOTPRINT preserves deeper SExtractor support.'
    hdus=[fits.PrimaryHDU(header=primary)]
    def add(name,array):
        h=fits.ImageHDU(array,header=wh.copy(),name=name);h.header['FILTER']=band
        if name in {'SCI','BACKGROUND','RESIDUAL'} and 'BUNIT' in header:h.header['BUNIT']=header['BUNIT']
        elif name in {'TEMPLATE','TEMPLATE3'}:h.header['BUNIT']='1'
        hdus.append(h)
    add('SCI',raw.astype(np.float32));add('BACKGROUND',background.astype(np.float32))
    add('RESIDUAL',residual);add('VALID',valid.astype(np.uint8))
    add('FOOTPRINT',footprint.astype(np.uint8));add('RAW3',raw3.astype(np.uint8))
    add('TARGET',target.astype(np.uint8));add('TEMPLATE',flux/total)
    add('TEMPLATE3',core/core_sum if core_sum>0 else np.zeros(shape,np.float32))
    add('RA_DEG',ra.astype(np.float64));add('DEC_DEG',dec.astype(np.float64))
    payload=dict(metadata or {})
    payload.update(source_id=str(source_id),band=band,origin_xy=list(origin_xy),native_shape=list(shape),
        template_is_denoised=False,template_contains_native_PSF=True,template_normalized_positive_flux=total,
        no_resampling=True)
    import json
    serialized=json.dumps(payload,allow_nan=False)
    hdus.append(fits.BinTableHDU.from_columns([fits.Column(name='JSON',format=f'{len(serialized)}A',array=[serialized])],name='METADATA'))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    fits.HDUList(hdus).writeto(temporary,overwrite=True,checksum=True)
    temporary.replace(path)
    return dict(path=str(path),positive_support_flux=total,native_shape=list(shape))
