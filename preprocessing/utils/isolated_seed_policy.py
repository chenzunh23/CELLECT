"""First-round isolated source-model selection, separate from label classes.

The caller supplies full-coadd, non-deblended deep detection support and the
canonical, merged DAO proposals in the SAME native zero-based pixel system.
These rules only select candidate donors: passing does not approve a flux model
or produce an instance GT mask. Existing SAM/Zarr source classes are unchanged.
"""
from dataclasses import asdict, dataclass
import numpy as np
from .reliable_body import assess_reliable_body


@dataclass(frozen=True)
class IsolatedSeedPolicy:
    space_kron_gap: float = 1.25
    ground_kron_gap: float = 1.0
    dao_threshold: float = 3.0
    gaia_magnitude_limit: float = 18.0
    minimum_snr: float = 10.0
    morphology_threshold_sigma: float = 3.0
    minimum_main_fraction: float = .8
    minimum_main_area_exclusive: int = 16
    body_smoothing_psf_fraction: float = .25
    body_peak_snr_min: float = 5.
    body_prominence_snr_min: float = 3.
    body_separation_psf_min: float = .75
    body_branch_beam_fraction: float = .25

    def __post_init__(self):
        values=np.asarray(list(asdict(self).values()),float)
        if not np.isfinite(values).all() or np.any(values<=0):
            raise ValueError('Policy values must be finite and positive')
        if self.minimum_main_fraction>1:raise ValueError('Main-component fraction cannot exceed one')
        if int(self.minimum_main_area_exclusive)!=self.minimum_main_area_exclusive:
            raise ValueError('Main-component pixel-area limit must be an integer')

    def metadata(self):
        return dict(asdict(self),version='isolated_seed_v2',comparison='gap/SNR/DAO >; Gaia magnitude <; largest/total >=0.8; largest pixels >16',
            neighbor_pool='all native sources with geometry, including ignore/dropped/not-exported/injected; no class/SNR neighbor cut',
            footprint='full-coadd deep, non-deblended connected detection support; never a raw 3sigma truncation or a Kron domain',
            low_snr_band_rule='each requested model band must pass its own morphology and reliable-body review',
            body_rule='one PSF-aware brightness body, not one DAO response; DAO proposals only supply extra evidence locations',
            gaia_veto='any selected bright-star mask contact with expanded Kron OR footprint; no faint-source exception',
            training_label_written=False)


def is_ground(survey):
    key=str(survey).strip().lower()
    if key in {'hsc','ground','ground_based','subaru'}:return True
    if key in {'jwst','space','space_based','abell','cosmos','uncover'}:return False
    raise ValueError(f'Unknown survey family: {survey!r}')


def gaia_magnitude_column(survey):
    # "R" in the established JWST Gaia policy denotes Gaia RP, not Johnson R.
    return 'phot_g_mean_mag' if is_ground(survey) else 'phot_rp_mean_mag'


def bright_gaia_selection(table,survey,policy=IsolatedSeedPolicy()):
    key=gaia_magnitude_column(survey)
    if key not in table.colnames:raise ValueError(f'Gaia catalogue missing required {key}')
    mag=np.ma.asarray(table[key],dtype=float).filled(np.nan)
    return np.isfinite(mag)&(mag<policy.gaia_magnitude_limit)


def points_in_footprint(footprint,origin_xy,rows):
    mask=np.asarray(footprint,bool)
    if mask.ndim!=2:raise ValueError('Footprint must be a 2-D binary array')
    ox,oy=map(int,origin_xy);h,w=mask.shape;selected=[]
    for row in rows:
        # Test the integer response maximum, not the subpixel interpolation.
        # Anchor values are already in the same global system as row x/y.
        x=row.get('anchor_x',row['x']);y=row.get('anchor_y',row['y'])
        if not np.isfinite([x,y]).all():continue
        ix,iy=int(np.floor(x+.5))-ox,int(np.floor(y+.5))-oy
        if 0<=ix<w and 0<=iy<h and mask[iy,ix]:selected.append(row)
    return selected


def mask_contact(footprint,origin_xy,star_mask):
    mask=np.asarray(footprint,bool);ox,oy=map(int,origin_xy)
    mx,my=map(int,star_mask.origin_xy);h,w=mask.shape;mh,mw=star_mask.pixels.shape
    xa,ya=max(ox,mx),max(oy,my);xb,yb=min(ox+w,mx+mw),min(oy+h,my+mh)
    return bool(xa<xb and ya<yb and np.any(mask[ya-oy:yb-oy,xa-ox:xb-ox]&star_mask.pixels[ya-my:yb-my,xa-mx:xb-mx]))


def evaluate_band(*,survey,clean,snr,kron_gap,ellipse,footprint,origin_xy,dao_rows,
                  gaia_masks=(),input_kind,additional_reasons=(),policy=IsolatedSeedPolicy(),
                  source_class=None,allow_blue_strict_center=False,
                  signal=None,sigma_ref=None,psf_fwhm=None,valid=None,blank_mask=None):
    """Require one reliable body and raw-threshold morphology in each band.

    kron_gap must have been computed against the complete neighbor pool; this
    function deliberately takes no neighbor class/SNR array with which to trim
    it. Missing detections, inputs, or masks are never silently accepted.
    """
    if input_kind!='full_coadd':raise ValueError('Isolated donor selection requires full_coadd, never half_coadd')
    gap_limit=policy.ground_kron_gap if is_ground(survey) else policy.space_kron_gap
    reasons=list(additional_reasons);fp=np.asarray(footprint,bool)
    if fp.ndim!=2:raise ValueError('Footprint must be 2-D')
    blue_exception=bool(allow_blue_strict_center and source_class==4)
    if not clean and not blue_exception:reasons.append('not_clean')
    if not np.isfinite(snr) or snr<=policy.minimum_snr:reasons.append('snr_not_above_limit')
    if not np.isfinite(kron_gap) or kron_gap<=gap_limit:reasons.append('kron_not_isolated')
    if not fp.any():reasons.append('empty_footprint')
    if fp.size and (fp[0].any() or fp[-1].any() or fp[:,0].any() or fp[:,-1].any()):reasons.append('footprint_touches_cutout_edge')
    candidates=[r for r in dao_rows if np.isfinite(r.get('score',np.nan)) and r['score']>policy.dao_threshold]
    inside=points_in_footprint(fp,origin_xy,candidates)
    if signal is None or sigma_ref is None or psf_fwhm is None or valid is None:
        raise ValueError('V2 requires native signal, sigma_ref, PSF FWHM and validity; footprint alone cannot certify morphology')
    body=assess_reliable_body(signal,sigma_ref,fp,valid=valid,origin_xy=origin_xy,
        center_xy=ellipse[:2],psf_fwhm=psf_fwhm,dao_rows=inside,blank_mask=blank_mask,
        minimum_fraction=policy.minimum_main_fraction,minimum_area_exclusive=policy.minimum_main_area_exclusive,
        threshold_sigma=policy.morphology_threshold_sigma,smoothing_psf_fraction=policy.body_smoothing_psf_fraction,
        peak_snr_min=policy.body_peak_snr_min,prominence_snr_min=policy.body_prominence_snr_min,
        separation_psf_min=policy.body_separation_psf_min,branch_beam_fraction=policy.body_branch_beam_fraction)
    reasons.extend(body['reasons'])
    # Same survey margin as the Kron rule, not an unconditional 1.25 for HSC.
    x,y,a,b,t=map(float,ellipse);expanded=(x,y,gap_limit*a,gap_limit*b,t)
    hits=[]
    for key,star in gaia_masks:
        if star.intersects(expanded) or mask_contact(fp,origin_xy,star):hits.append(str(key))
    if hits:reasons.append('gaia_bright_star_mask_contact')
    if not np.isfinite([x,y,a,b,t]).all() or min(a,b)<=0:reasons.append('invalid_kron_geometry')
    reasons=list(dict.fromkeys(reasons))
    return dict(candidate_pass=not reasons,reasons=reasons,kron_gap_threshold=gap_limit,
        blue_strict_center_exception=blue_exception,
        morphology=body['morphology'],reliable_body_count=body['reliable_body_count'],body_review=body,
        dao_peak_count=len(inside),dao_peaks=inside,gaia_mask_hits=hits,
        gaia_magnitude_column=gaia_magnitude_column(survey),gaia_magnitude_limit=policy.gaia_magnitude_limit,
        footprint_pixels=int(fp.sum()),input_kind=input_kind,approved_training_label=False)
