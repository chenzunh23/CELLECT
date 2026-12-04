"""Conservative single-body evidence, not an astrophysical deblend truth.

Raw 3-sigma topology is measured BEFORE cleanup. A separately smoothed image
is used only for brightness basins/saddles, never as a replacement flux model,
PSF, physical threshold image, or catalogue. DAO response extrema are evidence
locations rather than an object count. All distances are native pixels.
"""
import heapq
import numpy as np
from scipy import ndimage as ndi

CONNECTIVITY=np.ones((3,3),bool)


def component_metrics(mask,*,center_xy=None):
    """Return 8-connected raw topology and the unmodified largest component."""
    mask=np.asarray(mask,bool)
    if mask.ndim!=2:raise ValueError('Morphology mask must be two-dimensional')
    labels,n=ndi.label(mask,CONNECTIVITY)
    sizes=np.bincount(labels.ravel(),minlength=n+1);sizes[0]=0
    owner=int(np.argmax(sizes)) if n else 0
    main=(labels==owner) if owner else np.zeros_like(mask)
    area=int(mask.sum());largest=int(sizes[owner]) if owner else 0
    distance=None
    if largest and center_xy is not None:
        yy,xx=np.nonzero(main)
        distance=float(np.min(np.hypot(xx-center_xy[0],yy-center_xy[1])))
    return dict(total_area=area,largest_area=largest,largest_fraction=largest/area if area else 0.,
        components=int(n),main_distance_to_prompt=distance),main


def _clipped_noise(values):
    values=np.asarray(values,float);values=values[np.isfinite(values)]
    for _ in range(8):
        if len(values)<128:return None
        median=float(np.median(values));sigma=float(1.4826022185*np.median(abs(values-median)))
        if not np.isfinite(sigma) or sigma<=0:return None
        good=abs(values-median)<=3*sigma
        if good.all():return median,sigma,len(values)
        values=values[good]
    return median,sigma,len(values)


def _ascend(image,allowed,xy):
    x,y=map(int,xy);h,w=image.shape
    if not (0<=x<w and 0<=y<h and allowed[y,x]):return None
    for _ in range(image.size):
        xa,xb=max(0,x-1),min(w,x+2);ya,yb=max(0,y-1),min(h,y+2)
        patch=np.where(allowed[ya:yb,xa:xb],image[ya:yb,xa:xb],-np.inf)
        iy,ix=np.unravel_index(int(np.argmax(patch)),patch.shape);nx,ny=xa+ix,ya+iy
        if image[ny,nx]<=image[y,x]:return x,y
        x,y=nx,ny
    raise RuntimeError('Brightness ascent failed to terminate')


def _merge_levels(image,allowed,root):
    """Exact maximin level joining every pixel to the main brightness core."""
    best=np.full(image.shape,-np.inf);x,y=root;best[y,x]=image[y,x]
    queue=[(-float(best[y,x]),y,x)];h,w=image.shape
    while queue:
        negative,y,x=heapq.heappop(queue);level=-negative
        if level<best[y,x]:continue
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                if not (dx or dy):continue
                yy,xx=y+dy,x+dx
                if not (0<=yy<h and 0<=xx<w and allowed[yy,xx]):continue
                value=min(level,float(image[yy,xx]))
                if value>best[yy,xx]:
                    best[yy,xx]=value;heapq.heappush(queue,(-value,yy,xx))
    return best


def assess_reliable_body(signal,sigma_ref,footprint,*,valid,origin_xy,center_xy,
                         psf_fwhm,dao_rows,blank_mask=None,minimum_fraction=.8,
                         minimum_area_exclusive=16,threshold_sigma=3.,
                         smoothing_psf_fraction=.25,peak_snr_min=5.,
                         prominence_snr_min=3.,separation_psf_min=.75,
                         branch_beam_fraction=.25,stop_on_morphology_failure=False):
    signal=np.asarray(signal,float);fp=np.asarray(footprint,bool);valid=np.asarray(valid,bool)
    if signal.ndim!=2 or fp.shape!=signal.shape or valid.shape!=signal.shape:
        raise ValueError('Body signal, footprint and validity shapes must agree')
    if not np.isfinite(sigma_ref) or sigma_ref<=0 or not np.isfinite(psf_fwhm) or psf_fwhm<=0:
        raise ValueError('Positive native sigma_ref and PSF FWHM are required')
    if not 0<minimum_fraction<=1 or minimum_area_exclusive<0:
        raise ValueError('Invalid morphology thresholds')
    params=np.asarray([threshold_sigma,smoothing_psf_fraction,peak_snr_min,prominence_snr_min,separation_psf_min,branch_beam_fraction])
    if not np.isfinite(params).all() or np.any(params<=0):raise ValueError('Invalid body evidence settings')
    valid=valid&np.isfinite(signal);fp=fp&valid;ox,oy=origin_xy
    local_center=(center_xy[0]-ox,center_xy[1]-oy)
    raw3=fp&(signal>threshold_sigma*sigma_ref)
    topology,main=component_metrics(raw3,center_xy=local_center);reasons=[]
    if topology['largest_fraction']<minimum_fraction:reasons.append('main_component_fraction_below_limit')
    if topology['largest_area']<=minimum_area_exclusive:reasons.append('main_component_area_not_above_limit')
    if topology['main_distance_to_prompt'] is None or topology['main_distance_to_prompt']>max(2.,psf_fwhm/2):
        reasons.append('largest_component_not_at_prompt')
    result=dict(morphology=topology,morphology_threshold_sigma=float(threshold_sigma),
        morphology_minimum_fraction=float(minimum_fraction),morphology_minimum_area_exclusive=int(minimum_area_exclusive),
        reliable_body_count=0,brightness_cores=[],reasons=reasons,passed=False,
        body_evaluated=False,
        mask_cleanup_before_measurement=False,
        method='PSF-relative brightness ascent plus exact maximin saddle and branch-area evidence')
    if not main.any() or (stop_on_morphology_failure and reasons):return result
    result['body_evaluated']=True
    sigma=max(.5,smoothing_psf_fraction*psf_fwhm)
    weights=ndi.gaussian_filter(valid.astype(float),sigma,mode='constant')
    smooth=ndi.gaussian_filter(np.where(valid,signal,0.),sigma,mode='constant')/np.maximum(weights,1e-20)
    safe=valid&(weights>=1-1e-6);allowed=fp&safe
    # Prefer the caller's all-neighbour/source-masked native background pixels.
    # Otherwise calibrate only outside dilated positive sources and support.
    if blank_mask is not None:
        blank=np.asarray(blank_mask,bool)
        if blank.shape!=fp.shape:raise ValueError('Blank-sky mask shape mismatch')
        blank=blank&safe&~fp;noise_mode='caller all-neighbour masked blank sky'
    else:
        sources=fp|(valid&(signal>3*sigma_ref))
        blank=safe&~ndi.binary_dilation(sources,iterations=max(2,int(np.ceil(3*sigma))))
        noise_mode='source-masked clipped local blank sky'
    noise=_clipped_noise(smooth[blank])
    if noise is None:
        result['reasons'].append('body_noise_untrusted');return result
    median,scatter,nblank=noise
    result.update(smoothing_sigma_pixels=float(sigma),filtered_blank_sigma=float(scatter),
        filtered_blank_median=float(median),filtered_blank_pixels=int(nblank),noise_mode=noise_mode)
    possible=main&allowed
    if not possible.any():result['reasons'].append('body_smoothing_support_invalid');return result
    y,x=np.unravel_index(int(np.argmax(np.where(possible,smooth,-np.inf))),signal.shape)
    root=_ascend(smooth,allowed,(x,y))
    if root is None:result['reasons'].append('body_smoothing_support_invalid');return result
    if not main[root[1],root[0]]:result['reasons'].append('main_core_outside_largest_component')
    roots={root:[]}
    for row in dao_rows:
        xx=row.get('anchor_x',row['x'])-ox;yy=row.get('anchor_y',row['y'])-oy
        if not np.isfinite([xx,yy]).all():continue
        peak=_ascend(smooth,allowed,(int(np.floor(xx+.5)),int(np.floor(yy+.5))))
        if peak is not None:roots.setdefault(peak,[]).append(str(row.get('candidate_id',row.get('id',''))))
    merge=_merge_levels(smooth,allowed,root)
    beam=2*np.pi*(psf_fwhm/2.354820045)**2;minimum_branch=max(2,int(np.ceil(branch_beam_fraction*beam)))
    result.update(minimum_branch_pixels=minimum_branch,minimum_core_separation_pixels=float(separation_psf_min*psf_fwhm))
    count=0
    for peak,candidates in sorted(roots.items(),key=lambda item:(item[0]!=root,-smooth[item[0][1],item[0][0]],item[0])):
        x,y=peak;height=float((smooth[y,x]-median)/scatter)
        is_main=peak==root;level=float(merge[y,x]);saddle_connected=bool(np.isfinite(level))
        if not saddle_connected:level=median
        prominence=float((smooth[y,x]-level)/scatter)
        above=allowed&(smooth>level)
        if is_main:
            branch_area=topology['largest_area'];independent=height>=peak_snr_min
            if not independent:result['reasons'].append('main_body_not_significant')
        else:
            labels,_=ndi.label(above,CONNECTIVITY);owner=int(labels[y,x]);branch_area=int(np.count_nonzero(labels==owner)) if owner else 0
            distance=float(np.hypot(x-root[0],y-root[1]))
            independent=height>=peak_snr_min and prominence>=prominence_snr_min and branch_area>=minimum_branch and distance>=separation_psf_min*psf_fwhm
            # A strongly separated close double must be REVIEWed, not silently
            # merged just because its distance is below an optical-scale rule.
            if height>=peak_snr_min and prominence>=2*prominence_snr_min and branch_area>=minimum_branch and distance<separation_psf_min*psf_fwhm:
                result['reasons'].append('ambiguous_close_double_core')
        if independent:count+=1
        result['brightness_cores'].append(dict(x=int(x+ox),y=int(y+oy),main=is_main,
            dao_candidates=candidates,brightness_snr=height,prominence_snr=prominence,
            saddle_value=level,saddle_connected=saddle_connected,
            above_saddle_pixels=branch_area,independent_body=bool(independent)))
    result['reliable_body_count']=count
    if count!=1:result['reasons'].append('no_reliable_body' if count==0 else 'multiple_reliable_bodies')
    result['reasons']=list(dict.fromkeys(result['reasons']));result['passed']=not result['reasons']
    return result
