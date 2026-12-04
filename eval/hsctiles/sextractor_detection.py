"""Single-band native science SExtractor for the native-SAM comparison browser.

Noise/PSF helpers retained from the 2026-11-18 controlled halo comparison.
Only noise estimation uses diagonal differences: detection science is unchanged.
"""
from __future__ import annotations
import json, math, shlex, subprocess
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.stats import SigmaClip
from astropy.table import Table
from photutils.background import Background2D, MedianBackground, MADStdBackgroundRMS
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from preprocessing.utils.jwst_star_psf import pixel_integrated_psf, star_asset

PARAMS = ['NUMBER','X_IMAGE','Y_IMAGE','XWIN_IMAGE','YWIN_IMAGE','XPEAK_IMAGE','YPEAK_IMAGE',
          'FLAGS','FLAGS_WIN','A_IMAGE','B_IMAGE','THETA_IMAGE','KRON_RADIUS',
          'FLUX_MAX','FLUX_AUTO','FLUXERR_AUTO','ISOAREA_IMAGE']
COMMON = dict(DETECT_THRESH=1.5, ANALYSIS_THRESH=1.5, DETECT_MINAREA=5,
    DEBLEND_NTHRESH=32, DEBLEND_MINCONT=.005, CLEAN='Y', CLEAN_PARAM=1.,
    BACK_SIZE=64, BACK_FILTERSIZE=3, BACK_TYPE='AUTO', BACK_VALUE=0.,
    BACKPHOTO_TYPE='GLOBAL', GAIN=0., SATUR_LEVEL=1e20,
    MEMORY_PIXSTACK=2000000, MEMORY_OBJSTACK=10000,
    rms_method='mesh', rms_box=64, kernel='gaussian', kernel_size=9,
    gaussian_fwhm=0., filter_file='', rms_file='')
PRESETS = {'normal': dict(COMMON), 'improved': dict(COMMON, DETECT_THRESH=2.5,
    ANALYSIS_THRESH=2.5, DETECT_MINAREA=3, DEBLEND_NTHRESH=64,
    DEBLEND_MINCONT=.00001, CLEAN='N', BACK_SIZE=16, BACK_FILTERSIZE=1,
    rms_method='difference', rms_box=32)}


def validate(config):
    unknown = set(config) - set(COMMON)
    if unknown: raise ValueError('Unsupported SExtractor settings: '+', '.join(sorted(unknown)))
    cfg = {**COMMON, **config}
    integers = ['DETECT_MINAREA','DEBLEND_NTHRESH','BACK_SIZE','BACK_FILTERSIZE',
                'MEMORY_PIXSTACK','MEMORY_OBJSTACK','rms_box','kernel_size']
    for key in integers:
        value = float(cfg[key])
        if not np.isfinite(value) or value != int(value) or value < 1:
            raise ValueError(key+' must be a positive integer')
        cfg[key] = int(value)
    for key in ['DETECT_THRESH','ANALYSIS_THRESH','DEBLEND_MINCONT','CLEAN_PARAM','GAIN','SATUR_LEVEL','BACK_VALUE','gaussian_fwhm']:
        cfg[key] = float(cfg[key])
        if not np.isfinite(cfg[key]): raise ValueError(key+' must be finite')
    if min(cfg['DETECT_THRESH'],cfg['ANALYSIS_THRESH'],cfg['SATUR_LEVEL']) <= 0:
        raise ValueError('Detection/analysis thresholds and saturation level must be positive')
    if not 0 <= cfg['DEBLEND_MINCONT'] <= 1 or cfg['DEBLEND_NTHRESH'] > 64:
        raise ValueError('Installed SExtractor supports DEBLEND_NTHRESH <=64 and MINCONT in [0,1]')
    if cfg['BACK_SIZE'] < 8 or cfg['rms_box'] < 8 or cfg['kernel_size'] < 3 or cfg['kernel_size'] % 2 != 1:
        raise ValueError('Background/RMS size >=8; kernel size must be odd and >=3')
    if cfg['BACK_FILTERSIZE'] % 2 != 1: raise ValueError('BACK_FILTERSIZE must be odd')
    if cfg['gaussian_fwhm'] < 0 or cfg['GAIN'] < 0: raise ValueError('FWHM and GAIN must be nonnegative')
    for key, allowed in dict(CLEAN=['Y','N'], BACK_TYPE=['AUTO','MANUAL'], BACKPHOTO_TYPE=['GLOBAL','LOCAL'],
        rms_method=['mesh','difference','file'], kernel=['gaussian','psf','file']).items():
        if cfg[key] not in allowed: raise ValueError(f'{key} must be one of {allowed}')
    for key in ['filter_file','rms_file']:
        cfg[key] = str(cfg[key])
    return cfg


def load_config(text, base=None, *, defaults=None):
    """Load our JSON, or the editable subset of a native .sex configuration.

    Never inherit catalog/check-image paths from an imported file. Outputs and
    weight geometry are always owned by the run directory. Editable settings
    override the supplied preset or the standard defaults.
    """
    if text.lstrip().startswith('{'):
        value = json.loads(text)
        value = value.get('sextractor', value.get('config', value))
        if not isinstance(value, dict): raise ValueError('SExtractor configuration must be an object')
        config = validate({**(defaults or {}), **value})
    else:
        value = {}
        ignored = []
        for line in text.splitlines():
            tokens = shlex.split(line, comments=True)
            if len(tokens) < 2: continue
            key, val = tokens[0], ' '.join(tokens[1:])
            if key == 'FILTER_NAME': value.update(kernel='file', filter_file=val)
            elif key in COMMON: value[key] = val
            else: ignored.append(key)
        if not value: raise ValueError('No supported SExtractor parameters in configuration')
        config = validate({**(defaults or {}), **value})
        config['_ignored_import_keys'] = sorted(set(ignored))
    if base:
        for key in ['filter_file','rms_file']:
            if config.get(key): config[key] = str((Path(base)/config[key]).expanduser().resolve())
    return config


def detect(raw, valid, header, band, pixel_scale, config, output, executable='/usr/bin/source-extractor'):
    cfg = validate(config)
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    if not valid.any(): raise ValueError('No valid science pixels')
    if cfg['rms_method'] == 'difference':
        rms, bg, blank, noise = difference_rms_map(raw, valid, cfg['rms_box'])
    elif cfg['rms_method'] == 'file':
        rms = np.asarray(fits.getdata(Path(cfg['rms_file']).expanduser()), np.float32)
        if rms.shape != raw.shape or not np.isfinite(rms[valid]).all() or (rms[valid] <= 0).any():
            raise ValueError('RMS image must match the native tile and be positive/finite')
        noise = dict(method='external RMS', path=cfg['rms_file'])
    else:
        rms, bg, blank, noise = rms_map(raw, valid, cfg['rms_box'], 3)
    filter_path = output/'kernel.conv'
    kinfo = {}
    if cfg['kernel'] == 'file':
        original = Path(cfg['filter_file']).expanduser().resolve()
        filter_path.write_bytes(original.read_bytes()); kinfo['source'] = str(original)
    else:
        if cfg['gaussian_fwhm'] > 0 and cfg['kernel'] == 'gaussian':
            half = cfg['kernel_size']//2; yy,xx = np.mgrid[-half:half+1,-half:half+1]
            kernel = np.exp(-(xx*xx+yy*yy)/(2*(cfg['gaussian_fwhm']/2.354820045)**2))
            kernel /= kernel.sum(); kinfo = dict(gaussian_fwhm_pixels=cfg['gaussian_fwhm'])
        else:
            # Non-JWST data need an explicit Gaussian seeing in pixels.
            if not str(band).upper().startswith('F'):
                raise ValueError('For '+str(band)+' select Gaussian and set gaussian_fwhm in native pixels, or load a custom filter file')
            filters, kinfo = kernels(band, pixel_scale, cfg['kernel_size'], {})
            kernel = filters[cfg['kernel']]
        filter_path.write_text('CONV NORM\n'+'\n'.join(' '.join(f'{v:.12g}' for v in r) for r in kernel)+'\n')
    image_path, rms_path = output/'science.fits', output/'rms.fits'
    fits.writeto(image_path, np.where(valid, raw, 0.).astype(np.float32), header, overwrite=True)
    fits.writeto(rms_path, np.where(valid, rms, 1e30).astype(np.float32), header, overwrite=True)
    (output/'params.txt').write_text('\n'.join(PARAMS)+'\n')
    options = {k:v for k,v in cfg.items() if k.isupper()}
    options.update(CATALOG_NAME=output/'catalog.txt', CATALOG_TYPE='ASCII_HEAD', PARAMETERS_NAME=output/'params.txt',
        DETECT_TYPE='CCD', THRESH_TYPE='RELATIVE', FILTER='Y', FILTER_NAME=filter_path,
        WEIGHT_TYPE='MAP_RMS', WEIGHT_IMAGE=rms_path, WEIGHT_THRESH=1e20, WEIGHT_GAIN='N', RESCALE_WEIGHTS='N',
        PIXEL_SCALE=pixel_scale, SEEING_FWHM=kinfo.get('gaussian_fwhm_pixels',2.)*pixel_scale,
        PHOT_AUTOPARAMS='2.5,3.5', PHOT_APERTURES=5., MEMORY_BUFSIZE=1024,
        CHECKIMAGE_TYPE='SEGMENTATION,BACKGROUND,FILTERED',
        CHECKIMAGE_NAME=','.join(str(output/f'{n}.fits') for n in ['segmentation','background','filtered']), VERBOSE_TYPE='NORMAL')
    default = subprocess.check_output([str(executable),'-d'], text=True)
    (output/'run.sex').write_text(default+'\n'+'\n'.join(f'{k:<24} {v}' for k,v in options.items())+'\n')
    command = [str(executable), str(image_path), '-c', str(output/'run.sex')]
    with (output/'sextractor.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    cat = output/'catalog.txt'
    table = Table.read(cat, format='ascii.sextractor') if any(s.strip() and not s.startswith('#') for s in cat.read_text().splitlines()) else []
    rows = []
    for source in table:
        if int(source['FLAGS']) & 192: raise RuntimeError('SExtractor memory overflow; increase memory stacks')
        x,y = float(source['XWIN_IMAGE'])-1,float(source['YWIN_IMAGE'])-1
        if not np.isfinite([x,y]).all() or not (0<=x<raw.shape[1] and 0<=y<raw.shape[0]) or int(source['FLAGS_WIN']):
            x,y = float(source['X_IMAGE'])-1,float(source['Y_IMAGE'])-1
        if not np.isfinite([x,y]).all(): raise ValueError('Nonfinite SExtractor centroid')
        iy,ix = np.clip(np.rint([y,x]).astype(int),[0,0],np.array(raw.shape)-1)
        if not valid[iy,ix]: continue
        kron = float(source['KRON_RADIUS'])
        rows.append(dict(id=int(source['NUMBER']), x=x, y=y,
            major=kron*float(source['A_IMAGE']), minor=kron*float(source['B_IMAGE']),
            theta=math.radians(float(source['THETA_IMAGE'])),
            score=float(source['FLUX_MAX'])/float(rms[iy,ix]), flags=int(source['FLAGS']),
            xpeak=float(source['XPEAK_IMAGE'])-1, ypeak=float(source['YPEAK_IMAGE'])-1))
    provenance = dict(config=cfg, command=command, effective_parameters={k:str(v) for k,v in options.items()},
        noise=noise, kernel=kinfo, native_shape=list(raw.shape), science_scaled=False,
        galaxy_model_subtracted=False, score_definition='FLUX_MAX / native RMS at center; not calibrated probability')
    (output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    return rows, np.asarray(fits.getdata(output/'segmentation.fits'), np.int32), provenance

def rms_map(raw,valid,box,filter_size):
    work=np.where(valid,raw,0.).astype(np.float32)
    kw=dict(box_size=box,filter_size=filter_size,sigma_clip=SigmaClip(sigma=3.,maxiters=8),
            bkg_estimator=MedianBackground(),bkgrms_estimator=MADStdBackgroundRMS(),exclude_percentile=80.)
    first=Background2D(work,mask=~valid,**kw)
    seeds=valid&((raw-first.background)>3*first.background_rms)
    masked=ndi.binary_dilation(seeds,iterations=2)|~valid
    refined=Background2D(work,mask=masked,**kw)
    rms=np.asarray(refined.background_rms,np.float32)
    if not np.isfinite(rms[valid]).all() or np.any(rms[valid]<=0):raise ValueError('Invalid common RMS map')
    blank=valid&~masked
    return rms,np.asarray(refined.background,np.float32),blank,dict(method='source-masked mesh MAD (two passes)',
        box=box,filter_size=filter_size,masked_fraction=float(masked.mean()),median_rms=float(np.median(rms[valid])))

def difference_rms_map(raw,valid,box):
    """Noise-only gradient rejection; science image is never differenced.

    The 2x2 diagonal difference cancels a local plane. Its MAD is calibrated
    against the original pixel RMS in flat meshes, retaining a sky-noise floor.
    This is an empirical noise estimate, not an exact photon-variance model.
    """
    reference,bg,blank,reference_info=rms_map(raw,valid,64,3)
    delta=(raw[:-1,:-1]-raw[1:,:-1]-raw[:-1,1:]+raw[1:,1:])/2.
    usable=valid[:-1,:-1]&valid[1:,:-1]&valid[:-1,1:]&valid[1:,1:]
    h,w=raw.shape;ny,nx=math.ceil((h-1)/box),math.ceil((w-1)/box)
    mesh=np.full((ny,nx),np.nan)
    for iy in range(ny):
        for ix in range(nx):
            sl=np.s_[iy*box:min((iy+1)*box,h-1),ix*box:min((ix+1)*box,w-1)]
            values=delta[sl][usable[sl]]
            if len(values)<32:continue
            sample=SigmaClip(sigma=3.,maxiters=8)(values).compressed()
            if len(sample)>=24:mesh[iy,ix]=1.4826*np.median(abs(sample-np.median(sample)))
    good=np.isfinite(mesh)&(mesh>0)
    if not good.any():raise ValueError('No valid difference-noise meshes')
    nearest=ndi.distance_transform_edt(~good,return_distances=False,return_indices=True)
    mesh[~good]=mesh[tuple(nearest[:,~good])];mesh=ndi.median_filter(mesh,size=3,mode='nearest')
    yy=(np.arange(h)+.5)/box-.5;xx=(np.arange(w)+.5)/box-.5
    native=ndi.map_coordinates(mesh,np.broadcast_arrays(yy[:,None],xx[None,:]),order=1,mode='nearest')
    flat=blank&(reference<=np.percentile(reference[blank],25))
    if flat.sum()<128:raise ValueError('Insufficient flat-sky calibration pixels for difference RMS')
    factor=max(1.,float(np.median(reference[flat]/native[flat])))
    floor=float(np.median(reference[flat]))*.8
    rms=np.maximum(native*factor,floor).astype(np.float32)
    return rms,bg,blank,dict(method='plane-cancelling 2x2 differences, calibrated to flat-sky pixel MAD',
        box=box,flat_sky_calibration_pixels=int(flat.sum()),difference_to_pixel_RMS_factor=factor,
        sky_RMS_floor=floor,median_rms=float(np.median(rms[valid])),reference=reference_info,
        reference_over_corrected_percentiles=np.percentile(reference[valid]/rms[valid],[5,50,95,99]).tolist(),
        limitation='Empirical covariance/shot-noise proxy; never substitutes for a true matched exposure variance map')

def kernels(band,pixel_scale,size,overrides):
    half=size//2;yy,xx=np.mgrid[-half:half+1,-half:half+1]
    psf=np.maximum(0,pixel_integrated_psf(band,xx,yy,pixel_scale));energy=float(psf.sum())
    if energy<=0:raise ValueError('Empty PSF kernel')
    core=xx*xx+yy*yy<=2.5**2
    def residual(z):return (z[0]*np.exp(-(xx*xx+yy*yy)/(2*z[1]**2))-psf)[core]
    fit=least_squares(residual,[float(psf.max()),.8],bounds=([0,.2],[np.inf,4.]))
    fwhm=float(overrides.get(band,fit.x[1]*2.354820045))
    gaussian=np.exp(-(xx*xx+yy*yy)/(2*(fwhm/2.354820045)**2));gaussian/=gaussian.sum();psf/=psf.sum()
    broad=np.exp(-(xx*xx+yy*yy)/(2*(3*fwhm/2.354820045)**2));broad/=broad.sum()
    compensated=gaussian-broad;compensated/=np.sqrt(np.sum(compensated**2))
    return dict(gaussian=gaussian,psf=psf,gaussian_compensated=compensated),dict(gaussian_fwhm_pixels=fwhm,psf_stamp_energy_before_filter_normalization=energy,
        size=size,pixel_scale_arcsec=pixel_scale,psf_source=star_asset()[0]['filters'][band],
        notes='Approximate pixel-integrated library PSF core; coadd-specific field/drizzle PSF not fitted. Kernel normalization is filtering only, not science scaling.')

