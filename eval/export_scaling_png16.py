#!/usr/bin/env python3
"""Export browser z-score / log / Lupton RGB as true 16-bit PNGs, clipped ±5.

No checkpoint or GPU is needed. RGB channel order: R=zscore, G=log, B=Lupton.
PNG rows are top-down for viewing; the inverse reader restores native lower
origin by default. Integer zero point 16383 allocates more codes to positive
values using a documented, invertible piecewise-linear encoding.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
CHANNELS=('zscore','log','lupton')
CLIP=5.0
ZERO=16383
SURVEYS={'abell':'jwst_abell','jwst_abell':'jwst_abell',
         'cosmos':'jwst_cosmos','jwst_cosmos':'jwst_cosmos',
         'hsc':'hsc_image','hsc_image':'hsc_image','ztf':'ztf','jwst':'jwst'}


def encode_scaled(values, zero=ZERO):
    """[-5,0,+5] -> [0,zero,65535], with separate signed slopes.

    Linear positive step ~=0.00010172; negative step ~=0.00030519.
    Nonfinite input is rejected; the caller must explicitly handle missing data.
    """
    if not 0<int(zero)<65535:raise ValueError('zero must be between 1 and 65534')
    x=np.asarray(values,dtype=np.float64)
    if not np.isfinite(x).all():raise ValueError('Nonfinite scaling pixels must be masked before encoding')
    x=np.clip(x,-CLIP,CLIP)
    codes=np.where(x<0,zero+x*(zero/CLIP),zero+x*((65535-zero)/CLIP))
    return np.rint(codes).clip(0,65535).astype(np.uint16)


def decode_scaled(codes, zero=ZERO):
    if not 0<int(zero)<65535:raise ValueError('zero must be between 1 and 65534')
    a=np.asarray(codes)
    if a.dtype!=np.uint16:raise ValueError(f'Expected uint16 PNG pixels, received {a.dtype}; decoding to 8-bit loses precision')
    delta=a.astype(np.float64)-zero
    return np.where(delta<0,delta*(CLIP/zero),delta*(CLIP/(65535-zero))).astype(np.float32)


def png_info(path):
    header=Path(path).read_bytes()[:33]
    if header[:8]!=b'\x89PNG\r\n\x1a\n' or header[12:16]!=b'IHDR':raise ValueError('Not a PNG with an IHDR header')
    w,h,bits,color,comp,filt,interlace=struct.unpack('>IIBBBBB',header[16:29])
    return dict(width=w,height=h,bit_depth=bits,color_type=color,
                channels={0:1,2:3,4:2,6:4}.get(color),interlace=interlace)


def write_png16(path, pixels):
    """Write gray or RGB uint16 without Pillow's RGB8 conversion."""
    path=Path(path);a=np.asarray(pixels)
    if a.dtype!=np.uint16:raise ValueError('write_png16 requires uint16')
    if a.ndim==3 and a.shape[-1]==3:
        encoded=a[...,::-1].copy()  # OpenCV's writer takes BGR, PNG stores RGB.
        color_type=2
    elif a.ndim==2:encoded=a;color_type=0
    else:raise ValueError('Pixels must be HxW gray or HxWx3 RGB')
    ok,payload=cv2.imencode('.png',encoded,[cv2.IMWRITE_PNG_COMPRESSION,6])
    if not ok:raise RuntimeError('OpenCV could not encode PNG16')
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_bytes(payload.tobytes());temporary.replace(path)
    info=png_info(path)
    if info['bit_depth']!=16 or info['color_type']!=color_type:raise RuntimeError(f'Unexpected PNG format: {info}')
    recovered=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if a.ndim==3:recovered=recovered[...,::-1]
    if recovered.dtype!=np.uint16 or not np.array_equal(recovered,a):raise RuntimeError('PNG16 integer round-trip mismatch')
    return info


def read_scaled_png(path, *, channel_first=True, native_origin=True, zero=None):
    """Read an exported RGB PNG as float32 ±5; uses its companion JSON.

    Returns CHW in native lower origin by default. This is a numerical helper,
    not a guarantee that a hosted vision model preserves 16-bit PNG precision.
    """
    path=Path(path)
    metadata=json.loads(path.with_suffix('.json').read_text()) if path.with_suffix('.json').exists() else {}
    if zero is None:zero=metadata.get('encoding',{}).get('zero_code',ZERO)
    if png_info(path)['bit_depth']!=16:raise ValueError('PNG must have 16-bit channels')
    codes=cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if codes is None:raise ValueError(f'Cannot decode {path}')
    if codes.ndim==3:codes=codes[...,::-1].copy()
    values=decode_scaled(codes,zero=zero)
    if native_origin:values=np.flipud(values).copy()
    if channel_first and values.ndim==3:values=values.transpose(2,0,1).copy()
    return values


def tile_name(value):
    value=str(value).strip()
    match=re.fullmatch(r'x(\d+)_?y(\d+)',value,re.I)
    if match:return f'x{int(match[1]):03d}_y{int(match[2]):03d}'
    match=re.fullmatch(r'r(\d+)_?c(\d+)',value,re.I)
    if match:return f'x{int(match[2]):03d}_y{int(match[1]):03d}'
    raise argparse.ArgumentTypeError('Use x1y4, x001_y004, or r4c1 (same zero-based grid indices)')


def band_name(survey,value):
    if survey=='hsc_image':
        return value.upper() if value.upper().startswith(('HSC-','NB')) else 'HSC-'+value.upper()
    if survey=='ztf':return value.lower() if value.lower().startswith('z') else 'z'+value.lower()
    return value.upper()


def full_abell_access(root):
    """Use full-coadd reference pixels on the exact existing Abell parent grid.

    This export-only adapter does not change the training/native-SAM browser.
    If a prepared full parent is missing, reuse its original full mosaic and
    the established reprojection path. Never fall back to half-coadd pixels.
    """
    from eval.datasets.jwst_fields import AbellAccess
    from preprocessing.dataset_inputs import header_info
    from astropy.wcs import WCS
    class FullAbellAccess(AbellAccess):
        def __init__(self,*args,**kwargs):
            self._checked_full_parents=set()
            self._half_parent_paths={}
            super().__init__(*args,**kwargs)

        def _discover(self):
            if self._files_by_patch is None:
                super()._discover()
                for (patch,band),original in list(self._rows.items()):
                    row=dict(original)
                    full_parent=Path(row['reference_fits'])
                    original_full=Path(row['original_reference'])
                    path=full_parent if full_parent.is_file() else original_full
                    if not path.is_file():raise FileNotFoundError(f'No Abell full-coadd science: {patch}/{band}: {path}')
                    self._half_parent_paths[(patch,band)]=Path(row['training_fits'])
                    row['training_fits']=str(full_parent);row['original_training']=str(original_full)
                    self._rows[(patch,band)]=row;self._files_by_patch[patch][band]=path
            return self._files_by_patch

        def grid_header(self,band,patch):
            self._discover();key=(patch,band.lower())
            if key not in self._checked_full_parents:
                full_parent=Path(self._rows[key]['training_fits']);half_parent=self._half_parent_paths[key]
                if full_parent.is_file() and half_parent.is_file():
                    fh,fs,_=header_info(full_parent);hh,hs,_=header_info(half_parent)
                    if fs!=hs:raise ValueError(f'Abell full/half parent shape mismatch: {patch}/{band}')
                    points=np.array([[0.,0.],[2048.,2048.],[4095.,4095.]])
                    world=WCS(hh).celestial.all_pix2world(points,0)
                    aligned=WCS(fh).celestial.all_world2pix(world,0)
                    if not np.allclose(aligned,points,atol=1e-4,rtol=0):raise ValueError(f'Abell full/half WCS mismatch: {patch}/{band}')
                self._checked_full_parents.add(key)
            return super().grid_header(band,patch)
    return FullAbellAccess(root)


def access_args(args,survey):
    from eval.hsctiles.serve_native_sam_browser import parser
    from eval.datasets.ztf import DEFAULT_ZTF_ROOT,DEFAULT_ZTF_CUT_ORIGIN_DIR
    defaults=parser().parse_args([])
    defaults.root=defaults.abell_plan;defaults.jwst_tile_size=512;defaults.image_workers=2
    defaults.cosmos_parent_cache_mb=160;defaults.hsc_sources=[args.hsc_source]
    defaults.hsc_grid_mode='fits';defaults.hsc_tile_stride=args.hsc_tile_stride
    if survey=='hsc_image' and args.hsc_source=='coadd' and args.coadd=='full':
        from eval.datasets.hsc_image import DEFAULT_HSC_OFFICIAL_COADD_FITS_ROOT,DEFAULT_HSC_OFFICIAL_WEIGHT_ROOT
        defaults.hsc_coadd_fits_root=DEFAULT_HSC_OFFICIAL_COADD_FITS_ROOT
        defaults.hsc_coadd_weight_root=DEFAULT_HSC_OFFICIAL_WEIGHT_ROOT
    defaults.ztf_root=DEFAULT_ZTF_ROOT;defaults.ztf_ccd=args.ztf_ccd;defaults.ztf_tile_size=512
    defaults.ztf_cut_origin_dir=DEFAULT_ZTF_CUT_ORIGIN_DIR
    if args.root:
        key={'jwst_abell':'abell_plan','jwst_cosmos':'cosmos_root','hsc_image':'hsc_coadd_fits_root','ztf':'ztf_root','jwst':'jwst_root'}[survey]
        if survey=='hsc_image' and args.hsc_source!='coadd':key='hsc_'+args.hsc_source+'_fits_root'
        setattr(defaults,key,args.root.expanduser().resolve())
    if args.access_options:
        allowed={'abell_plan','cosmos_root','jwst_root','hsc_image_root','hsc_coadd_fits_root','hsc_noisy_fits_root',
                 'hsc_denoised_fits_root','hsc_weight_root','hsc_coadd_weight_root','hsc_variant_weight_root',
                 'hsc_grid_mode','hsc_cutout_plan','ztf_root','ztf_cut_origin_dir','ztf_ccd'}
        options=json.loads(args.access_options.expanduser().read_text())
        unknown=set(options)-allowed
        if unknown:raise ValueError('Unknown access options: '+', '.join(sorted(unknown)))
        for k,value in options.items():
            if value is not None and any(x in k for x in ['root','dir','plan']):value=Path(value).expanduser().resolve()
            setattr(defaults,k,value)
    return defaults


def load_scaled(args,survey,tract,band,tile,cache):
    # Reuse exact adapters/scaling rather than duplicating preprocessing math.
    from eval.hsctiles.browser_core import BrowserState,make_access
    from eval.hsctiles.serve_native_sam_browser import SCALING
    from eval.datasets.array_cache import ArrayCache
    from eval.datasets.parallel_load import ParallelLoad
    from eval.datasets.base import FrameRef
    if 'state' not in cache:
        state=BrowserState.__new__(BrowserState);options=access_args(args,survey)
        state.access=full_abell_access(options.abell_plan) if survey=='jwst_abell' and args.coadd=='full' else make_access(survey,options,tract)
        state.dataset_id=survey
        for key,value in SCALING.items():setattr(state,key,value)
        state._frame_cache=ArrayCache(96*1024**2);state._image_load=ParallelLoad(1,'png16-read');state._scale_load=ParallelLoad(1,'png16-scale')
        cache['state']=state
    state=cache['state'];access=state.access
    token=f'png16_{survey}_{tract}_{args.patch}_{band}_{tile}_{args.frame_index}_{args.visit}'
    if survey in {'jwst_abell','jwst_cosmos'}:
        ix,iy=map(int,tile[1:].split('_y'));x,y=ix*512,iy*512
        ref=FrameRef(token=token,root=str(access.root),tract=tract,patch=args.patch,band=band,
            pack_path=str(access.image_file(band,args.patch)),tile_index=iy*1000+ix,tile_id=tile,
            x0=x,y0=y,x1=x+512,y1=y+512,frame_slot=0,frame_rank=0,frame_index=0,tile_length=1,visit=None,weight=None,scale=None,dataset=survey)
        ny,nx=access._shape(band,args.patch)
        if not (0<=x<nx and 0<=y<ny):raise ValueError(f'{tile} outside {nx}x{ny} native image')
        raw,valid,_=access.read_window(band,args.patch,x,y,512,512)
        scaled=state._scaled_input_for_ref(ref)
        valid=np.asarray(access.input_valid_mask(ref),bool)
    else:
        ref=access.make_ref(token=token,patch=args.patch,band=band,tile_id=tile,frame_slot=args.frame_index,
            frame_rank=args.frame_index,frames_per_tile=max(1,args.frame_index+1),visit=args.visit,strict_visit=args.visit is not None)
        raw=state._detection_image_for_ref(ref);scaled=state._scaled_input_for_ref(ref,raw)
        valid=np.isfinite(raw)
    scaled=np.asarray(scaled,dtype=np.float32)
    if scaled.shape!=(3,512,512):raise ValueError(f'Expected three 512x512 scaling channels, got {scaled.shape}')
    if not valid.any():raise ValueError('No valid pixels in selected tile')
    valid&=np.isfinite(scaled).all(0)
    if not valid.any():raise ValueError('No finite valid scaling pixels in selected tile')
    scaled=np.clip(np.where(valid[None],scaled,0.),-CLIP,CLIP)
    return scaled,valid,ref,copy.deepcopy(SCALING)


def export_one(args,survey,tract,band,tile,cache):
    scaled,valid,ref,scaling=load_scaled(args,survey,tract,band,tile,cache)
    stem=re.sub(r'[^\w.+-]','_',ref.candidate_id)+'_zscore_log_lupton_clip5_rgb16'
    output=args.output.expanduser().resolve();path=output/(stem+'.png')
    targets=[path,path.with_suffix('.json')]
    if not args.rgb_only:targets.extend(output/(stem+'_'+ch+'.png') for ch in CHANNELS)
    if not valid.all():targets.append(output/(stem+'_valid.png'))
    if not args.overwrite:
        existing=[str(p) for p in targets if p.exists()]
        if existing:raise FileExistsError('Output exists; use --overwrite: '+existing[0])
    encoded=np.flip(encode_scaled(scaled,zero=args.zero_code).transpose(1,2,0),axis=0).copy()
    info=write_png16(path,encoded)
    files=dict(rgb=path.name)
    if not args.rgb_only:
        for k,ch in enumerate(CHANNELS):
            target=output/(stem+'_'+ch+'.png');write_png16(target,encoded[...,k]);files[ch]=target.name
    if not valid.all():
        target=output/(stem+'_valid.png');write_png16(target,np.flipud(valid.astype(np.uint16)*65535));files['valid']=target.name
    restored=read_scaled_png(path,zero=args.zero_code)
    error=np.abs(restored-scaled)
    metadata=dict(schema=1,survey=survey,tract=tract,patch=args.patch,band=band,tile=tile,source_ref=ref.to_dict(),
        coadd_profile=args.coadd if survey=='jwst_abell' or (survey=='hsc_image' and args.hsc_source=='coadd') else 'native',
        scaling=scaling,files=files,png=info,channel_order=dict(R='zscore',G='log',B='lupton'),
        encoding=dict(type='signed piecewise linear',clip_min=-5,clip_max=5,zero_code=args.zero_code,
            negative_step=5/args.zero_code,positive_step=5/(65535-args.zero_code),
            formula='q=round(zero+x*zero/5) if x<0 else round(zero+x*(65535-zero)/5); x clipped to [-5,5]',
            landmarks={'-5':0,'0':args.zero_code,'+5':65535}),
        orientation='PNG top-down; native lower-origin tensor flipped vertically once; no resize',
        valid_pixels=int(valid.sum()),invalid_pixel_value='scaled zero, encoded zero_code; see valid PNG',
        per_channel=[dict(name=ch,minimum=float(scaled[k].min()),maximum=float(scaled[k].max()),
            max_roundtrip_error=float(error[k].max())) for k,ch in enumerate(CHANNELS)],
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        vision_note='RGB PNG is a viewing asset. A hosted vision frontend may resample or reduce bit depth; 16-bit internal model precision is not guaranteed. The JSON specifies exact numeric decoding.')
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(f'{path}\n  RGB16 {info["width"]}x{info["height"]}, channels={info["channels"]}, zero={args.zero_code}, max error={error.max():.7g}',flush=True)
    return path


def cli():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--survey',type=str.lower,choices=sorted(SURVEYS),required=True)
    p.add_argument('--tract',help='Default: default for JWST, 9813 for HSC, 468 for ZTF')
    p.add_argument('--patch',required=True)
    p.add_argument('--band','--bands',nargs='+',required=True)
    p.add_argument('--tile','--tiles',nargs='+',type=tile_name,required=True)
    p.add_argument('--output',type=Path,default=Path('scaled_png16'))
    p.add_argument('--root',type=Path,help='Override selected survey/source image root')
    p.add_argument('--access-options',type=Path,help='JSON of browser FITS access-root overrides')
    p.add_argument('--coadd',choices=['full','half'],default='full',help='Abell/HSC coadd pixels: full (default) or half; COSMOS unchanged')
    p.add_argument('--hsc-source',choices=['coadd','noisy','denoised'],default='coadd')
    p.add_argument('--hsc-tile-stride',type=int,default=368)
    p.add_argument('--ztf-ccd',default='c03')
    p.add_argument('--frame-index',type=int,default=0,help='ZTF exposure rank / HSC group slot, zero based')
    p.add_argument('--visit',type=int,help='Select exact ZTF visit / HSC group')
    p.add_argument('--zero-code',type=int,default=ZERO)
    p.add_argument('--rgb-only',action='store_true',help='Skip separate zscore/log/Lupton grayscale16 PNGs')
    p.add_argument('--overwrite',action='store_true')
    args=p.parse_args()
    if not 0<args.zero_code<65535:p.error('--zero-code must be between 1 and 65534')
    if args.frame_index<0:p.error('--frame-index must be nonnegative')
    survey=SURVEYS[args.survey];tract=args.tract or {'hsc_image':'9813','ztf':'468'}.get(survey,'default')
    if survey=='hsc_image':args.patch=args.patch.replace('_',',')
    cache={}
    try:
        for band in args.band:
            for tile in args.tile:export_one(args,survey,tract,band_name(survey,band),tile,cache)
    except (ValueError,KeyError,FileNotFoundError,FileExistsError) as e:p.error(str(e))


if __name__=='__main__':cli()
