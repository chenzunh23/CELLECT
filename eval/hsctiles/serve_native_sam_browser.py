#!/usr/bin/env python3
"""Detection proposals -> independent, frozen official SAM; grouped QC experiments.

Run from CELLECT: python eval/hsctiles/serve_native_sam_browser.py --port 8820
Both trained detector defaults are ViT-B epoch21; native SAM defaults to the
official sam_vit_b_01ec64.pth, strict loading and direct floating training RGB.
"""
from __future__ import annotations
import argparse
import copy
import csv
import gc
import hashlib
import io
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback
import tempfile
import uuid
from collections import OrderedDict
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from astropy.io import fits
from astropy.visualization import ZScaleInterval
from astropy.wcs import WCS
from eval.datasets.base import FrameRef
from eval.datasets.array_cache import ArrayCache
from eval.datasets.parallel_load import ParallelLoad
from eval.datasets.jwst_fields import DEFAULT_ABELL_PLAN, DEFAULT_COSMOS_ROOT
from eval.hsctiles.browser_core import (BrowserState, make_access, _display_input_uint8,
    _input_display_uint8, _display_filter_image, _display_scaled_plane)
from eval.hsctiles.browser_portal import ensure_portal, register_backend, unregister_backend
from eval.hsctiles.sextractor_detection import PRESETS, validate as validate_sex, load_config as load_sex, detect as sex_detect
from eval.hsctiles import dao_detection as dao
from eval.eval_utils import (load_cellect_model, infer_cellect, select_band_outputs,
    detection_rows, make_training_rgb, write_detection_regions, write_reg, contours,
    polygon_line, input_channel_to_rgb)
from sam_backbone.build_sam import sam_model_registry
from sam_backbone.predictor import SamPredictor

DEFAULT_CONFIDENCE = '/data/czh23/ckpts/sam_vit_b_sky_dense_confidence_fusion_constant_1111/epoch_0021.pt'
DEFAULT_HEATMAP = '/data/czh23/ckpts/sam_vit_b_sky_dense_heatmap_fusion_constant_1110/epoch_0021.pt'
NATIVE_CHECKPOINTS = {'vit_b': '/home/czh23/sam_ckpts/sam_vit_b_01ec64.pth',
    'vit_l': '/home/czh23/sam_ckpts/sam_vit_l_0b3195.pth', 'vit_h': '/home/czh23/sam_ckpts/sam_vit_h_4b8939.pth'}
SAM_LABELS={'vit_b':'ViT-B','vit_l':'ViT-L','vit_h':'ViT-H'}
SAM_ENCODER_WIDTHS={'vit_b':768,'vit_l':1024,'vit_h':1280}
SCALING = dict(scaling_mode='zscore-log-lupton-rgb', clip_threshold=5., log_a=1000.,
    log_high_percentile=99.5, lupton_stretch=.5, lupton_q=20., anscombe_clip=False,
    anscombe_scale=1000., jwst_input_scaling='training_parent')
CACHE_VERSION = 3
DEFAULT_CONFIG = dict(selection=dict(dataset='jwst_abell', tract='default', patch='x+01_y+00',
        bands=['F115W'], tiles=['x001_y004']),
    detection=dict(method='confidence', threshold=2., nms_radius=2, min_kron_area=0.,
        max_kron_area=0., max_axis_ratio=0., reject_flags=0, top_k=0),
    sextractor=copy.deepcopy(PRESETS['normal']),
    dao=copy.deepcopy(dao.DEFAULT_CONFIG),
    sam=dict(model_type='vit_b', checkpoint=NATIVE_CHECKPOINTS['vit_b'], prompt_mode='center',
        include_center=True, raw_mask_source='kron', box_scale=1., mask_logit_strength=8.,
        multimask=True, image='input_rgb', input_format='float',normalization='training',
        mask_threshold=0., stability_offset=1.),
    mask_filter=dict(pred_iou=.8, stability=.9, min_area=5, max_area_ratio=.8,
                     area_ratio_reference='valid_image'),
    display=dict(background='zscale', alpha=.35, show_centers=True, show_kron=True,
        scale_custom=False,scale_low_pct=0.,scale_high_pct=100.,scale_low_value=None,scale_high_value=None,
        smooth_mode='none',smooth_sigma=1.,smooth_radius=2,invert_background=False))
VIEW_MODES=['zscale','zmax','asinh','log','lupton','anscombe','square',
            'input_rgb','input_zscore','input_log','input_lupton']


def log(message): print(time.strftime('[%Y-%m-%dT%H:%M:%S%z] ')+str(message), flush=True)


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda v:v.item() if isinstance(v,np.generic) else str(v), allow_nan=False)+'\n')
    tmp.replace(path)


def merge(base, updates):
    out = copy.deepcopy(base)
    for key, value in updates.items():
        if key not in out: raise ValueError('Unknown configuration key: '+key)
        out[key] = merge(out[key], value) if isinstance(out[key],dict) and isinstance(value,dict) else value
    return out


def signature(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True,default=str).encode()).hexdigest()


def experiment_signature(config,model_identity):
    """One experiment for fixed detection/prompt settings across all browsing."""
    core=dict(detection=config['detection'],sam=config['sam'],models=model_identity,scaling=SCALING)
    if config['detection']['method']=='sextractor':core['sextractor']=config['sextractor']
    if config['detection']['method']=='dao':
        core['dao']=config['dao']
        core['detection']={k:v for k,v in config['detection'].items() if k!='nms_radius'}
    return signature(core)


def frame_key(frame):
    return (frame.get('dataset'),frame.get('tract',frame.get('ref',{}).get('tract','default')),
            frame.get('patch'),frame.get('band'),frame.get('tile'))


def file_identity(path):
    p = Path(path).expanduser().resolve(); s=p.stat()
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns)


def normalize_tile(text):
    m = re.fullmatch(r'x(\d+)_?y(\d+)',str(text).strip())
    if not m: raise ValueError('Tile must be x1y4 or x001_y004')
    return f'x{int(m[1]):03d}_y{int(m[2]):03d}'


def validate_config(value, defaults=None):
    base=DEFAULT_CONFIG if defaults is None else defaults
    value=copy.deepcopy(value)
    sam_update=value.get('sam',{})
    if 'model_type' in sam_update and 'checkpoint' not in sam_update and sam_update['model_type']!=base['sam']['model_type']:
        if sam_update['model_type'] not in NATIVE_CHECKPOINTS:raise ValueError('Native SAM must be vit_b/l/h')
        sam_update['checkpoint']=NATIVE_CHECKPOINTS[sam_update['model_type']]
    cfg = merge(base,value)
    if value.get('detection',{}).get('method')=='dao' and 'threshold' not in value['detection'] and base['detection']['method']!='dao':
        cfg['detection']['threshold']=4.
    for section,keys in dict(detection=['threshold','min_kron_area','max_kron_area','max_axis_ratio'],
        sam=['box_scale','mask_logit_strength','mask_threshold','stability_offset'],
        mask_filter=['pred_iou','stability','max_area_ratio'],
        display=['alpha','scale_low_pct','scale_high_pct','smooth_sigma']).items():
        for key in keys:
            cfg[section][key]=float(cfg[section][key])
            if not math.isfinite(cfg[section][key]): raise ValueError(section+'.'+key+' must be finite')
    for section,keys in dict(detection=['nms_radius','reject_flags','top_k'],mask_filter=['min_area'],display=['smooth_radius']).items():
        for key in keys:
            v=float(cfg[section][key])
            if not math.isfinite(v) or v!=int(v) or v<0: raise ValueError(section+'.'+key+' must be a nonnegative integer')
            cfg[section][key]=int(v)
    for section,keys in dict(sam=['include_center','multimask'],
        display=['show_centers','show_kron','scale_custom','invert_background']).items():
        for key in keys:
            if not isinstance(cfg[section][key],bool): raise ValueError(section+'.'+key+' must be boolean')
    sel,det,sam,mf=cfg['selection'],cfg['detection'],cfg['sam'],cfg['mask_filter']
    if sel['dataset'] not in ['jwst_abell','jwst_cosmos','hsc_image']: raise ValueError('Unsupported dataset')
    for key in ['bands','tiles']:
        if not isinstance(sel[key],list) or not sel[key] or len(sel[key])>128: raise ValueError('Select 1..128 '+key)
        sel[key]=list(dict.fromkeys(str(v).strip() for v in sel[key]))
    sel['tiles']=[normalize_tile(t) for t in sel['tiles']]
    for value in [sel['tract'],sel['patch'],*sel['bands']]:
        if not re.fullmatch(r'[A-Za-z0-9_+,.-]+',str(value)) or str(value) in ['.','..']: raise ValueError('Invalid dataset selector')
    if det['method'] not in ['sextractor','confidence','heatmap','dao']: raise ValueError('Unsupported detector')
    limit=1 if det['method']=='heatmap' else 4 if det['method']=='confidence' else float('inf')
    if not 0<=det['threshold']<=limit: raise ValueError('Detector threshold outside valid score range')
    if det['method']=='dao' and det['threshold']<=0:raise ValueError('DAO threshold must be >0 in filtered-sky sigma units')
    if min(det[k] for k in ['min_kron_area','max_kron_area','max_axis_ratio'])<0: raise ValueError('Detection filters must be nonnegative')
    if det['max_kron_area'] and det['max_kron_area']<det['min_kron_area']: raise ValueError('Invalid Kron area range')
    if sam['model_type'] not in NATIVE_CHECKPOINTS: raise ValueError('Native SAM must be vit_b/l/h')
    sam['checkpoint']=str(Path(sam['checkpoint']).expanduser().resolve())
    if sam['prompt_mode'] not in ['center','bbox','raw_mask']: raise ValueError('Unknown prompt mode')
    if sam['raw_mask_source'] not in ['kron','segmentation']: raise ValueError('Unknown raw mask source')
    if det['method']!='sextractor' and sam['raw_mask_source']!='kron':
        raise ValueError('Only SExtractor provides segmentation seeds; other detectors use ellipse/kernel-support seeds')
    if sam['image'] not in ['input_rgb','zscale_gray','view']: raise ValueError('Unsupported native SAM image')
    if sam['input_format'] not in ['float','legacy_uint8'] or sam['normalization'] not in ['training','native_rgb']:
        raise ValueError('Unsupported SAM input representation or normalization')
    if sam['input_format']=='legacy_uint8' and sam['normalization']!='native_rgb':
        raise ValueError('Legacy uint8 input requires original RGB normalization')
    if min(sam['box_scale'],sam['mask_logit_strength'],sam['stability_offset'])<=0: raise ValueError('Prompt scales/stability offset must be positive')
    if not 0<=mf['stability']<=1 or mf['max_area_ratio']<0: raise ValueError('Invalid mask filter')
    if mf['area_ratio_reference'] not in ['valid_image','prompt_kron']: raise ValueError('Invalid mask area denominator')
    view=cfg['display']
    if not 0<=view['alpha']<=1 or view['background'] not in VIEW_MODES:
        raise ValueError('Invalid display setting')
    if not 0<=view['scale_low_pct']<view['scale_high_pct']<=100:raise ValueError('Invalid display percentile range')
    for key in ['scale_low_value','scale_high_value']:
        if view[key] is not None:
            view[key]=float(view[key])
            if not math.isfinite(view[key]):raise ValueError('Display values must be finite or blank')
    if view['scale_low_value'] is not None and view['scale_high_value'] is not None and view['scale_high_value']<=view['scale_low_value']:
        raise ValueError('Display upper value must exceed lower value')
    if view['smooth_mode'] not in ['none','gaussian','boxcar','tophat'] or view['smooth_sigma']<0:
        raise ValueError('Invalid smoothing settings')
    cfg['sextractor']=validate_sex(cfg['sextractor'])
    cfg['dao']=dao.validate(cfg['dao'])
    if det['method']=='sextractor':det['threshold']=cfg['sextractor']['DETECT_THRESH']
    return cfg


def prompt_box(row, shape, scale=1.):
    """Floating native XYXY bounds of a rotated Kron ellipse, no rounding."""
    h,w=shape; x,y=float(row['x']),float(row['y'])
    a,b=max(abs(float(row['major']))*scale,1.),max(abs(float(row['minor']))*scale,1.)
    theta=float(row.get('theta',0.)); c,s=math.cos(theta),math.sin(theta)
    dx,dy=math.hypot(a*c,b*s),math.hypot(a*s,b*c)
    return np.array([max(0.,x-dx),max(0.,y-dy),min(w-1.,x+dx),min(h-1.,y+dy)],np.float32)


def raw_prompt(row, shape, config, segmentation=None):
    """Native-grid seed; retain orientation, then encode as 256x256 logits."""
    if config['raw_mask_source']=='segmentation':
        if segmentation is None: raise ValueError('SExtractor segmentation unavailable')
        mask=segmentation==int(row['id'])
        if not mask.any(): raise ValueError('Empty SExtractor segmentation for source '+str(row['id']))
        return mask
    yy,xx=np.mgrid[:shape[0],:shape[1]];x,y=float(row['x']),float(row['y'])
    a,b=max(abs(float(row['major']))*config['box_scale'],1.),max(abs(float(row['minor']))*config['box_scale'],1.)
    theta=float(row.get('theta',0.));c,s=math.cos(theta),math.sin(theta)
    return (((xx-x)*c+(yy-y)*s)/a)**2+((-(xx-x)*s+(yy-y)*c)/b)**2<=1.


def mask_keep(stats, filters):
    reasons=[]
    for key,minimum in [('pred_iou',filters['pred_iou']),('stability',filters['stability']),('area',filters['min_area'])]:
        if stats[key]<minimum: reasons.append(key)
    ratio=stats['area_ratio_image'] if filters['area_ratio_reference']=='valid_image' else stats['area_ratio_prompt']
    if filters['max_area_ratio'] and ratio>filters['max_area_ratio']: reasons.append('max_area_ratio')
    if stats['area']==0: reasons.append('empty')
    return not reasons,reasons


def detection_filter(rows, config):
    out=[]
    for source in rows:
        r={**source}; area=math.pi*abs(r['major']*r['minor'])
        axis=max(abs(r['major']),abs(r['minor']))/max(min(abs(r['major']),abs(r['minor'])),1e-12)
        if area<config['min_kron_area'] or (config['max_kron_area'] and area>config['max_kron_area']): continue
        if config['max_axis_ratio'] and axis>config['max_axis_ratio']: continue
        if int(r.get('flags',0)) & config['reject_flags']: continue
        out.append(r)
    if config['top_k']: out=sorted(out,key=lambda r:r['score'],reverse=True)[:config['top_k']]
    return out


def png_bytes(rgb):
    out=io.BytesIO();Image.fromarray(rgb).save(out,format='PNG');return out.getvalue()


def zscale_rgb(raw,valid):
    lo,hi=ZScaleInterval().get_limits(raw[valid])
    v=np.clip((np.nan_to_num(raw,nan=lo)-lo)/max(float(hi-lo),1e-30),0,1)
    v[~valid]=0
    return np.repeat(np.uint8(np.rint(v*255))[...,None],3,axis=2)


def rgb_input(scaled,valid):
    rgb=np.uint8(np.rint(np.clip((scaled[:3].transpose(1,2,0)+5.)/10.,0,1)*255))
    rgb[~valid]=0;return rgb


def view_rgb(data,display):
    """Reuse CELLECT's display functions; return native lower-origin uint8 RGB."""
    mode=display['background'];smooth={k:display[k] for k in ['smooth_mode','smooth_sigma','smooth_radius','invert_background']}
    if mode=='input_rgb':
        rgb=np.stack([_display_filter_image(data['rgb'][...,i]/255.,**{k:v for k,v in smooth.items() if k!='invert_background'}) for i in range(3)],axis=2)
        out=np.uint8(np.rint(np.clip(rgb,0,1)*255))
        if display['invert_background']:out=255-out
    elif mode.startswith('input_'):
        index={'input_zscore':0,'input_log':1,'input_lupton':2}[mode]
        planes=np.repeat(data['scaled'][index:index+1],3,axis=0)
        out=np.flipud(_input_display_uint8(planes,scaling='zscore',clip_threshold=5.,**smooth)).copy()
    else:
        out=np.flipud(_display_input_uint8(np.where(data['valid'],data['raw'],np.nan),display_scaling=mode,
            **{k:display[k] for k in ['scale_custom','scale_low_pct','scale_high_pct','scale_low_value','scale_high_value']},**smooth)).copy()
    out[~data['valid']]=0
    return out


def sam_image(data,config):
    mode=config['sam']['image']
    if config['sam']['input_format']=='float':
        if mode=='input_rgb':return np.asarray(data['scaled'],np.float32).transpose(1,2,0).copy()
        else:
            display=config['display'] if mode=='view' else {**DEFAULT_CONFIG['display'],'background':'zscale'}
            label=display['background'];raw=np.where(data['valid'],data['raw'],np.nan)
            if label=='input_rgb':image=np.clip((data['scaled'].transpose(1,2,0)+5.)/10.,0,1)
            elif label.startswith('input_'):
                index={'input_zscore':0,'input_log':1,'input_lupton':2}[label]
                plane=_display_filter_image(data['scaled'][index],**{k:display[k] for k in ['smooth_mode','smooth_sigma','smooth_radius']})
                image=input_channel_to_rgb(plane,scaling='zscore',channel_index=0,clip_threshold=5.)
            else:
                plane=_display_scaled_plane(raw,display_scaling=label,
                    **{k:display[k] for k in ['scale_custom','scale_low_pct','scale_high_pct','scale_low_value','scale_high_value']})
                image=np.repeat(plane[...,None],3,axis=2)
            if not (label.startswith('input_') and label!='input_rgb'):
                image=np.stack([_display_filter_image(image[...,i],**{k:display[k] for k in ['smooth_mode','smooth_sigma','smooth_radius']}) for i in range(3)],axis=2)
            if display['invert_background']:image=1.-image
            image=(image*10.-5.).astype(np.float32)
        image[~data['valid']]=0.
        return image
    if mode=='view':image=view_rgb(data,config['display'])
    else:image=data['rgb'] if mode=='input_rgb' else zscale_rgb(data['raw'],data['valid'])
    return image.astype(np.float32)/255.*10.-5. if config['sam']['input_format']=='float' else image


def set_float_sam_image(predictor,image,normalization='training'):
    """Keep normalized RGB as float through resize and the frozen encoder.

    No PIL/uint8 path. Training mode uses the exact training channels directly;
    native_rgb maps to a floating RGB range then uses SAM's original preprocess.
    Weights and model normalization buffers remain unchanged in either mode.
    """
    height,width=image.shape[:2]
    target=predictor.transform.get_preprocess_shape(height,width,predictor.model.image_encoder.img_size)
    tensor=torch.as_tensor(np.ascontiguousarray(image),device=predictor.device,dtype=torch.float32).permute(2,0,1)[None]
    if normalization=='native_rgb':tensor=(tensor+5.)/10.*255.
    tensor=F.interpolate(tensor,size=target,mode='bilinear',align_corners=False,antialias=True)
    if normalization=='native_rgb':
        predictor.set_torch_image(tensor,(height,width))
        return
    predictor.reset_image();predictor.original_size=(height,width);predictor.input_size=target
    size=predictor.model.image_encoder.img_size
    tensor=F.pad(tensor,(0,size-target[1],0,size-target[0]))
    with torch.inference_mode():predictor.features=predictor.model.image_encoder(tensor)
    predictor.is_image_set=True


def draw_detection(background, rows, display):
    h,w=background.shape[:2];im=Image.fromarray(np.flipud(background));d=ImageDraw.Draw(im)
    for row in rows:
        x,y=float(row['x']),float(row['y'])
        if display['show_kron']:
            a,b=max(abs(row['major']),1.),max(abs(row['minor']),1.);theta=row.get('theta',0.)
            t=np.linspace(0,2*np.pi,180);u,v=a*np.cos(t),b*np.sin(t)
            d.line(list(zip((x+u*np.cos(theta)-v*np.sin(theta)).tolist(),(h-1-y-u*np.sin(theta)-v*np.cos(theta)).tolist())),fill='#00ffff',width=1)
        if display['show_centers']:
            d.line((x-2,h-1-y,x+2,h-1-y),fill='#ffff00');d.line((x,h-3-y,x,h+1-y),fill='#ffff00')
    return np.asarray(im)


PALETTE=np.array([[0,210,255],[255,40,140],[255,215,10],[55,220,55],[165,100,255],[255,115,20]],np.float32)


def draw_masks(background, masks, selected, rows, config):
    out=background.copy();alpha=config['display']['alpha']
    # Each instance remains separate in masks.npz; small masks win in rendering.
    for i in sorted(selected,key=lambda j:-int(masks[j].sum())):
        mask=masks[i];color=PALETTE[i%len(PALETTE)]
        out[mask]=np.rint((1-alpha)*out[mask]+alpha*color).astype(np.uint8)
        boundary=mask & ~ndi.binary_erosion(mask)
        out[boundary]=np.uint8(color)
    return draw_detection(out,rows,{**config['display'],'show_kron':False})


def aggregate_counts(frames):
    return dict(detections=sum(f.get('detections',0) for f in frames),
        masks_kept=sum(f.get('masks',0) for f in frames),
        masks_generated=sum(f.get('mask_generated',f.get('detections',0)) for f in frames),
        masks_nonempty=sum(f.get('mask_nonempty',f.get('detections',0)) for f in frames),
        candidate_masks=sum(f.get('mask_candidates',0) for f in frames),
        masks_rejected=sum(f.get('mask_rejected',f.get('detections',0)-f.get('masks',0)) for f in frames))


class DataSource:
    def __init__(self,args): self.args=args;self.states={};self.lock=threading.RLock()

    def state(self,dataset,tract='default'):
        key=dataset,tract
        with self.lock:
            if key not in self.states:
                state=BrowserState.__new__(BrowserState)
                state.access=make_access(dataset,self.args,tract)
                state.dataset_id=dataset
                for k,v in SCALING.items(): setattr(state,k,v)
                state._frame_cache=ArrayCache(96*1024**2)
                state._image_load=ParallelLoad(1,'native-sam-read')
                state._scale_load=ParallelLoad(1,'native-sam-scale')
                self.states[key]=state
            return self.states[key]

    def catalog(self,dataset,tract,patch=None,band=None):
        # The existing adapters populate discovery dictionaries incrementally.
        # A simultaneous first preview/read must not observe a partial catalog.
        with self.lock:return self._catalog(dataset,tract,patch,band)

    def _catalog(self,dataset,tract,patch=None,band=None):
        access=self.state(dataset,tract).access
        patches=access.available_patches()
        patch=patch if patch in patches else (patches[0] if patches else '')
        if not patch: return dict(patches=[],bands=[],tiles=[])
        bands=access.available_bands()
        if dataset.startswith('jwst_'):
            bands=[b for b in bands if b.lower() in access._discover().get(patch,{})]
            band=band if band in bands else bands[0]
            ny,nx=access._shape(band,patch)
            tiles=[f'x{x//512:03d}_y{y//512:03d}' for y in range(0,ny,512) for x in range(0,nx,512)]
        else:
            band=band if band in bands else bands[0]
            tiles=list(access.tile_by_id(band,patch))
        return dict(patches=patches,patch=patch,bands=bands,band=band,tiles=tiles)

    def read(self,selection,band,tile):
        with self.lock:return self._read(selection,band,tile)

    def _read(self,selection,band,tile):
        state=self.state(selection['dataset'],selection['tract']);access=state.access
        dataset,patch=selection['dataset'],selection['patch']
        token=f'{dataset}_{selection["tract"]}_{patch}_{band}_{tile}'
        if dataset.startswith('jwst_'):
            ix,iy=map(int,tile[1:].split('_y'));x,y=ix*512,iy*512
            ref=FrameRef(token=token,root=str(access.root),tract=selection['tract'],patch=patch,band=band,
                pack_path=str(access.image_file(band,patch)),tile_index=iy*1000+ix,tile_id=tile,
                x0=x,y0=y,x1=x+512,y1=y+512,frame_slot=0,frame_rank=0,frame_index=0,tile_length=1,
                visit=None,weight=None,scale=None,dataset=dataset)
            raw,valid,header=access.read_window(band,patch,x,y,512,512)
            scaled=state._scaled_input_for_ref(ref)
            model_valid=access.input_valid_mask(ref)
            source=file_identity(access.image_file(band,patch))
        else:
            ref=access.make_ref(token=token,patch=patch,band=band,tile_id=tile,frame_slot=0,
                frame_rank=0,frames_per_tile=1,visit=None,strict_visit=False)
            # HSC coadd uses linear native detection pixels, shared with the existing browser.
            raw=np.asarray(access.read_frame(ref),np.float32);valid=np.isfinite(raw)
            source=file_identity(access.input_fits_path(ref))
            with fits.open(source['path'],memmap=True) as hd:
                header=next(h.header.copy() for h in hd if h.header.get('NAXIS')==2)
            if 'CRPIX1' in header:header['CRPIX1']-=ref.x0;header['CRPIX2']-=ref.y0
            header['NAXIS1']=raw.shape[1];header['NAXIS2']=raw.shape[0]
            scaling_args={k:v for k,v in SCALING.items() if k not in ['jwst_input_scaling','scaling_mode']}
            scaled=make_training_rgb(raw,repair_nan=False,mode=SCALING['scaling_mode'],**scaling_args)
            model_valid=valid
        valid=np.asarray(valid,bool)&np.isfinite(raw)
        if raw.shape!=(512,512) or valid.sum()<64: raise ValueError('Tile has insufficient real 512x512 coverage')
        scaled=np.asarray(scaled,np.float32)
        if not np.isfinite(scaled).all(): raise ValueError('Nonfinite detector input')
        rgb=rgb_input(scaled,model_valid)
        try:pixel_scale=float(np.sqrt(abs(np.linalg.det(WCS(header).celestial.pixel_scale_matrix)))*3600)
        except Exception:pixel_scale=float(access.pixel_scale_arcsec)
        return dict(raw=raw,valid=valid,model_valid=np.asarray(model_valid,bool)&valid,
            scaled=scaled,rgb=rgb,header=header,ref=ref,source=source,pixel_scale=pixel_scale,
            input_hash=hashlib.sha256(scaled.tobytes()+valid.tobytes()).hexdigest())

    def read_dao_context(self,selection,data,halo=dao.CONTEXT):
        """Read true neighboring science; no RGB scaling and no reflected edges."""
        with self.lock:
            ref=data['ref'];access=self.state(selection['dataset'],selection['tract']).access
            if selection['dataset'].startswith('jwst_'):
                raw,valid,_=access.read_window(ref.band,ref.patch,ref.x0-halo,ref.y0-halo,
                                               ref.width+2*halo,ref.height+2*halo)
            else:
                expanded=replace(ref,token=ref.token+'_dao_context',x0=ref.x0-halo,y0=ref.y0-halo,
                                 x1=ref.x1+halo,y1=ref.y1+halo)
                raw=access.read_detection_frame(expanded);valid=np.isfinite(raw)
            raw=np.asarray(raw,np.float32);valid=np.asarray(valid,bool)&np.isfinite(raw)
            core=np.s_[halo:halo+ref.height,halo:halo+ref.width]
            # Never silently combine a different exposure/unit/parent with SAM.
            good=valid[core]&data['valid']
            if not np.array_equal(valid[core],data['valid']) or not np.allclose(raw[core][good],data['raw'][good],rtol=1e-6,atol=1e-7):
                raise ValueError('DAO context core differs from native SAM science; check dataset/exposure geometry')
            return dict(raw=raw,valid=valid,core_origin=(halo,halo),core_shape=data['raw'].shape)


def encode_mask_prompt(mask,predictor,device,strength):
    # First use the official image resize/pad geometry, then its 256px mask grid.
    x=torch.as_tensor(mask.astype(np.float32),device=device)[None,None]
    x=F.interpolate(x,size=predictor.input_size,mode='bilinear',align_corners=False)
    size=predictor.model.image_encoder.img_size
    x=F.pad(x,(0,size-x.shape[-1],0,size-x.shape[-2]))
    x=F.interpolate(x,size=predictor.model.prompt_encoder.mask_input_size,mode='area')
    return (x*2.-1.)*strength


class NativeSAM:
    def __init__(self,device,chunk=16):
        self.device=torch.device(device);self.chunk=chunk;self.identity=None;self.predictor=None
        self.embedding_key=None;self.loading_model=None;self.checkpoint=None

    def load(self,config):
        identity=(config['model_type'],signature(file_identity(config['checkpoint'])))
        if identity!=self.identity:
            self.predictor=None;self.embedding_key=None;self.identity=None;self.checkpoint=None
            gc.collect()
            if self.device.type=='cuda':torch.cuda.empty_cache()
            self.loading_model=config['model_type']
            try:
                log(f'LOAD official native SAM {SAM_LABELS[config["model_type"]]}: {config["checkpoint"]}')
                weights=torch.load(config['checkpoint'],map_location='cpu',weights_only=True)
                patch_weight=weights.get('image_encoder.patch_embed.proj.weight')
                if patch_weight is None or int(patch_weight.shape[0])!=SAM_ENCODER_WIDTHS[config['model_type']]:
                    actual='unknown' if patch_weight is None else str(patch_weight.shape[0])
                    raise ValueError(f'{SAM_LABELS[config["model_type"]]} requires encoder width {SAM_ENCODER_WIDTHS[config["model_type"]]}, checkpoint width={actual}')
                model=sam_model_registry[config['model_type']](checkpoint=None)
                model.load_state_dict(weights,strict=True)
                del weights
                model.eval().requires_grad_(False).to(self.device)
                self.predictor=SamPredictor(model);self.identity=identity;self.checkpoint=str(config['checkpoint'])
                log(f'NATIVE SAM READY {SAM_LABELS[config["model_type"]]} on {self.device}; frozen=True')
            finally:self.loading_model=None
        return self.predictor

    def decode(self,data,rows,config,segmentation=None,progress=None):
        predictor=self.load(config);image=data.get('sam_image')
        if image is None:image=data['rgb'] if config['image']=='input_rgb' else zscale_rgb(data['raw'],data['valid'])
        image_key=signature(dict(pixels=hashlib.sha256(image.tobytes()).hexdigest(),
            dtype=str(image.dtype),format=config.get('input_format','legacy_uint8'),normalization=config.get('normalization','native_rgb')))
        if self.embedding_key!=image_key:
            log(f'NATIVE SAM image embedding {image.shape} dtype={image.dtype} input={config.get("input_format","legacy_uint8")} normalization={config.get("normalization","native_rgb")}; prompts={len(rows)}')
            with torch.inference_mode():
                if config.get('input_format','legacy_uint8')=='float':set_float_sam_image(predictor,image,config['normalization'])
                else:predictor.set_image(image)
            self.embedding_key=image_key
        masks=[];stats=[];low_selected=[];packed_candidates=[]
        for start in range(0,len(rows),self.chunk):
            chunk=rows[start:start+self.chunk];n=len(chunk)
            points=labels=boxes=raw=None
            if config['prompt_mode']=='center' or config['include_center']:
                coords=np.array([[[r['x'],r['y']]] for r in chunk],np.float32)
                points=torch.as_tensor(predictor.transform.apply_coords(coords,image.shape[:2]),device=self.device)
                labels=torch.ones((n,1),dtype=torch.int,device=self.device)
            if config['prompt_mode']=='bbox':
                native_boxes=np.stack([prompt_box(r,image.shape[:2],config['box_scale']) for r in chunk])
                boxes=torch.as_tensor(predictor.transform.apply_boxes(native_boxes,image.shape[:2]),device=self.device)
            if config['prompt_mode']=='raw_mask':
                raw=torch.cat([encode_mask_prompt(raw_prompt(r,image.shape[:2],config,segmentation),predictor,
                    self.device,config['mask_logit_strength']) for r in chunk])
            with torch.inference_mode():
                logits,iou,low=predictor.predict_torch(points,labels,boxes=boxes,mask_input=raw,
                    multimask_output=config['multimask'],return_logits=True)
                if not torch.isfinite(iou).all() or not torch.isfinite(logits).all(): raise ValueError('Nonfinite native SAM output')
                best=iou.argmax(dim=1);ii=torch.arange(n,device=self.device)
                selected=logits[ii,best].float()
                valid=torch.as_tensor(data['valid'],device=self.device)
                candidate_binary=(logits>config['mask_threshold'])&valid
                candidate_inside=((logits>config['mask_threshold']+config['stability_offset'])&valid).sum((-1,-2))
                candidate_outside=((logits>config['mask_threshold']-config['stability_offset'])&valid).sum((-1,-2))
                candidate_stability=torch.where(candidate_outside>0,candidate_inside/candidate_outside.clamp_min(1),0.).cpu().tolist()
                candidate_areas=candidate_binary.sum((-1,-2)).cpu().tolist()
                cb=candidate_binary.cpu().numpy()
                packed_candidates.append(np.packbits(cb.reshape(n,cb.shape[1],-1),axis=2))
                binary=(selected>config['mask_threshold'])&valid
                inside=((selected>config['mask_threshold']+config['stability_offset'])&valid).sum((-1,-2))
                outside=((selected>config['mask_threshold']-config['stability_offset'])&valid).sum((-1,-2))
                stability=torch.where(outside>0,inside/outside.clamp_min(1),0.).cpu().tolist()
                areas=binary.sum((-1,-2)).cpu().tolist();qualities=iou.float().cpu().tolist()
                chosen=best.cpu().tolist();batch=binary.cpu().numpy()
                low_selected.append(low[ii,best].float().cpu().numpy().astype(np.float16))
            masks.extend(batch)
            for j,row in enumerate(chunk):
                prompt_area=math.pi*max(abs(row['major'])*config['box_scale'],1.)*max(abs(row['minor'])*config['box_scale'],1.)
                stats.append(dict(detection_index=start+j,source_id=int(row.get('id',start+j+1)),
                    pred_iou=float(qualities[j][chosen[j]]),candidate_pred_iou=qualities[j],
                    candidate_stability=candidate_stability[j],candidate_areas=candidate_areas[j],
                    selected_candidate=int(chosen[j]),stability=float(stability[j]),area=int(areas[j]),
                    prompt_kron_area=prompt_area,area_ratio_image=areas[j]/max(1,int(data['valid'].sum())),
                    area_ratio_prompt=areas[j]/max(1.,prompt_area)))
            if progress:progress(min(start+n,len(rows)),len(rows))
        shape=data['raw'].shape
        return np.array(masks,dtype=bool).reshape(-1,*shape),stats,(
            np.concatenate(low_selected) if low_selected else np.empty((0,256,256),np.float16)),(
            np.concatenate(packed_candidates) if packed_candidates else np.empty((0,3 if config['multimask'] else 1,32768),np.uint8))


class ExperimentState:
    def __init__(self,args):
        self.args=args;self.output=args.output.expanduser().resolve();self.output.mkdir(parents=True,exist_ok=True)
        self.cache=self.output/'_cache';self.cache.mkdir(exist_ok=True)
        self.data=DataSource(args);self.device=torch.device(args.device)
        self.native=NativeSAM(args.device,args.mask_chunk_size);self.detector=None;self.detector_identity=None
        self.lock=threading.RLock();self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='native-sam')
        self.runs=OrderedDict();self.run_dirs={};self.last_run=None
        self.experiments={};self.group_pending={};self.pending_jobs=0
        self.detail_jobs={}
        self.defaults=copy.deepcopy(DEFAULT_CONFIG)
        self.defaults['sam'].update(model_type=args.sam_model_type,checkpoint=str(args.sam_checkpoint))
        self.defaults['selection']['dataset']=args.dataset
        self.defaults['selection']['tract']=args.tract
        for key,preset in PRESETS.items():dump(self.output/'presets'/(key+'.json'),preset)
        self.recover()

    def recover(self):
        roots=[self.output,*[Path(v).expanduser().resolve() for v in getattr(self.args,'legacy_output',[])]]
        paths=set()
        for root in roots:
            paths.update(root.glob('run_*/manifest.json'))
            paths.update(root.glob('20??-??/20??-??-??/run_*/manifest.json'))
        for p in sorted(paths,key=lambda p:p.parent.name):
            try:
                m=json.loads(p.read_text())
                for f in m.get('results',[]):
                    if 'mask_candidates' not in f:
                        stats_path=Path(f['directory'])/'mask_stats.json'
                        if stats_path.is_file():
                            stats=json.loads(stats_path.read_text())
                            f.update(mask_generated=len(stats),mask_nonempty=sum(s['area']>0 for s in stats),
                                mask_candidates=sum(len(s['candidate_pred_iou']) for s in stats),
                                mask_rejected=len(stats)-f['masks'])
                if m['status'] in ['queued','running']:
                    m.update(status='interrupted',error='Server stopped before completion');dump(p,m)
                self.runs[m['run_id']]=m;self.run_dirs[m['run_id']]=p.parent;self.last_run=m['run_id']
                if m.get('schema_version',0)>=3:self.experiments[m['experiment_signature']]=m['run_id']
            except (ValueError,KeyError):continue

    def options(self):
        return dict(default_config=self.defaults,presets=PRESETS,output=str(self.output),
            detector_checkpoints={'confidence':str(self.args.confidence_checkpoint),'heatmap':str(self.args.heatmap_checkpoint)},
            native_checkpoints=NATIVE_CHECKPOINTS,native_sam_models=[dict(id=k,label=SAM_LABELS[k],checkpoint=p,
                available=Path(p).is_file(),size_bytes=Path(p).stat().st_size if Path(p).is_file() else None)
                for k,p in NATIVE_CHECKPOINTS.items()],
            datasets=['jwst_abell','jwst_cosmos','hsc_image'],scaling=SCALING,view_modes=VIEW_MODES,
            archive_layout='YYYY-MM/YYYY-MM-DD/run_<timestamp>_<uuid>/<dataset>/<tract>/<patch>/<band>/<tile>',
            grouping='detection + prompt configuration; view, selection and mask filters share the experiment',
            raw_mask_note='Checkpoint RPN: Kron. DAO: circular kernel-support seed (not measured Kron). SExtractor: Kron or segmentation.',
            dao_limits=dict(max_scales=dao.MAX_SCALES,max_kernel_size=dao.MAX_KERNEL_SIZE,context=dao.CONTEXT),
            area_ratio_note='valid_image: mask/valid-image pixels; prompt_kron: mask/(pi*a*b*box_scale^2).')

    def manifest(self,run_id):
        with self.lock:
            if run_id not in self.runs:raise KeyError('Unknown run')
            result=copy.deepcopy(self.runs[run_id]);result['directory']=str(self.run_dirs[run_id])
            result['counts']=aggregate_counts(result['results'])
            result['sam_runtime']=dict(loaded_model=self.native.identity[0] if self.native.identity else None,
                loading_model=self.native.loading_model,checkpoint=self.native.checkpoint)
            return result

    def run_path(self,run_id):
        with self.lock:
            if run_id not in self.run_dirs:raise KeyError('Unknown run')
            return self.run_dirs[run_id]

    def update(self,run_id,**values):
        with self.lock:
            self.runs[run_id].update(values)
            self.runs[run_id]['counts']=aggregate_counts(self.runs[run_id]['results'])
            dump(self.run_path(run_id)/'manifest.json',self.runs[run_id])

    def create(self,value,execute=True,parent=None,reason='run'):
        cfg=validate_config(value,self.defaults)
        method=cfg['detection']['method']
        detector_identity=(dao.identity() if method=='dao' else dict(executable=str(self.args.sextractor)) if method=='sextractor'
            else file_identity(self.args.heatmap_checkpoint if method=='heatmap' else self.args.confidence_checkpoint))
        identity=dict(native_sam=file_identity(cfg['sam']['checkpoint']),detection=detector_identity)
        group=experiment_signature(cfg,identity)
        with self.lock:
            if execute and self.pending_jobs>=8:
                raise ValueError('Eight jobs are already queued; wait before applying more configurations')
            if group in self.experiments:
                run_id=self.experiments[group];manifest=self.runs[run_id];folder=self.run_path(run_id)
                revision=manifest.get('revision',0)+1
                manifest.update(config=cfg,config_sha256=signature(cfg),revision=revision,
                    updated_at=time.strftime('%FT%T%z'),reason=reason,pending_configuration=not execute)
                if execute:
                    manifest['status']='running' if self.group_pending.get(run_id,0) else 'queued'
                    manifest['stage']='configuration queued'
                elif not self.group_pending.get(run_id,0):manifest['status']='draft'
                manifest.pop('error',None);manifest.pop('traceback',None)
                self.last_run=run_id
                self.record_request(manifest,execute,reason)
                dump(folder/'manifest.json',manifest)
                if execute:self.enqueue(run_id,cfg,revision)
                return self.manifest(run_id)
            run_id=time.strftime('run_%Y%m%d_%H%M%S_')+cfg['sam']['model_type']+'_'+uuid.uuid4().hex[:10]
            folder=self.output/time.strftime('%Y-%m')/time.strftime('%Y-%m-%d')/run_id
            folder.mkdir(parents=True)
            manifest=dict(schema_version=3,run_id=run_id,created_at=time.strftime('%FT%T%z'),directory=str(folder),
                status='queued' if execute else 'draft',reason=reason,parent_run=parent or self.last_run,
                experiment_signature=group,revision=1,pending_configuration=not execute,sam_model_type=cfg['sam']['model_type'],
                config=cfg,config_sha256=signature(cfg),model_identity=identity,
                implementation_sha256=signature(dict(server=Path(__file__).read_text(),
                    sextractor=(Path(__file__).parent/'sextractor_detection.py').read_text(),dao=dao.identity())),
                detection_scaling=SCALING,native_sam_weights='official checkpoint, strict loading; frozen independent model',
                detection_input='linear science, background32/difference-RMS32, true context64; no PSF' if method=='dao' else 'existing detector scaling',
                native_sam_normalization=cfg['sam']['normalization'],native_sam_input_format=cfg['sam']['input_format'],
                coordinates='native floating zero-based (x,y), lower-origin science; DS9 adds1 exactly once',
                mask_selection='highest native predicted IoU before filtering; overlapping instances retained',
                raw_mask_source=cfg['sam']['raw_mask_source'],results=[],completed=0,
                total=len(cfg['selection']['tiles'])*len(cfg['selection']['bands']))
            self.runs[run_id]=manifest;self.run_dirs[run_id]=folder;self.last_run=run_id
            self.experiments[group]=run_id
            self.record_request(manifest,execute,reason)
            dump(folder/'manifest.json',manifest)
            if execute:self.enqueue(run_id,cfg,1)
            return self.manifest(run_id)

    def record_request(self,manifest,execute,reason):
        with (self.run_path(manifest['run_id'])/'config_history.jsonl').open('a') as handle:
            handle.write(json.dumps(dict(revision=manifest['revision'],at=time.strftime('%FT%T%z'),
                execute=execute,reason=reason,config=manifest['config']),ensure_ascii=False)+'\n')

    def enqueue(self,run_id,cfg,revision):
        self.pending_jobs+=1;self.group_pending[run_id]=self.group_pending.get(run_id,0)+1
        self.pool.submit(self.run,run_id,copy.deepcopy(cfg),revision)

    def proposal(self,data,cfg,folder):
        det=cfg['detection'];method=det['method']
        if method=='dao':
            context=self.data.read_dao_context(cfg['selection'],data)
            context_hash=hashlib.sha256(np.nan_to_num(context['raw']).tobytes()+context['valid'].tobytes()).hexdigest()
            preparation_key=signature(dict(context=context_hash,implementation=dao.identity()))
            prepared_dir=self.cache/'dao_inputs'/preparation_key;prepared_dir.mkdir(parents=True,exist_ok=True)
            arrays_path=prepared_dir/'arrays.npz'
            if not (prepared_dir/'complete.json').exists():
                arrays,preparation=dao.prepare(context['raw'],context['valid'])
                np.savez_compressed(arrays_path,**arrays)
                dump(prepared_dir/'complete.json',preparation)
            with np.load(arrays_path) as p:arrays={k:p[k] for k in p.files}
            key=signature(dict(input=preparation_key,config=cfg['dao'],threshold=det['threshold'],
                               core_origin=context['core_origin'],core_shape=context['core_shape']))
            cache=self.cache/'dao'/key;cache.mkdir(parents=True,exist_ok=True)
            if not (cache/'complete.json').exists():
                log(f'DAO fixed scales={cfg["dao"]["scales"]} threshold={det["threshold"]} merge={cfg["dao"]["merge_radius"]}; context64, no PSF')
                rows,provenance=dao.detect(arrays,cfg['dao'],det['threshold'],
                    core_origin=context['core_origin'],core_shape=context['core_shape'])
                dump(cache/'complete.json',dict(rows=rows,provenance=provenance))
            complete=json.loads((cache/'complete.json').read_text());rows=complete['rows']
            provenance={**complete['provenance'],**json.loads((prepared_dir/'complete.json').read_text()),
                        'input_cache':str(prepared_dir),'context_sha256':context_hash,'implementation':dao.identity()}
            segmentation=None;info=dict(cache=str(cache),raw_count=len(rows),dao=provenance,
                threshold=det['threshold'],score_definition=provenance['score_definition'])
        elif method=='sextractor':
            sex=copy.deepcopy(cfg['sextractor'])
            # Sigma belongs to the actual SExtractor config, not ordinal score.
            external={key:file_identity(sex[key]) for key,enabled in [
                ('filter_file',sex['kernel']=='file'),('rms_file',sex['rms_method']=='file')] if enabled}
            key=signature(dict(version=CACHE_VERSION,input=data['input_hash'],
                raw=hashlib.sha256(data['raw'].tobytes()).hexdigest(),sex=sex,external_files=external))
            cache=self.cache/'sextractor'/key;cache.mkdir(parents=True,exist_ok=True)
            if not (cache/'complete.json').is_file():
                log(f'SEXTRACTOR sigma={sex["DETECT_THRESH"]} BG={sex["BACK_SIZE"]} deblend={sex["DEBLEND_NTHRESH"]}/{sex["DEBLEND_MINCONT"]} CLEAN={sex["CLEAN"]}')
                rows,segmentation,provenance=sex_detect(data['raw'],data['valid'],data['header'],data['ref'].band,
                    data['pixel_scale'],sex,cache,self.args.sextractor)
                dump(cache/'complete.json',dict(rows=rows,provenance=provenance))
            complete=json.loads((cache/'complete.json').read_text())
            segmentation=np.asarray(fits.getdata(cache/'segmentation.fits'),np.int32)
            rows=complete['rows'];info=dict(cache=str(cache),raw_count=len(rows),sextractor=complete['provenance'])
        else:
            ckpt=self.args.confidence_checkpoint if method=='confidence' else self.args.heatmap_checkpoint
            key=signature(dict(version=CACHE_VERSION,method=method,input=data['input_hash'],
                checkpoint=file_identity(ckpt),amp=self.args.amp,scaling=SCALING))
            cache=self.cache/'proposals'/key;cache.mkdir(parents=True,exist_ok=True)
            maps=cache/'maps.npz'
            if not maps.exists():
                identity=signature(file_identity(ckpt))
                if self.detector_identity!=identity:
                    self.detector=None
                    if self.device.type=='cuda':torch.cuda.empty_cache()
                    log('LOAD detection checkpoint '+str(ckpt))
                    self.detector,_=load_cellect_model(Path(ckpt),None,self.device,[data['ref'].band],dynamic_image_size=True)
                    self.detector_identity=identity
                actual=getattr(self.detector.decoder,'proposal_mode','ordinal')
                if (actual=='heatmap')!=(method=='heatmap'):raise ValueError('Checkpoint proposal mode does not match selected detector')
                output=infer_cellect(model=self.detector,image_tensor=torch.from_numpy(data['scaled'][None,None]),
                    device=self.device,amp=self.args.amp)
                selected=select_band_outputs(output,0)
                np.savez_compressed(maps,**{k:v.detach().float().cpu().numpy() for k,v in selected.items() if k in ['confidence','shape','offset']})
                del output,selected
            with np.load(maps) as arrays:out={k:torch.from_numpy(arrays[k]) for k in arrays.files}
            rows=detection_rows(out,threshold=det['threshold'],nms_radius=det['nms_radius'],
                confidence_score='heatmap' if method=='heatmap' else 'ordinal_expectation',
                center_refinement='softargmax',center_refinement_radius=1,width=512,height=512,valid_mask=data['model_valid'])
            for i,row in enumerate(rows):row['id']=i+1
            segmentation=None;info=dict(cache=str(cache),raw_count=len(rows),checkpoint=str(ckpt),
                score_definition='sigmoid heatmap' if method=='heatmap' else 'ordinal expectation, floating score in [0,4]',
                threshold=det['threshold'],offset_corrected=True,amp=self.args.amp)
        rows=detection_filter(rows,det)
        dump(folder/'proposals.json',dict(rows=rows,**info))
        return rows,segmentation,info

    def masks(self,data,rows,seg,cfg,run_id):
        actual_input=sam_image(data,cfg)
        key=signature(dict(version=CACHE_VERSION,input=data['input_hash'],sam=cfg['sam'],checkpoint=file_identity(cfg['sam']['checkpoint']),
            sam_input_sha256=hashlib.sha256(actual_input.tobytes()).hexdigest(),
            rows=rows,segmentation=hashlib.sha256(seg.tobytes()).hexdigest() if seg is not None and cfg['sam']['raw_mask_source']=='segmentation' else None))
        if cfg['sam']['image']=='view':key=signature(dict(base=key,view=cfg['display']))
        folder=self.cache/'native_masks'/key;folder.mkdir(parents=True,exist_ok=True)
        if not (folder/'stats.json').is_file():
            data['sam_image']=actual_input
            masks,stats,low,candidates=self.native.decode(data,rows,cfg['sam'],seg,
                progress=lambda n,total:self.update(run_id,stage='native SAM masks',prompt_completed=n,prompt_total=total))
            packed=np.packbits(masks.reshape(len(masks),512*512),axis=1) if len(masks) else np.empty((0,32768),np.uint8)
            np.savez_compressed(folder/'masks.npz',packed=packed,shape=np.array([512,512]),selected_low_res_logits=low)
            np.savez_compressed(folder/'candidates.npz',packed=candidates,shape=np.array([512,512]))
            dump(folder/'stats.json',stats)
        with np.load(folder/'masks.npz') as p:
            masks=np.unpackbits(p['packed'],axis=1,count=512*512).reshape(-1,512,512).astype(bool)
        stats=json.loads((folder/'stats.json').read_text())
        return masks,stats,folder

    def export_frame(self,data,rows,masks,stats,cache,cfg,folder,info):
        ref=data['ref'];stem=f'{cfg["detection"]["method"]}_{ref.dataset}_{ref.patch}_{ref.band}_{ref.tile_id}'
        for parent in [False,True]:
            write_detection_regions(folder/(stem+('_parent.reg' if parent else '.reg')),rows,
                x0=ref.x0 if parent else 0,y0=ref.y0 if parent else 0,
                metadata=dict(threshold=cfg['detection']['threshold'],sigma=cfg['detection']['threshold'] if cfg['detection']['method']=='dao' else cfg['sextractor']['DETECT_THRESH'],
                    checkpoint=info.get('checkpoint','DAO fixed multiscale' if cfg['detection']['method']=='dao' else 'SExtractor'),
                    origin='native zero-based -> DS9 +1'))
        keep=[];allstats=[]
        for i,s in enumerate(stats):
            selected,reasons=mask_keep(s,cfg['mask_filter'])
            if selected:keep.append(i)
            allstats.append({**rows[i],**s,'mask_kept':selected,'reject_reasons':','.join(reasons)})
        fields=['id','x','y','major','minor','theta','score','pred_iou','stability','area',
            'area_ratio_image','area_ratio_prompt','mask_kept','reject_reasons']
        if cfg['detection']['method']=='dao':
            fields+=['scale_index','kernel_size','kernel_sigma','shape_origin','measured_kron','anchor_x','anchor_y']
        with (folder/(stem+'.csv')).open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
            for row in allstats:writer.writerow({k:row.get(k) for k in fields})
        dump(folder/'sources.json',allstats)
        # Immutable per-run files, not symlinks that change with cache eviction.
        try:os.link(cache/'masks.npz',folder/'masks.npz')
        except OSError:(folder/'masks.npz').write_bytes((cache/'masks.npz').read_bytes())
        dump(folder/'mask_stats.json',stats)
        np.save(folder/'mask_keep.npy',np.asarray(keep,np.int32))
        background=view_rgb(data,cfg['display'])
        actual_input=sam_image(data,cfg)
        if cfg['sam']['input_format']=='float':
            np.savez_compressed(folder/'sam_input_float.npz',image=actual_input)
            preview=np.uint8(np.rint(np.clip((actual_input+5.)/10.,0,1)*255.))
        else:preview=actual_input
        Image.fromarray(np.flipud(preview)).save(folder/'sam_input_rgb.png')
        np.savez_compressed(folder/'scaled_input.npz',scaled=data['scaled'])
        fits.writeto(folder/'valid.fits',data['valid'].astype(np.uint8),data['header'],overwrite=True)
        if (cache/'candidates.npz').is_file():
            try:os.link(cache/'candidates.npz',folder/'candidates.npz')
            except OSError:(folder/'candidates.npz').write_bytes((cache/'candidates.npz').read_bytes())
        if info.get('sextractor'):
            fits.writeto(folder/'sextractor_segmentation.fits',fits.getdata(Path(info['cache'])/'segmentation.fits'),data['header'],overwrite=True)
        Image.fromarray(np.flipud(background)).save(folder/'image.png')
        Image.fromarray(draw_detection(background,rows,cfg['display'])).save(folder/'detections.png')
        Image.fromarray(draw_masks(background,masks,keep,rows,cfg)).save(folder/'masks.png')
        # Keep overlapping instances in packed output and REG; label image is a convenience view.
        labels=np.zeros((512,512),np.int32)
        for i in sorted(keep,key=lambda j:-int(masks[j].sum())):labels[masks[i]]=i+1
        fits.writeto(folder/'mask_labels.fits',labels,data['header'],overwrite=True)
        lines=[];parent_lines=[]
        for i in keep:
            for points in contours(masks[i],max_vertices=500):
                lines.append(polygon_line(points,color='cyan',text=f'det={i+1} iou={stats[i]["pred_iou"]:.4f}'))
                parent_lines.append(polygon_line([(x+ref.x0,y+ref.y0) for x,y in points],color='cyan',text=f'det={i+1}'))
        write_reg(folder/'masks.reg',lines);write_reg(folder/'masks_parent.reg',parent_lines)
        fits.writeto(folder/'science.fits',data['raw'],data['header'],overwrite=True)
        summary=dict(dataset=ref.dataset,tract=ref.tract,patch=ref.patch,band=ref.band,tile=ref.tile_id,config=copy.deepcopy(cfg),
            ref=ref.to_dict(),source=data['source'],input_sha256=data['input_hash'],
            detections=len(rows),raw_detections=info['raw_count'],masks=len(keep),
            mask_generated=len(stats),mask_nonempty=sum(s['area']>0 for s in stats),
            mask_candidates=sum(len(s['candidate_pred_iou']) for s in stats),mask_rejected=len(stats)-len(keep),
            mask_cache=str(cache),prompt_mode=cfg['sam']['prompt_mode'],raw_mask_source=cfg['sam']['raw_mask_source'],
            sam_input=dict(format=cfg['sam']['input_format'],normalization=cfg['sam']['normalization'],
                dtype=str(actual_input.dtype),shape=list(actual_input.shape),
                minimum=float(actual_input.min()),maximum=float(actual_input.max())),
            directory=str(folder),files=[p.name for p in sorted(folder.iterdir()) if p.is_file()])
        dump(folder/'frame_manifest.json',summary)
        return summary

    def run(self,run_id,cfg=None,revision=None):
        m=self.manifest(run_id);cfg=cfg or m['config'];revision=revision or m.get('revision',1);started=time.monotonic()
        log(f'RUN {run_id} detector={cfg["detection"]["method"]} prompt={cfg["sam"]["prompt_mode"]} config={m["config_sha256"]}')
        self.update(run_id,status='running',stage='loading science',active_revision=revision,
            request_completed=0,request_total=len(cfg['selection']['tiles'])*len(cfg['selection']['bands']),
            started_at=time.strftime('%FT%T%z'))
        completed=0;error=None
        try:
            for tile in cfg['selection']['tiles']:
                for band in cfg['selection']['bands']:
                    self.update(run_id,stage='detecting',current=f'{tile} {band}',prompt_completed=0,prompt_total=0)
                    data=self.data.read(cfg['selection'],band,tile)
                    folder=self.run_path(run_id)/cfg['selection']['dataset']/cfg['selection']['tract']/cfg['selection']['patch']/band/tile
                    folder.mkdir(parents=True,exist_ok=True)
                    # Publish complete files atomically; never modify cache hardlinks in place.
                    with tempfile.TemporaryDirectory(prefix='frame_',dir=self.cache) as temporary:
                        staged=Path(temporary)
                        rows,segmentation,info=self.proposal(data,cfg,staged)
                        masks,stats,cache=self.masks(data,rows,segmentation,cfg,run_id)
                        summary=self.export_frame(data,rows,masks,stats,cache,cfg,staged,info)
                        summary.update(directory=str(folder),revision=revision)
                        dump(staged/'frame_manifest.json',summary)
                        for path in staged.iterdir():os.replace(path,folder/path.name)
                    with self.lock:
                        results=[r for r in self.runs[run_id]['results'] if frame_key(r)!=frame_key(summary)]
                        results.append(summary)
                        completed+=1
                        self.update(run_id,results=results,completed=len(results),total=len(results),
                            request_completed=completed,stage='saved')
                    log(f'FRAME {run_id} {tile} {band}: detections={len(rows)} masks={summary["masks"]}')
            log(f'END {run_id} revision={revision} frames={completed} elapsed={time.monotonic()-started:.1f}s')
        except Exception as e:
            error=traceback.format_exc()
            with (self.run_path(run_id)/'error.log').open('a') as handle:handle.write(f'\nRevision {revision}\n'+error)
            self.update(run_id,error=str(e),traceback=error,elapsed_seconds=time.monotonic()-started)
            log(f'FAILED {run_id}\n{error}')
        finally:
            with self.lock:
                self.pending_jobs=max(0,self.pending_jobs-1)
                self.group_pending[run_id]=max(0,self.group_pending.get(run_id,1)-1)
                pending=self.group_pending[run_id]
                self.update(run_id,status='queued' if pending else 'failed' if error else 'complete',
                    stage='next configuration queued' if pending else 'failed' if error else 'complete',
                    completed_revision=revision,elapsed_seconds=time.monotonic()-started,finished_at=time.strftime('%FT%T%z'))

    def frame(self,run_id,relative):
        root=self.run_path(run_id).resolve();path=(root/relative).resolve()
        if root not in path.parents:raise ValueError('Invalid frame path')
        m=self.manifest(run_id)
        for f in m['results']:
            if Path(f['directory']).resolve()==path:return m,f,path
        raise ValueError('Frame has not completed')

    def stored_data(self,m,frame,folder):
        raw=np.asarray(fits.getdata(folder/'science.fits'),np.float32)
        valid=np.asarray(fits.getdata(folder/'valid.fits'),bool) if (folder/'valid.fits').exists() else np.isfinite(raw)
        original=copy.deepcopy(frame.get('config',m['config']))
        if 'input_format' not in original['sam']:
            original['sam'].update(input_format='legacy_uint8',normalization='native_rgb')
        cfg=validate_config(original,self.defaults)
        if (folder/'scaled_input.npz').exists():
            with np.load(folder/'scaled_input.npz') as p:scaled=p['scaled']
        else:
            # Old runs did not store valid/scaled arrays; verify unchanged input.
            original=self.data.read(cfg['selection'],frame['band'],frame['tile'])
            if original['input_hash']!=frame['input_sha256']:
                raise ValueError('Legacy input has changed; create a new run before inspecting these prompts')
            valid=original['valid'];scaled=original['scaled']
        actual=np.flipud(np.asarray(Image.open(folder/'sam_input_rgb.png').convert('RGB'))).copy()
        if cfg['sam']['input_format']=='float':
            with np.load(folder/'sam_input_float.npz') as p:actual=p['image']
        if m.get('schema_version',1)<2 and cfg['sam']['image']=='zscale_gray':actual=zscale_rgb(raw,valid)
        return dict(raw=raw,valid=valid,scaled=scaled,rgb=rgb_input(scaled,valid),sam_image=actual),cfg

    def replay_source(self,run_id,relative,index):
        """Old/single-mask runs: regenerate three genuine candidates on demand."""
        m,frame,folder=self.frame(run_id,relative)
        data,cfg=self.stored_data(m,frame,folder)
        saved=m['model_identity']['native_sam']
        if file_identity(cfg['sam']['checkpoint'])!=saved:
            raise ValueError('Original native SAM weights changed; cannot replay historical candidates')
        rows=json.loads((folder/'sources.json').read_text())
        segment_path=folder/'sextractor_segmentation.fits'
        if not segment_path.exists() and cfg['detection']['method']=='sextractor':
            p=json.loads((folder/'proposals.json').read_text())
            segment_path=Path(p['cache'])/'segmentation.fits'
        seg=np.asarray(fits.getdata(segment_path),np.int32) if segment_path.exists() else None
        config={**cfg['sam'],'multimask':True}
        _,stats,_,candidates=self.native.decode(data,[rows[index]],config,seg)
        target=folder/'_inspection'/f'source_{index:06d}';target.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(target/'replayed_candidates.npz',packed=candidates[0])
        dump(target/'replayed_stats.json',dict(stats=stats[0],preview_only=not cfg['sam']['multimask'],
            regenerated=True,frame_revision=frame.get('revision',0),native_checkpoint=file_identity(cfg['sam']['checkpoint'])))
        return True

    def source_detail(self,run_id,relative,index,size=128):
        m,frame,folder=self.frame(run_id,relative)
        rows=json.loads((folder/'sources.json').read_text())
        if not 0<=index<len(rows):raise ValueError('Source index is outside detection catalog')
        if not 16<=size<=512:raise ValueError('Detail size must be between 16 and512 native pixels')
        source_folder=folder/'_inspection'/f'source_{index:06d}'
        source_folder.mkdir(parents=True,exist_ok=True)
        replay=source_folder/'replayed_candidates.npz'
        packed=None;source=rows[index];stats=source;preview_only=False
        if (folder/'candidates.npz').exists():
            with np.load(folder/'candidates.npz') as p:
                if p['packed'].shape[1]==3:packed=p['packed'][index]
        if packed is None and replay.exists():
            replay_stats=json.loads((source_folder/'replayed_stats.json').read_text())
            if replay_stats.get('frame_revision',0)==frame.get('revision',0):
                with np.load(replay) as p:packed=p['packed']
                stats=replay_stats['stats'];preview_only=replay_stats['preview_only']
        if packed is None:
            key=(run_id,relative,index,frame.get('revision',0))
            with self.lock:
                future=self.detail_jobs.get(key)
                if future is None:
                    future=self.pool.submit(self.replay_source,run_id,relative,index);self.detail_jobs[key]=future
            if future.done():future.result();return self.source_detail(run_id,relative,index,size)
            return dict(status='pending',run_id=run_id,index=index,message='Replaying three original SAM candidates; queued behind active runs')
        data,cfg=self.stored_data(m,frame,folder)
        masks=np.unpackbits(packed,axis=1,count=512*512).reshape(3,512,512).astype(bool)
        x0=max(0,min(512-size,int(math.floor(source['x']-(size-1)/2))))
        y0=max(0,min(512-size,int(math.floor(source['y']-(size-1)/2))))
        bounds=[x0,y0,x0+size,y0+size]
        # Scale the whole native frame once, then crop every panel identically.
        background=view_rgb(data,cfg['display'])
        rect=(x0,512-y0-size,x0+size,512-y0)
        target=source_folder/f'crop_{size:03d}';target.mkdir(exist_ok=True)
        panels=[]
        def save_panel(name,label,image,**extra):
            path=target/(name+'.png')
            Image.fromarray(image).crop(rect).save(path)
            panels.append(dict(name=name,label=label,path=str(path.relative_to(self.run_path(run_id))),**extra))
        image=draw_detection(background,[source],{**cfg['display'],'show_centers':True,'show_kron':True})
        im=Image.fromarray(image);d=ImageDraw.Draw(im)
        box=prompt_box(source,(512,512),cfg['sam']['box_scale'])
        d.rectangle((float(box[0]),511-float(box[3]),float(box[2]),511-float(box[1])),outline='#ff9900')
        save_panel('kron','DAO kernel-support seed / center / prompt box' if cfg['detection']['method']=='dao'
                   else 'Source Kron / center / prompt box',np.asarray(im))
        segment_path=folder/'sextractor_segmentation.fits'
        if not segment_path.exists() and cfg['detection']['method']=='sextractor':
            segment_path=Path(json.loads((folder/'proposals.json').read_text())['cache'])/'segmentation.fits'
        seg=np.asarray(fits.getdata(segment_path),np.int32) if segment_path.exists() else None
        if seg is not None:
            seed=(seg==int(source['id']))[None]
            save_panel('sextractor_raw','SExtractor raw segmentation',draw_masks(background,seed,[0],[source],cfg))
        else:
            save_panel('sextractor_raw','SExtractor raw segmentation: not applicable (DAO detector)' if cfg['detection']['method']=='dao'
                       else 'SExtractor raw segmentation: not applicable (RPN detector)',
                np.flipud(background).copy(),available=False)
        prompt_cfg={**cfg['sam']}
        prompt_view={**cfg,'display':{**cfg['display'],
            'show_centers':prompt_cfg['prompt_mode']=='center' or prompt_cfg['include_center']}}
        if prompt_cfg['prompt_mode']=='raw_mask':
            seed=raw_prompt(source,(512,512),prompt_cfg,seg)[None]
            actual=draw_masks(background,seed,[0],[source],prompt_view)
        elif prompt_cfg['prompt_mode']=='bbox':
            box_image=Image.fromarray(draw_detection(background,[source],
                {**prompt_view['display'],'show_kron':False}))
            ImageDraw.Draw(box_image).rectangle((float(box[0]),511-float(box[3]),float(box[2]),511-float(box[1])),outline='#ff9900')
            actual=np.asarray(box_image)
        else:actual=draw_detection(background,[source],{**cfg['display'],'show_centers':True,'show_kron':False})
        save_panel('prompt','Actual prompt: '+prompt_cfg['prompt_mode']+
            (' / '+prompt_cfg['raw_mask_source'] if prompt_cfg['prompt_mode']=='raw_mask' else ''),actual)
        candidates=[]
        prompt_area=source['prompt_kron_area'];valid_area=max(1,int(data['valid'].sum()))
        for j in range(3):
            area=int(masks[j].sum())
            metrics=dict(pred_iou=float(stats['candidate_pred_iou'][j]),stability=float(stats['candidate_stability'][j]),
                area=area,area_ratio_image=area/valid_area,area_ratio_prompt=area/max(1.,prompt_area))
            kept,reasons=mask_keep(metrics,cfg['mask_filter'])
            selected=not preview_only and j==source['selected_candidate']
            c=dict(candidate=j+1,selected=selected,passes_filter=kept,reject_reasons=reasons,**metrics)
            candidates.append(c)
            save_panel(f'sam_{j+1}',f'SAM mask {j+1}'+(' · selected' if selected else ''),
                draw_masks(background,masks[j:j+1],[0],[source],cfg),metrics=c)
        result=dict(status='complete',run_id=run_id,index=index,source_id=source['id'],total_sources=len(rows),
            source=source,bounds=bounds,panels=panels,candidates=candidates,preview_only=preview_only,
            prompt=dict(mode=cfg['sam']['prompt_mode'],raw_mask_source=cfg['sam']['raw_mask_source'],
                include_center=cfg['sam']['prompt_mode']=='center' or cfg['sam']['include_center'],
                center=[source['x'],source['y']],bbox=box.tolist(),bbox_used=cfg['sam']['prompt_mode']=='bbox',
                raw_mask_used=cfg['sam']['prompt_mode']=='raw_mask',box_scale=cfg['sam']['box_scale']))
        dump(target/'detail.json',result)
        return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self,format,*args):
        if not self.path.startswith('/api/status'):log(format%args)

    @property
    def state(self):return self.server.state

    def send(self,body,kind='application/json; charset=utf-8',status=200):
        if not isinstance(body,bytes):body=json.dumps(body,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p=urlsplit(self.path);q={k:v[0] for k,v in parse_qs(p.query).items()}
        try:
            if p.path=='/healthz':return self.send(dict(service='cellect-native-sam-browser',ok=True))
            if p.path=='/':return self.send((Path(__file__).parent/'pages/native_sam.html').read_bytes(),'text/html; charset=utf-8')
            if p.path=='/api/options':return self.send(self.state.options())
            if p.path=='/api/catalog':
                return self.send(self.state.data.catalog(q.get('dataset','jwst_abell'),q.get('tract','default'),q.get('patch'),q.get('band')))
            if p.path=='/api/status':
                run=q.get('run') or self.state.last_run
                return self.send(self.state.manifest(run) if run else dict(status='idle',results=[]))
            if p.path=='/api/runs':
                with self.state.lock:
                    rows=[{**{k:m.get(k) for k in ['run_id','status','created_at','reason','completed','total']},
                        'sam_model_type':m['config']['sam']['model_type']} for m in self.state.runs.values()]
                return self.send(dict(runs=rows[::-1]))
            if p.path=='/api/source':
                result=self.state.source_detail(q['run'],q['frame'],int(q['index']),int(q.get('size','128')))
                return self.send(result,status=202 if result['status']=='pending' else 200)
            if p.path in ['/api/file','/api/image']:
                run=q['run'];self.state.manifest(run)
                base=self.state.run_path(run).resolve();path=(base/q['path']).resolve()
                if base not in path.parents or not path.is_file():return self.send(dict(error='File not found'),status=404)
                kind=mimetypes.guess_type(path.name)[0] or 'application/octet-stream'
                return self.send(path.read_bytes(),kind)
            self.send(dict(error='Not found'),status=404)
        except (KeyError,ValueError,FileNotFoundError) as e:self.send(dict(error=str(e)),status=400)
        except Exception as e:log(traceback.format_exc());self.send(dict(error=str(e)),status=500)

    def do_POST(self):
        try:
            length=int(self.headers.get('Content-Length','0'))
            if length>2*1024*1024:raise ValueError('JSON body too large')
            value=json.loads(self.rfile.read(length))
            if self.path in ['/api/run','/api/config']:
                result=self.state.create(value['config'],execute=self.path=='/api/run' or bool(value.get('execute',False)),
                    parent=value.get('parent_run'),reason=value.get('reason','run' if self.path=='/api/run' else 'config_change'))
                return self.send(result,status=202)
            if self.path=='/api/sextractor_config':
                path=Path(value['path']).expanduser().resolve() if value.get('path') else None
                text=path.read_text() if path else value['text']
                config=load_sex(text,path.parent if path else None)
                ignored=config.pop('_ignored_import_keys',[])
                return self.send(dict(config=config,ignored_import_keys=ignored))
            self.send(dict(error='Not found'),status=404)
        except (KeyError,ValueError,FileNotFoundError) as e:self.send(dict(error=str(e)),status=400)
        except Exception as e:log(traceback.format_exc());self.send(dict(error=str(e)),status=500)


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8820)
    p.add_argument('--portal-port',type=int,default=8800)
    p.add_argument('--device',default='cuda:0');p.add_argument('--amp',choices=['none','bf16'],default='bf16')
    p.add_argument('--output',type=Path,default=Path.home()/'analysis/native_sam_browser')
    p.add_argument('--legacy-output',type=Path,action='append',default=[],help='Also read historical flat/dated run folders from these roots')
    p.add_argument('--dataset',choices=['jwst_abell','jwst_cosmos','hsc_image'],default='jwst_abell')
    p.add_argument('--tract',default='default')
    p.add_argument('--confidence-checkpoint',type=Path,default=Path(DEFAULT_CONFIDENCE))
    p.add_argument('--heatmap-checkpoint',type=Path,default=Path(DEFAULT_HEATMAP))
    p.add_argument('--sam-model-type',choices=['vit_b','vit_l','vit_h'],default='vit_b')
    p.add_argument('--sam-checkpoint',type=Path)
    p.add_argument('--mask-chunk-size',type=int,default=16)
    p.add_argument('--sextractor',type=Path,default=Path('/usr/bin/source-extractor'))
    p.add_argument('--abell-plan',type=Path,default=DEFAULT_ABELL_PLAN)
    p.add_argument('--cosmos-root',type=Path,default=DEFAULT_COSMOS_ROOT)
    p.add_argument('--hsc-image-root',type=Path,default=Path('/data/czh23/direct_zarr_v4_anscombe'))
    p.add_argument('--hsc-coadd-fits-root',type=Path)
    p.add_argument('--access-options',type=Path,help='JSON overrides for existing CELLECT dataset adapters')
    return p


def main():
    args=parser().parse_args()
    if args.mask_chunk_size<1:raise ValueError('mask chunk size must be positive')
    if args.sam_checkpoint is None:args.sam_checkpoint=Path(NATIVE_CHECKPOINTS[args.sam_model_type])
    for k in ['confidence_checkpoint','heatmap_checkpoint','sam_checkpoint']:
        setattr(args,k,Path(getattr(args,k)).expanduser().resolve())
    args.root=args.abell_plan;args.jwst_tile_size=512;args.image_workers=2
    args.cosmos_parent_cache_mb=160;args.hsc_sources=['coadd'];args.hsc_grid_mode='fits';args.hsc_tile_stride=368
    if args.access_options:vars(args).update(json.loads(args.access_options.read_text()))
    torch.set_num_threads(2)
    from astropy import log as astro_log
    if astro_log.warnings_logging_enabled():astro_log.disable_warnings_logging()
    state=ExperimentState(args)
    server=ThreadingHTTPServer((args.host,args.port),Handler);server.daemon_threads=True;server.state=state
    token=None
    try:
        if args.portal_port and args.portal_port!=args.port:
            token=register_backend(args.port,'Native SAM proposal / mask lab',pid=os.getpid(),
                checkpoint=str(args.sam_checkpoint),root=str(args.output))
            ensure_portal(args.portal_port)
            log(f'PORTAL http://127.0.0.1:{args.portal_port}/browser/{args.port}/ (forward only {args.portal_port})')
        log(f'READY http://{args.host}:{args.port}/ output={args.output}')
        log('SCALING detector=training_parent zscore/log/Lupton Q20 s0.5 clip5; native SAM=training float RGB, no quantization or extra RGB normalization by default')
        server.serve_forever()
    except KeyboardInterrupt:pass
    finally:
        if token:unregister_backend(args.port,token)
        server.server_close();state.pool.shutdown(wait=False,cancel_futures=True)


if __name__=='__main__':main()
