"""Four-family production Zarr jobs; one process lifetime per parent image.

Only precomputed sky masks are combined across parent boundaries. Centered
stamps get a fresh catalog/segmentation evaluation on a 4096 context window.
"""
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import fields, replace
import gc
import json
import os
from pathlib import Path
import time
import traceback
import numpy as np
from astropy.io import fits
from astropy.table import Table
from astropy.wcs import WCS
from .dataset_inputs import discover_cosmos, header_info, load_image, image_hdu
from .utils.image_level import StoreTask, attach_cosmos_segmentation
from .utils.inputs import TileSpec, make_tile_specs
from .utils.large_sources import large_source_specs, crop_padded, valid_tile_specs
from .utils.parent_scaling import fit_parent_rgb, apply_parent_rgb
from .utils.background_tiles import cosmos_region, abell_region, read_mask, check_source
from .image_processing import prepare_image, jwst_bright_config
from .snr import thresholds_from_args, snr_policy_from_args, hsc_snr_job_metadata


def task_for(args, **kwargs):
    values={f.name:getattr(args,f.name,None) for f in fields(StoreTask)}
    for name in ('data_root','coadd_fits_root','output_root','refit_root','denoised_fits_root','coadd_weight_root','gaia_fits'):
        value=values.get(name)
        values[name]=Path(value) if value else None
    values.update(tile_size=512,stride=368,overwrite=True,max_tiles=args.max_tiles,tract=args.tract,
                  group='',patch='',band='',dataset_source='coadd',
                  confidence_mode=getattr(args,'confidence_mode','psf-ee'))
    values.update(kwargs)
    if values['band'].startswith(('HSC-', 'NB')):
        cuts=thresholds_from_args(args,'hsc')
        values.update(snr_ignore_threshold=cuts.ignore_below,snr_weak_threshold=cuts.weak_below,
                      confidence_mode=getattr(args,'confidence_mode','psf-ee'))
    return StoreTask(**values)


def plan(args):
    rows=[];root=Path(args.background_root)
    if 'cosmos' in args.training_kinds:
        for source in discover_cosmos(args.paths['cosmos'], proposals=args.cosmos_proposals,
                                     bands=args.jwst_bands, pointings=args.cosmos_pointings):
            manifest=root/'cosmos'/f'proposal_{source.proposal}'/f'Pointing_{source.patch}'/source.band/'tiles.json'
            doc=json.loads(manifest.read_text());check_source(doc['source'],source.image_fits)
            height,width=doc['shape_yx']
            # Include low-coverage parents. Empty parents are the only ones omitted.
            occupied={tuple(r['full_cell_xyxy'][:2]) for r in doc['tiles']}
            for y in range(0,height,4096):
                for x in range(0,width,4096):
                    if (x,y) not in occupied:continue
                    if args.parent_xy and (x,y)!=tuple(args.parent_xy):continue
                    name=f'cosmos_p{source.proposal}_p{source.patch}_{source.band}_x{x}_y{y}'
                    rows.append(dict(kind='cosmos',name=name,source=source.to_dict(),x=x,y=y,background=str(manifest)))
    if 'abell' in args.training_kinds:
        for receipt in sorted((root/'abell').glob('*/*/complete.json')):
            doc=json.loads(receipt.read_text());job=doc['job']
            if doc['status']!='done':continue
            if args.jwst_bands and job['band'] not in args.jwst_bands:continue
            if args.abell_parent and job['name'] not in args.abell_parent:continue
            check_source(doc['signature']['source'],job['source'])
            if getattr(args,'use_uncover',False):
                from .utils.uncover_labels import coverage_on_grid
                h=fits.getheader(Path(job['output'])/'training_half_4096.fits')
                if not coverage_on_grid(args.uncover_detection,h,(h['NAXIS2'],h['NAXIS1']),
                    cache_root=Path(args.output_root)/'abell'/'uncover_coverage').any():continue
            rows.append(dict(kind='abell',name=f'abell_{job["band"]}_{job["name"]}',job=job))
    products=Path(args.hsc_products_root)
    for kind,source_kind in [('hsc_half','half_coadd'),('hsc_noisy','noisy')]:
        if kind not in args.training_kinds:continue
        for path in sorted((products/source_kind/str(args.tract)).glob('*/*/warp*.fits')):
            band,patch=path.parent.parent.name,path.parent.name
            if band not in args.bands:continue
            if args.patches!=['all'] and patch not in args.patches:continue
            group=path.stem.rsplit('-',1)[-1]
            if args.groups!=['all'] and group not in args.groups:continue
            rows.append(dict(kind=kind,name=f'{kind}_{band}_{patch}_{group}',source=str(path),
                             band=band,patch=patch,group=group))
    if args.job_limit:rows=rows[:args.job_limit]
    return rows


def restore_source(row):
    from .dataset_inputs import ImageInput
    d=dict(row)
    for k in ('image_fits','reference_fits','quality_mask_npz','catalog_root'):
        if d.get(k):d[k]=Path(d[k])
    return ImageInput(**d)


def read_window(source, x, y, size, *, return_hard_bad=False):
    """Bounded FITS window, padded without shifting a source at an image edge."""
    full, (h,w), _=header_info(source.image_fits)
    xa,ya=max(0,x),max(0,y);xb,yb=min(w,x+size),min(h,y+size)
    raw=np.full((size,size),np.nan,np.float32)
    valid=np.zeros((size,size),bool)
    hard_bad=np.zeros((size,size),bool) if return_hard_bad else None
    if xa<xb and ya<yb:
        loaded=load_image(source,origin=(xa,ya),shape=(yb-ya,xb-xa))
        raw[ya-y:yb-y,xa-x:xb-x]=loaded.image
        valid[ya-y:yb-y,xa-x:xb-x]=~loaded.bad
        if hard_bad is not None:
            hard_bad[ya-y:yb-y,xa-x:xb-x]=loaded.bad & np.isfinite(loaded.image)
    raw[~valid]=np.nan
    header=full.copy();header['CRPIX1']-=x;header['CRPIX2']-=y
    header['NAXIS1']=header['NAXIS2']=size
    header['ORIGFILE']=str(source.image_fits)
    return (raw,valid,header,hard_bad) if return_hard_bad else (raw,valid,header)


def cosmos_parent(args,row):
    from .build_image_level_zarr import write_classified_patch
    from .utils.cosmos_labels import load_catalog, classify_window
    source=restore_source(row['source']);px,py=row['x'],row['y']
    root=Path(args.output_root);audit=root/'audit'/row['name'];audit.mkdir(parents=True,exist_ok=True)
    catalog_path=source.catalog_root/'COSMOSWeb_mastercatalog_v1.1.fits'
    catalog=load_catalog(catalog_path,source.band);gaia=Table.read(args.paths['cosmos']['gaia_fits'])
    # A halo provides neighbors and complete segmentation masks across parent edges.
    halo=256;ox,oy=px-halo,py-halo;size=4096+2*halo
    raw,valid,header,hard_bad=read_window(source,ox,oy,size,return_hard_bad=True)
    sky,bgmeta=cosmos_region(row['background'],source.image_fits,ox,oy,size,size)
    labels=classify_window(raw,header,catalog,catalog_path,gaia,sky,source.band,
        snr_thresholds=thresholds_from_args(args,'cosmos'),bright_config=jwst_bright_config(args))
    core=raw[halo:halo+4096,halo:halo+4096]
    if not np.isfinite(core).any():return dict(status='empty',outputs=[])
    prep=prepare_image(raw,header=header,protected_invalid_mask=hard_bad)
    core_header=header.copy()
    core_header['CRPIX1']-=halo;core_header['CRPIX2']-=halo
    core_header['NAXIS1']=core.shape[1];core_header['NAXIS2']=core.shape[0]
    params=fit_parent_rgb(prepare_image(core,header=core_header,
        protected_invalid_mask=hard_bad[halo:halo+4096,halo:halo+4096]).image,
        q=args.image_lupton_q,stretch=args.image_lupton_stretch,
        high_percentile=args.image_log_high_percentile)
    (audit/'scaling.json').write_text(json.dumps(params,indent=2))
    patch=f'P{source.patch}_x{px:05d}_y{py:05d}'
    task=task_for(args,output_root=root/'zarr'/'cosmos'/f'proposal_{source.proposal}',
        tract=f'COSMOS_{source.proposal}',patch=patch,band=source.band,stride=512,
        image_log_a=1000.,bright_log_a=1000.,clip_threshold=5.)
    provenance=dict(dataset='cosmos',snr_thresholds=snr_policy_from_args(args,'cosmos'),proposal=source.proposal,pointing=source.patch,
        split_group=source.split_group,parent_id=f'P{source.patch}',parent_bounds=[px,py,px+4096,py+4096],
        image_fits=str(source.image_fits),quality_mask_npz=str(source.quality_mask_npz),
        sky_wcs_header=header_info(source.image_fits)[0].tostring(sep='\n'),
        source_catalog=str(catalog_path),background_method='precomputed aggressive SExtractor',
        background_manifest=row['background'],scaling_statistics='4096 training parent',
        label_window=[ox,oy,ox+size,oy+size],sample_kind='grid')
    from .utils.parent_zarr import ParentStoreAssembly
    assembly=ParentStoreAssembly(task,audit/"_parts")
    part_task=assembly.task(task)
    outputs=[];grid_samples=0
    if not args.large_only:
        specs=[TileSpec(f'x{x}_y{y}',x,y,512) for y in range(py,py+4096,512) for x in range(px,px+4096,512)]
        result=write_classified_patch(part_task,prep.image,labels,origin=(ox,oy),tile_specs=specs,valid_mask=valid,
            input_valid_mask=prep.input_valid_mask,
            max_invalid_fraction=args.jwst_max_invalid_fraction,scaled_image_chw=apply_parent_rgb(prep.image,params),
            cosmos_catalog=catalog_path,image_wcs=WCS(header_info(source.image_fits)[0]).celestial,provenance=provenance)
        assembly.add(result)
        grid_samples=result['samples']
    owned=(labels.geom_x>=halo)&(labels.geom_x<halo+4096)&(labels.geom_y>=halo)&(labels.geom_y<halo+4096)
    specs=large_source_specs(labels,'cosmos',origin=(ox,oy),selected=owned)
    if args.cross_boundary_only:
        specs=[s for s in specs if s.x0<px or s.y0<py or s.x1>px+4096 or s.y1>py+4096]
    if args.large_limit:specs=specs[:args.large_limit]
    rows=[]
    del prep,raw,sky,labels,hard_bad;gc.collect()
    for spec in specs:
        # Fresh, source-centered context: all labels and segmentation regenerated.
        cx,cy=spec.x0-1792,spec.y0-1792
        raw,valid,ch,hard_bad=read_window(source,cx,cy,4096,return_hard_bad=True)
        if np.count_nonzero(valid[1792:2304,1792:2304])<(1-args.jwst_max_invalid_fraction)*512**2:continue
        sky,bgmeta=cosmos_region(row['background'],source.image_fits,cx,cy,4096,4096)
        lab=classify_window(raw,ch,catalog,catalog_path,gaia,sky,source.band,
            snr_thresholds=thresholds_from_args(args,'cosmos'),bright_config=jwst_bright_config(args))
        stask=replace(part_task,patch=patch+'_'+spec.name.split('_')[1])
        metadata={**provenance,'sample_kind':'large_source','stamp_bounds':[spec.x0,spec.y0,spec.x1,spec.y1],
            'label_window':[cx,cy,cx+4096,cy+4096], 'labels_generated_independently':True,
            'background_tiles':cosmos_region(row['background'],source.image_fits,spec.x0,spec.y0,512,512)[1],
            'large_source_policy':'final clean and original Kron a > 100 pixels'}
        prepared=prepare_image(raw,header=ch,protected_invalid_mask=hard_bad)
        result=write_classified_patch(stask,prepared.image,lab,origin=(cx,cy),tile_specs=[spec],valid_mask=valid,
            input_valid_mask=prepared.input_valid_mask,
            max_invalid_fraction=args.jwst_max_invalid_fraction,scaled_image_chw=apply_parent_rgb(prepared.image,params),
            cosmos_catalog=catalog_path,image_wcs=WCS(header_info(source.image_fits)[0]).celestial,provenance=metadata)
        if result.get('output'):
            assembly.add(result)
            info=dict(name=spec.name,output=result['output'],bounds=metadata['stamp_bounds'],background=metadata['background_tiles'])
            if args.diagnostic_dir:
                diagnostic(args,row['name'],raw,lab,spec,(cx,cy),task,source,info)
            rows.append(info)
        del raw,valid,sky,lab,prepared,hard_bad;gc.collect()
    output=assembly.finish()
    outputs=[output] if output else []
    for j,info in enumerate(rows):
        info.update(output=output,sample_index=grid_samples+j)
        if args.diagnostic_dir:
            (Path(args.diagnostic_dir)/f"{row['name']}_{info['name']}.json").write_text(json.dumps(info,indent=2))
    (audit/'large_sources.json').write_text(json.dumps(rows,indent=2))
    return dict(status='complete',grid_samples=grid_samples,large_samples=len(rows),outputs=outputs)


def diagnostic(args,name,raw,labels,spec,origin,task,source,info):
    """Inspect the exact labels and reread saved Zarr, including neighbor sources."""
    from .utils.image_level import _tile_targets
    from .utils.confidence import resolve_confidence
    from .labels import SourceClass
    import zarr
    config=resolve_confidence(task,image_wcs=WCS(header_info(source.image_fits)[0]).celestial)
    target=_tile_targets(labels,spec,origin,confidence=config)
    stamp=crop_padded(raw,spec.x0,spec.y0,origin,512,fill=np.nan)
    z=zarr.open_group(info['output'],mode='r')
    # Saved arrays, not a separate visualization-only label implementation.
    saved=z['band_pu_class_mask'][0,0]
    info['zarr_array_keys']=list(z.array_keys())
    if saved is not None:info['saved_dense_equal']=bool(np.array_equal(saved,target['pu']))
    info['saved_confidence_equal']=bool(np.array_equal(z['band_confidence'][0,0],target['confidence']))
    info['saved_source_ids_equal']=bool(np.array_equal(z['source_ids'][:],target['source_ids']))
    info['saved_source_centers_equal']=bool(np.array_equal(z['source_centers'][:],target['source_centers']))
    sx=labels.geom_x+origin[0]-spec.x0;sy=labels.geom_y+origin[1]-spec.y0
    ids=np.flatnonzero((sx>=0)&(sy>=0)&(sx<512)&(sy<512)&(labels.label_classes!=SourceClass.DROPPED))
    geometry=np.column_stack([sx[ids],sy[ids],labels.geom_major[ids],labels.geom_minor[ids],
                              labels.geom_theta[ids],labels.label_classes[ids]])
    from .utils.diagnostic_overlay import plot_diagnostic
    dest=Path(args.diagnostic_dir);dest.mkdir(parents=True,exist_ok=True)
    plot_diagnostic(dest/f'{name}_{spec.name}.png',name,spec.name,stamp,
                    saved,z['band_confidence'][0,0],geometry,[spec.x0,spec.y0,spec.x1,spec.y1])
    info.update(source_count=len(ids),dense_counts={str(k):int(v) for k,v in zip(*np.unique(target['pu'],return_counts=True))},
        confidence_counts={str(k):int(v) for k,v in zip(*np.unique(target['confidence'],return_counts=True))})
    (dest/f'{name}_{spec.name}.json').write_text(json.dumps(info,indent=2))


def hsc_job(args,row):
    from .build_image_level_zarr import _classify_patch,write_classified_patch
    from .utils.image_level import _coadd_image_path,_read_image_header_origin,_read_fits_quality_mask
    from .utils.jwst_background_sextractor import aggressive_sextractor_background,AggressiveSkyConfig
    root=Path(args.output_root);band=row['band'];patch=row['patch'];path=Path(row['source'])
    source_kind='half_coadd' if row['kind']=='hsc_half' else 'noisy'
    reference=_coadd_image_path(Path(args.data_root),band,args.tract,patch)
    task=task_for(args,output_root=root/'zarr'/'hsc',coadd_fits_root=Path(args.data_root),
        denoised_fits_root=Path(args.hsc_products_root),band=band,patch=patch,group=row['group'],dataset_source=source_kind)
    image,header,origin=_read_image_header_origin(path)
    background_method=getattr(args,'hsc_background_method','sextractor')
    if background_method=='lsst':
        from .utils.hsc_background import resolve_training_lsst_background,read_lsst_background
        bgpath,bgreceipt=resolve_training_lsst_background(args,row)
        sky=read_lsst_background(bgpath,image.shape,origin,bgreceipt) & np.isfinite(image)
    elif background_method=='sextractor-precomputed':
        bgpath,bgreceipt=precomputed_hsc_background(args,row)
        sky=read_mask(bgpath)
        if sky.shape!=image.shape:
            raise ValueError(f'Precomputed HSC background/image shape mismatch: {bgpath}')
        sky &= np.isfinite(image)
    elif background_method!='sextractor':
        raise ValueError(f'Unknown HSC background method: {background_method}')
    elif source_kind=='half_coadd':
        dest=root/'background'/'hsc_half'/band/patch/path.stem/'background_mask.npz'
        sky=aggressive_sextractor_background(image,header,dest,source=str(path),
            config=AggressiveSkyConfig(thresholds_sigma=(2.5,3.,3.5),grow_native_pixels=(4,10,20)),
            scratch_dir=root/'_sex_scratch')
        bgpath=dest
    else:
        folder=Path(args.background_root)/'hsc'/'noisy'/band/patch/path.stem
        receipt=json.loads((folder/'complete.json').read_text())
        check_source(receipt['signature']['source'],path)
        bgpath=folder/'background_mask.npz';sky=read_mask(bgpath)
    if task.confidence_mode == 'psf-ee':
        from .utils.hsc_psf_ee import measure_psf
        psfpath=root/'psf_ee'/band/f'{patch}.json'
        measure_psf(reference,psfpath)
        task=replace(task,confidence_config_path=str(psfpath))
    labels=_classify_patch(task,image,header,origin,reference,background_override=sky)
    from .utils.hsc_quality import hsc_training_tile_quality
    specs=make_tile_specs(parent_origin=origin,image_shape=(image.shape[1],image.shape[0]),
                         tile_size=512,stride=368,compare_origin=None)
    valid,specs,quality_audit=hsc_training_tile_quality(path,image,origin,specs)
    audit=root/'audit'/row['name'];audit.mkdir(parents=True,exist_ok=True)
    (audit/'tile_quality.json').write_text(json.dumps(quality_audit,indent=2))
    from .image_processing import ImagePreparationConfig
    prepared = prepare_image(image, header=header, source_path=path,
        config=ImagePreparationConfig(input_unit='native'),
        protected_invalid_mask=~valid & np.isfinite(image))
    return write_classified_patch(task,prepared.image,labels,origin,tile_specs=specs,valid_mask=valid,
        input_valid_mask=prepared.input_valid_mask,max_invalid_fraction=.10,
        provenance=dict(dataset='hsc',snr_thresholds=snr_policy_from_args(args,'hsc'),image_fits=str(path),reference_fits=str(reference),
            background_mask=str(bgpath),
            background_method=('LSST on matching training input' if background_method=='lsst'
                               else 'SExtractor on matching training input'),
            bright_source='training_image',bright_image_fits=str(path),
            hsc_gaia_epoch=labels.table.meta.get('hsc_gaia_epoch'),
            hsc_gaia_catalog=labels.table.meta.get('hsc_gaia_catalog'),
            hsc_bright_policy='hsc_gaia_g22_reliable_only_sat_ee95_unknown_as_galaxy_nested_clean_weak_centers_v5',
            hsc_restricted_dense_policy='detected_bright_components_only; no restricted-source Kron painting or sky erasure',
            hsc_unknown_policy='same as galaxy; reliable Gaia override retained',
            hsc_background_method=background_method,
            hsc_half_lsst_background_source=getattr(args,'hsc_half_lsst_background_source','training'),
            hsc_quality_policy='0827_bad_score_edge0p1',hsc_bad_score_threshold=.13,
            split_group=f'HSC_{args.tract}_{patch}'))


def precomputed_hsc_background(args,row):
    kind='half_coadd' if row['kind']=='hsc_half' else 'noisy'
    folder=Path(args.background_root)/'hsc'/kind/row['band']/row['patch']/Path(row['source']).stem
    receipt=folder/'complete.json';doc=json.loads(receipt.read_text())
    if doc.get('status')!='done':
        raise ValueError(f'HSC background is not complete: {receipt}')
    check_source(doc['signature']['source'],row['source'])
    if doc['job'].get('input_kind')!=kind or Path(doc['job']['source']).resolve()!=Path(row['source']).resolve():
        raise ValueError(f'HSC background belongs to another training variant: {receipt}')
    return folder/'background_mask.npz',receipt


def abell_job(args,row):
    from .abell_zarr import build_parent
    from .utils.sky_tiles import tile_header,SkyTile,reproject_tile,write_tile
    job=row['job'];tile=job['tile'];band=job['band'];root=Path(args.output_root)/'abell'
    grid,_,_=header_info(job['grid_reference'])
    # Catalog selection uses the FULL coadd, aligned to the half-coadd parent WCS.
    from .dataset_inputs import discover_abell
    source=next(s for s in discover_abell(args.paths['abell'],bands=[band]))
    h,_,_=header_info(source.reference_fits)
    rh=tile_header(grid,SkyTile(**tile),h)
    reference=root/'references'/band/(job['name']+'_full.fits')
    if not reference.exists():
        with fits.open(source.reference_fits,memmap=True) as hd:
            values=reproject_tile(hd[image_hdu(hd)].data,WCS(h).celestial,rh)
        write_tile(reference,values,rh,source=source.reference_fits)
    from copy import copy
    aa=copy(args);aa.output_root=str(root)
    aa.zarr_output_root=str(Path(args.output_root)/'zarr'/'abell')
    aa.overwrite=True  # The outer receipt validates code and inputs for this runner.
    r=dict(tile,band=band,patch=job['name'],training_fits=str(Path(job['output'])/'training_half_4096.fits'),
        reference_fits=str(reference),original_training=str(source.image_fits),original_reference=str(source.reference_fits),
        grid_anchor=args.abell_anchor,parent_overlap=128)
    return build_parent(aa,r)


def run_job(args,row):
    start=time.monotonic();root=Path(args.output_root);receipt=root/'receipts'/(row['name']+'.json')
    # Signature tracks inputs/settings and all preprocessing code/assets, not just output existence.
    import hashlib
    digest=hashlib.sha256()
    for p in sorted(Path(__file__).parent.rglob('*.py'))+sorted((Path(__file__).parent/'assets').glob('*.json')):
        if 'tests' not in p.parts:digest.update(p.read_bytes())
    digest.update((Path(__file__).parent.parent/'preprocessing/utils/sam_input_scaling.py').read_bytes())
    paths=[]
    snr_metadata = None
    if row['kind']=='cosmos':
        paths=[row['source']['image_fits'],row['source']['quality_mask_npz'],row['background'],
               str(Path(row['source']['catalog_root'])/'COSMOSWeb_mastercatalog_v1.1.fits'),args.paths['cosmos']['gaia_fits']]
    elif row['kind']=='abell':
        job=row['job']
        paths=[job['source'],job['grid_reference'],str(Path(job['output'])/'background_mask.npz'),
               args.uncover_catalog if getattr(args,'use_uncover',False) else args.abell_catalog,args.abell_gaia]
    else:
        from .utils.image_level import _coadd_image_path,_refit_csv_path
        from .utils.inputs import _band_catalog_path
        paths=[row['source'],str(_coadd_image_path(Path(args.data_root),row['band'],args.tract,row['patch'])),
               str(_refit_csv_path(Path(args.refit_root),args.tract,row['band'],row['patch'])),
               str(_band_catalog_path(Path(args.data_root),row['band'],args.tract,row['patch'])),args.gaia_fits]
        snr_metadata = hsc_snr_job_metadata(args, row)
        paths.extend(snr_metadata['metadata_paths'])
        if getattr(args,'hsc_background_method','sextractor')=='lsst':
            from .utils.hsc_background import resolve_training_lsst_background
            bgpath,bgreceipt=resolve_training_lsst_background(args,row)
            paths.append(str(bgpath))
            if bgreceipt is not None:paths.append(str(bgreceipt))
        elif getattr(args,'hsc_background_method','sextractor')=='sextractor-precomputed':
            bgpath,bgreceipt=precomputed_hsc_background(args,row)
            paths.extend([str(bgpath),str(bgreceipt)])
        elif row['kind']=='hsc_noisy':
            paths.append(str(Path(args.background_root)/'hsc/noisy'/row['band']/row['patch']/Path(row['source']).stem/'background_mask.npz'))
    stamps=[dict(path=str(Path(p).resolve()),bytes=Path(p).stat().st_size,mtime_ns=Path(p).stat().st_mtime_ns) for p in paths if p]
    signature=dict(job=row,inputs=stamps,code=digest.hexdigest(),chunk_tiles=args.chunk_tiles,parent_packed_stamps=True,max_tiles=args.max_tiles,large_only=args.large_only,
        cross_boundary_only=args.cross_boundary_only,large_limit=args.large_limit,
        max_invalid_fraction=args.jwst_max_invalid_fraction,
        snr_thresholds=snr_policy_from_args(args,'hsc' if row['kind'].startswith('hsc') else row['kind']))
    from .image_processing import generation_scaling
    signature['scaling'] = generation_scaling(args)
    if row['kind'] in ('abell','cosmos'):
        from .utils.jwst_star_psf import star_policy
        signature['jwst_star_protection']=star_policy()
        signature['jwst_confidence']={name:getattr(args,name,None) for name in (
            'confidence_mode','confidence_config_path','confidence_fwhm_min',
            'confidence_fwhm_max','confidence_fwhm_pixels')}
    if row['kind']=='abell':
        from .abell_zarr import uncover_signature
        signature['uncover']=uncover_signature(args,row['job']['band'])
    if row['kind'] in ('hsc_half','hsc_noisy'):
        signature['hsc_snr'] = snr_metadata
        signature['hsc_background_method']=getattr(args,'hsc_background_method','sextractor')
        signature['hsc_half_lsst_background_source']=getattr(args,'hsc_half_lsst_background_source','training')
        signature['hsc_confidence']={name:getattr(args,name,None) for name in (
            'confidence_mode','confidence_config_path','confidence_fwhm_min',
            'confidence_fwhm_max','confidence_fwhm_pixels')}
    if receipt.exists() and not args.overwrite:
        previous=json.loads(receipt.read_text())
        if previous.get('signature')==signature and all(Path(p).exists() and Path(p+'_manifest.json').exists() for p in previous['result'].get('outputs',[])):
            return dict(name=row['name'],status='cached')
    print(f'[start] {row["name"]}',flush=True)
    result={'cosmos':cosmos_parent,'abell':abell_job,'hsc_half':hsc_job,'hsc_noisy':hsc_job}[row['kind']](args,row)
    if result.get('output'):result['outputs']=[result['output']]
    result.update(name=row['name'],seconds=time.monotonic()-start)
    receipt.parent.mkdir(parents=True,exist_ok=True)
    receipt.write_text(json.dumps(dict(signature=signature,result=result),indent=2))
    print(f'[done] {row["name"]} {result["seconds"]:.1f}s',flush=True);gc.collect()
    return result


def run(args):
    if args.tile_size!=512:raise ValueError('This training recipe requires 512-pixel stamps')
    root=Path(args.output_root);root.mkdir(parents=True,exist_ok=True)
    if (root/'DIAGNOSTIC_ONLY.json').exists():
        raise ValueError(f'Refusing to overwrite preserved diagnostic products: {root}')
    rows=plan(args)
    append=getattr(args,'append',False)
    inventory=rows
    if append and (root/'queue.json').exists():
        old=json.loads((root/'queue.json').read_text())
        inventory=list({**{r['name']:r for r in old},**{r['name']:r for r in rows}}.values())
    (root/'queue.json').write_text(json.dumps(inventory,indent=2))
    print(f'{len(rows)} jobs; kinds {sorted(set(r["kind"] for r in rows))}',flush=True)
    if args.plan_only:return 0
    results=[];failures=[]
    selected_names={r['name'] for r in rows}
    if append and (root/'summary.json').exists():
        old=json.loads((root/'summary.json').read_text())
        results=[r for r in old.get('results',[]) if r['name'] not in selected_names]
        failures=[r for r in old.get('failures',[]) if r['name'] not in selected_names]
    current_failures=0
    # Spawn + recycle isolates large arrays and FITS/Zarr caches after every parent.
    with ProcessPoolExecutor(max_workers=args.workers,max_tasks_per_child=1) as pool:
        fs={pool.submit(run_job,args,row):row for row in rows}
        for f in as_completed(fs):
            try:
                value=f.result()
                if append and value.get('status')=='cached':
                    # A cached marker alone loses output/sample counts from the
                    # combined inventory. Recover the complete existing receipt.
                    receipt=root/'receipts'/(value['name']+'.json')
                    value={**json.loads(receipt.read_text())['result'],'cache_reused':True}
                results.append(value)
            except Exception as exc:
                current_failures+=1
                failures.append(dict(name=fs[f]['name'],error=repr(exc)));traceback.print_exc()
            (root/'summary.json').write_text(json.dumps(dict(results=results,failures=failures),indent=2))
    return 1 if current_failures else 0
