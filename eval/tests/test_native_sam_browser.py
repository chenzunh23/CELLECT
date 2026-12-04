"""Independent native SAM prompts, geometry, selection and run provenance."""
import copy
import json
import tempfile
import unittest
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from astropy.io import fits
from PIL import Image

import numpy as np
import torch

from eval.hsctiles import serve_native_sam_browser as lab
from eval.hsctiles import sextractor_detection as sex


class ConfigurationTests(unittest.TestCase):
    def test_defaults_are_official_vit_b_and_independent_fusion_detectors(self):
        cfg=lab.validate_config({})
        self.assertEqual(cfg['sam']['model_type'],'vit_b')
        self.assertTrue(cfg['sam']['checkpoint'].endswith('sam_vit_b_01ec64.pth'))
        self.assertEqual(cfg['detection']['threshold'],2.)
        self.assertEqual(cfg['sam']['raw_mask_source'],'kron')

    def test_sub_ordinal_threshold_and_low_heatmap_are_accepted(self):
        self.assertEqual(lab.validate_config({'detection':{'threshold':.7}})['detection']['threshold'],.7)
        self.assertEqual(lab.validate_config({'detection':{'method':'heatmap','threshold':.05}})['detection']['threshold'],.05)
        with self.assertRaises(ValueError):lab.validate_config({'detection':{'method':'heatmap','threshold':2}})

    def test_online_model_type_selects_matching_official_weights(self):
        for kind in ['vit_b','vit_l','vit_h']:
            cfg=lab.validate_config({'sam':{'model_type':kind}})
            self.assertEqual(cfg['sam']['checkpoint'],lab.NATIVE_CHECKPOINTS[kind])
            self.assertEqual(cfg['sam']['input_format'],'float')
            self.assertEqual(cfg['sam']['normalization'],'training')
        explicit='/tmp/custom_official_vit_l.pth'
        self.assertEqual(lab.validate_config({'sam':{'model_type':'vit_l','checkpoint':explicit}})['sam']['checkpoint'],explicit)

    def test_checkpoint_raw_mask_is_kron_only(self):
        for method in ['confidence','heatmap']:
            with self.assertRaises(ValueError):lab.validate_config({'detection':{'method':method,'threshold':.5},'sam':{'raw_mask_source':'segmentation'}})
        self.assertEqual(lab.validate_config({'detection':{'method':'sextractor'},'sam':{'raw_mask_source':'segmentation'}})['sam']['raw_mask_source'],'segmentation')

    def test_nan_negative_fractional_values_rejected(self):
        for change in [{'mask_filter':{'stability':float('nan')}}, {'mask_filter':{'min_area':-1}},
                       {'detection':{'top_k':2.5}}, {'selection':{'patch':'../../etc'}}]:
            with self.assertRaises(ValueError):lab.validate_config(change)

    def test_presets_keep_previous_noise_and_deblend_strategies(self):
        self.assertEqual(sex.PRESETS['normal']['DEBLEND_MINCONT'],.005)
        self.assertEqual(sex.PRESETS['normal']['BACK_SIZE'],64)
        self.assertEqual(sex.PRESETS['improved']['rms_method'],'difference')
        self.assertEqual(sex.PRESETS['improved']['CLEAN'],'N')
        cfg=lab.validate_config({'detection':{'method':'sextractor'},'sextractor':sex.PRESETS['improved']})
        self.assertEqual(cfg['detection']['threshold'],2.5)

    def test_import_native_sex_does_not_inherit_output_paths(self):
        cfg=sex.load_config('DETECT_THRESH 2.5\nDEBLEND_NTHRESH 64\nCLEAN N\nCATALOG_NAME /tmp/other.cat\n')
        self.assertEqual(cfg['DETECT_THRESH'],2.5)
        self.assertNotIn('CATALOG_NAME',cfg)
        self.assertIn('CATALOG_NAME',cfg['_ignored_import_keys'])

    def test_json_and_native_sex_loading_and_unknown_config(self):
        self.assertEqual(sex.load_config(json.dumps(sex.PRESETS['improved'])),sex.PRESETS['improved'])
        with self.assertRaises(ValueError):sex.validate({'DEBLEND_NTHRESH':128})
        with self.assertRaises(ValueError):sex.validate({'DETECT_THRESH':float('inf')})

    def test_all_shared_scaling_modes_and_invalid_limits(self):
        for mode in lab.VIEW_MODES:
            self.assertEqual(lab.validate_config({'display':{'background':mode}})['display']['background'],mode)
        for update in [dict(scale_low_pct=99,scale_high_pct=90),dict(smooth_radius=1.5),
                       dict(scale_low_value=2,scale_high_value=1)]:
            with self.assertRaises(ValueError):lab.validate_config({'display':update})


class GeometryTests(unittest.TestCase):
    def setUp(self):self.row=dict(id=3,x=10.25,y=13.75,major=4.1,minor=2.2,theta=.4,score=1.)

    def test_bbox_keeps_floating_native_centers_and_rotated_extents(self):
        box=lab.prompt_box(self.row,(40,50))
        self.assertAlmostEqual(float((box[0]+box[2])/2),self.row['x'],5)
        self.assertAlmostEqual(float((box[1]+box[3])/2),self.row['y'],5)
        self.assertNotEqual(float(box[0]),round(float(box[0])))

    def test_kron_mask_is_centered_and_oriented_in_native_lower_origin(self):
        mask=lab.raw_prompt(self.row,(40,50),dict(raw_mask_source='kron',box_scale=1.))
        yy,xx=np.mgrid[:40,:50]
        self.assertLess(abs(float(xx[mask].mean())-self.row['x']),.5)
        self.assertLess(abs(float(yy[mask].mean())-self.row['y']),.5)
        self.assertFalse(mask[30,10])

    def test_segmentation_uses_source_id_not_ellipse_or_row_index(self):
        seg=np.zeros((40,50),np.int32);seg[8:12,9:10]=3;seg[30:34,30:34]=1
        mask=lab.raw_prompt(self.row,seg.shape,dict(raw_mask_source='segmentation'),seg)
        np.testing.assert_array_equal(mask,seg==3)
        with self.assertRaises(ValueError):lab.raw_prompt(self.row,seg.shape,dict(raw_mask_source='segmentation'),None)

    def test_mask_prompt_has_official_resize_pad_256_geometry(self):
        predictor=SimpleNamespace(input_size=(1024,1024),model=SimpleNamespace(image_encoder=SimpleNamespace(img_size=1024),
            prompt_encoder=SimpleNamespace(mask_input_size=(256,256))))
        mask=np.zeros((512,512),bool);mask[98:106,198:206]=True
        encoded=lab.encode_mask_prompt(mask,predictor,torch.device('cpu'),8.)
        self.assertEqual(tuple(encoded.shape),(1,1,256,256))
        y,x=np.nonzero(encoded.numpy()[0,0]>0)
        self.assertLess(abs(x.mean()*2-201.5),1.1)
        self.assertLess(abs(y.mean()*2-101.5),1.1)


class FilteringTests(unittest.TestCase):
    def test_mask_ratios_have_explicit_different_denominators(self):
        stats=dict(pred_iou=.9,stability=.95,area=200,area_ratio_image=.02,area_ratio_prompt=2.)
        cfg=dict(pred_iou=.8,stability=.9,min_area=5,max_area_ratio=.8,area_ratio_reference='valid_image')
        self.assertTrue(lab.mask_keep(stats,cfg)[0])
        cfg['area_ratio_reference']='prompt_kron'
        self.assertEqual(lab.mask_keep(stats,cfg),(False,['max_area_ratio']))

    def test_filters_record_all_reasons_and_keep_detection_independent(self):
        stats=dict(pred_iou=.7,stability=.5,area=3,area_ratio_image=.02,area_ratio_prompt=.1)
        keep,reasons=lab.mask_keep(stats,lab.DEFAULT_CONFIG['mask_filter'])
        self.assertFalse(keep);self.assertEqual(reasons,['pred_iou','stability','area'])

    def test_detection_topk_area_and_flags(self):
        cfg=copy.deepcopy(lab.DEFAULT_CONFIG['detection']);cfg.update(top_k=1,reject_flags=4)
        rows=[dict(x=10.,y=10.,major=2.,minor=2.,score=s,flags=f) for s,f in [(1.,0),(5.,4),(2.,0)]]
        self.assertEqual(lab.detection_filter(rows,cfg)[0]['score'],2.)

    def test_no_boxes_in_colored_mask_overlay_and_centers_align(self):
        background=np.zeros((20,20,3),np.uint8);mask=np.zeros((1,20,20),bool);mask[0,2:5,6:9]=True
        cfg=copy.deepcopy(lab.DEFAULT_CONFIG);cfg['display']['show_centers']=False
        image=lab.draw_masks(background,mask,[0],[],cfg)
        self.assertTrue(image[20-1-3,7].any());self.assertFalse(image[3,7].any())

    def test_counts_include_selected_generated_and_all_candidates(self):
        counts=lab.aggregate_counts([dict(detections=4,masks=1,mask_generated=4,mask_nonempty=3,
            mask_candidates=12,mask_rejected=3)])
        self.assertEqual(counts,dict(detections=4,masks_kept=1,masks_generated=4,masks_nonempty=3,
            candidate_masks=12,masks_rejected=3))


class ScalingTests(unittest.TestCase):
    def test_default_sam_input_is_exact_float_training_rgb_without_quantization(self):
        scaled=np.array([[[.1234567,-4.876543]],[[1.2345678,-.333333]],[[3.456789,4.987654]]],np.float32)
        data=dict(scaled=scaled,valid=np.ones((1,2),bool))
        image=lab.sam_image(data,lab.DEFAULT_CONFIG)
        self.assertEqual(image.dtype,np.float32)
        np.testing.assert_array_equal(image,scaled.transpose(1,2,0))
        quantized=np.rint((image+5.)/10.*255.)/255.*10.-5.
        self.assertGreater(float(np.max(abs(image-quantized))),.001)
        data['valid'][0,1]=False  # Training repair values are not zeroed a second time.
        np.testing.assert_array_equal(lab.sam_image(data,lab.DEFAULT_CONFIG),scaled.transpose(1,2,0))

    def test_float_training_encoder_bypasses_original_rgb_preprocess(self):
        captured={}
        class Encoder:
            img_size=2
            def __call__(self,x):captured['input']=x.clone();return x
        class Predictor:
            device=torch.device('cpu')
            model=SimpleNamespace(image_encoder=Encoder())
            transform=SimpleNamespace(get_preprocess_shape=lambda h,w,size:(h,w))
            def reset_image(self):self.is_image_set=False
            def set_torch_image(self,*args):raise AssertionError('Original RGB preprocess must not run')
        predictor=Predictor()
        image=np.array([[[.12345,1.2345,3.4567],[4.9876,-2.4321,-.8765]],
                        [[0.,.25,-.25],[1.,2.,3.]]],np.float32)
        lab.set_float_sam_image(predictor,image,'training')
        np.testing.assert_array_equal(captured['input'].numpy()[0],image.transpose(2,0,1))
        self.assertTrue(predictor.is_image_set)
        self.assertEqual(predictor.original_size,(2,2))

    def test_display_modes_are_exactly_the_existing_cellect_renderer(self):
        raw=np.random.default_rng(8).normal(size=(32,32)).astype(np.float32);raw[12,8]=20
        data=dict(raw=raw,valid=np.ones_like(raw,bool),scaled=np.stack([raw]*3),rgb=np.zeros((32,32,3),np.uint8))
        for mode in ['zscale','zmax','asinh','log','lupton','anscombe','square']:
            display={**lab.DEFAULT_CONFIG['display'],'background':mode,'scale_custom':True,
                'scale_high_pct':99.5,'smooth_mode':'gaussian','invert_background':True}
            actual=lab.view_rgb(data,display)
            expected=np.flipud(lab._display_input_uint8(raw,display_scaling=mode,
                **{k:display[k] for k in ['scale_custom','scale_low_pct','scale_high_pct',
                    'scale_low_value','scale_high_value','smooth_mode','smooth_sigma','smooth_radius','invert_background']}))
            np.testing.assert_array_equal(actual,expected)

    def test_all_input_channels_and_sam_view_use_shared_scaling(self):
        raw=np.arange(256,dtype=np.float32).reshape(16,16)/30-4
        data=dict(raw=raw,valid=np.ones_like(raw,bool),scaled=np.stack([raw,raw*.5,raw*.1]),rgb=np.zeros((16,16,3),np.uint8))
        for i,mode in enumerate(['input_zscore','input_log','input_lupton']):
            display={**lab.DEFAULT_CONFIG['display'],'background':mode}
            expected=np.flipud(lab._input_display_uint8(np.repeat(data['scaled'][i:i+1],3,axis=0),
                scaling='zscore',clip_threshold=5.,smooth_mode='none',smooth_sigma=1.,smooth_radius=2,invert_background=False))
            np.testing.assert_array_equal(lab.view_rgb(data,display),expected)
        cfg=copy.deepcopy(lab.DEFAULT_CONFIG);cfg['sam']['image']='view'
        image=lab.sam_image(data,cfg)
        self.assertEqual(image.dtype,np.float32)
        self.assertTrue(np.max(np.abs(np.uint8(np.rint(np.clip((image+5)/10,0,1)*255)).astype(float)-lab.view_rgb(data,cfg['display']).astype(float)))<=1)


class CandidateTests(unittest.TestCase):
    def test_switching_b_l_h_reloads_frozen_weights_and_discards_embeddings(self):
        native=lab.NativeSAM('cpu');loaded=[]
        class Model:
            def load_state_dict(self,weights,strict):self.strict=strict
            def eval(self):return self
            def requires_grad_(self,value):self.grad=value;return self
            def to(self,device):self.device=device;return self
        for kind in ['vit_b','vit_l','vit_h','vit_b']:
            config=lab.validate_config({'sam':{'model_type':kind}})['sam']
            model=Model()
            with patch.object(lab.torch,'load',return_value={'image_encoder.patch_embed.proj.weight':torch.empty(lab.SAM_ENCODER_WIDTHS[kind],3,1,1)}),\
                 patch.dict(lab.sam_model_registry,{kind:lambda checkpoint:model}),\
                 patch.object(lab,'SamPredictor',side_effect=lambda m:SimpleNamespace(model=m)):
                native.embedding_key='old-image'
                predictor=native.load(config)
            self.assertIs(predictor.model,model)
            self.assertTrue(model.strict);self.assertFalse(model.grad)
            self.assertIsNone(native.embedding_key);self.assertIsNone(native.loading_model)
            self.assertEqual(native.identity[0],kind)
            loaded.append(predictor)
        self.assertEqual(len({id(p) for p in loaded}),4)

    def test_wrong_checkpoint_architecture_is_rejected_before_building_model(self):
        config=lab.validate_config({'sam':{'model_type':'vit_h'}})['sam']
        native=lab.NativeSAM('cpu')
        with patch.object(lab.torch,'load',return_value={'image_encoder.patch_embed.proj.weight':torch.empty(768,3,1,1)}),\
             patch.dict(lab.sam_model_registry,{'vit_h':lambda **kwargs: self.fail('Must reject incompatible weights first')}):
            with self.assertRaisesRegex(ValueError,'ViT-H requires encoder width1280'.replace('width1280','width 1280')):
                native.load(config)
        self.assertIsNone(native.identity);self.assertIsNone(native.predictor)
    def test_all_three_real_candidate_masks_metrics_and_float_prompt_are_preserved(self):
        class Predictor:
            def __init__(self):self.transform=SimpleNamespace(apply_coords=lambda x,shape:x)
            def set_image(self,image):pass
            def predict_torch(self,points,labels,**kwargs):
                self.points=points
                logits=torch.full((len(points),3,8,8),-4.)
                logits[:,0,1:3,1:3]=4.;logits[:,1,1:5,1:5]=4.;logits[:,2,2:4,2:6]=4.
                return logits,torch.tensor([[.2,.9,.4]]*len(points)),logits
        predictor=Predictor();model=lab.NativeSAM('cpu',2)
        row=dict(id=1,x=3.125,y=4.75,major=2.,minor=1.,theta=0.)
        data=dict(raw=np.zeros((8,8),np.float32),rgb=np.zeros((8,8,3),np.uint8),valid=np.ones((8,8),bool))
        with patch.object(model,'load',return_value=predictor):
            selected,stats,low,packed=model.decode(data,[row],{**lab.DEFAULT_CONFIG['sam'],'input_format':'legacy_uint8','normalization':'native_rgb'})
        self.assertEqual(packed.shape,(1,3,8))
        masks=np.unpackbits(packed,axis=2,count=64).reshape(1,3,8,8)
        self.assertEqual(stats[0]['candidate_areas'],[4,16,8])
        self.assertEqual(stats[0]['selected_candidate'],1)
        self.assertEqual(stats[0]['candidate_stability'],[1.,1.,1.])
        np.testing.assert_array_equal(selected[0],masks[0,1])
        self.assertAlmostEqual(float(predictor.points[0,0,0]),3.125)


class PersistenceTests(unittest.TestCase):
    def test_browsing_and_repeated_runs_share_group_and_record_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),device='cpu',mask_chunk_size=2,sam_model_type='vit_b',
                sam_checkpoint=Path(lab.NATIVE_CHECKPOINTS['vit_b']),dataset='jwst_abell',tract='default',
                confidence_checkpoint=Path(lab.DEFAULT_CONFIDENCE),heatmap_checkpoint=Path(lab.DEFAULT_HEATMAP),sextractor=Path('/usr/bin/source-extractor'))
            state=lab.ExperimentState(args)
            with patch.object(state.pool,'submit') as submit:
                first=state.create({},execute=True)
                second=state.create({},execute=True)
                third=state.create({'mask_filter':{'pred_iou':.95}},execute=False,parent=first['run_id'])
            self.assertEqual(submit.call_count,2)
            self.assertEqual(len({first['run_id'],second['run_id'],third['run_id']}),1)
            history=[json.loads(line) for line in (Path(first['directory'])/'config_history.jsonl').read_text().splitlines()]
            self.assertEqual([h['revision'] for h in history],[1,2,3])
            self.assertEqual(len(state.runs),1)
            self.assertEqual(Path(first['directory']).relative_to(tmp).parts[:2],
                (time.strftime('%Y-%m'),time.strftime('%Y-%m-%d')))
            self.assertEqual(first['config']['mask_filter']['pred_iou'],.8)
            self.assertEqual(third['config']['mask_filter']['pred_iou'],.95)
            state.pool.shutdown()

    def test_experiment_identity_changes_only_for_detection_prompt_or_weights(self):
        base=copy.deepcopy(lab.DEFAULT_CONFIG);identity={'native':'official','detector':'epoch21'}
        key=lab.experiment_signature(base,identity)
        for section,update in [('display',{'background':'log'}),('selection',{'bands':['F444W']}),
            ('selection',{'patch':'x+00_y+00','tiles':['x000_y000']}),('mask_filter',{'pred_iou':.95})]:
            cfg=copy.deepcopy(base);cfg[section].update(update)
            self.assertEqual(lab.experiment_signature(cfg,identity),key)
        for section,update in [('detection',{'threshold':.7}),('sam',{'prompt_mode':'bbox'}),
            ('detection',{'method':'heatmap'})]:
            cfg=copy.deepcopy(base);cfg[section].update(update)
            self.assertNotEqual(lab.experiment_signature(cfg,identity),key)
        sex_cfg=copy.deepcopy(base);sex_cfg['detection']['method']='sextractor'
        sex_key=lab.experiment_signature(sex_cfg,identity)
        sex_cfg['sextractor']['DEBLEND_MINCONT']=.001
        self.assertNotEqual(lab.experiment_signature(sex_cfg,identity),sex_key)
        # Dormant SExtractor editor fields do not split a checkpoint experiment.
        base['sextractor']['DETECT_THRESH']=4.
        self.assertEqual(lab.experiment_signature(base,identity),key)

    def test_segmentation_model_changes_have_separate_reusable_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),device='cpu',mask_chunk_size=2,sam_model_type='vit_b',
                sam_checkpoint=Path(lab.NATIVE_CHECKPOINTS['vit_b']),dataset='jwst_abell',tract='default',
                confidence_checkpoint=Path(lab.DEFAULT_CONFIDENCE),heatmap_checkpoint=Path(lab.DEFAULT_HEATMAP),sextractor=Path('/usr/bin/source-extractor'))
            state=lab.ExperimentState(args)
            runs=[state.create({'sam':{'model_type':kind}},execute=False) for kind in ['vit_b','vit_l','vit_h']]
            self.assertEqual(len({r['directory'] for r in runs}),3)
            for kind,run in zip(['vit_b','vit_l','vit_h'],runs):
                self.assertIn('_'+kind+'_',run['run_id'])
                self.assertEqual(state.create({'sam':{'model_type':kind},'display':{'background':'log'}},execute=False)['run_id'],run['run_id'])
            state.pool.shutdown()

    def test_recover_old_flat_and_new_dated_runs_without_moving_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),device='cpu',mask_chunk_size=2,sam_model_type='vit_b',
                sam_checkpoint=Path(lab.NATIVE_CHECKPOINTS['vit_b']),dataset='jwst_abell',tract='default',
                confidence_checkpoint=Path(lab.DEFAULT_CONFIDENCE),heatmap_checkpoint=Path(lab.DEFAULT_HEATMAP),sextractor=Path('/usr/bin/source-extractor'))
            state=lab.ExperimentState(args)
            first=state.create({},execute=False);dated=Path(first['directory'])
            legacy=Path(tmp)/'run_20000101_000000_legacy';legacy.mkdir()
            payload=copy.deepcopy(first);payload['run_id']=legacy.name
            lab.dump(legacy/'manifest.json',payload)
            state.pool.shutdown();new=lab.ExperimentState(args)
            self.assertEqual(new.run_path(first['run_id']),dated)
            self.assertEqual(new.run_path(legacy.name),legacy)
            self.assertEqual(new.manifest(first['run_id'])['counts']['masks_kept'],0)
            reopened=new.create({'selection':{'bands':['F444W']}},execute=False)
            self.assertEqual(reopened['run_id'],first['run_id'])
            new.pool.shutdown()

    def test_queued_jobs_capture_their_own_band_and_view_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),device='cpu',mask_chunk_size=2,sam_model_type='vit_b',
                sam_checkpoint=Path(lab.NATIVE_CHECKPOINTS['vit_b']),dataset='jwst_abell',tract='default',
                confidence_checkpoint=Path(lab.DEFAULT_CONFIDENCE),heatmap_checkpoint=Path(lab.DEFAULT_HEATMAP),sextractor=Path('/usr/bin/source-extractor'))
            state=lab.ExperimentState(args)
            with patch.object(state.pool,'submit') as submit:
                first=state.create({},execute=True)
                second=state.create({'selection':{'bands':['F444W']},'display':{'background':'log'}},execute=True)
            self.assertEqual(first['run_id'],second['run_id'])
            self.assertEqual(submit.call_args_list[0].args[2]['selection']['bands'],['F115W'])
            self.assertEqual(submit.call_args_list[0].args[2]['display']['background'],'zscale')
            self.assertEqual(submit.call_args_list[1].args[2]['selection']['bands'],['F444W'])
            self.assertEqual(submit.call_args_list[1].args[2]['display']['background'],'log')
            state.pool.shutdown()

    def test_source_detail_uses_all_saved_candidates_and_shared_native_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=SimpleNamespace(output=Path(tmp),device='cpu',mask_chunk_size=2,sam_model_type='vit_b',
                sam_checkpoint=Path(lab.NATIVE_CHECKPOINTS['vit_b']),dataset='jwst_abell',tract='default',
                confidence_checkpoint=Path(lab.DEFAULT_CONFIDENCE),heatmap_checkpoint=Path(lab.DEFAULT_HEATMAP),sextractor=Path('/usr/bin/source-extractor'))
            state=lab.ExperimentState(args);run=state.create({},execute=False)
            relative='jwst_abell/x+01_y+00/F115W/x004_y004';folder=Path(run['directory'])/relative;folder.mkdir(parents=True)
            raw=np.arange(512*512,dtype=np.float32).reshape(512,512)
            fits.writeto(folder/'science.fits',raw);fits.writeto(folder/'valid.fits',np.ones((512,512),np.uint8))
            np.savez_compressed(folder/'scaled_input.npz',scaled=np.zeros((3,512,512),np.float32))
            Image.fromarray(np.zeros((512,512,3),np.uint8)).save(folder/'sam_input_rgb.png')
            np.savez_compressed(folder/'sam_input_float.npz',image=np.zeros((512,512,3),np.float32))
            source=dict(id=7,x=91.25,y=81.75,major=5.,minor=3.,theta=.4,score=2.5,pred_iou=.95,stability=1.,
                area=9,mask_kept=True,reject_reasons='',candidate_pred_iou=[.4,.95,.6],candidate_stability=[1.,1.,1.],
                selected_candidate=1,prompt_kron_area=47.1)
            lab.dump(folder/'sources.json',[source])
            masks=np.zeros((1,3,512,512),bool)
            masks[0,0,80:82,90:92]=True;masks[0,1,80:83,90:93]=True;masks[0,2,80:84,90:94]=True
            np.savez_compressed(folder/'candidates.npz',packed=np.packbits(masks.reshape(1,3,-1),axis=2))
            state.update(run['run_id'],results=[dict(directory=str(folder),band='F115W',tile='x004_y004',detections=1,masks=1)],status='complete')
            with patch.object(state.native,'decode',side_effect=AssertionError('Must use saved candidates')):
                result=state.source_detail(run['run_id'],relative,0,64)
            self.assertEqual(len(result['panels']),6)
            self.assertEqual([c['area'] for c in result['candidates']],[4,9,16])
            self.assertTrue(result['candidates'][1]['selected'])
            self.assertFalse(result['panels'][1]['available'])
            for panel in result['panels']:
                with Image.open(Path(run['directory'])/panel['path']) as image:self.assertEqual(image.size,(64,64))
            with self.assertRaises(ValueError):state.source_detail(run['run_id'],'../../outside',0)
            state.pool.shutdown()


if __name__=='__main__':unittest.main()
