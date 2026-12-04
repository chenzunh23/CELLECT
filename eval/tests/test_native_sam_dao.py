"""Fixed DAO integration: editable scales, real context, cache and prompt geometry."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from astropy.io import fits
from eval.hsctiles import serve_native_sam_browser as lab
from eval.hsctiles import dao_detection as dao


def science():
    rng=np.random.default_rng(27)
    raw=rng.normal(0,1,(640,640)).astype(np.float32)
    yy,xx=np.mgrid[:640,:640]
    # One source straddles the 512px core edge but is fully present in context.
    for x,y,s in [(64.35,170.2,.8),(240.3,340.25,2.)]:
        raw+=30*np.exp(-((xx-x)**2+(yy-y)**2)/(2*s*s)).astype(np.float32)
    return raw,np.ones(raw.shape,bool)


class DAOConfigTests(unittest.TestCase):
    def test_defaults_single_scale_and_canonical_multiscale(self):
        cfg=lab.validate_config({'detection':{'method':'dao'}})
        self.assertEqual(cfg['detection']['threshold'],4.)
        self.assertEqual(cfg['dao'],dao.DEFAULT_CONFIG)
        single=lab.validate_config({'detection':{'method':'dao','threshold':5.5},
            'dao':{'scales':[{'size':11,'sigma':2.}]}})
        self.assertEqual(len(single['dao']['scales']),1)
        scales=[dict(size=21,sigma=4.),dict(size=5,sigma=.8),dict(size=11,sigma=2.)]
        self.assertEqual([r['size'] for r in dao.validate({'scales':scales})['scales']],[5,11,21])

    def test_invalid_scale_lists_sizes_sigmas_and_thresholds_rejected(self):
        invalid=[[],[dict(size=4,sigma=.8)],[dict(size=65,sigma=2.)],
            [dict(size=5.5,sigma=.8)],[dict(size=5,sigma=float('nan'))],
            [dict(size=5,sigma=0.)],[dict(size=5,sigma=.8)]*2,
            [dict(size=3+2*i,sigma=1.) for i in range(9)]]
        for scales in invalid:
            with self.subTest(scales=scales),self.assertRaises(ValueError):dao.validate({'scales':scales})
        with self.assertRaises(ValueError):lab.validate_config({'detection':{'method':'dao','threshold':0}})
        with self.assertRaises(ValueError):dao.validate({'merge_radius':0})
        with self.assertRaises(ValueError):lab.validate_config({'detection':{'method':'dao'},'sam':{'raw_mask_source':'segmentation'}})

    def test_only_active_dao_parameters_split_experiments(self):
        cfg=lab.validate_config({'detection':{'method':'dao'}});identity={'model':'test'}
        key=lab.experiment_signature(cfg,identity)
        for section,change in [('dao',{'scales':[dict(size=5,sigma=.8)]}),
                               ('dao',{'merge_radius':2.}),('detection',{'threshold':3.})]:
            changed=copy.deepcopy(cfg);changed[section].update(change)
            self.assertNotEqual(key,lab.experiment_signature(changed,identity))
        changed=copy.deepcopy(cfg);changed['display']['background']='log';changed['sextractor']['BACK_SIZE']=16
        changed['detection']['nms_radius']=7
        self.assertEqual(key,lab.experiment_signature(changed,identity))
        cfg=lab.validate_config({});key=lab.experiment_signature(cfg,identity)
        cfg['dao']['scales']=[dict(size=21,sigma=4.)]
        self.assertEqual(key,lab.experiment_signature(cfg,identity))


class DAODetectionTests(unittest.TestCase):
    def test_real_context_preserves_edge_source_float_center_and_seed_identity(self):
        raw,valid=science();arrays,_=dao.prepare(raw,valid)
        rows,info=dao.detect(arrays,dao.DEFAULT_CONFIG,4.)
        for x,y in [(.35,106.2),(176.3,276.25)]:
            row=min(rows,key=lambda r:np.hypot(r['x']-x,r['y']-y))
            self.assertLess(np.hypot(row['x']-x,row['y']-y),1.)
            self.assertFalse(row['measured_kron'])
            self.assertEqual(row['major'],row['kernel_size']/2.)
            self.assertNotEqual(row['x'],round(row['x']))
        self.assertEqual(len(info['calibration']),2)
        self.assertFalse(info['psf_input']);self.assertFalse(info['positive_mean_gate'])
        self.assertTrue(all(0<=r['x']<512 and 0<=r['y']<512 for r in rows))

    def test_server_reuses_preparation_but_threshold_and_scales_have_separate_catalogs(self):
        raw,valid=science();context=dict(raw=raw,valid=valid,core_origin=(64,64),core_shape=(512,512))
        with tempfile.TemporaryDirectory() as tmp:
            state=lab.ExperimentState.__new__(lab.ExperimentState);state.cache=Path(tmp)/'cache';state.cache.mkdir()
            state.data=SimpleNamespace(read_dao_context=lambda *a:context)
            state.args=SimpleNamespace(confidence_checkpoint=Path('/does/not/exist'),heatmap_checkpoint=Path('/also/missing'))
            data=dict(raw=raw[64:576,64:576],valid=valid[64:576,64:576])
            cfg=lab.validate_config({'detection':{'method':'dao'}})
            outputs=[]
            with patch.object(dao,'prepare',wraps=dao.prepare) as prep,\
                 patch.object(lab,'load_cellect_model',side_effect=AssertionError('DAO must not load a checkpoint')):
                for i,change in enumerate([{}, {'detection':{'threshold':3.}},
                    {'dao':{'scales':[dict(size=5,sigma=.8),dict(size=11,sigma=2.),dict(size=21,sigma=4.)]}}, {}]):
                    settings=lab.validate_config(change,cfg);folder=Path(tmp)/str(i);folder.mkdir()
                    rows,seg,info=state.proposal(data,settings,folder)
                    self.assertIsNone(seg);outputs.append(info['cache'])
                    self.assertEqual(json.loads((folder/'proposals.json').read_text())['rows'],rows)
                self.assertEqual(prep.call_count,1)
            self.assertEqual(outputs[0],outputs[3]);self.assertEqual(len(set(outputs)),3)

    def test_dao_group_creation_needs_no_detection_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint=Path(tmp)/'native.pth';checkpoint.write_bytes(b'metadata only')
            args=SimpleNamespace(output=Path(tmp)/'runs',device='cpu',mask_chunk_size=1,sam_model_type='vit_b',
                sam_checkpoint=checkpoint,dataset='jwst_abell',tract='default',
                confidence_checkpoint=Path('/missing/confidence'),heatmap_checkpoint=Path('/missing/heatmap'),
                sextractor=Path('/missing/sextractor'))
            state=lab.ExperimentState(args)
            try:
                first=state.create({'detection':{'method':'dao'}},execute=False)
                second=state.create({'detection':{'method':'dao'},'display':{'background':'log'}},execute=False)
                third=state.create({'detection':{'method':'dao'},'dao':{'scales':[dict(size=5,sigma=.8)]}},execute=False)
                self.assertEqual(first['run_id'],second['run_id']);self.assertNotEqual(first['run_id'],third['run_id'])
                self.assertEqual(first['model_identity']['detection']['method'],'dao')
                self.assertFalse(first['model_identity']['detection']['psf_input'])
                self.assertEqual(len(first['config']['dao']['scales']),2)
            finally:state.pool.shutdown()

    def test_context_read_matches_core_and_rejects_wrong_science(self):
        raw,valid=science();core=raw[64:576,64:576]
        import threading
        source=lab.DataSource.__new__(lab.DataSource);source.lock=threading.RLock()
        access=SimpleNamespace(read_window=lambda *a:(raw,valid,None))
        source.state=lambda *a:SimpleNamespace(access=access)
        data=dict(raw=core,valid=valid[64:576,64:576],ref=SimpleNamespace(
            band='F115W',patch='x+01_y+00',x0=0,y0=0,width=512,height=512))
        selection=dict(dataset='jwst_abell',tract='default')
        context=source.read_dao_context(selection,data)
        np.testing.assert_array_equal(context['raw'][64:576,64:576],core)
        with self.assertRaisesRegex(ValueError,'differs'):
            source.read_dao_context(selection,{**data,'raw':core+1})


if __name__=='__main__':unittest.main()
