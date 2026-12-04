import unittest
import numpy as np
from preprocessing.utils.reliable_body import component_metrics,assess_reliable_body


class MorphologyTests(unittest.TestCase):
    def test_fraction_boundary_and_eight_connectivity(self):
        mask=np.zeros((16,16),bool);mask[2:6,2:7]=1 #20
        mask[10,2:7]=1 #5: exactly 80 percent, 8-connected components
        d,m=component_metrics(mask)
        self.assertEqual(d['largest_area'],20);self.assertEqual(d['total_area'],25)
        self.assertEqual(d['largest_fraction'],.8)
        diag=np.eye(3,dtype=bool);self.assertEqual(component_metrics(diag)[0]['components'],1)

    def args(self):
        yy,xx=np.indices((81,81));rng=np.random.default_rng(22)
        signal=rng.normal(size=yy.shape)+25*np.exp(-((xx-40)**2+(yy-40)**2)/(2*2.5**2))
        fp=(xx-40)**2+(yy-40)**2<26**2
        return dict(signal=signal,sigma_ref=1.,footprint=fp,valid=np.ones(fp.shape,bool),
            origin_xy=(0,0),center_xy=(40,40),psf_fwhm=3.,
            dao_rows=[dict(x=40,y=40,score=20),dict(x=42,y=40,score=6)])

    def test_two_response_locations_same_brightness_maximum(self):
        d=assess_reliable_body(**self.args())
        self.assertTrue(d['passed'],d);self.assertEqual(d['reliable_body_count'],1)
        main=next(p for p in d['brightness_cores'] if p['main'])
        self.assertEqual(len(main['dao_candidates']),2)

    def test_resolved_neighbour_not_merged_by_connectivity(self):
        a=self.args();yy,xx=np.indices(a['signal'].shape)
        a['signal']+=15*np.exp(-((xx-52)**2+(yy-40)**2)/(2*2.**2))
        a['dao_rows'].append(dict(x=52,y=40,score=10))
        d=assess_reliable_body(**a)
        self.assertEqual(d['reliable_body_count'],2,d)
        self.assertIn('multiple_reliable_bodies',d['reasons'])

    def test_smooth_bridge_does_not_make_a_double_safe(self):
        a=self.args();yy,xx=np.indices(a['signal'].shape)
        a['signal']+=4*np.exp(-((xx-46)**2+(yy-40)**2)/(2*5**2))
        a['signal']+=18*np.exp(-((xx-53)**2+(yy-40)**2)/(2*2**2))
        a['dao_rows'].append(dict(x=53,y=40,score=9))
        self.assertIn('multiple_reliable_bodies',assess_reliable_body(**a)['reasons'])

    def test_faint_peripheral_response_not_a_reliable_body(self):
        a=self.args();a['dao_rows'].append(dict(x=56,y=45,score=3.1))
        self.assertTrue(assess_reliable_body(**a)['passed'])

    def test_area_16_fails_17_passes_without_cleanup(self):
        a=self.args();a['signal']=np.random.default_rng(2).normal(size=a['signal'].shape)
        a['signal'][38:42,38:42]=20.
        d=assess_reliable_body(**a);self.assertEqual(d['morphology']['largest_area'],16)
        self.assertIn('main_component_area_not_above_limit',d['reasons'])
        a['signal'][42,40]=20.;d=assess_reliable_body(**a)
        self.assertEqual(d['morphology']['largest_area'],17)
        self.assertNotIn('main_component_area_not_above_limit',d['reasons'])

    def test_exactly_80_percent_passes_fraction_gate(self):
        a=self.args();a['signal']=np.clip(np.random.default_rng(2).normal(size=a['signal'].shape),-2.5,2.5)
        a['signal'][38:42,38:43]=20. #20 main pixels
        a['signal'][52,40:45]=4. #5 disconnected pixels
        d=assess_reliable_body(**a)
        self.assertEqual(d['morphology']['largest_fraction'],.8)
        self.assertNotIn('main_component_fraction_below_limit',d['reasons'])

    def test_unconnected_support_has_serializable_saddles(self):
        import json
        a=self.args();yy,xx=np.indices(a['signal'].shape)
        a['signal']+=15*np.exp(-((xx-58)**2+(yy-40)**2)/(2*2.**2))
        a['footprint']=((xx-40)**2+(yy-40)**2<7**2)|((xx-58)**2+(yy-40)**2<6**2)
        a['dao_rows'].append(dict(x=58,y=40,score=10))
        d=assess_reliable_body(**a);json.dumps(d,allow_nan=False)
        self.assertEqual(d['reliable_body_count'],2)

    def test_fragment_fraction_below_80_fails(self):
        a=self.args();a['signal']=np.random.default_rng(2).normal(size=a['signal'].shape)
        a['signal'][38:43,38:43]=20.
        a['signal'][52:55,40:43]=8.
        d=assess_reliable_body(**a)
        self.assertLess(d['morphology']['largest_fraction'],.8)
        self.assertIn('main_component_fraction_below_limit',d['reasons'])

    def test_largest_component_elsewhere_is_not_the_prompt(self):
        a=self.args();a['signal']=np.random.default_rng(2).normal(size=a['signal'].shape)
        a['signal'][38:42,38:42]=20.;a['signal'][48:55,48:55]=20.
        self.assertIn('largest_component_not_at_prompt',assess_reliable_body(**a)['reasons'])

    def test_missing_sky_noise_is_not_silently_accepted(self):
        a=self.args();a['blank_mask']=np.zeros_like(a['valid'])
        self.assertIn('body_noise_untrusted',assess_reliable_body(**a)['reasons'])

    def test_global_coordinate_translation(self):
        a=self.args();d=assess_reliable_body(**a)
        a['origin_xy']=(100,200);a['center_xy']=(140,240)
        a['dao_rows']=[dict(r,x=r['x']+100,y=r['y']+200) for r in a['dao_rows']]
        g=assess_reliable_body(**a)
        self.assertEqual(d['reliable_body_count'],g['reliable_body_count'])
        self.assertEqual(g['brightness_cores'][0]['x']-d['brightness_cores'][0]['x'],100)


if __name__=='__main__':unittest.main()
