import unittest
import numpy as np
from astropy.table import Table,MaskedColumn
from preprocessing.utils.isolated_seed_policy import (
    IsolatedSeedPolicy,bright_gaia_selection,evaluate_band,points_in_footprint)
from preprocessing.utils.jwst_star_masks import StarMask
from preprocessing.utils.jwst_star_protection import bright_star_footprint


class PolicyTests(unittest.TestCase):
    def args(self):
        mask=np.zeros((61,61),bool);mask[25:36,25:36]=True
        rng=np.random.default_rng(13);signal=rng.normal(size=mask.shape);yy,xx=np.indices(mask.shape)
        signal+=20*np.exp(-((xx-30)**2+(yy-30)**2)/(2*2.5**2))
        return dict(survey='HSC',clean=True,snr=20.,kron_gap=1.1,ellipse=(30.,30.,3.,2.,0.),
            footprint=mask,origin_xy=(0,0),dao_rows=[dict(x=30.,y=30.,score=4.)],input_kind='full_coadd',
            signal=signal,sigma_ref=1.,psf_fwhm=3.,valid=np.ones(mask.shape,bool))

    def test_gap_thresholds_and_strict_comparisons(self):
        a=self.args();self.assertTrue(evaluate_band(**a)['candidate_pass'])
        a['survey']='JWST';self.assertIn('kron_not_isolated',evaluate_band(**a)['reasons'])
        a['kron_gap']=1.25;self.assertFalse(evaluate_band(**a)['candidate_pass'])
        a['kron_gap']=1.251;self.assertTrue(evaluate_band(**a)['candidate_pass'])
        a['survey']='HSC';a['kron_gap']=1.;self.assertFalse(evaluate_band(**a)['candidate_pass'])

    def test_multiple_dao_responses_can_be_one_brightness_body(self):
        a=self.args();a['dao_rows'].append(dict(x=35.,y=30.,score=3.01))
        d=evaluate_band(**a);self.assertEqual(d['dao_peak_count'],2)
        self.assertEqual(d['reliable_body_count'],1);self.assertTrue(d['candidate_pass'])
        a['dao_rows'][1]['score']=3.;self.assertEqual(evaluate_band(**a)['dao_peak_count'],1)
        a['dao_rows']=[];self.assertTrue(evaluate_band(**a)['candidate_pass'])

    def test_v2_does_not_accept_footprint_without_morphology_inputs(self):
        a=self.args();del a['signal']
        with self.assertRaises(ValueError):evaluate_band(**a)

    def test_half_input_rejected(self):
        a=self.args();a['input_kind']='half_coadd'
        with self.assertRaises(ValueError):evaluate_band(**a)

    def test_magnitude_columns_missing_and_boundary(self):
        t=Table(dict(phot_g_mean_mag=[17.,19.,18.,np.nan],phot_rp_mean_mag=[19.,17.,18.,17.]))
        self.assertEqual(bright_gaia_selection(t,'HSC').tolist(),[True,False,False,False])
        self.assertEqual(bright_gaia_selection(t,'Abell').tolist(),[False,True,False,True])
        t['phot_g_mean_mag']=MaskedColumn(t['phot_g_mean_mag'],mask=[True,False,False,False])
        self.assertFalse(bright_gaia_selection(t,'HSC').any())
        with self.assertRaises(ValueError):bright_gaia_selection(Table(dict(x=[1])),'HSC')

    def test_anchor_and_global_origin(self):
        m=np.zeros((4,4),bool);m[1,1]=True
        rows=[dict(x=102.,y=202.,anchor_x=101,anchor_y=201,score=4.)]
        self.assertEqual(points_in_footprint(m,(100,200),rows),rows)
        self.assertEqual(points_in_footprint(m,(99,200),rows),[])

    def test_gaia_footprint_contact_outside_kron(self):
        a=self.args();star=StarMask((35,30),np.ones((1,1),bool),{})
        a['gaia_masks']=[('star',star)]
        self.assertIn('gaia_bright_star_mask_contact',evaluate_band(**a)['reasons'])
        a['gaia_masks']=[('star',StarMask((100,100),np.ones((1,1),bool),{}))]
        self.assertTrue(evaluate_band(**a)['candidate_pass'])

    def test_only_explicit_blue_class4_exception(self):
        a=self.args();a.update(clean=False,source_class=4)
        self.assertFalse(evaluate_band(**a)['candidate_pass'])
        a['allow_blue_strict_center']=True;self.assertTrue(evaluate_band(**a)['candidate_pass'])
        a['source_class']=3;self.assertFalse(evaluate_band(**a)['candidate_pass'])
        a['source_class']=4;a['snr']=5;self.assertFalse(evaluate_band(**a)['candidate_pass'])

    def test_hsc_G_mask_selection_does_not_change_legacy_RP_default(self):
        rng=np.random.default_rng(1);image=rng.normal(size=(100,100));image[45:56,45:56]+=30
        rows=[dict(x=50.,y=50.,phot_g_mean_mag=17.,phot_rp_mean_mag=19.)]
        self.assertFalse(bright_star_footprint(image,np.zeros(image.shape,bool),rows).any())
        self.assertTrue(bright_star_footprint(image,np.zeros(image.shape,bool),rows,
            magnitude_key='phot_g_mean_mag',magnitude_inclusive=False)[50,50])
        rows[0]['phot_g_mean_mag']=18.
        self.assertFalse(bright_star_footprint(image,np.zeros(image.shape,bool),rows,
            magnitude_key='phot_g_mean_mag',magnitude_inclusive=False).any())


if __name__=='__main__':unittest.main()
