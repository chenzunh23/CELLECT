import unittest,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import ndimage as ndi
from astropy.io import fits
from astropy.wcs import WCS
from preprocessing.utils.source_footprints import (
    FootprintCleanup,regularize_accepted_mask,retained_band_union,write_source_footprint)
from preprocessing.utils.reliable_body import assess_reliable_body


class SourceFootprintTests(unittest.TestCase):
    def test_reject_before_any_cleanup(self):
        with patch('preprocessing.utils.source_footprints.component_metrics') as called:
            with self.assertRaises(ValueError):regularize_accepted_mask(np.ones((4,4),bool),qualified=False)
            called.assert_not_called()

    def test_only_three_operations_no_fourth_step(self):
        m=np.zeros((40,40),bool);m[10:23,10:23]=1;m[15,15]=0;m[3,3]=1
        fill=ndi.binary_fill_holes;gauss=ndi.gaussian_filter;close=ndi.binary_closing
        with patch('preprocessing.utils.source_footprints.ndi.binary_fill_holes',wraps=fill) as f, \
             patch('preprocessing.utils.source_footprints.ndi.gaussian_filter',wraps=gauss) as g, \
             patch('preprocessing.utils.source_footprints.ndi.binary_closing',wraps=close) as c:
            target,meta=regularize_accepted_mask(m,qualified=True)
            self.assertEqual(f.call_count,1);self.assertEqual(g.call_count,1);c.assert_not_called()
        self.assertFalse(meta['post_cleanup_step4']);self.assertFalse(meta['nesting'])
        self.assertFalse(target[3,3]);self.assertTrue(target[15,15])

    def test_raw_100_not_smoothed_101_smoothed(self):
        m=np.zeros((40,40),bool);m[10:20,10:20]=1
        self.assertFalse(regularize_accepted_mask(m,qualified=True)[1]['gaussian_applied'])
        m[4,4]=1
        self.assertTrue(regularize_accepted_mask(m,qualified=True)[1]['gaussian_applied'])

    def test_area_fraction_not_repaired_before_gate(self):
        sig=np.zeros((40,40));sig[10:14,10:14]=10
        with patch('preprocessing.utils.reliable_body.ndi.gaussian_filter') as smooth:
            result=assess_reliable_body(sig,1,np.ones(sig.shape,bool),valid=np.ones(sig.shape,bool),
                origin_xy=(0,0),center_xy=(11,11),psf_fwhm=2,dao_rows=[],stop_on_morphology_failure=True)
        smooth.assert_not_called();self.assertFalse(result['body_evaluated'])
        self.assertIn('main_component_area_not_above_limit',result['reasons'])

    def test_any_clean_band_not_all_band_intersection(self):
        result=retained_band_union([dict(source_id='11',band='F115W',retained=True),
            dict(source_id='11',band='F444W',retained=False),dict(source_id='12',band='F444W',retained=True)])
        self.assertEqual(result,{'11':['F115W'],'12':['F444W']})

    def test_native_archive_wcs_and_normalization(self):
        w=WCS(naxis=2);w.wcs.crpix=[80,70];w.wcs.crval=[150,2];w.wcs.cdelt=[-.03/3600,.03/3600];w.wcs.ctype=['RA---TAN','DEC--TAN']
        raw=np.arange(120,dtype=np.float32).reshape(10,12)+1;valid=np.ones(raw.shape,bool)
        fp=np.ones(raw.shape,bool);target=np.zeros(raw.shape,bool);target[2:8,3:9]=1
        sid='43158601644120933'
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'source.fits'
            write_source_footprint(p,raw=raw,background=np.ones_like(raw),valid=valid,footprint=fp,
                raw3=target,target=target,header=w.to_header(),source_id=sid,band='F115W',
                origin_xy=(30,40),center_xy=(35,45),sigma_ref=1.)
            with fits.open(p,checksum=True) as h:
                np.testing.assert_array_equal(h['SCI'].data,raw)
                self.assertAlmostEqual(float(h['TEMPLATE'].data.sum()),1.,places=6)
                self.assertEqual(h[0].header['SRCID'],sid);self.assertFalse(h[0].header['DENOISED'])
                self.assertTrue(h[0].header['PSFINCL']);self.assertFalse(h[0].header['NESTING'])
                ra,dec=w.pixel_to_world_values(35,45)
                actual=WCS(h['SCI'].header).pixel_to_world_values(5,5)
                np.testing.assert_allclose(actual,[ra,dec],atol=1e-9)
                np.testing.assert_allclose([h['RA_DEG'].data[5,5],h['DEC_DEG'].data[5,5]],[ra,dec],atol=1e-9)


if __name__=='__main__':unittest.main()
