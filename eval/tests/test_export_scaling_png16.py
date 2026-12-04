"""Check scientific encoding and PNG bit depth, channel order and orientation."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from eval.export_scaling_png16 import encode_scaled,decode_scaled,write_png16,png_info,read_scaled_png,tile_name


class PNG16Test(unittest.TestCase):
    def test_signed_mapping_clip_and_quantization(self):
        self.assertEqual(encode_scaled([-10,-5,0,5,10]).tolist(),[0,0,16383,65535,65535])
        values=np.linspace(-5,5,200001,dtype=np.float32)
        codes=encode_scaled(values);restored=decode_scaled(codes)
        self.assertTrue(np.all(np.diff(codes.astype(np.int32))>=0))
        self.assertLessEqual(float(abs(restored[values<0]-values[values<0]).max()),5/16383/2+1e-6)
        self.assertLessEqual(float(abs(restored[values>=0]-values[values>=0]).max()),5/(65535-16383)/2+1e-6)

    def test_rgb16_png_channel_and_native_origin_roundtrip(self):
        # Distinct per-channel patterns and row gradients detect BGR/flip errors.
        yy,xx=np.mgrid[:7,:11]
        scaled=np.stack([xx/2-2.5,yy/2-1.5,(xx+2*yy)/4-2.5]).astype(np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'rgb16.png'
            write_png16(path,np.flipud(encode_scaled(scaled).transpose(1,2,0)))
            self.assertEqual((png_info(path)['bit_depth'],png_info(path)['color_type']),(16,2))
            actual=read_scaled_png(path)
            np.testing.assert_allclose(actual,np.clip(scaled,-5,5),atol=.000154,rtol=0)
            np.testing.assert_array_equal(read_scaled_png(path,channel_first=False,native_origin=False),actual.transpose(1,2,0)[::-1])
            gray=Path(directory)/'gray16.png';write_png16(gray,encode_scaled(scaled[0]))
            self.assertEqual((png_info(gray)['bit_depth'],png_info(gray)['color_type']),(16,0))

    def test_rejects_ambiguous_8bit_and_nonfinite(self):
        with self.assertRaises(ValueError):decode_scaled(np.zeros((2,2),dtype=np.uint8))
        with self.assertRaises(ValueError):encode_scaled([np.nan])
        self.assertEqual(tile_name('x1y4'),'x001_y004')
        self.assertEqual(tile_name('r9c1'),'x001_y009')

    def test_browser_canonical_scaling_name_matches_public_alias(self):
        from eval.eval_utils import make_training_rgb
        image=np.random.default_rng(41).normal(size=(32,40)).astype(np.float32)
        image[12:15,20:23]+=25
        kwargs=dict(clip_threshold=5,log_a=1000,lupton_q=20,lupton_stretch=.5)
        canonical=make_training_rgb(image,mode='zscore-log-lupton-rgb',**kwargs)
        short=make_training_rgb(image,mode='log_lupton',**kwargs)
        np.testing.assert_array_equal(canonical,short)
        self.assertEqual(canonical.shape,(3,32,40))
        self.assertLessEqual(float(abs(canonical).max()),5)

    def test_abell_full_uses_reference_science_and_never_half_fallback(self):
        import json
        from astropy.io import fits
        from astropy.wcs import WCS
        from eval.export_scaling_png16 import full_abell_access
        w=WCS(naxis=2);w.wcs.crpix=[1,1];w.wcs.cdelt=[-.03/3600,.03/3600]
        w.wcs.crval=[3.5,-30.3];w.wcs.ctype=['RA---TAN','DEC--TAN']
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'manifests').mkdir()
            half=root/'half.fits';full=root/'full.fits'
            fits.writeto(half,np.ones((8,8),np.float32),w.to_header())
            fits.writeto(full,np.full((8,8),2,np.float32),w.to_header())
            row=dict(status='kept',patch='x+00_y+00',band='F115W',training_fits=str(half),
                reference_fits=str(full),original_training=str(half),original_reference=str(full))
            (root/'manifests/F115W.json').write_text(json.dumps([row]))
            access=full_abell_access(root)
            self.assertEqual(access.image_file('F115W','x+00_y+00'),full)
            self.assertEqual(access.grid_header('F115W','x+00_y+00')['NAXIS1'],8)
            self.assertEqual(access._rows[('x+00_y+00','f115w')]['original_training'],str(full))
            full.unlink()
            with self.assertRaises(FileNotFoundError):full_abell_access(root).available_patches()


if __name__=='__main__':unittest.main()
