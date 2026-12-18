import unittest
import numpy as np
from skimage.feature import graycomatrix
from tp5.algorithmes import (PATCH_LBP, IMAGE_GLCM, IMAGE_SIFT, IMAGE_HARRIS,
                             calculer_lbp, calculer_glcm_horizontale, gradients_sift, harris)
from tp5.classification import extraire_descripteur_lbp


class TestDescripteurs(unittest.TestCase):
    def test_lbp_et_translation_de_luminosite(self):
        self.assertEqual(calculer_lbp(PATCH_LBP), ('01111010', 122))
        self.assertEqual(calculer_lbp(PATCH_LBP + 20), calculer_lbp(PATCH_LBP))

    def test_glcm_reference_et_direction(self):
        expected = graycomatrix(IMAGE_GLCM, [1], [0], levels=3, symmetric=False, normed=False)[:, :, 0, 0]
        np.testing.assert_array_equal(calculer_glcm_horizontale(IMAGE_GLCM), expected)
        self.assertEqual(int(expected.sum()), 9)
        with self.assertRaises(ValueError):
            calculer_glcm_horizontale(np.array([[0, 3]]))

    def test_sobel_convolution_manuelle(self):
        mx, my, ix, iy, norme, angle = gradients_sift(IMAGE_SIFT)
        for y in range(4):
            for x in range(4):
                fenetre = IMAGE_SIFT[y:y+3, x:x+3]
                self.assertEqual(ix[y, x], np.sum(fenetre * np.flip(mx)))
                self.assertEqual(iy[y, x], np.sum(fenetre * np.flip(my)))
        np.testing.assert_allclose(norme, np.sqrt(ix**2 + iy**2))
        self.assertTrue(np.all((angle >= 0) & (angle < 360)))

    def test_harris_et_region_homogene(self):
        m, det, trace, r, nature = harris(IMAGE_HARRIS)
        np.testing.assert_allclose(m, [[1640000, 360000], [360000, 1640000]])
        self.assertAlmostEqual(r, det - .05 * trace**2)
        self.assertEqual(nature, 'COIN')
        self.assertEqual(harris(np.zeros((5, 5)))[-1], 'RÉGION HOMOGÈNE')

    def test_histogramme_lbp_normalise(self):
        hist = extraire_descripteur_lbp(np.zeros((8, 8), dtype=np.uint8))
        self.assertEqual(hist.shape, (10,))
        self.assertAlmostEqual(hist.sum(), 1)
        self.assertTrue(np.all(hist >= 0))


if __name__ == '__main__':
    unittest.main()
