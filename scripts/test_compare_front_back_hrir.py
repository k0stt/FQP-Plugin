import unittest

import numpy as np

from compare_front_back_hrir import common_source, direct_binaural


class DirectHRIRTests(unittest.TestCase):
    def test_common_source_rejects_swapped_or_unrelated_foa(self):
        mono = np.array([0, .2, -.3, 0], dtype="float32")
        front = np.column_stack((mono / np.sqrt(2), mono * 0, mono * 0, mono))
        back = front.copy()
        back[:, 3] *= -1
        np.testing.assert_allclose(common_source(front, back), mono)
        with self.assertRaises(ValueError):
            common_source(back, front)
        with self.assertRaises(ValueError):
            common_source(front, front)
        unrelated = back.copy()
        unrelated[1, 0] += .01
        with self.assertRaises(ValueError):
            common_source(front, unrelated)

    def test_direct_convolution_keeps_each_hrir_and_tail(self):
        mono = np.array([0, 1, 0], dtype="float32")
        hrir = np.array([[1, .5, 0], [0, 0, -1]], dtype="float64")
        result = direct_binaural(mono, hrir)
        np.testing.assert_allclose(result[:, 0], [0, 1, .5, 0, 0], atol=1e-7)
        np.testing.assert_allclose(result[:, 1], [0, 0, 0, -1, 0], atol=1e-7)
        with self.assertRaises(ValueError):
            direct_binaural(mono, hrir[:1])


if __name__ == "__main__":
    unittest.main()
