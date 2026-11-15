import unittest

import numpy as np

from render_granular_foa import Grain, render_foa, schedule


class GranularFOATests(unittest.TestCase):
    def test_front_grain_uses_x_channel_and_hann_edges(self):
        source = np.ones(5, dtype="float32")
        foa = render_foa(source, [Grain(0, 0, 5, 0)])
        np.testing.assert_allclose(foa[:, 0], np.hanning(5) / np.sqrt(2), atol=1e-7)
        np.testing.assert_allclose(foa[:, 1:3], 0, atol=1e-7)
        np.testing.assert_allclose(foa[:, 3], np.hanning(5), atol=1e-7)

    def test_left_grain_and_separate_positions(self):
        source = np.ones(8, dtype="float32")
        foa = render_foa(source, [Grain(0, 0, 5, 0), Grain(3, 0, 5, 90)])
        self.assertAlmostEqual(float(foa[2, 3]), 1)
        self.assertAlmostEqual(float(foa[5, 1]), 1)
        self.assertAlmostEqual(float(foa[5, 3]), 0, places=6)

    def test_schedule_is_repeatable_and_stays_in_source(self):
        a = schedule(100, 1000, 10, 5, 7, 45)
        self.assertEqual(a, schedule(100, 1000, 10, 5, 7, 45))
        self.assertEqual(a[1], Grain(5, 7, 10, 45))
        self.assertTrue(all(e.source_start + e.length <= 100 for e in a))

    def test_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            schedule(100, 1000, 10, 0, 5, 45)
        with self.assertRaises(ValueError):
            schedule(20000, 1000, 3, 1, 1, 45)
        with self.assertRaises(ValueError):
            render_foa(np.ones(5), [Grain(0, 4, 5, 0)])
        with self.assertRaises(ValueError):
            render_foa(np.ones(5), [Grain(0, 0, 5, float("nan"))])


if __name__ == "__main__":
    unittest.main()
