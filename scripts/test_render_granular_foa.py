import unittest

import numpy as np

from render_granular_foa import Grain, estimate_direction, render_foa, schedule, stereo_monitor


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

    def test_static_foa_directions(self):
        source = np.ones(257, dtype="float32")
        for azimuth, elevation in ((0, 0), (90, 0), (180, 0), (270, 0), (45, 30)):
            with self.subTest(azimuth=azimuth, elevation=elevation):
                foa = render_foa(source, [Grain(0, 0, len(source), azimuth, elevation)])
                found_azimuth, found_elevation = estimate_direction(foa)
                self.assertAlmostEqual(found_azimuth, azimuth, places=4)
                self.assertAlmostEqual(found_elevation, elevation, places=4)

    def test_stereo_monitor_only_shows_left_right(self):
        source = np.ones(257, dtype="float32")
        left = stereo_monitor(render_foa(source, [Grain(0, 0, len(source), 90)]))
        right = stereo_monitor(render_foa(source, [Grain(0, 0, len(source), 270)]))
        front = stereo_monitor(render_foa(source, [Grain(0, 0, len(source), 0)]))
        back = stereo_monitor(render_foa(source, [Grain(0, 0, len(source), 180)]))
        self.assertGreater(float(np.sqrt(np.mean(left[:, 0] ** 2))),
                           float(np.sqrt(np.mean(left[:, 1] ** 2))) * 10)
        self.assertGreater(float(np.sqrt(np.mean(right[:, 1] ** 2))),
                           float(np.sqrt(np.mean(right[:, 0] ** 2))) * 10)
        np.testing.assert_allclose(front, back, atol=1e-7)

    def test_overlapping_grains_sum_in_foa(self):
        source = np.ones(8, dtype="float32")
        front = Grain(0, 0, 5, 0)
        left = Grain(3, 0, 5, 90)
        both = render_foa(source, [front, left], bounded_overlap=False)
        expected = render_foa(source, [front])
        shifted = render_foa(source, [left])
        np.testing.assert_allclose(both[:len(expected)], expected + shifted[:len(expected)], atol=1e-7)

    def test_dense_overlap_is_bounded_without_clipping(self):
        source = np.ones(100, dtype="float32")
        events = [Grain(i, i, 21, 0) for i in range(0, 80, 2)]
        raw = render_foa(source, events, bounded_overlap=False)
        bounded = render_foa(source, events)
        self.assertGreater(float(np.max(np.abs(raw))), 1)
        self.assertLessEqual(float(np.max(np.abs(bounded))), 1)
        self.assertGreater(float(np.max(np.abs(bounded))), .99)

    def test_rejects_invalid_parameters(self):
        with self.assertRaises(ValueError):
            schedule(100, 1000, 10, 0, 5, 45)
        with self.assertRaises(ValueError):
            schedule(20000, 1000, 3, 1, 1, 45)
        with self.assertRaises(ValueError):
            render_foa(np.ones(5), [Grain(0, 4, 5, 0)])
        with self.assertRaises(ValueError):
            render_foa(np.ones(5), [Grain(0, 0, 5, float("nan"))])
        with self.assertRaises(ValueError):
            estimate_direction(np.zeros((20, 4), dtype="float32"))
        with self.assertRaises(ValueError):
            schedule(100, 1000, 10, 5, 5, 0, elevation_deg=100)


if __name__ == "__main__":
    unittest.main()
