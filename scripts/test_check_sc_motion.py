import unittest

import numpy as np

from check_sc_motion import check_motion
from render_granular_foa import Grain, render_foa


class MotionCaptureTests(unittest.TestCase):
    def test_motion_matches_grain_directions_and_rejects_wrong_pan(self):
        sr = 44100
        n = round(sr * .12)
        starts = np.arange(20) * round(sr * .06) + 100
        step = int(np.floor(sr * .045 + .5))
        source = np.sin(np.arange(60000) * .013).astype("float32")
        markers = np.zeros(70000)
        markers[starts] = 1
        expected = render_foa(source, [
            Grain(int(start), i * step, n, (i * 30) % 360)
            for i, start in enumerate(starts)
        ], bounded_overlap=False)
        recorded = np.zeros((len(markers), 4))
        recorded[:len(expected)] = expected
        result = check_motion(recorded, markers, source, sr)
        self.assertEqual(result["events"], 20)
        self.assertEqual(result["azimuth_degrees"][:4], [0, 30, 60, 90])
        corrupted = recorded.copy()
        corrupted[:, 1] = 0
        with self.assertRaises(ValueError):
            check_motion(corrupted, markers, source, sr)
        with self.assertRaises(ValueError):
            check_motion(recorded, np.zeros_like(markers), source, sr)


if __name__ == "__main__":
    unittest.main()
