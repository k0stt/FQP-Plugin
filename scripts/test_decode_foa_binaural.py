import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from decode_foa_binaural import DIRECTIONS, decode_binaural, load_hrirs, virtual_speakers


class BinauralDecoderTests(unittest.TestCase):
    def test_six_speakers_preserve_first_order_channels(self):
        foa = np.array([[.4, -.3, .2, .1], [.1, .4, -.1, -.2]], dtype="float32")
        speakers = virtual_speakers(foa)
        reconstructed = np.column_stack((speakers.sum(axis=1) / np.sqrt(2),
                                         speakers @ DIRECTIONS[:, 1], speakers @ DIRECTIONS[:, 2],
                                         speakers @ DIRECTIONS[:, 0]))
        np.testing.assert_allclose(reconstructed, foa, atol=1e-7)

    def test_impulse_convolution_preserves_ear_delay_and_tail(self):
        foa = np.zeros((3, 4), dtype="float32")
        foa[1, 0] = 1 / np.sqrt(2)
        ir = np.zeros((6, 2, 3))
        ir[:, 0, 0] = 1
        ir[:, 1, 2] = 2
        result = decode_binaural(foa, ir)
        self.assertEqual(result.shape, (5, 2))
        np.testing.assert_allclose(result[:, 0], [0, 1, 0, 0, 0], atol=1e-7)
        np.testing.assert_allclose(result[:, 1], [0, 0, 0, 2, 0], atol=1e-7)

    def test_static_left_and_right_favor_corresponding_ear(self):
        foa = np.zeros((16, 4), dtype="float32")
        foa[4, 0] = 1 / np.sqrt(2)
        ir = np.zeros((6, 2, 2))
        ir[:, :, 0] = 1
        ir[1, 0, 0] = 2
        ir[1, 1, 0] = .5
        ir[3, 0, 0] = .5
        ir[3, 1, 0] = 2
        left = foa.copy()
        right = foa.copy()
        left[4, 1] = 1
        right[4, 1] = -1
        left_out = decode_binaural(left, ir)
        right_out = decode_binaural(right, ir)
        self.assertGreater(left_out[4, 0], left_out[4, 1])
        self.assertGreater(right_out[4, 1], right_out[4, 0])
        np.testing.assert_allclose(left_out[:, 0], right_out[:, 1], atol=1e-7)
        np.testing.assert_allclose(left_out[:, 1], right_out[:, 0], atol=1e-7)

    def test_sofa_selects_expected_directions_and_rejects_wrong_rate(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "test.sofa"
            with h5py.File(path, "w") as f:
                f.attrs["Conventions"] = "SOFA"
                f.attrs["SOFAConventions"] = "SimpleFreeFieldHRIR"
                f.attrs["License"] = "Apache-2.0"
                positions = f.create_dataset("SourcePosition", data=np.array(
                    [[270, 0, 1], [0, 0, 1], [180, 0, 1], [90, 0, 1],
                     [0, 90, 1], [0, -90, 1]], dtype=float))
                positions.attrs["Type"] = "spherical"
                positions.attrs["Units"] = "degree, degree, metre"
                f.create_dataset("Data.IR", data=np.arange(6)[:, None, None] * np.ones((6, 2, 4)))
                f.create_dataset("Data.Delay", data=np.zeros((1, 2)))
                f.create_dataset("Data.SamplingRate", data=[44100.])
                f.create_dataset("ReceiverPosition", data=np.array([[[0], [.09], [0]],
                                                                   [[0], [-.09], [0]]]))
            ir, metadata = load_hrirs(path, 44100)
            self.assertEqual(ir.shape, (6, 2, 4))
            self.assertEqual(metadata["source_indices"], [1, 3, 2, 0, 4, 5])
            np.testing.assert_array_equal(ir[:, 0, 0], [1, 3, 2, 0, 4, 5])
            with self.assertRaises(ValueError):
                load_hrirs(path, 48000)


if __name__ == "__main__":
    unittest.main()
