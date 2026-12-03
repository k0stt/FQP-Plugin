import unittest

import numpy as np

from check_sc_capture import (
    check_binaural, check_binaural_output, check_capture, check_monitor,
    check_overlap, check_stereo_output,
)
from decode_foa_binaural import virtual_speakers
from scipy.signal import fftconvolve
from render_granular_foa import Grain, render_foa


class SCFOACaptureTests(unittest.TestCase):
    def test_correct_capture_and_wrong_channel_order(self):
        sr = 44100
        n = round(sr * .12)
        source = np.zeros(23000, dtype="float64")
        source[16000:16000 + n] = np.sin(np.arange(n) * .15) * .2
        grain = source[16000:16000 + n] * np.hanning(n)
        foa = np.zeros((n + 300, 4))
        foa[100:100 + n, 0] = grain / np.sqrt(2)
        foa[100:100 + n, 1] = grain
        report = check_capture(foa, source, sr)
        self.assertEqual(report["offset_samples"], 100)
        self.assertLess(report["relative_waveform_error"], 1e-6)
        with self.assertRaises(ValueError):
            check_capture(foa[:, (0, 3, 2, 1)], source, sr)
        with self.assertRaises(ValueError):
            check_capture(foa * .5, source, sr)

    def test_two_overlapping_directions_match_bounded_reference(self):
        sr = 44100
        n = round(sr * .12)
        source = np.zeros(23000, dtype="float32")
        source[16000:16000 + n] = np.sin(np.arange(n) * .15) * .2
        expected = render_foa(source, [
            Grain(0, 16000, n, 0), Grain(0, 16000, n, 90)])
        recorded = np.zeros((n + 300, 4))
        recorded[100:100 + n] = expected
        self.assertEqual(check_overlap(recorded, source, sr)["offset_samples"], 100)
        with self.assertRaises(ValueError):
            check_overlap(recorded[:, (0, 3, 2, 1)] * .5, source, sr)

    def test_six_speaker_and_binaural_regression(self):
        foa = np.zeros((3000, 4), dtype="float64")
        foa[100:1200, 0] = np.sin(np.arange(1100) * .1) / np.sqrt(2)
        foa[100:1200, 1] = np.sin(np.arange(1100) * .1)
        speakers = virtual_speakers(foa)
        hrirs = np.zeros((6, 2, 4))
        hrirs[:, :, 0] = 1
        hrirs[1, 0, 1] = .5
        hrirs[1, 1, 2] = .25
        output = np.column_stack([
            sum(fftconvolve(speakers[:, i], hrirs[i, ear]) for i in range(6))[:len(foa)]
            for ear in range(2)])
        probe = np.zeros((1200, 2))
        probe[400:404] = hrirs[1].T
        report = check_binaural(foa, speakers, output, probe, hrirs)
        self.assertLess(report["speaker_relative_error"], 1e-6)
        corrupted = speakers.copy()
        corrupted[:, 1] = speakers[:, 0]
        with self.assertRaises(ValueError):
            check_binaural(foa, corrupted, output, probe, hrirs)

    def test_monitor_must_not_silence_stereo(self):
        reference = np.zeros((6000, 2))
        reference[500:5000, 0] = .2
        monitor = np.zeros((6000, 6))
        monitor[:, 2:4] = reference
        self.assertLess(check_monitor(monitor, reference, 0)["relative_error"], 1e-8)
        monitor[:, 2:4] = 0
        with self.assertRaises(ValueError):
            check_monitor(monitor, reference, 0)

    def test_stereo_limiter_output_must_be_audible(self):
        monitor = np.zeros((6000, 6))
        monitor[500:3000, 2] = .2
        output = np.zeros((6000, 2))
        output[700:3200, 0] = .08
        self.assertEqual(check_stereo_output(output, monitor)["delay_samples"], 200)
        with self.assertRaises(ValueError):
            check_stereo_output(np.zeros_like(output), monitor)

    def test_binaural_limiter_delay_same_in_both_ears(self):
        reference = np.zeros((6000, 2))
        reference[500:3000, 0] = .2
        reference[600:3100, 1] = .1
        output = np.zeros_like(reference)
        output[700:3200, 0] = .08
        output[800:3300, 1] = .04
        self.assertEqual(check_binaural_output(output, reference)["limiter_delay_samples"], 200)
        output[:, 1] = 0
        with self.assertRaises(ValueError):
            check_binaural_output(output, reference)


if __name__ == "__main__":
    unittest.main()
