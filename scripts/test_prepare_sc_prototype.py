import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from prepare_sc_prototype import DIRECTION_NAMES, SOURCE_DIRS, prepare


class PrepareSCPrototypeTests(unittest.TestCase):
    def test_export_is_mono_and_preserves_measured_ir(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            for folder in SOURCE_DIRS.values():
                path = root / folder / "rave_reconstruction.wav"
                path.parent.mkdir(parents=True)
                sf.write(path, np.array([0, .2, -.3, 0], dtype="float32"), 44100, subtype="FLOAT")
            hrtf = root / "test.sofa"
            hrtf.write_bytes(b"synthetic hrtf")
            ir = np.arange(6 * 2 * 4, dtype="float64").reshape(6, 2, 4) / 100
            with patch("prepare_sc_prototype.load_hrirs", return_value=(ir, {
                "source_indices": [0, 1, 2, 3, 4, 5]})):
                manifest = prepare(root, hrtf, root / "export")
            self.assertEqual(len(manifest["sources"]), 3)
            self.assertEqual(len(manifest["hrir_files"]), 12)
            for name in SOURCE_DIRS:
                audio, sr = sf.read(root / "export" / f"source_{name}.wav")
                self.assertEqual(sr, 44100)
                np.testing.assert_allclose(audio, [0, .2, -.3, 0], atol=1e-7)
            for i, direction in enumerate(DIRECTION_NAMES):
                for ear, side in enumerate(("L", "R")):
                    audio, _ = sf.read(root / "export" / f"hrir_{direction}_{side}.wav")
                    np.testing.assert_allclose(audio, ir[i, ear], atol=1e-7)
            with self.assertRaises(FileExistsError):
                prepare(root, hrtf, root / "export")


if __name__ == "__main__":
    unittest.main()
