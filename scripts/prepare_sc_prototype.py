#!/usr/bin/env python
"""Готовит локальные монофайлы RAVE и HRIR для прототипа SuperCollider."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from decode_foa_binaural import load_hrirs
from fetch_sadie_hrtf import SOFA_NAME


SOURCE_DIRS = {
    "piano_C4": "granular_foa_mvp_piano_C4",
    "piano_E4": "granular_foa_mvp_piano_E4_left",
    "guitar": "granular_foa_mvp_guitar_right",
}
DIRECTION_NAMES = ("front", "left", "back", "right", "up", "down")


def prepare(base: Path, hrtf: Path, destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(f"Не перезаписываю готовые данные: {destination}")
    sources = {}
    sample_rate = None
    for name, folder in SOURCE_DIRS.items():
        path = base / folder / "rave_reconstruction.wav"
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        if audio.shape[1] != 1 or len(audio) < 3 or not np.isfinite(audio).all():
            raise ValueError(f"Нужна конечная моно-реконструкция: {path}")
        if sample_rate is not None and sr != sample_rate:
            raise ValueError("Частоты реконструкций не совпадают")
        sample_rate = sr
        sources[name] = (path, audio[:, 0], sr)
    if sample_rate != 44100:
        raise ValueError("Прототип настроен на 44100 Гц")
    hrirs, metadata = load_hrirs(hrtf, sample_rate)
    destination.mkdir(parents=True)
    report = {"sample_rate": sample_rate, "model": "musicnet.ts; reconstruction pre-rendered, not live RAVE",
              "hrtf": str(hrtf), "hrtf_sha256": hashlib.sha256(hrtf.read_bytes()).hexdigest(),
              "hrir_samples": int(hrirs.shape[-1]), "source_indices": metadata["source_indices"],
              "sources": {}, "hrir_files": []}
    for name, (path, audio, sr) in sources.items():
        filename = f"source_{name}.wav"
        sf.write(destination / filename, audio, sr, subtype="FLOAT")
        report["sources"][name] = {
            "file": filename, "source": str(path),
            "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "samples": len(audio), "peak": float(np.max(np.abs(audio)))}
    for i, direction in enumerate(DIRECTION_NAMES):
        for ear, side in enumerate(("L", "R")):
            filename = f"hrir_{direction}_{side}.wav"
            sf.write(destination / filename, hrirs[i, ear], sample_rate, subtype="FLOAT")
            report["hrir_files"].append(filename)
    (destination / "manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, default=Path("outputs/stage1b"))
    parser.add_argument("--hrtf", type=Path, default=Path("data/hrtf") / SOFA_NAME)
    parser.add_argument("--output-dir", type=Path, default=Path("data/sc_prototype"))
    args = parser.parse_args()
    result = prepare(args.base, args.hrtf, args.output_dir)
    print(json.dumps({"destination": str(args.output_dir),
                      "sources": list(result["sources"]), "hrir_files": len(result["hrir_files"])},
                     ensure_ascii=False))
