#!/usr/bin/env python
"""Готовит контроль перед/зад напрямую через измеренные HRIR без FOA-декодера."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from decode_foa_binaural import load_hrirs
from fetch_sadie_hrtf import SOFA_NAME


def common_source(front: np.ndarray, back: np.ndarray) -> np.ndarray:
    """Извлекает одну и ту же гранулярную волну из статической пары FOA."""
    if (front.ndim != 2 or front.shape[1] != 4 or front.shape != back.shape or
            not np.isfinite(front).all() or not np.isfinite(back).all() or
            not np.allclose(front[:, 0], back[:, 0], rtol=0, atol=1e-6) or
            not np.allclose(front[:, 3], -back[:, 3], rtol=0, atol=1e-6) or
            not np.allclose(front[:, 3], front[:, 0] * np.sqrt(2), rtol=0, atol=1e-6) or
            not np.allclose(front[:, 1:3], 0, rtol=0, atol=1e-6) or
            not np.allclose(back[:, 1:3], 0, rtol=0, atol=1e-6)):
        raise ValueError("Нужны согласованные статические FOA спереди и сзади")
    return front[:, 3].astype(np.float64)


def direct_binaural(mono: np.ndarray, hrir: np.ndarray) -> np.ndarray:
    """Свёртывает один моносигнал с одной измеренной парой HRIR."""
    if (mono.ndim != 1 or hrir.ndim != 2 or hrir.shape[0] != 2 or hrir.shape[1] < 2 or
            not np.isfinite(mono).all() or not np.isfinite(hrir).all()):
        raise ValueError("Нужен конечный моносигнал и одна пара HRIR")
    return np.column_stack([fftconvolve(mono, ear, mode="full") for ear in hrir]).astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--front-foa", type=Path, required=True)
    parser.add_argument("--back-foa", type=Path, required=True)
    parser.add_argument("--hrtf", type=Path, default=Path("data/hrtf") / SOFA_NAME)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    front, sr = sf.read(str(args.front_foa), dtype="float32", always_2d=True)
    back, sr_back = sf.read(str(args.back_foa), dtype="float32", always_2d=True)
    if sr != sr_back:
        raise ValueError("Частоты FOA не совпадают")
    mono = common_source(front, back)
    hrirs, metadata = load_hrirs(args.hrtf, sr)
    rendered = {"front": direct_binaural(mono, hrirs[0]),
                "back": direct_binaural(mono, hrirs[2])}
    rms = {name: float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))
           for name, audio in rendered.items()}
    if min(rms.values()) <= 0:
        raise ValueError("Контрольные сигналы не должны быть тихими")
    target = min(rms.values())
    gains = {name: target / value for name, value in rms.items()}
    if max(float(np.max(np.abs(audio))) * gains[name] for name, audio in rendered.items()) > 1:
        raise ValueError("Контрольные файлы выйдут за единичный уровень")
    if args.output_dir.exists():
        raise FileExistsError(f"Не перезаписываю существующий контроль: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    order = np.random.default_rng(27182).permutation(("front", "back"))
    for label, name in zip(("A", "B"), order):
        sf.write(str(args.output_dir / f"{label}.wav"), rendered[name] * gains[name], sr, subtype="FLOAT")
    report = {"method": "direct measured HRIR without FOA virtual speakers; whole-file stereo RMS attenuation",
              "front_foa_sha256": hashlib.sha256(args.front_foa.read_bytes()).hexdigest(),
              "back_foa_sha256": hashlib.sha256(args.back_foa.read_bytes()).hexdigest(),
              "hrtf_sha256": hashlib.sha256(args.hrtf.read_bytes()).hexdigest(),
              "sample_rate": sr, "source_samples": len(mono), "hrir_samples": int(hrirs.shape[2]),
              "source_indices": {"front": metadata["source_indices"][0],
                                 "back": metadata["source_indices"][2]},
              "target_rms": target, "files": {
                  label: {"direction": name, "original_rms": rms[name], "gain": gains[name],
                          "peak": float(np.max(np.abs(rendered[name] * gains[name])))}
                  for label, name in zip(("A", "B"), order)}}
    (args.output_dir / "key.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(f"Сохранил A.wav, B.wav и отдельный key.json в {args.output_dir}")


if __name__ == "__main__":
    main()
