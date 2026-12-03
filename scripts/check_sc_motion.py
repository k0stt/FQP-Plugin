#!/usr/bin/env python
"""Проверяет фактическое расписание гранул и направление FOA по аудиомаркерам scsynth."""
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from render_granular_foa import Grain, render_foa


def check_motion(foa: np.ndarray, markers: np.ndarray, source: np.ndarray,
                 sr: int = 44100) -> dict:
    if (sr != 44100 or foa.ndim != 2 or foa.shape[1] != 4
            or markers.ndim != 1 or len(markers) != len(foa)
            or source.ndim != 1 or not np.isfinite(foa).all()
            or not np.isfinite(markers).all() or not np.isfinite(source).all()):
        raise ValueError("Нужны конечные записи FOA, моно-маркеров и моно-источника при 44100 Гц")
    starts = np.flatnonzero(markers > .5)
    if not 19 <= len(starts) <= 22 or not np.allclose(markers[starts], 1, atol=1e-5):
        raise ValueError("Неполная последовательность стартовых маркеров гранул")
    hops_ms = np.diff(starts) * 1000 / sr
    if np.any(np.abs(hops_ms - 60) > 15) or abs(float(np.mean(hops_ms)) - 60) > 5:
        raise ValueError("Реальный шаг гранул сильно расходится с 60 мс")
    length = int(np.floor(sr * .120 + .5))
    # В sclang round(1984.5) -> 1985 (в отличие от банковского округления Python).
    step = int(np.floor(sr * .045 + .5))
    events = [Grain(int(start), i * step, length, (i * 30) % 360)
              for i, start in enumerate(starts)]
    reference = render_foa(source.astype("float32"), events, bounded_overlap=False)
    if len(reference) > len(foa) or np.linalg.norm(reference) < 1e-8:
        raise ValueError("Эталон движения не помещается в запись")
    relative_error = float(np.linalg.norm(foa[:len(reference)] - reference)
                           / np.linalg.norm(reference))
    if relative_error > .005:
        raise ValueError("Записанные гранулы и направления не совпадают с фактическим расписанием")
    return {
        "events": len(starts), "azimuth_degrees": [event.azimuth_deg for event in events],
        "hop_ms_min": float(np.min(hops_ms)), "hop_ms_mean": float(np.mean(hops_ms)),
        "hop_ms_max": float(np.max(hops_ms)), "relative_foa_error": relative_error,
    }


if __name__ == "__main__":
    root = Path("outputs/sc_validation")
    foa_path = root / "motion_raw_foa.wav"
    marker_path = root / "motion_markers.wav"
    source_path = Path("data/sc_prototype/source_piano_C4.wav")
    foa, sr = sf.read(foa_path, always_2d=True)
    markers, marker_sr = sf.read(marker_path)
    source, source_sr = sf.read(source_path)
    if sr != marker_sr or sr != source_sr:
        raise ValueError("Частоты контрольных файлов различаются")
    report = check_motion(foa, markers, source, sr)
    for label, path in (("foa", foa_path), ("markers", marker_path), ("source", source_path)):
        report[label + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / "motion_check.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
