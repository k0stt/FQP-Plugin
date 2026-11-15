#!/usr/bin/env python
"""Декодирует ambiX FOA в наушники через шесть измеренных HRIR."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from fetch_sadie_hrtf import SOFA_NAME, SOFA_SHA256


# Порядок виртуальных источников: впереди, слева, сзади, справа, сверху, снизу.
DIRECTIONS = np.array(((1, 0, 0), (0, 1, 0), (-1, 0, 0),
                       (0, -1, 0), (0, 0, 1), (0, 0, -1)), dtype=np.float64)


def text(value) -> str:
    return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value)


def virtual_speakers(foa: np.ndarray) -> np.ndarray:
    """Раскладывает W,Y,Z,X на шесть направлений первого порядка."""
    if foa.ndim != 2 or foa.shape[1] != 4 or not np.isfinite(foa).all():
        raise ValueError("Нужен конечный FOA в порядке W,Y,Z,X")
    xyz = foa[:, (3, 1, 2)].astype(np.float64)
    return np.sqrt(2) / 6 * foa[:, 0:1] + .5 * xyz @ DIRECTIONS.T


def load_hrirs(path: Path, sr: int) -> tuple[np.ndarray, dict]:
    """Берёт измерения шести направлений; частоты SOFA и FOA должны совпадать."""
    with h5py.File(path, "r") as sofa:
        if text(sofa.attrs.get("Conventions")) != "SOFA" or text(sofa.attrs.get("SOFAConventions")) != "SimpleFreeFieldHRIR":
            raise ValueError("Нужен SOFA формата SimpleFreeFieldHRIR")
        positions = sofa["SourcePosition"][()]
        ir = sofa["Data.IR"]
        sampling_rate = sofa["Data.SamplingRate"][()]
        delay = sofa["Data.Delay"][()]
        receiver = sofa["ReceiverPosition"][()]
        if (text(sofa["SourcePosition"].attrs.get("Type")) != "spherical" or
                text(sofa["SourcePosition"].attrs.get("Units")) != "degree, degree, metre" or
                positions.ndim != 2 or positions.shape[1] != 3 or ir.ndim != 3 or
                ir.shape[0] != len(positions) or ir.shape[1] != 2 or ir.shape[2] < 2 or
                sampling_rate.size != 1 or float(sampling_rate[0]) != sr or
                not np.allclose(delay, 0) or receiver.shape != (2, 3, 1) or
                receiver[0, 1, 0] <= receiver[1, 1, 0]):
            raise ValueError("Неверный формат, частота, задержка или порядок ушей SOFA")
        az, el = np.deg2rad((positions[:, 0], positions[:, 1]))
        measured = np.stack((np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)), axis=1)
        indices = []
        errors = []
        for direction in DIRECTIONS:
            angles = np.rad2deg(np.arccos(np.clip(measured @ direction, -1, 1)))
            index = int(np.argmin(angles))
            if angles[index] > 1:
                raise ValueError("Нет измерения нужного направления с точностью до 1°")
            indices.append(index)
            errors.append(float(angles[index]))
        hrirs = np.stack([ir[index, :, :] for index in indices]).astype(np.float64)
        license_text = sofa.attrs.get("License", b"")
    if not np.isfinite(hrirs).all():
        raise ValueError("В HRIR есть неконечные значения")
    return hrirs, {"source_indices": indices, "direction_errors_deg": errors,
                   "license_in_file": text(license_text)}


def decode_binaural(foa: np.ndarray, hrirs: np.ndarray) -> np.ndarray:
    """Свёртывает шесть виртуальных источников с HRIR каждого уха."""
    if hrirs.ndim != 3 or hrirs.shape[:2] != (6, 2) or hrirs.shape[2] < 2 or not np.isfinite(hrirs).all():
        raise ValueError("Нужны шесть конечных пар HRIR")
    speakers = virtual_speakers(foa)
    output = np.zeros((len(foa) + hrirs.shape[2] - 1, 2), dtype=np.float64)
    for i in range(6):
        for ear in range(2):
            output[:, ear] += fftconvolve(speakers[:, i], hrirs[i, ear], mode="full")
    return output.astype("float32")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--foa", type=Path, required=True)
    parser.add_argument("--hrtf", type=Path, default=Path("data/hrtf") / SOFA_NAME)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    foa, sr = sf.read(str(args.foa), dtype="float32", always_2d=True)
    hrirs, metadata = load_hrirs(args.hrtf, sr)
    raw = decode_binaural(foa, hrirs)
    peak = float(np.max(np.abs(raw)))
    gain = min(1.0, .9 / peak) if peak > 0 else 1.0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output_dir / "binaural_listen.wav"), raw * gain, sr, subtype="FLOAT")
    digest = hashlib.sha256(args.hrtf.read_bytes()).hexdigest()
    report = {"foa": str(args.foa), "foa_sha256": hashlib.sha256(args.foa.read_bytes()).hexdigest(),
              "hrtf": str(args.hrtf), "hrtf_sha256": digest,
              "hrtf_source": "SADIE II H17, https://doi.org/10.5281/zenodo.12092466" if digest == SOFA_SHA256 else None,
              "sample_rate": sr, "foa_format": "ambiX ACN/SN3D W,Y,Z,X",
              "virtual_speakers": "front,left,back,right,up,down",
              "hrir_samples": int(hrirs.shape[2]), "output_samples": len(raw),
              "raw_peak": peak, "listening_gain": gain,
              "listening_peak": float(np.max(np.abs(raw * gain))), **metadata}
    (args.output_dir / "binaural_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
