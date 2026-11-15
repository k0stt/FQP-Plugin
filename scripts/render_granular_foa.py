#!/usr/bin/env python
"""Строит офлайн-черновик цепочки RAVE → гранулы → амбисоника первого порядка."""
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from rave_reconstruct import encode_deterministic


@dataclass(frozen=True)
class Grain:
    output_start: int
    source_start: int
    length: int
    azimuth_deg: float
    elevation_deg: float = 0.0
    gain: float = 1.0


def schedule(source_length: int, sr: int, grain_ms: float, hop_ms: float,
             source_step_ms: float, azimuth_step_deg: float, azimuth_start_deg: float = 0,
             elevation_deg: float = 0) -> list[Grain]:
    """Расставляет гранулы по времени и меняет их положение вокруг слушателя."""
    if sr <= 0 or not all(np.isfinite(v) and v > 0 for v in (grain_ms, hop_ms, source_step_ms)):
        raise ValueError("Частота и длительности должны быть положительными")
    if not np.isfinite((azimuth_step_deg, azimuth_start_deg, elevation_deg)).all() or abs(elevation_deg) > 90:
        raise ValueError("Неверное направление")
    length = round(sr * grain_ms / 1000)
    hop = round(sr * hop_ms / 1000)
    step = round(sr * source_step_ms / 1000)
    if length < 3 or hop < 1 or step < 1 or length > source_length:
        raise ValueError("Размер гранулы или шаг не подходит для исходного сигнала")
    if (source_length - length) // hop + 1 > 10000:
        raise ValueError("Слишком много гранул для первого офлайн-прототипа")
    return [Grain(start, (i * step) % (source_length - length + 1), length,
                  (azimuth_start_deg + i * azimuth_step_deg) % 360, elevation_deg)
            for i, start in enumerate(range(0, source_length - length + 1, hop))]


def render_foa(source: np.ndarray, events: list[Grain], bounded_overlap: bool = True) -> np.ndarray:
    """Кодирует каждый гранул в ambiX (ACN/SN3D: W, Y, Z, X) до суммирования."""
    if source.ndim != 1 or not np.isfinite(source).all() or not events:
        raise ValueError("Нужен конечный моносигнал и хотя бы один гранул")
    if any(e.output_start < 0 or e.source_start < 0 or e.length < 3
           or e.source_start + e.length > len(source) or not np.isfinite(
               (e.azimuth_deg, e.elevation_deg, e.gain)).all() or abs(e.elevation_deg) > 90
           for e in events):
        raise ValueError("Гранул выходит за пределы сигнала или содержит неверные параметры")
    end = max(e.output_start + e.length for e in events)
    if end > 10 * len(source):
        raise ValueError("Выход слишком длинный для исходного сигнала")
    result = np.zeros((end, 4), dtype=np.float64)
    overlap = np.zeros(end, dtype=np.float64) if bounded_overlap else None
    for e in events:
        az, el = np.deg2rad((e.azimuth_deg, e.elevation_deg))
        direction = np.array((1 / np.sqrt(2), np.cos(el) * np.sin(az),
                              np.sin(el), np.cos(el) * np.cos(az)))
        window = np.hanning(e.length)
        grain = source[e.source_start:e.source_start + e.length] * window * e.gain
        result[e.output_start:e.output_start + e.length] += grain[:, None] * direction[None, :]
        if overlap is not None:
            overlap[e.output_start:e.output_start + e.length] += window * abs(e.gain)
    if overlap is not None:
        result /= np.maximum(overlap[:, None], 1)
    return result.astype("float32")


def estimate_direction(foa: np.ndarray) -> tuple[float, float]:
    """Оценивает направление одного неподвижного источника по каналам FOA."""
    if foa.ndim != 2 or foa.shape[1] != 4 or not np.isfinite(foa).all():
        raise ValueError("Нужен конечный четырёхканальный FOA")
    w, y, z, x = foa.T.astype(np.float64)
    vector = np.array((np.dot(w, x), np.dot(w, y), np.dot(w, z)))
    if np.linalg.norm(vector) < 1e-12:
        raise ValueError("Нельзя определить направление тихого сигнала")
    return (float(np.rad2deg(np.arctan2(vector[1], vector[0])) % 360),
            float(np.rad2deg(np.arctan2(vector[2], np.hypot(*vector[:2])))))


def stereo_monitor(foa: np.ndarray) -> np.ndarray:
    """Делает стереофайл для проверки лево/право; это не бинауральный декодер."""
    if foa.ndim != 2 or foa.shape[1] != 4 or not np.isfinite(foa).all():
        raise ValueError("Нужен конечный четырёхканальный FOA")
    mono = foa[:, 0] * np.sqrt(2)
    side = foa[:, 1]
    return np.column_stack(((mono + side) / 2, (mono - side) / 2)).astype("float32")


def reconstruct_once(model_path: Path, x: np.ndarray, sr: int) -> np.ndarray:
    """Загружает модель заново, чтобы состояние прежних вызовов не влияло на выход."""
    torch.set_num_threads(2)
    model = torch.jit.load(str(model_path), map_location="cpu").eval()
    if int(model.sr) != sr:
        raise ValueError("Частота входа не совпадает с частотой модели")
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.manual_seed(111)
        z = encode_deterministic(model, torch.from_numpy(x.copy()).reshape(1, 1, -1))
        y = model.decode(z, True).squeeze().numpy().copy()
    if len(y) != len(x) or not np.isfinite(y).all():
        raise ValueError("Модель вернула неверный сигнал")
    return y


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("models/musicnet.ts"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--grain-ms", type=float, default=120)
    parser.add_argument("--hop-ms", type=float, default=60)
    parser.add_argument("--source-step-ms", type=float, default=45)
    parser.add_argument("--azimuth-step-deg", type=float, default=30)
    parser.add_argument("--azimuth-start-deg", type=float, default=0)
    parser.add_argument("--elevation-deg", type=float, default=0)
    parser.add_argument("--raw-overlap", action="store_true", help="не ограничивать сумму огибающих")
    args = parser.parse_args()
    x, sr = sf.read(str(args.input), dtype="float32")
    if x.ndim != 1 or not np.isfinite(x).all():
        parser.error("Нужен конечный моносигнал")
    y = reconstruct_once(args.model, x, sr)
    events = schedule(len(y), sr, args.grain_ms, args.hop_ms,
                      args.source_step_ms, args.azimuth_step_deg,
                      args.azimuth_start_deg, args.elevation_deg)
    foa = render_foa(y, events, bounded_overlap=not args.raw_overlap)
    stereo = stereo_monitor(foa)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output_dir / "rave_reconstruction.wav"), y, sr, subtype="FLOAT")
    sf.write(str(args.output_dir / "granular_foa.wav"), foa, sr, subtype="FLOAT")
    sf.write(str(args.output_dir / "stereo_monitor.wav"), stereo, sr, subtype="FLOAT")
    report = {"input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "model": str(args.model), "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "sample_rate": sr, "foa_format": "ambiX ACN/SN3D W,Y,Z,X",
              "seed": 111, "grain_ms": args.grain_ms, "hop_ms": args.hop_ms,
              "source_step_ms": args.source_step_ms, "azimuth_step_deg": args.azimuth_step_deg,
              "azimuth_start_deg": args.azimuth_start_deg, "elevation_deg": args.elevation_deg,
              "overlap_mode": "raw" if args.raw_overlap else "bounded_envelope_sum",
              "stereo_monitor": "W/Y left-right preview only; no HRTF or front-back localization",
              "events": [asdict(event) for event in events],
              "reconstruction_peak": float(np.max(np.abs(y))),
              "foa_peak": float(np.max(np.abs(foa))), "foa_overrange": bool(np.max(np.abs(foa)) > 1),
              "stereo_monitor_peak": float(np.max(np.abs(stereo))),
              "stereo_monitor_overrange": bool(np.max(np.abs(stereo)) > 1),
              "output_samples": len(foa)}
    if len({(event.azimuth_deg, event.elevation_deg) for event in events}) == 1:
        measured_az, measured_el = estimate_direction(foa)
        expected_az, expected_el = events[0].azimuth_deg, events[0].elevation_deg
        az_a, az_b, el_a, el_b = np.deg2rad((measured_az, expected_az, measured_el, expected_el))
        cosine = np.sin(el_a) * np.sin(el_b) + np.cos(el_a) * np.cos(el_b) * np.cos(az_a - az_b)
        report["static_direction_check"] = {
            "measured_azimuth_deg": measured_az, "measured_elevation_deg": measured_el,
            "angular_error_deg": float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "events"}, indent=2))


if __name__ == "__main__":
    main()
