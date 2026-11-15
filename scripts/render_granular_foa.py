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
             source_step_ms: float, azimuth_step_deg: float) -> list[Grain]:
    """Расставляет гранулы по времени и меняет их положение вокруг слушателя."""
    if sr <= 0 or not all(np.isfinite(v) and v > 0 for v in (grain_ms, hop_ms, source_step_ms)):
        raise ValueError("Частота и длительности должны быть положительными")
    if not np.isfinite(azimuth_step_deg):
        raise ValueError("Неверный угловой шаг")
    length = round(sr * grain_ms / 1000)
    hop = round(sr * hop_ms / 1000)
    step = round(sr * source_step_ms / 1000)
    if length < 3 or hop < 1 or step < 1 or length > source_length:
        raise ValueError("Размер гранулы или шаг не подходит для исходного сигнала")
    if (source_length - length) // hop + 1 > 10000:
        raise ValueError("Слишком много гранул для первого офлайн-прототипа")
    return [Grain(start, (i * step) % (source_length - length + 1), length,
                  (i * azimuth_step_deg) % 360)
            for i, start in enumerate(range(0, source_length - length + 1, hop))]


def render_foa(source: np.ndarray, events: list[Grain]) -> np.ndarray:
    """Кодирует каждый гранул в ambiX (ACN/SN3D: W, Y, Z, X) до суммирования."""
    if source.ndim != 1 or not np.isfinite(source).all() or not events:
        raise ValueError("Нужен конечный моносигнал и хотя бы один гранул")
    if any(e.output_start < 0 or e.source_start < 0 or e.length < 3
           or e.source_start + e.length > len(source) or not np.isfinite(
               (e.azimuth_deg, e.elevation_deg, e.gain)).all() for e in events):
        raise ValueError("Гранул выходит за пределы сигнала или содержит неверные параметры")
    end = max(e.output_start + e.length for e in events)
    if end > 10 * len(source):
        raise ValueError("Выход слишком длинный для исходного сигнала")
    result = np.zeros((end, 4), dtype=np.float64)
    for e in events:
        az, el = np.deg2rad((e.azimuth_deg, e.elevation_deg))
        direction = np.array((1 / np.sqrt(2), np.cos(el) * np.sin(az),
                              np.sin(el), np.cos(el) * np.cos(az)))
        grain = source[e.source_start:e.source_start + e.length] * np.hanning(e.length) * e.gain
        result[e.output_start:e.output_start + e.length] += grain[:, None] * direction[None, :]
    return result.astype("float32")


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
    args = parser.parse_args()
    x, sr = sf.read(str(args.input), dtype="float32")
    if x.ndim != 1 or not np.isfinite(x).all():
        parser.error("Нужен конечный моносигнал")
    y = reconstruct_once(args.model, x, sr)
    events = schedule(len(y), sr, args.grain_ms, args.hop_ms,
                      args.source_step_ms, args.azimuth_step_deg)
    foa = render_foa(y, events)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(args.output_dir / "rave_reconstruction.wav"), y, sr, subtype="FLOAT")
    sf.write(str(args.output_dir / "granular_foa.wav"), foa, sr, subtype="FLOAT")
    report = {"input": str(args.input), "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
              "model": str(args.model), "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
              "sample_rate": sr, "foa_format": "ambiX ACN/SN3D W,Y,Z,X",
              "seed": 111, "grain_ms": args.grain_ms, "hop_ms": args.hop_ms,
              "source_step_ms": args.source_step_ms, "azimuth_step_deg": args.azimuth_step_deg,
              "events": [asdict(event) for event in events],
              "reconstruction_peak": float(np.max(np.abs(y))),
              "foa_peak": float(np.max(np.abs(foa))), "foa_overrange": bool(np.max(np.abs(foa)) > 1),
              "output_samples": len(foa)}
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "events"}, indent=2))


if __name__ == "__main__":
    main()
