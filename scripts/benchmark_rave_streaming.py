#!/usr/bin/env python
"""Проверяет последовательный decode musicnet.ts без SC, обучения и смены весов."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from rave_reconstruct import encode_deterministic


MODEL = Path("models/musicnet.ts")
INPUT = Path("outputs/stage1b/iowa_isolated_notes/inputs/piano_C4.wav")
REPORT = Path("outputs/rave_streaming/musicnet_C4_benchmark.json")


def full_latent(z: torch.Tensor, full_size: int, seed: int = 111) -> torch.Tensor:
    """Фиксирует шумовые каналы один раз на всю запись до деления на части."""
    if z.ndim != 3 or z.shape[1] > full_size or z.shape[-1] < 1:
        raise ValueError("Неверная форма латентного кода")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        noise = torch.randn(z.shape[0], full_size - z.shape[1], z.shape[-1])
    return torch.cat((z, noise.to(device=z.device, dtype=z.dtype)), dim=1)


def stream_decode(model, z: torch.Tensor, frames: int) -> tuple[torch.Tensor, list[float]]:
    """Один экземпляр декодера, чанки строго по порядку, без сброса внутреннего кэша."""
    if frames < 1 or z.ndim != 3 or z.shape[-1] < 1:
        raise ValueError("Неверный размер чанка или латентного кода")
    parts = []
    times_ms = []
    with torch.inference_mode():
        for start in range(0, z.shape[-1], frames):
            t0 = time.perf_counter()
            part = model.decode(z[..., start:start + frames], True)
            if z.is_cuda:
                torch.cuda.synchronize(z.device)
            times_ms.append((time.perf_counter() - t0) * 1000)
            parts.append(part.detach().cpu())
    return torch.cat(parts, dim=-1), times_ms


def compare_audio(reference: torch.Tensor, streamed: torch.Tensor) -> dict:
    if reference.shape != streamed.shape or reference.numel() == 0:
        raise ValueError("Размеры результата различаются")
    a = reference.numpy().astype("float64")
    b = streamed.numpy().astype("float64")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or np.linalg.norm(a) < 1e-8:
        raise ValueError("Пустое или неконечное аудио")
    return {"relative_error": float(np.linalg.norm(a - b) / np.linalg.norm(a)),
            "max_absolute_difference": float(np.max(np.abs(a - b))),
            "reference_peak": float(np.max(np.abs(a)))}


def benchmark(model_path: Path, input_path: Path, device: str,
              frame_sizes: tuple[int, ...] = (1, 2, 4, 8, 16)) -> dict:
    torch.set_num_threads(2)
    model = torch.jit.load(str(model_path), map_location=device).eval()
    audio, sr = sf.read(input_path, dtype="float32")
    if audio.ndim != 1 or not np.isfinite(audio).all() or sr != int(model.sr):
        raise ValueError("Нужен конечный моноисточник с частотой модели")
    with torch.inference_mode():
        z = encode_deterministic(model, torch.from_numpy(audio.copy()).to(device).reshape(1, 1, -1))
        complete = full_latent(z, int(model.full_latent_size))
        reference = model.decode(complete, True).detach().cpu()
        if device == "cuda":
            torch.cuda.synchronize()
    frame_samples = int(model.decode_params[1])
    results = []
    for frames in frame_sizes:
        fresh = torch.jit.load(str(model_path), map_location=device).eval()
        streamed, durations = stream_decode(fresh, complete, frames)
        quality = compare_audio(reference, streamed)
        steady = durations[2:] if len(durations) > 2 else durations[1:]
        results.append({
            "frames_per_chunk": frames,
            "audio_per_chunk_ms": frames * frame_samples / sr * 1000,
            "chunks": len(durations), "startup_decode_ms": durations[0],
            "steady_median_decode_ms": float(np.median(steady)) if steady else None,
            "steady_p95_decode_ms": float(np.percentile(steady, 95)) if steady else None,
            **quality,
        })
    return {
        "model": str(model_path), "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        "input": str(input_path), "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "device": device, "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "sample_rate": sr, "latent_frames": int(z.shape[-1]),
        "latent_channels": int(z.shape[1]), "full_latent_channels": int(complete.shape[1]),
        "samples_per_frame": frame_samples, "seed": 111,
        "noise": "Один полный шумовой латентный массив; при чанках не пересоздаётся",
        "decoder": "Свежий экземпляр на размер чанка; состояние сохраняется между последовательными чанками",
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args()
    report = benchmark(args.model, args.input, args.device)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
