#!/usr/bin/env python
"""Беззвучный сквозной опыт: RAVE decode во время работы scsynth -> OSC -> PCM."""
import argparse
import hashlib
import json
import os
import queue
import socket
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import fftconvolve

from benchmark_rave_streaming import INPUT, MODEL, full_latent
from check_sc_capture import compare_convolution
from decode_foa_binaural import load_hrirs, virtual_speakers
from fetch_sadie_hrtf import SOFA_NAME
from osc_bridge import message, parse, set_buffer
from rave_reconstruct import encode_deterministic
from render_granular_foa import Grain, render_foa


ROOT = Path("outputs/rave_streaming")
SC_SCRIPT = Path("scripts/sc/rave_bridge_transport.scd")
SC_EXE = Path(r"C:\Program Files\SuperCollider-3.14.1\sclang.exe")
CHUNK = 2048
SLOTS = 8
PREFILL = 4


def _read_process(process: subprocess.Popen, events: queue.Queue, log: Path) -> None:
    with log.open("w", encoding="utf-8") as file:
        for line in process.stdout:
            file.write(line)
            file.flush()
            if "FQP_BRIDGE_" in line or "ERROR" in line:
                events.put(line.strip())


def _ready(process: subprocess.Popen, events: queue.Queue, timeout: float) -> tuple[int, int]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"sclang завершился до запуска: {process.returncode}")
        try:
            line = events.get(timeout=min(0.5, max(.01, deadline - time.monotonic())))
        except queue.Empty:
            continue
        if line.startswith("FQP_BRIDGE_READY "):
            _, buf, port = line.split()
            return int(buf), int(port)
        if line.startswith("ERROR"):
            raise RuntimeError(line)
    raise TimeoutError("Не дождался FQP_BRIDGE_READY")


def _recv(sock: socket.socket, timeout: float) -> tuple[str, tuple[int | float, ...]]:
    sock.settimeout(timeout)
    packet, _ = sock.recvfrom(65536)
    return parse(packet)


def run(model_path: Path, input_path: Path, sc_exe: Path, device: str,
        listen: bool = False) -> dict:
    torch.set_num_threads(2)
    ROOT.mkdir(parents=True, exist_ok=True)
    data, sr = sf.read(input_path, dtype="float32")
    if sr != 44100 or data.ndim != 1 or len(data) % CHUNK:
        raise ValueError("Для контроля нужен конечный моно-WAV 44100 Гц длиной кратно 2048")
    if not np.isfinite(data).all() or len(data) != 64 * CHUNK:
        raise ValueError("Эта проверка пока принимает только 64 кадра (2,97 с)")
    encoder = torch.jit.load(str(model_path), map_location=device).eval()
    with torch.inference_mode():
        z = encode_deterministic(encoder, torch.from_numpy(data).to(device).reshape(1, 1, -1))
        complete = full_latent(z, int(encoder.full_latent_size))
    if complete.shape[-1] != len(data) // CHUNK:
        raise ValueError("Неожиданная длина латентного кода")
    # Кодер и декодер отделены: следующий экземпляр работает в ходе передачи и хранит свой кэш.
    del encoder
    decoder = torch.jit.load(str(model_path), map_location=device).eval()
    received = queue.Queue()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        label = f"{device}_{'listen' if listen else 'silent'}"
        env = os.environ.copy()
        env["FQP_BRIDGE_PORT"] = str(port)
        env["FQP_BRIDGE_LABEL"] = label
        env["FQP_BRIDGE_VOLUME"] = "0.08" if listen else "0"
        process = subprocess.Popen([str(sc_exe), "-D", str(SC_SCRIPT.resolve())],
                                   cwd=Path.cwd(), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        reader = threading.Thread(target=_read_process, args=(
            process, received, ROOT / f"bridge_{label}_sclang.log"), daemon=True)
        reader.start()
        try:
            bufnum, lang_port = _ready(process, received, 30)
            server = ("127.0.0.1", 57110)
            language = ("127.0.0.1", lang_port)
            parts = []
            decode_times = []

            def send_chunk(index: int) -> None:
                t0 = time.perf_counter()
                with torch.inference_mode():
                    audio = decoder.decode(complete[..., index:index + 1], True)
                    if device == "cuda":
                        torch.cuda.synchronize()
                decode_times.append((time.perf_counter() - t0) * 1000)
                samples = audio.detach().cpu().squeeze().numpy().astype("float32")
                if samples.shape != (CHUNK,) or not np.isfinite(samples).all():
                    raise ValueError(f"Декодер вернул неверный блок {index}")
                parts.append(samples.copy())
                sock.sendto(set_buffer(bufnum, index, samples, CHUNK, SLOTS), server)

            for index in range(PREFILL):
                send_chunk(index)
            sock.sendto(message("/sync", 31415), server)
            deadline = time.monotonic() + 10
            while True:
                address, args = _recv(sock, max(.01, deadline - time.monotonic()))
                if address == "/synced" and args == (31415,):
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("scsynth не подтвердил заполнение кольцевого буфера")
            sock.sendto(message("/fqp/bridge_start", int(complete.shape[-1])), language)
            ticks = []
            deadline = time.monotonic() + len(data) / sr + 15
            while time.monotonic() < deadline:
                address, args = _recv(sock, min(2, max(.01, deadline - time.monotonic())))
                if address == "/fqp/done":
                    break
                if address != "/fqp/need":
                    continue
                tick = int(args[0])
                ticks.append(tick)
                target = min(tick + PREFILL - 1, int(complete.shape[-1]) - 1)
                while len(parts) <= target:
                    if target - len(parts) >= SLOTS - 1:
                        raise RuntimeError("Python отстал от считывающего буфера")
                    send_chunk(len(parts))
            else:
                raise TimeoutError("scsynth не завершил запись")
            process.wait(timeout=10)
            if process.returncode:
                raise RuntimeError(f"sclang завершился с кодом {process.returncode}")
            reference = np.concatenate(parts)
            if len(reference) != len(data):
                raise RuntimeError("Не все блоки RAVE отправлены")
            reference_path = ROOT / f"bridge_{label}_reference.wav"
            capture_path = ROOT / f"bridge_{label}_capture.wav"
            report_path = ROOT / f"bridge_{label}_test.json"
            sf.write(reference_path, reference, sr, subtype="FLOAT")
            capture, capture_sr = sf.read(capture_path, dtype="float32")
            if capture_sr != sr or capture.ndim != 1 or len(capture) < len(reference):
                raise ValueError("Неполная запись кольцевого буфера")
            error = float(np.linalg.norm(capture[:len(reference)] - reference)
                          / np.linalg.norm(reference))
            foa_path = ROOT / f"bridge_{label}_foa.wav"
            binaural_path = ROOT / f"bridge_{label}_binaural.wav"
            marker_path = ROOT / f"bridge_{label}_markers.wav"
            foa, foa_sr = sf.read(foa_path, always_2d=True)
            binaural, binaural_sr = sf.read(binaural_path, always_2d=True)
            markers, marker_sr = sf.read(marker_path)
            if ((foa_sr, binaural_sr, marker_sr) != (sr, sr, sr)
                    or foa.shape != (len(capture), 4)
                    or binaural.shape != (len(capture), 2)
                    or len(markers) != len(capture)):
                raise ValueError("Неполная запись FOA/HRIR/маркеров")
            starts = np.flatnonzero(markers > .5)
            if len(starts) != 60:
                raise ValueError(f"Вместо 60 гранул записано {len(starts)}")
            events = [Grain(int(start), (i + 2) * CHUNK, round(.12 * sr),
                            (i * 30) % 360) for i, start in enumerate(starts)]
            expected_foa = render_foa(reference, events)
            foa_error = float(np.linalg.norm(foa[:len(expected_foa)] - expected_foa)
                              / np.linalg.norm(expected_foa))
            if foa_error > .005:
                raise ValueError("FOA-гранулы из потока не совпадают с Python-эталоном")
            hrtf = Path("data/hrtf") / SOFA_NAME
            hrirs, _ = load_hrirs(hrtf, sr)
            speakers = virtual_speakers(foa)
            ears = [compare_convolution(
                binaural[:, ear],
                sum(fftconvolve(speakers[:, i], hrirs[i, ear]) for i in range(6)))
                for ear in range(2)]
            result = {
                "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
                "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
                "device": device, "audio_chunks": len(parts), "server_ticks": len(ticks),
                "physical_output_volume": 0.08 if listen else 0,
                "tick_sequence_complete": ticks == list(range(1, len(parts) + 1)),
                "decode_startup_ms": decode_times[0],
                "decode_steady_median_ms": float(np.median(decode_times[2:])),
                "decode_steady_p95_ms": float(np.percentile(decode_times[2:], 95)),
                "recorded_relative_error": error,
                "granules": len(starts), "foa_relative_error": foa_error,
                "granule_interval_ms_min": float(np.min(np.diff(starts)) / sr * 1000),
                "granule_interval_ms_max": float(np.max(np.diff(starts)) / sr * 1000),
                "binaural_check": ears,
                "hrtf_sha256": hashlib.sha256(hrtf.read_bytes()).hexdigest(),
                "capture_sha256": hashlib.sha256(capture_path.read_bytes()).hexdigest(),
                "reference_sha256": hashlib.sha256(reference_path.read_bytes()).hexdigest(),
                "foa_sha256": hashlib.sha256(foa_path.read_bytes()).hexdigest(),
                "binaural_sha256": hashlib.sha256(binaural_path.read_bytes()).hexdigest(),
                "markers_sha256": hashlib.sha256(marker_path.read_bytes()).hexdigest(),
            }
            report_path.write_text(json.dumps(result, indent=2) + "\n")
            if error > .005 or not result["tick_sequence_complete"]:
                raise ValueError(f"Потери OSC/расхождение с декодером; см. {report_path}")
            return result
        finally:
            if process.poll() is None:
                # Только процесс, запущенный этим тестом; не трогаем чужой SuperCollider IDE.
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               capture_output=True, check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--sclang", type=Path, default=SC_EXE)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--listen", action="store_true",
                        help="Явно включить тихий трёхсекундный выход на наушники; по умолчанию немой тест")
    args = parser.parse_args()
    print(json.dumps(run(args.model, args.input, args.sclang, args.device, args.listen), indent=2))
