#!/usr/bin/env python
"""Запускает отдельное окно SC с непрерывным декодированием фиксированной Iowa C4."""
import argparse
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

from benchmark_rave_streaming import INPUT, MODEL, full_latent
from osc_bridge import message, parse, set_buffer
from rave_reconstruct import encode_deterministic
from test_rave_sc_transport import CHUNK, PREFILL, ROOT, SC_EXE, SC_SCRIPT, SLOTS, _read_process, _ready


def run(device: str, model_path: Path, input_path: Path, sc_exe: Path,
        silent: bool = False, max_seconds: float | None = None,
        gui_test: bool = False) -> dict:
    torch.set_num_threads(2)
    audio, sr = sf.read(input_path, dtype="float32")
    if sr != 44100 or audio.ndim != 1 or len(audio) != 64 * CHUNK or not np.isfinite(audio).all():
        raise ValueError("Этот режим принимает только 64 кадра моно Iowa C4 44100 Гц")
    if not sc_exe.is_file() or not model_path.is_file():
        raise FileNotFoundError("Не найден SuperCollider 3.14.1 или models/musicnet.ts")
    encoder = torch.jit.load(str(model_path), map_location=device).eval()
    with torch.inference_mode():
        latent = full_latent(
            encode_deterministic(encoder, torch.from_numpy(audio.copy()).to(device).reshape(1, 1, -1)),
            int(encoder.full_latent_size),
        )
    if latent.shape[-1] != 64:
        raise ValueError("Непредвиденное число латентных кадров")
    del encoder
    decoder = torch.jit.load(str(model_path), map_location=device).eval()
    ROOT.mkdir(parents=True, exist_ok=True)
    events: queue.Queue[str] = queue.Queue()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("127.0.0.1", 0))
        env = os.environ.copy()
        env.update(FQP_BRIDGE_PORT=str(sock.getsockname()[1]), FQP_BRIDGE_GUI="1",
                   FQP_BRIDGE_VOLUME="0" if silent else "0.06",
                   FQP_BRIDGE_GUI_TEST="1" if gui_test else "0")
        process = subprocess.Popen([str(sc_exe), "-D", str(SC_SCRIPT.resolve())],
                                   cwd=Path.cwd(), env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, errors="replace")
        threading.Thread(target=_read_process, args=(
            process, events, ROOT / "live_sclang.log"), daemon=True).start()
        sent = 0
        ticks = 0
        late = 0
        levels = None
        try:
            bufnum, lang_port = _ready(process, events, 30)
            server = ("127.0.0.1", 57110)
            language = ("127.0.0.1", lang_port)

            def send_chunk(index: int) -> None:
                # Повторяется один закодированный 3-секундный источник; экземпляр декодера
                # и его состояние НЕ сбрасываются на границе повторения.
                with torch.inference_mode():
                    part = decoder.decode(latent[..., index % 64:index % 64 + 1], True)
                    if device == "cuda":
                        torch.cuda.synchronize()
                pcm = part.detach().cpu().reshape(-1).numpy().astype("float32")
                if pcm.shape != (CHUNK,) or not np.isfinite(pcm).all():
                    raise ValueError("Декодер вернул некорректный блок")
                sock.sendto(set_buffer(bufnum, index, pcm, CHUNK, SLOTS), server)

            for index in range(PREFILL):
                send_chunk(index)
                sent += 1
            sock.sendto(message("/sync", 31416), server)
            sock.settimeout(10)
            while True:
                address, args = parse(sock.recvfrom(65536)[0])
                if address == "/synced" and args == (31416,):
                    break
            sock.sendto(message("/fqp/bridge_start", 64), language)
            started = time.monotonic()
            print("Поток запущен. Закройте окно SC для завершения; Ctrl+C — аварийная остановка.",
                  flush=True)
            while process.poll() is None:
                if max_seconds is not None and time.monotonic() - started >= max_seconds:
                    break
                sock.settimeout(0.5)
                try:
                    address, args = parse(sock.recvfrom(65536)[0])
                except socket.timeout:
                    continue
                if address == "/fqp/quit":
                    levels = tuple(float(value) for value in args)
                    break
                if address != "/fqp/need":
                    continue
                tick = int(args[0])
                if tick != ticks + 1:
                    raise RuntimeError(f"Потеря отметки SC: {ticks} → {tick}")
                ticks = tick
                target = tick + PREFILL - 1
                if target - sent >= SLOTS - 1:
                    late += 1
                    raise RuntimeError("Буфер отстал от аудиодвижка; поток остановлен")
                while sent <= target:
                    send_chunk(sent)
                    sent += 1
            if gui_test and "FQP_BRIDGE_GUI_SWITCHED" not in (
                    ROOT / "live_sclang.log").read_text(encoding="utf-8"):
                raise RuntimeError("Проверка кнопок и ползунков окна не завершилась")
            if gui_test and (levels is None or len(levels) != 3 or min(levels) < 1e-5):
                raise RuntimeError(f"Нет FOA и двух бинауральных каналов в GUI: {levels}")
            return {"chunks_sent": sent, "ticks": ticks, "late": late,
                    "seconds": round(time.monotonic() - started, 2),
                    "foa_and_ear_peaks": levels, "silent": silent}
        finally:
            if process.poll() is None:
                # Только дочерний sclang и его scsynth; не завершать сервер IDE пользователя.
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                               capture_output=True, check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--sclang", type=Path, default=SC_EXE)
    parser.add_argument("--listen", action="store_true",
                        help="Разрешить начальную громкость 0.06; без флага звук выключен")
    parser.add_argument("--max-seconds", type=float, default=None,
                        help="Автоматически завершить после N секунд (проверка)")
    parser.add_argument("--gui-test", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    print(run(args.device, args.model, args.input, args.sclang, not args.listen,
              args.max_seconds, args.gui_test))
