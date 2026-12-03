"""Общие параметры и запуск локального транспорта Python — SuperCollider."""
import queue
import subprocess
import time
from pathlib import Path


ROOT = Path("outputs/rave_streaming")
SC_SCRIPT = Path("scripts/sc/rave_bridge_transport.scd")
SC_EXE = Path(r"C:\Program Files\SuperCollider-3.14.1\sclang.exe")
CHUNK = 2048
SLOTS = 8
PREFILL = 4


def read_process(process: subprocess.Popen, events: queue.Queue, log: Path) -> None:
    with log.open("w", encoding="utf-8") as file:
        for line in process.stdout:
            file.write(line)
            file.flush()
            if "FQP_BRIDGE_" in line or "ERROR" in line:
                events.put(line.strip())


def wait_ready(process: subprocess.Popen, events: queue.Queue,
               timeout: float) -> tuple[int, int]:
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
    raise TimeoutError("Не дождался готовности SuperCollider")
