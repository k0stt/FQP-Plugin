#!/usr/bin/env python
"""Сравнивает записанный FOA-гранул SuperCollider с исходной реконструкцией."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import correlate, fftconvolve

from decode_foa_binaural import load_hrirs, virtual_speakers
from fetch_sadie_hrtf import SOFA_NAME
from render_granular_foa import Grain, render_foa


def check_capture(foa: np.ndarray, source: np.ndarray, sr: int,
                  source_start: int = 16000, duration: float = .12) -> dict:
    if (sr != 44100 or foa.ndim != 2 or foa.shape[1] != 4 or
            source.ndim != 1 or not np.isfinite(foa).all() or
            not np.isfinite(source).all()):
        raise ValueError("Нужны конечные FOA W,Y,Z,X и моноисточник при 44100 Гц")
    length = round(sr * duration)
    if length < 3 or source_start < 0 or source_start + length > len(source) or len(foa) < length:
        raise ValueError("Гранул выходит за пределы данных")
    expected = source[source_start:source_start + length] * np.hanning(length)
    if np.linalg.norm(expected) < 1e-8:
        raise ValueError("Контрольный фрагмент слишком тихий")
    w, y, z, x = foa.T.astype(np.float64)
    correlation = correlate(y, expected, mode="valid", method="fft")
    offset = int(np.argmax(np.abs(correlation)))
    observed = y[offset:offset + length]
    scale = float(np.dot(observed, expected) / np.dot(expected, expected))
    relative_error = float(np.linalg.norm(observed - expected) / np.linalg.norm(expected))
    w_reference = observed / np.sqrt(2)
    channel_error = float(max(np.max(np.abs(w[offset:offset + length] - w_reference)),
                              np.max(np.abs(x)), np.max(np.abs(z))))
    if abs(scale - 1) > .02 or relative_error > .005 or channel_error > 1e-5:
        raise ValueError("SC FOA не совпадает с тестовым левым гранулом")
    return {"sample_rate": sr, "offset_samples": offset, "waveform_scale": scale,
            "relative_waveform_error": relative_error, "channel_max_error": channel_error,
            "peak_foa": float(np.max(np.abs(foa)))}


def check_overlap(foa: np.ndarray, source: np.ndarray, sr: int,
                  source_start: int = 16000, duration: float = .12) -> dict:
    if (sr != 44100 or foa.ndim != 2 or foa.shape[1] != 4 or
            source.ndim != 1 or not np.isfinite(foa).all() or not np.isfinite(source).all()):
        raise ValueError("Нужны конечные FOA W,Y,Z,X и моноисточник при 44100 Гц")
    length = round(sr * duration)
    if length < 3 or source_start < 0 or source_start + length > len(source) or len(foa) < length:
        raise ValueError("Гранул выходит за пределы данных")
    reference = render_foa(source.astype("float32"), [
        Grain(0, source_start, length, 0), Grain(0, source_start, length, 90)])
    if np.linalg.norm(reference) < 1e-8:
        raise ValueError("Контрольный фрагмент слишком тихий")
    correlation = correlate(foa[:, 1], reference[:, 1], mode="valid", method="fft")
    offset = int(np.argmax(np.abs(correlation)))
    observed = foa[offset:offset + length]
    relative_error = float(np.linalg.norm(observed - reference) / np.linalg.norm(reference))
    if relative_error > .005:
        raise ValueError("SC FOA с перекрытием не совпадает с офлайн-рендером")
    return {"offset_samples": offset, "relative_foa_error": relative_error,
            "peak_foa": float(np.max(np.abs(foa))), "directions_deg": [0, 90]}


def compare_convolution(observed: np.ndarray, reference: np.ndarray,
                        max_delay: int = 512) -> dict:
    correlation = correlate(observed, reference, mode="full", method="fft")
    lag = int(np.argmax(np.abs(correlation)) - len(reference) + 1)
    if lag < 0 or lag > max_delay:
        raise ValueError("Недопустимая задержка PartConv")
    actual = observed[lag:lag + len(reference)]
    expected = reference[:len(actual)]
    if np.linalg.norm(actual) < 1e-8:
        raise ValueError("Выход SC слишком тихий")
    gain = float(np.dot(actual, expected) / np.dot(expected, expected))
    error = float(np.linalg.norm(actual - expected) / np.linalg.norm(actual))
    if abs(gain - 1) > .02 or error > .005:
        raise ValueError("Свёртка SC не совпадает с измеренной HRIR")
    return {"delay_samples": lag, "gain": gain, "relative_error": error}


def check_binaural(foa: np.ndarray, speakers: np.ndarray, binaural: np.ndarray,
                   hrir_probe: np.ndarray, hrirs: np.ndarray) -> dict:
    if (foa.ndim != 2 or foa.shape[1] != 4 or
            speakers.shape != (len(foa), 6) or binaural.shape != (len(foa), 2) or
            hrir_probe.ndim != 2 or hrir_probe.shape[1] != 2 or hrirs.shape[:2] != (6, 2)):
        raise ValueError("Неверные формы записанных сигналов")
    expected = virtual_speakers(foa)
    speaker_error = float(np.linalg.norm(speakers - expected) / np.linalg.norm(expected))
    if speaker_error > .005:
        raise ValueError("Шесть направлений SC не совпадают с FOA")
    ears = []
    probes = []
    for ear in range(2):
        rendered = sum((fftconvolve(expected[:, i], hrirs[i, ear]) for i in range(6)))
        ears.append(compare_convolution(binaural[:, ear], rendered))
        probes.append(compare_convolution(hrir_probe[:, ear], hrirs[1, ear], max_delay=16000))
    if ears[0]["delay_samples"] != ears[1]["delay_samples"]:
        raise ValueError("Несогласованная задержка ушей")
    if probes[0]["delay_samples"] != probes[1]["delay_samples"]:
        raise ValueError("Несогласованная задержка импульсной проверки")
    return {"speaker_relative_error": speaker_error, "binaural": ears, "direct_hrir_probe": probes}


def check_monitor(monitor: np.ndarray, reference: np.ndarray, mode: int,
                  sr: int = 44100) -> dict:
    """Проверяет именно выход переключателя, а не только входы декодеров."""
    if (mode not in (0, 1) or monitor.ndim != 2 or monitor.shape[1] != 6
            or reference.shape != (len(monitor), 2)
            or not np.isfinite(monitor).all() or not np.isfinite(reference).all()):
        raise ValueError("Неверная запись переключателя")
    level = np.max(np.abs(reference), axis=1)
    active = np.flatnonzero(level > max(float(level.max()) * .02, 1e-8))
    if not len(active):
        raise ValueError("Контрольный сигнал отсутствует")
    # Lag.kr сглаживает смену режима: проверяем устойчивую часть после 50 мс.
    selected = (np.arange(len(reference)) >= active[0] + round(sr * .05)) & (
        level > level.max() * .02)
    if selected.sum() < 100:
        raise ValueError("Недостаточно активных отсчётов после перехода")
    target = reference[selected]
    actual = monitor[selected, 2:4]
    relative_error = float(np.linalg.norm(actual - target) / np.linalg.norm(target))
    if relative_error > .03:
        raise ValueError(f"Режим {mode}: выход переключателя не совпадает с источником")
    return {"mode": mode, "relative_error": relative_error,
            "output_peak": np.max(np.abs(monitor[:, 2:4]), axis=0).tolist()}


def check_stereo_output(output: np.ndarray, monitor: np.ndarray,
                        volume: float = .4, sr: int = 44100) -> dict:
    if (output.ndim != 2 or output.shape[1] != 2
            or monitor.shape != (len(output), 6)
            or not np.isfinite(output).all() or not np.isfinite(monitor).all()):
        raise ValueError("Неверная запись стереовыхода")
    expected = monitor[:, 2] * volume
    if np.linalg.norm(expected) < 1e-8:
        raise ValueError("Нет сигнала до ограничителя")
    lag = int(np.argmax(np.abs(correlate(output[:, 0], expected, mode="full", method="fft")))
              - len(expected) + 1)
    if lag < 0 or lag > round(.1 * sr):
        raise ValueError("Неправдоподобная задержка ограничителя")
    actual = output[lag:, 0]
    reference = expected[:len(actual)]
    relative_error = float(np.linalg.norm(actual - reference) / np.linalg.norm(reference))
    if relative_error > .03:
        raise ValueError("Стереосигнал отсутствует или искажён после ограничителя")
    return {"delay_samples": lag, "relative_error": relative_error,
            "output_peak": float(np.max(np.abs(output)))}


def check_binaural_output(output: np.ndarray, binaural: np.ndarray,
                          volume: float = .4) -> dict:
    if (output.ndim != 2 or binaural.shape != output.shape or output.shape[1] != 2
            or not np.isfinite(output).all() or not np.isfinite(binaural).all()):
        raise ValueError("Неверная запись бинаурального выхода после ограничителя")
    ears = [compare_convolution(output[:, i], binaural[:, i] * volume,
                                max_delay=4410) for i in range(2)]
    if ears[0]["delay_samples"] != ears[1]["delay_samples"]:
        raise ValueError("Неодинаковая задержка ушей после ограничителя")
    return {"ears": ears, "limiter_delay_samples": ears[0]["delay_samples"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--foa", type=Path, default=Path("outputs/sc_validation/foa_left.wav"))
    parser.add_argument("--overlap", type=Path, default=Path("outputs/sc_validation/foa_overlap.wav"))
    parser.add_argument("--source", type=Path, default=Path("data/sc_prototype/source_piano_C4.wav"))
    parser.add_argument("--speakers", type=Path, default=Path("outputs/sc_validation/speakers_left.wav"))
    parser.add_argument("--binaural", type=Path, default=Path("outputs/sc_validation/binaural_left.wav"))
    parser.add_argument("--stereo-monitor", type=Path, default=Path("outputs/sc_validation/stereo_monitor_left.wav"))
    parser.add_argument("--stereo-output", type=Path, default=Path("outputs/sc_validation/stereo_output_left.wav"))
    parser.add_argument("--binaural-mode", type=Path, default=Path("outputs/sc_validation/binaural_mode_left.wav"))
    parser.add_argument("--binaural-mode-reference", type=Path,
                        default=Path("outputs/sc_validation/binaural_mode_reference.wav"))
    parser.add_argument("--binaural-output", type=Path,
                        default=Path("outputs/sc_validation/binaural_output_left.wav"))
    parser.add_argument("--hrir-probe", type=Path, default=Path("outputs/sc_validation/hrir_probe.wav"))
    parser.add_argument("--hrtf", type=Path, default=Path("data/hrtf") / SOFA_NAME)
    parser.add_argument("--report", type=Path, default=Path("outputs/sc_validation/check.json"))
    args = parser.parse_args()
    foa, sr = sf.read(args.foa, dtype="float64", always_2d=True)
    source, source_sr = sf.read(args.source, dtype="float64")
    if sr != source_sr:
        parser.error("Частоты файлов не совпадают")
    report = check_capture(foa, source, sr)
    report.update({"foa": str(args.foa), "foa_sha256": hashlib.sha256(args.foa.read_bytes()).hexdigest(),
                   "source": str(args.source),
                   "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                   "source_start": 16000, "duration_seconds": .12, "azimuth_degrees": 90})
    overlap, overlap_sr = sf.read(args.overlap, dtype="float64", always_2d=True)
    if overlap_sr != sr:
        parser.error("Частота перекрывающегося FOA не совпадает")
    report["overlap"] = check_overlap(overlap, source, sr)
    report["overlap"]["foa"] = str(args.overlap)
    report["overlap"]["foa_sha256"] = hashlib.sha256(args.overlap.read_bytes()).hexdigest()
    extra = {}
    for name, path in (("speakers", args.speakers), ("binaural", args.binaural),
                       ("hrir_probe", args.hrir_probe)):
        audio, audio_sr = sf.read(path, dtype="float64", always_2d=True)
        if audio_sr != sr:
            parser.error(f"Частота {path} не совпадает")
        extra[name] = audio
        report[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    hrirs, metadata = load_hrirs(args.hrtf, sr)
    report["binaural_check"] = check_binaural(foa, extra["speakers"], extra["binaural"],
                                              extra["hrir_probe"], hrirs)
    stereo_monitor, monitor_sr = sf.read(args.stereo_monitor, dtype="float64", always_2d=True)
    mode_monitor, mode_sr = sf.read(args.binaural_mode, dtype="float64", always_2d=True)
    mode_reference, reference_sr = sf.read(args.binaural_mode_reference, dtype="float64", always_2d=True)
    if (monitor_sr, mode_sr, reference_sr) != (sr, sr, sr):
        parser.error("Неверная частота записи режима")
    expected_stereo = np.column_stack(((foa[:, 0] * np.sqrt(2) + foa[:, 1]) / 2,
                                       (foa[:, 0] * np.sqrt(2) - foa[:, 1]) / 2))
    report["monitor_stereo"] = check_monitor(stereo_monitor, expected_stereo, 0, sr)
    report["monitor_binaural"] = check_monitor(mode_monitor, mode_reference, 1, sr)
    stereo_output, output_sr = sf.read(args.stereo_output, dtype="float64", always_2d=True)
    binaural_output, binaural_output_sr = sf.read(args.binaural_output, dtype="float64", always_2d=True)
    if output_sr != sr:
        parser.error("Неверная частота записи после ограничителя")
    if binaural_output_sr != sr:
        parser.error("Неверная частота бинаурального выхода после ограничителя")
    report["stereo_output"] = check_stereo_output(stereo_output, stereo_monitor, sr=sr)
    report["binaural_output"] = check_binaural_output(binaural_output, mode_reference)
    report["internal_binaural_dsp_delay_samples"] = (
        report["binaural_check"]["binaural"][0]["delay_samples"]
        + report["binaural_output"]["limiter_delay_samples"]
    )
    for key, path in (("stereo_monitor", args.stereo_monitor),
                      ("binaural_mode", args.binaural_mode),
                      ("stereo_output", args.stereo_output),
                      ("binaural_output", args.binaural_output),
                      ("binaural_mode_reference", args.binaural_mode_reference)):
        report[key + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    report["hrtf_sha256"] = hashlib.sha256(args.hrtf.read_bytes()).hexdigest()
    report["hrir_indices"] = metadata["source_indices"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
