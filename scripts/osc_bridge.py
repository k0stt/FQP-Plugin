"""Минимальный OSC для локального прототипа /b_setn; без стороннего транспорта."""
import struct

import numpy as np


def _string(text: str) -> bytes:
    data = text.encode("utf-8") + b"\0"
    return data + b"\0" * ((-len(data)) % 4)


def message(address: str, *values: int | float) -> bytes:
    if not address.startswith("/"):
        raise ValueError("OSC-адрес должен начинаться с /")
    tags = "," + "".join("i" if isinstance(value, int) else "f" for value in values)
    if len(values) > 4000:
        raise ValueError("Слишком большой OSC-пакет")
    payload = b"".join(struct.pack(">i" if isinstance(value, int) else ">f", value)
                       for value in values)
    result = _string(address) + _string(tags) + payload
    if len(result) > 60000:
        raise ValueError("OSC-пакет выходит за пределы UDP")
    return result


def set_buffer(bufnum: int, chunk: int, samples: np.ndarray,
               chunk_size: int = 2048, slots: int = 8) -> bytes:
    if (chunk < 0 or chunk_size < 1 or slots < 2 or samples.ndim != 1
            or len(samples) != chunk_size or not np.isfinite(samples).all()):
        raise ValueError("Неверный PCM-блок")
    offset = (chunk % slots) * chunk_size
    header = _string("/b_setn") + _string("," + "i" * 3 + "f" * chunk_size)
    result = (header + struct.pack(">iii", bufnum, offset, chunk_size)
              + samples.astype(">f4", copy=False).tobytes())
    if len(result) > 60000:
        raise ValueError("PCM-блок слишком велик для UDP")
    return result


def parse(packet: bytes) -> tuple[str, tuple[int | float, ...]]:
    def text(at: int) -> tuple[str, int]:
        end = packet.find(b"\0", at)
        if end < at:
            raise ValueError("Некорректная OSC-строка")
        return packet[at:end].decode("utf-8"), (end + 4) & ~3

    address, offset = text(0)
    tags, offset = text(offset)
    if not address.startswith("/") or not tags.startswith(","):
        raise ValueError("Некорректное OSC-сообщение")
    values = []
    for tag in tags[1:]:
        if tag not in "if" or len(packet) < offset + 4:
            raise ValueError("Неподдерживаемое OSC-поле")
        values.append(struct.unpack(">i" if tag == "i" else ">f",
                                    packet[offset:offset + 4])[0])
        offset += 4
    return address, tuple(values)
