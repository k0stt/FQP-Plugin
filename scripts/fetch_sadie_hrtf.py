#!/usr/bin/env python
"""Загружает один SOFA-файл SADIE II для локальной проверки бинаурального звука."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


URL = "https://zenodo.org/api/records/12092466/files/H17_HRIR_SOFA.zip/content"
ZIP_MD5 = "40c6a1185cd6af7055a9fbd8996081ab"
SOFA_NAME = "H17_44K_16bit_256tap_FIR_SOFA.sofa"
SOFA_SHA256 = "f9f73701061fb905dd3b6fb6cd5274cc2e4ca12b22d11b3b391e72c652ddd02b"


def fetch(output: Path) -> Path:
    if output.exists():
        if hashlib.sha256(output.read_bytes()).hexdigest() != SOFA_SHA256:
            raise ValueError(f"Файл уже существует, но его контрольная сумма не совпадает: {output}")
        return output
    with urlopen(URL, timeout=120) as response:
        archive = response.read()
    if hashlib.md5(archive).hexdigest() != ZIP_MD5:
        raise ValueError("Контрольная сумма архива не совпала")
    with ZipFile(BytesIO(archive)) as zip_file:
        names = [name for name in zip_file.namelist() if name.endswith("/" + SOFA_NAME)]
        if len(names) != 1:
            raise ValueError("Не найден ожидаемый SOFA-файл")
        sofa = zip_file.read(names[0])
    if hashlib.sha256(sofa).hexdigest() != SOFA_SHA256:
        raise ValueError("Контрольная сумма SOFA-файла не совпала")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(sofa)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/hrtf") / SOFA_NAME)
    print(fetch(parser.parse_args().output))
