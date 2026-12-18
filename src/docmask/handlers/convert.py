"""LibreOffice (headless) ile .doc/.rtf/.odt ↔ .docx dönüşümü.

Air-gapped sunucularda yalnızca ``libreoffice-writer`` paketi yeterlidir.
Her çağrı ayrı bir LibreOffice profili kullanır; böylece paralel çağrılar
birbirini kilitlemez.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

CONVERTIBLE = (".doc", ".rtf", ".odt", ".dot", ".wpd")

FILTERS = {
    "docx": "docx:MS Word 2007 XML",
    "doc": "doc:MS Word 97",
    "rtf": "rtf",
    "odt": "odt",
    "pdf": "pdf:writer_pdf_Export",
}


class ConversionError(RuntimeError):
    pass


def find_soffice(explicit: str | None = None) -> str:
    for cand in (explicit, os.environ.get("DOCMASK_SOFFICE"), "soffice", "libreoffice",
                 "/usr/bin/soffice", "/opt/libreoffice/program/soffice",
                 "/Applications/LibreOffice.app/Contents/MacOS/soffice",
                 r"C:\Program Files\LibreOffice\program\soffice.exe"):
        if cand and (shutil.which(cand) or Path(cand).exists()):
            return shutil.which(cand) or cand
    raise ConversionError(
        "LibreOffice bulunamadı. .doc/.rtf/.odt için 'libreoffice-writer' kurun "
        "veya DOCMASK_SOFFICE ile soffice yolunu verin."
    )


def convert(src: str | Path, target_ext: str, out_dir: str | Path, soffice: str | None = None,
            timeout: int = 180) -> Path:
    src = Path(src)
    target_ext = target_ext.lstrip(".").lower()
    exe = find_soffice(soffice)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="docmask-lo-") as profile:
        cmd = [
            exe,
            f"-env:UserInstallation={Path(profile).as_uri()}",
            "--headless", "--norestore", "--nolockcheck", "--nodefault",
            "--convert-to", FILTERS.get(target_ext, target_ext),
            "--outdir", str(out_dir), str(src),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired as e:
            raise ConversionError(f"LibreOffice dönüşümü zaman aşımına uğradı: {src.name}") from e
    out = out_dir / f"{src.stem}.{target_ext}"
    if proc.returncode != 0 or not out.exists():
        raise ConversionError(f"Dönüşüm başarısız ({src.name} → {target_ext}): {proc.stderr or proc.stdout}")
    return out
