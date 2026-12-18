import json
import shutil
import subprocess
import sys

import pytest

from docmask import PIIMasker
from docmask.cli import main
from docmask.handlers import DocxHandler, convert

from test_docx import TCKN, build_docx

needs_lo = pytest.mark.skipif(not (shutil.which("soffice") or shutil.which("libreoffice")),
                              reason="LibreOffice yok")


@needs_lo
def test_legacy_doc_roundtrip(tmp_path, fake_vllm):
    build_docx(tmp_path / "eski.docx")
    doc = convert(tmp_path / "eski.docx", "doc", tmp_path)
    assert doc.suffix == ".doc"
    out = tmp_path / "eski_masked.doc"
    res = PIIMasker(fake_vllm()[1]).mask_file(doc, out)
    assert out.exists() and res.ok, res.leaks
    back = convert(out, "docx", tmp_path / "chk")
    text = "\n".join(s.text for s in DocxHandler(back).segments())
    for v in ["Ahmet Yılmaz", "Ayşe Kaya", TCKN]:
        assert v not in text
    assert "[AD_SOYAD_1]" in text and "2.500.000 TL" in text


@needs_lo
def test_doc_to_docx_output(tmp_path, fake_vllm):
    build_docx(tmp_path / "x.docx")
    doc = convert(tmp_path / "x.docx", "doc", tmp_path / "d")
    res = PIIMasker(fake_vllm()[1]).mask_file(doc, tmp_path / "x_masked.docx")
    assert (tmp_path / "x_masked.docx").exists() and res.total > 0


def test_cli_regex_only(tmp_path, capsys):
    build_docx(tmp_path / "c.docx")
    rep = tmp_path / "r.json"
    code = main([str(tmp_path / "c.docx"), "--no-llm", "--out-dir", str(tmp_path / "out"),
                 "--report", str(rep), "--strategy", "label"])
    assert code == 0
    data = json.loads(rep.read_text(encoding="utf-8"))
    assert data["by_type"]["TCKN"] == 1 and data["ok"]
    assert "value" not in data["entities"][0]  # varsayılan: raporda ham değer yok
    assert (tmp_path / "out" / "c.docx").exists()


def test_cli_module_entrypoint(tmp_path):
    f = tmp_path / "a.txt"
    f.write_text(f"TCKN {TCKN}", encoding="utf-8")
    r = subprocess.run([sys.executable, "-m", "docmask", str(f), "--no-llm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "a_masked.txt").read_text(encoding="utf-8") == "TCKN [TCKN_1]"
