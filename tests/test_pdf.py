import shutil
from pathlib import Path

import pymupdf
import pytest

from docmask import PIIMasker
from docmask.validators import make_iban, make_tckn

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TCKN = make_tckn("345678912")
IBAN = make_iban("TR", "0006100519786457841326")
IBAN_SP = " ".join(IBAN[i:i + 4] for i in range(0, 26, 4))

LINES = [
    "ALBARAKA TÜRK KATILIM BANKASI A.Ş. — Hesap Ekstresi",
    "Müşteri: Ahmet Yılmaz          Müşteri no: 48213377",
    f"T.C. Kimlik No: {TCKN}",
    f"IBAN: {IBAN_SP}",
    "Adres: Atatürk Mah. Gül Sok.",
    "No:5 Ümraniye/İstanbul",
    "Dönem kâr payı: 12.345,67 TL      Bakiye: 250.000,00 TL",
    "İletişim: ahmet.yilmaz@ornek.com / 0 (532) 123 45 67",
    "Yetkili: Zeynep Çelik",
]
PII = ["Ahmet Yılmaz", "48213377", TCKN, IBAN_SP, "Gül Sok", "Ümraniye", "ahmet.yilmaz@ornek.com",
       "123 45 67", "Zeynep Çelik"]
KEEP = ["Hesap Ekstresi", "12.345,67 TL", "250.000,00 TL", "Dönem kâr payı"]


def build_pdf(path: Path, author="Ahmet Yılmaz") -> None:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_font(fontname="dv", fontfile=FONT)
    y = 72
    for line in LINES:
        page.insert_text((60, y), line, fontname="dv", fontsize=10.5)
        y += 13.5  # sıkı satır aralığı: komşu satır taşmasını test eder
    page.draw_rect(pymupdf.Rect(55, 60, 540, y), color=(0, 0, 0), width=0.6)  # tablo çerçevesi
    page.add_text_annot((500, 80), "Not: Ahmet Yılmaz ile görüşüldü")
    doc.set_metadata({"author": author, "title": "Ekstre"})
    doc.save(path)


def pdf_text(path: Path) -> str:
    with pymupdf.open(path) as d:
        return "\n".join(p.get_text() for p in d)


def test_pdf_redaction(tmp_path, fake_vllm):
    fake_vllm_ = fake_vllm()
    src, out = tmp_path / "e.pdf", tmp_path / "e_masked.pdf"
    build_pdf(src)
    assert all(v in pdf_text(src) for v in ["Ahmet Yılmaz", TCKN])
    res = PIIMasker(fake_vllm_[1]).mask_file(src, out)
    txt = pdf_text(out)
    for v in PII:
        assert v not in txt, v
    for v in KEEP:
        assert v in txt, v  # komşu satırlar/tutarlar silinmedi
    assert "[AD_SOYAD_1]" in txt and "[TCKN_1]" in txt
    assert res.ok, res.leaks
    with pymupdf.open(out) as d:
        assert not d.metadata.get("author")
        assert not list(d[0].annots())  # yorum notu (PII içeriyordu) kaldırıldı
        assert d[0].get_drawings()  # tablo çizgileri korundu
    (tmp_path / "render.png").write_bytes(pymupdf.open(out)[0].get_pixmap(dpi=110).tobytes("png"))


def test_pdf_black_box(tmp_path, fake_vllm):
    src, out = tmp_path / "e.pdf", tmp_path / "e_black.pdf"
    build_pdf(src)
    res = PIIMasker(fake_vllm()[1], strategy="redact").mask_file(src, out)
    txt = pdf_text(out)
    assert "Ahmet" not in txt and "█" not in txt and res.ok


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract yok")
def test_scanned_pdf_ocr(tmp_path, fake_vllm):
    src = tmp_path / "e.pdf"
    build_pdf(src)
    # metni olmayan, yalnızca görüntüden oluşan "taranmış" PDF
    pix = pymupdf.open(src)[0].get_pixmap(dpi=200)
    scan = pymupdf.open()
    pg = scan.new_page(width=pix.width * 72 / 200, height=pix.height * 72 / 200)
    pg.insert_image(pg.rect, pixmap=pix)
    scanned, out = tmp_path / "scan.pdf", tmp_path / "scan_masked.pdf"
    scan.save(scanned)

    res_no = PIIMasker(None).mask_file(scanned, tmp_path / "noocr.pdf")
    assert any("OCR" in w for w in res_no.warnings)

    res = PIIMasker(fake_vllm()[1], ocr=True).mask_file(scanned, out)
    assert res.total >= 3, res.to_dict()
    # Doğrulama: maskelenmiş görüntüyü tekrar OCR'la, PII kalmamalı
    d = pymupdf.open(out)
    ocr_txt = d[0].get_textpage_ocr(language="tur", dpi=200, full=True).extractText()
    assert TCKN not in ocr_txt and "Yılmaz" not in ocr_txt and "ornek.com" not in ocr_txt
    (tmp_path / "scan_render.png").write_bytes(d[0].get_pixmap(dpi=110).tobytes("png"))


def _word_x(path: Path, word: str) -> float:
    with pymupdf.open(path) as d:
        for w in d[0].get_text("words"):
            if w[4].startswith(word):
                return w[0]
    raise AssertionError(f"{word!r} bulunamadı")


def test_pdf_text_after_mask_keeps_position(tmp_path, fake_vllm):
    """Maskeden sonraki metin yerinde kalmalı. PyMuPDF 2.x (MuPDF 1.28) redaksiyonda
    satırın kalanını ~1 glif genişliği sola kaydırıyor; kayan harfler maskenin beyaz/siyah
    kutusunun altında kalıp görünmez oluyor ("ile" → "e"). Metin katmanı testleri bunu yakalamaz."""
    _, client = fake_vllm()
    src, out = tmp_path / "s.pdf", tmp_path / "s_masked.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_font(fontname="dv", fontfile=FONT)
    page.insert_text((60, 80), "Ödemeler 4111 1111 1111 1111 numaralı karttan alınır.", fontname="dv", fontsize=10)
    page.insert_text((60, 100), "Temsilci Ahmet Yılmaz ile görüşüldü.", fontname="dv", fontsize=10)
    doc.save(src)
    before = {w: _word_x(src, w) for w in ("numaralı", "ile", "görüşüldü")}
    for strategy in ("pseudonym", "redact"):
        PIIMasker(client, strategy=strategy).mask_file(src, out)
        for w, x in before.items():
            assert abs(_word_x(out, w) - x) < 0.5, f"{strategy}: {w!r} {x:.1f} → {_word_x(out, w):.1f}"
