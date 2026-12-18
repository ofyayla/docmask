"""Azure Document Intelligence (prebuilt-read v4) OCR motoru testleri.

Gerçek servis yerine, v4 REST sözleşmesini taklit eden sahte bir sunucu
kullanılır: POST …:analyze → 202 + Operation-Location, GET → running →
succeeded + analyzeResult.pages[].words/lines (piksel birimli polygon'lar).
"Doğru" kelime kutuları, test görüntüsünün üretildiği vektör sayfadan alınır.
"""
import io
import json
import shutil
from urllib.parse import urlsplit

import docx
import httpx
import pymupdf
import pytest

from docmask import PIIMasker
from docmask.handlers import DocxHandler
from docmask.ocr import AzureDocumentIntelligenceOCR, OcrError, TesseractOCR, normalize_di_url

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DI_URL = ("http://ocr-di.test.local/documentintelligence/documentModels/prebuilt-read:analyze"
          "?api-version=2024-11-30")
needs_tess = pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract yok")


def make_page(lines, width=520, height=150):
    pdf = pymupdf.open()
    pg = pdf.new_page(width=width, height=height)
    pg.insert_font(fontname="dv", fontfile=FONT)
    for i, t in enumerate(lines):
        pg.insert_text((20, 45 + i * 35), t, fontname="dv", fontsize=16)
    return pdf, pg


def truth_from_page(page, dpi):
    """Vektör sayfadan piksel uzayında kelime/satır kutuları."""
    z = dpi / 72
    lines = {}
    for x0, y0, x1, y1, w, b, ln, _ in page.get_text("words"):
        lines.setdefault((b, ln), []).append((w, (x0 * z, y0 * z, x1 * z, y1 * z)))
    return list(lines.values())


class FakeDI:
    def __init__(self, truth_lines, truth_size, fail_first=0, final_status="succeeded", internal_host=True):
        self.truth, self.truth_size = truth_lines, truth_size
        self.fail_first, self.final_status, self.internal_host = fail_first, final_status, internal_host
        self.posts, self.gets, self.received_sizes = [], [], []
        self._polls = 0
        self._scale = 1.0

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.method == "POST":
            self.posts.append(req)
            if self.fail_first:
                self.fail_first -= 1
                return httpx.Response(429, headers={"retry-after": "0"}, text="Too Many Requests")
            pix = pymupdf.Pixmap(req.content)
            self.pix = pix
            self.received_sizes.append((pix.width, pix.height))
            self._scale = pix.width / self.truth_size[0]
            host = "http://localhost:5000" if self.internal_host else f"{req.url.scheme}://{req.url.netloc.decode()}"
            loc = f"{host}/documentintelligence/documentModels/prebuilt-read/analyzeResults/r1?api-version=2024-11-30"
            return httpx.Response(202, headers={"Operation-Location": loc})
        self.gets.append(req)
        self._polls += 1
        if self._polls == 1:
            return httpx.Response(200, json={"status": "running"}, headers={"retry-after": "0"})
        if self.final_status != "succeeded":
            return httpx.Response(200, json={"status": self.final_status, "error": {"code": "InvalidImage"}})
        s = self._scale
        words, lines, content, off = [], [], [], 0
        def visible(b):
            # Gerçek OCR gibi davran: kutusu karartılmış kelimeyi "okuyamaz"
            x0, y0, x1, y1 = (v * s for v in b)
            pts = [(x0 + (x1 - x0) * fx, (y0 + y1) / 2) for fx in (0.2, 0.5, 0.8)]
            dark = 0
            for x, y in pts:
                px = self.pix.pixel(min(int(x), self.pix.width - 1), min(int(y), self.pix.height - 1))
                dark += sum(px[:3]) < 60
            return dark < len(pts)

        for full_ln in self.truth:
            ln = [(t, b) for t, b in full_ln if visible(b)]
            if not ln:
                continue
            l_off = off
            for i, (t, (x0, y0, x1, y1)) in enumerate(ln):
                if i:
                    content.append(" ")
                    off += 1
                poly = [x0 * s, y0 * s, x1 * s, y0 * s, x1 * s, y1 * s, x0 * s, y1 * s]
                words.append({"content": t, "polygon": poly, "confidence": 0.99, "span": {"offset": off, "length": len(t)}})
                content.append(t)
                off += len(t)
            xs = [b[0] for _, b in ln] + [b[2] for _, b in ln]
            ys = [b[1] for _, b in ln] + [b[3] for _, b in ln]
            lp = [min(xs) * s, min(ys) * s, max(xs) * s, min(ys) * s, max(xs) * s, max(ys) * s, min(xs) * s, max(ys) * s]
            lines.append({"content": " ".join(t for t, _ in ln), "polygon": lp,
                          "spans": [{"offset": l_off, "length": off - l_off}]})
            content.append("\n")
            off += 1
        w, h = self.received_sizes[-1]
        return httpx.Response(200, json={"status": "succeeded", "analyzeResult": {
            "apiVersion": "2024-11-30", "modelId": "prebuilt-read", "content": "".join(content),
            "pages": [{"pageNumber": 1, "angle": 0, "width": w, "height": h, "unit": "pixel",
                       "words": words, "lines": lines}]}})


def _llm():
    from docmask import VLLMClient

    def handler(req):
        text = json.loads(req.content)["messages"][-1]["content"]
        ents = [{"text": n, "type": "AD_SOYAD"} for n in ("Kemal Gümüşbaş", "Nevin Karaoğlu") if n in text]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"entities": ents})}}]})

    return VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))


def _docx_with_chart(tmp_path, dpi=200):
    pdf, pg = make_page(["EKİN HOLDİNG ORTAKLARI", "Kemal Gümüşbaş   29.17%", "Nevin Karaoğlu   22.22%"])
    png = pg.get_pixmap(dpi=dpi).tobytes("png")
    truth = truth_from_page(pg, dpi)
    size = pymupdf.Pixmap(png).width, pymupdf.Pixmap(png).height
    d = docx.Document()
    d.add_paragraph("Şema ektedir.")
    d.add_picture(io.BytesIO(png))
    src = tmp_path / "chart.docx"
    d.save(src)
    return src, truth, size


def test_normalize_di_url():
    assert normalize_di_url("http://h.local") == \
        "http://h.local/documentintelligence/documentModels/prebuilt-read:analyze?api-version=2024-11-30"
    assert normalize_di_url(DI_URL) == DI_URL
    assert "api-version=2024-11-30" in normalize_di_url("http://h/documentintelligence/documentModels/prebuilt-read:analyze")


@needs_tess
def test_docx_image_masked_with_azure_di(tmp_path):
    src, truth, size = _docx_with_chart(tmp_path)
    fake = FakeDI(truth, size, fail_first=1)
    engine = AzureDocumentIntelligenceOCR(url=DI_URL, api_key=None, transport=httpx.MockTransport(fake),
                                          poll_interval=0)
    out = tmp_path / "chart_masked.docx"
    res = PIIMasker(_llm(), ocr=True, ocr_engine=engine).mask_file(src, out)
    assert res.ok, res.leaks
    # İstek biçimi: anahtar yoksa başlık yok, ham bayt gönderiliyor, 429 tekrar denendi
    assert len(fake.posts) >= 2 and "ocp-apim-subscription-key" not in fake.posts[-1].headers
    assert fake.posts[-1].headers["content-type"] == "application/octet-stream"
    # Operation-Location iç adresi (localhost:5000) istek atılan host'a çevrildi
    assert all(urlsplit(str(g.url)).netloc == "ocr-di.test.local" for g in fake.gets)
    # Sonuç: görselde isimler yok, başlık duruyor (bağımsız doğrulama: Tesseract)
    img_text = " ".join(s.text for s in DocxHandler(out, ocr=True, ocr_engine=TesseractOCR()).segments()
                        if s.kind == "image")
    assert "ORTAKLARI" in img_text
    for frag in ("Kemal", "Gümüş", "Gumus", "Nevin", "Karao"):
        assert frag not in img_text, img_text


@needs_tess
def test_large_image_is_downscaled_and_coords_rescaled(tmp_path):
    src, truth, size = _docx_with_chart(tmp_path, dpi=300)
    fake = FakeDI(truth, size, internal_host=False)
    engine = AzureDocumentIntelligenceOCR(url=DI_URL, max_side=600, transport=httpx.MockTransport(fake),
                                          poll_interval=0)
    out = tmp_path / "m.docx"
    PIIMasker(_llm(), ocr=True, ocr_engine=engine).mask_file(src, out)
    assert max(fake.received_sizes[0]) <= 600 < max(size)
    img_text = " ".join(s.text for s in DocxHandler(out, ocr=True, ocr_engine=TesseractOCR()).segments()
                        if s.kind == "image")
    assert "Kemal" not in img_text and "Nevin" not in img_text and "ORTAKLARI" in img_text


@needs_tess
def test_scanned_pdf_with_azure_di(tmp_path):
    pdf, pg = make_page(["Kredi Başvurusu", "Müşteri: Kemal Gümüşbaş", "Kefil: Nevin Karaoğlu"], 400, 160)
    pix = pg.get_pixmap(dpi=150)
    scan = pymupdf.open()
    sp = scan.new_page(width=pg.rect.width, height=pg.rect.height)
    sp.insert_image(sp.rect, pixmap=pix)
    src, out = tmp_path / "scan.pdf", tmp_path / "scan_masked.pdf"
    scan.save(src)
    fake = FakeDI(truth_from_page(pg, 300), (int(400 * 300 / 72), int(160 * 300 / 72)))
    engine = AzureDocumentIntelligenceOCR(url=DI_URL, transport=httpx.MockTransport(fake), poll_interval=0)
    res = PIIMasker(_llm(), ocr=True, ocr_engine=engine).mask_file(src, out)
    assert res.total >= 2
    d = pymupdf.open(out)
    page = d[0]
    txt = page.get_textpage_ocr(language="tur", dpi=200, full=True).extractText()
    assert "Kemal" not in txt and "Karao" not in txt and "Başvurusu" in txt


def test_service_failure_is_not_silent(tmp_path):
    src, truth, size = _docx_with_chart(tmp_path)
    fake = FakeDI(truth, size, final_status="failed")
    engine = AzureDocumentIntelligenceOCR(url=DI_URL, transport=httpx.MockTransport(fake), poll_interval=0)
    with pytest.raises(Exception, match="OCR"):
        PIIMasker(_llm(), ocr=True, ocr_engine=engine).mask_file(src, tmp_path / "x.docx")
    pdf, pg = make_page(["x"])
    with pytest.raises(OcrError, match="başarısız"):
        engine.ocr_image(pg.get_pixmap().tobytes("png"))


def test_engine_by_name_from_env(monkeypatch):
    monkeypatch.setenv("OCRV4_URL", DI_URL)
    m = PIIMasker(None, ocr=True, ocr_engine="azure")
    assert m.ocr_engine.name == "azure_di" and m.ocr_engine.url == DI_URL
    assert PIIMasker(None, ocr=True).ocr_engine.name == "tesseract"
