"""Gerçek bir kredi tahsis belgesi (DOC, İngilizce, 29 sayfa) üzerindeki
denemelerden çıkan iyileştirmelerin testleri."""
import io
import json
import shutil

import docx
import httpx
import pymupdf
import pytest

from docmask import EntityType, LLMError, PIIMasker, VLLMClient
from docmask.detectors.llm import org_aliases
from docmask.handlers import DocxHandler
from docmask.masking import fuzzy_ocr_spans
from docmask.models import Segment, Span

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _reply(ents):
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"entities": ents})}}]})


def test_thinking_param_fallback_for_groq_like_servers():
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(set(body))
        if "chat_template_kwargs" in body:
            return httpx.Response(400, json={"error": {"message": "property 'chat_template_kwargs' is unsupported"}})
        return _reply([{"text": "Ayşe Kaya", "type": "AD_SOYAD"}])

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    out, _ = PIIMasker(c).mask_text("Ayşe Kaya geldi.")
    assert out == "[AD_SOYAD_1] geldi."
    assert c._resolved_mode == "response_format"  # json modu düşürülmedi
    assert "reasoning_effort" in seen[-1] and "chat_template_kwargs" not in seen[-1]


def test_rate_limit_exhaustion_does_not_split_chunks():
    calls = []

    def handler(req):
        calls.append(1)
        return httpx.Response(429, text="rate limited")

    c = VLLMClient(base_url="http://x", model="m", max_retries=1, transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError):
        PIIMasker(c, use_regex=False).mask_text("Lorem ipsum dolor sit amet. " * 100)
    assert len(calls) == 1  # 429 → parçayı bölüp tekrar sormuyor


def test_birth_year_is_local_not_propagated():
    def handler(req):
        text = json.loads(req.content)["messages"][-1]["content"]
        ents = [{"text": "1952", "type": "DOGUM_TARIHI"}] if "Birth year" in text else []
        return _reply(ents)

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler), max_retries=1)
    filler = "\n".join(f"Paragraph {i}: lorem ipsum dolor sit amet consectetur." for i in range(80))
    text = "Name\nBirth year\nB. T.\n1952\n" + filler + "\nThe plant was built in 1952."
    out, res = PIIMasker(c, chunk_size=600, chunk_overlap=0).mask_text(text)
    assert "[DOGUM_TARIHI_1]" in out and out.endswith("built in 1952.")
    assert res.ok
    # regex: bağlamlı doğum yılı
    assert PIIMasker(None).mask_text("Board member, born 1965. Founded 1997.")[0] == \
        "Board member, born [DOGUM_TARIHI_1]. Founded 1997."


def test_turkish_ascii_variants_share_pseudonym():
    def handler(req):
        return _reply([{"text": "Levent Gümüşbaş", "type": "AD_SOYAD"}])

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    out, res = PIIMasker(c).mask_text("Levent Gümüşbaş / LEVENT GUMUSBAS / Levent Gumusbas")
    assert out == "[AD_SOYAD_1] / [AD_SOYAD_1] / [AD_SOYAD_1]"


def test_org_aliases():
    assert org_aliases("BT Agro Gıda Sanayi ve Ticaret A.Ş.") == ["BT Agro Gıda", "BT Agro"]
    assert org_aliases("KAYA UNLU MAMULLER A.S") == ["KAYA UNLU MAMULLER", "KAYA UNLU", "KAYA"][:2]
    assert org_aliases("Belen Tarım Ürünleri A.Ş.")[-1] == "Belen"
    assert org_aliases("Ekin Holding A.Ş") == ["Ekin Holding"]  # tek başına "Ekin" (<5 harf) üretilmez
    assert org_aliases("OFİS YEM GROUP COMPANIES") == ["OFİS YEM"]
    assert org_aliases("Belen Trading L.L.C.") == ["Belen Trading", "Belen"]
    assert org_aliases("KM DIŞ TİCARET LTD.ŞTİ.") == []  # "GH" tek başına çok kısa

    def handler(req):
        return _reply([{"text": "Ekin Holding A.Ş", "type": "KURUM"}])

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    out, _ = PIIMasker(c, entities=["KURUM"]).mask_text("Kefil: Ekin Holding A.Ş\nEkin Holding'in payı %51")
    assert "Ekin Holding" not in out


def test_fuzzy_ocr_catches_broken_name_fragments():
    segs = [Segment(0, "Ortak: Murat Can Özkaldıran"),
            Segment(1, "urat Can Özkaldı 11.50% | Tümüşbaş 5% | Kemal Gumusbas", "image")]
    spans = [Span(0, 7, 28, EntityType.PERSON, "Murat Can Özkaldıran", "llm"),
             Span(0, 0, 0, EntityType.PERSON, "Kemal Gümüşbaş", "llm")]
    hits = {s.text for s in fuzzy_ocr_spans(spans, segs)}
    assert {"Özkaldı", "Kemal", "Gumusbas"} <= hits
    assert not any(h.startswith("11") for h in hits)


@pytest.mark.skipif(not shutil.which("tesseract"), reason="tesseract yok")
def test_docx_image_ocr_redaction(tmp_path):
    # Metin içeren bir görsel (ortaklık şeması benzeri) üret
    pdf = pymupdf.open()
    pg = pdf.new_page(width=520, height=140)
    pg.insert_font(fontname="dv", fontfile=FONT)
    pg.insert_text((20, 50), "OFİS HOLDİNG ORTAKLARI", fontname="dv", fontsize=16)
    pg.insert_text((20, 90), "Kemal Gümüşbaş   29.17%", fontname="dv", fontsize=16)
    pg.insert_text((20, 120), "Nevin Karaoğlu   22.22%", fontname="dv", fontsize=16)
    png = pg.get_pixmap(dpi=200).tobytes("png")

    d = docx.Document()
    d.add_paragraph("Ortaklar Kemal Gümüşbaş ve Nevin Karaoğlu'dur.")
    d.add_picture(io.BytesIO(png))
    src, out = tmp_path / "s.docx", tmp_path / "s_masked.docx"
    d.save(src)

    def handler(req):
        text = json.loads(req.content)["messages"][-1]["content"]
        return _reply([{"text": n, "type": "AD_SOYAD"} for n in ("Kemal Gümüşbaş", "Nevin Karaoğlu") if n in text])

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    res = PIIMasker(c, ocr=True).mask_file(src, out)
    assert res.ok, res.leaks
    h = DocxHandler(out, ocr=True)
    img_text = " ".join(s.text for s in h.segments() if s.kind == "image")
    assert "ORTAKLARI" in img_text  # PII olmayan görsel metni korunur
    for frag in ("Kemal", "Karao", "Gumusba", "Gümüşba"):
        assert frag not in img_text, img_text
    # görselsiz (ocr=False) çalıştırmada uyarı verilir
    res2 = PIIMasker(c).mask_file(src, tmp_path / "s2.docx")
    assert any("ocr=True" in w for w in res2.warnings)


def test_company_regex_with_legal_suffix():
    m = PIIMasker(None, entities=list(EntityType), allow_list=["Albaraka Türk Katılım Bankası A.Ş."])
    cases = {
        "TEKİNER GIDA A.Ş.": "[KURUM_1]",
        "KM DIŞ TİCARET LTD.ŞTİ.": "[KURUM_1]",
        "NOVA GRAIN CORPORATION": "[KURUM_1]",
        "Supplier: Kaya Yem Hammadde A.S. ve Tekin Gıda A.Ş.": "Supplier: [KURUM_1] ve [KURUM_2]",
        "Business Model of Ekin Yem Gıda A.Ş": "Business Model of [KURUM_1]",
        "Dubai-based Silver Coast LLC": "Dubai-based [KURUM_1]",
        "In 2025 Lena Gıda A.Ş. sold 10 tons.": "In 2025 [KURUM_1] sold 10 tons.",
        "Albaraka Türk Katılım Bankası A.Ş. ile Ekin Holding A.Ş. arasında": "Albaraka Türk Katılım Bankası A.Ş. ile [KURUM_1] arasında",
    }
    for src, want in cases.items():
        assert m.mask_text(src)[0] == want, src
    # unvandan türetilen kısa ad da maskelenir; KURUM kapalıyken hiçbiri dokunulmaz
    out = m.mask_text("Belen Tarım Ürünleri A.Ş. büyüdü. Belen Tarım ihracat yapıyor.")[0]
    assert "Belen" not in out
    assert PIIMasker(None).mask_text("TEKİNER GIDA A.Ş.")[0] == "TEKİNER GIDA A.Ş."


def test_llm_findings_must_fit_their_type():
    from docmask.detectors.llm import plausible

    assert not plausible("Türkiye", EntityType.ADDRESS)
    assert not plausible("Manisa province", EntityType.ADDRESS)
    assert plausible("Bağdat Cad. No:12 Kadıköy", EntityType.ADDRESS)
    assert plausible("Atatürk Mah. Gül Sok.", EntityType.ADDRESS)
    assert not plausible("2025", EntityType.BIRTH_DATE)
    assert plausible("1965", EntityType.BIRTH_DATE) and plausible("12.03.1985", EntityType.BIRTH_DATE)

    def handler(req):
        return _reply([{"text": "Türkiye", "type": "ADRES"}, {"text": "2026", "type": "DOGUM_TARIHI"},
                       {"text": "Ayşe Kaya", "type": "AD_SOYAD"}])

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    out, _ = PIIMasker(c).mask_text("Ayşe Kaya 2026'da Türkiye'de.")
    assert out == "[AD_SOYAD_1] 2026'da Türkiye'de."


def test_company_list_completion():
    segs_text = ["Supplier", "KAYA YEM GIDA A.Ş.", "TEKİNER TARIM A.Ş.", "AGORA YEM TARIM", "NOVA GRAIN CORPORATION",
                 "Group Name", "Toplam"]
    text = "\n".join(segs_text)
    out, res = PIIMasker(None, entities=list(EntityType)).mask_text(text)
    lines = out.split("\n")
    assert lines[3].startswith("[KURUM_")  # ekli unvanlar arasında, eki olmayan satır
    assert lines[0] == "Supplier" and lines[5] == "Group Name" and lines[6] == "Toplam"


def test_birth_year_table_column():
    def handler(req):
        text = json.loads(req.content)["messages"][-1]["content"]
        return _reply([{"text": n, "type": "AD_SOYAD"} for n in ("Kemal Gümüşbaş", "Nevin Karaoğlu") if n in text])

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    rows = ["Name", "Current Role", "Birth year", "Education",
            "Kemal Gümüşbaş", "Chairman", "1952", "Ankara University; since 1977",
            "Nevin Karaoğlu", "Board Member", "1978", "-", "PROFITABILITY", "2025"]
    out, _ = PIIMasker(c).mask_text("\n".join(rows))
    lines = out.split("\n")
    assert lines[6] == "[DOGUM_TARIHI_1]" and lines[10] == "[DOGUM_TARIHI_2]"
    assert lines[13] == "2025" and "since 1977" in lines[7]  # tablo dışı yıllar korunur


def test_llm_type_validation_blocks_currency_and_years():
    def handler(req):
        return _reply([{"text": "TRY", "type": "KURUM"}, {"text": "1997", "type": "TCKN"},
                       {"text": "Ankara", "type": "KURUM"}, {"text": "Kaya Lojistik", "type": "KURUM"}])

    c = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    out, _ = PIIMasker(c, entities=list(EntityType)).mask_text(
        "Kaya Lojistik, established in 1997 in Ankara, borrowed TRY 50 MN.")
    assert out == "[KURUM_1], established in 1997 in Ankara, borrowed TRY 50 MN."
