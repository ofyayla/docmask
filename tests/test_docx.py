import zipfile
from pathlib import Path

import docx
import pytest
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls, qn

from docmask import PIIMasker
from docmask.validators import make_iban, make_tckn

TCKN = make_tckn("234567891")
IBAN = make_iban("TR", "0006100519786457841326")
PII = ["Ahmet Yılmaz", "Ayşe Kaya", "Mehmet Öztürk", "Zeynep Çelik", TCKN, "ayse.kaya@ornek.com",
       "0532 123 45 67", "Bağdat Cad. No:12 D:4 Kadıköy/İstanbul", IBAN]


def build_docx(path: Path) -> None:
    d = docx.Document()
    d.core_properties.author = "Ahmet Yılmaz"
    d.core_properties.last_modified_by = "Ahmet Yılmaz"
    sec = d.sections[0]
    sec.header.paragraphs[0].text = "Gizli — iletişim: ayse.kaya@ornek.com"
    sec.footer.paragraphs[0].text = "Şube telefonu değil, müşteri cep: 0532 123 45 67"

    d.add_heading("Kredi Tahsis Özeti", 1)
    p = d.add_paragraph("Sayın ")
    r = p.add_run("Ah"); r.bold = True
    r = p.add_run("met Yıl"); r.italic = True
    p.add_run("maz, başvurunuz 2.500.000 TL limitle onaylanmıştır.")
    d.add_paragraph("Adres: Bağdat Cad. No:12 D:4 Kadıköy/İstanbul")

    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text = "Müşteri"
    t.cell(0, 1).text = "Ayşe Kaya"
    t.cell(1, 0).text = "TCKN"
    inner = t.cell(1, 1).add_table(rows=1, cols=1)
    inner.cell(0, 0).text = f"{TCKN} / IBAN {IBAN}"

    # İzlenen değişiklik: silinmiş metin + yazar
    p = d.add_paragraph("Kefil: ")
    p._p.append(parse_xml(
        f'<w:del {nsdecls("w")} w:id="1" w:author="Ahmet Yılmaz" w:date="2026-01-01T00:00:00Z">'
        f'<w:r><w:delText>Mehmet Öztürk</w:delText></w:r></w:del>'
    ))
    p.add_run("Zeynep Çelik")

    # mailto hyperlink
    p = d.add_paragraph("E-posta: ")
    rid = p.part.relate_to("mailto:ayse.kaya@ornek.com", RT.HYPERLINK, is_external=True)
    p._p.append(parse_xml(
        f'<w:hyperlink {nsdecls("w", "r")} r:id="{rid}"><w:r><w:t>ayse.kaya@ornek.com</w:t></w:r></w:hyperlink>'
    ))

    # VML metin kutusu
    p = d.add_paragraph()
    p._p.append(parse_xml(
        f'<w:r {nsdecls("w")} xmlns:v="urn:schemas-microsoft-com:vml"><w:pict><v:shape style="width:200pt;height:40pt">'
        f'<v:textbox><w:txbxContent><w:p><w:r><w:t>Not: Mehmet Öztürk aranacak</w:t></w:r></w:p>'
        f'</w:txbxContent></v:textbox></v:shape></w:pict></w:r>'
    ))
    # Yorum (python-docx >= 1.2)
    if hasattr(d, "add_comment"):
        para = d.add_paragraph("Yorumlu satır")
        d.add_comment(para.runs, text="Ayşe Kaya ile görüşüldü", author="Ahmet Yılmaz", initials="AY")
    d.save(path)


def all_xml_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        return "\n".join(z.read(n).decode("utf-8", "ignore") for n in z.namelist()
                         if n.endswith(".xml") or n.endswith(".rels"))


@pytest.mark.parametrize("strategy", ["pseudonym", "redact"])
def test_docx_end_to_end(tmp_path, fake_vllm, strategy):
    src = tmp_path / "ornek.docx"
    build_docx(src)
    before = all_xml_text(src)
    assert all(v in before for v in PII)

    _, client = fake_vllm()
    out = tmp_path / "ornek_masked.docx"
    res = PIIMasker(client, strategy=strategy).mask_file(src, out)
    after = all_xml_text(out)
    for v in PII:
        assert v not in after, v
    assert res.ok, res.leaks
    assert "2.500.000 TL" in after  # PII olmayan içerik korunur
    assert "Kredi Tahsis Özeti" in after

    d = docx.Document(out)
    p = d.paragraphs[1]
    if strategy == "pseudonym":
        assert p.text.startswith("Sayın [AD_SOYAD_1], başvurunuz")
        assert p.runs[1].bold and p.runs[1].text == "[AD_SOYAD_1]"  # ilk run'ın biçimi korundu
        assert "[EPOSTA_1]" in d.sections[0].header.paragraphs[0].text
    assert d.core_properties.author == ""
    assert 'w:author="Anonim"' in after


def test_docx_bytes_api(tmp_path, fake_vllm):
    src = tmp_path / "a.docx"
    build_docx(src)
    _, client = fake_vllm()
    data, res = PIIMasker(client).mask_bytes(src.read_bytes(), "a.docx")
    out = tmp_path / "b.docx"
    out.write_bytes(data)
    assert "Ayşe Kaya" not in all_xml_text(out)
    assert res.total > 0 and res.output_path is None
