"""PDF işleyici (PyMuPDF).

Görsel bir kutu çizmek yerine **gerçek redaksiyon** uygular: alttaki metin
içerik akışından silinir (kopyala-yapıştır / metin çıkarma ile geri
alınamaz), varsayılan olarak alttaki görsel pikselleri de temizlenir.

Her sayfa bir segmenttir; karakter → bbox eşlemesi ``rawdict`` çıktısından
kurulur, böylece satır sonuna taşan adresler de doğru kutulanır.
Taranmış sayfalar için ``ocr=True`` ile Tesseract (``tur``) kullanılabilir.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

from ..models import Replacement, Segment
from ..masking import Strategy
from .base import DocumentHandler

_IMAGE_MODES = {
    "pixels": pymupdf.PDF_REDACT_IMAGE_PIXELS,  # örtülen pikselleri temizle (güvenli)
    "remove": pymupdf.PDF_REDACT_IMAGE_REMOVE,  # örtüşen görseli tamamen sil
    "none": pymupdf.PDF_REDACT_IMAGE_NONE,  # görsellere dokunma
}


@dataclass
class _PageMap:
    boxes: list[pymupdf.Rect | None]  # metindeki her karakterin bbox'ı (None = sentetik \n)
    ocr: bool = False


class PdfHandler(DocumentHandler):
    extensions = (".pdf",)

    def __init__(
        self,
        source: str | Path | bytes,
        *,
        strategy: Strategy | str = Strategy.PSEUDONYM,
        ocr: bool = False,
        ocr_language: str = "tur+eng",
        ocr_dpi: int = 300,
        ocr_engine=None,
        image_mode: str = "pixels",
        remove_annotations: bool = True,
        min_text_chars: int = 20,
    ) -> None:
        super().__init__()
        if isinstance(source, (bytes, bytearray)):
            self.doc = pymupdf.open(stream=bytes(source), filetype="pdf")
        else:
            self.doc = pymupdf.open(str(source))
        if self.doc.needs_pass:
            raise ValueError("PDF parola korumalı; önce parolayı kaldırın.")
        self.strategy = Strategy(strategy)
        from ..ocr import make_engine

        self.ocr = ocr
        self.ocr_engine = make_engine(ocr_engine, language=ocr_language) if ocr else None
        self.ocr_language = ocr_language
        self.ocr_dpi = ocr_dpi
        if image_mode not in _IMAGE_MODES:
            raise ValueError(f"image_mode: {list(_IMAGE_MODES)}")
        self.image_mode = image_mode
        self.remove_annotations = remove_annotations
        self.min_text_chars = min_text_chars
        self._maps: list[_PageMap] = []
        self._segments: list[Segment] = []
        self._build()

    # ------------------------------------------------------------------
    def _build(self) -> None:
        scanned: list[int] = []
        for page in self.doc:
            text, boxes = _page_text(page)
            used_ocr = False
            if len(text.strip()) < self.min_text_chars and page.get_images():
                if self.ocr:
                    try:
                        text, boxes = self._ocr_page(page)
                        used_ocr = True
                    except Exception as e:  # noqa: BLE001
                        self.warnings.append(f"Sayfa {page.number + 1}: OCR başarısız ({self.ocr_engine.name}: {e}).")
                else:
                    scanned.append(page.number + 1)
            self._segments.append(Segment(page.number, text, "ocr_page" if used_ocr else "page"))
            self._maps.append(_PageMap(boxes, used_ocr))
        if scanned:
            self.warnings.append(
                "Taranmış görünen sayfalar OCR kapalı olduğu için MASKELENMEDİ: "
                + ", ".join(map(str, scanned)) + " (ocr=True ile tekrar deneyin)."
            )
        if self.doc.embfile_count():
            self.warnings.append(f"PDF'te {self.doc.embfile_count()} gömülü dosya var; içerikleri taranmadı.")
        if any(True for p in self.doc for _ in p.widgets()):
            self.warnings.append("PDF form alanları içeriyor; form alanı değerleri taranmadı.")

    def _ocr_page(self, page: pymupdf.Page) -> tuple[str, list]:
        """Sayfayı ocr_dpi'de görüntüye çevirip OCR motoruna verir; piksel
        koordinatlarını sayfa (döndürülmemiş) koordinatlarına geri çevirir."""
        from ..ocr import ocr_to_text

        zoom = self.ocr_dpi / 72
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        res = self.ocr_engine.ocr_image(pix.tobytes("png"))
        back = pymupdf.Matrix(1 / zoom, 1 / zoom) * page.derotation_matrix

        def to_page(r: pymupdf.Rect) -> pymupdf.Rect:
            return (r * back).normalize()

        text, boxes, _, _ = ocr_to_text(res, transform=to_page)
        return text, boxes

    def segments(self) -> list[Segment]:
        return self._segments

    def apply(self, replacements: list[Replacement]) -> None:
        by_page: dict[int, list[Replacement]] = {}
        for r in replacements:
            by_page.setdefault(r.span.segment, []).append(r)
        black = self.strategy is Strategy.REDACT
        labels: dict[int, list[tuple[pymupdf.Rect, str]]] = {}
        for pno, reps in by_page.items():
            page = self.doc[pno]
            pmap = self._maps[pno]
            for r in reps:
                rects = _span_rects(pmap.boxes, r.span.start, r.span.end, ocr=pmap.ocr)
                for i, rect in enumerate(rects):
                    page.add_redact_annot(rect, fill=(0, 0, 0) if black else (1, 1, 1), cross_out=False)
                    if not black and i == 0 and r.replacement:
                        labels.setdefault(pno, []).append((rect, r.replacement))
        for page in self.doc:
            if self.remove_annotations:
                for annot in list(page.annots() or []):
                    if annot.type[0] not in (pymupdf.PDF_ANNOT_REDACT, pymupdf.PDF_ANNOT_LINK, pymupdf.PDF_ANNOT_WIDGET):
                        page.delete_annot(annot)
            mode = _IMAGE_MODES["pixels" if self._maps[page.number].ocr else self.image_mode]
            page.apply_redactions(images=mode, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
            # Etiketler redaksiyondan SONRA yazılır: apply_redactions'ın kendi
            # metin yerleştirmesi sığmayan metni sessizce atıyor.
            for rect, label in labels.get(page.number, []):
                _draw_label(page, rect, label)

    def scrub_metadata(self) -> None:
        self.doc.set_metadata({})
        try:
            self.doc.del_xml_metadata()
        except Exception:  # noqa: BLE001
            pass

    def save(self, path: str | Path) -> None:
        self.doc.save(str(path), garbage=4, deflate=True, clean=True)

    def to_bytes(self) -> bytes:
        return self.doc.tobytes(garbage=4, deflate=True, clean=True)

    def close(self) -> None:
        self.doc.close()


# ----------------------------------------------------------------------


def _page_text(page: pymupdf.Page, textpage=None, with_lines: bool = False):
    """Sayfa metni + her karakterin bbox'ı (+ istenirse satır id'si ve satır kutuları)."""
    raw = page.get_text("rawdict", textpage=textpage, flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
    chars: list[str] = []
    boxes: list[pymupdf.Rect | None] = []
    line_ids: list[int | None] = []
    line_boxes: list[pymupdf.Rect] = []
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            lid = len(line_boxes)
            line_boxes.append(pymupdf.Rect(line["bbox"]))
            for span in line.get("spans", []):
                for ch in span.get("chars", []):
                    chars.append(ch["c"])
                    boxes.append(pymupdf.Rect(ch["bbox"]))
                    line_ids.append(lid)
            chars.append("\n")
            boxes.append(None)
            line_ids.append(None)
        chars.append("\n")
        boxes.append(None)
        line_ids.append(None)
    if with_lines:
        return "".join(chars), boxes, line_ids, line_boxes
    return "".join(chars), boxes


def _span_rects(boxes: list, start: int, end: int, ocr: bool = False) -> list[pymupdf.Rect]:
    """Span'ı satır bazında birleşik dikdörtgenlere çevirir."""
    rects: list[pymupdf.Rect] = []
    cur: pymupdf.Rect | None = None
    for b in boxes[start:end]:
        if b is None or b.is_empty and b.width == 0:
            if cur is not None:
                rects.append(cur)
                cur = None
            continue
        if cur is not None:
            v_overlap = min(cur.y1, b.y1) - max(cur.y0, b.y0)
            h = max(1e-3, min(cur.height, b.height))
            if v_overlap < 0.5 * h or b.x0 < cur.x0 - 1 or b.x0 - cur.x1 > 2.5 * h:
                # farklı görsel satıra / sütuna geçilmiş (OCR'da sık): ayrı kutu
                rects.append(cur)
                cur = None
        cur = pymupdf.Rect(b) if cur is None else cur | b
    if cur is not None:
        rects.append(cur)
    fix = _grow if ocr else _shrink
    return [fix(r) for r in rects if r.width > 0 and r.height > 0]


def _shrink(r: pymupdf.Rect) -> pymupdf.Rect:
    # Gerçek metinde karakter bbox'ları satır yüksekliği kadardır; komşu
    # satırlara taşmayı önlemek için dikeyde hafifçe daralt (glif yine kapsanır).
    dy = r.height * 0.12
    return pymupdf.Rect(r.x0, r.y0 + dy, r.x1, r.y1 - dy)


def _line_rects(line_ids: list, line_boxes: list, start: int, end: int) -> list[pymupdf.Rect]:
    """Span'ın dokunduğu OCR satırlarının tamamı (görseller için)."""
    ids = sorted({i for i in line_ids[start:end] if i is not None})
    return [_grow(line_boxes[i]) for i in ids]


def _grow(r: pymupdf.Rect) -> pymupdf.Rect:
    # OCR kutuları görüntüdeki glifleri tam sarmayabilir (üst/alt uzantılar,
    # Türkçe noktalı/çengelli harfler). Piksel kalıntısı kalmaması için genişlet.
    dy = r.height * 0.35
    return pymupdf.Rect(r.x0 - 2, r.y0 - dy, r.x1 + 2, r.y1 + dy)


def _draw_label(page: pymupdf.Page, rect: pymupdf.Rect, label: str) -> None:
    fs = min(rect.height * 0.9, 10.0)
    width = pymupdf.get_text_length(label, fontname="helv", fontsize=fs)
    if width > rect.width:
        fs = max(4.0, fs * rect.width / width)
    baseline_y = rect.y0 + (rect.height + fs * 0.7) / 2
    page.insert_text((rect.x0, baseline_y), label, fontsize=fs, fontname="helv", color=(0.25, 0.25, 0.25))
