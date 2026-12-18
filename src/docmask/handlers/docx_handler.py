"""DOCX işleyici.

python-docx'in paragraf API'si yerine doğrudan WordprocessingML üzerinde
çalışır; böylece:

* bir değer birden çok ``<w:r>`` run'ına bölünmüş olsa da bulunur
  ("Ah" + **"met"** + " Yılmaz") ve ilk run'ın biçimi korunarak değiştirilir,
* gövde, tablolar (iç içe dahil), metin kutuları, içerik denetimleri,
  header/footer, dipnot/sonnot ve yorumlar kapsanır,
* izlenen değişikliklerdeki silinmiş metin (``<w:delText>``) ve alan kodları
  (``<w:instrText>``, örn. ``HYPERLINK "mailto:…"``) de maskelenir,
* hyperlink hedefleri (``mailto:ahmet@…``) ve yazar meta verileri temizlenir.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import docx
from lxml import etree

from ..models import Replacement, Segment
from .base import DocumentHandler

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

TEXT_PART = re.compile(r"^/word/(document|header\d*|footer\d*|footnotes|endnotes|comments)\.xml$")
META_PART = re.compile(r"^/word/(people|commentsExtended|commentsIds|commentsExtensible)\.xml$")
APP_PART = "/docProps/app.xml"
AUTHOR_ATTRS = {"author", "initials", "userId", "providerId"}


@dataclass
class _XmlPart:
    part: object
    root: etree._Element
    generic: bool  # True: python-docx bunu blob olarak tutuyor, geri yazmak gerekir


OCR_IMAGE_TYPES = {
    "image/png": "png", "image/jpeg": "jpg", "image/jpg": "jpg", "image/pjpeg": "jpg",
    "image/bmp": "png", "image/x-bmp": "png", "image/gif": "png", "image/tiff": "png",
}


@dataclass
class _ImageSeg:
    part: object
    pdf: object  # pymupdf.Document (sayfanın yaşaması için referans tutulur)
    page: object
    boxes: list
    fmt: str
    line_ids: list
    line_boxes: list


@dataclass
class _SegNodes:
    nodes: list[etree._Element]
    texts: list[str]


class DocxHandler(DocumentHandler):
    extensions = (".docx", ".docm", ".dotx")

    def __init__(self, source: str | Path | bytes, *, ocr: bool = False, ocr_language: str = "tur+eng",
                 image_redaction: str = "line", ocr_engine=None) -> None:
        super().__init__()
        from ..ocr import make_engine

        self.ocr_engine = make_engine(ocr_engine, language=ocr_language) if ocr else None
        if image_redaction not in ("line", "word"):
            raise ValueError("image_redaction: 'line' | 'word'")
        self.image_redaction = image_redaction
        self.ocr = ocr
        self.ocr_language = ocr_language
        self._images: dict[int, _ImageSeg] = {}
        stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
        self.doc = docx.Document(stream)
        self._parts: list[_XmlPart] = []
        self._meta_parts: list[_XmlPart] = []
        self._seg_nodes: list[_SegNodes] = []
        self._segments: list[Segment] = []
        image_parts = []
        for part in self.doc.part.package.iter_parts():
            name = str(part.partname)
            if TEXT_PART.match(name):
                self._parts.append(self._load(part))
            elif META_PART.match(name) or name == APP_PART:
                self._meta_parts.append(self._load(part))
            elif name.startswith("/word/media/") and part.content_type.startswith("image/"):
                image_parts.append(part)
        self._build()
        if image_parts and not ocr:
            self.warnings.append(
                f"DOCX içinde {len(image_parts)} görsel var; görsellerdeki metin (şema, taranmış kimlik vb.) "
                "maskelenmedi. ocr=True ile görseller OCR'lanıp maskelenir."
            )
        elif image_parts:
            self._ocr_images(image_parts)

    @staticmethod
    def _load(part) -> _XmlPart:
        el = getattr(part, "_element", None)
        if el is not None:
            return _XmlPart(part, el, False)
        return _XmlPart(part, etree.fromstring(part.blob), True)

    # ------------------------------------------------------------------
    def _build(self) -> None:
        for xp in self._parts:
            for p in xp.root.iter(f"{W}p"):
                for tag, kind in ((f"{W}t", "paragraph"), (f"{W}delText", "deleted"), (f"{W}instrText", "field")):
                    nodes = [t for t in p.iter(tag) if _owner_p(t) is p]
                    if not nodes:
                        continue
                    texts = [t.text or "" for t in nodes]
                    if not "".join(texts).strip():
                        continue
                    seg_id = len(self._segments)
                    self._segments.append(Segment(seg_id, "".join(texts), kind))
                    self._seg_nodes.append(_SegNodes(nodes, texts))

    def _ocr_images(self, parts) -> None:
        """Görselleri OCR'lar; metin içerenleri "image" segmenti olarak ekler.

        OCR motoru (Tesseract / Azure DI / özel) koordinatları görselin piksel
        uzayında döndürür. Maskeleme, görselin 1 pt = 1 piksel ölçekli bir PDF
        sayfasına yerleştirilip gerçek redaksiyonla (piksel temizleme)
        yapılmasıyla olur; görsel aynı formatta geri yazılır.
        """
        from concurrent.futures import ThreadPoolExecutor

        import pymupdf

        from ..ocr import ocr_to_text

        engine = self.ocr_engine
        jobs, skipped = [], []
        for part in parts:
            fmt = OCR_IMAGE_TYPES.get(part.content_type)
            if fmt is None:
                skipped.append(str(part.partname).rsplit("/", 1)[-1])
            else:
                jobs.append((part, fmt))

        def run(job):
            try:
                return engine.ocr_image(job[0].blob), None
            except Exception as e:  # noqa: BLE001
                return None, e

        if getattr(engine, "parallel", False) and len(jobs) > 1:
            with ThreadPoolExecutor(max_workers=getattr(engine, "max_workers", 4)) as ex:
                results = list(ex.map(run, jobs))
        else:
            results = [run(j) for j in jobs]

        failed = 0
        for (part, fmt), (res, err) in zip(jobs, results):
            if err is not None:
                failed += 1
                self.warnings.append(f"Görsel OCR'lanamadı ({part.partname}, {engine.name}): {err}")
                continue
            text, boxes, line_ids, line_boxes = ocr_to_text(res)
            if not text.strip():
                continue
            pdf = pymupdf.open()
            page = pdf.new_page(width=res.width, height=res.height)
            page.insert_image(page.rect, stream=part.blob)
            seg_id = len(self._segments)
            self._segments.append(Segment(seg_id, text, "image"))
            self._seg_nodes.append(_SegNodes([], []))
            self._images[seg_id] = _ImageSeg(part, pdf, page, boxes, fmt, line_ids, line_boxes)
        if failed and failed == len(jobs):
            # Tüm görseller başarısızsa (servis kapalı vb.) sessizce devam etme
            raise RuntimeError(f"OCR motoru ({engine.name}) hiçbir görseli işleyemedi: {self.warnings[-1]}")
        if skipped:
            self.warnings.append(
                f"OCR desteklenmeyen görsel formatı ({', '.join(skipped)}; WMF/EMF vektör) — maskelenmedi."
            )

    def _apply_images(self, replacements: list[Replacement]) -> None:
        import pymupdf

        from .pdf_handler import _line_rects, _span_rects

        by_img: dict[int, list[Replacement]] = {}
        for r in replacements:
            if r.span.segment in self._images:
                by_img.setdefault(r.span.segment, []).append(r)
        for seg_id, reps in by_img.items():
            im = self._images[seg_id]
            for r in reps:
                # "line": OCR satırının tamamı karartılır. OCR'ın parçalı/bozuk okuduğu
                # komşu kelimeler (soyadı, ikinci ad) bu sayede açıkta kalmaz.
                rects = (_line_rects(im.line_ids, im.line_boxes, r.span.start, r.span.end)
                         if self.image_redaction == "line" else [])
                rects += _span_rects(im.boxes, r.span.start, r.span.end, ocr=True)
                for rect in rects:
                    im.page.add_redact_annot(rect, fill=(0, 0, 0), cross_out=False)
            im.page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_PIXELS,
                                     graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
            out = im.page.get_pixmap(matrix=pymupdf.Identity, alpha=False)
            im.part._blob = out.tobytes("jpg", jpg_quality=92) if im.fmt == "jpg" else out.tobytes("png")

    def segments(self) -> list[Segment]:
        return self._segments

    def apply(self, replacements: list[Replacement]) -> None:
        self._apply_images(replacements)
        by_seg: dict[int, list[Replacement]] = {}
        for r in replacements:
            if r.span.segment in self._images:
                continue
            by_seg.setdefault(r.span.segment, []).append(r)
        for seg_id, reps in by_seg.items():
            sn = self._seg_nodes[seg_id]
            new = _rewrite(sn.texts, [(r.span.start, r.span.end, r.replacement) for r in reps])
            for node, old, txt in zip(sn.nodes, sn.texts, new):
                if txt != old:
                    node.text = txt
                    node.set(XML_SPACE, "preserve")
        self._mask_hyperlink_targets(replacements)

    def _mask_hyperlink_targets(self, replacements: list[Replacement]) -> None:
        pairs = {r.span.text: r.replacement for r in replacements
                 if len(r.span.text) >= 3 and r.span.segment not in self._images}
        if not pairs:
            return
        for xp in self._parts:
            for rel in xp.part.rels.values():
                if not rel.is_external:
                    continue
                target = rel.target_ref
                new = target
                for orig, rep in pairs.items():
                    if orig.lower() in new.lower():
                        new = re.sub(re.escape(orig), rep.strip("[]") or "masked", new, flags=re.IGNORECASE)
                if new != target:
                    rel._target = new

    def scrub_metadata(self) -> None:
        # Kaydedilmiş önizleme küçük resmi (docProps/thumbnail.*) ilk sayfayı
        # görüntü olarak içerir -> PII sızıntısı. Kaldır.
        pkg_rels = self.doc.part.package.rels
        for rid, rel in list(pkg_rels.items()):
            if rel.reltype.endswith("/metadata/thumbnail"):
                pkg_rels.pop(rid)
        cp = self.doc.core_properties
        for attr in ("author", "last_modified_by", "comments", "keywords", "subject", "category",
                     "content_status", "identifier", "version"):
            try:
                setattr(cp, attr, "")
            except (ValueError, AttributeError):
                pass
        for xp in self._parts + self._meta_parts:
            for el in xp.root.iter():
                if not isinstance(el.tag, str):
                    continue
                for attr in list(el.attrib):
                    local = etree.QName(attr).localname
                    if local in AUTHOR_ATTRS:
                        el.set(attr, "A" if local == "initials" else "Anonim")
            if str(xp.part.partname) == APP_PART:
                for el in xp.root.iter():
                    if isinstance(el.tag, str) and etree.QName(el).localname in ("Company", "Manager"):
                        el.text = ""

    # ------------------------------------------------------------------
    def _flush(self) -> None:
        for xp in self._parts + self._meta_parts:
            if xp.generic:
                xp.part._blob = etree.tostring(xp.root, xml_declaration=True, encoding="UTF-8", standalone=True)

    def save(self, path: str | Path) -> None:
        self._flush()
        self.doc.save(str(path))

    def to_bytes(self) -> bytes:
        self._flush()
        buf = io.BytesIO()
        self.doc.save(buf)
        return buf.getvalue()


def _owner_p(el: etree._Element) -> etree._Element | None:
    for anc in el.iterancestors(f"{W}p"):
        return anc
    return None


def _rewrite(texts: list[str], reps: list[tuple[int, int, str]]) -> list[str]:
    """Run'lara bölünmüş metinde [start,end) aralıklarını değiştirir.

    Değişiklik, aralığın başladığı run'a yazılır (biçimi korunur); aralığın
    kapsadığı diğer run'lardan ilgili karakterler silinir.
    """
    bounds = []
    pos = 0
    for t in texts:
        bounds.append((pos, pos + len(t)))
        pos += len(t)
    new = list(texts)
    for s, e, rep in sorted(reps, key=lambda x: x[0], reverse=True):
        first = next(i for i, (a, b) in enumerate(bounds) if a <= s < b)
        last = next(i for i, (a, b) in enumerate(bounds) if a < e <= b)
        a_f = bounds[first][0]
        a_l = bounds[last][0]
        if first == last:
            new[first] = new[first][: s - a_f] + rep + new[first][e - a_f:]
        else:
            new[first] = new[first][: s - a_f] + rep
            for k in range(first + 1, last):
                new[k] = ""
            new[last] = new[last][e - a_l:]
    return new
