"""OCR motorları.

İki motor var, ikisi de aynı arayüzü uygular (``ocr_image(bytes) -> OcrResult``,
koordinatlar verilen görüntünün piksel uzayında):

* ``TesseractOCR`` — yerel, PyMuPDF üzerinden Tesseract (varsayılan).
* ``AzureDocumentIntelligenceOCR`` — Azure AI Document Intelligence v4
  ``prebuilt-read`` (bulut ya da kurum içi container). Karmaşık düzenlerde
  (şemalar, tablolar, düşük kaliteli taramalar) Tesseract'tan belirgin şekilde
  daha iyi okur.

Kendi motorunuzu eklemek için ``name``, ``parallel`` ve ``ocr_image`` içeren
herhangi bir nesne verebilirsiniz (ör. vLLM üzerindeki bir görsel-dil modeli).
"""
from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

log = logging.getLogger("docmask.ocr")

BBox = tuple[float, float, float, float]


@dataclass
class OcrWord:
    text: str
    bbox: BBox
    char_boxes: list[BBox] | None = None  # varsa karakter düzeyinde kutular
    confidence: float | None = None


@dataclass
class OcrLine:
    words: list[OcrWord]
    bbox: BBox


@dataclass
class OcrResult:
    width: float
    height: float
    lines: list[OcrLine] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(" ".join(w.text for w in ln.words) for ln in self.lines)


class OcrError(RuntimeError):
    pass


class OcrEngine(Protocol):
    name: str
    parallel: bool  # ocr_image farklı thread'lerden aynı anda çağrılabilir mi

    def ocr_image(self, data: bytes) -> OcrResult: ...


def _union(boxes: list[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def _image_size(data: bytes) -> tuple[int, int]:
    import pymupdf

    pix = pymupdf.Pixmap(data)
    return pix.width, pix.height


# ---------------------------------------------------------------------------
# Tesseract
# ---------------------------------------------------------------------------


@dataclass
class TesseractOCR:
    language: str = "tur+eng"
    min_side_px: int = 2500  # bundan küçük görseller OCR öncesi (en fazla 2x) büyütülür
    name: str = "tesseract"
    parallel: bool = False  # PyMuPDF thread-safe değil

    def ocr_image(self, data: bytes) -> OcrResult:
        import pymupdf

        w, h = _image_size(data)
        doc = pymupdf.open()
        page = doc.new_page(width=w, height=h)  # 1 pt = 1 piksel
        page.insert_image(page.rect, stream=data)
        scale = min(2.0, max(1.0, self.min_side_px / max(w, h)))
        try:
            tp = page.get_textpage_ocr(language=self.language, dpi=int(72 * scale), full=True)
        except Exception as e:  # noqa: BLE001
            raise OcrError(f"Tesseract çalıştırılamadı ({e}). tesseract-ocr ve dil paketlerini kurun, "
                           "gerekirse TESSDATA_PREFIX tanımlayın.") from e
        raw = page.get_text("rawdict", textpage=tp)
        result = OcrResult(w, h)
        for block in raw.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                words: list[OcrWord] = []
                cur_c: list[str] = []
                cur_b: list[BBox] = []

                def flush() -> None:
                    if cur_c:
                        words.append(OcrWord("".join(cur_c), _union(cur_b), list(cur_b)))
                    cur_c.clear()
                    cur_b.clear()

                for span in line.get("spans", []):
                    for ch in span.get("chars", []):
                        if ch["c"].isspace():
                            flush()
                        else:
                            cur_c.append(ch["c"])
                            cur_b.append(tuple(ch["bbox"]))
                flush()
                if words:
                    result.lines.append(OcrLine(words, tuple(line["bbox"])))
        doc.close()
        return result


# ---------------------------------------------------------------------------
# Azure AI Document Intelligence (v4, prebuilt-read)
# ---------------------------------------------------------------------------

DI_API_VERSION = "2024-11-30"
_DI_FORMATS = ("png", "jpeg", "jpg", "bmp", "tiff", "tif")


def normalize_di_url(url: str, model: str = "prebuilt-read", api_version: str = DI_API_VERSION) -> str:
    """Tam analyze URL'i ya da yalnızca endpoint kabul eder.

    ``http://host``                                   → …/documentintelligence/documentModels/prebuilt-read:analyze?api-version=…
    ``http://host/documentintelligence/…:analyze?…``  → olduğu gibi (api-version yoksa eklenir)
    """
    url = url.strip()
    parts = urlsplit(url)
    path = parts.path
    if ":analyze" not in path:
        path = path.rstrip("/") + f"/documentintelligence/documentModels/{model}:analyze"
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query.setdefault("api-version", api_version)
    return urlunsplit((parts.scheme, parts.netloc, path, urlencode(query), ""))


@dataclass
class AzureDocumentIntelligenceOCR:
    """Azure DI ``prebuilt-read`` istemcisi (bulut veya kurum içi container).

    >>> AzureDocumentIntelligenceOCR(
    ...     url="http://ocr-di.example.local/documentintelligence/documentModels/prebuilt-read:analyze?api-version=2024-11-30",
    ...     api_key=None,  # anahtar yoksa başlık hiç gönderilmez
    ... )
    """

    url: str = field(default_factory=lambda: os.environ.get("DOCMASK_OCR_URL") or os.environ.get("OCRV4_URL") or "")
    api_key: str | None = field(default_factory=lambda: os.environ.get("DOCMASK_OCR_API_KEY") or None)
    timeout: float = 60.0
    poll_interval: float = 0.5
    max_wait: float = 180.0  # tek görsel için toplam bekleme üst sınırı
    max_side: int = 10000  # Azure DI görsel limiti (piksel); daha büyükler küçültülür, koordinatlar geri ölçeklenir
    max_bytes: int = 50 * 1024 * 1024
    max_retries: int = 4
    locale: str | None = None  # ör. "tr"; boşsa servis otomatik algılar
    rewrite_operation_location: bool = True  # container ingress arkasındaysa iç host adını düzelt
    verify: bool | str = True
    trust_env: bool = True
    transport: httpx.BaseTransport | None = None
    name: str = "azure_di"
    parallel: bool = True
    max_workers: int = 4

    def __post_init__(self) -> None:
        if not self.url:
            raise ValueError("Azure DI URL'i gerekli (url=… ya da DOCMASK_OCR_URL / OCRV4_URL ortam değişkeni).")
        self.url = normalize_di_url(self.url)
        if self.locale:
            p = urlsplit(self.url)
            q = dict(parse_qsl(p.query))
            q["locale"] = self.locale
            self.url = urlunsplit((p.scheme, p.netloc, p.path, urlencode(q), ""))
        headers = {"Ocp-Apim-Subscription-Key": self.api_key} if self.api_key else {}
        self._client = httpx.Client(timeout=self.timeout, headers=headers, verify=self.verify,
                                    trust_env=self.trust_env, transport=self.transport)
        self._lock = threading.Lock()

    # -- public -------------------------------------------------------------
    def ocr_image(self, data: bytes) -> OcrResult:
        orig_w, orig_h = _image_size(data)
        payload, scale = self._prepare(data, orig_w, orig_h)
        result_json = self._analyze(payload)
        return self._parse(result_json, orig_w, orig_h, scale)

    def close(self) -> None:
        self._client.close()

    # -- internals ----------------------------------------------------------
    def _prepare(self, data: bytes, w: int, h: int) -> tuple[bytes, float]:
        """Gerekirse küçültür / yeniden kodlar. (gönderilecek bayt, ölçek) döner."""
        import pymupdf

        fmt = _sniff(data)
        scale = min(1.0, self.max_side / max(w, h))
        if scale >= 1.0 and fmt in _DI_FORMATS and len(data) <= self.max_bytes:
            return data, 1.0
        pix = pymupdf.Pixmap(data)
        if pix.alpha:
            pix = pymupdf.Pixmap(pix, 0)
        if scale < 1.0:
            pix = pymupdf.Pixmap(pix, max(1, int(w * scale)), max(1, int(h * scale)), None)
            scale = pix.width / w
        out = pix.tobytes("png")
        if len(out) > self.max_bytes:
            out = pix.tobytes("jpg", jpg_quality=90)
        log.debug("Görsel Azure DI için hazırlandı: %dx%d → ölçek %.3f, %d bayt", w, h, scale, len(out))
        return out, scale

    def _request(self, method: str, url: str, **kw) -> httpx.Response:
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self._client.request(method, url, **kw)
            except httpx.HTTPError as e:
                if attempt == self.max_retries:
                    raise OcrError(f"Azure DI'ye bağlanılamadı ({urlsplit(url).netloc}): {e}") from e
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 429 or r.status_code >= 500:
                if attempt == self.max_retries:
                    raise OcrError(f"Azure DI HTTP {r.status_code}: {r.text[:300]}")
                wait = _retry_after(r, delay)
                log.warning("Azure DI HTTP %s, %.1f sn sonra tekrar (%d/%d)", r.status_code, wait, attempt,
                            self.max_retries)
                time.sleep(wait)
                delay *= 2
                continue
            return r
        raise OcrError("unreachable")

    def _analyze(self, payload: bytes) -> dict:
        r = self._request("POST", self.url, content=payload, headers={"Content-Type": "application/octet-stream"})
        if r.status_code == 200 and "analyzeResult" in (r.text or ""):
            return r.json()  # bazı ara katmanlar senkron dönebilir
        if r.status_code != 202:
            raise OcrError(f"Azure DI analyze HTTP {r.status_code}: {r.text[:500]}")
        op = r.headers.get("operation-location") or r.headers.get("Operation-Location")
        if not op:
            raise OcrError("Azure DI yanıtında Operation-Location başlığı yok.")
        op = self._fix_operation_location(op)
        deadline = time.monotonic() + self.max_wait
        interval = self.poll_interval
        while True:
            pr = self._request("GET", op)
            if pr.status_code != 200:
                raise OcrError(f"Azure DI sonuç HTTP {pr.status_code}: {pr.text[:500]}")
            body = pr.json()
            status = str(body.get("status", "")).lower()
            if status == "succeeded":
                return body
            if status in ("failed", "canceled", "cancelled"):
                raise OcrError(f"Azure DI analizi başarısız: {body.get('error') or body}")
            if time.monotonic() > deadline:
                raise OcrError(f"Azure DI {self.max_wait:.0f} sn içinde sonuçlanmadı (status={status}).")
            time.sleep(_retry_after(pr, interval))
            interval = min(interval * 1.5, 2.0)

    def _fix_operation_location(self, op: str) -> str:
        """Container ingress arkasında Operation-Location bazen iç adresi
        (ör. http://localhost:5000/…) gösterir; istek atılan host ile değiştir."""
        if not self.rewrite_operation_location:
            return op
        o, base = urlsplit(op), urlsplit(self.url)
        if (o.scheme, o.netloc) != (base.scheme, base.netloc):
            fixed = urlunsplit((base.scheme, base.netloc, o.path, o.query, o.fragment))
            log.debug("Operation-Location yeniden yazıldı: %s → %s", op, fixed)
            return fixed
        return op

    @staticmethod
    def _parse(body: dict, orig_w: int, orig_h: int, scale: float) -> OcrResult:
        ar = body.get("analyzeResult") or {}
        pages = ar.get("pages") or []
        result = OcrResult(orig_w, orig_h)
        if not pages:
            return result
        page = pages[0]
        unit = (page.get("unit") or "pixel").lower()
        # Koordinatları orijinal görüntünün piksel uzayına çevir
        if unit == "pixel":
            fx = fy = 1.0 / scale
        else:  # "inch" vb. — sayfa boyutuna oranla
            fx = orig_w / float(page.get("width") or 1)
            fy = orig_h / float(page.get("height") or 1)

        def bbox(poly: list[float] | None) -> BBox | None:
            if not poly or len(poly) < 4:
                return None
            xs, ys = poly[0::2], poly[1::2]
            return (min(xs) * fx, min(ys) * fy, max(xs) * fx, max(ys) * fy)

        words = []
        for wd in page.get("words") or []:
            b = bbox(wd.get("polygon"))
            if b is None or not (wd.get("content") or "").strip():
                continue
            span = wd.get("span") or {}
            words.append((span.get("offset", -1), OcrWord(wd["content"], b, None, wd.get("confidence"))))

        used: set[int] = set()
        for ln in page.get("lines") or []:
            lb = bbox(ln.get("polygon"))
            spans = [(s.get("offset", 0), s.get("offset", 0) + s.get("length", 0)) for s in ln.get("spans") or []]
            members = [i for i, (off, _) in enumerate(words)
                       if i not in used and any(a <= off < b for a, b in spans)]
            if not members and lb is not None:  # span yoksa: merkez kutu içinde mi
                members = [i for i, (_, w) in enumerate(words) if i not in used and _center_in(w.bbox, lb)]
            if not members:
                continue
            used.update(members)
            lw = [words[i][1] for i in sorted(members, key=lambda i: words[i][1].bbox[0])]
            result.lines.append(OcrLine(lw, lb or _union([w.bbox for w in lw])))
        for i, (_, w) in enumerate(words):  # satıra bağlanamayan kelimeler
            if i not in used:
                result.lines.append(OcrLine([w], w.bbox))
        return result


def _center_in(b: BBox, outer: BBox) -> bool:
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _retry_after(r: httpx.Response, default: float) -> float:
    ra = r.headers.get("retry-after")
    if ra:
        try:
            return max(default, min(60.0, float(ra)))
        except ValueError:
            pass
    return default


def _sniff(data: bytes) -> str:
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:3] == b"\xff\xd8\xff":
        return "jpeg"
    if data[:2] == b"BM":
        return "bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    return "unknown"


# ---------------------------------------------------------------------------
# OcrResult → segment metni + karakter kutuları
# ---------------------------------------------------------------------------


def ocr_to_text(result: OcrResult, transform=None) -> tuple[str, list, list, list]:
    """OCR sonucunu docmask segment biçimine çevirir.

    Dönüş: (metin, karakter başına Rect|None, karakter başına satır id|None,
    satır kutuları). ``transform`` piksel Rect'ini hedef koordinata çevirir
    (PDF sayfası için ölçek + derotasyon).
    """
    import pymupdf

    def R(b: BBox) -> pymupdf.Rect:
        r = pymupdf.Rect(b)
        return transform(r) if transform else r

    chars: list[str] = []
    boxes: list = []
    line_ids: list = []
    line_boxes: list = []
    for ln in result.lines:
        lid = len(line_boxes)
        line_boxes.append(R(ln.bbox))
        for wi, w in enumerate(ln.words):
            if wi > 0:  # boşluk: iki kelime arasındaki aralık (kutular kesintisiz birleşsin)
                prev = ln.words[wi - 1].bbox
                gap = (min(prev[2], w.bbox[0]), min(prev[1], w.bbox[1]),
                       max(prev[2], w.bbox[0]), max(prev[3], w.bbox[3]))
                chars.append(" ")
                boxes.append(R(gap))
                line_ids.append(lid)
            if w.char_boxes and len(w.char_boxes) == len(w.text):
                cbs = w.char_boxes
            else:  # karakter kutusu yoksa kelime kutusunu eşit böl
                x0, y0, x1, y1 = w.bbox
                n = max(1, len(w.text))
                step = (x1 - x0) / n
                cbs = [(x0 + i * step, y0, x0 + (i + 1) * step, y1) for i in range(n)]
            for c, cb in zip(w.text, cbs):
                chars.append(c)
                boxes.append(R(cb))
                line_ids.append(lid)
        chars.append("\n")
        boxes.append(None)
        line_ids.append(None)
    return "".join(chars), boxes, line_ids, line_boxes


def make_engine(spec: "OcrEngine | str | None", language: str = "tur+eng", **kw: Any) -> OcrEngine:
    """'tesseract' | 'azure' | motor nesnesi → motor."""
    if spec is None or spec == "tesseract":
        return TesseractOCR(language=language)
    if isinstance(spec, str):
        if spec.lower() in ("azure", "azure_di", "di", "ocrv4"):
            return AzureDocumentIntelligenceOCR(**{k: v for k, v in kw.items() if v is not None})
        raise ValueError(f"Bilinmeyen OCR motoru: {spec!r} (tesseract | azure)")
    return spec
