"""Span birleştirme ve maskeleme stratejileri."""
from __future__ import annotations

import hashlib
import hmac
import re
from enum import Enum
from typing import Iterable

from .detectors.llm import find_value, is_local_value
from .models import EntityType, Segment, SegmentIndex, Span
from .validators import fold


class Strategy(str, Enum):
    PSEUDONYM = "pseudonym"  # [AD_SOYAD_1] — belge içinde tutarlı takma ad
    LABEL = "label"  # [AD_SOYAD]
    REDACT = "redact"  # ████ (DOCX) / siyah kutu (PDF)
    PARTIAL = "partial"  # TR** **** … 1234, A*** Y*****, a***@ornek.com
    HASH = "hash"  # [TCKN:3fa9c01b2e] — HMAC, belgeler arası tutarlı


_WS = re.compile(r"\s+")


def normalize(value: str) -> str:
    v = value.strip()
    alnum = [c for c in v if c.isalnum()]
    if alnum and sum(c.isdigit() for c in alnum) / len(alnum) >= 0.6:
        return "".join(alnum).upper()
    return _WS.sub(" ", fold(v))


def value_hash(value: str) -> str:
    return hashlib.sha256(normalize(value).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Span işlemleri
# ---------------------------------------------------------------------------

_SOURCE_RANK = {"deny_list": 3, "custom": 2, "regex": 1, "llm": 0}


def _priority(s: Span) -> tuple:
    return (s.validated, _SOURCE_RANK.get(s.source, 0), s.length)


_RUN = re.compile(r"\w+(?:[\s.\-/]\w+)*")
_GROUP = re.compile(r"\w+")


def _is_digit_heavy(v: str) -> bool:
    alnum = [c for c in v if c.isalnum()]
    return bool(alnum) and sum(c.isdigit() for c in alnum) / len(alnum) >= 0.6


def find_values(index: SegmentIndex, values: Iterable[str]) -> dict[str, list[tuple[int, int, int, str]]]:
    """Birden çok değeri tek seferde arar.

    Rakam ağırlıklı değerler (TCKN, IBAN, telefon, kart…) için tek geçişli
    token eşleştirme kullanılır: metindeki "kelime grupları" birleştirilip bir
    sözlükte aranır. Bu, ``value_pattern`` ile aynı sonucu verir (gruplar arası
    tek ayraç, kelime sınırı) ama binlerce değerde değer başına tarama yapmaz.
    Diğer değerler ``find_value`` ile aranır.
    """
    out: dict[str, list[tuple[int, int, int, str]]] = {}
    compact: dict[str, list[str]] = {}
    for v in values:
        v = v.strip()
        if not v:
            continue
        if _is_digit_heavy(v):
            key = "".join(c for c in v if c.isalnum()).upper()
            compact.setdefault(key, []).append(v)
            out.setdefault(v, [])
        else:
            out[v] = list(find_value(index, v))
    if compact:
        maxlen = max(len(k) for k in compact)
        firsts = {k[0] for k in compact}
        text = index.text
        import bisect

        for run in _RUN.finditer(text):
            groups = [(g.start(), g.end(), g.group(0).upper()) for g in _GROUP.finditer(text, run.start(), run.end())]
            for i, (gs, _, gtxt) in enumerate(groups):
                if gtxt[0] not in firsts:
                    continue
                acc = ""
                for j in range(i, len(groups)):
                    acc += groups[j][2]
                    if len(acc) > maxlen:
                        break
                    if acc in compact:
                        ge = groups[j][1]
                        k = bisect.bisect_right(index.starts, gs) - 1
                        base = index.starts[k]
                        hit = (index.segments[k].id, gs - base, ge - base, text[gs:ge])
                        for v in compact[acc]:
                            out[v].append(hit)
    return out


def propagate(spans: list[Span], segments: list[Segment]) -> list[Span]:
    """Bulunan her değeri tüm segmentlerde arar (farklı biçimde yazılmış
    tekrarlar dahil: "12345678901" ↔ "123 456 789 01")."""
    seen: dict[tuple[str, EntityType], Span] = {}
    for s in spans:
        if is_local_value(s.text, s.type):
            continue  # kısa sayı / doğum tarihi: yalnızca bulunduğu yerde
        key = (normalize(s.text), s.type)
        if key not in seen or _priority(s) > _priority(seen[key]):
            seen[key] = s
    out = list(spans)
    index = SegmentIndex(segments)
    by_value: dict[str, list[Span]] = {}
    for s in seen.values():
        by_value.setdefault(s.text.strip(), []).append(s)
    for value, hits in find_values(index, by_value).items():
        for s in by_value[value]:
            for seg_id, start, end, text in hits:
                out.append(Span(seg_id, start, end, s.type, text, s.source, s.validated))
    return out


OCR_KINDS = ("image", "ocr_page")
_WORD4 = re.compile(r"\w{4,}")


def fuzzy_ocr_spans(spans: list[Span], segments: list[Segment], threshold: float = 0.8) -> list[Span]:
    """OCR metninde, tespit edilen isimlerin bozuk okunmuş parçalarını yakalar.

    OCR "Murat Can Özkaldıran"ı "urat Can Özkaldı" ya da "Gümsbaş" gibi
    okuyabilir; LLM bu parçaları tanımaz. Belgede bulunan kişi (ve açıksa
    kurum) adlarının ≥4 harfli kelimelerine benzerliği ≥ threshold olan OCR
    kelimeleri de maskelenir. Yalnızca OCR segmentlerinde çalışır.
    """
    from difflib import SequenceMatcher

    ocr_segs = [s for s in segments if s.kind in OCR_KINDS]
    if not ocr_segs:
        return []
    names: dict[str, EntityType] = {}
    for s in spans:
        if s.type in (EntityType.PERSON, EntityType.ORGANIZATION):
            for w in _WORD4.findall(s.text):
                names.setdefault(fold(w), s.type)
    if not names:
        return []
    out: list[Span] = []
    for seg in ocr_segs:
        for m in _WORD4.finditer(seg.text):
            tok = fold(m.group())
            for name, et in names.items():
                if abs(len(name) - len(tok)) > 4:
                    continue
                if tok == name or SequenceMatcher(None, tok, name).ratio() >= threshold:
                    out.append(Span(seg.id, m.start(), m.end(), et, m.group(), "ocr_fuzzy"))
                    break
    return out


_BIRTH_HEADERS = ("birth year", "year of birth", "date of birth", "birth date", "dogum yili", "dogum tarihi",
                  "d. tarihi", "d.tarihi", "dob")
_DATE_CELL = re.compile(r"\s*(?:(?:\d{1,2}[./-]){2})?(1[89]\d{2}|20\d{2})\s*")


def birth_table_completion(spans: list[Span], segments: list[Segment], max_rows: int = 80,
                           person_window: int = 4) -> list[Span]:
    """Tablo sütunundaki doğum yılları/tarihleri.

    "Name | Current Role | Birth year | …" gibi tablolarda yıl, başlıktan
    hücreler kadar uzakta tek başına durur ("1952"); bağlam kuralı da LLM de
    bunu kaçırabiliyor. Başlıktan sonraki satırlarda yalnızca yıl/tarih içeren
    bir hücre, yakınında (±person_window) bir kişi adı varsa doğum tarihi
    sayılır.
    """
    import datetime

    max_year = datetime.date.today().year - 14
    person_pos = set()
    pos = {seg.id: i for i, seg in enumerate(segments)}
    for sp in spans:
        if sp.type is EntityType.PERSON and sp.segment in pos:
            person_pos.add(pos[sp.segment])
    if not person_pos:
        return []
    out: list[Span] = []
    for i, seg in enumerate(segments):
        if fold(seg.text.strip()).rstrip(":") not in _BIRTH_HEADERS:
            continue
        for j in range(i + 1, min(len(segments), i + 1 + max_rows)):
            m = _DATE_CELL.fullmatch(segments[j].text)
            if not m or not (1900 <= int(m.group(1)) <= max_year):
                continue
            if any(abs(j - k) <= person_window for k in person_pos):
                t = segments[j].text
                a = len(t) - len(t.lstrip())
                out.append(Span(segments[j].id, a, len(t.rstrip()), EntityType.BIRTH_DATE, t.strip(), "table"))
    return out


def org_list_completion(spans: list[Span], segments: list[Segment], window: int = 6) -> list[Span]:
    """Tablo/liste tamamlama (yalnızca KURUM açıkken).

    Tedarikçi/müşteri tablolarında hücrelerin çoğu kurum olarak bulunurken,
    hukuki eki olmayan ve modelin atladığı birkaç satır ("AGORA YEM TARIM")
    açıkta kalabiliyor. Bir segment kısa, büyük harfle başlayan, çoğunluğu
    büyük harfli kelimelerden oluşan ve sektör/unvan kelimesi içeren bir
    ifadeyse ve yakın komşu segmentlerden biri (±window) tamamen bir kurum
    adıysa, o segment de kurum adı sayılır.
    """
    from .detectors.llm import _LEGAL_TOKENS, _SECTOR_TOKENS

    # "Group Name", "Group Company" gibi tablo başlıkları ipucu sayılmaz
    cues = (_SECTOR_TOKENS | _LEGAL_TOKENS) - {"ve", "and", "&", "ic", "dis", "co", "as", "sa", "ag", "group",
                                                "companies", "grubu", "sirketleri", "sirketler"}
    pos = {seg.id: i for i, seg in enumerate(segments)}
    has_span: set[int] = set()
    org_cells: set[int] = set()
    by_seg: dict[int, list[Span]] = {}
    for sp in spans:
        by_seg.setdefault(sp.segment, []).append(sp)
    for seg_id, sps in by_seg.items():
        i = pos.get(seg_id)
        if i is None:
            continue
        has_span.add(i)
        body = segments[i].text.strip()
        org_len = sum(sp.length for sp in sps if sp.type is EntityType.ORGANIZATION)
        if body and org_len >= 0.6 * len(body):
            org_cells.add(i)
    if not org_cells:
        return []
    out: list[Span] = []
    for i, seg in enumerate(segments):
        if i in has_span:
            continue
        t = seg.text.strip()
        if not t or len(t) > 60 or not t[0].isupper() or sum(c.isdigit() for c in t) > 2:
            continue
        words = t.split()
        alpha_words = [w for w in words if w[0].isalpha()]
        if not (2 <= len(words) <= 7) or not alpha_words:
            continue
        if sum(w[0].isupper() for w in alpha_words) < 0.7 * len(alpha_words):
            continue
        if not any(fold(w.strip(".,()")) in cues for w in words):
            continue
        if any(j in org_cells for j in range(i - window, i + window + 1) if j != i):
            start = seg.text.index(t)
            out.append(Span(seg.id, start, start + len(t), EntityType.ORGANIZATION, t, "list"))
    return out


def allow_intervals(segments: list[Segment], allow_list: Iterable[str]) -> dict[int, list[tuple[int, int]]]:
    terms = [a for a in allow_list if a.strip()]
    out: dict[int, list[tuple[int, int]]] = {}
    if not terms:
        return out
    index = SegmentIndex(segments)
    for term in terms:
        for seg_id, start, end, _ in find_value(index, term, ignore_case=True):
            out.setdefault(seg_id, []).append((start, end))
    return out


def _inside(start: int, end: int, intervals: list[tuple[int, int]]) -> bool:
    return any(a <= start and end <= b for a, b in intervals)


def filter_allowed(spans: list[Span], allowed: dict[int, list[tuple[int, int]]]) -> list[Span]:
    if not allowed:
        return spans
    return [s for s in spans if not _inside(s.start, s.end, allowed.get(s.segment, []))]


def merge_overlaps(spans: list[Span], segments_by_id: dict[int, Segment]) -> list[Span]:
    """Çakışan span'leri birleşimlerine indirger (maksimum kapsama).

    Tip, en yüksek öncelikli bileşenden alınır (checksum doğrulanmış > kaynak >
    uzunluk). Böylece kısmi çakışmalarda hiçbir karakter açıkta kalmaz.
    """
    by_seg: dict[int, list[Span]] = {}
    for s in spans:
        if s.end > s.start:
            by_seg.setdefault(s.segment, []).append(s)
    out: list[Span] = []
    for seg_id, items in by_seg.items():
        items.sort(key=lambda s: (s.start, -s.end))
        group: list[Span] = []
        g_end = -1
        for s in items + [None]:  # type: ignore[list-item]
            if s is not None and group and s.start < g_end:
                group.append(s)
                g_end = max(g_end, s.end)
                continue
            if group:
                best = max(group, key=_priority)
                g_start = min(x.start for x in group)
                text = segments_by_id[seg_id].text[g_start:g_end]
                out.append(
                    Span(seg_id, g_start, g_end, best.type, text, best.source,
                         any(x.validated for x in group))
                )
            if s is not None:
                group, g_end = [s], s.end
    out.sort(key=lambda s: (s.segment, s.start))
    return out


# ---------------------------------------------------------------------------
# Yerine koyma metni
# ---------------------------------------------------------------------------


class Replacer:
    """Belge başına durum tutar (takma ad numaraları, eşleme tablosu)."""

    def __init__(self, strategy: Strategy | str = Strategy.PSEUDONYM, secret_key: str | bytes | None = None,
                 redact_char: str = "█") -> None:
        self.strategy = Strategy(strategy)
        if self.strategy is Strategy.HASH and not secret_key:
            raise ValueError("hash stratejisi için secret_key zorunlu (HMAC anahtarı).")
        self.secret = secret_key.encode() if isinstance(secret_key, str) else secret_key
        self.redact_char = redact_char
        self._ids: dict[tuple[EntityType, str], str] = {}
        self._counters: dict[EntityType, int] = {}
        self.mapping: dict[str, str] = {}  # replacement -> ilk görülen orijinal

    def __call__(self, span: Span) -> str:
        key = (span.type, normalize(span.text))
        if self.strategy is Strategy.PSEUDONYM:
            if key not in self._ids:
                n = self._counters.get(span.type, 0) + 1
                self._counters[span.type] = n
                self._ids[key] = f"[{span.type.value}_{n}]"
            rep = self._ids[key]
        elif self.strategy is Strategy.LABEL:
            rep = f"[{span.type.value}]"
        elif self.strategy is Strategy.REDACT:
            rep = "".join(c if c in "\n\r\t" else self.redact_char for c in span.text)
        elif self.strategy is Strategy.HASH:
            digest = hmac.new(self.secret, f"{span.type.value}|{key[1]}".encode(), hashlib.sha256).hexdigest()
            rep = f"[{span.type.value}:{digest[:10]}]"
        else:
            rep = partial_mask(span.text, span.type)
        self.mapping.setdefault(rep, span.text)
        return rep


def partial_mask(text: str, etype: EntityType) -> str:
    if etype is EntityType.EMAIL and "@" in text:
        local, domain = text.split("@", 1)
        return (local[:1] + "***@" + domain) if local else "***@" + domain
    if etype in (EntityType.ADDRESS, EntityType.ORGANIZATION, EntityType.BIRTH_DATE):
        return f"[{etype.value}]"
    alnum_count = sum(c.isalnum() for c in text)
    digits = sum(c.isdigit() for c in text)
    if digits and digits / max(1, alnum_count) >= 0.6:
        # son 4 hane açık, IBAN'da ülke kodu açık
        keep_tail = 4
        out, seen = [], 0
        total = alnum_count
        for i, c in enumerate(text):
            if c.isalnum():
                seen += 1
                if etype is EntityType.IBAN and seen <= 2:
                    out.append(c)
                elif seen > total - keep_tail:
                    out.append(c)
                else:
                    out.append("*")
            else:
                out.append(c)
        return "".join(out)
    # isimler: her kelimenin ilk harfi
    return " ".join(w[:1] + "*" * (len(w) - 1) if len(w) > 1 else w for w in text.split())
