"""Kural + checksum tabanlı dedektör.

Yapısal veriler (TCKN, VKN, IBAN, kart, telefon, e-posta, IP, plaka…) LLM'e
bırakılmaz: regex ile yakalanır ve mümkünse checksum ile doğrulanır. Bu hem
hızlıdır hem de LLM'in rakam kaçırma/uydurma riskini ortadan kaldırır.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable

from ..models import EntityType, Segment, Span
from ..validators import (
    is_valid_card,
    is_valid_iban,
    is_valid_ipv4,
    is_valid_tckn,
    is_valid_vkn,
    tr_lower,
)

_SEP = r"[ \t\u00a0.\-]?"


@dataclass
class PatternRule:
    type: EntityType
    pattern: re.Pattern[str]
    group: int | str = 0
    validator: Callable[[str], bool] | None = None
    # Değerin hemen öncesinde (context_window karakter) bu kelimelerden biri
    # geçmiyorsa eşleşme reddedilir. Küçük harf + Türkçe normalize edilmiş arama.
    context: tuple[str, ...] | None = None
    context_window: int = 40
    validated: bool = False  # validator varsa True kabul edilir
    name: str = ""


def _rx(p: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(p, flags | re.UNICODE)


# Bağlam anahtar kelimeleri (tr_lower ile normalize edilmiş halde)
_CTX_VKN = ("vkn", "vergi no", "vergi kimlik", "vergi numara", "v.k.n", "tax id", "tax no", "tax number",
            "tax identification")
_CTX_PASSPORT = ("pasaport", "passport", "kimlik seri", "id card", "ehliyet", "driving licen")
_CTX_CUSTOMER = ("müşteri no", "müşteri numara", "musteri no", "müşteri kodu", "customer no", "customer number",
                 "customer id", "client no", "client number", "cif no", "cif")
_CTX_ACCOUNT = ("hesap no", "hesap numara", "account no", "ek no", "hesap:", "account number", "acc. no",
                "acct no")
_CTX_BIRTH = ("doğum tarihi", "dogum tarihi", "d. tarihi", "d.tarihi", "date of birth", "doğum t.", "birth date",
              "born on", "born", "d.o.b", "dob", "doğum yılı", "birth year", "year of birth")

_DATE = r"\d{1,2}[./\-]\d{1,2}[./\-](?:19|20)\d{2}"
_DATE_TR_TEXT = (
    r"\d{1,2}\s+(?:Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|Ağustos|Eylül|Ekim|Kasım|Aralık)"
    r"\s+(?:19|20)\d{2}"
)


# --- Kurum unvanı: büyük harfle başlayan kelimeler + hukuki ek (A.Ş., Ltd. Şti., LLC…)
_ORG_WORD = r"[A-ZÇĞİÖŞÜ0-9][^\s,;:()\[\]/\"“”]*"
_ORG_CONN = r"(?:ve|and|&|of|de|du|da|von|van)"
_ORG_LEGAL = (
    r"(?:A\.\s?[ŞS]\.?|A[ŞS]|LTD\.?\s?ŞT[İI]\.?|LTD\.?\s?STİ\.?|LTD\.?\s?STI\.?|Ltd\.?\s?Şti\.?|Ltd\.?\s?Sti\.?|"
    r"KOLL\.?\s?ŞT[İI]\.?|Koll\.?\s?Şti\.?|T\.A\.Ş\.?|L\.L\.C\.?|LLC|L\.P\.?|Inc\.?|INC\.?|Corp\.?|CORP\.?|"
    r"Corporation|CORPORATION|GmbH|GMBH|mbH|MBH|AG|B\.V\.?|BV|S\.A\.?|S\.p\.A\.?|PLC|Plc|Ltd\.?|LTD\.?|Limited|LIMITED|"
    r"FZE|FZCO|DMCC|SRL|S\.R\.L\.?|SARL|Sp\.\s?z\s?o\.o\.?|ŞT[İI]\.?|Şti\.?|STİ\.?)"
)
# Unvan kelimesi hukuki ekin kendisi olamaz: "X A.Ş. ve Y A.Ş." iki ayrı unvandır.
_ORG_NAME_WORD = rf"(?!{_ORG_LEGAL}(?![\w]))(?!{_ORG_CONN}[ \t]){_ORG_WORD}"
ORG_PATTERN = re.compile(
    rf"(?<![\w])(?:{_ORG_NAME_WORD}[ \t]+(?:{_ORG_CONN}[ \t]+)?){{1,9}}{_ORG_LEGAL}(?![\w])", re.UNICODE
)
# Unvanın önüne yapışabilecek, unvana ait olmayan kelimeler (cümle başı vb.)
_ORG_LEAD_STOP = {
    "the", "a", "an", "in", "on", "at", "to", "for", "from", "by", "with", "as", "and", "of", "is", "was",
    "bu", "ve", "ile", "için", "olan", "firma", "firması", "şirket", "şirketi", "müşteri", "kefil", "alıcı",
    "satıcı", "tedarikçi", "supplier", "customer", "buyer", "seller", "guarantor", "company", "group",
}


def _org_validator_and_trim(text: str) -> tuple[int, int] | None:
    """Eşleşmenin başındaki unvana ait olmayan kelimeleri (cümle başı, rakam)
    atar; kalan aralığı (göreli başlangıç, bitiş) döner."""
    tokens = list(re.finditer(r"\S+", text))
    i = 0
    # "Business Model of X A.Ş.", "Dubai-based Y LLC": bağlaçtan / -based'den öncesi unvana ait değil
    for k, t in enumerate(tokens[:-1]):
        w = t.group(0).lower()
        if w in ("of", "de", "du", "by", "for") or w.endswith(("-based", "-merkezli")):
            i = k + 1
    while i < len(tokens) - 1:
        t = tokens[i].group(0)
        if t.strip(".,").lower() in _ORG_LEAD_STOP or not any(c.isalpha() for c in t):
            i += 1
            continue
        break
    if i >= len(tokens) - 1:  # yalnızca hukuki ek kaldı
        return None
    return tokens[i].start(), len(text)


DEFAULT_RULES: list[PatternRule] = [
    PatternRule(
        EntityType.EMAIL,
        # "©" OCR'ın "@" için sık yaptığı hata
        _rx(r"(?<![\w.%+-])[A-Za-z0-9._%+-]+[@©][A-Za-z0-9.-]+\.[A-Za-z]{2,24}(?![\w])"),
        name="email",
    ),
    # TR IBAN: TR + 24 hane, 4'lü gruplar arasında boşluk olabilir
    PatternRule(
        EntityType.IBAN,
        _rx(r"(?<![A-Za-z0-9])TR\s?\d{2}(?:\s?\d){22}(?!\d)", re.IGNORECASE),
        validator=is_valid_iban,
        name="iban_tr",
    ),
    # Diğer ülke IBAN'ları
    PatternRule(
        EntityType.IBAN,
        _rx(r"(?<![A-Za-z0-9])(?!TR)[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,3})?(?![A-Za-z0-9])"),
        validator=is_valid_iban,
        name="iban_intl",
    ),
    PatternRule(
        EntityType.CREDIT_CARD,
        _rx(r"(?<![\d])(?:\d[ \-]?){12,18}\d(?![\d])"),
        validator=is_valid_card,
        name="card",
    ),
    PatternRule(
        EntityType.TCKN,
        _rx(r"(?<![\d])[1-9]\d{10}(?![\d])"),
        validator=is_valid_tckn,
        name="tckn",
    ),
    PatternRule(
        EntityType.VKN,
        _rx(r"(?<![\d])\d{10}(?![\d])"),
        validator=is_valid_vkn,
        context=_CTX_VKN,
        name="vkn",
    ),
    # TR telefon: +90 / 0090 / 0 ön ekli ya da (5xx) xxx xx xx biçimleri
    PatternRule(
        EntityType.PHONE,
        _rx(
            r"(?<![\d+])(?:(?:\+|00)\s?90" + _SEP + r"|0" + _SEP + r")?"
            r"\(?[2-5]\d{2}\)?" + _SEP + r"\d{3}" + _SEP + r"\d{2}" + _SEP + r"\d{2}(?![\d])"
        ),
        name="phone_tr",
    ),
    # Uluslararası (+ ile başlayan) telefon
    PatternRule(
        EntityType.PHONE,
        _rx(r"(?<![\w+])\+(?!90)\d{1,3}[ \-]?\(?\d{1,4}\)?(?:[ \-]?\d{2,4}){2,4}(?![\d])"),
        name="phone_intl",
    ),
    PatternRule(
        EntityType.IP_ADDRESS,
        _rx(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
        validator=is_valid_ipv4,
        name="ipv4",
    ),
    # TR plaka: il kodu (01-81) + 1-3 harf + 2-4 rakam (harf sayısına göre kısıtlı)
    PatternRule(
        EntityType.PLATE,
        _rx(
            r"(?<![\w])(?:0[1-9]|[1-7]\d|8[01])[ ]?"
            r"(?:[A-Z][ ]?\d{4}|[A-Z]{2}[ ]?\d{3,4}|[A-Z]{3}[ ]?\d{2,3})(?![\w])"
        ),
        name="plate",
    ),
    PatternRule(
        EntityType.PASSPORT,
        _rx(r"(?<![\w])[A-Z]{1,2}\d{6,9}(?![\w])"),
        context=_CTX_PASSPORT,
        name="passport",
    ),
    PatternRule(
        EntityType.CUSTOMER_NUMBER,
        _rx(r"(?<![\w])\d{5,12}(?![\w])"),
        context=_CTX_CUSTOMER,
        context_window=25,
        name="customer_no",
    ),
    PatternRule(
        EntityType.ACCOUNT_NUMBER,
        _rx(r"(?<![\w])\d{4,12}(?:[ \-/]\d{1,6}){0,2}(?![\w])"),
        context=_CTX_ACCOUNT,
        context_window=25,
        name="account_no",
    ),
    PatternRule(
        EntityType.BIRTH_DATE,
        _rx(rf"(?:{_DATE}|{_DATE_TR_TEXT})"),
        context=_CTX_BIRTH,
        context_window=30,
        name="birth_date",
    ),
    PatternRule(
        EntityType.BIRTH_DATE,
        _rx(r"(?<![\d.,])(?:19|20)\d{2}(?!\d)(?![.,]\d)"),
        context=("born in", "born", "doğum yılı", "dogum yili", "year of birth", "d. yılı", "doğumlu"),
        context_window=14,
        name="birth_year",
    ),
]


class RegexDetector:
    def __init__(
        self,
        entities: Iterable[EntityType],
        rules: list[PatternRule] | None = None,
        custom_patterns: dict[EntityType | str, str | list[str]] | None = None,
    ) -> None:
        self.entities = set(entities)
        self.rules = [r for r in (rules or DEFAULT_RULES) if r.type in self.entities]
        for etype, pats in (custom_patterns or {}).items():
            et = EntityType.parse(etype)
            for p in [pats] if isinstance(pats, str) else pats:
                self.rules.append(PatternRule(et, _rx(p), name=f"custom:{et.value}"))

    def detect(self, segments: list[Segment]) -> list[Span]:
        spans: list[Span] = []
        for seg in segments:
            text = seg.text
            if not text.strip():
                continue
            if EntityType.ORGANIZATION in self.entities:
                for m in ORG_PATTERN.finditer(text):
                    trimmed = _org_validator_and_trim(m.group(0))
                    if trimmed is None:
                        continue
                    a, b = m.start() + trimmed[0], m.start() + trimmed[1]
                    spans.append(Span(seg.id, a, b, EntityType.ORGANIZATION, text[a:b], "regex"))
            lowered = tr_lower(text)
            for rule in self.rules:
                for m in rule.pattern.finditer(text):
                    start, end = m.span(rule.group)
                    value = text[start:end]
                    if rule.validator is not None and not rule.validator(value):
                        continue
                    if rule.context is not None:
                        window = lowered[max(0, start - rule.context_window):start]
                        if not any(k in window for k in rule.context):
                            continue
                    spans.append(
                        Span(
                            segment=seg.id,
                            start=start,
                            end=end,
                            type=rule.type,
                            text=value,
                            source="custom" if rule.name.startswith("custom:") else "regex",
                            validated=rule.validator is not None or rule.validated,
                        )
                    )
        return spans
