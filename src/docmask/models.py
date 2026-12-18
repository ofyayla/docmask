"""Ortak veri tipleri."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EntityType(str, Enum):
    """Tespit edilen hassas veri tipleri.

    Değerler ASCII tutuldu: PDF'te yerine yazılan etiketlerin her fontta
    sorunsuz basılabilmesi için (Base-14 fontlarda ş/ğ/ı yok).
    """

    PERSON = "AD_SOYAD"
    TCKN = "TCKN"
    VKN = "VKN"
    IBAN = "IBAN"
    CREDIT_CARD = "KART_NO"
    ACCOUNT_NUMBER = "HESAP_NO"
    CUSTOMER_NUMBER = "MUSTERI_NO"
    PHONE = "TELEFON"
    EMAIL = "EPOSTA"
    ADDRESS = "ADRES"
    BIRTH_DATE = "DOGUM_TARIHI"
    PASSPORT = "PASAPORT_NO"
    PLATE = "PLAKA"
    IP_ADDRESS = "IP_ADRESI"
    ORGANIZATION = "KURUM"

    @classmethod
    def parse(cls, value: "str | EntityType") -> "EntityType":
        if isinstance(value, EntityType):
            return value
        v = str(value).strip()
        for member in cls:
            if v.upper() in (member.name, member.value):
                return member
        raise ValueError(f"Bilinmeyen entity tipi: {value!r}")


#: Varsayılan olarak maskelenen tipler. KURUM (şirket/kurum adı) kişisel veri
#: sayılmadığı için kapalı; ticari sır olarak gizlenecekse açıkça eklenmeli.
DEFAULT_ENTITIES: frozenset[EntityType] = frozenset(
    e for e in EntityType if e is not EntityType.ORGANIZATION
)


@dataclass(frozen=True)
class Span:
    """Bir segment içindeki [start, end) karakter aralığı."""

    segment: int
    start: int
    end: int
    type: EntityType
    text: str
    source: str  # "regex" | "llm" | "deny_list" | "custom"
    validated: bool = False  # checksum ile doğrulandı mı (TCKN/IBAN/Luhn…)

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass
class Segment:
    """Formattan bağımsız metin parçası (DOCX paragrafı, PDF sayfası…)."""

    id: int
    text: str
    kind: str = "text"  # bilgi amaçlı: "paragraph", "page", "deleted", …


class SegmentIndex:
    """Tüm segmentleri tek metinde birleştirip tek regex taramasıyla arar.

    Segmentler ``\\x00`` ile ayrılır; ``\\s``/``\\w`` bu karakterle eşleşmediği
    için hiçbir eşleşme iki segmente taşmaz. Binlerce paragraflı belgelerde
    segment başına arama yapmaya göre çok daha hızlıdır.
    """

    SEP = "\x00"

    def __init__(self, segments: "list[Segment]") -> None:
        self.segments = segments
        self.starts: list[int] = []
        pos = 0
        for s in segments:
            self.starts.append(pos)
            pos += len(s.text) + 1
        self.text = self.SEP.join(s.text for s in segments)
        self._folded: str | None = None

    @property
    def folded(self) -> str:
        if self._folded is None:
            from .validators import fold

            self._folded = fold(self.text)
        return self._folded

    def finditer(self, pattern, folded: bool = False):
        import bisect

        hay = self.folded if folded else self.text
        for m in pattern.finditer(hay):
            i = bisect.bisect_right(self.starts, m.start()) - 1
            base = self.starts[i]
            yield self.segments[i].id, m.start() - base, m.end() - base, self.text[m.start():m.end()]


@dataclass
class Replacement:
    span: Span
    replacement: str


@dataclass
class EntitySummary:
    type: EntityType
    replacement: str
    count: int
    sources: set[str] = field(default_factory=set)
    value: str | None = None  # yalnızca include_values=True ise dolu
    value_hash: str | None = None


@dataclass
class MaskResult:
    input_path: str | None
    output_path: str | None
    entities: list[EntitySummary]
    warnings: list[str]
    leaks: list[str]  # doğrulama adımında çıktıda hâlâ bulunan değerler (hash)
    mapping: dict[str, str] | None = None  # replacement -> orijinal (keep_mapping=True)
    stats: dict = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(e.count for e in self.entities)

    @property
    def ok(self) -> bool:
        return not self.leaks

    def to_dict(self) -> dict:
        return {
            "input": self.input_path,
            "output": self.output_path,
            "ok": self.ok,
            "total_replacements": self.total,
            "by_type": self._by_type(),
            "entities": [
                {
                    "type": e.type.value,
                    "replacement": e.replacement,
                    "count": e.count,
                    "sources": sorted(e.sources),
                    **({"value": e.value} if e.value is not None else {}),
                    "value_sha256": e.value_hash,
                }
                for e in self.entities
            ],
            "warnings": self.warnings,
            "leaks": self.leaks,
            "stats": self.stats,
        }

    def _by_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.entities:
            out[e.type.value] = out.get(e.type.value, 0) + e.count
        return dict(sorted(out.items()))
