"""vLLM (OpenAI-uyumlu) ile serbest metin entity tespiti.

Tasarım notları
---------------
* LLM'den **offset değil, metindeki değerin birebir kopyası** istenir. Modeller
  karakter offset'lerinde güvenilmezdir; değer daha sonra segmentlerde aranarak
  konumlandırılır. Metinde bulunamayan değerler (halüsinasyon) atılır.
* Structured output için önce OpenAI standardı ``response_format=json_schema``
  denenir (vLLM'in tüm güncel sürümleri destekler). Sunucu 400 dönerse sırayla
  ``structured_outputs`` (vLLM ≥0.12), ``guided_json`` (eski vLLM) ve en son
  şemasız mod denenir; çalışan mod önbelleğe alınır.
* Qwen3 ailesinde "thinking" varsayılan olarak kapatılır
  (``chat_template_kwargs.enable_thinking=False``); yine de ``<think>`` blokları
  ve JSON dışı metin ayıklanır.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Iterable

import httpx

from ..models import EntityType, Segment, SegmentIndex, Span
from ..validators import fold

log = logging.getLogger("docmask.llm")

JSON_MODES = ("response_format", "structured_outputs", "guided_json", "none")


class LLMError(RuntimeError):
    pass


class LLMParseError(LLMError):
    """Model yanıt verdi ama geçerli JSON üretmedi (çoğunlukla max_tokens kesmesi)."""


@dataclass
class VLLMClient:
    """Minimal, bağımlılığı az OpenAI-uyumlu chat istemcisi (air-gapped dostu)."""

    base_url: str = "http://localhost:8000/v1"
    model: str | None = None  # None ise /models'tan ilk model alınır
    api_key: str = "EMPTY"
    timeout: float = 120.0
    json_mode: str = "auto"  # auto | response_format | structured_outputs | guided_json | none
    disable_thinking: bool = True
    temperature: float = 0.0
    max_tokens: int = 2048
    max_retries: int = 3
    extra_body: dict[str, Any] = field(default_factory=dict)
    verify: bool | str = True  # kurum içi CA için dosya yolu verilebilir
    trust_env: bool = True  # False: HTTP(S)_PROXY ortam değişkenlerini yok say (iç ağ IP'leri için)
    transport: httpx.BaseTransport | None = None  # testler için

    def __post_init__(self) -> None:
        # Tam endpoint verilse de kabul et: ".../v1/chat/completions" → ".../v1"
        self.base_url = self.base_url.strip().rstrip("/")
        for suffix in ("/chat/completions", "/completions", "/models"):
            if self.base_url.endswith(suffix):
                self.base_url = self.base_url[: -len(suffix)]
        if not self.base_url.endswith("/v1"):
            self.base_url += "/v1"
        if self.json_mode != "auto" and self.json_mode not in JSON_MODES:
            raise ValueError(f"json_mode geçersiz: {self.json_mode}")
        self._client = httpx.Client(
            timeout=self.timeout,
            headers={"Authorization": f"Bearer {self.api_key}"},
            verify=self.verify,
            trust_env=self.trust_env,
            transport=self.transport,
        )
        self._resolved_mode: str | None = None if self.json_mode == "auto" else self.json_mode
        self._lock = threading.Lock()
        # Thinking kapatma yöntemleri, sağlayıcıya göre sırayla denenir:
        # vLLM/Qwen3 → chat_template_kwargs; Groq/OpenAI-benzeri → reasoning_effort.
        # Sunucu parametreyi tanımazsa (400 "unsupported/unknown") bir sonrakine geçilir.
        self._think_variants: list[dict[str, Any]] = (
            [{"chat_template_kwargs": {"enable_thinking": False}}, {"reasoning_effort": "none"}, {}]
            if self.disable_thinking else [{}]
        )
        self._think_idx = 0

    # -- public -----------------------------------------------------------
    def resolve_model(self) -> str:
        if self.model:
            return self.model
        with self._lock:
            if not self.model:
                r = self._client.get(f"{self.base_url}/models")
                r.raise_for_status()
                data = r.json().get("data") or []
                if not data:
                    raise LLMError("vLLM /models boş döndü; model adını açıkça verin.")
                self.model = data[0]["id"]
                log.info("vLLM modeli otomatik seçildi: %s", self.model)
        return self.model  # type: ignore[return-value]

    def chat_json(self, messages: list[dict], schema: dict, schema_name: str = "pii") -> dict:
        model = self.resolve_model()
        modes = [self._resolved_mode] if self._resolved_mode else list(JSON_MODES)
        last_err: Exception | None = None
        for mode in modes:
            rejected = False
            for _ in range(4):  # JSON bozuksa / thinking parametresi reddedilirse aynı modda tekrar dene
                try:
                    content = self._post_with_retries(model, messages, schema, schema_name, mode)
                except _BadRequest as e:
                    if self._drop_rejected_thinking_param(str(e)):
                        continue  # aynı json modunu thinking parametresi olmadan tekrar dene
                    if _is_generation_failure(str(e)):
                        # Mod destekleniyor ama bu seferki üretim şemaya uymadı (Groq: 400
                        # json_validate_failed). vLLM'de 200 + bozuk JSON'a denk: aynı modda tekrar dene.
                        log.warning("Sunucu üretilen JSON'u reddetti (mode=%s); tekrar deneniyor", mode)
                        last_err = LLMParseError(f"Sunucu üretilen JSON'u reddetti (mode={mode}): {e}")
                        continue
                    if self._resolved_mode:
                        raise LLMError(f"vLLM isteği reddetti (json_mode={mode}): {e}") from e
                    log.warning("json_mode=%s reddedildi (%s); sıradaki deneniyor", mode, e)
                    last_err, rejected = e, True
                    break
                parsed = parse_json_loose(content)
                if parsed is not None:
                    if self._resolved_mode is None:
                        self._resolved_mode = mode
                        log.info("vLLM structured output modu: %s", mode)
                    return parsed
                last_err = LLMParseError(f"JSON ayrıştırılamadı (mode={mode}): {content[:300]!r}")
            if not rejected and self._resolved_mode:
                break
        if isinstance(last_err, LLMParseError):
            raise last_err
        raise LLMError(f"vLLM'den geçerli yanıt alınamadı: {last_err}")

    def close(self) -> None:
        self._client.close()

    # -- internals --------------------------------------------------------
    def _drop_rejected_thinking_param(self, error: str) -> bool:
        """400 hatası bir thinking parametresinden kaynaklanıyorsa sıradaki
        yönteme geçer. Eşzamanlı isteklerde aynı hata birden çok kez gelebilir;
        zaten geçilmiş bir parametre için de True döner (tekrar dene)."""
        err = error.lower()
        with self._lock:
            for j, variant in enumerate(self._think_variants):
                if not variant or not any(k.lower() in err for k in variant):
                    continue
                if j < self._think_idx:
                    return True
                if j == self._think_idx and j + 1 < len(self._think_variants):
                    self._think_idx += 1
                    log.warning("Sunucu %s parametresini desteklemiyor; %s deneniyor", list(variant),
                                list(self._think_variants[self._think_idx]) or "parametresiz")
                    return True
        return False

    def _payload(self, model: str, messages: list[dict], schema: dict, name: str, mode: str) -> dict:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if mode == "response_format":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": name, "schema": schema, "strict": True},
            }
        elif mode == "structured_outputs":
            body["structured_outputs"] = {"json": schema}
        elif mode == "guided_json":
            body["guided_json"] = schema
        body.update(self._think_variants[self._think_idx])
        body.update(self.extra_body)
        return body

    def _post_with_retries(self, model, messages, schema, name, mode) -> str:
        body = self._payload(model, messages, schema, name, mode)
        delay = 1.0
        for attempt in range(1, self.max_retries + 1):
            try:
                r = self._client.post(f"{self.base_url}/chat/completions", json=body)
            except httpx.HTTPError as e:
                if attempt == self.max_retries:
                    raise LLMError(f"vLLM'e bağlanılamadı: {e}") from e
                time.sleep(delay)
                delay *= 2
                continue
            if r.status_code == 400:
                raise _BadRequest(r.text[:300])
            if r.status_code >= 500 or r.status_code == 429:
                if attempt == self.max_retries:
                    raise LLMError(f"vLLM HTTP {r.status_code}: {r.text[:300]}")
                wait = delay
                ra = r.headers.get("retry-after")
                if ra:
                    try:
                        wait = max(wait, min(60.0, float(ra)))
                    except ValueError:
                        pass
                log.warning("HTTP %s, %.1f sn sonra tekrar denenecek (%d/%d)", r.status_code, wait, attempt,
                            self.max_retries)
                time.sleep(wait)
                delay *= 2
                continue
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            return msg.get("content") or ""
        raise LLMError("unreachable")


class _BadRequest(Exception):
    pass


_GENERATION_FAILURE = ("json_validate_failed", "failed to generate json")


def _is_generation_failure(error: str) -> bool:
    """400, modun desteklenmemesinden değil, tek bir üretimin şemayı tutturamamasından mı?"""
    err = error.lower()
    return any(k in err for k in _GENERATION_FAILURE)


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def parse_json_loose(content: str) -> dict | None:
    """Model çıktısından ilk geçerli JSON nesnesini çıkarır."""
    if not content:
        return None
    s = _THINK.sub("", content).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip())
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else {"entities": obj} if isinstance(obj, list) else None
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(s):
        if ch in "{[":
            try:
                obj, _ = dec.raw_decode(s[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list):
                return {"entities": obj}
    return None


# --------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------

TYPE_DESCRIPTIONS: dict[EntityType, str] = {
    EntityType.PERSON: "Gerçek kişi adı, soyadı veya ad-soyad (müşteri, kefil, ortak/hissedar, yönetici, imza "
    "yetkilisi; imza blokları ve 'Sn. X' kalıpları dahil). "
    "Kişiye atıf yapan tek başına ad ya da soyadı da alınır.",
    EntityType.TCKN: "T.C. kimlik numarası (11 hane; boşluklu yazılmış olabilir).",
    EntityType.VKN: "Vergi kimlik numarası (10 hane).",
    EntityType.IBAN: "IBAN numarası.",
    EntityType.CREDIT_CARD: "Kredi/banka kartı numarası.",
    EntityType.ACCOUNT_NUMBER: "Banka hesap numarası / ek numarası (IBAN dışındaki).",
    EntityType.CUSTOMER_NUMBER: "Müşteri numarası, müşteri kodu, sicil/personel numarası.",
    EntityType.PHONE: "Telefon/faks numarası.",
    EntityType.EMAIL: "E-posta adresi.",
    EntityType.ADDRESS: "Kişiye veya işyerine ait açık adres (mahalle, cadde/sokak, no, daire, ilçe/il, "
    "posta kodu). Adresi tek parça olarak al; yalnız başına il/ülke adı alınmaz.",
    EntityType.BIRTH_DATE: "Kişinin doğum tarihi veya doğum yılı ('born 1965', 'Birth year' sütunundaki 1952 gibi). "
    "Kuruluş yılları ve diğer tarihler alınmaz.",
    EntityType.PASSPORT: "Pasaport, ehliyet, kimlik kartı seri numaraları.",
    EntityType.PLATE: "Araç plakası.",
    EntityType.IP_ADDRESS: "IP adresi.",
    EntityType.ORGANIZATION: "Banka dışındaki TÜM şirket ve kurum unvanları: müşteri, grup/iştirak şirketleri, "
    "tedarikçiler, alıcılar, kefil şirketler, diğer bankalar ve finans kuruluşları, yabancı şirketler (tablolardaki "
    "satırlar dahil); metinde geçen KISA ADLARINI da ayrı "
    "ayrı yaz (örn. hem 'Ekin Yem Gıda San. ve Tic. A.Ş.' hem 'Ekin Yem'). (Kamu kurumları ve "
    "metni hazırlayan banka hariç).",
}

SYSTEM_PROMPT = """Sen bir bankanın KVKK uyum süreçleri için çalışan kişisel veri (PII) tespit motorusun.
Kullanıcının verdiği metindeki hassas verileri bul ve yalnızca JSON döndür.
Metin Türkçe, İngilizce veya karışık olabilir; Word/PDF'ten çıkarıldığı için tablo hücreleri alt alta satırlar
halinde gelebilir (örn. "Name / Current Role / Birth year" başlıklarının altında her kişi için ayrı satırlar) ve
OCR'dan gelen metinde yazım hataları ya da Türkçe karakter kayıpları olabilir ("Gumusbas"); değeri yine metindeki
haliyle kopyala.

KURALLAR
1. "text" alanına değeri metinde GEÇTİĞİ ŞEKLİYLE harfi harfine kopyala (büyük/küçük harf, noktalama, boşluk aynen). Düzeltme, tamamlama, çeviri yapma.
2. Aynı değer metinde birden çok geçiyorsa bir kez yazman yeterli.
3. Metinde olmayan hiçbir şeyi uydurma. Hassas veri yoksa {{"entities": []}} döndür.
4. Unvan ve etiketleri değere katma: "Sayın", "Sn.", "Bay", "Bayan", "Dr.", "Av.", "Adı Soyadı:", "TCKN:" gibi.
5. Şirket/marka adları ve kısaltmaları kişi adı DEĞİLDİR; soyadına benzeyen kelime içerse bile ("Demir Lojistik", "Kaya Unlu Mamuller", "Koç Holding") AD_SOYAD olarak etiketleme. Ancak şirketle aynı soyadını taşıyan GERÇEK KİŞİLER (kefil, ortak, yönetim kurulu üyesi, imza yetkilisi) AD_SOYAD'dır: "Demir Lojistik" şirket, "Ali Demir" kişidir. Tablolarda (ör. kefil listeleri) şirketlerle kişiler alt alta karışık gelebilir; her satırı ayrı değerlendir.
6. Şunları ALMA: para tutarları, döviz cinsleri, oranlar, işlem/belge tarihleri (doğum tarihi hariç), yalnız başına il/ülke adları, kamu kurumları (BDDK, SGK, MASAK, TCMB, vergi daireleri…), ürün adları, mevzuat ve madde numaraları, zaten maskelenmiş değerler ([AD_SOYAD_1], ***, ████ gibi).{extra_rules}

TİPLER
{types}

ÖRNEK
Metin: "Sayın Ayşe Kaya (TCKN 12345678901), Bağdat Cad. No:12 D:4 Kadıköy/İstanbul adresinize 15.000 TL tutarındaki ödeme talimatınız 03.05.2024 tarihinde işlenmiştir. Bilgi: ayse.kaya@ornek.com"
Çıktı: {{"entities": [{{"text": "Ayşe Kaya", "type": "AD_SOYAD"}}, {{"text": "12345678901", "type": "TCKN"}}, {{"text": "Bağdat Cad. No:12 D:4 Kadıköy/İstanbul", "type": "ADRES"}}, {{"text": "ayse.kaya@ornek.com", "type": "EPOSTA"}}]}}"""

USER_PROMPT = "Metin:\n<<<\n{text}\n>>>"


def build_schema(types: Iterable[EntityType]) -> dict:
    return {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "type": {"type": "string", "enum": sorted(t.value for t in types)},
                    },
                    "required": ["text", "type"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["entities"],
        "additionalProperties": False,
    }


def build_system_prompt(types: Iterable[EntityType], extra_rules: str = "") -> str:
    lines = [f"- {t.value}: {TYPE_DESCRIPTIONS[t]}" for t in sorted(types, key=lambda t: t.value)]
    extra = ("\n" + extra_rules.strip()) if extra_rules.strip() else ""
    return SYSTEM_PROMPT.format(types="\n".join(lines), extra_rules=extra)


# --------------------------------------------------------------------------
# Değer → konum
# --------------------------------------------------------------------------

_SEP_CLASS = r"[\s.\-/]?"


def _analyze(v: str) -> tuple[bool, bool]:
    """(digit_heavy, auto_ignore_case)"""
    alnum = [c for c in v if c.isalnum()]
    digit_heavy = bool(alnum) and sum(c.isdigit() for c in alnum) / len(alnum) >= 0.6
    # Kısa tek kelimeler ("Can", "Gül", "Deniz") büyük/küçük harfe duyarlı
    # aranır; yoksa "can sıkıntısı" gibi sıradan kelimeler de maskelenirdi.
    auto_ic = digit_heavy or len(v.split()) > 1 or len(v) >= 6
    return digit_heavy, auto_ic


def _pattern_source(v: str, digit_heavy: bool) -> str:
    if digit_heavy:
        parts = [re.escape(c) for c in v if c.isalnum()]
        body = _SEP_CLASS.join(parts)
    else:
        body = r"\s+".join(re.escape(p) for p in v.split())
    post = r"(?!\w)" if v[-1].isalnum() else ""
    if v[0].isalnum():
        # "(?<!\w)X…" yerine "X(?<!\wX)…": desen literal ile başladığı için
        # Python'un hızlı önek araması devreye girer (büyük belgelerde ~5x).
        first = re.escape(v[0])
        rest = body[len(first):]
        return first + rf"(?<!\w{first})" + rest + post
    return body + post


def value_pattern(value: str, ignore_case: bool | None = None) -> re.Pattern[str] | None:
    """Bir değeri (LLM çıktısı, regex bulgusu, allow/deny terimi) metinde bulmak
    için esnek regex.

    * Boşluk dizileri ``\\s+`` ile eşleşir (PDF satır sonları, çift boşluklar).
    * Ağırlıklı olarak rakamdan oluşan değerlerde ayraçlar opsiyoneldir
      ("0532 123 45 67" ↔ "05321234567").
    * Kelime sınırı zorunludur: "Ali" → "Alişan" içinde eşleşmez.
    * ``ignore_case=None`` (auto): kısa tek kelimeler duyarlı, diğerleri duyarsız.
    """
    v = value.strip()
    if not v:
        return None
    digit_heavy, auto_ic = _analyze(v)
    ic = auto_ic if ignore_case is None else ignore_case
    return re.compile(_pattern_source(v, digit_heavy), re.UNICODE | (re.IGNORECASE if ic else 0))


def find_value(index: SegmentIndex, value: str, ignore_case: bool | None = None):
    """``value_pattern`` ile aynı semantik, ama büyük/küçük harf duyarsız
    aramayı Türkçe-uyumlu katlanmış (İ/I/ı→i) metin üzerinde, IGNORECASE
    bayrağı olmadan yapar: hem doğru ("YILMAZ"↔"Yılmaz"↔"Yilmaz") hem hızlı."""
    v = value.strip()
    if not v:
        return
    digit_heavy, auto_ic = _analyze(v)
    ic = auto_ic if ignore_case is None else ignore_case
    if ic and not digit_heavy:
        pat = re.compile(_pattern_source(fold(v), False), re.UNICODE)
        yield from index.finditer(pat, folded=True)
    else:
        yield from index.finditer(re.compile(_pattern_source(v, digit_heavy), re.UNICODE))


def contains_value(text: str, value: str) -> bool:
    return any(True for _ in find_value(SegmentIndex([Segment(0, text)]), value, ignore_case=True))


def locate(value: str, etype: EntityType, segments: "list[Segment] | SegmentIndex", source: str) -> list[Span]:
    index = segments if isinstance(segments, SegmentIndex) else SegmentIndex(segments)
    spans = [Span(i, a, b, etype, t, source) for i, a, b, t in find_value(index, value, ignore_case=False)]
    if not spans:
        spans = [Span(i, a, b, etype, t, source) for i, a, b, t in find_value(index, value)]
    return spans


# --------------------------------------------------------------------------
# Dedektör
# --------------------------------------------------------------------------


@dataclass
class LLMDetector:
    client: VLLMClient
    entities: frozenset[EntityType] | set[EntityType]
    chunk_size: int = 4000  # karakter (~1.2–1.5k token Türkçe)
    chunk_overlap: int = 300
    max_workers: int = 8
    extra_rules: str = ""  # örn. "- 'Albaraka Türk' metni hazırlayan bankadır, alma."
    min_length: int = 2
    fail_on_error: bool = True

    def __post_init__(self) -> None:
        self._schema = build_schema(self.entities)
        self._system = build_system_prompt(self.entities, self.extra_rules)
        self.warnings: list[str] = []

    # -- chunking -----------------------------------------------------------
    def chunks(self, segments: list[Segment]) -> list[str]:
        return [t for t, _ in self._chunk_items(segments)]

    def _chunk_items(self, segments: list[Segment]) -> list[tuple[str, list[int]]]:
        """Parça metni + içerdiği segment id'leri."""
        out: list[tuple[str, list[int]]] = []
        buf: list[tuple[str, int]] = []
        size = 0
        for seg in segments:
            t = seg.text.strip()
            if not t:
                continue
            if len(t) > self.chunk_size:
                if buf:
                    out.append(("\n".join(x for x, _ in buf), [i for _, i in buf]))
                    buf, size = [], 0
                out.extend((part, [seg.id]) for part in self._split_long(t))
                continue
            if size + len(t) + 1 > self.chunk_size and buf:
                out.append(("\n".join(x for x, _ in buf), [i for _, i in buf]))
                # overlap: son segmentleri taşı
                carry: list[tuple[str, int]] = []
                csize = 0
                for prev in reversed(buf):
                    if csize + len(prev[0]) > self.chunk_overlap:
                        break
                    carry.insert(0, prev)
                    csize += len(prev[0]) + 1
                buf, size = carry, csize
            buf.append((t, seg.id))
            size += len(t) + 1
        if buf:
            out.append(("\n".join(x for x, _ in buf), [i for _, i in buf]))
        return out

    def _split_long(self, text: str) -> list[str]:
        parts = []
        step = self.chunk_size - self.chunk_overlap
        i = 0
        while i < len(text):
            end = min(len(text), i + self.chunk_size)
            if end < len(text):
                # satır sonu / boşlukta kes
                cut = max(text.rfind("\n", i + step // 2, end), text.rfind(" ", i + step // 2, end))
                if cut > i:
                    end = cut
            parts.append(text[i:end])
            if end >= len(text):
                break
            i = max(i + 1, end - self.chunk_overlap)
        return parts

    # -- detection ----------------------------------------------------------
    def _ask(self, chunk: str) -> list[tuple[str, EntityType]]:
        messages = [
            {"role": "system", "content": self._system},
            {"role": "user", "content": USER_PROMPT.format(text=chunk)},
        ]
        data = self.client.chat_json(messages, self._schema)
        found: list[tuple[str, EntityType]] = []
        for item in data.get("entities") or []:
            if not isinstance(item, dict):
                continue
            text = str(item.get("text") or "").strip()
            try:
                et = EntityType.parse(item.get("type", ""))
            except ValueError:
                continue
            if et not in self.entities or len(text) < self.min_length:
                continue
            if not contains_value(chunk, text):
                log.debug("Halüsinasyon/eşleşmeyen değer atlandı: %r", text)
                continue
            if not plausible(text, et):
                log.debug("Tipine uymayan LLM bulgusu atlandı: %s %r", et.value, text)
                continue
            found.append((text, et))
        return found

    def _ask_split(self, chunk: str, depth: int = 0) -> list[tuple[str, EntityType]]:
        """JSON bozuk/kesik gelirse (çok yoğun parça → max_tokens aşımı) parçayı
        ikiye bölüp tekrar dener."""
        try:
            return self._ask(chunk)
        except LLMParseError:
            if depth >= 3 or len(chunk) < 600:
                raise
            mid = len(chunk) // 2
            cut = chunk.rfind("\n", 0, mid + 200)
            if cut < mid // 2:
                cut = chunk.rfind(" ", 0, mid + 100)
            cut = cut if cut > 0 else mid
            log.warning("LLM yanıtı ayrıştırılamadı; parça ikiye bölünüyor (%d karakter)", len(chunk))
            return self._ask_split(chunk[:cut], depth + 1) + self._ask_split(chunk[cut:], depth + 1)

    def detect(self, segments: list[Segment]) -> list[Span]:
        items = self._chunk_items(segments)
        if not items:
            return []
        self.n_chunks = len(items)
        results: list[list[tuple[str, EntityType]]] = [[] for _ in items]

        def run(i: int) -> None:
            try:
                results[i] = self._ask_split(items[i][0])
            except Exception as e:  # noqa: BLE001
                if self.fail_on_error:
                    raise
                msg = f"LLM parça {i + 1}/{len(items)} başarısız, yalnızca regex sonuçları kullanıldı: {e}"
                log.error(msg)
                self.warnings.append(msg)

        with ThreadPoolExecutor(max_workers=max(1, self.max_workers)) as ex:
            list(ex.map(run, range(len(items))))

        # Tekilleştir. Değer, bulunduğu parçayla sınırlı kalmaz; tüm belgede
        # aranır (bir parçada bulunan isim diğer parçalarda da maskelenir).
        # İstisna: kısa sayılar ve doğum tarihleri ("1952", "48213") belgede
        # başka anlamlarda da geçebilir; bunlar yalnızca bulundukları parçada
        # maskelenir.
        found_in: dict[tuple[str, EntityType], set[int]] = {}
        for ci, res in enumerate(results):
            for text, et in res:
                found_in.setdefault((text, et), set()).add(ci)
        index = SegmentIndex(segments)
        by_id = {s.id: s for s in segments}
        spans: list[Span] = []
        for (text, et), cis in found_in.items():
            if is_local_value(text, et):
                ids = sorted({sid for ci in cis for sid in items[ci][1]})
                spans.extend(locate(text, et, SegmentIndex([by_id[i] for i in ids]), "llm"))
            else:
                spans.extend(locate(text, et, index, "llm"))
        return spans


_ADDR_CUES = re.compile(
    r"(?i)\d|\b(?:mah(?:alle(?:si)?)?|mh|cad(?:de(?:si)?)?|cd|sok(?:ak|ağı|agi)?|sk|bulvar(?:ı|i)?|blv|bul|"
    r"apt|apartman(?:ı|i)?|site(?:si)?|blok|kat|daire|d:|no:?|köy(?:ü|u)?|mevki(?:i)?|posta|pk|street|st|road|rd|"
    r"avenue|ave|floor|suite|building|block|po box|zip)\b\.?"
)


def plausible(text: str, etype: EntityType) -> bool:
    """LLM bulgusunun tipine uyup uymadığına dair kural kontrolü.

    Model bazen tutarları, yılları, para birimlerini ya da yer adlarını yanlış
    tipte işaretler ("TRY" → KURUM, "1997" → TCKN, "Türkiye" → ADRES). Bu
    değerler belge geneline yayıldığında finansal içerik bozulur; burada elenir.

    * Yapısal tipler kendi doğrulayıcısından geçmeli (TCKN/VKN/IBAN checksum,
      kartta Luhn, telefonda 10–13 hane, e-postada @ …).
    * AD_SOYAD / KURUM: rakam içermemeli; para birimi, birim, genel kelime ya
      da yalnızca ülke/il adı olmamalı.
    * ADRES: numara ya da sokak/mahalle/daire gibi bir ipucu şart.
    * DOGUM_TARIHI: yıl içeriyorsa kişi en az 14 yaşında olmalı.
    """
    from ..gazetteer import is_non_name, is_place
    from ..validators import digits_only, is_valid_card, is_valid_iban, is_valid_ipv4, is_valid_tckn, is_valid_vkn

    t = text.strip()
    digits = digits_only(t)
    letters = sum(c.isalpha() for c in t)
    if etype is EntityType.TCKN:
        return len(digits) == 11 and is_valid_tckn(digits)
    if etype is EntityType.VKN:
        return len(digits) == 10 and is_valid_vkn(digits)
    if etype is EntityType.IBAN:
        return is_valid_iban(t)
    if etype is EntityType.CREDIT_CARD:
        return is_valid_card(t)
    if etype is EntityType.PHONE:
        return 10 <= len(digits) <= 13 and letters == 0
    if etype is EntityType.EMAIL:
        return ("@" in t or "©" in t) and "." in t.split("@")[-1]
    if etype is EntityType.IP_ADDRESS:
        return is_valid_ipv4(t)
    if etype in (EntityType.ACCOUNT_NUMBER, EntityType.CUSTOMER_NUMBER):
        return len(digits) >= 5 and len(digits) >= letters
    if etype is EntityType.PASSPORT:
        return len(digits) >= 5 and len(digits) + letters >= 6
    if etype is EntityType.PLATE:
        return bool(re.fullmatch(r"(0[1-9]|[1-7]\d|8[01])\s?[A-Z]{1,3}\s?\d{2,4}", t))
    if etype in (EntityType.PERSON, EntityType.ORGANIZATION):
        if letters < 2 or digits and len(digits) > 2:
            return False
        if is_non_name(t):
            return False
        return True
    if etype is EntityType.ADDRESS:
        return bool(_ADDR_CUES.search(t)) and len(t.split()) >= 2 and not is_place(t)
    if etype is EntityType.BIRTH_DATE:
        import datetime

        years = [int(y) for y in re.findall(r"(?<!\d)(1[89]\d{2}|20\d{2})(?!\d)", t)]
        if not years and not re.search(r"\d", t):
            return False
        return all(1900 <= y <= datetime.date.today().year - 14 for y in years)
    return True


def is_local_value(text: str, etype: EntityType) -> bool:
    """Belge geneline yayılmaması gereken değerler."""
    if etype is EntityType.BIRTH_DATE:
        return True
    alnum = [c for c in text if c.isalnum()]
    return bool(alnum) and sum(c.isdigit() for c in alnum) / len(alnum) >= 0.6 and len(alnum) < 7


_LEGAL_TOKENS = {
    "a.s", "as", "a.s.", "ltd", "ltd.sti", "sti", "ltd.st", "limited", "llc", "l.l.c", "inc", "gmbh", "mbh",
    "corp", "corporation", "co", "plc", "s.a", "sa", "b.v", "bv", "ag", "koll", "san", "sanayi", "tic",
    "ticaret", "ve", "dis", "ic", "group", "companies", "grubu", "sirketleri", "sirketler", "&", "and",
}


# Unvan sonundaki sektör/faaliyet kelimeleri (katlanmış biçimde). Bunlar atılınca
# şirketin metinde kullanılan kısa adı kalır: "LENA UNLU MAMULLER GIDA" → "LENA".
_SECTOR_TOKENS = {
    "gida", "tarim", "urunleri", "urun", "endustri", "endustrisi", "endustriyel", "yatirim", "gayrimenkul",
    "hayvancilik", "damizlik", "yumurta", "sut", "unlu", "mamulleri", "mamuller", "mamul", "lojistik",
    "insaat", "tekstil", "enerji", "otomotiv", "kimya", "plastik", "metal", "makina", "makine", "elektrik",
    "elektronik", "turizm", "saglik", "ilac", "medikal", "madencilik", "maden", "petrol", "tasimacilik",
    "nakliyat", "pazarlama", "dagitim", "danismanlik", "hizmetleri", "teknoloji", "teknolojileri",
    "yazilim", "bilisim", "mobilya", "ambalaj", "yem", "un", "et", "tavukculuk", "agro", "trading",
    "uretim", "imalat", "ithalat", "ihracat", "import", "export", "food", "foods", "agriculture",
    "industry", "industries", "holding",
}


def org_aliases(name: str) -> list[str]:
    """Kurum unvanından metinde kullanılabilecek kısa adları üretir.

    1. Sondaki hukuki ekler/ticaret kalıpları atılır:
       "BT Agro Gıda Sanayi ve Ticaret A.Ş." → "BT Agro Gıda"
    2. Ardından sondaki sektör kelimeleri tek tek atılır:
       "BT Agro Gıda" → "BT Agro";  "LENA UNLU MAMULLER GIDA A.S" → "LENA"
    En az iki kelime ya da tek kelimede en az 5 harf kalmalı ("OFİS" gibi
    sıradan kelimelere inmez; gerekirse deny_list ile ekleyin). Yalnızca KURUM
    tipi açıkken kullanılır.
    """
    tokens = name.split()
    out: list[str] = []

    def ok(toks: list[str]) -> bool:
        cand = " ".join(toks).strip(" ,.-–")
        return bool(toks) and (len(toks) >= 2 or len(cand) >= 5)

    while len(tokens) > 1 and fold(tokens[-1].strip(".,-–()")) in _LEGAL_TOKENS:
        tokens.pop()
        last = fold(tokens[-1].strip(".,-–()")) if tokens else ""
        if last in _LEGAL_TOKENS:
            continue  # "… ve" gibi yarım kalıp; bir sonraki adımda temizlenir
        if ok(tokens):
            out.append(" ".join(tokens).strip(" ,.-–"))
    while len(tokens) > 1 and fold(tokens[-1].strip(".,-–()")) in _SECTOR_TOKENS:
        tokens.pop()
        while len(tokens) > 1 and fold(tokens[-1].strip(".,-–()")) in _LEGAL_TOKENS:
            tokens.pop()  # "… ve" gibi bağlaçlar
        if not ok(tokens):
            break
        out.append(" ".join(tokens).strip(" ,.-–"))
    return [a for a in dict.fromkeys(out) if a.lower() != name.strip().lower()]
