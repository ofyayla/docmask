"""Ana API: PIIMasker."""
from __future__ import annotations

import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Iterable, Mapping

from .detectors.llm import LLMDetector, VLLMClient, is_local_value, locate
from .detectors.regex import RegexDetector
from .handlers import CONVERTIBLE, DocumentHandler, DocxHandler, PdfHandler, TextHandler, convert
from .masking import (
    Replacer,
    Strategy,
    allow_intervals,
    filter_allowed,
    find_values,
    fuzzy_ocr_spans,
    org_list_completion,
    birth_table_completion,
    merge_overlaps,
    normalize,
    propagate,
    value_hash,
)
from .ocr import OcrEngine, make_engine
from .models import (
    DEFAULT_ENTITIES, EntitySummary, EntityType, MaskResult, Replacement, Segment, SegmentIndex, Span,
)

log = logging.getLogger("docmask")

SUPPORTED = (".pdf", ".docx", ".docm", ".dotx", ".txt", ".md", ".csv", ".log") + CONVERTIBLE


class PIIMasker:
    """PDF / DOC / DOCX (ve RTF, ODT, TXT) belgelerde kişisel verileri maskeler.

    Örnek::

        from docmask import PIIMasker, VLLMClient

        masker = PIIMasker(
            llm=VLLMClient(base_url="http://gpu01:8000/v1", model="Qwen/Qwen3.6-35B-A3B-FP8"),
            allow_list=["Albaraka Türk"],
        )
        result = masker.mask_file("dekont.pdf", "dekont_masked.pdf")
        print(result.to_dict())
    """

    def __init__(
        self,
        llm: VLLMClient | str | None = None,
        *,
        entities: Iterable[EntityType | str] | None = None,
        strategy: Strategy | str = Strategy.PSEUDONYM,
        use_regex: bool = True,
        allow_list: Iterable[str] = (),
        deny_list: Mapping[str, EntityType | str] | None = None,
        custom_patterns: Mapping[EntityType | str, str | list[str]] | None = None,
        llm_extra_rules: str = "",
        chunk_size: int = 4000,
        chunk_overlap: int = 300,
        max_workers: int = 8,
        fail_on_llm_error: bool = True,
        secret_key: str | bytes | None = None,
        include_values: bool = False,
        keep_mapping: bool = False,
        verify: bool = True,
        strict: bool = False,
        scrub_metadata: bool = True,
        ocr: bool = False,
        ocr_language: str = "tur+eng",
        ocr_engine: "OcrEngine | str | None" = None,
        ocr_url: str | None = None,
        ocr_api_key: str | None = None,
        pdf_image_mode: str = "pixels",
        image_redaction: str = "line",
        soffice: str | None = None,
    ) -> None:
        self.llm = VLLMClient(base_url=llm) if isinstance(llm, str) else llm
        self.entities = frozenset(EntityType.parse(e) for e in entities) if entities else DEFAULT_ENTITIES
        self.strategy = Strategy(strategy)
        if self.strategy is Strategy.HASH and not secret_key:
            raise ValueError("strategy='hash' için secret_key verin.")
        self.secret_key = secret_key
        self.regex = RegexDetector(self.entities, custom_patterns=dict(custom_patterns or {})) if use_regex else None
        self.allow_list = [a for a in allow_list if a and a.strip()]
        self.deny_list = {k: EntityType.parse(v) for k, v in (deny_list or {}).items()}
        self.llm_extra_rules = llm_extra_rules
        if self.allow_list:
            self.llm_extra_rules += "\n- Şu ifadeleri ASLA alma: " + ", ".join(f'"{a}"' for a in self.allow_list)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_workers = max_workers
        self.fail_on_llm_error = fail_on_llm_error
        self.include_values = include_values
        self.keep_mapping = keep_mapping
        self.verify = verify
        self.strict = strict
        self.scrub = scrub_metadata
        self.ocr = ocr
        self.ocr_language = ocr_language
        # Motor bir kez kurulur; HTTP bağlantıları belgeler arasında paylaşılır.
        self.ocr_engine = make_engine(ocr_engine, language=ocr_language, url=ocr_url, api_key=ocr_api_key) \
            if ocr else None
        self.pdf_image_mode = pdf_image_mode
        self.image_redaction = image_redaction
        self.soffice = soffice
        if self.llm is None and not use_regex and not self.deny_list:
            raise ValueError("En az bir tespit yöntemi gerekli (llm, regex veya deny_list).")

    # ------------------------------------------------------------------
    # Tespit
    # ------------------------------------------------------------------
    def detect(self, segments: list[Segment]) -> tuple[list[Span], dict, list[str]]:
        stats: dict = {"segments": len(segments)}
        warnings: list[str] = []
        spans: list[Span] = []
        t0 = time.perf_counter()
        if self.regex:
            spans += self.regex.detect(segments)
        stats["regex_spans"] = len(spans)
        if self.llm is not None:
            det = LLMDetector(
                self.llm, self.entities, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap,
                max_workers=self.max_workers, extra_rules=self.llm_extra_rules,
                fail_on_error=self.fail_on_llm_error,
            )
            t1 = time.perf_counter()
            llm_spans = det.detect(segments)
            stats["llm_chunks"] = getattr(det, "n_chunks", 0)
            stats["llm_spans"] = len(llm_spans)
            stats["llm_seconds"] = round(time.perf_counter() - t1, 2)
            stats["llm_json_mode"] = self.llm._resolved_mode
            stats["llm_model"] = self.llm.model
            warnings += det.warnings
            spans += llm_spans
        if EntityType.ORGANIZATION in self.entities:
            # Kurum unvanlarından kısa adlar ("… Gıda Sanayi ve Ticaret A.Ş." → "…")
            from .detectors.llm import org_aliases

            index_o = SegmentIndex(segments)
            seen_org: set[str] = set()
            for sp in [x for x in spans if x.type is EntityType.ORGANIZATION]:
                if sp.text in seen_org:
                    continue
                seen_org.add(sp.text)
                for alias in org_aliases(sp.text):
                    spans += locate(alias, EntityType.ORGANIZATION, index_o, "alias")
        if self.deny_list:
            index = SegmentIndex(segments)
            for term, et in self.deny_list.items():
                spans += locate(term, et, index, "deny_list")
        spans = propagate(spans, segments)
        spans += fuzzy_ocr_spans(spans, segments)
        if EntityType.BIRTH_DATE in self.entities:
            births = birth_table_completion(spans, segments)
            if births:
                stats["birth_table"] = len(births)
                spans += births
        if EntityType.ORGANIZATION in self.entities:
            listed = org_list_completion(spans, segments)
            if listed:
                stats["list_completion"] = len(listed)
                spans += propagate(listed, segments)
        allowed = allow_intervals(segments, self.allow_list)
        spans = filter_allowed(spans, allowed)
        spans = merge_overlaps(spans, {s.id: s for s in segments})
        stats["final_spans"] = len(spans)
        stats["detect_seconds"] = round(time.perf_counter() - t0, 2)
        return spans, stats, warnings

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def mask_text(self, text: str) -> tuple[str, MaskResult]:
        handler = TextHandler(text, is_text=True)
        result = self._process(handler, None, None)
        return handler.text, result

    def mask_bytes(self, data: bytes, filename: str, output_ext: str | None = None) -> tuple[bytes, MaskResult]:
        """Servis (FastAPI vb.) kullanımı için: bellekteki dosyayı maskeler."""
        name = Path(filename).name or "input.bin"
        with tempfile.TemporaryDirectory(prefix="docmask-") as tmp:
            src = Path(tmp) / name
            src.write_bytes(data)
            ext = output_ext or src.suffix
            out = Path(tmp) / f"masked{ext if ext.startswith('.') else '.' + ext}"
            result = self.mask_file(src, out)
            masked = out.read_bytes()
        result.input_path, result.output_path = filename, None
        return masked, result

    def mask_file(self, input_path: str | Path, output_path: str | Path | None = None) -> MaskResult:
        src = Path(input_path)
        ext = src.suffix.lower()
        if ext not in SUPPORTED:
            raise ValueError(f"Desteklenmeyen format: {ext} (desteklenenler: {', '.join(SUPPORTED)})")
        out = Path(output_path) if output_path else src.with_name(f"{src.stem}_masked{src.suffix}")
        out.parent.mkdir(parents=True, exist_ok=True)

        if ext in CONVERTIBLE:
            return self._mask_via_docx(src, out)
        handler = self._open(src, ext)
        try:
            result = self._process(handler, src, out)
        finally:
            handler.close()
        return result

    # ------------------------------------------------------------------
    def _open(self, path: Path, ext: str) -> DocumentHandler:
        if ext == ".pdf":
            return PdfHandler(path, strategy=self.strategy, ocr=self.ocr, ocr_language=self.ocr_language,
                              image_mode=self.pdf_image_mode, ocr_engine=self.ocr_engine)
        if ext in DocxHandler.extensions:
            return DocxHandler(path, ocr=self.ocr, ocr_language=self.ocr_language,
                               image_redaction=self.image_redaction, ocr_engine=self.ocr_engine)
        return TextHandler(path)

    def _mask_via_docx(self, src: Path, out: Path) -> MaskResult:
        with tempfile.TemporaryDirectory(prefix="docmask-") as tmp:
            tmp_p = Path(tmp)
            docx_in = convert(src, "docx", tmp_p / "in", soffice=self.soffice)
            masked_docx = tmp_p / "masked.docx"
            handler = DocxHandler(docx_in, ocr=self.ocr, ocr_language=self.ocr_language,
                                  image_redaction=self.image_redaction, ocr_engine=self.ocr_engine)
            result = self._process(handler, src, masked_docx)
            out_ext = out.suffix.lower().lstrip(".")
            if out_ext == "docx":
                shutil.copyfile(masked_docx, out)
            else:
                converted = convert(masked_docx, out_ext, tmp_p / "out", soffice=self.soffice)
                shutil.copyfile(converted, out)
                if self.verify and result.entities:
                    # Geri dönüştürülen dosyayı da doğrula (LibreOffice ile docx'e açıp oku)
                    back = convert(converted, "docx", tmp_p / "verify", soffice=self.soffice)
                    leaks = self._leaks(DocxHandler(back, ocr=self.ocr, ocr_language=self.ocr_language,
                                                    ocr_engine=self.ocr_engine).segments(),
                                        result)
                    result.leaks = sorted(set(result.leaks) | set(leaks))
            result.input_path, result.output_path = str(src), str(out)
            result.warnings.insert(0, f"{src.suffix} dosyası LibreOffice ile DOCX'e çevrilerek işlendi.")
        self._enforce(result)
        return result

    def _process(self, handler: DocumentHandler, src: Path | None, out: Path | None) -> MaskResult:
        t0 = time.perf_counter()
        segments = handler.segments()
        spans, stats, warnings = self.detect(segments)
        replacer = Replacer(self.strategy, self.secret_key)
        replacements = [Replacement(s, replacer(s)) for s in spans]
        handler.apply(replacements)
        if self.scrub:
            handler.scrub_metadata()
        if out is not None:
            handler.save(out)

        summaries: dict[tuple[EntityType, str], EntitySummary] = {}
        for r in replacements:
            key = (r.span.type, normalize(r.span.text))
            es = summaries.get(key)
            if es is None:
                es = summaries[key] = EntitySummary(
                    type=r.span.type, replacement=r.replacement, count=0,
                    value=r.span.text if self.include_values else None,
                    value_hash=value_hash(r.span.text),
                )
            es.count += 1
            es.sources.add(r.span.source)
        stats["seconds"] = round(time.perf_counter() - t0, 2)
        result = MaskResult(
            input_path=str(src) if src else None,
            output_path=str(out) if out else None,
            entities=sorted(summaries.values(), key=lambda e: (e.type.value, e.replacement)),
            warnings=handler.warnings + warnings,
            leaks=[],
            mapping=dict(replacer.mapping) if self.keep_mapping else None,
            stats=stats,
        )
        # Doğrulamada aranacak değerler (OCR benzerlik parçaları hariç: tek başına
        # "AKSOY" gibi parçalar şirket adlarında meşru olarak geçebilir).
        result._originals = {(r.span.type, r.span.text) for r in replacements  # type: ignore[attr-defined]
                             if r.span.source != "ocr_fuzzy"}

        if self.verify and replacements:
            if out is not None:
                reopened = self._open(out, out.suffix.lower())
                try:
                    result.leaks = self._leaks(reopened.segments(), result)
                finally:
                    reopened.close()
            elif isinstance(handler, TextHandler):
                result.leaks = self._leaks(TextHandler(handler.text, is_text=True).segments(), result)
        if src is None or src.suffix.lower() not in CONVERTIBLE:
            self._enforce(result)
        return result

    def _leaks(self, segments: list[Segment], result: MaskResult) -> list[str]:
        """Çıktıda hâlâ bulunan orijinal değerler (değer yerine tip:hash döner)."""
        allowed = allow_intervals(segments, self.allow_list)
        index = SegmentIndex(segments)
        leaks: set[str] = set()
        # Kısa sayılar / doğum yılları bilinçli olarak belge geneline yayılmaz;
        # aynı rakamın başka bağlamdaki geçişi sızıntı sayılmaz.
        originals = {(t, v) for t, v in getattr(result, "_originals", set()) if not is_local_value(v, t)}
        hits = find_values(index, {v for _, v in originals})
        for etype, value in originals:
            for seg_id, start, end, _ in hits.get(value.strip(), []):
                if not any(a <= start and end <= b for a, b in allowed.get(seg_id, [])):
                    leaks.add(f"{etype.value}:{value_hash(value)}")
                    break
        return sorted(leaks)

    def _enforce(self, result: MaskResult) -> None:
        if result.leaks:
            msg = f"Doğrulama: çıktıda {len(result.leaks)} değer hâlâ görünüyor: {result.leaks}"
            log.error(msg)
            result.warnings.append(msg)
            if self.strict:
                raise LeakError(msg, result)


class LeakError(RuntimeError):
    def __init__(self, msg: str, result: MaskResult) -> None:
        super().__init__(msg)
        self.result = result
