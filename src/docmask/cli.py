"""Komut satırı arayüzü.

    docmask sozlesme.pdf -o sozlesme_masked.pdf --base-url http://gpu01:8000/v1
    docmask ./gelen/*.docx --out-dir ./maskeli --report rapor.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import __version__
from .detectors.llm import VLLMClient
from .engine import SUPPORTED, LeakError, PIIMasker
from .masking import Strategy
from .models import DEFAULT_ENTITIES, EntityType


def _parse_entities(spec: str | None, add: str | None) -> set[EntityType]:
    ents = {EntityType.parse(x) for x in spec.split(",")} if spec else set(DEFAULT_ENTITIES)
    if add:
        ents |= {EntityType.parse(x) for x in add.split(",")}
    return ents


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="docmask",
        description="PDF/DOC/DOCX belgelerde kişisel verileri (PII) lokal vLLM + kural tabanlı tespitle maskeler.",
    )
    p.add_argument("inputs", nargs="+", help="Girdi dosya(lar)ı veya klasör")
    p.add_argument("-o", "--output", help="Çıktı dosyası (tek girdi için)")
    p.add_argument("--out-dir", help="Çıktı klasörü (çoklu girdi için)")
    p.add_argument("--suffix", default="_masked", help="--out-dir yoksa çıktı adı eki (varsayılan: _masked)")

    g = p.add_argument_group("vLLM")
    g.add_argument("--base-url", default=os.environ.get("DOCMASK_BASE_URL") or os.environ.get("VLLM_BASE_URL"),
                   help="OpenAI-uyumlu vLLM adresi, örn. http://gpu01:8000/v1 (env: DOCMASK_BASE_URL)")
    g.add_argument("--model", default=os.environ.get("DOCMASK_MODEL"), help="Model adı (boşsa /models'tan ilk)")
    g.add_argument("--api-key", default=os.environ.get("DOCMASK_API_KEY", "EMPTY"))
    g.add_argument("--json-mode", default="auto",
                   choices=["auto", "response_format", "structured_outputs", "guided_json", "none"])
    g.add_argument("--keep-thinking", action="store_true", help="Qwen3 thinking modunu kapatma")
    g.add_argument("--timeout", type=float, default=120.0)
    g.add_argument("--workers", type=int, default=8, help="Eşzamanlı LLM isteği")
    g.add_argument("--chunk-size", type=int, default=4000)
    g.add_argument("--no-llm", action="store_true", help="Yalnızca kural/regex tabanlı tespit")
    g.add_argument("--ca-bundle", help="Kurum içi CA sertifika dosyası")

    m = p.add_argument_group("maskeleme")
    m.add_argument("--strategy", default="pseudonym", choices=[s.value for s in Strategy])
    m.add_argument("--secret-key", default=os.environ.get("DOCMASK_SECRET_KEY"), help="hash stratejisi için HMAC anahtarı")
    m.add_argument("--entities", help="Virgülle tipler (varsayılan: KURUM hariç hepsi). " +
                   ",".join(e.value for e in EntityType))
    m.add_argument("--add-entities", help="Varsayılana eklenecek tipler, örn. KURUM")
    m.add_argument("--allow", action="append", default=[], help="Asla maskelenmeyecek ifade (tekrarlanabilir)")
    m.add_argument("--allow-file", help="Her satırda bir allow ifadesi")
    m.add_argument("--deny", action="append", default=[], help="Her zaman maskele: 'ifade=TIP'")
    m.add_argument("--ocr", action="store_true", help="Taranmış PDF sayfaları ve DOCX/DOC içindeki görseller için Tesseract OCR")
    m.add_argument("--ocr-lang", default="tur+eng", help="Tesseract dil(ler)i")
    m.add_argument("--ocr-engine", default="tesseract", choices=["tesseract", "azure"],
                   help="azure: Azure Document Intelligence prebuilt-read (kurum içi container dahil)")
    m.add_argument("--ocr-url", default=os.environ.get("DOCMASK_OCR_URL") or os.environ.get("OCRV4_URL"),
                   help="Azure DI analyze URL'i ya da endpoint (env: DOCMASK_OCR_URL / OCRV4_URL)")
    m.add_argument("--ocr-api-key", default=os.environ.get("DOCMASK_OCR_API_KEY"),
                   help="Azure DI anahtarı (boşsa başlık gönderilmez)")
    m.add_argument("--image-redaction", default="line", choices=["line", "word"],
                   help="DOCX görsellerinde: PII içeren OCR satırının tamamını (line) ya da yalnız kelimeyi (word) karart")
    m.add_argument("--pdf-image-mode", default="pixels", choices=["pixels", "remove", "none"])
    m.add_argument("--keep-metadata", action="store_true", help="Yazar vb. meta verileri silme")

    r = p.add_argument_group("rapor")
    r.add_argument("--report", help="JSON rapor dosyası")
    r.add_argument("--include-values", action="store_true", help="Raporda orijinal değerleri yaz (DİKKAT: PII)")
    r.add_argument("--strict", action="store_true", help="Doğrulamada sızıntı varsa hata ver")
    r.add_argument("--no-verify", action="store_true")
    r.add_argument("-v", "--verbose", action="count", default=0)
    r.add_argument("--version", action="version", version=f"docmask {__version__}")
    return p


def _collect(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for i in inputs:
        p = Path(i)
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.suffix.lower() in SUPPORTED and not f.name.startswith("~$"))
        else:
            files.append(p)
    return files


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING - 10 * min(args.verbose, 2),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    files = _collect(args.inputs)
    if not files:
        print("Girdi dosyası bulunamadı.", file=sys.stderr)
        return 1
    if args.output and len(files) > 1:
        print("-o yalnızca tek girdiyle kullanılabilir; --out-dir kullanın.", file=sys.stderr)
        return 1

    llm = None
    if not args.no_llm:
        if not args.base_url:
            print("vLLM adresi gerekli: --base-url veya DOCMASK_BASE_URL (ya da --no-llm).", file=sys.stderr)
            return 1
        llm = VLLMClient(
            base_url=args.base_url, model=args.model, api_key=args.api_key, timeout=args.timeout,
            json_mode=args.json_mode, disable_thinking=not args.keep_thinking,
            verify=args.ca_bundle or True,
        )

    allow = list(args.allow)
    if args.allow_file:
        allow += [ln.strip() for ln in Path(args.allow_file).read_text(encoding="utf-8").splitlines() if ln.strip()]
    deny = {}
    for d in args.deny:
        term, _, typ = d.rpartition("=")
        if not term:
            print(f"--deny biçimi 'ifade=TIP' olmalı: {d}", file=sys.stderr)
            return 1
        deny[term] = typ

    masker = PIIMasker(
        llm,
        entities=_parse_entities(args.entities, args.add_entities),
        strategy=args.strategy,
        secret_key=args.secret_key,
        allow_list=allow,
        deny_list=deny,
        chunk_size=args.chunk_size,
        max_workers=args.workers,
        include_values=args.include_values,
        verify=not args.no_verify,
        strict=False,
        scrub_metadata=not args.keep_metadata,
        ocr=args.ocr,
        ocr_language=args.ocr_lang,
        ocr_engine=args.ocr_engine,
        ocr_url=args.ocr_url,
        ocr_api_key=args.ocr_api_key,
        pdf_image_mode=args.pdf_image_mode,
        image_redaction=args.image_redaction,
    )

    reports = []
    exit_code = 0
    for f in files:
        if args.output:
            out = Path(args.output)
        elif args.out_dir:
            out = Path(args.out_dir) / f.name
        else:
            out = f.with_name(f"{f.stem}{args.suffix}{f.suffix}")
        try:
            res = masker.mask_file(f, out)
        except (LeakError, Exception) as e:  # noqa: BLE001
            print(f"✗ {f}: {e}", file=sys.stderr)
            reports.append({"input": str(f), "error": str(e)})
            exit_code = max(exit_code, 1)
            continue
        by_type = res.to_dict()["by_type"]
        summary = ", ".join(f"{k}={v}" for k, v in by_type.items()) or "hassas veri bulunmadı"
        mark = "✓" if res.ok else "⚠"
        print(f"{mark} {f} → {out}  [{summary}]")
        for w in res.warnings:
            print(f"    uyarı: {w}", file=sys.stderr)
        if not res.ok:
            exit_code = 2 if args.strict else max(exit_code, 0)
        reports.append(res.to_dict())

    if args.report:
        Path(args.report).write_text(json.dumps(reports if len(reports) > 1 else reports[0],
                                                ensure_ascii=False, indent=2), encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
