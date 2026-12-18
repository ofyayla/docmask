"""Örnek servis: POST /mask  (multipart dosya) → maskelenmiş dosya.

    pip install "docmask[api]"
    DOCMASK_BASE_URL=http://gpu01:8000/v1 DOCMASK_MODEL=Qwen/Qwen3.6-35B-A3B-FP8 \
        uvicorn examples.fastapi_app:app --host 0.0.0.0 --port 5000

Rapor (tip bazında sayılar, uyarılar, sızıntı kontrolü) X-Docmask-Report
başlığında JSON olarak döner; orijinal değerler rapora yazılmaz.
"""
from __future__ import annotations

import json
import os
from urllib.parse import quote

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from docmask import PIIMasker, VLLMClient
from docmask.engine import SUPPORTED

MIME = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".doc": "application/msword",
}

client = VLLMClient(
    base_url=os.environ["DOCMASK_BASE_URL"],
    model=os.environ.get("DOCMASK_MODEL"),
    api_key=os.environ.get("DOCMASK_API_KEY", "EMPTY"),
)
ALLOW = [a.strip() for a in os.environ.get("DOCMASK_ALLOW", "Albaraka Türk").split(",") if a.strip()]

app = FastAPI(title="docmask")


@app.post("/mask")
async def mask(
    file: UploadFile = File(...),
    strategy: str = Query("pseudonym", pattern="^(pseudonym|label|redact|partial)$"),
    ocr: bool = False,
    strict: bool = True,
):
    name = file.filename or "dosya"
    ext = os.path.splitext(name)[1].lower()
    if ext not in SUPPORTED:
        raise HTTPException(415, f"Desteklenmeyen format: {ext}")
    data = await file.read()
    masker = PIIMasker(client, strategy=strategy, ocr=ocr, allow_list=ALLOW, strict=False)
    try:
        out, result = await run_in_threadpool(masker.mask_bytes, data, name)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"Maskeleme başarısız: {e}") from e
    if strict and not result.ok:
        raise HTTPException(422, {"message": "Çıktıda maskelenmemiş değer kaldı", "report": result.to_dict()})
    report = result.to_dict()
    report.pop("entities", None)  # başlığı küçük tut
    base, _ = os.path.splitext(name)
    return Response(
        out,
        media_type=MIME.get(ext, "application/octet-stream"),
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(base + '_masked' + ext)}",
            "X-Docmask-Report": quote(json.dumps(report, ensure_ascii=False)),
        },
    )


@app.get("/health")
def health():
    return {"status": "ok", "model": client.model}
