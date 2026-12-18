"""Testler için sahte vLLM sunucusu (httpx.MockTransport).

Gerçek bir modeli taklit eder: user mesajındaki metinde, önceden tanımlı
"bilinen" isim/adres/kurumları arar ve OpenAI chat-completions biçiminde
JSON döndürür. İsteğe bağlı olarak belirli structured-output modlarını 400
ile reddeder (fallback testi) ve halüsinasyon ekler.
"""
from __future__ import annotations

import json
import re

import httpx
import pytest

from docmask import VLLMClient

KNOWN = {
    "AD_SOYAD": ["Ahmet Yılmaz", "Ayşe Kaya", "Mehmet Öztürk", "Zeynep Çelik", "Can"],
    "ADRES": ["Bağdat Cad. No:12 D:4 Kadıköy/İstanbul", "Atatürk Mah. Gül Sok. No:5 Ümraniye/İstanbul"],
    "KURUM": ["Demir Lojistik A.Ş."],
}


class FakeVLLM:
    def __init__(self, reject_modes=(), hallucinate=False, fail_times=0, wrap_think=False,
                 json_fail_times=0):
        self.reject_modes = set(reject_modes)
        # Groq gibi sunucular modelin ürettiği JSON şemaya uymazsa 400 json_validate_failed döner
        self.json_fail_times = json_fail_times
        self.hallucinate = hallucinate
        self.fail_times = fail_times
        self.wrap_think = wrap_think
        self.requests: list[dict] = []

    def _mode(self, body):
        if "response_format" in body:
            return "response_format"
        if "structured_outputs" in body:
            return "structured_outputs"
        if "guided_json" in body:
            return "guided_json"
        return "none"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "fake-qwen"}]})
        body = json.loads(request.content)
        self.requests.append(body)
        if self.fail_times > 0:
            self.fail_times -= 1
            return httpx.Response(503, text="overloaded")
        mode = self._mode(body)
        if self.json_fail_times > 0 and mode == "response_format":
            self.json_fail_times -= 1
            return httpx.Response(400, json={"error": {
                "message": "Failed to generate JSON. Please adjust your prompt. See 'failed_generation' for more details.",
                "type": "invalid_request_error", "code": "json_validate_failed",
                "failed_generation": '{"entities": [{"text": "Ayşe'}})
        if mode in self.reject_modes:
            return httpx.Response(400, json={"error": f"{mode} not supported"})
        user = body["messages"][-1]["content"]
        text = user.split("<<<", 1)[1].rsplit(">>>", 1)[0]
        flat = re.sub(r"\s+", " ", text)
        ents = []
        allowed = set(body["response_format"]["json_schema"]["schema"]["properties"]["entities"]["items"]
                      ["properties"]["type"]["enum"]) if mode == "response_format" else None
        for etype, values in KNOWN.items():
            if allowed is not None and etype not in allowed:
                continue
            for v in values:
                if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", flat):
                    ents.append({"text": v, "type": etype})
        if self.hallucinate:
            ents.append({"text": "Hayali Kişi", "type": "AD_SOYAD"})
        content = json.dumps({"entities": ents}, ensure_ascii=False)
        if self.wrap_think:
            content = "<think>düşünüyorum…</think>\nİşte sonuç:\n```json\n" + content + "\n```"
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": content}}]})


@pytest.fixture
def fake_vllm():
    def make(**kw):
        fake = FakeVLLM(**kw)
        client = VLLMClient(base_url="http://fake:8000", transport=httpx.MockTransport(fake), max_retries=3)
        return fake, client
    return make
