from docmask import EntityType, PIIMasker, Strategy
from docmask.detectors.llm import parse_json_loose, value_pattern
from docmask.validators import (
    is_valid_card, is_valid_iban, is_valid_tckn, is_valid_vkn, make_iban, make_tckn, make_vkn,
)

TCKN = make_tckn("123456789")
VKN = make_vkn("123456789")
IBAN = make_iban("TR", "0006100519786457841326")


def test_validators():
    assert is_valid_tckn(TCKN) and not is_valid_tckn(TCKN[:-1] + str((int(TCKN[-1]) + 1) % 10))
    assert not is_valid_tckn("01234567890")
    assert is_valid_vkn(VKN) and not is_valid_vkn("1234567891")
    assert is_valid_iban(IBAN) and is_valid_iban(" ".join(IBAN[i:i + 4] for i in range(0, 26, 4)))
    assert not is_valid_iban(IBAN[:-1] + "0" if IBAN[-1] != "0" else IBAN[:-1] + "1")
    assert is_valid_iban("DE89370400440532013000")
    assert is_valid_card("4111 1111 1111 1111") and not is_valid_card("4111 1111 1111 1112")


def test_regex_only_and_propagation():
    text = (f"TCKN: {TCKN}\nTekrar: {TCKN[:3]} {TCKN[3:6]} {TCKN[6:9]} {TCKN[9:]}\n"
            f"VKN {VKN} ve rastgele 1234567890 (bağlamsız)\nIBAN {IBAN}\nTutar 1.250.000,00 TL")
    out, res = PIIMasker(None).mask_text(text)
    assert TCKN not in out and TCKN[:3] + " " + TCKN[3:6] not in out
    assert out.count("[TCKN_1]") == 2
    assert "[VKN_1]" in out and "[IBAN_1]" in out
    assert "1.250.000,00 TL" in out  # tutarlar dokunulmaz
    assert res.ok


def test_llm_detection_and_hallucination(fake_vllm):
    fake, client = fake_vllm(hallucinate=True)
    text = ("Sayın Ahmet Yılmaz,\nBağdat Cad. No:12 D:4 Kadıköy/İstanbul adresinize gönderim yapılmıştır.\n"
            "Ek: AHMET YILMAZ imzalı belge. Can bir şey değil, can sıkıntısı.")
    out, res = PIIMasker(client).mask_text(text)
    assert "Ahmet Yılmaz" not in out and "AHMET YILMAZ" not in out  # büyük harf varyantı da
    assert "[AD_SOYAD_1]" in out and "[ADRES_1]" in out
    assert "Hayali" not in str(res.to_dict())  # halüsinasyon atıldı
    # Kısa tek kelimelik isim büyük/küçük harfe duyarlı: "can sıkıntısı" korunur
    assert "can sıkıntısı" in out
    assert res.stats["llm_json_mode"] == "response_format"


def test_structured_output_fallback(fake_vllm):
    fake, client = fake_vllm(reject_modes={"response_format"})
    out, res = PIIMasker(client).mask_text("Ayşe Kaya başvurdu.")
    assert out == "[AD_SOYAD_1] başvurdu."
    assert client._resolved_mode == "structured_outputs"
    fake, client = fake_vllm(reject_modes={"response_format", "structured_outputs", "guided_json"},
                             wrap_think=True)
    out, _ = PIIMasker(client).mask_text("Ayşe Kaya başvurdu.")
    assert out == "[AD_SOYAD_1] başvurdu."
    assert client._resolved_mode == "none"


def test_retry_on_5xx(fake_vllm):
    fake, client = fake_vllm(fail_times=1)
    out, _ = PIIMasker(client).mask_text("Mehmet Öztürk geldi.")
    assert out == "[AD_SOYAD_1] geldi."


def test_thinking_disabled_and_entities_filter(fake_vllm):
    fake, client = fake_vllm()
    m = PIIMasker(client, entities=["AD_SOYAD"])
    m.mask_text("Demir Lojistik A.Ş. yetkilisi Zeynep Çelik")
    body = fake.requests[-1]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["response_format"]["json_schema"]["schema"]["properties"]["entities"]["items"][
        "properties"]["type"]["enum"] == ["AD_SOYAD"]


def test_allow_and_deny_lists(fake_vllm):
    fake, client = fake_vllm()
    m = PIIMasker(client, entities=list(EntityType), allow_list=["Demir Lojistik A.Ş."],
                  deny_list={"Proje Kartal": "KURUM"})
    out, _ = m.mask_text("Demir Lojistik A.Ş. ile Proje Kartal kapsamında Ayşe Kaya görüştü.")
    assert "Demir Lojistik A.Ş." in out
    assert "Proje Kartal" not in out and "Ayşe Kaya" not in out


def test_strategies(fake_vllm):
    _, client = fake_vllm()
    text = f"Ayşe Kaya {TCKN} ayse.kaya@ornek.com"
    assert PIIMasker(client, strategy="label").mask_text(text)[0] == "[AD_SOYAD] [TCKN] [EPOSTA]"
    red = PIIMasker(client, strategy="redact").mask_text(text)[0]
    assert set(red.replace(" ", "")) == {"█"} and len(red) == len(text)
    part = PIIMasker(client, strategy="partial").mask_text(text)[0]
    assert part == f"A*** K*** *******{TCKN[-4:]} a***@ornek.com"
    h1 = PIIMasker(client, strategy="hash", secret_key="k").mask_text(text)[0]
    h2 = PIIMasker(client, strategy="hash", secret_key="k").mask_text("Başka belge: " + text)[0]
    assert h1 in h2  # belgeler arası tutarlı


def test_chunking_and_value_propagation(fake_vllm):
    fake, client = fake_vllm()
    filler = "Lorem ipsum dolor sit amet. " * 40
    text = "\n".join([f"Paragraf {i}: {filler}" for i in range(12)] + ["Son: Ahmet Yılmaz"])
    m = PIIMasker(client, chunk_size=1500, chunk_overlap=200, max_workers=4)
    out, res = m.mask_text(text)
    assert res.stats["llm_chunks"] > 5
    assert "Ahmet Yılmaz" not in out


def test_parse_json_loose():
    assert parse_json_loose('<think>x</think>{"entities": []}') == {"entities": []}
    assert parse_json_loose('Sonuç: [{"text":"a","type":"TCKN"}]') == {"entities": [{"text": "a", "type": "TCKN"}]}
    assert parse_json_loose("bozuk") is None


def test_value_pattern_flex():
    assert value_pattern("0532 123 45 67").search("tel:05321234567.")
    assert value_pattern("Bağdat Cad. No:12").search("Bağdat\nCad.  No:12")
    assert not value_pattern("Ali").search("Alişan geldi")
    assert Strategy("pseudonym") is Strategy.PSEUDONYM


def test_truncated_json_splits_chunk(fake_vllm):
    import httpx, json
    from docmask import VLLMClient

    calls = []

    def handler(req):
        body = json.loads(req.content)
        user = body["messages"][-1]["content"]
        calls.append(len(user))
        if len(user) > 1500:  # büyük parçada "max_tokens" aşımı: kesik JSON
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"entities": [{"text": "Ay'}}]})
        found = [{"text": "Ayşe Kaya", "type": "AD_SOYAD"}] if "Ayşe Kaya" in user else []
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"entities": found})}}]})

    client = VLLMClient(base_url="http://x", model="m", transport=httpx.MockTransport(handler))
    text = ("Lorem ipsum dolor sit amet. " * 30 + "\n") * 2 + "Ayşe Kaya imzaladı."
    out, _ = PIIMasker(client, use_regex=False).mask_text(text)
    assert "Ayşe Kaya" not in out and len(calls) > 2


def test_base_url_normalization():
    from docmask import VLLMClient
    for u in ["http://10.0.0.1:8806/v1/chat/completions", "http://10.0.0.1:8806/v1/", "http://10.0.0.1:8806"]:
        assert VLLMClient(base_url=u).base_url == "http://10.0.0.1:8806/v1"
