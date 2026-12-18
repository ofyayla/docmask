"""Groq gibi sunucularda 400 json_validate_failed geçici bir üretim hatasıdır: tekrar denenmeli."""
import pytest

from docmask import LLMError, PIIMasker


def test_json_validate_failed_is_retried(fake_vllm):
    fake, client = fake_vllm(json_fail_times=2)
    text, result = PIIMasker(client).mask_text("Müşteri Ayşe Kaya başvurdu.")
    assert "Ayşe Kaya" not in text
    assert result.to_dict()["by_type"] == {"AD_SOYAD": 1}
    # mod düşürülmedi: response_format hâlâ kullanılıyor
    assert client._resolved_mode == "response_format"


def test_json_validate_failed_persistent_raises(fake_vllm):
    # Mod çözüldükten sonra (servis içinde normal durum) kalıcı üretim hatası sessizce
    # geçilmemeli: fail_on_llm_error=True ile iş durur, yarım maskeli çıktı üretilmez.
    fake, client = fake_vllm()
    masker = PIIMasker(client)
    masker.mask_text("Müşteri Ayşe Kaya başvurdu.")
    assert client._resolved_mode == "response_format"
    fake.json_fail_times = 100
    with pytest.raises(LLMError):
        masker.mask_text("Müşteri Mehmet Öztürk başvurdu.")


def test_unsupported_mode_still_falls_back(fake_vllm):
    fake, client = fake_vllm(reject_modes={"response_format"})
    text, _ = PIIMasker(client).mask_text("Müşteri Ayşe Kaya başvurdu.")
    assert "Ayşe Kaya" not in text
    assert client._resolved_mode != "response_format"
