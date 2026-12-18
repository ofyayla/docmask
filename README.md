# docmask

PDF / DOC / DOCX belgelerdeki kişisel verileri (PII) **lokal vLLM** ve kural tabanlı tespitle bulup maskeleyen, sonucu **aynı formatta** dosya olarak veren Python kütüphanesi. Air-gapped ortam için tasarlandı: dışarıya hiçbir istek atmaz; bağımlılıkları `httpx`, `pymupdf`, `python-docx`, `lxml`.

```text
girdi.pdf/.docx/.doc ──► segmentler ──► Regex + checksum (TCKN, VKN, IBAN, kart…) ─┐
                                    └─► vLLM (ad-soyad, adres, hesap/müşteri no…) ─┤
                                                                                  ▼
                 değer yayılımı → allow-list → çakışma birleştirme → maskeleme → doğrulama
                                                                                  ▼
                                                              girdi_masked.pdf/.docx/.doc + rapor
```

## Kurulum

```bash
pip install ./docmask            # veya: pip install docmask-0.1.0-py3-none-any.whl
# .doc / .rtf / .odt için:  apt install libreoffice-writer
# Taranmış PDF (OCR) için:  apt install tesseract-ocr tesseract-ocr-tur
```

## Hızlı başlangıç

```python
from docmask import PIIMasker, VLLMClient

masker = PIIMasker(
    llm=VLLMClient(base_url="http://gpu01:8000/v1", model="Qwen/Qwen3.6-35B-A3B-FP8"),
    allow_list=["Albaraka Türk", "Albaraka Türk Katılım Bankası A.Ş."],   # asla maskelenmez
)

result = masker.mask_file("kredi_tahsis.docx", "kredi_tahsis_masked.docx")
result = masker.mask_file("ekstre.pdf")                 # → ekstre_masked.pdf
result = masker.mask_file("eski_sozlesme.doc")          # → eski_sozlesme_masked.doc (LibreOffice üzerinden)

print(result.ok, result.to_dict()["by_type"])          # {'AD_SOYAD': 4, 'TCKN': 2, 'IBAN': 1, …}

# Servis içinde (bellekten):
masked_bytes, result = masker.mask_bytes(upload_bytes, "dosya.pdf")

# Düz metin:
text, result = masker.mask_text("Sayın Ayşe Kaya, TCKN 12345678950 …")
```

### CLI

```bash
export DOCMASK_BASE_URL=http://gpu01:8000/v1
docmask sozlesme.pdf -o sozlesme_masked.pdf --allow "Albaraka Türk" --report rapor.json
docmask ./gelen --out-dir ./maskeli --strategy label --ocr
docmask dekont.docx --no-llm                       # yalnızca regex/checksum (LLM'siz)
docmask belge.docx --add-entities KURUM --deny "Proje Kartal=KURUM"
```

Çıkış kodu: `0` başarı, `1` hata, `2` (`--strict` ile) çıktıda maskelenmemiş değer kaldı.

## Neler tespit ediliyor

| Tip | Yöntem | Not |
|---|---|---|
| `TCKN` | regex + checksum | boşluklu yazımlar da yakalanır |
| `VKN` | regex + checksum + bağlam ("VKN", "vergi no") | bağlamsız 10 hane telefonla karışmasın diye |
| `IBAN` | regex + mod-97 | TR ve diğer ülkeler |
| `KART_NO` | regex + Luhn | Troy (9792) dahil |
| `TELEFON`, `EPOSTA`, `IP_ADRESI`, `PLAKA` | regex | OCR'ın "@"→"©" hatası tolere edilir |
| `MUSTERI_NO`, `HESAP_NO`, `PASAPORT_NO`, `DOGUM_TARIHI` | regex + bağlam (TR/EN) **ve** LLM | doğum yılı da ("born 1965", tablo sütunu) |
| `AD_SOYAD`, `ADRES` | LLM | |
| `KURUM` | hukuki ekli unvan kuralı + LLM + unvan kısaltma (`… Sanayi ve Ticaret A.Ş.` → kısa ad) | **varsayılan kapalı** (kişisel veri değil); kredi/tahsis belgelerinde müşteri kimliği banka sırrı olduğundan `entities=` ile açın |

Yapısal numaralar bilinçli olarak LLM'e bırakılmaz: checksum doğrulaması hem kesin hem hızlı, LLM ise rakamlarda kaçırma/uydurma yapabiliyor. LLM'den **offset değil, değerin birebir kopyası** istenir; değer metinde aranarak konumlandırılır, metinde olmayan değerler (halüsinasyon) atılır.

## Maskeleme stratejileri

| `strategy` | Örnek çıktı | Kullanım |
|---|---|---|
| `pseudonym` (varsayılan) | `[AD_SOYAD_1]`, `[TCKN_1]` | Belge içinde tutarlı: aynı kişi her yerde aynı etiket — LLM/RAG'e vermek için ideal |
| `label` | `[AD_SOYAD]` | |
| `redact` | `████████` / PDF'te siyah kutu | Dış paylaşım |
| `partial` | `A*** K***`, `*******8950`, `a***@ornek.com` | Operasyon ekranları |
| `hash` | `[TCKN:3fa9c01b2e]` | HMAC (`secret_key` zorunlu) — **belgeler arası** tutarlı, analitik/eşleştirme için |

`keep_mapping=True` ile `result.mapping` (etiket → orijinal) döner; geri dönüşümlü takma adlandırma gerekiyorsa bunu **ayrı ve şifreli** saklayın. Rapora varsayılan olarak orijinal değer yazılmaz, yalnızca SHA-256 özeti yazılır (`include_values=True` ile değişir).

## Format davranışları

**DOCX** — Doğrudan WordprocessingML üzerinde çalışır. Run'lara bölünmüş değerler ("**Ah**_met Yıl_maz") bulunur, değişiklik ilk run'ın biçimiyle yazılır. Kapsam: gövde, iç içe tablolar, metin kutuları, içerik denetimleri, header/footer, dipnot/sonnot, yorumlar, **izlenen değişikliklerdeki silinmiş metin**, alan kodları, `mailto:` hyperlink hedefleri. Meta veri temizliği: yazar/son düzenleyen, yorum ve revizyon yazarları, şirket adı, kayıtlı önizleme küçük resmi.

**Görseller (DOCX/DOC)** — `ocr=True` ile gömülü PNG/JPEG görseller (ortaklık şemaları, taranmış kimlik, ekran görüntüleri) Tesseract ile okunur; bulunan kişi verileri görselin piksellerinden silinip görsel aynı formatta geri yazılır. OCR'ın bozuk okuduğu isim parçaları ("Özkaldı", "Gumusbas") belgede tespit edilen isimlere benzerlikle ayrıca yakalanır. WMF/EMF vektör görseller desteklenmez (uyarı verilir).

**PDF** — PyMuPDF ile **gerçek redaksiyon**: alttaki metin içerik akışından silinir (kopyala-yapıştır ile geri gelmez), örtülen görsel pikselleri de temizlenir (`pdf_image_mode="pixels"`). Satır sonuna taşan adresler satır satır kutulanır; tablo çizgileri korunur. Yorum notları ve meta veri silinir. Taranmış sayfalar `ocr=True` ile Tesseract (`tur`) üzerinden işlenir; OCR'sız taranmış sayfalar **uyarı** olarak raporlanır, sessizce geçilmez.

**DOC / RTF / ODT** — LibreOffice headless ile DOCX'e çevrilir, maskelenir, istenen formata geri çevrilir ve geri çevrilmiş dosya tekrar doğrulanır. Her çağrı ayrı LibreOffice profili kullanır (paralel güvenli).

## OCR motoru

`ocr=True` ile taranmış PDF sayfaları ve DOCX/DOC içindeki görseller OCR'lanır. İki motor hazır:

| `ocr_engine` | Ne | Ne zaman |
|---|---|---|
| `"tesseract"` (varsayılan) | Yerel Tesseract (PyMuPDF üzerinden) | Ek servis yoksa; `apt install tesseract-ocr tesseract-ocr-tur` |
| `"azure"` | Azure AI Document Intelligence v4 `prebuilt-read` (bulut veya kurum içi container) | Şema, tablo, düşük kaliteli tarama — belirgin şekilde daha iyi okur |

```python
from docmask import PIIMasker, VLLMClient, AzureDocumentIntelligenceOCR

masker = PIIMasker(
    llm=VLLMClient(base_url="http://vllm-host:8000/v1", model="Qwen/Qwen3.6-35B-A3B-FP8"),
    ocr=True,
    ocr_engine=AzureDocumentIntelligenceOCR(
        url="http://ocr-di.example.local/documentintelligence/documentModels/prebuilt-read:analyze?api-version=2024-11-30",
        api_key=None,          # boşsa Ocp-Apim-Subscription-Key başlığı hiç gönderilmez
    ),
)
# Kısa yol: ocr_engine="azure", ocr_url=…  (ya da OCRV4_URL / DOCMASK_OCR_URL ortam değişkeni)
```

* Görsel ham bayt olarak (`application/octet-stream`) gönderilir, `Operation-Location` yoklanır; 429/5xx'te `Retry-After`'a uyulur.
* `max_side` (varsayılan 10000 px) aşan görseller küçültülür, koordinatlar orijinal görsele geri ölçeklenir.
* Container ingress arkasındayken `Operation-Location` iç adresi (ör. `http://localhost:5000/…`) gösterirse otomatik olarak istek atılan host'a çevrilir.
* Görseller paralel gönderilir (`max_workers=4`). Servis hiçbir görseli işleyemezse iş hata verir; yarım maskelenmiş belge sessizce üretilmez.
* Kendi motorunuz: `name`, `parallel` ve `ocr_image(bytes) -> OcrResult` (piksel koordinatları) içeren herhangi bir nesne `ocr_engine=` olarak verilebilir.

CLI: `docmask belge.docx --ocr --ocr-engine azure --ocr-url "$OCRV4_URL"`

## Doğrulama (sızıntı kontrolü)

Her çalışmanın sonunda çıktı dosyası **yeniden açılıp** tespit edilen tüm orijinal değerler (farklı yazımlarıyla: `12345678950` ↔ `123 456 789 50`, `AHMET YILMAZ` ↔ `Ahmet Yılmaz`) aranır. Bulunursa `result.leaks` dolar, `result.ok == False` olur; `strict=True` ile `LeakError` fırlatılır. Bu kontrol **tespit edilmemiş** veriyi yakalamaz — recall'u modeliniz ve kurallar belirler.

## vLLM ayarları

```python
VLLMClient(
    base_url="http://gpu01:8000/v1",
    model=None,                 # None → /v1/models'taki ilk model
    json_mode="auto",           # response_format → structured_outputs → guided_json → şemasız
    disable_thinking=True,      # Qwen3: chat_template_kwargs.enable_thinking=False
    max_tokens=2048,
    timeout=120, max_retries=3, # 5xx/429/bağlantı hatalarında üstel bekleme
    verify="/etc/ssl/kurum-ca.pem",
)
```

* Thinking kapatma sağlayıcıya göre otomatik seçilir: önce vLLM/Qwen3 için `chat_template_kwargs`, sunucu tanımazsa `reasoning_effort="none"` (Groq vb.), o da yoksa parametresiz. Böylece aynı istemci OpenAI-uyumlu diğer sunucularda da çalışır.
* 429/5xx yanıtlarında `Retry-After` başlığına uyulur.
* Kısa sayılar (<7 hane) ve doğum tarihleri belge geneline yayılmaz, yalnızca bulundukları parçada maskelenir; "1952" doğum yılı, aynı belgedeki "1952'de kuruldu" ifadesini bozmaz.
* `json_mode="auto"` ilk başarılı modu önbelleğe alır. vLLM ≥0.12'de `guided_json` kaldırıldı; `response_format` her sürümde çalışır.
* Yoğun parçalarda JSON `max_tokens`'ta kesilirse parça otomatik ikiye bölünüp tekrar sorulur.
* `chunk_size=4000` karakter (~1.2–1.5k token), `chunk_overlap=300`, `max_workers=8` eşzamanlı istek. vLLM'in continuous batching'i sayesinde eşzamanlılığı artırmak büyük belgelerde süreyi doğrudan düşürür.
* LLM bir parçada kalıcı olarak hata verirse varsayılan davranış **işi durdurmaktır** (`fail_on_llm_error=True`): yarım maskelenmiş belge sessizce üretilmez.
* Kuruma özel kural eklemek için: `PIIMasker(..., llm_extra_rules="- Şube adlarını alma.")`; kendi regex'leriniz için `custom_patterns={"MUSTERI_NO": r"\bMN-\d{8}\b"}`.

## Bilinen sınırlar

* Görsellerdeki metin yalnızca `ocr=True` ile taranır; OCR'ın hiç okuyamadığı ya da çok bozuk okuduğu isimler kaçabilir. Metin katmanı olan PDF sayfalarındaki görseller taranmaz.
* PDF form alanı değerleri ve gömülü dosyalar taranmaz (uyarı verilir).
* OCR kalitesi düşük taramalarda OCR'ın yanlış okuduğu değerler kaçabilir; kutular OCR sayfalarında güvenlik payıyla büyütülür, komşu satırlarda hafif kırpılma olabilir.
* Kısa tek kelimelik isimler ("Can", "Gül") yalnızca büyük/küçük harfe duyarlı yayılır; "can" gibi sıradan kelimeler korunur.

## Testler

```bash
pip install -e ".[dev]" && pytest -q
```

Testler gerçek vLLM gerektirmez: `tests/conftest.py` içindeki sahte OpenAI-uyumlu sunucu (`httpx.MockTransport`) structured-output reddi, 5xx, `<think>` blokları, halüsinasyon, kesik JSON ve Groq tarzı `400 json_validate_failed` senaryolarını taklit eder.

PDF/OCR testleri DejaVu Sans fontunu `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf` yolunda arar
(Debian/Ubuntu: `apt install fonts-dejavu-core`); font yoksa bu testler `FzErrorSystem` ile düşer.
macOS'ta Docker ile:

```bash
docker run --rm -v "$PWD:/src:ro" python:3.12-slim sh -c \
  "apt-get -qq update && apt-get -qq install -y fonts-dejavu-core && cp -r /src /d && cd /d && pip install -q -e '.[dev]' && pytest -q"
```

## Sürüm notları

**0.3.5** — PDF redaksiyonunda komşu metin bozulması düzeltildi: PyMuPDF 2.x (MuPDF 1.28) maskeden sonraki metni ~1 glif sola kaydırıp kutunun altına sokuyordu ("Burak Demir ile" → "[AD_SOYAD_1]e"). Bağımlılık `pymupdf>=1.24,<2` olarak sınırlandı; maskeden sonraki kelimelerin konumunu denetleyen regresyon testi eklendi. Groq gibi sunucuların modelin şemaya uymayan çıktısı için döndürdüğü geçici `400 json_validate_failed` artık işi durdurmuyor, aynı modda tekrar deneniyor.

**0.3.4** — Gerçek model çıktısıyla bulunan yanlış pozitifler için tip doğrulaması: LLM'in TCKN/VKN/IBAN/kart/telefon/e-posta bulguları kendi doğrulayıcısından geçmeli (yıllar, tutarlar, "3", "Yes" artık TCKN olamaz); AD_SOYAD/KURUM para birimi ("TRY"), birim, genel kelime ya da yalnızca ülke/il adı ("Türkiye", "Ankara") olamaz. Tablo sütunundaki doğum yılları ("Birth year" başlığı + kişi adı komşuluğu) kuralla yakalanıyor.

**0.3.3** — Tablo/liste tamamlama: kurum adlarıyla dolu bir tablodaki eki olmayan satırlar ("AGORA YEM TARIM") da kurum sayılıyor. LLM bulguları tipine göre denetleniyor: yalnızca ülke/il adı ("Türkiye", "Istanbul") ADRES, rapor yılları ("2025") DOGUM_TARIHI olarak kabul edilmiyor. Bitişik yazılmış ekler ("YEMLTD. ŞTİ.") ve "mbH" tanınıyor.

**0.3.2** — Kurum tespiti artık yalnızca LLM'e bağlı değil: hukuki ekle biten unvanlar (A.Ş., Ltd. Şti., LLC, Corporation, B.V., GmbH, DMCC…) kuralla yakalanıyor; tablolardaki tedarikçi/alıcı listeleri dahil. Unvanın önüne yapışan başlık kelimeleri ("Business Model of", "Dubai-based") ayıklanıyor. Kısa ad türetme (regex + LLM) tüm kurum bulgularına uygulanıyor. Prompt'ta KURUM kapsamı genişletildi (tedarikçi, alıcı, diğer bankalar, yabancı şirketler).

**0.3.1** — Kurum adları: unvandan hem hukuki ekler hem sondaki sektör kelimeleri atılarak metindeki kısa adlar da maskeleniyor ("LENA UNLU MAMULLER GIDA A.Ş." → "LENA UNLU", "LENA"). Tek başına <5 harfli adlar üretilmez; marka kökü gibi kısa adları `deny_list={"Ofis": "KURUM"}` ile ekleyin.

**0.3.0** — Takılabilir OCR motoru; Azure Document Intelligence v4 (`prebuilt-read`) desteği (kurum içi container, anahtarsız kullanım, büyük görsel küçültme + koordinat geri ölçekleme, Operation-Location düzeltme, paralel istek). Tesseract da aynı arayüze taşındı.

**0.2.0** — gerçek bir kurumsal kredi tahsis belgesi (DOC, İngilizce, 29 sayfa) üzerindeki denemelerle:

* DOCX/DOC içindeki görseller `ocr=True` ile OCR'lanıp maskeleniyor (ortaklık şemaları vb.); varsayılan olarak PII içeren OCR satırının tamamı karartılır (`image_redaction="line"`), OCR'ın bozuk okuduğu isim parçaları benzerlikle yakalanır.
* Doğum yılı tespiti ("born 1965", tablo sütunları) ve İngilizce bağlam anahtar kelimeleri (customer no, tax no, date of birth…).
* Türkçe/ASCII yazım farkları tek kişi sayılıyor: "Gümüşbaş" = "GUMUSBAS" = "Gumusbas" (aynı takma ad, aynı maskeleme).
* Kısa sayılar ve doğum tarihleri belge geneline yayılmıyor (yıl gibi değerlerin başka bağlamdaki geçişleri bozulmuyor).
* Kurum unvanlarından kısa ad türetme (`… Sanayi ve Ticaret A.Ş.` → kısa ad) ve LLM'e kısa adları da isteme.
* Prompt: Türkçe/İngilizce karışık metin, tablo hücreleri, şirket adı ↔ aynı soyadlı gerçek kişi ayrımı (yanlış pozitif "şirket adını kişi sanma" düzeldi).
* OpenAI-uyumlu diğer sunucularla uyum: `chat_template_kwargs` desteklenmezse `reasoning_effort="none"` deneniyor; 429'da `Retry-After`'a uyuluyor; rate-limit hataları artık parçayı gereksiz yere bölmüyor.
