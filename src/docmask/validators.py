"""Türkiye'ye özgü kimlik/finans numarası doğrulayıcıları ve yardımcılar."""
from __future__ import annotations

import re

_NON_ALNUM = re.compile(r"[^0-9A-Za-z]")


def digits_only(s: str) -> str:
    return "".join(ch for ch in s if ch.isdigit())


def tr_lower(s: str) -> str:
    """Türkçe'ye duyarlı küçük harfe çevirme (İ→i, I→ı)."""
    return s.replace("İ", "i").replace("I", "ı").lower()


_FOLD = str.maketrans({
    "İ": "i", "I": "i", "ı": "i",
    # Türkçe karakterleri ASCII karşılığına indir: bankacılık sistemlerinde ve
    # OCR çıktısında "GUMUSBAS" / "Gumusbas" yazımları çok yaygın.
    "ş": "s", "Ş": "s", "ğ": "g", "Ğ": "g", "ü": "u", "Ü": "u", "ö": "o", "Ö": "o",
    "ç": "c", "Ç": "c", "â": "a", "Â": "a", "î": "i", "Î": "i", "û": "u", "Û": "u",
})


def fold(s: str) -> str:
    """Uzunluk koruyan, büyük/küçük harf ve Türkçe karakter duyarsız katlama.

    Arama içindir: "GÜMÜŞBAŞ", "Gümüşbaş", "Gumusbas", "İSTANBUL", "ISTANBUL"
    aynı biçime iner. Karakter sayısı korunur; konumlar orijinal metinle
    birebir örtüşür.
    """
    out = s.translate(_FOLD).lower()
    if len(out) == len(s):
        return out
    return "".join(c if len(c.lower()) != 1 else c.lower() for c in s.translate(_FOLD))


def is_valid_tckn(value: str) -> bool:
    s = digits_only(value)
    if len(s) != 11 or s[0] == "0":
        return False
    d = [int(c) for c in s]
    if (sum(d[0:9:2]) * 7 - sum(d[1:8:2])) % 10 != d[9]:
        return False
    return sum(d[:10]) % 10 == d[10]


def is_valid_vkn(value: str) -> bool:
    s = digits_only(value)
    if len(s) != 10:
        return False
    total = 0
    for i in range(9):
        tmp = (int(s[i]) + 10 - (i + 1)) % 10
        total += 9 if tmp == 9 else (tmp * (2 ** (10 - (i + 1)))) % 9
    return int(s[9]) == (10 - total % 10) % 10


# ISO 13616 ülke uzunlukları (sık görülenler; listede olmayanlar 15–34 aralığında kabul)
IBAN_LENGTHS = {
    "TR": 26, "DE": 22, "GB": 22, "FR": 27, "NL": 18, "BE": 16, "AT": 20, "CH": 21,
    "IT": 27, "ES": 24, "SA": 24, "AE": 23, "QA": 29, "KW": 30, "BH": 22, "JO": 30,
    "AZ": 28, "GE": 22, "BA": 20, "BG": 22, "GR": 27, "RO": 24, "SE": 24, "NO": 15,
    "DK": 18, "FI": 18, "PL": 28, "PT": 25, "IE": 22, "LU": 20, "EG": 29, "PK": 24,
}


def is_valid_iban(value: str) -> bool:
    s = _NON_ALNUM.sub("", value).upper()
    if len(s) < 15 or len(s) > 34 or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    expected = IBAN_LENGTHS.get(s[:2])
    if expected is not None and len(s) != expected:
        return False
    rearranged = s[4:] + s[:4]
    try:
        num = "".join(str(int(ch, 36)) for ch in rearranged)
    except ValueError:
        return False
    return int(num) % 97 == 1


def luhn_ok(value: str) -> bool:
    s = digits_only(value)
    if not s:
        return False
    total = 0
    for i, ch in enumerate(reversed(s)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def is_valid_card(value: str) -> bool:
    s = digits_only(value)
    if not 13 <= len(s) <= 19:
        return False
    if s[0] not in "234569":  # Amex/Visa/MC/Discover/Troy(9792)
        return False
    if len(set(s)) == 1:
        return False
    return luhn_ok(s)


def is_valid_ipv4(value: str) -> bool:
    parts = value.split(".")
    if len(parts) != 4:
        return False
    try:
        nums = [int(p) for p in parts]
    except ValueError:
        return False
    if any(p != "0" and p.startswith("0") for p in parts):
        return False
    if not all(0 <= n <= 255 for n in nums):
        return False
    # Sürüm numaraları gibi şeyleri (1.0.0.1) dışarıda bırakmak zor; loopback'i atla
    return value not in ("0.0.0.0", "127.0.0.1", "255.255.255.255")


# --- test/örnek üretimi için ------------------------------------------------

def make_tckn(first9: str) -> str:
    d = [int(c) for c in first9]
    d10 = (sum(d[0:9:2]) * 7 - sum(d[1:8:2])) % 10
    d11 = (sum(d) + d10) % 10
    return first9 + str(d10) + str(d11)


def make_vkn(first9: str) -> str:
    for last in range(10):
        if is_valid_vkn(first9 + str(last)):
            return first9 + str(last)
    raise ValueError(first9)


def make_iban(country: str, bban: str) -> str:
    rearranged = bban + country + "00"
    num = int("".join(str(int(ch, 36)) for ch in rearranged))
    check = 98 - num % 97
    return f"{country}{check:02d}{bban}"
