"""Kişi/kurum adı olamayacak sık geçen terimler (LLM yanlış pozitif filtresi).

Değerler ``validators.fold`` ile katlanmış biçimde karşılaştırılır
("İstanbul", "ISTANBUL", "Istanbul" aynı).
"""
from __future__ import annotations

from .validators import fold

CURRENCIES = {
    "try", "tl", "ytl", "usd", "eur", "gbp", "chf", "jpy", "cny", "rmb", "rub", "sar", "aed", "qar", "kwd", "bhd",
    "omr", "jod", "iqd", "egp", "irr", "azn", "gel", "kzt", "uah", "pln", "czk", "huf", "ron", "bgn", "sek", "nok",
    "dkk", "cad", "aud", "nzd", "inr", "pkr", "krw", "sgd", "hkd", "xau", "xag", "dolar", "euro", "lira", "sterlin",
}

UNITS_AND_WORDS = {
    "mn", "bn", "million", "billion", "milyon", "milyar", "bin", "ton", "tons", "kg", "lt", "m2", "m²", "km", "adet",
    "yes", "no", "evet", "hayır", "daily", "monthly", "yearly", "total", "toplam", "n/a", "na", "group", "grup",
    "company", "şirket", "firma", "holding", "bank", "banka", "customer", "müşteri", "client", "supplier",
    "tedarikçi", "management", "yönetim", "board", "kurul", "director", "müdür", "ceo", "cfo", "cto",
}

COUNTRIES = {
    "türkiye", "turkiye", "turkey", "türkei", "kktc", "kıbrıs", "cyprus", "almanya", "germany", "fransa", "france",
    "italya", "italy", "ispanya", "spain", "ingiltere", "england", "united kingdom", "uk", "birleşik krallık",
    "abd", "usa", "united states", "amerika", "america", "rusya", "russia", "ukrayna", "ukraine", "çin", "china",
    "japonya", "japan", "güney kore", "south korea", "korea", "hindistan", "india", "pakistan", "iran", "irak",
    "iraq", "suriye", "syria", "lübnan", "lebanon", "ürdün", "jordan", "israil", "israel", "mısır", "egypt",
    "suudi arabistan", "saudi arabia", "bae", "uae", "birleşik arap emirlikleri", "united arab emirates", "katar",
    "qatar", "kuveyt", "kuwait", "bahreyn", "bahrain", "umman", "oman", "yemen", "libya", "tunus", "tunisia",
    "cezayir", "algeria", "fas", "morocco", "azerbaycan", "azerbaijan", "gürcistan", "georgia", "ermenistan",
    "armenia", "kazakistan", "kazakhstan", "özbekistan", "uzbekistan", "türkmenistan", "turkmenistan",
    "kırgızistan", "kyrgyzstan", "yunanistan", "greece", "bulgaristan", "bulgaria", "romanya", "romania",
    "hollanda", "netherlands", "belçika", "belgium", "isviçre", "switzerland", "avusturya", "austria", "polonya",
    "poland", "brezilya", "brazil", "arjantin", "argentina", "kanada", "canada", "avustralya", "australia",
    "endonezya", "indonesia", "malezya", "malaysia", "singapur", "singapore", "dubai", "abu dhabi", "london",
    "londra", "new york", "paris", "berlin", "moskova", "moscow", "avrupa", "europe", "asya", "asia", "afrika",
    "africa", "ortadoğu", "middle east", "balkanlar", "balkans",
}

PROVINCES = {
    "adana", "adıyaman", "afyonkarahisar", "afyon", "ağrı", "amasya", "ankara", "antalya", "artvin", "aydın",
    "balıkesir", "bilecik", "bingöl", "bitlis", "bolu", "burdur", "bursa", "çanakkale", "çankırı", "çorum",
    "denizli", "diyarbakır", "edirne", "elazığ", "erzincan", "erzurum", "eskişehir", "gaziantep", "giresun",
    "gümüşhane", "hakkari", "hatay", "ısparta", "isparta", "mersin", "içel", "istanbul", "izmir", "kars",
    "kastamonu", "kayseri", "kırklareli", "kırşehir", "kocaeli", "konya", "kütahya", "malatya", "manisa",
    "kahramanmaraş", "maraş", "mardin", "muğla", "muş", "nevşehir", "niğde", "ordu", "rize", "sakarya", "samsun",
    "siirt", "sinop", "sivas", "tekirdağ", "tokat", "trabzon", "tunceli", "şanlıurfa", "urfa", "uşak", "van",
    "yozgat", "zonguldak", "aksaray", "bayburt", "karaman", "kırıkkale", "batman", "şırnak", "bartın", "ardahan",
    "ığdır", "yalova", "karabük", "kilis", "osmaniye", "düzce", "anadolu", "trakya", "marmara", "ege", "karadeniz",
    "akdeniz", "iç anadolu", "doğu anadolu", "güneydoğu anadolu",
}

_PLACE_SUFFIXES = (" province", " ili", " il", " city", " şehri", " region", " bölgesi")


def _norm(v: str) -> str:
    return " ".join(fold(v.strip(" .,;:()\"'’")).split())


_CURRENCY_F = {_norm(x) for x in CURRENCIES}
_WORDS_F = {_norm(x) for x in UNITS_AND_WORDS}
_PLACES_F = {_norm(x) for x in COUNTRIES | PROVINCES}


def is_place(value: str) -> bool:
    v = _norm(value)
    for suf in _PLACE_SUFFIXES:
        if v.endswith(_norm(suf)):
            v = v[: -len(_norm(suf))].strip()
    return v in _PLACES_F


def is_non_name(value: str) -> bool:
    """Para birimi, birim, genel kelime ya da yer adıysa True."""
    v = _norm(value)
    return v in _CURRENCY_F or v in _WORDS_F or is_place(value)
