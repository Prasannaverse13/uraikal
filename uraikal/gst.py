"""Indian GST / transport domain helpers: GSTIN checksum, state codes,
amount-in-words (Indian numbering), vehicle registration formats and
value normalisation used everywhere else in Uraikal."""
from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta

GSTIN_CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

# GST state codes (subset of the official list that matters for validation).
STATE_CODES = {
    "01": "Jammu and Kashmir", "02": "Himachal Pradesh", "03": "Punjab", "04": "Chandigarh",
    "05": "Uttarakhand", "06": "Haryana", "07": "Delhi", "08": "Rajasthan", "09": "Uttar Pradesh",
    "10": "Bihar", "11": "Sikkim", "12": "Arunachal Pradesh", "13": "Nagaland", "14": "Manipur",
    "15": "Mizoram", "16": "Tripura", "17": "Meghalaya", "18": "Assam", "19": "West Bengal",
    "20": "Jharkhand", "21": "Odisha", "22": "Chhattisgarh", "23": "Madhya Pradesh", "24": "Gujarat",
    "26": "Dadra and Nagar Haveli and Daman and Diu", "27": "Maharashtra", "29": "Karnataka",
    "30": "Goa", "31": "Lakshadweep", "32": "Kerala", "33": "Tamil Nadu", "34": "Puducherry",
    "35": "Andaman and Nicobar Islands", "36": "Telangana", "37": "Andhra Pradesh", "38": "Ladakh",
}

VEHICLE_RE = re.compile(r"^[A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}$")
VEHICLE_BH_RE = re.compile(r"^\d{2}BH\d{4}[A-Z]{1,2}$")
HSN_RE = re.compile(r"^(\d{4}|\d{6}|\d{8})$")
EWB_RE = re.compile(r"^\d{12}$")

# E-way bill validity for normal cargo: 1 day per 200 km or part thereof
# (Rule 138(10), CGST Rules, as amended in 2021). Simplified to whole days.
EWB_KM_PER_DAY = 200


# --------------------------------------------------------------------- GSTIN
def gstin_checksum(first14: str) -> str:
    total = 0
    for i, ch in enumerate(first14):
        value = GSTIN_CHARS.index(ch)
        product = value * (1 if i % 2 == 0 else 2)
        total += product // 36 + product % 36
    return GSTIN_CHARS[(36 - total % 36) % 36]


def gstin_format_ok(g: str | None) -> bool:
    return bool(g) and bool(GSTIN_RE.match(g))


def gstin_valid(g: str | None) -> bool:
    """Format + state code + checksum."""
    if not gstin_format_ok(g):
        return False
    if g[:2] not in STATE_CODES:
        return False
    return gstin_checksum(g[:14]) == g[14]


# ------------------------------------------------------------ amount <-> words
_ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten",
         "Eleven", "Twelve", "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen",
         "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _below_100(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return (_TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")).strip()


def _below_1000(n: int) -> str:
    parts = []
    if n >= 100:
        parts.append(_ONES[n // 100] + " Hundred")
        n %= 100
    if n:
        parts.append(_below_100(n))
    return " ".join(parts)


def int_to_indian_words(n: int) -> str:
    if n == 0:
        return "Zero"
    parts = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(int_to_indian_words(crore) + " Crore")
    if lakh:
        parts.append(_below_100(lakh) + " Lakh")
    if thousand:
        parts.append(_below_100(thousand) + " Thousand")
    if n:
        parts.append(_below_1000(n))
    return " ".join(parts)


def rupees_in_words(amount: int) -> str:
    return f"Rupees {int_to_indian_words(int(amount))} Only"


_WORD_VALUES = {w.lower(): i for i, w in enumerate(_ONES) if w}
_WORD_VALUES.update({w.lower(): i * 10 for i, w in enumerate(_TENS) if w})
_WORD_VALUES.update({"zero": 0, "fourty": 40, "ninty": 90})
_SCALES = {"thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000,
           "crore": 10_000_000, "crores": 10_000_000}


def words_to_int(text: str | None) -> int | None:
    """Parse 'Rupees One Lakh Twenty Three Thousand ... Only' -> 123000.
    Anything after 'paise' is ignored. Returns None if no number words found."""
    if not text:
        return None
    t = text.lower().replace("-", " ").replace(",", " ")
    t = t.split("paise")[0].split("paisa")[0]
    tokens = re.findall(r"[a-z]+", t)
    total, current, seen = 0, 0, False
    for tok in tokens:
        if tok in _WORD_VALUES:
            current += _WORD_VALUES[tok]
            seen = True
        elif tok == "hundred":
            current = (current or 1) * 100
            seen = True
        elif tok in _SCALES:
            total += (current or 1) * _SCALES[tok]
            current = 0
            seen = True
        elif tok in {"and", "rupees", "rupee", "rs", "inr", "only", "indian", "amount",
                     "chargeable", "in", "words", "total"}:
            continue
        else:
            # unknown word inside the number phrase -> unreliable
            if seen:
                return None
    return total + current if seen else None


# ------------------------------------------------------------- normalisation
def norm_text(v) -> str | None:
    if v is None:
        return None
    s = re.sub(r"\s+", " ", str(v)).strip()
    return s.upper() or None


def norm_id(v) -> str | None:
    if v is None:
        return None
    s = re.sub(r"\s+", "", str(v)).upper()
    s = re.sub(r"^(NO\.?|NO:|#)", "", s)
    return s or None


def norm_digits(v) -> str | None:
    """Digits-only identifiers (e-way bill no., HSN). Separators are removed,
    but letters are NOT silently dropped: '6B474' stays '6B474' so that the
    format check rejects it instead of hiding a misread."""
    if v is None:
        return None
    s = re.sub(r"[\s\-./]", "", str(v)).upper()
    return s or None


def norm_alnum(v) -> str | None:
    if v is None:
        return None
    s = re.sub(r"[^0-9A-Za-z]", "", str(v)).upper()
    return s or None


def norm_amount(v) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    s = str(v).strip()
    neg = s.startswith("-") or s.startswith("(")
    s = re.sub(r"(?i)\b(rs|inr|km|kms|kg|kgs|nos|pcs)\b\.?|₹|/-|%", "", s)
    s = s.replace(",", "").replace(" ", "").strip("()-+")
    # any other stray character means a misread, not a number: refuse to guess
    if not re.fullmatch(r"\d+(\.\d+)?", s):
        return None
    val = round(float(s), 2)
    return -val if neg else val


def norm_int(v) -> int | None:
    a = norm_amount(v)
    return None if a is None else int(round(a))


_DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y-%m-%d", "%d/%m/%y", "%d-%m-%y",
                 "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y", "%b %d, %Y", "%d %b, %Y"]


def parse_date(v) -> date | None:
    if v is None:
        return None
    if isinstance(v, date):
        return v
    s = str(v).strip()
    # drop a trailing time component e.g. "23/12/2026 10:15 AM"
    s = re.split(r"\s+\d{1,2}:\d{2}", s)[0].strip().rstrip(",")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def norm_date(v) -> str | None:
    d = parse_date(v)
    return d.isoformat() if d else None


def norm_statecode(v) -> str | None:
    if v is None:
        return None
    m = re.search(r"\b(\d{1,2})\b", str(v))
    if m:
        return m.group(1).zfill(2)
    # a state name was given instead of a code
    s = str(v).strip().lower()
    for code, name in STATE_CODES.items():
        if name.lower() == s:
            return code
    return None


def vehicle_format_ok(v: str | None) -> bool:
    return bool(v) and bool(VEHICLE_RE.match(v) or VEHICLE_BH_RE.match(v))


def ewb_validity_days(distance_km: int) -> int:
    return max(1, math.ceil(distance_km / EWB_KM_PER_DAY))


def ewb_valid_until(ewb_date: date, distance_km: int) -> date:
    return ewb_date + timedelta(days=ewb_validity_days(distance_km))
