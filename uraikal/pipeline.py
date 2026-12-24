"""Uraikal's verification pipeline.

For each of the three documents:
  Read A  - schema-guided key-value extraction (Patram key-value extraction)
  Read B  - an independent, differently-worded verbatim transcription of the
            same fields in a different key order (Patram OCR 3.0 style)
  Read C  - only for fields where A and B disagree, or where the value looks
            wrong (e.g. GSTIN checksum fails): a targeted single-field question
            that allows Patram to abstain ("UNREADABLE")

A field is TRUSTED only when two independent reads agree on a well-formed
value, or when arithmetic on the page corroborates it (line items that add up
to the printed totals; amount in words that equals the figures).

The rule engine then runs on trusted fields only. Decision gate:
  DISCREPANCY - some check fails using trusted values only (safe to stop the truck)
  CLEAR       - every check passes using trusted values only (safe to let it go)
  REVIEW      - anything else: a human must look. Never a silent guess.

Modes (for ablation):
  baseline - Read A only, every value trusted, unevaluable checks skipped
  dual     - A + B agreement, no tie-break, no corroboration
  vote     - A + B, then plain 2-of-3 majority with C on disagreement
  full     - Uraikal: A + B, then C and D (a spelled-out read) with a 3-of-4
             super-majority on disagreement, unanimity for values that fail
             their own validation, arithmetic corroboration, the GSTIN
             cross-document rule, and confirm-before-accuse verification
  full_noverify - full without the confirm-before-accuse step (ablation)
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from . import gst
from .checks import CRITICAL_FIELDS, FAIL, PASS, UNKNOWN, run_checks
from .schema import (DOC_TITLES, DOC_TYPES, FIELDS, ITEM_FIELDS, format_ok, normalise,
                     normalise_doc, suspicious, values_equal)

MODES = ("baseline", "dual", "vote", "full_noverify", "full")
FULL = ("full", "full_noverify")

CRITICAL = {d: [f for (dd, f) in CRITICAL_FIELDS if dd == d] for d in DOC_TYPES}

# ------------------------------------------------------------------ prompts
_TYPE_HINT = {
    "id": "string, exactly as printed", "date": "DD/MM/YYYY", "text": "string",
    "gstin": "15-character GSTIN, exactly as printed", "statecode": "2-digit state code",
    "amount": "number, no commas or currency symbol", "words": "string, exactly as printed",
    "ewb": "12-digit number as a string, no spaces", "int": "integer",
    "hsn": "HSN digits as a string", "vehicle": "string, no spaces",
}


def _schema_lines(doc_type: str, keys: list[str]) -> str:
    lines = []
    for k in keys:
        label, t = FIELDS[doc_type][k]
        if t == "items":
            item = ", ".join(f'"{ik}"' for ik in ITEM_FIELDS)
            lines.append(f'  "items": list of every row of the {label}, each with keys {item} '
                         f'(qty, rate, gst_rate, amount as numbers)')
        else:
            lines.append(f'  "{k}": {label} ({_TYPE_HINT[t]})')
    return "\n".join(lines)


def prompt_a(doc_type: str) -> tuple[str, list[str]]:
    keys = list(FIELDS[doc_type])
    p = (f"Extract the following fields from this {DOC_TITLES[doc_type]} and return them as one JSON "
         f"object with exactly these keys:\n{_schema_lines(doc_type, keys)}\n"
         "Copy identifiers exactly as printed. Write dates as DD/MM/YYYY and amounts as plain numbers. "
         "If a field is not on the page or cannot be read with certainty, use null. Return only the JSON.")
    return p, keys


def prompt_b(doc_type: str) -> tuple[str, list[str]]:
    keys = list(reversed(CRITICAL[doc_type]))
    p = (f"You are checking a {DOC_TITLES[doc_type]} at a checkpost. Read the page carefully, character by "
         "character, and transcribe these values exactly as they appear. Do not correct, complete or guess "
         "anything; if a value is hidden, smudged or ambiguous, write null for it.\n"
         f"Return a JSON object with these keys:\n{_schema_lines(doc_type, keys)}\nReturn only the JSON.")
    return p, keys


def prompt_c(doc_type: str, f: str) -> str:
    label, t = FIELDS[doc_type][f]
    return (f"Look only at the {label} on this {DOC_TITLES[doc_type]}. What exactly is printed there? "
            f"Answer with the value only ({_TYPE_HINT.get(t, 'as printed')}). If it is not printed, or any "
            "character is not clearly legible, answer exactly: UNREADABLE")


NO_SPELL = {"words", "text", "items"}  # long values: spelling them out is not useful


def prompt_d(doc_type: str, f: str) -> str:
    label, _ = FIELDS[doc_type][f]
    return (f"Find the {label} on this {DOC_TITLES[doc_type]} and spell it out one character at a time, "
            "separated by spaces (for example: M H 1 2 A B 3 4 5 6). Copy only what is printed. If any "
            "character is not clearly legible, answer exactly: UNREADABLE")


def parse_spelled(text: str, vtype: str):
    if text is None:
        return None
    t = text.strip().strip("`").strip().rstrip(".")
    if not t or _ABSTAIN_RE.search(t):
        return None
    if re.fullmatch(r"(\S\s+)+\S", t):  # "M H 1 2 A B" -> "MH12AB"
        t = re.sub(r"\s+", "", t)
    return parse_single(t, vtype)


def _display(value) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        y, m, d = value.split("-")
        return f"{d}/{m}/{y}"
    return str(value)


def prompt_v(doc_type: str, f: str, value) -> str:
    label, _ = FIELDS[doc_type][f]
    return (f'On this {DOC_TITLES[doc_type]}, the {label} was read as "{_display(value)}". Compare that with '
            "what is printed on the page, character by character. If it matches exactly, answer YES. If it "
            "does not match, answer with the value exactly as printed. If you cannot tell, answer UNREADABLE.")


def _hamming1(a: str, b: str) -> bool:
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def _checksum_cross_rule(all_dec: dict) -> None:
    """A GSTIN appears on both the invoice and the e-way bill. If one copy fails
    its checksum while the other copy is valid and one character away, the
    failure is far more likely a misread than a fake GSTIN: do not trust it."""
    for (d1, f1), (d2, f2) in ((("invoice", "supplier_gstin"), ("ewaybill", "from_gstin")),
                               (("invoice", "buyer_gstin"), ("ewaybill", "to_gstin"))):
        x, y = all_dec[d1][f1], all_dec[d2][f2]
        for bad, good in ((x, y), (y, x)):
            if (bad.value and good.value and not gst.gstin_valid(bad.value) and gst.gstin_valid(good.value)
                    and _hamming1(bad.value, good.value)):
                bad.trusted, bad.how = False, "checksum_conflict"


# ------------------------------------------------------------ parsing
def parse_json_obj(text: str) -> dict | None:
    if not text:
        return None
    t = re.sub(r"```(?:json)?", "", text)
    start = t.find("{")
    if start < 0:
        return None
    depth, in_str, esc, end = 0, False, False, None
    for i in range(start, len(t)):
        ch = t[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    blob = t[start:end] if end else t[start:]
    for attempt in range(3):
        try:
            obj = json.loads(blob)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            if attempt == 0:
                blob = re.sub(r",\s*([}\]])", r"\1", blob)
                blob = re.sub(r"\bNone\b", "null", blob)
                blob = re.sub(r"\bTrue\b", "true", re.sub(r"\bFalse\b", "false", blob))
            elif attempt == 1:
                blob = blob.replace("'", '"')
    return None


_ABSTAIN_RE = re.compile(r"unreadable|not (clearly )?(legible|visible|printed|present)|i don.?t know|"
                         r"cannot be read|can't read|unclear|^null$|^none$|^n/?a$", re.I)


def parse_single(text: str, vtype: str):
    if text is None:
        return None
    t = text.strip().strip("`").strip()
    if vtype != "words" and len(t) > 30:  # "The vehicle number is MH12AB1234"
        t = re.sub(r"^(the\s+)?[\w\s/()]{0,40}?\s*(is|:)\s+", "", t, flags=re.I)
    t = t.strip().strip('"').strip("'").rstrip(".")
    if not t or _ABSTAIN_RE.search(t):
        return None
    return normalise(vtype, t)


# ------------------------------------------------------------ results
@dataclass
class FieldDecision:
    value: object
    trusted: bool
    how: str  # agree | vote | corroborated | single | conflict | abstain | invalid
    reads: dict = field(default_factory=dict)


@dataclass
class CaseResult:
    verdict: str
    failing: list[str]
    unknown: list[str]
    checks: list[dict]
    fields: dict
    calls: int = 0
    mode: str = "full"

    def to_json(self):
        return asdict(self)


# ------------------------------------------------------------ pipeline
class Uraikal:
    def __init__(self, backend):
        self.backend = backend

    # --- raw reads (memoised per instance so modes can share calls)
    def _ask(self, image, prompt, meta):
        self.calls += 1
        return self.backend.ask(str(image), prompt, meta)

    def read_a(self, doc_type, image):
        p, keys = prompt_a(doc_type)
        raw = parse_json_obj(self._ask(image, p, {"doc_type": doc_type, "mode": "A", "keys": keys}))
        return normalise_doc(doc_type, raw)

    def read_b(self, doc_type, image):
        p, keys = prompt_b(doc_type)
        raw = parse_json_obj(self._ask(image, p, {"doc_type": doc_type, "mode": "B", "keys": keys}))
        return normalise_doc(doc_type, raw)

    def read_c(self, doc_type, image, f):
        t = FIELDS[doc_type][f][1]
        txt = self._ask(image, prompt_c(doc_type, f), {"doc_type": doc_type, "mode": "C", "field": f})
        return parse_single(txt, t)

    def read_d(self, doc_type, image, f):
        t = FIELDS[doc_type][f][1]
        txt = self._ask(image, prompt_d(doc_type, f), {"doc_type": doc_type, "mode": "D", "field": f})
        return parse_spelled(txt, t)

    def verify(self, doc_type, image, f, value) -> bool:
        t = FIELDS[doc_type][f][1]
        txt = self._ask(image, prompt_v(doc_type, f, value),
                        {"doc_type": doc_type, "mode": "V", "field": f, "value": value})
        if txt is None:
            return False
        if re.match(r"^\s*\W*yes\b", txt, re.I):
            return True
        return values_equal(t, parse_single(txt, t), value)

    # --- per-field trust decision
    def _decide_field(self, doc_type, image, f, a, b, mode) -> FieldDecision:
        t = FIELDS[doc_type][f][1]
        va, vb = a.get(f), b.get(f)
        reads = {"A": va, "B": vb}
        if mode == "baseline":
            return FieldDecision(va, va is not None, "single", reads)
        agree = values_equal(t, va, vb)
        if mode == "dual":
            if agree and format_ok(t, va):
                return FieldDecision(va, True, "agree", reads)
            return FieldDecision(va if va is not None else vb, False,
                                 "abstain" if va is None and vb is None else "conflict", reads)
        # full
        if agree and format_ok(t, va) and not suspicious(t, va):
            return FieldDecision(va, True, "agree", reads)
        if t == "items":
            # items are not re-asked one by one; arithmetic corroboration happens later
            return FieldDecision(va if va is not None else vb, False, "conflict", reads)
        vc = self.read_c(doc_type, image, f)
        reads["C"] = vc
        if mode == "vote":
            cands = [v for v in (va, vb, vc) if v is not None]
            for cand in cands:
                if sum(values_equal(t, cand, o) for o in cands) >= 2 and format_ok(t, cand):
                    return FieldDecision(cand, True, "vote", reads)
            return FieldDecision(cands[0] if cands else None, False, "conflict" if cands else "abstain", reads)

        # full (Uraikal) rules
        if va is not None and values_equal(t, va, vb) and values_equal(t, va, vc) and format_ok(t, va):
            # unanimous: trusted even if it fails validation - then it was really printed that way
            return FieldDecision(va, True, "unanimous", reads)
        if values_equal(t, va, vb):
            # A and B agreed on a doubtful value but the targeted read did not: do not guess
            return FieldDecision(va, False, "conflict", reads)
        need = 2
        if t not in NO_SPELL:
            reads["D"] = self.read_d(doc_type, image, f)
            need = 3
        cands = [v for v in reads.values() if v is not None]
        if not cands:
            return FieldDecision(None, False, "abstain", reads)
        for cand in cands:
            votes = sum(values_equal(t, cand, o) for o in cands)
            if votes >= need and format_ok(t, cand) and not suspicious(t, cand):
                return FieldDecision(cand, True, "supermajority", reads)
        best = next((c for c in cands if format_ok(t, c)), cands[0])
        return FieldDecision(best, False, "conflict", reads)

    def _corroborate_invoice(self, dec: dict, a: dict, b: dict):
        """Use the redundancy printed on an invoice as an error-correcting code:
        line items x rates must add up to the totals, and the amount in words
        must equal the grand total."""
        # grand total <-> amount in words
        g, w = dec["grand_total"], dec["amount_in_words"]
        if not g.trusted:
            for src in (a, b):
                n = gst.words_to_int(src.get("amount_in_words"))
                for cand in (g.value, a.get("grand_total"), b.get("grand_total")):
                    if n is not None and cand is not None and abs(n - cand) < 1:
                        dec["grand_total"] = FieldDecision(cand, True, "corroborated", g.reads)
                        dec["amount_in_words"] = FieldDecision(src.get("amount_in_words"), True,
                                                               "corroborated", w.reads)
                        break
                if dec["grand_total"].trusted:
                    break
        # line items <-> trusted totals
        it = dec["items"]
        totals = ["taxable_total", "cgst", "sgst", "igst", "grand_total"]
        if not it.trusted and all(dec[k].trusted for k in totals):
            taxable = dec["taxable_total"].value
            tax = dec["cgst"].value + dec["sgst"].value + dec["igst"].value
            ia, ib = a.get("items"), b.get("items")
            for cand, other in ((ia, ib), (ib, ia)):
                if not format_ok("items", cand) or not isinstance(other, list) or len(other) != len(cand):
                    continue
                # arithmetic proves the numbers, not the HSN codes: those must still agree
                if any(r.get("hsn") is None or r.get("hsn") != o.get("hsn") for r, o in zip(cand, other)):
                    continue
                lines_ok = all(abs(r["qty"] * r["rate"] - r["amount"]) <= 1 for r in cand)
                s = sum(r["amount"] for r in cand)
                etax = sum(r["amount"] * (r.get("gst_rate") or 0) / 100 for r in cand)
                if lines_ok and abs(s - taxable) <= 1 and abs(etax - tax) <= 1:
                    dec["items"] = FieldDecision(cand, True, "corroborated", it.reads)
                    break

    # --- whole case
    def analyse(self, images: dict, mode: str = "full", _reads: dict | None = None) -> CaseResult:
        """images: {"invoice": path, "ewaybill": path, "lr": path}.
        _reads lets several modes share the same A/B reads."""
        self.calls = 0
        reads = _reads if _reads is not None else {}
        all_dec: dict[str, dict[str, FieldDecision]] = {}
        for d in DOC_TYPES:
            img = images[d]
            if ("A", d) not in reads:
                reads[("A", d)] = self.read_a(d, img)
            a = reads[("A", d)]
            b = None
            if mode != "baseline":
                if ("B", d) not in reads:
                    reads[("B", d)] = self.read_b(d, img)
                b = reads[("B", d)]
            dec = {}
            for f in FIELDS[d]:
                if f in CRITICAL[d]:
                    dec[f] = self._decide_field(d, img, f, a, b or {}, mode)
                else:
                    dec[f] = FieldDecision(a.get(f), a.get(f) is not None, "single", {"A": a.get(f)})
            if d == "invoice" and mode in FULL:
                self._corroborate_invoice(dec, a, b or {})
            all_dec[d] = dec

        if mode in FULL:
            _checksum_cross_rule(all_dec)
        values = {d: {f: x.value for f, x in dec.items()} for d, dec in all_dec.items()}
        trusted = {(d, f): x.trusted for d, dec in all_dec.items() for f, x in dec.items()}
        results = run_checks(values, trusted)
        if mode == "full":
            # confirm before accusing: every value behind a failing check is verified
            # against the page once more; any doubt turns the check into UNKNOWN
            to_verify = {n for r in results if r.status == FAIL for n in r.fields
                         if FIELDS[n[0]][n[1]][1] not in NO_SPELL}
            changed = False
            for d, f in sorted(to_verify):
                x = all_dec[d][f]
                ok = self.verify(d, images[d], f, x.value)
                x.reads["V"] = "confirmed" if ok else "disputed"
                if not ok:
                    x.trusted, x.how, changed = False, "disputed", True
            if changed:
                trusted = {(d, f): x.trusted for d, dec in all_dec.items() for f, x in dec.items()}
                results = run_checks(values, trusted)
        fields_out = {d: {f: asdict(x) for f, x in dec.items()} for d, dec in all_dec.items()}
        fails = [r.id for r in results if r.status == FAIL]
        unknown = [r.id for r in results if r.status == UNKNOWN]
        if mode == "baseline":
            verdict = "DISCREPANCY" if fails else "CLEAR"  # unknown checks silently skipped
        elif fails:
            verdict = "DISCREPANCY"
        elif unknown:
            verdict = "REVIEW"
        else:
            verdict = "CLEAR"
        n_c = sum(sum(k in fd["reads"] for k in "CDV") for doc in fields_out.values() for fd in doc.values())
        calls = len(DOC_TYPES) * (1 if mode == "baseline" else 2) + n_c
        return CaseResult(verdict, fails, unknown, [asdict(r) for r in results], fields_out,
                          calls=calls, mode=mode)


def analyse_all_modes(backend, images: dict, modes=MODES) -> dict[str, CaseResult]:
    """Run several modes on one case, sharing reads so A and B are asked once."""
    n = Uraikal(backend)
    reads: dict = {}
    out = {}
    for m in modes:
        out[m] = n.analyse(images, m, _reads=reads)
    return out


__all__ = ["Uraikal", "CaseResult", "MODES", "analyse_all_modes", "PASS", "FAIL", "UNKNOWN"]
