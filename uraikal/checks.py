"""The rule engine: intra-document validity checks and cross-document
consistency checks for a consignment (invoice + e-way bill + LR).

Every check declares the fields it needs. If any of those fields is missing
or not trusted, the check returns UNKNOWN instead of guessing — this is the
mechanism that turns "the model might have misread" into "a human must look"
rather than into a silent wrong answer."""
from __future__ import annotations

from dataclasses import dataclass, field
from . import gst

PASS, FAIL, UNKNOWN = "pass", "fail", "unknown"

AMOUNT_TOL = 1.0  # rupees


class _Unknown(Exception):
    pass


@dataclass
class CheckResult:
    id: str
    status: str
    title: str
    fields: list[tuple[str, str]]
    detail: str = ""


@dataclass
class Check:
    id: str
    title: str
    needs: list[tuple[str, str]]
    fn: callable = field(repr=False)


class _View:
    """Read access to fields; raises _Unknown for missing/untrusted values."""

    def __init__(self, docs: dict, trusted: dict | None):
        self.docs = docs
        self.trusted = trusted

    def __call__(self, doc: str, f: str):
        v = (self.docs.get(doc) or {}).get(f)
        if v is None:
            raise _Unknown(f"{doc}.{f} missing")
        if self.trusted is not None and not self.trusted.get((doc, f), False):
            raise _Unknown(f"{doc}.{f} not trusted")
        return v


def _same(a, b, what):
    return (a == b), f"{what}: {a!r} vs {b!r}"


# ------------------------------------------------------------------ checks
def _gstin_valid(doc, f):
    def fn(g):
        v = g(doc, f)
        return gst.gstin_valid(v), f"{doc}.{f}={v} checksum/format"
    return fn


def _tax_type(g):
    sup_state = g("invoice", "supplier_gstin")[:2]
    pos = g("invoice", "place_of_supply")
    cgst, sgst, igst = g("invoice", "cgst"), g("invoice", "sgst"), g("invoice", "igst")
    if sup_state == pos:
        ok = igst < 0.01 and cgst > 0 and abs(cgst - sgst) < 0.011
        return ok, f"intra-state ({sup_state}->{pos}) needs CGST+SGST, got C{cgst}/S{sgst}/I{igst}"
    ok = igst > 0 and cgst < 0.01 and sgst < 0.01
    return ok, f"inter-state ({sup_state}->{pos}) needs IGST, got C{cgst}/S{sgst}/I{igst}"


def _arithmetic(g):
    items = g("invoice", "items")
    taxable = g("invoice", "taxable_total")
    tax = g("invoice", "cgst") + g("invoice", "sgst") + g("invoice", "igst")
    grand = g("invoice", "grand_total")
    problems = []
    exp_tax = 0.0
    line_sum = 0.0
    for i, r in enumerate(items, 1):
        if r.get("qty") is None or r.get("rate") is None or r.get("amount") is None:
            raise _Unknown("incomplete item row")
        if abs(r["qty"] * r["rate"] - r["amount"]) > AMOUNT_TOL:
            problems.append(f"line {i}: {r['qty']}x{r['rate']}!={r['amount']}")
        line_sum += r["amount"]
        exp_tax += r["amount"] * (r.get("gst_rate") or 0) / 100
    if abs(line_sum - taxable) > AMOUNT_TOL:
        problems.append(f"lines sum {line_sum:.2f} != taxable {taxable}")
    if abs(exp_tax - tax) > AMOUNT_TOL:
        problems.append(f"tax {tax:.2f} != expected {exp_tax:.2f}")
    if abs(taxable + tax - grand) > AMOUNT_TOL:
        problems.append(f"taxable+tax {taxable + tax:.2f} != grand total {grand}")
    return not problems, "; ".join(problems) or "all totals add up"


def _words(g):
    words = g("invoice", "amount_in_words")
    grand = g("invoice", "grand_total")
    n = gst.words_to_int(words)
    if n is None:
        raise _Unknown("amount in words not parseable")
    return abs(n - grand) < 1.0, f"words say {n}, figures say {grand}"


def _ewb_no_format(g):
    v = g("ewaybill", "ewb_no")
    return bool(gst.EWB_RE.match(v)), f"ewb_no={v}"


def _vehicle_format(doc):
    def fn(g):
        v = g(doc, "vehicle_no")
        return gst.vehicle_format_ok(v), f"{doc}.vehicle_no={v}"
    return fn


def _validity_rule(g):
    d0 = gst.parse_date(g("ewaybill", "ewb_date"))
    until = gst.parse_date(g("ewaybill", "valid_until"))
    km = g("ewaybill", "distance_km")
    exp = gst.ewb_valid_until(d0, km)
    return until == exp, f"{km} km from {d0} allows validity to {exp}, printed {until}"


def _in_transit_validity(g):
    lr_date = gst.parse_date(g("lr", "lr_date"))
    d0 = gst.parse_date(g("ewaybill", "ewb_date"))
    until = gst.parse_date(g("ewaybill", "valid_until"))
    ok = d0 <= lr_date <= until
    return ok, f"goods booked {lr_date}, e-way bill valid {d0}..{until}"


def _x_invoice_no(g):
    a, b, c = g("invoice", "invoice_no"), g("ewaybill", "doc_no"), g("lr", "invoice_no")
    return a == b == c, f"invoice {a} / e-way bill {b} / LR {c}"


def _x_hsn(g):
    hsns = {r.get("hsn") for r in g("invoice", "items")}
    e = g("ewaybill", "hsn")
    return e in hsns, f"e-way bill HSN {e} vs invoice HSNs {sorted(h for h in hsns if h)}"


def _x_value(g):
    a, b = g("invoice", "grand_total"), g("ewaybill", "total_value")
    return abs(a - b) <= AMOUNT_TOL, f"invoice total {a} vs e-way bill value {b}"


CHECKS: list[Check] = [
    Check("INV_SUPPLIER_GSTIN_VALID", "Supplier GSTIN is valid (invoice)",
          [("invoice", "supplier_gstin")], _gstin_valid("invoice", "supplier_gstin")),
    Check("INV_BUYER_GSTIN_VALID", "Buyer GSTIN is valid (invoice)",
          [("invoice", "buyer_gstin")], _gstin_valid("invoice", "buyer_gstin")),
    Check("EWB_FROM_GSTIN_VALID", "Supplier GSTIN is valid (e-way bill)",
          [("ewaybill", "from_gstin")], _gstin_valid("ewaybill", "from_gstin")),
    Check("EWB_TO_GSTIN_VALID", "Recipient GSTIN is valid (e-way bill)",
          [("ewaybill", "to_gstin")], _gstin_valid("ewaybill", "to_gstin")),
    Check("INV_TAX_TYPE", "Correct tax type (CGST+SGST vs IGST) for place of supply",
          [("invoice", "supplier_gstin"), ("invoice", "place_of_supply"), ("invoice", "cgst"),
           ("invoice", "sgst"), ("invoice", "igst")], _tax_type),
    Check("INV_ARITHMETIC", "Invoice lines, taxes and grand total add up",
          [("invoice", "items"), ("invoice", "taxable_total"), ("invoice", "cgst"),
           ("invoice", "sgst"), ("invoice", "igst"), ("invoice", "grand_total")], _arithmetic),
    Check("INV_WORDS", "Amount in words matches amount in figures",
          [("invoice", "amount_in_words"), ("invoice", "grand_total")], _words),
    Check("EWB_NUMBER_FORMAT", "E-way bill number is 12 digits",
          [("ewaybill", "ewb_no")], _ewb_no_format),
    Check("EWB_VEHICLE_FORMAT", "Vehicle number format (e-way bill)",
          [("ewaybill", "vehicle_no")], _vehicle_format("ewaybill")),
    Check("LR_VEHICLE_FORMAT", "Vehicle number format (LR)",
          [("lr", "vehicle_no")], _vehicle_format("lr")),
    Check("EWB_VALIDITY_RULE", "E-way bill validity matches distance (1 day / 200 km)",
          [("ewaybill", "ewb_date"), ("ewaybill", "valid_until"), ("ewaybill", "distance_km")],
          _validity_rule),
    Check("X_IN_TRANSIT_VALIDITY", "Goods booked while the e-way bill was valid",
          [("lr", "lr_date"), ("ewaybill", "ewb_date"), ("ewaybill", "valid_until")],
          _in_transit_validity),
    Check("X_INVOICE_NO", "Invoice number same on all three documents",
          [("invoice", "invoice_no"), ("ewaybill", "doc_no"), ("lr", "invoice_no")], _x_invoice_no),
    Check("X_INVOICE_DATE", "Invoice date same on invoice and e-way bill",
          [("invoice", "invoice_date"), ("ewaybill", "doc_date")],
          lambda g: _same(g("invoice", "invoice_date"), g("ewaybill", "doc_date"), "date")),
    Check("X_SUPPLIER_GSTIN", "Supplier GSTIN same on invoice and e-way bill",
          [("invoice", "supplier_gstin"), ("ewaybill", "from_gstin")],
          lambda g: _same(g("invoice", "supplier_gstin"), g("ewaybill", "from_gstin"), "supplier")),
    Check("X_BUYER_GSTIN", "Buyer GSTIN same on invoice and e-way bill",
          [("invoice", "buyer_gstin"), ("ewaybill", "to_gstin")],
          lambda g: _same(g("invoice", "buyer_gstin"), g("ewaybill", "to_gstin"), "buyer")),
    Check("X_VALUE", "Invoice total equals e-way bill value",
          [("invoice", "grand_total"), ("ewaybill", "total_value")], _x_value),
    Check("X_HSN", "E-way bill HSN appears on the invoice",
          [("invoice", "items"), ("ewaybill", "hsn")], _x_hsn),
    Check("X_VEHICLE", "Vehicle number same on e-way bill and LR",
          [("ewaybill", "vehicle_no"), ("lr", "vehicle_no")],
          lambda g: _same(g("ewaybill", "vehicle_no"), g("lr", "vehicle_no"), "vehicle")),
    Check("X_EWB_NO", "E-way bill number quoted on LR matches",
          [("ewaybill", "ewb_no"), ("lr", "ewb_no")],
          lambda g: _same(g("ewaybill", "ewb_no"), g("lr", "ewb_no"), "e-way bill no")),
]

CHECK_IDS = [c.id for c in CHECKS]

# every (doc, field) that some check depends on: these are the fields Uraikal
# must read with verified confidence.
CRITICAL_FIELDS: list[tuple[str, str]] = sorted({n for c in CHECKS for n in c.needs})


def run_checks(docs: dict, trusted: dict | None = None) -> list[CheckResult]:
    """docs: {doc_type: {field: normalised value}}; trusted: {(doc, field): bool}
    or None to trust every non-missing value."""
    view = _View(docs, trusted)
    out = []
    for c in CHECKS:
        try:
            ok, detail = c.fn(view)
            status = PASS if ok else FAIL
        except _Unknown as e:
            status, detail = UNKNOWN, str(e)
        except (TypeError, ValueError, AttributeError, KeyError) as e:
            status, detail = UNKNOWN, f"could not evaluate: {e}"
        out.append(CheckResult(c.id, status, c.title, c.needs, detail))
    return out


def failing(results: list[CheckResult]) -> set[str]:
    return {r.id for r in results if r.status == FAIL}

