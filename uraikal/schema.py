"""Field schema for the three documents that travel with every GST consignment:
the tax invoice, the e-way bill and the lorry receipt (LR / bilty)."""
from __future__ import annotations

from . import gst

DOC_TYPES = ("invoice", "ewaybill", "lr")

DOC_TITLES = {
    "invoice": "GST tax invoice",
    "ewaybill": "e-way bill",
    "lr": "lorry receipt (consignment note / bilty)",
}

# field -> (label shown to the model, value type)
FIELDS: dict[str, dict[str, tuple[str, str]]] = {
    "invoice": {
        "invoice_no": ("invoice number", "id"),
        "invoice_date": ("invoice date", "date"),
        "supplier_name": ("supplier (seller) name", "text"),
        "supplier_gstin": ("supplier GSTIN", "gstin"),
        "buyer_name": ("buyer (bill to) name", "text"),
        "buyer_gstin": ("buyer GSTIN", "gstin"),
        "place_of_supply": ("place of supply state code (2 digits)", "statecode"),
        "taxable_total": ("total taxable value", "amount"),
        "cgst": ("total CGST amount", "amount"),
        "sgst": ("total SGST amount", "amount"),
        "igst": ("total IGST amount", "amount"),
        "grand_total": ("grand total (invoice total)", "amount"),
        "amount_in_words": ("amount in words", "words"),
        "items": ("line items table", "items"),
    },
    "ewaybill": {
        "ewb_no": ("e-way bill number", "ewb"),
        "ewb_date": ("e-way bill generated date", "date"),
        "valid_until": ("valid upto date", "date"),
        "distance_km": ("approximate distance in km", "int"),
        "from_gstin": ("GSTIN of supplier", "gstin"),
        "to_gstin": ("GSTIN of recipient", "gstin"),
        "doc_no": ("document (invoice) number", "id"),
        "doc_date": ("document (invoice) date", "date"),
        "hsn": ("HSN code", "hsn"),
        "total_value": ("total invoice value", "amount"),
        "vehicle_no": ("vehicle number", "vehicle"),
        "transporter_name": ("transporter name", "text"),
    },
    "lr": {
        "lr_no": ("LR / consignment note number", "id"),
        "lr_date": ("LR date", "date"),
        "consignor_name": ("consignor name", "text"),
        "consignee_name": ("consignee name", "text"),
        "from_city": ("from (origin) city", "text"),
        "to_city": ("to (destination) city", "text"),
        "vehicle_no": ("lorry / vehicle number", "vehicle"),
        "packages": ("number of packages", "int"),
        "invoice_no": ("invoice number referenced", "id"),
        "ewb_no": ("e-way bill number referenced", "ewb"),
    },
}

ITEM_FIELDS: dict[str, str] = {
    "description": "text", "hsn": "hsn", "qty": "amount", "unit": "text",
    "rate": "amount", "gst_rate": "amount", "amount": "amount",
}


def normalise(vtype: str, value):
    if vtype == "items":
        return normalise_items(value)
    fn = {
        "id": gst.norm_id, "date": gst.norm_date, "text": gst.norm_text,
        "gstin": gst.norm_alnum, "statecode": gst.norm_statecode, "amount": gst.norm_amount,
        "words": gst.norm_text, "ewb": gst.norm_digits, "int": gst.norm_int,
        "hsn": gst.norm_digits, "vehicle": gst.norm_alnum,
    }[vtype]
    return fn(value)


def normalise_items(value):
    if not isinstance(value, list):
        return None
    out = []
    for row in value:
        if not isinstance(row, dict):
            continue
        out.append({k: normalise(t, row.get(k)) for k, t in ITEM_FIELDS.items()})
    return out or None


def normalise_doc(doc_type: str, raw: dict | None) -> dict:
    raw = raw or {}
    return {f: normalise(t, raw.get(f)) for f, (_, t) in FIELDS[doc_type].items()}


def format_ok(vtype: str, v) -> bool:
    """Is a (normalised) value even shaped like a valid value of its type?"""
    if v is None:
        return False
    if vtype == "gstin":
        return gst.gstin_format_ok(v)
    if vtype == "vehicle":
        return gst.vehicle_format_ok(v)
    if vtype == "ewb":
        return bool(gst.EWB_RE.match(v))
    if vtype == "hsn":
        return bool(gst.HSN_RE.match(v))
    if vtype == "statecode":
        return v in gst.STATE_CODES
    if vtype == "items":
        return isinstance(v, list) and all(
            r.get("qty") is not None and r.get("rate") is not None and r.get("amount") is not None
            for r in v)
    return True


def suspicious(vtype: str, v) -> bool:
    """Shaped right but semantically doubtful -> worth a targeted re-read even
    when two reads agree (e.g. a GSTIN whose checksum fails)."""
    if vtype == "gstin" and v is not None:
        return not gst.gstin_valid(v)
    return False


def values_equal(vtype: str, a, b) -> bool:
    if a is None or b is None:
        return False
    if vtype == "amount":
        return abs(a - b) < 0.011
    if vtype == "items":
        if len(a) != len(b):
            return False
        for ra, rb in zip(a, b):
            for k, t in ITEM_FIELDS.items():
                if t == "text":
                    continue  # descriptions are not used by any check
                if not values_equal(t, ra.get(k), rb.get(k)):
                    return False
        return True
    return a == b
