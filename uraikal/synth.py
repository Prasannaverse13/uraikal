"""Synthetic consignment generator.

Creates labelled test cases: for each consignment a GST tax invoice, an
e-way bill and a lorry receipt (LR / bilty), rendered as images with
phone-photo degradations, plus a ground-truth file with every printed value
and the discrepancies a checkpost officer should find.

All documents are fictitious (random names, valid-format but random GSTINs)
and carry a 'SYNTHETIC' footer. No real person's or company's data is used.

Usage:
    python -m uraikal.synth --out data/test --n 60 --seed 2026
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from . import gst
from .checks import failing, run_checks
from .schema import DOC_TYPES, normalise_doc

# ------------------------------------------------------------------ catalog
STATES = [
    ("Maharashtra", "27", "MH", [("Mumbai", "400001"), ("Pune", "411001"), ("Nagpur", "440001"), ("Nashik", "422001")]),
    ("Karnataka", "29", "KA", [("Bengaluru", "560001"), ("Mysuru", "570001"), ("Hubballi", "580020")]),
    ("Tamil Nadu", "33", "TN", [("Chennai", "600001"), ("Coimbatore", "641001"), ("Madurai", "625001")]),
    ("Gujarat", "24", "GJ", [("Ahmedabad", "380001"), ("Surat", "395003"), ("Rajkot", "360001")]),
    ("Delhi", "07", "DL", [("New Delhi", "110001")]),
    ("Uttar Pradesh", "09", "UP", [("Lucknow", "226001"), ("Kanpur", "208001"), ("Noida", "201301")]),
    ("Telangana", "36", "TG", [("Hyderabad", "500001"), ("Warangal", "506002")]),
    ("West Bengal", "19", "WB", [("Kolkata", "700001"), ("Howrah", "711101")]),
    ("Rajasthan", "08", "RJ", [("Jaipur", "302001"), ("Jodhpur", "342001")]),
    ("Punjab", "03", "PB", [("Ludhiana", "141001"), ("Amritsar", "143001")]),
    ("Kerala", "32", "KL", [("Kochi", "682001")]),
    ("Madhya Pradesh", "23", "MP", [("Indore", "452001"), ("Bhopal", "462001")]),
]

CATALOGUE = [
    ("Cotton Yarn 40s Combed", "52051210", "KGS", (240, 320), 5),
    ("TMT Steel Bar Fe-500 12mm", "72142090", "KGS", (52, 68), 18),
    ("Vitrified Floor Tiles 600x600", "69072100", "BOX", (520, 780), 18),
    ("Basmati Rice 25kg Bag", "10063020", "BAG", (1800, 2600), 5),
    ("PVC Pipe 110mm 6kgf", "39172390", "NOS", (380, 520), 18),
    ("Copper Winding Wire 1.2mm", "74081110", "KGS", (780, 920), 18),
    ("Portland Cement OPC 53", "25232930", "BAG", (330, 420), 18),
    ("CTC Tea Packaged", "09024020", "KGS", (260, 380), 5),
    ("LED Bulb 9W B22", "85395000", "NOS", (48, 85), 18),
    ("Handloom Cotton Saree", "52084290", "NOS", (700, 1400), 5),
    ("Engine Oil 15W-40 5L", "27101980", "NOS", (1100, 1600), 18),
    ("Two Wheeler Tyre 90/90-17", "40114010", "NOS", (1400, 1900), 18),
    ("Jaggery Powder 1kg", "17011310", "KGS", (55, 80), 5),
    ("Stainless Steel Utensil Set", "73239310", "SET", (650, 1200), 18),
]
QTY_RANGE = {"KGS": (100, 2500), "BAG": (20, 400), "NOS": (10, 500), "BOX": (20, 300), "SET": (10, 100)}

NAME_A = ["Shree", "Sai", "Ganesh", "Lakshmi", "Om", "Annapurna", "Kaveri", "Narmada", "Sahyadri",
          "Vindhya", "Deccan", "Ganga", "Himgiri", "Konark", "Meenakshi", "Navkar", "Suryodaya",
          "Trimurti", "Amrit", "Chandan", "Gomti", "Indrayani", "Malabar", "Tapti", "Vaigai"]
NAME_B = ["Textiles", "Steel", "Agro", "Traders", "Enterprises", "Industries", "Polymers",
          "Ceramics", "Foods", "Electricals", "Tyre House", "Cement Agencies", "Wires", "Lubricants"]
NAME_C = ["Pvt Ltd", "LLP", "& Co.", "Private Limited", "Trading Company", ""]
TRANSPORT_A = ["Sri Balaji", "Navbharat", "Ashirwad", "Jai Hind", "Shivam", "Kesari", "Mahalaxmi",
               "Royal Star", "Sangam", "Pavan Putra"]
TRANSPORT_B = ["Roadlines", "Transport Co.", "Logistics", "Freight Carriers", "Roadways"]
STREETS = ["MG Road", "Station Road", "Industrial Estate", "Market Yard", "GIDC Phase II",
           "Transport Nagar", "Ring Road", "Bazaar Peth", "MIDC Area", "Old Mandi"]

FAULTS = ["vehicle_mismatch", "value_mismatch", "invoice_no_mismatch", "gstin_mismatch",
          "date_mismatch", "hsn_mismatch", "expired_ewb", "validity_tamper", "tax_type_error",
          "arithmetic_error", "words_mismatch", "invalid_gstin", "ewb_ref_mismatch"]

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# ------------------------------------------------------------- formatting
def inr(x: float) -> str:
    """Indian digit grouping: 1234567.5 -> '12,34,567.50'."""
    neg = x < 0
    s = f"{abs(x):.2f}"
    whole, frac = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups + [tail])
    return ("-" if neg else "") + whole + "." + frac


def dmy(d: date) -> str:
    return d.strftime("%d/%m/%Y")


def qty_str(q: float) -> str:
    return f"{q:.0f}" if float(q).is_integer() else f"{q:.2f}"


# ------------------------------------------------------------ entities
def make_gstin(rng: random.Random, state_code: str, name: str, kind: str = "C") -> str:
    first = (name.strip()[:1] or "A").upper()
    if first not in LETTERS:
        first = "A"
    pan = "".join(rng.choice(LETTERS) for _ in range(3)) + kind + first
    pan += f"{rng.randint(0, 9999):04d}" + rng.choice(LETTERS)
    body = state_code + pan + rng.choice("123") + "Z"
    return body + gst.gstin_checksum(body)


def company_name(rng: random.Random) -> str:
    return " ".join(p for p in (rng.choice(NAME_A), rng.choice(NAME_B), rng.choice(NAME_C)) if p)


def vehicle_no(rng: random.Random, prefix: str) -> str:
    if rng.random() < 0.05:
        return f"{rng.randint(21, 26)}BH{rng.randint(1000, 9999)}{rng.choice(LETTERS)}{rng.choice(LETTERS)}"
    return f"{prefix}{rng.randint(1, 50):02d}{rng.choice(LETTERS)}{rng.choice(LETTERS)}{rng.randint(1000, 9999)}"


def mutate_digit(rng: random.Random, s: str, positions: list[int] | None = None) -> str:
    idx = [i for i, ch in enumerate(s) if ch.isdigit()]
    if positions is not None:
        idx = [i for i in idx if i in positions] or idx
    i = rng.choice(idx)
    new = rng.choice([d for d in "0123456789" if d != s[i]])
    return s[:i] + new + s[i + 1:]


# ------------------------------------------------------------ the case
def make_case(rng: random.Random, case_id: str, fault: str, difficulty: str) -> dict:
    sup_state = rng.choice(STATES)
    buy_state = sup_state if rng.random() < 0.45 else rng.choice([s for s in STATES if s is not sup_state])
    sup_city, sup_pin = rng.choice(sup_state[3])
    buy_city, buy_pin = rng.choice(buy_state[3])
    intra = sup_state[1] == buy_state[1]

    supplier = company_name(rng)
    buyer = company_name(rng)
    while buyer == supplier:
        buyer = company_name(rng)
    sup_gstin = make_gstin(rng, sup_state[1], supplier, rng.choice("CF"))
    buy_gstin = make_gstin(rng, buy_state[1], buyer, rng.choice("CFP"))
    transporter = f"{rng.choice(TRANSPORT_A)} {rng.choice(TRANSPORT_B)}"

    inv_date = date(2026, 10, 1) + timedelta(days=rng.randint(0, 80))
    prefix = "".join(w[0] for w in supplier.split()[:3]).upper().replace("&", "")
    style = rng.randint(0, 2)
    n = rng.randint(1, 4999)
    invoice_no = [f"{prefix}/26-27/{n:04d}", f"INV-2627-{n:05d}", f"{n}"][style]

    items = []
    for desc, hsn, unit, (lo, hi), rate_pct in rng.sample(CATALOGUE, rng.randint(1, 4)):
        q = rng.randint(*QTY_RANGE[unit])
        rate = rng.randint(lo, hi) + rng.choice([0, 0, 0.5])
        amount = round(q * rate, 2)
        items.append({"description": desc, "hsn": hsn, "qty": q, "unit": unit,
                      "rate": rate, "gst_rate": rate_pct, "amount": amount})
    taxable = round(sum(i["amount"] for i in items), 2)
    tax = round(sum(i["amount"] * i["gst_rate"] / 100 for i in items), 2)
    if intra:
        cgst = sgst = round(tax / 2, 2)
        igst = 0.0
    else:
        cgst = sgst = 0.0
        igst = tax
    exact = taxable + cgst + sgst + igst
    grand = float(int(exact + 0.5))
    round_off = round(grand - exact, 2)

    ewb_date = inv_date + timedelta(days=rng.choice([0, 0, 1]))
    distance = rng.randint(30, 450) if intra else rng.randint(250, 2100)
    valid_until = gst.ewb_valid_until(ewb_date, distance)
    ewb_no = str(rng.randint(1, 4)) + "".join(rng.choice("0123456789") for _ in range(11))
    vehicle = vehicle_no(rng, sup_state[2])
    main_item = max(items, key=lambda i: i["amount"])
    lr_date = ewb_date + timedelta(days=rng.choice([0, 0, 1]) if valid_until > ewb_date else 0)
    lr_no = rng.choice([f"{rng.randint(1000, 99999)}",
                        f"{sup_city[:3].upper()}/{rng.randint(100, 9999)}"])
    packages = rng.randint(5, 80)

    docs = {
        "invoice": {
            "invoice_no": invoice_no, "invoice_date": dmy(inv_date),
            "supplier_name": supplier, "supplier_gstin": sup_gstin,
            "supplier_address": f"{rng.randint(1, 250)}, {rng.choice(STREETS)}, {sup_city} - {sup_pin}",
            "supplier_state": sup_state[0],
            "buyer_name": buyer, "buyer_gstin": buy_gstin,
            "buyer_address": f"{rng.randint(1, 250)}, {rng.choice(STREETS)}, {buy_city} - {buy_pin}",
            "buyer_state": buy_state[0],
            "place_of_supply": buy_state[1],
            "items": items, "taxable_total": taxable, "cgst": cgst, "sgst": sgst, "igst": igst,
            "round_off": round_off, "grand_total": grand,
            "amount_in_words": gst.rupees_in_words(int(grand)),
        },
        "ewaybill": {
            "ewb_no": ewb_no, "ewb_date": dmy(ewb_date),
            "ewb_time": f"{rng.randint(1, 12):02d}:{rng.randint(0, 59):02d} {rng.choice(['AM', 'PM'])}",
            "valid_until": dmy(valid_until), "distance_km": distance,
            "from_gstin": sup_gstin, "to_gstin": buy_gstin,
            "from_place": f"{sup_city}, {sup_state[0]} - {sup_pin}",
            "to_place": f"{buy_city}, {buy_state[0]} - {buy_pin}",
            "doc_no": invoice_no, "doc_date": dmy(inv_date),
            "hsn": main_item["hsn"], "goods_desc": main_item["description"],
            "taxable_value": taxable, "total_value": grand,
            "vehicle_no": vehicle, "transporter_name": transporter,
        },
        "lr": {
            "lr_no": lr_no, "lr_date": dmy(lr_date), "transporter_name": transporter,
            "consignor_name": supplier, "consignor_gstin": sup_gstin,
            "consignee_name": buyer, "consignee_gstin": buy_gstin,
            "from_city": sup_city, "to_city": buy_city, "vehicle_no": vehicle,
            "packages": packages, "goods_desc": main_item["description"],
            "weight_kg": rng.randint(400, 9000), "invoice_no": invoice_no,
            "invoice_date": dmy(inv_date), "ewb_no": ewb_no,
            "freight": rng.choice(["To Pay", "Paid", "To Be Billed"]),
        },
    }
    _inject(rng, docs, fault, intra)

    normed = {d: normalise_doc(d, docs[d]) for d in DOC_TYPES}
    fails = sorted(failing(run_checks(normed)))
    if (fault == "none") != (not fails):
        raise RuntimeError(f"{case_id}: fault={fault} but failing checks={fails}")
    return {
        "case_id": case_id, "fault": fault, "difficulty": difficulty,
        "expected_verdict": "DISCREPANCY" if fails else "CLEAR",
        "expected_failing": fails, "docs": docs,
    }


def _inject(rng: random.Random, docs: dict, fault: str, intra: bool) -> None:
    inv, ewb, lr = docs["invoice"], docs["ewaybill"], docs["lr"]
    if fault == "none":
        return
    if fault == "vehicle_mismatch":
        v = lr["vehicle_no"]
        lr["vehicle_no"] = mutate_digit(rng, v, list(range(len(v) - 4, len(v))))
    elif fault == "value_mismatch":
        ewb["total_value"] = float(int(inv["grand_total"] * rng.uniform(0.55, 0.92)))
    elif fault == "invoice_no_mismatch":
        target = rng.choice([ewb, lr])
        key = "doc_no" if target is ewb else "invoice_no"
        target[key] = mutate_digit(rng, target[key])
    elif fault == "gstin_mismatch":
        other = company_name(rng)
        ewb["to_gstin"] = make_gstin(rng, ewb["to_gstin"][:2], other, "C")
    elif fault == "date_mismatch":
        d = gst.parse_date(inv["invoice_date"]) - timedelta(days=rng.randint(2, 20))
        ewb["doc_date"] = dmy(d)
    elif fault == "hsn_mismatch":
        used = {i["hsn"] for i in inv["items"]}
        ewb["hsn"] = rng.choice([c[1] for c in CATALOGUE if c[1] not in used])
    elif fault == "expired_ewb":
        until = gst.parse_date(ewb["valid_until"])
        lr["lr_date"] = dmy(until + timedelta(days=rng.randint(1, 3)))
    elif fault == "validity_tamper":
        until = gst.parse_date(ewb["valid_until"])
        ewb["valid_until"] = dmy(until + timedelta(days=rng.randint(2, 5)))
    elif fault == "tax_type_error":
        tax = round(inv["cgst"] + inv["sgst"] + inv["igst"], 2)
        if intra:
            inv["cgst"] = inv["sgst"] = 0.0
            inv["igst"] = tax
        else:
            inv["cgst"] = inv["sgst"] = round(tax / 2, 2)
            inv["igst"] = 0.0
    elif fault == "arithmetic_error":
        row = rng.choice(inv["items"])
        row["amount"] = round(row["amount"] + rng.choice([1000, 5000, 900, 10000]), 2)
    elif fault == "words_mismatch":
        g = int(inv["grand_total"])
        delta = rng.choice([1000, 9000, 10000, 100000, -1000])
        inv["amount_in_words"] = gst.rupees_in_words(max(1, g + delta))
    elif fault == "invalid_gstin":
        g = inv["supplier_gstin"]
        bad = rng.choice([c for c in gst.GSTIN_CHARS if c != g[14]])
        inv["supplier_gstin"] = ewb["from_gstin"] = lr["consignor_gstin"] = g[:14] + bad
    elif fault == "ewb_ref_mismatch":
        lr["ewb_no"] = mutate_digit(rng, lr["ewb_no"])
    else:
        raise ValueError(fault)


# ------------------------------------------------------------ rendering
def _font_sets() -> list[dict]:
    sets = []
    try:
        import matplotlib
        base = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
        sets.append({"regular": base / "DejaVuSans.ttf", "bold": base / "DejaVuSans-Bold.ttf",
                     "mono": base / "DejaVuSansMono.ttf", "serif": base / "DejaVuSerif.ttf",
                     "serifbold": base / "DejaVuSerif-Bold.ttf"})
    except ImportError:
        pass
    dv = Path("/usr/share/fonts/truetype/dejavu")
    sets.append({"regular": dv / "DejaVuSans.ttf", "bold": dv / "DejaVuSans-Bold.ttf",
                 "mono": dv / "DejaVuSansMono.ttf", "serif": dv / "DejaVuSerif.ttf",
                 "serifbold": dv / "DejaVuSerif-Bold.ttf"})
    win = Path("C:/Windows/Fonts")
    sets.append({"regular": win / "arial.ttf", "bold": win / "arialbd.ttf", "mono": win / "consola.ttf",
                 "serif": win / "times.ttf", "serifbold": win / "timesbd.ttf"})
    return sets


_FONT_CACHE: dict = {}


def font(kind: str, size: int):
    key = (kind, size)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    f = None
    for s in _font_sets():
        p = s.get(kind)
        if p and Path(p).exists():
            f = ImageFont.truetype(str(p), size)
            break
    if f is None:
        f = ImageFont.load_default(size=size)
    _FONT_CACHE[key] = f
    return f


class Page:
    W, H = 1240, 1754

    def __init__(self, serif: bool = False):
        self.img = Image.new("RGB", (self.W, self.H), "white")
        self.d = ImageDraw.Draw(self.img)
        self.serif = serif
        self.boxes: dict[str, tuple] = {}

    def f(self, size, bold=False, mono=False):
        if mono:
            return font("mono", size)
        if self.serif:
            return font("serifbold" if bold else "serif", size)
        return font("bold" if bold else "regular", size)

    def text(self, x, y, s, size=22, bold=False, mono=False, anchor="la", key=None, fill=(25, 25, 25)):
        fnt = self.f(size, bold, mono)
        self.d.text((x, y), str(s), font=fnt, fill=fill, anchor=anchor)
        if key:
            self.boxes[key] = self.d.textbbox((x, y), str(s), font=fnt, anchor=anchor)

    def width(self, s, size=22, bold=False, mono=False):
        return self.d.textlength(str(s), font=self.f(size, bold, mono))

    def wrap(self, s, max_w, size=22, bold=False):
        words, lines, cur = str(s).split(), [], ""
        for w in words:
            t = (cur + " " + w).strip()
            if self.width(t, size, bold) <= max_w:
                cur = t
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines

    def rect(self, x0, y0, x1, y1, w=2, fill=None):
        self.d.rectangle((x0, y0, x1, y1), outline=(40, 40, 40), width=w, fill=fill)

    def hline(self, y, x0=60, x1=1180, w=2):
        self.d.line((x0, y, x1, y), fill=(40, 40, 40), width=w)

    def vline(self, x, y0, y1, w=2):
        self.d.line((x, y0, x, y1), fill=(40, 40, 40), width=w)

    def label_value(self, x, y, label, value, size=21, key=None, lw=None, mono=False):
        self.text(x, y, label, size)
        vx = x + (lw if lw else self.width(label + " ", size))
        self.text(vx, y, value, size, bold=not mono, mono=mono, key=key)

    def footer(self):
        self.text(self.W // 2, self.H - 40,
                  "SYNTHETIC DOCUMENT - generated for testing by Uraikal. Not a valid tax document.",
                  15, anchor="mm", fill=(120, 120, 120))


def render_invoice(doc: dict, rng: random.Random) -> Page:
    v = rng.randint(0, 1)
    p = Page(serif=(v == 1))
    L, R = 60, 1180
    if v == 0:
        p.text(p.W // 2, 50, "TAX INVOICE", 40, bold=True, anchor="mt")
        p.text(R, 60, "(Original for Recipient)", 17, anchor="rt")
        top = 110
    else:
        p.text(L, 40, doc["supplier_name"], 36, bold=True)
        p.text(L, 88, doc["supplier_address"], 20)
        p.rect(L, 125, R, 170, fill=(225, 225, 225))
        p.text(p.W // 2, 147, "TAX INVOICE", 30, bold=True, anchor="mm")
        top = 185
    mid = 640
    p.rect(L, top, R, top + 200)
    p.vline(mid, top, top + 200)
    y = top + 15
    if v == 0:
        p.text(L + 15, y, doc["supplier_name"], 26, bold=True)
        y += 40
        p.text(L + 15, y, doc["supplier_address"], 19)
        y += 35
    else:
        p.text(L + 15, y, "Seller", 19)
        y += 35
    p.label_value(L + 15, y, "GSTIN/UIN:", doc["supplier_gstin"], key="invoice.supplier_gstin")
    y += 35
    sup_code = doc["supplier_gstin"][:2]
    p.text(L + 15, y, f"State Name: {doc['supplier_state']}, Code: {sup_code}", 19)

    y = top + 15
    p.label_value(mid + 15, y, "Invoice No.:", doc["invoice_no"], key="invoice.invoice_no", lw=200)
    y += 38
    p.label_value(mid + 15, y, "Dated:", doc["invoice_date"], key="invoice.invoice_date", lw=200)
    y += 38
    pos_name = gst.STATE_CODES.get(doc["place_of_supply"], "")
    p.label_value(mid + 15, y, "Place of Supply:", f"{pos_name} ({doc['place_of_supply']})",
                  key="invoice.place_of_supply", lw=200)
    y += 38
    p.label_value(mid + 15, y, "Terms:", "Credit 30 days", lw=200)

    top = top + 215
    p.rect(L, top, R, top + 150)
    p.text(L + 15, top + 12, "Buyer (Bill to)", 19)
    p.text(L + 15, top + 42, doc["buyer_name"], 24, bold=True)
    p.text(L + 15, top + 78, doc["buyer_address"], 19)
    p.label_value(L + 15, top + 108, "GSTIN/UIN:", doc["buyer_gstin"], key="invoice.buyer_gstin")
    p.text(mid + 15, top + 108, f"State: {doc['buyer_state']}", 19)

    # items table
    top += 170
    if v == 0:
        cols = [("Sl", 50), ("Description of Goods", 330), ("HSN/SAC", 140), ("Qty", 90),
                ("Unit", 80), ("Rate", 130), ("GST%", 80), ("Amount", 220)]
    else:
        cols = [("No.", 50), ("HSN", 140), ("Item Description", 330), ("Quantity", 110),
                ("UOM", 70), ("Rate (Rs.)", 130), ("Tax %", 70), ("Taxable Amt", 220)]
    xs = [L]
    for _, w in cols:
        xs.append(xs[-1] + w)
    row_h = 44
    p.rect(L, top, R, top + row_h, fill=(235, 235, 235))
    for (name, _), x in zip(cols, xs):
        p.text(x + 8, top + 12, name, 18, bold=True)
    y = top + row_h
    for n, it in enumerate(doc["items"], 1):
        vals = {"sl": str(n), "desc": it["description"], "hsn": it["hsn"], "qty": qty_str(it["qty"]),
                "unit": it["unit"], "rate": inr(it["rate"]), "gst": f"{it['gst_rate']:g}%",
                "amt": inr(it["amount"])}
        order = ["sl", "desc", "hsn", "qty", "unit", "rate", "gst", "amt"] if v == 0 else \
                ["sl", "hsn", "desc", "qty", "unit", "rate", "gst", "amt"]
        for k, x, (_, w) in zip(order, xs, cols):
            if k in ("qty", "rate", "amt"):
                p.text(x + w - 10, y + 12, vals[k], 19, anchor="ra")
            else:
                p.text(x + 8, y + 12, vals[k], 18 if k == "desc" else 19)
        y += row_h
    y_end = max(y, top + row_h * 5)
    p.rect(L, top, R, y_end)
    for x in xs[1:-1]:
        p.vline(x, top, y_end, 1)

    # totals
    y = y_end + 15
    tx, vx = 760, R - 10
    rows = [("Taxable Value", doc["taxable_total"], "invoice.taxable_total"),
            ("CGST", doc["cgst"], "invoice.cgst"), ("SGST", doc["sgst"], "invoice.sgst"),
            ("IGST", doc["igst"], "invoice.igst"), ("Round Off", doc["round_off"], None)]
    for label, val, key in rows:
        p.text(tx, y, label, 20)
        p.text(vx, y, inr(val), 20, anchor="ra", key=key)
        y += 34
    p.hline(y, tx, R)
    y += 10
    p.text(tx, y, "Grand Total", 24, bold=True)
    p.text(vx, y, "Rs. " + inr(doc["grand_total"]), 24, bold=True, anchor="ra", key="invoice.grand_total")
    y += 50
    p.hline(y, L, R, 1)
    y += 15
    p.text(L, y, "Amount Chargeable (in words):", 19)
    y += 30
    for line in p.wrap(doc["amount_in_words"], R - L, 21, bold=True):
        p.text(L, y, line, 21, bold=True, key="invoice.amount_in_words")
        y += 30
    y += 30
    p.text(L, y, "Declaration: We declare that this invoice shows the actual price of the goods", 17)
    p.text(L, y + 24, "described and that all particulars are true and correct.", 17)
    p.text(R, y + 90, f"for {doc['supplier_name']}", 20, bold=True, anchor="ra")
    p.text(R, y + 170, "Authorised Signatory", 18, anchor="ra")
    p.footer()
    return p


def _barcode(p: Page, x, y, w, h, rng):
    cx = x
    while cx < x + w:
        bw = rng.choice([2, 3, 4, 6])
        if rng.random() < 0.55:
            p.d.rectangle((cx, y, cx + bw - 1, y + h), fill=(20, 20, 20))
        cx += bw


def render_ewaybill(doc: dict, rng: random.Random) -> Page:
    v = rng.randint(0, 1)
    p = Page()
    L, R = 60, 1180
    p.text(p.W // 2, 50, "e-Way Bill" if v == 0 else "E-WAY BILL", 40, bold=True, anchor="mt")
    ewb_print = doc["ewb_no"] if v == 0 else " ".join(
        [doc["ewb_no"][:4], doc["ewb_no"][4:8], doc["ewb_no"][8:]])
    y = 130
    lw = 330
    rows = [
        ("E-Way Bill No:", ewb_print, "ewaybill.ewb_no"),
        ("E-Way Bill Date:", f"{doc['ewb_date']} {doc['ewb_time']}", "ewaybill.ewb_date"),
        ("Generated By:", doc["from_gstin"], None),
        ("Valid Upto:", doc["valid_until"], "ewaybill.valid_until"),
        ("Approx Distance:", f"{doc['distance_km']} km", "ewaybill.distance_km"),
    ]
    for label, val, key in rows:
        p.label_value(L, y, label, val, 22, key=key, lw=lw)
        y += 40
    _barcode(p, 820, 130, 340, 120, rng)
    y += 15
    p.rect(L, y, R, y + 46, fill=(230, 230, 230))
    p.text(L + 15, y + 12, "Part - A", 22, bold=True)
    y += 65
    rows = [
        ("GSTIN of Supplier", doc["from_gstin"], "ewaybill.from_gstin"),
        ("Place of Dispatch", doc["from_place"], None),
        ("GSTIN of Recipient", doc["to_gstin"], "ewaybill.to_gstin"),
        ("Place of Delivery", doc["to_place"], None),
        ("Document No.", doc["doc_no"], "ewaybill.doc_no"),
        ("Document Date", doc["doc_date"], "ewaybill.doc_date"),
        ("Transaction Type", "Regular", None),
        ("Value of Goods", inr(doc["taxable_value"]), None),
        ("Total Invoice Value", inr(doc["total_value"]), "ewaybill.total_value"),
        ("HSN Code", f"{doc['hsn']} - {doc['goods_desc']}", "ewaybill.hsn"),
        ("Reason for Transportation", "Outward - Supply", None),
        ("Transporter", doc["transporter_name"], "ewaybill.transporter_name"),
    ]
    for label, val, key in rows:
        p.text(L + 15, y, label, 21)
        p.text(L + 15 + 345, y, ":", 21)
        p.text(L + 15 + 370, y, val, 21, bold=True, key=key)
        y += 40
    y += 15
    p.rect(L, y, R, y + 46, fill=(230, 230, 230))
    p.text(L + 15, y + 12, "Part - B", 22, bold=True)
    y += 60
    cols = [("Mode", 120), ("Vehicle / Trans Doc No & Dt.", 380), ("From", 260), ("Entered Date", 230),
            ("Entered By", 130)]
    xs = [L]
    for _, w in cols:
        xs.append(xs[-1] + w)
    p.rect(L, y, R, y + 44, fill=(240, 240, 240))
    for (name, _), x in zip(cols, xs):
        p.text(x + 8, y + 12, name, 17, bold=True)
    y += 44
    vals = ["Road", doc["vehicle_no"], doc["from_place"].split(",")[0], doc["ewb_date"],
            doc["from_gstin"][:2] + "****"]
    for i, (val, x) in enumerate(zip(vals, xs)):
        p.text(x + 8, y + 14, val, 20, bold=(i == 1), key="ewaybill.vehicle_no" if i == 1 else None)
    p.rect(L, y - 44, R, y + 50)
    for x in xs[1:-1]:
        p.vline(x, y - 44, y + 50, 1)
    p.footer()
    return p


def render_lr(doc: dict, rng: random.Random) -> Page:
    v = rng.randint(0, 1)
    mono = v == 1  # values typed into a pre-printed form
    p = Page(serif=(v == 0))
    L, R = 60, 1180
    p.text(p.W // 2, 40, doc["transporter_name"].upper(), 40, bold=True, anchor="mt")
    p.text(p.W // 2, 95, "Fleet Owners & Transport Contractors", 20, anchor="mt")
    p.text(p.W // 2, 125, f"Head Office: {rng.choice(STREETS)}, {doc['from_city']}", 18, anchor="mt")
    title = "CONSIGNMENT NOTE / LORRY RECEIPT"
    half = p.width(title, 20, bold=True) / 2 + 20
    p.rect(p.W // 2 - half, 165, p.W // 2 + half, 210, fill=(230, 230, 230))
    p.text(p.W // 2, 188, title, 20, bold=True, anchor="mm")
    p.text(R, 175, "AT OWNER'S RISK", 17, anchor="ra")
    y = 235
    p.rect(L, y, R, y + 130)
    p.vline(620, y, y + 130)
    p.label_value(L + 15, y + 15, "C.N. No.", doc["lr_no"], 22, key="lr.lr_no", lw=180, mono=mono)
    p.label_value(L + 15, y + 55, "Date", doc["lr_date"], 22, key="lr.lr_date", lw=180, mono=mono)
    p.label_value(L + 15, y + 95, "Lorry No.", doc["vehicle_no"], 22, key="lr.vehicle_no", lw=180, mono=mono)
    p.label_value(635, y + 15, "From", doc["from_city"], 22, lw=110, mono=mono)
    p.label_value(635, y + 55, "To", doc["to_city"], 22, lw=110, mono=mono)
    p.label_value(635, y + 95, "Freight", doc["freight"], 22, lw=110, mono=mono)
    y += 150
    for title, name, g in (("Consignor", doc["consignor_name"], doc["consignor_gstin"]),
                           ("Consignee", doc["consignee_name"], doc["consignee_gstin"])):
        p.rect(L, y, R, y + 105)
        p.text(L + 15, y + 12, f"{title}:", 20)
        p.text(L + 180, y + 12, name, 22, bold=not mono, mono=mono)
        p.text(L + 15, y + 60, "GSTIN:", 20)
        p.text(L + 180, y + 60, g, 22, bold=not mono, mono=mono)
        y += 120
    cols = [("No. of Pkgs", 160), ("Packing", 150), ("Description (said to contain)", 420),
            ("Actual Wt (kg)", 200), ("Charged Wt", 190)]
    xs = [L]
    for _, w in cols:
        xs.append(xs[-1] + w)
    p.rect(L, y, R, y + 44, fill=(240, 240, 240))
    for (name, _), x in zip(cols, xs):
        p.text(x + 8, y + 12, name, 17, bold=True)
    y += 44
    vals = [str(doc["packages"]), rng.choice(["Bags", "Cartons", "Bundles", "Boxes"]),
            doc["goods_desc"], str(doc["weight_kg"]), str(doc["weight_kg"] + rng.choice([0, 100, 250]))]
    for i, (val, x) in enumerate(zip(vals, xs)):
        p.text(x + 10, y + 20, val, 21, mono=mono, key="lr.packages" if i == 0 else None)
    p.rect(L, y - 44, R, y + 140)
    for x in xs[1:-1]:
        p.vline(x, y - 44, y + 140, 1)
    y += 165
    p.label_value(L, y, "Invoice No. & Date:", f"{doc['invoice_no']}  dt. {doc['invoice_date']}", 22,
                  key="lr.invoice_no", lw=300, mono=mono)
    y += 45
    p.label_value(L, y, "E-Way Bill No.:", doc["ewb_no"], 22, key="lr.ewb_no", lw=300, mono=mono)
    y += 45
    p.label_value(L, y, "Value of Goods:", "As per invoice", 22, lw=300, mono=mono)
    y += 110
    p.text(L, y, "Signature of Consignor", 18)
    p.text(R, y, f"For {doc['transporter_name']}", 20, bold=True, anchor="ra")
    p.text(R, y + 80, "Booking Clerk", 18, anchor="ra")
    p.text(L, y + 140, "Goods are carried subject to the conditions printed overleaf. Subject to local jurisdiction.", 15)
    p.footer()
    return p


RENDERERS = {"invoice": render_invoice, "ewaybill": render_ewaybill, "lr": render_lr}


# ---------------------------------------------------------- degradation
CRITICAL_BOX_KEYS = {
    "invoice": ["invoice.invoice_no", "invoice.supplier_gstin", "invoice.buyer_gstin", "invoice.grand_total"],
    "ewaybill": ["ewaybill.ewb_no", "ewaybill.vehicle_no", "ewaybill.total_value", "ewaybill.valid_until"],
    "lr": ["lr.vehicle_no", "lr.ewb_no", "lr.invoice_no", "lr.lr_date"],
}


def _stamp(img: Image.Image, center, rng: random.Random, text="RECEIVED"):
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    r = rng.randint(70, 100)
    cx, cy = center
    color = rng.choice([(30, 60, 200, 120), (180, 30, 60, 110), (60, 40, 150, 120)])
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=color, width=6)
    d.ellipse((cx - r + 14, cy - r + 14, cx + r - 14, cy + r - 14), outline=color, width=3)
    d.text((cx, cy), text, font=font("bold", 24), fill=color, anchor="mm")
    overlay = overlay.rotate(rng.uniform(-30, 30), center=center)
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def degrade(page: Page, doc_type: str, difficulty: str, rng: random.Random) -> tuple[Image.Image, int]:
    img = page.img
    if difficulty == "clean":
        return img, 92
    hard = difficulty == "hard"
    # stamp: random place, or (hard) partly over a critical field
    keys = [k for k in CRITICAL_BOX_KEYS[doc_type] if k in page.boxes]
    if hard and keys:
        b = page.boxes[rng.choice(keys)]
        center = (int((b[0] + b[2]) / 2 + rng.randint(-60, 60)), int(b[3] + rng.randint(-10, 40)))
    else:
        center = (rng.randint(200, 1050), rng.randint(1300, 1600))
    if hard or rng.random() < 0.6:
        img = _stamp(img, center, rng)
    # paper tint
    tint = Image.new("RGB", img.size, rng.choice([(250, 244, 228), (240, 240, 235), (245, 238, 220)]))
    img = Image.blend(img, tint, 0.18 if hard else 0.1)
    # uneven lighting
    grad = Image.linear_gradient("L").resize(img.size)
    if rng.random() < 0.5:
        grad = grad.rotate(90, expand=False)
    shadow = Image.new("RGB", img.size, (0, 0, 0))
    mask = grad.point(lambda v: int(v * (0.35 if hard else 0.15)))
    img = Image.composite(shadow, img, mask)
    # noise
    noise = Image.effect_noise(img.size, 40 if hard else 18).convert("RGB")
    img = Image.blend(img, noise, 0.08 if hard else 0.04)
    # rotation (phone not held straight)
    angle = rng.uniform(-3.0, 3.0) if hard else rng.uniform(-1.5, 1.5)
    img = img.rotate(angle, resample=Image.BICUBIC, fillcolor=(235, 235, 230))
    # low resolution camera
    if hard:
        s = rng.uniform(0.55, 0.7)
        small = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
        img = small.resize(img.size, Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 1.3) if hard else rng.uniform(0.3, 0.7)))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.75, 0.9) if hard else rng.uniform(0.9, 1.05))
    quality = rng.randint(45, 60) if hard else rng.randint(68, 82)
    return img, quality


# ------------------------------------------------------------------ driver
@dataclass
class Mix:
    clean_frac: float = 0.4
    difficulty: tuple = (("clean", 0.3), ("moderate", 0.45), ("hard", 0.25))


def _pick(rng, weighted):
    r, acc = rng.random(), 0.0
    for v, w in weighted:
        acc += w
        if r <= acc:
            return v
    return weighted[-1][0]


def generate(out: Path, n: int, seed: int, mix: Mix = Mix()) -> list[dict]:
    rng = random.Random(seed)
    out.mkdir(parents=True, exist_ok=True)
    # balanced fault list: ~40% clean, the rest cycles through every fault type
    n_clean = round(n * mix.clean_frac)
    faults = ["none"] * n_clean + [FAULTS[i % len(FAULTS)] for i in range(n - n_clean)]
    rng.shuffle(faults)
    manifest = []
    for i, fault in enumerate(faults, 1):
        cid = f"case_{i:04d}"
        difficulty = _pick(rng, mix.difficulty)
        case = make_case(rng, cid, fault, difficulty)
        cdir = out / cid
        cdir.mkdir(exist_ok=True)
        for dt in DOC_TYPES:
            page = RENDERERS[dt](case["docs"][dt], rng)
            img, q = degrade(page, dt, difficulty, rng)
            img.save(cdir / f"{dt}.jpg", "JPEG", quality=q)
        (cdir / "gt.json").write_text(json.dumps(case, indent=2), encoding="utf-8")
        manifest.append({"case_id": cid, "fault": fault, "difficulty": difficulty,
                         "expected_verdict": case["expected_verdict"]})
    (out / "manifest.json").write_text(json.dumps({"seed": seed, "n": n, "cases": manifest}, indent=2),
                                       encoding="utf-8")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate synthetic consignment test cases")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    m = generate(a.out, a.n, a.seed)
    from collections import Counter
    print(f"wrote {len(m)} cases to {a.out}")
    print("verdicts:", dict(Counter(c["expected_verdict"] for c in m)))
    print("difficulty:", dict(Counter(c["difficulty"] for c in m)))
    print("faults:", dict(Counter(c["fault"] for c in m)))


if __name__ == "__main__":
    main()
