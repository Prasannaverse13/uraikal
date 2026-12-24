"""Check one consignment from the command line.

  python -m uraikal.verify --invoice inv.jpg --ewaybill ewb.jpg --lr lr.jpg --backend hf
  python -m uraikal.verify --case data/test/case_0001 --backend openai --url http://localhost:8000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .backends import make_backend
from .checks import FAIL, PASS
from .pipeline import CaseResult, Uraikal
from .schema import DOC_TITLES, DOC_TYPES, FIELDS

VERDICT_TEXT = {
    "CLEAR": "CLEAR - all three documents agree and every rule passes on verified values.",
    "DISCREPANCY": "DISCREPANCY - a rule fails on values Patram read and verified twice or more.",
    "REVIEW": "REVIEW - some values could not be verified. A person must check the marked fields.",
}


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, list):
        return f"{len(v)} line item(s)"
    return str(v)


def to_markdown(r: CaseResult) -> str:
    out = [f"## {r.verdict}", VERDICT_TEXT[r.verdict], ""]
    fails = [c for c in r.checks if c["status"] == FAIL]
    unk = [c for c in r.checks if c["status"] not in (FAIL, PASS)]
    if fails:
        out.append("### Discrepancies found")
        out += [f"- **{c['title']}** - {c['detail']}" for c in fails]
        out.append("")
    if unk:
        out.append("### Could not be decided automatically")
        out += [f"- {c['title']} - {c['detail']}" for c in unk]
        out.append("")
    out.append(f"### Checks passed: {sum(c['status'] == PASS for c in r.checks)} of {len(r.checks)}")
    out.append("")
    out.append("### Fields read")
    out.append("| Document | Field | Value | Trusted | How |")
    out.append("|---|---|---|---|---|")
    for d in DOC_TYPES:
        for f, fd in r.fields[d].items():
            if fd["how"] == "single" and f not in ("supplier_name", "buyer_name", "consignor_name", "consignee_name"):
                continue
            mark = "yes" if fd["trusted"] else "**NO**"
            out.append(f"| {DOC_TITLES[d]} | {FIELDS[d][f][0]} | {_fmt(fd['value'])} | {mark} | {fd['how']} |")
    out.append("")
    out.append(f"_Patram 1.5 calls: {r.calls}_")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Verify one consignment (invoice + e-way bill + LR)")
    ap.add_argument("--case", type=Path, help="folder holding invoice.jpg, ewaybill.jpg, lr.jpg")
    ap.add_argument("--invoice", type=Path)
    ap.add_argument("--ewaybill", type=Path)
    ap.add_argument("--lr", type=Path)
    ap.add_argument("--backend", choices=["hf", "openai", "sim"], default="hf")
    ap.add_argument("--model", default=None)
    ap.add_argument("--quant", choices=["4bit", "8bit"], default=None)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--cache", type=Path, default=Path("runs/verify_cache.jsonl"))
    ap.add_argument("--json", action="store_true", help="print the full result as JSON")
    a = ap.parse_args(argv)
    if a.case:
        images = {d: str(a.case / f"{d}.jpg") for d in DOC_TYPES}
    else:
        images = {"invoice": str(a.invoice), "ewaybill": str(a.ewaybill), "lr": str(a.lr)}
    kw = {"cache": a.cache, "quant": a.quant, "url": a.url}
    if a.model:
        kw["model"] = a.model
    backend = make_backend(a.backend, **kw)
    r = Uraikal(backend).analyse(images, "full")
    print(json.dumps(r.to_json(), indent=2, default=str) if a.json else to_markdown(r))


if __name__ == "__main__":
    main()
