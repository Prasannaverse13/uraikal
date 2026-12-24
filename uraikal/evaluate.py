"""One script that runs the whole evaluation and prints the results.

  # live, on a GPU with Patram 1.5 (records every model answer to the cache)
  python -m uraikal.evaluate --data data/test --backend hf --run runs/patram_test

  # reproduce a published run offline, exactly, from its recorded answers
  python -m uraikal.evaluate --data data/test --backend replay --run runs/patram_test

  # pipeline development on a laptop (simulated reader - NOT Patram results)
  python -m uraikal.evaluate --data data/test --backend sim --run runs/sim_test

A case is decided CLEAR, DISCREPANCY or REVIEW. A *silent error* is an
automatic decision (CLEAR or DISCREPANCY) that is wrong:
  missed       - CLEAR, but the consignment had a discrepancy
  false_alarm  - DISCREPANCY on a clean consignment
  wrong_reason - DISCREPANCY that names a check which did not actually fail
REVIEW is never silent: it costs automation coverage instead.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from .backends import CacheMiss, CachedBackend, make_backend
from .checks import CRITICAL_FIELDS
from .pipeline import MODES, analyse_all_modes
from .schema import DOC_TYPES, FIELDS, normalise_doc, values_equal


def load_cases(data: Path, limit: int | None = None) -> list[dict]:
    cases = []
    for gt_path in sorted(data.glob("case_*/gt.json")):
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        gt["images"] = {d: str(gt_path.parent / f"{d}.jpg") for d in DOC_TYPES}
        gt["normed"] = {d: normalise_doc(d, gt["docs"][d]) for d in DOC_TYPES}
        cases.append(gt)
    if not cases:
        sys.exit(f"no cases found under {data} (expected {data}/case_*/gt.json)")
    return cases[:limit] if limit else cases


def judge(verdict: str, failing: list[str], case: dict) -> str:
    exp = case["expected_verdict"]
    if verdict == "REVIEW":
        return "review"
    if verdict == "CLEAR":
        return "correct" if exp == "CLEAR" else "missed"
    if exp == "CLEAR":
        return "false_alarm"
    return "correct" if set(failing) <= set(case["expected_failing"]) else "wrong_reason"


def field_stats(result, case) -> Counter:
    """Trusted-field precision: of the critical fields the pipeline trusted,
    how many were actually right?"""
    c = Counter()
    for d, f in CRITICAL_FIELDS:
        t = FIELDS[d][f][1]
        fd = result.fields[d][f]
        truth = case["normed"][d][f]
        c["fields"] += 1
        a_ok = values_equal(t, fd["reads"].get("A"), truth) or (fd["reads"].get("A") is None and truth is None)
        c["read_a_correct"] += a_ok
        if fd["trusted"]:
            c["trusted"] += 1
            ok = values_equal(t, fd["value"], truth)
            c["trusted_correct"] += ok
    return c


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    out = Counter(r["outcome"] for r in rows)
    auto = n - out["review"]
    silent = out["missed"] + out["false_alarm"] + out["wrong_reason"]
    disc = [r for r in rows if r["expected"] == "DISCREPANCY"]
    caught = sum(r["outcome"] in ("correct", "review") for r in disc)
    fs = Counter()
    for r in rows:
        fs.update(r["field_stats"])
    return {
        "cases": n,
        "coverage": auto / n if n else 0,
        "auto_accuracy": out["correct"] / auto if auto else None,
        "silent_errors": silent,
        "silent_error_rate": silent / n if n else 0,
        "missed": out["missed"], "false_alarm": out["false_alarm"], "wrong_reason": out["wrong_reason"],
        "review": out["review"], "correct": out["correct"],
        "discrepant_cases": len(disc),
        "discrepancy_catch_rate": caught / len(disc) if disc else None,
        "read_a_field_accuracy": fs["read_a_correct"] / fs["fields"] if fs["fields"] else None,
        "trusted_field_share": fs["trusted"] / fs["fields"] if fs["fields"] else None,
        "trusted_field_precision": fs["trusted_correct"] / fs["trusted"] if fs["trusted"] else None,
        "untrusted_but_used_errors": fs["trusted"] - fs["trusted_correct"],
        "calls_per_case": sum(r["calls"] for r in rows) / n if n else 0,
    }


def _pct(x):
    return "   -  " if x is None else f"{100 * x:5.1f}%"


def print_table(title, summaries: dict[str, dict]):
    print(f"\n{title}")
    cols = ["mode", "cases", "coverage", "auto acc", "silent err", "missed", "false alm", "wrong why",
            "review", "catch", "trusted-field prec", "calls/case"]
    print("  " + " | ".join(f"{c:>9}" for c in cols))
    for m, s in summaries.items():
        vals = [m, s["cases"], _pct(s["coverage"]), _pct(s["auto_accuracy"]),
                f"{s['silent_errors']} ({_pct(s['silent_error_rate']).strip()})", s["missed"],
                s["false_alarm"], s["wrong_reason"], s["review"], _pct(s["discrepancy_catch_rate"]),
                _pct(s["trusted_field_precision"]), f"{s['calls_per_case']:.1f}"]
        print("  " + " | ".join(f"{str(v):>9}" for v in vals))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate Uraikal against the baseline")
    ap.add_argument("--data", type=Path, default=Path("data/test"))
    ap.add_argument("--backend", choices=["hf", "openai", "replay", "sim"], required=True)
    ap.add_argument("--run", type=Path, required=True, help="run folder (cache, predictions, report)")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default=None, help="HF model id or local folder")
    ap.add_argument("--quant", choices=["4bit", "8bit"], default=None)
    ap.add_argument("--url", default="http://localhost:8000", help="OpenAI-compatible server")
    ap.add_argument("--served-name", default="patram")
    ap.add_argument("--sim-noise", type=float, default=0.06)
    ap.add_argument("--skip-missing", action="store_true",
                    help="replay: skip (and list) cases the recorded run does not cover instead of stopping")
    a = ap.parse_args(argv)

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    a.run.mkdir(parents=True, exist_ok=True)
    cache = a.run / "cache.jsonl"
    kwargs = {"cache": cache, "quant": a.quant, "url": a.url, "served_name": a.served_name,
              "sim_noise": a.sim_noise}
    if a.model:
        kwargs["model"] = a.model
    backend = make_backend(a.backend, **kwargs)
    if a.backend == "sim":
        print("=" * 78)
        print(" SIMULATED READER - these numbers test the pipeline logic, they are NOT")
        print(" Patram 1.5 results. Use --backend hf/openai/replay for real results.")
        print("=" * 78)

    cases = load_cases(a.data, a.limit)
    print(f"{len(cases)} cases from {a.data}; backend {backend.name}; modes {modes}")
    rows = defaultdict(list)
    preds = []
    skipped = []
    t0 = time.time()
    for i, case in enumerate(cases, 1):
        try:
            res = analyse_all_modes(backend, case["images"], modes)
        except CacheMiss as e:
            if a.skip_missing:
                skipped.append(case["case_id"])
                print(f"[{i:3d}/{len(cases)}] {case['case_id']} SKIPPED - not in the recorded run", flush=True)
                continue
            sys.exit(f"replay failed: {e}\nThe recorded run does not cover these cases/modes."
                     "\n(use --skip-missing to score only the recorded cases)")
        line = {"case_id": case["case_id"], "fault": case["fault"], "difficulty": case["difficulty"],
                "expected": case["expected_verdict"], "expected_failing": case["expected_failing"]}
        for m, r in res.items():
            outcome = judge(r.verdict, r.failing, case)
            rows[m].append({"case_id": case["case_id"], "fault": case["fault"], "difficulty": case["difficulty"],
                            "expected": case["expected_verdict"], "outcome": outcome, "calls": r.calls,
                            "field_stats": dict(field_stats(r, case))})
            line[m] = {"verdict": r.verdict, "failing": r.failing, "unknown": r.unknown, "outcome": outcome,
                       "calls": r.calls}
        line["full_fields"] = res[modes[-1]].fields
        preds.append(line)
        status = " ".join(f"{m}={line[m]['verdict'][:4]}/{line[m]['outcome']}" for m in modes)
        print(f"[{i:3d}/{len(cases)}] {case['case_id']} {case['fault']:<20} {case['difficulty']:<8} "
              f"exp={case['expected_verdict'][:4]}  {status}", flush=True)

    summaries = {m: summarise(rows[m]) for m in modes}
    print_table("== Overall ==", summaries)
    for diff in ("clean", "moderate", "hard"):
        sub = {m: summarise([r for r in rows[m] if r["difficulty"] == diff]) for m in modes}
        if sub[modes[0]]["cases"]:
            print_table(f"== Difficulty: {diff} ==", sub)

    last = modes[-1]
    print(f"\n== Per fault type ({last}) ==")
    by_fault = defaultdict(list)
    for r in rows[last]:
        by_fault[r["fault"]].append(r["outcome"])
    for f, outs in sorted(by_fault.items()):
        c = Counter(outs)
        print(f"  {f:<20} n={len(outs):<3} " + " ".join(f"{k}={v}" for k, v in sorted(c.items())))

    elapsed = time.time() - t0
    lat = None
    if isinstance(backend, CachedBackend):
        lat = backend.stats["latency_s"] / max(1, backend.stats["calls"])
        print(f"\nmodel calls: {backend.stats['calls']} ({backend.stats['live']} live), "
              f"mean model latency {lat:.2f} s/call (recorded)")
    print(f"wall time {elapsed:.1f} s")
    if skipped:
        print(f"\nNOTE: {len(skipped)} case(s) not in the recorded run and NOT scored: {', '.join(skipped)}")

    report = {"backend": backend.name, "data": str(a.data), "modes": modes, "summaries": summaries,
              "by_difficulty": {d: {m: summarise([r for r in rows[m] if r["difficulty"] == d]) for m in modes}
                                for d in ("clean", "moderate", "hard")},
              "mean_latency_s_per_call": lat, "simulated": a.backend == "sim",
              "cases_scored": len(cases) - len(skipped), "cases_skipped": skipped}
    (a.run / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (a.run / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, default=str) + "\n")
    print(f"report: {a.run / 'report.json'}   predictions: {a.run / 'predictions.jsonl'}")


if __name__ == "__main__":
    main()
