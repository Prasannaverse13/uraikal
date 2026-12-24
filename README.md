# Uraikal — உரைகல்

**A touchstone for goods-in-transit paperwork.** Uraikal uses **Patram 1.5** to read the three
documents that travel with every GST consignment in India: the **tax invoice**, the **e-way bill**
and the **lorry receipt (LR / bilty)**. It cross-checks 20 legal and arithmetic rules across them
and gives one of three answers:

| Verdict | Meaning |
|---|---|
| **CLEAR** | Every rule passes, on values Patram read and verified at least twice. Safe to dispatch. |
| **DISCREPANCY** | A rule fails on verified values, and Uraikal names it (e.g. *vehicle number on LR ≠ e-way bill*). Fix it before the truck leaves. |
| **REVIEW** | Something could not be verified, and Uraikal marks exactly which field. A person looks. |

Uraikal never guesses. *Uraikal* (உரைகல்) is the Tamil word for the touchstone that goldsmiths rub gold on to test it.

> Patram Innovision Hackathon by BharatGen, **Track 3: Zero silent errors**,
> with a strong Track 4 (*Built for Bharat*) use case.

---

## Why this problem

Under GST, goods moving by road travel with an invoice, an e-way bill and a transporter's LR. When
these disagree (a vehicle number with one digit off, an expired e-way bill, an invoice value that doesn't
match), the truck can be stopped, the goods detained and penalties levied. The people who prepare
these papers are booking clerks, small manufacturers and fleet operators, often in a hurry and on phone photos.

Uraikal is a **pre-dispatch check**: photograph the three papers before the truck leaves, and fix
mismatches while they are still cheap to fix. The same check serves a receiving godown (goods inward)
or a GST mobile squad doing triage.

The hard part isn't reading documents. It's **knowing when the reading is wrong**. A system that
confidently tells a transporter "all clear" when the e-way bill has expired is worse than no system at all.
So Uraikal is built around **zero silent errors**.

## How it works

```
             ┌──────────── for each document (Patram 1.5) ──────────────┐
 photo ───►  │ Read A  schema-guided key-value extraction (JSON)        │
             │ Read B  independent verbatim transcription, other order  │
             │   └─ fields where A≠B or a value looks wrong:             │
             │      Read C  targeted question, may answer UNREADABLE     │
             │      Read D  "spell it out character by character"        │
             └──────────────────────────────────────────────────────────┘
                     │ trust rules
                     ▼
   trusted value = A=B (well-formed) | 3-of-4 super-majority | unanimous (if it fails validation)
                 | corroborated by the page itself (line items add up to totals; words = figures)
   distrust      = GSTIN fails checksum on one doc but a valid one-char-away copy exists on the other
                     │
                     ▼
   20 rules (GSTIN checksum, CGST/SGST vs IGST, arithmetic, amount-in-words, e-way bill validity
   1 day/200 km, invoice no./date/value/HSN/GSTIN/vehicle/e-way bill no. across documents)
   evaluated ONLY on trusted values. A rule that needs an untrusted value -> UNKNOWN
                     │
                     ▼
   any FAIL  -> confirm before accusing: Patram re-verifies each value behind the failure
   FAIL (confirmed) -> DISCREPANCY     all PASS -> CLEAR     otherwise -> REVIEW
```

Patram 1.5 does **all** of the document reading (key-value extraction, OCR 3.0-style
transcription, abstention). The rule engine is deterministic Python.

## Repository

```
uraikal/
  gst.py        GSTIN checksum, state codes, Indian amount-in-words <-> number, normalisers
  schema.py     fields of invoice / e-way bill / LR, value types, validators
  checks.py     the 20 rules, each returning pass / fail / unknown
  pipeline.py   reads A-D, trust rules, decision gate; modes for ablation
  backends.py   Patram via transformers (hf), vLLM/OpenAI server, record/replay cache, simulator
  synth.py      synthetic consignment generator (3 layouts each, 13 fault types, phone-photo damage)
  evaluate.py   the single evaluation script (prints all metrics)
  verify.py     check one consignment from the command line
  app.py        Gradio demo
data/test/      60 consignments (180 images) + ground truth - reported results
data/dev/       30 consignments - for prompt tuning only
notebooks/run_patram.ipynb   run everything on Colab / Kaggle GPU
tests/          unit + end-to-end tests
```

## Quick start

```bash
pip install -r requirements.txt
pytest                                    # 29 tests, no GPU needed

# 1) reproduce our Patram 1.5 results offline from recorded model answers (no GPU)
python -m uraikal.evaluate --data data/test --backend replay --run runs/patram_test

# 2) re-run live with Patram 1.5 (GPU >= 20 GB for BF16; or --quant 4bit on a 16 GB T4)
pip install torch transformers==4.57.6 accelerate einops huggingface_hub
export HF_TOKEN=hf_...                    # after accepting the model's access conditions
python -m uraikal.evaluate --data data/test --backend hf --run runs/my_run

#    ...or against the vLLM server from the model card (launch_vllm.sh)
python -m uraikal.evaluate --data data/test --backend openai --url http://localhost:8000 --run runs/my_run

# 3) one consignment
python -m uraikal.verify --invoice inv.jpg --ewaybill ewb.jpg --lr lr.jpg --backend hf

# 4) demo UI
pip install gradio && URAIKAL_BACKEND=hf python -m uraikal.app
```

No GPU? Open `notebooks/run_patram.ipynb` in Google Colab (a free T4 works, with 4-bit) or Kaggle.

## Evaluation

**Data.** No public benchmark contains *sets* of Indian consignment documents with cross-document
discrepancies (SROIE/CORD/FUNSD are single receipts or forms with no invoice ↔ e-way bill ↔ LR
relationship), and real ones contain GSTINs and business data we may not use. So we generate a labelled
test set (`python -m uraikal.synth`):

- 60 consignments × 3 documents; 40% clean and 60% with one injected fault from 13 types (one-digit
  vehicle mismatch, under-valued e-way bill, expired e-way bill, tampered validity, wrong tax type,
  totals that don't add up, amount in words ≠ figures, invalid GSTIN, diverted consignee GSTIN, wrong HSN, …)
- 2–3 layouts per document type (sans/serif, typed-into-form LR)
- difficulty: clean / moderate / hard (rotation, blur, low-res camera, JPEG, shadows,
  **rubber stamps overlapping key fields**)
- ground truth = every printed value + the rules that must fail, computed by the same rule engine
- `data/dev` (seed 7) is used for prompt tuning; `data/test` (seed 2026) only for reporting.

**Metrics** (`python -m uraikal.evaluate`):

- **silent errors**: automatic verdicts that are wrong. Either *missed* (CLEAR on a bad consignment),
  *false alarm* (DISCREPANCY on a good one) or *wrong reason* (names a rule that didn't fail)
- **coverage**: share of consignments decided automatically (the rest go to REVIEW)
- **catch rate**: bad consignments either correctly flagged or sent to REVIEW
- **trusted-field precision**: of the values Uraikal trusted, how many were right
- calls per consignment and seconds per call (cost)

**Baselines and ablations** (same rule engine for all):

| mode | what it is |
|---|---|
| `baseline` | one Patram extraction per document, every value trusted (the obvious system) |
| `dual` | + second independent read, trust only on agreement |
| `vote` | + targeted read, plain 2-of-3 majority |
| `full_noverify` | Uraikal without confirm-before-accuse |
| `full` | Uraikal |

### Results

**Patram 1.5 7B** (4-bit, free Colab T4), test set of 60 consignments. Prompts were frozen before the run.
Reproduce it exactly with no GPU: `python -m uraikal.evaluate --data data/test --backend replay --run runs/patram_test`

| mode | coverage | silent errors | missed | false alarms | wrong reason | catch rate | trusted-field precision* | calls | s / consignment |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 100% | **36 / 60** | 0 | 14 | 22 | 38.9% | 95.2% | 3.0 | 51 |
| dual | 78.3% | 8 / 60 | 0 | 4 | 4 | 88.9% | 99.3% | 6.0 | 93 |
| vote | 85.0% | 11 / 60 | 0 | 6 | 5 | 86.1% | 99.1% | 7.4 | ≈99 |
| full_noverify | 83.3% | 8 / 60 | 0 | 5 | 3 | 91.7% | 99.3% | 7.9 | 102 |
| **full (Uraikal)** | 81.7% | **6 / 60** | **0** | 4 | 2 | **94.4%** | **99.4%** | 9.8 | 110 |

\* on the fields the rules use.

- **6x fewer silent errors** than the one-read baseline (36 → 6). **No bad consignment was passed as CLEAR.**
- Clean images: **0 / 15 silent errors**. Moderate: 2 / 26. Hard (blur, rotation, stamps): 4 / 19.
- The remaining errors come from **consistent misreads**: Patram makes the same mistake on every prompt and
  confirms it when asked (GSTIN letter swaps such as `RGECA` → `RGCEA`, 3↔5 and 6↔0 in long numbers,
  `TN` → `IN` in vehicle numbers). See `WRITEUP.md` §5 for the full list.
- Dev check (10 consignments): full 0 silent errors, baseline 5. Recorded in `runs/patram_dev`.

Pipeline sanity check with the **simulated reader** (`--backend sim`). This is *not* Patram. The simulator
reads the ground truth and injects character misreads (6% per field, ×2.5 on hard images), abstentions,
and *persistent* misreads that repeat on every read:

| mode | coverage | silent errors | catch rate | trusted-field precision | calls/case |
|---|---|---|---|---|---|
| baseline | 100% | 43 / 60 | 30.6% | 91.7% | 3.0 |
| dual | 46.7% | 6 / 60 | 83.3% | 98.7% | 6.0 |
| vote | 61.7% | 10 / 60 | 77.8% | 98.8% | 11.2 |
| full_noverify | 61.7% | 6 / 60 | 88.9% | 98.9% | 16.1 |
| full | 53.3% | 6 / 60 | 88.9% | 98.9% | 17.6 |

With independent misreads only (no persistent ones), `full` makes **zero silent errors on every seed we
tried**. Persistent misreads that fool every prompt are the remaining failure mode, and the real
Patram run above confirms they are the only cause of its remaining silent errors.

## Data safety

All documents are synthetic, with fictitious names and random GSTINs that have valid checksums but belong
to no one, and every image carries a "SYNTHETIC DOCUMENT" footer. No real Aadhaar, PAN, bank or medical data is used.

## Limitations

- E-way bill validity is simplified to whole days (1 day per 200 km, normal cargo). Over-dimensional
  cargo and the midnight cut-off rule are not modelled.
- English and code-mixed documents only, as listed on the Patram model card. Regional-script bilties are future work.
- Synthetic layouts are cleaner than real bilties, which are often handwritten carbon copies.
- Each confirmed discrepancy costs extra model calls. See calls/case.

## License

Code: Apache-2.0. Patram 1.5 is © BharatGen, Apache-2.0.
