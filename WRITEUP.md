# Uraikal: zero-silent-error checks for GST consignment paperwork with Patram 1.5

**Track 3: Zero silent errors** · Patram Innovision Hackathon by BharatGen · Code: https://github.com/Prasannaverse13/uraikal

## 1. Problem and user
Every truck carrying goods under GST travels with three papers: a **tax invoice**, an **e-way bill**
and the transporter's **lorry receipt (LR / bilty)**. If they disagree, the goods can be stopped and
detained and penalties levied. Typical mismatches are a vehicle number one digit off, an e-way bill that
expired before booking, or an invoice value that doesn't match the e-way bill. Our user is the
**booking clerk / small consignor / fleet operator** who prepares these papers under time pressure.
Uraikal is a **pre-dispatch check**: photograph the three papers, get a verdict before the truck leaves.
The same check helps goods-inward desks and GST mobile squads triage.

For this user a wrong "all clear" is the worst outcome. So we optimise for **zero silent errors**:
every automatic answer must be right, and anything uncertain must be shown to a person *with the exact field marked*.

## 2. Approach (Patram does all the reading)
1. **Read A**: Patram key-value extraction with a JSON schema per document.
2. **Read B**: an independent, differently worded verbatim transcription (OCR 3.0 style, reversed
   key order, explicit "write null if smudged"). We use Patram's **abstention** throughout.
3. For fields where A ≠ B, or whose value fails validation (e.g. GSTIN checksum): **Read C**, a targeted
   question that may answer UNREADABLE, and **Read D**, "spell it out character by character".
4. **Trust rules.** A value is trusted when A = B and it is well-formed; or when 3 of 4 reads agree; or
   when all reads agree on a value that fails validation (then it really is printed that way); or when
   the page corroborates it (line items × rates add up to the totals; amount in words = grand total).
   **Cross-document checksum rule:** a GSTIN failing its checksum on one document while a valid
   copy one character away sits on the other is treated as a misread, not a fake.
5. **20 deterministic rules** run only on trusted values: GSTIN checksums, CGST+SGST vs IGST for the
   place of supply, invoice arithmetic, words vs figures, e-way bill number format, validity
   (1 day / 200 km), goods booked within validity, and invoice no. / date / value / HSN / GSTINs /
   vehicle no. / e-way bill no. consistent across documents. A rule needing an untrusted value → UNKNOWN.
6. **Confirm before accusing.** Before a DISCREPANCY, Patram re-verifies each value behind the failing rule.
7. **Gate:** confirmed FAIL → DISCREPANCY (names the rule) · all PASS → CLEAR · else → REVIEW.

## 3. Evaluation design
- **Why not public benchmarks:** none contains invoice + e-way bill + LR *sets* with cross-document
  discrepancies, and real documents contain business identifiers we may not use. We therefore built a
  generator (`uraikal/synth.py`): fictitious companies, checksum-valid random GSTINs, 2–3 layouts per
  document, 13 fault types, three difficulty levels (rotation, blur, low-res camera, JPEG, shadow,
  stamps overlapping key fields). Ground truth = every printed value + the rules that must fail.
- **Splits:** dev (30 consignments; 10 run on Patram as a check); test (60 consignments, 180 images,
  40% clean) for reporting only.
- **Baseline:** single Patram extraction per document, all values trusted, same rule engine.
  **Ablations:** dual-read; 2-of-3 vote; Uraikal without verification; full Uraikal.
- **Metrics:** silent errors (missed / false alarm / wrong reason), coverage, catch rate,
  trusted-field precision, calls and seconds per consignment.
- **Reproducibility:** every Patram answer is recorded (`runs/patram_test/cache.jsonl`).
  `python -m uraikal.evaluate --backend replay` re-scores it with no GPU, and `--backend hf` re-runs it live.

## 4. Results (test set, 60 consignments, Patram 1.5 7B, 4-bit on a free Colab T4)
Prompts were frozen before the test run; nothing was tuned on test. All 587 Patram answers are in
`runs/patram_test/cache.jsonl`, and `--backend replay` reproduces this table exactly (0 live calls). Trusted-field precision is measured on the
fields the rules use.

| mode | coverage | silent errors | missed | false alarms | wrong reason | catch rate | trusted-field precision | calls | s/consignment |
|---|---|---|---|---|---|---|---|---|---|
| baseline (1 read) | 100% | **36 (60%)** | 0 | 14 | 22 | 38.9% | 95.2% | 3.0 | 51 |
| dual | 78.3% | 8 (13.3%) | 0 | 4 | 4 | 88.9% | 99.3% | 6.0 | 93 |
| vote (2-of-3) | 85.0% | 11 (18.3%) | 0 | 6 | 5 | 86.1% | 99.1% | 7.4 | ≈99 |
| full_noverify | 83.3% | 8 (13.3%) | 0 | 5 | 3 | 91.7% | 99.3% | 7.9 | 102 |
| **Uraikal (full)** | 81.7% | **6 (10%)** | **0** | 4 | 2 | **94.4%** | **99.4%** | 9.8 | 110 |

Silent errors fall **6x** (36 → 6) for 3.3x the model calls; 11 consignments (18%) go to REVIEW with
the exact field named. No bad consignment was ever passed as CLEAR. By difficulty (Uraikal full):
**clean 0 / 15 silent errors (100% auto-accuracy)**, moderate 2 / 26, hard 4 / 19. Baseline: 11 / 13 / 12.
All 13 fault types were caught; 11 of 13 with the right rule on every case. Dev (10 consignments): full
mode 0 silent errors, baseline 5. Mean latency: 16.9 s per full-page read, 4–5 s per targeted read.

## 5. Failures we found (honest account)
All 6 remaining silent errors share one cause: **Patram repeats the same misread on every prompt, and
then confirms it when asked to verify.** Re-reading cannot catch an error the model makes consistently.
Real examples from the test run (truth → Patram, identical on reads A, B, C and the verify step):
- **GSTIN letter swaps:** `07RGECA4304Q3ZP` → `07RGCEA4304Q3ZP` (the *same* swap on both the invoice and
  the e-way bill); `32CYKCK…` → `32CYCKK…`; `33GUKFN6933Q3Z8` → `33GUKEN6933Q3ZB` (F→E, 8→B). The checksum
  catches every one, but an invalid GSTIN is a real fault type, so Uraikal flags it instead of guessing
  a repair (counted as false alarm / wrong reason).
- **Digit confusion on hard images:** HSN `39172390` → `39172590`; e-way bill no. `…955884` → `…953884`
  and `…066120683` → `…006120683` (3↔5, 6↔0). Cross-document checks then raise a false mismatch.
- **Letter confusion:** vehicle `TN38TK1104` → `IN38TK1104`; invoice ref `VT/26-27/…` → `VI/…`;
  `VAIGAI` → `VAIGAL`, `SAI` → `SAL` (names are not used in rules).
- **Field confusion (most common):** on **44 of 60 lorry receipts** Patram returned the vehicle number as
  the *LR number*. The LR number feeds no rule, so no verdict was affected, but it shows schema
  extraction can mis-map neighbouring labels; any rule using it would need a targeted read.
- **Earlier bugs the pipeline fixed:** number cleaning turned `I090 km` into `90` (values with stray
  letters are now rejected, never repaired); item totals adding up was taken as proof the HSN codes were
  right (HSN codes now need two agreeing reads).
Next fix (not yet run, to avoid tuning on test): when a value fails its checksum or disagrees across
documents, re-read a **zoomed crop** of that field, which changes the input rather than only the prompt.

## 6. Cost and next steps
Cost: 9.8 Patram calls and about 110 s per consignment on a free T4 (4-bit); 6 calls when every read
agrees. An L4 / A100 in BF16 or a vLLM server would be several times faster. Next: handwritten carbon-copy bilties, regional-script LRs,
a WhatsApp front end for booking clerks, and checking against the live e-way bill
portal where the user is authorised.
