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
- **Splits:** dev (30 consignments, 90 images) for prompt tuning; test (60 consignments, 180 images,
  40% clean) for reporting only.
- **Baseline:** single Patram extraction per document, all values trusted, same rule engine.
  **Ablations:** dual-read; 2-of-3 vote; Uraikal without verification; full Uraikal.
- **Metrics:** silent errors (missed / false alarm / wrong reason), coverage, catch rate,
  trusted-field precision, calls and seconds per consignment.
- **Reproducibility:** every Patram answer is recorded (`runs/patram_test/cache.jsonl`).
  `python -m uraikal.evaluate --backend replay` re-scores it with no GPU, and `--backend hf` re-runs it live.

## 4. Results (test set, 60 consignments, Patram 1.5)
*Fill in from `runs/patram_test/report.json`:*

| mode | coverage | silent errors | missed | false alarms | catch rate | trusted-field precision | calls | s/consignment |
|---|---|---|---|---|---|---|---|---|
| baseline | 100% | | | | | | 3 | |
| dual | | | | | | | 6 | |
| vote | | | | | | | | |
| full_noverify | | | | | | | | |
| **Uraikal (full)** | | | | | | | | |

By difficulty (clean / moderate / hard): *(from the report)*

## 5. Failures we found (honest account)
- **Correlated misreads.** When every prompt makes the *same* mistake (1↔7, 3↔8, 1↔I), re-reading
  cannot catch it. Only validators (checksums, arithmetic, words = figures) can. Fields without a
  validator (invoice numbers, vehicle numbers) remain the main residual risk. *(add real examples)*
- **Number cleaning can hide misreads.** An early version turned `I090 km` into `90`, letting two
  wrong reads "agree". The fix: values with stray letters are now rejected, never repaired.
- **Arithmetic proves numbers, not codes.** Line items adding up does not prove the HSN codes were read
  correctly. HSN codes now need two agreeing reads.
- *(add: Patram-specific behaviours seen on the dev set, e.g. JSON formatting slips, date formats,
  over-abstention on stamped fields)*

## 6. Cost and next steps
Cost: about 6 Patram calls per consignment when reads agree, more only for disputed fields. *(fill in
seconds per consignment on L4 / T4-4bit)*. Next: handwritten carbon-copy bilties, regional-script LRs,
a WhatsApp front end for booking clerks, and checking against the live e-way bill
portal where the user is authorised.
