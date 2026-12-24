# 3-minute video script: Uraikal

**0:00–0:20 · Hook** (show a truck photo / the three papers side by side)
"Every truck in India carries three papers: an invoice, an e-way bill and a lorry receipt. If one
digit of the vehicle number differs between them, the truck can be stopped and the goods detained.
These papers are filled in by busy clerks, on phones, in a hurry."

**0:20–0:45 · The real problem**
"Reading documents is easy now. Knowing *when the reading is wrong* is the hard part. An AI that
says 'all clear' when the e-way bill has expired is worse than no AI. So we built Uraikal, Tamil
for touchstone, for zero silent errors."

**0:45–1:35 · Demo** (Gradio app, case with a one-digit e-way bill number mismatch)
- Upload invoice, e-way bill and LR → **DISCREPANCY: e-way bill number quoted on LR doesn't match**.
- Show the fields table: every value read twice by Patram 1.5, how it was trusted.
- Second case, stamp over the vehicle number → **REVIEW: vehicle number could not be verified**.
  "It doesn't guess. It tells you exactly what to look at."
- Third case, clean → **CLEAR**, 20 of 20 rules passed.

**1:35–2:15 · How** (the pipeline diagram from the README)
"Patram reads each page twice in two different ways, with abstention switched on. Where the reads
disagree it asks targeted questions and makes Patram spell the value out. We trust a value only when
independent reads agree, or when the page itself proves it: line items add up, the amount in words
matches the figures, GSTIN checksums pass. Twenty GST rules run only on trusted values. And before
accusing anyone, Patram double-checks every value behind the discrepancy."

**2:15–2:45 · Evidence** (results table)
"On 60 unseen consignments with 13 kinds of fault and phone-photo damage, single-pass extraction
makes 36 silent errors. Uraikal makes 6, passes no bad consignment as clear, and still decides 82% of consignments automatically.
Everything is reproducible: one command replays every recorded Patram answer."

**2:45–3:00 · Close**
"What's still hard: misreads Patram repeats on every read, like swapped letters in a GSTIN, and handwritten bilties. Next:
WhatsApp for booking clerks, regional-script LRs. Uraikal. Check before the truck leaves."
