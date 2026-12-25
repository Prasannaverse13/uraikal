"""Narration for the Uraikal demo video, one entry per scene."""
VOICE = "en-IN-NeerjaNeural"
RATE = "+10%"

SCENES = [
    ("hook",
     "A truck is stopped at a GST checkpoint. One digit in the vehicle number doesn't match "
     "the lorry receipt. The goods are detained."),
    ("papers",
     "Every consignment in India travels with three papers: the tax invoice, the e-way bill, and the "
     "lorry receipt. Filled in by busy clerks, photographed on phones."),
    ("problem",
     "Reading them is not the hard part. Knowing when the reading is wrong, is. "
     "So we built for one goal. Zero silent errors."),
    ("name",
     "Meet Uraikal. In Tamil, uraikal is the touchstone goldsmiths rub gold on, to test it. "
     "Uraikal tests every value before trusting it."),
    ("pipeline",
     "Patram one point five does all the reading. It reads each page twice, independently: as "
     "structured fields, and as a verbatim transcript in a different order. Where they disagree, "
     "Patram gets a targeted question, and may answer unreadable. Then it spells the value out, "
     "character by character."),
    ("trust",
     "A value is trusted only when the reads agree, or the page proves it: line items that add up, "
     "amount in words that matches, a valid GSTIN checksum. Twenty GST rules run only on trusted values. "
     "And before accusing anyone, Patram double checks the evidence."),
    ("verdicts",
     "The answer is one of three. Clear. Discrepancy, naming the exact rule. "
     "Or review, naming the field to check. Uraikal never guesses."),
    ("demo",
     "A real Patram run, with a planted error: line three's multiplication is off by ten thousand rupees. "
     "Uraikal flags exactly that line, and all thirty one fields it read are correct."),
    ("results",
     "On sixty unseen consignments, with thirteen kinds of fault and phone photo damage, plain single "
     "read extraction made thirty six silent errors. Uraikal made six. Six times fewer. "
     "It caught ninety four percent of faulty consignments, and passed none as clear."),
    ("repro",
     "Every Patram answer is recorded. One command reproduces these numbers, with no GPU."),
    ("close",
     "Still hard: misreads Patram repeats on every read, like swapped letters in a GSTIN. "
     "Next: zoomed re-reads and handwritten bilties. "
     "Uraikal. Zero silent errors. Built for Bharat."),
]
