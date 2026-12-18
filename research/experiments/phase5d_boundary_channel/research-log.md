# Decision log

2026-12-18: The 5C adapter has no top-1 gold end in either 256-document
development diagnostic. The matching gate experiment cannot establish
whether the apparent weakness of this teacher is distributed across
tokens. Lock the decomposition and the output-only intervention. Preserve
the 5C archive; no changes to its test selection or receipts.

The first 16-document smoke applied an equality check for the original
head to a deliberately shifted logit. Retained and charged. Restricting the
check to the unmodified head yielded agreement with a separately installed
forward hook (eight prompts; absolute document-total errors below 0.000003).
Both fits passed and were committed at fc351cc before student updates.
The three real two-update probes took 16.63 GiB peak each and remained
finite with clipping on every step. Launch order: SAMSum first, optional
single Smol pair if admitted, then freeze all student hashes and evaluate.
No use of new test scores to gate any follow-up. Check outputs/phase5d
receipts, not this launch note, for completion.
