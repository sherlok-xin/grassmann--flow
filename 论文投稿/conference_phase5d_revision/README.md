# Stop-token study: review copy

The anonymous English paper is main.pdf. SUPPLEMENT.md contains per-start comparisons, older controls and cost details, separate from the manuscript. This directory is self-contained for typesetting and aggregate analysis. No external project paths, checkpoints, downloads or GPUs are needed.

## Build and reproduce

From this directory:

    make                        # latexmk, pdfLaTeX, BibTeX
    make audit                  # standard library; no inference
    make tables                 # regenerate tables/*.tex and SUPPLEMENT.md
    make plots                  # regenerate figure data, vector PDFs/SVGs and 600 dpi previews
    make                        # recompile after regeneration

The last two generation targets can also be invoked together as `make regenerate`. Use a scratch copy if comparing regenerated files against the distributed ones. Tested with Python 3.10, NumPy 2.2.6, Matplotlib 3.10.9 and DejaVu Sans. Only plots require NumPy and Matplotlib. A standard TeX Live installation suffices for compiling the archived tables and four PDFs. The unmodified Springer LLNCS class v2.21 and splncs04.bst are included (Springer, CC BY 4.0; https://ctan.org/pkg/llncs). No conference-specific submission or anonymity policy is assumed.

## Read-only audit

1. Check the response target after masking (151645), native end (151643) and actual decoder stop set (both). Compare the effective output rows, any biases, tie handling and ID-specific processors. The archived scan reports 94 equal teacher rows with a lower ID. The label is inaccessible to unmodified first-index argmax; this is not a ban on all stopping.
2. Reconcile the two decompositions against the rescored total, then compare the primary NLL against that rescore separately. Check all 35 students, 16 teacher records, 84 paired rows and sample SDs. The original primary losses are never replaced by rescoring. Intervals come from archived paired document draws, not simulated training seeds.
3. Check the two matched 128-prompt teacher panels. The default audit reads aggregate prefix counts only. If the private output directory is available, run `python3 -B audit.py --outputs /path/to/phase5d`. It verifies SHA-256 for eight saved generation files, aligns document IDs, removes the accepted terminal ID, and checks token-by-token prefix equality and cap counts. It does not regenerate text or reload adapters. Raw documents and predictions are intentionally excluded.

## Evidence map

- evidence/head_audit.json and teacher_gate.json: pinned base rows, calibration and development decisions. The active adapter check belongs to the original study.
- teacher_dev, dev_pairs and bound: Table 1 and the diagnostic bound. teacher_test, teacher_pairs and prefix_audit: Fig. 2 and post hoc replay.
- students, paired and component_intervals: Figs. 3–4 and Tables 2–3. Scores are nats per response target. In students.csv, nll is primary and total is the component rescore. The column hazard is binary loss for the designated ID only. The conditional column excludes only that ID. Contributions use the full denominator. ROUGE-L is on 0–1 except Fig. 2 (×100).
- results_multiseed, literature_selection, *_confirmation, teacher_pair (singular), timing and budget supply supplementary comparisons. Historical rows reused in the intervention are not additional replications. The study ledger covers the follow-up alone.
- figures/make_figures.py implements the supplied vector designs. Its small horizontal offsets in Fig. 4 distinguish coincident points; only vertical coordinates encode NLL. Data are rounded only for display.

The bundle reproduces reporting, not model training. Keep private files outside this directory. Check venue rules and exclude internal editorial notes when preparing an anonymous submission.
