# PDF and source QA — 1 December 2026

Final output: `main.pdf`, **14 pages**, including appendices and references. Eight tables, three vector result figures, seven numbered equations and twelve bibliography entries. Source evidence commit: `3f4368f27cb26a8c3509c27bdca6e4adda735445`.

Build: `make figures` followed by `make` (latexmk, pdfLaTeX and BibTeX). Final TeX log has no overfull/underfull boxes, unresolved citations/references or LaTeX warnings. The optional Matplotlib Axes3D import emits an environment warning; these are two-dimensional plots and all three PDFs build normally. Official `svproc` class/style hashes match the downloaded archive. Its page size, text area and body font are unchanged.

All fourteen pages were rasterized at 1500-pixel page height and visually inspected. Modified pages were rerendered after corrections; unchanged final pages were verified pixel-identical to inspected renders. QA renders stay outside the committed package. Final PDF SHA256 and machine checks are in `metadata/release_check.json`.

| Page | Inspection |
|---|---|
| 1 | Full working title, anonymous placeholder, abstract and introduction readable; no overlap. |
| 2 | Introduction effects and related-work references render cleanly. |
| 3 | Target, objective and projection equations readable, numbered and within margins. |
| 4 | KL decomposition, weighting equivalence and logit inequality intact; no equation clipping. |
| 5 | Partition table, teacher setting and LR grid readable. Long projection names wrap correctly. |
| 6 | Screen table and development-selection/evaluation details readable; temperature/strength symbols intact. |
| 7 | Three-seed summary complete; small table font remains readable; no clipped signs or SDs. |
| 8 | Paired-NLL figure has all twelve data points; legend moved above the axes to eliminate overlap. |
| 9 | ROUGE forest plot has all nine pairs and intervals, complete labels and percentage-point units. |
| 10 | Control and optimization tables have complete rows and positive/negative signs. Whitespace retained to keep cost floats before limitations. |
| 11 | Cost tables and vector bar chart are together, with CE-cache and ATKD-probe caveats visible. |
| 12 | Limitations and conclusion precede the appendix; no figure interrupts the conclusion. |
| 13 | All fifteen primary per-seed rows and three exact revision hashes readable. |
| 14 | Exploratory boundary ends clearly; all twelve reference entries fit with working line breaks. |

Long revision hashes initially caused horizontal overflow; breakable URL text resolved it. A figure legend initially overlapped a KD point; it is now outside the data area. A float barrier keeps cost material before limitations. No numeric value or source evidence was changed by these layout fixes.

`pdfimages -list` reports **zero raster image objects** in each figure and the complete manuscript. Figure text uses embedded DejaVu Sans TrueType; body/equation fonts are embedded Type 1. No Type 3 font is present. All plots are generated from the copied real CSVs by `scripts/build_results.py`. The script checks source hashes, endpoint gains, paired comparisons, bootstrap point effects and sample SDs. Partition/screen tables are generated from hash-verified frozen JSON. No training, checkpoint evaluation or model selection was run.

The manuscript is an author-review deliverable, not an uploaded submission. Anonymous author fields remain placeholders. The official website's conflicting deadlines are recorded in README.md; no submission or payment action was performed.

A clean rebuild using only the 52 staged deliverable files also passed, including CSV/JSON regeneration; extracted PDF text is identical to the delivered PDF. Original vendor class/BST files and copied CSV/BibTeX metadata retain upstream whitespace and CRLF where present for byte-identical provenance; authored manuscript/script/table whitespace checks passed.
