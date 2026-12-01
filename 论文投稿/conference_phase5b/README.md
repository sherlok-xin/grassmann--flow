# Independent summarization manuscript

Working title: Student-Referenced Target Correction for Warm-Start Distillation: A Study in Summarization.

Completed English manuscript: `main.pdf` (14 pages including appendices and references). Editable source: `main.tex`, `references.bib`, `tables/`, `figures/`, and the supplied official class files. Three vector result figures, eight tables and twelve bibliography entries. Author names are anonymous placeholders; no identities have been invented.

## Build

From the repository root:

```sh
make -C 论文投稿/conference_phase5b figures
make -C 论文投稿/conference_phase5b
```

Requires Python 3, numpy, matplotlib, latexmk, pdfLaTeX/BibTeX and standard TeX Live packages (including xurl and placeins). The figure command only reads compact frozen data and computes descriptive summaries. It does not load models, evaluate checkpoints, change selection or launch training. Existing vector figures and tables permit a LaTeX-only rebuild.

## Evidence and scope

Source branch: `research/phase5-ce-reference`. Frozen completed evidence commit: `3f4368f27cb26a8c3509c27bdca6e4adda735445`. Primary source: `research/experiments/phase5b_lightweight_target_correction/`. Byte-identical CSV copies are in `data/`; checksums and settings provenance are in `metadata/`. Original results, frozen evidence, old English/Chinese manuscripts, datasets and checkpoints were not modified. Existing user changes were not included in this manuscript commit.

`CLAIM_AUDIT.md` records the supported claims and boundaries. `CITATION_AUDIT.md` records primary bibliographic sources. `PDF_QA.md` records compilation and page-by-page checks. The stronger NLL result is not presented as consistent ROUGE-L superiority, a universal KD benefit, a Grassmann-specific benefit or a deployment speedup.

## Official template and deadline conflict

Checked 1 December 2026: the [ICMLC homepage](https://icmlc.org/) lists **25 December 2026**, but the [submission page](https://icmlc.org/submission.html) still lists **25 November 2026**. This conflict is unresolved; neither date is assumed authoritative for a submission action. The submission page specifies at least ten pages, with extra page fees above fifteen. The current total is fourteen pages.

The LaTeX archive linked directly by the submission page is [LaTeX.zip](https://icmlc.org/LaTeX.zip). It supplies Springer `svproc` rather than an ICML/ACL or LNCS class. The four required style files are byte-identical to that archive; no page geometry or class modification was made. The official example was compiled before adapting its source. Hashes are in `metadata/template_provenance.json`. Authors should resolve the deadline and author/anonymity requirements before actual submission. No conference account action, upload, payment or contact was made.
