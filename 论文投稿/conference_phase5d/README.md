# Boundary-channel revision

The first page identifies the development-only edition. The final edition
includes the downstream intervention tables only after all test receipts and
their provenance checks. The student results included in both editions
come from the archived original comparison.

From this directory, the compact checkout builds with TeX Live and latexmk:

    env TEXINPUTS=.:../conference_phase5c: BIBINPUTS=.:../conference_phase5c: BSTINPUTS=.:../conference_phase5c: latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

The original class, reference list, style and original-comparison tables
are read from the adjacent conference_phase5c directory. That archived
paper does not need to be rebuilt. New figure: figures/gen_fig_marker.py
reads compact development results and exports a vector PDF. The PNG
fallback is kept under the project output tree only.

[Study record](../../research/experiments/phase5d_boundary_channel/REPORT.md)
and [reproduction](../../research/experiments/phase5d_boundary_channel/provenance.md).
Not submitted. Text, calibration and analysis code were prepared with AI
assistance; authors should check the completed results and venue disclosure rules.
