# Regeneration is opt-in. A PDF build needs only a standard TeX installation.
.PHONY: all audit tables plots regenerate
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

audit:
	python3 -B audit.py

tables:
	python3 -B make_tables.py
	python3 -B make_supplement.py

plots: audit
	python3 -B figures/prepare_figure_data.py
	SOURCE_DATE_EPOCH=1797638400 python3 -B figures/make_figures.py

regenerate: tables plots
