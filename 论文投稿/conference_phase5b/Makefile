.PHONY: all figures clean
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
figures:
	MPLCONFIGDIR=/tmp/phase5b-matplotlib python3 scripts/build_results.py
clean:
	latexmk -c main.tex
