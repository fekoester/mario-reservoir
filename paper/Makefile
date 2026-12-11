# Build the paper.  Needs a TeX Live with REVTeX 4.2 (Debian/Ubuntu: texlive-publishers).
#   make            -> main.pdf
#   make figures    -> regenerate every figure (needs the ROM and paper/data, see README.md)
#   make arxiv      -> arxiv.tar.gz with main.tex, main.bbl and the figures
PY ?= ../.venv/bin/python

main.pdf: main.tex references.bib $(wildcard figures/*)
	latexmk -pdf -interaction=nonstopmode main.tex

figures:
	cd .. && $(PY) paper/scripts/figures.py

arxiv: main.pdf
	tar czf arxiv.tar.gz main.tex main.bbl figures/*.pdf figures/*.png

clean:
	latexmk -C main.tex
	rm -f arxiv.tar.gz

.PHONY: figures arxiv clean
