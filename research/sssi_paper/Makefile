PAPER = main
ARXIV_TAR = arxiv_submission.tar.gz

.PHONY: all pdf clean arxiv check

all: pdf

pdf: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex sssi_paper.sty refs.bib
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex
	bibtex $(PAPER)
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(PAPER).tex

arxiv: $(PAPER).pdf
	rm -rf /tmp/sssi_arxiv_pkg $(ARXIV_TAR)
	mkdir -p /tmp/sssi_arxiv_pkg/figs /tmp/sssi_arxiv_pkg/anc
	cp $(PAPER).tex sssi_paper.sty $(PAPER).bbl /tmp/sssi_arxiv_pkg/
	cp figs/*.pdf figs/*.jpg /tmp/sssi_arxiv_pkg/figs/ 2>/dev/null || cp figs/*.pdf /tmp/sssi_arxiv_pkg/figs/
	cp code/sssi_reference.py code/prompts_1000.json /tmp/sssi_arxiv_pkg/anc/
	tar -czf $(ARXIV_TAR) -C /tmp/sssi_arxiv_pkg .
	rm -rf /tmp/sssi_arxiv_pkg
	@echo "Built $(ARXIV_TAR)"

check: $(PAPER).pdf
	@echo "=== Undefined citations / references ==="
	@grep -E "Warning:.*(Citation|Reference)|Undefined" $(PAPER).log || echo "None"
	@echo "=== Overfull hboxes ==="
	@grep -E "Overfull \\\\hbox" $(PAPER).log || echo "None"

clean:
	rm -f $(PAPER).aux $(PAPER).bbl $(PAPER).blg $(PAPER).log $(PAPER).out $(PAPER).toc $(PAPER).pdf $(ARXIV_TAR)
