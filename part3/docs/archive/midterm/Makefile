# Local build of the mid-term report (XeLaTeX, as on Overleaf). Overleaf builds main.tex itself; this is for local preview.
#   make          build build/main.pdf (xelatex + bibtex via latexmk)
#   make view     build, then open the PDF
#   make final    build without TODOs -> build/final/main.pdf
#   make watch    rebuild whenever a source file changes
#   make clean    delete build/
LATEXMK := latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build
SRC     := main.tex preamble.tex references.bib $(wildcard sections/*.tex) $(wildcard logos/*)

.PHONY: all pdf final view watch clean
all: pdf
pdf: build/main.pdf

build/main.pdf: $(SRC)
	BIBINPUTS=.: BSTINPUTS=.: $(LATEXMK) main.tex
	@echo "-> $@"

view: pdf
	@xdg-open build/main.pdf >/dev/null 2>&1 || echo "open build/main.pdf"

watch:
	BIBINPUTS=.: BSTINPUTS=.: $(LATEXMK) -pvc -view=none main.tex

clean:
	rm -rf build

final: $(SRC)
	@mkdir -p build/final
	sed 's/^\\newif\\ifshowtodos \\showtodostrue/\\newif\\ifshowtodos \\showtodosfalse/' main.tex > main_final.tex
	BIBINPUTS=.: BSTINPUTS=.: latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build/final main_final.tex; rc=$$?; rm -f main_final.tex; exit $$rc
	@echo "-> build/final/main_final.pdf"
