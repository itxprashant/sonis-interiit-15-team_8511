#!/bin/bash
# Build the Part 3 architecture report: Graphviz figures, then XeLaTeX (twice, for the contents).
set -e
cd "$(dirname "$0")"
for f in figures/*.dot; do dot -Tpdf "$f" -o "${f%.dot}.pdf"; done
xelatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
xelatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
cp main.pdf part3_architecture.pdf
echo "built part3_architecture.pdf ($(pdfinfo main.pdf | grep Pages))"
