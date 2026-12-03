#!/bin/sh
# Builds ../Report.pdf from Report.md. Needs pandoc (e.g. `pip install pypandoc_binary`, which ships one) and
# xelatex with the TeX Gyre fonts.
set -e
cd "$(dirname "$0")"
PANDOC=${PANDOC:-pandoc}
"$PANDOC" Report.md -o ../Report.pdf --pdf-engine=xelatex -H header.tex \
  -V mainfont="texgyrepagella" \
  -V mainfontoptions="Extension=.otf, UprightFont=*-regular, BoldFont=*-bold, ItalicFont=*-italic, BoldItalicFont=*-bolditalic" \
  -V monofont="DejaVu Sans Mono" -V monofontoptions="Scale=0.82" \
  -V geometry:margin=2.1cm -V fontsize=10pt -V colorlinks=true -V linkcolor=black -V urlcolor=blue
