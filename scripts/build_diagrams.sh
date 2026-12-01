#!/usr/bin/env bash
# Compile the TikZ figures in report/diagrams/src to report/diagrams/pdf (vector, for LaTeX)
# and report/diagrams/png (300 dpi, for Office files, slides and the web).
# LaTeX auxiliary files go to outputs/diagrams_build (ignored by Git).
# Usage: bash scripts/build_diagrams.sh            # every figure
#        bash scripts/build_diagrams.sh pipeline   # selected figures
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
dia="$root/report/diagrams"
build="$root/outputs/diagrams_build"
mkdir -p "$build" "$dia/pdf" "$dia/png"
cd "$dia/src"
for tex in *.tex; do
  [ "$tex" = "diagram_style.tex" ] && continue
  name="${tex%.tex}"
  if [ "$#" -gt 0 ] && [[ ! " $* " == *" $name "* ]]; then continue; fi
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory "$build" "$tex" > "$build/$name.stdout" \
    || { echo "FAILED: $name (see $build/$name.log)"; exit 1; }
  cp "$build/$name.pdf" "$dia/pdf/$name.pdf"
  pdftoppm -png -r 300 -singlefile "$dia/pdf/$name.pdf" "$dia/png/$name"
  echo "built pdf/$name.pdf and png/$name.png"
done
