#!/bin/bash
# Build PROJECT_REPORT.pdf and PRESENTATION_SCRIPT.pdf from PROJECT_REPORT.md.
# Needs pandoc and Google Chrome. Run from anywhere: bash presentation/build_pdfs.sh
set -euo pipefail
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT

render() {  # markdown file -> pdf
  pandoc "$1" -s --embed-resources --resource-path=. -c report.css -o "$TMP/page.html"
  "$CHROME" --headless --disable-gpu --user-data-dir="$TMP/chrome" --no-pdf-header-footer \
    --print-to-pdf="$PWD/$2" "$TMP/page.html" 2>/dev/null
  echo "wrote presentation/$2"
}

render PROJECT_REPORT.md PROJECT_REPORT.pdf

# The script PDF: the report's "Three-minute script" section and the charts it refers to.
{
  printf -- '---\ntitle: "Compute-Efficient DUST: three-minute script"\n'
  sed -n 's/^subtitle: /subtitle: /p' PROJECT_REPORT.md
  printf -- '---\n\n'
  awk '/^## Three-minute script/{on=1} /^## 2\. /{on=0} on' PROJECT_REPORT.md \
    | sed 's/^## Three-minute script/## Script/'
  printf '\n## Charts for parts 4 to 6\n\n'
  printf '![Part 4: exact credit inside a block, validation loss over training time.](figures/exact-credit.png)\n\n'
  printf '![Parts 5 and 6: every multi-seed loss comparison. Rows cannot be added.](figures/all-loss-results.png)\n'
} > "$TMP/script.md"
cp "$TMP/script.md" ./.script.md && trap 'rm -rf "$TMP" ./.script.md' EXIT
render .script.md PRESENTATION_SCRIPT.pdf
