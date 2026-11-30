"""Read the rendered Dust 10M fit curves at the four shipped population budgets."""

import csv
import hashlib
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


POPULATIONS = (256, 1024, 4096, 16384)
LAYER_TYPES = ("mlp", "q", "k", "v", "head")
SVG_SHA256 = "784373aed0fc409d780390ed11e846cd24266bf039ea38f9e2b2f7ff95db5ab3"


def values(page):
    svg, = re.findall(rb'<figure class="fig" id="fig-5">\s*<div class="plot">\s*(<svg\b.*?</svg>)',
                      page, re.S)
    if hashlib.sha256(svg).hexdigest() != SVG_SHA256:
        raise ValueError("Figure 5 SVG SHA-256 does not match the archived publication")
    panel, = ET.fromstring(svg).findall('g[@data-panel="Dust, 10M tokens"]')
    x_ticks = {int(t.get("data-val")): float(t.get("x")) for t in panel.findall('text[@class="xt"]')}
    y_ticks = {float(t.get("data-val")): float(t.get("y")) for t in panel.findall('text[@class="yt"]')}
    paths = {
        p.get("data-k"): [(float(x), float(y)) for x, y in re.findall(r"[ML]([\d.]+) ([\d.]+)", p.get("d"))]
        for p in panel.findall('path[@class="ln"]')
    }
    series = ("mlp", "q", "k", "v", "lmh")
    if set(paths) != set(series) or panel.findall("circle"):
        raise ValueError("Unexpected series or point markers in the 10M panel")
    for k in POPULATIONS:
        # The SVG traces each fit at ten equally spaced vertices per doubling of K.
        vertex = round(10 * math.log2(k / 64))
        expected_x = x_ticks[64] + (x_ticks[16384] - x_ticks[64]) * math.log2(k / 64) / 8
        row = []
        for name in series:
            x, y = paths[name][vertex]
            if abs(x - expected_x) > 0.1:
                raise ValueError(f"Unexpected vertex for {name} at K={k}: {x}")
            row.append((y_ticks[0.0] - y) / (y_ticks[0.0] - y_ticks[1.0]))
        yield k, *(f"{cosine:.6f}" for cosine in row)


def csv_text(page):
    from io import StringIO

    output = StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("population_k", *LAYER_TYPES))
    writer.writerows(values(page))
    return output.getvalue()


def paper_fits(page):
    return {k: dict(zip(LAYER_TYPES, map(float, row))) for k, *row in values(page)}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: extract_figure5.py HTML_FILE")
    print(csv_text(Path(sys.argv[1]).read_bytes()), end="")
