"""Read the plotted points of Figure 5 (page 10) and Figure 7 (page 12) from the article PDF.

Reads sources/10.3390--s18030904.pdf with PyMuPDF and writes
  - Sensors-2018-PMC5876601-10.3390--s18030904-urban-area-detection-scatter.csv: one row per plotted marker
    (figure, panel, method, dot = drawing order, PDF x/y of the marker centre, TPR and FPR read off the axes)
  - axes.csv: the tick marks used to calibrate each panel (PDF position, printed label) and the calibration residual

Each panel is a MATLAB-style scatter plot (TPR on x, FPR on y) with one marker colour per method:
green triangle, blue triangle, magenta diamond, yellow plus, red circle. The last marker of each colour is the
legend entry (it lies inside the legend box) and is left out. A marker's position is the centre of its
bounding box (for the yellow plus, the crossing of its two strokes). Axis values come from a straight line
fitted through the tick marks and their printed labels.

Run:  python extract_figure_points.py
"""
import csv
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s18030904.pdf"
OUT = HERE / "Sensors-2018-PMC5876601-10.3390--s18030904-urban-area-detection-scatter.csv"

FIGURES = {"Figure 5": 10, "Figure 7": 12}          # figure -> PDF page (1-based)
COLOURS = {(0, 1, 0): "green", (0, 0, 1): "blue", (1, 0, 1): "magenta", (1, 1, 0): "yellow", (1, 0, 0): "red"}
METHODS = {  # panel -> colour -> legend text of the figure
    "left": {"green": "VWRD", "blue": "PCA+SVM", "magenta": "DCNN+SVM", "yellow": "CNN", "red": "Proposed Method"},
    "right": {"green": "Method in [13]", "blue": "Method in [15]", "magenta": "Method in [16]",
              "red": "Proposed Method"},
}


def segments(page):
    """Black straight segments (x0, y0, x1, y1)."""
    out = []
    for d in page.get_drawings():
        if d.get("color") is None or tuple(int(c) for c in d["color"]) != (0, 0, 0):
            continue
        for it in d["items"]:
            if it[0] == "l":
                out.append((it[1].x, it[1].y, it[2].x, it[2].y))
    return np.array(out)


def panel_axes(page, words):
    """For the left and right panel: x tick (pt, value) list and y tick list, from ticks + labels."""
    seg = segments(page)
    horiz = seg[(seg[:, 1] == seg[:, 3]) & (np.abs(seg[:, 2] - seg[:, 0]) > 100) & (np.abs(seg[:, 2] - seg[:, 0]) < 250)]
    base = sorted({(round(s[0], 2), round(s[1], 2), round(s[2], 2)) for s in horiz if s[1] < 300})
    # the long horizontal lines of the two panels (the figure panels are in the top half of both pages)
    ybase = max(b[1] for b in base)
    frames = sorted({(b[0], b[2]) for b in base if abs(b[1] - ybase) < 0.01})
    res = {}
    for name, (xl, xr) in zip(("left", "right"), frames):
        short = seg[(np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]) < 3)]
        xt = sorted({round(s[0], 3) for s in short if s[0] == s[2] and abs(s[1] - ybase) < 0.01 and xl < s[0] < xr + 0.01})
        yt = sorted({round(s[1], 3) for s in short if s[1] == s[3] and abs(s[0] - xl) < 0.01})
        ytop = min(s[1] for s in short if s[1] == s[3] and abs(s[0] - xl) < 0.01)
        yt = [y for y in yt]
        xticks, yticks = [], []
        for x in xt:
            lab = [w for w in words if abs((w[0] + w[2]) / 2 - x) < 3 and ybase < w[1] < ybase + 12]
            if lab:
                xticks.append((x, float(lab[0][4])))
        for y in yt:
            lab = [w for w in words if abs((w[1] + w[3]) / 2 - y) < 3 and xl - 30 < w[2] < xl]
            if lab:
                yticks.append((y, float(lab[0][4])))
        res[name] = {"frame": (xl, xr, ytop, ybase), "x": xticks, "y": yticks}
    return res


def fit_axis(ticks):
    pos = np.array([t[0] for t in ticks])
    val = np.array([t[1] for t in ticks])
    b, a = np.polyfit(pos, val, 1)                  # value = a + b * pos
    return a, b, float(np.abs(val - (a + b * pos)).max())


def markers(page):
    """colour -> list of (x, y) marker centres in drawing order."""
    by = {}
    for d in page.get_drawings():
        col = d.get("color")
        if col is None:
            continue
        k = tuple(int(c) for c in col)
        if k not in COLOURS:
            continue
        r = d["rect"]
        by.setdefault(COLOURS[k], []).append((r.x0, r.y0, r.x1, r.y1))
    out = {}
    for c, rows in by.items():
        if c == "yellow":                              # plus = a horizontal and a vertical stroke
            pts = []
            for i in range(0, len(rows), 2):
                h, v = rows[i], rows[i + 1]
                if h[1] != h[3]:
                    h, v = v, h
                assert abs((h[0] + h[2]) / 2 - v[0]) < 1e-3 and v[1] <= h[1] <= v[3], "plus strokes do not cross"
                pts.append((v[0], h[1]))
            out[c] = pts
        else:
            out[c] = [((r[0] + r[2]) / 2, (r[1] + r[3]) / 2) for r in rows]
    return out


def legend_boxes(page):
    """White legend boxes (filled shapes of 20-120 pt, drawn over the plot)."""
    boxes = []
    for d in page.get_drawings():
        if d.get("fill") is not None and tuple(int(c) for c in d["fill"]) == (1, 1, 1):
            r = d["rect"]
            if 20 < r.width < 120 and 20 < r.height < 120:
                boxes.append(r)
    return boxes


def main():
    doc = fitz.open(PDF)
    rows, axrows = [], []
    for fig, pno in FIGURES.items():
        page = doc[pno - 1]
        words = page.get_text("words")
        axes = panel_axes(page, words)
        legends = legend_boxes(page)
        cal = {}
        for name, ax in axes.items():
            ax_x, bx, rx = fit_axis(ax["x"])
            ay, by, ry = fit_axis(ax["y"])
            cal[name] = (ax_x, bx, ay, by)
            for t in ax["x"]:
                axrows.append([fig, name, "x", f"{t[0]:.3f}", t[1], f"{rx:.2e}"])
            for t in ax["y"]:
                axrows.append([fig, name, "y", f"{t[0]:.3f}", t[1], f"{ry:.2e}"])
        for colour, pts in markers(page).items():
            for panel in ("left", "right"):
                xl, xr, _, _ = axes[panel]["frame"]
                if colour not in METHODS[panel]:
                    continue
                inp = [(x, y) for x, y in pts if xl <= x <= xr]
                data = [(x, y) for x, y in inp if not any(b.x0 <= x <= b.x1 and b.y0 <= y <= b.y1 for b in legends)]
                ax_x, bx, ay, by = cal[panel]
                for i, (x, y) in enumerate(data, 1):
                    rows.append({"figure": fig, "page": pno, "panel": panel, "method": METHODS[panel][colour],
                                 "colour": colour, "dot": i, "x_pt": f"{x:.4f}", "y_pt": f"{y:.4f}",
                                 "TPR": f"{ax_x + bx * x:.5f}", "FPR": f"{ay + by * y:.5f}"})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(HERE / "axes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["figure", "panel", "axis", "pdf_position_pt", "label", "fit_residual"])
        w.writerows(axrows)
    n = {}
    for r in rows:
        n[(r["figure"], r["panel"], r["method"])] = n.get((r["figure"], r["panel"], r["method"]), 0) + 1
    for k, v in n.items():
        print(*k, v)
    print(f"wrote {len(rows)} markers to {OUT.name}")


if __name__ == "__main__":
    main()
