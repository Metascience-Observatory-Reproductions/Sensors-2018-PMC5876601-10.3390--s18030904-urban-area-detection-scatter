"""Overlay the generated values on Figure 7 of the article PDF (the only figure with reproduced points).

Top: the figure as published. Bottom: the same crop with
  - a red ring around every marker that replay.py reproduces (TPR and FPR both within TOL),
  - a black + at the generated value: the generated TPR on the x axis and the generated FPR on the y axis
    (converted to PDF points with the same straight-line axis calibration as extract_figure_points.py),
  - a grey ring around every extracted marker that is not reproduced,
  - a line of text under the figure per reproduced method: its stream positions and constants.

Writes overlays/figure_7_overlay.png. Needs PyMuPDF, NumPy and matplotlib. Run replay.py first: it writes compare.csv.
"""
import csv
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from replay import RECIPE  # noqa: E402  (method -> first draw, TPR lo, hi, FPR lo, hi)

HERE = Path(__file__).resolve().parent
PDF = HERE / "sources" / "10.3390--s18030904.pdf"
DOTS = HERE / "Sensors-2018-PMC5876601-10.3390--s18030904-urban-area-detection-scatter.csv"
OUT = HERE / "overlays"
ZOOM = 6          # render scale (pixels per pt)
TOL = 0.00015     # same tolerance as replay.py
RING = "#d62728"
TEXT_COL = {"green": "#1a9a1a", "blue": "#2020d0", "magenta": "#c000c0", "yellow": "#a08000", "red": "#d62728"}


def main():
    OUT.mkdir(exist_ok=True)
    gen = {(r["panel"], r["method"], r["dot"]): r for r in csv.DictReader(open(HERE / "compare.csv"))}
    pts = [r for r in csv.DictReader(open(DOTS)) if r["figure"] == "Figure 7"]
    d = []
    for r in pts:
        g = gen.get((r["panel"], r["method"], r["dot"]))
        d.append({"panel": r["panel"], "method": r["method"], "colour": r["colour"], "x": float(r["x_pt"]),
                  "y": float(r["y_pt"]), "tpr": float(r["TPR"]), "fpr": float(r["FPR"]),
                  "g_tpr": float(g["TPR_generated"]) if g else None, "g_fpr": float(g["FPR_generated"]) if g else None,
                  "ok": bool(g) and abs(float(g["TPR_diff"])) <= TOL and abs(float(g["FPR_diff"])) <= TOL})
    # axis calibration per panel: pt position as a straight line of the axis value (exact relation in the CSV)
    for panel in ("left", "right"):
        sel = [r for r in d if r["panel"] == panel]
        bx, ax_ = np.polyfit([r["tpr"] for r in sel], [r["x"] for r in sel], 1)      # x_pt = bx * TPR + ax_
        by, ay = np.polyfit([r["fpr"] for r in sel], [r["y"] for r in sel], 1)
        for r in sel:
            r["x_gen"] = bx * r["g_tpr"] + ax_ if r["g_tpr"] is not None else None
            r["y_gen"] = by * r["g_fpr"] + ay if r["g_fpr"] is not None else None

    doc = fitz.open(PDF)
    page = doc[11]
    clip = fitz.Rect(88, 86, 512, 252)
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), clip=clip)
    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)[..., :3]

    ok = [r for r in d if r["ok"]]
    bad = [r for r in d if not r["ok"]]
    worst = max(max(abs(r["tpr"] - r["g_tpr"]), abs(r["fpr"] - r["g_fpr"])) for r in ok)
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 12.9), dpi=130)
    for ax in axes:
        ax.imshow(img, extent=[clip.x0, clip.x1, clip.y1, clip.y0], interpolation="lanczos")
        ax.set_xlim(clip.x0, clip.x1)
        ax.set_ylim(clip.y1, clip.y0)
        ax.axis("off")
    axes[0].set_title("Figure 7 as published", fontsize=12)
    axes[1].set_title(f"Figure 7: {len(ok)} of {len(d)} markers reproduced by MATLAB rng('default'); rand()",
                      fontsize=12)
    ax = axes[1]
    if bad:
        ax.scatter([r["x"] for r in bad], [r["y"] for r in bad], s=70, facecolors="none", edgecolors="0.55",
                   linewidths=0.7)
    ax.scatter([r["x"] for r in ok], [r["y"] for r in ok], s=70, facecolors="none", edgecolors=RING, linewidths=0.8)
    ax.scatter([r["x_gen"] for r in ok], [r["y_gen"] for r in ok], s=22, marker="+", color="black", linewidths=0.7)
    handles = [
        Line2D([], [], ls="", marker="o", mfc="none", mec=RING, label="published marker, reproduced"),
        Line2D([], [], ls="", marker="+", color="black", label="generated value"),
        Line2D([], [], ls="", marker="o", mfc="none", mec="0.55", label="published marker, not reproduced"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=10, frameon=False, bbox_to_anchor=(0.5, 0.150))
    colours = {r["method"]: r["colour"] for r in d}
    y = 0.130
    for m, (first, tlo, thi, flo, fhi) in RECIPE.items():
        fig.text(0.07, y, f"{m}: TPR = {tlo:.4f} + {thi - tlo:.4f} u (draws {first}-{first + 19});  "
                 f"FPR = {flo:.4f} + {fhi - flo:.4f} u (draws {first + 20}-{first + 39})", fontsize=9,
                 color=TEXT_COL[colours[m]], ha="left", va="top")
        y -= 0.0155
    fig.text(0.5, 0.0, f"largest |published - generated| in this figure: {worst:.5f} (TPR or FPR units); "
             f"u = successive rand() draws of rng('default')", ha="center", va="bottom", fontsize=9, color="0.3")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.96, bottom=0.19, hspace=0.10)
    fig.savefig(OUT / "figure_7_overlay.png")
    plt.close(fig)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")), f"{len(ok)} of {len(d)} reproduced")


if __name__ == "__main__":
    main()
