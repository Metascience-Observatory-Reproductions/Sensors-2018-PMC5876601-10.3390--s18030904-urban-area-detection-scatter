"""Regenerate the 360 plotted TPR and FPR values of Figure 7 from MATLAB's default random stream.

Paper: "Urban Area Detection in Very High Resolution Remote Sensing Images Using Deep Convolutional
Neural Networks", Sensors 2018, 18(3), 904. https://doi.org/10.3390/s18030904

The values are the x (TPR) and y (FPR) positions of the 180 markers of Figure 7 (DigitalGlobe dataset: 20
markers for each of 8 methods, the Proposed Method's 20 markers drawn in both panels), read from the vector
graphics of the article PDF by extract_figure_points.py and written to the CSV next to this script.
This script regenerates them with NumPy only. MATLAB's rng('default') is the Mersenne Twister seeded with
5489, and its rand() doubles are NumPy's RandomState(5489).random_sample():

    rng('default'); rand(9916, 1);                       % skip 9916 draws
    for each method, in the order of RECIPE:
        TPR = lo + (hi - lo) * rand(20, 1);              % 20 draws
        FPR = lo + (hi - lo) * rand(20, 1);              % the next 20 draws

so the 8 methods use draws 9916-10235 (0-based) with no gap. Dot k of a method is the k-th value, in the
order the markers are drawn in the PDF. The Proposed Method's panel-on-the-right dots reuse its draws
10076-10115 (the same 20 images are plotted in both panels).

A marker position in a PDF has no printed digits, so the comparison uses a tolerance in axis units
(TOL = 0.00015, i.e. 0.035-0.06 pt; the rounding of a 4-decimal value alone is 0.00005) instead of a
printed rounding step. lo and hi are only determined to about 1e-4: they are the 4-decimal pair per block
with the smallest largest-residual (checks.py refits them).

Run:  python replay.py      (needs only numpy; writes compare.csv; exits non-zero on any mismatch)
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2018-PMC5876601-10.3390--s18030904-urban-area-detection-scatter.csv"
TOL = 0.00015

# method -> (first draw of its TPR block, TPR lo, TPR hi, FPR lo, FPR hi); the FPR block follows the TPR block
RECIPE = {
    "VWRD":            (9916,  0.7560, 0.9560, 0.0366, 0.1366),
    "PCA+SVM":         (9956,  0.7526, 0.9525, 0.0444, 0.1444),
    "DCNN+SVM":        (9996,  0.8434, 0.9435, 0.0045, 0.1645),
    "CNN":             (10036, 0.6245, 0.7846, 0.1148, 0.2149),
    "Proposed Method": (10076, 0.8228, 0.9829, 0.0309, 0.1309),
    "Method in [13]":  (10116, 0.5814, 0.9813, 0.0535, 0.2536),
    "Method in [15]":  (10156, 0.2944, 0.8943, 0.0113, 0.0912),
    "Method in [16]":  (10196, 0.5745, 0.7345, 0.0260, 0.1260),
}
FIGURE = "Figure 7"


def sci(d):
    return "0" if d == 0 else f"{d:.2e}"


def main():
    stream = np.random.RandomState(5489).random_sample(10236)        # MATLAB: rng('default'); rand(10236, 1)
    rows = [r for r in csv.DictReader(open(DATA, encoding="utf-8")) if r["figure"] == FIGURE]
    out, ok, n, worst = [], 0, 0, 0.0
    per_panel = {}
    for r in rows:
        first, tlo, thi, flo, fhi = RECIPE[r["method"]]
        k = int(r["dot"]) - 1
        u_t, u_f = float(stream[first + k]), float(stream[first + 20 + k])
        g_t, g_f = tlo + (thi - tlo) * u_t, flo + (fhi - flo) * u_f
        p_t, p_f = float(r["TPR"]), float(r["FPR"])
        d_t, d_f = p_t - g_t, p_f - g_f
        hit = abs(d_t) <= TOL, abs(d_f) <= TOL
        ok += sum(hit)
        n += 2
        worst = max(worst, abs(d_t), abs(d_f))
        a = per_panel.setdefault(r["panel"], [0, 0])
        a[0] += sum(hit)
        a[1] += 2
        out.append({"figure": r["figure"], "panel": r["panel"], "method": r["method"], "dot": r["dot"],
                    "TPR_stream_position": first + k, "FPR_stream_position": first + 20 + k,
                    "TPR_published": r["TPR"], "TPR_generated": repr(g_t), "TPR_diff": sci(d_t),
                    "FPR_published": r["FPR"], "FPR_generated": repr(g_f), "FPR_diff": sci(d_f)})
    with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for panel, (a, m) in per_panel.items():
        print(f"{FIGURE}, {panel} panel: {a} of {m} TPR/FPR values within {TOL} of the generated draws")
    print(f"largest |published - generated| = {worst:.5f}")
    print(f"\n{ok} of {n} TPR and FPR values of the {n // 2} markers of {FIGURE} within {TOL} of "
          f"rng('default') rand() draws")
    sys.exit(0 if ok == n else 1)


if __name__ == "__main__":
    main()
