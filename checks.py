"""Supporting observations that need no generator beyond the stream replay.py uses (NumPy only).

Run:  python checks.py
Reads the CSV written by extract_figure_points.py, axes.csv, tables.csv (extract_tables.py) and compare.csv.
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "Sensors-2018-PMC5876601-10.3390--s18030904-urban-area-detection-scatter.csv"
TOL = 0.00015
METHODS = ["VWRD", "PCA+SVM", "DCNN+SVM", "CNN", "Proposed Method", "Method in [13]", "Method in [15]", "Method in [16]"]
FIRST = dict(zip(METHODS, [9916, 9956, 9996, 10036, 10076, 10116, 10156, 10196]))   # first draw of the TPR block
# Table 6 names of the same methods
T6 = {"VWRD": "VWRD [23]", "PCA+SVM": "PCA + SVM", "DCNN+SVM": "DCNNs + SVM", "CNN": "CNN-2 [36]",
      "Proposed Method": "Proposed method", "Method in [13]": "Method in [13]", "Method in [15]": "Method in [15]",
      "Method in [16]": "Method in [16]"}

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
tables = list(csv.DictReader(open(HERE / "tables.csv", encoding="utf-8")))
stream = np.random.RandomState(5489).random_sample(300_000)


def dots(fig, method, panel=None):
    sel = [r for r in rows if r["figure"] == fig and r["method"] == method and (panel is None or r["panel"] == panel)]
    return sel


def best_windows(y, n, thr=TOL):
    """Start positions of the n-draw windows of `stream` that fit y by lo + (hi-lo)*u within thr; plus best |r|."""
    ys = (y - y.mean()) / y.std()
    c = np.correlate(stream, ys, "valid")
    cs, cs2 = np.cumsum(np.r_[0, stream]), np.cumsum(np.r_[0, stream ** 2])
    m = (cs[n:] - cs[:-n]) / n
    v = (cs2[n:] - cs2[:-n]) / n - m ** 2
    r = c / n / np.sqrt(v)
    hits = []
    for k in np.flatnonzero(np.abs(r) > 0.95):
        u = stream[k:k + n]
        co = np.linalg.lstsq(np.c_[np.ones(n), u], y, rcond=None)[0]
        if np.abs(y - co[0] - co[1] * u).max() <= thr:
            hits.append(int(k))
    return hits, float(np.abs(r).max()), np.sort(np.abs(r))[-2]


print("1. Reading the PDF")
ax = list(csv.DictReader(open(HERE / "axes.csv")))
for fig in ("Figure 5", "Figure 7"):
    n = {}
    for r in rows:
        if r["figure"] == fig:
            n[r["method"]] = n.get(r["method"], 0) + 1
    res = max(float(a["fit_residual"]) for a in ax if a["figure"] == fig)
    print(f"   {fig}: {sum(n.values())} markers, {sorted(set(n.values()))} per method and panel; "
          f"largest tick residual of the axis calibration {res:.2e} axis units")

print("\n2. Uniform range of each block (free least-squares fit, lo + (hi - lo) * u; Figure 7)")
fits = {}
for m in METHODS:
    for j, q in enumerate(("TPR", "FPR")):
        s = FIRST[m] + 20 * j
        d = dots("Figure 7", m)
        y = np.mean([[float(r[q]) for r in d if r["panel"] == p] for p in {r["panel"] for r in d}], axis=0)
        u = stream[s:s + 20]
        co = np.linalg.lstsq(np.c_[np.ones(20), u], y, rcond=None)[0]
        res = np.abs(y - co[0] - co[1] * u).max()
        fits[(m, q)] = (co[0], co[1], res)
        print(f"   {m:16s} {q} draws {s}-{s + 19}: {co[0]:.4f} + {co[1]:.4f} u  (hi = {co[0] + co[1]:.4f}, "
              f"largest residual {res:.1e})")

dev = max(abs(f[1] - round(f[1], 2)) for f in fits.values())
print(f"   largest distance of a width from the nearest multiple of 0.01: {dev:.5f}; widths: "
      + ", ".join(f"{round(f[1], 2):g}" for f in fits.values()))

print("\n3. Controls: every 20-draw window of seed 5489, positions 0-299,979, against each Figure 7 block")
tot = 0
for m in METHODS:
    for j, q in enumerate(("TPR", "FPR")):
        d = dots("Figure 7", m, "right" if m in METHODS[5:] else "left")
        y = np.array([float(r[q]) for r in d])
        hits, rmax, r2 = best_windows(y, 20)
        tot += len(hits)
        print(f"   {m:16s} {q}: windows within {TOL}: {hits}; next-best |r| {r2:.3f}")
print(f"   total: {tot} windows for 16 blocks (each block's own position only)")

print("\n4. Figure 5 (page 10, 100 markers per method and panel; 9 groups x TPR, FPR)")
best = []
for m in METHODS:
    for p in ("left", "right"):
        d = dots("Figure 5", m, p)
        if not d:
            continue
        for q in ("TPR", "FPR"):
            y = np.array([float(r[q]) for r in d])
            hits, rmax, _ = best_windows(y, 100, thr=0.005)
            best.append(rmax)
            print(f"   {p:5s} {m:16s} {q}: best |r| over 100-draw windows {rmax:.3f}; windows within 0.005: {len(hits)}")
print(f"   largest |r| of the {len(best)} columns: {max(best):.3f} (a reproduced Figure 7 block: 1.000)")

print("\n5. The Proposed Method's 20 markers in the left and right panels of Figure 7")
a, b = dots("Figure 7", "Proposed Method", "left"), dots("Figure 7", "Proposed Method", "right")
for q in ("TPR", "FPR"):
    dd = max(abs(float(x[q]) - float(y[q])) for x, y in zip(a, b))
    print(f"   {q}: largest left-right difference {dd:.5f}")

print("\n6. Centre of each block's range against the Table 6 average (Figure 7 blocks, DigitalGlobe)")
t6 = {(t["row"], t["column"]): float(t["value"].replace("±", " ").split()[0]) for t in tables if t["table"] == "Table 6"}
close = 0
for m in METHODS:
    for q in ("TPR", "FPR"):
        lo, b_, _ = fits[(m, q)]
        centre = lo + b_ / 2
        t = t6[(T6[m], q)]
        close += abs(centre - t) <= 3e-4
        print(f"   {m:16s} {q}: centre {centre:.4f}, Table 6 {t:.4f}, difference {centre - t:+.4f}")
print(f"   within 0.0003 of Table 6: {close} of 16 (a Table 6 value unrelated to the centre and spread over a 0.3-wide interval would land that close about 0.2% of the time)")

print("\n7. Table 6 averages against the plotted markers (mean and SD of the 20 markers of the method's panel)")
for m in METHODS:
    d = dots("Figure 7", m, "right" if m in METHODS[5:] else "left")
    s = []
    for q in ("TPR", "FPR"):
        y = np.array([float(r[q]) for r in d])
        s.append(f"{q} mean {y.mean():.4f} (Table 6 {t6[(T6[m], q)]:.4f}), SD {y.std(ddof=1):.4f}")
    print(f"   {m:16s} " + "; ".join(s))

diffs, sds = [], []
for m in METHODS:
    d = dots("Figure 7", m, "right" if m in METHODS[5:] else "left")
    for q in ("TPR", "FPR"):
        y = np.array([float(r[q]) for r in d])
        diffs.append(abs(y.mean() - t6[(T6[m], q)]))
        if m in METHODS[:4] + METHODS[4:5]:
            sds.append(y.std(ddof=1))
pm = [float(t["value"].replace("±", " ").split()[1]) for t in tables
      if t["table"] == "Table 6" and "±" in t["value"]]
print(f"   |mean of markers - Table 6| over the 16 values: {min(diffs):.4f} to {max(diffs):.4f} (all 16 above 0.001: {all(x > 0.001 for x in diffs)})")
print(f"   Table 6 '±' values (supervised methods, {len(pm)}): {min(pm):.4f} to {max(pm):.4f}; SD of the 20 markers of the 5 supervised methods: {min(sds):.4f} to {max(sds):.4f}")

print("\n8. TPR against FPR across the 20 markers of a method")
for fig, n in (("Figure 7", 20), ("Figure 5", 100)):
    out = []
    for m in METHODS:
        for p in ("left", "right"):
            d = dots(fig, m, p)
            if d:
                out.append(np.corrcoef([float(r["TPR"]) for r in d], [float(r["FPR"]) for r in d])[0, 1])
    print(f"   {fig}: r(TPR, FPR) per method and panel: " + ", ".join(f"{x:+.2f}" for x in out))

print("\n9. Tables")
tv = {(t["table"], t["row"], t["column"]): t["value"] for t in tables}
same = sum(tv[("Table 2", r, c)] == v for (t, r, c), v in tv.items() if t == "Table 4")
n4 = sum(1 for (t, _, _) in tv if t == "Table 4")
print(f"   Table 4 (DigitalGlobe, n = 15) against Table 2 (Google Earth, n = 21): {same} of {n4} cells identical")
for t5 in ("Table 5",):
    s5 = sum(tv[("Table 2", r, c)] == v for (t, r, c), v in tv.items() if t == t5)
    print(f"   Table 5 against Table 2: {s5} of {n4} cells identical")
rep = [r for r in sorted({r for (t, r, c) in tv if t == "Table 1"})
       if all(tv[("Table 1", r, c)] == tv[("Table 1", "0.65", c)] for (t, r2, c) in tv if t == "Table 1" and r2 == r)]
print(f"   Table 1 rows with the same eight values as eta = 0.65: {rep}")
