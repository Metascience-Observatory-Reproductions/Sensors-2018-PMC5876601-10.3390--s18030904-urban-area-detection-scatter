"""Write the CSV files given to `rngdetect screen`: one column per plotted block of Figure 5 and Figure 7.

figure5_columns.csv   the 18 columns (TPR and FPR of 9 method/panel groups) of Figure 5, 100 values each,
                      in drawing order, as read from the PDF (5 decimals)
figure7_columns.csv   the same for Figure 7 (20 values each), for comparison: it should be found

Run from the repository root:  python screen/make_inputs.py
Then (rngdetect is a separate tool, not needed for anything else here):
    python -m rngdetect.cli screen screen/figure5_columns.csv --jobs 1 --out screen/
    python -m rngdetect.cli screen screen/figure7_columns.csv --jobs 1 --out screen/
(The JSON files in this folder are that output, with the local repository path replaced by <repo>.)
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
rows = list(csv.DictReader(open(next(ROOT.glob("Sensors-*.csv")), encoding="utf-8")))


def write(name, figure):
    cols = {}
    for r in rows:
        if r["figure"] != figure:
            continue
        for q in ("TPR", "FPR"):
            cols.setdefault(f"{figure} {r['panel']} {r['method']} {q}", []).append(r[q])
    n = len(next(iter(cols.values())))
    with open(HERE / name, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(list(cols))
        for i in range(n):
            w.writerow([cols[c][i] for c in cols])
    print("wrote", name, len(cols), "columns of", n)


write("figure5_columns.csv", "Figure 5")
write("figure7_columns.csv", "Figure 7")
