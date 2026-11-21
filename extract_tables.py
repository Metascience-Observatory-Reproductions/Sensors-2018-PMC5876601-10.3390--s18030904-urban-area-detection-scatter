"""Transcribe Tables 1-6 of the article from its JATS XML (sources/10.3390--s18030904.xml) into tables.csv.

Columns: table, row (the first column of the table: eta, or the method), column (the paper's own column
names; Tables 1, 2, 4 and 5 have two header rows, "Before P.P. TPR" etc.), value (as printed).

Run:  python extract_tables.py
"""
import csv
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
XML = HERE / "sources" / "10.3390--s18030904.xml"


def text(e):
    return " ".join("".join(e.itertext()).split())


def main():
    root = ET.parse(XML).getroot()
    out = []
    for tw in root.iter("table-wrap"):
        label = text(tw.find("label")).rstrip(".")
        table = [[text(c) for c in tr] for tr in tw.iter("tr")]
        if label in ("Table 1", "Table 2", "Table 4", "Table 5"):
            cols = [f"{grp} {m}" for grp, m in zip(["Before P.P."] * 4 + ["After P.P."] * 4, table[1])]
            body = table[2:]
        else:
            cols = table[0][1:]
            body = table[1:]
        for r in body:
            for c, v in zip(cols, r[1:]):
                out.append([label, r[0], c, v])
    with open(HERE / "tables.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["table", "row", "column", "value"])
        w.writerows(out)
    print(f"wrote tables.csv: {len(out)} values in {len({o[0] for o in out})} tables")


if __name__ == "__main__":
    main()
