"""
Convert the UCI CKD .arff file to CSV (no extra packages needed).
Usage:  python arff_to_csv.py chronic_kidney_disease_full.arff ckd_uci.csv
"""
import csv
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
names, rows, in_data = [], [], False
with open(src, encoding="utf-8", errors="ignore") as f:
    for line in f:
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if low.startswith("@attribute"):
            m = re.match(r"@attribute\s+('([^']*)'|\"([^\"]*)\"|(\S+))", s, re.I)
            names.append((m.group(2) or m.group(3) or m.group(4)).strip())
        elif low.startswith("@data"):
            in_data = True
        elif in_data and not s.startswith("@"):
            rows.append([v.strip().strip("'\"") for v in s.split(",")])

bad = [i for i, r in enumerate(rows) if len(r) != len(names)]
rows = [r for r in rows if len(r) == len(names)]
rows = [["" if v == "?" else v for v in r] for r in rows]
with open(dst, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(names)
    w.writerows(rows)
print(f"Saved {dst}: {len(rows)} rows, {len(names)} columns" +
      (f" ({len(bad)} malformed rows skipped)" if bad else ""))
print("Columns:", names)
