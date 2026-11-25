#!/usr/bin/env python3
r"""
AEPDS - list the live records whose URL already appeared earlier in the collection.

NEEDS THE PRIVATE ARCHIVES (reads url_sha256 only; never writes URLs or hashes).
Writes a PUBLIC csv with record ids only, so the unique-URL analysis (978 legitimate rows)
can be reproduced from the public dataset:

  python src\make_repeat_flags.py --root <path-to-private-project-root> --out release\data\repeated_url_records.csv

record_id numbering = rows of the 7 daily live_features.csv files concatenated in date order
(Day 7 from live_archive_day7_fixed), the same numbering as live_dataset.csv.
A record is a "repeat" if its url_sha256 already occurred at an earlier record_id (same day or earlier day).
Columns: record_id, first_record_id, same_day
"""
import argparse
from pathlib import Path
import pandas as pd

DAYS = ["2026-11-08", "2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-14"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    root = Path(a.root)

    seen, rows, rid, labels = {}, [], 0, []
    for day in DAYS:
        base = root / "data" / ("live_archive_day7_fixed" if day == "2026-11-14" else "live_archive")
        f = pd.read_csv(base / day / "live_features.csv", usecols=["url_sha256", "label"])
        for h, lab in zip(f["url_sha256"], f["label"]):
            rid += 1
            if h in seen:
                first_id, first_day = seen[h]
                rows.append({"record_id": rid, "first_record_id": first_id, "same_day": first_day == day})
                labels.append(int(lab))
            else:
                seen[h] = (rid, day)
    out = pd.DataFrame(rows, columns=["record_id", "first_record_id", "same_day"])
    out.to_csv(a.out, index=False)
    print(f"records read: {rid}; repeated-URL records: {len(out)} "
          f"(same day: {int(out['same_day'].sum())}, earlier day: {int((~out['same_day']).sum())}); "
          f"labels of repeats: phishing={sum(l == 1 for l in labels)}, legitimate={sum(l == 0 for l in labels)}")
    print("written:", a.out, "(record ids only; no URLs or hashes)")


if __name__ == "__main__":
    main()

