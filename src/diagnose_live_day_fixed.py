"""Diagnose one day of live collection. Run from the project root:
    python -m src.diagnose_live_day               # latest day
    python -m src.diagnose_live_day 2026-11-07    # a specific day
Writes data/live_archive/<day>/diagnostics.txt
"""
import sys
from pathlib import Path
import pandas as pd

pd.set_option("display.width", 200)
root = Path("data/live_archive_day7_fixed")
day = root / sys.argv[1] if len(sys.argv) > 1 else sorted(p for p in root.iterdir() if p.is_dir())[-1]
lines = []

def out(title, obj=""):
    text = f"\n=== {title} ===\n{obj}"
    print(text)
    lines.append(text)

features = pd.read_csv(day / "live_features.csv")
private = pd.read_csv(day / "live_urls_private.csv")

features = features.drop_duplicates(subset="url_sha256", keep="first")
private = private.drop_duplicates(subset="url_sha256", keep="first")

df = features.merge(
    private,
    on="url_sha256",
    how="inner",
    validate="one_to_one"
)

assert len(df) > 0, f"No matching records after merge: {len(df)}"
df["cls"] = df["label"].map({0: "legit", 1: "phish"})
df["scheme"] = df["url"].str.extract(r"^(https?)")[0]

# 0) label mapping check
out(f"0) label vs label_source ({day.name})", pd.crosstab(df["label"], df["label_source"]).to_string())
mapping_ok = (set(df.loc[df.label == 1, "label_source"]) == {"openphish_feed"}
              and set(df.loc[df.label == 0, "label_source"]) == {"tranco_top1m"})
out("0) mapping verdict",
    "CORRECT: 1 = phishing (OpenPhish), 0 = legitimate (Tranco)" if mapping_ok
    else "WRONG: labels are flipped or mixed. Do not interpret the tables below until repaired.")

# 1) why lookups failed
errs = df.assign(e=df["lookup_errors"].fillna("").str.split("|")).explode("e")
errs = errs[errs["e"] != ""]
tab = errs.groupby(["e", "cls"]).size().unstack(fill_value=0)
out("1) lookup errors by class", tab.loc[tab.sum(axis=1).sort_values(ascending=False).index].head(20).to_string())

# 2) final HTTP status of the page fetch
df["status"] = df["http_status"].fillna("none").astype(str)
out("2) HTTP status by class", df.groupby("cls")["status"].value_counts().groupby(level=0).head(8).to_string())

# 3) SSL success, split by scheme (http URLs are never probed)
out("3) SSL success by class and scheme", df.groupby(["cls", "scheme"])["ok_ssl"].agg(["mean", "size"]).round(3).to_string())

# 4) usable complete cases
ok = ["ok_ssl", "ok_domain_reg_length", "ok_age_of_domain", "ok_abnormal_url", "ok_dns"]
df["complete"] = df["page_alive"] & df[ok].all(axis=1)
out("4) complete cases by class", df.groupby("cls")["complete"].agg(["sum", "size"]).to_string())

(day / "diagnostics.txt").write_text("\n".join(lines), encoding="utf-8")
print(f"\nSaved -> {day / 'diagnostics.txt'}")
