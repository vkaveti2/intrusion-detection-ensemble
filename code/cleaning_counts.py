"""
cleaning_counts.py — rows removed at each cleaning step (Table 3.1 of the thesis).

Repeats build_probe_bank.load_and_clean_data step by step and counts what each step removes, overall and per class.
Output: docs/cleaning_counts.json.     python cleaning_counts.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(HERE, "data", "*.csv")))
frames = []
for f in files:
    d = pd.read_csv(f)
    d.columns = d.columns.str.strip()
    frames.append(d.assign(_file=os.path.basename(f)))
df = pd.concat(frames, ignore_index=True)
raw_rows = len(df)
raw_by_file = df["_file"].value_counts().sort_index().to_dict()
raw_by_class = df["Label"].value_counts().to_dict()
df = df.drop(columns=["_file"])

dup_col = "Fwd Header Length.1" in df.columns
if dup_col:
    same = bool((df["Fwd Header Length.1"] == df["Fwd Header Length"]).all())
    df = df.drop(columns=["Fwd Header Length.1"])
else:
    same = None
num = df.drop(columns=["Label"])
has_inf = np.isinf(num.to_numpy(dtype=np.float64, na_value=np.nan)).any(axis=1)
has_nan = num.isna().to_numpy().any(axis=1)
inf_only = int((has_inf & ~has_nan).sum())
df = df.replace([np.inf, -np.inf], np.nan)
bad = df.isna().any(axis=1)
after_na = int((~bad).sum())
df = df.dropna()
before_dup = len(df)
by_class_before_dup = df["Label"].value_counts().to_dict()
df = df.drop_duplicates()
out = {
    "files": len(files), "raw_rows": raw_rows, "raw_columns_incl_label": int(len(frames[0].columns) - 1),
    "duplicate_column_present": dup_col, "duplicate_column_identical_to_original": same,
    "rows_with_inf": int(has_inf.sum()), "rows_with_nan_before_inf_replacement": int(has_nan.sum()),
    "rows_with_inf_but_no_nan": inf_only,
    "rows_removed_inf_or_nan": raw_rows - after_na, "rows_after_inf_nan_removal": after_na,
    "rows_removed_duplicates": before_dup - len(df), "rows_final": len(df),
    "rows_removed_total": raw_rows - len(df),
    "share_removed": (raw_rows - len(df)) / raw_rows,
    "features_final": int(df.shape[1] - 1),
    "raw_by_file": raw_by_file,
    "by_class": {c: {"raw": int(raw_by_class.get(c, 0)), "after_inf_nan": int(by_class_before_dup.get(c, 0)),
                     "final": int((df["Label"] == c).sum())} for c in sorted(raw_by_class)},
}
with open(os.path.join(os.path.dirname(HERE), "docs", "cleaning_counts.json"), "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps({k: v for k, v in out.items() if k not in ("by_class", "raw_by_file")}, indent=2))
