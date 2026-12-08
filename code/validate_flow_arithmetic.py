"""
validate_flow_arithmetic.py — does flow_features.set_forward_payload reproduce real CIC-IDS2017 flow records?

For every row with one forward packet and one reply, rebuild the 15 payload-dependent features from the row's own forward
payload and compare them with the recorded values. A formula that is right reproduces the record it started from.

Reported (docs/flow_arithmetic_check.json): rows checked and rows matching on all 15 features, for the probe flows and for every
row with the single-packet shape; the columns that disagree; the largest relative error; and how the disagreeing rows are
distributed over flow duration.     python validate_flow_arithmetic.py
"""
import json
import os

import numpy as np

import splits
from flow_features import F_DST_PORT, F_FLOW_DURATION, F_TOT_LEN_FWD, set_forward_payload

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTOL, ATOL = 1e-4, 1e-3

ds = splits.load_dataset()
ix = {c: i for i, c in enumerate(ds.columns)}
touched = sorted(splits.MODIFIED - {F_DST_PORT})
assert len(touched) == 15
probe = splits.is_single_probe_scan(ds)
shape = (ds.X[:, ix["Total Fwd Packets"]] == 1) & (ds.X[:, ix["Total Backward Packets"]] <= 1)


def check(mask):
    A = ds.X[mask]
    R = set_forward_payload(A, A[:, F_TOT_LEN_FWD])
    ok = np.isclose(R[:, touched].astype(np.float64), A[:, touched].astype(np.float64), rtol=RTOL, atol=ATOL)
    row_ok = ok.all(axis=1)
    bad_cols = {ds.columns[c]: int((~ok[:, j]).sum()) for j, c in enumerate(touched) if (~ok[:, j]).any()}
    out = {"rows": int(mask.sum()), "rows_matching_all_15": int(row_ok.sum()), "share": float(row_ok.mean()),
           "mismatching_columns": bad_cols}
    if (~row_ok).any():
        a = A[~row_ok][:, touched].astype(np.float64)
        r = R[~row_ok][:, touched].astype(np.float64)
        out["max_relative_error"] = float(np.max(np.abs(a - r) / np.maximum(np.abs(a), 1e-9)))
        d = A[~row_ok][:, F_FLOW_DURATION]
        out["mismatching_rows_by_duration_us"] = {"0": int((d == 0).sum()), "1 to 2": int(((d > 0) & (d <= 2)).sum()),
                                                  "above 2": int((d > 2).sum())}
    return out


result = {"tolerance": {"rtol": RTOL, "atol": ATOL}, "features_recomputed": [ds.columns[c] for c in touched],
          "probe_flows": check(probe), "all_single_packet_shape_rows": check(shape),
          "rows_with_shape": {"one_forward_one_backward": int((shape & (ds.X[:, ix["Total Backward Packets"]] == 1)).sum()),
                              "one_forward_no_backward": int((shape & (ds.X[:, ix["Total Backward Packets"]] == 0)).sum())}}
with open(os.path.join(ROOT, "docs", "flow_arithmetic_check.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "features_recomputed"}, indent=1))
