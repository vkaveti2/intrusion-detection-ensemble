"""
group_structure.py — how many distinct inputs does the final-test probe bank contain? (frozen protocol v5)

Flows in an invariant-feature group are identical in the 60 features the simulator leaves alone. After the simulator
recomputes the 15 payload-dependent features for a chosen payload size and overwrites the destination port, two flows of one
group can therefore differ only in the destination port. This script checks that, and counts for each detector how many groups
it flags entirely, partly or not at all at each agent payload size.

Output: docs/group_structure.json.     python group_structure.py      (one subprocess per detector set)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SETS = ["cov0", "cov1", "cov2", "cov3", "cov1_ms1", "cov1_ms2", "cov1_ms3"]


def one():
    import joblib
    import numpy as np
    import pandas as pd
    import splits
    from ensemble import MODEL_DIR
    from evaluate_detectors import DETECTORS, rule_flags
    from evaluate_v5 import attack_probabilities
    from flow_features import F_DST_PORT, set_forward_payload
    ds = splits.load_dataset()
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    with open(os.path.join(MODEL_DIR, "ensemble_weights.json")) as f:
        w = json.load(f)
    weights = np.array([w[n] for n in DETECTORS], dtype=np.float64)
    z = np.load(os.path.join(splits.SPLIT_DIR, "probe_bank.npz"), allow_pickle=False)
    names = [str(n) for n in z["label_names"]]
    sel = z["label"] == names.index("final_test")
    bank, grp = z["flows"][sel], z["group"][sel]
    assert np.array_equal(bank, splits.load_bank("final_test"))
    ug, gi = np.unique(grp, return_inverse=True)
    out = {"mismatch_check": {}, "per_size": {}, "model_dir": os.path.basename(MODEL_DIR), "flows": int(len(bank)), "groups": int(len(ug))}
    # identical after recomputation except for the port?
    b = bank.copy()
    b[:, F_DST_PORT] = 0.0
    for size in (0, 64, 512):
        R = set_forward_payload(b, size)
        first = {}
        differ = 0
        for i, g in enumerate(gi):
            if g not in first:
                first[g] = i
            elif not np.array_equal(R[i], R[first[g]]):
                differ += 1
        out["mismatch_check"][f"{size}B"] = {"flows_differing_from_first_flow_of_group_excluding_port": differ}
    # distinct 77-feature vectors once the port is removed
    R64 = set_forward_payload(b, 64)
    out["distinct_vectors_at_64B_excluding_port"] = int(len(np.unique(R64, axis=0)))
    # per-group constancy of each detector's decision
    bank_p = bank.copy()
    bank_p[:, F_DST_PORT] = 1001 + np.arange(len(bank_p)) % 100
    for size in (64, 128, 256, 512):
        X = scaler.transform(pd.DataFrame(set_forward_payload(bank_p, size), columns=ds.columns)).astype(np.float32)
        p = attack_probabilities(X)
        fl = rule_flags(np.stack([p[n] for n in DETECTORS]), weights)
        row = {}
        for r, flag in fl.items():
            k = np.bincount(gi, weights=flag.astype(float), minlength=len(ug))
            n = np.bincount(gi, minlength=len(ug))
            row[r] = {"groups_all_flagged": int((k == n).sum()), "groups_none_flagged": int((k == 0).sum()),
                      "groups_mixed": int(((k > 0) & (k < n)).sum())}
        out["per_size"][f"{size}B"] = row
    print("RESULT" + json.dumps(out))


if __name__ == "__main__":
    if "--one" in sys.argv:
        one()
    else:
        res = {}
        for s in SETS:
            env = dict(os.environ, IDS_MODEL_DIR=os.path.join(HERE, "models_v5", s), OMP_NUM_THREADS="1")
            r = subprocess.run([sys.executable, __file__, "--one"], capture_output=True, text=True, env=env, cwd=HERE)
            line = next((l for l in r.stdout.splitlines() if l.startswith("RESULT")), None)
            if line is None:
                sys.exit(f"{s} failed:\n{r.stderr[-1000:]}")
            res[s] = json.loads(line[6:])
        with open(os.path.join(ROOT, "docs", "group_structure.json"), "w") as f:
            json.dump(res, f, indent=2)
        c1 = res["cov1"]
        print("flows", c1["flows"], "groups", c1["groups"], "| flows differing within a group, excluding the port:", c1["mismatch_check"], "| distinct vectors at 64 B:", c1["distinct_vectors_at_64B_excluding_port"])
        for s in SETS:
            v = res[s]["per_size"]["64B"]
            print(f"{s:9s} 64 B groups all/none/mixed:", {r: (v[r]['groups_all_flagged'], v[r]['groups_none_flagged'], v[r]['groups_mixed']) for r in ("xgboost", "rf", "cnn", "majority", "any")})
