"""
port_effect.py — how much does rewriting the destination port to 1001-1100 change detection? (frozen protocol v5)

The simulator gives every probe a destination port of 1001-1100 (port = 1000 + step), overwriting the port recorded in the
flow. Destination Port is one of the 77 features, so this can change what a detector does. For each detector set this counts,
on the FINAL-TEST probe bank, the probes flagged at 0 B and 64 B with the recorded ports and with the simulator's ports.

Output: docs/port_effect.json.    python port_effect.py          (runs one subprocess per detector set)
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SETS = ["cov0", "cov1", "cov2", "cov3"]


def one():
    import joblib
    import numpy as np
    import pandas as pd
    import splits
    from ensemble import MODEL_DIR
    from evaluate_detectors import DETECTORS, rule_flags
    from evaluate_v5 import attack_probabilities
    from flow_features import F_DST_PORT, set_forward_payload
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
    with open(os.path.join(MODEL_DIR, "ensemble_weights.json")) as f:
        w = json.load(f)
    weights = np.array([w[n] for n in DETECTORS], dtype=np.float64)
    bank = splits.load_bank("final_test")
    cols = list(scaler.feature_names_in_)
    out = {}
    for mode in ("recorded_ports", "simulator_ports"):
        b = bank.copy()
        if mode == "simulator_ports":
            b[:, F_DST_PORT] = 1001 + np.arange(len(b)) % 100
        out[mode] = {}
        for size in (0, 64):
            X = scaler.transform(pd.DataFrame(set_forward_payload(b, size), columns=cols)).astype(np.float32)
            p = attack_probabilities(X)
            fl = rule_flags(np.stack([p[n] for n in DETECTORS]), weights)
            out[mode][f"{size}B"] = {r: int(v.sum()) for r, v in fl.items()}
    out["n"] = int(len(bank))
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
                sys.exit(f"{s} failed:\n{r.stderr[-800:]}")
            res[s] = json.loads(line[6:])
        with open(os.path.join(ROOT, "docs", "port_effect.json"), "w") as f:
            json.dump(res, f, indent=2)
        for s, v in res.items():
            print(s, "n", v["n"], {m: {z: {r: v[m][z][r] for r in ("xgboost", "rf", "cnn", "majority")} for z in v[m]} for m in ("recorded_ports", "simulator_ports")})
