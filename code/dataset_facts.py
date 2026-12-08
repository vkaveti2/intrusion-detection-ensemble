"""
dataset_facts.py — descriptive facts about the cleaned CIC-IDS2017 data used in the Dataset chapter.

Everything the chapter states about the data that is not already in docs/cleaning_counts.json or
code/splits_v5/splits.json comes from here, so each figure has a generated source.

Output: docs/dataset_facts.json.      python dataset_facts.py
"""
import json
import os

import numpy as np

import splits
from flow_features import MAX_PAYLOAD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ds = splits.load_dataset()
ix = {c: i for i, c in enumerate(ds.columns)}
cls = {c: i for i, c in enumerate(ds.classes)}
X, y = ds.X, ds.y
benign = y == cls["BENIGN"]
portscan = y == cls["PortScan"]
other_attack = ~benign & ~portscan
probe = splits.is_single_probe_scan(ds)
shape = (X[:, ix["Total Fwd Packets"]] == 1) & (X[:, ix["Total Backward Packets"]] <= 1)
P = X[probe]


def share(mask, subset):
    return {"k": int(mask[subset].sum()), "n": int(subset.sum()), "share": float(mask[subset].mean())}


fwd = X[:, ix["Total Length of Fwd Packets"]]
bwd = X[:, ix["Total Length of Bwd Packets"]]
win = X[:, ix["Init_Win_bytes_forward"]]
psh = X[:, ix["PSH Flag Count"]]

vals, counts = np.unique(P[:, ix["Total Length of Fwd Packets"]], return_counts=True)
wv, wc = np.unique(P[:, ix["Init_Win_bytes_forward"]], return_counts=True)
joint = {}
for pl in (0.0, 2.0):
    for w in (29200.0, 1024.0):
        joint[f"payload_{int(pl)}_window_{int(w)}"] = int(((P[:, ix["Total Length of Fwd Packets"]] == pl) & (P[:, ix["Init_Win_bytes_forward"]] == w)).sum())

out = {
    "rows": int(len(y)), "features": len(ds.columns), "classes": len(ds.classes),
    "benign": {"rows": int(benign.sum()), "share": float(benign.mean())},
    "attack": {"rows": int((~benign).sum()), "share": float((~benign).mean())},
    "portscan_rows": int(portscan.sum()),
    "single_probe_portscan": {"rows": int(probe.sum()), "share_of_portscan": float(probe.sum() / portscan.sum())},
    "single_packet_shape_rows": {"all": int(shape.sum()), "portscan_probe": int((shape & probe).sum()),
                                 "benign": int((shape & benign).sum()), "other_attack": int((shape & ~benign & ~probe).sum())},
    "forward_payload_bytes": {
        "portscan_rows_at_most_2": share(fwd <= 2, portscan),
        "benign_rows_more_than_2": share(fwd > 2, benign),
        "benign_median": float(np.median(fwd[benign])),
        "probe_value_counts": {str(int(v)): int(c) for v, c in zip(vals, counts)},
    },
    "probe_flows": {
        "forward_packets": sorted(set(np.unique(P[:, ix["Total Fwd Packets"]]).tolist())),
        "backward_packets": sorted(set(np.unique(P[:, ix["Total Backward Packets"]]).tolist())),
        "backward_bytes": {str(int(v)): int(c) for v, c in zip(*np.unique(P[:, ix["Total Length of Bwd Packets"]], return_counts=True))},
        "median_duration_us": float(np.median(P[:, ix["Flow Duration"]])),
        "p5_duration_us": float(np.percentile(P[:, ix["Flow Duration"]], 5)),
        "p95_duration_us": float(np.percentile(P[:, ix["Flow Duration"]], 95)),
        "distinct_destination_ports": int(len(np.unique(P[:, ix["Destination Port"]]))),
        "init_win_forward_values": {str(int(v)): int(c) for v, c in sorted(zip(wv, wc), key=lambda t: -t[1])[:5]},
        "init_win_forward_in_29200_or_1024": share(np.isin(win, [29200, 1024]), probe),
        "payload_by_window": joint,
        "flag_counts_equal_1": {n: int((P[:, ix[n]] == 1).sum()) for n in
                                ("SYN Flag Count", "FIN Flag Count", "RST Flag Count", "ACK Flag Count", "PSH Flag Count", "URG Flag Count")},
    },
    "psh_flag_count_equals_1": {"benign": share(psh == 1, benign), "portscan": share(psh == 1, portscan),
                                "other_attack": share(psh == 1, other_attack), "single_probe_portscan": share(psh == 1, probe)},
    "init_win_forward_in_29200_or_1024": {"benign": share(np.isin(win, [29200, 1024]), benign),
                                          "single_probe_portscan": share(np.isin(win, [29200, 1024]), probe)},
    "max_payload_used_in_hardening_bytes": MAX_PAYLOAD,
}
bs = shape & benign
out["benign_single_exchange"] = {
    "rows": int(bs.sum()), "payload_at_most_2": share(fwd <= 2, bs), "psh_equals_1": share(psh == 1, bs),
    "window_29200_or_1024": share(np.isin(win, [29200, 1024]), bs)}
out["payload_at_most_2"] = {"benign": share(fwd <= 2, benign), "portscan": share(fwd <= 2, portscan),
                            "single_probe_portscan": share(fwd <= 2, probe)}
out["init_win_forward_in_29200_or_1024"]["portscan"] = share(np.isin(win, [29200, 1024]), portscan)
path = os.path.join(ROOT, "docs", "dataset_facts.json")
with open(path, "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps({k: out[k] for k in ("single_packet_shape_rows", "forward_payload_bytes", "psh_flag_count_equals_1")}, indent=1)[:1800])
print("payload by window:", joint)
print("saved", path)
