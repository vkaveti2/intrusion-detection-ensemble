"""
cnn_batch_check.py — per-flow cost of the 1D-CNN's forward pass at several batch sizes (one thread).

The benchmark's batched pass showed the CNN, and the ensembles that contain it, slower per flow at batch size 256 than at batch size 1.
This script isolates the network and times its forward pass alone, to show whether that is a property of the model or of the library.
Output: docs/cnn_batch_check.json.    python cnn_batch_check.py
"""
import json
import os
import time

os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np
import torch

from cnn_arch import IDS1DCNN

HERE = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)
d = os.path.join(HERE, "models_v5", "cov3")
with open(os.path.join(d, "cnn_arch.json")) as f:
    net = IDS1DCNN(**json.load(f))
net.load_state_dict(torch.load(os.path.join(d, "cnn_model.pth"), map_location="cpu", weights_only=True))
net.eval()
rng = np.random.default_rng(0)
out = {"torch": torch.__version__, "threads": torch.get_num_threads(), "mkldnn_available": bool(torch.backends.mkldnn.is_available()), "rows": []}
for b in (1, 4, 16, 64, 256, 1024):
    x = torch.from_numpy(rng.standard_normal((b, 77)).astype(np.float32))
    with torch.no_grad():
        for _ in range(5):
            net(x)
        reps = max(3, 600 // b)
        t = time.perf_counter()
        for _ in range(reps):
            net(x)
        dt = (time.perf_counter() - t) / reps
    out["rows"].append({"batch": b, "ms_per_batch": dt * 1e3, "us_per_flow": dt / b * 1e6, "flows_per_s": b / dt})
base = out["rows"][0]["us_per_flow"]
for r in out["rows"]:
    r["per_flow_cost_relative_to_batch_1"] = r["us_per_flow"] / base
with open(os.path.join(os.path.dirname(HERE), "docs", "cnn_batch_check.json"), "w") as f:
    json.dump(out, f, indent=2)
print({r["batch"]: (round(r["us_per_flow"], 1), round(r["per_flow_cost_relative_to_batch_1"], 1)) for r in out["rows"]})
