"""
convergence_check.py: a read-only look at the agents' training curves under the frozen protocol (v5).

POST-FREEZE AND EXPLORATORY. The freeze record (config/protocol_v5.json) lists no convergence analysis. The two measures
below were written down on 15 October 2026 (docs/03_diversity_experiment_design.md, hypothesis H4), before the v5 runs,
but they are not part of the frozen protocol. The script reads only training curves, which come from the agent-train
bank. It does not read final-test data and changes no result.

Inputs  results_v5/agents/<set>/seed_<s>/convergence_ddqn_<rule>_<black|white>.json
        one file per run: {episode: [total reward, evasion rate]} for 500 episodes of 100 probes (key black = reward-only
        agent, white = feature-observing agent).
Measures (docs/03):
  episodes to 50 and to 90 percent   first episode at which the 15-episode rolling mean of the training evasion rate
                                     exceeds the threshold (None if it never does)
  probes detected during training    sum over episodes of (1 - evasion rate) x 100, out of 50,000 training probes
Exploration check: the agent acts at random with probability epsilon, and epsilon falls from 1 to 0.05 over the first 20
percent of training (Stable-Baselines3 schedule; the first 2,000 steps are random). Training evasion therefore rises as
epsilon falls, even for an agent that knew the best payload from the start. For each rule the script predicts the episode
at which that knowledgeable agent would pass 90 percent, from the mean evasion of the first five (random-policy) episodes,
and compares it with the observed median.

Writes docs/convergence_check.json and docs/convergence_check.md.     python convergence_check.py
"""
import glob
import json
import os
import re
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RULES = ["xgboost", "rf", "cnn", "majority", "weighted", "unanimous", "any"]
NAME = {"xgboost": "XGBoost", "rf": "Random forest", "cnn": "CNN", "majority": "Majority", "weighted": "Weighted",
        "unanimous": "Unanimous", "any": "Any"}
AGENT = {"black": "reward-only", "white": "feature-observing"}
SETS = ["cov0", "cov1", "cov1_ms1", "cov1_ms2", "cov1_ms3", "cov2", "cov3"]
TOTAL, FRACTION, EPS0, EPS1, LEARNING_STARTS, EPISODE = 50_000, 0.2, 1.0, 0.05, 2_000, 100
WINDOW = 15


def first_cross(rates, threshold):
    for i in range(WINDOW - 1, len(rates)):
        if sum(rates[i - WINDOW + 1:i + 1]) / WINDOW > threshold:
            return i + 1
    return None


def epsilon(step):
    if step < LEARNING_STARTS:
        return 1.0
    return EPS0 + (EPS1 - EPS0) * min((step / TOTAL) / FRACTION, 1.0)


def load_runs():
    runs = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results_v5", "agents", "*", "seed_*", "convergence_ddqn_*.json"))):
        m = re.search(r"agents/([^/]+)/seed_(\d+)/convergence_ddqn_([a-z]+)_(black|white)\.json$", f)
        s, seed, rule, k = m.groups()
        d = json.load(open(f))
        rates = [d[str(i)][1] for i in range(1, len(d) + 1)]
        assert len(rates) == 500, f
        runs.append({"set": s, "seed": int(seed), "rule": rule, "agent": AGENT[k], "rates": rates,
                     "e50": first_cross(rates, 0.5), "e90": first_cross(rates, 0.9),
                     "detected": sum((1 - r) * EPISODE for r in rates)})
    return runs


def summary(vals):
    v = sorted(x for x in vals if x is not None)
    return {"reached": len(v), "of": len(vals), "median": st.median(v) if v else None, "min": v[0] if v else None, "max": v[-1] if v else None}


def main():
    runs = load_runs()
    out = {"runs": len(runs), "reaching": {}, "cov0": {}, "schedule": {}, "detected_median": {}}

    for s in SETS:
        R = [r for r in runs if r["set"] == s]
        out["reaching"][s] = {"runs": len(R), "above_50": sum(r["e50"] is not None for r in R), "above_90": sum(r["e90"] is not None for r in R),
                              "last50_mean_max": max(sum(r["rates"][-50:]) / 50 for r in R)}

    for rule in RULES:
        for ag in AGENT.values():
            R = [r for r in runs if r["set"] == "cov0" and r["rule"] == rule and r["agent"] == ag]
            out["cov0"][f"{rule}|{ag}"] = {"e50": summary([r["e50"] for r in R]), "e90": summary([r["e90"] for r in R])}

    for rule in RULES:
        R = [r for r in runs if r["set"] == "cov0" and r["rule"] == rule and r["agent"] == "reward-only"]
        b = sum(sum(r["rates"][:5]) / 5 for r in R) / len(R)                      # evasion of the random policy
        pred = []
        for e in range(1, 501):
            p = sum(epsilon((e - 1) * EPISODE + k) for k in range(EPISODE)) / EPISODE
            pred.append(p * b + (1 - p) * 1.0)
        got = [r["e90"] for r in R]
        out["schedule"][rule] = {"random_policy_evasion": round(b, 3), "predicted_e90": first_cross(pred, 0.9), "observed": summary(got)}

    for s in ("cov0", "cov1"):
        for rule in RULES:
            R = [r for r in runs if r["set"] == s and r["rule"] == rule and r["agent"] == "reward-only" and r["seed"] < 5]
            out["detected_median"][f"{s}|{rule}"] = st.median(r["detected"] for r in R)

    # cov0, reward-only agents against the CNN: the training curve peaks and then declines before the final evaluation
    out["cnn_cov0"] = []
    for r in sorted((r for r in runs if r["set"] == "cov0" and r["rule"] == "cnn" and r["agent"] == "reward-only"), key=lambda r: r["seed"]):
        roll = [sum(r["rates"][i - WINDOW + 1:i + 1]) / WINDOW for i in range(WINDOW - 1, 500)]
        ev = json.load(open(os.path.join(ROOT, "results_v5", "agents", "cov0", f"seed_{r['seed']}", "eval_results.json")))["trained"]["cnn_black"]
        out["cnn_cov0"].append({"seed": r["seed"], "peak": max(roll), "peak_episode": roll.index(max(roll)) + WINDOW,
                                "last50": sum(r["rates"][-50:]) / 50, "eval_evaded": ev["evaded"]})

    json.dump(out, open(os.path.join(ROOT, "docs", "convergence_check.json"), "w"), indent=1)

    L = ["# Convergence check (frozen protocol v5; post-freeze, exploratory)", "",
         "Generated by `code/convergence_check.py` from the training curves in `results_v5/agents/*/seed_*/convergence_ddqn_*.json` (322 runs of 500 episodes). "
         "The measures were written down on 15 October 2026 (`docs/03_diversity_experiment_design.md`, H4); they are not part of the frozen protocol. "
         "Training curves come from the agent-train bank, so no final-test data are read.", "",
         "## 1. Runs that reach 50 and 90 percent training evasion (15-episode rolling mean)", "",
         "| Set | Runs | Above 50% | Above 90% | Highest mean of the last 50 episodes |", "|---|---|---|---|---|"]
    for s in SETS:
        r = out["reaching"][s]
        L.append(f"| {s} | {r['runs']} | {r['above_50']} | {r['above_90']} | {r['last50_mean_max']:.3f} |")
    L += ["", "## 2. cov0: episodes to pass 90 percent, median [minimum to maximum] over agent seeds 0 to 4", "",
          "| Rule | Reward-only | Feature-observing |", "|---|---|---|"]
    for rule in RULES:
        cells = []
        for ag in AGENT.values():
            e = out["cov0"][f"{rule}|{ag}"]["e90"]
            cells.append(f"{e['median']:.0f} [{e['min']} to {e['max']}], {e['reached']} of {e['of']} seeds" if e["reached"] else f"never ({e['of']} seeds)")
        L.append(f"| {NAME[rule]} | {cells[0]} | {cells[1]} |")
    L += ["", "## 3. cov0, reward-only agents: observed time to 90 percent against the exploration schedule", "",
          "The prediction is for an agent that knew the best payload from the first step and was held back only by exploration (epsilon from 1 to 0.05 over 10,000 steps, random for the first 2,000).", "",
          "| Rule | Evasion of a random policy | Predicted episode | Observed median [range] |", "|---|---|---|---|"]
    for rule in RULES:
        s = out["schedule"][rule]; o = s["observed"]
        L.append(f"| {NAME[rule]} | {s['random_policy_evasion']:.3f} | {s['predicted_e90']} | {o['median']:.0f} [{o['min']} to {o['max']}] |")
    five = [r for r in ("xgboost", "rf", "majority", "weighted", "unanimous")]
    gap = st.mean(abs(out["schedule"][r]["predicted_e90"] - out["schedule"][r]["observed"]["median"]) for r in five)
    L += ["", f"For the five rules without the CNN as a member, the mean absolute gap between prediction and observed median is {gap:.1f} episodes.", "",
          "## 4. cov0, reward-only agents against the CNN: training peak, end of training and final evaluation", "",
          "| Agent seed | Highest rolling mean | At episode | Mean of the last 50 episodes | Probes evaded in the final evaluation (of 2,000) |", "|---|---|---|---|---|"]
    for c in out["cnn_cov0"]:
        L.append(f"| {c['seed']} | {c['peak']:.3f} | {c['peak_episode']} | {c['last50']:.3f} | {c['eval_evaded']:,} |")
    L.append("")
    open(os.path.join(ROOT, "docs", "convergence_check.md"), "w", encoding="utf-8").write("\n".join(L))
    print(f"wrote docs/convergence_check.json and .md ({len(runs)} runs); mean gap for the five non-CNN rules: {gap:.1f} episodes")


if __name__ == "__main__":
    main()
