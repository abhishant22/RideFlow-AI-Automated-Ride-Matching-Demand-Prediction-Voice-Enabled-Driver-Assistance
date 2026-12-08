r"""
Step 6: run Control vs AI on many different random worlds and summarise.
Run from the project root:  python simulator\step6_seeds.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from engine import compare

# ---- CONFIG ----
SEEDS = range(1, 11)            # 10 different random worlds
N_DRIVERS = 35
SCENARIOS = {"Normal day": False, "Rainy day": True}
KEYS = ["Unmet %", "Avg rider wait (min)", "Rides/driver/hour", "Empty km/driver/day"]

os.makedirs("outputs", exist_ok=True)
rows = []
for name, rain in SCENARIOS.items():
    for seed in SEEDS:
        df = compare(minutes=1440, n_drivers=N_DRIVERS, seed=seed, rain=rain)
        for k in KEYS:
            rows.append({"scenario": name, "seed": seed, "metric": k,
                         "control": df.loc[k, "Control"], "ai": df.loc[k, "AI"]})
        print(f"{name}, seed {seed} done")
res = pd.DataFrame(rows)
res["change"] = res.ai - res.control
res.to_csv("outputs/step6_all_runs.csv", index=False)

# ---- summary table ----
summary = (res.groupby(["scenario", "metric"])
              .agg(control=("control", "mean"), ai=("ai", "mean"),
                   change=("change", "mean"), change_std=("change", "std"),
                   ai_better_in=("change", lambda x: None))
              .drop(columns="ai_better_in"))
better = {}
for (sc, mt), g in res.groupby(["scenario", "metric"]):
    lower_is_better = mt in ("Unmet %", "Avg rider wait (min)")
    better[(sc, mt)] = int((g.change < 0).sum() if lower_is_better else (g.change > 0).sum())
summary["AI better in (of %d)" % len(SEEDS)] = pd.Series(better)
summary["pct_change"] = 100 * summary.change / summary.control.replace(0, np.nan)
summary = summary.round(2)
summary.to_csv("outputs/step6_summary.csv")
print("\n=== AVERAGE OVER %d WORLDS ===" % len(SEEDS))
print(summary.to_string())

# ---- chart ----
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for a, mt in zip(ax, ["Unmet %", "Avg rider wait (min)", "Rides/driver/hour"]):
    x = np.arange(len(SCENARIOS)); w = 0.35
    for i, (col, color, lab) in enumerate([("control", "#94a3b8", "Control"), ("ai", "#16a34a", "AI")]):
        means, errs = [], []
        for sc in SCENARIOS:
            g = res[(res.scenario == sc) & (res.metric == mt)][col]
            means.append(g.mean()); errs.append(g.std())
        bars = a.bar(x + (i - .5) * w, means, w, yerr=errs, capsize=4, color=color, label=lab)
        a.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    a.set_xticks(x); a.set_xticklabels(list(SCENARIOS)); a.set_title(mt)
    a.legend()
fig.suptitle(f"Control vs AI over {len(SEEDS)} random worlds (bars = mean, whiskers = std dev)")
plt.tight_layout()
plt.savefig("outputs/step6_results.png", dpi=130)
print("\nSaved outputs/step6_results.png, step6_summary.csv, step6_all_runs.csv")