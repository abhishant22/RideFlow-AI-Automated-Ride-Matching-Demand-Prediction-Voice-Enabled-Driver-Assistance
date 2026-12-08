r"""
Step 7: does the trained LightGBM model beat the simple forecast, when each one drives the AI?
Runs the same riders three ways (no AI / AI + simple forecast / AI + LightGBM) in many random worlds.
Run from the project root:  python simulator\step7_models.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import engine
from engine import compare_models, Sim

if engine.LGBM is None:
    sys.exit("No trained LightGBM model found. Run  python simulator\\step3_forecast.py  first.")

# ---- CONFIG ----
SEEDS = range(1, 9)             # 8 different random worlds
N_DRIVERS = 35
SCENARIOS = {"Normal day": False, "Rainy day": True}
ROUTING = None                  # None = real roads if outputs/roads.npz exists, or "straight" for straight lines
KEYS = ["Unmet %", "Avg rider wait (min)", "Rides/driver/hour"]
ARMS = ["Control", "AI (simple forecast)", "AI (LightGBM)"]
COLORS = ["#94a3b8", "#f59e0b", "#16a34a"]

os.makedirs("outputs", exist_ok=True)
info = engine.LGBM
mode = "real roads" if (ROUTING in (None, "roads") and engine.ROADS) else "straight lines"
print(f"Distances: {mode}")
print(f"LightGBM model: trained on {info['days']} days, demand-level calibration x{info['scale']:.3f}")
if info["rain_boost"] and abs(info["rain_boost"] - engine.RAIN_BOOST) / engine.RAIN_BOOST > 0.15:
    print(f"WARNING: model trained with rain x{info['rain_boost']:.2f} but the live world uses x{engine.RAIN_BOOST}. "
          "Set RAIN_BOOST in step3_forecast.py to match and re-run it for a fair test.")

rows, fc = [], []
for name, rain in SCENARIOS.items():
    for seed in SEEDS:
        df = compare_models(1440, N_DRIVERS, seed, rain, routing=ROUTING)
        for k in KEYS:
            rows.append({"scenario": name, "seed": seed, "metric": k, **{a: df.loc[k, a] for a in ARMS}})
        s = Sim(N_DRIVERS, True, seed, focus=None, start_minute=0, routing=ROUTING)   # forecast accuracy, same world
        s.rain = rain
        s.advance(1440)
        v = s.fc_view()
        fc.append({"scenario": name, "seed": seed, "mae_simple": v["mae_simple"], "mae_lgbm": v["mae_lgbm"]})
        print(f"{name}, seed {seed} done")
res, fcd = pd.DataFrame(rows), pd.DataFrame(fc)
res.to_csv("outputs/step7_all_runs.csv", index=False)

print("\n=== AVERAGE OVER %d WORLDS ===" % len(SEEDS))
summary = res.groupby(["scenario", "metric"])[ARMS].mean().round(2)
print(summary.to_string())
summary.to_csv("outputs/step7_summary.csv")

print("\n=== FORECAST ACCURACY (avg error per zone per 15 min, lower is better) ===")
acc = fcd.groupby("scenario")[["mae_simple", "mae_lgbm"]].mean().round(3)
acc["lgbm_better_%"] = (100 * (acc.mae_simple - acc.mae_lgbm) / acc.mae_simple).round(1)
print(acc.to_string())

print("\n=== HEAD TO HEAD: LightGBM-driven AI vs simple-driven AI ===")
for (sc, mt), g in res.groupby(["scenario", "metric"]):
    low = mt != "Rides/driver/hour"
    wins = int((g["AI (LightGBM)"] < g["AI (simple forecast)"]).sum() if low else (g["AI (LightGBM)"] > g["AI (simple forecast)"]).sum())
    print(f"{sc:10s} {mt:22s} LightGBM better in {wins}/{len(g)} worlds")

# ---- chart ----
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
for a, mt in zip(ax, KEYS):
    x = np.arange(len(SCENARIOS)); w = 0.27
    for i, (arm, col) in enumerate(zip(ARMS, COLORS)):
        means = [res[(res.scenario == sc) & (res.metric == mt)][arm].mean() for sc in SCENARIOS]
        errs = [res[(res.scenario == sc) & (res.metric == mt)][arm].std() for sc in SCENARIOS]
        bars = a.bar(x + (i - 1) * w, means, w, yerr=errs, capsize=3, color=col, label=arm)
        a.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    a.set_xticks(x); a.set_xticklabels(list(SCENARIOS)); a.set_title(mt); a.legend(fontsize=8)
fig.suptitle(f"No AI vs AI with each forecaster, {len(SEEDS)} random worlds, {mode} (whiskers = std dev)")
plt.tight_layout(); plt.savefig("outputs/step7_models.png", dpi=130)
print("\nSaved outputs/step7_models.png, step7_summary.csv, step7_all_runs.csv")