import random
import numpy as np, pandas as pd
import h3
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from city import cells, zone_type, rate

# ---- CONFIG ----
DAYS = 35                 # 5 weeks of fake history
TRAIN_DAYS = 28           # first 4 weeks = train, last week = test
DEMAND_SCALE = 1.0      # same as Step 2
RAIN_BOOST = 1.4          # rain adds 40% demand
np.random.seed(7); random.seed(7)

WEEKEND_MULT = {"office": 0.5, "station": 1.0, "college": 0.4,
                "market": 1.4, "residential": 1.1, "nightlife": 1.5}

# ---------- 1. Fast-forward: generate 5 weeks of demand ----------
start = pd.Timestamp("2026-01-05")          # a Monday
rows = []
for day in range(DAYS):
    date = start + pd.Timedelta(days=day)
    weekend = date.dayofweek >= 5
    rain_slots = set()
    if np.random.rand() < 0.3:              # 30% of days have a rain spell
        s = np.random.randint(6 * 4, 20 * 4)
        rain_slots = set(range(s, s + np.random.randint(8, 21)))
    for slot in range(96):                  # 96 slots of 15 min per day
        hour = slot // 4
        rain = int(slot in rain_slots)
        ts = date + pd.Timedelta(minutes=15 * slot)
        for c in cells:
            lam = rate(c, hour) * DEMAND_SCALE / 4
            if weekend:
                lam *= WEEKEND_MULT[zone_type[c]]
            if rain:
                lam *= RAIN_BOOST
            rows.append((ts, c, zone_type[c], rain, np.random.poisson(lam)))
data = pd.DataFrame(rows, columns=["time", "zone", "ztype", "rain", "count"])
data.to_csv("outputs/demand_history.csv", index=False)
print(f"Generated {len(data)} rows ({DAYS} days x 96 slots x {len(cells)} zones)")

# ---------- 2. Features (only use the PAST, to avoid leakage) ----------
piv = data.pivot(index="time", columns="zone", values="count")
nbrs = {c: [n for n in h3.grid_ring(c, 1) if n in piv.columns] for c in cells}
nb_mean = pd.DataFrame({c: piv[nbrs[c]].mean(axis=1) for c in cells})


def to_long(wide, name):
    return wide.reset_index().melt(id_vars="time", var_name="zone", value_name=name)


feats = {
    "lag1": piv.shift(1),                         # demand 15 min ago
    "last_hour": piv.rolling(4).sum().shift(1),   # demand in the last hour
    "same_time_last_week": piv.shift(672),        # 672 slots = 7 days
    "neighbors_lag1": nb_mean.shift(1),           # surrounding zones, 15 min ago
}
for name, wide in feats.items():
    data = data.merge(to_long(wide, name), on=["time", "zone"])

data["slot"] = data.time.dt.hour * 4 + data.time.dt.minute // 15
data["hour"] = data.time.dt.hour
data["dow"] = data.time.dt.dayofweek
data["is_weekend"] = (data.dow >= 5).astype(int)
data["ztype_code"] = data.ztype.astype("category").cat.codes
data["zone_code"] = data.zone.astype("category").cat.codes
data = data.dropna().reset_index(drop=True)       # drops week 1 (no last-week data yet)

FEATURES = ["slot", "dow", "is_weekend", "rain", "ztype_code", "zone_code",
            "lag1", "last_hour", "same_time_last_week", "neighbors_lag1"]

# ---------- 3. Time-based split ----------
split = start + pd.Timedelta(days=TRAIN_DAYS)
train = data[data.time < split].copy()
test = data[data.time >= split].copy()
print(f"Train rows: {len(train)} | Test rows: {len(test)}")

# ---------- 4. Baseline: average per zone, weekday, hour ----------
avg = train.groupby(["zone", "dow", "hour"])["count"].mean().rename("baseline").reset_index()
test = test.merge(avg, on=["zone", "dow", "hour"], how="left")
test["baseline"] = test["baseline"].fillna(train["count"].mean())

# ---------- 5. LightGBM ----------
model = lgb.LGBMRegressor(objective="poisson", n_estimators=400,
                          learning_rate=0.05, num_leaves=31, verbose=-1)
model.fit(train[FEATURES], train["count"])
test["model"] = model.predict(test[FEATURES])
model.booster_.save_model("outputs/demand_model.txt")

# ---------- 6. Results ----------
def mae(a, b):
    return float(np.mean(np.abs(a - b)))


mb, mm = mae(test["count"], test["baseline"]), mae(test["count"], test["model"])
print("\n=== MAE (lower is better) ===")
print(f"Baseline: {mb:.3f}")
print(f"LightGBM: {mm:.3f}   ({100 * (mb - mm) / mb:.1f}% better)")
for flag, label in [(0, "dry"), (1, "rainy")]:
    sub = test[test.rain == flag]
    if len(sub):
        print(f"  {label:5s} -> baseline {mae(sub['count'], sub['baseline']):.3f} | "
              f"model {mae(sub['count'], sub['model']):.3f}")
test.to_csv("outputs/forecast_test_results.csv", index=False)

# ---------- 7. Charts ----------
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))

ax[0].bar(["Baseline", "LightGBM"], [mb, mm], color=["#999999", "#2ca25f"])
ax[0].set_title("Forecast error (MAE, lower is better)")

top = test.groupby("zone")["count"].sum().idxmax()
z = test[(test.zone == top) & (test.time >= test.time.max() - pd.Timedelta(days=3))]
ax[1].plot(z.time, z["count"], color="#444", alpha=0.5, label="actual")
ax[1].plot(z.time, z["baseline"], color="#fd8d3c", label="baseline")
ax[1].plot(z.time, z["model"], color="#2ca25f", label="model")
ax[1].set_title(f"Busiest zone ({zone_type[top]}), last 3 days")
ax[1].legend(); ax[1].tick_params(axis="x", rotation=30)

imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
imp.plot.barh(ax=ax[2], color="#3182bd")
ax[2].set_title("What the model relies on")

plt.tight_layout()
plt.savefig("outputs/step3_forecast.png", dpi=120)
print("\nDone. Open outputs/step3_forecast.png")