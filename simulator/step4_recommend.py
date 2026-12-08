import math, random
import numpy as np, pandas as pd
import h3, folium
from folium.plugins import TimestampedGeoJson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from city import CENTER, RES, cells, zone_type, rate, random_point

# ---- CONFIG ----
N_DRIVERS = 35
SPEED_KMH = 25
DEMAND_SCALE = 0.25       # same as Step 2
MAX_PICKUP_KM = 1.5
PATIENCE_MIN = 8
DAYS = 2                  # simulated days (starts on a Monday)
START_AFTER = 60          # AI starts after the first hour (needs recent demand)
REPO_EVERY = 5            # minutes between recommendation rounds
MAX_REPO_KM = 4.0         # only suggest zones within this distance
TRAVEL_COST = 1.0         # score penalty per km
NOISE = 0.3               # small random factor so advice isn't identical
FOLLOW_RATE = 0.8         # 80% of drivers follow advice
ANIM_START, ANIM_END = 17 * 60, 19 * 60   # animate 5 PM to 7 PM, day 1
KM_PER_MIN = SPEED_KMH / 60
random.seed(1); np.random.seed(1)


def dist_km(a, b):
    dlat = (a[0] - b[0]) * 111
    dlng = (a[1] - b[1]) * 111 * math.cos(math.radians(a[0]))
    return math.hypot(dlat, dlng)


def step_towards(pos, target, km):
    d = dist_km(pos, target)
    if d <= km:
        return target, True, d
    f = km / d
    return (pos[0] + (target[0] - pos[0]) * f,
            pos[1] + (target[1] - pos[1]) * f), False, km


# ---------- Forecast: each zone's share of demand per weekday + hour ----------
hist = pd.read_csv("outputs/demand_history.csv", parse_dates=["time"])
hist["dow"] = hist.time.dt.day_of_week
hist["hour"] = hist.time.dt.hour
tbl = hist.groupby(["dow", "hour", "zone"])["count"].mean().unstack("zone")
tbl = tbl.reindex(columns=cells).fillna(0)
share = tbl.div(tbl.sum(axis=1).replace(0, 1), axis=0)
centers = {c: h3.cell_to_latlng(c) for c in cells}

# ---------- Pre-generate demand so BOTH worlds see identical riders ----------
requests_by_min, rid = {}, 0
for t in range(DAYS * 1440):
    hour = (t // 60) % 24
    for c in cells:
        for _ in range(np.random.poisson(rate(c, hour) * DEMAND_SCALE / 60)):
            requests_by_min.setdefault(t, []).append(
                {"id": rid, "t": t, "zone": c, "pos": random_point(c),
                 "dest": random_point(random.choice(cells))})
            rid += 1
start_positions = [random_point(random.choice(cells)) for _ in range(N_DRIVERS)]
base_time = pd.Timestamp("2026-01-05")
COLORS = {"idle": "#2ca25f", "reposition": "#9467bd",
          "to_pickup": "#fd8d3c", "on_trip": "#3182bd"}


def run(policy):
    rng = random.Random(99)
    drivers = [{"id": i, "pos": start_positions[i], "state": "idle", "target": None,
                "target_zone": None, "req": None, "idle_min": 0,
                "rides": 0, "repo_km": 0.0} for i in range(N_DRIVERS)]
    pending, log, stats, recs, frames, recent = [], [], [], [], [], []

    for t in range(DAYS * 1440):
        new = requests_by_min.get(t, [])
        pending += [dict(r) for r in new]
        recent.append(len(new))

        # riders who waited too long give up
        waiting = []
        for r in pending:
            if t - r["t"] > PATIENCE_MIN:
                log.append({"id": r["id"], "request_min": r["t"],
                            "zone_type": zone_type[r["zone"]], "wait": PATIENCE_MIN,
                            "driver": None, "status": "unmet"})
            else:
                waiting.append(r)
        pending = waiting

        # match each waiting rider to the nearest free driver
        free = [d for d in drivers if d["state"] in ("idle", "reposition")]
        for r in list(pending):
            if not free:
                break
            best = min(free, key=lambda d: dist_km(d["pos"], r["pos"]))
            if dist_km(best["pos"], r["pos"]) <= MAX_PICKUP_KM:
                best.update(state="to_pickup", req=r, target=r["pos"], target_zone=None)
                free.remove(best)
                pending.remove(r)

        # ---------- THE AI: recommend zones to idle drivers ----------
        if policy == "ai" and t >= START_AFTER and t % REPO_EVERY == 0:
            city_rate = sum(recent[-60:]) * 60 / min(len(recent), 60)   # requests/hour
            tn = t + 15                                                  # look 15 min ahead
            row = share.loc[((0 + tn // 1440) % 7, (tn // 60) % 24)]
            pred = {c: row[c] * city_rate for c in cells}

            here = {c: 0 for c in cells}
            inbound = {c: 0 for c in cells}
            for d in drivers:
                if d["state"] == "idle":
                    z = h3.latlng_to_cell(d["pos"][0], d["pos"][1], RES)
                    if z in here:
                        here[z] += 1
                elif d["state"] == "reposition":
                    inbound[d["target_zone"]] += 1

            idle_now = [d for d in drivers if d["state"] == "idle"]
            rng.shuffle(idle_now)
            for d in idle_now:                       # joint, one driver at a time
                z0 = h3.latlng_to_cell(d["pos"][0], d["pos"][1], RES)
                best, best_score = None, -1e9
                for c in cells:
                    dist = dist_km(d["pos"], centers[c])
                    if dist > MAX_REPO_KM:
                        continue
                    others = here[c] - (1 if c == z0 else 0)
                    score = (pred[c] / (others + inbound[c] + 1)
                             - TRAVEL_COST * dist + rng.uniform(0, NOISE))
                    if score > best_score:
                        best, best_score = c, score
                if best is None or best == z0:
                    continue                          # best advice: stay here
                if rng.random() > FOLLOW_RATE:
                    continue                          # driver ignored the advice
                dist = dist_km(d["pos"], centers[best])
                recs.append({"minute": t, "driver": d["id"],
                             "from_type": zone_type.get(z0, "?"),
                             "to_zone": best, "to_type": zone_type[best],
                             "km": round(dist, 2),
                             "eta_min": round(dist / KM_PER_MIN, 1),
                             "predicted_per_hr": round(pred[best], 1),
                             "drivers_there_or_coming": here[best] + inbound[best]})
                d.update(state="reposition", target=centers[best], target_zone=best)
                inbound[best] += 1
                if z0 in here:
                    here[z0] -= 1

        # move drivers
        for d in drivers:
            if d["state"] in ("idle", "reposition"):
                d["idle_min"] += 1
            if d["state"] == "idle":
                continue
            d["pos"], arrived, moved = step_towards(d["pos"], d["target"], KM_PER_MIN)
            if d["state"] == "reposition":
                d["repo_km"] += moved
            if arrived:
                r = d["req"]
                if d["state"] == "reposition":
                    d["state"], d["target_zone"] = "idle", None
                elif d["state"] == "to_pickup":
                    r["picked"] = t
                    d["state"], d["target"] = "on_trip", r["dest"]
                else:
                    log.append({"id": r["id"], "request_min": r["t"],
                                "zone_type": zone_type[r["zone"]],
                                "wait": r["picked"] - r["t"], "driver": d["id"],
                                "status": "completed"})
                    d["rides"] += 1
                    d["state"], d["req"] = "idle", None

        stats.append({"t": t, "waiting": len(pending)})

        if policy == "ai" and ANIM_START <= t < ANIM_END:
            ts = (base_time + pd.Timedelta(minutes=t)).isoformat()
            for d in drivers:
                frames.append({"type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [d["pos"][1], d["pos"][0]]},
                    "properties": {"time": ts, "icon": "circle", "iconstyle": {
                        "fillColor": COLORS[d["state"]], "fillOpacity": 0.9,
                        "stroke": "false", "radius": 5}}})
            for r in pending:
                frames.append({"type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [r["pos"][1], r["pos"][0]]},
                    "properties": {"time": ts, "icon": "circle", "iconstyle": {
                        "fillColor": "#d7191c", "fillOpacity": 0.9,
                        "stroke": "false", "radius": 4}}})

    df = pd.DataFrame(log)
    done, unmet = df[df.status == "completed"], df[df.status == "unmet"]
    total_min = N_DRIVERS * DAYS * 1440
    return {"df": df, "stats": pd.DataFrame(stats), "recs": pd.DataFrame(recs),
            "frames": frames,
            "m": {"Requests": len(df),
                  "Completed rides": len(done),
                  "Unmet %": 100 * len(unmet) / len(df),
                  "Avg rider wait (min)": done.wait.mean(),
                  "Driver idle %": 100 * sum(d["idle_min"] for d in drivers) / total_min,
                  "Rides/driver/hour": len(done) / N_DRIVERS / (DAYS * 24),
                  "Empty km/driver/day": sum(d["repo_km"] for d in drivers) / N_DRIVERS / DAYS}}


# ---------- Run both worlds ----------
results = {"Control": run("control"), "AI": run("ai")}
cmp = pd.DataFrame({k: v["m"] for k, v in results.items()})
cmp["Change"] = cmp["AI"] - cmp["Control"]
print("\n=== CONTROL vs AI ===")
print(cmp.round(2).to_string())
cmp.round(3).to_csv("outputs/step4_comparison.csv")

recs = results["AI"]["recs"]
recs.to_csv("outputs/recommendations_log.csv", index=False)
print(f"\n{len(recs)} recommendations issued. Examples:")
for _, r in recs.sample(min(5, len(recs)), random_state=1).iterrows():
    h, m = divmod(int(r.minute) % 1440, 60)
    print(f"  {h:02d}:{m:02d}  Driver {int(r.driver)} -> Go to {r.to_type} zone, "
          f"{r.km} km (~{r.eta_min} min). Predicted {r.predicted_per_hr} req/hr, "
          f"{int(r.drivers_there_or_coming)} drivers there or heading there.")

# ---------- Charts ----------
C, A = "#999999", "#2ca25f"
fig, ax = plt.subplots(2, 3, figsize=(17, 9))
for a, key in zip(ax[0], ["Unmet %", "Avg rider wait (min)", "Rides/driver/hour"]):
    vals = [results["Control"]["m"][key], results["AI"]["m"][key]]
    bars = a.bar(["Control", "AI"], vals, color=[C, A])
    a.bar_label(bars, fmt="%.2f")
    a.set_title(key + (" (lower is better)" if "ride" not in key.lower() or "wait" in key.lower() else " (higher is better)"))

for k, col in [("Control", C), ("AI", A)]:
    s = results[k]["stats"]
    s.groupby((s.t % 1440) // 60).waiting.mean().plot(ax=ax[1, 0], color=col, label=k)
ax[1, 0].set_title("Avg waiting riders by hour"); ax[1, 0].set_xlabel("hour of day")
ax[1, 0].legend()

ztypes = sorted(set(zone_type.values()))
ut = pd.DataFrame({k: v["df"][v["df"].status == "unmet"].groupby("zone_type").size()
                   for k, v in results.items()}).reindex(ztypes).fillna(0)
ut.plot.bar(ax=ax[1, 1], color=[C, A], rot=30)
ax[1, 1].set_title("Unmet requests by zone type")

bars = ax[1, 2].bar(["Control", "AI"], [results[k]["m"]["Empty km/driver/day"] for k in results],
                    color=[C, A])
ax[1, 2].bar_label(bars, fmt="%.1f")
ax[1, 2].set_title("Extra empty km driven per driver per day (the AI's cost)")
plt.tight_layout()
plt.savefig("outputs/step4_comparison.png", dpi=120)

# ---------- Animation (AI world) ----------
ref = share.loc[(0, 18)]
mx = ref.max()
m = folium.Map(location=CENTER, zoom_start=13, tiles="OpenStreetMap")
for c in cells:
    folium.Polygon(locations=h3.cell_to_boundary(c), color="#888", weight=1,
                   fill=True, fill_color="#d7191c", fill_opacity=0.05 + 0.4 * ref[c] / mx,
                   tooltip=f"{zone_type[c]}").add_to(m)
TimestampedGeoJson({"type": "FeatureCollection", "features": results["AI"]["frames"]},
                   period="PT1M", duration="PT1M", transition_time=150,
                   auto_play=False, loop=False, add_last_point=False).add_to(m)
legend = """<div style='position:fixed;bottom:60px;left:20px;z-index:9999;background:white;
padding:8px 12px;border:1px solid #999;font-size:13px'>
<span style='color:#2ca25f'>●</span> idle driver<br>
<span style='color:#9467bd'>●</span> moving to recommended zone<br>
<span style='color:#fd8d3c'>●</span> driving to pickup<br>
<span style='color:#3182bd'>●</span> on trip<br>
<span style='color:#d7191c'>●</span> waiting rider<br>
<i>Red shading = expected 6 PM demand</i></div>"""
m.get_root().html.add_child(folium.Element(legend))
m.save("outputs/step4_ai_animation.html")
print("\nDone. Open outputs/step4_comparison.png and outputs/step4_ai_animation.html")