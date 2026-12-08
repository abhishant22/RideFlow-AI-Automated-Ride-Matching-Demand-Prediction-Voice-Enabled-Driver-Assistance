import math, random
import numpy as np, pandas as pd
import h3, folium
from folium.plugins import TimestampedGeoJson
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from city import CENTER, cells, zone_type, rate, random_point

# ---- CONFIG (play with these) ----
N_DRIVERS = 25
SPEED_KMH = 25
DEMAND_SCALE = 0.25      # 1.0 = Step 1 demand, 0.25 = a quarter of it
MAX_PICKUP_KM = 3.0      # a driver farther than this won't be matched
PATIENCE_MIN = 10        # riders give up after this many minutes
ANIM_START, ANIM_END = 17 * 60, 19 * 60   # animate 5 PM to 7 PM
KM_PER_MIN = SPEED_KMH / 60
random.seed(1); np.random.seed(1)


def dist_km(a, b):
    dlat = (a[0] - b[0]) * 111
    dlng = (a[1] - b[1]) * 111 * math.cos(math.radians(a[0]))
    return math.hypot(dlat, dlng)


def step_towards(pos, target, km):
    d = dist_km(pos, target)
    if d <= km:
        return target, True
    f = km / d
    return (pos[0] + (target[0] - pos[0]) * f,
            pos[1] + (target[1] - pos[1]) * f), False


drivers = [{"id": i, "pos": random_point(random.choice(cells)),
            "state": "idle", "target": None, "req": None,
            "idle_min": 0, "rides": 0} for i in range(N_DRIVERS)]

pending, log, stats, features = [], [], [], []
req_id = 0
COLORS = {"idle": "#2ca25f", "to_pickup": "#fd8d3c", "on_trip": "#3182bd"}
base_time = pd.Timestamp("2026-01-01")

for t in range(24 * 60):
    hour = t // 60

    # 1. new ride requests appear (Poisson = realistic randomness)
    for c in cells:
        for _ in range(np.random.poisson(rate(c, hour) * DEMAND_SCALE / 60)):
            pending.append({"id": req_id, "t": t, "zone": c, "pos": random_point(c)})
            req_id += 1

    # 2. riders who waited too long give up
    waiting = []
    for r in pending:
        if t - r["t"] > PATIENCE_MIN:
            log.append({"id": r["id"], "request_min": t - PATIENCE_MIN - 1,
                        "zone_type": zone_type[r["zone"]],
                        "wait": PATIENCE_MIN, "driver": None, "status": "unmet"})
        else:
            waiting.append(r)
    pending = waiting

    # 3. match each waiting rider to the nearest idle driver
    idle = [d for d in drivers if d["state"] == "idle"]
    for r in list(pending):
        if not idle:
            break
        best = min(idle, key=lambda d: dist_km(d["pos"], r["pos"]))
        if dist_km(best["pos"], r["pos"]) <= MAX_PICKUP_KM:
            best.update(state="to_pickup", req=r, target=r["pos"])
            idle.remove(best)
            pending.remove(r)

    # 4. move drivers
    for d in drivers:
        if d["state"] == "idle":
            d["idle_min"] += 1          # CONTROL: idle drivers just sit still
            continue
        d["pos"], arrived = step_towards(d["pos"], d["target"], KM_PER_MIN)
        if arrived:
            r = d["req"]
            if d["state"] == "to_pickup":
                r["picked"] = t
                d["state"] = "on_trip"
                d["target"] = random_point(random.choice(cells))
            else:
                log.append({"id": r["id"], "request_min": r["t"],
                            "zone_type": zone_type[r["zone"]],
                            "wait": r["picked"] - r["t"], "driver": d["id"],
                            "status": "completed"})
                d["rides"] += 1
                d["state"] = "idle"
                d["req"] = None

    # 5. record stats + animation frames
    stats.append({"t": t, "idle": sum(d["state"] == "idle" for d in drivers),
                  "waiting": len(pending)})
    if ANIM_START <= t < ANIM_END:
        ts = (base_time + pd.Timedelta(minutes=t)).isoformat()
        for d in drivers:
            features.append({"type": "Feature",
                "geometry": {"type": "Point", "coordinates": [d["pos"][1], d["pos"][0]]},
                "properties": {"time": ts, "icon": "circle",
                    "iconstyle": {"fillColor": COLORS[d["state"]], "fillOpacity": 0.9,
                                  "stroke": "false", "radius": 5}}})
        for r in pending:
            features.append({"type": "Feature",
                "geometry": {"type": "Point", "coordinates": [r["pos"][1], r["pos"][0]]},
                "properties": {"time": ts, "icon": "circle",
                    "iconstyle": {"fillColor": "#d7191c", "fillOpacity": 0.9,
                                  "stroke": "false", "radius": 4}}})

# ---- results ----
df = pd.DataFrame(log)
df.to_csv("outputs/rides_step2.csv", index=False)
done = df[df.status == "completed"]
unmet = df[df.status == "unmet"]
total_idle = sum(d["idle_min"] for d in drivers) / (N_DRIVERS * 24 * 60)
print(f"Requests:            {len(df)}")
print(f"Completed rides:     {len(done)}")
print(f"Unmet (gave up):     {len(unmet)}  ({100 * len(unmet) / len(df):.1f}%)")
print(f"Avg rider wait:      {done.wait.mean():.1f} min")
print(f"Driver idle time:    {100 * total_idle:.1f}% of the day")
print(f"Rides/driver/hour:   {len(done) / N_DRIVERS / 24:.2f}")

# ---- charts ----
s = pd.DataFrame(stats)
s["hour"] = s.t // 60
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
s.groupby("hour").idle.mean().plot(ax=ax[0], color="#2ca25f")
ax[0].set_title("Avg idle drivers per hour"); ax[0].set_xlabel("hour of day")
s.groupby("hour").waiting.mean().plot(ax=ax[1], color="#d7191c")
ax[1].set_title("Avg waiting riders per hour"); ax[1].set_xlabel("hour of day")
if len(unmet) > 0:
    unmet.groupby("zone_type").size().sort_values().plot.barh(ax=ax[2], color="#d7191c")
else:
    ax[2].text(0.5, 0.5, "No unmet requests", ha="center", va="center")
ax[2].set_title("Unmet requests by zone type")
plt.tight_layout()
plt.savefig("outputs/step2_charts.png", dpi=120)

# ---- animated map ----
m = folium.Map(location=CENTER, zoom_start=13, tiles="OpenStreetMap")
for c in cells:
    folium.Polygon(locations=h3.cell_to_boundary(c), color="#888", weight=1,
                   fill=False, tooltip=zone_type[c]).add_to(m)
TimestampedGeoJson({"type": "FeatureCollection", "features": features},
                   period="PT1M", duration="PT1M", transition_time=150,
                   auto_play=False, loop=False, add_last_point=False).add_to(m)
legend = """<div style='position:fixed;bottom:60px;left:20px;z-index:9999;background:white;
padding:8px 12px;border:1px solid #999;font-size:13px'>
<span style='color:#2ca25f'>●</span> idle driver<br>
<span style='color:#fd8d3c'>●</span> driving to pickup<br>
<span style='color:#3182bd'>●</span> on trip<br>
<span style='color:#d7191c'>●</span> waiting rider</div>"""
m.get_root().html.add_child(folium.Element(legend))
m.save("outputs/drivers_animation.html")
print("Done. Open outputs/drivers_animation.html and outputs/step2_charts.png")