import math, random
import numpy as np, pandas as pd
import h3, folium

# ---- CONFIG: change CENTER to your own area (lat, lng) ----
CENTER = (13.0827, 80.2707)
RES = 8              # H3 resolution (~0.5 km hexes)
RINGS = 3            # 3 rings around center = 37 zones
SHOW_HOUR = 18       # which hour to show on the map
random.seed(42); np.random.seed(42)

TYPES = ["office", "station", "college", "market", "residential", "nightlife"]
BASE = {"office": 30, "station": 40, "college": 20,
        "market": 25, "residential": 15, "nightlife": 18}
PEAKS = {"office": [9, 18], "station": [8, 18, 22], "college": [9, 16],
         "market": [11, 17], "residential": [7, 20], "nightlife": [22, 23, 0]}

# 1. zones
center_cell = h3.latlng_to_cell(*CENTER, RES)
cells = list(h3.grid_disk(center_cell, RINGS))
zone_type = {c: random.choice(TYPES) for c in cells}
zone_type[center_cell] = "station"

# 2. demand rate (requests/hour) for a zone at an hour
def rate(cell, hour):
    f = 0.2
    for p in PEAKS[zone_type[cell]]:
        d = min(abs(hour - p), 24 - abs(hour - p))
        f += math.exp(-(d ** 2) / (2 * 1.5 ** 2))
    return BASE[zone_type[cell]] * f

# 3. generate one day of requests (Poisson = realistic randomness)
rows = []
for hour in range(24):
    for c in cells:
        lat0, lng0 = h3.cell_to_latlng(c)
        for _ in range(np.random.poisson(rate(c, hour))):
            lat = lat0 + random.uniform(-0.004, 0.004)
            lng = lng0 + random.uniform(-0.004, 0.004)
            rows.append({"hour": hour, "minute": random.randint(0, 59),
                         "lat": lat, "lng": lng,
                         "zone": h3.latlng_to_cell(lat, lng, RES)})
df = pd.DataFrame(rows)
df.to_csv("outputs/requests_day1.csv", index=False)
print(f"{len(df)} requests generated")

# 4. map for one hour
counts = df[df.hour == SHOW_HOUR].groupby("zone").size()
mx = counts.max()
m = folium.Map(location=CENTER, zoom_start=13, tiles="OpenStreetMap")
for c in cells:
    n = int(counts.get(c, 0))
    folium.Polygon(
        locations=h3.cell_to_boundary(c),
        color="#444", weight=1, fill=True,
        fill_color="#d7191c", fill_opacity=0.15 + 0.7 * n / mx,
        tooltip=f"{zone_type[c]} | {n} requests at {SHOW_HOUR}:00",
    ).add_to(m)
m.save("outputs/demand_map.html")
print("Open outputs/demand_map.html in your browser")