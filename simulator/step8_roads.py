r"""
Step 8: download the real road network around your city (OpenStreetMap, free, no account needed)
and save it as outputs/roads.npz so cars can drive on real roads.

Run once from the project root:   python simulator\step8_roads.py
It needs an internet connection and takes about 1 to 3 minutes.
"""
import sys, os, math, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import h3
from city import CENTER, cells
import roads

# ---- CONFIG ----
RADIUS_KM = 4.5                     # roads this far around the centre (the zones themselves cover about 3 km)
OUT = "outputs/roads.npz"


def run(data=None):
    os.makedirs("outputs", exist_ok=True)
    lat0, lng0 = CENTER
    dlat = RADIUS_KM / 110.57
    dlng = RADIUS_KM / (111.32 * math.cos(math.radians(lat0)))
    t0 = time.time()
    if data is None:
        print(f"Downloading roads within {RADIUS_KM} km of {lat0:.4f}, {lng0:.4f} from OpenStreetMap ...")
        print("(this can take 1-3 minutes; the free server is sometimes busy, so it retries)")
        data = roads.download_overpass(lat0 - dlat, lng0 - dlng, lat0 + dlat, lng0 + dlng)
    print("Building the routing network ...")
    G = roads.build_graph(data)
    roads.save_roads(G, OUT)
    print(f"Saved {OUT} ({os.path.getsize(OUT) / 1e6:.1f} MB) in {time.time() - t0:.0f} s")

    # ---- sanity checks on real routes between zone centres ----
    R = roads.RoadNet(OUT)
    centers = {c: h3.cell_to_latlng(c) for c in cells}
    print("\nSample routes between zone centres (road distance vs straight line):")
    ratios, shown = [], 0
    pairs = [(cells[i], cells[(i * 7 + 5) % len(cells)]) for i in range(len(cells))]
    for a, b in pairs:
        if a == b:
            continue
        na, nb = R.snap(*centers[a]), R.snap(*centers[b])
        d, nxt = R.to_target(nb)
        if not np.isfinite(d[na]):
            continue
        straight = math.hypot((centers[a][0] - centers[b][0]) * 111,
                              (centers[a][1] - centers[b][1]) * 111 * math.cos(math.radians(lat0)))
        if straight < 0.5:
            continue
        ratios.append(float(d[na]) / straight)
        if shown < 5:
            print(f"  {straight:5.2f} km straight  ->  {d[na]:5.2f} km by road   (x{d[na] / straight:.2f})")
            shown += 1
    if ratios:
        print(f"Average: roads are {100 * (np.mean(ratios) - 1):.0f}% longer than straight lines "
              f"(typical for a city is 20-40%).")
    inside = sum(1 for c in cells if np.hypot((R.lat - centers[c][0]) * 111, (R.lng - centers[c][1]) * 108).min() < 0.4)
    print(f"{inside} of {len(cells)} zones have a junction within 400 m of their centre.")

    # ---- a picture to check it looks right ----
    segs = []
    for e in range(0, len(R.eu), max(1, len(R.eu) // 30000)):
        lo, hi = R.goff[e], R.goff[e + 1]
        segs.append(np.column_stack([R.glng[lo:hi], R.glat[lo:hi]]))
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.add_collection(LineCollection(segs, colors="#64748b", linewidths=0.4))
    for c in cells:
        b = np.array(h3.cell_to_boundary(c))
        ax.fill(b[:, 1], b[:, 0], fill=False, edgecolor="#dc2626", linewidth=0.8)
    ax.set_xlim(lng0 - dlng, lng0 + dlng); ax.set_ylim(lat0 - dlat, lat0 + dlat)
    ax.set_aspect(1 / math.cos(math.radians(lat0))); ax.set_title(f"Road network ({R.N:,} junctions) with the zones in red")
    plt.tight_layout(); plt.savefig("outputs/step8_roads.png", dpi=130)
    print("\nPicture saved: outputs/step8_roads.png   (open it and check the roads cover the red zones)")
    print("Done. Now restart the app:  python server.py   (the Control room shows 'Real roads')")


if __name__ == "__main__":
    try:
        run()
    except RuntimeError as e:
        sys.exit(f"\n{e}")