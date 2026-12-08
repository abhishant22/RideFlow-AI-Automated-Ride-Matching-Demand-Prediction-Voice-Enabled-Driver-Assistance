import math, random
import numpy as np
import h3

CENTER = (13.0827, 80.2707)
RES = 8
RINGS = 3
random.seed(42); np.random.seed(42)

TYPES = ["office", "station", "college", "market", "residential", "nightlife"]
BASE = {"office": 30, "station": 40, "college": 20,
        "market": 25, "residential": 15, "nightlife": 18}
PEAKS = {"office": [9, 18], "station": [8, 18, 22], "college": [9, 16],
         "market": [11, 17], "residential": [7, 20], "nightlife": [22, 23, 0]}

center_cell = h3.latlng_to_cell(*CENTER, RES)
cells = list(h3.grid_disk(center_cell, RINGS))
zone_type = {c: random.choice(TYPES) for c in cells}
zone_type[center_cell] = "station"


def rate(cell, hour):
    """Requests per hour for a zone at a given hour."""
    f = 0.2
    for p in PEAKS[zone_type[cell]]:
        d = min(abs(hour - p), 24 - abs(hour - p))
        f += math.exp(-(d ** 2) / (2 * 1.5 ** 2))
    return BASE[zone_type[cell]] * f


def random_point(cell):
    """A random (lat, lng) inside a zone."""
    lat0, lng0 = h3.cell_to_latlng(cell)
    return (lat0 + random.uniform(-0.004, 0.004),
            lng0 + random.uniform(-0.004, 0.004))