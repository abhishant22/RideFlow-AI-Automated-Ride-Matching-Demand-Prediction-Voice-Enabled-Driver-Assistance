"""
roads.py - real road routing from OpenStreetMap data.

  build step (once):   download_overpass() -> build_graph() -> save_roads()      (see step8_roads.py)
  at run time:         RoadNet("outputs/roads.npz")  -> shortest paths, snapping, route polylines

Only numpy + scipy are needed. The road file stores a simplified network: one node per junction or
dead end, one directed edge per road segment, with the exact curve of the road kept as geometry.
"""
import json, math, time, urllib.request, urllib.parse
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial import cKDTree

HIGHWAYS = ("motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|"
            "motorway_link|trunk_link|primary_link|secondary_link|tertiary_link")
OVERPASS_URLS = ["https://overpass-api.de/api/interpreter",
                 "https://overpass.kumi.systems/api/interpreter",
                 "https://overpass.private.coffee/api/interpreter"]


# ======================================================================
# 1. DOWNLOAD (OpenStreetMap via the free Overpass API)
# ======================================================================
def download_overpass(south, west, north, east, log=print):
    query = (f'[out:json][timeout:180];'
             f'way["highway"~"^({HIGHWAYS})$"]["access"!~"^(private|no)$"]["motor_vehicle"!~"^(no|private)$"]'
             f'({south:.5f},{west:.5f},{north:.5f},{east:.5f});(._;>;);out body;')
    body = urllib.parse.urlencode({"data": query}).encode()
    last = None
    for url in OVERPASS_URLS:
        for attempt in (1, 2):
            try:
                log(f"  asking {url.split('/')[2]} (attempt {attempt}) ...")
                req = urllib.request.Request(url, data=body,
                                             headers={"User-Agent": "CabPilot/1.0 (student project)"})
                with urllib.request.urlopen(req, timeout=240) as r:
                    raw = r.read()
                data = json.loads(raw)
                log(f"  downloaded {len(raw) / 1e6:.1f} MB, {len(data.get('elements', []))} map elements")
                return data
            except Exception as e:                      # busy server, timeout, no internet ...
                last = e
                log(f"  failed: {e}")
                time.sleep(4)
    raise RuntimeError(f"Could not download road data ({last}). Check your internet connection and try again.")


# ======================================================================
# 2. BUILD THE ROUTING GRAPH
# ======================================================================
def _hav_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371.0088 * 2 * math.asin(math.sqrt(a))


def build_graph(data, log=print):
    """OSM (Overpass JSON) -> simplified directed road graph as plain numpy arrays."""
    nodes, ways = {}, []
    for el in data.get("elements", []):
        if el["type"] == "node":
            nodes[el["id"]] = (el["lat"], el["lon"])
        elif el["type"] == "way" and len(el.get("nodes", [])) >= 2:
            ways.append(el)
    log(f"  {len(nodes)} points, {len(ways)} roads")

    # --- directed edges, honouring one-way streets and roundabouts ---
    raw = {}                                            # (a, b) -> length km (shortest if repeated)
    rname = {}                                          # (a, b) -> street name
    for w in ways:
        tags = w.get("tags", {})
        street = (tags.get("name") or tags.get("ref") or "").strip()
        seq = [n for n in w["nodes"] if n in nodes]
        ow = str(tags.get("oneway", "")).lower()
        hw = tags.get("highway", "")
        if not ow and hw in ("motorway", "motorway_link"):
            ow = "yes"
        both = True
        if ow in ("-1", "reverse"):
            seq, both = seq[::-1], False
        elif ow in ("yes", "true", "1") or tags.get("junction") in ("roundabout", "circular"):
            both = False
        for a, b in zip(seq, seq[1:]):
            if a == b:
                continue
            km = _hav_km(*nodes[a], *nodes[b])
            for u, v in (((a, b), (b, a)) if both else ((a, b),)):
                if (u, v) not in raw or km < raw[(u, v)]:
                    raw[(u, v)] = km
                    rname[(u, v)] = street

    # --- keep only the largest strongly connected piece (every place reaches every other place) ---
    ids = sorted({x for e in raw for x in e})
    idx = {n: i for i, n in enumerate(ids)}
    eu = np.array([idx[a] for a, b in raw], dtype=np.int64)
    ev = np.array([idx[b] for a, b in raw], dtype=np.int64)
    ew = np.array(list(raw.values()), dtype=np.float64)
    n = len(ids)
    _, lab = connected_components(csr_matrix((np.ones(len(eu)), (eu, ev)), shape=(n, n)),
                                  directed=True, connection="strong")
    big = np.argmax(np.bincount(lab))
    ok = lab == big
    log(f"  largest connected network: {int(ok.sum())} of {n} points")
    keep_ids = [ids[i] for i in range(n) if ok[i]]
    raw = {(a, b): L for (a, b), L in raw.items() if ok[idx[a]] and ok[idx[b]]}
    rname = {k: rname.get(k, "") for k in raw}

    # --- simplify: drop plain mid-road points, keep junctions and dead ends (and the road's curve) ---
    outn, inn = {}, {}
    for (a, b) in raw:
        outn.setdefault(a, set()).add(b)
        inn.setdefault(b, set()).add(a)
    removable = {}
    for x in keep_ids:
        o, i = outn.get(x, set()), inn.get(x, set())
        removable[x] = ((len(o) == 2 and o == i) or (len(o) == 1 and len(i) == 1 and o != i))
    kept = [x for x in keep_ids if not removable[x]]
    kidx = {x: i for i, x in enumerate(kept)}

    best = {}                                           # (u, v) kept nodes -> (km, [point ids], street name)
    for u in kept:
        for v in outn.get(u, ()):
            seq, prev, cur, km, guard = [u, v], u, v, raw[(u, v)], 0
            names = {}                                  # street name -> length along this stretch
            names[rname[(u, v)]] = raw[(u, v)]
            while removable[cur] and guard < 20000:
                cand = [c for c in outn[cur] if c != prev]
                if not cand:
                    break
                nxt = cand[0]
                km += raw[(cur, nxt)]
                names[rname[(cur, nxt)]] = names.get(rname[(cur, nxt)], 0) + raw[(cur, nxt)]
                seq.append(nxt)
                prev, cur = cur, nxt
                guard += 1
            if removable.get(cur, False) or cur == u:   # a closed loop or a broken chain: skip
                continue
            key = (kidx[u], kidx[cur])
            if key not in best or km < best[key][0]:
                named = {n: L for n, L in names.items() if n}
                best[key] = (km, seq, max(named, key=named.get) if named else "")

    elist = sorted(best)
    offs, glat, glng = [0], [], []
    for key in elist:
        for pid in best[key][1]:
            glat.append(nodes[pid][0])
            glng.append(nodes[pid][1])
        offs.append(len(glat))
    out = {
        "node_lat": np.array([nodes[x][0] for x in kept]),
        "node_lng": np.array([nodes[x][1] for x in kept]),
        "edge_u": np.array([k[0] for k in elist], dtype=np.int32),
        "edge_v": np.array([k[1] for k in elist], dtype=np.int32),
        "edge_km": np.array([best[k][0] for k in elist]),
        "edge_name": np.array([best[k][2] for k in elist], dtype=str),
        "geom_off": np.array(offs, dtype=np.int64),
        "geom_lat": np.array(glat), "geom_lng": np.array(glng),
    }
    log(f"  simplified network: {len(kept)} junctions, {len(elist)} road segments, "
        f"{out['edge_km'].sum():.0f} km of road")
    return out


def save_roads(arrays, path):
    np.savez_compressed(path, **arrays)


# ======================================================================
# 3. USE IT: shortest paths, snapping, route polylines
# ======================================================================
class RoadNet:
    def __init__(self, path):
        z = np.load(path)
        self.lat, self.lng = z["node_lat"], z["node_lng"]
        self.eu, self.ev, self.ekm = z["edge_u"], z["edge_v"], z["edge_km"]
        self.goff, self.glat, self.glng = z["geom_off"], z["geom_lat"], z["geom_lng"]
        self.ename = z["edge_name"] if "edge_name" in z.files else None     # older road files have no names
        self.N = len(self.lat)
        self.fwd = csr_matrix((self.ekm, (self.eu, self.ev)), shape=(self.N, self.N))
        self.rev = self.fwd.T.tocsr()                   # distances *to* a target = search from it backwards
        self.eidx = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(self.eu, self.ev))}
        self.lat0, self.lng0 = float(self.lat.mean()), float(self.lng.mean())
        self._kx = 111.32 * math.cos(math.radians(self.lat0))
        self._ky = 110.57
        self.tree = cKDTree(np.column_stack([(self.lng - self.lng0) * self._kx,
                                             (self.lat - self.lat0) * self._ky]))
        self._cache = {}
        self.total_km = float(self.ekm.sum())

    # ----- places -----
    def snap(self, lat, lng):
        return int(self.tree.query([(lng - self.lng0) * self._kx, (lat - self.lat0) * self._ky])[1])

    def nearest_k(self, lat, lng, k):
        _, i = self.tree.query([(lng - self.lng0) * self._kx, (lat - self.lat0) * self._ky], k=k)
        return [int(x) for x in np.atleast_1d(i)]

    def pos(self, node):
        return (float(self.lat[node]), float(self.lng[node]))

    # ----- shortest paths (to a target; the answer for every start node at once) -----
    def to_target(self, node, limit=None):
        """(dist_km[start], next_hop[start]) for every start node. Full searches are cached."""
        if limit is None and node in self._cache:
            return self._cache[node]
        dist, pred = dijkstra(self.rev, directed=True, indices=int(node), return_predecessors=True,
                              limit=np.inf if limit is None else float(limit))
        out = (dist.astype(np.float32), pred.astype(np.int32))
        if limit is None:
            self._cache[node] = out
        return out

    def path_nodes(self, start, nxt, target):
        path, cur, guard = [int(start)], int(start), 0
        while cur != target:
            cur = int(nxt[cur])
            if cur < 0:
                return None
            path.append(cur)
            guard += 1
            if guard > self.N:
                return None
        return path

    # ----- routes: a polyline a vehicle can drive along -----
    def route(self, start, nxt, target, lead=None):
        """Build a drivable route. `lead` = points from a car's exact position up to (not including)
        the junction `start`, for a car that is mid-block."""
        nodes = self.path_nodes(start, nxt, target)
        if nodes is None:
            return None
        pts = [tuple(p) for p in (lead or [])]
        node_pt = []
        pts.append(self.pos(nodes[0]))
        node_pt.append(len(pts) - 1)
        eids = []
        for a, b in zip(nodes, nodes[1:]):
            e = self.eidx[(a, b)]
            eids.append(e)
            lo, hi = self.goff[e], self.goff[e + 1]
            for la, lo_ in zip(self.glat[lo + 1:hi], self.glng[lo + 1:hi]):
                pts.append((float(la), float(lo_)))
            node_pt.append(len(pts) - 1)
        rt = self._make(pts, node_pt, nodes)
        rt["edges"] = eids
        rt["edge_names"] = [self._name(e) for e in eids]
        rt["steps"] = self._steps(rt, eids)
        return rt

    # ----- turn-by-turn -----
    def _bearing_pts(self, e, first):
        """Direction (degrees, 0 = north) a road segment leaves its start (first) or enters its end."""
        lo, hi = self.goff[e], self.goff[e + 1]
        la, lg = self.glat[lo:hi], self.glng[lo:hi]
        if first:
            a, rng = 0, range(1, len(la))
        else:
            a, rng = len(la) - 1, range(len(la) - 2, -1, -1)
        for j in rng:
            dlat, dlng = (la[j] - la[a]) * (1 if first else -1), (lg[j] - lg[a]) * (1 if first else -1)
            if abs(dlat) + abs(dlng) > 2e-7:
                return (math.degrees(math.atan2(dlng * math.cos(math.radians(la[a])), dlat)) + 360) % 360
        return None

    def _name(self, e):
        return str(self.ename[e]) if self.ename is not None else ""

    def _steps(self, rt, eids):
        """The manoeuvres along a route: where to turn, which way, onto which street."""
        steps = []
        nc = rt["node_cum"]
        for i in range(1, len(eids)):
            bi, bo = self._bearing_pts(eids[i - 1], False), self._bearing_pts(eids[i], True)
            if bi is None or bo is None:
                continue
            delta = (bo - bi + 540) % 360 - 180            # + = right, - = left
            nm_prev, nm_cur = self._name(eids[i - 1]), self._name(eids[i])
            at = nc[i]
            if steps and at - steps[-1]["at"] < 0.03 and steps[-1]["kind"] != "start":   # junction made of tiny pieces
                steps[-1]["delta"] += delta
                steps[-1]["at"], steps[-1]["name"] = at, nm_cur
                steps[-1]["kind"] = self._kind(steps[-1]["delta"])
                if steps[-1]["kind"] in ("straight", "slight_left", "slight_right") and nm_cur == steps[-1]["from"]:
                    steps.pop()
                continue
            kind = self._kind(delta)
            real_turn = kind in ("left", "right", "sharp_left", "sharp_right", "uturn")
            if real_turn or (nm_cur and nm_cur != nm_prev):       # a gentle bend on the same street is not a manoeuvre
                steps.append({"at": at, "kind": kind, "delta": delta, "name": nm_cur, "from": nm_prev})
        steps.append({"at": rt["total"], "kind": "arrive", "delta": 0.0, "name": "", "from": ""})
        return steps

    @staticmethod
    def _kind(delta):
        a = abs(delta)
        if a < 20:
            return "straight"
        side = "right" if delta > 0 else "left"
        if a < 60:
            return "slight_" + side
        if a < 135:
            return side
        if a < 170:
            return "sharp_" + side
        return "uturn"

    @staticmethod
    def guidance(rt, max_steps=6):
        """What is coming up: the road we are on and the next few manoeuvres with distances."""
        s, steps = rt["s"], rt.get("steps")
        if steps is None:
            return None
        nc = rt["node_cum"]
        on, edges = "", rt.get("edges")
        if edges:
            import bisect
            i = max(0, min(len(edges) - 1, bisect.bisect_right(nc, s + 1e-9) - 1))
            on = rt.get("edge_names", [""] * len(edges))[i] if rt.get("edge_names") else ""
        ahead = [{"kind": st["kind"], "name": st["name"], "in_km": max(0.0, st["at"] - s)}
                 for st in steps if st["at"] > s + 0.004]
        return {"on": on, "steps": ahead[:max_steps]}

    def straight_route(self, p0, p1, end_node=None):
        rt = self._make([tuple(p0), tuple(p1)], [0, 1], [None, end_node])
        rt["end_node"] = end_node
        return rt

    def _make(self, pts, node_pt, nodes):
        a = np.array(pts, dtype=np.float64)
        d = np.diff(a, axis=0)
        seg = np.hypot(d[:, 0] * 111.0, d[:, 1] * 111.0 * math.cos(math.radians(a[0, 0]))) if len(a) > 1 \
            else np.zeros(0)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        return {"pts": a, "cum": cum, "total": float(cum[-1]), "s": 0.0,
                "nodes": list(nodes), "node_cum": [float(cum[i]) for i in node_pt],
                "end_node": nodes[-1]}

    @staticmethod
    def at(rt, s):
        """(lat, lng) after driving s km along the route."""
        cum, pts = rt["cum"], rt["pts"]
        if s <= 0 or len(pts) == 1:
            return (float(pts[0, 0]), float(pts[0, 1]))
        if s >= rt["total"]:
            return (float(pts[-1, 0]), float(pts[-1, 1]))
        j = int(np.searchsorted(cum, s, side="right"))
        seg = cum[j] - cum[j - 1]
        f = (s - cum[j - 1]) / seg if seg > 0 else 0.0
        p = pts[j - 1] + (pts[j] - pts[j - 1]) * f
        return (float(p[0]), float(p[1]))

    @staticmethod
    def remaining(rt, max_pts=220):
        """The part of the route still ahead, as [[lat, lng], ...] (thinned for the browser)."""
        s, cum, pts = rt["s"], rt["cum"], rt["pts"]
        j = int(np.searchsorted(cum, s, side="right"))
        ahead = [list(RoadNet.at(rt, s))] + [[float(p[0]), float(p[1])] for p in pts[j:]]
        if len(ahead) > max_pts:
            step = math.ceil(len(ahead) / max_pts)
            ahead = ahead[::step] + ([ahead[-1]] if (len(ahead) - 1) % step else [])
        return [[round(x, 6), round(y, 6)] for x, y in ahead]

    @staticmethod
    def whole(rt, max_pts=220):
        r = dict(rt); r["s"] = 0.0
        return RoadNet.remaining(r, max_pts)