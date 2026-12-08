"""
engine.py - the simulation + recommendation brain, built to be driven one
simulated minute at a time (so a GUI can call it).
"""
import bisect, math, os, random
from collections import deque, Counter
import numpy as np, pandas as pd
import h3
from city import cells, zone_type, rate, RES

try:
    from roads import RoadNet
except Exception:                                   # scipy missing: straight-line world only
    RoadNet = None

try:
    import lightgbm as lgb
except Exception:                                   # LightGBM not installed: simple forecast only
    lgb = None

# ---------------- SETTINGS ----------------
SPEED_KMH = 25
KM_PER_MIN = SPEED_KMH / 60
DEMAND_SCALE = 0.25
RAIN_BOOST = 1.4
MAX_PICKUP_KM = 1.5
PATIENCE_MIN = 8
START_AFTER = 60        # AI starts after 60 min of watching demand
REPO_EVERY = 5          # recommendation round every 5 min
MAX_REPO_KM = 4.0
TRAVEL_COST = 1.0
NOISE = 0.3
FOLLOW_RATE = 0.8       # share of (non-human) drivers who follow advice
REC_EXPIRY = 10         # a recommendation expires after 10 min
OFFER_EXPIRY = 4        # a ride offer expires after 4 min
MAX_PICKUP_ROAD_KM = 2.0   # on real roads: a rider is matched only to a driver within 2 km BY ROAD
PICKUP_SEARCH_KM = 3.0     # how far (by road) we search around a rider
MAX_REPO_ROAD_KM = 5.0     # on real roads: only suggest zones within 5 km by road
FARE_BASE, FARE_PER_KM = 40, 14     # rupees

FIRST = ["Priya", "Arjun", "Kavya", "Rahul", "Meera", "Karthik", "Divya", "Suresh",
         "Anitha", "Vikram", "Lakshmi", "Rohit", "Sneha", "Manoj", "Deepa", "Aditya",
         "Nisha", "Ganesh", "Pooja", "Harish", "Revathi", "Naveen", "Swathi", "Bala"]
LAST = ["Kumar", "Raj", "Iyer", "Nair", "Reddy", "Sharma", "Menon", "Pillai",
        "Das", "Singh", "Murthy", "Rao"]
URGENT_REASONS = ["I have a train to catch", "I'm late for an exam", "I have a flight to catch",
                  "I'm late for a hospital appointment", "I'm late for a job interview"]
QUIRKS = ["I'm standing near the main gate.", "I'm wearing a blue jacket.",
          "Please call me when you're close.", "I have two small bags.",
          "I'm by the tea stall, opposite the bus stop."]
CALL_LINES = ["Hi, I'm waiting near the main entrance.", "Yes, I'm at the pickup point. Thank you!",
              "Hello! Please come to the gate, I'm there.", "Hi, I can see the road. Please keep coming."]
CANCEL_WORDS = ("cancel", "can't come", "cannot come", "not coming")
ARRIVED_WORDS = ("arrived", "i'm here", "im here", "i am here", "reached", "outside", "at the pickup")
ETA_WORDS = ("min", "on my way", "omw", "coming", "otw", "way")
LATE_WORDS = ("traffic", "late", "delay", "sorry", "stuck", "jam")
WHERE_WORDS = ("where", "location", "exact", "landmark", "which gate")
FEMALE_NAMES = {"Priya", "Kavya", "Meera", "Divya", "Anitha", "Lakshmi", "Sneha", "Deepa",
                "Nisha", "Pooja", "Revathi", "Swathi"}
CALL_CHANCE = 0.4        # share of rides where the rider phones the driver with a question
CALL_EXPIRY = 3          # a ringing call is missed after 3 simulated minutes

# Questions riders phone in with. "pen" = rating stars lost, "pen_u" = extra stars lost if the
# rider is in a hurry, "cancel" = chance the rider cancels after hearing that answer.
QUERIES = {
    "where": {"phase": "pickup", "label": "asks where you are",
        "scripts": [["Hello? Hi, um... where are you right now?", "I'm at {from} and I can't see any cab."],
                    ["Hi, yes, hello. Are you coming?", "I've been standing here for a while."]],
        "options": [
            {"id": "soon", "label": "Almost there, about 2 minutes", "pen": 0, "cancel": 0,
             "reply": ["Okay, great. I'll keep watching for you.", "Thank you!"]},
            {"id": "late", "label": "Stuck in traffic, 5 more minutes", "pen": 0, "pen_u": 1, "cancel": 0.15,
             "reply": ["Oh no... okay. Please be as quick as you can.", "Thanks."],
             "reply_cancel": ["Five more minutes? I can't wait that long.", "I'll book another cab. Sorry."]}]},
    "gate": {"phase": "pickup", "label": "asks which side to come to",
        "scripts": [["Hello, which side should I come to?", "Is it the main road, or the inner lane?"]],
        "options": [
            {"id": "main", "label": "Main road, please", "pen": 0, "cancel": 0,
             "reply": ["Main road. Okay, coming now.", "See you there!"]},
            {"id": "inner", "label": "Inner lane is fine", "pen": 0, "cancel": 0,
             "reply": ["Inner lane, got it.", "I'll walk over. Thanks!"]}]},
    "wait": {"phase": "pickup", "label": "asks you to wait a couple of minutes",
        "scripts": [["Hi, sorry, can you wait two minutes?", "I'm just coming down."]],
        "options": [
            {"id": "yes", "label": "Sure, I'll wait", "pen": 0, "cancel": 0,
             "reply": ["Oh, thank you so much!", "I'll be quick."]},
            {"id": "no", "label": "Sorry, I can't wait", "pen": 1, "cancel": 0.5,
             "reply": ["Oh... okay. Fine, I'm coming right now."],
             "reply_cancel": ["Oh... okay. Then please cancel it, I'll book something else.", "Bye."]}]},
    "pay": {"phase": "pickup", "label": "asks if you accept UPI", "needs": "noncash",
        "scripts": [["Hello? Quick question, do you take UPI?", "I don't have any cash on me."]],
        "options": [
            {"id": "yes", "label": "Yes, UPI is fine", "pen": 0, "cancel": 0,
             "reply": ["Perfect, thank you!"]},
            {"id": "no", "label": "Cash only, sorry", "pen": 1, "cancel": 0.7,
             "reply": ["Hmm... okay. I'll find some cash on the way."],
             "reply_cancel": ["Oh no. Then I'll cancel and book another cab, sorry.", "Bye."]}]},
    "route": {"phase": "trip", "label": "asks to change the route",
        "scripts": [["Excuse me, can we take the main road?", "It's usually quicker at this time."]],
        "options": [
            {"id": "yes", "label": "Sure, I'll take the main road", "pen": 0, "cancel": 0,
             "reply": ["Great, thanks!"]},
            {"id": "no", "label": "Sorry, this route is quicker", "pen": 0, "cancel": 0,
             "reply": ["Okay, if you say so."]}]},
    "stop": {"phase": "trip", "label": "asks for a quick stop on the way",
        "scripts": [["Hi, sorry, can you stop for a minute at a pharmacy?", "It'll be very quick."]],
        "options": [
            {"id": "yes", "label": "Okay, a quick stop", "pen": 0, "cancel": 0,
             "reply": ["Thank you so much!"]},
            {"id": "no", "label": "Sorry, I can't stop", "pen": 0, "cancel": 0,
             "reply": ["No problem, I understand."]}]},
}
COMPASS = ["north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west"]

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
centers = {c: h3.cell_to_latlng(c) for c in cells}
ZONE_NO = {c: i + 1 for i, c in enumerate(cells)}


def zone_label(c):
    return f"Zone {ZONE_NO[c]} ({zone_type[c]})"


def clock_of(t):
    h, m = divmod(int(t) % 1440, 60)
    return f"{DAY_NAMES[(int(t) // 1440) % 7]} {h:02d}:{m:02d}"


def bearing(a, b):
    """Compass bearing in degrees (0 = north, 90 = east) from point a to point b."""
    dlat = b[0] - a[0]
    dlng = (b[1] - a[1]) * math.cos(math.radians(a[0]))
    return (math.degrees(math.atan2(dlng, dlat)) + 360) % 360


def compass_name(deg):
    return COMPASS[int((deg + 22.5) // 45) % 8]


# ---------------- forecast table (learned from Step 3 history) ----------------
def _load_share():
    hist = pd.read_csv("outputs/demand_history.csv", parse_dates=["time"])
    hist["dow"] = hist.time.dt.day_of_week
    hist["hour"] = hist.time.dt.hour
    tbl = hist.groupby(["dow", "hour", "zone"])["count"].mean().unstack("zone")
    tbl = tbl.reindex(columns=cells).fillna(0)
    return tbl.div(tbl.sum(axis=1).replace(0, 1), axis=0)


SHARE = _load_share()

MODEL_PATH = "outputs/demand_model.txt"
MODEL_FEATURES = ["slot", "dow", "is_weekend", "rain", "ztype_code", "zone_code",
                  "lag1", "last_hour", "same_time_last_week", "neighbors_lag1"]


def _load_lgbm():
    """Load the LightGBM model trained by step3_forecast.py, plus what it needs to be used live."""
    if lgb is None or not os.path.exists(MODEL_PATH):
        return None
    try:
        booster = lgb.Booster(model_file=MODEL_PATH)
        names = booster.feature_name()
        if sorted(names) != sorted(MODEL_FEATURES):
            return None
        hist = pd.read_csv("outputs/demand_history.csv", parse_dates=["time"])
        hist["dow"] = hist.time.dt.day_of_week
        hist["slot"] = hist.time.dt.hour * 4 + hist.time.dt.minute // 15
        # the model was trained at the history's demand level; the live world may use a different one,
        # so we measure the ratio and convert (inputs down to training level, predictions back up)
        dry = hist[(hist.rain == 0) & (hist.dow < 5)]
        hist_slot_total = dry.groupby("time")["count"].sum().mean()
        live_slot_total = np.mean([sum(rate(c, sl // 4) for c in cells) * DEMAND_SCALE / 4
                                   for sl in range(96)])
        scale = float(live_slot_total / hist_slot_total) if hist_slot_total > 0 else 1.0
        # "same time last week" = what actually happened in the last week of the history
        last = hist[hist.time > hist.time.max() - pd.Timedelta(days=7)]
        lastweek = {}
        for (dw, sl), g in last.groupby(["dow", "slot"]):
            lastweek[(int(dw), int(sl))] = dict(zip(g["zone"], g["count"]))
        # how much did rain raise demand in the training history? (to warn if the live world differs)
        rain_boost = None
        if (hist.rain == 1).any():
            hist["wk"] = (hist.dow >= 5).astype(int)
            dry_mean = (hist[hist.rain == 0].groupby(["zone", "slot", "wk"])["count"].mean()
                        .rename("dry").reset_index())
            wet = hist[hist.rain == 1].merge(dry_mean, on=["zone", "slot", "wk"], how="left").dropna(subset=["dry"])
            if wet["dry"].sum() > 0:
                rain_boost = float(wet["count"].sum() / wet["dry"].sum())
        # same category codes as step3 (alphabetical order)
        ztypes = {t: i for i, t in enumerate(sorted(set(zone_type.values())))}
        zcodes = {c: i for i, c in enumerate(sorted(cells))}
        nbrs = {c: [n for n in h3.grid_ring(c, 1) if n in zcodes] for c in cells}
        return {"booster": booster, "names": names, "scale": scale, "lastweek": lastweek,
                "ztype": ztypes, "zone": zcodes, "nbrs": nbrs,
                "days": int((hist.time.max() - hist.time.min()).days) + 1, "rain_boost": rain_boost}
    except Exception as e:                           # a broken model file must not break the app
        print("LightGBM model could not be loaded:", e)
        return None


LGBM = _load_lgbm()


ROAD_PATH = "outputs/roads.npz"


TURN_TEXT = {"left": "Turn left", "right": "Turn right", "slight_left": "Bear left",
             "slight_right": "Bear right", "sharp_left": "Take a sharp left", "sharp_right": "Take a sharp right",
             "uturn": "Make a U-turn", "straight": "Continue straight"}


def _step_text(step, nav_kind, place, rider):
    """One human sentence for a manoeuvre, e.g. 'Turn left onto Mount Road'."""
    if step["kind"] == "arrive":
        return {"pickup": f"Arrive at {rider}'s pickup point", "dropoff": "Arrive at the drop-off",
                "reposition": f"Arrive in {place}"}[nav_kind]
    return TURN_TEXT[step["kind"]] + (f" onto {step['name']}" if step["name"] else "")


def _load_roads():
    if RoadNet is None or not os.path.exists(ROAD_PATH):
        return None
    try:
        return RoadNet(ROAD_PATH)
    except Exception as e:                           # a broken road file must not break the app
        print("Road network could not be loaded:", e)
        return None


ROADS = _load_roads()
if ROADS:
    ZONE_NODE = {c: ROADS.snap(*centers[c]) for c in cells}                  # junction nearest each zone centre
    ZONE_HUBS = {c: ROADS.nearest_k(*centers[c], 5) for c in cells}          # trip destinations inside each zone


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


class Sim:
    def __init__(self, n_drivers=35, ai=True, seed=1, focus=0, start_minute=7 * 60, forecaster=None, routing=None):
        self.ai, self.focus = ai, focus
        self.roads = ROADS if (routing in (None, "roads") and ROADS) else None
        self.routing = "roads" if self.roads else "straight"
        self.road_km_sum = self.straight_km_sum = 0.0
        self.forecaster = forecaster or ("lgbm" if LGBM else "simple")
        if self.forecaster == "lgbm" and not LGBM:
            self.forecaster = "simple"
        self._pc_key, self._pc = None, None             # cache: one forecast per simulated minute
        self._fc_pending = None
        self.fc_stats = {k: {"abs": 0.0, "n": 0, "bias": 0.0} for k in ("simple", "lgbm")}
        self.fc_series = deque(maxlen=48)
        self.drng = random.Random(seed)               # riders + start spots (same in every world)
        self.nprng = np.random.default_rng(seed)      # rider arrivals
        self.prng = random.Random(seed + 99)          # policy randomness
        self.irng = random.Random(seed + 7)           # rider identities (names, phones)
        self.crng = random.Random(seed + 13)          # chat behaviour (human driver only)
        self.chat = {}                                # rider id -> list of messages
        self.t = self.t0 = start_minute
        self.rain = False
        self.events = {}                              # zone -> (multiplier, until_minute)
        self.drivers = [{"id": i, "pos": self._point(self.drng.choice(cells)),
                         "state": "idle", "target": None, "target_zone": None,
                         "req": None, "idle_min": 0, "rides": 0, "repo_km": 0.0,
                         "online": True, "online_min": 0, "earnings": 0, "trips": [],
                         "log": deque(maxlen=60), "trail": deque(maxlen=40), "ratings": [],
                         "route": None, "node": None}
                        for i in range(n_drivers)]
        if self.roads:                                # cars start at junctions, on real roads
            for d in self.drivers:
                d["node"] = ROADS.snap(*d["pos"])
                d["pos"] = ROADS.pos(d["node"])
        self.pending, self.rid = [], 0
        self.recent, self.zone_recent = [], deque(maxlen=60)
        self.completed = self.unmet = self.wait_sum = 0
        self.unmet_by_type = Counter()
        self.history, self.recs = [], []
        self.pending_rec, self.cooldown_until = None, 0
        self.pending_offer = None
        self.pending_call = None
        self.offer_stats = Counter()
        self.feed = deque(maxlen=10)

    # ---------- helpers ----------
    def _point(self, cell):
        lat0, lng0 = h3.cell_to_latlng(cell)
        return (lat0 + self.drng.uniform(-0.004, 0.004),
                lng0 + self.drng.uniform(-0.004, 0.004))

    def _dlog(self, d, text):
        d["log"].append((self.t, text))

    def _identity(self):
        r = self.irng
        return {"name": f"{r.choice(FIRST)} {r.choice(LAST)[0]}.",
                "phone": f"+91 9•••• ••{r.randint(100, 999)}",
                "rating": round(r.uniform(4.0, 5.0), 1),
                "pax": r.choice([1, 1, 1, 2, 2, 3]),
                "pay": r.choice(["Cash", "UPI", "Card"]),
                "urgent": r.random() < 0.2, "reason": r.choice(URGENT_REASONS),
                "quirk": r.choice(QUIRKS)}

    def clock(self):
        h, m = divmod(self.t % 1440, 60)
        return f"{DAY_NAMES[(self.t // 1440) % 7]} {h:02d}:{m:02d}"

    def say(self, msg):
        self.feed.appendleft(f"{self.clock()}  {msg}")

    def start_event(self, cell, mult=3.0, minutes=90):
        self.events[cell] = (mult, self.t + minutes)
        self.say(f"Event started in {zone_label(cell)}: demand x{mult:g} for {minutes} min")

    def advance(self, minutes):
        for _ in range(minutes):
            self.step()
        return self

    def warm_up(self, minutes=60):
        """Run with every driver on autopilot (no human), then hand driver #0 to the human."""
        focus, self.focus = self.focus, None
        self.advance(minutes)
        self.focus = focus
        self.feed.clear()
        return self

    # ---------- the forecasts ----------
    def model_name(self):
        return "LightGBM model" if self.forecaster == "lgbm" else "simple forecast"

    def predict(self):
        """Expected requests/hour per zone for the next ~15 minutes, from the chosen forecaster."""
        key = (self.t, self.rain, self.forecaster)
        if self._pc_key != key:
            self._pc = self._predict_lgbm() if self.forecaster == "lgbm" else self._predict_simple()
            self._pc_key = key
        return self._pc

    def _predict_simple(self):
        """Zone share of demand by weekday and hour, scaled by recent demand."""
        recent = self.recent[-60:]
        city_rate = sum(recent) * 60 / max(1, len(recent))
        tn = self.t + 15
        row = SHARE.loc[((tn // 1440) % 7, (tn // 60) % 24)]
        window = list(self.zone_recent)[-30:]
        n = max(1, len(window))
        zr = Counter()
        for cnt in window:
            zr.update(cnt)
        return {c: 0.7 * row[c] * city_rate + 0.3 * zr[c] * 60 / n for c in cells}

    def _predict_lgbm(self):
        """The trained LightGBM model, fed with live data in the same form it was trained on."""
        M = LGBM
        tn = self.t + 7                                    # centre of the next 15 minutes
        slot, dow = (tn // 15) % 96, (tn // 1440) % 7
        hist = list(self.zone_recent)
        last15, last60 = Counter(), Counter()
        for cnt in hist[-15:]:
            last15.update(cnt)
        for cnt in hist[-60:]:
            last60.update(cnt)
        inv = 1.0 / M["scale"]                             # live demand level -> training level
        lw = M["lastweek"].get((dow, slot), {})
        rows = []
        for c in cells:
            nb = [last15[n] for n in M["nbrs"][c]]
            rows.append([slot, dow, int(dow >= 5), int(self.rain), M["ztype"][zone_type[c]],
                         M["zone"][c], last15[c] * inv, last60[c] * inv, float(lw.get(c, 0.0)),
                         (sum(nb) / len(nb) * inv) if nb else 0.0])
        X = pd.DataFrame(rows, columns=MODEL_FEATURES)[M["names"]]
        per15 = M["booster"].predict(X)                    # expected requests per 15 min (training level)
        return {c: float(p) * 4 * M["scale"] for c, p in zip(cells, per15)}   # -> requests/hour, live level

    def _fc_tick(self):
        """Every 15 minutes, score both forecasters on the window that just finished (same data, fair)."""
        t = self.t
        if t % 15 != 0:
            return
        p = self._fc_pending
        if p and p["t0"] - self.t0 >= 60:                  # skip the first hour (history still filling)
            act = Counter()
            for cnt in list(self.zone_recent)[-15:]:
                act.update(cnt)
            for name, pred in p["preds"].items():
                st = self.fc_stats[name]
                st["abs"] += sum(abs(pred[c] / 4 - act[c]) for c in cells)
                st["bias"] += sum(pred[c] / 4 - act[c] for c in cells)
                st["n"] += len(cells)
            self.fc_series.append({"t": t, "actual": sum(act.values()),
                                   **{k: sum(v.values()) / 4 for k, v in p["preds"].items()}})
        preds = {"simple": self._predict_simple()}
        if LGBM:
            preds["lgbm"] = self._predict_lgbm()
        self._fc_pending = {"t0": t, "preds": preds}

    def fc_view(self):
        """Live accuracy of both forecasters, for the Control room."""
        def mae(k):
            st = self.fc_stats[k]
            return round(st["abs"] / st["n"], 3) if st["n"] else None
        ms, ml = mae("simple"), mae("lgbm")
        better = round(100 * (ms - ml) / ms, 1) if (ms and ml is not None) else None
        n = self.fc_stats["simple"]["n"] // len(cells)
        return {"available": LGBM is not None, "driving": self.forecaster, "windows": n,
                "mae_simple": ms, "mae_lgbm": ml, "lgbm_better_pct": better,
                "series": [[x["t"], round(x["actual"], 1), round(x["simple"], 1),
                            round(x.get("lgbm", x["simple"]), 1)] for x in self.fc_series],
                "info": ({"features": len(LGBM["names"]), "history_days": LGBM["days"],
                          "scale": round(LGBM["scale"], 3),
                          "rain_trained": (round(LGBM["rain_boost"], 2) if LGBM["rain_boost"] else None),
                          "rain_live": RAIN_BOOST,
                          "mismatch": bool(LGBM["rain_boost"] and
                                           abs(LGBM["rain_boost"] - RAIN_BOOST) / RAIN_BOOST > 0.15)}
                         if LGBM else None)}

    def supply(self):
        here = {c: 0 for c in cells}
        inbound = {c: 0 for c in cells}
        for d in self.drivers:
            if not d["online"]:
                continue
            if d["state"] == "idle":
                z = h3.latlng_to_cell(d["pos"][0], d["pos"][1], RES)
                if z in here:
                    here[z] += 1
            elif d["state"] == "reposition":
                inbound[d["target_zone"]] += 1
        return here, inbound

    # ---------- the recommendation engine ----------
    # ---------- real-road helpers ----------
    def _start_node_km(self, d):
        """The junction a car can start a new route from, and the km to get there."""
        rt = d.get("route")
        if rt is None:
            return d["node"], 0.0
        i = bisect.bisect_right(rt["node_cum"], rt["s"] + 1e-9)
        if i >= len(rt["node_cum"]):
            return rt["end_node"], 0.0
        return rt["nodes"][i], rt["node_cum"][i] - rt["s"]

    def _ahead(self, d):
        """(junction, points from the car's exact position to it, km): where a new route starts."""
        rt = d.get("route")
        if rt is None:
            return d["node"], [], 0.0
        s, nc = rt["s"], rt["node_cum"]
        i = bisect.bisect_right(nc, s + 1e-9)
        if i >= len(nc):
            return rt["end_node"], [], 0.0
        cum, pts = rt["cum"], rt["pts"]
        j0 = int(np.searchsorted(cum, s, side="right"))
        j1 = int(np.searchsorted(cum, nc[i] - 1e-9, side="left"))
        lead = [RoadNet.at(rt, s)] + [(float(p[0]), float(p[1])) for p in pts[j0:j1]]
        return rt["nodes"][i], lead, float(nc[i] - s)

    def _set_route(self, d, target_node, nxt):
        node, lead, _ = self._ahead(d)
        rt = ROADS.route(node, nxt, target_node, lead)
        if rt is None:                                # should not happen; drive straight rather than freeze
            rt = ROADS.straight_route(d["pos"], ROADS.pos(target_node), target_node)
        d["route"] = rt

    def _stop(self, d):
        """The car stops where it is (a cancelled ride, going offline): park it at the nearest junction."""
        if self.roads:
            d["route"] = None
            d["node"] = ROADS.snap(*d["pos"])
            d["pos"] = ROADS.pos(d["node"])

    def _nearest(self, cands, r):
        """The best driver for a rider and how far they are (km). Road distance when on real roads."""
        if not self.roads:
            best = min(cands, key=lambda d: dist_km(d["pos"], r["pos"]))
            return best, dist_km(best["pos"], r["pos"])
        rd = r.get("rd")
        if rd is None:
            rd = r["rd"] = ROADS.to_target(r["node"], limit=PICKUP_SEARCH_KM)
        best, bk = None, float("inf")
        for d in sorted(cands, key=lambda d: dist_km(d["pos"], r["pos"]))[:8]:
            node, lead_km = self._start_node_km(d)
            km = lead_km + float(rd[0][node])
            if km < bk:
                best, bk = d, km
        return best, bk

    def _pickup_km(self, d, r):
        if not self.roads:
            return dist_km(d["pos"], r["pos"])
        node, lead_km = self._start_node_km(d)
        km = lead_km + float(r["rd"][0][node])
        return km if math.isfinite(km) else dist_km(d["pos"], r["pos"])

    def _start_reposition(self, d, zone):
        d.update(state="reposition", target_zone=zone)
        if self.roads:
            zn = ZONE_NODE[zone]
            self._set_route(d, zn, ROADS.to_target(zn)[1])
            d["target"] = ROADS.pos(zn)
        else:
            d["target"] = centers[zone]

    def _begin_trip(self, d, r):
        d["target"] = r["dest"]
        if self.roads:
            self._set_route(d, r["dest_node"], ROADS.to_target(r["dest_node"])[1])

    def _offer_routes(self, d, r):
        """Pickup and trip routes, drawn on the map when a ride is offered."""
        if not self.roads:
            return {"pickup": [[d["pos"][0], d["pos"][1]], [r["pos"][0], r["pos"][1]]],
                    "drop": [[r["pos"][0], r["pos"][1]], [r["dest"][0], r["dest"][1]]],
                    "pickup_km": dist_km(d["pos"], r["pos"])}
        node, lead, _ = self._ahead(d)
        rt1 = ROADS.route(node, r["rd"][1], r["node"], lead)
        rt2 = ROADS.route(r["node"], ROADS.to_target(r["dest_node"])[1], r["dest_node"])
        return {"pickup": RoadNet.whole(rt1) if rt1 else [[d["pos"][0], d["pos"][1]], [r["pos"][0], r["pos"][1]]],
                "drop": RoadNet.whole(rt2) if rt2 else [[r["pos"][0], r["pos"][1]], [r["dest"][0], r["dest"][1]]],
                "pickup_km": rt1["total"] if rt1 else dist_km(d["pos"], r["pos"])}

    def _recommend(self):
        pred = self.predict()
        here, inbound = self.supply()
        idle_now = [d for d in self.drivers if d["online"] and d["state"] == "idle"]
        self.prng.shuffle(idle_now)
        for d in idle_now:                                  # joint: one driver at a time
            is_focus = d["id"] == self.focus
            if is_focus and (self.pending_rec or self.t < self.cooldown_until):
                continue
            z0 = h3.latlng_to_cell(d["pos"][0], d["pos"][1], RES)
            if self.roads:
                nd, lead_km = self._start_node_km(d)
                max_repo = MAX_REPO_ROAD_KM

                def dist_to(c, nd=nd, lead_km=lead_km):
                    return lead_km + float(ROADS.to_target(ZONE_NODE[c])[0][nd])
            else:
                max_repo = MAX_REPO_KM

                def dist_to(c, d=d):
                    return dist_km(d["pos"], centers[c])
            best, best_score = None, -1e9
            for c in cells:
                dist = dist_to(c)
                if dist > max_repo:
                    continue
                others = here[c] - (1 if c == z0 else 0)
                score = (pred[c] / (others + inbound[c] + 1)
                         - TRAVEL_COST * dist + self.prng.uniform(0, NOISE))
                if score > best_score:
                    best, best_score = c, score
            if best is None or best == z0:
                continue                                    # best advice: stay here
            dist = dist_to(best)
            covered = here[best] + inbound[best]
            rec = {"minute": self.t, "driver": d["id"], "zone": best,
                   "label": zone_label(best), "to_type": zone_type[best],
                   "from_type": zone_type.get(z0, "edge"), "km": round(dist, 2),
                   "eta_min": round(dist / KM_PER_MIN, 1), "pred": round(pred[best], 1),
                   "covered": covered, "followed": None,
                   "why": (f"{zone_type[best].title()} zone expects about "
                           f"{pred[best]:.0f} requests/hour ({self.model_name()}) and has "
                           f"{covered} driver(s) there or heading there.")}
            self.recs.append(rec)
            if is_focus:
                self.pending_rec = rec                      # waits for Accept / Ignore
                self.say(f"New recommendation for you: go to {rec['label']}")
            elif self.prng.random() > FOLLOW_RATE:
                rec["followed"] = False                     # driver ignored the advice
                self._dlog(d, f"Ignored AI advice to go to {rec['label']}")
                continue
            else:
                rec["followed"] = True
                self._start_reposition(d, best)
                self._dlog(d, f"Followed AI advice: driving to {rec['label']} "
                              f"({rec['km']} km, expects {rec['pred']} requests/hr)")
            inbound[best] += 1
            if z0 in here:
                here[z0] -= 1

    def accept(self):
        rec = self.pending_rec
        if not rec:
            return
        d = self.drivers[self.focus]
        if d["state"] == "idle" and d["online"]:
            self._start_reposition(d, rec["zone"])
        rec["followed"] = True
        self.pending_rec = None
        self._dlog(d, f"Accepted AI advice: driving to {rec['label']}")
        self.say(f"You accepted: heading to {rec['label']}")

    def ignore(self):
        rec = self.pending_rec
        if not rec:
            return
        rec["followed"] = False
        self.pending_rec = None
        self.cooldown_until = self.t + 10
        self._dlog(self.drivers[self.focus], f"Ignored AI advice to go to {rec['label']}")
        self.say("You ignored the recommendation")

    def set_online(self, flag):
        d = self.drivers[self.focus]
        if flag:
            if not d["online"]:
                self._dlog(d, "Went online")
            d["online"] = True
            return True
        if d["state"] in ("to_pickup", "on_trip"):
            return False
        if self.pending_offer:
            self._release_offer("missed")
        d.update(state="idle", target=None, target_zone=None, online=False)
        self._stop(d)
        self.pending_rec = None
        self.pending_call = None
        self._dlog(d, "Went offline")
        return True

    # ---------- ride offers (the human driver decides) ----------
    def _assign(self, d, r):
        km = self._pickup_km(d, r)
        d.update(state="to_pickup", req=r, target=r["pos"], target_zone=None)
        if self.roads:
            self._set_route(d, r["node"], r["rd"][1])
        r["assigned"] = self.t
        self._dlog(d, f"Ride accepted: pick up {r['name']} at {r['from_label']} ({km:.1f} km away)")

    def _release_offer(self, kind):
        o = self.pending_offer
        if not o:
            return
        r = o["req"]
        r["declined"].add(o["driver"])
        r.pop("held", None)
        self.pending_offer = None
        self.offer_stats[kind] += 1
        word = "declined" if kind == "declined" else "missed (expired)"
        self._dlog(self.drivers[o["driver"]], f"Ride from {r['name']} {word}")

    def accept_ride(self):
        o = self.pending_offer
        if not o:
            return
        r, d = o["req"], self.drivers[self.focus]
        r.pop("held", None)
        self.pending_offer = None
        if r not in self.pending or not d["online"] or d["state"] not in ("idle", "reposition"):
            self.offer_stats["missed"] += 1
            return
        self.pending.remove(r)
        self._assign(d, r)
        self._start_chat(r)
        self.offer_stats["accepted"] += 1
        self.pending_rec = None
        self.say(f"You accepted the ride: pick up {r['name']} at {r['from_label']}")

    def decline_ride(self):
        if self.pending_offer:
            name = self.pending_offer["req"]["name"]
            self._release_offer("declined")
            self.say(f"You declined the ride from {name}")

    # ---------- chat, calls and cancelling ----------
    def _say_chat(self, r, who, text, urgent=False):
        self.chat.setdefault(r["id"], []).append(
            {"t": self.t, "who": who, "text": text, "urgent": urgent})

    def _start_chat(self, r):
        r.update(calm_until=-1, nudges=0, quirk_sent=False, replied=False, penalty=0,
                 call_done=False, call_topic=None,
                 cancel_at=self.crng.randint(1, 3) if self.crng.random() < 0.07 else None)
        if self.crng.random() < CALL_CHANCE:         # this rider will phone with a question
            topics = [k for k, q in QUERIES.items()
                      if not (q.get("needs") == "noncash" and r["pay"] == "Cash")]
            r["call_topic"] = self.crng.choice(topics)
            q = QUERIES[r["call_topic"]]
            r["call_phase"] = q["phase"]
            r["call_at"] = self.crng.randint(1, 2)
            r["call_script"] = self.crng.randrange(len(q["scripts"]))
        self._say_chat(r, "system", f"Ride accepted. You can now chat with {r['name']}")
        if r["urgent"]:
            self._say_chat(r, "rider", f"Hi! I'm in a hurry. {r['reason']}. Please arrive quick! 🙏", True)
        else:
            self._say_chat(r, "rider", f"Hi, I'm at {r['from_label']}. See you soon!")

    def chat_view(self, r):
        return [{"i": k, "time": clock_of(m["t"]), "who": m["who"], "text": m["text"],
                 "urgent": m["urgent"]} for k, m in enumerate(self.chat.get(r["id"], []))]

    def _active_ride(self):
        if self.focus is None:
            return None, None
        d = self.drivers[self.focus]
        if d["online"] and d["state"] in ("to_pickup", "on_trip") and d["req"]:
            if "quirk_sent" not in d["req"]:      # a ride that began on autopilot (warm-up)
                self._start_chat(d["req"])
            return d, d["req"]
        return d, None

    def send_message(self, text):
        d, r = self._active_ride()
        text = (text or "").strip()[:160]
        if not r or not text:
            return {"ok": False, "error": "No active ride to message."}
        self._say_chat(r, "driver", text)
        r["replied"] = True
        low, urgent = text.lower(), r["urgent"]
        km = dist_km(d["pos"], r["pos"])
        if any(w in low for w in CANCEL_WORDS):
            if d["state"] == "to_pickup":
                self.cancel_ride()
            else:
                self._say_chat(r, "system", "You can't cancel while the rider is on board.")
                self._say_chat(r, "rider", "Please continue to my destination.")
        elif any(w in low for w in ARRIVED_WORDS):
            if d["state"] == "to_pickup" and km > 0.25:
                self._say_chat(r, "rider", "I don't see you yet. Where are you?" if not urgent
                               else "I don't see you! Please hurry!", urgent)
            else:
                self._say_chat(r, "rider", "Great, I see you! Coming now.")
        elif any(w in low for w in WHERE_WORDS):
            self._say_chat(r, "rider", f"I'm at {r['from_label']}. {r['quirk']}")
        elif any(w in low for w in LATE_WORDS):
            r["calm_until"] = self.t + 3
            self._say_chat(r, "rider", "Please try to hurry, I'm already late!" if urgent
                           else "No problem, take your time.", urgent)
        elif any(w in low for w in ETA_WORDS):
            r["calm_until"] = self.t + 5
            self._say_chat(r, "rider", "Okay, please be quick 🙏" if urgent else "Okay, thanks!")
        elif any(w in low for w in ("hurry", "quick", "fast", "urgent", "speed")):
            self._say_chat(r, "rider", "Thank you so much!")
        else:
            self._say_chat(r, "rider", "Okay 👍")
        return {"ok": True}

    def cancel_ride(self):
        d, r = self._active_ride()
        if not r or d["state"] != "to_pickup":
            return False
        self._say_chat(r, "rider", "What?! I'm in a hurry. I'll find another cab." if r["urgent"]
                       else "Okay, I'll book another cab.")
        self._say_chat(r, "system", "Ride cancelled by you")
        r["declined"].add(d["id"])
        r.pop("assigned", None)
        d.update(state="idle", req=None, target=None, target_zone=None)
        self._stop(d)
        self.pending_call = None
        self.pending.append(r)                     # back in the pool for other drivers
        self.offer_stats["cancelled"] += 1
        self._dlog(d, f"You cancelled the ride for {r['name']}")
        self.say(f"You cancelled the ride for {r['name']}")
        return True

    def call_rider(self):
        """You phone the rider. They answer with a short, natural conversation."""
        d, r = self._active_ride()
        if not r:
            return {"ok": False}
        r["replied"] = True
        r["calm_until"] = self.t + 4
        c = self.crng
        if d["state"] == "to_pickup":
            if r["urgent"]:
                lines = ["Hello? Yes, hi!", f"{r['reason']}, so please come quickly.",
                         f"I'm at {r['from_label']}. {r['quirk']}"]
            else:
                lines = [c.choice(["Hello?", "Hi, yes?", "Hello, yes, speaking."]),
                         f"I'm at {r['from_label']}. {r['quirk']}",
                         c.choice(["Take your time, I'll be here.", "Okay, I'll keep an eye out. Thanks!"])]
        else:
            lines = [c.choice(["Hello? Yes, go ahead.", "Hi, yes?"]),
                     c.choice(["Okay, sounds good. Thank you!", "Yes, that's fine. Thanks!"])]
        self._say_chat(r, "system", f"📞 You called {r['name']}")
        return {"ok": True, "lines": lines, "name": r["name"], "urgent": r["urgent"],
                "gender": "f" if r["name"].split()[0] in FEMALE_NAMES else "m", "id": r["id"]}

    # ---------- incoming calls: the rider phones you ----------
    def call_view(self):
        pc = self.pending_call
        if not pc:
            return None
        v = self.rider_view(pc["req"])
        v.update({"state": pc["state"], "topic": QUERIES[pc["topic"]]["label"],
                  "left": max(0, CALL_EXPIRY - (self.t - pc["minute"]))})
        return v

    def answer_call(self, action):
        pc = self.pending_call
        if not pc:
            return {"ok": False}
        r, q, d = pc["req"], QUERIES[pc["topic"]], self.drivers[self.focus]
        if action == "accept" and pc["state"] == "ringing":
            pc["state"] = "connected"
            lines = [x.format(**{"from": r["from_label"]}) for x in q["scripts"][r["call_script"]]]
            if r["urgent"] and q["phase"] == "pickup":
                lines.append(f"{r['reason']}, so please hurry!")
            self._say_chat(r, "system", f"📞 {r['name']} called you and {q['label']}")
            self._dlog(d, f"Answered a call from {r['name']} ({q['label']})")
            return {"ok": True, "lines": lines, "name": r["name"], "urgent": r["urgent"],
                    "gender": "f" if r["name"].split()[0] in FEMALE_NAMES else "m", "id": r["id"],
                    "options": [{"id": o["id"], "label": o["label"]} for o in q["options"]]}
        self.pending_call = None                      # declined or missed
        r["penalty"] = r.get("penalty", 0) + 1
        self.offer_stats["missed_calls"] += 1
        self._say_chat(r, "system", f"📞 Missed call from {r['name']}")
        self._say_chat(r, "rider", "I called you! Please pick up!" if r["urgent"]
                       else "I tried calling. Please call me back when you can.", r["urgent"])
        self._dlog(d, f"Missed a call from {r['name']}")
        self.say(f"You missed a call from {r['name']}")
        return {"ok": True, "missed": True}

    def respond_call(self, option_id):
        pc = self.pending_call
        if not pc or pc["state"] != "connected":
            return {"ok": False}
        r, q, d = pc["req"], QUERIES[pc["topic"]], self.drivers[self.focus]
        opt = next((o for o in q["options"] if o["id"] == option_id), None)
        if not opt:
            return {"ok": False}
        self.pending_call = None
        r["replied"] = True
        r["penalty"] = r.get("penalty", 0) + opt.get("pen", 0) + (opt.get("pen_u", 0) if r["urgent"] else 0)
        self._say_chat(r, "system", f"📞 Call ended. You told {r['name']}: “{opt['label']}”")
        chance = min(0.95, opt["cancel"] * (2 if r["urgent"] else 1))
        cancelled = (q["phase"] == "pickup" and d["state"] == "to_pickup" and chance > 0
                     and self.crng.random() < chance)
        if cancelled:
            d.update(state="idle", req=None, target=None, target_zone=None)
            self._stop(d)
            self.offer_stats["rider_cancelled"] += 1
            self._say_chat(r, "system", "Ride cancelled by the rider")
            self._dlog(d, f"{r['name']} cancelled the ride after the call")
            self.say(f"{r['name']} cancelled the ride")
        lines = opt["reply_cancel"] if cancelled else opt["reply"]
        return {"ok": True, "lines": lines, "cancelled": cancelled}

    def hangup_call(self):
        pc = self.pending_call
        if not pc:
            return
        r = pc["req"]
        self.pending_call = None
        if pc["state"] == "connected":                # hung up without answering the question
            r["penalty"] = r.get("penalty", 0) + 1
            self._say_chat(r, "system", "📞 Call ended before you answered the question")

    def end_call(self, seconds):
        d, r = self._active_ride()
        if r:
            self._say_chat(r, "system", f"📞 Call ended ({int(seconds)} s)")

    def _chat_tick(self):
        """Riders message or phone the human driver on their own, and may cancel."""
        d, r = self._active_ride()
        if not r:
            return
        phase = "pickup" if d["state"] == "to_pickup" else "trip"
        # a rider phones with a question
        if r.get("call_topic") and not r["call_done"] and not self.pending_call \
                and r["call_phase"] == phase:
            ref = r["assigned"] if phase == "pickup" else r.get("picked", self.t)
            if self.t - ref >= r["call_at"]:
                r["call_done"] = True
                self.pending_call = {"req": r, "topic": r["call_topic"],
                                     "minute": self.t, "state": "ringing"}
                self._dlog(d, f"Incoming call from {r['name']}")
                self.say(f"Incoming call from {r['name']}")
        if phase != "pickup":
            return
        since = self.t - r.get("assigned", self.t)
        if not r["quirk_sent"] and since >= 1:
            r["quirk_sent"] = True
            self._say_chat(r, "rider", r["quirk"])
        eta = dist_km(d["pos"], r["pos"]) / KM_PER_MIN
        if (r["urgent"] and r["nudges"] < 2 and since >= 2 * (r["nudges"] + 1)
                and self.t >= r["calm_until"] and eta > 1.5):
            r["nudges"] += 1
            self._say_chat(r, "rider", "Where are you? Please arrive quick!", True)
        if r["cancel_at"] is not None and since >= r["cancel_at"]:
            self._say_chat(r, "rider", "Sorry, my plans changed. I'm cancelling the ride.")
            self._say_chat(r, "system", "Ride cancelled by the rider")
            d.update(state="idle", req=None, target=None, target_zone=None)
            self._stop(d)
            self.pending_call = None
            self.offer_stats["rider_cancelled"] += 1
            self._dlog(d, f"{r['name']} cancelled the ride")
            self.say(f"{r['name']} cancelled the ride")

    # ---------- views for the GUI ----------
    def rider_view(self, r):
        return {"id": r["id"], "name": r["name"], "phone": r["phone"], "rating": r["rating"],
                "pax": r["pax"], "pay": r["pay"], "from": r["from_label"], "to": r["to_label"],
                "trip_km": r["trip_km"], "fare": r["fare"], "requested": clock_of(r["t"]),
                "urgent": r["urgent"], "reason": r["reason"],
                "gender": "f" if r["name"].split()[0] in FEMALE_NAMES else "m"}

    def offer_view(self):
        o = self.pending_offer
        if not o:
            return None
        r, d = o["req"], self.drivers[self.focus]
        km = o["routes"]["pickup_km"]
        v = self.rider_view(r)
        v.update({"key": f"{o['minute']}-{r['id']}", "pickup_km": round(km, 1),
                  "pickup_route": o["routes"]["pickup"], "drop_route": o["routes"]["drop"],
                  "by_road": self.roads is not None,
                  "straight_km": round(r["straight_km"], 1),
                  "pickup_eta": round(km / KM_PER_MIN, 1),
                  "trip_min": round(r["trip_km"] / KM_PER_MIN, 1),
                  "left": max(0, OFFER_EXPIRY - (self.t - o["minute"])),
                  "waited": self.t - r["t"],
                  "pickup": [r["pos"][0], r["pos"][1]], "drop": [r["dest"][0], r["dest"][1]]})
        return v

    def nav(self, d):
        """'Head to this' directions for a driver who is going somewhere."""
        if not d["online"] or d["state"] not in ("reposition", "to_pickup", "on_trip"):
            return None
        r, tgt = d["req"], d["target"]
        rt = d.get("route") if self.roads else None
        if rt is not None:                               # real roads: distance and heading follow the route
            km = max(0.0, rt["total"] - rt["s"])
            ahead = RoadNet.at(rt, min(rt["total"], rt["s"] + 0.12))
            b = bearing(d["pos"], ahead if ahead != d["pos"] else tgt)
            route = RoadNet.remaining(rt)
        else:
            km = dist_km(d["pos"], tgt)
            b = bearing(d["pos"], tgt)
            route = [[round(d["pos"][0], 6), round(d["pos"][1], 6)], [round(tgt[0], 6), round(tgt[1], 6)]]
        if d["state"] == "to_pickup":
            kind, title, place = "pickup", f"Pick up {r['name']}", r["from_label"]
        elif d["state"] == "on_trip":
            kind, title, place = "dropoff", f"Drop off {r['name']}", r["to_label"]
        else:
            kind, title = "reposition", f"Move to {zone_label(d['target_zone'])}"
            place = zone_label(d["target_zone"])
        # turn-by-turn: the road we are on, and the next few manoeuvres with distances
        on, steps = "", []
        g = RoadNet.guidance(rt) if rt is not None else None
        if g:
            on = g["on"]
            rider_name = r["name"] if r else ""
            steps = [{"text": _step_text(x, kind, place, rider_name), "kind": x["kind"],
                      "in_km": round(x["in_km"], 2)} for x in g["steps"]]
        return {"kind": kind, "title": title, "place": place, "km": round(km, 1),
                "eta": round(km / KM_PER_MIN, 1), "bearing": round(b),
                "compass": compass_name(b), "target": [tgt[0], tgt[1]],
                "route": route, "roads": rt is not None, "on": on, "steps": steps,
                "next": steps[0] if steps else None}

    def detail(self, i):
        """Everything the control room shows about one driver."""
        d = self.drivers[i]
        z = h3.latlng_to_cell(d["pos"][0], d["pos"][1], RES)
        r = d["req"] if d["state"] in ("to_pickup", "on_trip") else None
        rider = None
        if r:
            rider = self.rider_view(r)
            rider.update({"phase": "pickup" if d["state"] == "to_pickup" else "trip",
                          "accepted_at": clock_of(r["assigned"]),
                          "picked_at": clock_of(r["picked"]) if "picked" in r else None})
        mins = max(1, d["online_min"])
        return {"id": i, "online": d["online"],
                "state": d["state"] if d["online"] else "offline",
                "place": zone_label(z) if z in ZONE_NO else "Outside the zone grid",
                "lat": d["pos"][0], "lng": d["pos"][1],
                "nav": self.nav(d), "rider": rider,
                "rides": d["rides"], "earnings": d["earnings"],
                "repo_km": round(d["repo_km"], 1),
                "idle_pct": round(100 * d["idle_min"] / mins),
                "trips": d["trips"][-8:][::-1],
                "chat": self.chat_view(r) if (r and i == self.focus) else [],
                "rating": (round(sum(d["ratings"]) / len(d["ratings"]), 1) if d["ratings"] else None),
                "log": [{"time": clock_of(t), "text": x} for t, x in list(d["log"])[::-1][:14]],
                "trail": [[p[0], p[1]] for p in d["trail"]]}

    # ---------- one simulated minute ----------
    def step(self):
        t = self.t
        self._fc_tick()
        hour = (t // 60) % 24
        mult = RAIN_BOOST if self.rain else 1.0
        self.events = {c: v for c, v in self.events.items() if v[1] > t}

        # 1. new riders appear
        counts, arrivals = Counter(), 0
        for c in cells:
            lam = rate(c, hour) * DEMAND_SCALE * mult / 60
            if c in self.events:
                lam *= self.events[c][0]
            for _ in range(self.nprng.poisson(lam)):
                pos = self._point(c)
                dc = self.drng.choice(cells)
                dest = self._point(dc)
                extra = {}
                if self.roads:                      # the rider stands at a junction; the trip follows roads
                    node = ROADS.snap(*pos)
                    pos = ROADS.pos(node)
                    dn = min(ZONE_HUBS[dc], key=lambda h: (ROADS.lat[h] - dest[0]) ** 2 + (ROADS.lng[h] - dest[1]) ** 2)
                    dest = ROADS.pos(dn)
                    by_road = float(ROADS.to_target(dn)[0][node])
                    km = by_road if math.isfinite(by_road) else dist_km(pos, dest)
                    extra = {"node": node, "dest_node": dn}
                else:
                    km = dist_km(pos, dest)
                self.pending.append({
                    "id": self.rid, "t": t, "zone": c, "pos": pos, "dest": dest,
                    "from_label": zone_label(c), "to_label": zone_label(dc),
                    "trip_km": round(km, 1), "road_km": km, "straight_km": dist_km(pos, dest),
                    "fare": int(round(FARE_BASE + FARE_PER_KM * km)),
                    "declined": set(), **extra, **self._identity()})
                self.rid += 1
                counts[c] += 1
                arrivals += 1
        self.recent.append(arrivals)
        self.zone_recent.append(counts)

        # 2. riders who waited too long give up
        waiting = []
        for r in self.pending:
            if t - r["t"] > PATIENCE_MIN:
                self.unmet += 1
                self.unmet_by_type[zone_type[r["zone"]]] += 1
                if self.pending_offer and self.pending_offer["req"] is r:
                    self._release_offer("missed")
                    self.say(f"{r['name']} cancelled (waited too long)")
            else:
                waiting.append(r)
        self.pending = waiting

        # 3. match each waiting rider to the nearest free driver
        if self.pending_offer and t - self.pending_offer["minute"] > OFFER_EXPIRY:
            name = self.pending_offer["req"]["name"]
            self._release_offer("missed")
            self.say(f"Ride offer from {name} expired")
        pc = self.pending_call
        if pc and pc["state"] == "ringing" and t - pc["minute"] > CALL_EXPIRY:
            self.answer_call("missed")
        free = [d for d in self.drivers
                if d["online"] and d["state"] in ("idle", "reposition")]
        if self.pending_offer:                      # you're busy deciding
            free = [d for d in free if d["id"] != self.focus]
        for r in list(self.pending):
            if not free:
                break
            if r.get("held"):                       # waiting for the human driver
                continue
            cands = [d for d in free if d["id"] not in r["declined"]]
            if not cands:
                continue
            best, reach = self._nearest(cands, r)
            if best is not None and reach <= (MAX_PICKUP_ROAD_KM if self.roads else MAX_PICKUP_KM):
                free.remove(best)
                if best["id"] == self.focus:        # human driver: offer, don't force
                    r["held"] = True
                    self.pending_offer = {"req": r, "minute": t, "driver": self.focus,
                                          "routes": self._offer_routes(best, r)}
                    self.offer_stats["offered"] += 1
                    self.pending_rec = None
                    self.say(f"New ride request from {r['name']}")
                    self._dlog(best, f"Ride offered: {r['name']} at {r['from_label']}")
                    free = [d for d in free if d["id"] != self.focus]
                else:
                    self.pending.remove(r)
                    self._assign(best, r)

        # 4. the AI
        if self.pending_rec and t - self.pending_rec["minute"] > REC_EXPIRY:
            self.pending_rec["followed"] = False
            self.pending_rec = None
        if self.ai and t - self.t0 >= START_AFTER and t % REPO_EVERY == 0:
            self._recommend()

        # 5. move drivers
        for d in self.drivers:
            if not d["online"]:
                continue
            d["online_min"] += 1
            if d["state"] in ("idle", "reposition"):
                d["idle_min"] += 1
            if d["state"] == "idle":
                d["trail"].append(d["pos"])
                continue
            rt = d.get("route")
            if self.roads and rt is not None:       # drive along the real road route
                moved = min(KM_PER_MIN, rt["total"] - rt["s"])
                rt["s"] += moved
                arrived = rt["s"] >= rt["total"] - 1e-9
                d["pos"] = RoadNet.at(rt, rt["s"])
                if arrived:
                    d["node"], d["route"] = rt["end_node"], None
            else:
                d["pos"], arrived, moved = step_towards(d["pos"], d["target"], KM_PER_MIN)
            d["trail"].append(d["pos"])
            if d["state"] == "reposition":
                d["repo_km"] += moved
            if arrived:
                r = d["req"]
                if d["state"] == "reposition":
                    self._dlog(d, f"Arrived at {zone_label(d['target_zone'])}")
                    d["state"], d["target_zone"] = "idle", None
                elif d["state"] == "to_pickup":
                    r["picked"] = t
                    d["state"] = "on_trip"
                    self._begin_trip(d, r)
                    self._dlog(d, f"Picked up {r['name']} at {r['from_label']}")
                    if d["id"] == self.focus:
                        self.say(f"Rider picked up: {r['name']} - head to {r['to_label']}")
                else:
                    self.completed += 1
                    self.wait_sum += r["picked"] - r["t"]
                    d["rides"] += 1
                    d["earnings"] += r["fare"]
                    self.road_km_sum += r["road_km"]
                    self.straight_km_sum += r["straight_km"]
                    rating = None
                    if d["id"] == self.focus:           # the human driver gets rated
                        rating = 5
                        if r["urgent"] and not r.get("replied"):
                            rating -= 1                 # ignored a rider in a hurry
                        if r["picked"] - r.get("assigned", r["picked"]) > 4:
                            rating -= 1                 # slow pickup
                        rating = max(1, rating - r.get("penalty", 0))
                        d["ratings"].append(rating)
                    d["trips"].append({
                        "rider": r["name"], "phone": r["phone"], "from": r["from_label"],
                        "to": r["to_label"], "km": r["trip_km"], "fare": r["fare"],
                        "requested": clock_of(r["t"]), "picked": clock_of(r["picked"]),
                        "dropped": clock_of(t), "rating": rating})
                    self._dlog(d, f"Dropped {r['name']} at {r['to_label']} (earned Rs {r['fare']})")
                    d["state"], d["req"] = "idle", None
                    if d["id"] == self.focus:
                        self.pending_call = None
                        self.say(f"Trip completed: {r['name']} dropped, you earned Rs {r['fare']}"
                                 f" and a {rating} star rating")

        self._chat_tick()

        self.history.append({"t": t, "waiting": len(self.pending),
                             "idle": sum(d["online"] and d["state"] == "idle"
                                         for d in self.drivers),
                             "completed": self.completed, "unmet": self.unmet})
        self.t += 1

    # ---------- numbers and tables for the GUI ----------
    def metrics(self):
        total = self.completed + self.unmet
        mins = max(1, self.t - self.t0)
        n = len(self.drivers)
        return {"Requests resolved": total,
                "Completed rides": self.completed,
                "Unmet %": 100 * self.unmet / total if total else 0.0,
                "Avg rider wait (min)": self.wait_sum / self.completed if self.completed else 0.0,
                "Driver idle %": 100 * sum(d["idle_min"] for d in self.drivers) / (n * mins),
                "Rides/driver/hour": self.completed / n / (mins / 60),
                "Empty km/driver/day": sum(d["repo_km"] for d in self.drivers) / n / (mins / 1440),
                "Road detour %": (100 * (self.road_km_sum / self.straight_km_sum - 1)
                                  if self.straight_km_sum > 0 else 0.0)}

    def road_view(self):
        return {"mode": self.routing, "available": ROADS is not None,
                "junctions": int(ROADS.N) if ROADS else 0,
                "segments": int(len(ROADS.eu)) if ROADS else 0,
                "road_km": round(ROADS.total_km) if ROADS else 0,
                "detour_pct": round(100 * (self.road_km_sum / self.straight_km_sum - 1), 1)
                              if self.straight_km_sum > 0 else None}

    def zone_table(self):
        pred = self.predict()
        here, inbound = self.supply()
        waiting = Counter(r["zone"] for r in self.pending)
        return pd.DataFrame([{
            "hex": c, "label": zone_label(c), "ztype": zone_type[c],
            "pred": round(pred[c], 1), "drivers": here[c], "inbound": inbound[c],
            "waiting": waiting[c], "ratio": pred[c] / (here[c] + inbound[c] + 1)}
            for c in cells])

    def drivers_df(self):
        return pd.DataFrame([{
            "id": d["id"], "lat": d["pos"][0], "lon": d["pos"][1],
            "state": d["state"] if d["online"] else "offline"} for d in self.drivers])

    def riders_df(self):
        return pd.DataFrame([{"lat": r["pos"][0], "lon": r["pos"][1]}
                             for r in self.pending], columns=["lat", "lon"])

    def recs_df(self):
        return pd.DataFrame(self.recs)


def compare(minutes=1440, n_drivers=35, seed=1, rain=False):
    """Run the same city twice (no AI vs AI) and return a metrics table."""
    out = {}
    for name, ai in [("Control", False), ("AI", True)]:
        s = Sim(n_drivers=n_drivers, ai=ai, seed=seed, focus=None, start_minute=0, forecaster="simple",
                routing="straight")
        s.rain = rain
        s.advance(minutes)
        out[name] = s.metrics()
    df = pd.DataFrame(out)
    df["Change"] = df["AI"] - df["Control"]
    return df


def compare_models(minutes=1440, n_drivers=35, seed=1, rain=False, routing=None):
    """Same riders three times: no AI, AI with the simple forecast, AI with the trained LightGBM model."""
    arms = [("Control", False, "simple"), ("AI (simple forecast)", True, "simple")]
    if LGBM:
        arms.append(("AI (LightGBM)", True, "lgbm"))
    out = {}
    for name, ai, fc in arms:
        s = Sim(n_drivers=n_drivers, ai=ai, seed=seed, focus=None, start_minute=0, forecaster=fc,
                routing=routing)
        s.rain = rain
        s.advance(minutes)
        out[name] = s.metrics()
    return pd.DataFrame(out)