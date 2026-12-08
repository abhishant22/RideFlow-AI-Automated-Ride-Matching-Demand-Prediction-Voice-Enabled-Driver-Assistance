"""
server.py - the web backend.
Run:  python server.py     (then it opens http://127.0.0.1:8000)
"""
import os, sys, time, random, threading, webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)                                   # engine reads outputs/demand_history.csv
sys.path.insert(0, str(ROOT / "simulator"))

import h3
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from city import CENTER, cells, zone_type
from engine import Sim, compare, compare_models, LGBM, ROADS, zone_label, ZONE_NO, clock_of, REC_EXPIRY, OFFER_EXPIRY

app = FastAPI(title="CabPilot")
lock = threading.RLock()
S = {"sim": None, "playing": False, "speed": 3.0, "acc": 0.0,
     "driver_seen": 0.0, "cmp": None, "chat_open": False}
CELL_BY_NO = {v: k for k, v in ZONE_NO.items()}


def new_world(n, ai=True, forecaster=None, routing=None):
    return Sim(n_drivers=n, ai=ai, seed=random.randint(1, 100000), forecaster=forecaster,
               routing=routing).warm_up(60)


S["sim"] = new_world(35)

ZONES = [{"id": ZONE_NO[c], "label": zone_label(c), "type": zone_type[c],
          "boundary": [[p[0], p[1]] for p in h3.cell_to_boundary(c)]} for c in cells]


def waiting_for_driver():
    """Pause the clock while a ride offer or recommendation waits and the driver screen is open."""
    return pause_reason() is not None


def pause_reason():
    sim = S["sim"]
    if time.time() - S["driver_seen"] >= 3 or not sim.drivers[sim.focus]["online"]:
        return None
    if sim.pending_offer:
        return "offer"
    if sim.pending_call:
        return "call"
    d, r = sim._active_ride()
    if S["chat_open"] and r:
        return "chat"
    if sim.pending_rec:
        return "rec"
    return None


def clock_loop():
    last = time.time()
    while True:
        time.sleep(0.2)
        now = time.time()
        dt, last = now - last, now
        with lock:
            if not S["playing"] or waiting_for_driver():
                continue
            speed = S["speed"]
            if time.time() - S["driver_seen"] < 3 and S["sim"]._active_ride()[1]:
                speed = max(0.5, speed / 4)      # slow down while you drive a ride, so you can follow the route
            S["acc"] += speed * dt
            k = int(S["acc"])
            S["acc"] -= k
            if k:
                S["sim"].advance(min(k, 30))


threading.Thread(target=clock_loop, daemon=True).start()


# ---------------------------------------------------------------- state
def build_state(detail_id=None):
    sim = S["sim"]
    zt = sim.zone_table()
    zones = [{"id": ZONE_NO[r["hex"]], "pred": r["pred"], "drivers": int(r["drivers"]),
              "inbound": int(r["inbound"]), "waiting": int(r["waiting"]),
              "ratio": round(float(r["ratio"]), 3)} for r in zt.to_dict("records")]

    drivers = []
    for d in sim.drivers:
        busy = d["online"] and d["state"] in ("to_pickup", "on_trip") and d["req"]
        drivers.append({"id": d["id"], "lat": d["pos"][0], "lng": d["pos"][1],
                        "state": d["state"] if d["online"] else "offline",
                        "rides": d["rides"], "rider": d["req"]["name"] if busy else None})

    me = None
    rec = None
    if sim.focus is not None:
        d = sim.drivers[sim.focus]
        target, target_label = None, None
        if d["online"] and d["state"] in ("reposition", "to_pickup", "on_trip"):
            target = list(d["target"])
            if d["state"] == "reposition":
                target_label = zone_label(d["target_zone"])
        followed = [r for r in sim.recs if r["driver"] == sim.focus and r["followed"] is not None]
        me = {"id": d["id"], "online": d["online"],
              "state": d["state"] if d["online"] else "offline",
              "rides": d["rides"], "repo_km": round(d["repo_km"], 1),
              "target": target, "target_label": target_label,
              "followed": sum(1 for r in followed if r["followed"]), "decided": len(followed),
              "earnings": d["earnings"], "nav": sim.nav(d),
              "rider": (sim.detail(sim.focus)["rider"]),
              "chat": (sim.chat_view(d["req"]) if d["online"] and d["state"] in ("to_pickup", "on_trip") and d["req"] else []),
              "rating": (round(sum(d["ratings"]) / len(d["ratings"]), 1) if d["ratings"] else None),
              "offers": dict(sim.offer_stats)}
        r = sim.pending_rec
        if r and d["online"]:
            rec = {"key": f"{r['minute']}-{r['zone']}", "zone": ZONE_NO[r["zone"]],
                   "label": r["label"], "type": r["to_type"], "km": r["km"],
                   "eta": r["eta_min"], "pred": r["pred"], "covered": r["covered"],
                   "why": r["why"],
                   "left": max(0, REC_EXPIRY - (sim.t - r["minute"]))}

    states = [x["state"] for x in drivers]
    counts = {k: states.count(k) for k in ("idle", "reposition", "to_pickup", "on_trip", "offline")}

    recs = sim.recs
    decided = [r for r in recs if r["followed"] is not None]
    rec_log = [{"time": clock_of(r["minute"]), "driver": r["driver"], "label": r["label"],
                "km": r["km"], "pred": r["pred"], "covered": r["covered"],
                "followed": r["followed"]} for r in recs[-8:]][::-1]

    m = sim.metrics()
    return {
        "clock": sim.clock(), "playing": S["playing"], "speed": S["speed"],
        "paused_for_driver": waiting_for_driver(), "pause_reason": pause_reason(),
        "rain": sim.rain, "ai": sim.ai, "n_drivers": len(sim.drivers),
        "forecast": sim.fc_view(), "routing": sim.road_view(),
        "zones": zones, "drivers": drivers, "me": me, "rec": rec,
        "offer": sim.offer_view(),
        "incoming_call": sim.call_view(),
        "detail": (sim.detail(detail_id) if detail_id is not None
                   and 0 <= detail_id < len(sim.drivers) else None),
        "riders": [{"lat": r["pos"][0], "lng": r["pos"][1]} for r in sim.pending],
        "counts": counts, "waiting": len(sim.pending),
        "metrics": {k: round(v, 2) for k, v in m.items()},
        "events": [{"label": zone_label(c), "mult": v[0], "left": v[1] - sim.t}
                   for c, v in sim.events.items()],
        "feed": list(sim.feed)[:8],
        "history": [[h["t"], h["waiting"], h["idle"]] for h in sim.history[-180:]],
        "rec_count": len(recs),
        "follow_rate": (sum(1 for r in decided if r["followed"]) / len(decided)) if decided else None,
        "rec_log": rec_log,
        "compare": S["cmp"],
    }


# ---------------------------------------------------------------- routes
@app.get("/")
def index():
    return FileResponse(ROOT / "web" / "index.html")


@app.get("/api/zones")
def zones():
    return {"center": CENTER, "zones": ZONES}


@app.get("/api/state")
def state(view: str = "driver", driver: int | None = None):
    with lock:
        if view == "driver":
            S["driver_seen"] = time.time()
        return build_state(driver)


class Control(BaseModel):
    playing: bool | None = None
    speed: float | None = None
    rain: bool | None = None
    ai: bool | None = None
    forecaster: str | None = None


@app.post("/api/control")
def control(c: Control):
    with lock:
        if c.playing is not None:
            S["playing"] = c.playing
        if c.speed is not None:
            S["speed"] = max(0.5, min(60.0, c.speed))
        if c.rain is not None:
            S["sim"].rain = c.rain
            S["sim"].say("Rain started (+40% demand)" if c.rain else "Rain stopped")
        if c.forecaster in ("lgbm", "simple"):
            if c.forecaster == "lgbm" and not LGBM:
                return {"ok": False, "error": "LightGBM model not found. Run simulator/step3_forecast.py first."}
            S["sim"].forecaster = c.forecaster
            S["sim"].say("Forecast model: " + ("trained LightGBM" if c.forecaster == "lgbm" else "simple forecast"))
        if c.ai is not None:
            S["sim"].ai = c.ai
            S["sim"].say("AI recommendations ON" if c.ai else "AI recommendations OFF")
    return {"ok": True}


@app.post("/api/accept")
def accept():
    with lock:
        S["sim"].accept()
    return {"ok": True}


@app.post("/api/ignore")
def ignore():
    with lock:
        S["sim"].ignore()
    return {"ok": True}


@app.post("/api/ride/accept")
def ride_accept():
    with lock:
        S["sim"].accept_ride()
    return {"ok": True}


@app.post("/api/ride/decline")
def ride_decline():
    with lock:
        S["sim"].decline_ride()
    return {"ok": True}


class ChatMsg(BaseModel):
    text: str


@app.post("/api/chat/send")
def chat_send(m: ChatMsg):
    with lock:
        return S["sim"].send_message(m.text)


@app.post("/api/chat/call")
def chat_call():
    with lock:
        return S["sim"].call_rider()


class CallEnd(BaseModel):
    seconds: float = 0


@app.post("/api/chat/call_end")
def chat_call_end(c: CallEnd):
    with lock:
        S["sim"].end_call(c.seconds)
    return {"ok": True}


class CallAnswer(BaseModel):
    action: str


@app.post("/api/call/answer")
def call_answer(a: CallAnswer):
    with lock:
        return S["sim"].answer_call(a.action)


class CallRespond(BaseModel):
    option: str


@app.post("/api/call/respond")
def call_respond(c: CallRespond):
    with lock:
        return S["sim"].respond_call(c.option)


@app.post("/api/call/hangup")
def call_hangup():
    with lock:
        S["sim"].hangup_call()
    return {"ok": True}


class UiState(BaseModel):
    chat_open: bool


@app.post("/api/ui")
def ui_state(u: UiState):
    with lock:
        S["chat_open"] = u.chat_open
    return {"ok": True}


class Online(BaseModel):
    online: bool


@app.post("/api/online")
def online(o: Online):
    with lock:
        ok = S["sim"].set_online(o.online)
    return {"ok": ok, "message": None if ok else "Finish your current trip first."}


class Event(BaseModel):
    zone: int
    mult: float = 3.0
    minutes: int = 90


@app.post("/api/event")
def event(e: Event):
    with lock:
        if e.zone in CELL_BY_NO:
            S["sim"].start_event(CELL_BY_NO[e.zone], e.mult, e.minutes)
    return {"ok": True}


class Step(BaseModel):
    minutes: int = 10


@app.post("/api/step")
def step(s: Step):
    with lock:
        S["sim"].advance(max(1, min(s.minutes, 240)))
    return {"ok": True}


class Reset(BaseModel):
    drivers: int = 35
    routing: str | None = None


@app.post("/api/reset")
def reset(r: Reset):
    with lock:
        ai, fc, mode = S["sim"].ai, S["sim"].forecaster, S["sim"].routing
        routing = r.routing if r.routing in ("roads", "straight") else mode
        S["sim"] = new_world(max(5, min(r.drivers, 80)), ai, fc, routing)
        S["cmp"] = None
        S["acc"] = 0.0
        S["chat_open"] = False
    return {"ok": True}


@app.post("/api/compare")
def run_compare():
    with lock:
        n, rain, routing = len(S["sim"].drivers), S["sim"].rain, S["sim"].routing
    df = compare_models(n_drivers=n, rain=rain, routing=routing)
    rows = []
    for k in df.index:
        row = {"name": k, "control": float(df.loc[k, "Control"]),
               "ai": float(df.loc[k, "AI (simple forecast)"])}
        if "AI (LightGBM)" in df.columns:
            row["lgbm"] = float(df.loc[k, "AI (LightGBM)"])
        rows.append(row)
    with lock:
        S["cmp"] = {"drivers": n, "rain": rain, "routing": routing, "rows": rows}
        return S["cmp"]


if __name__ == "__main__":
    print("CabPilot running at http://127.0.0.1:8000   (Ctrl+C to stop)")
    threading.Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:8000")).start()
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")