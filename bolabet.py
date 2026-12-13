"""Bolabet (bolabet.co.zw) odds collector: Full Time 1X2 and Double Chance for our 21 leagues.

python bolabet.py   -> one snapshot, printed summary
Snapshots are appended to data/bolabet/snap_YYYYMMDD.jsonl (time-stamped, so price changes are kept).
"""
import json, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://www.bolabet.co.zw/api/frontend"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
LEAGUES = {"E0": 14, "E1": 196, "E2": 75, "E3": 194, "SP1": 10, "SP2": 239, "I1": 345, "I2": 177,
           "D1": 12, "D2": 192, "F1": 22, "F2": 824, "P1": 236, "N1": 175, "B1": 867, "T1": 607,
           "G1": 567, "SC0": 238, "SC1": 66, "SC2": 885, "SC3": 422}
OUT = Path(__file__).parent / "data" / "bolabet"
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = {}  # league id -> {"1x2": group id, "dc": group id}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


def groups(ev):
    if ev not in GROUPS:
        g = {}
        for x in get(f"{BASE}/events/{ev}/categories-and-odds-groups").get("oddsGroups", []):
            name = (x.get("gruppoQuota") or "").lower()
            if name == "full time 1x2":
                g["1x2"] = x["idGruppoQuota"]
            elif name == "double chance":
                g["dc"] = x["idGruppoQuota"]
        GROUPS[ev] = g
    return GROUPS[ev]


def section(ev, gid):
    d = get(f"{BASE}/matches/1/section/leagues?n=1&league={ev}&oddsGroupId={gid}")
    names = {o["id"]: o["name"] for mk in d.get("markets", []) for o in mk.get("options", [])}
    out = {}
    for e in d.get("events", []):
        for m in e.get("matches", []):
            prices = {}
            for mk in (d.get("odds", {}).get(str(m["id"])) or {}).values():
                for oid, lines in (mk or {}).items():
                    v = (lines or {}).get("0.00")
                    if v and v.get("value"):
                        prices[names.get(int(oid), oid)] = v["value"]
            out[m["id"]] = {"start": m["start"], "home": m["participants"][0]["name"],
                            "away": m["participants"][1]["name"], "prices": prices}
    return out


def snapshot():
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for div, ev in LEAGUES.items():
        try:
            g = groups(ev)
            one = section(ev, g["1x2"]) if "1x2" in g else {}
            dc = section(ev, g["dc"]) if "dc" in g else {}
        except Exception as ex:
            print("bolabet", div, "failed:", type(ex).__name__)
            continue
        for mid, m in one.items():
            p = m["prices"]
            q = dc.get(mid, {}).get("prices", {})
            if not all(k in p for k in ("1", "X", "2")):
                continue
            rows.append({"t": now, "div": div, "id": mid, "start": m["start"], "home": m["home"], "away": m["away"],
                         "H": p["1"], "D": p["X"], "A": p["2"],
                         "HD": q.get("1X"), "HA": q.get("12"), "DA": q.get("X2")})
        time.sleep(0.5)
    f = OUT / f"snap_{datetime.now().strftime('%Y%m%d')}.jsonl"
    with f.open("a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return rows


if __name__ == "__main__":
    rows = snapshot()
    print(len(rows), "matches with odds")
    for r in rows[:5]:
        print(r)
