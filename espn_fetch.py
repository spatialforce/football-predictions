"""Download line-ups, formations, player and team stats for finished matches from ESPN.

python espn_fetch.py            -> seasons 2025 and 2026 (2025-26 and 2026-27), all 21 leagues
python espn_fetch.py recent     -> only the current season (used by the daily update)
Stores one compact JSON line per match in data/espn/<league>.jsonl; already-stored matches are skipped.
"""
import json, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LEAGUES = ["eng.1", "eng.2", "eng.3", "eng.4", "esp.1", "esp.2", "ger.1", "ger.2", "ita.1", "ita.2",
           "fra.1", "fra.2", "ned.1", "por.1", "bel.1", "tur.1", "gre.1", "sco.1", "sco.2", "sco.3", "sco.4"]
OUT = Path(__file__).parent / "data" / "espn"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"
PSTATS = ["totalGoals", "goalAssists", "totalShots", "shotsOnTarget", "saves", "goalsConceded",
          "yellowCards", "redCards", "foulsCommitted", "foulsSuffered", "offsides", "ownGoals"]
TSTATS = ["possessionPct", "totalShots", "shotsOnTarget", "wonCorners", "saves", "accuratePasses", "totalPasses",
          "effectiveTackles", "totalTackles", "interceptions", "effectiveClearance", "foulsCommitted",
          "yellowCards", "redCards", "blockedShots", "accurateCrosses", "totalCrosses"]
lock = threading.Lock()


def get(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            return json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception:
            time.sleep(2 * (i + 1))
    return None


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def compact(lg, ev_id, s):
    hdr = s.get("header", {}).get("competitions", [{}])[0]
    if not hdr.get("status", {}).get("type", {}).get("completed"):
        return None
    sides = []
    tstats = {t["team"]["id"]: {x["name"]: num(x.get("displayValue")) for x in t.get("statistics", [])}
              for t in s.get("boxscore", {}).get("teams", [])}
    score = {c["id"]: c.get("score") for c in hdr.get("competitors", [])}
    for r in s.get("rosters", []):
        tid = r["team"]["id"]
        players = []
        for p in r.get("roster", []):
            st = {x["name"]: x.get("value") for x in p.get("stats", [])}
            players.append({
                "id": p["athlete"]["id"], "name": p["athlete"]["displayName"],
                "pos": p.get("position", {}).get("abbreviation"), "start": bool(p.get("starter")),
                "place": p.get("formationPlace"), "in": bool(p.get("subbedIn")), "out": bool(p.get("subbedOut")),
                "st": {k: st.get(k) for k in PSTATS if st.get(k) is not None},
            })
        sides.append({"id": tid, "name": r["team"]["displayName"], "ha": r.get("homeAway"),
                      "score": num(score.get(tid)), "formation": r.get("formation"),
                      "ts": {k: tstats.get(tid, {}).get(k) for k in TSTATS}, "players": players})
    if len(sides) != 2 or not all(len([p for p in x["players"] if p["start"]]) == 11 for x in sides):
        return None
    events = []
    for k in s.get("keyEvents", []):
        typ = k.get("type", {}).get("text", "")
        if any(w in typ for w in ("Goal", "Substitution", "Red Card", "Yellow Card", "Penalty")):
            events.append({"t": typ, "min": k.get("clock", {}).get("displayValue"),
                           "team": k.get("team", {}).get("id"),
                           "who": [a.get("athlete", {}).get("id") for a in k.get("participants", [])]})
    return {"id": ev_id, "lg": lg, "date": hdr.get("date"), "sides": sides, "events": events}


def event_ids(lg, season):
    ids = set()
    t = get(f"{BASE}/{lg}/teams?season={season}") or get(f"{BASE}/{lg}/teams")
    teams = [x["team"]["id"] for x in t["sports"][0]["leagues"][0]["teams"]] if t else []
    with ThreadPoolExecutor(6) as ex:
        schedules = list(ex.map(lambda tid: get(f"{BASE}/{lg}/teams/{tid}/schedule?season={season}") or {}, teams))
    for sch in schedules:
        for e in sch.get("events", []):
            c = e.get("competitions", [{}])[0]
            if c.get("status", {}).get("type", {}).get("completed"):
                ids.add(e["id"])
    return ids


def run(seasons):
    for lg in LEAGUES:
        f = OUT / f"{lg}.jsonl"
        have = set()
        if f.exists():
            good = []
            for l in f.open(encoding="utf-8"):
                try:
                    have.add(json.loads(l)["id"]); good.append(l if l.endswith("\n") else l + "\n")
                except (json.JSONDecodeError, KeyError):
                    pass  # a line cut off by an interrupted run
            f.write_text("".join(good), encoding="utf-8")
        ids = set()
        for s in seasons:
            ids |= event_ids(lg, s)
        todo = sorted(ids - have)
        print(f"{lg}: {len(ids)} finished matches, {len(todo)} to fetch", flush=True)

        def one(eid):
            s = get(f"{BASE}/{lg}/summary?event={eid}")
            rec = compact(lg, eid, s) if s else None
            if rec:
                with lock, f.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, todo))


if __name__ == "__main__":
    run([2026] if len(sys.argv) > 1 and sys.argv[1] == "recent" else [2025, 2026])
    print("done", flush=True)
