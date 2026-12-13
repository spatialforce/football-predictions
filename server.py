"""Live prediction page on http://localhost:8765

python server.py [dd/mm/yyyy]   (default: today, then rolls to each new day by itself)
Every minute: ESPN scoreboard (kickoff, score, status) and line-ups.
At each new day: fresh fixtures and results are downloaded and the model is retrained.
Predictions lock at kickoff and are never changed afterwards.
"""
import difflib, json, re, sys, threading, time, unicodedata, urllib.request
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd

from engine import Engine
from lineup import LiveModel, role
import espn_fetch
import bolabet

HERE = Path(__file__).parent
if sys.stdout is None:  # started with pythonw (no console): log to a file
    sys.stdout = sys.stderr = open(HERE / "server.log", "a", buffering=1, encoding="utf-8")
DATE = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%d/%m/%Y")
ESPN = {"B1": "bel.1", "D1": "ger.1", "D2": "ger.2", "E0": "eng.1", "E1": "eng.2", "E2": "eng.3",
        "E3": "eng.4", "F1": "fra.1", "F2": "fra.2", "G1": "gre.1", "I1": "ita.1", "I2": "ita.2",
        "N1": "ned.1", "P1": "por.1", "SC0": "sco.1", "SC1": "sco.2", "SC2": "sco.3", "SC3": "sco.4",
        "SP1": "esp.1", "SP2": "esp.2", "T1": "tur.1"}
LEAGUE = {"B1": "Belgium", "D1": "Bundesliga", "D2": "2. Bundesliga", "E0": "Premier League",
          "E1": "Championship", "E2": "League One", "E3": "League Two", "F1": "Ligue 1", "F2": "Ligue 2",
          "G1": "Greece", "I1": "Serie A", "I2": "Serie B", "N1": "Eredivisie", "P1": "Portugal",
          "SC0": "Scottish Prem", "SC1": "Scottish Champ", "SC2": "Scottish L1", "SC3": "Scottish L2",
          "SP1": "La Liga", "SP2": "La Liga 2", "T1": "Turkey"}
STORE = HERE / f"live_{DATE.replace('/', '-')}.json"
FIXED = len(sys.argv) > 1  # a date given on the command line stays fixed


def season_of(date):
    d = datetime.strptime(date, "%d/%m/%Y")
    y = d.year % 100 if d.month >= 7 else d.year % 100 - 1
    return f"{y:02d}{y + 1:02d}"


def download(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
STATE = {"updated": None, "matches": []}
REG_CACHE = {}
BASEF = {}      # fixture key -> engine features (input to the line-up model)
LIVE = None     # line-up model, rebuilt every day from all finished matches
ENGINE = None   # main model, kept to re-predict with fresh odds
GATE = {}       # result of the held-out test: line-ups change predictions only if they helped
BOLA = []       # latest Bolabet snapshot
VALUE_EDGE = 0.03


def bola_loop():
    global BOLA
    while True:
        try:
            BOLA = bolabet.snapshot()
            print(datetime.now().strftime("%H:%M"), "bolabet odds:", len(BOLA), "matches")
        except Exception as ex:
            print("bolabet error:", repr(ex))
        time.sleep(600)


def bola_match(x, kickoff):
    best, bs = None, 0.0
    for b in BOLA:
        if b["div"] != x["div"]:
            continue
        if kickoff and abs((datetime.fromisoformat(b["start"].replace("Z", "+00:00")) -
                            datetime.fromisoformat(kickoff.replace("Z", "+00:00"))).total_seconds()) > 3 * 3600:
            continue
        s = sim(x["home"], b["home"]) + sim(x["away"], b["away"])
        if s > bs:
            best, bs = b, s
    return best if bs >= 1.4 else None


def dk_odds(summary):
    """Current DraftKings 1X2 odds from ESPN (American odds) -> decimal odds and margin-free probabilities."""
    def dec(ml):
        try:
            ml = float(ml)
        except (TypeError, ValueError):
            return None
        return 1 + (ml / 100 if ml > 0 else 100 / -ml)
    for x in summary.get("pickcenter") or []:
        o = [dec((x.get("homeTeamOdds") or {}).get("moneyLine")), dec((x.get("drawOdds") or {}).get("moneyLine")),
             dec((x.get("awayTeamOdds") or {}).get("moneyLine"))]
        if all(o):
            inv = [1 / v for v in o]
            return {"odds": [round(v, 2) for v in o], "p": [round(v / sum(inv), 3) for v in inv],
                    "t": datetime.now().strftime("%H:%M")}
    return None


def value_bet(p, b):
    """Best bet where Bolabet pays at least VALUE_EDGE above our fair price."""
    probs = {"H": p[0], "D": p[1], "A": p[2], "HD": p[0] + p[1], "DA": p[1] + p[2]}
    best = None
    for k, q in probs.items():
        o = b.get(k)
        if o:
            ev = o * q - 1
            if ev >= VALUE_EDGE and (best is None or ev > best["ev"]):
                best = {"bet": k, "odds": o, "prob": round(q, 3), "ev": round(ev, 3)}
    return best
LOCK = threading.Lock()


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())


ALIAS = {"qpr": "queens park rangers"}
FD_LAST = {}


def fd_result(div, home, away):
    """Fallback for leagues ESPN does not cover: football-data.co.uk results, re-fetched hourly."""
    s = season_of(DATE)
    f = HERE / "data" / f"{div}_{s}.csv"
    if time.time() - FD_LAST.get(div, 0) > 3600:
        FD_LAST[div] = time.time()
        try:
            download(f"https://www.football-data.co.uk/mmz4281/{s}/{div}.csv", f)
        except Exception:
            pass
    try:
        x = pd.read_csv(f, encoding="utf-8-sig")
        r = x[(x.Date == DATE) & (x.HomeTeam == home) & (x.AwayTeam == away)].dropna(subset=["FTHG"])
        return [int(r.FTHG.iloc[0]), int(r.FTAG.iloc[0])] if len(r) else None
    except Exception:
        return None


TSDB = {"SC2": 4669, "SC3": 4670}  # TheSportsDB league ids (free test key "123")
TSDB_CACHE = {}


def tsdb_result(div, home, away):
    """Live fallback for leagues ESPN lists but has no matches for: TheSportsDB day results, every 5 min."""
    lid = TSDB.get(div)
    if not lid:
        return None
    t, evs = TSDB_CACHE.get(div, (0, []))
    if time.time() - t > 300:
        try:
            ymd = pd.to_datetime(DATE, dayfirst=True).strftime("%Y-%m-%d")
            base = "https://www.thesportsdb.com/api/v1/json/123/"
            evs = (get(f"{base}eventsday.php?d={ymd}&l={lid}").get("events") or []) + \
                  [e for e in get(f"{base}eventspastleague.php?id={lid}").get("events") or [] if e.get("dateEvent") == ymd]
        except Exception:
            pass
        TSDB_CACHE[div] = (time.time(), evs)
    for e in evs:
        if e.get("strHomeTeam") == "Airdrieonians": e["strHomeTeam"] = "Airdrie Utd"
        if e.get("strAwayTeam") == "Airdrieonians": e["strAwayTeam"] = "Airdrie Utd"
        if sim(home, e.get("strHomeTeam") or "") >= 0.7 and sim(away, e.get("strAwayTeam") or "") >= 0.7:
            st = (e.get("strStatus") or "").upper()
            if st in ("FT", "AET", "PEN", "MATCH FINISHED") and e.get("intHomeScore") is not None:
                return "finished", [int(e["intHomeScore"]), int(e["intAwayScore"])]
            if st in ("PST", "POSTPONED", "CANC", "ABD"):
                return "postponed", None
    return None


def norm(s):
    s = ALIAS.get(s.lower(), s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(fc|afc|cf|sc|ac|as|sk|fk|club|de|the|calcio|sv|vfb|vfl|tsg|1\.)\b", " ", s)
    return re.sub(r"[^a-z ]", " ", s).split()


def sim(a, b):
    a, b = " ".join(norm(a)), " ".join(norm(b))
    r = difflib.SequenceMatcher(None, a, b).ratio()
    if a and b and (a.split()[0] == b.split()[0] or a in b or b in a):
        r = max(r, 0.85)
    return r


def regulars(lg, team_id):
    """Players with 3+ starts in the team's last 5 completed matches."""
    if team_id in REG_CACHE:
        return REG_CACHE[team_id]
    names, counts = {}, Counter()
    try:
        sch = get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/teams/{team_id}/schedule")
        done = [e for e in sch.get("events", [])
                if e.get("competitions") and e["competitions"][0]["status"]["type"].get("completed")]
        for e in done[-5:]:
            s = get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/summary?event={e['id']}")
            for r in s.get("rosters", []):
                if r["team"]["id"] == team_id:
                    for pl in r.get("roster", []):
                        if pl.get("starter"):
                            a = pl["athlete"]
                            counts[a["id"]] += 1
                            names[a["id"]] = a["displayName"]
            time.sleep(0.3)
    except Exception as ex:
        print("regulars failed", lg, team_id, type(ex).__name__)
    reg = {i: names[i] for i, c in counts.items() if c >= 3}
    REG_CACHE[team_id] = reg
    return reg


def chance_quality(st):
    """Rough chances created: shots on target are worth far more than other shots."""
    sot = st.get("shotsOnTarget") or 0
    return 0.30 * sot + 0.03 * max((st.get("totalShots") or 0) - sot, 0)


def review(lg, event_id, home, away, pick, result):
    """After full time: did the better side win, and what decided it?"""
    try:
        s = get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/summary?event={event_id}")
    except Exception:
        return None
    st = {}
    for t in s.get("boxscore", {}).get("teams", []):
        vals = {x["name"]: x.get("displayValue") for x in t.get("statistics", [])}
        num = lambda k: float(vals[k]) if vals.get(k) not in (None, "") else None
        st[t.get("homeAway") or ("home" if not st else "away")] = {k: num(k) for k in
                                                                     ("possessionPct", "totalShots", "shotsOnTarget", "redCards")}
    if "home" not in st or "away" not in st:
        return None
    h, a = st["home"], st["away"]
    qh, qa = chance_quality(h), chance_quality(a)
    reds, late = [], None
    for k in s.get("keyEvents", []):
        typ, minute = k.get("type", {}).get("text", ""), k.get("clock", {}).get("displayValue", "")
        mins = int(re.match(r"\d+", minute).group()) if re.match(r"\d+", minute) else 0
        side = k.get("team", {}).get("displayName", "")
        if "Red Card" in typ:
            reds.append((mins, side, minute))
        if "Goal" in typ and mins >= 80:
            late = minute
    stats = (f"shots {int(h['totalShots'] or 0)}–{int(a['totalShots'] or 0)}, on target "
             f"{int(h['shotsOnTarget'] or 0)}–{int(a['shotsOnTarget'] or 0)}, possession "
             f"{int(h['possessionPct'] or 0)}%–{int(a['possessionPct'] or 0)}%")
    better = "H" if qh - qa >= 0.5 else "A" if qa - qh >= 0.5 else None
    name = {"H": home, "A": away}
    early_reds = [r for r in reds if r[0] < 70]
    if pick == result:
        if pick == "D":
            verdict = "deserved" if better is None else "lucky"
        else:
            verdict = "deserved" if better == pick else ("lucky" if better else "even")
    else:
        if early_reds:
            verdict = "red card"
        elif pick != "D" and better == pick:
            verdict = "unlucky"
        elif better is not None and better != pick:
            verdict = "outplayed"
        else:
            verdict = "even"
    text = {"deserved": "Right, and deserved: the better side got the result",
            "lucky": "Right, but lucky: the other side created more",
            "even": "Even game, settled by small margins" if pick != result else "Right in an even game",
            "unlucky": f"Wrong, but unlucky: {name.get(pick, '')} created more and did not win",
            "outplayed": f"Wrong: {name.get(better, 'the other side')} was the better side",
            "red card": "Wrong: a red card changed the game"}[verdict]
    notes = [f"red card {r[1]} {r[2]}" for r in reds]
    if late and pick != result:
        notes.append(f"late goal {late}")
    return {"verdict": verdict, "text": text, "stats": stats, "notes": notes,
            "chances": [round(qh, 2), round(qa, 2)]}


def load_saved():
    if STORE.exists():
        return {x["key"]: x for x in json.loads(STORE.read_text())["matches"]}
    return {}


def build_base(engine):
    fx = pd.read_csv(HERE / "data" / "fixtures.csv", encoding="utf-8-sig")
    fx = fx[(fx.Date == DATE) & fx.Div.isin(ESPN)].dropna(subset=["AvgH"]).reset_index(drop=True)
    p, b, F = engine.predict(fx)
    out = []
    BASEF.clear()
    for i, r in fx.iterrows():
        f = F.loc[i]
        BASEF[f"{r.Div}|{r.HomeTeam}|{r.AwayTeam}"] = f.to_dict()
        out.append({
            "key": f"{r.Div}|{r.HomeTeam}|{r.AwayTeam}", "div": r.Div, "league": LEAGUE[r.Div],
            "home": r.HomeTeam, "away": r.AwayTeam, "uk_time": r.Time,
            "p_base": [round(float(v), 3) for v in p[i]], "book": [round(float(v), 3) for v in b[i]],
            "why": {"elo_diff": round(float(f.elo_diff), 0),
                    "h_luck": None if pd.isna(f.h_luck) else round(float(f.h_luck), 2),
                    "a_luck": None if pd.isna(f.a_luck) else round(float(f.a_luck), 2),
                    "h_pts": None if pd.isna(f.h_pts) else round(float(f.h_pts), 2),
                    "a_pts": None if pd.isna(f.a_pts) else round(float(f.a_pts), 2)},
        })
    return out


def refresh(base):
    global GATE
    gf = HERE / "data" / "lineup_gate.json"
    if gf.exists():  # picks up a new test verdict without a restart
        GATE = json.loads(gf.read_text())
    saved = load_saved()
    ymd = datetime.strptime(DATE, "%d/%m/%Y").strftime("%Y%m%d")
    events, failed = {}, set()
    for div in {x["div"] for x in base}:
        try:
            events[div] = get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{ESPN[div]}/scoreboard?dates={ymd}").get("events", [])
        except Exception:
            events[div] = []
            failed.add(div)  # ESPN hiccup: keep the last good rows for this league, never wipe results
    def match_event(x):
        best, score = None, 0.0
        for e in events.get(x["div"], []):
            c = e["competitions"][0]["competitors"]
            h = next(t for t in c if t["homeAway"] == "home")
            a = next(t for t in c if t["homeAway"] == "away")
            s = sim(x["home"], h["team"]["displayName"]) + sim(x["away"], a["team"]["displayName"])
            if s > score:
                best, score = (e, h, a), s
        return best, score

    # fetch every needed match page (line-ups + current odds) in parallel, not one by one
    need = []
    for x in base:
        best, score = match_event(x)
        if best and score >= 1.3 and not saved.get(x["key"], {}).get("locked"):
            ko = datetime.fromisoformat(best[0]["date"].replace("Z", "+00:00"))
            if (ko - datetime.now(ko.tzinfo)).total_seconds() / 3600 < 4:
                need.append((ESPN[x["div"]], best[0]["id"]))

    def fetch(item):
        lg, eid = item
        try:
            return eid, get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{lg}/summary?event={eid}")
        except Exception:
            return eid, None

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        SUMS = dict(ex.map(fetch, need))

    rows = []
    for x in base:
        row = dict(x)
        old = saved.get(x["key"], {})
        if x["div"] in failed and old:
            rows.append(old)
            continue
        best, score = match_event(x)
        p = x["p_base"]
        row.update(status="scheduled", score=None, kickoff=None, lineup=None)
        if best and score >= 1.3:
            e, h, a = best
            st = e["competitions"][0]["status"]["type"]
            row["kickoff"] = e["date"]
            row["event"] = e["id"]
            row["status"] = "finished" if st.get("completed") else ("scheduled" if st["state"] == "pre" else "live")
            if st["state"] != "pre":
                row["score"] = [int(h.get("score", 0)), int(a.get("score", 0))]
            if row["status"] == "live":  # match minute, e.g. 67', HT, 45'+2'
                es = e.get("status", {})
                row["clock"] = es.get("type", {}).get("shortDetail") or es.get("displayClock")
            # line-ups: only while not yet locked
            ko = datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
            hours_to_ko = (ko - datetime.now(ko.tzinfo)).total_seconds() / 3600
            if not old.get("locked") and hours_to_ko < 4:
                feats = BASEF[x["key"]]
                try:
                    s = SUMS.get(e["id"])
                    if s is None:
                        raise ValueError("no summary")
                    sides = {}
                    for r in s.get("rosters", []):
                        xi = [(pl["athlete"]["id"], role(pl.get("position", {}).get("abbreviation")),
                               pl["athlete"]["displayName"]) for pl in r.get("roster", []) if pl.get("starter")]
                        sides[r["team"]["id"]] = {"team": r["team"]["id"], "name": r["team"]["displayName"],
                                                  "formation": r.get("formation"), "xi": xi}
                    row["dk"] = dk_odds(s)
                except Exception:
                    sides = {}
                # fresher market: re-run the model with the current DraftKings price as its market input
                dk = row.get("dk") or old.get("dk")
                if dk and ENGINE is not None:
                    feats = dict(feats)
                    for c, v in zip("HDA", dk["p"]):
                        feats["mk_" + c] = float(np.log(max(v, 0.01)))
                    xrow = np.array([feats[c] for c in ENGINE.cols], float)
                    xrow = np.where(np.isnan(xrow), ENGINE.med.values, xrow)
                    p = [round(float(v), 3) for v in ENGINE.clf.predict_proba(xrow[None])[0]]
                    row["p_fresh"] = p
                hs, as_ = sides.get(h["team"]["id"]), sides.get(a["team"]["id"])
                if hs and as_ and len(hs["xi"]) == 11 and len(as_["xi"]) == 11:
                    if LIVE is not None:
                        pl, reasons = LIVE.predict(feats, hs, as_)
                        pl = [round(float(v), 3) for v in pl]
                        applied = bool(GATE.get("use"))
                        if applied:
                            p = pl
                    else:
                        pl, reasons, applied = None, ["Line-up model is still being built"], False
                    row["lineup"] = {"reasons": reasons, "p_lineup": pl, "applied": applied,
                                     "home_shape": hs["formation"], "away_shape": as_["formation"]}
        else:
            row["no_feed"] = True
            g = fd_result(x["div"], x["home"], x["away"])
            if g:
                row["status"], row["score"] = "finished", g
            else:
                t = tsdb_result(x["div"], x["home"], x["away"])
                if t:
                    row["status"], row["score"] = t
        # lock at kickoff: keep whatever prediction stood when the match began
        if old.get("locked"):
            row["p"], row["lineup"], row["locked"] = old["p"], old.get("lineup"), True
        else:
            if row["lineup"] is None and old.get("lineup"):  # keep a line-up already seen
                p, row["lineup"] = old["p"], old["lineup"]
            elif row["lineup"] is not None:
                ol = old.get("lineup") or {}
                same = ol.get("reasons") == row["lineup"]["reasons"]
                row["lineup"]["seen"] = ol.get("seen") if same else datetime.now().strftime("%H:%M")
            row["p"] = p
            row["locked"] = row["status"] != "scheduled"
            row["locked_before_lineup"] = row["locked"] and row["lineup"] is None
        pr = row["p"]
        row["pick"] = "HDA"[pr.index(max(pr))]
        row["conf"] = max(pr)
        row["book_pick"] = "HDA"[x["book"].index(max(x["book"]))]
        # Bolabet prices and value bet: taken from the last snapshot before kickoff, then frozen
        if row["locked"] and old.get("locked"):
            row["bola"], row["value"], row["dk"] = old.get("bola"), old.get("value"), old.get("dk")
            row["fair"], row["strat"] = old.get("fair"), old.get("strat")
            row["vb"] = old.get("vb")
        else:
            if not row.get("dk") and old.get("dk"):
                row["dk"] = old["dk"]
            b = bola_match(x, row.get("kickoff"))
            if b:
                row["bola"] = {k: b.get(k) for k in ("H", "D", "A", "HD", "DA", "HA", "t")}
            elif old.get("bola"):
                row["bola"] = old["bola"]
            # fair price = half our model, half the current DraftKings price; no fresh price -> no value call
            if row.get("bola") and row.get("dk"):
                fairp = [(a + c) / 2 for a, c in zip(pr, row["dk"]["p"])]
                row["fair"] = [round(v, 3) for v in fairp]
                row["value"] = value_bet(fairp, row["bola"])
            else:
                row["value"] = None
            # value finder: a bet is kept from the moment it first appears (that is when it would be placed);
            # its DraftKings price is updated until kickoff, so the last one is the closing price
            vb = old.get("vb")
            if row["value"] and not vb:
                vb = dict(row["value"], seen=datetime.now().strftime("%H:%M"))
            if vb and row.get("dk") and not row["locked"]:
                cp = sum(row["dk"]["p"]["HDA".index(c)] for c in vb["bet"])
                vb["close_p"] = round(cp, 4)
                vb["clv"] = round(vb["odds"] * cp - 1, 4)
            row["vb"] = vb
            # strategy bet: value (full stake) or a disagreement with the bookmakers at a fair-or-better price (half stake)
            row["strat"] = None
            if row["value"]:
                row["strat"] = dict(row["value"], tier="value", size=1.0)
            elif row.get("fair") and row.get("bola") and row["pick"] != row["book_pick"]:
                k = row["pick"]
                q = row["fair"]["HDA".index(k)]
                o = row["bola"].get(k)
                if o and o * q - 1 >= 0:
                    row["strat"] = {"bet": k, "odds": o, "prob": round(q, 3), "ev": round(o * q - 1, 3),
                                    "tier": "disagree", "size": 0.5}
        # double chance: the safest pair of outcomes; draw alert: draw chance 30%+
        dc = {"HD": pr[0] + pr[1], "DA": pr[1] + pr[2]}  # win or draw only (no 12)
        row["dc"] = max(dc, key=dc.get)
        row["dc_conf"] = round(dc[row["dc"]], 3)
        row["draw_alert"] = pr[1] >= 0.30
        if row["status"] == "finished":
            score_row(row)
            if old.get("review"):
                row["review"] = old["review"]
            elif row.get("event"):
                row["review"] = review(ESPN[x["div"]], row["event"], x["home"], x["away"], row["pick"], row["result"])
        rows.append(row)
    with LOCK:
        STATE["matches"] = rows
        STATE["updated"] = datetime.now().isoformat(timespec="seconds")
        STATE["date"] = DATE
        STORE.write_text(json.dumps(STATE, indent=1))


def score_row(row):
    g = row["score"]
    row["result"] = "H" if g[0] > g[1] else "D" if g[0] == g[1] else "A"
    row["correct"] = row["pick"] == row["result"]
    row["book_correct"] = row["book_pick"] == row["result"]
    row["dc_correct"] = row["result"] in row["dc"]
    if row.get("draw_alert"):
        row["draw_hit"] = row["result"] == "D"
    for key in ("value", "strat", "vb"):
        v = row.get(key)
        if v:
            v["won"] = row["result"] in v["bet"]
            v["profit"] = round(v["odds"] - 1, 2) if v["won"] else -1.0
            v["profit_tax"] = round((v["odds"] - 1) * (1 - TAX), 3) if v["won"] else -1.0


def backfill():
    """Finish earlier days' unfinished matches: ESPN final scores, else football-data results."""
    global DATE
    for f in HERE.glob("live_*.json"):
        if f == STORE:
            continue
        try:
            st = json.loads(f.read_text())
            changed, keep = False, DATE
            DATE = st["date"]
            for m in st["matches"]:
                if m.get("status") in ("finished", "postponed"):
                    continue
                g = None
                if m.get("event"):  # left live/scheduled when the laptop was switched off: ask ESPN for the final score
                    try:
                        sm = get(f"https://site.api.espn.com/apis/site/v2/sports/soccer/{ESPN[m['div']]}/summary?event={m['event']}")
                        comp = sm["header"]["competitions"][0]
                        if comp["status"]["type"].get("completed"):
                            sc = {c["homeAway"]: int(c["score"]) for c in comp["competitors"]}
                            g = [sc["home"], sc["away"]]
                    except Exception:
                        pass
                if g is None:
                    g = fd_result(m["div"], m["home"], m["away"])
                if g:
                    m["status"], m["score"] = "finished", g
                    score_row(m)
                    changed = True
            DATE = keep
            if changed:
                f.write_text(json.dumps(st, indent=1))
                print("backfilled", f.name)
        except Exception as ex:
            print("backfill failed", f.name, repr(ex))


def football_day():
    """The page's day runs 06:00 to 06:00, so late kickoffs finish on the right day."""
    from datetime import timedelta
    return (datetime.now() - timedelta(hours=6)).strftime("%d/%m/%Y")


def start_day(date, fetch=True):
    """Download fresh fixtures + this season's results, retrain, build the day's predictions."""
    global DATE, STORE
    DATE, STORE = date, HERE / f"live_{date.replace('/', '-')}.json"
    if fetch:  # after a cold boot Wi-Fi can take minutes: wait for the internet before downloading
        for _ in range(60):
            try:
                urllib.request.urlopen("https://www.football-data.co.uk/", timeout=10)
                break
            except Exception:
                time.sleep(20)
        try:
            download("https://www.football-data.co.uk/fixtures.csv", HERE / "data" / "fixtures.csv")
            s = season_of(date)
            for div in ESPN:
                download(f"https://www.football-data.co.uk/mmz4281/{s}/{div}.csv", HERE / "data" / f"{div}_{s}.csv")
        except Exception as ex:
            print("download failed:", repr(ex))
    global LIVE, GATE
    REG_CACHE.clear()
    FD_LAST.clear()
    backfill()
    print(datetime.now().strftime("%H:%M"), "training model for", date)
    global ENGINE
    eng = ENGINE = Engine()
    base = build_base(eng)
    # learn from every finished match: add new line-ups, rebuild player ratings and the line-up model
    try:
        if fetch:
            espn_fetch.run([int("20" + season_of(date)[:2])])
            import lineup
            lineup.test()  # re-check on the growing set of unseen matches; writes lineup_gate.json
        LIVE = LiveModel(eng)
        gf = HERE / "data" / "lineup_gate.json"
        GATE = json.loads(gf.read_text()) if gf.exists() else {}
        print(f"line-up model trained on {LIVE.n_train} matches; changes predictions: {GATE.get('use')}")
    except Exception as ex:
        LIVE = None
        print("line-up model not available:", repr(ex))
    with LOCK:
        STATE.clear()
        STATE.update(updated=None, date=date, matches=[])
    print(len(base), "fixtures for", date)
    return base


def loop(base):
    while True:
        try:
            if not FIXED and football_day() != DATE:
                base = start_day(football_day())
            refresh(base)
            print(datetime.now().strftime("%H:%M"), "refreshed", len(STATE["matches"]), "matches",
                  "| line-ups:", sum(1 for x in STATE["matches"] if x.get("lineup")))
        except Exception as ex:
            print("refresh error:", repr(ex))
        time.sleep(60)


# Go/no-go rule for real money, fixed on 13 Dec 2026 before any results were seen.
TAX = 0.25  # Zimbabwe withholding on betting winnings from 1 Jan 2026 (taken as net winnings: the kinder reading)
GATE = {"min_bets": 150, "min_days": 21, "min_clv": 0.01, "min_t": 2.0, "min_roi": -0.05}


def finder(ms):
    """Value-finder record: every 3%+ bet when first seen, its result, and its edge over the DraftKings closing price."""
    vb = [m["vb"] for m in ms if m.get("vb") and "won" in m["vb"]]
    c = [v["clv"] for v in vb if "clv" in v]
    n = len(vb)
    profit = round(sum(v["profit"] for v in vb), 2)
    ptax = round(sum(v.get("profit_tax", -1.0 if not v["won"] else (v["odds"] - 1) * (1 - TAX)) for v in vb), 2)
    mean = sum(c) / len(c) if c else 0.0
    sd = (sum((x - mean) ** 2 for x in c) / (len(c) - 1)) ** 0.5 if len(c) > 1 else 0.0
    tval = mean / (sd / len(c) ** 0.5) if sd else 0.0
    first = min((f.stem[5:] for f in HERE.glob("live_*.json") if '"vb": {' in f.read_text()),
                key=lambda d: datetime.strptime(d, "%d-%m-%Y"), default=None)
    ndays = (datetime.now() - datetime.strptime(first, "%d-%m-%Y")).days + 1 if first else 0
    g = GATE
    checks = {"bets": n >= g["min_bets"], "days": ndays >= g["min_days"],
              "clv": mean >= g["min_clv"] and tval >= g["min_t"], "roi": n > 0 and profit / n >= g["min_roi"],
              "after_tax": n > 0 and ptax > 0}
    return {"bets": n, "won": sum(v["won"] for v in vb), "profit": profit, "roi": round(profit / n, 4) if n else None,
            "profit_tax": ptax, "roi_tax": round(ptax / n, 4) if n else None,
            "avg_odds": round(sum(v["odds"] for v in vb) / n, 2) if n else None,
            "clv": round(mean, 4), "clv_t": round(tval, 2), "clv_n": len(c), "days": ndays, "since": first,
            "gate": g, "checks": checks, "ready": all(checks.values())}


def lessons():
    """Every finished match on every saved day: how often right, and why picks went right or wrong."""
    ms = []
    for f in HERE.glob("live_*.json"):
        try:
            ms += [m for m in json.loads(f.read_text())["matches"] if m.get("status") == "finished"]
        except Exception:
            pass
    tiers = {"70%+ sure": lambda c: c >= 0.7, "50–70% sure": lambda c: 0.5 <= c < 0.7, "under 50% sure": lambda c: c < 0.5}
    out = {"matches": len(ms), "tiers": [], "verdicts": Counter(), "wrong_confident": Counter(), "leagues": []}
    for name, f in tiers.items():
        s = [m for m in ms if f(m["conf"])]
        out["tiers"].append({"tier": name, "n": len(s), "right": sum(m["correct"] for m in s),
                             "book_right": sum(m.get("book_correct", False) for m in s)})
    for m in ms:
        v = (m.get("review") or {}).get("verdict")
        if v:
            out["verdicts"][v] += 1
            if not m["correct"] and m["conf"] >= 0.6:
                out["wrong_confident"][v] += 1
    vb = [m["value"] for m in ms if m.get("value") and "won" in m["value"]]
    out["value"] = {"bets": len(vb), "won": sum(v["won"] for v in vb),
                    "profit": round(sum(v["profit"] for v in vb), 2),
                    "avg_odds": round(sum(v["odds"] for v in vb) / len(vb), 2) if vb else None}
    out["finder"] = finder(ms)
    out["strategy"] = {}
    for tier in ("value", "disagree"):
        sb = [m["strat"] for m in ms if m.get("strat") and m["strat"].get("tier") == tier and "won" in m["strat"]]
        out["strategy"][tier] = {"bets": len(sb), "won": sum(s["won"] for s in sb),
                                 "units": round(sum(s["profit"] * s["size"] for s in sb), 2),
                                 "staked": round(sum(s["size"] for s in sb), 2)}
    by = {}
    for m in ms:
        by.setdefault(m["league"], []).append(m)
    out["leagues"] = sorted(({"league": k, "n": len(v), "right": sum(x["correct"] for x in v)} for k, v in by.items()),
                            key=lambda r: -r["n"])
    return out


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/lessons"):
            body, ctype = json.dumps(lessons()).encode(), "application/json"
        elif self.path.startswith("/api/days"):
            days = sorted((p.stem[5:] for p in HERE.glob("live_*.json")),
                          key=lambda d: datetime.strptime(d, "%d-%m-%Y"))
            body, ctype = json.dumps(days).encode(), "application/json"
        elif self.path.startswith("/api?date="):
            f = HERE / f"live_{re.sub(r'[^0-9-]', '', self.path.split('=', 1)[1])}.json"
            with LOCK:
                body = f.read_bytes() if f.exists() else b'{"matches": []}'
            ctype = "application/json"
        elif self.path.startswith("/api"):
            with LOCK:
                body, ctype = json.dumps(STATE).encode(), "application/json"
        else:
            body, ctype = (HERE / "index.html").read_bytes(), "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    import os, hfsync
    hfsync.pull(HERE)  # on the Space: bring back history and data before anything else
    # serve the page straight away (it shows "loading" until the first predictions are ready)
    port, host = int(os.environ.get("PORT", 8765)), ("0.0.0.0" if os.environ.get("SPACE_ID") else "127.0.0.1")
    threading.Thread(target=ThreadingHTTPServer((host, port), H).serve_forever, daemon=True).start()
    (HERE / "data").mkdir(exist_ok=True)
    # on a fresh start for today, fetch new data unless today's file was already fetched recently
    fx = HERE / "data" / "fixtures.csv"
    stale = not fx.exists() or time.time() - fx.stat().st_mtime > 6 * 3600
    base = start_day(DATE if FIXED else football_day(), fetch=stale)
    threading.Thread(target=bola_loop, daemon=True).start()
    threading.Thread(target=loop, args=(base,), daemon=True).start()
    hfsync.start(HERE)
    print(f"open http://localhost:{port}")
    while True:
        time.sleep(3600)
