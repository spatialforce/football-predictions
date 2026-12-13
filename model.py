"""Football 1X2 predictor: Elo + rolling form + head-to-head, multinomial logistic.

python model.py backtest   -> train 2021-24, test 2024-26 (+ this season), vs bookmakers
python model.py today DATE -> predictions for fixtures on DATE (dd/mm/yyyy)
Every feature for a match uses only matches played before it.
"""
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

D = Path(__file__).parent / "data"
N = 6  # form window


def own_results():
    """Matches settled on the live page that football-data.co.uk has not published yet.

    Score from the page, shots on target from the stored ESPN match record, odds from the
    bookmakers' margin-free probabilities. football-data's own row replaces these once it appears.
    """
    import json
    sot = {}
    for f in (D / "espn").glob("*.jsonl"):
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
                ts = {s["ha"]: s.get("ts", {}).get("shotsOnTarget") for s in r["sides"]}
                sot[r["id"]] = (ts.get("home"), ts.get("away"))
            except Exception:
                pass
    rows = []
    for f in D.parent.glob("live_*.json"):
        try:
            st = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        d = pd.to_datetime(st.get("date"), dayfirst=True)
        season = f"{(d.year % 100 if d.month >= 7 else d.year % 100 - 1):02d}{(d.year % 100 + (1 if d.month >= 7 else 0)):02d}"
        for m in st.get("matches", []):
            if m.get("status") != "finished" or not m.get("score") or not m.get("book"):
                continue
            hs, as_ = sot.get(str(m.get("event")), (None, None))
            rows.append({"Div": m["div"], "season": season, "Date": d, "HomeTeam": m["home"], "AwayTeam": m["away"],
                         "FTHG": m["score"][0], "FTAG": m["score"][1], "HST": hs, "AST": as_,
                         "AvgH": 1 / m["book"][0], "AvgD": 1 / m["book"][1], "AvgA": 1 / m["book"][2], "own": True})
    return pd.DataFrame(rows)


def espn_gap(df):
    """ESPN results newer than football-data's last date for each league (no odds: they update form and
    strength, and are left out of the model fit, which needs bookmaker odds)."""
    import json
    from names import ESPN_DIV, sim
    rows = []
    for f in (D / "espn").glob("*.jsonl"):
        div = ESPN_DIV.get(f.stem)
        cur = df[df.Div == div]
        if div is None or cur.empty:
            continue
        last = cur.Date.max()
        teams = set(cur[cur.Date > last - pd.Timedelta(days=200)].HomeTeam)
        best = lambda n: max(((sim(n, t), t) for t in teams), default=(0, None))
        for line in f.open(encoding="utf-8"):
            try:
                r = json.loads(line)
                d = pd.Timestamp(r["date"][:10])
                if d <= last:
                    continue
                sd = {x["ha"]: x for x in r["sides"]}
                (sh, h), (sa, a) = best(sd["home"]["name"]), best(sd["away"]["name"])
                if sh < 0.6 or sa < 0.6 or h == a:
                    continue
                rows.append({"Div": div, "season": cur.season.iloc[-1], "Date": d, "HomeTeam": h, "AwayTeam": a,
                             "FTHG": sd["home"]["score"], "FTAG": sd["away"]["score"],
                             "HST": sd["home"].get("ts", {}).get("shotsOnTarget"), "AST": sd["away"].get("ts", {}).get("shotsOnTarget"),
                             "own": True})
            except Exception:
                pass
    return pd.DataFrame(rows)


def load():
    fr = []
    for f in sorted(D.glob("*_*.csv")):
        try:
            x = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip")
        except Exception:
            continue
        x.columns = [c.replace("ï»¿", "").replace("﻿", "") for c in x.columns]  # strip BOM
        x["Div"] = f.stem.split("_")[0]
        x["season"] = f.stem.split("_")[1]
        fr.append(x)
    df = pd.concat(fr, ignore_index=True)
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    # learn from yesterday straight away: add results settled on the page that football-data has not published yet
    own = own_results()
    if len(own):
        have = set(zip(df.Div, df.HomeTeam, df.AwayTeam, df.Date.dt.date))
        own = own[[(r.Div, r.HomeTeam, r.AwayTeam, r.Date.date()) not in have for r in own.itertuples()]]
        df = pd.concat([df, own], ignore_index=True)
        print(len(own), "results added from the live page (not yet on football-data)")
    gap = espn_gap(df[df.get("own") != True]) if "own" in df else espn_gap(df)
    if len(gap):
        have = set(zip(df.Div, df.HomeTeam, df.AwayTeam, df.Date.dt.date))
        gap = gap[[(r.Div, r.HomeTeam, r.AwayTeam, r.Date.date()) not in have for r in gap.itertuples()]]
        df = pd.concat([df, gap], ignore_index=True)
        print(len(gap), "recent results added from ESPN (not yet on football-data)")
    for c in ["HST", "AST"]:
        if c not in df:
            df[c] = np.nan
    # bookmaker probabilities: average odds, margin removed
    o = df[["AvgH", "AvgD", "AvgA"]].astype(float) if "AvgH" in df else None
    if o is not None:
        p = 1 / o.values
        df[["bH", "bD", "bA"]] = p / p.sum(1, keepdims=True)
    return df.sort_values("Date").reset_index(drop=True)


class State:
    def __init__(self):
        self.elo = defaultdict(lambda: 1500.0)
        self.hist = defaultdict(lambda: deque(maxlen=N))  # (gf, ga, sotf, sota, pts)
        self.h2h = defaultdict(list)

    def feats(self, div, h, a):
        H, A = (div, h), (div, a)

        def form(t):
            q = self.hist[t]
            if not q:
                return [np.nan] * 5 + [0]
            m = np.nanmean(np.array(q, float), 0)
            return list(m) + [len(q)]

        hh = self.h2h[(div, frozenset((h, a)))][-5:]
        h2 = np.mean([1 if w == h else -1 if w == a else 0 for w in hh]) if hh else 0.0
        return [self.elo[H] - self.elo[A]] + form(H) + form(A) + [h2]

    def update(self, div, h, a, hg, ag, hst, ast):
        H, A = (div, h), (div, a)
        exp = 1 / (1 + 10 ** ((self.elo[A] - self.elo[H] - 60) / 400))
        s = 1 if hg > ag else 0.5 if hg == ag else 0
        k = 20 * (1 + abs(hg - ag)) ** 0.5
        self.elo[H] += k * (s - exp)
        self.elo[A] -= k * (s - exp)
        self.hist[H].append((hg, ag, hst, ast, 3 * (hg > ag) + (hg == ag)))
        self.hist[A].append((ag, hg, ast, hst, 3 * (ag > hg) + (hg == ag)))
        self.h2h[(div, frozenset((h, a)))].append(h if hg > ag else a if ag > hg else None)


COLS = ["elo_diff", "h_gf", "h_ga", "h_sotf", "h_sota", "h_pts", "h_n",
        "a_gf", "a_ga", "a_sotf", "a_sota", "a_pts", "a_n", "h2h"]


def build(df):
    st, rows = State(), []
    for r in df.itertuples():
        rows.append(st.feats(r.Div, r.HomeTeam, r.AwayTeam))
        st.update(r.Div, r.HomeTeam, r.AwayTeam, r.FTHG, r.FTAG, r.HST, r.AST)
    X = pd.DataFrame(rows, columns=COLS, index=df.index)
    y = np.where(df.FTHG > df.FTAG, 0, np.where(df.FTHG == df.FTAG, 1, 2))
    return X, y, st


def prep(X, med):
    return X.fillna(med).values


def fit(X, y):
    med = X.median()
    m = LogisticRegression(max_iter=2000, C=0.5)
    m.fit(prep(X, med), y)
    return m, med


def backtest():
    df = load()
    X, y, _ = build(df)
    ok = (X.h_n >= 4) & (X.a_n >= 4)  # skip each team's first games
    tr = ok & df.season.isin(["2122", "2223", "2324"])
    te = ok & df.season.isin(["2425", "2526", "2627"]) & df.bH.notna()
    m, med = fit(X[tr], y[tr])
    p = m.predict_proba(prep(X[te], med))
    b = df.loc[te, ["bH", "bD", "bA"]].values
    yt = y[te]
    print(f"test matches: {te.sum()}  (trained on {tr.sum()})")
    print(f"home win {np.mean(yt == 0):.1%}  draw {np.mean(yt == 1):.1%}  away {np.mean(yt == 2):.1%}")
    print(f"always pick home      : {np.mean(yt == 0):.1%}")
    print(f"our model  accuracy   : {np.mean(p.argmax(1) == yt):.1%}   log loss {log_loss(yt, p):.4f}")
    print(f"bookmakers accuracy   : {np.mean(b.argmax(1) == yt):.1%}   log loss {log_loss(yt, b):.4f}")
    # where the model is confident
    for thr in (0.5, 0.6, 0.7):
        sel = p.max(1) >= thr
        print(f"  model prob >= {thr:.0%}: {sel.sum():5d} matches, correct {np.mean(p[sel].argmax(1) == yt[sel]):.1%}")
    # value bets: model prob beats bookmaker prob by 5 points, flat 1 unit stake at average odds
    odds = 1 / df.loc[te, ["AvgH", "AvgD", "AvgA"]].astype(float).values
    edge = p - b
    pick = edge.argmax(1)
    sel = edge.max(1) > 0.05
    ret = np.where(pick[sel] == yt[sel], 1 / odds[sel, pick[sel]] - 1, -1)
    print(f"value bets (edge>5pts): {sel.sum()} bets, return per unit {ret.mean():+.3f}")


def today(date):
    df = load()
    X, y, st = build(df)
    ok = (X.h_n >= 4) & (X.a_n >= 4)
    m, med = fit(X[ok], y[ok])
    fx = pd.read_csv(D / "fixtures.csv", encoding="utf-8-sig")
    fx = fx[fx.Date == date].copy()
    F = pd.DataFrame([st.feats(r.Div, r.HomeTeam, r.AwayTeam) for r in fx.itertuples()], columns=COLS)
    p = m.predict_proba(prep(F, med))
    o = 1 / fx[["AvgH", "AvgD", "AvgA"]].astype(float).values
    b = o / o.sum(1, keepdims=True)
    fx["pH"], fx["pD"], fx["pA"] = p.T.round(3)
    fx["bookH"], fx["bookD"], fx["bookA"] = b.T.round(3)
    fx["pick"] = np.array(["H", "D", "A"])[p.argmax(1)]
    fx["book_pick"] = np.array(["H", "D", "A"])[b.argmax(1)]
    fx["new_team"] = ((F.h_n < 4) | (F.a_n < 4)).values
    out = fx[["Div", "Time", "HomeTeam", "AwayTeam", "pH", "pD", "pA", "pick",
              "bookH", "bookD", "bookA", "book_pick", "new_team"]]
    name = "predictions_" + date.replace("/", "-") + ".csv"
    out.to_csv(Path(__file__).parent / name, index=False)
    print(f"{len(out)} matches -> {name}; model and bookmakers agree on {np.mean(out.pick == out.book_pick):.0%}")


if __name__ == "__main__":
    backtest() if sys.argv[1] == "backtest" else today(sys.argv[2])
