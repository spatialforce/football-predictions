"""Line-up model: what the announced XI says beyond team form and the betting market.

python lineup.py test   -> train on 2025-26, test on 2026-27 so far: base model vs base + line-up factors

Factors (each worked out only from matches before the one being predicted):
  xi_rating     sum of player ratings of the starting XI. A player's rating is the team's goal and
                shot difference with him on the pitch, adjusted for team-mates and opponents
                (ridge regression, refitted every 14 days). Poor players get negative ratings.
  xi_vs_usual   today's XI rating minus the team's average XI rating over its last 5 matches
  gk_change     first-choice goalkeeper (most starts in last 5) not starting
  miss_reg      regulars (3+ starts in last 5) not starting
  new_faces     starters with fewer than 3 previous starts for the club
  off_pos       starters in a different role (GK/DEF/MID/FWD) from the one they usually play
  shape_change  formation differs from the team's most used one in its last 5
  shape_record  points per game with today's formation, pulled towards the team's overall record
  style         recent possession, pass accuracy and tackles won (last 6)
"""
import json, sys
from collections import Counter, defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss

from names import ESPN_DIV, sim

HERE = Path(__file__).parent
ESPN_DIR = HERE / "data" / "espn"
GPS = 0.31
REFIT_DAYS = 14
SHRINK = 5  # games of team record mixed into a formation record


def role(pos):
    p = (pos or "").upper()
    if p.startswith("G"):
        return "G"
    if p.startswith("CD") or p in ("LB", "RB", "LWB", "RWB", "SW", "D", "CB", "CB-L", "CB-R"):
        return "D"
    if p in ("F", "CF", "LF", "RF", "ST", "CF-L", "CF-R", "FW", "S"):
        return "F"
    return "M" if p and p != "SUB" else None


def load_espn():
    rows = []
    for f in sorted(ESPN_DIR.glob("*.jsonl")):
        for line in f.open(encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    seen, out = set(), []
    for r in sorted(rows, key=lambda r: r["date"]):
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)
    return out


def side_info(side):
    xi = [p for p in side["players"] if p["start"]]
    return {"team": side["id"], "name": side["name"], "formation": side.get("formation"),
            "xi": [(p["id"], role(p["pos"]), p["name"]) for p in xi]}


class LineupState:
    def __init__(self):
        self.recent_xi = defaultdict(lambda: deque(maxlen=5))      # team -> deque of [player ids]
        self.recent_gk = defaultdict(lambda: deque(maxlen=5))
        self.recent_shape = defaultdict(lambda: deque(maxlen=5))
        self.club_starts = Counter()                               # (team, player) -> starts
        self.roles = defaultdict(Counter)                          # player -> role counts
        self.shape_pts = defaultdict(lambda: [0.0, 0])             # (team, formation) -> [points, games]
        self.team_pts = defaultdict(lambda: [0.0, 0])
        self.style = defaultdict(lambda: deque(maxlen=6))           # team -> (poss, pass%, tackles won)
        self.rating = {}                                            # player -> rating
        self.hist = []                                              # (date, home ids, away ids, target)
        self.last_fit = None
        self.names = {}

    # ---- player ratings -------------------------------------------------
    def refit(self):
        if len(self.hist) < 300:
            return
        ids = {}
        rows, cols, vals, y = [], [], [], []
        for i, (_, h, a, t) in enumerate(self.hist):
            for p in h:
                rows.append(i); cols.append(ids.setdefault(p, len(ids))); vals.append(1.0)
            for p in a:
                rows.append(i); cols.append(ids.setdefault(p, len(ids))); vals.append(-1.0)
            y.append(t)
        X = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.hist), len(ids)))
        m = Ridge(alpha=25.0, fit_intercept=True).fit(X, np.array(y))  # intercept = home advantage
        self.rating = {p: float(m.coef_[j]) for p, j in ids.items()}

    def maybe_refit(self, date):
        d = datetime.fromisoformat(date.replace("Z", "+00:00")).date()
        if self.last_fit is None or (d - self.last_fit).days >= REFIT_DAYS:
            self.refit()
            self.last_fit = d

    # ---- features for one team ------------------------------------------
    def team_feats(self, s):
        t, xi = s["team"], s["xi"]
        ids = [p for p, _, _ in xi]
        r = lambda ps: sum(self.rating.get(p, 0.0) for p in ps)
        past = list(self.recent_xi[t])
        usual = np.mean([r(x) for x in past]) if past else r(ids)
        starts = Counter(p for x in past for p in x)
        regulars = {p for p, c in starts.items() if c >= 3}
        gk_hist = Counter(self.recent_gk[t])
        gk_today = next((p for p, ro, _ in xi if ro == "G"), None)
        first_gk = gk_hist.most_common(1)[0][0] if gk_hist else None
        off = []
        for p, ro, nm in xi:
            usual_role = self.roles[p].most_common(1)[0][0] if sum(self.roles[p].values()) >= 3 else None
            # midfield <-> attack swaps are routine (wingers); count only defence <-> elsewhere and keepers
            if ro and usual_role and ro != usual_role and ("D" in (ro, usual_role) or "G" in (ro, usual_role)):
                off.append(nm)
        shapes = Counter(self.recent_shape[t])
        main_shape = shapes.most_common(1)[0][0] if shapes else None
        tp, tg = self.team_pts[t]
        team_ppg = tp / tg if tg else 1.35
        sp, sg = self.shape_pts[(t, s.get("formation"))]
        shape_ppg = (sp + SHRINK * team_ppg) / (sg + SHRINK)
        st = np.array(self.style[t], float) if self.style[t] else np.full((1, 3), np.nan)
        st = np.nanmean(st, 0) if st.size else [np.nan] * 3
        missing = [self.names.get(p, p) for p in regulars if p not in ids]
        return {
            "xi_rating": r(ids), "xi_vs_usual": r(ids) - usual,
            "gk_change": float(bool(first_gk and gk_today and gk_today != first_gk)),
            "miss_reg": float(len(missing)),
            "new_faces": float(sum(1 for p in ids if self.club_starts[(t, p)] < 3)),
            "off_pos": float(len(off)),
            "shape_change": float(bool(main_shape and s.get("formation") and s["formation"] != main_shape)),
            "shape_record": shape_ppg - team_ppg, "shape_games": float(sg),
            "poss": st[0], "passpct": st[1], "tackles": st[2],
            "n_hist": float(len(past)),
            "_missing": missing, "_off": off,
            "_gk": self.names.get(first_gk) if first_gk and gk_today != first_gk else None,
            "_shape": s.get("formation"), "_main_shape": main_shape,
            "_weak": sorted(((self.rating.get(p, 0.0), nm) for p, _, nm in xi))[:2],
        }

    def feats(self, home, away):
        fh, fa = self.team_feats(home), self.team_feats(away)
        return fh, fa

    # ---- update after a finished match ----------------------------------
    def update(self, m):
        sides = {s["ha"]: s for s in m["sides"]}
        h, a = sides["home"], sides["away"]
        hs, as_ = h["score"] or 0, a["score"] or 0
        sot = lambda s: (s["ts"].get("shotsOnTarget") or 0)
        target = 0.5 * (hs - as_) + 0.5 * GPS * (sot(h) - sot(a))
        hi, ai = side_info(h), side_info(a)
        self.hist.append((m["date"], [p for p, _, _ in hi["xi"]], [p for p, _, _ in ai["xi"]], target))
        for s, info, gf, ga in ((h, hi, hs, as_), (a, ai, as_, hs)):
            t = s["id"]
            ids = [p for p, _, _ in info["xi"]]
            self.recent_xi[t].append(ids)
            gk = next((p for p, ro, _ in info["xi"] if ro == "G"), None)
            if gk:
                self.recent_gk[t].append(gk)
            if s.get("formation"):
                self.recent_shape[t].append(s["formation"])
            pts = 3 if gf > ga else 1 if gf == ga else 0
            sp = self.shape_pts[(t, s.get("formation"))]
            sp[0] += pts; sp[1] += 1
            tp = self.team_pts[t]
            tp[0] += pts; tp[1] += 1
            for p, ro, nm in info["xi"]:
                self.club_starts[(t, p)] += 1
                self.names[p] = nm
                if ro:
                    self.roles[p][ro] += 1
            ts = s["ts"]
            pp = (ts.get("accuratePasses") or 0) / ts["totalPasses"] if ts.get("totalPasses") else np.nan
            self.style[t].append((ts.get("possessionPct", np.nan) or np.nan, pp,
                                  ts.get("effectiveTackles", np.nan) or np.nan))


CHOSEN_C = {}

NUM = ["xi_rating", "xi_vs_usual", "gk_change", "miss_reg", "new_faces", "off_pos",
       "shape_change", "shape_record", "poss", "passpct", "tackles"]


def pair_vector(fh, fa):
    """Home-minus-away differences plus a few raw counts."""
    v = {f"d_{k}": (fh[k] - fa[k]) for k in NUM}
    for k in ("gk_change", "miss_reg", "off_pos", "new_faces"):
        v[f"h_{k}"], v[f"a_{k}"] = fh[k], fa[k]
    return v


def build_table(matches):
    st, rows = LineupState(), []
    for m in matches:
        st.maybe_refit(m["date"])
        sides = {s["ha"]: s for s in m["sides"]}
        if "home" not in sides or "away" not in sides:
            continue
        fh, fa = st.feats(side_info(sides["home"]), side_info(sides["away"]))
        v = pair_vector(fh, fa)
        v.update(id=m["id"], lg=m["lg"], date=m["date"][:10], home=sides["home"]["name"],
                 away=sides["away"]["name"], n_hist=min(fh["n_hist"], fa["n_hist"]))
        rows.append(v)
        st.update(m)
    return pd.DataFrame(rows), st


def link(tab, df):
    """Attach each ESPN match to its football-data row (same league, date within a day, names)."""
    df = df.assign(d=df.Date.dt.date)
    by = {k: g for k, g in df.groupby("Div")}
    idx = []
    for r in tab.itertuples():
        g = by.get(ESPN_DIV.get(r.lg))
        if g is None:
            idx.append(-1); continue
        d = datetime.strptime(r.date, "%Y-%m-%d").date()
        c = g[(g.d >= d - timedelta(days=1)) & (g.d <= d + timedelta(days=1))]
        best, bs = -1, 0
        for j, x in c.iterrows():
            s = sim(r.home, x.HomeTeam) + sim(r.away, x.AwayTeam)
            if s > bs:
                best, bs = j, s
        idx.append(best if bs >= 1.3 else -1)
    tab = tab.copy()
    tab["row"] = idx
    return tab[tab.row >= 0]


def design(engine, tab):
    base = engine.X.loc[tab.row.values].reset_index(drop=True)
    lu = tab[[c for c in tab.columns if c.startswith(("d_", "h_", "a_")) and c not in base.columns]].reset_index(drop=True)
    y = engine.y[tab.row.values]
    bk = engine.df.loc[tab.row.values, ["bH", "bD", "bA"]].values
    return base, lu, y, bk


def test():
    from engine import Engine
    eng = Engine()
    matches = load_espn()
    print(f"ESPN matches with line-ups: {len(matches)}")
    tab, _ = build_table(matches)
    tab = link(tab, eng.df)
    print(f"linked to odds/results: {len(tab)}")
    ok = (tab.n_hist >= 5).values
    base, lu, y, bk = design(eng, tab)
    ok &= ~np.isnan(bk).any(1) & (base.h_n >= 4).values & (base.a_n >= 4).values
    dates = pd.to_datetime(tab.date).values
    tr = ok & (dates < np.datetime64("2026-07-01"))
    te = ok & (dates >= np.datetime64("2026-07-01"))
    print(f"train {tr.sum()}  test {te.sum()}")
    Xb = base.values
    Xl = np.hstack([base.values, lu.values])
    res = {}
    # regularisation chosen on the training season only: last quarter of it is the validation block
    tr_idx = np.where(tr)[0]
    cut = tr_idx[int(len(tr_idx) * 0.75)]
    fit_part, val_part = tr & (np.arange(len(tr)) < cut), tr & (np.arange(len(tr)) >= cut)
    for name, X in (("before line-ups", Xb), ("with line-ups", Xl)):
        med = np.nanmedian(X[tr], 0)
        Xf = np.where(np.isnan(X), med, X)
        mu, sd = Xf[tr].mean(0), Xf[tr].std(0) + 1e-9
        Z = (Xf - mu) / sd
        scores = {}
        for C in (0.001, 0.003, 0.01, 0.03, 0.1):
            pv = LogisticRegression(max_iter=4000, C=C).fit(Z[fit_part], y[fit_part]).predict_proba(Z[val_part])
            scores[C] = log_loss(y[val_part], pv)
        bestC = min(scores, key=scores.get)
        print(f"{name}: dampening chosen on training season C={bestC}")
        CHOSEN_C[name] = bestC
        clf = LogisticRegression(max_iter=4000, C=bestC).fit(Z[tr], y[tr])
        p = clf.predict_proba(Z[te])
        res[name] = p
        print(f"{name:16s} accuracy {np.mean(p.argmax(1) == y[te]):.2%}   log loss {log_loss(y[te], p):.4f}")
        if name == "with line-ups":
            coefs = dict(zip(list(base.columns) + list(lu.columns), clf.coef_[0] - clf.coef_[2]))
    print(f"{'bookmakers':16s} accuracy {np.mean(bk[te].argmax(1) == y[te]):.2%}   log loss {log_loss(y[te], bk[te]):.4f}")
    # paired difference in log loss with a standard error
    yt = y[te]
    l0 = -np.log(res["before line-ups"][np.arange(len(yt)), yt])
    l1 = -np.log(res["with line-ups"][np.arange(len(yt)), yt])
    d = l0 - l1
    se = d.std() / np.sqrt(len(d))
    print(f"line-up gain in log loss: {d.mean():+.4f} ± {se:.4f} (positive = line-ups help)")
    acc0 = float(np.mean(res["before line-ups"].argmax(1) == yt))
    acc1 = float(np.mean(res["with line-ups"].argmax(1) == yt))
    gate = {"use": bool(d.mean() > se), "gain": float(d.mean()), "se": float(se), "test_matches": int(len(yt)),
            "C": CHOSEN_C.get("with line-ups", 0.05),
            "acc_before": acc0, "acc_with": acc1, "tested": datetime.now().isoformat(timespec="minutes")}
    (HERE / "data" / "lineup_gate.json").write_text(json.dumps(gate, indent=1))
    print("gate:", gate)
    print("line-up factor weights (home-win minus away-win, standardised):")
    for k, v in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        if k in lu.columns:
            print(f"   {k:16s} {v:+.3f}")


class LiveModel:
    """Fitted on every finished match so far; scores today's announced line-ups."""

    def __init__(self, engine):
        matches = load_espn()
        tab, self.state = build_table(matches)
        self.state.refit()  # ratings include the latest results
        tab = link(tab, engine.df)
        base, lu, y, bk = design(engine, tab)
        ok = (tab.n_hist >= 5).values & ~np.isnan(bk).any(1) & (base.h_n >= 4).values & (base.a_n >= 4).values
        self.base_cols, self.lu_cols = list(base.columns), list(lu.columns)
        X = np.hstack([base.values, lu.values])[ok]
        self.med = np.nanmedian(X, 0)
        X = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        gf = HERE / "data" / "lineup_gate.json"
        C = json.loads(gf.read_text()).get("C", 0.05) if gf.exists() else 0.05
        self.clf = LogisticRegression(max_iter=4000, C=C).fit((X - self.mu) / self.sd, y[ok])
        self.n_train = int(ok.sum())

    def predict(self, base_row, home, away):
        """base_row: the engine's feature row for the fixture; home/away: side dicts from the line-up."""
        fh, fa = self.state.feats(home, away)
        v = pair_vector(fh, fa)
        x = np.array([base_row[c] for c in self.base_cols] + [v[c] for c in self.lu_cols], float)
        x = np.where(np.isnan(x), self.med, x)
        p = self.clf.predict_proba(((x - self.mu) / self.sd)[None])[0]
        return p, self.explain(home["name"], fh) + self.explain(away["name"], fa)

    @staticmethod
    def explain(team, f):
        out = []
        if f["_missing"]:
            out.append(f"{team}: regulars missing: {', '.join(f['_missing'])}")
        if f["_gk"]:
            out.append(f"{team}: first-choice keeper {f['_gk']} not starting")
        if f["_off"]:
            out.append(f"{team}: playing out of usual role: {', '.join(f['_off'])}")
        if f["shape_change"]:
            out.append(f"{team}: changed shape to {f['_shape']} (usual {f['_main_shape']}); "
                       f"record with it {f['shape_record']:+.2f} points per game vs their average over {int(f['shape_games'])} games")
        if f["new_faces"] >= 2:
            out.append(f"{team}: {int(f['new_faces'])} starters with under 3 starts for the club")
        if abs(f["xi_vs_usual"]) >= 0.05:
            out.append(f"{team}: this XI rates {'stronger' if f['xi_vs_usual'] > 0 else 'weaker'} than their usual XI "
                       f"({f['xi_vs_usual']:+.2f} goals per game)")
        weak = [nm for r, nm in f["_weak"] if r < -0.05]
        if weak:
            out.append(f"{team}: lowest-rated starters: {', '.join(weak)}")
        return out


if __name__ == "__main__":
    test()
