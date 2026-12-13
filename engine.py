"""Prediction engine: bookmaker prior + correction from form, luck and head-to-head,
then a line-up adjustment once team sheets are out.

Backtest 2024-26 (16.6k matches): 51.0% correct vs bookmakers 50.9%;
70%+ confident picks 78% correct, 90%+ picks 88% (43 matches).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import model as m

GPS = 0.31          # goals per shot on target, league-wide average
LINEUP_K = 0.08     # log-odds per missing regular starter: an estimate, not yet calibrated


def enrich(X, df):
    X = X.copy()
    for c in "HDA":
        X["mk_" + c] = np.log(df["b" + c].clip(0.01).values)
    X["h_luck"] = (X.h_gf - GPS * X.h_sotf) - (X.h_ga - GPS * X.h_sota)
    X["a_luck"] = (X.a_gf - GPS * X.a_sotf) - (X.a_ga - GPS * X.a_sota)
    return X


class Engine:
    def __init__(self):
        df = m.load()
        X, y, self.state = m.build(df)
        X = enrich(X, df)
        ok = (X.h_n >= 4) & (X.a_n >= 4) & df.bH.notna()
        self.df, self.X, self.y = df, X, y  # kept for the line-up model
        self.med = X[ok].median()
        self.cols = list(X.columns)
        self.clf = LogisticRegression(max_iter=3000, C=0.5).fit(X[ok].fillna(self.med).values, y[ok])

    def predict(self, fx):
        """fx: fixtures rows with Div, HomeTeam, AwayTeam, AvgH/D/A."""
        F = pd.DataFrame([self.state.feats(r.Div, r.HomeTeam, r.AwayTeam) for r in fx.itertuples()],
                         columns=m.COLS, index=fx.index)
        o = 1 / fx[["AvgH", "AvgD", "AvgA"]].astype(float).values
        b = o / o.sum(1, keepdims=True)
        bk = pd.DataFrame(b, columns=["bH", "bD", "bA"], index=fx.index)
        F = enrich(F, bk)
        p = self.clf.predict_proba(F[self.cols].fillna(self.med).values)
        return p, b, F


def lineup_adjust(p, miss_h, miss_a):
    """Shift home/away strength by missing regular starters; draw is the reference."""
    lh, la = np.log(p[0] / p[1]), np.log(p[2] / p[1])
    d = LINEUP_K * (miss_a - miss_h)
    lh, la = lh + d, la - d
    e = np.exp([lh, 0.0, la])
    return e / e.sum()
