"""Can the model beat the market? Pre-set rules (fixed before running):

Train 2021-24, test 2024-26 + 2026-27 so far. Bet one unit where model prob exceeds the early
market prob (average early odds, margin removed) by EDGE. Bets are struck at early odds.
  - ROI at average early odds, and at best early odds (MaxH etc.)
  - Closing-line value (CLV): expected return of the bet under the closing price with margin removed
    (Pinnacle closing where available, else average closing). CLV > 0 = market moved our way.
PASS only if ROI > 0 AND CLV > 0 with t > 2. Split: top leagues vs lower leagues.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import engine as E
import model as m

TOP = {"E0", "SP1", "D1", "I1", "F1"}
LOWER = {"E2", "E3", "SC1", "SC2", "SC3", "D2", "I2", "F2", "SP2", "E1"}


def fair(o):
    p = 1 / o
    return p / p.sum(1, keepdims=True)


def main():
    df = m.load()
    X, y, _ = m.build(df)
    X = E.enrich(X, df)
    ok = (X.h_n >= 4) & (X.a_n >= 4) & df.bH.notna() & df.AvgCH.notna() & df.MaxH.notna()
    tr = ok & df.season.isin(["2122", "2223", "2324"])
    te = ok & df.season.isin(["2425", "2526", "2627"])
    med = X[tr].median()
    clf = LogisticRegression(max_iter=3000, C=0.5).fit(X[tr].fillna(med).values, y[tr])
    T = df[te].copy()
    p = clf.predict_proba(X[te].fillna(med).values)
    early = T[["AvgH", "AvgD", "AvgA"]].astype(float).values
    best = T[["MaxH", "MaxD", "MaxA"]].astype(float).values
    pin = T[["PSCH", "PSCD", "PSCA"]].astype(float).values
    avgc = T[["AvgCH", "AvgCD", "AvgCA"]].astype(float).values
    close = np.where(np.isnan(pin).any(1, keepdims=True), avgc, pin)
    pe, pc = fair(early), fair(close)
    yt = y[te]
    print(f"test matches: {len(T)}")
    print(f"log loss  model {(-np.log(p[np.arange(len(yt)), yt])).mean():.4f}  early market {(-np.log(pe[np.arange(len(yt)), yt])).mean():.4f}"
          f"  closing market {(-np.log(pc[np.arange(len(yt)), yt])).mean():.4f}")
    rows = []
    for edge in (0.02, 0.05):
        for name, divs in (("all", None), ("top 5", TOP), ("lower", LOWER)):
            g = np.ones(len(T), bool) if divs is None else T.Div.isin(divs).values
            e = p - pe
            k = e.argmax(1)
            sel = g & (e.max(1) > edge)
            i = np.where(sel)[0]
            kk = k[i]
            won = kk == yt[i]
            roi_avg = np.where(won, early[i, kk] - 1, -1)
            roi_max = np.where(won, best[i, kk] - 1, -1)
            clv = early[i, kk] * pc[i, kk] - 1           # value of the bet at closing fair prices
            t = clv.mean() / (clv.std() / np.sqrt(len(clv))) if len(clv) > 1 else 0
            ok_ = roi_avg.mean() > 0 and clv.mean() > 0 and t > 2
            rows.append([f"{edge:.0%}", name, len(i), f"{roi_avg.mean():+.1%}", f"{roi_max.mean():+.1%}",
                         f"{clv.mean():+.2%}", f"{t:+.1f}", "PASS" if ok_ else "fail"])
    print(pd.DataFrame(rows, columns=["edge", "leagues", "bets", "ROI avg odds", "ROI best odds",
                                      "CLV", "CLV t", "verdict"]).to_string(index=False))


if __name__ == "__main__":
    main()
