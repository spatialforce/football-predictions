"""Score saved predictions against results. Usage: python check.py 12/12/2026
Re-downloads this season's files first (results appear a day or so after games)."""
import subprocess, sys
from pathlib import Path

import pandas as pd

date = sys.argv[1]
here = Path(__file__).parent
pred = pd.read_csv(here / f"predictions_{date.replace('/', '-')}.csv")
res = []
for d in pred.Div.unique():
    f = here / "data" / f"{d}_2627.csv"
    subprocess.run(["curl", "-sL", "-A", "Mozilla/5.0", "-o", str(f),
                    f"https://www.football-data.co.uk/mmz4281/2627/{d}.csv"])
    x = pd.read_csv(f, encoding="utf-8-sig")
    res.append(x[x.Date == date][["HomeTeam", "AwayTeam", "FTHG", "FTAG"]])
res = pd.concat(res)
m = pred.merge(res, on=["HomeTeam", "AwayTeam"])
m["result"] = ["H" if h > a else "D" if h == a else "A" for h, a in zip(m.FTHG, m.FTAG)]
conf = m[["pH", "pD", "pA"]].max(axis=1)
print(f"results found for {len(m)} of {len(pred)} matches")
print(f"model correct     : {(m.pick == m.result).sum()} / {len(m)}  ({(m.pick == m.result).mean():.0%})")
print(f"bookmakers correct: {(m.book_pick == m.result).sum()} / {len(m)}  ({(m.book_pick == m.result).mean():.0%})")
for t in (0.6, 0.7):
    s = m[conf >= t]
    print(f"model >= {t:.0%} sure : {(s.pick == s.result).sum()} / {len(s)}")
