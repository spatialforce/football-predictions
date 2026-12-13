"""One GitHub Actions run: restore history, update today's predictions and results, publish the page.

Needs env DATA_REPO (private HF dataset with the history), PAGE_REPO (private static HF Space)
and HF_TOKEN (GitHub secret, added by the owner; never printed).
"""
import json, os, shutil, sys
from datetime import datetime
from pathlib import Path

import hfsync
import server
import bolabet

HERE = server.HERE
hfsync.pull(HERE)
(HERE / "data").mkdir(exist_ok=True)
if len(list((HERE / "data").glob("*_2122.csv"))) < 15:  # history not uploaded yet: do nothing rather than train on scraps
    print("history not found in", os.environ.get("DATA_REPO"), "- skipping this run")
    sys.exit(0)

# line-up history missing from the dataset (slow first upload): rebuild it from ESPN, then save it
import espn_fetch
missing = [lg for lg in espn_fetch.LEAGUES if not (HERE / "data" / "espn" / f"{lg}.jsonl").exists()]
if missing:
    print("rebuilding line-up history for", missing)
    espn_fetch.run([2025, 2026])
    hfsync.push(HERE)

day = server.football_day()
marker = HERE / "data" / "daily_done.txt"
first = not marker.exists() or marker.read_text().strip() != day   # first run of the football day: full refresh
base = server.start_day(day, fetch=first)
if first:
    marker.write_text(day)

try:
    server.BOLA = bolabet.snapshot()
    print("bolabet odds:", len(server.BOLA), "matches")
except Exception as ex:
    print("bolabet error:", repr(ex))

server.refresh(base)
ms = server.STATE["matches"]
print(datetime.now().strftime("%H:%M"), "refreshed", len(ms), "matches | line-ups:", sum(1 for x in ms if x.get("lineup")))

# static copy of the page and its data
out = HERE / "site"
shutil.rmtree(out, ignore_errors=True)
(out / "api" / "day").mkdir(parents=True)
shutil.copy(HERE / "index.html", out / "index.html")
(out / "api" / "today.json").write_text(json.dumps(server.STATE))
days = sorted((p.stem[5:] for p in HERE.glob("live_*.json")), key=lambda d: datetime.strptime(d, "%d-%m-%Y"))
(out / "api" / "days.json").write_text(json.dumps(days))
for d in days:
    shutil.copy(HERE / f"live_{d}.json", out / "api" / "day" / f"{d}.json")
L = server.lessons()
(out / "api" / "lessons.json").write_text(json.dumps(L))

# value finder passed its go/no-go rule: open one GitHub issue (GitHub emails the owner), once
F, flag = L["finder"], HERE / "data" / "finder_ready.txt"
if F["ready"] and not flag.exists() and os.environ.get("GITHUB_TOKEN") and os.environ.get("GITHUB_REPOSITORY"):
    import urllib.request
    body = (f"The value finder passed the rule set on 13 Dec 2026.\n\n{F['won']}/{F['bets']} bets won, "
            f"{F['profit']:+.2f} units ({F['roi']*100:+.1f}% per bet), closing edge {F['clv']*100:+.1f}% "
            f"(t {F['clv_t']}) over {F['days']} days.\n\nStart small: flat 1-2% of the bank per bet.")
    req = urllib.request.Request(f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/issues",
                                 data=json.dumps({"title": "Value finder: ready for small real stakes", "body": body}).encode(),
                                 headers={"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
                                          "Accept": "application/vnd.github+json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=30)
        flag.write_text(datetime.now().isoformat())
        print("ready alert sent")
    except Exception as ex:
        print("ready alert failed:", repr(ex))
(out / "README.md").write_text("---\ntitle: Predictions\nemoji: ⚽\ncolorFrom: green\ncolorTo: gray\nsdk: static\npinned: false\n---\n")

from huggingface_hub import HfApi, upload_folder
hfsync.push(HERE)
upload_folder(folder_path=out, repo_id=os.environ["PAGE_REPO"], repo_type="space", commit_message="update")
if first and datetime.now().weekday() == 0:  # weekly: drop old commits so the repos stay small
    api = HfApi()
    for rid, kind in [(os.environ["PAGE_REPO"], "space"), (os.environ["DATA_REPO"], "dataset")]:
        try:
            api.super_squash_history(repo_id=rid, repo_type=kind)
        except Exception as ex:
            print("squash failed:", rid, repr(ex))
print("published")
