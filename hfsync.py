"""Keep the history on a private Hugging Face dataset, so a Space restart loses nothing.

Only active when DATA_REPO is set (on the Space). The token comes from the HF_TOKEN
secret that the owner adds in GitHub; it is never written anywhere here.
"""
import os, threading, time
from pathlib import Path

REPO = os.environ.get("DATA_REPO")
KEEP = ["live_*.json", "data/*.csv", "data/daily_done.txt", "data/bolabet/*", "data/espn/*", "data/lineup_gate.json", "data/finder_ready.txt"]


def pull(here: Path):
    if not REPO:
        return
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(repo_id=REPO, repo_type="dataset", local_dir=here)
        print("history restored from", REPO)
    except Exception as ex:
        print("history restore failed:", repr(ex))


def push(here: Path):
    from huggingface_hub import upload_folder
    upload_folder(folder_path=here, repo_id=REPO, repo_type="dataset", allow_patterns=KEEP,
                  commit_message="sync")


def start(here: Path, every=900):
    if not REPO:
        return
    def loop():
        while True:
            time.sleep(every)
            try:
                push(here)
            except Exception as ex:
                print("history save failed:", repr(ex))
    threading.Thread(target=loop, daemon=True).start()
