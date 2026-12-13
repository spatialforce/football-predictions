# Football predictions

Every 15 minutes a GitHub Actions run restores the history from a private Hugging Face dataset,
updates the day's predictions (line-ups, current odds, live scores, results), and publishes the
page to a private Hugging Face static Space. The model retrains once a day on all past matches.

- `server.py`: the predictions engine and, on a laptop, a live page at http://localhost:8765
- `run_once.py`: one scheduled run (GitHub Actions)
- `hfsync.py`: saves and restores the history
- `engine.py`, `model.py`, `lineup.py`: the models
- `espn_fetch.py`, `bolabet.py`: data collectors
