# CBB margin model (baseline)

Predicts college basketball point margin from leakage-safe team ratings, then
backtests walk-forward against closing spreads.

## Status
- Results: `ingest/barttorvik.py` VERIFIED against real data (2026-12-11). Seasons 2022-2027 load
  (30,148 D1 games; non-D1 opponents dropped). `python -m ingest.barttorvik load 2022 ... 2027`
  Recent-absence feature table: `python -m features.absences build 2022 ... 2027` (writes data/absences.csv)
  Roster/transfer prior: `python -m features.transfers build 2022 ... 2027` (data/player_priors.csv, data/rosters.csv)
  (add `--refetch` to refresh the in-progress season). Real-data model MAE: 8.93 points (2024-2027 test games) with daily re-solved ratings, box-score, prior-season, absence and roster features (9.13 base).
- Odds: built and tested only against a FAKE odds API; no live call yet.
- `ingest/odds.py` follows the Odds API v4 docs (endpoint, response shape, 10 credits per region per market).
  It has NOT been run against a live key. Do one small pull first (see below).

## Odds loader (paid Odds API plan needed for history; free plan only for live logging)
    export ODDS_API_KEY=...                       # never put the key in code
    python -m ingest.odds estimate --start 2025-11-03 --end 2026-03-01
    python -m ingest.odds pull --start 2025-12-01 --end 2025-12-03 --max-credits 300   # tiny test first
    python -m ingest.odds pull --start 2024-11-04 --end 2025-04-08 --max-credits 20000 # then a season
    python -m ingest.odds attach       # builds closing_lines + games_lines; writes team_review.csv
    python -m ingest.odds live         # free tier: log today's lines for paper trading
- Re-running never re-pays: every request is logged. `--max-credits` is a hard stop; re-run to resume.
- After `attach`, open data/team_review.csv, fix wrong/unresolved names in data/team_overrides.csv
  (columns: odds_name,canonical), and re-run `attach`.
- Check `line_minutes_before_tip` and `line_n_books` in games_lines: drop stale or thin-book lines before trusting a backtest.

## Run
    pip install -r requirements.txt
    python -m pytest -q tests                # leakage guards, must pass
    python run_baseline.py --synthetic       # pipeline self-test (meaningless for profit)
    python run_baseline.py --db data/warehouse.duckdb   # real data, once ingested
    python run_baseline.py --ablate          # add box-score feature groups one at a time (MAE check)
    python run_totals.py [--ablate]          # full-game totals (over/under) model, MAE vs actual totals

## Local web page (Streamlit, runs only on your computer)
    streamlit run app.py      # opens http://localhost:8501
Tabs: Analyze today's matchups (market spread vs model spread; set ODDS_API_KEY as an env var or in the
Streamlit app's Secrets to fetch live lines, 1 credit per fetch, cached 15 min), Matchup (predict any two teams with today's ratings), Team ratings (rating before each game),
Backtest (walk-forward MAE by season, every prediction). Matchup ratings include all played games,
so use it for upcoming games only; judge past games in the Backtest tab.

## Rules this project follows
1. Features for a game use only games from earlier dates (same-day games do not see each other).
2. Never use a downloaded current-day rating snapshot in a backtest; it contains the future.
3. Judge by out-of-sample ROI and (later) closing line value, with the confidence interval, not by win rate alone.
4. Win rate depends on how soft the market is, not just on the model. On synthetic data a dumb fake market
   produced 59-63% "win rates" for the same model. Do not treat a number like that as proof of anything.
