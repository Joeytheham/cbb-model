# CBB betting model: notes for Claude

Predicts college basketball point margin from leakage-safe team ratings and backtests it
walk-forward against closing spreads. See README.md for commands.

## Layout
- `ingest/barttorvik.py`: game results. super_sked `COLMAP` verified on real data; `tests/test_barttorvik.py` pins it.
- `ingest/odds.py`: The Odds API v4 loader (historical pull, closing-line selection, join). Not yet run live.
- `ingest/names.py`: maps odds-provider names to results-source names. Fuzzy matches are suggestions only.
- `ingest/warehouse.py`: DuckDB tables. HOME spread convention (-5.5 = home favored). Naive UTC timestamps.
- `features/ratings.py`, `models/baseline.py`, `backtest/walkforward.py`: features, model, evaluation.
  Ratings (since 2026-12-14): off/def/raw_margin/raw_total are re-solved each day by ridge least squares on all
  earlier games of the season (pulled to carry * last season); the old step-by-step margin is `elo_margin`.
- `app.py`: Streamlit explorer (`streamlit run app.py`; deployed on Streamlit Community Cloud from main;
  the logger commits to main, so the app sees new snapshots): today's matchups (click matchup = why panel via models.baseline.explain,
  click books = per-book lines), matchup, team ratings, backtest tabs. Tabs: "Spreads" (today's matchups) and
  "Totals" (same table/clicks for over/unders: market total, model total via models/totals.py explain_total,
  books, movement; own "Fetch live totals" button = 1 credit, totals only). Spreads always shown signed (-9.5, +8.5).
  Caches keep max_entries=1 (memory: the running app sees 6 results refreshes/day; uncapped caches got it throttled 2026-12-19).
  App start does NOT build ratings (stuck on Streamlit Cloud's throttled CPU, 2026-12-19): features/bundle.py builds
  games+feat+states into a gzip pickle; log-lines.yml (each run, before its push) and app-bundle.yml (feature code
  pushes) upload it to release `app-cache`; app downloads it and rebuilds locally only if its key (hash of inputs,
  feature code, pandas/numpy versions; pinned in requirements.txt) differs.
  Why panel starts with a plain-language "Analyst breakdown" (models/narrative.py, one sentence per factor >= 0.3 pts).
- `ingest/live_lines.py`: today's lines (live Odds API call if ODDS_API_KEY in env/Streamlit secrets, else newest
  data/live CSVs + in-memory live fetches), PRE-GAME snapshots only (feed carries in-game lines), consensus home
  spread, line history (open/move columns, movement chart), home/neutral from the unplayed rows of super_sked.
- `backtest/performance.py` + app "Performance history" tab: live record from TRACK_START 2026-12-11 (first game
  Denver at UTSA): winners, CLV (bet = model side at first logged line, vs last pre-game line; counts at tip-off,
  started games scored with season_model), ATS vs last logged pre-game line (CI, ROI, model vs market MAE).
  Older walk-forward backtest in an expander. Results refresh: `python -m ingest.barttorvik refresh` (keeps old file
  if the download looks wrong), run by log-lines.yml on every run (6x/day).
- `features/prior.py`: prior_diff_early (in FEATURES). `features/players.py`: continuity experiment, not used.
- `features/absences.py`: abs_diff (in FEATURES), recent absences from player logs. Per-team table committed as
  data/absences.csv (app can't see the gitignored logs); log-lines.yml runs `python -m features.absences refresh`.
- `features/transfers.py`: rost_old/indiv/new_diff (in FEATURES), roster prior incl. incoming transfers. Committed
  data/player_priors.csv + data/rosters.csv; logger runs `python -m features.transfers refresh`. NEW SEASON: run
  `python -m features.transfers build <year>` locally once (needs the warehouse), else refresh stops with a message.
- `features/boxscore.py`: as-of-date opponent-adjusted tempo + Four Factors ratings from box scores (step 2b).
- `features/conference.py`: conf_early_hf/conf_early_m (in FEATURES): early conference play trims home edge + rating
  gap (conference from super_sked col 2, VERIFIED 2026-12-22; counts use earlier dates only).
- Speed: build_features/build_box_features(return_state=True) + features_from_state/box_features_from_state score
  new games from saved end-of-history ratings (no replay). Tests prove identical output to a full replay.

## Plan
1. Verify the pipeline (tests + synthetic run). DONE 2026-12-11: 10 tests pass.
2. Real results. DONE 2026-12-11: 2022-2027 loaded, 30,148 D1 games. Model MAE 9.13 on real games; no lines yet.
2b. Box-score features. DONE 2026-12-11: MAE 9.13 -> 9.07 (16 tests pass). Re-run `load` to get box columns.
2c. IN PROGRESS: player data (see "Player data" below). DONE: `python -m ingest.player_data fetch|inspect <year>`
caches logs to data/raw/player_games_{year}.json.gz (gitignored; app/logger will need them later). Live download
verified 2026-12-11 from the Claude environment (2027: 37,018 rows, 53 values each); it was blocked only in the
Copilot environment. Columns VERIFIED 2026-12-11 (`PLAYER_COLS` in ingest/player_data.py, `to_frame`; pinned test).
Returning minutes (features/players.py, roster continuity as-of date) TESTED 2026-12-11: no measurable gain -> not used.
Found instead: features/prior.py `prior_diff_early` (last season's final rating, fading over ~10 games). KEPT:
MAE 9.07 -> 9.02 overall; select -0.043 / confirm -0.065 (CIs exclude 0); first-10-game MAE 10.08 -> 9.84.
Recent absences (item 4) KEPT 2026-12-11: abs_diff = minutes-weighted (season availability - presence in last 3
games), home - away. Select -0.014 (CI -0.024..-0.005), confirm -0.010 (CI -0.023..+0.005); all 9 variants tried
helped in both periods. Coef -1.6 pts per 40 missing minutes. Overall test MAE 9.02 -> 9.00 (35 tests pass).
Team-games with < 190 logged minutes (partial logs, ~0.1%) are skipped.
Incoming-transfer production KEPT 2026-12-11 (features/transfers.py): roster (as-of minutes) valued by last
season: old team's final rating, Game Score/40 vs teammates (shrunk), newcomer share. Select -0.056 (CI
-0.083..-0.033), confirm -0.016 (CI -0.048..+0.019); 2024 -0.056, 2025 -0.057, 2026 -0.020, 2027 (718 early
games) +0.016. Mostly first-10-game gains. Test MAE 9.00 -> 8.96 (37 tests pass). player logs 2021 also cached.
Experience TESTED 2026-12-11, NOT USED: minutes-weighted roster class (logs col 50, Fr=1..Sr=4; one class per
player-season, clean), plain and early-fading: every variant |dMAE| < 0.001, CIs include 0 (rost_new/prior cover it).
Last-season weight by games played CHECKED 2026-12-12 (walk-forward 2024-27): dropping prior_diff_early costs
+0.20 MAE in games 0-4, +0.03 in 5-9, ~0 after 10; dropping all last-year team info (carry=0 + no prior) costs
+0.97 / +0.08 / +0.03 / ~0.01. Kept as is. IDEA FOR LATER (user, before next November): use last year only when
BOTH teams return >= 40% of last season's minutes; test vs current with player logs (barttorvik.com was blocked).
Height: getadvstats 2026 retried 2026-12-11 -> "Human Verification" page again (2107 bytes). No historical height source; dropped.
3. LATER. Odds (needs ODDS_API_KEY + paid plan for history; host api.the-odds-api.com): `estimate`, then a tiny `pull` (`--max-credits 300`), then a season; `attach`; review team names.
4. Real backtest: `python run_baseline.py --db data/warehouse.duckdb`. Judge by market MAE, CI, ROI.
5. Live paper trading. LOGGER BUILT 2026-12-11: `.github/workflows/log-lines.yml` runs
   `python -m ingest.odds live` (spreads, 1 free-tier credit) 6x/day into data/live/YYYY-MM-DD.csv;
   `attach` reads those CSVs. 2026-12-12: logger asks for 9 named books incl. PINNACLE (`--bookmakers`),
   verified same cost (1 credit/market). NEXT: sharp-move flag (Pinnacle/LowVig move before rec books).
   SHOOTING FADE FLAG 2026-12-21 (models/baseline.py shooting_piece/shooting_fade, Spreads tab column + toggle):
   the model's efg_diff piece (~-20 pts per 1.0 eFG diff) is not in early lines; line moves 0.52 pts toward it per pt
   (t=6.1) vs 0.20 for the rest of the model (350 logged games Dec 11-19). Spot = |piece| >= 1.5, model edge >= 1 same
   side at the FIRST line, |line| < 25: line moved our way 18-4 (+1.0 pt), ATS 17-9-1 (in-sample). Live record from
   FADE_START 2026-12-21 in the Performance tab. FROZEN 2026-12-23: backtest/fade_log.py, run by log-lines.yml every
   run, appends flagged not-started games to data/fade_plays.csv (full model, first logged line, line_at_flag) and
   never rewrites rows; the tab grades that file (first line / when flagged / close). Dec 21-22 rows are backfilled
   from what the app showed. Prediction code shared via models/predict.py (app + logger). Re-check after ~3 weeks. Needs the repo on GitHub with secret ODDS_API_KEY. Then: daily model
   picks into the `bets` ledger (paper=True) and closing line value tracking.

6. Totals (full-game over/unders). MODEL BUILT 2026-12-11: `python run_totals.py [--ablate]`, models/totals.py.
   raw_total = predicted home + away points from the same ratings; box groups in boxscore.TOTAL_GROUPS
   (box_total, tempo_dev, four-factor sums, tpar_sum). Ablation select 2024-25 / confirm 2026-27: base 13.120/13.740
   -> 12.999/13.520; tempo biggest (-0.083 / -0.138, CIs exclude 0); four_factors_sum and tpar_sum noise-sized.
   Test MAE 13.19 (season-average hindsight 14.86). No historical totals lines: accuracy only.
   Logger now pulls spreads,totals (2 credits/run, ~372/month of 500 free); app live fetch still spreads-only.
   compute_closing already builds closing_total. NEXT: totals prior (last season's tempo/total, early games),
   then totals picks + CLV in performance.py once a few weeks of logged totals exist.
   APP 2026-12-11: Totals tab (see Layout). Fixed predict_games date unit (a date after the last result
   crashed the absences/transfers merges in both tabs). 42 tests pass.

7. Re-solved ratings DONE 2026-12-14 (from the weekly miss review: early-season ratings too compressed).
   Daily re-solve + elo_margin feature: select -0.029 (CI -0.051..-0.008), confirm -0.064 (CI -0.093..-0.036);
   better in all 4 seasons (2024 -0.026, 2025 -0.031, 2026 -0.054, 2027 -0.120). Test MAE 8.96 -> 8.93.
   Totals MAE unchanged within noise (13.199 -> 13.207). Big favorites still beat the model in Nov-Dec
   (~2.4 pts in 2027); curve terms, Nov-Dec interactions, rolling corrections, carry/k0 changes all TESTED,
   none helped (see project memory).
   Roster fade TESTED 2026-12-22, NOT USED (live: bets where the roster/last-season piece pointed toward the bet went
   78-113 Dec 11-21). Walk-forward dMAE select/confirm: rost_* faded by exp(-n/T) T=6/10/15/25 +0.015/+0.002,
   +0.007/+0.005, +0.001/+0.005, -0.002/+0.004; learned late term (rost_diff*min(n,30)/30) -0.006/-0.001 (games 20+
   -0.015); prior tau 4/6 +0.002/+0.005, +0.001/+0.001; no roster +0.037/+0.001 (games 5-9 +0.072). No variant moves
   logged ATS (195-233..202-226 vs 199-229). Roster info is not stale; the market likely over-prices it already.
   Early conference play KEPT 2026-12-22 (features/conference.py): first conference meetings over-rated the home team
   0.55-0.86 pts every season 2024-26 and overstated gaps. early = conf_game*exp(-k/6), k = mean earlier conf games;
   features early*home_flag, early*raw_margin. dMAE select -0.0088 (CI -0.020..+0.002), confirm -0.0086 (CI
   -0.024..+0.006), all 4 seasons better, early-conf games -0.043. Weaker variants: T=3 -0.006/-0.005, home-only,
   all-conf-games, flag-only ~0. Test vs logged lines once January conference games are logged. NOTE: `features.transfers build` now takes priors from solved ratings
   (committed rosters/player_priors were built from the old ones; untested difference).

## Box scores (used since 2026-12-11, step 2b)
super_sked col 50 is a Python-literal list: [date, minutes, team1, team2, then team1 FGM, FGA, 3PM, 3PA,
FTM, FTA, OREB, DREB, REB, AST, STL, BLK, TO, PF, PTS (idx 4-18), then team2 same 15 stats (idx 19-33),
possessions (idx 34), ...]. team1 = away (col 8). Checked: 2*FGM+3PM+FTM == PTS == score for 99.8% of D1
games 2022-2026 (drop the ~0.2% that don't). Unplayed games have no box score.
Step 2b DONE 2026-12-11: `parse_box` adds a_*/h_* stats + poss/minutes columns to `games` (NaN when the
check fails; the game result is kept). Was planned: as-of-date (earlier dates only) opponent-adjusted
tempo, per-possession efficiency and Four Factors (eFG%, TO%, ORB%, FT rate, 3PA rate) for offense and
defense. Add features one group at a time; keep a group only if out-of-sample MAE improves.
Ablation (`python run_baseline.py --ablate`, select 2024-25 / confirm 2026-27): base MAE 9.069/9.240 ->
9.015/9.158 with tempo, four_factors, tpar kept; eff dropped. Full test MAE 9.13 -> 9.07. Tempo gain is noise-sized.
Height/experience: not in this file; would need a per-season historical source (unverified).

## Player data (found 2026-12-11, not yet used; barttorvik.com now allowed in this environment)
- `https://barttorvik.com/{year}_all_advgames.json.gz`: static gzip JSON, a list with ONE ROW PER PLAYER PER GAME.
  Exists for 2022-2027 (2027 = 37,018 rows on 2026-12-11, ~4 MB; 2026 ~11 MB). Row is a list of 53 values,
  NO HEADER. VERIFIED (2026 + 2027 vs box scores, see ingest/player_data.py docstring): 0 date, 5 opponent,
  8 minutes, 23/24 2PM/2PA, 25/26 3PM/3PA, 27/28 FTM/FTA, 33 PTS, 34 OREB, 35 DREB, 36 AST, 37 TOV, 38 STL,
  39 BLK, 42 PF (34/35/37 player-credited only; box adds team reb/TO), 46 venue H/A/N, 47 team (our names),
  48 player name, 50 class, 51 player id (stable across seasons), 52 season. Everything else UNVERIFIED.
  2026->2027: 2,887 players in both seasons, 52.5% of them changed team (transfers).
- `https://barttorvik.com/getadvstats.php?year={year}&csv=1`: player season stats, 78 cols, no header, incl.
  height ("6-7"), class, position, hometown, birth date, player id. 2027 downloaded fine (5,091 players);
  2022 and 2026 returned a "Human Verification" page (bot check). Do not hammer it; prefer deriving from game logs.
  The current-season file is a live snapshot: NEVER use it in a backtest. Prior-season finals are fine as priors.
- Plan for step 2c, one group at a time with `--ablate`-style out-of-sample MAE checks:
  1. Download game logs once per season into data/raw/ (cache, like super_sked). 2. Pin down column meanings.
  3. Returning minutes/production from the prior season (fixes early-season MAE: 9.72 in 2026-27 vs ~9.0).
  4. Recent absences: top-minutes players missing the team's last games (as-of earlier dates only).
  5. Maybe roster height/experience. Keep a group only if out-of-sample MAE improves.

## Rules (do not break)
- Features use only games from EARLIER dates. Same-day games never see each other. `tests/test_leakage.py` must pass.
- Never backtest with a current-day rating snapshot; it contains the future.
- Never guess raw column positions. Inspect the real file first.
- The API key comes only from the `ODDS_API_KEY` env var, never from code. Respect `--max-credits`.
- Synthetic results mean nothing for profit. Never present a win rate without its CI and the market's MAE.
- Keep fake data in `data/synthetic.duckdb`, separate from `data/warehouse.duckdb`.

## Keep usage low (user is on a $20/mo Claude budget)
- Read CLAUDE.md and README.md first; do not re-explore the whole project each session.
- Do not spawn subagents. Do not dump large files or full CSVs; use head/grep/small pandas summaries.
- One step of the plan per session. Update this file's Plan section when a step is done.
- Never enable or suggest anything that costs extra money without asking.
