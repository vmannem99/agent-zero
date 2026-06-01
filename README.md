# agent-zero

MLB game predictor + Kalshi bettor. The model projects each team's expected
runs from starter ERA, bullpen ERA, batter-vs-pitcher OPS (blended with season
OPS), and park factors; turns that into win probabilities and totals; then
compares to live Kalshi prices and sizes bets by the **run edge** (how many
more runs the model expects a side to win by than the market implies).

## Setup

```bash
source .venv/bin/activate
cp .env.example .env    # fill in KALSHI_*_KEY_ID and *_PRIVATE_KEY_PATH
```

`KALSHI_ENVIRONMENT` is `demo` or `prod`. Run all scripts from the repo root
(they add `src/clients` to `sys.path` themselves).

## Command reference

| Command | What it does |
|---|---|
| `python predict.py [date] [--log] [--no-agent]` | Print the slate: per-game scores, win %, Kalshi %, run edge, and recommended plays |
| `python bet.py [date] [--live] …` | Place (or dry-run) Kalshi orders from the slate's value picks |
| `python backtest.py [--start D --end D] [--margin] [--fit-calibration]` | Replay past games; score calibration / accuracy / margins; fit the calibrator |
| `python review.py <date> [--from-log] [--plays]` | Review one past day: predictions vs. actual results |
| `python get_balance.py` | Print current Kalshi balance |

`date` is `YYYY-MM-DD` and defaults to today where optional.

---

## predict.py — daily slate

```bash
python predict.py                 # today
python predict.py 2026-05-30      # a specific date
python predict.py --log           # also write logs/predict-<date>.json
python predict.py --no-agent      # skip the (currently no-op) agent layer
```

Each game prints a mini report — rounded score, exact expected runs, model %
and Kalshi % per team, the projected winner and total, the model-vs-Kalshi run
diff, and the run-edge bet recommendation. A `RECOMMENDED PLAYS` block at the
bottom sizes plays by run edge against your bankroll.

`--log` saves the full prediction (runs, scores, probabilities, Kalshi prices,
run edge, recommended units) to `logs/predict-<date>.json` for later review.

## bet.py — place orders

Dry-run by default; pass `--live` to actually submit. In `prod`, `--live`
requires typing `PROD` at a prompt.

```bash
python bet.py                              # today, DRY-RUN
python bet.py 2026-05-30                   # specific date, DRY-RUN
python bet.py 2026-05-30 --live            # place orders
python bet.py --live --bet-size 1 --max-spend 10 --min-edge 1.5
```

| Flag | Default | Meaning |
|---|---|---|
| `--live` | off | Submit real orders (otherwise dry-run) |
| `--min-edge` | `1.0` | Minimum **run edge** (projected − market-implied run margin) to bet |
| `--bet-size` | — | Flat $ per bet (otherwise bankroll-derived unit sizing) |
| `--max-spend` | — | Cap total $ spent |
| `--min-ask` / `--max-ask` | `5` / `90` | Skip picks with ask outside this cent range |
| `--buffer-cents` | `2` | On `--live`, re-fetch ask and limit at `min(fresh_ask + buffer, breakeven − 1)` |

Orders are idempotent: `client_order_id` is deterministic per
`(date, ticker, limit, contracts)`, so re-running with the same picks/prices is
deduped by Kalshi.

## backtest.py — evaluate the model

Replays finished games in a date range and scores the model. Defaults to the
last 31 days through yesterday.

```bash
python backtest.py                                   # last 31 days
python backtest.py --start 2025-07-01 --end 2025-08-31
python backtest.py --start 2025-07-01 --end 2025-08-31 --margin
python backtest.py --start 2025-04-01 --end 2025-06-30 --fit-calibration
```

- Always prints Brier, log-loss, and accuracy (raw vs. calibrated vs. baseline)
  plus a reliability table.
- `--margin` adds a table binning games by win prob and comparing the
  **implied** run margin to the **actual** average run margin (plus the
  projected-vs-actual margin correlation).
- `--fit-calibration` fits Platt scaling on these games and writes
  `calibration.json`, which `predict.py` then applies automatically. **Fit and
  evaluate on disjoint date ranges** to avoid overfitting.

## review.py — review one day

```bash
python review.py 2025-08-01              # recompute predictions vs. actuals
python review.py 2025-08-01 --from-log   # score LOGGED predictions + bets (P&L)
python review.py 2025-08-01 --plays      # just the play list from the log
```

- **(default)** recomputes each game's prediction and tables it against the
  final score, with model accuracy and a bet record. NOTE: recompute uses
  *as-of-now* season stats (mildly leaky for old dates).
- **`--from-log`** reads `logs/predict-<date>.json` (the snapshot you actually
  logged, no leak), scores the model + your logged bets, and reports P&L in
  units (1u = $1 nominal).
- **`--plays`** lists just the recommended plays from the log: game, team to
  pick, and units.

Requires that day's log to exist (`predict.py <date> --log`) for the log modes.

---

## How the model works

For each game (see `predict.py`):

1. **Lineup** = top 9 batters by batting-order appearances over the last 14 days.
2. **Bullpen** = top 3 relievers (non-starter appearances) over the last 14 days.
3. **Starter IP** = season IP / GS (league fallback 5.3).
4. **Hitting**: each batter's OPS vs. the pitcher = career BvP OPS shrunk toward
   their season OPS by `BVP_PRIOR_AB` (=20) at-bats; the lineup OPS is the mean
   across the 9.
5. **Runs**: `runs_vs_SP = (SP_ERA/9) · SP_IP · (lineup_OPS_vs_SP / 0.715)`;
   same shape for the pen with `BP_IP = 9 − SP_IP`. Then scaled by the home
   stadium's **park factor**.
6. **Win prob** via `Skellam(μ_home, μ_away)`, conditioned on a decided game
   (tie mass split, not dumped on the away side). **Totals** via
   `Poisson(μ_home + μ_away)` at lines 7.5 / 8.5 / 9.5 / 10.5.
7. **Calibration**: if `calibration.json` exists, the win prob is Platt-scaled
   before use (fit it with `backtest.py --fit-calibration`).

### Betting logic (run edge)

For a side, `run_edge = our projected run margin − the margin the de-vigged
Kalshi price implies` (both at the game's projected total). You bet the side
your model favors by more runs than the market. Unit sizing (`RUN_EDGE_LADDER`
in `predict.py`):

| run edge | units |
|---|---|
| ≥ 2.5 | 4u |
| ≥ 2.0 | 3u |
| ≥ 1.5 | 2u |
| ≥ 1.0 | 1u (minimum to bet) |

Key tunable constants live at the top of `predict.py`: `BVP_PRIOR_AB`,
`PARK_FACTORS`, `RUN_EDGE_LADDER` / `MIN_RUN_EDGE`, and the `LEAGUE_*`
fallbacks. `review.py` has its own scorecard knobs (`BET_THRESHOLD`,
`NO_BET_TEAMS`) used in recompute mode.

## Every morning

A repeatable daily routine: review yesterday's results, predict + log today,
then pull today's plays.

```bash
# 1. Review yesterday's P&L from the log (needs yesterday's --log run)
python review.py $(date -v-1d +%F) --from-log

# 2. Run and log today's predictions
python predict.py --log

# 3. Get today's plays (game, pick, units)
python review.py $(date +%F) --plays
```

`$(date -v-1d +%F)` is yesterday and `$(date +%F)` is today on macOS (use
`date -d yesterday +%F` / `date +%F` on Linux), or just type the dates. Step 1
only works if you ran `predict.py --log` yesterday — the morning routine keeps
that going day to day. To actually place the plays from step 3, run
`python bet.py` (dry-run) and add `--live` when ready.

`morning.sh` runs all three steps and tees the output to
`logs/morning-<date>.log`.

### Schedule it (run every morning at 9 AM PT)

Run it on a small always-on VM (the laptop need not be awake). One-time setup:

```bash
# On the VM, as the user that owns the repo:
sudo timedatectl set-timezone America/Los_Angeles   # so 9AM cron = 9AM PT, DST-aware
crontab -e
```

Add this line (adjust the path), then save:

```cron
0 9 * * * /home/USER/agent-zero/morning.sh >> /home/USER/agent-zero/logs/cron.log 2>&1
```

Requirements on the VM: the repo cloned, `.venv` created with deps installed,
and `.env` + the `.pem` key present (same as local setup). The job is
read-only (review + predict + plays) — it does **not** place bets. To see the
output each morning, either `cat logs/morning-<date>.log`, or pipe the script's
output to email / a Slack or Discord webhook.

Notes:
- 9 AM PT is early — some games' probable starters may not be posted yet, and
  those games are skipped (no prediction). Consider a later time if you want
  fuller slates.
- On macOS instead of a VM, use `launchd` (a `StartCalendarInterval` plist) or
  `crontab -e`, but the Mac must be awake and on at 9 AM.

## Conventions

- No tests/linter/CI — validate edits by running `predict.py` on a recent date.
- MLB Stats API responses are memoized in-process only (per run).
- `.pem` files and `.env` are gitignored — never commit credentials.
- `KALSHI_TEAM_CODE` in `predict.py` maps MLB team IDs to Kalshi ticker codes.
