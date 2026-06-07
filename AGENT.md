# agent-zero

MLB game predictor + Kalshi auto-bettor. The model projects each team's
expected runs from starter ERA, bullpen ERA, batter-vs-pitcher OPS (blended
with season OPS), and park factors; converts that to win probabilities and
totals; then compares to live Kalshi prices and sizes bets by the **run edge**.

User-facing run instructions live in `README.md`. This file is the
architecture / dev reference.

## Layout

```
predict.py            slate predictor; model, Kalshi comparison, run-edge plays, --log
bet.py                takes value picks from predict.py and places orders
backtest.py           replay past slates; calibration/accuracy/margin; --fit-calibration
review.py             review one past day (recompute, --from-log, --plays)
calibration.py        Platt-scaling fit/load/apply; reads/writes calibration.json
agent.py              optional bounded log-odds adjustment layer (currently a no-op stub)
get_balance.py        prints current Kalshi balance
logs/                 predict.py --log writes predict-<date>.json here
src/clients/
  mlb_client.py       thin wrapper around statsapi.mlb.com (in-process cache)
  savant_client.py    Baseball Savant expected-stats (xwOBA luck factors); CSV + cache
  kalshi_client.py    Kalshi REST client; RSA-PSS signed requests
src/data/
  park_factors.json   standalone data file; NOT used — the model uses the
                      PARK_FACTORS dict in predict.py
data/mlb.db           local sqlite cache (unused by current scripts)
*.pem                 Kalshi API private keys (gitignored)
```

`predict.py` and the other scripts add `src/clients` to `sys.path` themselves —
run them from the repo root.

## Setup

```
source .venv/bin/activate
cp .env.example .env   # then fill in KALSHI_*_KEY_ID and *_PRIVATE_KEY_PATH
```

`KALSHI_ENVIRONMENT` is `demo` or `prod`. Per-env credentials use the
`KALSHI_DEMO_*` / `KALSHI_PROD_*` prefix (legacy un-prefixed vars still work as
a fallback).

## Running

See `README.md` for the full flag-by-flag reference. Quick version:

```
python predict.py [date] [--log] [--no-agent]
python bet.py [date] [--live] [--min-edge R] [--bet-size $] [--max-spend $]
python backtest.py [--start D --end D] [--margin] [--fit-calibration]
python review.py <date> [--from-log] [--plays]
python get_balance.py
```

`bet.py` is dry-run by default. In `prod`, `--live` requires typing `PROD` at
an interactive prompt.

## Model (predict.py)

For each game on the slate:

1. Predict lineup = top 9 batters by recent batting-order appearances (last 14 days).
2. Predict bullpen = top 3 relievers (non-starter appearances) over the last 14 days.
3. Starter expected IP = season IP / GS (league fallback 5.3).
4. Hitting: each batter's OPS vs. a pitcher = career BvP OPS shrunk toward the
   batter's season OPS by `BVP_PRIOR_AB` (=20) at-bats; lineup OPS = the mean
   across the 9. Falls back to league OPS when a batter has neither. The OPS
   *baseline* (not the BvP sample) is scaled by the batter's **Statcast luck
   factor** `est_woba/woba` (#4, clamped, `STATCAST_BATTER_WEIGHT`).
5. **Pitcher rate (`SP_RATE`/`BP_RATE`)** is not raw ERA (#2). It's a FIP/ERA
   blend (`FIP_WEIGHT`) — FIP = `(13·HR + 3·(BB+HBP) − 2·K)/IP + FIP_CONSTANT`,
   less luck-driven than ERA — and for *starters* that season number is then
   blended toward the same metric over their last `RECENT_FORM_STARTS` starts
   (`RECENT_FORM_WEIGHT`, recent form, computed point-in-time from the game log).
   The bullpen uses season only. The rate is then scaled by the pitcher's
   Statcast `est_woba/woba`-allowed factor (#4, `STATCAST_PITCHER_WEIGHT`).
6. `runs_vs_SP = (SP_RATE / 9) * SP_IP * (lineup_OPS_vs_SP / 0.715)`; same shape
   for the pen with `BP_IP = 9 - SP_IP`. `μ_team` is then scaled by the home
   stadium's **park factor** (`PARK_FACTORS`, keyed by home team id).
7. Win prob via `Skellam(μ_home, μ_away)` **conditioned on a decided game**
   (tie mass is split via `P(home)/(P(home)+P(away))`, not dumped on the away
   side); totals via `Poisson(μ_home + μ_away)` at lines 7.5/8.5/9.5/10.5.
8. If `calibration.json` exists, the raw win prob is Platt-scaled before use
   (`calibration.apply`), then the agent layer may nudge it.

Top-of-file constants: `LEAGUE_*` fallbacks, `BVP_PRIOR_AB`, `PARK_FACTORS`,
`RUN_EDGE_LADDER` / `MIN_RUN_EDGE`, the **pitcher-talent** knobs (`FIP_CONSTANT`,
`FIP_WEIGHT`, `RECENT_FORM_STARTS`, `RECENT_FORM_WEIGHT`, `MIN_RECENT_IP`) and the
**Statcast** weights (`STATCAST_BATTER_WEIGHT`, `STATCAST_PITCHER_WEIGHT`) — set
any weight to 0 to ablate that signal. Conversion helpers `devig`,
`implied_margin`, and `run_edge` turn Kalshi prices into implied run margins.

## Calibration (calibration.py / backtest.py)

Backtests showed the raw model is overconfident. `backtest.py --fit-calibration`
fits Platt scaling (`logit(p_cal) = A·logit(p_raw) + B`) on a date range and
writes `calibration.json`; `predict.py` loads and applies it automatically
(identity if the file is absent). Fit and evaluate on **disjoint** ranges.

## Betting (bet.py)

- Edge is measured in **runs**: `run_edge(side)` = our projected run margin for
  that side minus the margin the de-vigged Kalshi price implies (both at the
  game's projected total). You bet the side the model favors by more runs than
  the market prices.
- Sizing is bankroll-derived by default: `unit_size = bankroll / total_units`
  across qualifying picks; each pick gets `_units_for_run_edge(edge) * unit_size`
  via `RUN_EDGE_LADDER` (≥2.5→4u, ≥2.0→3u, ≥1.5→2u, ≥1.0→1u). Pass `--bet-size`
  for flat $-per-pick.
- Picks below `--min-edge` (default `MIN_RUN_EDGE` = 1.0 runs) or with ask
  outside `[--min-ask, --max-ask]` (default 5–90¢) are dropped.
- `client_order_id` is deterministic per `(date, ticker, limit, contracts)`, so
  re-runs are idempotent — Kalshi dedupes.
- `--buffer-cents` (default 2) re-fetches the ask just before each live order and
  limits at `min(fresh_ask + buffer, breakeven − 1)` so you never pay past edge.

## Logging & review

- `predict.py --log` writes `logs/predict-<date>.json` (game_pk, teams, runs,
  scores, probabilities, Kalshi asks, run edge, recommended units).
- `review.py <date>` recomputes predictions vs. final scores (uses as-of-now
  season stats — mildly leaky for old dates).
- `review.py <date> --from-log` scores the logged snapshot + bets with P&L in
  units; `--plays` lists just the logged plays. These need that day's log.
- NOTE: `review.py`'s recompute mode flags bets by its own rule
  (`BET_THRESHOLD` = 1.5 projected-margin runs, excluding `NO_BET_TEAMS`),
  which differs from the run-edge sizing in predict/bet and the log.

## Conventions

- No tests, no linter, no CI. Edits are validated by running `predict.py`
  against a recent date and eyeballing the output.
- MLB Stats API responses are memoized in-process only — fine for one slate,
  don't expect a warm cache across runs.
- `.pem` files and `.env` are gitignored. Never commit credentials.
- `KALSHI_TEAM_CODE` in `predict.py` maps MLB Stats API team IDs to Kalshi's
  `KXMLBGAME` ticker codes — update it if Kalshi changes a code.
