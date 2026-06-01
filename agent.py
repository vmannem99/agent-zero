"""Agentic adjustment layer on top of the deterministic predictor.

`agent_adjust()` takes a prediction dict (from `predict.predict_game`) plus the
game metadata, and returns a bounded log-odds nudge based on facts the
deterministic model can't see — injuries, confirmed lineups, weather, late
scratches, bullpen usage last night, Kalshi market moves, etc.

Default implementation is a no-op stub that returns zero adjustment. The LLM
version slots in by replacing the body of `agent_adjust()` while keeping the
return shape stable, so `predict.py` and `bet.py` never need to change.

Return shape (always):
  {
    "delta_logodds": float,    # bounded to ±MAX_DELTA_LOGODDS
    "confidence":    float,    # 0.0–1.0; sizing may gate on this
    "factors":       list,     # [{type, team, direction, weight, note}, ...]
    "summary":       str,
    "source":        str,      # "noop" | "llm" | "cache"
  }

The adjustment is applied in log-odds space (see `apply_delta`) so a +X nudge
at p=0.5 has the expected ~Xpp effect but shrinks naturally at the tails — a
+10pp nudge on a 95% pick is nonsense, a +0.4 log-odds nudge is ~2pp there.
"""
import math

# ~0.40 log-odds  ≈  ±10pp at p=0.5,  ±6pp at p=0.8,  ±2pp at p=0.95.
MAX_DELTA_LOGODDS = 0.40


def _logit(p):
    p = max(1e-9, min(1 - 1e-9, p))
    return math.log(p / (1 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def apply_delta(p, delta_logodds):
    """Convert p → log-odds, add (clamped) delta, convert back."""
    delta = max(-MAX_DELTA_LOGODDS, min(MAX_DELTA_LOGODDS, delta_logodds))
    return _sigmoid(_logit(p) + delta)


def noop_adjustment():
    return {
        "delta_logodds": 0.0,
        "confidence": 0.0,
        "factors": [],
        "summary": "agent disabled (no-op stub)",
        "source": "noop",
    }


def agent_adjust(prediction, game):
    """Return a bounded adjustment to the model's home-win probability.

    `prediction`  dict from predict_game (mu_home, mu_away, p_home_win, …)
    `game`        schedule entry (teams, starter ids, venue, date, …)

    Replace the body of this function when wiring the real agent. Suggested
    structure:
        1. Gather facts via tools (web_search, injury feed, weather, lineups,
           Kalshi market history). Snapshot everything to disk keyed on
           (date, game_pk) so the agent layer is backtestable.
        2. Hand facts + the deterministic prediction to an LLM with a strict
           JSON output schema matching the return shape above.
        3. Cache the LLM response keyed on (date, game_pk, hash(tool_outputs))
           so re-running predict.py doesn't drift.
        4. Clamp delta_logodds in apply_delta() — don't trust the LLM to clamp.
    """
    return noop_adjustment()
