"""A portfolio check-up: six plain-English checks, each green / amber / red, now and after the plan.

The thresholds are rules of thumb for a long-only retail portfolio, not
hard limits. They are listed in ``THRESHOLDS`` so they are easy to change.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import analytics as an
from .config import label_for
from .formatting import fmt_pct

GOOD, OK, BAD = "good", "ok", "bad"
POINTS = {GOOD: 2, OK: 1, BAD: 0}

# name -> (good if at or better than, ok if at or better than, higher_is_better)
THRESHOLDS = {
    "Biggest holding": (0.25, 0.40, False),  # share of money in the largest position
    "Biggest risk": (0.35, 0.50, False),  # share of portfolio swings from one holding
    "Return for risk": (0.50, 0.20, True),  # expected Sharpe ratio
    "Bad-day loss": (0.020, 0.030, False),  # average loss on the worst 5% of days
    "Diversification": (1.40, 1.15, True),  # weighted volatility / portfolio volatility
    "Earning their keep": (0.0, 0.10, False),  # share of money expected to trail the risk-free rate
}


@dataclass
class Check:
    name: str
    now: float
    after: float
    status_now: str
    status_after: str
    text: str  # one sentence comparing now with after


def grade(name: str, value: float) -> str:
    good, ok, higher = THRESHOLDS[name]
    if higher:
        return GOOD if value >= good else OK if value >= ok else BAD
    return GOOD if value <= good + 1e-12 else OK if value <= ok else BAD


def score(checks: list[Check], which: str = "now") -> int:
    """0–100: two points per green check, one per amber."""
    pts = sum(POINTS[c.status_now if which == "now" else c.status_after] for c in checks)
    return round(100 * pts / (2 * len(checks))) if checks else 0


def run_checks(weights_now: pd.Series, weights_after: pd.Series, mu: pd.Series, cov_annual: pd.DataFrame,
               returns: pd.DataFrame, rf: float) -> list[Check]:
    tickers = list(mu.index)
    w0 = weights_now.reindex(tickers).fillna(0).to_numpy()
    w1 = weights_after.reindex(tickers).fillna(0).to_numpy()

    def top(w):
        i = int(np.argmax(w))
        return float(w[i]), label_for(tickers[i])

    def risk_top(w):
        rc = an.risk_contributions(w, cov_annual).reindex(tickers).to_numpy()
        i = int(np.argmax(rc))
        return float(rc[i]), label_for(tickers[i])

    def trailing(w):
        return float(w[(mu < rf).to_numpy()].sum())

    out = []

    def add(name, v0, v1, text):
        out.append(Check(name, v0, v1, grade(name, v0), grade(name, v1), text))

    (b0, n0), (b1, n1) = top(w0), top(w1)
    add("Biggest holding", b0, b1,
        f"{n0} is {fmt_pct(b0, 0)} of your money now"
        + (f"; after the plan the biggest is {n1} at {fmt_pct(b1, 0)}." if (n1, round(b1, 2)) != (n0, round(b0, 2))
           else ", and the plan keeps it there."))
    (r0, m0), (r1, m1) = risk_top(w0), risk_top(w1)
    add("Biggest risk", r0, r1,
        f"{fmt_pct(r0, 0)} of your portfolio's swings come from {m0}; after the plan, at most "
        f"{fmt_pct(r1, 0)} come from any one holding ({m1}).")
    s0, s1 = (an.sharpe_ratio(w, mu, cov_annual, rf) for w in (w0, w1))
    add("Return for risk", s0, s1,
        f"Expected return above the {fmt_pct(rf)} safe rate per unit of risk (Sharpe ratio) goes from "
        f"{s0:.2f} to {s1:.2f}. Above {THRESHOLDS['Return for risk'][0]:.1f} is good.")
    c0, c1 = (an.historical_cvar(w, returns) for w in (w0, w1))
    add("Bad-day loss", c0, c1,
        f"On the worst 1 in 20 days you'd have lost {fmt_pct(c0, 1)} on average; with the plan, {fmt_pct(c1, 1)}.")
    d0, d1 = (an.diversification_ratio(w, cov_annual) for w in (w0, w1))
    add("Diversification", d0, d1,
        f"How much your holdings' swings cancel out: {d0:.2f}× → {d1:.2f}× (1× means they all move together).")
    t0, t1 = trailing(w0), trailing(w1)
    add("Earning their keep", t0, t1,
        (f"{fmt_pct(t0, 0)} of your money is in holdings not expected to beat the {fmt_pct(rf)} safe rate; "
         f"after the plan, {fmt_pct(t1, 0)}.") if t0 or t1 else
        f"Every holding is expected to beat the {fmt_pct(rf)} safe rate.")
    return out
