"""Excel workbook of the whole analysis: plan, trades, reasons, risk, strategies and backtest.

One sheet per topic, with readable headers, percent and money formats, frozen header rows
and filters, so the numbers can be checked, sorted or reused in a spreadsheet.
"""

from __future__ import annotations

from io import BytesIO

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from .config import STRATEGIES, label_for

STAT_NAMES = {
    "cagr": "Return (yearly)", "volatility": "Volatility", "sharpe": "Sharpe", "sortino": "Sortino",
    "max_drawdown": "Max drawdown", "calmar": "Calmar", "var_95": "VaR 95% (daily)",
    "cvar_95": "CVaR 95% (daily)", "beta": "Beta", "expected_return": "Expected return",
    "exp_volatility": "Expected volatility", "exp_sharpe": "Expected Sharpe",
}
# Columns shown as percentages; everything else numeric gets money or plain number formats.
PERCENT = {
    "Return (yearly)", "Volatility", "Max drawdown", "VaR 95% (daily)", "CVaR 95% (daily)", "Expected return",
    "Expected volatility", "Turnover", "Weight now", "Target weight", "Change in weight",
    "Gain/loss %", "Share of risk now", "Share of risk after",
}
PLAIN = {"Units now", "Units to trade", "Units after", "Technical score"}  # keep as typed
PRICES = {"Price", "Average cost"}  # money with paise/cents
MONEY = {"Value now", "Trade value", "Value after", "Gain/loss", "Amount"}

HEADER_FILL = PatternFill("solid", fgColor="E8EEF7")
NOTE_FONT = Font(italic=True, color="666666")


def _trades(r) -> pd.DataFrame:
    rows = []
    for x in sorted(r.recommendations, key=lambda x: -abs(x.trade_value)):
        rows.append({
            "Ticker": x.ticker, "Name": x.label, "Asset class": x.asset_class, "Action": x.action,
            "Units now": x.qty, "Units to trade": x.trade_qty, "Units after": x.qty + x.trade_qty,
            "Price": x.price, "Trade value": x.trade_value, "Value now": x.current_value,
            "Value after": x.target_value, "Weight now": x.current_weight, "Target weight": x.target_weight,
            "Change in weight": x.target_weight - x.current_weight, "Timing": x.timing,
            "Confidence": x.confidence or "", "Technical score": round(x.technical.score),
            "Average cost": x.avg_price, "Gain/loss": x.pnl, "Gain/loss %": x.pnl_pct,
            "Summary": x.summary or x.headline,
        })
    return pd.DataFrame(rows)


def _reasons(r) -> pd.DataFrame:
    pairs = [("Whole portfolio", x) for x in r.summary]
    pairs += [(rec.label, x) for rec in r.recommendations for x in rec.reasons]
    return pd.DataFrame([{"Holding": who, "Type": x.kind.capitalize(), "Topic": x.category, "Reason": x.text}
                         for who, x in pairs], columns=["Holding", "Type", "Topic", "Reason"])


def _stats(df: pd.DataFrame, label: str) -> pd.DataFrame:
    return df.rename(columns=STAT_NAMES).rename_axis(label).reset_index()


def _holdings_risk(r) -> pd.DataFrame:
    out = _stats(r.asset_stats.rename(index=label_for), "Holding")
    out["Share of risk now"] = r.risk_share_current.reindex(r.asset_stats.index).to_numpy()
    out["Share of risk after"] = r.risk_share_target.reindex(r.asset_stats.index).to_numpy()
    return out


def _summary(r, demo: bool) -> pd.DataFrame:
    rows = [("As of", f"{r.as_of:%d %b %Y}"), ("Strategy", STRATEGIES.get(r.settings.strategy, r.settings.strategy)),
            ("Currency", r.currency), ("Portfolio value", r.total_value), ("Sales raise", r.cash.get("sells", 0)),
            ("Purchases cost", r.cash.get("buys", 0)), ("New money needed", max(r.cash.get("net", 0), 0)),
            ("Left over as cash", max(-r.cash.get("net", 0), 0))]
    if demo:
        rows.insert(0, ("Data", "DEMO DATA, not real prices"))
    rows += [(f"Step {i}", step) for i, step in enumerate(r.plan, 1)]
    rows += [("Note", n) for n in r.notes]
    return pd.DataFrame(rows, columns=["Item", "Value"])


def _write(writer, name: str, df: pd.DataFrame, note: str, index: bool = False, money: str = "#,##0") -> None:
    df.to_excel(writer, sheet_name=name, index=index, startrow=2)
    ws = writer.sheets[name]
    ws["A1"] = note
    ws["A1"].font = NOTE_FONT
    headers = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    for j, h in enumerate(headers, 1):
        cell = ws.cell(row=3, column=j)
        cell.font, cell.fill = Font(bold=True), HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        col = ws.column_dimensions[get_column_letter(j)]
        values = [ws.cell(row=i, column=j).value for i in range(4, min(ws.max_row, 200) + 1)]
        longest = max([len(str(v)) for v in values if v is not None and not isinstance(v, float)] + [10])
        col.width = min(max(len(h) + 2, longest + 2), 60)
        fmt = (None if h in PLAIN else "0.0%" if h in PERCENT else money if h in MONEY else
               money.replace("#,##0", "#,##0.00") if h in PRICES else
               "0.00" if any(isinstance(v, float) for v in values) else None)
        for i in range(4, ws.max_row + 1):
            c = ws.cell(row=i, column=j)
            if fmt and isinstance(c.value, (int, float)):
                c.number_format = fmt
            if h in ("Summary", "Reason", "Value"):  # long text; Summary's Value mixes text and money
                c.alignment = Alignment(wrap_text=True, vertical="top", horizontal="left" if h == "Value" else None)
    ws.freeze_panes = ws.cell(row=4, column=2 if index or name != "Summary" else 1)
    if len(df):
        ws.auto_filter.ref = f"A3:{get_column_letter(len(headers))}{ws.max_row}"


def report_workbook(r, sym: str = "", demo: bool = False) -> bytes:
    """The full report as an .xlsx file (bytes), ready for a download button."""
    money = f'"{sym}"#,##0;-"{sym}"#,##0' if sym else "#,##0"
    out = BytesIO()
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        _write(w, "Summary", _summary(r, demo), "Your plan in three steps, and the cash it needs.", money=money)
        for i in range(4, w.sheets["Summary"].max_row + 1):
            if w.sheets["Summary"].cell(row=i, column=1).value in ("Portfolio value", "Sales raise", "Purchases cost",
                                                                   "New money needed", "Left over as cash"):
                w.sheets["Summary"].cell(row=i, column=2).number_format = money
        _write(w, "Trades", _trades(r), "One row per holding, biggest trade first. Units are whole units at the "
               "latest price.", money=money)
        _write(w, "Reasons", _reasons(r), "Every reason behind the plan, for the whole portfolio and each holding.")
        _write(w, "Portfolio risk", _stats(r.portfolio_stats, "Portfolio"),
               "Historical risk and return now, after the trades, and for the benchmark.")
        _write(w, "Holdings risk", _holdings_risk(r), "Each holding's history, the optimiser's forecast and its "
               "share of portfolio risk.")
        _write(w, "Correlation", r.correlation.rename(index=label_for, columns=label_for).round(3),
               "How closely the holdings move together (1 = in lockstep).", index=True)
        if r.comparison is not None:
            comp = r.comparison.copy()
            if r.comparison_weights is not None:
                comp = comp.join(r.comparison_weights.rename(columns=lambda t: f"{label_for(t)} weight"))
            _write(w, "Strategies", comp.rename_axis("Strategy").reset_index(),
                   "Every strategy on the same data and limits.")
            ws = w.sheets["Strategies"]
            for j in range(1, ws.max_column + 1):
                if str(ws.cell(row=3, column=j).value).endswith(" weight"):
                    for i in range(4, ws.max_row + 1):
                        ws.cell(row=i, column=j).number_format = "0.0%"
        if r.backtest is not None:
            bt = r.backtest
            _write(w, "Backtest", _stats(bt.stats, "Strategy"), "Walk-forward backtest: the optimiser only sees "
                   "data available at each rebalance. Includes trading costs.")
            growth = bt.growth.copy()
            growth.index = growth.index.date
            _write(w, "Backtest growth", growth.rename_axis("Date").round(4),
                   "Growth of 1 unit invested at the start, by day.", index=True)
            weights = bt.weights_history.rename(columns=label_for)
            weights.index = weights.index.date
            _write(w, "Backtest weights", weights.rename_axis("Rebalance date"),
                   "The optimiser's weights at each rebalance.", index=True)
            ws = w.sheets["Backtest weights"]
            for row in ws.iter_rows(min_row=4, min_col=2):
                for c in row:
                    c.number_format = "0.0%"
    return out.getvalue()
