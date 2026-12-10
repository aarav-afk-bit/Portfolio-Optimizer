from io import BytesIO

import openpyxl
import pytest

from portfolio_optimizer.data import demo_prices
from portfolio_optimizer.excel import report_workbook
from portfolio_optimizer.report import Settings, analyze

TICKERS = ["HAL.NS", "GOLDETF.NS", "MAFANG.NS"]
HOLDINGS = {"HAL.NS": {"qty": 100, "avg_price": 3000}, "GOLDETF.NS": {"qty": 500, "avg_price": 60},
            "MAFANG.NS": {"qty": 100, "avg_price": 80}}


@pytest.fixture(scope="module")
def report():
    p = demo_prices(TICKERS + ["^NSEI"], start="2022-01-01", end="2026-09-30")
    return analyze(HOLDINGS, p[TICKERS], Settings(n_resamples=10), benchmark=p["^NSEI"])


@pytest.fixture(scope="module")
def book(report):
    return openpyxl.load_workbook(BytesIO(report_workbook(report, "₹", demo=True)))


def _table(ws):
    rows = list(ws.iter_rows(min_row=3, values_only=True))
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def test_has_every_sheet(book):
    assert book.sheetnames == ["Summary", "Trades", "Reasons", "Portfolio risk", "Holdings risk", "Correlation",
                               "Strategies", "Backtest", "Backtest growth", "Backtest weights"]


def test_trades_match_the_plan(book, report):
    rows = {r["Ticker"]: r for r in _table(book["Trades"])}
    assert set(rows) == set(TICKERS)
    for rec in report.recommendations:
        row = rows[rec.ticker]
        assert row["Units to trade"] == rec.trade_qty
        assert row["Units after"] == rec.qty + rec.trade_qty
        assert row["Target weight"] == pytest.approx(rec.target_weight)
    assert sum(r["Trade value"] for r in rows.values()) == pytest.approx(report.cash["net"], abs=1)


def test_formats(book):
    ws = book["Trades"]
    header = [c.value for c in ws[3]]
    weight = ws.cell(row=4, column=header.index("Target weight") + 1)
    value = ws.cell(row=4, column=header.index("Trade value") + 1)
    assert weight.number_format == "0.0%"
    assert "₹" in value.number_format
    assert ws.freeze_panes == "B4"


def test_summary_flags_demo_data_and_plan(book, report):
    items = {r["Item"]: r["Value"] for r in _table(book["Summary"])}
    assert "DEMO" in items["Data"]
    assert items["Step 1"] == report.plan[0]
    assert items["Portfolio value"] == pytest.approx(report.total_value)


def test_reasons_cover_every_holding(book, report):
    holders = {r["Holding"] for r in _table(book["Reasons"])}
    assert {x.label for x in report.recommendations if x.reasons} <= holders


def test_without_backtest(report):
    from dataclasses import replace
    wb = openpyxl.load_workbook(BytesIO(report_workbook(replace(report, backtest=None, comparison=None))))
    assert "Backtest" not in wb.sheetnames and "Strategies" not in wb.sheetnames
    assert "Data" not in {r["Item"] for r in _table(wb["Summary"])}
