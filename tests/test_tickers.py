from portfolio_optimizer.config import DEFAULT_PORTFOLIO
from portfolio_optimizer.tickers import POPULAR, RENAMED, class_for, name_for, quick_fix, search, suggest


def test_list_is_clean():
    assert all(s == s.upper() and "." not in s and " " not in s for s in POPULAR)
    assert not set(RENAMED) & set(POPULAR)  # an old symbol never doubles as a live one
    assert set(RENAMED.values()) <= set(POPULAR)
    # The default portfolio's tickers can all be found.
    assert all(name_for(t) for t in DEFAULT_PORTFOLIO)


def test_search_by_symbol_and_name():
    assert search("INFY")[0] == "INFY.NS"
    assert search("infosys") == ["INFY.NS"]
    assert search("hal.ns")[0] == "HAL.NS"
    assert set(search("tata motors")) == {"TMPV.NS", "TMCV.NS"}
    assert {"GOLDBEES.NS", "HDFCGOLD.NS"} <= set(search("gold"))
    assert search("relianc") == ["RELIANCE.NS"]
    assert search("  ") == []


def test_quick_fix_only_for_obvious_mistakes():
    assert quick_fix("HAL") == "HAL.NS"
    assert quick_fix(" hal ") == "HAL.NS"
    assert quick_fix("ZOMATO.NS") == "ETERNAL.NS"
    assert quick_fix("TATAMOTORS") == "TMPV.NS"
    for fine in ("HAL.NS", "HAL.BO", "^NSEI", "AAPL", "SOMETHINGNEW.NS"):
        assert quick_fix(fine) is None


def test_suggestions_for_failed_symbols():
    assert suggest("RELIANC.NS")[0] == "RELIANCE.NS"
    assert suggest("HDFCBNK.NS")[0] == "HDFCBANK.NS"
    assert suggest("INFOSYS")[0] == "INFY.NS"
    assert suggest("XYZQ") == ["XYZQ.NS"]  # unknown and bare: the suffix is the best guess
    assert "HAL.NS" not in suggest("HAL.NS")  # never suggests the symbol that just failed
    assert len(suggest("BEES")) <= 3


def test_classes_match_config_style():
    assert class_for("GOLDBEES.NS") == "Precious metals"
    assert class_for("MON100.NS") == "US equity"
    assert class_for("INFY") == "Indian equity"
    assert class_for("NOPE.NS") is None
