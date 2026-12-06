"""Finding the right Yahoo symbol: a list of popular NSE stocks and ETFs, search
by name, and suggestions for symbols that don't load.

Every symbol below was checked against NSE's daily reports (eod2_data) when
the list was written. It is a convenience, not a limit: any Yahoo symbol works.
"""

from __future__ import annotations

import difflib
import re

_EQ, _METAL, _US, _INTL, _CASH = "Indian equity", "Precious metals", "US equity", "International equity", "Cash"

# NSE symbol -> (name, asset class). Yahoo adds ".NS".
POPULAR: dict[str, tuple[str, str]] = {
    # Nifty 50 and other large, widely held stocks
    "ADANIENT": ("Adani Enterprises", _EQ), "ADANIPORTS": ("Adani Ports & SEZ", _EQ),
    "APOLLOHOSP": ("Apollo Hospitals", _EQ), "ASIANPAINT": ("Asian Paints", _EQ),
    "AXISBANK": ("Axis Bank", _EQ), "BAJAJ-AUTO": ("Bajaj Auto", _EQ), "BAJFINANCE": ("Bajaj Finance", _EQ),
    "BAJAJFINSV": ("Bajaj Finserv", _EQ), "BEL": ("Bharat Electronics", _EQ), "BHARTIARTL": ("Bharti Airtel", _EQ),
    "CIPLA": ("Cipla", _EQ), "COALINDIA": ("Coal India", _EQ), "DRREDDY": ("Dr. Reddy's Laboratories", _EQ),
    "EICHERMOT": ("Eicher Motors", _EQ), "ETERNAL": ("Eternal (Zomato)", _EQ), "GRASIM": ("Grasim Industries", _EQ),
    "HCLTECH": ("HCL Technologies", _EQ), "HDFCBANK": ("HDFC Bank", _EQ), "HDFCLIFE": ("HDFC Life Insurance", _EQ),
    "HEROMOTOCO": ("Hero MotoCorp", _EQ), "HINDALCO": ("Hindalco Industries", _EQ),
    "HINDUNILVR": ("Hindustan Unilever", _EQ), "ICICIBANK": ("ICICI Bank", _EQ), "INDUSINDBK": ("IndusInd Bank", _EQ),
    "INFY": ("Infosys", _EQ), "ITC": ("ITC", _EQ), "JIOFIN": ("Jio Financial Services", _EQ),
    "JSWSTEEL": ("JSW Steel", _EQ), "KOTAKBANK": ("Kotak Mahindra Bank", _EQ), "LT": ("Larsen & Toubro", _EQ),
    "M&M": ("Mahindra & Mahindra", _EQ), "MARUTI": ("Maruti Suzuki", _EQ), "NESTLEIND": ("Nestlé India", _EQ),
    "NTPC": ("NTPC", _EQ), "ONGC": ("Oil & Natural Gas Corporation", _EQ), "POWERGRID": ("Power Grid Corporation", _EQ),
    "RELIANCE": ("Reliance Industries", _EQ), "SBILIFE": ("SBI Life Insurance", _EQ),
    "SBIN": ("State Bank of India", _EQ), "SHRIRAMFIN": ("Shriram Finance", _EQ),
    "SUNPHARMA": ("Sun Pharmaceutical", _EQ), "TATACONSUM": ("Tata Consumer Products", _EQ),
    "TMPV": ("Tata Motors Passenger Vehicles", _EQ), "TMCV": ("Tata Motors (commercial vehicles)", _EQ),
    "TATASTEEL": ("Tata Steel", _EQ), "TCS": ("Tata Consultancy Services", _EQ), "TECHM": ("Tech Mahindra", _EQ),
    "TITAN": ("Titan Company", _EQ), "TRENT": ("Trent", _EQ), "ULTRACEMCO": ("UltraTech Cement", _EQ),
    "WIPRO": ("Wipro", _EQ), "INDIGO": ("InterGlobe Aviation (IndiGo)", _EQ), "MAXHEALTH": ("Max Healthcare", _EQ),
    "HAL": ("Hindustan Aeronautics", _EQ), "BHEL": ("Bharat Heavy Electricals", _EQ), "IRCTC": ("IRCTC", _EQ),
    "IRFC": ("Indian Railway Finance Corporation", _EQ), "DMART": ("Avenue Supermarts (DMart)", _EQ),
    "PIDILITIND": ("Pidilite Industries", _EQ), "PAYTM": ("One 97 Communications (Paytm)", _EQ),
    "NYKAA": ("FSN E-Commerce (Nykaa)", _EQ), "POLICYBZR": ("PB Fintech (Policybazaar)", _EQ),
    "LICI": ("Life Insurance Corporation of India", _EQ), "DIVISLAB": ("Divi's Laboratories", _EQ),
    "BRITANNIA": ("Britannia Industries", _EQ), "HAVELLS": ("Havells India", _EQ), "DLF": ("DLF", _EQ),
    "VEDL": ("Vedanta", _EQ), "TATAPOWER": ("Tata Power", _EQ), "ADANIGREEN": ("Adani Green Energy", _EQ),
    "ADANIPOWER": ("Adani Power", _EQ), "GAIL": ("GAIL (India)", _EQ), "IOC": ("Indian Oil Corporation", _EQ),
    "BPCL": ("Bharat Petroleum", _EQ), "BANKBARODA": ("Bank of Baroda", _EQ), "PNB": ("Punjab National Bank", _EQ),
    "CANBK": ("Canara Bank", _EQ), "MAZDOCK": ("Mazagon Dock Shipbuilders", _EQ),
    "COCHINSHIP": ("Cochin Shipyard", _EQ), "SUZLON": ("Suzlon Energy", _EQ), "YESBANK": ("Yes Bank", _EQ),
    "IDEA": ("Vodafone Idea", _EQ), "DABUR": ("Dabur India", _EQ), "GODREJCP": ("Godrej Consumer Products", _EQ),
    "MARICO": ("Marico", _EQ), "COLPAL": ("Colgate-Palmolive (India)", _EQ), "TVSMOTOR": ("TVS Motor", _EQ),
    "SIEMENS": ("Siemens", _EQ), "ABB": ("ABB India", _EQ),
    "CHOLAFIN": ("Cholamandalam Investment & Finance", _EQ), "PERSISTENT": ("Persistent Systems", _EQ),
    "COFORGE": ("Coforge", _EQ), "MPHASIS": ("Mphasis", _EQ), "NAUKRI": ("Info Edge (Naukri)", _EQ),
    "ZYDUSLIFE": ("Zydus Lifesciences", _EQ), "LUPIN": ("Lupin", _EQ),
    "TORNTPHARM": ("Torrent Pharmaceuticals", _EQ), "AMBUJACEM": ("Ambuja Cements", _EQ),
    "SHREECEM": ("Shree Cement", _EQ), "SRF": ("SRF", _EQ), "UPL": ("UPL", _EQ), "BOSCHLTD": ("Bosch", _EQ),
    "MOTHERSON": ("Samvardhana Motherson", _EQ), "HINDZINC": ("Hindustan Zinc", _EQ), "NMDC": ("NMDC", _EQ),
    "SAIL": ("Steel Authority of India", _EQ), "RECLTD": ("REC", _EQ), "PFC": ("Power Finance Corporation", _EQ),
    "RVNL": ("Rail Vikas Nigam", _EQ), "BSE": ("BSE", _EQ), "CDSL": ("Central Depository Services", _EQ),
    "MCX": ("Multi Commodity Exchange", _EQ), "SWIGGY": ("Swiggy", _EQ), "HYUNDAI": ("Hyundai Motor India", _EQ),
    "WAAREEENER": ("Waaree Energies", _EQ), "NTPCGREEN": ("NTPC Green Energy", _EQ),
    "IREDA": ("Indian Renewable Energy Development Agency", _EQ), "JSWENERGY": ("JSW Energy", _EQ),
    "POLYCAB": ("Polycab India", _EQ), "DIXON": ("Dixon Technologies", _EQ),
    "HDFCAMC": ("HDFC Asset Management", _EQ), "SBICARD": ("SBI Cards", _EQ),
    "ICICIGI": ("ICICI Lombard General Insurance", _EQ), "INDHOTEL": ("Indian Hotels (Taj)", _EQ),
    "TATAELXSI": ("Tata Elxsi", _EQ), "ASHOKLEY": ("Ashok Leyland", _EQ), "MRF": ("MRF", _EQ),
    "AUBANK": ("AU Small Finance Bank", _EQ), "FEDERALBNK": ("Federal Bank", _EQ),
    "IDFCFIRSTB": ("IDFC First Bank", _EQ), "MUTHOOTFIN": ("Muthoot Finance", _EQ),
    # ETFs
    "NIFTYBEES": ("Nifty 50 ETF (Nippon India)", _EQ), "NIFTYIETF": ("Nifty 50 ETF (ICICI Prudential)", _EQ),
    "JUNIORBEES": ("Nifty Next 50 ETF (Nippon India)", _EQ), "BANKBEES": ("Nifty Bank ETF (Nippon India)", _EQ),
    "ITBEES": ("Nifty IT ETF (Nippon India)", _EQ), "PHARMABEES": ("Nifty Pharma ETF (Nippon India)", _EQ),
    "AUTOBEES": ("Nifty Auto ETF (Nippon India)", _EQ), "PSUBNKBEES": ("PSU Bank ETF (Nippon India)", _EQ),
    "CPSEETF": ("CPSE ETF (Nippon India)", _EQ), "ICICIB22": ("Bharat 22 ETF (ICICI Prudential)", _EQ),
    "NV20IETF": ("Nifty 50 Value 20 ETF (ICICI Prudential)", _EQ),
    "MID150BEES": ("Nifty Midcap 150 ETF (Nippon India)", _EQ), "MIDCAPETF": ("Midcap ETF", _EQ),
    "MOM100": ("Nifty Midcap 100 ETF (Motilal Oswal)", _EQ), "HDFCSML250": ("Nifty Smallcap 250 ETF (HDFC)", _EQ),
    "GOLDBEES": ("Gold ETF (Nippon India)", _METAL), "HDFCGOLD": ("Gold ETF (HDFC)", _METAL),
    "GOLDIETF": ("Gold ETF (ICICI Prudential)", _METAL), "GOLDETF": ("Gold ETF", _METAL),
    "SILVERBEES": ("Silver ETF (Nippon India)", _METAL), "HDFCSILVER": ("Silver ETF (HDFC)", _METAL),
    "SILVERIETF": ("Silver ETF (ICICI Prudential)", _METAL), "SILVERBETA": ("Silver ETF", _METAL),
    "MON100": ("Nasdaq 100 ETF (Motilal Oswal)", _US), "MAFANG": ("NYSE FANG+ ETF (Mirae Asset)", _US),
    "MASPTOP50": ("S&P 500 Top 50 ETF (Mirae Asset)", _US), "HNGSNGBEES": ("Hang Seng ETF (Nippon India)", _INTL),
    "LIQUIDBEES": ("Liquid ETF (Nippon India)", _CASH),
}

# Old NSE symbols that changed: old -> new.
RENAMED = {"ZOMATO": "ETERNAL", "TATAMOTORS": "TMPV"}


def _base(ticker: str) -> str:
    t = ticker.strip().upper()
    return t[:-3] if t.endswith((".NS", ".BO")) else t


def name_for(ticker: str) -> str | None:
    hit = POPULAR.get(_base(ticker))
    return hit[0] if hit else None


def class_for(ticker: str) -> str | None:
    hit = POPULAR.get(_base(ticker))
    return hit[1] if hit else None


def search(query: str, limit: int = 8) -> list[str]:
    """Yahoo symbols (``XXX.NS``) whose symbol or name matches ``query``, best first."""
    q = query.strip().upper()
    if not q:
        return []
    q_base, q_words = _base(q), q.split()
    scored = []
    for sym, (name, _) in POPULAR.items():
        words = re.split(r"[\s()&.,'-]+", name.upper())
        score = (0 if sym == q_base else 1 if sym.startswith(q_base) else
                 2 if all(any(w.startswith(x) for w in words) for x in q_words) else
                 3 if q in name.upper() or q_base in sym else None)
        if score is not None:
            scored.append((score, sym))
    if not scored:  # fall back to fuzzy matching on symbols for typos
        scored = [(4, s) for s in difflib.get_close_matches(q_base, POPULAR, n=limit, cutoff=0.7)]
    return [f"{s}.NS" for _, s in sorted(scored, key=lambda x: x[0])[:limit]]


def quick_fix(ticker: str) -> str | None:
    """An obvious correction that needs no download: a known NSE symbol typed without ``.NS``, or a
    symbol NSE has since renamed. ``None`` when nothing is obviously wrong."""
    t = ticker.strip().upper()
    if t.startswith("^"):
        return None
    base = _base(t)
    if base in RENAMED:
        return f"{RENAMED[base]}.NS"
    if "." not in t and base in POPULAR:
        return f"{base}.NS"
    return None


def suggest(ticker: str, limit: int = 3) -> list[str]:
    """Likely intended symbols for a ticker that returned no prices."""
    t = ticker.strip().upper()
    base = _base(t)
    out: list[str] = []
    if fix := quick_fix(t):
        out.append(fix)
    out += [f"{s}.NS" for s in difflib.get_close_matches(base, POPULAR, n=limit, cutoff=0.75)]
    out += search(base, limit)
    if not out and "." not in t and not t.startswith("^"):
        out.append(f"{base}.NS")  # an NSE symbol we don't list, typed without its suffix
    return [s for s in dict.fromkeys(out) if s != t][:limit]
