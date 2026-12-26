"""Comprehensive 4-digit SIC code to 11 GICS Sector mapping.

Massive's `/v3/reference/tickers/{ticker}` returns 4-digit SEC SIC codes
(`sic_code`) and `sic_description`. This module maps every standard US SIC
code to one of the 11 GICS sectors used in the cross-sectional risk model,
with a deterministic description/name fallback for missing or unusual codes.
"""

from __future__ import annotations

import re
from typing import Iterable

from .config import GICS_SECTORS

# Exact 4-digit overrides where SIC major groups split across GICS sectors.
_EXACT_SIC_OVERRIDES: dict[int, str] = {
    # Real Estate (REITs, real estate operators, developers, agents)
    6500: "Real Estate",
    6510: "Real Estate",
    6512: "Real Estate",
    6513: "Real Estate",
    6519: "Real Estate",
    6531: "Real Estate",
    6532: "Real Estate",
    6552: "Real Estate",
    6798: "Real Estate",
    # Communication Services (interactive media, entertainment, publishing, telecom, ad agencies)
    2711: "Communication Services",
    2721: "Communication Services",
    2731: "Communication Services",
    2741: "Communication Services",
    4812: "Communication Services",
    4813: "Communication Services",
    4822: "Communication Services",
    4832: "Communication Services",
    4833: "Communication Services",
    4841: "Communication Services",
    4899: "Communication Services",
    7310: "Communication Services",
    7311: "Communication Services",
    7375: "Communication Services",  # Information retrieval / internet platforms
    7812: "Communication Services",
    7819: "Communication Services",
    7822: "Communication Services",
    7829: "Communication Services",
    7830: "Communication Services",
    7841: "Communication Services",
    7911: "Communication Services",
    7922: "Communication Services",
    7929: "Communication Services",
    7941: "Communication Services",
    7948: "Communication Services",
    # Information Technology (computers, semiconductors, electronic components, software, IT services)
    3570: "Information Technology",
    3571: "Information Technology",
    3572: "Information Technology",
    3575: "Information Technology",
    3576: "Information Technology",
    3577: "Information Technology",
    3578: "Information Technology",
    3579: "Information Technology",
    3661: "Information Technology",
    3663: "Information Technology",
    3669: "Information Technology",
    3670: "Information Technology",
    3672: "Information Technology",
    3674: "Information Technology",
    3677: "Information Technology",
    3678: "Information Technology",
    3679: "Information Technology",
    3812: "Industrials",  # Defense/aerospace search & navigation
    3821: "Health Care",  # Lab analytical instruments (life sciences tools)
    3823: "Information Technology",
    3825: "Information Technology",
    3826: "Health Care",
    3827: "Information Technology",
    3829: "Information Technology",
    7370: "Information Technology",
    7371: "Information Technology",
    7372: "Information Technology",
    7373: "Information Technology",
    7374: "Information Technology",
    7377: "Information Technology",
    7378: "Information Technology",
    7379: "Information Technology",
    # Health Care (pharma, biotech, medical devices, hospitals, health services)
    2833: "Health Care",
    2834: "Health Care",
    2835: "Health Care",
    2836: "Health Care",
    3841: "Health Care",
    3842: "Health Care",
    3843: "Health Care",
    3844: "Health Care",
    3845: "Health Care",
    3851: "Health Care",
    5047: "Health Care",
    5122: "Health Care",
    5912: "Consumer Staples",  # Drug stores / pharmacies
    6324: "Health Care",  # Hospital & medical service plans (managed care)
    8000: "Health Care",
    8011: "Health Care",
    8050: "Health Care",
    8051: "Health Care",
    8060: "Health Care",
    8062: "Health Care",
    8071: "Health Care",
    8082: "Health Care",
    8090: "Health Care",
    8093: "Health Care",
    8731: "Health Care",  # Commercial physical & biological research (biotech/CRO)
    # Consumer Staples (food, beverages, tobacco, household products, supermarkets)
    2000: "Consumer Staples",
    2011: "Consumer Staples",
    2013: "Consumer Staples",
    2015: "Consumer Staples",
    2020: "Consumer Staples",
    2024: "Consumer Staples",
    2030: "Consumer Staples",
    2033: "Consumer Staples",
    2040: "Consumer Staples",
    2050: "Consumer Staples",
    2052: "Consumer Staples",
    2060: "Consumer Staples",
    2070: "Consumer Staples",
    2080: "Consumer Staples",
    2082: "Consumer Staples",
    2086: "Consumer Staples",
    2090: "Consumer Staples",
    2092: "Consumer Staples",
    2100: "Consumer Staples",
    2111: "Consumer Staples",
    2840: "Consumer Staples",
    2842: "Consumer Staples",
    2844: "Consumer Staples",
    5140: "Consumer Staples",
    5141: "Consumer Staples",
    5180: "Consumer Staples",
    5331: "Consumer Staples",  # Variety / discount stores (WMT/COST/DG)
    5400: "Consumer Staples",
    5411: "Consumer Staples",
    5412: "Consumer Staples",
    # Energy (oil & gas extraction, refining, pipelines, oilfield services, coal)
    1220: "Energy",
    1221: "Energy",
    1311: "Energy",
    1381: "Energy",
    1382: "Energy",
    1389: "Energy",
    2911: "Energy",
    2990: "Energy",
    3533: "Energy",  # Oil & gas field machinery
    4610: "Energy",
    4922: "Energy",  # Natural gas transmission (midstream)
    5171: "Energy",
    5172: "Energy",
    # Utilities
    4911: "Utilities",
    4923: "Utilities",
    4924: "Utilities",
    4931: "Utilities",
    4932: "Utilities",
    4941: "Utilities",
    4953: "Industrials",  # Refuse / waste management
    4955: "Industrials",
    4961: "Utilities",
    4991: "Utilities",
    # Financials (fintech payment processors & exchanges)
    6199: "Financials",
    6200: "Financials",
    6211: "Financials",
    6282: "Financials",
    7389: "Industrials",  # Business services NEC (many payment/B2B services)
    # Materials (mining, chemicals, metals, paper, packaging, construction materials)
    1000: "Materials",
    1040: "Materials",
    1090: "Materials",
    1400: "Materials",
    2611: "Materials",
    2621: "Materials",
    2631: "Materials",
    2650: "Materials",
    2670: "Materials",
    2800: "Materials",
    2810: "Materials",
    2820: "Materials",
    2821: "Materials",
    2851: "Materials",
    2860: "Materials",
    2870: "Materials",
    2890: "Materials",
    2891: "Materials",
    3211: "Materials",
    3221: "Materials",
    3241: "Materials",
    3270: "Materials",
    3290: "Materials",
    3310: "Materials",
    3312: "Materials",
    3317: "Materials",
    3330: "Materials",
    3334: "Materials",
    3350: "Materials",
    3411: "Materials",
    # Consumer Discretionary (e-commerce, autos, retail, restaurants, hotels, homebuilders, apparel)
    1520: "Consumer Discretionary",
    1531: "Consumer Discretionary",  # Operative builders (homebuilders)
    2300: "Consumer Discretionary",
    2320: "Consumer Discretionary",
    2330: "Consumer Discretionary",
    2510: "Consumer Discretionary",
    2511: "Consumer Discretionary",
    3011: "Consumer Discretionary",
    3140: "Consumer Discretionary",
    3630: "Consumer Discretionary",
    3634: "Consumer Discretionary",
    3651: "Consumer Discretionary",
    3711: "Consumer Discretionary",
    3714: "Consumer Discretionary",
    3716: "Consumer Discretionary",
    3751: "Consumer Discretionary",
    3944: "Consumer Discretionary",
    3949: "Consumer Discretionary",
    5211: "Consumer Discretionary",
    5311: "Consumer Discretionary",
    5500: "Consumer Discretionary",
    5531: "Consumer Discretionary",
    5600: "Consumer Discretionary",
    5621: "Consumer Discretionary",
    5651: "Consumer Discretionary",
    5661: "Consumer Discretionary",
    5700: "Consumer Discretionary",
    5712: "Consumer Discretionary",
    5731: "Consumer Discretionary",
    5734: "Consumer Discretionary",
    5810: "Consumer Discretionary",
    5812: "Consumer Discretionary",
    5900: "Consumer Discretionary",
    5940: "Consumer Discretionary",
    5944: "Consumer Discretionary",
    5945: "Consumer Discretionary",
    5960: "Consumer Discretionary",
    5961: "Consumer Discretionary",  # Catalog & mail-order / e-commerce (AMZN)
    5990: "Consumer Discretionary",
    7011: "Consumer Discretionary",
    7510: "Industrials",
    7990: "Consumer Discretionary",
    7997: "Consumer Discretionary",
    8200: "Consumer Discretionary",
}

# Ordered (low, high, sector) fallback ranges by SIC 2-digit/3-digit bands.
_SIC_RANGES: tuple[tuple[int, int, str], ...] = (
    (100, 999, "Consumer Staples"),      # Agriculture, forestry, fishing
    (1000, 1099, "Materials"),           # Metal mining
    (1200, 1399, "Energy"),              # Coal, oil & gas extraction
    (1400, 1499, "Materials"),           # Nonmetallic minerals mining
    (1500, 1799, "Industrials"),         # Construction
    (2000, 2199, "Consumer Staples"),    # Food & tobacco
    (2200, 2399, "Consumer Discretionary"),  # Textiles & apparel
    (2400, 2499, "Materials"),           # Lumber & wood
    (2500, 2599, "Consumer Discretionary"),  # Furniture
    (2600, 2699, "Materials"),           # Paper & allied products
    (2700, 2799, "Communication Services"),  # Printing & publishing
    (2800, 2829, "Materials"),           # Industrial chemicals & plastics
    (2830, 2839, "Health Care"),         # Drugs & biotech
    (2840, 2849, "Consumer Staples"),    # Soap, cleaning, cosmetics
    (2850, 2899, "Materials"),           # Paints, ag chemicals, misc chemicals
    (2900, 2999, "Energy"),              # Petroleum refining
    (3000, 3099, "Materials"),           # Rubber & plastics
    (3100, 3199, "Consumer Discretionary"),  # Leather & footwear
    (3200, 3399, "Materials"),           # Stone, glass, concrete, primary metals
    (3400, 3569, "Industrials"),         # Fabricated metals, industrial machinery
    (3570, 3579, "Information Technology"),  # Computer & office equipment
    (3580, 3629, "Industrials"),         # Electrical industrial apparatus
    (3630, 3659, "Consumer Discretionary"),  # Household appliances, audio/video
    (3660, 3699, "Information Technology"),  # Communications & electronic components
    (3700, 3719, "Consumer Discretionary"),  # Motor vehicles & parts
    (3720, 3799, "Industrials"),         # Aerospace, defense, rail, ships
    (3800, 3829, "Information Technology"),  # Measuring & optical instruments
    (3840, 3859, "Health Care"),         # Surgical, medical, dental instruments
    (3860, 3899, "Information Technology"),  # Photographic & misc instruments
    (3900, 3999, "Consumer Discretionary"),  # Misc manufacturing (toys, jewelry)
    (4000, 4599, "Industrials"),         # Rail, trucking, shipping, airlines
    (4600, 4699, "Energy"),              # Pipelines
    (4700, 4799, "Industrials"),         # Transportation services
    (4800, 4899, "Communication Services"),  # Communications & broadcasting
    (4900, 4999, "Utilities"),           # Electric, gas, water utilities
    (5000, 5119, "Industrials"),         # Wholesale durable & industrial goods
    (5120, 5129, "Health Care"),         # Drugs wholesale
    (5130, 5139, "Consumer Discretionary"),  # Apparel wholesale
    (5140, 5159, "Consumer Staples"),    # Groceries & farm wholesale
    (5160, 5169, "Materials"),           # Chemicals wholesale
    (5170, 5179, "Energy"),              # Petroleum wholesale
    (5180, 5199, "Consumer Staples"),    # Beverages & misc nondurables wholesale
    (5200, 5399, "Consumer Discretionary"),  # Building materials, dept stores
    (5400, 5499, "Consumer Staples"),    # Food stores
    (5500, 5999, "Consumer Discretionary"),  # Auto, apparel, furniture, eating, misc retail
    (6000, 6499, "Financials"),          # Banks, credit, brokers, insurance
    (6500, 6599, "Real Estate"),         # Real estate
    (6700, 6797, "Financials"),          # Holding & investment offices
    (6798, 6798, "Real Estate"),         # REITs
    (6799, 6799, "Financials"),          # Investors NEC
    (7000, 7099, "Consumer Discretionary"),  # Hotels & lodging
    (7200, 7299, "Consumer Discretionary"),  # Personal services
    (7300, 7369, "Industrials"),         # Advertising, staffing, equipment rental
    (7370, 7379, "Information Technology"),  # Computer programming & software
    (7380, 7399, "Industrials"),         # Misc business services
    (7500, 7699, "Industrials"),         # Auto & misc repair
    (7800, 7999, "Communication Services"),  # Motion pictures, amusement
    (8000, 8099, "Health Care"),         # Health services
    (8100, 8299, "Consumer Discretionary"),  # Legal & educational services
    (8300, 8699, "Industrials"),         # Social & membership services
    (8700, 8799, "Industrials"),         # Engineering, accounting, management
    (8800, 9999, "Industrials"),         # Public admin / nonclassifiable
)

# High-confidence ticker overrides for flagship companies whose legacy SEC SIC
# disagrees with standard GICS classification (e.g., Alphabet/Meta/Netflix/Visa/Mastercard/Amazon).
_TICKER_GICS_OVERRIDES: dict[str, str] = {
    "GOOG": "Communication Services",
    "GOOGL": "Communication Services",
    "META": "Communication Services",
    "NFLX": "Communication Services",
    "DIS": "Communication Services",
    "CMCSA": "Communication Services",
    "TMUS": "Communication Services",
    "VZ": "Communication Services",
    "T": "Communication Services",
    "CHTR": "Communication Services",
    "EA": "Communication Services",
    "TTWO": "Communication Services",
    "RBLX": "Communication Services",
    "SPOT": "Communication Services",
    "PINS": "Communication Services",
    "SNAP": "Communication Services",
    "RDDT": "Communication Services",
    "V": "Financials",
    "MA": "Financials",
    "PYPL": "Financials",
    "FI": "Financials",
    "FIS": "Financials",
    "AXP": "Financials",
    "SQ": "Financials",
    "XYZ": "Financials",
    "COIN": "Financials",
    "BRK.A": "Financials",
    "BRK.B": "Financials",
    "SPGI": "Financials",
    "MCO": "Financials",
    "MSCI": "Financials",
    "ICE": "Financials",
    "CME": "Financials",
    "NDAQ": "Financials",
    "BLK": "Financials",
    "AMZN": "Consumer Discretionary",
    "TSLA": "Consumer Discretionary",
    "HD": "Consumer Discretionary",
    "LOW": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "SBUX": "Consumer Discretionary",
    "NKE": "Consumer Discretionary",
    "BKNG": "Consumer Discretionary",
    "ABNB": "Consumer Discretionary",
    "UBER": "Industrials",
    "LYFT": "Industrials",
    "ADP": "Industrials",
    "PAYX": "Industrials",
    "WMT": "Consumer Staples",
    "COST": "Consumer Staples",
    "TGT": "Consumer Staples",
    "PG": "Consumer Staples",
    "KO": "Consumer Staples",
    "PEP": "Consumer Staples",
    "PM": "Consumer Staples",
    "MO": "Consumer Staples",
    "AMT": "Real Estate",
    "PLD": "Real Estate",
    "EQIX": "Real Estate",
    "CCI": "Real Estate",
    "PSA": "Real Estate",
    "SPG": "Real Estate",
    "O": "Real Estate",
    "WELL": "Real Estate",
    "DLR": "Real Estate",
    "UNH": "Health Care",
    "ELV": "Health Care",
    "CI": "Health Care",
    "HUM": "Health Care",
    "CVS": "Health Care",
    "MCK": "Health Care",
    "COR": "Health Care",
    "CAH": "Health Care",
    "LIN": "Materials",
    "SHW": "Materials",
    "ECL": "Materials",
    "APD": "Materials",
    "FCX": "Materials",
    "NEM": "Materials",
    "XOM": "Energy",
    "CVX": "Energy",
    "COP": "Energy",
    "SLB": "Energy",
    "EOG": "Energy",
    "NEE": "Utilities",
    "SO": "Utilities",
    "DUK": "Utilities",
    "CEG": "Utilities",
    "VST": "Utilities",
    "AAPL": "Information Technology",
    "MSFT": "Information Technology",
    "NVDA": "Information Technology",
    "AVGO": "Information Technology",
    "ORCL": "Information Technology",
    "CRM": "Information Technology",
    "ADBE": "Information Technology",
    "AMD": "Information Technology",
    "INTC": "Information Technology",
    "QCOM": "Information Technology",
    "TXN": "Information Technology",
    "INTU": "Information Technology",
    "NOW": "Information Technology",
    "IBM": "Information Technology",
    "CSCO": "Information Technology",
    "ACN": "Information Technology",
    "PLTR": "Information Technology",
    "PANW": "Information Technology",
    "CRWD": "Information Technology",
    "ANET": "Information Technology",
    "MU": "Information Technology",
    "LRCX": "Information Technology",
    "AMAT": "Information Technology",
    "KLAC": "Information Technology",
    "SNPS": "Information Technology",
    "CDNS": "Information Technology",
}

_KEYWORD_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(reit|real estate|property trust|properties|realty)\b", re.I), "Real Estate"),
    (re.compile(r"\b(biotech|pharma|therapeutics|medical|health|hospital|oncology|bioscience|diagnostics|surgical)\b", re.I), "Health Care"),
    (re.compile(r"\b(bank|bancorp|financial|insurance|capital|credit|mortgage|asset management|securities|brokerage)\b", re.I), "Financials"),
    (re.compile(r"\b(semiconductor|software|cyber|cloud|computing|microelectronics|technologies|systems|data)\b", re.I), "Information Technology"),
    (re.compile(r"\b(oil|gas|petroleum|energy|drilling|midstream|refining|exploration|pipeline)\b", re.I), "Energy"),
    (re.compile(r"\b(electric|utility|utilities|water|power|natural gas dist)\b", re.I), "Utilities"),
    (re.compile(r"\b(telecom|media|broadcast|entertainment|communications|gaming|publishing|interactive)\b", re.I), "Communication Services"),
    (re.compile(r"\b(mining|metals|steel|gold|silver|copper|lithium|chemical|materials|packaging|paper)\b", re.I), "Materials"),
    (re.compile(r"\b(food|beverage|tobacco|grocery|supermarket|household|consumer products|dairy)\b", re.I), "Consumer Staples"),
    (re.compile(r"\b(retail|restaurant|apparel|automotive|hotel|resort|cruise|homebuild|casino|footwear|luxury)\b", re.I), "Consumer Discretionary"),
)


def map_sic_to_gics(
    sic_code: str | int | float | None,
    ticker: str | None = None,
    name: str | None = None,
    sic_description: str | None = None,
) -> str:
    """Map a ticker / SIC code / description to one of the 11 GICS sectors."""
    if ticker:
        t_clean = str(ticker).strip().upper()
        if t_clean in _TICKER_GICS_OVERRIDES:
            return _TICKER_GICS_OVERRIDES[t_clean]

    code_int: int | None = None
    if sic_code is not None and str(sic_code).strip() not in ("", "nan", "None"):
        digits = re.sub(r"\D", "", str(sic_code))
        if digits:
            try:
                code_int = int(digits[:4])
            except ValueError:
                code_int = None

    if code_int is not None:
        if code_int in _EXACT_SIC_OVERRIDES:
            return _EXACT_SIC_OVERRIDES[code_int]
        for lo, hi, sector in _SIC_RANGES:
            if lo <= code_int <= hi:
                return sector

    text = f"{sic_description or ''} {name or ''}".strip()
    if text:
        for pattern, sector in _KEYWORD_RULES:
            if pattern.search(text):
                return sector

    return "Industrials"


def map_series_to_gics(
    sic_codes: Iterable[object],
    tickers: Iterable[object] | None = None,
    names: Iterable[object] | None = None,
    sic_descriptions: Iterable[object] | None = None,
) -> list[str]:
    """Vector-friendly helper to map parallel iterables to GICS sector strings."""
    sic_list = list(sic_codes)
    n = len(sic_list)
    t_list = list(tickers) if tickers is not None else [None] * n
    n_list = list(names) if names is not None else [None] * n
    d_list = list(sic_descriptions) if sic_descriptions is not None else [None] * n
    out = [
        map_sic_to_gics(s, t, nm, desc)
        for s, t, nm, desc in zip(sic_list, t_list, n_list, d_list)
    ]
    valid = set(GICS_SECTORS)
    return [sec if sec in valid else "Industrials" for sec in out]
