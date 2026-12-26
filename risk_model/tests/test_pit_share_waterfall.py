"""Synthetic tests for statutory PIT share sources, A-22/A-23, and Causes 1-5."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from us_risk_model.corporate_actions import (
    REAL_HIGH_PRICE_TICKERS,
    build_return_panels,
    compute_pit_market_cap_and_shares,
)


def _make_prices(dates: pd.DatetimeIndex, spec: dict[str, tuple[float, float]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for d in dates:
        for tk, (px, vol) in spec.items():
            rows.append(
                {
                    "date": d,
                    "ticker": tk,
                    "open": px,
                    "high": px,
                    "low": px,
                    "close": px,
                    "volume": vol,
                    "vwap": px,
                    "transactions": 100.0,
                }
            )
    return pd.DataFrame(rows)


def _empty_is() -> pd.DataFrame:
    return pd.DataFrame(columns=["ticker", "filing_date", "period_end", "shares_outstanding"])


def test_source_order_and_2022_cut():
    """Verify waterfall edgar > filed > share_class > weighted (>=2022) > proxy and 2022 100x cut."""
    dates = pd.bdate_range("2021-12-10", periods=35)
    # Crosses 2022-01-01 boundary cleanly
    spec = {
        "F1": (20.0, 200_000.0),
        "E1": (20.0, 200_000.0),
        "SC1": (20.0, 200_000.0),
        "WPRE": (20.0, 200_000.0),
        "BRKB_PRE": (92.0, 500_000.0),
        "BRKB_POST": (92.0, 500_000.0),
    }
    panels = build_return_panels(_make_prices(dates, spec))
    tickers = pd.DataFrame(
        [
            {"ticker": "F1", "type": "CS", "cik": "0000001001"},
            {"ticker": "E1", "type": "CS", "cik": "0000001002"},
            {"ticker": "SC1", "type": "CS", "cik": "0000001003"},
            {"ticker": "WPRE", "type": "CS", "cik": "0000001004"},
            {"ticker": "BRKB_PRE", "type": "CS", "cik": "0000001005"},
            {"ticker": "BRKB_POST", "type": "CS", "cik": "0000001006"},
        ]
    )
    is_events = pd.DataFrame(
        [{"ticker": "F1", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 10_000_000.0}]
    )
    edgar = pd.DataFrame(
        [
            {
                "cik": "0000001001",
                "company_name": "F1 Corp",
                "accession": "0001-21-000001",
                "form": "10-K",
                "is_amendment": False,
                "filing_date": dates[0].strftime("%Y-%m-%d"),
                "as_of_date": dates[0].strftime("%Y-%m-%d"),
                "class_label": "common",
                "shares_raw": 9_500_000.0,
                "source": "cover",
                "parse_method": "test",
                "rejected": False,
                "reject_reason": "",
            },
            {
                "cik": "0000001002",
                "company_name": "E1 Corp",
                "accession": "0001-21-000002",
                "form": "10-K",
                "is_amendment": False,
                "filing_date": dates[0].strftime("%Y-%m-%d"),
                "as_of_date": dates[0].strftime("%Y-%m-%d"),
                "class_label": "common",
                "shares_raw": 12_000_000.0,
                "source": "cover",
                "parse_method": "test",
                "rejected": False,
                "reject_reason": "",
            },
        ]
    )
    post22_dt = dates[dates >= pd.Timestamp("2022-01-03")][0]
    sch = pd.DataFrame(
        [
            # E1 also has share_class -> edgar must beat share_class
            {
                "queried_ticker": "E1",
                "queried_date": dates[0].strftime("%Y-%m-%d"),
                "quarter": "2021Q4",
                "status": "ok",
                "share_class_shares_outstanding": 15_000_000.0,
                "weighted_shares_outstanding": 15_000_000.0,
                "lake_cik": "0000001002",
                "returned_cik": "0000001002",
            },
            # SC1 has share_class only -> share_class beats weighted/proxy
            {
                "queried_ticker": "SC1",
                "queried_date": dates[0].strftime("%Y-%m-%d"),
                "quarter": "2021Q4",
                "status": "ok",
                "share_class_shares_outstanding": 8_000_000.0,
                "weighted_shares_outstanding": 9_000_000.0,
                "lake_cik": "0000001003",
                "returned_cik": "0000001003",
            },
            # WPRE has ONLY pre-2022 weighted -> MUST NOT use weighted; falls to proxy after ADV warmup
            {
                "queried_ticker": "WPRE",
                "queried_date": dates[0].strftime("%Y-%m-%d"),
                "quarter": "2021Q4",
                "status": "no_share_count",
                "share_class_shares_outstanding": np.nan,
                "weighted_shares_outstanding": 50_000_000.0,
                "lake_cik": "0000001004",
                "returned_cik": "0000001004",
            },
            # BRKB_PRE: pre-2022 sc/w < 0.01 (Cause 1b pattern) -> MUST KEEP share_class!
            {
                "queried_ticker": "BRKB_PRE",
                "queried_date": dates[0].strftime("%Y-%m-%d"),
                "quarter": "2021Q4",
                "status": "ok",
                "share_class_shares_outstanding": 13_767_037.0,
                "weighted_shares_outstanding": 2_233_383_242.0,
                "lake_cik": "0000001005",
                "returned_cik": "0000001005",
            },
            # BRKB_POST: 2022 sc/w > 100 -> MUST REJECT share_class and fall to weighted!
            {
                "queried_ticker": "BRKB_POST",
                "queried_date": post22_dt.strftime("%Y-%m-%d"),
                "quarter": "2022Q1",
                "status": "ok",
                "share_class_shares_outstanding": 2_000_000_000.0,
                "weighted_shares_outstanding": 10_000_000.0,
                "lake_cik": "0000001006",
                "returned_cik": "0000001006",
            },
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
        share_class_history=sch,
        edgar_pit_shares=edgar,
    )
    src = mcap.attrs["share_source"]
    counts = mcap.attrs["mcap_sanity_counts"]

    # Under statutory (EDGAR first), F1 has both edgar (9.5M) and filed (10M) -> picks edgar
    assert np.all(src["F1"].to_numpy() == "edgar")
    assert np.allclose(shares["F1"].to_numpy(), 9_500_000.0)
    assert np.all(src["E1"].to_numpy() == "edgar")
    assert np.allclose(shares["E1"].to_numpy(), 12_000_000.0)
    assert np.all(src["SC1"].to_numpy() == "share_class")
    # Pre-2022 weighted never used
    assert "weighted" not in set(src["WPRE"].to_numpy())
    assert np.all(src.iloc[14:]["WPRE"].to_numpy() == "proxy")
    # Pre-2022 BRKB pattern kept as share_class; 2022 200x pattern rejected -> weighted
    assert np.all(src["BRKB_PRE"].to_numpy() == "share_class")
    assert np.allclose(shares["BRKB_PRE"].to_numpy(), 13_767_037.0)
    assert np.all(src.loc[post22_dt:, "BRKB_POST"].to_numpy() == "weighted")
    assert np.allclose(shares.loc[post22_dt:, "BRKB_POST"].to_numpy(), 10_000_000.0)
    assert counts["share_class_rejected_rows"] == 1
    assert counts["cells_by_source"]["edgar"] == 2 * len(dates)


def test_edgar_class_matching_and_adr():
    """Verify A-22 class matching (.A/.B, single class, Class A/common, undeterminable) and ADR exclusion."""
    dates = pd.bdate_range("2008-03-03", periods=10)
    spec = {
        "BRK.A": (120_000.0, 500.0),
        "BRK.B": (90.0, 200_000.0),
        "SINGLE": (30.0, 200_000.0),
        "UNSUF_A": (30.0, 200_000.0),
        "UNSUF_C": (30.0, 200_000.0),
        "AMBIG": (30.0, 200_000.0),
        "BABA": (50.0, 500_000.0),
    }
    panels = build_return_panels(_make_prices(dates, spec))
    tickers = pd.DataFrame(
        [
            {"ticker": "BRK.A", "type": "CS", "cik": "0001067983"},
            {"ticker": "BRK.B", "type": "CS", "cik": "0001067983"},
            {"ticker": "SINGLE", "type": "CS", "cik": "0000104169"},
            {"ticker": "UNSUF_A", "type": "CS", "cik": "0000002001"},
            {"ticker": "UNSUF_C", "type": "CS", "cik": "0000002002"},
            {"ticker": "AMBIG", "type": "CS", "cik": "0000002003"},
            {"ticker": "BABA", "type": "ADRC", "cik": "0001577552"},
        ]
    )
    edgar = pd.DataFrame(
        [
            # BRK two classes: Class A and Class B
            {"cik": "0001067983", "company_name": "Berkshire", "accession": "a1", "form": "10-K", "is_amendment": False, "filing_date": "2008-02-29", "as_of_date": "2008-02-15", "class_label": "class_a", "shares_raw": 1_081_366.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            {"cik": "0001067983", "company_name": "Berkshire", "accession": "a1", "form": "10-K", "is_amendment": False, "filing_date": "2008-02-29", "as_of_date": "2008-02-15", "class_label": "class_b", "shares_raw": 14_021_683.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            # Single class -> unsuffixed SINGLE takes it
            {"cik": "0000104169", "company_name": "Walmart", "accession": "a2", "form": "10-K", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "common", "shares_raw": 3_950_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            # Multiple classes with Class A + Class B -> unsuffixed takes Class A
            {"cik": "0000002001", "company_name": "DualA", "accession": "a3", "form": "10-K", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "class_a", "shares_raw": 50_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            {"cik": "0000002001", "company_name": "DualA", "accession": "a3", "form": "10-K", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "class_b", "shares_raw": 20_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            # Multiple classes with plain common + Class B -> unsuffixed takes common
            {"cik": "0000002002", "company_name": "DualC", "accession": "a4", "form": "10-K", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "common", "shares_raw": 60_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            {"cik": "0000002002", "company_name": "DualC", "accession": "a4", "form": "10-K", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "class_b", "shares_raw": 10_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            # Undeterminable classes (Class B + Class C) -> unsuffixed AMBIG unused
            {"cik": "0000002003", "company_name": "Ambig", "accession": "a5", "form": "10-K", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "class_b", "shares_raw": 15_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            {"cik": "0000002003", "company_name": "Ambig", "accession": "a5", "form": "10-K", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "class_c", "shares_raw": 25_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
            # ADR ticker BABA -> must NEVER take edgar
            {"cik": "0001577552", "company_name": "Alibaba", "accession": "a6", "form": "20-F", "is_amendment": False, "filing_date": "2008-03-01", "as_of_date": "2008-02-20", "class_label": "common", "shares_raw": 20_000_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        _empty_is(),
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        edgar_pit_shares=edgar,
    )
    src = mcap.attrs["share_source"]

    assert np.all(src["BRK.A"].to_numpy() == "edgar")
    assert np.allclose(shares["BRK.A"].to_numpy(), 1_081_366.0)
    assert np.all(src["BRK.B"].to_numpy() == "edgar")
    assert np.allclose(shares["BRK.B"].to_numpy(), 14_021_683.0)
    assert np.all(src["SINGLE"].to_numpy() == "edgar")
    assert np.allclose(shares["SINGLE"].to_numpy(), 3_950_000_000.0)
    assert np.all(src["UNSUF_A"].to_numpy() == "edgar")
    assert np.allclose(shares["UNSUF_A"].to_numpy(), 50_000_000.0)
    assert np.all(src["UNSUF_C"].to_numpy() == "edgar")
    assert np.allclose(shares["UNSUF_C"].to_numpy(), 60_000_000.0)
    assert np.all(src["AMBIG"].to_numpy() == "none")
    assert np.all(src["BABA"].to_numpy() == "none")


def test_edgar_no_look_ahead_and_split_adjust():
    """EDGAR rows are never used before filing_date, split-adjusted on as_of_date, and rejected rows ignored."""
    dates = pd.bdate_range("2008-01-02", periods=30)
    # 2-for-1 split executes on day 15 -> fsf = 2.0 before day 15, 1.0 on/after day 15
    splits = pd.DataFrame([{"id": "E1", "ticker": "SP", "execution_date": dates[15], "split_from": 1.0, "split_to": 2.0}])
    panels = build_return_panels(_make_prices(dates, {"SP": (50.0, 200_000.0)}), splits_df=splits)
    tickers = pd.DataFrame([{"ticker": "SP", "type": "CS", "cik": "0000003001"}])

    # Row 1: rejected on day 2 -> must never be used
    # Row 2: as_of_date = day 5 (pre-split, fsf=2.0), filing_date = day 18 (post-split!) -> raw 10M * 2 = 20M
    edgar = pd.DataFrame(
        [
            {"cik": "0000003001", "company_name": "SP Co", "accession": "r1", "form": "10-Q", "is_amendment": False, "filing_date": dates[2].strftime("%Y-%m-%d"), "as_of_date": dates[0].strftime("%Y-%m-%d"), "class_label": "common", "shares_raw": 999_000_000.0, "source": "cover", "parse_method": "t", "rejected": True, "reject_reason": "jump"},
            {"cik": "0000003001", "company_name": "SP Co", "accession": "r2", "form": "10-K", "is_amendment": False, "filing_date": dates[18].strftime("%Y-%m-%d"), "as_of_date": dates[5].strftime("%Y-%m-%d"), "class_label": "common", "shares_raw": 10_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        _empty_is(),
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        edgar_pit_shares=edgar,
        splits_df=splits,
    )
    src = mcap.attrs["share_source"]

    assert np.all(src.iloc[:18]["SP"].to_numpy() == "none")
    assert shares.iloc[:18]["SP"].isna().all()
    assert np.all(src.iloc[18:]["SP"].to_numpy() == "edgar")
    # Raw 10M on pre-split as_of_date (fsf=2.0) -> 20M split-adjusted shares -> $1B MCap
    assert np.allclose(shares.iloc[18:]["SP"].to_numpy(), 20_000_000.0)
    assert np.allclose(mcap.iloc[18:]["SP"].to_numpy(), 1_000_000_000.0)


def test_filed_edgar_cross_check():
    """Verify causal A-23 case (a) (running-median EDGAR exclusion) and case (b) (day-level fall-through)."""
    dates = pd.bdate_range("2012-01-03", periods=30)
    panels = build_return_panels(
        _make_prices(dates, {"OBLN": (10.0, 200_000.0), "RRD": (10.0, 200_000.0)})
    )
    tickers = pd.DataFrame(
        [
            {"ticker": "OBLN", "type": "CS", "cik": "0001427570"},
            {"ticker": "RRD", "type": "CS", "cik": "0000029669"},
        ]
    )
    # OBLN: edgar starts day 0, filed=100 starts day 5 -> days 0..4 before first overlap use edgar;
    #       days 5..29 have running median ratio << 0.67 -> case (a) excludes edgar on those 25 days and uses filed
    # RRD: filed=100M, edgar=100M on days 0..19 (running median=1.0), then filed jumps to 300M on days 20..29 (ratio=3.0 > 1.5,
    #      running median stays 1.0) -> case (b) skips both filed & edgar on days 20..29 and falls through to share_class (110M)!
    is_events = pd.DataFrame(
        [
            {"ticker": "OBLN", "filing_date": dates[5], "period_end": dates[4], "shares_outstanding": 100.0},
            {"ticker": "RRD", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 100_000_000.0},
            {"ticker": "RRD", "filing_date": dates[20], "period_end": dates[19], "shares_outstanding": 300_000_000.0},
        ]
    )
    edgar = pd.DataFrame(
        [
            {"cik": "0001427570", "company_name": "Obalon", "accession": "o1", "form": "10-K", "is_amendment": False, "filing_date": dates[0].strftime("%Y-%m-%d"), "as_of_date": dates[0].strftime("%Y-%m-%d"), "class_label": "common", "shares_raw": 10_000_000.0, "source": "xbrl_dei", "parse_method": "t", "rejected": False, "reject_reason": ""},
            {"cik": "0000029669", "company_name": "RR Donnelley", "accession": "r1", "form": "10-K", "is_amendment": False, "filing_date": dates[0].strftime("%Y-%m-%d"), "as_of_date": dates[0].strftime("%Y-%m-%d"), "class_label": "common", "shares_raw": 100_000_000.0, "source": "xbrl_dei", "parse_method": "t", "rejected": False, "reject_reason": ""},
        ]
    )
    sch = pd.DataFrame(
        [
            {
                "queried_ticker": "RRD",
                "queried_date": dates[0].strftime("%Y-%m-%d"),
                "quarter": "2012Q1",
                "status": "ok",
                "share_class_shares_outstanding": 110_000_000.0,
                "weighted_shares_outstanding": 110_000_000.0,
                "lake_cik": "0000029669",
                "returned_cik": "0000029669",
            }
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
        share_class_history=sch,
        edgar_pit_shares=edgar,
    )
    src = mcap.attrs["share_source"]
    counts = mcap.attrs["mcap_sanity_counts"]

    # Under statutory A-23 (requires recent paired filed to pass bounds & agree with share_class/indep dei):
    # - OBLN: wrong filed=100 is unconfirmed (and fails lower bound after warmup) -> NEVER excludes EDGAR=10M!
    # - RRD: filed=300M on days 20..29 disagrees with share_class=110M (unconfirmed) -> EDGAR=100M stays active!
    # - Disagreements on OBLN (days 5..29 = 25) + RRD (days 20..29 = 10) = 35 cells.
    assert counts["edgar_cross_check_cells_excluded"] == 0
    assert counts["edgar_filed_disagree_cells"] == 35
    assert np.all(src["OBLN"].to_numpy() == "edgar")
    assert np.allclose(shares["OBLN"].to_numpy(), 10_000_000.0)
    assert np.all(src["RRD"].to_numpy() == "edgar")
    assert np.allclose(shares["RRD"].to_numpy(), 100_000_000.0)


def test_identity_every_source():
    """Verify pit_mcap == raw_close * raw_shares (rtol 1e-5) for filed (with spin-off), edgar, share_class, weighted."""
    dates = pd.bdate_range("2022-01-03", periods=25)
    # Every ticker has a split on day 12:
    # - FILED_SP: E-split 2:1 AND P-spinoff 1000->1250 (1.25x) => total fsf=2.5; raw_close=100, close=40; raw_sh=10M -> filed E-adj=20M -> *1.25 = 25M -> MCap=$1B
    # - EDG_SP: E-split 4:1 => raw_close=80, close=20; raw_sh=5M -> *4 = 20M -> MCap=$400M
    # - SC_SP: E-split 3:1 => raw_close=60, close=20; raw_sh=6M -> *3 = 18M -> MCap=$360M
    # - W_SP: E-split 5:1 => raw_close=100, close=20; raw_sh=4M -> *5 = 20M -> MCap=$400M
    splits = pd.DataFrame(
        [
            {"id": "E1", "ticker": "FILED_SP", "execution_date": dates[12], "split_from": 1.0, "split_to": 2.0},
            {"id": "P1", "ticker": "FILED_SP", "execution_date": dates[12], "split_from": 1000.0, "split_to": 1250.0},
            {"id": "E2", "ticker": "EDG_SP", "execution_date": dates[12], "split_from": 1.0, "split_to": 4.0},
            {"id": "E3", "ticker": "SC_SP", "execution_date": dates[12], "split_from": 1.0, "split_to": 3.0},
            {"id": "E4", "ticker": "W_SP", "execution_date": dates[12], "split_from": 1.0, "split_to": 5.0},
        ]
    )
    panels = build_return_panels(
        _make_prices(
            dates,
            {
                "FILED_SP": (40.0, 500_000.0),
                "EDG_SP": (20.0, 500_000.0),
                "SC_SP": (20.0, 500_000.0),
                "W_SP": (20.0, 500_000.0),
            },
        ),
        splits_df=splits,
    )
    tickers = pd.DataFrame(
        [
            {"ticker": "FILED_SP", "type": "CS", "cik": "0000004001"},
            {"ticker": "EDG_SP", "type": "CS", "cik": "0000004002"},
            {"ticker": "SC_SP", "type": "CS", "cik": "0000004003"},
            {"ticker": "W_SP", "type": "CS", "cik": "0000004004"},
        ]
    )
    is_events = pd.DataFrame(
        [
            {"ticker": "FILED_SP", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 20_000_000.0},
            {"ticker": "FILED_SP", "filing_date": dates[15], "period_end": dates[14], "shares_outstanding": 20_000_000.0},
        ]
    )
    edgar = pd.DataFrame(
        [
            {"cik": "0000004002", "company_name": "Edg", "accession": "e1", "form": "10-K", "is_amendment": False, "filing_date": dates[0].strftime("%Y-%m-%d"), "as_of_date": dates[0].strftime("%Y-%m-%d"), "class_label": "common", "shares_raw": 5_000_000.0, "source": "cover", "parse_method": "t", "rejected": False, "reject_reason": ""},
        ]
    )
    sch = pd.DataFrame(
        [
            {"queried_ticker": "SC_SP", "queried_date": dates[0].strftime("%Y-%m-%d"), "quarter": "2022Q1", "status": "ok", "share_class_shares_outstanding": 6_000_000.0, "weighted_shares_outstanding": 6_000_000.0, "lake_cik": "0000004003", "returned_cik": "0000004003"},
            {"queried_ticker": "W_SP", "queried_date": dates[0].strftime("%Y-%m-%d"), "quarter": "2022Q1", "status": "no_share_count", "share_class_shares_outstanding": np.nan, "weighted_shares_outstanding": 4_000_000.0, "lake_cik": "0000004004", "returned_cik": "0000004004"},
        ]
    )

    mcap, _ = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
        share_class_history=sch,
        edgar_pit_shares=edgar,
        splits_df=splits,
    )
    src = mcap.attrs["share_source"]

    d0 = dates[0]
    expected_raw = {
        "FILED_SP": ("filed", 10_000_000.0),
        "EDG_SP": ("edgar", 5_000_000.0),
        "SC_SP": ("share_class", 6_000_000.0),
        "W_SP": ("weighted", 4_000_000.0),
    }
    for tk, (exp_src, raw_sh) in expected_raw.items():
        assert src.loc[d0, tk] == exp_src
        rc = float(panels.raw_close.loc[d0, tk])
        assert np.isclose(float(mcap.loc[d0, tk]), rc * raw_sh, rtol=1e-5)


def test_cause4_spinoff_ge_ibm():
    """Verify Cause 4 P-prefix spin-off adjustment on GE (1.281 & 1.253) and IBM (1.046)."""
    dates = pd.DatetimeIndex(["2021-10-01", "2022-06-01", "2023-06-01", "2024-06-03"])
    splits = pd.DataFrame(
        [
            {"id": "Pge1", "ticker": "GE", "execution_date": "2023-01-04", "split_from": 1000.0, "split_to": 1281.0},
            {"id": "Pge2", "ticker": "GE", "execution_date": "2024-04-02", "split_from": 1000.0, "split_to": 1253.0},
            {"id": "Pibm1", "ticker": "IBM", "execution_date": "2021-11-04", "split_from": 1000.0, "split_to": 1046.0},
            # Regular integer P-prefix split must NOT be treated as a spin-off
            {"id": "Preg", "ticker": "REG", "execution_date": "2023-01-04", "split_from": 1.0, "split_to": 2.0},
        ]
    )
    panels = build_return_panels(
        _make_prices(dates, {"GE": (100.0, 1e6), "IBM": (150.0, 1e6), "REG": (50.0, 1e6)}),
        splits_df=splits,
    )
    is_events = pd.DataFrame(
        [
            {"ticker": "GE", "filing_date": "2021-08-01", "period_end": "2021-06-30", "shares_outstanding": 1_000_000_000.0},
            {"ticker": "GE", "filing_date": "2023-05-01", "period_end": "2023-03-31", "shares_outstanding": 1_000_000_000.0},
            {"ticker": "GE", "filing_date": "2024-05-01", "period_end": "2024-03-31", "shares_outstanding": 1_000_000_000.0},
            {"ticker": "IBM", "filing_date": "2021-08-01", "period_end": "2021-06-30", "shares_outstanding": 900_000_000.0},
            {"ticker": "IBM", "filing_date": "2022-02-01", "period_end": "2021-12-31", "shares_outstanding": 900_000_000.0},
            {"ticker": "REG", "filing_date": "2021-08-01", "period_end": "2021-06-30", "shares_outstanding": 100_000_000.0},
            {"ticker": "REG", "filing_date": "2023-05-01", "period_end": "2023-03-31", "shares_outstanding": 100_000_000.0},
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        splits_df=splits,
    )
    counts = mcap.attrs["mcap_sanity_counts"]

    assert counts["spinoff_adjusted_tickers"] == 2
    assert np.isclose(shares.loc["2022-06-01", "GE"], 1_000_000_000.0 * 1.281 * 1.253, rtol=1e-5)
    assert np.isclose(shares.loc["2023-06-01", "GE"], 1_000_000_000.0 * 1.253, rtol=1e-5)
    assert np.isclose(shares.loc["2024-06-03", "GE"], 1_000_000_000.0, rtol=1e-5)
    assert np.isclose(shares.loc["2021-10-01", "IBM"], 900_000_000.0 * 1.046, rtol=1e-5)
    assert np.isclose(shares.loc["2022-06-01", "IBM"], 900_000_000.0, rtol=1e-5)
    # REG integer P-split untouched
    assert np.isclose(shares.loc["2022-06-01", "REG"], 100_000_000.0, rtol=1e-5)


def test_cause5_adr_share_class_and_weighted():
    """Verify Cause 5 ADR unit-ratio normalization applies to share_class and (>=2022) weighted."""
    dates = pd.bdate_range("2024-01-02", periods=10)
    panels = build_return_panels(_make_prices(dates, {"TM": (200.0, 500_000.0), "TSM": (150.0, 1_000_000.0)}))
    tickers = pd.DataFrame(
        [
            {"ticker": "TM", "type": "ADRC", "weighted_shares_outstanding": 1_350_000_000.0},
            {"ticker": "TSM", "type": "ADRC", "weighted_shares_outstanding": 5_180_000_000.0},
        ]
    )
    # TM on share_class reports 10x ordinary shares (13.5B vs 1.35B ADS anchor)
    # TSM on weighted (no share_class) reports 5x ordinary shares (25.9B vs 5.18B ADS anchor)
    sch = pd.DataFrame(
        [
            {"queried_ticker": "TM", "queried_date": dates[0].strftime("%Y-%m-%d"), "quarter": "2024Q1", "status": "ok", "share_class_shares_outstanding": 13_500_000_000.0, "weighted_shares_outstanding": np.nan, "lake_cik": "0001094517", "returned_cik": "0001094517"},
            {"queried_ticker": "TSM", "queried_date": dates[0].strftime("%Y-%m-%d"), "quarter": "2024Q1", "status": "no_share_count", "share_class_shares_outstanding": np.nan, "weighted_shares_outstanding": 25_900_000_000.0, "lake_cik": "0001046179", "returned_cik": "0001046179"},
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        _empty_is(),
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        share_class_history=sch,
    )
    counts = mcap.attrs["mcap_sanity_counts"]

    assert counts["share_class_unit_normalized_tickers"] == 1
    assert counts["weighted_unit_normalized_tickers"] == 1
    assert np.allclose(shares["TM"].to_numpy(), 1_350_000_000.0, rtol=1e-4)
    assert np.allclose(mcap["TM"].to_numpy(), 270_000_000_000.0, rtol=1e-4)
    assert np.allclose(shares["TSM"].to_numpy(), 5_180_000_000.0, rtol=1e-4)
    assert np.allclose(mcap["TSM"].to_numpy(), 777_000_000_000.0, rtol=1e-4)


def test_cause5_unit_scale_drop():
    """Verify Cause 5 causal forward-pass ~1e3/~1e6 unit-scale drop on LUV, GSL, CENN patterns."""
    dates = pd.bdate_range("2011-04-20", periods=160)
    panels = build_return_panels(
        _make_prices(dates, {"LUV": (10.0, 2e6), "GSL": (10.0, 2e5), "CENN": (10.0, 2e5)})
    )
    is_events = pd.DataFrame(
        [
            # LUV: two agreeing values (743M, 744M) -> 746 (1e6 drop) -> 747M
            {"ticker": "LUV", "filing_date": dates[2], "period_end": dates[0], "shares_outstanding": 743_000_000.0},
            {"ticker": "LUV", "filing_date": dates[5], "period_end": dates[3], "shares_outstanding": 744_000_000.0},
            {"ticker": "LUV", "filing_date": dates[60], "period_end": dates[55], "shares_outstanding": 746.0},
            {"ticker": "LUV", "filing_date": dates[120], "period_end": dates[115], "shares_outstanding": 747_000_000.0},
            # GSL: two agreeing values (9.9M, 10M) -> 10,000 (1e3 drop) -> 10.2M
            {"ticker": "GSL", "filing_date": dates[2], "period_end": dates[0], "shares_outstanding": 9_900_000.0},
            {"ticker": "GSL", "filing_date": dates[5], "period_end": dates[3], "shares_outstanding": 10_000_000.0},
            {"ticker": "GSL", "filing_date": dates[60], "period_end": dates[55], "shares_outstanding": 10_000.0},
            {"ticker": "GSL", "filing_date": dates[120], "period_end": dates[115], "shares_outstanding": 10_200_000.0},
            # CENN: two agreeing values (1.66M, 1.67M) -> 1.6667 (1e6 drop) -> 1.68M
            {"ticker": "CENN", "filing_date": dates[2], "period_end": dates[0], "shares_outstanding": 1_660_000.0},
            {"ticker": "CENN", "filing_date": dates[5], "period_end": dates[3], "shares_outstanding": 1_670_000.0},
            {"ticker": "CENN", "filing_date": dates[60], "period_end": dates[55], "shares_outstanding": 1.6667},
            {"ticker": "CENN", "filing_date": dates[120], "period_end": dates[115], "shares_outstanding": 1_680_000.0},
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
    )
    counts = mcap.attrs["mcap_sanity_counts"]

    assert counts["unit_scale_dropped_events"] == 3
    # During days 60..119 the prior valid filing carries forward instead of the glitched value
    assert np.allclose(shares.iloc[60:120]["LUV"].to_numpy(), 744_000_000.0)
    assert np.allclose(shares.iloc[60:120]["GSL"].to_numpy(), 10_000_000.0)
    assert np.allclose(shares.iloc[60:120]["CENN"].to_numpy(), 1_670_000.0)


def test_cause5_extreme_cap_and_high_price():
    """Verify 5000x ADV_63d fall-through and >$10,000 raw close guard (DGLY/AEZS/RUBI/CEO/TM/TSM vs BRK.A)."""
    dates = pd.bdate_range("2012-01-03", periods=30)
    # DGLY, AEZS, RUBI have raw_close > $10,000 and are NOT in REAL_HIGH_PRICE_TICKERS -> skip share sources -> proxy
    # CEO has normal price ($100) and ADV=$100k, filed implies $1T (> 5000 * $100k = $500M) -> falls through to share_class ($200M)
    # BRK.A has raw_close=$120,000 and IS in REAL_HIGH_PRICE_TICKERS -> kept!
    spec = {
        "DGLY": (50_000.0, 2.0),       # DV = $100k
        "AEZS": (94_800.0, 1.0),       # DV = $94.8k
        "RUBI": (25_000.0, 4.0),       # DV = $100k
        "CEO": (100.0, 1_000.0),       # DV = $100k; 5000*ADV = $500M
        "BRK.A": (120_000.0, 100.0),   # DV = $12M; 1M shares -> $120B (ratio 10,000? Use 500 vol -> DV=$60M -> ratio 2000)
    }
    spec["BRK.A"] = (120_000.0, 500.0)  # DV = $60M; 1M shares -> $120B = 2000 * ADV (< 5000)
    panels = build_return_panels(_make_prices(dates, spec))
    assert "BRK.A" in REAL_HIGH_PRICE_TICKERS

    is_events = pd.DataFrame(
        [
            {"ticker": "DGLY", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 1_000_000.0},
            {"ticker": "AEZS", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 27_700_000.0},
            {"ticker": "RUBI", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 100_000.0},
            {"ticker": "CEO", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 10_000_000_000.0},  # $1T > 5000 * $100k
            {"ticker": "BRK.A", "filing_date": dates[0], "period_end": dates[0], "shares_outstanding": 1_000_000.0},
        ]
    )
    sch = pd.DataFrame(
        [
            # Valid fallback share_class for CEO: 2M shares -> $200M <= 5000 * $100k
            {"queried_ticker": "CEO", "queried_date": dates[0].strftime("%Y-%m-%d"), "quarter": "2012Q1", "status": "ok", "share_class_shares_outstanding": 2_000_000.0, "weighted_shares_outstanding": 2_000_000.0, "lake_cik": "0000005001", "returned_cik": "0000005001"},
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
        share_class_history=sch,
    )
    src = mcap.attrs["share_source"]
    counts = mcap.attrs["mcap_sanity_counts"]

    # High-price unlisted names skip share sources and fall to proxy after ADV warmup (day 14+)
    for tk in ("DGLY", "AEZS", "RUBI"):
        assert np.all(src.iloc[:14][tk].to_numpy() == "none")
        assert np.all(src.iloc[14:][tk].to_numpy() == "proxy")
    assert counts["high_price_skipped_cells"] == 3 * len(dates)

    # CEO: once ADV_63d exists (day 14+), extreme filed ($1T) is skipped and falls through to share_class ($200M)
    assert counts["extreme_cap_skipped_cells"] == len(dates) - 14
    assert np.all(src.iloc[14:]["CEO"].to_numpy() == "share_class")
    assert np.allclose(mcap.iloc[14:]["CEO"].to_numpy(), 200_000_000.0)

    # Listed high-price BRK.A is kept on filed
    assert np.all(src["BRK.A"].to_numpy() == "filed")
    assert np.allclose(mcap["BRK.A"].to_numpy(), 120_000_000_000.0)


def test_cause5_cik_change_same_company():
    """Verify XOM same-company CIK update keeps filed count while different-company CIK still skips filed."""
    dates = pd.bdate_range("2011-04-01", "2011-06-30")
    panels = build_return_panels(_make_prices(dates, {"XOM": (85.0, 5_000_000.0), "REUS": (20.0, 500_000.0)}))
    tickers = pd.DataFrame(
        [
            {"ticker": "XOM", "type": "CS", "cik": "0002115436", "name": "ExxonMobil Holdings Corporation"},
            {"ticker": "REUS", "type": "CS", "cik": "0000111111", "name": "New Alpha Corp"},
        ]
    )
    edgar = pd.DataFrame(
        [
            {"cik": "0000034088", "company_name": "Exxon Mobil Corporation", "accession": "x1", "form": "10-K", "is_amendment": False, "filing_date": "2011-02-25", "as_of_date": "2011-01-31", "class_label": "common", "shares_raw": 4_950_000_000.0, "source": "xbrl_dei", "parse_method": "t", "rejected": False, "reject_reason": ""},
            {"cik": "0000999999", "company_name": "Old Beta Industries Inc.", "accession": "b1", "form": "10-K", "is_amendment": False, "filing_date": "2011-02-25", "as_of_date": "2011-01-31", "class_label": "common", "shares_raw": 15_000_000.0, "source": "xbrl_dei", "parse_method": "t", "rejected": False, "reject_reason": ""},
        ]
    )
    is_events = pd.DataFrame(
        [
            {"ticker": "XOM", "filing_date": dates[0], "period_end": pd.Timestamp("2011-03-31"), "shares_outstanding": 4_900_000_000.0},
            {"ticker": "REUS", "filing_date": dates[0], "period_end": pd.Timestamp("2011-03-31"), "shares_outstanding": 50_000_000.0},
        ]
    )
    sch = pd.DataFrame(
        [
            {"queried_ticker": "XOM", "queried_date": "2011-04-01", "quarter": "2011Q2", "status": "ok", "share_class_shares_outstanding": 8_019_000_000.0, "weighted_shares_outstanding": 8_019_000_000.0, "lake_cik": "0002115436", "returned_cik": "0000034088"},
            {"queried_ticker": "REUS", "queried_date": "2011-04-01", "quarter": "2011Q2", "status": "ok", "share_class_shares_outstanding": 12_000_000.0, "weighted_shares_outstanding": 12_000_000.0, "lake_cik": "0000111111", "returned_cik": "0000999999"},
        ]
    )

    mcap, shares = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        share_class_history=sch,
        edgar_pit_shares=edgar,
    )
    src = mcap.attrs["share_source"]
    counts = mcap.attrs["mcap_sanity_counts"]

    # XOM keeps filed (not skipped) because normalized names both equal EXXONMOBIL; under statutory EDGAR is first
    assert np.all(src["XOM"].to_numpy() == "edgar")
    assert np.allclose(shares["XOM"].to_numpy(), 4_950_000_000.0)
    assert counts["cik_same_company_kept_cells"] == len(dates)
    # REUS has different company names -> filed skipped -> falls to edgar (Old Beta CIK 0000999999)
    assert counts["cik_differ_filed_skipped_cells"] == len(dates)
    assert np.all(src["REUS"].to_numpy() == "edgar")
    assert np.allclose(shares["REUS"].to_numpy(), 15_000_000.0)
