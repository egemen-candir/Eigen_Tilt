"""Tests for split-adjusted dividends, total returns, and PIT fundamental comparative-row guards."""

from __future__ import annotations

import numpy as np
import pandas as pd

from us_risk_model.corporate_actions import (
    adjust_dividends_for_splits,
    align_events_to_daily,
    build_pit_balance_sheet_events,
    build_pit_income_statement_events,
    build_return_panels,
)
from us_risk_model.descriptors import build_style_exposures


def test_forward_split_adjustment_of_unadjusted_dividends():
    # AAPL paid $0.82 pre-split on 2020-08-07, then split 4-for-1 on 2020-08-31,
    # then paid $0.205 post-split on 2020-11-06.
    divs = pd.DataFrame(
        [
            {"ticker": "AAPL", "ex_dividend_date": "2020-08-07", "cash_amount": 0.82, "currency": "USD"},
            {"ticker": "AAPL", "ex_dividend_date": "2020-11-06", "cash_amount": 0.205, "currency": "USD"},
        ]
    )
    splits = pd.DataFrame(
        [
            {"ticker": "AAPL", "execution_date": "2020-08-31", "split_from": 1, "split_to": 4},
        ]
    )
    adj = adjust_dividends_for_splits(divs, splits)
    row_pre = adj[adj["ex_dividend_date"] == pd.Timestamp("2020-08-07")].iloc[0]
    row_post = adj[adj["ex_dividend_date"] == pd.Timestamp("2020-11-06")].iloc[0]

    assert np.isclose(row_pre["forward_split_factor"], 4.0)
    assert np.isclose(row_pre["adj_cash_amount"], 0.205)
    assert np.isclose(row_post["forward_split_factor"], 1.0)
    assert np.isclose(row_post["adj_cash_amount"], 0.205)


def test_total_return_includes_split_adjusted_dividend():
    # Stock closes at 100 on day 1, drops by $2 dividend to 98 on ex-date day 2
    # (pre-split dividend was $4, followed by a 2-for-1 split on day 4 so adj_div = $2).
    # True economic total return on day 2 should be exactly 0.0%.
    dates = pd.bdate_range("2025-01-02", periods=5)
    prices = pd.DataFrame(
        [
            {"date": dates[0], "ticker": "XYZ", "open": 100, "high": 101, "low": 99, "close": 100.0, "volume": 1e6},
            {"date": dates[1], "ticker": "XYZ", "open": 98, "high": 99, "low": 97, "close": 98.0, "volume": 1e6},
            {"date": dates[2], "ticker": "XYZ", "open": 98, "high": 100, "low": 98, "close": 99.0, "volume": 1e6},
            {"date": dates[3], "ticker": "XYZ", "open": 99, "high": 100, "low": 99, "close": 100.0, "volume": 1e6},
            {"date": dates[4], "ticker": "XYZ", "open": 100, "high": 102, "low": 100, "close": 101.0, "volume": 1e6},
        ]
    )
    divs = pd.DataFrame([{"ticker": "XYZ", "ex_dividend_date": dates[1], "cash_amount": 4.0, "currency": "USD"}])
    splits = pd.DataFrame([{"ticker": "XYZ", "execution_date": dates[3], "split_from": 1, "split_to": 2}])
    tsy = pd.DataFrame([{"date": d, "yield_3_month": 0.0} for d in dates])

    panels = build_return_panels(prices, dividends_df=divs, splits_df=splits, treasury_df=tsy)
    assert np.isclose(panels.adj_dividends.loc[dates[1], "XYZ"], 2.0)
    assert np.isclose(panels.total_returns.loc[dates[1], "XYZ"], 0.0, atol=1e-10)


def test_pit_balance_sheet_comparative_row_guard():
    # Filing 1 on 2025-05-01 reports Q1 2025 equity = 100.
    # Filing 2 on 2026-05-01 reports BOTH Q1 2026 equity = 150 AND comparative Q1 2025 equity = 102
    # (even if the comparative row appears AFTER the Q1 2026 row in raw API order!).
    bs = pd.DataFrame(
        [
            {
                "ticker": "ABC",
                "period_end": "2025-03-31",
                "filing_date": "2025-05-01",
                "total_equity_attributable_to_parent": 100.0,
                "total_assets": 200.0,
                "debt_current": 10.0,
                "long_term_debt_and_capital_lease_obligations": 40.0,
                "total_liabilities": 100.0,
                "cash_and_equivalents": 20.0,
            },
            {
                "ticker": "ABC",
                "period_end": "2026-03-31",
                "filing_date": "2026-05-01",
                "total_equity_attributable_to_parent": 150.0,
                "total_assets": 280.0,
                "debt_current": 12.0,
                "long_term_debt_and_capital_lease_obligations": 48.0,
                "total_liabilities": 130.0,
                "cash_and_equivalents": 35.0,
            },
            # Comparative older period appearing in the 2026-05-01 filing!
            {
                "ticker": "ABC",
                "period_end": "2025-03-31",
                "filing_date": "2026-05-01",
                "total_equity_attributable_to_parent": 102.0,
                "total_assets": 202.0,
                "debt_current": 10.0,
                "long_term_debt_and_capital_lease_obligations": 40.0,
                "total_liabilities": 100.0,
                "cash_and_equivalents": 20.0,
            },
        ]
    )
    events = build_pit_balance_sheet_events(bs)
    dates = pd.DatetimeIndex(["2025-04-15", "2025-05-15", "2026-04-15", "2026-05-15"])
    aligned = align_events_to_daily(events, "filing_date", "book_equity", dates, pd.Index(["ABC"]))

    # Before first filing -> NaN (no look-ahead)
    assert np.isnan(aligned.loc["2025-04-15", "ABC"])
    # After 2025 filing -> 100 (NOT 102 restatement from 2026!)
    assert np.isclose(aligned.loc["2025-05-15", "ABC"], 100.0)
    assert np.isclose(aligned.loc["2026-04-15", "ABC"], 100.0)
    # After 2026 filing -> 150 (NOT overwritten by comparative 102 row!)
    assert np.isclose(aligned.loc["2026-05-15", "ABC"], 150.0)


def test_pit_income_statement_ttm_and_comparative_guard():
    # 5 consecutive quarters + comparative row on the 5th filing date
    rows = [
        ("2024-03-31", "2024-05-01", 10.0),
        ("2024-06-30", "2024-08-01", 11.0),
        ("2024-09-30", "2024-11-01", 12.0),
        ("2024-12-31", "2025-02-15", 13.0),  # First full 4Q TTM = 10+11+12+13 = 46
        ("2025-03-31", "2025-05-01", 20.0),  # New 4Q TTM = 11+12+13+20 = 56
        ("2024-03-31", "2025-05-01", 10.5),  # Comparative prior-year row in Q1 2025 filing
    ]
    is_df = pd.DataFrame(
        [
            {
                "ticker": "ABC",
                "period_end": pe,
                "filing_date": fd,
                "timeframe": "quarterly",
                "revenue": rev * 10.0,
                "gross_profit": rev * 5.0,
                "operating_income": rev * 2.0,
                "net_income_loss_attributable_common_shareholders": rev,
                "ebitda": rev * 2.5,
                "diluted_shares_outstanding": 1_000_000.0,
            }
            for pe, fd, rev in rows
        ]
    )
    events = build_pit_income_statement_events(is_df)
    ev_feb = events[events["filing_date"] == pd.Timestamp("2025-02-15")].iloc[0]
    ev_may = events[events["filing_date"] == pd.Timestamp("2025-05-01")].iloc[0]

    assert np.isclose(ev_feb["ttm_net_income"], 46.0)
    assert np.isclose(ev_may["ttm_net_income"], 56.0)


def test_reverse_split_penny_stock_does_not_inflate_mcap_or_bypass_price_floor():
    from us_risk_model.corporate_actions import compute_pit_market_cap_and_shares

    # Penny stock trading at $0.50 raw in 2024 that does a 1-for-1000 reverse split in 2025
    # and massively dilutes shares from 10 (split-adj) to 2,000,000 by 2026.
    dates = pd.bdate_range("2024-06-03", periods=5)
    prices = pd.DataFrame(
        [
            {"date": d, "ticker": "PENNY", "open": 500.0, "high": 510.0, "low": 490.0, "close": 500.0, "volume": 100.0}
            for d in dates
        ]
    )
    splits = pd.DataFrame(
        [{"ticker": "PENNY", "execution_date": "2025-01-15", "split_from": 1000.0, "split_to": 1.0}]
    )
    is_events = pd.DataFrame(
        [
            {
                "ticker": "PENNY",
                "filing_date": pd.Timestamp("2024-05-01"),
                "period_end": pd.Timestamp("2024-03-31"),
                "shares_outstanding": 1000.0,  # True 2024 split-adj shares => $500k MCap!
            }
        ]
    )
    # 2026 anchor after massive dilution: 2,000,000 shares
    ratios = pd.DataFrame([{"ticker": "PENNY", "price": 0.30, "market_cap": 600_000.0}])
    tickers = pd.DataFrame([{"ticker": "PENNY", "type": "CS", "weighted_shares_outstanding": 2_000_000.0}])

    panels = build_return_panels(prices, splits_df=splits)
    # Raw historical price must recover $0.50 (NOT $500!)
    assert np.isclose(panels.raw_close.loc[dates[0], "PENNY"], 0.50)

    pit_mcap, pit_shares = compute_pit_market_cap_and_shares(
        panels.close,
        is_events,
        ratios_df=ratios,
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
    )
    # True 2024 MCap is ~$500k, NOT $1B+ from 2026 post-dilution anchor shares!
    assert pit_mcap.loc[dates[0], "PENNY"] < 1_000_000.0


def test_adr_ordinary_shares_normalized_to_ads_units():
    from us_risk_model.corporate_actions import compute_pit_market_cap_and_shares

    # ADR trading at $100/ADS with 2.5B ADS outstanding ($250B MCap),
    # while SEC 20-F reports 20B ordinary shares (8:1 ADR ratio).
    dates = pd.bdate_range("2025-01-02", periods=4)
    prices = pd.DataFrame(
        [{"date": d, "ticker": "BABA", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1e7} for d in dates]
    )
    is_events = pd.DataFrame(
        [
            {
                "ticker": "BABA",
                "filing_date": pd.Timestamp("2024-06-01"),
                "period_end": pd.Timestamp("2024-03-31"),
                "shares_outstanding": 20_000_000_000.0,
            }
        ]
    )
    tickers = pd.DataFrame([{"ticker": "BABA", "type": "ADRC", "weighted_shares_outstanding": 2_500_000_000.0}])

    panels = build_return_panels(prices)
    pit_mcap, pit_shares = compute_pit_market_cap_and_shares(
        panels.close, is_events, tickers_df=tickers, forward_split_factors=panels.forward_split_factors, raw_close=panels.raw_close
    )
    assert np.isclose(pit_shares.loc[dates[-1], "BABA"], 2_500_000_000.0, rtol=1e-4)
    assert np.isclose(pit_mcap.loc[dates[-1], "BABA"], 250_000_000_000.0, rtol=1e-4)


def test_shareless_delisted_adv_mcap_fallback_is_causal():
    from us_risk_model.corporate_actions import compute_pit_market_cap_and_shares

    dates = pd.bdate_range("2008-01-02", periods=30)
    rows = []
    for d in dates:
        # 25 known stocks with $10B MCap and $100M/day ADV => MCap/ADV = 100
        for i in range(25):
            rows.append({"date": d, "ticker": f"K{i:02d}", "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 2_000_000.0})
        # Delisted stock with zero vendor share count, trading $200M/day ADV
        rows.append({"date": d, "ticker": "DELIST", "open": 40.0, "high": 41.0, "low": 39.0, "close": 40.0, "volume": 5_000_000.0})
    prices = pd.DataFrame(rows)
    tickers = pd.DataFrame(
        [{"ticker": f"K{i:02d}", "type": "CS", "weighted_shares_outstanding": 200_000_000.0} for i in range(25)]
        + [{"ticker": "DELIST", "type": "CS", "weighted_shares_outstanding": np.nan}]
    )
    panels = build_return_panels(prices)
    known_is = pd.DataFrame(
        [
            {
                "ticker": f"K{i:02d}",
                "filing_date": dates[0],
                "period_end": dates[0],
                "shares_outstanding": 200_000_000.0,
            }
            for i in range(25)
        ]
    )
    pit_mcap, pit_shares = compute_pit_market_cap_and_shares(
        panels.close,
        known_is,
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
    )
    # Known stocks keep exact $10B MCap; DELIST gets ~$20B proxy MCap (200M * 100) while pit_shares stays NaN
    assert np.isclose(pit_mcap.loc[dates[-1], "K00"], 10_000_000_000.0, rtol=1e-4)
    assert np.isclose(pit_mcap.loc[dates[-1], "DELIST"], 20_000_000_000.0, rtol=1e-2)
    assert np.isnan(pit_shares.loc[dates[-1], "DELIST"])


def test_proxied_mcap_excluded_from_estimation_universe_and_counted():
    from us_risk_model.config import UniverseConfig
    from us_risk_model.corporate_actions import compute_pit_market_cap_and_shares
    from us_risk_model.descriptors import build_yearly_coverage_report
    from us_risk_model.universe import build_universe

    dates = pd.bdate_range("2008-01-02", periods=90)
    rows = []
    for d in dates:
        for i in range(25):
            rows.append({"date": d, "ticker": f"K{i:02d}", "open": 50.0, "high": 51.0, "low": 49.0, "close": 50.0, "volume": 2_000_000.0})
        rows.append({"date": d, "ticker": "DELIST", "open": 40.0, "high": 41.0, "low": 39.0, "close": 40.0, "volume": 5_000_000.0})
    prices = pd.DataFrame(rows)
    tickers = pd.DataFrame(
        [{"ticker": f"K{i:02d}", "type": "CS", "primary_exchange": "XNYS", "active": True, "weighted_shares_outstanding": 200_000_000.0} for i in range(25)]
        + [{"ticker": "DELIST", "type": "CS", "primary_exchange": "XNYS", "active": False, "weighted_shares_outstanding": np.nan}]
    )
    panels = build_return_panels(prices)
    known_is = pd.DataFrame(
        [
            {
                "ticker": f"K{i:02d}",
                "filing_date": dates[0],
                "period_end": dates[0],
                "shares_outstanding": 200_000_000.0,
            }
            for i in range(25)
        ]
    )
    pit_mcap, _ = compute_pit_market_cap_and_shares(
        panels.close,
        known_is,
        tickers_df=tickers,
        forward_split_factors=panels.forward_split_factors,
        raw_close=panels.raw_close,
        dollar_volume=panels.dollar_volume,
    )
    counts = pit_mcap.attrs["mcap_sanity_counts"]
    assert counts["proxied_mcap_tickers"] == 1
    assert counts["proxied_mcap_cells"] > 0

    univ = build_universe(
        tickers_df=tickers,
        close=panels.close,
        dollar_volume=panels.dollar_volume,
        pit_mcap=pit_mcap,
        returns=panels.total_returns,
        config=UniverseConfig(min_history_days=30),
        raw_close=panels.raw_close,
    )
    # statutory / A-14: DELIST enters coverage ONLY, strictly excluded from estimation regressions, and flagged
    assert bool(univ.coverage_mask.loc[dates[-1], "DELIST"]) is True
    assert bool(univ.estimation_mask.loc[dates[-1], "DELIST"]) is False
    assert bool(univ.estimation_mask.loc[dates[-1], "K00"]) is True
    assert bool(univ.metadata.loc["DELIST", "mcap_is_proxied"]) is True
    assert bool(univ.metadata.loc["K00", "mcap_is_proxied"]) is False

    rep = build_yearly_coverage_report(
        prices_df=prices,
        tickers_df=tickers,
        mcap_is_proxied=pit_mcap.attrs["mcap_is_proxied"],
        coverage_mask=univ.coverage_mask,
    )
    assert int(rep.loc[rep["year"] == 2008, "proxied_mcap_tickers_in_year"].iloc[0]) == 1
    assert float(rep.loc[rep["year"] == 2008, "proxied_mcap_pct_of_coverage"].iloc[0]) > 0.0


def test_short_interest_ordinary_split_adjustment_and_lag():
    dates = pd.bdate_range("2020-01-02", periods=40)
    tickers = ["ORD", "P_SPIN", "LAG"]
    prices = pd.DataFrame(
        [
            {"date": date, "ticker": ticker, "open": 20.0, "high": 20.0, "low": 20.0, "close": 20.0, "volume": 200_000.0, "vwap": 20.0, "transactions": 100.0}
            for date in dates
            for ticker in tickers
        ]
    )
    splits = pd.DataFrame(
        [
            {"id": "E1", "ticker": "ORD", "execution_date": dates[15], "split_from": 1.0, "split_to": 4.0},
            {"id": "P1", "ticker": "P_SPIN", "execution_date": dates[15], "split_from": 1000.0, "split_to": 1250.0},
        ]
    )
    panels = build_return_panels(prices, splits_df=splits)
    short_interest = pd.DataFrame(
        [
            {"ticker": "ORD", "settlement_date": dates[2], "short_interest": 100.0, "days_to_cover": 2.5},
            {"ticker": "ORD", "settlement_date": dates[20], "short_interest": 400.0, "days_to_cover": 3.0},
            {"ticker": "P_SPIN", "settlement_date": dates[2], "short_interest": 100.0, "days_to_cover": 4.0},
            {"ticker": "P_SPIN", "settlement_date": dates[20], "short_interest": 100.0, "days_to_cover": 5.0},
            {"ticker": "LAG", "settlement_date": dates[2], "short_interest": 100.0, "days_to_cover": 1.0},
            {"ticker": "LAG", "settlement_date": dates[-2], "short_interest": 200.0, "days_to_cover": 2.0},
        ]
    )
    pit_shares = pd.DataFrame(400_000_000.0, index=dates, columns=tickers)
    pit_mcap = pd.DataFrame(8_000_000_000.0, index=dates, columns=tickers)
    est_mask = pd.DataFrame(True, index=dates, columns=tickers)
    sector_map = pd.Series({ticker: "Industrials" for ticker in tickers})

    bundle = build_style_exposures(
        panels,
        pit_mcap,
        pit_shares,
        est_mask,
        sector_map,
        pd.DataFrame(),
        pd.DataFrame(),
        short_interest_df=short_interest,
        style_factors=[],
        include_dated_diagnostics=True,
        splits_df=splits,
    )
    latest = bundle.latest_diagnostics
    dated = bundle.dated_diagnostics
    assert dated is not None
    assert np.isclose(latest.loc["ORD", "short_interest_pct_shares"], 1e-6)
    assert np.isclose(dated["short_interest_pct_shares"].loc[dates[12], "ORD"], 1e-6)
    assert np.isclose(dated["short_interest_pct_shares"].loc[dates[-1], "ORD"], 1e-6)
    assert np.isclose(latest.loc["ORD", "short_interest_change_pct"], 0.0)
    assert np.isclose(dated["short_interest_change_pct"].loc[dates[-1], "ORD"], 0.0)
    assert np.isclose(dated["days_to_cover"].loc[dates[12], "ORD"], 2.5)
    assert np.isclose(latest.loc["ORD", "days_to_cover"], 3.0)
    assert np.isclose(latest.loc["P_SPIN", "short_interest_change_pct"], 0.0)
    assert np.isnan(latest.loc["LAG", "short_interest_change_pct"])
