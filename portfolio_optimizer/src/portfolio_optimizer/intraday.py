"""Fast intraday exception re-solve engine with reduced-universe pooling, proposal attribution, and per-account rate limiting."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .analytics import OptimizationResult, run_optimization
from .config import BookType, OptimizationConfig
from .data_loader import RiskModelData, build_proxy_benchmark


@dataclass
class IntradayTrigger:
    """Describes the intraday exception event that initiated a fast re-solve."""

    trigger_type: str        # GROSS_BREACH | SHORT_SQUEEZE | RECALL | TE_BREACH | CASH_FLOW | MANUAL
    description: str
    affected_tickers: list[str] = field(default_factory=list)
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


@dataclass
class IntradayProposal:
    """Actionable intraday rebalance proposal with trigger context, per-trade tax/cost/risk deltas, and binding constraints."""

    account_id: str
    trigger: IntradayTrigger
    created_at_utc: str
    solve_time_sec: float
    full_universe_size: int
    reduced_universe_size: int
    rate_limited: bool
    rate_limit_reason: str
    trades_proposal_df: pd.DataFrame
    binding_constraints_df: pd.DataFrame
    summary: dict[str, Any]
    result: OptimizationResult | None = None


def _select_intraday_universe(
    risk_data: RiskModelData,
    cfg: OptimizationConfig,
    w0: np.ndarray,
    w_b: np.ndarray,
    alpha: np.ndarray | None,
    affected_tickers: list[str],
    recalled_tickers: list[str] | set[str] | None,
    pool_size: int,
) -> np.ndarray:
    """Build compact intraday universe: all current holdings + affected/recalled tickers + top benchmark/alpha/liquid substitutes."""
    n = risk_data.n_assets
    if n <= pool_size:
        return np.arange(n, dtype=int)

    keep: set[int] = set()
    idx_map = risk_data.ticker_to_idx

    # Mandatory: current holdings, locked weights, affected trigger tickers, recalled tickers
    mandatory: set[int] = set(np.where(np.abs(w0) > 1e-8)[0].tolist())
    for t in list(affected_tickers) + list(recalled_tickers or ()) + list(cfg.constraints.locked_weights.keys()):
        tu = str(t).strip().upper()
        if tu in idx_map:
            mandatory.add(idx_map[tu])

    keep: set[int] = set(mandatory)
    # If mandatory holdings already fill or exceed pool_size, return mandatory set without adding extra names
    if len(keep) >= pool_size:
        return np.array(sorted(keep), dtype=int)

    # Otherwise, build candidate extras up to exact `pool_size`
    extra_budget = pool_size - len(keep)
    extras: list[int] = []
    seen: set[int] = set(keep)

    def _add_candidates(indices: Any, quota: int) -> None:
        added = 0
        for i in indices:
            ii = int(i)
            if ii in seen:
                continue
            seen.add(ii)
            extras.append(ii)
            added += 1
            if added >= quota or len(extras) >= extra_budget:
                break

    # Top benchmark weights for low-TE cash deployment / substitute matching
    bm_order = [int(i) for i in np.argsort(-w_b) if w_b[int(i)] > 1e-9]
    _add_candidates(bm_order, max(20, extra_budget // 2))

    # Top alpha candidates (long and short)
    if alpha is not None and np.any(np.abs(alpha) > 1e-12) and len(extras) < extra_budget:
        al_quota = max(15, extra_budget // 3)
        _add_candidates(np.argsort(-alpha), al_quota)
        if cfg.constraints.book_type != BookType.LONG_ONLY and len(extras) < extra_budget:
            _add_candidates(np.argsort(alpha), al_quota)

    # Fill remaining budget up to exact `pool_size` with most liquid stocks
    if len(extras) < extra_budget:
        _add_candidates(np.argsort(-risk_data.adv_usd_21d), extra_budget - len(extras))

    keep.update(extras[:extra_budget])
    return np.array(sorted(keep), dtype=int)


def _build_per_trade_impact_table(
    res: OptimizationResult,
    risk_data_sub: RiskModelData,
) -> pd.DataFrame:
    """Annotate each proposed trade with tax cost, trading cost, and incremental total/active risk contribution."""
    tdf = res.trades_df.copy()
    if tdf.empty:
        return pd.DataFrame(
            columns=[
                "ticker", "side", "weight_delta", "notional_usd", "est_shares",
                "trading_cost_usd", "tax_cost_usd", "marginal_vol_change_bps", "marginal_te_change_bps",
                "pct_adv_21d", "crowding_tier",
            ]
        )

    w0 = res.w_init
    w_opt = res.w_opt
    w_b = res.w_bm
    has_bm = bool(np.any(np.abs(w_b) > 1e-12))

    # Midpoint gradient for additive Euler-like attribution of vol/TE change per trade: (MCTR(w_mid))_i * dw_i
    w_mid = 0.5 * (w0 + w_opt)
    vol_mid = risk_data_sub.portfolio_vol(w_mid)
    mctr_vol = risk_data_sub.sigma_times(w_mid) / vol_mid if vol_mid > 1e-12 else np.zeros(risk_data_sub.n_assets)

    if has_bm:
        wa_mid = w_mid - w_b
        te_mid = risk_data_sub.portfolio_vol(wa_mid)
        mctr_te = risk_data_sub.sigma_times(wa_mid) / te_mid if te_mid > 1e-12 else np.zeros(risk_data_sub.n_assets)
    else:
        mctr_te = np.full(risk_data_sub.n_assets, np.nan)

    # Tax cost per ticker from tax_lots_trades
    tax_cost_by_ticker: dict[str, float] = {}
    lt_df = res.tax_audit.get("tax_lots_trades", pd.DataFrame())
    if isinstance(lt_df, pd.DataFrame) and not lt_df.empty:
        tax_cost_by_ticker = lt_df.groupby("ticker")["tax_impact_usd"].sum().to_dict()

    rows = []
    for _, r in tdf.iterrows():
        t = str(r["ticker"])
        ti = risk_data_sub.ticker_to_idx[t]
        dw = float(r["weight_delta"])
        rows.append(
            {
                "ticker": t,
                "side": str(r["side"]),
                "weight_delta": dw,
                "notional_usd": float(r["notional_usd"]),
                "est_shares": float(r["est_shares"]),
                "trading_cost_usd": float(r["total_cost_usd"]),
                "tax_cost_usd": float(tax_cost_by_ticker.get(t, 0.0)),
                "marginal_vol_change_bps": float(mctr_vol[ti] * dw * 10_000.0),
                "marginal_te_change_bps": float(mctr_te[ti] * dw * 10_000.0) if np.isfinite(mctr_te[ti]) else np.nan,
                "pct_adv_21d": float(r["pct_adv_21d"]),
                "crowding_tier": str(r["crowding_tier"]),
            }
        )
    return pd.DataFrame(rows)


class IntradaySessionManager:
    """Manages fast intraday exception re-solves with fixed daily risk model and per-account rate limiting."""

    def __init__(self, risk_data: RiskModelData) -> None:
        self.risk_data = risk_data
        self._last_proposal_monotonic: dict[str, float] = {}

    def seconds_until_allowed(self, account_id: str, min_interval_seconds: int, now_monotonic: float | None = None) -> float:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        last = self._last_proposal_monotonic.get(account_id)
        if last is None or min_interval_seconds <= 0:
            return 0.0
        elapsed = now - last
        return max(0.0, float(min_interval_seconds) - elapsed)

    def reset_rate_limit(self, account_id: str | None = None) -> None:
        if account_id is None:
            self._last_proposal_monotonic.clear()
        else:
            self._last_proposal_monotonic.pop(account_id, None)

    def propose(
        self,
        account_id: str,
        cfg: OptimizationConfig,
        trigger: IntradayTrigger,
        initial_weights: pd.Series | np.ndarray | dict[str, float] | None = None,
        benchmark_weights: pd.Series | np.ndarray | dict[str, float] | None = None,
        custom_alpha: pd.Series | np.ndarray | None = None,
        tax_lots: Any = None,
        recent_loss_sales: pd.DataFrame | None = None,
        recent_trades: pd.DataFrame | None = None,
        locate_caps: dict[str, float] | None = None,
        recalled_tickers: list[str] | set[str] | None = None,
        bypass_rate_limit: bool = False,
        now_monotonic: float | None = None,
    ) -> IntradayProposal:
        """Run a reduced-universe intraday re-solve and return a structured proposal with trigger & trade explanations."""
        now_ts = datetime.now(timezone.utc).isoformat()
        now_mono = time.monotonic() if now_monotonic is None else float(now_monotonic)
        min_int = int(cfg.intraday.min_interval_seconds)

        if not bypass_rate_limit:
            wait_sec = self.seconds_until_allowed(account_id, min_int, now_monotonic=now_mono)
            if wait_sec > 0.0:
                return IntradayProposal(
                    account_id=account_id,
                    trigger=trigger,
                    created_at_utc=now_ts,
                    solve_time_sec=0.0,
                    full_universe_size=self.risk_data.n_assets,
                    reduced_universe_size=0,
                    rate_limited=True,
                    rate_limit_reason=f"Rate-limited for account '{account_id}': {wait_sec:.1f}s remaining in {min_int}s cooldown.",
                    trades_proposal_df=pd.DataFrame(),
                    binding_constraints_df=pd.DataFrame(),
                    summary={"rate_limited": True, "wait_seconds": wait_sec},
                    result=None,
                )

        t0 = time.perf_counter()
        rd = self.risk_data

        # Resolve initial & benchmark vectors on full universe to build the reduced candidate pool
        if benchmark_weights is not None:
            w_b_full = (
                pd.Series(benchmark_weights, dtype=np.float64).reindex(rd.tickers).fillna(0.0).to_numpy(dtype=np.float64)
                if not isinstance(benchmark_weights, np.ndarray)
                else np.asarray(benchmark_weights, dtype=np.float64)
            )
        else:
            w_b_full = build_proxy_benchmark(rd, cfg.benchmark_type, cfg.deduplicate_benchmark_cik).to_numpy(dtype=np.float64)

        if initial_weights is not None:
            w0_full = (
                pd.Series(initial_weights, dtype=np.float64).reindex(rd.tickers).fillna(0.0).to_numpy(dtype=np.float64)
                if not isinstance(initial_weights, np.ndarray)
                else np.asarray(initial_weights, dtype=np.float64)
            )
        else:
            w0_full = np.zeros(rd.n_assets, dtype=np.float64)

        # Include tax-lot tickers in w0_full detection so held lots are ALWAYS in the reduced universe
        if isinstance(tax_lots, pd.DataFrame) and not tax_lots.empty and "ticker" in tax_lots.columns:
            for t in tax_lots["ticker"].astype(str).str.strip().str.upper().unique():
                if t in rd.ticker_to_idx and abs(w0_full[rd.ticker_to_idx[t]]) < 1e-12:
                    w0_full[rd.ticker_to_idx[t]] = 1e-5  # sentinel to guarantee inclusion in pool

        alpha_full = None
        if custom_alpha is not None:
            alpha_full = (
                pd.Series(custom_alpha, dtype=np.float64).reindex(rd.tickers).fillna(0.0).to_numpy(dtype=np.float64)
                if not isinstance(custom_alpha, np.ndarray)
                else np.asarray(custom_alpha, dtype=np.float64)
            )

        pool_idx = _select_intraday_universe(
            rd,
            cfg,
            w0_full,
            w_b_full,
            alpha_full,
            trigger.affected_tickers,
            recalled_tickers,
            pool_size=max(50, int(cfg.intraday.candidate_pool_size)),
        )
        rd_sub = rd.subset(pool_idx)
        sub_bm = pd.Series(w_b_full[pool_idx], index=rd_sub.tickers)
        if sub_bm.sum() > 1e-9:
            sub_bm = sub_bm / sub_bm.sum()
        sub_init = (
            pd.Series(w0_full[pool_idx], index=rd_sub.tickers)
            if initial_weights is not None
            else None
        )
        sub_alpha = pd.Series(alpha_full[pool_idx], index=rd_sub.tickers) if alpha_full is not None else None

        res = run_optimization(
            rd_sub,
            cfg,
            initial_weights=sub_init,
            benchmark_weights=sub_bm if float(sub_bm.sum()) > 1e-9 else None,
            custom_alpha=sub_alpha,
            tax_lots=tax_lots,
            recent_loss_sales=recent_loss_sales,
            recent_trades=recent_trades,
            locate_caps=locate_caps,
            recalled_tickers=recalled_tickers,
            account_id=account_id,
            warm_start=bool(cfg.intraday.use_warm_start),
        )
        total_elapsed = time.perf_counter() - t0
        self._last_proposal_monotonic[account_id] = now_mono

        trades_prop = _build_per_trade_impact_table(res, rd_sub)
        binding_df = (
            res.constraints_report[res.constraints_report["binding"]].reset_index(drop=True)
            if not res.constraints_report.empty
            else pd.DataFrame()
        )

        # Midpoint-gradient per-trade attribution gap diagnostics (PO A-9 / statutory) computed on rd_sub
        vol_init_sub = rd_sub.portfolio_vol(res.w_init)
        vol_opt_sub = rd_sub.portfolio_vol(res.w_opt)
        attrib_vol_sum_bps = float(trades_prop["marginal_vol_change_bps"].sum()) if not trades_prop.empty else 0.0
        exact_vol_change_bps = float((vol_opt_sub - vol_init_sub) * 10_000.0)
        attrib_vol_gap_bps = float(attrib_vol_sum_bps - exact_vol_change_bps)

        has_bm_sub = bool(np.any(np.abs(res.w_bm) > 1e-12))
        if has_bm_sub:
            te_init_sub = rd_sub.portfolio_vol(res.w_init - res.w_bm)
            te_opt_sub = rd_sub.portfolio_vol(res.w_opt - res.w_bm)
            attrib_te_sum_bps = float(trades_prop["marginal_te_change_bps"].sum()) if not trades_prop.empty else 0.0
            exact_te_change_bps = float((te_opt_sub - te_init_sub) * 10_000.0)
            attrib_te_gap_bps = float(attrib_te_sum_bps - exact_te_change_bps)
        else:
            attrib_te_sum_bps = float("nan")
            exact_te_change_bps = float("nan")
            attrib_te_gap_bps = float("nan")

        summary = {
            "rate_limited": False,
            "trigger_type": trigger.trigger_type,
            "trigger_description": trigger.description,
            "status": res.status,
            "solver_used": res.solver_used,
            "solve_time_sec": total_elapsed,
            "n_trades": int(len(trades_prop)),
            "total_trading_cost_usd": float(trades_prop["trading_cost_usd"].sum()) if not trades_prop.empty else 0.0,
            "total_tax_cost_usd": float(trades_prop["tax_cost_usd"].sum()) if not trades_prop.empty else 0.0,
            "net_tax_alpha_usd": float(res.kpis["net_tax_alpha_usd"]),
            "initial_vol_pct": res.kpis["initial_total_vol"] * 100.0,
            "post_vol_pct": res.kpis["total_vol"] * 100.0,
            "initial_te_pct": res.kpis["initial_active_te"] * 100.0 if np.isfinite(res.kpis["initial_active_te"]) else np.nan,
            "post_te_pct": res.kpis["active_te"] * 100.0 if np.isfinite(res.kpis["active_te"]) else np.nan,
            "attrib_vol_sum_bps": attrib_vol_sum_bps,
            "exact_vol_change_bps": exact_vol_change_bps,
            "attrib_vol_gap_bps": attrib_vol_gap_bps,
            "attrib_te_sum_bps": attrib_te_sum_bps,
            "exact_te_change_bps": exact_te_change_bps,
            "attrib_te_gap_bps": attrib_te_gap_bps,
            "n_binding_constraints": int(len(binding_df)),
        }

        return IntradayProposal(
            account_id=account_id,
            trigger=trigger,
            created_at_utc=now_ts,
            solve_time_sec=total_elapsed,
            full_universe_size=rd.n_assets,
            reduced_universe_size=rd_sub.n_assets,
            rate_limited=False,
            rate_limit_reason="",
            trades_proposal_df=trades_prop,
            binding_constraints_df=binding_df,
            summary=summary,
            result=res,
        )
