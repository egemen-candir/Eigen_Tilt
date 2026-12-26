"""Fast vectorized multi-account, book-level (long / short / total) risk engine for live desks.

Caches B, F, D, and asset betas in contiguous NumPy arrays once at session open so
per-minute intraday updates across dozens or hundreds of accounts complete in milliseconds.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .portfolio_tools import RiskModelSnapshot


@dataclass
class BookMetrics:
    """Risk and factor exposure summary for a single book (long, short, or total)."""

    book: str                           # "long", "short", or "total"
    exposure_sum: float                 # sum(w) for this book
    gross_exposure: float               # sum(|w|) for this book
    n_positions: int
    beta: float                         # w^T raw_beta
    total_vol_ann: float
    factor_vol_ann: float
    specific_vol_ann: float
    factor_var_pct: float
    specific_var_pct: float
    tracking_error_ann: float | None    # populated when benchmark is provided (for total book)
    factor_exposures: dict[str, float]  # factor_name -> exposure
    top_contributors: list[dict[str, Any]]  # top-N tickers by CTR


@dataclass
class DeskShortTailAddon:
    """Opt-in calibrated desk TOTAL-risk (factor + specific) multiplier add-on for junk shorts.

    Base `B`, `F`, `D`, and official tracking error remain strictly untouched. When enabled for
    desk limit checks, scales TOTAL return volatility (both factor covariance and specific variance
    via PSD-preserving `diag(m)(B F B^T + D)diag(m)`) on flagged junk-profile (`Beta - Profitability`
    top decile) and/or crowded short positions. Sized from the 504-day OOS bias (`1.091` -> `1.09`).
    """

    junk_short_vol_multiplier: float = 1.09
    crowded_short_vol_multiplier: float = 1.0
    junk_quantile: float = 0.90
    short_positions_only: bool = True
    limit_check_only: bool = True
    label: str = "Known model limit: 504d junk-short total-risk add-on (1.09x, limit checks only)"

    @classmethod
    def recommended(cls) -> "DeskShortTailAddon":
        """Operator-confirmed statutory / statutory default (1.09x total risk on junk shorts)."""
        return cls(
            junk_short_vol_multiplier=1.09,
            crowded_short_vol_multiplier=1.0,
            junk_quantile=0.90,
            short_positions_only=True,
            limit_check_only=True,
            label="Known model limit: 504d junk-short total-risk add-on (1.09x, limit checks only)",
        )


# Backward-compatible alias
DeskSpecificRiskAddon = DeskShortTailAddon


@dataclass
class RegimeAlert:
    """Structured intraday volatility-regime alert when short-horizon risk exceeds medium-horizon risk."""

    scope: str                   # "market_factor" or account_id
    metric: str                  # "market_factor_vol", "total_vol", "short_vol", "tracking_error"
    medium_vol_ann: float
    short_vol_ann: float
    ratio: float
    threshold: float
    triggered: bool
    message: str


@dataclass
class AccountEvaluation:
    """Book-level risk evaluation for a single account."""

    account_id: str
    long_book: BookMetrics
    short_book: BookMetrics
    total_book: BookMetrics
    crowded_short_pct: float
    missing_tickers: list[str]
    addon_applied: bool = False
    addon_label: str | None = None
    addon_basis: str | None = None
    addon_flagged_short_pct: float = 0.0
    addon_vol_uplift_ann: float = 0.0
    base_total_vol_ann: float | None = None


class LiveRiskEngine:
    """Pre-indexed BLAS-vectorized risk evaluator with fixed intraday B, F, D."""

    def __init__(
        self,
        snapshot: RiskModelSnapshot,
        default_desk_addon: DeskShortTailAddon | None = None,
    ) -> None:
        self.run_id = snapshot.run_id
        self.as_of_date = snapshot.as_of_date
        self.default_desk_addon = default_desk_addon
        self.factor_names: list[str] = list(snapshot.factor_names)
        self.tickers: list[str] = list(snapshot.exposures_B.index)
        self.ticker_to_idx: dict[str, int] = {t: i for i, t in enumerate(self.tickers)}

        # Contiguous float64 arrays for fast BLAS matrix multiplies
        self.B: np.ndarray = np.ascontiguousarray(
            snapshot.exposures_B.loc[self.tickers, self.factor_names].to_numpy(dtype=np.float64)
        )
        self.F: np.ndarray = np.ascontiguousarray(
            snapshot.F_annual.loc[self.factor_names, self.factor_names].to_numpy(dtype=np.float64)
        )
        self.D: np.ndarray = np.ascontiguousarray(
            snapshot.specific_df.loc[self.tickers, "specific_var_annual"].to_numpy(dtype=np.float64)
        )

        meta = snapshot.metadata.reindex(self.tickers)
        self.raw_beta: np.ndarray = np.ascontiguousarray(
            pd.to_numeric(meta.get("raw_beta"), errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        )
        self.is_crowded: np.ndarray = np.ascontiguousarray(
            meta["is_crowded_short"].fillna(False).to_numpy(dtype=bool)
            if "is_crowded_short" in meta.columns
            else np.zeros(len(self.tickers), dtype=bool)
        )
        # Precompute composite junk-short score (Beta - Profitability) for optional C5 desk add-on
        f_idx = {f: i for i, f in enumerate(self.factor_names)}
        if "Beta" in f_idx and "Profitability" in f_idx:
            self.junk_short_score: np.ndarray = np.ascontiguousarray(
                self.B[:, f_idx["Beta"]] - self.B[:, f_idx["Profitability"]]
            )
        elif "Beta" in f_idx:
            self.junk_short_score = np.ascontiguousarray(self.B[:, f_idx["Beta"]])
        else:
            self.junk_short_score = np.zeros(len(self.tickers), dtype=np.float64)
        self.n_assets, self.n_factors = self.B.shape

    def _weights_to_matrix(
        self,
        accounts: Mapping[str, Mapping[str, float] | pd.Series],
    ) -> tuple[list[str], np.ndarray, dict[str, list[str]]]:
        account_ids = list(accounts.keys())
        M = len(account_ids)
        W = np.zeros((self.n_assets, M), dtype=np.float64)
        missing: dict[str, list[str]] = {}

        t2i = self.ticker_to_idx
        for col_i, acc_id in enumerate(account_ids):
            w_map = accounts[acc_id]
            items = w_map.items() if isinstance(w_map, Mapping) else w_map.items()
            miss_acc: list[str] = []
            for raw_t, val in items:
                fval = float(val)
                if abs(fval) <= 1e-15 or not np.isfinite(fval):
                    continue
                t = str(raw_t).strip().upper()
                idx = t2i.get(t)
                if idx is None:
                    miss_acc.append(t)
                else:
                    W[idx, col_i] += fval
            missing[acc_id] = miss_acc

        return account_ids, W, missing

    def _benchmark_vector(self, benchmark_weights: Mapping[str, float] | pd.Series | None) -> np.ndarray | None:
        if benchmark_weights is None:
            return None
        b = np.zeros(self.n_assets, dtype=np.float64)
        t2i = self.ticker_to_idx
        for raw_t, val in benchmark_weights.items():
            fval = float(val)
            if abs(fval) <= 1e-15 or not np.isfinite(fval):
                continue
            idx = t2i.get(str(raw_t).strip().upper())
            if idx is not None:
                b[idx] += fval
        return b

    def _eval_book_batch(
        self,
        book_name: str,
        W: np.ndarray,
        top_n: int,
        te_vec: np.ndarray | None = None,
        risk_scale_mat: np.ndarray | None = None,
    ) -> list[BookMetrics]:
        """Evaluate one book (long, short, or total) across all M accounts in a single BLAS pass.

        When `risk_scale_mat` is supplied, reported exposures and beta
        reflect true unscaled `W`, while factor + specific variances use `W_eff = W * risk_scale_mat`
        (exact PSD scaling `diag(m)(B F B^T + D)diag(m)`).
        """
        M = W.shape[1]
        X_rep = self.B.T @ W                               # (K, M) true unscaled exposures
        W_eff = W if risk_scale_mat is None else (W * risk_scale_mat)
        X_risk = X_rep if risk_scale_mat is None else (self.B.T @ W_eff)
        FX = self.F @ X_risk                               # (K, M)
        factor_var = np.maximum(np.sum(X_risk * FX, axis=0), 0.0)
        spec_var = np.maximum(np.sum((W_eff * W_eff) * self.D[:, None], axis=0), 0.0)
        total_var = factor_var + spec_var
        total_vol = np.sqrt(total_var)
        factor_vol = np.sqrt(factor_var)
        spec_vol = np.sqrt(spec_var)
        betas = self.raw_beta @ W                          # (M,)

        # Exact per-asset Euler CTR matrix under effective covariance (sums to total_vol)
        BFX = self.B @ FX                                  # (N, M)
        safe_vol = np.where(total_vol > 1e-12, total_vol, 1.0)
        scale_grad = 1.0 if risk_scale_mat is None else risk_scale_mat
        mctr_mat = np.where(
            total_vol[None, :] > 1e-12,
            scale_grad * (BFX + self.D[:, None] * W_eff) / safe_vol[None, :],
            0.0,
        )
        ctr_mat = W * mctr_mat

        results: list[BookMetrics] = []
        f_names = self.factor_names
        t_names = self.tickers

        for m in range(M):
            w_col = W[:, m]
            nz_idx = np.flatnonzero(np.abs(w_col) > 1e-12)
            tv = float(total_vol[m])
            tvar = float(total_var[m])

            top_contribs: list[dict[str, Any]] = []
            if len(nz_idx) > 0 and top_n > 0:
                ctr_nz = ctr_mat[nz_idx, m]
                k_take = min(top_n, len(nz_idx))
                if len(nz_idx) > k_take:
                    top_local = np.argpartition(ctr_nz, -k_take)[-k_take:]
                    top_local = top_local[np.argsort(ctr_nz[top_local])[::-1]]
                else:
                    top_local = np.argsort(ctr_nz)[::-1]
                for loc in top_local:
                    a_i = int(nz_idx[loc])
                    c_val = float(ctr_mat[a_i, m])
                    top_contribs.append(
                        {
                            "ticker": t_names[a_i],
                            "weight": float(w_col[a_i]),
                            "total_mctr": float(mctr_mat[a_i, m]),
                            "component_risk": c_val,
                            "pct_of_total_risk": (100.0 * c_val / tv) if tv > 1e-12 else 0.0,
                        }
                    )

            results.append(
                BookMetrics(
                    book=book_name,
                    exposure_sum=float(np.sum(w_col)),
                    gross_exposure=float(np.sum(np.abs(w_col))),
                    n_positions=int(len(nz_idx)),
                    beta=float(betas[m]),
                    total_vol_ann=tv,
                    factor_vol_ann=float(factor_vol[m]),
                    specific_vol_ann=float(spec_vol[m]),
                    factor_var_pct=(100.0 * float(factor_var[m]) / tvar) if tvar > 1e-12 else 0.0,
                    specific_var_pct=(100.0 * float(spec_var[m]) / tvar) if tvar > 1e-12 else 0.0,
                    tracking_error_ann=float(te_vec[m]) if te_vec is not None else None,
                    factor_exposures={f_names[k]: float(X_rep[k, m]) for k in range(self.n_factors)},
                    top_contributors=top_contribs,
                )
            )
        return results

    def _resolve_addon_scale(
        self,
        W_tot: np.ndarray,
        addon: DeskShortTailAddon | None,
    ) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray]:
        """Build per-asset total-risk scale matrices (factor + specific) for active statutory desk add-on."""
        if addon is None:
            return False, None, None, np.zeros(self.n_assets, dtype=bool)
        c_mult = max(float(addon.crowded_short_vol_multiplier), 1.0)
        j_mult = max(float(addon.junk_short_vol_multiplier), 1.0)
        if c_mult <= 1.0 + 1e-12 and j_mult <= 1.0 + 1e-12:
            return False, None, None, np.zeros(self.n_assets, dtype=bool)

        q_thr = float(np.quantile(self.junk_short_score, np.clip(addon.junk_quantile, 0.5, 0.99)))
        is_junk = (
            (self.junk_short_score >= q_thr)
            if float(np.std(self.junk_short_score)) > 1e-12
            else np.zeros(self.n_assets, dtype=bool)
        )
        mult_asset = np.ones(self.n_assets, dtype=np.float64)
        if c_mult > 1.0:
            mult_asset = np.where(self.is_crowded, np.maximum(mult_asset, c_mult), mult_asset)
        if j_mult > 1.0:
            mult_asset = np.where(is_junk, np.maximum(mult_asset, j_mult), mult_asset)
        flagged = mult_asset > 1.0 + 1e-12

        scale_short = np.broadcast_to(mult_asset[:, None], W_tot.shape).copy()
        if addon.short_positions_only:
            scale_tot = np.where(W_tot < -1e-12, mult_asset[:, None], 1.0)
        else:
            scale_tot = scale_short
        return True, scale_short, scale_tot, flagged

    def evaluate_books(
        self,
        accounts: Mapping[str, Mapping[str, float] | pd.Series],
        benchmark_weights: Mapping[str, float] | pd.Series | None = None,
        top_n_contributors: int = 10,
        desk_addon: DeskShortTailAddon | None = None,
    ) -> dict[str, Any]:
        """Evaluate long, short, and total books across all accounts in one vectorized pass."""
        t0 = time.perf_counter()
        account_ids, W_tot, missing = self._weights_to_matrix(accounts)
        if not account_ids:
            return {"accounts": {}, "summary_table": pd.DataFrame(), "elapsed_ms": 0.0}

        W_long = np.maximum(W_tot, 0.0)
        W_short = np.minimum(W_tot, 0.0)

        active_addon = desk_addon if desk_addon is not None else self.default_desk_addon
        addon_on, scale_short, scale_tot, addon_flagged = self._resolve_addon_scale(W_tot, active_addon)

        # Official active tracking error ALWAYS uses pure base B/F/D
        b_vec = self._benchmark_vector(benchmark_weights)
        te_tot: np.ndarray | None = None
        if b_vec is not None:
            W_act = W_tot - b_vec[:, None]
            X_act = self.B.T @ W_act
            FX_act = self.F @ X_act
            act_var = np.maximum(np.sum(X_act * FX_act, axis=0), 0.0) + np.maximum(
                np.sum((W_act * W_act) * self.D[:, None], axis=0), 0.0
            )
            te_tot = np.sqrt(act_var)

        scale_long = scale_tot if (addon_on and active_addon is not None and not active_addon.short_positions_only) else None
        long_list = self._eval_book_batch("long", W_long, top_n=top_n_contributors, risk_scale_mat=scale_long)
        short_list = self._eval_book_batch("short", W_short, top_n=top_n_contributors, risk_scale_mat=scale_short)
        total_list = self._eval_book_batch("total", W_tot, top_n=top_n_contributors, te_vec=te_tot, risk_scale_mat=scale_tot)

        # Compute base total vol & uplift when add-on is enabled
        X_base = self.B.T @ W_tot
        base_var = np.maximum(np.sum(X_base * (self.F @ X_base), axis=0), 0.0) + np.maximum(
            np.sum((W_tot * W_tot) * self.D[:, None], axis=0), 0.0
        )
        base_vol = np.sqrt(base_var)
        eff_vol = np.array([b.total_vol_ann for b in total_list], dtype=np.float64)
        uplift_vec = np.maximum(eff_vol - base_vol, 0.0) if addon_on else np.zeros(len(account_ids), dtype=np.float64)

        # Crowded & add-on-flagged short book % per account
        abs_short = np.abs(W_short)
        short_gross = np.sum(abs_short, axis=0)
        safe_sg = np.where(short_gross > 1e-12, short_gross, 1.0)
        crowded_short_gross = np.sum(abs_short[self.is_crowded, :], axis=0)
        crowded_pct = np.where(short_gross > 1e-12, 100.0 * crowded_short_gross / safe_sg, 0.0)
        flagged_short_gross = np.sum(abs_short[addon_flagged, :], axis=0) if addon_on else np.zeros_like(short_gross)
        flagged_pct = np.where(short_gross > 1e-12, 100.0 * flagged_short_gross / safe_sg, 0.0)

        out_accounts: dict[str, AccountEvaluation] = {}
        summary_rows: list[dict[str, Any]] = []
        addon_lbl = active_addon.label if (addon_on and active_addon is not None) else None
        addon_basis = "total_risk_factor_plus_specific" if addon_on else None
        for m, acc_id in enumerate(account_ids):
            ev = AccountEvaluation(
                account_id=acc_id,
                long_book=long_list[m],
                short_book=short_list[m],
                total_book=total_list[m],
                crowded_short_pct=float(crowded_pct[m]),
                missing_tickers=missing[acc_id],
                addon_applied=addon_on,
                addon_label=addon_lbl,
                addon_basis=addon_basis,
                addon_flagged_short_pct=float(flagged_pct[m]),
                addon_vol_uplift_ann=float(uplift_vec[m]),
                base_total_vol_ann=float(base_vol[m]),
            )
            out_accounts[acc_id] = ev
            summary_rows.append(
                {
                    "account_id": acc_id,
                    "gross_exposure": total_list[m].gross_exposure,
                    "net_exposure": total_list[m].exposure_sum,
                    "long_exposure": long_list[m].exposure_sum,
                    "short_exposure": short_list[m].exposure_sum,
                    "total_beta": total_list[m].beta,
                    "long_beta": long_list[m].beta,
                    "short_beta": short_list[m].beta,
                    "base_total_vol_ann": float(base_vol[m]),
                    "total_vol_ann": total_list[m].total_vol_ann,
                    "long_vol_ann": long_list[m].total_vol_ann,
                    "short_vol_ann": short_list[m].total_vol_ann,
                    "tracking_error_ann": total_list[m].tracking_error_ann,
                    "crowded_short_pct": float(crowded_pct[m]),
                    "addon_applied": addon_on,
                    "addon_basis": addon_basis,
                    "addon_vol_uplift_ann": float(uplift_vec[m]),
                }
            )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "accounts": out_accounts,
            "summary_table": pd.DataFrame(summary_rows),
            "elapsed_ms": elapsed_ms,
        }

    def evaluate_share_positions(
        self,
        shares_by_account: Mapping[str, Mapping[str, float]],
        live_prices: Mapping[str, float],
        account_navs: Mapping[str, float] | None = None,
        benchmark_weights: Mapping[str, float] | pd.Series | None = None,
        top_n_contributors: int = 10,
        desk_addon: DeskShortTailAddon | None = None,
    ) -> dict[str, Any]:
        """Convert intraday share quantities + live prices to weights and evaluate all books."""
        prices_upper = {str(k).strip().upper(): float(v) for k, v in live_prices.items() if np.isfinite(v) and v > 0}
        weights_by_acc: dict[str, dict[str, float]] = {}
        for acc_id, pos in shares_by_account.items():
            mv: dict[str, float] = {}
            for raw_t, sh in pos.items():
                t = str(raw_t).strip().upper()
                px = prices_upper.get(t)
                if px is not None and abs(float(sh)) > 1e-12:
                    mv[t] = float(sh) * px
            if account_navs is not None and acc_id in account_navs and account_navs[acc_id] > 0:
                nav = float(account_navs[acc_id])
            else:
                nav = sum(abs(v) for v in mv.values()) or 1.0
            weights_by_acc[acc_id] = {t: v / nav for t, v in mv.items()}
        return self.evaluate_books(
            weights_by_acc,
            benchmark_weights=benchmark_weights,
            top_n_contributors=top_n_contributors,
            desk_addon=desk_addon,
        )


def check_regime_alerts(
    medium_engine: LiveRiskEngine,
    short_engine: LiveRiskEngine,
    accounts: Mapping[str, Mapping[str, float] | pd.Series] | None = None,
    benchmark_weights: Mapping[str, float] | pd.Series | None = None,
    vol_ratio_threshold: float = 1.15,
) -> dict[str, Any]:
    """Raise regime-shift alerts when short-horizon risk exceeds medium-horizon risk by `vol_ratio_threshold`.

    Compares the `short` alert engine against the `medium` official engine at both the Market-factor level
    and per-account Total, Short, and Active Tracking Error levels.
    """
    thr = float(vol_ratio_threshold)
    alerts: list[RegimeAlert] = []

    # 1. Market-factor regime alert
    if "Market" in medium_engine.factor_names and "Market" in short_engine.factor_names:
        mi = medium_engine.factor_names.index("Market")
        si = short_engine.factor_names.index("Market")
        m_mkt = float(np.sqrt(max(medium_engine.F[mi, mi], 0.0)))
        s_mkt = float(np.sqrt(max(short_engine.F[si, si], 0.0)))
        ratio = (s_mkt / m_mkt) if m_mkt > 1e-10 else 1.0
        trig = ratio >= thr
        alerts.append(
            RegimeAlert(
                scope="market_factor",
                metric="market_factor_vol",
                medium_vol_ann=m_mkt,
                short_vol_ann=s_mkt,
                ratio=ratio,
                threshold=thr,
                triggered=trig,
                message=(
                    f"REGIME ALERT: Short-horizon Market vol ({s_mkt*100:.2f}%) is {ratio:.2f}x medium ({m_mkt*100:.2f}%)"
                    if trig
                    else f"Normal regime: Short/Medium Market vol ratio {ratio:.2f}x (< {thr:.2f}x)"
                ),
            )
        )

    # 2. Per-account book alerts
    if accounts:
        med_res = medium_engine.evaluate_books(accounts, benchmark_weights=benchmark_weights, top_n_contributors=0)
        sht_res = short_engine.evaluate_books(accounts, benchmark_weights=benchmark_weights, top_n_contributors=0)
        for acc_id in med_res["accounts"]:
            em = med_res["accounts"][acc_id]
            es = sht_res["accounts"][acc_id]
            checks = [
                ("total_vol", em.total_book.total_vol_ann, es.total_book.total_vol_ann),
                ("short_vol", em.short_book.total_vol_ann, es.short_book.total_vol_ann),
            ]
            if em.total_book.tracking_error_ann is not None and es.total_book.tracking_error_ann is not None:
                checks.append(("tracking_error", em.total_book.tracking_error_ann, es.total_book.tracking_error_ann))
            for metric_name, mv, sv in checks:
                if mv <= 1e-10:
                    continue
                ratio = sv / mv
                trig = ratio >= thr
                alerts.append(
                    RegimeAlert(
                        scope=acc_id,
                        metric=metric_name,
                        medium_vol_ann=mv,
                        short_vol_ann=sv,
                        ratio=ratio,
                        threshold=thr,
                        triggered=trig,
                        message=(
                            f"REGIME ALERT [{acc_id} {metric_name}]: Short ({sv*100:.2f}%) is {ratio:.2f}x Medium ({mv*100:.2f}%)"
                            if trig
                            else f"OK [{acc_id} {metric_name}]: {ratio:.2f}x"
                        ),
                    )
                )

    triggered = [a for a in alerts if a.triggered]
    df = pd.DataFrame(
        [
            {
                "scope": a.scope,
                "metric": a.metric,
                "medium_vol_ann": a.medium_vol_ann,
                "short_vol_ann": a.short_vol_ann,
                "ratio": a.ratio,
                "threshold": a.threshold,
                "triggered": a.triggered,
                "message": a.message,
            }
            for a in alerts
        ]
    )
    return {
        "any_triggered": len(triggered) > 0,
        "n_triggered": len(triggered),
        "threshold": thr,
        "alerts": alerts,
        "triggered_alerts": triggered,
        "table": df,
    }
