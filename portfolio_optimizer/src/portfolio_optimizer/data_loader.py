"""Risk model snapshot ingestion, proxy benchmark construction, and CSV input parsers."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    ANNUALIZATION,
    DEFAULT_RISK_MODEL_DATA_DIR,
    DEFAULT_RISK_MODEL_RESULTS_DIR,
    DEFAULT_SAMPLE_RISK_DIR,
    GICS_SECTORS,
    BenchmarkType,
    CostConfig,
)

# Standalone schema-contract architecture: zero cross-package runtime imports
HAS_US_RISK_MODEL = False


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class RiskModelData:
    """Validated, optimizer-ready numerical representation of a RiskModelSnapshot."""

    snapshot: Any
    run_dir: Path
    run_id: str
    as_of_date: str
    tickers: list[str]
    ticker_to_idx: dict[str, int]
    factors: list[str]
    industry_factors: list[str]
    style_factors: list[str]
    B: np.ndarray            # (N, K) float64
    F: np.ndarray            # (K, K) float64 symmetric PSD annualized
    L: np.ndarray            # (K, r) float64 low-rank factor F ≈ L @ L.T
    G: np.ndarray            # (r, N) float64 = L.T @ B.T
    D: np.ndarray            # (N,) float64 annualized specific variance
    sqrt_D: np.ndarray       # (N,) float64
    metadata: pd.DataFrame
    specific_df: pd.DataFrame
    factor_cov_min_eig: float
    factor_cov_rank: int
    source_sha256: dict[str, str] = field(default_factory=dict)
    reference_rate_3m_treasury: float | None = None
    reference_rate_source: str = ""

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    @property
    def n_factors(self) -> int:
        return len(self.factors)

    @property
    def total_vol_daily(self) -> np.ndarray:
        if "total_vol_annual" in self.metadata.columns:
            ann = pd.to_numeric(self.metadata["total_vol_annual"], errors="coerce").to_numpy(dtype=np.float64)
        else:
            fvar = np.sum((self.B @ self.F) * self.B, axis=1)
            ann = np.sqrt(np.maximum(fvar + self.D, 1e-8))
        ann = np.where(np.isfinite(ann) & (ann > 1e-6), ann, 0.30)
        return ann / np.sqrt(ANNUALIZATION)

    @property
    def specific_vol_annual(self) -> np.ndarray:
        return self.sqrt_D

    @property
    def total_vol_annual(self) -> np.ndarray:
        return self.total_vol_daily * np.sqrt(ANNUALIZATION)

    @property
    def last_close(self) -> np.ndarray:
        vals = pd.to_numeric(self.metadata.get("last_close"), errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(vals) & (vals > 0), vals, 1.0)

    @property
    def adv_usd_21d(self) -> np.ndarray:
        vals = pd.to_numeric(self.metadata.get("adv_usd_21d"), errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(vals) & (vals > 0), vals, 0.0)

    @property
    def market_cap_usd(self) -> np.ndarray:
        vals = pd.to_numeric(self.metadata.get("market_cap_usd"), errors="coerce").to_numpy(dtype=np.float64)
        return np.where(np.isfinite(vals) & (vals > 0), vals, 0.0)

    @property
    def raw_beta(self) -> np.ndarray:
        vals = pd.to_numeric(self.metadata.get("raw_beta"), errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)
        return np.where(np.isfinite(vals), vals, 1.0)

    @property
    def gics_sector(self) -> np.ndarray:
        if "gics_sector" in self.metadata.columns:
            return self.metadata["gics_sector"].fillna("Unknown").astype(str).to_numpy()
        return np.full(self.n_assets, "Unknown", dtype=object)

    @property
    def wash_sale_group_id(self) -> np.ndarray:
        if "wash_sale_group_id" in self.metadata.columns:
            s = self.metadata["wash_sale_group_id"].fillna("").astype(str)
            return np.where(s.to_numpy() != "", s.to_numpy(), np.array([f"TICKER:{t}" for t in self.tickers]))
        return np.array([f"TICKER:{t}" for t in self.tickers], dtype=object)

    @property
    def crowding_tier(self) -> np.ndarray:
        if "crowding_tier" in self.metadata.columns:
            return self.metadata["crowding_tier"].fillna("No Data").astype(str).to_numpy()
        return np.full(self.n_assets, "No Data", dtype=object)

    @property
    def is_crowded_short(self) -> np.ndarray:
        if "is_crowded_short" in self.metadata.columns:
            return self.metadata["is_crowded_short"].fillna(False).to_numpy(dtype=bool)
        return np.zeros(self.n_assets, dtype=bool)

    @property
    def days_to_cover(self) -> np.ndarray:
        vals = pd.to_numeric(self.metadata.get("days_to_cover"), errors="coerce").to_numpy(dtype=np.float64)
        return vals

    @property
    def dividend_yield(self) -> np.ndarray:
        if "dividend_yield" not in self.metadata.columns:
            return np.zeros(self.n_assets, dtype=np.float64)
        vals = pd.to_numeric(self.metadata["dividend_yield"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        return np.clip(np.where(np.isfinite(vals), vals, 0.0), 0.0, 0.25)

    def subset(self, indices: np.ndarray | list[int]) -> "RiskModelData":
        """Create a fast reduced-universe RiskModelData view (used by intraday fast re-solve)."""
        idx = np.asarray(indices, dtype=int)
        sub_tickers = [self.tickers[int(i)] for i in idx]
        sub_meta = self.metadata.iloc[idx].copy()
        sub_spec = self.specific_df.iloc[idx].copy()
        sub_B = np.ascontiguousarray(self.B[idx, :], dtype=np.float64)
        sub_G = np.ascontiguousarray(self.G[:, idx], dtype=np.float64)
        sub_D = np.ascontiguousarray(self.D[idx], dtype=np.float64)
        sub_sqrt_D = np.ascontiguousarray(self.sqrt_D[idx], dtype=np.float64)
        return RiskModelData(
            snapshot=self.snapshot,
            run_dir=self.run_dir,
            run_id=self.run_id,
            as_of_date=self.as_of_date,
            tickers=sub_tickers,
            ticker_to_idx={t: k for k, t in enumerate(sub_tickers)},
            factors=list(self.factors),
            industry_factors=list(self.industry_factors),
            style_factors=list(self.style_factors),
            B=sub_B,
            F=self.F,
            L=self.L,
            G=sub_G,
            D=sub_D,
            sqrt_D=sub_sqrt_D,
            metadata=sub_meta,
            specific_df=sub_spec,
            factor_cov_min_eig=self.factor_cov_min_eig,
            factor_cov_rank=self.factor_cov_rank,
            source_sha256=dict(self.source_sha256),
            reference_rate_3m_treasury=self.reference_rate_3m_treasury,
            reference_rate_source=self.reference_rate_source,
        )

    def sector_matrix(self) -> tuple[list[str], np.ndarray]:
        """Return (sector_names, S) where S is (n_sectors, N) binary indicator matrix."""
        sectors = list(GICS_SECTORS)
        sec_arr = self.gics_sector
        present = [s for s in sectors if np.any(sec_arr == s)]
        extra = sorted({s for s in sec_arr if s not in set(sectors) and s != "Unknown"})
        names = present + extra
        mat = np.zeros((len(names), self.n_assets), dtype=np.float64)
        for i, s in enumerate(names):
            mat[i, sec_arr == s] = 1.0
        return names, mat

    def portfolio_variance(self, w: np.ndarray) -> tuple[float, float, float]:
        """Exact low-rank variance: returns (total_var, factor_var, specific_var)."""
        x = self.B.T @ w
        f_var = float(max(x @ (self.F @ x), 0.0))
        s_var = float(max(np.dot(w * w, self.D), 0.0))
        return f_var + s_var, f_var, s_var

    def portfolio_vol(self, w: np.ndarray) -> float:
        tot_var, _, _ = self.portfolio_variance(w)
        return float(np.sqrt(max(tot_var, 0.0)))

    def sigma_times(self, v: np.ndarray) -> np.ndarray:
        """Compute Sigma @ v = B (F (B^T v)) + D * v in O(N K) without forming dense Sigma."""
        return self.B @ (self.F @ (self.B.T @ v)) + self.D * v

    def sigma_inv_times(self, v: np.ndarray) -> np.ndarray:
        """Exact Sigma^{-1} @ v via Woodbury identity on (D + (B L)(B L)^T)^{-1} in O(N r + r^3)."""
        d_safe = np.maximum(self.D, 1e-12)
        d_inv = 1.0 / d_safe
        LB = self.B @ self.L  # (N, r)
        d_inv_v = d_inv * v
        d_inv_LB = d_inv[:, None] * LB  # (N, r)
        cap = np.eye(self.L.shape[1], dtype=np.float64) + LB.T @ d_inv_LB  # (r, r)
        rhs = LB.T @ d_inv_v
        solved = np.linalg.solve(cap, rhs)
        return d_inv_v - d_inv_LB @ solved


def factor_psd_root(F: np.ndarray, tol: float = 1e-12) -> tuple[np.ndarray, float, int]:
    """Symmetric eigendecomposition root L (K x r) such that F ≈ L @ L.T.

    Handles exact zero eigenvalues (industry identification null mode) safely without Cholesky.
    """
    F_sym = 0.5 * (F + F.T)
    eigvals, eigvecs = np.linalg.eigh(F_sym)
    min_eig = float(eigvals.min())
    if min_eig < -1e-6 * max(float(eigvals.max()), 1.0):
        raise ValueError(f"Factor covariance F is significantly indefinite (min eigenvalue = {min_eig:.3e}).")
    thresh = tol * max(float(eigvals.max()), 1e-12)
    keep = eigvals > thresh
    L = eigvecs[:, keep] * np.sqrt(eigvals[keep])[None, :]
    return np.ascontiguousarray(L, dtype=np.float64), min_eig, int(np.sum(keep))


def _scan_single_risk_runs_dir(dir_path: Path) -> list[dict[str, Any]]:
    if not dir_path.exists() or not dir_path.is_dir():
        return []
    found: list[dict[str, Any]] = []
    for p in sorted(dir_path.iterdir(), reverse=True):
        if not p.is_dir():
            continue
        sf = p / "run_summary.json"
        has_b = (p / "exposures_B.parquet").exists() or (p / "exposures_B.csv").exists()
        if sf.exists():
            try:
                info = json.loads(sf.read_text(encoding="utf-8"))
                info["path"] = str(p)
                found.append(info)
            except Exception:
                continue
        elif has_b:
            found.append({"run_id": p.name, "as_of_date": "custom", "path": str(p)})
    return found


def discover_risk_model_runs(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Auto-discover saved risk snapshots (local `sample_risk_runs` and optional `../risk_model/results`)."""
    search_dirs: list[Path] = []
    if results_dir is not None:
        r_path = Path(results_dir)
        search_dirs.append(r_path)
        if r_path == DEFAULT_RISK_MODEL_RESULTS_DIR and DEFAULT_SAMPLE_RISK_DIR not in search_dirs:
            search_dirs.append(DEFAULT_SAMPLE_RISK_DIR)
    else:
        search_dirs.extend([DEFAULT_SAMPLE_RISK_DIR, DEFAULT_RISK_MODEL_RESULTS_DIR])

    seen_paths: set[str] = set()
    runs: list[dict[str, Any]] = []
    for d in search_dirs:
        for item in _scan_single_risk_runs_dir(d):
            rp = str(Path(item["path"]).resolve())
            if rp not in seen_paths:
                seen_paths.add(rp)
                runs.append(item)

    def _mtime_key(r: dict[str, Any]) -> tuple[float, str]:
        p = Path(r["path"])
        sf = p / "run_summary.json"
        ref = sf if sf.exists() else p
        try:
            mt = ref.stat().st_mtime
        except OSError:
            mt = 0.0
        return (mt, str(r.get("run_id", "")))

    return sorted(runs, key=_mtime_key, reverse=True)


_TREASURY_CACHE: dict[str, pd.DataFrame] = {}


def load_treasury_reference_rate(
    as_of_date: str | pd.Timestamp,
    data_dir: Path | None = None,
    column: str = "yield_3_month",
) -> tuple[float | None, str]:
    """Read time-varying 3-month US Treasury yield (annual decimal) as of `as_of_date` from risk_model/data.

    Falls back to the latest available observation on or before `as_of_date` so historical
    simulations (e.g., 2009–2015 or 2020–2021 near-zero rate regimes) never use a stale flat rate.
    """
    cand_dirs: list[Path] = []
    if data_dir is not None:
        cand_dirs.append(Path(data_dir))
    cand_dirs.append(DEFAULT_RISK_MODEL_DATA_DIR)

    pq_path: Path | None = None
    for d in cand_dirs:
        p = d / "treasury_yields.parquet"
        if p.exists():
            pq_path = p
            break
    if pq_path is None:
        return None, ""

    key = str(pq_path.resolve())
    df = _TREASURY_CACHE.get(key)
    if df is None:
        raw = pd.read_parquet(pq_path)
        if "date" not in raw.columns or column not in raw.columns:
            return None, ""
        df = raw[["date", column]].copy()
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df[column] = pd.to_numeric(df[column], errors="coerce")
        df = df.dropna(subset=["date", column]).sort_values("date").reset_index(drop=True)
        _TREASURY_CACHE[key] = df

    if df.empty:
        return None, ""

    target = pd.to_datetime(str(as_of_date)[:10], errors="coerce")
    if pd.isna(target):
        return None, ""
    sub = df[df["date"] <= target]
    if sub.empty:
        # No observation on or before as_of_date: never fall back to a future row.
        return None, ""
    row = sub.iloc[-1]
    pct_val = float(row[column])
    obs_date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
    # Treasury yields in risk_model/data/treasury_yields.parquet are always stored in percentage points (e.g., 0.09 = 0.09%, 4.34 = 4.34%)
    dec_val = max(0.0, pct_val / 100.0)
    return dec_val, f"3M Treasury ({obs_date}, {pq_path.name})"


def resolve_reference_rate(
    risk_data: RiskModelData,
    cost_cfg: CostConfig,
    as_of_date: str | None = None,
) -> tuple[float, str]:
    """Resolve the active annual financing reference rate (time-varying 3M Treasury or manual config override)."""
    if cost_cfg.use_risk_model_reference_rate:
        if as_of_date is not None and str(as_of_date)[:10] != str(risk_data.as_of_date)[:10]:
            data_dir = risk_data.run_dir.parent.parent / "data" if risk_data.run_dir is not None else None
            r, src = load_treasury_reference_rate(as_of_date, data_dir=data_dir)
            if r is not None:
                return float(r), src
        if risk_data.reference_rate_3m_treasury is not None and np.isfinite(risk_data.reference_rate_3m_treasury):
            return float(risk_data.reference_rate_3m_treasury), risk_data.reference_rate_source or "3M Treasury"
        data_dir = risk_data.run_dir.parent.parent / "data" if risk_data.run_dir is not None else None
        r, src = load_treasury_reference_rate(risk_data.as_of_date, data_dir=data_dir)
        if r is not None:
            return float(r), src
    return max(0.0, float(cost_cfg.reference_rate)), f"Manual config ({float(cost_cfg.reference_rate)*100:.2f}%)"


def build_risk_model_data_from_snapshot(
    snapshot: Any,
    run_dir: Path | None = None,
    source_sha256: dict[str, str] | None = None,
) -> RiskModelData:
    """Convert an in-memory RiskModelSnapshot into an optimizer-ready RiskModelData."""
    tickers = [str(t).strip().upper() for t in snapshot.exposures_B.index]
    factors = list(snapshot.F_annual.columns)
    gics_set = set(GICS_SECTORS)
    industry_factors = [f for f in factors if f in gics_set]
    style_factors = [f for f in factors if f != "Market" and f not in gics_set]

    B_df = snapshot.exposures_B.copy()
    B_df.index = tickers
    B = B_df.reindex(columns=factors).to_numpy(dtype=np.float64)
    if not np.isfinite(B).all():
        B = np.nan_to_num(B, nan=0.0, posinf=0.0, neginf=0.0)

    F_raw = snapshot.F_annual.reindex(index=factors, columns=factors).to_numpy(dtype=np.float64)
    F = 0.5 * (F_raw + F_raw.T)
    L, min_eig, rank = factor_psd_root(F)
    G = np.ascontiguousarray(L.T @ B.T, dtype=np.float64)

    spec_df = snapshot.specific_df.copy()
    spec_df.index = [str(t).strip().upper() for t in spec_df.index]
    spec_df = spec_df.reindex(tickers)
    D = pd.to_numeric(spec_df["specific_var_annual"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(D).all() or np.any(D < 0):
        med = float(np.nanmedian(D[np.isfinite(D) & (D > 0)])) if np.any(np.isfinite(D) & (D > 0)) else 0.09
        D = np.where(np.isfinite(D) & (D >= 0), D, med)
    sqrt_D = np.sqrt(np.maximum(D, 0.0))

    meta = snapshot.metadata.copy()
    meta.index = [str(t).strip().upper() for t in meta.index]
    meta = meta.reindex(tickers)

    r_dir = Path(run_dir) if run_dir is not None else Path(".")
    inferred_data_dir = r_dir.parent.parent / "data" if (r_dir.parent.parent / "data").exists() else None
    ref_3m, ref_src = load_treasury_reference_rate(str(snapshot.as_of_date), data_dir=inferred_data_dir)

    return RiskModelData(
        snapshot=snapshot,
        run_dir=r_dir,
        run_id=str(snapshot.run_id),
        as_of_date=str(snapshot.as_of_date),
        tickers=tickers,
        ticker_to_idx={t: i for i, t in enumerate(tickers)},
        factors=factors,
        industry_factors=industry_factors,
        style_factors=style_factors,
        B=B,
        F=F,
        L=L,
        G=G,
        D=D,
        sqrt_D=sqrt_D,
        metadata=meta,
        specific_df=spec_df,
        factor_cov_min_eig=min_eig,
        factor_cov_rank=rank,
        source_sha256=source_sha256 or {},
        reference_rate_3m_treasury=ref_3m,
        reference_rate_source=ref_src,
    )


def _read_matrix_table(run_dir: Path, stem: str) -> pd.DataFrame:
    """Read `<stem>.parquet` or `<stem>.csv` with its first/index column as string index."""
    pq_path = run_dir / f"{stem}.parquet"
    if pq_path.exists():
        return pd.read_parquet(pq_path)
    csv_path = run_dir / f"{stem}.csv"
    if csv_path.exists():
        return pd.read_csv(csv_path, index_col=0)
    raise FileNotFoundError(f"Missing `{stem}.parquet` (or `{stem}.csv`) in {run_dir}")


def load_risk_model(run_dir: str | Path) -> RiskModelData:
    """Load a saved `(B, F, D, metadata)` risk snapshot (Parquet or CSV) into `RiskModelData`."""
    run_dir = Path(run_dir)
    if not run_dir.exists():
        raise FileNotFoundError(f"Risk model run directory does not exist: {run_dir}")

    hashes: dict[str, str] = {}
    tracked_files = (
        "run_summary.json",
        "risk_model_bundle.npz",
        "exposures_B.parquet",
        "exposures_B.csv",
        "factor_covariance_F.parquet",
        "factor_covariance_F.csv",
        "specific_risk_D.parquet",
        "specific_risk_D.csv",
        "asset_metadata.parquet",
        "asset_metadata.csv",
    )
    for fname in tracked_files:
        fpath = run_dir / fname
        if fpath.exists():
            hashes[fname] = sha256_file(fpath)

    exposures_B = _read_matrix_table(run_dir, "exposures_B")
    F_annual = _read_matrix_table(run_dir, "factor_covariance_F")
    specific_df = _read_matrix_table(run_dir, "specific_risk_D")
    if "specific_var_annual" not in specific_df.columns and "specific_vol_annual" in specific_df.columns:
        vol_s = pd.to_numeric(specific_df["specific_vol_annual"], errors="coerce")
        specific_df = specific_df.copy()
        specific_df["specific_var_annual"] = vol_s * vol_s
    metadata = _read_matrix_table(run_dir, "asset_metadata")

    summary_path = run_dir / "run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {}

    from types import SimpleNamespace

    snap = SimpleNamespace(
        run_id=str(summary.get("run_id", run_dir.name)),
        as_of_date=str(summary.get("as_of_date", "2026-06-30")),
        exposures_B=exposures_B,
        F_annual=F_annual,
        specific_df=specific_df,
        metadata=metadata,
        factor_names=list(summary.get("factor_names", F_annual.columns)),
    )
    return build_risk_model_data_from_snapshot(snap, run_dir=run_dir, source_sha256=hashes)


def build_proxy_benchmark(
    risk_data: RiskModelData,
    benchmark_type: BenchmarkType,
    deduplicate_cik: bool = False,
    equal_weight_top_n: int | None = 500,
) -> pd.Series:
    """Construct built-in proxy benchmarks from asset_metadata.parquet."""
    tickers = risk_data.tickers
    if benchmark_type == BenchmarkType.NONE:
        return pd.Series(0.0, index=tickers, dtype=np.float64)

    mcap = pd.Series(risk_data.market_cap_usd, index=tickers, dtype=np.float64)
    adv = pd.Series(risk_data.adv_usd_21d, index=tickers, dtype=np.float64)
    ws = pd.Series(risk_data.wash_sale_group_id, index=tickers)

    eligible = mcap[mcap > 0].copy()
    if eligible.empty:
        return pd.Series(1.0 / len(tickers), index=tickers, dtype=np.float64)

    if deduplicate_cik and benchmark_type in {BenchmarkType.TOP_500_CAP, BenchmarkType.TOP_1000_CAP, BenchmarkType.FULL_CAP}:
        df_tmp = pd.DataFrame({"mcap": eligible, "adv": adv.reindex(eligible.index), "ws": ws.reindex(eligible.index)})
        df_tmp = df_tmp.sort_values(["adv", "mcap"], ascending=False)
        keep_idx = df_tmp.drop_duplicates(subset=["ws"], keep="first").index
        eligible = eligible.loc[keep_idx]

    eligible = eligible.sort_values(ascending=False)

    if benchmark_type == BenchmarkType.TOP_500_CAP:
        sel = eligible.head(min(500, len(eligible)))
        w = sel / sel.sum()
    elif benchmark_type == BenchmarkType.TOP_1000_CAP:
        sel = eligible.head(min(1000, len(eligible)))
        w = sel / sel.sum()
    elif benchmark_type == BenchmarkType.FULL_CAP:
        w = eligible / eligible.sum()
    elif benchmark_type == BenchmarkType.EQUAL_WEIGHT:
        n_sel = len(eligible) if equal_weight_top_n is None else min(equal_weight_top_n, len(eligible))
        sel = eligible.head(n_sel)
        w = pd.Series(1.0 / len(sel), index=sel.index, dtype=np.float64)
    else:
        return pd.Series(0.0, index=tickers, dtype=np.float64)

    return w.reindex(tickers).fillna(0.0)


def _read_csv_flexible(source: str | Path | bytes | io.IOBase | pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Read a CSV from path, bytes, file-like object, or DataFrame, returning (df, sha256)."""
    if isinstance(source, pd.DataFrame):
        return source.copy(), None
    if isinstance(source, (str, Path)):
        raw = Path(source).read_bytes()
        return pd.read_csv(io.BytesIO(raw)), sha256_bytes(raw)
    if isinstance(source, bytes):
        return pd.read_csv(io.BytesIO(source)), sha256_bytes(source)
    raw = source.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    return pd.read_csv(io.BytesIO(raw)), sha256_bytes(raw)


def _find_col(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    norm = {c.strip().lower().replace(" ", "_").replace("(%)", "pct").replace("%", "pct"): c for c in cols}
    for cand in candidates:
        if cand in norm:
            return norm[cand]
    for cand in candidates:
        for k, orig in norm.items():
            if cand in k:
                return orig
    return None


def _find_col_exact(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    norm = {c.strip().lower().replace(" ", "_").replace("(%)", "pct").replace("%", "pct"): c for c in cols}
    for cand in candidates:
        if cand in norm:
            return norm[cand]
    return None


def parse_bool_flag(
    val: Any,
    *,
    default: bool = False,
    column: str = "flag",
    row_ref: Any = None,
    extra_true_tokens: tuple[str, ...] = (),
) -> bool:
    """Unified strict Boolean parser.

    Rules:
      - bool / np.bool_: returned as-is.
      - None / NaN / pd.NA / blank string: returns `default`.
      - int / float / np.integer / np.floating: 1 / 1.0 -> True, 0 / 0.0 -> False;
        non-finite or any other numeric value raises ValueError.
      - str: case/whitespace-insensitive 'true','t','yes','y','1','1.0' (plus `extra_true_tokens`) -> True;
        'false','f','no','n','0','0.0' -> False; anything else raises ValueError.
    """
    if val is None:
        return bool(default)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        if np.isnan(fval):
            return bool(default)
        if fval == 1.0:
            return True
        if fval == 0.0:
            return False
        raise ValueError(
            f"Invalid boolean value {val!r} in column '{column}' (row {row_ref}); "
            "expected boolean, 0/1, or true/false string."
        )
    try:
        if pd.isna(val):
            return bool(default)
    except Exception:
        pass
    s = str(val).strip().lower()
    if s == "":
        return bool(default)
    true_tokens = {"true", "t", "yes", "y", "1", "1.0", *(t.lower() for t in extra_true_tokens)}
    false_tokens = {"false", "f", "no", "n", "0", "0.0"}
    if s in true_tokens:
        return True
    if s in false_tokens:
        return False
    raise ValueError(
        f"Invalid boolean value {val!r} in column '{column}' (row {row_ref}); "
        "expected boolean, 0/1, or true/false string."
    )


def _clean_numeric_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce")
    cleaned = s.astype(str).str.strip().str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.replace("%", "", regex=False)
    return pd.to_numeric(cleaned, errors="coerce")


def parse_weights_csv(
    source: str | Path | bytes | io.IOBase | pd.DataFrame,
    risk_data: RiskModelData,
    normalize: bool = False,
    nav_usd: float | None = None,
) -> dict[str, Any]:
    """Parse portfolio or benchmark/ETF holdings CSV (`ticker`/`symbol`, `weight`/`weight (%)`/`shares`/`market_value`)."""
    df, digest = _read_csv_flexible(source)
    if df.empty:
        return {"weights": pd.Series(0.0, index=risk_data.tickers), "unmapped": [], "sha256": digest, "n_mapped": 0}

    t_col = _find_col(list(df.columns), ("ticker", "symbol", "sedol_ticker", "holding_ticker"))
    if t_col is None:
        raise ValueError(f"Holdings CSV must contain a 'ticker' or 'symbol' column. Found: {list(df.columns)}")

    w_col = _find_col(list(df.columns), ("weight", "weight_pct", "weight_(pct)", "portfolio_weight", "index_weight", "alloc"))
    mv_col = _find_col(list(df.columns), ("market_value", "notional", "value_usd", "market_value_usd"))
    sh_col = _find_col(list(df.columns), ("shares", "quantity", "qty"))

    tickers_raw = df[t_col].astype(str).str.strip().str.upper()
    if w_col is not None:
        raw_vals = df[w_col]
        has_pct_symbol = raw_vals.astype(str).str.contains("%").any()
        vals = _clean_numeric_series(raw_vals)
        is_pct_col = ("pct" in w_col.lower()) or ("%" in w_col) or has_pct_symbol
        # Heuristic for ETF holdings CSVs (e.g., SPY/IVV/VOO) whose weights sum near 100
        if is_pct_col or (vals.abs().sum() > 10.0 and vals.abs().sum() <= 150.0):
            vals = vals / 100.0
    elif mv_col is not None:
        mv = _clean_numeric_series(df[mv_col])
        denom = float(nav_usd) if (nav_usd and nav_usd > 0) else float(mv.abs().sum())
        vals = mv / max(denom, 1e-12)
    elif sh_col is not None:
        sh = _clean_numeric_series(df[sh_col])
        px = pd.Series(risk_data.last_close, index=risk_data.tickers)
        mv = sh * tickers_raw.map(px)
        denom = float(nav_usd) if (nav_usd and nav_usd > 0) else float(mv.abs().sum())
        vals = mv / max(denom, 1e-12)
    else:
        raise ValueError(f"Holdings CSV must contain a 'weight', 'market_value', or 'shares' column. Found: {list(df.columns)}")

    valid = tickers_raw.notna() & (tickers_raw != "") & (tickers_raw != "NAN") & vals.notna()
    s = pd.Series(vals[valid].to_numpy(dtype=np.float64), index=tickers_raw[valid].to_numpy())
    s = s.groupby(level=0).sum()

    covered = set(risk_data.tickers)
    unmapped = [t for t in s.index if t not in covered]
    mapped = s[s.index.isin(covered)]

    if normalize and mapped.sum() > 1e-12:
        mapped = mapped / mapped.sum()

    weights = mapped.reindex(risk_data.tickers).fillna(0.0)
    return {
        "weights": weights,
        "unmapped": unmapped,
        "mapped_weight_sum": float(mapped.sum()),
        "unmapped_weight_sum": float(s[s.index.isin(unmapped)].sum()) if unmapped else 0.0,
        "n_mapped": int((mapped.abs() > 1e-12).sum()),
        "sha256": digest,
    }


def parse_benchmark_csv(
    source: str | Path | bytes | io.IOBase | pd.DataFrame,
    risk_data: RiskModelData,
) -> dict[str, Any]:
    """Parse custom benchmark or ETF holdings CSV (normalized to sum to 1.0)."""
    return parse_weights_csv(source, risk_data, normalize=True)


def parse_alpha_csv(
    source: str | Path | bytes | io.IOBase | pd.DataFrame,
    risk_data: RiskModelData,
) -> dict[str, Any]:
    """Parse annualized alpha CSV (`ticker,alpha` in decimal or `alpha_bps`)."""
    df, digest = _read_csv_flexible(source)
    t_col = _find_col(list(df.columns), ("ticker", "symbol"))
    a_col = _find_col(list(df.columns), ("alpha", "alpha_bps", "expected_return", "er", "return"))
    if t_col is None or a_col is None:
        raise ValueError(f"Alpha CSV requires 'ticker' and 'alpha' columns. Found: {list(df.columns)}")
    t_s = df[t_col].astype(str).str.strip().str.upper()
    vals = _clean_numeric_series(df[a_col])
    if "bps" in a_col.lower():
        vals = vals / 10_000.0
    valid = t_s.notna() & (t_s != "") & vals.notna()
    s = pd.Series(vals[valid].to_numpy(dtype=np.float64), index=t_s[valid].to_numpy()).groupby(level=0).mean()
    covered = set(risk_data.tickers)
    unmapped = [t for t in s.index if t not in covered]
    aligned = s.reindex(risk_data.tickers).fillna(0.0)
    return {"alpha": aligned, "unmapped": unmapped, "n_mapped": int(s.index.isin(covered).sum()), "sha256": digest}


def parse_score_csv(
    source: str | Path | bytes | io.IOBase | pd.DataFrame,
    risk_data: RiskModelData,
) -> dict[str, Any]:
    """Parse cross-sectional signal/score CSV (`ticker,score`)."""
    df, digest = _read_csv_flexible(source)
    t_col = _find_col(list(df.columns), ("ticker", "symbol"))
    s_col = _find_col(list(df.columns), ("score", "signal", "zscore", "z_score", "rank"))
    if t_col is None or s_col is None:
        raise ValueError(f"Score CSV requires 'ticker' and 'score' columns. Found: {list(df.columns)}")
    t_s = df[t_col].astype(str).str.strip().str.upper()
    vals = _clean_numeric_series(df[s_col])
    valid = t_s.notna() & (t_s != "") & vals.notna()
    s = pd.Series(vals[valid].to_numpy(dtype=np.float64), index=t_s[valid].to_numpy()).groupby(level=0).mean()
    covered = set(risk_data.tickers)
    unmapped = [t for t in s.index if t not in covered]
    aligned = s.reindex(risk_data.tickers)
    return {"scores": aligned, "unmapped": unmapped, "n_mapped": int(s.index.isin(covered).sum()), "sha256": digest}


def parse_restrictions_csv(source: str | Path | bytes | io.IOBase | pd.DataFrame) -> dict[str, Any]:
    """Parse restriction list CSV (`ticker,restriction[,min_weight,max_weight,locked_weight]`)."""
    df, digest = _read_csv_flexible(source)
    t_col = _find_col(list(df.columns), ("ticker", "symbol"))
    if t_col is None:
        raise ValueError("Restrictions CSV must contain a 'ticker' column.")
    r_col = _find_col(list(df.columns), ("restriction", "rule", "status", "action", "type"))
    min_col = _find_col(list(df.columns), ("min_weight", "lower", "min"))
    max_col = _find_col(list(df.columns), ("max_weight", "upper", "max"))
    lock_col = _find_col(list(df.columns), ("locked_weight", "fixed_weight", "manual_weight"))

    out: dict[str, Any] = {
        "excluded_tickers": [],
        "do_not_buy": [],
        "do_not_sell": [],
        "do_not_short": [],
        "no_trade": [],
        "asset_bounds": {},
        "locked_weights": {},
        "sha256": digest,
    }
    for _, row in df.iterrows():
        t = str(row[t_col]).strip().upper()
        if not t or t == "NAN":
            continue
        if r_col is not None and pd.notna(row[r_col]):
            rule = str(row[r_col]).strip().lower().replace("-", "_").replace(" ", "_")
            if rule in {"exclude", "excluded", "restricted", "ban", "banned"}:
                out["excluded_tickers"].append(t)
            elif rule in {"do_not_buy", "dnb", "no_buy"}:
                out["do_not_buy"].append(t)
            elif rule in {"do_not_sell", "dns", "no_sell"}:
                out["do_not_sell"].append(t)
            elif rule in {"do_not_short", "no_short"}:
                out["do_not_short"].append(t)
            elif rule in {"no_trade", "freeze", "frozen", "hold"}:
                out["no_trade"].append(t)
        if lock_col is not None and pd.notna(row[lock_col]):
            out["locked_weights"][t] = float(row[lock_col])
        elif (min_col is not None and pd.notna(row[min_col])) or (max_col is not None and pd.notna(row[max_col])):
            lo = float(row[min_col]) if (min_col is not None and pd.notna(row[min_col])) else -1.0
            hi = float(row[max_col]) if (max_col is not None and pd.notna(row[max_col])) else 1.0
            out["asset_bounds"][t] = [lo, hi]
    return out


def parse_per_ticker_bps_csv(
    source: str | Path | bytes | io.IOBase | pd.DataFrame,
    risk_data: RiskModelData,
    value_candidates: tuple[str, ...],
) -> dict[str, Any]:
    """Generic parser for per-ticker bps CSVs (custom borrow rates or custom transaction costs)."""
    df, digest = _read_csv_flexible(source)
    t_col = _find_col(list(df.columns), ("ticker", "symbol"))
    v_col = _find_col(list(df.columns), value_candidates)
    if t_col is None or v_col is None:
        raise ValueError(f"CSV requires 'ticker' and one of {value_candidates}. Found: {list(df.columns)}")
    t_s = df[t_col].astype(str).str.strip().str.upper()
    vals = _clean_numeric_series(df[v_col])
    if "bps" in v_col.lower():
        vals = vals / 10_000.0
    valid = t_s.notna() & (t_s != "") & vals.notna()
    s = pd.Series(vals[valid].to_numpy(dtype=np.float64), index=t_s[valid].to_numpy()).groupby(level=0).mean()
    aligned = s.reindex(risk_data.tickers)
    return {"values": aligned, "sha256": digest}


def parse_recent_loss_sales_csv(source: str | Path | bytes | io.IOBase | pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Parse recent loss sales CSV (`ticker,sale_date[,side,account_id,account_type]`) for 30-day §1091 lookback."""
    df, digest = _read_csv_flexible(source)
    if df.empty:
        return pd.DataFrame(columns=["ticker", "sale_date"]), digest
    t_col = _find_col(list(df.columns), ("ticker", "symbol"))
    d_col = _find_col(list(df.columns), ("sale_date", "trade_date", "date"))
    if t_col is None or d_col is None:
        raise ValueError(f"Recent loss sales CSV requires 'ticker' and 'sale_date' columns. Found: {list(df.columns)}")
    out = pd.DataFrame(
        {
            "ticker": df[t_col].astype(str).str.strip().str.upper(),
            "sale_date": pd.to_datetime(df[d_col], errors="coerce").dt.strftime("%Y-%m-%d"),
        }
    )
    side_col = _find_col(list(df.columns), ("side", "position_side", "type"))
    if side_col is not None:
        out["side"] = df[side_col].astype(str).str.strip().str.upper()
    acc_col = _find_col_exact(list(df.columns), ("account_id", "account"))
    if acc_col is not None:
        out["account_id"] = df[acc_col].map(lambda v: v.strip() if isinstance(v, str) else v)
    atype_col = _find_col(list(df.columns), ("account_type", "registration"))
    if atype_col is not None:
        out["account_type"] = df[atype_col].astype(str).str.strip().str.upper()
    return out.dropna(subset=["ticker", "sale_date"]).reset_index(drop=True), digest


def parse_recent_trades_csv(source: str | Path | bytes | io.IOBase | pd.DataFrame) -> tuple[pd.DataFrame, str | None]:
    """Parse household 30-day trade history CSV for complete 61-day §1091 wash-sale matching.

    Supported columns:
      - ticker / symbol
      - trade_date / date, trade_time (optional HH:MM or HH:MM:SS)
      - side: BUY | SELL | SELL_LOSS | SHORT_OPEN | SHORT_COVER_LOSS
      - shares (required for BUY / SHORT_OPEN replacement share matching)
      - price / cost_basis (optional; defaults to last_close)
      - account_id (passed through if present; omitted if absent so caller applies M1 rules)
      - account_type (TAXABLE | JOINT | IRA | ROTH_IRA | TAX_EXEMPT)
      - lot_id (optional), still_held (optional, default True when absent, False when blank)
    """
    df, digest = _read_csv_flexible(source)
    if df.empty:
        return pd.DataFrame(
            columns=["ticker", "trade_date", "side", "shares", "price", "account_type", "lot_id", "still_held"]
        ), digest
    cols = list(df.columns)
    t_col = _find_col(cols, ("ticker", "symbol"))
    d_col = _find_col(cols, ("trade_date", "sale_date", "acquired_date", "date"))
    s_col = _find_col(cols, ("side", "action", "trade_type", "type"))
    if t_col is None or d_col is None or s_col is None:
        raise ValueError(f"Recent trades CSV requires 'ticker', 'trade_date', and 'side' columns. Found: {cols}")

    sh_col = _find_col(cols, ("shares", "quantity", "qty"))
    px_col = _find_col(cols, ("price", "cost_basis", "fill_price"))
    acc_col = _find_col_exact(cols, ("account_id", "account"))
    atype_col = _find_col(cols, ("account_type", "registration"))
    lot_col = _find_col_exact(cols, ("lot_id", "lot", "id"))
    held_col = _find_col(cols, ("still_held", "open", "held"))
    time_col = _find_col_exact(cols, ("trade_time", "acquired_time", "time"))
    ws_adj_col = _find_col(cols, ("wash_sale_adjusted", "is_wash_sale_adjusted", "ws_adjusted"))
    consumed_col = _find_col(cols, ("consumed_as_replacement", "used_as_replacement"))

    if held_col is not None:
        still_held_vals = [
            parse_bool_flag(v, default=False, column=held_col, row_ref=idx)
            for idx, v in df[held_col].items()
        ]
    else:
        still_held_vals = [True] * len(df)

    out_data: dict[str, Any] = {
        "ticker": df[t_col].astype(str).str.strip().str.upper(),
        "trade_date": pd.to_datetime(df[d_col], errors="coerce").dt.strftime("%Y-%m-%d"),
        "side": df[s_col].astype(str).str.strip().str.upper().str.replace(" ", "_").str.replace("-", "_"),
        "shares": _clean_numeric_series(df[sh_col]).abs() if sh_col is not None else np.nan,
        "price": _clean_numeric_series(df[px_col]) if px_col is not None else np.nan,
        "account_type": df[atype_col].where(df[atype_col].notna(), "TAXABLE").astype(str).str.strip().str.upper()
        if atype_col is not None
        else "TAXABLE",
        "lot_id": df[lot_col].where(df[lot_col].notna(), "").astype(str).str.strip() if lot_col is not None else "",
        "still_held": still_held_vals,
    }
    if acc_col is not None:
        out_data["account_id"] = df[acc_col].map(lambda v: v.strip() if isinstance(v, str) else v)
    if time_col is not None:
        out_data["trade_time"] = df[time_col].map(lambda v: v.strip() if isinstance(v, str) else v)
    if ws_adj_col is not None:
        out_data["wash_sale_adjusted"] = [
            parse_bool_flag(v, default=False, column=ws_adj_col, row_ref=idx)
            for idx, v in df[ws_adj_col].items()
        ]
    if consumed_col is not None:
        out_data["consumed_as_replacement"] = [
            parse_bool_flag(v, default=False, column=consumed_col, row_ref=idx)
            for idx, v in df[consumed_col].items()
        ]

    out = pd.DataFrame(out_data).dropna(subset=["ticker", "trade_date", "side"])
    return out.reset_index(drop=True), digest


def parse_locate_csv(
    source: str | Path | bytes | io.IOBase | pd.DataFrame,
    risk_data: RiskModelData,
    nav_usd: float,
) -> dict[str, Any]:
    """Parse prime-broker short locate & recall CSV.

    Supported columns:
      - ticker / symbol
      - max_short_weight | max_short_usd | max_short_shares (locate cap per name)
      - recall (optional boolean / Y / 1 -> forces full cover on next run)
      - borrow_bps / borrow_rate (optional custom borrow rate override)
    """
    df, digest = _read_csv_flexible(source)
    if df.empty:
        return {"locate_caps": {}, "recalled_tickers": [], "borrow_rates": None, "unmapped": [], "sha256": digest}

    cols = list(df.columns)
    t_col = _find_col(cols, ("ticker", "symbol"))
    if t_col is None:
        raise ValueError(f"Locate CSV requires a 'ticker' or 'symbol' column. Found: {cols}")

    w_col = _find_col(cols, ("max_short_weight", "locate_weight", "max_weight"))
    usd_col = _find_col(cols, ("max_short_usd", "locate_usd", "available_usd"))
    sh_col = _find_col(cols, ("max_short_shares", "locate_shares", "available_shares", "shares"))
    rec_col = _find_col(cols, ("recall", "recalled", "is_recalled", "force_cover"))
    br_col = _find_col(cols, ("borrow_bps", "borrow_rate", "fee_bps", "fee"))

    px_arr = risk_data.last_close
    locate_caps: dict[str, float] = {}
    recalled: list[str] = []
    borrow_map: dict[str, float] = {}
    unmapped: list[str] = []

    for row_idx, row in df.iterrows():
        t = str(row[t_col]).strip().upper()
        if not t or t == "NAN":
            continue
        if t not in risk_data.ticker_to_idx:
            unmapped.append(t)
            continue
        idx = risk_data.ticker_to_idx[t]

        if rec_col is not None:
            if parse_bool_flag(
                row[rec_col],
                default=False,
                column=rec_col,
                row_ref=row_idx,
                extra_true_tokens=("recall", "recalled"),
            ):
                recalled.append(t)

        cap_w: float | None = None
        if w_col is not None and pd.notna(row[w_col]):
            cap_w = float(_clean_numeric_series(pd.Series([row[w_col]])).iloc[0])
        elif usd_col is not None and pd.notna(row[usd_col]):
            usd = float(_clean_numeric_series(pd.Series([row[usd_col]])).iloc[0])
            cap_w = usd / max(float(nav_usd), 1e-12)
        elif sh_col is not None and pd.notna(row[sh_col]):
            sh = float(_clean_numeric_series(pd.Series([row[sh_col]])).iloc[0])
            cap_w = (sh * float(px_arr[idx])) / max(float(nav_usd), 1e-12)

        if cap_w is not None and np.isfinite(cap_w):
            locate_caps[t] = max(0.0, cap_w)

        if br_col is not None and pd.notna(row[br_col]):
            bv = float(_clean_numeric_series(pd.Series([row[br_col]])).iloc[0])
            if np.isfinite(bv):
                if "bps" in br_col.lower():
                    bv = bv / 10_000.0
                borrow_map[t] = max(0.0, bv)

    borrow_series = pd.Series(borrow_map, dtype=np.float64).reindex(risk_data.tickers) if borrow_map else None
    return {
        "locate_caps": locate_caps,
        "recalled_tickers": sorted(set(recalled)),
        "borrow_rates": borrow_series,
        "unmapped": sorted(set(unmapped)),
        "sha256": digest,
    }
