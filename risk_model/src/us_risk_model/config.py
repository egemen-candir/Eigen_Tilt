"""Configuration dataclasses for the US equity fundamental risk model."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data"
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
ANNUALIZATION = 252

GICS_SECTORS: tuple[str, ...] = (
    "Information Technology",
    "Financials",
    "Health Care",
    "Consumer Discretionary",
    "Industrials",
    "Communication Services",
    "Consumer Staples",
    "Energy",
    "Utilities",
    "Real Estate",
    "Materials",
)

DEFAULT_STYLE_FACTORS: tuple[str, ...] = (
    "Size",
    "Beta",
    "Momentum",
    "Residual Volatility",
    "Value",
    "Profitability",
    "Leverage",
    "Liquidity",
    "Short Interest",
    "Dividend Yield",
)

ALL_STYLE_FACTORS: tuple[str, ...] = DEFAULT_STYLE_FACTORS + ("Short-Term Reversal",)

DESCRIPTOR_STANDARDIZATION_METHODS: tuple[str, ...] = (
    "robust_clip_once",
    "single_pass",
    "two_pass",
)


@dataclass
class IngestConfig:
    """Controls how data is fetched and cached from Massive."""

    data_dir: Path = DEFAULT_DATA_DIR
    lookback_years: int = 3
    start_date: date | None = None  # Explicit start date (e.g. 2007-01-01) overrides lookback_years
    end_date: date | None = None
    include_adrs: bool = True
    include_inactive: bool = False
    max_workers: int = 16
    detail_cap: int = 4500  # Max tickers to fetch SIC details for (ranked by ADV/mcap)
    seahorse_application: str = "eigentilt"
    seahorse_credential: str = "massive-api-key"

    def resolved_end_date(self) -> date:
        return self.end_date or date.today()

    def resolved_start_date(self) -> date:
        if self.start_date is not None:
            return self.start_date
        end = self.resolved_end_date()
        # Extra 400 calendar days before estimation window for 252d momentum/beta warm-up
        return end - timedelta(days=int(self.lookback_years * 365.25) + 400)


@dataclass
class UniverseConfig:
    """Controls estimation-universe and coverage-universe eligibility."""

    # Estimation universe (used to estimate clean daily factor returns)
    est_min_market_cap_usd: float = 250_000_000.0
    est_min_adv_usd: float = 1_000_000.0
    est_min_price_usd: float = 3.0
    est_max_stocks: int = 2500

    # Coverage universe (all stocks receiving factor exposures & specific risk)
    cov_min_market_cap_usd: float = 50_000_000.0
    cov_min_adv_usd: float = 100_000.0
    cov_min_price_usd: float = 1.0
    cov_max_stocks: int = 4000

    exchanges: tuple[str, ...] = ("XNYS", "XNAS", "XASE", "ARCX", "BATS")
    include_adrs: bool = True
    min_history_days: int = 60
    custom_tickers: list[str] | None = None  # Optional override/focus list


@dataclass
class EstimationConfig:
    """Controls cross-sectional regression, covariance estimation, and calibration."""

    start_date: date | None = None  # Defaults to 2 years prior to end_date
    end_date: date | None = None
    style_factors: list[str] = field(default_factory=lambda: list(DEFAULT_STYLE_FACTORS))
    include_industries: bool = True
    use_excess_returns: bool = True

    # Cross-sectional WLS / robustness
    use_huber_wls: bool = True
    huber_delta: float = 3.0  # In units of cross-sectional MAD
    weight_cap_quantile: float = 0.95  # Cap sqrt(mcap) WLS weights so mega-caps don't dominate
    descriptor_winsor_sigma: float = 3.0
    descriptor_standardization: str = "robust_clip_once"  # "robust_clip_once", "single_pass", "two_pass"
    return_winsor_sigma: float = 5.0  # Daily cross-sectional return cap for regression stability

    # Dual-half-life EWMA for factor covariance F
    factor_vol_half_life: int = 42
    factor_corr_half_life: int = 126
    newey_west_lags: int = 0

    # Eigenfactor Risk Adjustment (Menchero, Orr & Wang 2011)
    use_era: bool = True
    era_simulations: int = 600
    era_shrinkage_alpha: float = 1.2
    era_seed: int = 20260101

    # Specific risk model D
    specific_vol_half_life: int = 42
    specific_newey_west_lags: int = 1
    use_structural_specific_shrinkage: bool = True
    specific_prior_strength: float = 60.0  # Equivalent observations weight for structural prior
    specific_daily_vol_cap: float = 0.25
    specific_residual_mad_cap: float = 6.0

    # Volatility Regime Adjustment (VRA)
    use_vra: bool = True
    use_specific_vra: bool = False
    vra_half_life: int = 21
    vra_min_scale: float = 0.70
    vra_max_scale: float = 1.60
    specific_vra_min_scale: float = 0.95
    factor_vra_z2_clip: float = 25.0
    specific_vra_z2_clip: float = 25.0

    # Dynamic factor availability (R1): drop style factor from day-t regression if raw non-imputed
    # coverage in estimation universe is below this fraction (e.g. XBRL pre-2010, SI pre-2018)
    min_factor_coverage: float = 0.40
    short_interest_lag_days: int = 12  # FINRA publishes 7-8 business days (9-12 calendar days) after settlement

    # Validation backtest (R3)
    run_validation: bool = True
    oos_backtest_days: int = 252  # Primary rolling OOS bias-statistic window
    oos_windows: tuple[int, ...] = (126, 252, 504)
    include_short_book_validation: bool = True

    # Dated snapshot series schedule (R2)
    rebuild_freq: str = "monthly"  # "monthly" or "weekly" full F + structural rebuild

    # Borrow / crowding thresholds (Long/Short)
    high_crowding_dtc: float = 8.0
    high_crowding_si_pct: float = 0.10

    def __post_init__(self) -> None:
        if self.descriptor_standardization not in DESCRIPTOR_STANDARDIZATION_METHODS:
            raise ValueError(
                f"Unknown descriptor_standardization '{self.descriptor_standardization}'. "
                f"Choose one of {DESCRIPTOR_STANDARDIZATION_METHODS}."
            )

    @classmethod
    def from_preset(cls, preset: str = "medium", **overrides: Any) -> "EstimationConfig":
        """Build a named horizon preset ('medium' for construction, 'short' for live monitoring)."""
        p = preset.strip().lower()
        if p == "medium":
            cfg = cls(
                style_factors=list(DEFAULT_STYLE_FACTORS),
                factor_vol_half_life=42,
                factor_corr_half_life=126,
                specific_vol_half_life=42,
                vra_half_life=21,
                newey_west_lags=0,
                use_specific_vra=False,
                factor_vra_z2_clip=25.0,
            )
        elif p == "short":
            cfg = cls(
                style_factors=list(ALL_STYLE_FACTORS),
                factor_vol_half_life=21,
                factor_corr_half_life=63,
                specific_vol_half_life=21,
                vra_half_life=14,
                newey_west_lags=0,
                use_specific_vra=False,
                factor_vra_z2_clip=25.0,
            )
        else:
            raise ValueError(f"Unknown EstimationConfig preset '{preset}'. Choose 'medium' or 'short'.")
        for k, v in overrides.items():
            if not hasattr(cfg, k):
                raise ValueError(f"Unknown EstimationConfig field '{k}'.")
            setattr(cfg, k, v)
        cfg.__post_init__()
        return cfg


@dataclass
class RiskModelConfig:
    """Top-level configuration bundle."""

    data_dir: Path = DEFAULT_DATA_DIR
    results_dir: Path = DEFAULT_RESULTS_DIR
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    estimation: EstimationConfig = field(default_factory=EstimationConfig)

    def to_dict(self) -> dict[str, Any]:
        def _convert(obj: Any) -> Any:
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, date):
                return obj.isoformat()
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj

        return _convert(asdict(self))
