"""Configuration schema, enums, and preset serialization for the US Equity Portfolio Optimizer."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parents[2]
WORKSPACE_DIR = ROOT_DIR.parent
DEFAULT_SAMPLE_RISK_DIR = ROOT_DIR / "sample_risk_runs"
DEFAULT_RISK_MODEL_RESULTS_DIR = WORKSPACE_DIR / "risk_model" / "results"
DEFAULT_RISK_MODEL_DATA_DIR = WORKSPACE_DIR / "risk_model" / "data"
DEFAULT_PRESETS_DIR = ROOT_DIR / "presets"
DEFAULT_RESULTS_DIR = ROOT_DIR / "results"
ANNUALIZATION = 252

# GICS-like sector classification aligned with us_risk_model metadata (`gics_sector` column)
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


class BookType(str, Enum):
    LONG_ONLY = "LONG_ONLY"
    ACTIVE_EXTENSION = "ACTIVE_EXTENSION"
    LONG_SHORT = "LONG_SHORT"


class ObjectiveMode(str, Enum):
    ALPHA_MAX = "ALPHA_MAX"
    MIN_TE = "MIN_TE"
    MIN_VOL = "MIN_VOL"
    MAX_IR = "MAX_IR"
    MAX_SHARPE = "MAX_SHARPE"
    FACTOR_TILT = "FACTOR_TILT"
    TAX_LOSS_HARVEST = "TAX_LOSS_HARVEST"


class BenchmarkType(str, Enum):
    TOP_500_CAP = "TOP_500_CAP"
    TOP_1000_CAP = "TOP_1000_CAP"
    FULL_CAP = "FULL_CAP"
    EQUAL_WEIGHT = "EQUAL_WEIGHT"
    CUSTOM = "CUSTOM"
    NONE = "NONE"


class ConstraintPriority(str, Enum):
    HARD = "HARD"
    SOFT_HIGH = "SOFT_HIGH"
    SOFT_MEDIUM = "SOFT_MEDIUM"
    SOFT_LOW = "SOFT_LOW"


class CardinalityMode(str, Enum):
    NONE = "NONE"
    CONVEX_POLISH = "CONVEX_POLISH"
    MIP_CANDIDATE_POOL = "MIP_CANDIDATE_POOL"


class WashSaleMode(str, Enum):
    TWO_PASS_CONVEX = "TWO_PASS_CONVEX"
    EXACT_MIP = "EXACT_MIP"


class AccountType(str, Enum):
    TAXABLE = "TAXABLE"
    JOINT = "JOINT"
    IRA = "IRA"
    ROTH_IRA = "ROTH_IRA"
    TAX_EXEMPT = "TAX_EXEMPT"

    @property
    def is_tax_advantaged(self) -> bool:
        return self in (AccountType.IRA, AccountType.ROTH_IRA, AccountType.TAX_EXEMPT)


DEFAULT_SOFT_PENALTIES: dict[str, float] = {
    ConstraintPriority.SOFT_HIGH.value: 50.0,
    ConstraintPriority.SOFT_MEDIUM.value: 10.0,
    ConstraintPriority.SOFT_LOW.value: 2.0,
}

DEFAULT_CONSTRAINT_PRIORITIES: dict[str, str] = {
    "tracking_error": ConstraintPriority.HARD.value,
    "total_vol": ConstraintPriority.HARD.value,
    "turnover": ConstraintPriority.HARD.value,
    "sector": ConstraintPriority.HARD.value,
    "style": ConstraintPriority.HARD.value,
    "liquidity": ConstraintPriority.HARD.value,
    "crowding": ConstraintPriority.HARD.value,
    "tax": ConstraintPriority.HARD.value,
    "beta": ConstraintPriority.HARD.value,
    "extension_floor": ConstraintPriority.SOFT_HIGH.value,
}


@dataclass
class ObjectiveConfig:
    """Multi-term risk-adjusted utility objective settings."""

    mode: ObjectiveMode = ObjectiveMode.ALPHA_MAX
    alpha_weight: float = 1.0
    risk_aversion_total_factor: float = 0.0
    risk_aversion_total_specific: float = 0.0
    risk_aversion_active_factor: float = 2.0
    risk_aversion_active_specific: float = 2.0
    factor_tilt_weights: dict[str, float] = field(default_factory=dict)
    risk_free_rate: float = 0.0


@dataclass
class CostConfig:
    """Transaction cost, 3/2-power market impact, net financing, short borrow, and short dividend settings."""

    enable_linear_tc: bool = True
    linear_tc_bps: float = 5.0
    use_liquidity_spread_model: bool = False
    spread_base_bps: float = 2.0
    spread_coeff_bps: float = 2500.0
    enable_market_impact: bool = False
    market_impact_kappa: float = 0.15
    adv_floor_usd: float = 250_000.0
    cost_aversion: float = 1.0

    # Short borrow fees (charged separately per name; never double-netted with short rebate)
    enable_borrow_cost: bool = True
    borrow_model_label: str = "Crowding-Tier Model"
    borrow_rate_low_bps: float = 35.0
    borrow_rate_elevated_bps: float = 100.0
    borrow_rate_crowded_bps: float = 350.0
    borrow_rate_extreme_bps: float = 1200.0

    # Net financing on long extension & short cash rebate (separate from borrow fees)
    enable_financing: bool = False
    use_risk_model_reference_rate: bool = True  # Read 3M Treasury as of snapshot date from risk_model/data
    reference_rate: float = 0.045               # Manual fallback/override when use_risk_model_reference_rate=False
    debit_spread_bps: float = 60.0              # Spread over reference rate on long margin debit (scenarios: 60, 152 bps)
    rebate_spread_bps: float = 50.0             # Spread below reference rate on short proceeds (labeled assumption; floored at 0)
    no_short_rebate: bool = False               # Explicit "no rebate" scenario -> rebate rate = 0.0

    # Expected dividends owed on short positions (from metadata dividend_yield)
    enable_short_dividend_cost: bool = False

    def effective_debit_rate(self, ref_rate: float | None = None) -> float:
        r = float(self.reference_rate) if ref_rate is None else float(ref_rate)
        return max(0.0, r + float(self.debit_spread_bps) / 10_000.0)

    def effective_rebate_rate(self, ref_rate: float | None = None) -> float:
        if self.no_short_rebate:
            return 0.0
        r = float(self.reference_rate) if ref_rate is None else float(ref_rate)
        return max(0.0, r - float(self.rebate_spread_bps) / 10_000.0)

    @property
    def debit_rate(self) -> float:
        return self.effective_debit_rate(self.reference_rate)

    @property
    def rebate_rate(self) -> float:
        return self.effective_rebate_rate(self.reference_rate)


@dataclass
class TaxConfig:
    """Two-sided tax-lot accounting, capital gain budgets, §1259 constructive-sale, and §1091 wash-sale controls."""

    enabled: bool = False
    # Federal top marginal + 3.8% Net Investment Income Tax (NIIT) defaults
    st_tax_rate: float = 0.408            # 37.0% + 3.8% NIIT
    lt_tax_rate: float = 0.238            # 20.0% + 3.8% NIIT
    state_tax_rate: float = 0.0
    tax_aversion: float = 1.0
    loss_benefit_multiplier: float = 1.0

    # Realized gain & tax liability budgets (Note: short-sale gains/losses are always ST under IRC §1233
    # once symmetric household long/short CIK overlaps are blocked per statutory)
    max_net_realized_gain_usd: float | None = None
    max_net_realized_gain_pct: float | None = None
    max_tax_liability_usd: float | None = None
    max_tax_liability_pct: float | None = None

    # Harvest thresholds & ST->LT deferral
    min_harvest_loss_pct: float = 0.0
    min_harvest_loss_usd: float = 0.0
    defer_short_to_long_days: int = 0
    defer_short_to_long_penalty: float = 0.05
    defer_short_to_long_hard: bool = False

    # IRS §1091 wash-sale & symmetric IRC §1233/§1259 household short-against-the-box guards
    enforce_wash_sale_30d: bool = True
    hard_block_prior_30d_buys: bool = False  # False = exact partial disallowance via per-lot binaries; True = hard block
    enforce_constructive_sale_1259: bool = True  # Blocks new shorts in any CIK held long & new longs in any CIK held short (gain or loss)
    wash_sale_mode: WashSaleMode = WashSaleMode.TWO_PASS_CONVEX
    # Exact per-lot binary MILP caps for conflicted partial-disallowance loss lots:
    # If conflicted_lot_count > cap or MILP exceeds time limit, fall back to zero immediate tax benefit on those lots.
    partial_disallowance_max_mip_lots: int = 25
    partial_disallowance_mip_time_limit_sec: float = 5.0

    @property
    def effective_st_rate(self) -> float:
        return max(0.0, float(self.st_tax_rate) + float(self.state_tax_rate))

    @property
    def effective_lt_rate(self) -> float:
        return max(0.0, float(self.lt_tax_rate) + float(self.state_tax_rate))


@dataclass
class ConstraintConfig:
    """Mandate book, bounds, risk caps, turnover, sector/style, liquidity, crowding, and soft hierarchy."""

    book_type: BookType = BookType.LONG_ONLY
    min_cash: float = 0.0
    max_cash: float = 0.0
    net_exposure_min: float = 1.0
    net_exposure_max: float = 1.0
    gross_exposure_min: float = 1.0
    gross_exposure_max: float = 1.0
    min_long_exposure: float | None = None
    max_long_exposure: float | None = None
    min_short_exposure: float = 0.0
    max_short_exposure: float = 0.0
    beta_min: float | None = None
    beta_max: float | None = None

    # Asset bounds & restrictions
    min_weight: float = 0.0
    max_weight: float = 0.05
    max_short_weight: float = 0.05
    active_weight_min: float | None = None
    active_weight_max: float | None = None
    asset_bounds: dict[str, list[float]] = field(default_factory=dict)
    locked_weights: dict[str, float] = field(default_factory=dict)
    excluded_tickers: list[str] = field(default_factory=list)
    do_not_buy: list[str] = field(default_factory=list)
    do_not_sell: list[str] = field(default_factory=list)
    do_not_short: list[str] = field(default_factory=list)
    no_trade: list[str] = field(default_factory=list)

    # Exact SOCP risk caps (annualized decimal vol, e.g., 0.02 = 2.0%)
    max_total_vol: float | None = None
    max_tracking_error: float | None = None
    max_factor_vol: float | None = None
    max_specific_vol: float | None = None
    max_active_factor_vol: float | None = None
    max_active_specific_vol: float | None = None

    # Turnover (1-way fraction of NAV)
    max_turnover: float | None = None
    max_buy_turnover: float | None = None
    max_sell_turnover: float | None = None

    # GICS-like Sector & Style Factor bounds
    sector_bounds: dict[str, list[float | None]] = field(default_factory=dict)
    sector_active_bounds: dict[str, list[float | None]] = field(default_factory=dict)
    default_sector_active_band: float | None = None
    style_bounds: dict[str, list[float | None]] = field(default_factory=dict)
    style_active_bounds: dict[str, list[float | None]] = field(default_factory=dict)
    default_style_active_band: float | None = None

    # Liquidity & capacity
    max_days_to_liquidate: float | None = None
    adv_participation: float = 0.10
    max_trade_adv_pct: float | None = None
    min_adv_usd: float | None = None
    min_market_cap_usd: float | None = None

    # Short crowding, locate caps & recall protection
    block_extreme_squeeze_shorts: bool = True
    block_crowded_shorts: bool = False
    max_crowded_short_pct: float | None = None
    max_weighted_short_dtc: float | None = None
    short_locate_caps: dict[str, float] = field(default_factory=dict)   # per-ticker max short weight
    recalled_tickers: list[str] = field(default_factory=list)          # forced short cover on next run

    # Hard vs. Soft constraint hierarchy
    priorities: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_CONSTRAINT_PRIORITIES))
    soft_penalty_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SOFT_PENALTIES))
    auto_relax_on_infeasible: bool = True

    def get_priority(self, group: str) -> ConstraintPriority:
        raw = self.priorities.get(group, ConstraintPriority.HARD.value)
        if isinstance(raw, ConstraintPriority):
            return raw
        return ConstraintPriority(str(raw))

    def get_soft_penalty(self, group: str) -> float:
        prio = self.get_priority(group)
        if prio == ConstraintPriority.HARD:
            return 0.0
        if group in self.soft_penalty_weights:
            return float(self.soft_penalty_weights[group])
        return float(self.soft_penalty_weights.get(prio.value, DEFAULT_SOFT_PENALTIES.get(prio.value, 10.0)))


@dataclass
class CardinalityConfig:
    """Cardinality (per-book long/short name limits), minimum holding, and minimum trade size controls."""

    mode: CardinalityMode = CardinalityMode.NONE
    max_names: int | None = None
    max_long_names: int | None = None
    max_short_names: int | None = None
    min_holding_weight: float = 0.0
    min_trade_weight: float = 0.0
    reweighted_l1_iters: int = 2
    mip_candidate_pool: int = 300


@dataclass
class AlphaConfig:
    """Expected return (alpha) generation and factor neutralization settings."""

    source: str = "none"  # none | csv | score_csv | factor_composite
    ic: float = 0.05
    vol_scale: str = "specific"  # specific | total
    factor_weights: dict[str, float] = field(default_factory=dict)
    alpha_scale: float = 0.02
    neutralize_market: bool = False
    neutralize_sectors: bool = False
    neutralize_styles: list[str] = field(default_factory=list)


@dataclass
class IntradayConfig:
    """Fast intraday re-solve settings and per-account proposal rate limits."""

    enabled: bool = False
    candidate_pool_size: int = 250
    min_interval_seconds: int = 300
    use_warm_start: bool = True


@dataclass
class OptimizationConfig:
    """Top-level declarative portfolio optimization configuration."""

    name: str = "custom_strategy"
    description: str = ""
    nav_usd: float = 10_000_000.0
    benchmark_type: BenchmarkType = BenchmarkType.TOP_500_CAP
    deduplicate_benchmark_cik: bool = False
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    constraints: ConstraintConfig = field(default_factory=ConstraintConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    tax: TaxConfig = field(default_factory=TaxConfig)
    cardinality: CardinalityConfig = field(default_factory=CardinalityConfig)
    alpha: AlphaConfig = field(default_factory=AlphaConfig)
    intraday: IntradayConfig = field(default_factory=IntradayConfig)
    solver_preference: list[str] = field(default_factory=lambda: ["CLARABEL", "OSQP", "SCS"])
    solver_tol: float = 1e-8

    def to_dict(self) -> dict[str, Any]:
        def _convert(obj: Any) -> Any:
            if isinstance(obj, Enum):
                return obj.value
            if isinstance(obj, Path):
                return str(obj)
            if isinstance(obj, dict):
                return {str(k): _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(v) for v in obj]
            return obj

        return _convert(asdict(self))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OptimizationConfig":
        raw = dict(data or {})
        obj_d = dict(raw.get("objective", {}))
        if "mode" in obj_d and not isinstance(obj_d["mode"], ObjectiveMode):
            obj_d["mode"] = ObjectiveMode(obj_d["mode"])
        objective = ObjectiveConfig(**obj_d)

        con_d = dict(raw.get("constraints", {}))
        if "book_type" in con_d and not isinstance(con_d["book_type"], BookType):
            con_d["book_type"] = BookType(con_d["book_type"])
        if "priorities" in con_d:
            merged_p = dict(DEFAULT_CONSTRAINT_PRIORITIES)
            merged_p.update({k: v.value if isinstance(v, Enum) else str(v) for k, v in con_d["priorities"].items()})
            con_d["priorities"] = merged_p
        if "soft_penalty_weights" in con_d:
            merged_w = dict(DEFAULT_SOFT_PENALTIES)
            merged_w.update({k: float(v) for k, v in con_d["soft_penalty_weights"].items()})
            con_d["soft_penalty_weights"] = merged_w
        constraints = ConstraintConfig(**con_d)

        costs = CostConfig(**dict(raw.get("costs", {})))

        tax_d = dict(raw.get("tax", {}))
        tax_d.pop("short_gain_always_st", None)  # Removed under statutory; ignore legacy key cleanly
        if "wash_sale_mode" in tax_d and not isinstance(tax_d["wash_sale_mode"], WashSaleMode):
            tax_d["wash_sale_mode"] = WashSaleMode(tax_d["wash_sale_mode"])
        tax = TaxConfig(**tax_d)

        card_d = dict(raw.get("cardinality", {}))
        if "mode" in card_d and not isinstance(card_d["mode"], CardinalityMode):
            card_d["mode"] = CardinalityMode(card_d["mode"])
        cardinality = CardinalityConfig(**card_d)

        alpha = AlphaConfig(**dict(raw.get("alpha", {})))
        intraday = IntradayConfig(**dict(raw.get("intraday", {})))

        bm = raw.get("benchmark_type", BenchmarkType.TOP_500_CAP)
        if not isinstance(bm, BenchmarkType):
            bm = BenchmarkType(bm)

        return cls(
            name=str(raw.get("name", "custom_strategy")),
            description=str(raw.get("description", "")),
            nav_usd=float(raw.get("nav_usd", 10_000_000.0)),
            benchmark_type=bm,
            deduplicate_benchmark_cik=bool(raw.get("deduplicate_benchmark_cik", False)),
            objective=objective,
            constraints=constraints,
            costs=costs,
            tax=tax,
            cardinality=cardinality,
            alpha=alpha,
            intraday=intraday,
            solver_preference=list(raw.get("solver_preference", ["CLARABEL", "OSQP", "SCS"])),
            solver_tol=float(raw.get("solver_tol", 1e-8)),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in {".yaml", ".yml"}:
            path.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        else:
            path.write_text(self.to_json() + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "OptimizationConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in {".yaml", ".yml"}:
            data = yaml.safe_load(text)
        else:
            data = json.loads(text)
        return cls.from_dict(data)


def list_presets(presets_dir: Path = DEFAULT_PRESETS_DIR) -> list[dict[str, Any]]:
    """Discover built-in or user JSON/YAML strategy presets."""
    presets_dir = Path(presets_dir)
    if not presets_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(presets_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in {".json", ".yaml", ".yml"}:
            try:
                cfg = OptimizationConfig.load(p)
                out.append(
                    {
                        "id": p.stem,
                        "name": cfg.name,
                        "description": cfg.description,
                        "path": str(p),
                        "book_type": cfg.constraints.book_type.value,
                        "objective_mode": cfg.objective.mode.value,
                        "tax_enabled": cfg.tax.enabled,
                        "max_long_names": cfg.cardinality.max_long_names,
                        "max_short_names": cfg.cardinality.max_short_names,
                    }
                )
            except Exception:
                continue
    return out
