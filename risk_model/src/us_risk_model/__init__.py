"""US Equity Cross-Sectional Fundamental Risk Model (`us-risk-model`).

Daily cross-sectional factor risk model (`B`, `F`, `D`) supporting market,
fundamental, corporate-action, short-interest, and Treasury data, designed for
standalone long/short risk decomposition, stress testing, and portfolio optimization.
"""

from .config import (
    ALL_STYLE_FACTORS,
    DEFAULT_STYLE_FACTORS,
    GICS_SECTORS,
    EstimationConfig,
    IngestConfig,
    RiskModelConfig,
    UniverseConfig,
)
from .demo import build_demo_risk_model, export_snapshot_artifacts, generate_synthetic_market
from .descriptors import build_yearly_coverage_report
from .ingest import get_cache_status, ingest_all
from .live_engine import (
    AccountEvaluation,
    BookMetrics,
    DeskShortTailAddon,
    DeskSpecificRiskAddon,
    LiveRiskEngine,
    RegimeAlert,
    check_regime_alerts,
)
from .massive_client import MassiveClient, load_massive_api_key
from .pipeline import RawDataBundle, build_risk_model, load_raw_data
from .portfolio_tools import (
    RiskModelSnapshot,
    compute_asset_risk_summary,
    decompose_portfolio_risk,
    estimate_borrow_tiers_with_fallback,
    find_tax_loss_substitutes,
    get_wash_sale_group_members,
    list_saved_runs,
)
from .snapshot_store import DatedSnapshotStore, build_dated_snapshot_series
from .stress import (
    DEFAULT_STRESS_EPISODES,
    StressEpisode,
    detect_sharpest_drawdown_rebound,
    replay_historical_episode,
    run_factor_shocks,
    save_episode_archive,
)

__version__ = "1.1.0"

__all__ = [
    "ALL_STYLE_FACTORS",
    "AccountEvaluation",
    "BookMetrics",
    "DEFAULT_STRESS_EPISODES",
    "DEFAULT_STYLE_FACTORS",
    "DatedSnapshotStore",
    "DeskShortTailAddon",
    "DeskSpecificRiskAddon",
    "EstimationConfig",
    "GICS_SECTORS",
    "IngestConfig",
    "LiveRiskEngine",
    "MassiveClient",
    "RawDataBundle",
    "RegimeAlert",
    "RiskModelConfig",
    "RiskModelSnapshot",
    "StressEpisode",
    "UniverseConfig",
    "__version__",
    "build_dated_snapshot_series",
    "build_demo_risk_model",
    "build_risk_model",
    "build_yearly_coverage_report",
    "check_regime_alerts",
    "compute_asset_risk_summary",
    "decompose_portfolio_risk",
    "detect_sharpest_drawdown_rebound",
    "estimate_borrow_tiers_with_fallback",
    "export_snapshot_artifacts",
    "find_tax_loss_substitutes",
    "generate_synthetic_market",
    "get_cache_status",
    "get_wash_sale_group_members",
    "ingest_all",
    "list_saved_runs",
    "load_massive_api_key",
    "load_raw_data",
    "replay_historical_episode",
    "run_factor_shocks",
    "save_episode_archive",
]
