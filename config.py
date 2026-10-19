"""配置中心：读取 .env -> Settings 数据类，并提供校验与脱敏输出。

所有可调参数都在 .env 中；CLI 参数（--dry-run 等）会覆盖对应字段。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv

from symbols import normalize_symbol

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"
# 标的池：美股（含 ETF）+ 加密（Alpaca 的加密交易对写作 BASE/QUOTE）
DEFAULT_SYMBOLS: tuple[str, ...] = (
    "TSM",
    "AVGO",
    "SPCX",
    "ABBV",
    "GOOG",
    "QQQ",
    "BTC/USD",
    "BNB/USD",
    "ETH/USD",
    "TRX/USD",
)
PLACEHOLDERS = {"", "your_paper_api_key", "your_paper_secret_key", "your_openrouter_api_key"}


class ConfigError(RuntimeError):
    """配置缺失或非法。"""


def mask(value: str | None, keep: int = 4) -> str:
    """脱敏显示密钥，避免日志泄露。"""
    if not value:
        return "(未设置)"
    text = str(value)
    if len(text) <= keep * 2:
        return text[:2] + "***"
    return f"{text[:keep]}...{text[-keep:]}"


def _text(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value or default


def _flag(name: str, default: bool = False) -> bool:
    value = _text(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "y", "on"}


def _number(name: str, default, cast=float):
    value = _text(name)
    if value is None:
        return cast(default)
    try:
        return cast(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"环境变量 {name} 需要是数字，当前值为 {value!r}") from exc


def _symbols(name: str = "SYMBOLS", default=DEFAULT_SYMBOLS) -> tuple[str, ...]:
    value = _text(name)
    if not value:
        return tuple(default)
    parts = [p.strip() for p in value.replace(";", ",").split(",") if p.strip()]
    if not parts:
        return tuple(default)
    return tuple(normalize_symbol(p) for p in parts)


@dataclass(frozen=True)
class Settings:
    """运行期配置（不可变；可用 dataclasses.replace 或 with_overrides 派生新配置）。"""

    # --- Alpaca ---
    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_paper: bool = True
    alpaca_data_feed: str = "iex"
    allow_live_trading: bool = False

    # --- OpenRouter / LLM ---
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "openai/gpt-4o-mini"
    openrouter_site_url: str = ""
    openrouter_app_name: str = "alpaca-paper-agent"
    llm_temperature: float = 0.2
    llm_timeout: float = 60.0
    llm_max_retries: int = 2

    # --- 标的与行情 ---
    symbols: tuple[str, ...] = DEFAULT_SYMBOLS
    bar_timeframe: str = "15Min"
    bar_limit: int = 96
    allow_stock_after_hours: bool = False

    # --- 风控 ---
    max_position_pct: float = 10.0
    risk_per_trade_pct: float = 1.0
    stop_loss_pct: float = 1.2      # 固定规则：浮亏 1.2% 立即止损平仓
    take_profit_pct: float = 2.0    # 固定规则：浮盈 2.0% 立即止盈平仓
    max_open_positions: int = 10     # 标的池 10 个品种，默认允许各自建仓
    min_cash_reserve_pct: float = 5.0
    max_trades_per_day: int = 10
    min_order_notional: float = 10.0
    crypto_protective_stop: bool = True
    force_exit_check: bool = True   # 每轮先做持仓巡检：浮盈/浮亏触及止盈止损线就强制平仓

    # --- 运行 ---
    dry_run: bool = False
    mock_llm: bool = False
    loop_interval_seconds: int = 300
    log_level: str = "INFO"
    log_file: str = "logs/agent.log"
    state_file: str = "state/agent_state.json"

    # ------------------------------------------------------------------ #
    def __post_init__(self) -> None:
        # 相对路径统一解析到项目根目录
        object.__setattr__(self, "log_file", str(self._abs(self.log_file)))
        object.__setattr__(self, "state_file", str(self._abs(self.state_file)))

    @staticmethod
    def _abs(path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def with_overrides(self, **kwargs) -> "Settings":
        """返回覆盖部分字段后的新配置（None 值忽略）。"""
        clean = {k: v for k, v in kwargs.items() if v is not None}
        return replace(self, **clean) if clean else self

    # ------------------------------------------------------------------ #
    def validate(self, require_llm: bool = True) -> None:
        """校验必填项与参数合理性，不通过则抛 ConfigError。"""
        problems: list[str] = []

        if (self.alpaca_api_key or "") in PLACEHOLDERS:
            problems.append("缺少 ALPACA_API_KEY（请在 .env 中填写 Paper API Key）")
        if (self.alpaca_secret_key or "") in PLACEHOLDERS:
            problems.append("缺少 ALPACA_SECRET_KEY（请在 .env 中填写 Paper Secret Key）")
        if not self.alpaca_paper and not self.allow_live_trading:
            problems.append(
                "ALPACA_PAPER=false 表示真实账户交易，已按安全策略拦截；"
                "若确实要用真钱交易，请显式设置 ALLOW_LIVE_TRADING=true"
            )
        if require_llm and not self.mock_llm and (self.openrouter_api_key or "") in PLACEHOLDERS:
            problems.append("缺少 OPENROUTER_API_KEY（或用 --mock-llm 跳过真实 LLM 调用）")
        if require_llm and not self.mock_llm and not self.openrouter_model:
            problems.append("缺少 OPENROUTER_MODEL（例如 openai/gpt-4o-mini）")

        if not self.symbols:
            problems.append("SYMBOLS 不能为空")
        if not 0 < self.max_position_pct <= 100:
            problems.append(f"MAX_POSITION_PCT 需在 (0, 100] 区间，当前 {self.max_position_pct}")
        if not 0 < self.risk_per_trade_pct <= self.max_position_pct:
            problems.append(
                f"RISK_PER_TRADE_PCT({self.risk_per_trade_pct}) 需大于 0 且不超过 "
                f"MAX_POSITION_PCT({self.max_position_pct})"
            )
        if not 0 < self.stop_loss_pct < 50:
            problems.append(f"STOP_LOSS_PCT 需在 (0, 50) 区间，当前 {self.stop_loss_pct}")
        if self.take_profit_pct <= 0:
            problems.append("TAKE_PROFIT_PCT 必须大于 0")
        if not 0 <= self.min_cash_reserve_pct < 100:
            problems.append(
                f"MIN_CASH_RESERVE_PCT 需在 [0, 100) 区间，当前 {self.min_cash_reserve_pct}"
            )
        if self.max_open_positions < 1:
            problems.append("MAX_OPEN_POSITIONS 至少为 1")
        if self.max_trades_per_day < 1:
            problems.append("MAX_TRADES_PER_DAY 至少为 1")
        if self.bar_limit < 20:
            problems.append(f"BAR_LIMIT 至少为 20（当前 {self.bar_limit}），指标计算需要足够K线")

        if problems:
            raise ConfigError("配置校验失败：\n  - " + "\n  - ".join(problems))

    def masked(self) -> dict:
        """脱敏后的配置摘要，便于启动时打印。"""
        return {
            "alpaca_api_key": mask(self.alpaca_api_key),
            "alpaca_secret_key": mask(self.alpaca_secret_key),
            "alpaca_paper": self.alpaca_paper,
            "alpaca_data_feed": self.alpaca_data_feed,
            "openrouter_api_key": mask(self.openrouter_api_key),
            "openrouter_model": self.openrouter_model,
            "symbols": list(self.symbols),
            "bar_timeframe": self.bar_timeframe,
            "bar_limit": self.bar_limit,
            "max_position_pct": self.max_position_pct,
            "risk_per_trade_pct": self.risk_per_trade_pct,
            "stop_loss_pct": self.stop_loss_pct,
            "take_profit_pct": self.take_profit_pct,
            "max_open_positions": self.max_open_positions,
            "max_trades_per_day": self.max_trades_per_day,
            "min_cash_reserve_pct": self.min_cash_reserve_pct,
            "min_order_notional": self.min_order_notional,
            "crypto_protective_stop": self.crypto_protective_stop,
            "force_exit_check": self.force_exit_check,
            "dry_run": self.dry_run,
            "mock_llm": self.mock_llm,
            "loop_interval_seconds": self.loop_interval_seconds,
        }


def load_settings(env_path: str | Path | None = None, require_llm: bool = True) -> Settings:
    """从 .env（或指定文件）加载配置并校验。"""
    path = Path(env_path) if env_path else ENV_PATH
    if path.exists():
        load_dotenv(path, override=False)  # 系统环境变量优先

    settings = Settings(
        alpaca_api_key=_text("ALPACA_API_KEY", "") or "",
        alpaca_secret_key=_text("ALPACA_SECRET_KEY", "") or "",
        alpaca_paper=_flag("ALPACA_PAPER", True),
        alpaca_data_feed=_text("ALPACA_DATA_FEED", "iex") or "iex",
        allow_live_trading=_flag("ALLOW_LIVE_TRADING", False),
        openrouter_api_key=_text("OPENROUTER_API_KEY", "") or "",
        openrouter_base_url=_text("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        openrouter_model=_text("OPENROUTER_MODEL", "openai/gpt-4o-mini") or "openai/gpt-4o-mini",
        openrouter_site_url=_text("OPENROUTER_SITE_URL", "") or "",
        openrouter_app_name=_text("OPENROUTER_APP_NAME", "alpaca-paper-agent") or "",
        llm_temperature=_number("LLM_TEMPERATURE", 0.2),
        llm_timeout=_number("LLM_TIMEOUT", 60.0),
        llm_max_retries=_number("LLM_MAX_RETRIES", 2, int),
        symbols=_symbols(),
        bar_timeframe=_text("BAR_TIMEFRAME", "15Min") or "15Min",
        bar_limit=_number("BAR_LIMIT", 96, int),
        allow_stock_after_hours=_flag("ALLOW_STOCK_AFTER_HOURS", False),
        max_position_pct=_number("MAX_POSITION_PCT", 10.0),
        risk_per_trade_pct=_number("RISK_PER_TRADE_PCT", 1.0),
        stop_loss_pct=_number("STOP_LOSS_PCT", 1.2),
        take_profit_pct=_number("TAKE_PROFIT_PCT", 2.0),
        max_open_positions=_number("MAX_OPEN_POSITIONS", 10, int),
        min_cash_reserve_pct=_number("MIN_CASH_RESERVE_PCT", 5.0),
        max_trades_per_day=_number("MAX_TRADES_PER_DAY", 10, int),
        min_order_notional=_number("MIN_ORDER_NOTIONAL", 10.0),
        crypto_protective_stop=_flag("CRYPTO_PROTECTIVE_STOP", True),
        force_exit_check=_flag("FORCE_EXIT_CHECK", True),
        dry_run=_flag("DRY_RUN", False),
        loop_interval_seconds=_number("LOOP_INTERVAL_SECONDS", 300, int),
        log_level=(_text("LOG_LEVEL", "INFO") or "INFO").upper(),
        log_file=_text("LOG_FILE", "logs/agent.log") or "logs/agent.log",
        state_file=_text("STATE_FILE", "state/agent_state.json") or "state/agent_state.json",
    )
    settings.validate(require_llm=require_llm)
    return settings
