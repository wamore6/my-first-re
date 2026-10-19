"""行情数据模块：最新报价 + 历史K线 + 轻量技术指标。

- 美股：``StockHistoricalDataClient``
- 加密：``CryptoHistoricalDataClient``

刻意不依赖 pandas：``BarSet.data`` 直接给出 Bar 对象列表，便于最小化部署。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, List, Optional

from alpaca.data.historical import CryptoHistoricalDataClient, StockHistoricalDataClient
from alpaca.data.requests import (
    CryptoBarsRequest,
    CryptoLatestQuoteRequest,
    StockBarsRequest,
    StockLatestQuoteRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

from config import Settings
from logger import get_logger
from symbols import asset_class, is_crypto, normalize_symbol

try:  # alpaca-py 旧版本可能没有 DataFeed
    from alpaca.data.enums import DataFeed
except Exception:  # pragma: no cover
    DataFeed = None  # type: ignore[assignment]


class MarketDataError(RuntimeError):
    """行情获取失败（权限、网络、标的非法等）。"""


# 别名 -> 规范单位（顺序重要：先长后短）
_UNIT_ALIASES: tuple[tuple[str, str], ...] = (
    ("month", "month"),
    ("mon", "month"),
    ("mo", "month"),
    ("minute", "minute"),
    ("min", "minute"),
    ("m", "minute"),
    ("hour", "hour"),
    ("h", "hour"),
    ("day", "day"),
    ("d", "day"),
    ("week", "week"),
    ("w", "week"),
)
_UNIT_OBJECTS = {
    "minute": TimeFrameUnit.Minute,
    "hour": TimeFrameUnit.Hour,
    "day": TimeFrameUnit.Day,
    "week": TimeFrameUnit.Week,
    "month": TimeFrameUnit.Month,
}
_MINUTES_PER_UNIT = {"minute": 1, "hour": 60, "day": 1440, "week": 10080, "month": 43200}


def _parse_timeframe_parts(text: str) -> tuple[int, str]:
    """把 "15Min" / "1Hour" / "1Day" / "15" 解析为 (数量, 单位)。"""
    raw = str(text or "").strip().lower()
    if not raw:
        return 15, "minute"
    digits = "".join(ch for ch in raw if ch.isdigit())
    letters = "".join(ch for ch in raw if ch.isalpha())
    amount = int(digits) if digits else 1
    if not letters:
        return amount, "minute"
    for alias, unit in _UNIT_ALIASES:
        if letters.startswith(alias):
            return amount, unit
    raise MarketDataError(f"无法识别的K线周期：{text!r}（例：15Min / 1Hour / 1Day）")


def parse_timeframe(text: str) -> TimeFrame:
    """转换为 alpaca 的 ``TimeFrame`` 对象。"""
    amount, unit = _parse_timeframe_parts(text)
    return TimeFrame(amount, _UNIT_OBJECTS[unit])


def timeframe_minutes(text: str) -> float:
    """周期对应的分钟数（用于估算取数窗口）。"""
    amount, unit = _parse_timeframe_parts(text)
    return float(amount) * _MINUTES_PER_UNIT[unit]


# --------------------------------------------------------------------------- #
# 技术指标（纯 Python 实现，够用即可）
# --------------------------------------------------------------------------- #
def sma(values: List[float], period: int) -> Optional[float]:
    """简单移动平均。"""
    if period <= 0 or len(values) < period:
        return None
    return sum(values[-period:]) / period


def rsi(values: List[float], period: int = 14) -> Optional[float]:
    """Wilder RSI。数据不足返回 None。"""
    if period <= 0 or len(values) <= period:
        return None
    gains: List[float] = []
    losses: List[float] = []
    for prev, cur in zip(values, values[1:]):
        delta = cur - prev
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def pct_change(values: List[float], lookback: int) -> Optional[float]:
    """区间涨跌幅（%）。"""
    if len(values) < 2:
        return None
    k = min(max(lookback, 1), len(values) - 1)
    base = values[-k - 1]
    if not base:
        return None
    return (values[-1] / base - 1.0) * 100.0


def stdev_of_returns(values: List[float]) -> Optional[float]:
    """收益率标准差（%），作为波动率代理指标。"""
    if len(values) < 3:
        return None
    returns = [values[i] / values[i - 1] - 1.0 for i in range(1, len(values)) if values[i - 1]]
    if len(returns) < 2:
        return None
    mean = sum(returns) / len(returns)
    variance = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    return math.sqrt(variance) * 100.0


def _round(value: Optional[float], digits: int = 4) -> Optional[float]:
    return None if value is None else round(float(value), digits)


def _to_float(value: Any) -> Optional[float]:
    """把 Decimal / str / None 安全转为 float。"""
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _trend_label(price: float, fast: Optional[float], slow: Optional[float], rsi_value: Optional[float]) -> str:
    """根据均线与 RSI 给出粗略趋势描述，帮助 LLM 快速理解行情。"""
    if fast is None or slow is None:
        label = "数据不足"
    elif price > fast > slow:
        label = "偏多（价格>SMA10>SMA30）"
    elif price < fast < slow:
        label = "偏空（价格<SMA10<SMA30）"
    else:
        label = "震荡（均线纠缠）"
    if rsi_value is not None:
        if rsi_value >= 70:
            label += "，RSI超买"
        elif rsi_value <= 30:
            label += "，RSI超卖"
    return label


@dataclass
class Candle:
    """一根K线。"""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float

    def as_row(self) -> str:
        ts = self.timestamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M")
        return (
            f"{ts} | {self.open:.6g} {self.high:.6g} {self.low:.6g} {self.close:.6g} "
            f"| vol {self.volume:.4g}"
        )


@dataclass
class MarketSnapshot:
    """某标的的行情快照，供 LLM 决策使用。"""

    symbol: str
    asset_class: str
    timeframe: str
    price: float
    bid: Optional[float] = None
    ask: Optional[float] = None
    spread_pct: Optional[float] = None
    quote_time: Optional[datetime] = None
    candles: List[Candle] = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def recent_candles(self, count: int = 12) -> List[Candle]:
        return self.candles[-count:] if count > 0 else list(self.candles)

    def to_prompt_text(self, candle_rows: int = 12) -> str:
        """渲染成紧凑文本，塞进 LLM prompt。"""
        lines: List[str] = [
            f"标的：{self.symbol}（{self.asset_class}）  周期：{self.timeframe}",
            f"最新价：{self.price:.6g}",
        ]
        if self.bid is not None and self.ask is not None:
            spread = f"{self.spread_pct:.3f}%" if self.spread_pct is not None else "未知"
            lines.append(f"盘口：买一 {self.bid:.6g} / 卖一 {self.ask:.6g}（价差 {spread}）")
        if self.quote_time is not None:
            stamp = self.quote_time.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(f"报价时间(UTC)：{stamp}")

        stats = self.stats or {}
        parts = []
        for key, label, fmt in (
            ("change_pct", "区间涨跌", "{:+.2f}%"),
            ("sma_fast", "SMA10", "{:.6g}"),
            ("sma_slow", "SMA30", "{:.6g}"),
            ("rsi14", "RSI14", "{:.1f}"),
            ("volatility_pct", "波动率", "{:.2f}%"),
            ("range_high", "区间最高", "{:.6g}"),
            ("range_low", "区间最低", "{:.6g}"),
            ("avg_volume", "均量", "{:.4g}"),
        ):
            value = stats.get(key)
            if value is not None:
                parts.append(f"{label} {fmt.format(value)}")
        if parts:
            lines.append("区间统计：" + " | ".join(parts))
        if stats.get("trend"):
            lines.append(f"趋势：{stats['trend']}")
        if self.candles:
            lines.append(f"最近 {candle_rows} 根K线（UTC | 开 高 低 收 | 量）：")
            lines.extend(f"  {c.as_row()}" for c in self.recent_candles(candle_rows))
        else:
            lines.append("K线：暂无")
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "asset_class": self.asset_class,
            "timeframe": self.timeframe,
            "price": self.price,
            "bid": self.bid,
            "ask": self.ask,
            "spread_pct": self.spread_pct,
            "stats": self.stats,
            "candles": len(self.candles),
        }


# --------------------------------------------------------------------------- #
# 行情获取器
# --------------------------------------------------------------------------- #
class DataFetcher:
    """获取最新报价与历史K线。

    ``stock_client`` / ``crypto_client`` 可注入，便于离线测试（见 tests/）。
    """

    def __init__(self, settings: Settings, stock_client=None, crypto_client=None, logger=None) -> None:
        self.settings = settings
        self.log = logger or get_logger("data_fetcher")
        self._stock_client = stock_client
        self._crypto_client = crypto_client

    # --- 懒加载客户端（避免未使用时就去连接） ---
    @property
    def stock_client(self):
        if self._stock_client is None:
            self._stock_client = StockHistoricalDataClient(
                self.settings.alpaca_api_key, self.settings.alpaca_secret_key
            )
        return self._stock_client

    @property
    def crypto_client(self):
        if self._crypto_client is None:
            self._crypto_client = CryptoHistoricalDataClient(
                self.settings.alpaca_api_key, self.settings.alpaca_secret_key
            )
        return self._crypto_client

    def _feed_candidates(self) -> List[Any]:
        """股票行情数据源候选：配置值 -> IEX -> 不传 feed（默认）。

        免费账户用 SIP 会 403，这里做自动回退，避免第一次跑就失败。
        """
        candidates: List[Any] = []
        if DataFeed is not None:
            configured = getattr(DataFeed, str(self.settings.alpaca_data_feed or "").upper(), None)
            candidates.append(configured)
            candidates.append(getattr(DataFeed, "IEX", None))
        candidates.append(None)
        seen, unique = set(), []
        for item in candidates:
            key = getattr(item, "value", item)
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
        return unique

    def _stock_call(self, make_request, send, label: str):
        """调用股票数据接口，逐个尝试数据源。"""
        errors: List[Exception] = []
        for feed in self._feed_candidates():
            try:
                request = make_request(feed)
                return send(request)
            except Exception as exc:  # 权限/网络/参数不兼容都走这里
                errors.append(exc)
                self.log.debug("%s 使用数据源 %s 失败：%s", label, getattr(feed, "value", "default"), exc)
        detail = errors[-1] if errors else "未知错误"
        raise MarketDataError(f"{label} 获取失败：{detail}")

    # ------------------------------------------------------------------ #
    def get_latest_quote(self, symbol: str) -> dict:
        """获取最新报价，返回 bid/ask/mid/spread_pct/timestamp。"""
        symbol = normalize_symbol(symbol)
        if is_crypto(symbol):
            request = CryptoLatestQuoteRequest(symbol_or_symbols=[symbol])
            try:
                response = self.crypto_client.get_crypto_latest_quote(request)
            except Exception as exc:
                raise MarketDataError(f"获取 {symbol} 加密报价失败：{exc}") from exc
        else:
            response = self._stock_call(
                lambda feed: StockLatestQuoteRequest(
                    symbol_or_symbols=[symbol], **({"feed": feed} if feed is not None else {})
                ),
                lambda request: self.stock_client.get_stock_latest_quote(request),
                f"{symbol} 最新报价",
            )

        quote = response.get(symbol) if hasattr(response, "get") else None
        if quote is None:
            raise MarketDataError(f"{symbol} 未返回报价数据")

        bid = _to_float(getattr(quote, "bid_price", None))
        ask = _to_float(getattr(quote, "ask_price", None))
        mid = None
        if bid and ask and bid > 0 and ask > 0:
            mid = (bid + ask) / 2.0
        spread_pct = None
        if mid and ask and bid:
            spread_pct = max(0.0, (ask - bid) / mid * 100.0)
        return {
            "symbol": symbol,
            "bid": bid,
            "ask": ask,
            "mid": mid,
            "spread_pct": _round(spread_pct, 4),
            "timestamp": getattr(quote, "timestamp", None),
        }

    # ------------------------------------------------------------------ #
    def _lookback_window(self, timeframe_text: str, bar_limit: int) -> timedelta:
        """按周期估算取数窗口，保证窗口内至少有 bar_limit 根K线。"""
        minutes = timeframe_minutes(timeframe_text)
        if minutes >= _MINUTES_PER_UNIT["day"]:
            return timedelta(days=max(int(bar_limit * 1.7) + 10, 30))  # 覆盖周末与节假日
        return timedelta(minutes=minutes * bar_limit * 1.7 + 120)

    def get_candles(self, symbol: str, limit: int | None = None, timeframe: str | None = None) -> List[Candle]:
        """获取历史K线（升序，最后一根是最新的）。"""
        symbol = normalize_symbol(symbol)
        bar_limit = int(limit or self.settings.bar_limit)
        tf_text = timeframe or self.settings.bar_timeframe
        timeframe_obj = parse_timeframe(tf_text)
        start = datetime.now(timezone.utc) - self._lookback_window(tf_text, bar_limit)
        api_limit = min(1000, max(bar_limit * 2, 50))

        if is_crypto(symbol):
            request = CryptoBarsRequest(
                symbol_or_symbols=[symbol], timeframe=timeframe_obj, start=start, limit=api_limit
            )
            try:
                response = self.crypto_client.get_crypto_bars(request)
            except Exception as exc:
                raise MarketDataError(f"获取 {symbol} 加密K线失败：{exc}") from exc
        else:
            response = self._stock_call(
                lambda feed: StockBarsRequest(
                    symbol_or_symbols=[symbol],
                    timeframe=timeframe_obj,
                    start=start,
                    limit=api_limit,
                    **({"feed": feed} if feed is not None else {}),
                ),
                lambda request: self.stock_client.get_stock_bars(request),
                f"{symbol} K线",
            )

        bars = (getattr(response, "data", None) or {}).get(symbol) or []
        candles = [candle for candle in (self._to_candle(bar) for bar in bars) if candle is not None]
        if not candles:
            raise MarketDataError(f"{symbol} 未返回K线数据（周期 {tf_text}）")
        return candles[-bar_limit:]

    @staticmethod
    def _to_candle(bar) -> Optional[Candle]:
        try:
            return Candle(
                timestamp=bar.timestamp,
                open=float(bar.open),
                high=float(bar.high),
                low=float(bar.low),
                close=float(bar.close),
                volume=float(bar.volume or 0),
            )
        except (AttributeError, TypeError, ValueError):
            return None

    # ------------------------------------------------------------------ #
    def get_snapshot(self, symbol: str, timeframe: str | None = None, bar_limit: int | None = None) -> MarketSnapshot:
        """获取一个标的的完整快照（报价 + K线 + 指标）。"""
        symbol = normalize_symbol(symbol)
        tf_text = timeframe or self.settings.bar_timeframe
        quote = self.get_latest_quote(symbol)
        candles = self.get_candles(symbol, limit=bar_limit, timeframe=tf_text)

        closes = [c.close for c in candles]
        volumes = [c.volume for c in candles]
        price = quote.get("mid") or closes[-1]

        fast = sma(closes, 10)
        slow = sma(closes, 30)
        rsi_value = rsi(closes, 14)
        stats = {
            "change_pct": _round(pct_change(closes, min(len(closes) - 1, 20)), 3),
            "sma_fast": _round(fast, 6),
            "sma_slow": _round(slow, 6),
            "rsi14": _round(rsi_value, 2),
            "volatility_pct": _round(stdev_of_returns(closes[-30:]), 3),
            "range_high": _round(max(c.high for c in candles), 6),
            "range_low": _round(min(c.low for c in candles), 6),
            "avg_volume": _round(sum(volumes[-20:]) / len(volumes[-20:]), 4) if volumes else None,
            "candle_count": len(candles),
            "trend": _trend_label(price, fast, slow, rsi_value),
        }

        snapshot = MarketSnapshot(
            symbol=symbol,
            asset_class=asset_class(symbol),
            timeframe=tf_text,
            price=float(price),
            bid=quote.get("bid") or None,
            ask=quote.get("ask") or None,
            spread_pct=quote.get("spread_pct"),
            quote_time=quote.get("timestamp"),
            candles=candles,
            stats=stats,
        )
        self.log.info(
            "行情 %s 价格=%.6g 涨跌=%s RSI14=%s 趋势=%s 报价时间=%s",
            symbol,
            snapshot.price,
            stats.get("change_pct"),
            stats.get("rsi14"),
            stats.get("trend"),
            snapshot.quote_time,
        )
        return snapshot

    def try_snapshot(self, symbol: str, timeframe: str | None = None) -> tuple[Optional[MarketSnapshot], Optional[str]]:
        """容错版 get_snapshot：失败返回 (None, 错误信息) 而不抛异常。"""
        try:
            return self.get_snapshot(symbol, timeframe=timeframe), None
        except MarketDataError as exc:
            self.log.error("行情获取失败：%s", exc)
            return None, str(exc)
        except Exception as exc:  # 兜底，避免单个标的打断整轮决策
            self.log.exception("行情获取异常：%s", exc)
            return None, str(exc)

    def summarize(self, snapshot: MarketSnapshot) -> str:
        """一行摘要，便于日志。"""
        return (
            f"{snapshot.symbol}[{snapshot.asset_class}] 价格={snapshot.price:.6g} "
            f"涨跌={snapshot.stats.get('change_pct')}% RSI14={snapshot.stats.get('rsi14')} "
            f"({snapshot.stats.get('trend')})"
        )
