"""离线全链路自测：不联网、不下真单，验证 data_fetcher -> llm_agent -> risk_manager -> executor。

运行：
    python tests/test_offline_pipeline.py

说明：所有 Alpaca / OpenRouter 客户端都被替换成内存假对象，可安全反复运行。
"""

from __future__ import annotations

import math
import sys
import traceback
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce  # noqa: E402

from config import Settings  # noqa: E402
from data_fetcher import (  # noqa: E402
    Candle,
    DataFetcher,
    MarketSnapshot,
    parse_timeframe,
    rsi,
    sma,
    timeframe_minutes,
)
from executor import AlpacaExecutor  # noqa: E402
from llm_agent import Decision, LLMAgent, build_user_prompt  # noqa: E402
from logger import setup_logging  # noqa: E402
from main import TradingAgent  # noqa: E402
from positions import (  # noqa: E402
    CLOSE_LONG,
    CLOSE_SHORT,
    COVER_SHORT,
    OPEN_LONG,
    OPEN_SHORT,
    intent_for,
    position_state,
    short_allowed,
)
from risk_manager import RiskManager  # noqa: E402
from state import StateStore  # noqa: E402
from symbols import asset_class, normalize_symbol  # noqa: E402

PASSED: list = []
FAILED: list = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        PASSED.append(name)
        print(f"  [PASS] {name}")
    else:
        FAILED.append(name)
        print(f"  [FAIL] {name} {detail}")


# --------------------------------------------------------------------------- #
# 假对象：行情
# --------------------------------------------------------------------------- #
class FakeQuote:
    def __init__(self, price: float) -> None:
        self.bid_price = price - 0.02
        self.ask_price = price + 0.02
        self.bid_size = 100
        self.ask_size = 100
        self.timestamp = datetime.now(timezone.utc)


class FakeBar:
    def __init__(self, ts, close: float) -> None:
        self.timestamp = ts
        self.open = close - 0.1
        self.high = close + 0.5
        self.low = close - 0.5
        self.close = close
        self.volume = 1000.0
        self.vwap = close


class FakeBarSet:
    def __init__(self, data: dict) -> None:
        self.data = data


class _FakeDataClient:
    """股票 / 加密历史行情客户端的最小替身。"""

    def __init__(self, closes: list) -> None:
        self.closes = list(closes)

    @staticmethod
    def _symbol(request) -> str:
        value = request.symbol_or_symbols
        return value if isinstance(value, str) else value[0]

    def _bar_set(self, symbol: str) -> FakeBarSet:
        now = datetime.now(timezone.utc)
        total = len(self.closes)
        bars = [
            FakeBar(now - timedelta(minutes=15 * (total - i)), close)
            for i, close in enumerate(self.closes)
        ]
        return FakeBarSet({symbol: bars})


class FakeStockDataClient(_FakeDataClient):
    def get_stock_latest_quote(self, request):
        symbol = self._symbol(request)
        return {symbol: FakeQuote(self.closes[-1])}

    def get_stock_bars(self, request):
        return self._bar_set(self._symbol(request))


class FakeCryptoDataClient(_FakeDataClient):
    def get_crypto_latest_quote(self, request):
        symbol = self._symbol(request)
        return {symbol: FakeQuote(self.closes[-1])}

    def get_crypto_bars(self, request):
        return self._bar_set(self._symbol(request))


# --------------------------------------------------------------------------- #
# 假对象：交易账户
# --------------------------------------------------------------------------- #
class FakeAccount:
    def __init__(self, equity: float, cash: float) -> None:
        self.equity = Decimal(str(equity))
        self.cash = Decimal(str(cash))
        self.buying_power = Decimal(str(cash * 2))
        self.portfolio_value = Decimal(str(equity))
        self.daytrade_count = 0
        self.trading_blocked = False
        self.status = "ACTIVE"


class FakePosition:
    def __init__(self, symbol: str, qty: float, avg_entry: float, current: float, side: str | None = None) -> None:
        self.symbol = symbol
        self.qty = Decimal(str(qty))
        self.avg_entry_price = Decimal(str(avg_entry))
        self.current_price = Decimal(str(current))
        self.market_value = Decimal(str(qty * current))
        self.unrealized_pl = Decimal("0")
        self.unrealized_plpc = Decimal("0")
        # Alpaca 约定：空头 qty 为负数、side 为 "short"
        self.side = side or ("long" if float(qty) >= 0 else "short")


class FakeOrder:
    counter = 0

    def __init__(self, status: str = "accepted") -> None:
        FakeOrder.counter += 1
        self.id = f"fake-order-{FakeOrder.counter}"
        self.status = status


class FakeTradingClient:
    """TradingClient 的最小替身，记录所有提交/撤销/平仓动作。"""

    def __init__(
        self,
        positions=None,
        equity: float = 100000.0,
        cash: float = 100000.0,
        market_open: bool = True,
    ) -> None:
        self.positions = list(positions or [])
        self.account = FakeAccount(equity, cash)
        self.market_open = market_open
        self.submitted: list = []
        self.closed: list = []
        self.cancelled: list = []
        self.open_orders: list = []

    def get_account(self):
        return self.account

    def get_all_positions(self):
        return list(self.positions)

    def get_clock(self):
        return SimpleNamespace(
            is_open=self.market_open,
            next_open=datetime.now(timezone.utc),
            next_close=datetime.now(timezone.utc),
        )

    def get_orders(self, filter=None):  # noqa: A002 - 与 SDK 参数名保持一致
        return list(self.open_orders)

    def cancel_order_by_id(self, order_id):
        self.cancelled.append(str(order_id))

    def submit_order(self, order_data):
        self.submitted.append(order_data)
        return FakeOrder()

    def close_position(self, symbol_or_asset_id, **kwargs):
        self.closed.append(str(symbol_or_asset_id))
        return FakeOrder()


# --------------------------------------------------------------------------- #
# 假对象：OpenRouter(OpenAI) 客户端
# --------------------------------------------------------------------------- #
class FakeResponse:
    def __init__(self, content: str) -> None:
        self.choices = [SimpleNamespace(message=SimpleNamespace(content=content))]
        self.usage = SimpleNamespace(prompt_tokens=111, completion_tokens=22, total_tokens=133)
        self.model = "fake/model"


class FakeCompletions:
    def __init__(self, contents: list) -> None:
        self.contents = list(contents)
        self.calls: list = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.contents) > 1:
            content = self.contents.pop(0)
        else:
            content = self.contents[0] if self.contents else ""
        if isinstance(content, Exception):
            raise content
        return FakeResponse(content)


class FakeOpenAI:
    def __init__(self, contents: list) -> None:
        self.completions = FakeCompletions(contents)
        self.chat = SimpleNamespace(completions=self.completions)


# --------------------------------------------------------------------------- #
# 行情序列构造
# --------------------------------------------------------------------------- #
def uptrend_closes(count: int = 60, start: float = 100.0) -> list:
    """+2 / -1 交替上涨：保证 价格 > SMA10 > SMA30 且 RSI≈66（未超买）。"""
    closes: list = []
    price = start
    for index in range(count):
        if index:
            price += 2.0 if index % 2 == 1 else -1.0
        closes.append(price)
    return closes


def flat_closes(count: int = 60, value: float = 100.0) -> list:
    return [value] * count


# --------------------------------------------------------------------------- #
# 组装被测系统
# --------------------------------------------------------------------------- #
def make_settings(tmp_dir: Path, **overrides) -> Settings:
    base = dict(
        alpaca_api_key="test-key",
        alpaca_secret_key="test-secret",
        alpaca_paper=True,
        openrouter_api_key="test-openrouter-key",
        openrouter_model="fake/model",
        symbols=("GOOG", "BTC/USD"),
        mock_llm=True,
        dry_run=False,
        bar_limit=60,
        bar_timeframe="15Min",
        max_position_pct=10.0,
        risk_per_trade_pct=1.0,
        stop_loss_pct=1.2,
        take_profit_pct=2.0,
        min_cash_reserve_pct=5.0,
        max_open_positions=3,
        max_trades_per_day=10,
        min_order_notional=10.0,
        log_file=str(tmp_dir / "agent.log"),
        state_file=str(tmp_dir / "state.json"),
    )
    base.update(overrides)
    return Settings(**base)


def build_stack(settings: Settings, closes: list, positions=None, llm=None, trading=None, state=None):
    """构造全内存依赖：(agent, fetcher, executor, risk, state, trading)。"""
    trading = trading or FakeTradingClient(positions=positions)
    state = state or StateStore(settings.state_file)
    fetcher = DataFetcher(
        settings,
        stock_client=FakeStockDataClient(closes),
        crypto_client=FakeCryptoDataClient(closes),
    )
    executor = AlpacaExecutor(settings, client=trading)
    llm_agent = llm or LLMAgent(settings, mock=True)
    risk = RiskManager(settings, state=state)
    agent = TradingAgent(
        settings,
        data_fetcher=fetcher,
        executor=executor,
        llm_agent=llm_agent,
        risk_manager=risk,
        state=state,
    )
    return agent, fetcher, executor, risk, state, trading


def order_field(order, name: str, default=None):
    """读取 alpaca 请求对象的字段，兼容枚举与字符串两种形态。"""
    value = getattr(order, name, default)
    return getattr(value, "value", value)


def order_type_of(order) -> str:
    """订单类型字符串（不同 SDK 版本可能叫 order_type 或 type）。"""
    value = order_field(order, "order_type") or order_field(order, "type") or ""
    return str(value).lower()


LOG_PATH = PROJECT_ROOT / "logs" / "test-run.log"


def _raises(func) -> bool:
    try:
        func()
    except Exception:
        return True
    return False


# --------------------------------------------------------------------------- #
# 测试用例
# --------------------------------------------------------------------------- #
def test_symbols_and_timeframe() -> None:
    print("\n[1] 标的规范化、K线周期与多空意图")
    check("btc-usd -> BTC/USD", normalize_symbol("btc-usd") == "BTC/USD")
    check("BTCUSD -> BTC/USD", normalize_symbol("BTCUSD") == "BTC/USD")
    check("goog -> GOOG", normalize_symbol("goog") == "GOOG")
    check("资产类别识别", asset_class("BTC/USD") == "crypto" and asset_class("GOOG") == "stock")
    check("15Min -> 15 分钟", timeframe_minutes("15Min") == 15)
    check("1Hour -> 60 分钟", timeframe_minutes("1Hour") == 60)
    check("1Day -> 1440 分钟", timeframe_minutes("1Day") == 1440)
    check("纯数字按分钟解析", timeframe_minutes("5") == 5)
    check("parse_timeframe 可用", parse_timeframe("15Min") is not None)

    check("股票允许做空", short_allowed("stock") and short_allowed(asset_class("GOOG")))
    check("加密不允许做空", not short_allowed("crypto"))
    flat = position_state(None)
    long_pos = position_state({"qty": 10, "side": "long"})
    short_pos = position_state({"qty": -10, "side": "short"})
    check("无持仓识别", flat.is_flat and flat.label() == "无持仓")
    check("多头识别", long_pos.is_long and long_pos.abs_qty == 10.0)
    check("空头识别（qty 为负）", short_pos.is_short and short_pos.abs_qty == 10.0, short_pos.label())
    check("无持仓 BUY = 开多", intent_for("BUY", flat, "stock") == OPEN_LONG)
    check("无持仓 SELL = 开空", intent_for("SELL", flat, "stock") == OPEN_SHORT)
    check("空头 BUY = 回补", intent_for("BUY", short_pos, "stock") == COVER_SHORT)
    check("多头 SELL = 减多", intent_for("SELL", long_pos, "stock") == "REDUCE_LONG")
    check("空头继续 SELL = 加空", intent_for("SELL", short_pos, "stock") == "ADD_SHORT")
    check("加密空仓 SELL 被拒", intent_for("SELL", flat, "crypto") == "NONE")


def test_indicators() -> None:
    print("\n[2] 技术指标")
    values = list(range(1, 21))
    check("SMA10", math.isclose(sma(values, 10) or 0.0, 15.5), f"得到 {sma(values, 10)}")
    value = rsi(uptrend_closes(), 14)
    check("上升行情 RSI 在 60~70", value is not None and 60 <= value <= 70, f"得到 {value}")
    check("数据不足返回 None", rsi([1, 2, 3], 14) is None)


def test_prompt_and_parsing() -> None:
    print("\n[3] Prompt 构造与决策解析")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        fetcher = DataFetcher(
            settings,
            stock_client=FakeStockDataClient(uptrend_closes()),
            crypto_client=FakeCryptoDataClient(uptrend_closes()),
        )
        snapshot = fetcher.get_snapshot("GOOG")
        llm = LLMAgent(settings, mock=True)

    prompt = build_user_prompt(
        snapshot,
        account={"equity": 100000, "cash": 50000},
        position=None,
        limits={
            "max_position_pct": 10,
            "risk_per_trade_pct": 1,
            "stop_loss_pct": 2,
            "take_profit_pct": 4,
            "asset_class": "stock",
            "allow_short": True,
            "position_side": "flat",
        },
    )
    check("prompt 含行情段", "## 行情数据" in prompt and "GOOG" in prompt)
    check("prompt 含账户段", "## 账户信息" in prompt and "100000" in prompt)
    check("prompt 含风控段", "## 风控约束" in prompt)
    check("prompt 含无持仓提示", "无持仓" in prompt)
    check("prompt 含持仓方向", "持仓方向" in prompt)
    check("prompt 说明股票可多可空", "可做多与做空" in prompt and "开空" in prompt)
    check("prompt 含固定 RSI 阈值", "RSI14 ≤ 48" in prompt and "RSI14 ≥ 52" in prompt)
    check("prompt 含固定止盈止损", "止盈 +2.0%" in prompt and "止损 -1.2%" in prompt)

    short_prompt = build_user_prompt(
        snapshot,
        account={"equity": 100000},
        position={"qty": -10, "side": "short", "avg_entry_price": 140},
        limits={"asset_class": "stock", "allow_short": True, "position_side": "short"},
    )
    check("空头 prompt 标注持空与平仓", "空头" in short_prompt and "持空" in short_prompt and "平仓" in short_prompt)
    crypto_prompt = build_user_prompt(
        snapshot,
        limits={"asset_class": "crypto", "allow_short": False, "position_side": "flat"},
    )
    check("加密 prompt 禁止开空", "不允许开空" in crypto_prompt)

    payload = llm._parse_json(
        '```json\n{"action": "CLOSE", "symbol": "BTC/USD", "size_pct": 100, '
        '"confidence": 0.8, "reason": "落袋"}\n```'
    )
    decision = Decision.from_payload(payload, "BTC/USD", position={"qty": 0.5, "side": "long"})
    check(
        "代码块 JSON 可解析，持多 CLOSE->SELL",
        decision.action == "SELL" and decision.size_pct == 100.0 and decision.label == "平仓",
        decision.summary(),
    )
    check("非法 JSON 抛错", _raises(lambda: llm._parse_json("完全没有 JSON 内容")))
    check("0.05 归一化为 5%", Decision.from_payload({"action": "BUY", "size_pct": 0.05}, "GOOG").size_pct == 5.0)
    hold = Decision.from_payload({"action": "HOLD", "size_pct": 50, "qty": 3}, "GOOG")
    check("HOLD 清空仓位与数量", hold.size_pct == 0.0 and hold.qty is None)
    check("未知动作回退 HOLD", Decision.from_payload({"action": "YOLO"}, "GOOG").action == "HOLD")


def test_llm_json_repair() -> None:
    print("\n[4] 模型输出非法时的自动修复")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp), mock_llm=False, llm_max_retries=1)
        client = FakeOpenAI(
            [
                "抱歉，我无法输出 JSON",
                '{"action":"BUY","symbol":"GOOG","size_pct":5,"confidence":0.6,"reason":"修复后输出"}',
            ]
        )
        llm = LLMAgent(settings, client=client, mock=False)
        fetcher = DataFetcher(
            settings,
            stock_client=FakeStockDataClient(uptrend_closes()),
            crypto_client=FakeCryptoDataClient(uptrend_closes()),
        )
        snapshot = fetcher.get_snapshot("GOOG")
        decision = llm.decide(snapshot, account={"equity": 100000}, limits={})

    check("修复后得到 BUY", decision.action == "BUY", decision.summary())
    check("共调用模型 2 次", len(client.completions.calls) == 2, f"实际 {len(client.completions.calls)}")
    check(
        "首次请求使用 JSON 模式",
        client.completions.calls[0].get("response_format") == {"type": "json_object"},
    )
    check("记录了 token 用量", decision.raw.get("meta", {}).get("total_tokens") == 133)


def test_risk_manager() -> None:
    print("\n[5] 风控：仓位上限 / 多空开仓 / 日内与持仓限额")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        state = StateStore(settings.state_file)
        risk = RiskManager(settings, state=state)
        fetcher = DataFetcher(
            settings,
            stock_client=FakeStockDataClient(uptrend_closes()),
            crypto_client=FakeCryptoDataClient(uptrend_closes()),
        )
        snapshot = fetcher.get_snapshot("GOOG")
        crypto_snapshot = fetcher.get_snapshot("BTC/USD")
        account = SimpleNamespace(equity=100000.0, cash=60000.0, buying_power=60000.0)

        greedy = Decision(action="BUY", symbol="GOOG", size_pct=50.0, confidence=0.9)
        plan = risk.evaluate(greedy, snapshot, account=account, position=None, open_positions=0, trades_today=0)
        check("超过 10% 的仓位被压缩", plan.approved and plan.size_pct <= 10.0 + 1e-9, plan.summary())
        check("开多意图正确", plan.intent == OPEN_LONG and plan.action == "BUY" and plan.use_bracket)
        check("多头：止损在下、止盈在上", plan.stop_loss_price < plan.ref_price < plan.take_profit_price)

        short_decision = Decision(action="SELL", symbol="GOOG", size_pct=50.0, confidence=0.9)
        short_plan = risk.evaluate(
            short_decision, snapshot, account=account, position=None, open_positions=0, trades_today=0
        )
        check("股票无持仓可开空", short_plan.approved and short_plan.intent == OPEN_SHORT, short_plan.summary())
        check("空头仓位同样受 10% 上限", short_plan.size_pct <= 10.0 + 1e-9, f"{short_plan.size_pct:.3f}%")
        check("空头：止损在上、止盈在下", short_plan.stop_loss_price > short_plan.ref_price > short_plan.take_profit_price)

        crypto_short = risk.evaluate(
            Decision(action="SELL", symbol="BTC/USD", size_pct=100.0),
            crypto_snapshot,
            account=account,
            position=None,
            open_positions=0,
            trades_today=0,
        )
        check(
            "加密不允许开空",
            not crypto_short.approved and "加密" in "；".join(crypto_short.notes),
            crypto_short.summary(),
        )

        hot = risk.evaluate(greedy, snapshot, account=account, position=None, open_positions=0, trades_today=99)
        check("日内交易次数超限被拒", not hot.approved, hot.summary())

        crowded = risk.evaluate(greedy, snapshot, account=account, position=None, open_positions=3, trades_today=0)
        check("持仓数量超限被拒", not crowded.approved, crowded.summary())

        hold = risk.evaluate(Decision(action="HOLD", symbol="GOOG"), snapshot, account=account, trades_today=0)
        check("HOLD 不产生订单", not hold.approved and hold.action == "NONE")


def test_stock_bracket_order() -> None:
    print("\n[6] 股票开多：bracket 单（入场 + 止损 + 止盈）")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        trading = FakeTradingClient()
        agent, fetcher, executor, risk, _state, _trading = build_stack(settings, uptrend_closes(), trading=trading)
        snapshot = fetcher.get_snapshot("GOOG")
        account = executor.get_account_context()
        decision = Decision(
            action="BUY",
            symbol="GOOG",
            size_pct=5.0,
            confidence=0.7,
            stop_loss_pct=2.0,
            take_profit_pct=4.0,
        )
        plan = risk.evaluate(decision, snapshot, account=account, position=None, open_positions=0, trades_today=0)
        result = executor.execute(plan)

    check("下单成功", result.ok and result.action == "BUY", result.summary())
    check("只提交 1 笔委托", len(trading.submitted) == 1, f"实际 {len(trading.submitted)}")
    request = trading.submitted[0] if trading.submitted else None
    check("订单类别为 bracket", request is not None and order_field(request, "order_class") == OrderClass.BRACKET.value)
    check("方向为买入", request is not None and order_field(request, "side") == OrderSide.BUY.value)
    check("有效期 DAY", request is not None and order_field(request, "time_in_force") == TimeInForce.DAY.value)
    check("带止损参数", order_field(request, "stop_loss") is not None)
    check("带止盈参数", order_field(request, "take_profit") is not None)
    check("数量为整数股", request is not None and float(request.qty) == float(int(float(request.qty))))
    check("仓位不超过 10%", plan.size_pct <= 10.0 + 1e-9, f"{plan.size_pct:.3f}%")
    check("计划标记为开多", plan.intent == OPEN_LONG and plan.position_side == "flat")


def test_stock_short_bracket() -> None:
    print("\n[6b] 股票开空/加空：反向 bracket（止损在上、止盈在下）")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        trading = FakeTradingClient()
        agent, fetcher, executor, risk, _state, _trading = build_stack(settings, uptrend_closes(), trading=trading)
        snapshot = fetcher.get_snapshot("GOOG")
        account = executor.get_account_context()

        decision = Decision(
            action="SELL",
            symbol="GOOG",
            size_pct=5.0,
            confidence=0.7,
            stop_loss_pct=2.0,
            take_profit_pct=4.0,
        )
        plan = risk.evaluate(decision, snapshot, account=account, position=None, open_positions=0, trades_today=0)
        result = executor.execute(plan)

        add_plan = risk.evaluate(
            Decision(action="SELL", symbol="GOOG", size_pct=5.0),
            snapshot,
            account=account,
            position={"qty": -10, "side": "short"},
            open_positions=1,
            trades_today=0,
        )

    check("风控批准开空", plan.approved and plan.intent == OPEN_SHORT, plan.summary())
    check("做空下单成功", result.ok and result.action == "SELL", result.summary())
    check("只提交 1 笔委托", len(trading.submitted) == 1, f"实际 {len(trading.submitted)}")
    request = trading.submitted[0] if trading.submitted else None
    check("订单类别为 bracket", request is not None and order_field(request, "order_class") == OrderClass.BRACKET.value)
    check("方向为卖出", request is not None and order_field(request, "side") == OrderSide.SELL.value)
    stop_request = order_field(request, "stop_loss")
    take_request = order_field(request, "take_profit")
    check("带止损参数", stop_request is not None)
    check("带止盈参数", take_request is not None)
    if stop_request is not None and take_request is not None:
        check(
            "止损价高于入场价（做空方向正确）",
            float(stop_request.stop_price) > plan.ref_price,
            f"{stop_request.stop_price} vs {plan.ref_price}",
        )
        check(
            "止盈价低于入场价（做空方向正确）",
            float(take_request.limit_price) < plan.ref_price,
            f"{take_request.limit_price} vs {plan.ref_price}",
        )
    check(
        "已持空时再加空被规则拒绝（观望）",
        not add_plan.approved and "不重复开空" in "；".join(add_plan.notes),
        add_plan.summary(),
    )


def test_crypto_order_with_protective_stop() -> None:
    print("\n[7] 加密下单：市价买入 + 保护性止损单")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        trading = FakeTradingClient()
        agent, fetcher, executor, risk, _state, _trading = build_stack(settings, uptrend_closes(), trading=trading)
        snapshot = fetcher.get_snapshot("BTC/USD")
        account = executor.get_account_context()
        decision = Decision(
            action="BUY",
            symbol="BTC/USD",
            size_pct=5.0,
            confidence=0.6,
            stop_loss_pct=2.0,
            take_profit_pct=4.0,
        )
        plan = risk.evaluate(decision, snapshot, account=account, position=None, open_positions=0, trades_today=0)
        result = executor.execute(plan)

    check("买入成功", result.ok and result.action == "BUY", result.summary())
    check("提交 2 笔（入场 + 止损）", len(trading.submitted) == 2, f"实际 {len(trading.submitted)}")
    if len(trading.submitted) == 2:
        entry, stop = trading.submitted
        check("入场为市价单", order_type_of(entry) == "market", order_type_of(entry))
        check("入场方向为买入", order_field(entry, "side") == OrderSide.BUY.value)
        check("入场有效期 GTC", order_field(entry, "time_in_force") == TimeInForce.GTC.value)
        check("加密数量与计划一致", math.isclose(float(entry.qty), plan.qty, rel_tol=1e-6), f"{entry.qty} vs {plan.qty}")
        check("加密数量格式化（去尾零）", AlpacaExecutor._crypto_qty(0.001234) == "0.001234")
        check("止损单为 stop_limit", order_type_of(stop) == "stop_limit", order_type_of(stop))
        check("止损单方向为卖出", order_field(stop, "side") == OrderSide.SELL.value)
        check("止损价低于现价", float(stop.stop_price) < snapshot.price, f"{stop.stop_price} vs {snapshot.price}")
        check("止损单限价低于触发价", float(stop.limit_price) < float(stop.stop_price))
        check("结果里记录了止损单 id", bool(result.extras.get("protective_stop_order_id")))


def test_sell_close_all() -> None:
    print("\n[8] 平多：先撤挂单，再 close_position")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        trading = FakeTradingClient(positions=[FakePosition("GOOG", 10, 120.0, 131.0)])
        agent, fetcher, executor, risk, _state, _trading = build_stack(settings, uptrend_closes(), trading=trading)
        snapshot = fetcher.get_snapshot("GOOG")
        account = executor.get_account_context()
        position = account.position("GOOG")
        trading.open_orders = [FakeOrder(), FakeOrder()]  # 模拟 bracket 子单占用
        decision = Decision(action="SELL", symbol="GOOG", size_pct=100.0, confidence=0.8, reason="止盈")
        plan = risk.evaluate(
            decision, snapshot, account=account, position=position, open_positions=1, trades_today=0
        )
        result = executor.execute(plan)

    check("持仓被正确识别", position is not None and position.qty == 10.0)
    check("风控批准全部平多", plan.approved and plan.close_all and plan.intent == CLOSE_LONG, plan.summary())
    check("先撤销了 2 笔挂单", len(trading.cancelled) == 2, f"实际 {len(trading.cancelled)}")
    check("调用了 close_position", trading.closed == ["GOOG"], str(trading.closed))
    check("未额外提交市价单", trading.submitted == [])
    check("执行结果成功", result.ok and result.action == "SELL", result.summary())


def test_cover_short_position() -> None:
    print("\n[8b] 回补空头：先撤挂单，再用 close_position 买平")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        trading = FakeTradingClient(positions=[FakePosition("GOOG", -10, 140.0, 131.0)])
        agent, fetcher, executor, risk, _state, _trading = build_stack(settings, uptrend_closes(), trading=trading)
        snapshot = fetcher.get_snapshot("GOOG")
        account = executor.get_account_context()
        position = account.position("GOOG")
        trading.open_orders = [FakeOrder()]
        plan = risk.evaluate(
            Decision(action="BUY", symbol="GOOG", size_pct=100.0, reason="回补空头"),
            snapshot,
            account=account,
            position=position,
            open_positions=1,
            trades_today=0,
        )
        result = executor.execute(plan)

    check("识别为空头（qty 为负）", position is not None and position.side == "short" and position.qty == -10.0)
    check("风控判为全部平空", plan.approved and plan.intent == CLOSE_SHORT, plan.summary())
    check("回补数量等于空头持仓量", plan.qty == 10.0, str(plan.qty))
    check("平空前先撤挂单", len(trading.cancelled) == 1, str(trading.cancelled))
    check("用 close_position 买平", trading.closed == ["GOOG"], str(trading.closed))
    check("未额外提交市价单", trading.submitted == [])
    check("执行结果成功", result.ok and result.action == "BUY", result.summary())


def test_full_cycle_mock_llm() -> None:
    print("\n[9] 全链路：行情 -> mock LLM(规则) -> 风控 -> 下单")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp), log_file=str(LOG_PATH))
        trading = FakeTradingClient()
        agent, fetcher, executor, risk, state, _trading = build_stack(settings, uptrend_closes(), trading=trading)
        snapshot = fetcher.get_snapshot("GOOG")
        rsi_value = snapshot.stats.get("rsi14")
        decision = agent.llm.decide(snapshot, limits={})
        results = agent.run_cycle()

        stock_orders = [o for o in trading.submitted if getattr(o, "symbol", None) == "GOOG"]
        crypto_orders = [o for o in trading.submitted if getattr(o, "symbol", None) == "BTC/USD"]
        by_symbol = {item["symbol"]: item for item in results}

        check("上涨行情 RSI14 ≥ 52", rsi_value is not None and rsi_value >= 52, f"RSI14={rsi_value}")
        check("GOOG（股票）按规则开空", decision.action == "SELL" and decision.label == "开空", decision.summary())
        check(
            "决策带上固定止损止盈",
            decision.stop_loss_pct == 1.2 and decision.take_profit_pct == 2.0,
            str(decision.as_dict()),
        )
        check("GOOG 提交 1 笔做空 bracket 单", len(stock_orders) == 1, str(len(stock_orders)))
        check("GOOG 意图为开空", by_symbol["GOOG"]["intent"] == "OPEN_SHORT", str(by_symbol["GOOG"].get("intent")))
        check(
            "BTC/USD（加密不可开空）观望",
            by_symbol["BTC/USD"]["executed"] is False,
            str(by_symbol["BTC/USD"].get("reason")),
        )
        check("BTC/USD 未提交订单", len(crypto_orders) == 0, str(len(crypto_orders)))
        check("今日成交计数为 1", state.trades_today() == 1, str(state.trades_today()))
        check("结果里带意图标签", all(item.get("intent_label") for item in results), str([i.get("intent") for i in results]))
        check("状态文件已生成", Path(settings.state_file).exists())
        check("决策已写入状态文件", "GOOG" in Path(settings.state_file).read_text(encoding="utf-8"))
        check("日志文件已生成", LOG_PATH.exists())


def test_dry_run_and_hold() -> None:
    print("\n[10] DRY-RUN 与中性区间观望")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp), dry_run=True)
        trading = FakeTradingClient()
        agent, _fetcher, _executor, _risk, state, _trading = build_stack(settings, uptrend_closes(), trading=trading)
        results = agent.run_cycle()
        actions = [str(item["execution"]["action"]) for item in results]
        check("DRY-RUN 未提交任何订单", trading.submitted == [])
        check("GOOG 下单动作被标记为 DRY_SELL（开空）", "DRY_SELL" in actions, str(actions))
        check("BTC/USD 在 DRY-RUN 下仍为 SKIP（加密不可开空）", "SKIP" in actions, str(actions))
        check("DRY-RUN 不计入成交次数", state.trades_today() == 0, str(state.trades_today()))

    # 中性区间（48 < RSI14 < 52）→ 全部观望，不下单
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        trading = FakeTradingClient()
        agent, fetcher, _executor, _risk, _state, _trading = build_stack(settings, flat_closes(), trading=trading)
        raw_snapshot = fetcher.get_snapshot

        def patched_snapshot(symbol, *args, **kwargs):
            """数据桩：把 RSI14 强制设为中性值 50（规则 1 → 观望）。"""
            snap = raw_snapshot(symbol, *args, **kwargs)
            snap.stats["rsi14"] = 50.0
            return snap

        fetcher.get_snapshot = patched_snapshot  # type: ignore[assignment]
        snapshot = fetcher.get_snapshot("GOOG")
        decision = agent.llm.decide(snapshot, limits={})
        results = agent.run_cycle()
        check("中性区间 mock 判 HOLD", decision.action == "HOLD" and decision.label == "观望", decision.summary())
        check("中性区间不下单", trading.submitted == [], str(len(trading.submitted)))
        check(
            "中性区间结果未被批准",
            all(item["approved"] is False for item in results),
            str([i["approved"] for i in results]),
        )


def test_mock_rule_signals() -> None:
    print("\n[11] mock 规则信号：RSI 阈值 / 止盈止损 / 单方向")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        llm = LLMAgent(settings, mock=True)

        def snap(symbol: str, asset_class: str, rsi: float, price: float = 100.0) -> MarketSnapshot:
            return MarketSnapshot(
                symbol=symbol,
                asset_class=asset_class,
                timeframe="15Min",
                price=price,
                stats={"rsi14": rsi, "sma_fast": 100.0, "sma_slow": 100.0, "trend": "-"},
            )

        # --- 空仓：只看 RSI 阈值 ---
        call_long = llm._mock_decision(snap("GOOG", "stock", 45.0), position=None)
        check(
            "RSI14=45 ≤48 → 开多",
            call_long.action == "BUY" and call_long.label == "开多" and call_long.size_pct == 5.0,
            call_long.summary(),
        )
        check(
            "开仓单带固定 1.2/2.0 参数",
            call_long.stop_loss_pct == 1.2 and call_long.take_profit_pct == 2.0,
            str(call_long.as_dict()),
        )

        call_short = llm._mock_decision(snap("GOOG", "stock", 60.0), position=None)
        check("RSI14=60 ≥52（股票）→ 开空", call_short.action == "SELL" and call_short.label == "开空", call_short.summary())

        crypto_high = llm._mock_decision(snap("BTC/USD", "crypto", 60.0), position=None)
        check("加密 RSI14=60 → 观望（不可开空）", crypto_high.action == "HOLD", crypto_high.summary())

        crypto_low = llm._mock_decision(snap("ETH/USD", "crypto", 30.0), position=None)
        check("加密 RSI14=30 ≤48 → 开多", crypto_low.action == "BUY", crypto_low.summary())

        neutral = llm._mock_decision(snap("AVGO", "stock", 50.0), position=None)
        check("RSI14=50 中性区间 → 观望", neutral.action == "HOLD" and neutral.label == "观望", neutral.summary())

        # --- 持仓：止盈 / 止损 / 反向先平仓 / 同向不重复 ---
        long_take = llm._mock_decision(
            snap("GOOG", "stock", 65.0),
            position={"qty": 10, "side": "long", "avg_entry_price": 100.0, "current_price": 102.5},
        )
        check(
            "持多浮盈 +2.5% → 止盈平仓(SELL)",
            long_take.action == "SELL" and long_take.label == "平仓" and long_take.size_pct == 100.0,
            long_take.summary(),
        )

        long_stop = llm._mock_decision(
            snap("GOOG", "stock", 55.0),
            position={"qty": 10, "side": "long", "avg_entry_price": 100.0, "current_price": 98.5},
        )
        check("持多浮亏 -1.5% → 止损平仓(SELL)", long_stop.action == "SELL" and long_stop.label == "平仓", long_stop.summary())

        short_take = llm._mock_decision(
            snap("GOOG", "stock", 40.0),
            position={"qty": -10, "side": "short", "avg_entry_price": 100.0, "current_price": 97.5},
        )
        check("持空价格跌 2.5% → 止盈平仓(BUY)", short_take.action == "BUY" and short_take.label == "平仓", short_take.summary())

        long_hold = llm._mock_decision(
            snap("GOOG", "stock", 50.0),
            position={"qty": 10, "side": "long", "avg_entry_price": 100.0, "current_price": 100.5},
        )
        check("持多未触发条件 → 观望（不重复开多）", long_hold.action == "HOLD", long_hold.summary())

        long_flip = llm._mock_decision(
            snap("GOOG", "stock", 60.0),
            position={"qty": 10, "side": "long", "avg_entry_price": 100.0, "current_price": 100.5},
        )
        check("持多遇 RSI≥52 → 先平仓", long_flip.action == "SELL" and long_flip.label == "平仓", long_flip.summary())


def test_action_aliases_and_close() -> None:
    print("\n[12] 中文动作别名与「平仓」方向解析")
    check("开多 -> BUY", Decision.from_payload({"action": "开多"}, "GOOG").action == "BUY")
    check("开空 -> SELL", Decision.from_payload({"action": "开空"}, "GOOG").action == "SELL")
    check("观望 -> HOLD", Decision.from_payload({"action": "观望"}, "GOOG").action == "HOLD")

    long_close = Decision.from_payload({"action": "平仓"}, "GOOG", position={"qty": 5, "side": "long"})
    check("持多「平仓」→ SELL", long_close.action == "SELL" and long_close.label == "平仓", long_close.summary())
    short_close = Decision.from_payload({"action": "平仓"}, "GOOG", position={"qty": -5, "side": "short"})
    check("持空「平仓」→ BUY", short_close.action == "BUY" and short_close.label == "平仓", short_close.summary())
    flat_close = Decision.from_payload({"action": "平仓"}, "GOOG", position=None)
    check("无持仓「平仓」→ HOLD", flat_close.action == "HOLD")

    labeled = Decision.from_payload({"action": "BUY", "action_label": "开多"}, "GOOG")
    check("action_label 被保留", labeled.label == "开多")
    derived = Decision.from_payload({"action": "SELL"}, "GOOG")
    check("无 label 时按空仓推导为「开空」", derived.label == "开空")


def test_forced_exit_patrol() -> None:
    print("\n[13] 持仓巡检：按规则强制止盈/止损（加密尤其需要）")
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp))
        risk = RiskManager(settings, state=StateStore(settings.state_file))

        take_plan = risk.plan_forced_exit(
            {"symbol": "BTC/USD", "qty": 0.5, "side": "long", "avg_entry_price": 100.0, "current_price": 102.5}
        )
        check(
            "加密浮盈 +2.5% → 强制平仓(SELL, 全平)",
            take_plan is not None and take_plan.close_all and take_plan.action == "SELL",
            take_plan.summary() if take_plan else "未触发",
        )
        stop_plan = risk.plan_forced_exit(
            {"symbol": "GOOG", "qty": 10, "side": "long", "avg_entry_price": 100.0, "current_price": 98.4}
        )
        check(
            "股票浮亏 -1.6% → 强制平仓(SELL)",
            stop_plan is not None and stop_plan.action == "SELL" and stop_plan.close_all,
            stop_plan.summary() if stop_plan else "未触发",
        )
        short_plan = risk.plan_forced_exit(
            {"symbol": "GOOG", "qty": -10, "side": "short", "avg_entry_price": 100.0, "current_price": 102.5}
        )
        check(
            "空头价格涨 2.5%（浮亏）→ 强制平仓(BUY)",
            short_plan is not None and short_plan.action == "BUY" and short_plan.close_all,
            short_plan.summary() if short_plan else "未触发",
        )
        inside = risk.plan_forced_exit(
            {"symbol": "GOOG", "qty": 10, "side": "long", "avg_entry_price": 100.0, "current_price": 101.0}
        )
        check("未触及止盈止损线不动作", inside is None)
        check("无持仓不动作", risk.plan_forced_exit(None) is None)

    # 集成：run_cycle 自动巡检并平仓（不再依赖模型是否记得平仓）
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp), symbols=("BTC/USD",))
        trading = FakeTradingClient(positions=[FakePosition("BTC/USD", 0.5, 100.0, 102.5)])
        agent, _fetcher, _executor, _risk, state, _trading = build_stack(settings, flat_closes(), trading=trading)
        results = agent.run_cycle()
        check("巡检用 close_position 平掉加密持仓", trading.closed == ["BTC/USD"], str(trading.closed))
        check("巡检未提交额外市价单", trading.submitted == [], str(len(trading.submitted)))
        check("巡检结果标记 source=forced_exit", results and results[0].get("source") == "forced_exit", str(results[:1]))
        check("巡检计入今日成交", state.trades_today() == 1, str(state.trades_today()))
        check("巡检记录含中文意图（平多）", results and results[0].get("intent_label") == "平多", str(results[:1]))

    # 开关关闭时不巡检
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp), symbols=("BTC/USD",), force_exit_check=False)
        trading = FakeTradingClient(positions=[FakePosition("BTC/USD", 0.5, 100.0, 102.5)])
        agent, _fetcher, _executor, _risk, state, _trading = build_stack(settings, flat_closes(), trading=trading)
        agent.run_cycle()
        check("FORCE_EXIT_CHECK=false 时不巡检", trading.closed == [], str(trading.closed))
        check("开关关闭时无成交", state.trades_today() == 0, str(state.trades_today()))

    # 美股休市：股票持仓巡检跳过（由服务端 bracket 托管保护）
    with tempfile.TemporaryDirectory() as tmp:
        settings = make_settings(Path(tmp), symbols=("GOOG",))
        trading = FakeTradingClient(positions=[FakePosition("GOOG", 10, 100.0, 102.5)], market_open=False)
        agent, _fetcher, _executor, _risk, _state, _trading = build_stack(settings, flat_closes(), trading=trading)
        agent.run_cycle()
        check("美股休市时股票巡检跳过", trading.closed == [], str(trading.closed))


# --------------------------------------------------------------------------- #
# 运行
# --------------------------------------------------------------------------- #
def main() -> int:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    setup_logging("WARNING", LOG_PATH)  # 测试期间只写文件日志，避免刷屏
    print("=" * 70)
    print("离线全链路自测：不联网、不下真单")
    print("=" * 70)

    tests = [
        test_symbols_and_timeframe,
        test_indicators,
        test_prompt_and_parsing,
        test_llm_json_repair,
        test_risk_manager,
        test_stock_bracket_order,
        test_stock_short_bracket,
        test_crypto_order_with_protective_stop,
        test_sell_close_all,
        test_cover_short_position,
        test_full_cycle_mock_llm,
        test_dry_run_and_hold,
        test_mock_rule_signals,
        test_action_aliases_and_close,
        test_forced_exit_patrol,
    ]
    for test in tests:
        try:
            test()
        except Exception as exc:
            FAILED.append(test.__name__)
            print(f"  [ERROR] {test.__name__}: {exc!r}")
            traceback.print_exc()

    print("\n" + "=" * 70)
    print(f"结果：{len(PASSED)} 项通过，{len(FAILED)} 项失败")
    if FAILED:
        print("失败项：" + "、".join(FAILED))
    print("=" * 70)
    return 0 if not FAILED else 1


if __name__ == "__main__":
    raise SystemExit(main())
