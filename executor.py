"""执行器：封装 Alpaca Paper 的 ``TradingClient``。

按"持仓方向 + 动作"分发（多空对称）：

* BUY  + 无仓/持多 → 开多/加多：股票用 bracket（服务端止损+止盈），被拒则降级裸市价单；
  加密用市价 + 保护性止损单（stop-limit）。
* SELL + 无仓/持空 → 开空/加空：股票用反向 bracket（止损在上、止盈在下），加密**不支持**做空。
* SELL + 持多 → 减仓/平多：先撤挂单，整仓平掉用 ``close_position``。
* BUY  + 持空 → 回补：先撤挂单，整仓平掉用 ``close_position``，部分回补用市价买回。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderClass, OrderSide, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import (
    GetOrdersRequest,
    MarketOrderRequest,
    StopLimitOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from config import Settings
from logger import get_logger
from risk_manager import OrderPlan
from symbols import normalize_symbol

# bracket / 订单形状不被接受时的错误关键字（用于降级为裸市价单）
ORDER_SHAPE_KEYWORDS = (
    "bracket",
    "order_class",
    "stop_loss",
    "take_profit",
    "stop price",
    "stop_price",
    "limit price",
    "limit_price",
    "must be greater",
    "must be less",
    "not supported",
    "invalid order",
)


class ExecutionError(RuntimeError):
    """查询或下单失败。"""


def _f(value: Any, default: float = 0.0) -> float:
    """Decimal / str / None -> float。"""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@dataclass
class PositionInfo:
    """持仓信息。"""

    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float
    market_value: float
    unrealized_pl: float
    unrealized_plpc: float
    side: str = "long"

    @classmethod
    def from_alpaca(cls, position: Any) -> Optional["PositionInfo"]:
        try:
            return cls(
                symbol=str(getattr(position, "symbol", "") or ""),
                qty=_f(getattr(position, "qty", 0)),
                avg_entry_price=_f(getattr(position, "avg_entry_price", 0)),
                current_price=_f(getattr(position, "current_price", 0)),
                market_value=_f(getattr(position, "market_value", 0)),
                unrealized_pl=_f(getattr(position, "unrealized_pl", 0)),
                unrealized_plpc=_f(getattr(position, "unrealized_plpc", 0)),
                side=str(getattr(getattr(position, "side", "long"), "value", getattr(position, "side", "long"))),
            )
        except Exception:  # pragma: no cover - 防御性
            return None

    def as_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "qty": self.qty,
            "avg_entry_price": self.avg_entry_price,
            "current_price": self.current_price,
            "market_value": round(self.market_value, 4),
            "unrealized_pl": round(self.unrealized_pl, 4),
            "unrealized_plpc": self.unrealized_plpc,
            "side": self.side,
        }


@dataclass
class AccountContext:
    """账户快照（含持仓）。"""

    equity: float = 0.0
    cash: float = 0.0
    buying_power: float = 0.0
    portfolio_value: float = 0.0
    daytrade_count: int = 0
    trading_blocked: bool = False
    status: str = ""
    positions: Dict[str, PositionInfo] = field(default_factory=dict)

    def position(self, symbol: str) -> Optional[PositionInfo]:
        return self.positions.get(normalize_symbol(symbol))

    def summary(self) -> str:
        return (
            f"权益={self.equity:.2f} 现金={self.cash:.2f} 购买力={self.buying_power:.2f} "
            f"持仓={len(self.positions)} 状态={self.status}"
            + ("（交易被冻结）" if self.trading_blocked else "")
        )

    def as_dict(self) -> dict:
        return {
            "equity": self.equity,
            "cash": self.cash,
            "buying_power": self.buying_power,
            "portfolio_value": self.portfolio_value,
            "daytrade_count": self.daytrade_count,
            "trading_blocked": self.trading_blocked,
            "status": self.status,
            "positions": {key: value.as_dict() for key, value in self.positions.items()},
        }


@dataclass
class ExecutionResult:
    """下单结果。"""

    ok: bool
    action: str
    symbol: str
    qty: float = 0.0
    order_id: Optional[str] = None
    status: Optional[str] = None
    message: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        flag = "OK " if self.ok else "FAIL"
        return f"[{flag}] {self.action} {self.symbol} qty={self.qty:g} id={self.order_id} status={self.status} {self.message}".strip()

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "action": self.action,
            "symbol": self.symbol,
            "qty": self.qty,
            "order_id": self.order_id,
            "status": self.status,
            "message": self.message,
            "extras": self.extras,
        }


# --------------------------------------------------------------------------- #
# 执行器
# --------------------------------------------------------------------------- #
class AlpacaExecutor:
    """Alpaca Paper 交易执行器（trading client 可注入，便于离线测试）。"""

    def __init__(self, settings: Settings, client: Any = None, logger=None) -> None:
        self.settings = settings
        self.log = logger or get_logger("executor")
        if client is not None:
            self._client = client
        else:
            self._client = TradingClient(
                settings.alpaca_api_key,
                settings.alpaca_secret_key,
                paper=settings.alpaca_paper,
            )
        self.log.info(
            "交易客户端就绪：paper=%s endpoint=%s",
            settings.alpaca_paper,
            "paper-api.alpaca.markets" if settings.alpaca_paper else "api.alpaca.markets",
        )

    # ------------------------------------------------------------------ #
    # 账户 / 持仓 / 时钟
    # ------------------------------------------------------------------ #
    def get_account_context(self) -> AccountContext:
        """获取账户与持仓快照。"""
        try:
            account = self._client.get_account()
        except Exception as exc:
            raise ExecutionError(f"获取账户信息失败：{exc}") from exc
        positions = self.get_positions()
        context = AccountContext(
            equity=_f(getattr(account, "equity", None)),
            cash=_f(getattr(account, "cash", None)),
            buying_power=_f(getattr(account, "buying_power", None)),
            portfolio_value=_f(getattr(account, "portfolio_value", None)),
            daytrade_count=int(_f(getattr(account, "daytrade_count", None))),
            trading_blocked=bool(getattr(account, "trading_blocked", False)),
            status=str(getattr(account, "status", "") or ""),
            positions=positions,
        )
        self.log.info("账户快照：%s", context.summary())
        for info in positions.values():
            self.log.info(
                "  持仓 %s qty=%g 成本=%g 现价=%g 市值=%.2f 浮盈=%.2f",
                info.symbol,
                info.qty,
                info.avg_entry_price,
                info.current_price,
                info.market_value,
                info.unrealized_pl,
            )
        return context

    def get_positions(self) -> Dict[str, PositionInfo]:
        """获取全部持仓（按规范化 symbol 索引）。"""
        try:
            raw_positions = self._client.get_all_positions()
        except Exception as exc:
            raise ExecutionError(f"获取持仓失败：{exc}") from exc
        result: Dict[str, PositionInfo] = {}
        for raw in raw_positions or []:
            info = PositionInfo.from_alpaca(raw)
            if info and info.symbol:
                result[normalize_symbol(info.symbol)] = info
        return result

    def get_clock(self) -> Dict[str, Any]:
        """市场时钟（美股开闭市时间）。"""
        try:
            clock = self._client.get_clock()
        except Exception as exc:
            self.log.warning("获取市场时钟失败：%s", exc)
            return {"is_open": None, "next_open": None, "next_close": None}
        return {
            "is_open": bool(getattr(clock, "is_open", False)),
            "next_open": getattr(clock, "next_open", None),
            "next_close": getattr(clock, "next_close", None),
        }

    def is_market_open(self) -> Optional[bool]:
        return self.get_clock().get("is_open")

    # ------------------------------------------------------------------ #
    # 下单入口
    # ------------------------------------------------------------------ #
    def execute(self, plan: OrderPlan, dry_run: Optional[bool] = None) -> ExecutionResult:
        """根据风控计划下单。"""
        dry = self.settings.dry_run if dry_run is None else bool(dry_run)
        symbol = normalize_symbol(plan.symbol)

        if not plan.approved or plan.action not in ("BUY", "SELL"):
            message = "；".join(plan.notes) if plan.notes else "无需下单"
            self.log.info("跳过下单：%s %s（%s）", plan.action, symbol, message)
            return ExecutionResult(ok=True, action="SKIP", symbol=symbol, message=message)

        if dry:
            self.log.warning("[DRY-RUN] 不提交订单，仅展示计划：%s", plan.summary())
            return ExecutionResult(
                ok=True,
                action=f"DRY_{plan.action}",
                symbol=symbol,
                qty=plan.qty,
                message=f"[DRY-RUN] {plan.summary()}",
            )

        if plan.asset_class == "crypto":
            return self._execute_crypto(plan, symbol)
        return self._execute_stock(plan, symbol)

    # ------------------------------------------------------------------ #
    # 股票
    # ------------------------------------------------------------------ #
    def _execute_stock(self, plan: OrderPlan, symbol: str) -> ExecutionResult:
        """按"持仓方向 + 动作"分发：开多 / 开空 / 减多 / 回补。

        * BUY  + 原本持空 → 回补（买平）
        * BUY  + 无仓/持多 → 开多/加多
        * SELL + 原本持多 → 减仓/平多
        * SELL + 无仓/持空 → 开空/加空
        """
        if plan.action == "BUY":
            if plan.position_side == "short":
                return self._cover_short(plan, symbol, klass="stock")
            return self._open_long(plan, symbol)
        if plan.position_side == "long":
            return self._reduce_long(plan, symbol, klass="stock")
        return self._open_short(plan, symbol)

    def _open_long(self, plan: OrderPlan, symbol: str) -> ExecutionResult:
        """股票开多/加多：优先 bracket（服务端止损+止盈），被拒则降级裸市价单。"""
        qty = int(plan.qty)
        if qty < 1:
            return self._fail(plan, "BUY", symbol, 0, "股票数量不足 1 股")

        if plan.use_bracket and plan.stop_loss_price and plan.take_profit_price:
            try:
                request = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                    order_class=OrderClass.BRACKET,
                    stop_loss=StopLossRequest(stop_price=plan.stop_loss_price),
                    take_profit=TakeProfitRequest(limit_price=plan.take_profit_price),
                )
                order = self._client.submit_order(order_data=request)
                return self._ok(plan, "BUY", symbol, qty, order, "股票买入（bracket：入场+止损+止盈）")
            except Exception as exc:
                message = str(exc).lower()
                if not any(key in message for key in ORDER_SHAPE_KEYWORDS):
                    return self._fail(plan, "BUY", symbol, qty, f"股票买入失败：{exc}")
                self.log.warning("Bracket 单被拒（%s），降级为裸市价单（无服务端止损）", exc)

        try:
            request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.DAY,
            )
            order = self._client.submit_order(order_data=request)
            return self._ok(
                plan, "BUY", symbol, qty, order, "股票买入（裸市价单，未附加止损，请自行关注风险）"
            )
        except Exception as exc:
            return self._fail(plan, "BUY", symbol, qty, f"股票买入失败：{exc}")

    def _open_short(self, plan: OrderPlan, symbol: str) -> ExecutionResult:
        """股票开空/加空：SELL bracket（止损在上方、止盈在下方），被拒则降级裸市价卖单。"""
        qty = int(plan.qty)
        if qty < 1:
            return self._fail(plan, "SELL", symbol, 0, "股票数量不足 1 股")

        if plan.use_bracket and plan.stop_loss_price and plan.take_profit_price:
            try:
                request = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                    order_class=OrderClass.BRACKET,
                    stop_loss=StopLossRequest(stop_price=plan.stop_loss_price),
                    take_profit=TakeProfitRequest(limit_price=plan.take_profit_price),
                )
                order = self._client.submit_order(order_data=request)
                return self._ok(plan, "SELL", symbol, qty, order, "股票做空（bracket：入场+止损+止盈）")
            except Exception as exc:
                message = str(exc).lower()
                if not any(key in message for key in ORDER_SHAPE_KEYWORDS):
                    return self._fail(plan, "SELL", symbol, qty, f"股票做空失败：{exc}")
                self.log.warning("做空 bracket 单被拒（%s），降级为裸市价卖单", exc)

        try:
            request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.DAY,
            )
            order = self._client.submit_order(order_data=request)
            return self._ok(
                plan,
                "SELL",
                symbol,
                qty,
                order,
                "股票做空（裸市价单，未附加服务端止损；需账户已开通做空/保证金）",
            )
        except Exception as exc:
            return self._fail(
                plan, "SELL", symbol, qty, f"股票做空失败（请确认账户已开通做空/保证金）：{exc}"
            )

    # ------------------------------------------------------------------ #
    # 加密
    # ------------------------------------------------------------------ #
    def _execute_crypto(self, plan: OrderPlan, symbol: str) -> ExecutionResult:
        """加密：仅做多。买入 = 市价 + 可选保护性止损；卖出 = 只能减仓/平仓。"""
        if plan.action == "SELL":
            if plan.position_side != "long":
                return self._fail(
                    plan, "SELL", symbol, plan.qty, "加密标的不支持做空（Alpaca 限制），已拒绝下单"
                )
            return self._reduce_long(plan, symbol, klass="crypto")
        if plan.position_side == "short":
            # 理论上不会出现（风控已拦截加密开空），防御性地按买回处理
            return self._cover_short(plan, symbol, klass="crypto")

        try:
            request = MarketOrderRequest(
                symbol=symbol,
                qty=self._crypto_qty(plan.qty),
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC,
            )
            order = self._client.submit_order(order_data=request)
        except Exception as exc:
            return self._fail(plan, "BUY", symbol, plan.qty, f"加密买入失败：{exc}")

        result = self._ok(plan, "BUY", symbol, plan.qty, order, "加密买入（市价，GTC）")
        if self.settings.crypto_protective_stop and plan.stop_loss_price:
            stop_id = self._submit_crypto_stop(symbol, plan)
            if stop_id:
                result.extras["protective_stop_order_id"] = stop_id
        return result

    def _submit_crypto_stop(self, symbol: str, plan: OrderPlan) -> Optional[str]:
        """挂一笔 stop-limit 保护性止损单（GTC）。"""
        stop_price = round(float(plan.stop_loss_price or 0.0), 6)
        if stop_price <= 0:
            return None
        limit_price = round(stop_price * 0.995, 6)  # 略低于止损价，提高触发后成交概率
        try:
            request = StopLimitOrderRequest(
                symbol=symbol,
                qty=self._crypto_qty(plan.qty),
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
                stop_price=stop_price,
                limit_price=limit_price,
            )
            order = self._client.submit_order(order_data=request)
            self.log.info(
                "已挂保护性止损单：%s qty=%s 触发价=%s 限价=%s id=%s",
                symbol,
                self._crypto_qty(plan.qty),
                stop_price,
                limit_price,
                self._order_id(order),
            )
            return self._order_id(order)
        except Exception as exc:
            self.log.error("保护性止损单挂单失败（请手动关注风险）：%s", exc)
            return None

    # ------------------------------------------------------------------ #
    # 卖出 / 平仓 / 撤单
    # ------------------------------------------------------------------ #
    def _reduce_long(self, plan: OrderPlan, symbol: str, klass: str) -> ExecutionResult:
        """减多/平多：先撤挂单（避免保护单占用数量），整仓平掉用 close_position，否则市价卖出。"""
        self.cancel_symbol_orders(symbol)

        if plan.close_all:
            try:
                order = self._client.close_position(symbol)
                return self._ok(plan, "SELL", symbol, plan.qty, order, "平多（close_position）")
            except Exception as exc:
                self.log.warning("close_position 失败，改用市价单卖出：%s", exc)

        qty: Any = self._crypto_qty(plan.qty) if klass == "crypto" else int(plan.qty)
        if (klass == "crypto" and plan.qty <= 0) or (klass == "stock" and int(plan.qty) < 1):
            return self._fail(plan, "SELL", symbol, plan.qty, "卖出数量不足最小单位")
        try:
            request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC if klass == "crypto" else TimeInForce.DAY,
            )
            order = self._client.submit_order(order_data=request)
            return self._ok(plan, "SELL", symbol, plan.qty, order, "卖出（市价减仓）")
        except Exception as exc:
            return self._fail(plan, "SELL", symbol, plan.qty, f"卖出失败：{exc}")

    def _cover_short(self, plan: OrderPlan, symbol: str, klass: str) -> ExecutionResult:
        """回补空头（买平）：先撤挂单，整仓平掉用 close_position，部分回补用市价买回。"""
        self.cancel_symbol_orders(symbol)

        if plan.close_all:
            try:
                order = self._client.close_position(symbol)
                return self._ok(plan, "BUY", symbol, plan.qty, order, "平空（close_position 买平）")
            except Exception as exc:
                self.log.warning("close_position 平空失败，改用市价买回：%s", exc)

        qty: Any = self._crypto_qty(plan.qty) if klass == "crypto" else int(plan.qty)
        if (klass == "crypto" and plan.qty <= 0) or (klass == "stock" and int(plan.qty) < 1):
            return self._fail(plan, "BUY", symbol, plan.qty, "回补数量不足最小单位")
        try:
            request = MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=TimeInForce.GTC if klass == "crypto" else TimeInForce.DAY,
            )
            order = self._client.submit_order(order_data=request)
            return self._ok(plan, "BUY", symbol, plan.qty, order, "市价买回（回补空头）")
        except Exception as exc:
            return self._fail(plan, "BUY", symbol, plan.qty, f"回补空头失败：{exc}")

    def cancel_symbol_orders(self, symbol: str) -> int:
        """撤销某标的的全部未成交订单（用于平仓前清理保护单）。"""
        symbol = normalize_symbol(symbol)
        try:
            orders = self._client.get_orders(
                filter=GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
            )
        except Exception as exc:
            self.log.warning("查询 %s 未成交订单失败：%s", symbol, exc)
            return 0
        cancelled = 0
        for order in orders or []:
            order_id = self._order_id(order)
            if not order_id:
                continue
            try:
                self._client.cancel_order_by_id(order_id)
                cancelled += 1
            except Exception as exc:
                self.log.warning("撤销订单失败 id=%s：%s", order_id, exc)
        if cancelled:
            self.log.info("已撤销 %s 的 %d 笔挂单", symbol, cancelled)
        return cancelled

    # ------------------------------------------------------------------ #
    # 结果与格式化辅助
    # ------------------------------------------------------------------ #
    def _ok(self, plan: OrderPlan, action: str, symbol: str, qty: float, order: Any, message: str) -> ExecutionResult:
        result = ExecutionResult(
            ok=True,
            action=action,
            symbol=symbol,
            qty=float(qty or 0),
            order_id=self._order_id(order),
            status=self._order_status(order),
            message=message,
        )
        self.log.info("下单成功：%s", result.summary())
        return result

    def _fail(self, plan: OrderPlan, action: str, symbol: str, qty: float, message: str) -> ExecutionResult:
        result = ExecutionResult(
            ok=False,
            action=action,
            symbol=symbol,
            qty=float(qty or 0),
            message=message,
        )
        self.log.error("下单失败：%s", result.summary())
        return result

    @staticmethod
    def _order_id(order: Any) -> Optional[str]:
        if order is None:
            return None
        value = order.get("id") if isinstance(order, dict) else getattr(order, "id", None)
        return str(value) if value else None

    @staticmethod
    def _order_status(order: Any) -> Optional[str]:
        if order is None:
            return None
        value = order.get("status") if isinstance(order, dict) else getattr(order, "status", None)
        value = getattr(value, "value", value)
        return str(value) if value is not None else None

    @staticmethod
    def _crypto_qty(qty: float) -> str:
        """加密数量用字符串传递（Alpaca 推荐），去掉多余的 0。"""
        text = f"{float(qty):.6f}".rstrip("0").rstrip(".")
        return text or "0"
