"""风控模块：把"模型决策"转成"可执行订单计划"，并施加仓位与风险约束。

支持多空（股票可做空，加密仅做多）：
``BUY`` + 无持仓 = 开多，``BUY`` + 空头 = 回补，``SELL`` + 无持仓 = 开空，
``SELL`` + 多头 = 减仓/平仓，``SELL`` + 空头 = 加空。

核心规则
1. 单标的市值（含已有持仓，多空对称）不超过 ``MAX_POSITION_PCT``%；
2. 单笔风险预算（|入场价-止损价| × 数量）不超过 ``RISK_PER_TRADE_PCT``% 权益；
3. 保留 ``MIN_CASH_RESERVE_PCT``% 现金储备，且单笔金额不低于 ``MIN_ORDER_NOTIONAL``；
4. 持仓数量上限 ``MAX_OPEN_POSITIONS``、每日成交上限 ``MAX_TRADES_PER_DAY``；
5. 减仓/平仓/回补不受仓位上限约束（那是降低风险的方向），且数量不超过当前持仓量；
6. 同一标的同时只持一个方向：已持多单时新的开多、已持空单时新的开空都会被拒绝（观望）；
7. 加密标的不允许开空（Alpaca 限制），会被直接拒绝。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, List, Optional

import positions as pos
from config import Settings
from data_fetcher import MarketSnapshot
from llm_agent import Decision
from logger import get_logger
from symbols import asset_class, normalize_symbol

CRYPTO_QTY_DECIMALS = 6
MIN_STOP_PCT = 0.2
MAX_STOP_PCT = 20.0
MAX_TAKE_PCT = 90.0


def _num(obj: Any, key: str) -> Optional[float]:
    """从 dict / dataclass 安全取数字。"""
    if obj is None:
        return None
    value = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _str_field(obj: Any, name: str) -> str:
    """从 dict / dataclass 安全取字符串。"""
    if obj is None:
        return ""
    value = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    return str(value) if value else ""


@dataclass
class OrderPlan:
    """风控审核通过的订单计划（或拒绝原因）。"""

    approved: bool
    symbol: str
    action: str  # BUY / SELL / NONE
    qty: float = 0.0
    ref_price: float = 0.0
    notional: float = 0.0
    size_pct: float = 0.0
    stop_loss_price: Optional[float] = None
    take_profit_price: Optional[float] = None
    close_all: bool = False
    asset_class: str = "stock"
    intent: str = pos.NONE       # 交易意图，见 positions.py
    position_side: str = "flat"  # 下单前的持仓方向：long / short / flat
    use_bracket: bool = False    # 是否可用 bracket（仅股票开仓/加仓）
    notes: List[str] = field(default_factory=list)
    reason: str = ""

    def summary(self) -> str:
        if not self.approved:
            detail = "；".join(self.notes) if self.notes else "无"
            return f"SKIP {self.symbol}（{detail}）"
        stop = f"{self.stop_loss_price:.6g}" if self.stop_loss_price else "-"
        take = f"{self.take_profit_price:.6g}" if self.take_profit_price else "-"
        tail = " 全部平掉" if self.close_all else ""
        return (
            f"{self.action}[{pos.intent_label(self.intent)}] {self.symbol} qty={self.qty:g} "
            f"参考价={self.ref_price:.6g} 金额≈{self.notional:.2f} 止损={stop} 止盈={take} "
            f"仓位={self.size_pct:.2f}%{tail}"
        )

    def as_dict(self) -> dict:
        return {
            "approved": self.approved,
            "symbol": self.symbol,
            "action": self.action,
            "intent": self.intent,
            "intent_label": pos.intent_label(self.intent),
            "position_side": self.position_side,
            "use_bracket": self.use_bracket,
            "qty": self.qty,
            "ref_price": self.ref_price,
            "notional": round(self.notional, 4),
            "size_pct": round(self.size_pct, 4),
            "stop_loss_price": self.stop_loss_price,
            "take_profit_price": self.take_profit_price,
            "close_all": self.close_all,
            "notes": self.notes,
        }


class RiskManager:
    """仓位与风险控制。"""

    def __init__(self, settings: Settings, state=None, logger=None) -> None:
        self.settings = settings
        self.state = state
        self.log = logger or get_logger("risk_manager")

    # ------------------------------------------------------------------ #
    def evaluate(
        self,
        decision: Decision,
        snapshot: MarketSnapshot,
        account: Any = None,
        position: Any = None,
        open_positions: Optional[int] = None,
        trades_today: Optional[int] = None,
    ) -> OrderPlan:
        """审核决策并给出可执行计划（多空对称）。"""
        symbol = normalize_symbol(decision.symbol or snapshot.symbol)
        klass = asset_class(symbol)
        price = float(snapshot.price or 0.0)

        if price <= 0:
            return self._reject(symbol, klass, "行情价格无效，无法下单")

        if decision.action not in ("BUY", "SELL"):
            return self._reject(symbol, klass, f"模型给出 HOLD：{decision.reason or '无理由'}", action="NONE")

        equity = _num(account, "equity") or _num(account, "portfolio_value") or 0.0
        cash = _num(account, "cash")
        buying_power = _num(account, "buying_power")
        available_cash = buying_power if buying_power is not None else (cash or 0.0)
        if equity <= 0:
            return self._reject(symbol, klass, "账户权益无效（equity<=0），跳过下单")

        state = pos.position_state(position)
        intent = pos.intent_for(decision.action, state, klass)
        if intent == pos.NONE:
            return self._reject(
                symbol,
                klass,
                f"{symbol} 为加密标的，不支持做空（Alpaca 限制）；如需离场请先买入建仓",
                action="SELL",
            )

        if trades_today is None:
            trades_today = self.state.trades_today() if self.state is not None else 0
        trades_today = int(trades_today)
        if trades_today >= self.settings.max_trades_per_day:
            return self._reject(
                symbol, klass, f"今日成交已达上限 {self.settings.max_trades_per_day} 笔"
            )
        if open_positions is None:
            open_positions = 0 if state.is_flat else 1

        stop_pct = self._clamp(
            decision.stop_loss_pct if decision.stop_loss_pct else self.settings.stop_loss_pct,
            MIN_STOP_PCT,
            MAX_STOP_PCT,
        )
        take_pct = decision.take_profit_pct if decision.take_profit_pct else self.settings.take_profit_pct
        # 盈亏比至少 1:1；上限 90% 以保证做空时止盈价仍为正
        take_pct = min(max(float(take_pct), stop_pct), MAX_TAKE_PCT)

        self.log.debug(
            "风控输入 %s：意图=%s 当前=%s 价格=%.6g 权益=%.2f 可用现金=%.2f 止损=%.2f%% 止盈=%.2f%%",
            symbol, pos.intent_label(intent), state.label(), price, equity, available_cash, stop_pct, take_pct,
        )

        if intent == pos.COVER_SHORT:
            return self._plan_cover_short(decision, symbol, klass, price, state)
        if intent == pos.REDUCE_LONG:
            return self._plan_reduce_long(decision, symbol, klass, price, state)
        if intent in pos.LONG_INTENTS:
            return self._plan_open_long(
                decision, symbol, klass, price, equity, available_cash, state, intent,
                open_positions, stop_pct, take_pct,
            )
        return self._plan_open_short(
            decision, symbol, klass, price, equity, available_cash, state, intent,
            open_positions, stop_pct, take_pct,
        )

    # ------------------------------------------------------------------ #
    def plan_forced_exit(self, position: Any, price: Optional[float] = None) -> Optional[OrderPlan]:
        """持仓巡检：浮盈达到止盈线、或浮亏达到止损线时，直接生成**强制平仓**计划。

        不经过 LLM（规则 2/3 的机械执行）；返回 ``None`` 表示未触发。
        加密没有服务端止盈，只能靠这一步落袋。
        """
        state = pos.position_state(position)
        if state.is_flat:
            return None
        pnl = pos.pnl_pct(position, state)
        if pnl is None:
            return None

        take = float(self.settings.take_profit_pct)
        stop = float(self.settings.stop_loss_pct)
        if pnl >= take:
            trigger = f"浮盈 {pnl:+.2f}% 达到止盈线 +{take}%"
        elif pnl <= -stop:
            trigger = f"浮亏 {pnl:+.2f}% 触及止损线 -{stop}%"
        else:
            return None

        raw_symbol = _str_field(position, "symbol")
        if not raw_symbol:
            return None
        symbol = normalize_symbol(raw_symbol)
        klass = asset_class(symbol)
        ref_price = float(price or _num(position, "current_price") or 0.0)

        plan = OrderPlan(
            approved=True,
            symbol=symbol,
            action="BUY" if state.is_short else "SELL",
            qty=state.abs_qty,
            ref_price=ref_price,
            notional=ref_price * state.abs_qty,
            size_pct=100.0,
            close_all=True,
            asset_class=klass,
            intent=pos.CLOSE_SHORT if state.is_short else pos.CLOSE_LONG,
            position_side=state.side,
            use_bracket=False,
            notes=[f"持仓巡检强制平仓：{trigger}"],
            reason=f"固定规则止盈/止损：{trigger}",
        )
        self.log.warning("持仓巡检触发强制平仓：%s", plan.summary())
        return plan

    # ------------------------------------------------------------------ #
    # 通用定量辅助（多空共用）
    # ------------------------------------------------------------------ #
    def _requested_qty(
        self,
        decision: Decision,
        price: float,
        equity: float,
        qty_by_risk: float,
        side_label: str,
        stop_pct: float,
    ) -> tuple[float, List[str]]:
        """把模型的 qty / size_pct 折算成数量；模型未给仓位时按风险预算定量。"""
        notes: List[str] = []
        if decision.qty:
            requested = float(decision.qty)
            notes.append(f"模型指定数量 {requested:g}")
        elif decision.size_pct > 0:
            target_pct = min(decision.size_pct, self.settings.max_position_pct)
            if target_pct < decision.size_pct - 1e-9:
                notes.append(
                    f"{side_label}仓位由 {decision.size_pct:.2f}% 压缩至 {target_pct:.2f}%"
                    f"（单标的上限 {self.settings.max_position_pct}%）"
                )
            requested = equity * target_pct / 100.0 / price
        else:
            requested = qty_by_risk
            notes.append(
                f"模型未给仓位，按风险预算 {self.settings.risk_per_trade_pct}% / 止损 {stop_pct:.2f}% 定量"
            )
        return requested, notes

    def _size_by_rules(
        self,
        klass: str,
        price: float,
        equity: float,
        available_cash: float,
        existing_qty: float,
        requested: float,
        qty_by_risk: float,
    ) -> tuple[float, List[str]]:
        """按"风险预算 / 单标的仓位上限 / 现金储备"取最小值，返回 (数量, 说明)。

        ``existing_qty`` 是已有持仓的**绝对**数量（多空都占用同一份额度）。
        """
        notes: List[str] = []
        max_notional = equity * self.settings.max_position_pct / 100.0
        room_notional = max(0.0, max_notional - existing_qty * price)
        qty_by_cap = room_notional / price

        cash_floor = equity * self.settings.min_cash_reserve_pct / 100.0
        qty_by_cash = max(0.0, available_cash - cash_floor) / price

        limiters = (
            ("风险预算", qty_by_risk),
            ("单标的仓位上限", qty_by_cap),
            ("可用现金/现金储备", qty_by_cash),
        )
        qty = min(requested, *(value for _, value in limiters))
        if qty < requested - 1e-9:
            binding = min(limiters, key=lambda item: item[1])
            notes.append(f"数量被「{binding[0]}」限制为 {qty:.8g}")
        return self._round_qty(qty, klass), notes

    def _plan_open_long(
        self,
        decision: Decision,
        symbol: str,
        klass: str,
        price: float,
        equity: float,
        available_cash: float,
        state: pos.PositionState,
        intent: str,
        open_positions: int,
        stop_pct: float,
        take_pct: float,
    ) -> OrderPlan:
        """开多 / 加多：风险预算定量 + 多重上限取最小值。"""
        notes: List[str] = []
        if state.is_long:
            return self._reject(
                symbol,
                klass,
                f"已持多单（{state.abs_qty:g}），同一标的同一时间只持一个方向，不重复开多 → 观望",
                action="NONE",
            )
        if state.is_flat and open_positions >= self.settings.max_open_positions:
            return self._reject(
                symbol, klass, f"持仓数量已达上限 {self.settings.max_open_positions} 个", action="BUY"
            )

        risk_budget = equity * self.settings.risk_per_trade_pct / 100.0
        stop_distance = price * stop_pct / 100.0
        qty_by_risk = risk_budget / stop_distance if stop_distance > 0 else 0.0

        requested, extra = self._requested_qty(decision, price, equity, qty_by_risk, "多头", stop_pct)
        notes += extra

        qty, extra = self._size_by_rules(
            klass, price, equity, available_cash, state.abs_qty, requested, qty_by_risk
        )
        notes += extra
        if qty <= 0:
            return self._reject(symbol, klass, "可用资金/仓位不足，买不满最小单位", action="BUY", notes=notes)

        notional = qty * price
        if notional < self.settings.min_order_notional:
            return self._reject(
                symbol,
                klass,
                f"订单金额 {notional:.2f} 低于最小下单金额 {self.settings.min_order_notional}",
                action="BUY",
                notes=notes,
            )
        return self._finish_entry(
            decision, symbol, klass, "BUY", intent, state, qty, price, equity, notional,
            stop_pct, take_pct, notes,
        )

    def _plan_open_short(
        self,
        decision: Decision,
        symbol: str,
        klass: str,
        price: float,
        equity: float,
        available_cash: float,
        state: pos.PositionState,
        intent: str,
        open_positions: int,
        stop_pct: float,
        take_pct: float,
    ) -> OrderPlan:
        """开空 / 加空：与开多对称，但止损价在上方、止盈价在下方。"""
        notes: List[str] = ["建立空头（做空）"]
        if not pos.short_allowed(klass):
            return self._reject(symbol, klass, f"{symbol} 不支持做空（仅股票可做空）", action="SELL")
        if state.is_short:
            return self._reject(
                symbol,
                klass,
                f"已持空单（{state.abs_qty:g}），同一标的同一时间只持一个方向，不重复开空 → 观望",
                action="NONE",
            )
        if state.is_flat and open_positions >= self.settings.max_open_positions:
            return self._reject(
                symbol, klass, f"持仓数量已达上限 {self.settings.max_open_positions} 个", action="SELL"
            )

        risk_budget = equity * self.settings.risk_per_trade_pct / 100.0
        stop_distance = price * stop_pct / 100.0
        qty_by_risk = risk_budget / stop_distance if stop_distance > 0 else 0.0

        requested, extra = self._requested_qty(decision, price, equity, qty_by_risk, "空头", stop_pct)
        notes += extra

        qty, extra = self._size_by_rules(
            klass, price, equity, available_cash, state.abs_qty, requested, qty_by_risk
        )
        notes += extra
        if qty <= 0:
            return self._reject(symbol, klass, "可用保证金/仓位不足，卖不出最小单位", action="SELL", notes=notes)

        notional = qty * price
        if notional < self.settings.min_order_notional:
            return self._reject(
                symbol,
                klass,
                f"订单金额 {notional:.2f} 低于最小下单金额 {self.settings.min_order_notional}",
                action="SELL",
                notes=notes,
            )
        return self._finish_entry(
            decision, symbol, klass, "SELL", intent, state, qty, price, equity, notional,
            stop_pct, take_pct, notes,
        )

    def _finish_entry(
        self,
        decision: Decision,
        symbol: str,
        klass: str,
        action: str,
        intent: str,
        state: pos.PositionState,
        qty: float,
        price: float,
        equity: float,
        notional: float,
        stop_pct: float,
        take_pct: float,
        notes: List[str],
    ) -> OrderPlan:
        """生成开仓/加仓计划：多头止盈在上、空头止损在上（方向相反）。"""
        is_short = action == "SELL"
        if is_short:
            stop_price = self._round_price(price * (1 + stop_pct / 100.0), klass)
            take_price = self._round_price(price * (1 - take_pct / 100.0), klass)
            if take_price <= 0:
                take_price = None
        else:
            stop_price = self._round_price(price * (1 - stop_pct / 100.0), klass)
            take_price = self._round_price(price * (1 + take_pct / 100.0), klass)

        plan = OrderPlan(
            approved=True,
            symbol=symbol,
            action=action,
            qty=qty,
            ref_price=price,
            notional=notional,
            size_pct=notional / equity * 100.0,
            stop_loss_price=stop_price,
            take_profit_price=take_price,
            asset_class=klass,
            intent=intent,
            position_side=state.side,
            use_bracket=klass == "stock",
            notes=notes,
            reason=decision.reason,
        )
        self.log.info("风控通过：%s", plan.summary())
        if notes:
            self.log.debug("风控说明：%s", "；".join(notes))
        return plan

    def _plan_reduce_long(
        self,
        decision: Decision,
        symbol: str,
        klass: str,
        price: float,
        state: pos.PositionState,
    ) -> OrderPlan:
        """减多 / 平多：只减少多头敞口，数量不超过持仓量。"""
        notes: List[str] = [f"减少多头（当前多头 {state.abs_qty:g}）"]
        if decision.qty:
            qty = min(float(decision.qty), state.abs_qty)
            notes.append(f"模型指定数量 {decision.qty:g}")
        else:
            target_pct = decision.size_pct if decision.size_pct > 0 else 100.0
            qty = state.abs_qty * min(target_pct, 100.0) / 100.0
            notes.append(f"卖出多头持仓的 {min(target_pct, 100.0):.2f}%")

        qty = self._round_qty(qty, klass)
        close_all = qty >= state.abs_qty or (not decision.qty and decision.size_pct >= 99)
        if close_all:
            qty = state.abs_qty
            notes.append("全部平多")
        elif qty > 0:
            notes.append("部分减仓不附加服务端保护单，剩余仓位沿用原止损/止盈")

        if qty <= 0:
            return self._reject(symbol, klass, "卖出数量为 0", action="SELL", notes=notes)

        notional = qty * price
        if not close_all and notional < self.settings.min_order_notional:
            return self._reject(
                symbol,
                klass,
                f"减仓金额 {notional:.2f} 低于最小下单金额 {self.settings.min_order_notional}",
                action="SELL",
                notes=notes,
            )

        plan = OrderPlan(
            approved=True,
            symbol=symbol,
            action="SELL",
            qty=qty,
            ref_price=price,
            notional=notional,
            size_pct=(qty / state.abs_qty * 100.0) if state.abs_qty else 0.0,
            close_all=close_all,
            asset_class=klass,
            intent=pos.CLOSE_LONG if close_all else pos.REDUCE_LONG,
            position_side="long",
            use_bracket=False,
            notes=notes,
            reason=decision.reason,
        )
        self.log.info("风控通过：%s", plan.summary())
        return plan

    def _plan_cover_short(
        self,
        decision: Decision,
        symbol: str,
        klass: str,
        price: float,
        state: pos.PositionState,
    ) -> OrderPlan:
        """回补空头（买平）：数量不超过空头持仓量，不受仓位上限约束。"""
        notes: List[str] = [f"回补空头（当前空头 {state.abs_qty:g}）"]
        if decision.qty:
            qty = min(float(decision.qty), state.abs_qty)
            notes.append(f"模型指定数量 {decision.qty:g}")
        else:
            target_pct = decision.size_pct if decision.size_pct > 0 else 100.0
            qty = state.abs_qty * min(target_pct, 100.0) / 100.0
            notes.append(f"回补空头的 {min(target_pct, 100.0):.2f}%")

        qty = self._round_qty(qty, klass)
        close_all = qty >= state.abs_qty or (not decision.qty and decision.size_pct >= 99)
        if close_all:
            qty = state.abs_qty
            notes.append("全部平空")
        elif qty > 0:
            notes.append("部分回补不附加服务端保护单，剩余空头沿用原止损/止盈")

        if qty <= 0:
            return self._reject(symbol, klass, "回补数量为 0", action="BUY", notes=notes)

        notional = qty * price
        if not close_all and notional < self.settings.min_order_notional:
            return self._reject(
                symbol,
                klass,
                f"回补金额 {notional:.2f} 低于最小下单金额 {self.settings.min_order_notional}",
                action="BUY",
                notes=notes,
            )

        plan = OrderPlan(
            approved=True,
            symbol=symbol,
            action="BUY",
            qty=qty,
            ref_price=price,
            notional=notional,
            size_pct=(qty / state.abs_qty * 100.0) if state.abs_qty else 0.0,
            close_all=close_all,
            asset_class=klass,
            intent=pos.CLOSE_SHORT if close_all else pos.COVER_SHORT,
            position_side="short",
            use_bracket=False,
            notes=notes,
            reason=decision.reason,
        )
        self.log.info("风控通过：%s", plan.summary())
        return plan

    # ------------------------------------------------------------------ #
    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return low
        return max(low, min(number, high))

    @staticmethod
    def _round_qty(qty: float, klass: str) -> float:
        """按标的类型取整：股票取整数股，加密保留 6 位小数（向下取整，宁少勿多）。"""
        if klass == "crypto":
            factor = 10 ** CRYPTO_QTY_DECIMALS
            return math.floor(max(0.0, qty) * factor) / factor
        return float(math.floor(max(0.0, qty)))

    @staticmethod
    def _round_price(price: float, klass: str) -> float:
        return round(price, 2) if klass == "stock" else round(price, 6)

    def _reject(
        self,
        symbol: str,
        klass: str,
        reason: str,
        action: str = "NONE",
        notes: Optional[List[str]] = None,
    ) -> OrderPlan:
        plan = OrderPlan(
            approved=False,
            symbol=symbol,
            action=action,
            asset_class=klass,
            notes=list(notes or []) + [reason],
            reason=reason,
        )
        self.log.warning("风控拒绝/跳过：%s", plan.summary())
        return plan
