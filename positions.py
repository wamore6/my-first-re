"""持仓方向工具：统一"多头 / 空头 / 无仓位"的判断与交易意图推导。

约定（与 Alpaca 一致）：``Position.qty`` 对空头为**负数**，``side`` 为 ``short``。

* ``qty > 0`` → 多头
* ``qty < 0`` → 空头
* ``qty = 0`` → 无仓位

对外提供：
* :class:`PositionState`：持仓状态（带符号数量、方向、中文标签）
* :func:`position_state`：从 Alpaca Position / dict / PositionInfo 构造状态
* :func:`short_allowed`：该资产类别是否允许做空（加密不允许）
* :func:`intent_for`：根据"决策动作 + 当前持仓"推导交易意图
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

# --- 交易意图常量 ---
NONE = "NONE"
OPEN_LONG = "OPEN_LONG"        # 开多（无持仓 BUY）
ADD_LONG = "ADD_LONG"          # 加多（多头 BUY）
COVER_SHORT = "COVER_SHORT"    # 回补空头（空头 BUY，买平）
OPEN_SHORT = "OPEN_SHORT"      # 开空（无持仓 SELL）
ADD_SHORT = "ADD_SHORT"        # 加空（空头 SELL）
REDUCE_LONG = "REDUCE_LONG"    # 减多（多头部分 SELL）
CLOSE_LONG = "CLOSE_LONG"      # 平多（多头全部 SELL）
CLOSE_SHORT = "CLOSE_SHORT"    # 平空（空头全部 BUY）

LONG_INTENTS = (OPEN_LONG, ADD_LONG)
SHORT_INTENTS = (OPEN_SHORT, ADD_SHORT)
CLOSE_INTENTS = (CLOSE_LONG, CLOSE_SHORT, COVER_SHORT)

INTENT_LABELS = {
    OPEN_LONG: "开多",
    ADD_LONG: "加多",
    COVER_SHORT: "回补空头",
    OPEN_SHORT: "开空",
    ADD_SHORT: "加空",
    REDUCE_LONG: "减多",
    CLOSE_LONG: "平多",
    CLOSE_SHORT: "平空",
    NONE: "无动作",
}


@dataclass(frozen=True)
class PositionState:
    """持仓状态（数量带符号）。"""

    qty: float = 0.0
    side: str = "flat"  # long / short / flat

    @property
    def abs_qty(self) -> float:
        return abs(self.qty)

    @property
    def is_flat(self) -> bool:
        return self.qty == 0

    @property
    def is_long(self) -> bool:
        return self.qty > 0

    @property
    def is_short(self) -> bool:
        return self.qty < 0

    def label(self) -> str:
        """中文描述，用于日志与 prompt。"""
        if self.is_long:
            return f"多头（持仓 {self.abs_qty:g}）"
        if self.is_short:
            return f"空头（持仓 {self.abs_qty:g}）"
        return "无持仓"


def _raw(value: Any, name: str) -> Any:
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _number(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def position_state(position: Any) -> PositionState:
    """把任意持仓对象转成 :class:`PositionState`（以数量符号判定方向）。"""
    qty = _raw(position, "qty")
    try:
        qty_value = float(qty) if qty is not None else 0.0
    except (TypeError, ValueError):
        qty_value = 0.0

    side_value = _raw(position, "side")
    side_value = getattr(side_value, "value", side_value)
    side_text = str(side_value or "").lower()

    if qty_value == 0:
        # 数量为 0 但 side 仍标记方向的情况，按 side 处理
        if side_text in ("long", "short"):
            return PositionState(qty=0.0, side=side_text)
        return PositionState(qty=0.0, side="flat")

    # 以数量符号为准（Alpaca 空头数量为负）；side 仅作补充信息
    return PositionState(qty=qty_value, side="long" if qty_value > 0 else "short")


def short_allowed(asset_class: str) -> bool:
    """Alpaca 不支持加密做空；股票（含 ETF）可做空。"""
    return str(asset_class or "").lower() != "crypto"


def pnl_pct(position: Any, state: Optional[PositionState] = None) -> Optional[float]:
    """持仓浮动盈亏百分比（多头：价格上涨为盈；空头：价格下跌为盈）。

    优先用 ``avg_entry_price`` 与 ``current_price`` 计算；缺失时回退到 Alpaca 的
    ``unrealized_plpc``（小数比例，0.03 = +3%）。无持仓或数据不足返回 None。
    """
    if position is None:
        return None
    state = state or position_state(position)
    if state.is_flat:
        return None

    avg = _number(_raw(position, "avg_entry_price"))
    current = _number(_raw(position, "current_price"))
    if avg and current:
        change = (current - avg) / avg * 100.0
        return -change if state.is_short else change

    plpc = _number(_raw(position, "unrealized_plpc"))
    return None if plpc is None else plpc * 100.0


def intent_for(action: str, state: PositionState, asset_class: str) -> str:
    """根据动作 + 持仓推导意图；不支持的组合返回 :data:`NONE`。"""
    act = str(action or "").strip().upper()
    if act == "BUY":
        if state.is_short:
            return COVER_SHORT
        if state.is_long:
            return ADD_LONG
        return OPEN_LONG
    if act == "SELL":
        if state.is_long:
            return REDUCE_LONG
        if state.is_short:
            return ADD_SHORT if short_allowed(asset_class) else NONE
        return OPEN_SHORT if short_allowed(asset_class) else NONE
    return NONE


def intent_label(intent: str) -> str:
    return INTENT_LABELS.get(intent, intent or NONE)
