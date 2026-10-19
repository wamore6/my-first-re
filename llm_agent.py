"""LLM 决策大脑：通过 OpenRouter（OpenAI 兼容接口）产出结构化交易决策。

角色：**多品种交易决策助手**（美股 TSM/AVGO/SPCX/ABBV/GOOG/QQQ + 加密 BTC/BNB/ETH/TRX）。

输出约定（严格 JSON）::

    {
      "action": "BUY" | "SELL" | "HOLD",       # 机器字段：开多=BUY、开空=SELL、平多=SELL、平空=BUY
      "action_label": "开多" | "开空" | "平仓" | "观望",
      "symbol": "GOOG",
      "size_pct": 5.0,            # 开仓目标仓位占比（3~5，不重仓）；平仓填 100；观望填 0
      "qty": null,                # 可选：直接给数量，优先级高于 size_pct
      "confidence": 0.6,          # 0~1
      "stop_loss_pct": 3.0,       # 固定规则：止损 1.2%
      "take_profit_pct": 4.0,     # 固定规则：止盈 2.0%
      "reason": "一句话理由"
    }
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from config import Settings
from data_fetcher import MarketSnapshot
from logger import get_logger
from positions import pnl_pct, position_state, short_allowed
from symbols import normalize_symbol

MAX_OUTPUT_TOKENS = 700

# --- 固定交易规则（用户指定的硬参数，提示词与风控都以此为准）---
RULE_STOP_LOSS_PCT = 1.2      # 亏损 1.2% 立即止损平仓
RULE_TAKE_PROFIT_PCT = 2.0    # 盈利 2.0% 立即止盈平仓
RULE_RSI_LONG_MAX = 48.0      # RSI14 ≤ 48 允许开多
RULE_RSI_SHORT_MIN = 52.0     # RSI14 ≥ 52 允许开空（仅股票）
RULE_ENTRY_SIZE_PCT = 5.0     # 单只标的一次开仓的建议仓位（不重仓）

VALID_ACTIONS = ("BUY", "SELL", "HOLD")
CLOSE_ACTION = "CLOSE"  # 内部哨兵：平掉当前持仓（由持仓方向决定 BUY/SELL）

ACTION_ALIASES = {
    "BUY": "BUY",
    "LONG": "BUY",
    "OPEN": "BUY",
    "ENTER": "BUY",
    "ADD": "BUY",
    "开多": "BUY",
    "做多": "BUY",
    "多": "BUY",
    "SELL": "SELL",
    "SHORT": "SELL",
    "EXIT": "SELL",
    "REDUCE": "SELL",
    "开空": "SELL",
    "做空": "SELL",
    "空": "SELL",
    "CLOSE": CLOSE_ACTION,
    "平仓": CLOSE_ACTION,
    "平多": CLOSE_ACTION,
    "平空": CLOSE_ACTION,
    "清仓": CLOSE_ACTION,
    "离场": CLOSE_ACTION,
    "HOLD": "HOLD",
    "WAIT": "HOLD",
    "NONE": "HOLD",
    "SKIP": "HOLD",
    "观望": "HOLD",
    "持有": "HOLD",
    "等待": "HOLD",
}

ACTION_LABELS = {
    "BUY": "开多",
    "SELL": "开空",
    "HOLD": "观望",
}


class LLMError(RuntimeError):
    """LLM 调用或输出解析失败。"""


# 注意：提示词里的数字（RSI 48/52、止盈 2.0%、止损 1.2%）需与文件顶部的 RULE_* 常量保持一致
SYSTEM_PROMPT = """你是「多品种交易决策助手」，为模拟盘（Paper Trading）账户逐个标的给出短线决策。

## 一、交易标的池
- 美股（含 ETF）：TSM、AVGO、SPCX、ABBV、GOOG、QQQ。美股休市时这些标的不会被送评估（程序自动跳过）。
- 加密货币：BTC/USD、BNB/USD、ETH/USD、TRX/USD。7×24 小时评估。
用户消息每次只给出**其中一个**标的的行情、账户与持仓，你只需对这一个标的做决策；
其他标的的持仓与本标的互不干扰，不要把其他标的纳入本标的的判断。

## 二、交易规则（严格执行，优先级高于一切经验判断）
1. 开仓信号只看 RSI14：
   - RSI14 ≤ 48：允许开多。不需要等待很强趋势，指标到达就评估开仓机会。
   - RSI14 ≥ 52：允许开空（仅股票；加密见第 2 条）。
   - 48 < RSI14 < 52：中性区间，不开新仓，输出「观望」。
2. 加密货币只能做多：BTC/USD、BNB/USD、ETH/USD、TRX/USD 不允许开空（Alpaca 限制）。
   对加密标的，RSI14 ≥ 52 时只能「观望」或「平仓」，绝不能开空。
3. 止盈：该标的持仓浮盈达到 +2.0% → 立即「平仓」。
4. 止损：该标的持仓浮亏达到 -1.2% → 立即「平仓」。
   （用户消息里的「浮动盈亏」已给出当前百分比；达到阈值必须平仓，不要再等）
5. 每个标的独立管理仓位，同一标的同一时间只允许持有**一个方向**：
   - 已持多单：不得再次「开多」（重复信号输出「观望」）；持多遇到做空信号时先输出「平仓」，
     等下一轮空仓后再考虑「开空」。
   - 已持空单：不得再次「开空」；持空遇到做多信号时先输出「平仓」，等下一轮空仓后再考虑「开多」。
   - 不同标的之间的仓位互不影响。
6. 仓位控制：单只标的一次开仓不要重仓，size_pct 建议 3~5，且不得超过用户消息中的风控上限。
7. 不满足开仓/平仓条件的标的，一律输出「观望」；只对满足条件的标的给出开仓或平仓动作。

## 三、输出格式（严格 JSON，不要 Markdown 代码块、不要任何多余文字）
{
  "action": "BUY" 或 "SELL" 或 "HOLD",
  "action_label": "开多" 或 "开空" 或 "平仓" 或 "观望",
  "symbol": "标的代码",
  "size_pct": 数字,          // 开多/开空：建议 3~5；平仓：100；观望：0
  "qty": null,               // 保持 null，由 size_pct 决定数量
  "confidence": 0~1 的小数,  // 你的信心程度
  "stop_loss_pct": 1.2,      // 固定规则，必须原样填 1.2
  "take_profit_pct": 2.0,    // 固定规则，必须原样填 2.0
  "reason": "不超过 40 字的中文理由，必须引用 RSI14 或浮动盈亏的具体数值"
}

## 四、动作与字段对应关系
- 「开多」→ action=BUY，  action_label=开多，size_pct=3~5
- 「开空」→ action=SELL， action_label=开空，size_pct=3~5（仅股票）
- 「平仓」→ 持多时 action=SELL、持空时 action=BUY，action_label=平仓，size_pct=100
- 「观望」→ action=HOLD， action_label=观望，size_pct=0

## 五、其他要求
- 只依据用户提供的行情/账户/持仓数据判断，不要臆造数据。
- 股票开仓会自动在服务端挂止损(-1.2%)与止盈(+2.0%)；加密只有服务端止损(-1.2%)，
  因此加密持仓浮盈到 +2.0% 时必须由你主动输出「平仓」。
- 输出必须能被 json.loads 直接解析。
"""


# --------------------------------------------------------------------------- #
# 小工具：兼容 dict / dataclass / 对象三种输入
# --------------------------------------------------------------------------- #
def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _field(obj: Any, name: str) -> Any:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get(name)
    return getattr(obj, name, None)


def _account_view(account: Any) -> Dict[str, Any]:
    """提取账户关键字段（兼容 AccountContext / dict）。"""
    if account is None:
        return {}
    view = {}
    for key in ("equity", "cash", "buying_power", "portfolio_value", "daytrade_count", "trading_blocked"):
        value = _field(account, key)
        if value is not None:
            view[key] = value
    return view


def _position_view(position: Any, symbol: str) -> Optional[Dict[str, Any]]:
    """提取持仓关键字段；无持仓返回 None。"""
    if position is None:
        return None
    view = {}
    for key in ("qty", "avg_entry_price", "current_price", "market_value", "unrealized_pl", "unrealized_plpc", "side"):
        value = _field(position, key)
        if value is not None:
            view[key] = value
    if not view:
        return None
    view.setdefault("symbol", _field(position, "symbol") or symbol)
    return view


def _pnl_pct(position: Any, state) -> Optional[float]:
    """持仓浮动盈亏百分比（实现见 ``positions.pnl_pct``，此处保留薄封装以免改动调用点）。"""
    return pnl_pct(position, state)


def _allowed_actions(limits: Dict[str, Any]) -> str:
    """按"是否允许做空 + 当前持仓方向"给出可用动作，与系统提示的规则一一对应。"""
    allow_short = bool(limits.get("allow_short"))
    side = str(limits.get("position_side") or "flat").lower()
    if side == "long":
        tail = "RSI14≥52 也只能先「平仓」；" if allow_short else ""
        return (
            f"持多：浮盈≥+{RULE_TAKE_PROFIT_PCT}% 或 浮亏≤-{RULE_STOP_LOSS_PCT}% →「平仓」"
            f"(SELL, size_pct=100)；{tail}其余情况「观望」（规则 5：不得再次开多）"
        )
    if side == "short":
        return (
            f"持空：浮盈≥+{RULE_TAKE_PROFIT_PCT}% 或 浮亏≤-{RULE_STOP_LOSS_PCT}% →「平仓」"
            f"(BUY, size_pct=100)；RSI14≤48 也只能先「平仓」；其余情况「观望」"
        )
    if allow_short:
        return (
            f"空仓：RSI14≤{RULE_RSI_LONG_MAX:g} →「开多」(BUY)；RSI14≥{RULE_RSI_SHORT_MIN:g} →「开空」(SELL)；"
            f"48~52 之间 →「观望」"
        )
    return (
        f"空仓（加密不可开空）：RSI14≤{RULE_RSI_LONG_MAX:g} →「开多」(BUY)；"
        f"RSI14≥{RULE_RSI_SHORT_MIN:g} 或中性区间 →「观望」"
    )


def build_user_prompt(
    snapshot: MarketSnapshot,
    account: Any = None,
    position: Any = None,
    limits: Optional[Dict[str, Any]] = None,
) -> str:
    """把行情 / 账户 / 持仓 / 风控约束拼成一个用户消息。"""
    sections: List[str] = ["## 行情数据", snapshot.to_prompt_text()]

    view = _account_view(account)
    if view:
        lines = [f"- {key}: {value}" for key, value in view.items()]
        sections.append("## 账户信息（Paper 模拟盘）\n" + "\n".join(lines))

    state = position_state(position)
    pos = _position_view(position, snapshot.symbol)
    if pos:
        pos_lines = [f"- 持仓方向：{state.label()}"]
        pos_lines += [f"- {key}: {value}" for key, value in pos.items()]
        pnl = _pnl_pct(position, state)
        if pnl is not None:
            pos_lines.append(
                f"- 浮动盈亏：{pnl:+.2f}%"
                f"（达到 +{RULE_TAKE_PROFIT_PCT}% 必须止盈平仓；达到 -{RULE_STOP_LOSS_PCT}% 必须止损平仓）"
            )
        sections.append("## 当前持仓\n" + "\n".join(pos_lines))
    else:
        sections.append(f"## 当前持仓\n无持仓（方向：{state.label()}），可以开新仓")

    limits = limits or {}
    limit_lines = [
        f"- 固定规则：RSI14 ≤ {RULE_RSI_LONG_MAX:g} 允许开多；RSI14 ≥ {RULE_RSI_SHORT_MIN:g} 允许开空（仅股票）；"
        + "48~52 之间「观望」",
        f"- 固定规则：止盈 +{RULE_TAKE_PROFIT_PCT}% 、止损 -{RULE_STOP_LOSS_PCT}%（JSON 里必须原样填写）",
        f"- 单次开仓不得超过总权益的 {limits.get('max_position_pct')}%"
        f"（建议 {RULE_ENTRY_SIZE_PCT:g}% 左右，单只标的不重仓）",
        f"- 单笔风险预算为总权益的 {limits.get('risk_per_trade_pct')}%",
        "- 标的类型："
        + str(limits.get("asset_class"))
        + ("（股票：可做多与做空）" if limits.get("allow_short") else "（加密：仅做多，绝不允许开空）"),
        f"- 本标的当前 RSI14：{snapshot.stats.get('rsi14')}",
    ]
    limit_lines.append(f"- 本标的可用动作：{_allowed_actions(limits)}")
    if limits.get("open_positions") is not None:
        limit_lines.append(
            f"- 当前持仓数 {limits.get('open_positions')} / 上限 {limits.get('max_open_positions')}"
        )
    if limits.get("trades_today") is not None:
        limit_lines.append(f"- 今日已成交 {limits.get('trades_today')} / 上限 {limits.get('max_trades_per_day')} 笔")
    sections.append("## 风控约束\n" + "\n".join(limit_lines))

    sections.append(
        "## 任务\n"
        f"只评估 {snapshot.symbol} 这一个标的（其他标的的持仓与本标的无关）。\n"
        "只输出四个动作之一：「开多」(action=BUY) / 「开空」(action=SELL，仅股票) / 「平仓」/ 「观望」(action=HOLD)，\n"
        f"并给出 action_label、size_pct、stop_loss_pct={RULE_STOP_LOSS_PCT}、take_profit_pct={RULE_TAKE_PROFIT_PCT} "
        "以及不超过 40 字的理由。\n"
        "严格输出一个 JSON 对象（字段见系统提示），不要任何多余文字。"
    )
    return "\n\n".join(sections)


# --------------------------------------------------------------------------- #
# 决策对象
# --------------------------------------------------------------------------- #
@dataclass
class Decision:
    """模型给出的结构化决策（已做规范化与容错）。"""

    action: str
    symbol: str
    label: str = ""  # 中文动作标签：开多 / 开空 / 平仓 / 观望
    size_pct: float = 0.0
    qty: Optional[float] = None
    confidence: float = 0.5
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None
    reason: str = ""
    source: str = "llm"  # llm / mock
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_payload(
        cls,
        payload: Dict[str, Any],
        symbol: str,
        source: str = "llm",
        position: Any = None,
    ) -> "Decision":
        """从 LLM 返回的 JSON 构造 Decision，容忍同义字段与不规范取值。

        ``position`` 用于解析「平仓」这类需要方向的模糊动作（持多→SELL，持空→BUY）。
        """
        symbol = normalize_symbol(symbol)
        state = position_state(position)
        raw_action = str(payload.get("action") or payload.get("decision") or "").strip().upper()
        action = ACTION_ALIASES.get(raw_action, "HOLD")
        if action == CLOSE_ACTION:
            if state.is_long:
                action = "SELL"
            elif state.is_short:
                action = "BUY"
            else:
                action = "HOLD"  # 无持仓时「平仓」无意义
        if action not in VALID_ACTIONS:
            action = "HOLD"

        label = str(payload.get("action_label") or payload.get("label") or "").strip()[:8]
        if not label:
            if action == "HOLD":
                label = ACTION_LABELS["HOLD"]
            elif action == "BUY":
                label = "平仓" if state.is_short else ACTION_LABELS["BUY"]
            else:
                label = "平仓" if state.is_long else ACTION_LABELS["SELL"]

        size_pct = _as_float(payload.get("size_pct"))
        if size_pct is None:
            size_pct = _as_float(payload.get("size_percent"))
        if size_pct is None:
            size_pct = _as_float(payload.get("position_pct"))
        if size_pct is None:
            size_pct = 0.0
        if 0 < size_pct < 1:  # 模型可能用 0.05 表示 5%
            size_pct *= 100.0
        size_pct = max(0.0, min(float(size_pct), 100.0))

        qty = _as_float(payload.get("qty"))
        if qty is not None and qty <= 0:
            qty = None

        confidence = _as_float(payload.get("confidence"))
        confidence = 0.5 if confidence is None else max(0.0, min(confidence, 1.0))

        stop_loss_pct = _as_float(payload.get("stop_loss_pct") or payload.get("stop_loss"))
        take_profit_pct = _as_float(payload.get("take_profit_pct") or payload.get("take_profit"))

        reason = str(payload.get("reason") or payload.get("rationale") or "").strip().replace("\n", " ")[:500]
        if action == "HOLD":
            size_pct = 0.0
            qty = None

        model_symbol = payload.get("symbol")
        try:
            model_symbol_normalized = normalize_symbol(str(model_symbol)) if model_symbol else None
        except Exception:
            model_symbol_normalized = None
        if model_symbol_normalized and model_symbol_normalized != symbol:
            reason = f"{reason}（模型标的不一致：{model_symbol}）".strip()

        return cls(
            action=action,
            symbol=symbol,
            label=label,
            size_pct=size_pct,
            qty=qty,
            confidence=confidence,
            stop_loss_pct=stop_loss_pct,
            take_profit_pct=take_profit_pct,
            reason=reason,
            source=source,
            raw={"payload": payload} if source != "mock" else {"mock": True},
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "label": self.label,
            "symbol": self.symbol,
            "size_pct": self.size_pct,
            "qty": self.qty,
            "confidence": self.confidence,
            "stop_loss_pct": self.stop_loss_pct,
            "take_profit_pct": self.take_profit_pct,
            "reason": self.reason,
            "source": self.source,
        }

    def summary(self) -> str:
        qty = f" qty={self.qty}" if self.qty else ""
        tag = f"{self.label}（{self.action}）" if self.label else self.action
        return (
            f"{tag} {self.symbol} size={self.size_pct:.2f}%{qty} "
            f"confidence={self.confidence:.2f} 理由={self.reason or '(无)'}"
        )


# --------------------------------------------------------------------------- #
# LLM 客户端
# --------------------------------------------------------------------------- #
class LLMAgent:
    """调用 OpenRouter 产出决策。

    - ``mock=True``（或 settings.mock_llm）：不联网，用简单均线规则模拟模型输出，便于测试全链路。
    - ``client`` 可注入，便于离线测试。
    """

    def __init__(self, settings: Settings, client: Any = None, logger=None, mock: bool | None = None) -> None:
        self.settings = settings
        self.log = logger or get_logger("llm_agent")
        self.mock = bool(settings.mock_llm if mock is None else mock)
        self._client = client
        if not self.mock and self._client is None:
            self._client = self._build_client()

    # ------------------------------------------------------------------ #
    def _build_client(self):
        """构造 OpenAI 兼容客户端（指向 OpenRouter）。"""
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise LLMError("未安装 openai 库，请先执行：pip install -r requirements.txt") from exc

        headers = {}
        if self.settings.openrouter_site_url:
            headers["HTTP-Referer"] = self.settings.openrouter_site_url
        if self.settings.openrouter_app_name:
            headers["X-Title"] = self.settings.openrouter_app_name

        self.log.info(
            "LLM 客户端就绪：base_url=%s model=%s",
            self.settings.openrouter_base_url,
            self.settings.openrouter_model,
        )
        return OpenAI(
            base_url=self.settings.openrouter_base_url,
            api_key=self.settings.openrouter_api_key,
            timeout=self.settings.llm_timeout,
            max_retries=0,  # 重试逻辑由本模块控制
            default_headers=headers or None,
        )

    # ------------------------------------------------------------------ #
    def decide(
        self,
        snapshot: MarketSnapshot,
        account: Any = None,
        position: Any = None,
        limits: Optional[Dict[str, Any]] = None,
    ) -> Decision:
        """调用一次 LLM 并返回结构化决策。"""
        limits = limits or {}
        if self.mock:
            decision = self._mock_decision(snapshot, position)
            self.log.info("决策(mock)：%s", decision.summary())
            return decision

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(snapshot, account, position, limits)},
        ]
        self.log.debug("发送给模型的用户消息：\n%s", messages[1]["content"])

        content, meta = self._chat(messages)
        try:
            payload = self._parse_json(content)
        except LLMError as exc:
            self.log.warning("模型输出不是合法 JSON，要求重发一次：%s", exc)
            repair_messages = messages + [
                {"role": "assistant", "content": content},
                {
                    "role": "user",
                    "content": "上一次输出无法被 json.loads 解析。请只输出一个合法 JSON 对象，"
                    "不要任何解释或代码块标记。",
                },
            ]
            content, extra = self._chat(repair_messages)
            meta = {**(meta or {}), **(extra or {})}
            payload = self._parse_json(content)

        decision = Decision.from_payload(payload, snapshot.symbol, source="llm", position=position)
        decision.raw.setdefault("meta", meta if isinstance(meta, dict) else {})
        self.log.info("决策(llm)：%s | tokens=%s", decision.summary(), (meta or {}).get("total_tokens"))
        return decision

    # ------------------------------------------------------------------ #
    def _chat(self, messages: List[Dict[str, str]]) -> tuple[str, Dict[str, Any]]:
        """带重试的 LLM 调用。"""
        attempts = max(1, int(self.settings.llm_max_retries) + 1)
        last_error: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                return self._request(messages)
            except LLMError as exc:
                last_error = exc
                self.log.warning("LLM 调用失败(第 %s/%s 次)：%s", attempt, attempts, exc)
                if attempt < attempts:
                    time.sleep(min(2 ** attempt, 8))
        raise LLMError(f"LLM 调用失败（已重试 {attempts} 次）：{last_error}")

    def _request(self, messages: List[Dict[str, str]]) -> tuple[str, Dict[str, Any]]:
        """执行一次请求；模型不支持 JSON 模式时自动降级为文本解析。"""
        if self._client is None:
            raise LLMError("LLM 客户端未初始化")
        kwargs = {
            "model": self.settings.openrouter_model,
            "messages": messages,
            "temperature": self.settings.llm_temperature,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
        try:
            response = self._client.chat.completions.create(
                response_format={"type": "json_object"}, **kwargs
            )
        except Exception as exc:
            message = str(exc).lower()
            if not any(key in message for key in ("response_format", "json_object", "json mode", "unsupported")):
                raise LLMError(f"OpenRouter 请求失败：{exc}") from exc
            self.log.warning("模型不支持 JSON 模式，降级为纯文本解析：%s", exc)
            try:
                response = self._client.chat.completions.create(**kwargs)
            except Exception as inner:
                raise LLMError(f"OpenRouter 请求失败：{inner}") from inner

        try:
            content = response.choices[0].message.content or ""
        except (AttributeError, IndexError) as exc:
            raise LLMError(f"无法解析模型响应：{exc}") from exc
        if not content.strip():
            raise LLMError("模型返回了空内容")

        usage = getattr(response, "usage", None)
        meta = {
            "model": getattr(response, "model", self.settings.openrouter_model),
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }
        return content, meta

    def _parse_json(self, text: str) -> Dict[str, Any]:
        """稳健解析：去掉代码块标记 / 截取第一个 JSON 对象。"""
        cleaned = (text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", cleaned)
            cleaned = re.sub(r"```\s*$", "", cleaned).strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
            if not match:
                raise LLMError(f"模型输出无法解析为 JSON：{cleaned[:200]!r}")
            try:
                payload = json.loads(match.group(0))
            except json.JSONDecodeError as exc:
                raise LLMError(f"模型输出的 JSON 非法：{exc}") from exc
        if not isinstance(payload, dict):
            raise LLMError(f"模型输出不是 JSON 对象：{type(payload).__name__}")
        return payload

    # ------------------------------------------------------------------ #
    def _mock_decision(self, snapshot: MarketSnapshot, position: Any = None) -> Decision:
        """离线模式：按固定规则模拟模型输出（确定性，便于离线测试/省额度）。

        规则：RSI14 ≤ 48 开多；RSI14 ≥ 52 开空（仅股票）；浮盈 +2.0% 或浮亏 -1.2% 平仓；
        同一标的同一时间只持一个方向，反向前先平仓。
        """
        stats = snapshot.stats or {}
        rsi_value = stats.get("rsi14")
        rsi_value = 50.0 if rsi_value is None else float(rsi_value)
        state = position_state(position)
        can_short = short_allowed(snapshot.asset_class)

        # 1) 已有持仓：先判止盈/止损，再判反向信号（先平仓，下一轮再反向开仓）
        if not state.is_flat:
            pnl = _pnl_pct(position, state)
            if pnl is not None and pnl >= RULE_TAKE_PROFIT_PCT:
                return self._close(snapshot, state, f"[mock] 浮盈{pnl:+.2f}% 达到止盈线 +{RULE_TAKE_PROFIT_PCT}%，平仓")
            if pnl is not None and pnl <= -RULE_STOP_LOSS_PCT:
                return self._close(snapshot, state, f"[mock] 浮亏{pnl:+.2f}% 触及止损线 -{RULE_STOP_LOSS_PCT}%，平仓")
            if state.is_long and can_short and rsi_value >= RULE_RSI_SHORT_MIN:
                return self._close(snapshot, state, f"[mock] RSI14={rsi_value:.1f}≥{RULE_RSI_SHORT_MIN:g} 转空信号，先平多")
            if state.is_short and rsi_value <= RULE_RSI_LONG_MAX:
                return self._close(snapshot, state, f"[mock] RSI14={rsi_value:.1f}≤{RULE_RSI_LONG_MAX:g} 转多信号，先平空")
            return self._hold(snapshot, f"[mock] 持仓中，RSI14={rsi_value:.1f} 未触发平仓条件，观望")

        # 2) 空仓：按 RSI 阈值开仓
        if rsi_value <= RULE_RSI_LONG_MAX:
            return Decision(
                action="BUY",
                symbol=snapshot.symbol,
                label="开多",
                size_pct=RULE_ENTRY_SIZE_PCT,
                confidence=0.6,
                stop_loss_pct=RULE_STOP_LOSS_PCT,
                take_profit_pct=RULE_TAKE_PROFIT_PCT,
                reason=f"[mock] RSI14={rsi_value:.1f}≤{RULE_RSI_LONG_MAX:g}，按规则开多",
                source="mock",
            )
        if can_short and rsi_value >= RULE_RSI_SHORT_MIN:
            return Decision(
                action="SELL",
                symbol=snapshot.symbol,
                label="开空",
                size_pct=RULE_ENTRY_SIZE_PCT,
                confidence=0.6,
                stop_loss_pct=RULE_STOP_LOSS_PCT,
                take_profit_pct=RULE_TAKE_PROFIT_PCT,
                reason=f"[mock] RSI14={rsi_value:.1f}≥{RULE_RSI_SHORT_MIN:g}，按规则开空",
                source="mock",
            )
        return self._hold(snapshot, f"[mock] RSI14={rsi_value:.1f} 处于中性区间(48~52)，观望")

    @staticmethod
    def _close(snapshot: MarketSnapshot, state, reason: str) -> Decision:
        """平掉当前持仓：持多→SELL，持空→BUY。"""
        return Decision(
            action="SELL" if state.is_long else "BUY",
            symbol=snapshot.symbol,
            label="平仓",
            size_pct=100.0,
            confidence=0.6,
            reason=reason,
            source="mock",
        )

    @staticmethod
    def _hold(snapshot: MarketSnapshot, reason: str) -> Decision:
        return Decision(
            action="HOLD",
            symbol=snapshot.symbol,
            label="观望",
            confidence=0.5,
            reason=reason,
            source="mock",
        )

    def ping(self) -> str:
        """连通性测试（--check 使用）。"""
        if self.mock:
            return "mock-ok"
        content, meta = self._chat(
            [
                {"role": "system", "content": "你是连通性测试助手，只需回复 OK。"},
                {"role": "user", "content": "请回复 OK"},
            ]
        )
        self.log.info("LLM 连通性正常（model=%s, tokens=%s）", meta.get("model"), meta.get("total_tokens"))
        return content.strip()
