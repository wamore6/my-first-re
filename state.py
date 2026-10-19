"""轻量状态存储：记录当日成交次数、最近决策、持仓元信息，落盘为 JSON。

用途：
1. 风控的"每日最大交易次数"限额；
2. 决策审计（谁在什么行情下做了什么决定）；
3. 记录开仓时间，便于后续扩展本地止损逻辑。
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from logger import get_logger

MAX_HISTORY = 50


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class StateStore:
    """极简 JSON 状态文件（不存在时自动创建）。"""

    def __init__(self, path: str | Path, logger=None) -> None:
        self.path = Path(path)
        self.log = logger or get_logger("state")
        self._data: Optional[dict] = None

    # ------------------------------------------------------------------ #
    @property
    def data(self) -> dict:
        if self._data is None:
            self._data = self._read()
        return self._data

    def _default(self) -> dict:
        return {
            "date": _today(),
            "trades_today": 0,
            "trades_by_symbol": {},
            "total_trades": 0,
            "last_run": None,
            "history": [],
            "positions_meta": {},
        }

    def _read(self) -> dict:
        if not self.path.exists():
            return self._default()
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except (OSError, json.JSONDecodeError) as exc:
            self.log.warning("状态文件读取失败(%s)，本次使用空状态：%s", self.path, exc)
            return self._default()
        state = self._default()
        state.update(payload if isinstance(payload, dict) else {})
        if state.get("date") != _today():  # 跨日自动重置当日计数
            state["date"] = _today()
            state["trades_today"] = 0
            state["trades_by_symbol"] = {}
        return state

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.data, ensure_ascii=False, indent=2)
        # 原子写入，避免中途崩溃损坏文件
        fd, tmp_name = tempfile.mkstemp(dir=str(self.path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, self.path)
        except OSError as exc:
            self.log.warning("状态文件写入失败(%s)：%s", self.path, exc)
            if os.path.exists(tmp_name):
                os.remove(tmp_name)

    # ------------------------------------------------------------------ #
    def trades_today(self) -> int:
        return int(self.data.get("trades_today") or 0)

    def record_trade(self, symbol: str, action: str, qty: float, notional: float, order_id: str | None = None) -> None:
        """登记一笔已提交的成交（用于日内限额）。"""
        state = self.data
        state["date"] = _today()
        state["trades_today"] = int(state.get("trades_today") or 0) + 1
        state["total_trades"] = int(state.get("total_trades") or 0) + 1
        by_symbol = state.setdefault("trades_by_symbol", {})
        by_symbol[symbol] = int(by_symbol.get(symbol, 0)) + 1
        entry = {
            "time": _now_iso(),
            "symbol": symbol,
            "action": action,
            "qty": qty,
            "notional": round(float(notional or 0.0), 4),
            "order_id": order_id,
        }
        state.setdefault("history", []).append(entry)
        state["history"] = state["history"][-MAX_HISTORY:]
        self._write()
        self.log.info("状态已记录：%s %s qty=%s (今日第 %s 笔)", symbol, action, qty, state["trades_today"])

    def register_decision(self, symbol: str, decision: dict) -> None:
        """记录一次决策（含 HOLD），便于复盘。"""
        entry = {"time": _now_iso(), "symbol": symbol, **decision}
        state = self.data
        state.setdefault("reviews", []).append(entry)
        state["reviews"] = state["reviews"][-MAX_HISTORY:]
        self._write()

    def mark_position_open(
        self,
        symbol: str,
        qty: float,
        price: float,
        stop_price: float | None,
        side: str = "long",
    ) -> None:
        self.data.setdefault("positions_meta", {})[symbol] = {
            "opened_at": _now_iso(),
            "qty": qty,
            "entry_price": price,
            "stop_price": stop_price,
            "side": side,
        }
        self._write()

    def clear_position(self, symbol: str) -> None:
        if symbol in self.data.get("positions_meta", {}):
            self.data["positions_meta"].pop(symbol, None)
            self._write()

    def mark_run(self) -> None:
        self.data["last_run"] = _now_iso()
        self._write()

    def snapshot(self) -> dict[str, Any]:
        """当前状态摘要（打印/日志用）。"""
        return {
            "date": self.data.get("date"),
            "trades_today": self.trades_today(),
            "total_trades": self.data.get("total_trades", 0),
            "open_positions_meta": list(self.data.get("positions_meta", {}).keys()),
            "last_run": self.data.get("last_run"),
        }
