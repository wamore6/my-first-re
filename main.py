"""主入口：拉行情 -> LLM 决策 -> 风控 -> 下单（Alpaca Paper）。

用法示例::

    python main.py --check                     # 自检：配置/账户/行情/LLM
    python main.py --account                   # 只看账户与持仓
    python main.py --mock-llm --dry-run        # 全链路彩排（不调用模型、不下单）
    python main.py --once                      # 真实决策一轮（会下单）
    python main.py --loop --interval 300       # 每 5 分钟决策一轮
"""

from __future__ import annotations

import os
import sys

# 确保无论以何种方式启动（IDE / 其他工作目录 / python xxx/main.py），
# 都能优先从本文件所在目录导入 logger、config、positions 等同级模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from logger import get_logger, setup_logging
from positions import (
    LONG_INTENTS,
    SHORT_INTENTS,
    intent_label,
    pnl_pct,
    position_state,
    short_allowed,
)
from state import StateStore
from symbols import asset_class, normalize_symbol

try:  # 依赖缺失时给出友好提示，而不是一大段 traceback
    from config import ConfigError, Settings, load_settings
    from data_fetcher import DataFetcher
    from executor import AlpacaExecutor, ExecutionError
    from llm_agent import LLMAgent, LLMError, RULE_STOP_LOSS_PCT, RULE_TAKE_PROFIT_PCT
    from risk_manager import RiskManager
except ImportError as exc:  # pragma: no cover
    print(
        "依赖缺失，请先安装：python -m pip install -r requirements.txt\n"
        f"原始错误：{exc}",
        file=sys.stderr,
    )
    raise SystemExit(2)

EXAMPLES = """\
示例：
  python main.py --check                      # 0. 自检（先跑这个）
  python main.py --account                    # 1. 查看账户与持仓
  python main.py --mock-llm --dry-run         # 2. 全链路彩排（不调用模型、不下单）
  python main.py --dry-run --symbols BTC/USD  # 3. 真实调用模型但不下单
  python main.py --once                       # 4. 真正决策并下单（Paper 账户）
  python main.py --loop --interval 300        # 5. 常驻运行，每 5 分钟一轮
"""


class TradingAgent:
    """把数据 / LLM / 风控 / 执行四个模块串起来。"""

    def __init__(
        self,
        settings: Settings,
        data_fetcher: Any = None,
        executor: Any = None,
        llm_agent: Any = None,
        risk_manager: Any = None,
        state: Any = None,
    ) -> None:
        self.settings = settings
        self.log = get_logger("agent")
        self.state = state or StateStore(settings.state_file)
        self.fetcher = data_fetcher or DataFetcher(settings)
        self.executor = executor or AlpacaExecutor(settings)
        self.llm = llm_agent or LLMAgent(settings)
        self.risk = risk_manager or RiskManager(settings, state=self.state)

    # ------------------------------------------------------------------ #
    # 一轮完整决策
    # ------------------------------------------------------------------ #
    def run_cycle(self) -> List[Dict[str, Any]]:
        """依次处理所有标的，返回每个标的的结果记录。"""
        started = datetime.now(timezone.utc)
        self.log.info("=" * 78)
        self.log.info(
            "新一轮决策 @ %s UTC | 标的=%s | dry_run=%s | mock_llm=%s",
            started.strftime("%Y-%m-%d %H:%M:%S"),
            list(self.settings.symbols),
            self.settings.dry_run,
            self.settings.mock_llm,
        )

        try:
            account = self.executor.get_account_context()
        except ExecutionError as exc:
            self.log.error("无法获取账户信息，本轮中止：%s", exc)
            return []

        if account.trading_blocked:
            self.log.error("账户交易被冻结（trading_blocked=true），本轮中止")
            return []

        clock = self.executor.get_clock()
        stock_open = clock.get("is_open")
        if stock_open is False:
            self.log.info(
                "美股当前休市（下次开盘 %s）：股票标的本轮跳过，加密标的照常交易",
                clock.get("next_open"),
            )

        results = []
        # 持仓巡检（规则 2/3 的机械执行）：先按固定止盈/止损强制平仓，再评估新开仓
        forced = self._enforce_exits(account, stock_open) if self.settings.force_exit_check else {}
        for symbol in self.settings.symbols:
            key = normalize_symbol(symbol)
            if key in forced:
                results.append(forced[key])  # 本轮已强制平仓，跳过重复评估（避免立刻反手）
                continue
            results.append(self._process_symbol(symbol, account, stock_open))

        self.state.mark_run()
        self._log_summary(results)
        return results

    def _enforce_exits(self, account: Any, stock_open: Optional[bool]) -> Dict[str, Dict[str, Any]]:
        """持仓巡检：对每个持仓按固定规则强制止盈/止损，返回 ``{symbol: 结果记录}``。

        为什么需要它：

        * 加密持仓**没有服务端止盈**（Alpaca 加密不支持 bracket/OCO），
          只有靠这一步在每次循环时检查浮盈是否达到 +2.0%；
        * 同时作为安全网：任何原因导致保护单失效时，仍能按规则平仓。
        """
        forced: Dict[str, Dict[str, Any]] = {}
        if not account.positions:
            return forced

        self.log.info("持仓巡检：检查 %d 个持仓的止盈/止损", len(account.positions))
        for symbol, info in account.positions.items():
            pnl = pnl_pct(info)
            pnl_text = f"{pnl:+.2f}%" if pnl is not None else "未知"
            klass = asset_class(symbol)

            if klass == "stock" and stock_open is False:
                self.log.info("  跳过 %s：美股休市（股票持仓由服务端 bracket 托管保护）", symbol)
                continue

            plan = self.risk.plan_forced_exit(info)
            if plan is None:
                self.log.info("  持仓 %s %s 浮动盈亏 %s，未触及止盈止损线，继续持有", symbol, position_state(info).label(), pnl_text)
                continue

            result = self.executor.execute(plan)
            record: Dict[str, Any] = {
                "symbol": symbol,
                "asset_class": klass,
                "action": plan.action,
                "intent": plan.intent,
                "intent_label": intent_label(plan.intent),
                "approved": plan.approved,
                "qty": plan.qty,
                "notional": round(plan.notional, 2),
                "reason": plan.reason,
                "plan": plan.as_dict(),
                "execution": result.as_dict(),
                "executed": bool(result.ok and result.action in ("BUY", "SELL")),
                "source": "forced_exit",
            }
            self.state.register_decision(
                symbol,
                {
                    "action": plan.action,
                    "label": "平仓",
                    "source": "forced_exit",
                    "reason": plan.reason,
                    "plan": plan.as_dict(),
                    "execution": result.as_dict(),
                },
            )
            if record["executed"]:
                self.state.record_trade(symbol, result.action, result.qty, plan.notional, result.order_id)
                self.state.clear_position(symbol)
            forced[symbol] = record
        return forced

    def _process_symbol(self, symbol: str, account: Any, stock_open: Optional[bool]) -> Dict[str, Any]:
        """处理单个标的：行情 -> LLM -> 风控 -> 下单。"""
        symbol = normalize_symbol(symbol)
        klass = asset_class(symbol)
        record: Dict[str, Any] = {
            "symbol": symbol,
            "asset_class": klass,
            "action": "NONE",
            "executed": False,
        }

        self.log.info("-" * 78)
        self.log.info("处理标的：%s（%s）", symbol, klass)

        if klass == "stock" and stock_open is False and not self.settings.allow_stock_after_hours:
            record["reason"] = "美股休市，跳过股票标的"
            self.log.info("跳过 %s：美股休市（如需盘外交易请设置 ALLOW_STOCK_AFTER_HOURS=true）", symbol)
            return record

        snapshot, error = self.fetcher.try_snapshot(symbol)
        if snapshot is None:
            record["reason"] = f"行情获取失败：{error}"
            return record

        position = account.position(symbol)
        state = position_state(position)
        limits = {
            "max_position_pct": self.settings.max_position_pct,
            "risk_per_trade_pct": self.settings.risk_per_trade_pct,
            "stop_loss_pct": RULE_STOP_LOSS_PCT,
            "take_profit_pct": RULE_TAKE_PROFIT_PCT,
            "asset_class": klass,
            "allow_short": short_allowed(klass),
            "position_side": state.side,
            "position_label": state.label(),
            "open_positions": len(account.positions),
            "max_open_positions": self.settings.max_open_positions,
            "trades_today": self.state.trades_today(),
            "max_trades_per_day": self.settings.max_trades_per_day,
        }

        try:
            decision = self.llm.decide(snapshot, account=account, position=position, limits=limits)
        except LLMError as exc:
            record["reason"] = f"LLM 决策失败：{exc}"
            self.log.error("跳过 %s：%s", symbol, exc)
            return record

        plan = self.risk.evaluate(
            decision,
            snapshot,
            account=account,
            position=position,
            open_positions=len(account.positions),
            trades_today=self.state.trades_today(),
        )
        result = self.executor.execute(plan)

        record.update(
            {
                "action": plan.action,
                "intent": plan.intent,
                "intent_label": intent_label(plan.intent),
                "approved": plan.approved,
                "qty": plan.qty,
                "notional": round(plan.notional, 2),
                "reason": decision.reason,
                "plan": plan.as_dict(),
                "execution": result.as_dict(),
                "executed": bool(result.ok and result.action in ("BUY", "SELL")),
            }
        )
        self.state.register_decision(
            symbol, {**decision.as_dict(), "plan": plan.as_dict(), "execution": result.as_dict()}
        )

        if record["executed"]:
            self.state.record_trade(symbol, result.action, result.qty, plan.notional, result.order_id)
            if plan.intent in LONG_INTENTS or plan.intent in SHORT_INTENTS:
                side = "short" if plan.intent in SHORT_INTENTS else "long"
                self.state.mark_position_open(
                    symbol, result.qty, plan.ref_price, plan.stop_loss_price, side=side
                )
            elif plan.close_all:
                self.state.clear_position(symbol)
        return record

    def _log_summary(self, results: List[Dict[str, Any]]) -> None:
        """打印本轮汇总。"""
        if not results:
            return
        executed = [item for item in results if item.get("executed")]
        self.log.info("=" * 78)
        self.log.info("本轮汇总：处理 %d 个标的，实际下单 %d 笔", len(results), len(executed))
        for item in results:
            execution = item.get("execution") or {}
            note = item.get("reason") or execution.get("message") or ""
            label = f"{item.get('action') or 'NONE'}[{item.get('intent_label') or '-'}]"
            self.log.info(
                "  · %-10s %-22s %s",
                item.get("symbol"),
                label,
                note,
            )
        self.log.info("状态：%s", json.dumps(self.state.snapshot(), ensure_ascii=False))

    # ------------------------------------------------------------------ #
    # 辅助命令
    # ------------------------------------------------------------------ #
    def show_account(self) -> None:
        """打印账户、持仓与市场时钟。"""
        account = self.executor.get_account_context()
        clock = self.executor.get_clock()
        self.log.info("账户：%s", account.summary())
        if account.positions:
            for info in account.positions.values():
                self.log.info("  持仓：%s", json.dumps(info.as_dict(), ensure_ascii=False))
        else:
            self.log.info("  当前无持仓")
        self.log.info(
            "美股市场：%s（下次开盘 %s / 下次收盘 %s）",
            "开盘" if clock.get("is_open") else "休市",
            clock.get("next_open"),
            clock.get("next_close"),
        )
        self.log.info("本地状态：%s", json.dumps(self.state.snapshot(), ensure_ascii=False))

    def check(self) -> bool:
        """连通性自检：配置 -> 账户 -> 行情 -> LLM。"""
        ok = True
        self.log.info("1/4 配置：%s", json.dumps(self.settings.masked(), ensure_ascii=False))

        try:
            account = self.executor.get_account_context()
            self.log.info("2/4 Alpaca 账户连接成功：%s", account.summary())
        except ExecutionError as exc:
            self.log.error("2/4 Alpaca 账户连接失败：%s", exc)
            return False

        clock = self.executor.get_clock()
        self.log.info(
            "2b/4 市场时钟：美股 %s（下次开盘 %s）",
            "开盘" if clock.get("is_open") else "休市",
            clock.get("next_open"),
        )

        for symbol in self.settings.symbols:
            snapshot, error = self.fetcher.try_snapshot(symbol)
            if snapshot is None:
                self.log.error("3/4 行情失败 %s：%s", symbol, error)
                ok = False
            else:
                self.log.info("3/4 行情 OK：%s", self.fetcher.summarize(snapshot))

        try:
            reply = self.llm.ping()
            self.log.info("4/4 LLM 连通性 OK：%s", reply)
        except LLMError as exc:
            self.log.error("4/4 LLM 连通性失败：%s", exc)
            ok = False

        self.log.info("自检结果：%s", "全部通过" if ok else "存在失败项，请检查上面的日志")
        return ok

    # ------------------------------------------------------------------ #
    # 循环模式
    # ------------------------------------------------------------------ #
    def run_forever(self, interval: int) -> None:
        """按固定间隔循环执行（Ctrl+C 退出）。"""
        interval = max(5, int(interval))
        self.log.info("进入循环模式：每 %s 秒执行一轮，按 Ctrl+C 退出", interval)
        while True:
            started = time.monotonic()
            try:
                self.run_cycle()
            except KeyboardInterrupt:
                self.log.info("收到 Ctrl+C，退出循环")
                return
            except Exception as exc:  # 单轮异常不应终止整个循环
                self.log.exception("本轮执行异常：%s", exc)

            elapsed = time.monotonic() - started
            sleep_for = max(5.0, interval - elapsed)
            self.log.info("本轮耗时 %.1fs，休眠 %.1fs 后进入下一轮", elapsed, sleep_for)
            try:
                time.sleep(sleep_for)
            except KeyboardInterrupt:
                self.log.info("收到 Ctrl+C，退出循环")
                return


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Alpaca Paper 模拟盘交易 Agent（美股 + 加密，LLM 决策）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=EXAMPLES,
    )
    parser.add_argument("--once", action="store_true", help="执行一轮决策后退出（默认行为）")
    parser.add_argument("--loop", action="store_true", help="循环执行，配合 --interval 使用")
    parser.add_argument("--interval", type=int, default=None, help="循环间隔秒数（默认取 .env 的 LOOP_INTERVAL_SECONDS）")
    parser.add_argument("--symbols", type=str, default=None, help="逗号分隔的标的，例：SPY,GOOG,BTC/USD")
    parser.add_argument("--timeframe", type=str, default=None, help="K线周期，例：15Min / 1Hour / 1Day")
    parser.add_argument("--bar-limit", type=int, default=None, help="K线数量（默认取 BAR_LIMIT）")
    parser.add_argument("--dry-run", action="store_true", help="只打印下单计划，不真正提交订单")
    parser.add_argument("--mock-llm", action="store_true", help="用内置规则替代 LLM（不联网、不消耗额度）")
    parser.add_argument("--account", action="store_true", help="只打印账户与持仓")
    parser.add_argument("--check", action="store_true", help="连通性自检：配置/账户/行情/LLM")
    parser.add_argument("--log-level", type=str, default=None, help="日志级别：DEBUG/INFO/WARNING/ERROR")
    return parser.parse_args(argv)


def _parse_symbols(value: str) -> tuple[str, ...]:
    symbols = [normalize_symbol(part.strip()) for part in value.replace(";", ",").split(",") if part.strip()]
    if not symbols:
        raise ValueError("--symbols 不能为空")
    return tuple(symbols)


def build_settings(args: argparse.Namespace) -> Settings:
    """读取 .env 并用 CLI 参数覆盖。"""
    settings = load_settings(require_llm=not args.mock_llm)
    overrides = {
        "dry_run": True if args.dry_run else None,
        "mock_llm": True if args.mock_llm else None,
        "bar_timeframe": args.timeframe,
        "bar_limit": args.bar_limit,
        "loop_interval_seconds": args.interval,
        "log_level": args.log_level.upper() if args.log_level else None,
    }
    if args.symbols:
        overrides["symbols"] = _parse_symbols(args.symbols)
    return settings.with_overrides(**overrides)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    try:
        settings = build_settings(args)
    except (ConfigError, ValueError) as exc:
        print(f"[配置错误] {exc}", file=sys.stderr)
        return 2

    setup_logging(settings.log_level, settings.log_file)
    log = get_logger("main")
    log.info(
        "Alpaca Paper 交易 Agent 启动：paper=%s dry_run=%s mock_llm=%s model=%s",
        settings.alpaca_paper,
        settings.dry_run,
        settings.mock_llm,
        settings.openrouter_model,
    )
    log.debug("完整配置：%s", json.dumps(settings.masked(), ensure_ascii=False))
    if settings.dry_run:
        log.warning("当前为 DRY-RUN 模式：不会提交任何真实订单")

    try:
        agent = TradingAgent(settings)
    except Exception as exc:
        log.exception("初始化失败：%s", exc)
        return 1

    try:
        if args.check:
            return 0 if agent.check() else 1
        if args.account:
            agent.show_account()
            return 0
        if args.loop:
            agent.run_forever(settings.loop_interval_seconds)
            return 0
        results = agent.run_cycle()
        return 0 if results else 1
    except KeyboardInterrupt:
        log.info("已中断（Ctrl+C）")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
