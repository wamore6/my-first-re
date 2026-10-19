# Alpaca Paper 模拟盘交易 Agent（美股 + 加密）

用 **alpaca-py**（Paper 账户）+ **OpenRouter**（OpenAI 兼容接口）搭的最小可跑通交易 Agent：

```
行情(data_fetcher) → LLM 决策(llm_agent) → 风控(risk_manager) → 下单(executor) → 状态与日志(state/logger)
```

* 美股：`TSM` `AVGO` `SPCX` `ABBV` `GOOG` `QQQ` …（休市自动跳过；**支持做多与做空**）
* 加密：`BTC/USD` `BNB/USD` `ETH/USD` `TRX/USD` …（7×24 交易；Alpaca 不支持加密做空，仅做多）
* 决策输出严格 JSON：`action`（BUY/SELL/HOLD）+ `action_label`（开多/开空/平仓/观望）+ 比例或数量 + 止损止盈 + 理由
* 多空语义：无持仓 `SELL` = 开空、持空 `BUY` = 回补、持多 `SELL` = 减仓/平多、持空 `SELL` = 加空
* 风控：单标的仓位上限（多空对称）、单笔风险预算、止损止盈、现金储备、日内次数上限、总持仓上限
* 全流程有中文日志，落盘 `logs/agent.log` 与 `state/agent_state.json`

## 交易规则与标的池（固定，写在系统提示词里）

**标的池**

| 类别 | 标的 | 说明 |
| --- | --- | --- |
| 美股（含 ETF） | `TSM` `AVGO` `SPCX` `ABBV` `GOOG` `QQQ` | 美股休市时自动跳过这些品种 |
| 加密 | `BTC/USD` `BNB/USD` `ETH/USD` `TRX/USD` | 7×24 评估；Alpaca **不支持加密做空** |

**规则（严格执行）**

1. **开仓信号只看 RSI14**：`RSI14 ≤ 48` → 开多；`RSI14 ≥ 52` → 开空（仅股票）；`48 < RSI14 < 52` → 观望。
2. **止盈**：浮盈达到 `+2.0%` → 平仓。**止损**：浮亏达到 `-1.2%` → 平仓。
3. 每个标的独立管理；同一标的同一时间只持**一个方向**，同向不重复开仓
   （**代码级硬约束**：已持多再开多、已持空再开空会被风控直接拒绝 → 观望）；
   持多遇到做空信号先「平仓」，下一轮空仓后再「开空」（持空反之）。
4. 单只标的不重仓：`size_pct` 建议 3~5（硬上限见 `MAX_POSITION_PCT`）。
5. 不满足开仓/平仓条件的品种输出「观望」；只对满足条件的品种给动作。
6. 输出四选一：**开多 / 开空 / 平仓 / 观望** + 简短理由。

> 机械执行说明：
> * 股票开仓自动挂**服务端 bracket**（止损 -1.2% + 止盈 +2.0%），到价即自动成交；
> * 加密只有服务端止损（stop-limit -1.2%）；
> * **每轮循环开始时会先做一次「持仓巡检」**（`FORCE_EXIT_CHECK=true`）：直接用 Alpaca 的持仓浮盈浮亏判断，
>   达到 +2.0% / -1.2% 就**绕过模型强制平仓**，因此加密的止盈同样是机械执行的。
>
> 标的池有 10 个品种，`MAX_OPEN_POSITIONS` 建议 ≥ 你期望的并发持仓数（示例配置取 `10`）。

---

## 1. 目录结构

```
trading agent/
├─ .env                     # 你的密钥与参数（不要提交到 git）
├─ .env.example             # 配置模板
├─ requirements.txt
├─ main.py                  # 入口：主循环 + CLI（--check / --account / --once / --loop ...）
├─ config.py                # 读 .env -> Settings，校验 + 脱敏输出
├─ symbols.py               # 标的规范化（btcusd -> BTC/USD）与资产类别判断
├─ positions.py             # 持仓方向（多/空/无仓）与交易意图（开多/开空/回补/减多…）
├─ logger.py                # 控制台 + 滚动文件日志
├─ data_fetcher.py          # 最新报价 + 历史K线 + 指标(SMA/RSI/波动率/趋势)
├─ llm_agent.py             # Prompt 构造 + OpenRouter 调用 + JSON 解析修复 + mock 模式
├─ risk_manager.py          # 决策 -> 可执行订单计划（含仓位/止损/限额校验）
├─ executor.py              # Alpaca Paper 下单（股票 bracket / 加密市价+保护性止损）
├─ state.py                 # 每日成交计数、决策审计、持仓元信息（JSON 落盘）
├─ logs/                    # 运行日志（自动创建）
├─ state/                   # 状态文件（自动创建）
└─ tests/test_offline_pipeline.py   # 离线全链路自测（不联网、不下真单）
```

## 2. 安装

```powershell
cd "d:\test\trading agent"
python -m pip install -r requirements.txt
```

## 3. 配置 `.env`

`.env` 里至少要有：

| 变量 | 说明 |
| --- | --- |
| `ALPACA_API_KEY` / `ALPACA_SECRET_KEY` | Paper 账户密钥（app.alpaca.markets → Paper → API Keys） |
| `ALPACA_PAPER=true` | 必须保持 true；若为 false 会被安全策略拦截 |
| `ALPACA_DATA_FEED=iex` | 免费账户用 `iex`，付费订阅可改 `sip` |
| `OPENROUTER_API_KEY` | OpenRouter 密钥 |
| `OPENROUTER_MODEL` | 模型，可任意切换：`openai/gpt-4o-mini`、`anthropic/claude-3.5-sonnet`、`deepseek/deepseek-chat` 等 |
| `SYMBOLS` | 交易标的，逗号分隔：`TSM,AVGO,SPCX,ABBV,GOOG,QQQ,BTC/USD,BNB/USD,ETH/USD,TRX/USD` |

风控与运行参数（都有默认值）：`MAX_POSITION_PCT`、`RISK_PER_TRADE_PCT`、`STOP_LOSS_PCT`、`TAKE_PROFIT_PCT`、
`MAX_OPEN_POSITIONS`、`MIN_CASH_RESERVE_PCT`、`MAX_TRADES_PER_DAY`、`MIN_ORDER_NOTIONAL`、
`CRYPTO_PROTECTIVE_STOP`、`BAR_TIMEFRAME`、`BAR_LIMIT`、`LOOP_INTERVAL_SECONDS`、`DRY_RUN`、`LOG_LEVEL`。

## 4. 分步测试（建议按顺序）

### 第 0 步：离线自测（不需要密钥，不联网）

```powershell
python tests/test_offline_pipeline.py
```

用假 Alpaca / 假模型跑通 15 组用例（标的解析、多空意图、指标、prompt、JSON 修复、风控、做多 bracket、做空反向 bracket、加密止损单、平多、回补空头、全链路开空、DRY-RUN/中性区间观望、规则信号、中文动作别名、持仓巡检强平）。
输出结尾为 `结果：xx 项通过，0 项失败` 即代表代码链路没问题。

### 第 1 步：连通性自检

```powershell
python main.py --check
```

依次打印：配置（密钥已脱敏）→ 账户权益/现金 → 市场时钟 → 每个标的的行情（价格/RSI/趋势）→ LLM 连通性。

### 第 2 步：看账户（只读，不下单）

```powershell
python main.py --account
```

### 第 3 步：全链路彩排（不联网调模型、不下单）

```powershell
python main.py --mock-llm --dry-run
```

用内置规则（均线+RSI）代替 LLM，仍然走"行情 → 风控 → 订单计划"全流程，但**不会提交任何订单**。
这一步能看到类似：

```
风控通过：BUY[开多] GOOG qty=38 参考价=131 金额≈4978.00 止损=129.43 止盈=133.62 仓位=4.98%
[DRY-RUN] 不提交订单，仅展示计划：BUY[开多] GOOG qty=38 ...
```

### 第 4 步：接上真实模型，但不下单

```powershell
python main.py --dry-run --symbols BTC/USD --log-level DEBUG
```

此时会真实调用 OpenRouter（消耗少量额度），`--log-level DEBUG` 可看到完整 prompt 与模型原始输出。

### 第 5 步：真正下单（Paper 账户，仍是模拟资金）

```powershell
python main.py --once
# 或只跑一个标的
python main.py --once --symbols BTC/USD
```

### 第 6 步：常驻运行

```powershell
python main.py --loop --interval 300
```

每 300 秒一轮；`Ctrl+C` 退出。每轮会重新拉行情、重新决策。

## 5. 各模块要点

### data_fetcher

* 股票用 `StockHistoricalDataClient`，加密用 `CryptoHistoricalDataClient`；
* `get_latest_quote()` 取买卖盘与中间价；`get_candles()` 取K线（升序）；
* `get_snapshot()` 额外算出 `SMA10 / SMA30 / RSI14 / 波动率 / 区间高低 / 趋势描述`；
* 股票数据源自动回退：`配置的 feed → IEX → 默认`，避免免费账户 SIP 403 直接失败。

### llm_agent

* Prompt = 行情文本 + 账户 + 持仓方向 + 风控约束，系统提示强制输出 JSON；
* 提示词里会明确"该标的可用动作"（做多/做空/回补/减仓），并按标的类型区分（加密仅做多）；
* 支持 `response_format=json_object`，模型不支持时自动降级为纯文本解析；
* 会去掉 ```json 代码块、截取第一个 JSON 对象；解析失败会**自动要求模型重发一次**；
* 字段容错：`CLOSE→SELL`、`WAIT→HOLD`、`0.05→5%`、`HOLD` 自动清零仓位；
* `--mock-llm` 时用**与提示词一致的固定规则**代替模型（RSI14≤48 开多、≥52 开空、浮盈 +2.0%/浮亏 -1.2% 平仓、
  同方向不重复开仓、反向前先平仓），便于离线测试与省额度。

### risk_manager

1. 单标的市值 ≤ `MAX_POSITION_PCT`%（含已有持仓，**多空对称**）；
2. 单笔风险预算 `|入场价 - 止损价| × 数量` ≤ `RISK_PER_TRADE_PCT`% 权益（按止损距离反推数量）；
3. 保留 `MIN_CASH_RESERVE_PCT`% 现金；金额低于 `MIN_ORDER_NOTIONAL` 直接跳过；
4. 日内成交 ≤ `MAX_TRADES_PER_DAY`，持仓数 ≤ `MAX_OPEN_POSITIONS`；
5. 减仓 / 平多 / 回补不受仓位上限约束（那是降风险方向），数量不超过当前持仓量；
6. 方向对称：做多 = 止损在下、止盈在上；**做空 = 止损在上、止盈在下**；
7. 加密标的开空会被直接拒绝（Alpaca 限制）；
8. 股票取整为整数股、加密保留 6 位小数（向下取整）。

### executor

* 按"持仓方向 + 动作"分发：开多 / 加多 / 开空 / 加空 / 减多 / 平多 / 回补；
* 股票开多：`MarketOrderRequest(order_class=BRACKET, stop_loss=..., take_profit=...)`，服务端同时挂止损与止盈；
* 股票开空：同样是 bracket，但方向相反（`side=SELL`、止损价在上、止盈价在下）；
* 两种情况若被拒（如账户未开通做空、bracket 不支持）都会自动降级为裸市价单并打警告；
* 加密开多：市价单（GTC）+ 一笔 `stop-limit` 保护性止损（`CRYPTO_PROTECTIVE_STOP=true` 时），
  因为 Alpaca 的加密订单不支持 bracket/OCO；加密**不做空**（直接拒绝）；
* 减多/平多：先撤销该标的全部挂单（避免保护单占用数量），整仓平掉调 `close_position`，否则市价卖出；
* 回补空头：先撤挂单，整仓平掉同样用 `close_position`（Alpaca 会自动买回），部分回补用市价 BUY；
* `--dry-run` 只打印计划，绝不提交。

### 做空（Short）说明

| 场景 | 动作 | 结果 |
| --- | --- | --- |
| 股票、无持仓 | `SELL` | 开空（bracket：止损 +1.2%、止盈 -2.0%） |
| 股票、持空 | `SELL` | 加空（同样带反向保护单） |
| 股票、持空 | `BUY` | 回补；`size_pct=100` 时整仓买平 |
| 加密、无持仓 | `SELL` | **拒绝**（Alpaca 不支持加密做空） |
| 加密、持多 | `SELL` | 正常减仓/平多 |

注意事项：

* 做空需要账户具备**保证金/做空权限**（Paper 账户默认通常可用；若下单报错，日志会写明原因并返回失败）。
* 做空与做多共用 `MAX_POSITION_PCT` 份额度，风险预算按 `止损距离 × 数量` 计（止损在上方，即价格上涨的风险）。
* 空头止损/止盈由服务端 bracket 托管；部分回补不会重挂保护单，剩余空头沿用原有止损单。

### 持仓巡检（强制止盈/止损）

每轮 `run_cycle()` 的执行顺序：**① 拉账户与持仓 → ② 持仓巡检（强制平仓）→ ③ 逐标的 LLM 决策 → ④ 风控 → ⑤ 下单**。

* 巡检用 `positions.pnl_pct()` 算浮盈浮亏（多空方向相反），达到 `TAKE_PROFIT_PCT` / `STOP_LOSS_PCT`
  即生成 `intent=CLOSE_LONG / CLOSE_SHORT` 的强制平仓计划，**完全不经过 LLM**；
* 被强平的标的当轮直接跳过（避免"刚止损就立刻反手"）；
* 美股休市时跳过股票持仓（此时服务端 bracket 仍在托管保护）；加密 7×24 巡检；
* 开关 `FORCE_EXIT_CHECK`；强平同样计入 `MAX_TRADES_PER_DAY`。

### state / logger

* `state/agent_state.json` 记录当日成交次数（跨日自动归零）、最近 50 条决策与执行结果、持仓元信息；
* `logs/agent.log` 滚动日志（5MB × 3），控制台同样输出。

## 6. 常见问题

| 现象 | 处理 |
| --- | --- |
| `配置校验失败：缺少 ALPACA_API_KEY` | `.env` 没填或键名不对；参考 `.env.example` |
| 行情报 403 / `subscription does not permit querying recent SIP data` | 免费账户把 `ALPACA_DATA_FEED` 设为 `iex`（代码也会自动回退） |
| 股票没下单，日志写"美股休市" | 正常行为；要盘外交易设 `ALLOW_STOCK_AFTER_HOURS=true`（盘外只能用 LMT/EXT 类订单，风险自知） |
| 日志写"无持仓可卖（本 Agent 不支持做空）" | 加密标的的正常行为（Alpaca 不允许加密做空）；股票无持仓时 `SELL` 现在是**开空** |
| 做空报错（`shorts are not permitted` / `insufficient qty`） | 账户缺少做空或保证金权限、可借券不足；可在 Alpaca 控制台确认账户类型 |
| `未安装 openai 库` / `未安装 alpaca-py` | `python -m pip install -r requirements.txt` |
| LLM 返回 401/402 | OpenRouter 密钥无效或额度不足 |
| 下单报 `insufficient buying power` | 降低 `MAX_POSITION_PCT` 或调大 `MIN_CASH_RESERVE_PCT` |
| 明明给了 BUY 但没成交 | 看日志里的风控拒绝原因（次数上限、持仓上限、金额太小、现金储备不足） |
| Windows 控制台中文乱码 | 用 Windows Terminal / `chcp 65001`；文件日志始终是 UTF-8 |

## 7. 已知限制与风险提示

* **仅模拟盘**：`ALPACA_PAPER=false` 会被拦截，需要显式 `ALLOW_LIVE_TRADING=true` 才能跑实盘；请勿轻易打开。
* **做空风险**：空头理论亏损无上限，请确保服务端 bracket 止损生效（或手动管理）；部分回补后剩余空头仍沿用原止损单。
* 加密保护性止损是"另下一笔 stop-limit 单"，跳空/深度不足时可能不能成交；股票 bracket 为服务端托管，更可靠。
* 未实现：盘中止损巡检、持仓分批建仓、滑点/手续费建模、回测、多账户、Webhook 推送。
* LLM 决策仅供实验，不构成投资建议；请自行控制仓位与风险。
