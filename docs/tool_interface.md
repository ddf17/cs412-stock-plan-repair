# 修复工具与 validator 接口（Shu Chen 维护）

本文件约定 `episodes.jsonl`（Dadi 生成）、修复工具和 validator（Shu）、标签文件（Sanhorn 使用）之间的格式。改字段前请先在组里说一声。

## 1. `episodes.jsonl`：每行一个案例

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `episode_id` | str | 案例唯一 ID |
| `base_task_id` | str | 基础任务 ID，同一基础任务的全部变体放在同一个 split |
| `date` | str | 观察周，`YYYY-MM-DD` |
| `seed` | int | 生成用的 seed |
| `update_type` | str | `price` / `cash` / `unavailable` / `partial_exec`，复合扰动用自定义名称 |
| `universe` | list[str] | 允许交易的 10 只股票，R3 在这 10 只里重新规划 |
| `plan_tickers` | list[str] | 原计划的 5 只股票，R1/R2 只动这 5 只 |
| `prices` | {ticker: float} | **更新后**的价格，单位美元，精确到分；所有持仓和 universe 中的股票都要有价格 |
| `cash` | float | 更新后、扣除已执行部分之后的当前现金 |
| `holdings` | {ticker: int} | 当前持股，**已包含**已执行的成交 |
| `orders` | {ticker: int} | **原计划的完整订单**，带符号（+买 / −卖），包含已执行部分 |
| `executed` | {ticker: int} | 原订单中已经成交的部分（与订单同号），可选 |
| `unavailable` | list[str] | 本周不能交易的股票，可选 |
| `split` | str | `train` / `validation` / `test` / `pilot` / `generalization` |
| 其他字段 | — | 会放进 `meta`，工具不读取 |

**不要**把下一周的价格或收益写进案例。

## 2. 计划格式与约束

一个计划就是一个 dict `{ticker: 带符号的股数}`，表示**本周的完整订单（已执行部分也算在内）**，没写到的股票视为 0。剩余交易 = 新订单 − executed。

V0 = cash + Σ holdings × 更新价，在修复前算一次，三个工具共用。金额统一用整数分计算。

| 违规代码 | 规则 |
| --- | --- |
| `NON_INTEGER` | 股数必须是整数 |
| `MISSING_PRICE` | 持仓或交易的股票缺少价格 |
| `EXECUTED_CHANGED` | 已执行部分不能减少，也不能反向 |
| `OUTSIDE_UNIVERSE` | 不能交易 universe 以外的股票 |
| `UNAVAILABLE_TRADE` | 不可用的股票剩余交易必须为 0 |
| `NEGATIVE_HOLDING` | 最终持股 ≥ 0 |
| `NEGATIVE_CASH` | 最终现金 ≥ 0；每笔剩余订单收 0.1% 手续费，按笔向上取整到分 |
| `CONCENTRATION` | 每只股票最终市值 ≤ 35% × V0 |
| `UNDER_INVESTED` | 股票总市值 ≥ 90% × V0 |

```python
from planrepair.validator import validate, order_change
res = validate(ep, plan)    # res.valid, res.codes, res.violations (带 amount), res.final_cash, ...
change, n = order_change(ep, plan)   # Σ|新−原|×价格 / V0，以及改动过的股票数
```

原计划直接用 `validate(ep, ep.orders)` 检查。它返回的违规代码和数值（`amount`）可以作为 Sanhorn 的约束违规特征，因为它们只依赖修复前的信息。

## 3. 工具

```python
from planrepair.tools import TOOLS          # {"R1": ..., "R2": ..., "R3": ...}
out = TOOLS["R3"](ep, time_limit=1.0)       # RepairOutput(tool, status, orders, message, info)
```

- `status`：`ok`（给出了候选计划）、`infeasible`（已证明无解）、`timeout`、`error`。
- `ok` 不代表修复成功，是否成功**只看 validator**。
- **R1**：丢掉不可用股票的剩余订单，所有剩余买单乘同一个系数 s（从 1.00 往下按 0.01 搜索），卖单不变。只往下缩，是"现金不够"时的便宜修法。
- **R2**：只在原 5 只股票里贪心调整：先把每只股票裁到合法范围，现金不够就砍最大的买单，投资不足就补买离 35% 上限最远的股票。
- **R3**：用 CP-SAT 在 10 只股票里求解，最小化 Σ 价格 × |剩余交易 − 原剩余订单|。单线程，seed 固定为 0。求解器只用时限的 90%，在时限内找到有效解就算成功，不要求证明最优。

## 4. 标注输出

```powershell
python -m planrepair.label --episodes data/episodes.jsonl --out results/ --time-limit 1.0
python -m planrepair.report plot --labels results/labels.csv --out results/label_distribution.png
python -m planrepair.report example --episodes data/episodes.jsonl --outcomes results/tool_outcomes.csv
```

- `labels.csv`：每个案例一行，包含 `label` ∈ {R1, R2, R3, no_success, no_action}、`original_valid`、`original_violations`、`any_timeout`、`timeout_tools`、`success_tools`、`cascade_time_s`、`cascade_calls`。
- `tool_outcomes.csv`：每个（案例, 工具）一行，包含 `success`、`failure_reason`（违规代码 / TIMEOUT / INFEASIBLE / ERROR）、`tool_time_s`、`validate_time_s`、`total_time_s`、`order_change`、`solver_status`、`orders_json`。
- 两个文件都带 `episode_id, base_task_id, date, seed, update_type, split`，用来和其他文件关联。
- **标签、`success_tools`、`order_change`、`orders_json` 以及所有工具结果都不能当作分类特征。**
- 超时单独记录，`no_success` 加上 `any_timeout=True` 不等于已证明无解。

## 5. 暂未测试的部分

- 目前只在 `planrepair/toy.py` 生成的随机案例上测过（价格是假的，结果不能写进报告）。
- toy pilot 里没有出现 R3 和 no_success 标签，说明扰动不够强。正式生成器需要能产生更强的扰动，例如 2–3 只计划股票不可用、较大的价格冲击，标签才会多样。
