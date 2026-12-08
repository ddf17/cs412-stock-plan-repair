# 正式历史案例（generator v1）

`episodes.jsonl` 是正式数据，`pilot_episodes.jsonl` 是单独的开发数据。`artifacts/toy/` 仍然只用于串接，不能混入这批数据或报告数字。

## 数量与固定划分

| 部分 | 案例 | 基础任务 | 观察周 |
| --- | ---: | ---: | --- |
| train | 180 | 45 | 2011-01-14 至 2011-04-15，14 周 |
| validation | 60 | 15 | 2011-04-21 至 2011-05-20，5 周 |
| test | 60 | 15 | 2011-05-27 至 2011-06-24，5 周 |
| **正式合计** | **300** | **75** | **24 周** |
| pilot（另计） | 40 | 10 | 前 5 个训练周，独立 ID 与生成 seed |

正式 seed 为 0、1、2，各生成 25 个基础任务、100 个案例。每个 seed 覆盖全部 24 个可用周，再增加一个早期训练周的基础任务。同一基础任务的四个变体共用 universe、原计划、初始账户、前后价格及 split。`splits.csv` 每个 episode 一行，与 Episode 内的 split 完全相同；以文件中的划分为准，不重新随机划分。

初始计划全部通过更新前 validator。更新后仍有效的案例保留，由现有标注器记为 `no_action`；**300 不是 300 个失效案例**。不按标签平衡、不丢弃有效计划、不根据 solver 输出或测试集表现重新生成。原计划有效性及违规数量见 `validation_report.json`，正式修复标签由 Shu 的标注程序产生。

## 数据来源与观察时点

- Michael Brown (2013), **Dow Jones Index**, UCI Machine Learning Repository，DOI：[10.24432/C5788V](https://doi.org/10.24432/C5788V)。[数据说明及下载](https://archive.ics.uci.edu/dataset/312/dow%2Bjones%2Bindex)。原始数据按 UCI 标注的 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用，原始作者享有相应权利。
- `source/dow_jones_index.data` 是原始、未修改文件，750 条记录、30 只股票、25 个观察日期。SHA256：`24b8f83168153d9cd0bc6121d3979bd8c70fb7b58a94b920194135cbe003090b`。
- 生成器**只读取 `stock`、`date`、`close`**。原文件保留上游所有列，但不读取或复制 `next_weeks_*`、下一周收益、分红预测等字段。
- 在前一观察周收盘后，用当时价格和账户生成计划；在当前周收盘后，以已知的新快照检查计划。`date` 是当前观察日期，`meta.prices_before_date` / `orders_created_at` 是紧邻的前一观察日期。首周只提供 lag，不作为案例日期。
- `prices` 为当前周真实收盘价；`meta.prices_before` 为前一周真实收盘价，覆盖全部 10 只股票，可以直接计算现有两个市场特征。
- 这是一项**离线快照修复模拟**。历史价格是真实观测，账户、可用性、现金变化和成交是明确生成的控制变量；不把收盘价视为真实可执行成交，不声称复现真实交易中断或投资收益。成交量暂未进入现有特征接口。

## 生成规则（在标注前固定）

1. 初始组合价值为 USD 100,000。随机选择 10 只允许交易的股票，其中 5 只属于原计划；3 只具有初始持仓，每只占初始价值的 3%–30%，余款为现金。原计划以整数股将 5 只股票调整至等权，总目标投资比例为 93%–97%，因此可同时包含买单和卖单。按当前统一费率、35% 上限与 90% 投资下限验证更新前计划。
2. **price**：只更新为当前周历史价格，账户不变。
3. **cash**：在相同历史价格更新之外，提取初始可用现金的 8%–40%。比例由固定 seed 决定，不代表历史真实提取行为。
4. **unavailable**：使用固定循环 `(1, 2, 3, 4, 10)`；循环下标为 `(观察周下标 + seed) % 5`。1–4 只时从原计划股票中抽取；10 只时全部暂停交易。部分初始持仓保持锁定。
5. **partial_exec**：从原计划选取 1–3 笔，成交其股数的 20%–80%（整数向下取整）。先卖后买，买单按可用现金及手续费限制。成交价为前周收盘价加上模拟的 0%–12% 不利滑点，精确到分；这是已观察到的模拟成交，不是未来价格。每笔手续费为成交额的 0.1%，向上取整到分。`orders` 保留完整原订单；`executed` 为同号、未超过原订单的成交部分；`holdings` / `cash` 已反映成交。元数据保留逐笔成交账和初始账户，可独立核对。

**无解控制：** 正式数据中有 15 个预先安排的全暂停案例（train 9 / validation 3 / test 3），元数据 `negative_control=true`。这些是边界控制，并不代表真实市场中发生过全暂停。分析时应单列其数量，建议同时给出排除这些控制案例的结果；不能用它们的表现声称对自然无解事件的泛化能力。其他标签仍取决于实际运行结果，超时不等于已证明无解。

price / partial_exec 更新可能不破坏原计划，保留这种自然结果，不为了让所有变体失效而增加未说明的扰动。复合扰动泛化集另行生成，本批不包含 `generalization`。

## 重现与检查

从仓库根目录运行，使用项目 Python 环境：

```bash
python -m planrepair.generate
python -m pytest -q
python -m planrepair.features --episodes data/episodes.jsonl --splits data/splits.csv --out artifacts/formal/features.csv
```

生成器读取已提交的 source 文件，无需联网，固定 seeds 和整数分记账；重跑会产生相同字节的两个 JSONL、CSV、manifest 和验证报告。默认写入 `data/`；独立核对时可用 `--out /tmp/formal-reproduction`。

`generation_manifest.json` 记录数据来源、实际使用列、全部范围与规则、脚本 SHA256 和产物 SHA256。`validation_report.json` 包含数量、周划分、原计划有效性、违规类型与控制数量。生成过程检查 Episode round-trip、ID、任务分组、价格来源、可用性、整数股、分单位、逐笔手续费、现金及持仓账、更新前计划有效性。测试额外检查未来字段隔离和下游 split/feature 接口。

`handoff_check.json` 是在原有工具代码上实跑得到的接口检查记录，包含包版本、产物校验值、特征完整性和标注计数。本次每工具 1 秒的检查得到：R1 76 / R2 34 / R3 16 / no_success 15 / no_action 159，10 个特征均无缺值，423 条工具输出没有错误或超时。它不是分类器或策略实验结果，未训练模型，也未按验证或测试表现调整生成规则；正式模型与性能评估仍由对应负责人运行。

先用 pilot 确认工具时限。组内固定时限后，Shu 可直接运行：

```bash
python -m planrepair.label --episodes data/pilot_episodes.jsonl --out results/pilot --time-limit 1.0
python -m planrepair.label --episodes data/episodes.jsonl --out results --time-limit 1.0
```

这里的 `1.0` 是**每个工具的标注时限**；策略评估的 episode 总预算需要另行计时。若采用其他时限，应整批重新标注并记录该值。正式模型训练仍使用原来的 `planrepair.experiment` 入口，不要加 `--toy`。
