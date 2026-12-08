# CS 412 Group 4 — Stock-Trading Plan Repair

简化实验计划，供组员协作使用。目标是回答：**失效交易计划的特征，能否帮助我们选出更有效、更省时间的修复方法？**

**正式历史案例与固定划分已交付，模型结果仍为 toy。** 此 checkout 已有 Shu 的三个修复工具与 validator，以及 Sanhorn 的特征、分类实验和可加载 toy 模型。[data/README.md](data/README.md) 说明新生成的 300 个正式案例、40 个独立 pilot、数据来源和复现方法。正式修复标签与训练结果仍需按新数据运行；不要把 toy 模型当作正式模型。

## 1. 先跑 40 个案例的 pilot

- 使用 [UCI Dow Jones Index](https://doi.org/10.24432/C5788V) 的历史周价格和成交量；账户、持仓和扰动由模拟器生成，不使用下一周价格或收益作为输入。
- 实现三个工具：**R1** 缩放原订单；**R2** 在原 5 只股票内贪心重分配；**R3** 用 CP-SAT 在允许的 10 只股票内重新规划，尽量减少订单改动。
- 单独实现 validator：检查整数股数、现金和持仓非负、已执行部分保持不变、股票可用性、单股最多占组合价值 35%、投资比例至少 90%，计入 0.1% 手续费并向上取整到分。各工具使用同一套约束和修复前固定的组合价值。
- 每个案例依次检查所有工具，标签取第一个通过验证的工具：`R1 / R2 / R3 / no_success`。超时单独记录，不能当作已证明无解。
- 检查各类标签是否有足够样本、修复是否有效、耗时是否可接受，再确定正式生成参数和工具时限。

**产出：** pilot 案例、标签分布、工具耗时、失败原因和一个具体修复示例。

## 2. 构建约 300 个正式案例

- 正式数据**总计约 300 个案例（episode）**：3 个 seed，每个 seed 约 **25 个基础任务 × 4 种更新 = 100 个案例**。这里的 300 指三个 seed 合计的案例数。
- 40 个 pilot 案例另计，只用早期周的数据做开发，不进入最终测试。泛化测试另生成少量复合扰动案例，单独报告样本数。
- 四种更新：价格变化、现金减少、股票不可用、部分订单已执行。初始有效的计划直接走 no-action；分类与修复选择实验使用失效计划。
- 按不同观察周的时间顺序做 **60% / 20% / 20% 的 train / validation / test** 划分；同一基础任务及全部变体必须在同一部分。
- 保存案例、特征、全部工具输出、验证结果、标签、耗时、seed 和划分，方便复现。

**产出：** 数据概况表、各周案例数、标签及违规类型分布。

## 3. 比较分类器和特征

| 比较内容 | 实验设置 |
| --- | --- |
| 分类器 | Decision Tree、Gaussian Naive Bayes、kNN、Random Forest，先使用全部特征 |
| 特征组 | 市场变化、约束违规、原计划信息；对验证集选出的模型比较单组、全部，以及逐组移除 |
| 指标 | Macro-F1、每类 precision/recall、混淆矩阵；多数类预测作为分类基线 |

训练集内做 3 折 expanding-window 调参：树深度 `{3,5,8}`，kNN 的 k 为 `{3,5,9}`，随机森林 100 棵树、深度 `{5,10,None}`；Naive Bayes 使用默认平滑。填补和标准化只在当前训练折拟合。验证集选最终模型；测试集只做最终评估。

**产出：** 模型对比表、特征消融图、决策树规则和代表性错例。修复结果、标签和求解器答案不能作为预测特征。

## 4. 比较实际修复效果（核心实验）

在相同案例和计算预算下比较：

1. 不修复。
2. 固定选择训练集多数类对应的工具。
3. 固定顺序 `R1 → R2 → R3`。
4. 直接使用 `R3`。
5. 简单规则：只有现金违规时选 `R1`，否则选 `R3`。
6. 分类器选择修复工具。

除“不修复”对照外，工具失败后按固定顺序尝试尚未调用的工具，不重复调用；预测 `no_success` 时先用 `R3` 验证。所有尝试都计入同一预算。

- 记录 **有效修复率、订单修改幅度、调用次数、端到端耗时**。修改幅度为按更新价格计价的订单绝对改动总额，除以修复前组合价值。
- 耗时包括特征计算、模型预测、工具执行、验证和失败重试；离线标注可以跑全部工具，在线比较必须按实际策略计费。
- 暂定上限 **1 秒 / 3 次调用**，pilot 后固定；预先确定多个时间预算，画“修复率 vs 时间预算”曲线。
- 使用相同硬件和线程设置，对同一组案例做配对比较；不确定性按周分组估计。

**产出：** 策略对比表和预算曲线，回答“学习选择是否比简单规则或直接求解更划算”。分类准确率和实际修复收益要分开讨论。

## 5. 泛化测试与报告

- 预先留出一种复合扰动，例如“现金减少 + 股票不可用”，训练时完全不出现；在后续测试周比较学习方法、规则和直接 R3。
- 分析典型成功、失败和超时案例。历史周数有限，合成案例数量不等于独立市场样本数；结论限于当前模拟修复任务。
- 即使简单规则或直接 R3 更好，也如实报告。股票盈利预测和大模型比较不属于核心实验。

## 6. 三个人各自负责什么（暂定）

所有模型和策略共用同一套约 300 个正式案例、周划分和 seed。以下按模块分工，组内可互换负责人。

| 负责人 | 要实现 / 跑的内容 | 交付给下一位的结果 |
| --- | --- | --- |
| **Dadi Feng** | 清洗历史数据，生成 40 个 pilot 和约 300 个正式案例，固定时间划分；接入最终分类器，跑六种修复策略、预算曲线和未见复合扰动测试 | `episodes.jsonl`、`splits.csv`、数据概况表、策略对比表、预算曲线、泛化测试表；汇总报告 |
| **Shu Chen** | 实现 R1 / R2 / R3 和独立 validator；先验证 pilot，再对所有正式案例跑三种工具，生成首次成功标签；记录失败、超时和耗时 | `tool_outcomes.csv`、标签分布图、一个完整修复示例；固定工具接口和时限 |
| **Sanhorn Chen** | 提取市场 / 约束 / 计划特征；跑四种分类器和多数类基线；调参后选择模型，再跑单组特征与逐组移除实验 | `features.csv`、预测模型与预处理流程、分类对比表、混淆矩阵、消融图和典型错例 |

**执行顺序：** Dadi + Shu 先打通 pilot，并检查标签是否多样 → 固定生成规则、划分和工具时限 → Dadi 生成正式案例、Shu 标注 → Sanhorn 完成模型和消融 → Dadi 完成策略比较与泛化测试。三人分别完成各自模块的图表、案例分析和报告文字，Dadi 汇总，全员检查。

约定：用 `episode_id`、`base_task_id`、`date`、`seed` 关联各文件。模型选择和预算确定后，统一运行最终测试并保存输出；后续写报告复用这些结果。泛化测试使用相同生成器、validator 和冻结模型，复合扰动不进入训练。

## 最终交付清单

- [ ] 40-case pilot、模拟器与独立 validator
- [ ] 约 300 个正式案例、标签与固定划分（3 个 seed 合计）
- [ ] 分类器比较与特征消融
- [ ] 修复策略比较与预算曲线
- [ ] 未见复合扰动测试和案例分析
- [ ] 可复现代码、参数、运行命令与结果文件
- [ ] Final report：12 月 9 日截止；正文最多 6 页，至少 11pt、1 英寸页边距，参考文献另计。关键方法和结果放正文，附录只放补充材料。

<a id="classifier-handoff"></a>

## 分類器串接與重跑

**正式输入已就绪：** `data/episodes.jsonl`（300 行）、`data/splits.csv`（180/60/60 案例，14/5/5 周），包含 `meta.prices_before`。运行 `python -m planrepair.generate` 可离线重现。pilot 单列为 `data/pilot_episodes.jsonl`。完整规则、15 个明确标记的无解控制案例和验证记录见 [正式数据说明](data/README.md)。下面 toy 产物的性质不变。

**`artifacts/toy/` 全部是串接用的 toy 產物。** 這批資料來自 `planrepair.toy`，共 48 個 base task、192 個 episode、24 個觀察週。86 個原計畫有效，排除後有 54 個 R1、52 個 R2，R3 與 no_success 的樣本數均為 0。toy 的 train / validation / test 分別為 14 / 5 / 5 週、61 / 22 / 23 個失效案例。正式報告數字仍待組內資料到齊。

在 repo 根目錄使用 Python 3.11 建立環境。隨附 toy 模型的實跑環境是 Python 3.11.15，下列安裝指令會還原對應套件版本。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c artifacts/toy/requirements.lock.txt
python -m pytest -q
```

### Dadi 的最小 Python 範例

以下範例已在儲存模型後、另一個 Python 行程中執行，輸出 `R1`。

```python
from planrepair.classifier import load_classifier
from planrepair.episode import iter_episodes

model = load_classifier("artifacts/toy/classifier/classifier.joblib")
ep = next(e for e in iter_episodes("artifacts/toy/episodes.jsonl")
          if e.episode_id == "toy-s0-b019-cash")
print(model.predict(ep))
```

在策略實驗開始時載入一次正式模型。對每個已判定失效的原始 Episode，計時範圍直接包住 `model.predict(ep)`。回傳值是 `R1`、`R2`、`R3` 或 `no_success` 字串，Dadi 可接著套用第 4 節的工具及 fallback 規則。

### 從頭重跑 toy 驗證

```bash
python -m planrepair.toy --n-base 48 --seed 0 --out artifacts/toy/episodes.jsonl
python -m planrepair.label --episodes artifacts/toy/episodes.jsonl --out artifacts/toy --time-limit 1.0
python -m planrepair.features --episodes artifacts/toy/episodes.jsonl --out artifacts/toy/features.csv
python -m planrepair.experiment --toy --features artifacts/toy/features.csv --labels artifacts/toy/labels.csv --out artifacts/toy/classifier
```

最後一個指令依序完成調參、validation 選擇、模型儲存和載入，最後評估 test。主比較依序為多數類、Decision Tree、Gaussian NB、kNN、Random Forest。市場單組在這批 toy 資料中為 N/A，因為每個案例只有更新後價格。其餘八個特徵可計算。各欄公式、單位、資料對齊、缺值與同分處理方式，以及所有輸出檔索引見 [分類實驗說明](docs/classifier.md)。

### 收到正式資料後

Dadi 提供 `data/episodes.jsonl` 與固定 split，Shu 提供相同案例的 `results/labels.csv` 及標註時限。若 split 已在 Episode 內，特徵指令可省略 `--splits data/splits.csv`。如需價格變動特徵，支援的額外欄位是 `meta.prices_before`，內容為當時已知的各原計畫股票更新前價格。

```bash
python -m planrepair.features --episodes data/episodes.jsonl --splits data/splits.csv --out artifacts/formal/features.csv
python -m planrepair.experiment --features artifacts/formal/features.csv --labels results/labels.csv --out artifacts/formal/classifier
```

若僅缺 labels 且組內已固定標註時限，可先將 `TIME_LIMIT_S` 設為 Shu 確認的秒數，再執行下列指令。toy 所用的 1 秒是本次驗證參數。

```bash
python -m planrepair.label --episodes data/episodes.jsonl --out results --time-limit "${TIME_LIMIT_S:?set the agreed labeling limit in seconds}"
```

正式模型路徑為 `artifacts/formal/classifier/classifier.joblib`。同目錄的 `results.md` 會產生供 final report 使用的英文 Results。

