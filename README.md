# CS 412 Group 4 — Stock-Trading Plan Repair

简化实验计划，供组员协作使用。目标是回答：**失效交易计划的特征，能否帮助我们选出更有效、更省时间的修复方法？**

**正式分類、六種策略與複合擾動實驗均已完成。** 1 秒預算下，分類器與固定順序都修好正式測試的 24/27 個失效案例，兩者平均耗時分別為 1.57 與 0.64 毫秒。實驗方法、預算曲線和案例分析見[英文 final report](output/pdf/final_report.pdf)。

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

- [x] 40-case pilot、模拟器与独立 validator
- [x] 约 300 个正式案例、标签与固定划分（3 个 seed 合计）
- [x] 分类器比较与特征消融
- [x] 修复策略比较与预算曲线
- [x] 未见复合扰动测试和案例分析
- [x] 可复现代码、参数、运行命令与结果文件
- [x] Final report：12 月 9 日截止；正文最多 6 页，至少 11pt、1 英寸页边距，参考文献另计。关键方法和结果放正文，附录只放补充材料。

## 六種策略與未見擾動的實測結果

正式測試包含 60 個原始案例，33 個原計畫有效、直接通過。下表是剩餘 27 個失效案例在 1000 ms、最多三次呼叫下的結果。每個案例和預算獨立跑三次。三次均修好相同的 24 個案例，另外三個是十檔股票全數不可交易的控制案例。

| 策略 | 修復數 / 27 | 平均工具次數 | 平均端到端 ms |
| --- | ---: | ---: | ---: |
| 不修復 | 0 | 0.00 | 0.01 |
| 訓練多數類優先（R1） | 24 | 1.70 | 0.62 |
| 固定順序 R1 → R2 → R3 | 24 | 1.70 | 0.64 |
| R3 優先 | 24 | 1.22 | 81.68 |
| 只在純現金違規時選 R1 的規則 | 24 | 1.22 | 3.21 |
| 凍結分類器 | 24 | 1.22 | 1.57 |

同樣五個測試週另生成 30 個「現金減少＋股票不可交易」案例，使用獨立 base 與 seed 101–106。凍結模型預測首選工具的四類 Macro-F1 從 0.950 降到 0.164。允許 fallback 後，所有主動修復策略均修好 24/30，六個全暫停控制案例均未修復。完整表含分組信賴區間、呼叫數、平均與 P95 耗時、成功修復的訂單修改幅度。[策略對比表](artifacts/policy/summary.csv) · [預算曲線](artifacts/policy/budget_curve.png) · [按週配對差異](artifacts/policy/paired_differences.csv) · [排除控制案例](artifacts/policy/without_controls.csv)

### 重現與核對

在下方 Python 環境安裝步驟完成後，於 repo 根目錄執行。以下路徑將重跑產物寫入獨立目錄，原始測量保存在 `artifacts/policy/`。

```bash
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python -m planrepair.policy_experiment --out /tmp/stock-policy-rerun
python -m planrepair.policy_audit --out /tmp/stock-policy-rerun
python -m planrepair.policy_audit --out artifacts/policy
python -m pytest -q
```

- **時限**採用 1、10、100、1000 ms。預先固定三輪、隨機交錯實際執行順序，用獨立 pilot 暖機，各工具只用剩餘預算。原計畫檢查、分類器的特徵計算、推論、工具與驗證皆計入。晚於期限驗證完的有效候選也算失敗，記錄實際耗時。現有同步工具可能在期限後才返回，尤其 R3 的內部求解時間下限是 10 ms。
- **不確定性**用相同的週抽樣配對所有策略，重抽五個觀察週 5000 次，保留一週內的所有案例及三輪。延遲和極短預算的成功率會隨機器負載變動。
- **原始產物**包括 [執行參數與輸入雜湊](artifacts/policy/protocol.json)、[每次策略執行](artifacts/policy/runs.csv)、[逐次工具與候選訂單](artifacts/policy/attempts.jsonl)、[複合案例](artifacts/policy/compound_episodes.jsonl)、[複合案例離線標籤](artifacts/policy/compound_labels.csv)、[凍結分類器的泛化結果](artifacts/policy/selector_shift.csv)。複合案例的離線標註在策略測量之後執行。
- **報告**的 [LaTeX 原始檔](report/final_report.tex) 可從根目錄用 `pdflatex -output-directory=output/pdf report/final_report.tex` 編譯。報告引用本次封存測量。

<a id="classifier-handoff"></a>

## 分類器串接與重跑

Dadi 的 300 個正式案例與 Shu 的 1 秒標籤已對齊。排除 159 個 `no_action` 後，train / validation / test 分別有 85 / 29 / 27 個案例，涵蓋 14 / 5 / 5 個觀察週。Gaussian Naive Bayes 使用全部十個特徵，validation Macro-F1 為 0.918，test Macro-F1 為 0.950（25/27 筆正確）。全體 15 筆 `no_success` 都是生成器預設十檔股票全數不可交易的控制案例。40 個獨立 pilot 供開發使用。英文報告段落與排除控制案例的結果見[分類實驗說明](docs/classifier.md#formal-results)。

在 repo 根目錄使用 Python 3.11 建立環境。正式與 toy 模型使用相同的 Python 3.11.15 環境及套件鎖定檔。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c artifacts/toy/requirements.lock.txt
python -m pytest -q
```

### Dadi 的最小 Python 範例

以下程式已在獨立 Python 行程中執行，輸出 `formal-s0-b000-cash R1`。正式檔的第一筆是已確認失效的現金擾動案例。

```python
from planrepair.classifier import load_classifier
from planrepair.episode import iter_episodes

model = load_classifier("artifacts/formal/classifier/classifier.joblib")
ep = next(iter_episodes("data/episodes.jsonl"))
print(ep.episode_id, model.predict(ep))
```

在策略實驗開始時載入一次正式模型。對每個已判定失效的原始 Episode，計時範圍直接包住 `model.predict(ep)`。回傳值是 `R1`、`R2`、`R3` 或 `no_success` 字串，Dadi 可接著套用第 4 節的工具及 fallback 規則。

### 重現正式實驗

以下指令沿用 `data/splits.csv` 與 `results/labels.csv`。訓練流程按觀察週調參，以 validation 決定模型與特徵，再儲存並載入模型做最終 test。

```bash
python -m planrepair.features --episodes data/episodes.jsonl --splits data/splits.csv --out artifacts/formal/features.csv
python -m planrepair.experiment --features artifacts/formal/features.csv --labels results/labels.csv --out artifacts/formal/classifier
```

正式輸出包括[英文 Results](artifacts/formal/classifier/results.md)、[模型比較表](artifacts/formal/classifier/model_comparison.csv)、[消融圖](artifacts/formal/classifier/ablation.png)、[每類指標](artifacts/formal/classifier/per_class.csv)、[混淆矩陣](artifacts/formal/classifier/confusion_matrices.csv)、[決策樹規則](artifacts/formal/classifier/tree_rules.txt)與[代表錯例](artifacts/formal/classifier/error_examples.csv)。

### 從頭重跑 toy 驗證

`artifacts/toy/` 使用生成器的隨機價格，保留作串接驗證。192 個案例中有 106 個失效案例，涵蓋 R1 與 R2。

```bash
python -m planrepair.toy --n-base 48 --seed 0 --out artifacts/toy/episodes.jsonl
python -m planrepair.label --episodes artifacts/toy/episodes.jsonl --out artifacts/toy --time-limit 1.0
python -m planrepair.features --episodes artifacts/toy/episodes.jsonl --out artifacts/toy/features.csv
python -m planrepair.experiment --toy --features artifacts/toy/features.csv --labels artifacts/toy/labels.csv --out artifacts/toy/classifier
```

最後一個指令依序完成調參、validation 選擇、模型儲存和載入，最後評估 test。主比較依序為多數類、Decision Tree、Gaussian NB、kNN、Random Forest。市場單組在這批 toy 資料中為 N/A，因為每個案例只有更新後價格。其餘八個特徵可計算。各欄公式、單位、資料對齊、缺值與同分處理方式，以及所有輸出檔索引見 [分類實驗說明](docs/classifier.md)。
