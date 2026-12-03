# 实验 3（论文图 2）：参数调优深度对辨证性能与模型排序的影响

论文《中医智能诊断实验方法学规范建议》**图 2「参数调优对常见模型性能的影响」**的完整复现材料。
本目录**自包含**：数据、代码、逐种子结果、逐折预测与生成的图均在此，不依赖目录外任何文件。

## 目录

```
实验3_图2_参数调优深度/
├── README.md
├── requirements.txt            依赖版本（重跑 run_default.py 另需 torch / tabpfn / tabicl / tabdpt）
├── 数据.xlsx                    慢性结肠炎中医证型数据（已清洗，213 例 × 65 特征 + 标签）
├── 代码/
│   ├── common.py               数据加载、模型工厂（15 个模型的默认定义）、指标计算
│   ├── run_default.py          默认超参数 / 免调参：15 模型 × 10 种子（图中「默认超参数」一侧）
│   ├── run_tuning.py           嵌套调优：12 个可调模型 × 10 种子，外层五折估计、内层五折 TPE 搜索（预算 50）
│   └── make_figure.py          由结果生成图 2（连点图 + 名次坡度图；macro_f1 为论文版，micro_f1 为备用版）
├── 结果/
│   ├── 默认_逐种子.csv           150 行：15 模型 × 10 种子（默认超参数），全部指标
│   ├── 调优_逐种子.csv           120 行：12 模型 × 10 种子（嵌套调优，预算 50），全部指标 + 内层最优均值
│   └── 图2_数据_{macro_f1,micro_f1}.csv   作图用汇总（默认 / 调优均值、Δ、配对检验 P、名次）
├── 图/
│   ├── 图2_参数调优深度_macro_f1.png/.pdf   论文图 2（各证型等权的 macro-F1）
│   └── 图2_参数调优深度_micro_f1.png/.pdf   备用版（Micro-F1，单标签多分类下等于 Accuracy）
└── 预测/
    ├── 默认/                    150 个 .npz，(模型, 种子) 的逐折预测
    └── 调优/                    120 个 .npz，另含每个外层折选出的最优超参数（best_params，JSON）
```

## 实验设计

| 项 | 设定 |
|---|---|
| 数据 | 213 例，65 个二值特征，7 个互斥证型（最小类 6 例，8.3∶1 长尾） |
| 划分 | 分层 5 折；10 个随机种子（seed 0–9）；默认与调优两侧共用同一套折，可按种子配对 |
| 默认超参数一侧 | 15 个模型：中医文献常用基线（NaiveBayes、DecisionTree、KNN、SVM）、现代强基线（LogisticRegression、RandomForest、ExtraTrees、AdaBoost、GradientBoosting、XGBoost、LightGBM、CatBoost）、表格基础模型（TabPFN v3、TabICL、TabDPT，免调参）；图 2 只画 12 个可调模型 |
| 嵌套调优一侧 | 12 个可调模型全部做嵌套调优：外层 5 折估计性能，内层 5 折 Optuna TPE 搜索（预算 50，目标 macro-F1），以内层最优配置在外层训练子集重训后于外层测试折评估 |
| 搜索空间 | 文献锚定：跨数量级连续参数对数采样、离散参数覆盖推荐区间并集（各模型空间见 `run_tuning.py` 的 `space()`） |
| 指标 | 论文图用 macro-F1（各证型等权）；备用图用 Micro-F1（单标签多分类下等于 Accuracy） |
| 显著性 | 10 种子配对 t 检验，P<0.05；图中蓝 = 显著提升，朱红 = 显著下降，灰 = 无显著差异 |

关于预算：预算 50 对应论文所说「参数调优不充分」的情形（论文推荐每个候选模型不少于 200 次评估）。
可与实验 1 对照：实验 1 以预算 200、相同的划分与搜索空间对 SVM、RandomForest、LightGBM 做了嵌套调优，
macro-F1 为 0.597 / 0.583 / 0.564；本实验预算 50 时为 0.588 / 0.569 / 0.564。

## 运行

```bash
pip install -r requirements.txt
cd 代码
python run_default.py        # 约 10 分钟（含 3 个基础模型；GPU 可选）→ 结果/默认_逐种子.csv + 预测/默认/
python run_tuning.py         # 600 个独立任务（模型 × 种子 × 外层折），E_WORKERS 控制进程数；
                             # 32 核约 75 分钟 → 结果/调优_逐种子.csv + 预测/调优/
python make_figure.py        # → 图/图2_参数调优深度_* + 结果/图2_数据_*.csv
```

- 表格基础模型权重：设置环境变量 `TCM_WEIGHTS` 指向权重目录（结构见仓库 README），或不设置由库自动下载（需联网）。
- `run_tuning.py` 的并行粒度为外层折，每个折内的 TPE 采样器种子固定，故进程数不影响结果。
- 只想重新出图而不重跑实验：直接运行 `make_figure.py`（读取 `结果/` 内的两个逐种子 CSV）。

## 主要结果（macro-F1，10 种子均值；默认 → 嵌套调优）

| 模型 | 默认 | 调优 | Δ | P（配对 t） |
|---|---|---|---|---|
| XGBoost | 0.541 | 0.591 | +0.050 | <0.001 |
| SVM | 0.496 | 0.588 | +0.093 | <0.001 |
| ExtraTrees | 0.604 | 0.584 | −0.020 | 0.093 |
| LogisticRegression | 0.596 | 0.584 | −0.012 | 0.18 |
| GradientBoosting | 0.588 | 0.581 | −0.007 | 0.62 |
| CatBoost | 0.603 | 0.569 | −0.033 | 0.002 |
| RandomForest | 0.590 | 0.569 | −0.021 | 0.005 |
| LightGBM | 0.543 | 0.564 | +0.021 | 0.034 |
| NaiveBayes | 0.492 | 0.540 | +0.049 | <0.001 |
| AdaBoost | 0.416 | 0.533 | +0.117 | <0.001 |
| KNN | 0.401 | 0.467 | +0.066 | <0.001 |
| DecisionTree | 0.469 | 0.437 | −0.033 | 0.10 |

- 是否经过嵌套调优，同一模型的 macro-F1 相差 0.007～0.117（0.7～11.7 个百分点）。
- 6 个模型显著提升、2 个显著下降（RandomForest、CatBoost）；DecisionTree、ExtraTrees、LogisticRegression 与
  GradientBoosting 亦有下降，但未达显著。调优后前三名由 ExtraTrees > CatBoost > LogisticRegression 变为 XGBoost > SVM > ExtraTrees。
- 调优收益并不保证为正。论文认为，RandomForest 等模型调优后低于默认超参数，可能是因为参数空间广阔、
  较小的搜索预算难以收敛到最优区域；小样本下内层校验的选择噪声（内层训练子集仅约 136 例）也可能有贡献。
- 默认超参数一侧 15 个模型的 macro-F1 排序：TabICL 0.622 > ExtraTrees 0.604 > CatBoost 0.603 > TabPFN v3 0.597 >
  LogisticRegression 0.596 > RandomForest 0.590 > GradientBoosting 0.588 > TabDPT 0.572 > LightGBM 0.543 > XGBoost 0.541 >
  SVM 0.496 > NaiveBayes 0.492 > DecisionTree 0.469 > AdaBoost 0.416 > KNN 0.401；调优后最高的 XGBoost（0.591）仍低于免调参的 TabICL。
- 备用的 Micro-F1 版方向一致：6 个模型显著提升、2 个无显著变化、4 个显著下降
  （DecisionTree、RandomForest、CatBoost、ExtraTrees），数据见 `结果/图2_数据_micro_f1.csv`。

## 离线重算（无需重跑）

```python
import sys; sys.path.insert(0, '代码')
import run_tuning as T, run_default as D
from sklearn.metrics import cohen_kappa_score
folds = T.recompute('SVM', 0, lambda yt, yp, prob: cohen_kappa_score(yt, yp))     # 调优版
folds = D.recompute('TabICL', 0, lambda yt, yp, prob: cohen_kappa_score(yt, yp))  # 默认版
```

已验证：`调优_逐种子.csv` 全部 120 行 × 5 项指标与预测文件离线重算逐位一致；`默认_逐种子.csv` 全部 150 行 × 4 项指标同样一致。

## 环境与可复现性说明

- 默认超参数一侧在本地运行：Python 3.12.10 / Windows 11 / RTX 5090。
- 嵌套调优一侧在 Linux 服务器（Ubuntu 22.04，cgroup 配额 32 核）的 Python 3.12.13 虚拟环境中运行，
  库版本与本地**完全相同**（numpy 2.4.4、pandas 2.3.3、scipy 1.17.1、scikit-learn 1.8.0、lightgbm 4.6.0、xgboost 3.3.0、
  catboost 1.2.10、optuna 4.8.0），上传的代码与数据经 md5 校验。
- 全部随机性由 seed 0–9 控制（折划分、TPE 采样器）；各模型内部随机数固定（random_state=0）。
- TabDPT 在 CPU 上的推断不能跨次逐位复现（两次运行 macro-F1 均值 0.568 / 0.572，名次不变）；
  其余 14 个模型两次运行逐位一致。本目录保存的是与预测文件对应的那一次；TabDPT 不在图 2 之内。
- 跨平台或跨库版本可能带来数值差异：嵌套调优中 TPE 的搜索轨迹对浮点微小差异敏感，个别模型（如 GradientBoosting）在不同操作系统上
  可能选出不同的超参数、逐种子结果有百分点级差异，但多种子均值与结论方向不变。
