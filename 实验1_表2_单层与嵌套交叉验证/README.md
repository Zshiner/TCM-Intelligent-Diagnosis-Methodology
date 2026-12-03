# 实验 1（论文表 2）：单层交叉验证 vs 嵌套交叉验证 —— 自包含复现目录

论文《中医智能诊断实验方法学规范建议》表 2 的完整复现材料。
本目录**自包含**：数据、代码、逐种子结果、逐折预测与生成的表格均在此，
不依赖外部路径。

说明：结果文件与代码中的「普通交叉验证」即论文中的「单层交叉验证」。

## 目录

```
实验1_表2_单层与嵌套交叉验证/
├── README.md
├── requirements.txt          依赖版本
├── 数据.xlsx                  慢性结肠炎中医证型数据（已清洗，213 例 × 65 特征 + 标签）
├── 代码/
│   ├── common.py              数据加载、模型工厂、指标计算
│   ├── run_experiment.py      主实验（含预测落盘与离线重算函数 recompute）
│   └── make_table.py          由结果生成表 2（CSV + 打印版）
├── 结果/
│   ├── 逐种子结果.csv          90 行：(3 模型 × 2 协议 + 3 免调参参照) × 10 种子，14 项指标
│   ├── 表2.csv                 表 2 机读版
│   └── 表2_打印版.txt
└── 预测/                      90 个 .npz，每个为一次 (模型, 协议, 种子) 的逐折预测
```

## 实验设计

| 项 | 设定 |
|---|---|
| 数据 | 213 例，65 个二值特征，7 个互斥证型（8.3∶1 长尾） |
| 划分 | 分层 5 折；10 个随机种子（seed 0–9），种子同时决定外层划分、内层划分与 TPE 采样器 |
| 普通（单层）交叉验证 | 在 5 折上完成 TPE 搜索，以最优配置在这 5 折上的指标均值作为性能报告 |
| 嵌套交叉验证 | 外层 5 折估计性能；每个外层训练子集内以内层 5 折搜索超参数；报告 5 个外层折均值 |
| 搜索 | Optuna TPE，预算 200 次评估，目标 macro-F1；两组共用同一划分、算法、预算与空间 |
| 模型 | SVM（4 维空间）、RandomForest（6 维）、LightGBM（9 维） |
| 参照 | TabPFN v3、TabICL、TabDPT（免调参，仅作对照，未进表 2） |

两组**唯一区别是报告哪个数字**：搜索时看到的最优 CV 分数 vs 与超参数选择隔离的评估分数。
偏差定义与文献锚点：Cawley & Talbot (2010, JMLR)；Vabalas et al. (2019, PLoS ONE)。

## 运行

```bash
pip install -r requirements.txt
cd 代码
python run_experiment.py     # 约 40 分钟（24 核；20 进程并行）→ 结果/逐种子结果.csv + 预测/*.npz
python make_table.py         # → 结果/表2.csv、表2_打印版.txt
```

表格基础模型权重：设置环境变量 `TCM_WEIGHTS` 指向权重目录，或不设置由库自动下载（需联网）。
参照模型不进表 2，若不需要可在 `run_experiment.py` 中将 `FM = []`。

## 离线重算（无需重跑）

`预测/` 下每个 `.npz` 含 `fold`、`test_idx`、`y_true`、`y_pred`、`y_prob`（N×7）、`best_params`。
任何指标可据此重算：

```python
import sys; sys.path.insert(0, '代码')
import run_experiment as E
from sklearn.metrics import cohen_kappa_score
folds = E.recompute('LightGBM', '嵌套交叉验证', 0,
                    lambda yt, yp, prob: cohen_kappa_score(yt, yp))
print(sum(folds) / len(folds))
```

已验证：对 CSV 中全部 90 行 × 5 项指标离线重算，与原始结果逐位一致（450/450）。

## 主要结果（macro-F1，10 种子均值）

| 模型 | 普通（单层）交叉验证 | 嵌套交叉验证 | 乐观偏差 | 相对 | 配对 t 检验 | Wilcoxon |
|---|---|---|---|---|---|---|
| SVM | 0.635 | 0.597 | +0.039 | +6.5% | P = 0.0001 | P = 0.002 |
| RandomForest | 0.638 | 0.583 | +0.055 | +9.5% | P < 0.0001 | P = 0.002 |
| LightGBM | 0.635 | 0.564 | +0.071 | +12.6% | P < 0.0001 | P = 0.002 |

三个模型 10 个种子均为普通交叉验证更高。完整 5 指标表见 `结果/表2_打印版.txt`
（论文表 2 列出其中 4 项：macro-F1、Accuracy、macro-Recall、macro-Precision）。
