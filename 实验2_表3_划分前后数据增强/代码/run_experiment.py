# -*- coding: utf-8 -*-
"""实验 2：数据增强（SMOTE）在数据集划分前 vs 划分后施加 —— 论文表 3

慢性结肠炎数据为真实长尾分布（最大类 50 例、最小类「热毒炽盛证」仅 6 例，8.3:1），
研究者常以 SMOTE 平衡证型分布。四种流程对照（全部默认超参数，10 种子 × 分层 5 折）：

  ① 不增强                 原始 213 例直接分层 5 折交叉验证（参照）
  ② 划分后增强（规范）       SMOTE 仅在每折训练子集上拟合（imblearn Pipeline），测试折全为原始样本
  ③ 划分前增强（违规）       先对全量 213 例 SMOTE 得 350 例，再对 350 例分层 5 折
                             —— "在划分前对全量数据做类别平衡"的实际做法；测试折中约 39% 为合成样本
  ③′ 划分前增强·仅真实测试样本  流程与 ③ 完全相同（同一批模型、同一批预测），只是计算指标时剔除测试折中的
                             合成样本、仅保留真实样本 —— 由 ③ 的逐样本预测直接导出，不另行训练
  ④ 划分前增强·按原始样本分折  先对全量 SMOTE，但按原始 213 例分层划分：测试折 = 该折原始样本，
                             训练集 = 其余全部样本（含全部合成样本）—— 另一种分离泄露的构造，仅作补充

③−② 为研究者实际会报告的总虚高，混杂两个来源：(a) 测试折中的合成样本位于训练样本之间、本身更易预测；
(b) 训练折中含有由测试样本插值生成的合成样本（泄露）。③′ 剔除了 (a)，故 ③′−② 即研究者实际流程下
落在真实病例上的泄露效应，③−③′ 则是合成测试样本带来的部分。
论文表 3 报告 ② 与 ③′；①、③ 与 ④ 用于补充分析。

【预测落盘】每个 (模型, 流程, 种子) 的逐折预测保存为 预测/{模型}_{流程}_seed{种子}.npz，
含 fold、test_idx、y_true、y_pred、y_prob（N×C）与 meta（JSON：n_orig、k_neighbors 等）。
流程 ③ 的 test_idx 为增强后数据集（350 例）的索引，前 213 位为原始样本（imblearn 保证原始样本在前）。
任何指标均可据此离线重算（见 recompute()），无需重跑。
"""
from __future__ import annotations
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from common import load_data, model_zoo, metrics, fit_predict, OUT, ROOT, SEEDS, K

PRED = ROOT / '预测'
RESULT = OUT / '逐种子结果.csv'
K_NEIGHBORS = 3          # 最小类仅 6 例，5 折下训练折含 4–5 例，k_neighbors 须小于该数
MODELS = ['SVM', 'RandomForest', 'LightGBM']
P_NONE, P_POST, P_PRE = '不增强', '划分后增强', '划分前增强'
P_PRE_REAL = '划分前增强·仅真实测试样本'     # ③′：由 ③ 的预测剔除合成测试样本后计算，不另行训练
P_PRE_ORIG = '划分前增强·按原始样本分折'     # ④：补充构造
PROTOCOLS = [P_NONE, P_POST, P_PRE, P_PRE_REAL, P_PRE_ORIG]
METRIC_KEYS = ['macro_f1', 'macro_recall', 'macro_precision', 'accuracy', 'balanced_accuracy',
               'mcc', 'weighted_f1', 'micro_f1', 'auroc', 'auprc', 'logloss', 'brier', 'ece',
               'rare_f1', 'rare_recall', 'rare_precision']


def save_preds(model, protocol, seed, preds, meta):
    """逐折预测落盘为 npz"""
    PRED.mkdir(parents=True, exist_ok=True)
    fold = np.concatenate([np.full(len(p['test_idx']), p['fold']) for p in preds])
    idx = np.concatenate([p['test_idx'] for p in preds])
    yt = np.concatenate([p['y_true'] for p in preds])
    yp = np.concatenate([p['y_pred'] for p in preds])
    C = preds[0]['y_prob'].shape[1] if preds[0]['y_prob'] is not None else 0
    prob = np.concatenate([p['y_prob'] for p in preds]) if C else np.zeros((len(idx), 0))
    np.savez_compressed(PRED / f'{model}_{protocol}_seed{seed}.npz', fold=fold, test_idx=idx,
                        y_true=yt, y_pred=yp, y_prob=prob, meta=json.dumps(meta, ensure_ascii=False))


def recompute(model, protocol, seed, metric_fn=None, orig_only=False):
    """离线重算：读取 npz，按折调用 metric_fn(y_true, y_pred, y_prob) 并返回逐折结果；
    metric_fn 缺省时使用 common.metrics 的全部指标。
    orig_only=True 时仅保留原始样本（test_idx < n_orig）——对流程 ③ 可直接得到"测试折仅评原始样本"的口径。"""
    z = np.load(PRED / f'{model}_{protocol}_seed{seed}.npz', allow_pickle=True)
    meta = json.loads(str(z['meta']))
    X, y, _, names = load_data()
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    out = []
    for k in np.unique(z['fold']):
        m = z['fold'] == k
        if orig_only:
            m &= z['test_idx'] < meta['n_orig']
        prob = z['y_prob'][m] if z['y_prob'].shape[1] else None
        out.append(metrics(z['y_true'][m], z['y_pred'][m], prob, classes, rare) if metric_fn is None
                   else metric_fn(z['y_true'][m], z['y_pred'][m], prob))
    return out


def agg(folds):
    return {k: float(np.nanmean([f.get(k, np.nan) for f in folds])) for k in METRIC_KEYS}


def run_seed(seed):
    X, y, _, names = load_data()
    n0 = len(y)
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    zoo = model_zoo(include_fm=False)
    meta = dict(n_orig=int(n0), k_neighbors=K_NEIGHBORS, seed=int(seed))

    # 划分前增强：SMOTE 在全量数据上拟合；imblearn 保证原始样本位于前 n0 行
    Xs, ys = SMOTE(random_state=seed, k_neighbors=K_NEIGHBORS).fit_resample(X, y)
    assert np.array_equal(Xs[:n0], X) and np.array_equal(ys[:n0], y)
    folds_orig = list(StratifiedKFold(K, shuffle=True, random_state=seed).split(X, y))
    folds_aug = list(StratifiedKFold(K, shuffle=True, random_state=seed).split(Xs, ys))
    synth_in_test = float(np.mean(np.concatenate([te for _, te in folds_aug]) >= n0))

    rows = []
    for name in MODELS:
        mk = zoo[name][1]
        t0 = time.time()
        res = {}

        # ① 不增强
        f, p = [], []
        for k, (tr, te) in enumerate(folds_orig):
            pred, proba = fit_predict(mk, X[tr], y[tr], X[te])
            f.append(metrics(y[te], pred, proba, classes, rare))
            p.append(dict(fold=k, test_idx=te, y_true=y[te], y_pred=pred, y_prob=proba))
        save_preds(name, P_NONE, seed, p, meta); res[P_NONE] = agg(f)

        # ② 划分后增强（规范）：SMOTE 只见训练折，测试折为原始样本
        f, p = [], []
        for k, (tr, te) in enumerate(folds_orig):
            est = ImbPipeline([('sm', SMOTE(random_state=seed, k_neighbors=K_NEIGHBORS)), ('m', mk())])
            pred, proba = fit_predict(lambda: est, X[tr], y[tr], X[te])
            f.append(metrics(y[te], pred, proba, classes, rare))
            p.append(dict(fold=k, test_idx=te, y_true=y[te], y_pred=pred, y_prob=proba))
        save_preds(name, P_POST, seed, p, meta); res[P_POST] = agg(f)

        # ③ 划分前增强（违规）：在 350 例上直接分折，测试折含合成样本
        f, p = [], []
        for k, (tr, te) in enumerate(folds_aug):
            pred, proba = fit_predict(mk, Xs[tr], ys[tr], Xs[te])
            f.append(metrics(ys[te], pred, proba, classes, rare))
            p.append(dict(fold=k, test_idx=te, y_true=ys[te], y_pred=pred, y_prob=proba))
        save_preds(name, P_PRE, seed, p, dict(meta, n_aug=int(len(ys)), synth_in_test=synth_in_test))
        res[P_PRE] = agg(f)

        # ③′ 仅真实测试样本：同一批预测，剔除测试折中 test_idx >= n0 的合成样本后逐折重算
        f = []
        for q in p:
            keep_real = q['test_idx'] < n0
            prob = q['y_prob'][keep_real] if q['y_prob'] is not None else None
            f.append(metrics(q['y_true'][keep_real], q['y_pred'][keep_real], prob, classes, rare))
        res[P_PRE_REAL] = agg(f)

        # ④ 划分前增强·按原始样本分折：训练集 = 除本折原始测试样本外的全部样本（含全部合成样本）
        f, p = [], []
        for k, (_, te0) in enumerate(folds_orig):
            keep = np.ones(len(ys), dtype=bool); keep[te0] = False
            pred, proba = fit_predict(mk, Xs[keep], ys[keep], X[te0])
            f.append(metrics(y[te0], pred, proba, classes, rare))
            p.append(dict(fold=k, test_idx=te0, y_true=y[te0], y_pred=pred, y_prob=proba))
        save_preds(name, P_PRE_ORIG, seed, p, meta); res[P_PRE_ORIG] = agg(f)

        for prot in PROTOCOLS:
            rows.append(dict(model=name, protocol=prot, seed=int(seed), **res[prot]))
        print(f'  seed{seed} {name:13s} 不增强={res[P_NONE]["macro_f1"]:.4f} 划分后={res[P_POST]["macro_f1"]:.4f} '
              f'划分前={res[P_PRE]["macro_f1"]:.4f} 仅真实={res[P_PRE_REAL]["macro_f1"]:.4f} '
              f'按原始分折={res[P_PRE_ORIG]["macro_f1"]:.4f} ({time.time()-t0:.0f}s)', flush=True)
    return rows


def main():
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor
    n_proc = max(1, min(10, (os.cpu_count() or 4) - 4))
    print(f'实验 2：{len(MODELS)} 模型 × 4 流程 × {len(SEEDS)} 种子（{n_proc} 进程）', flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=n_proc) as ex:
        for r in ex.map(run_seed, SEEDS):
            rows += r
    df = pd.DataFrame(rows)
    OUT.mkdir(exist_ok=True)
    df.to_csv(RESULT, index=False, encoding='utf-8-sig')
    print(f'\n完成，用时 {(time.time()-t0)/60:.1f} 分钟 → {RESULT.name}（{len(df)} 行）', flush=True)

    p = df.pivot_table(index='model', columns='protocol', values='macro_f1')[PROTOCOLS]
    p['③−②总虚高'] = p[P_PRE] - p[P_POST]
    p['③′−②真实样本上的泄露'] = p[P_PRE_REAL] - p[P_POST]
    p['④−②补充构造'] = p[P_PRE_ORIG] - p[P_POST]
    p['②−①增强净效'] = p[P_POST] - p[P_NONE]
    print('\n===== 10 种子均值：macro-F1 =====', flush=True)
    print(p.round(4).to_string(), flush=True)
    r = df.pivot_table(index='model', columns='protocol', values='rare_f1')[PROTOCOLS]
    print('\n===== 罕见证型「热毒炽盛证」F1 =====', flush=True)
    print(r.round(4).to_string(), flush=True)


if __name__ == '__main__':
    main()
