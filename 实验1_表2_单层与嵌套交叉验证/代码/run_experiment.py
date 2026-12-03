# -*- coding: utf-8 -*-
"""实验 1：普通（单层）交叉验证 vs 嵌套交叉验证 —— 论文表 2

对照（两组输入完全相同：同一套 5 折划分、同一搜索算法、同一预算、同一搜索空间）：
  普通交叉验证  在 5 折上完成 TPE 超参数搜索，以最优配置在这 5 折上的指标均值作为性能报告
                （即研究者"既用 5 折调参、又用这 5 折报告"的做法）
  嵌套交叉验证  外层 5 折估计性能；每个外层训练子集内再以内层 5 折搜索超参数，
                以选定超参数在外层训练子集重训后于外层测试折评估，报告 5 个外层折的均值

二者唯一区别是"报告哪个数字"：搜索时看到的最优 CV 分数 vs 与超参数选择隔离的评估分数。
偏差定义与文献锚点：Cawley & Talbot (2010, JMLR)；Vabalas et al. (2019, PLoS ONE)。

普通组的其余指标：TPE 只记录 macro-F1，故搜索结束后以最优超参数在同一套 5 折上重新
拟合一次以收集全部指标——超参数与折均不变，macro-F1 与 best_value 完全一致。

搜索预算 200 次 TPE 评估；10 个随机种子（种子同时决定外层划分、内层划分与 TPE 采样器）。
可调模型：SVM、RandomForest、LightGBM。免调参参照：TabPFN v3、TabICL、TabDPT。

【预测落盘】每个 (模型, 协议, 种子) 的逐折预测保存为
  预测/{模型}_{协议}_seed{种子}.npz
含 fold（折号）、test_idx（测试样本索引）、y_true、y_pred、y_prob（N×C）、best_params（JSON）。
任何指标均可据此离线重算（见 recompute()），无需重跑搜索。
"""
from __future__ import annotations
import os, sys, time, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from common import load_data, metrics, fit_predict, model_zoo, OUT, ROOT, SEEDS, K
import json

PRED = ROOT / '预测'

BUDGET = 200
TUNED = ['SVM', 'RandomForest', 'LightGBM']
FM = ['TabPFN-v3', 'TabICL', 'TabDPT']
METRIC_KEYS = ['macro_f1', 'macro_recall', 'macro_precision', 'accuracy', 'balanced_accuracy',
               'mcc', 'weighted_f1', 'micro_f1', 'auroc', 'auprc', 'logloss', 'brier', 'ece', 'rare_f1']


def space(trial, model):
    """搜索空间。SVM 依据 LIBSVM 实用指南；RF 依据 Probst et al. 2019；LightGBM 依据 Ke et al. 2017 与 Optuna 官方范围。"""
    if model == 'SVM':
        return dict(C=trial.suggest_float('C', 1e-3, 1e3, log=True),
                    gamma=trial.suggest_float('gamma', 1e-5, 1e1, log=True),
                    kernel=trial.suggest_categorical('kernel', ['rbf', 'poly', 'sigmoid']),
                    class_weight=trial.suggest_categorical('class_weight', [None, 'balanced']))
    if model == 'RandomForest':
        return dict(n_estimators=trial.suggest_int('n_estimators', 50, 1000, log=True),
                    max_depth=trial.suggest_int('max_depth', 2, 32),
                    min_samples_split=trial.suggest_int('min_samples_split', 2, 20),
                    min_samples_leaf=trial.suggest_int('min_samples_leaf', 1, 10),
                    max_features=trial.suggest_float('max_features', 0.1, 1.0),
                    class_weight=trial.suggest_categorical('class_weight', [None, 'balanced']))
    return dict(n_estimators=trial.suggest_int('n_estimators', 50, 1000, log=True),
                learning_rate=trial.suggest_float('learning_rate', 1e-3, 3e-1, log=True),
                num_leaves=trial.suggest_int('num_leaves', 4, 128, log=True),
                max_depth=trial.suggest_int('max_depth', 2, 12),
                min_child_samples=trial.suggest_int('min_child_samples', 2, 40),
                subsample=trial.suggest_float('subsample', 0.5, 1.0),
                colsample_bytree=trial.suggest_float('colsample_bytree', 0.4, 1.0),
                reg_alpha=trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                reg_lambda=trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True))


def build(model, params, proba=True):
    if model == 'SVM':
        from sklearn.svm import SVC
        return SVC(random_state=0, probability=proba, **params)
    if model == 'RandomForest':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=0, n_jobs=1, **params)
    import lightgbm as lgb
    return lgb.LGBMClassifier(verbose=-1, random_state=0, n_jobs=1, **params)


def tune(X, y, model, seed):
    """在给定数据上跑一次完整 TPE 搜索（内部用同一 seed 的 5 折），返回 (最优参数, 最优 CV 均分)"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(K, shuffle=True, random_state=seed)

    def obj(t):
        # 搜索阶段不需要概率，SVC 关闭 probability 以省时（不影响 predict）
        return cross_val_score(build(model, space(t, model), proba=False), X, y,
                               cv=cv, scoring='f1_macro', n_jobs=1).mean()

    st = optuna.create_study(direction='maximize',
                             sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=BUDGET, show_progress_bar=False)
    return st.best_params, st.best_value


def eval_folds(make, X, y, cv, classes, rare):
    """在给定折上拟合，返回 (逐折指标列表, 逐折预测记录列表)"""
    out, preds = [], []
    for k, (tr, te) in enumerate(cv.split(X, y)):
        pred, proba = fit_predict(make, X[tr], y[tr], X[te])
        out.append(metrics(y[te], pred, proba, classes, rare))
        preds.append(dict(fold=k, test_idx=te, y_true=y[te], y_pred=pred, y_prob=proba))
    return out, preds


def save_preds(model, protocol, seed, preds, params=None):
    """逐折预测落盘为 npz；params 为该协议下所用超参数（嵌套为逐折列表）"""
    PRED.mkdir(parents=True, exist_ok=True)
    n = sum(len(p['test_idx']) for p in preds)
    C = preds[0]['y_prob'].shape[1] if preds[0]['y_prob'] is not None else 0
    fold = np.concatenate([np.full(len(p['test_idx']), p['fold']) for p in preds])
    idx = np.concatenate([p['test_idx'] for p in preds])
    yt = np.concatenate([p['y_true'] for p in preds])
    yp = np.concatenate([p['y_pred'] for p in preds])
    prob = (np.concatenate([p['y_prob'] for p in preds]) if C else np.zeros((n, 0)))
    np.savez_compressed(PRED / f'{model}_{protocol}_seed{seed}.npz',
                        fold=fold, test_idx=idx, y_true=yt, y_pred=yp, y_prob=prob,
                        best_params=json.dumps(params, ensure_ascii=False, default=str))


def recompute(model, protocol, seed, metric_fn=None):
    """离线重算：读取 npz，按折调用 metric_fn(y_true, y_pred, y_prob) 并返回逐折结果。
    metric_fn 缺省时使用 common.metrics 的全部指标。"""
    z = np.load(PRED / f'{model}_{protocol}_seed{seed}.npz', allow_pickle=True)
    X, y, _, names = load_data()
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    out = []
    for k in np.unique(z['fold']):
        m = z['fold'] == k
        prob = z['y_prob'][m] if z['y_prob'].shape[1] else None
        if metric_fn is None:
            out.append(metrics(z['y_true'][m], z['y_pred'][m], prob, classes, rare))
        else:
            out.append(metric_fn(z['y_true'][m], z['y_pred'][m], prob))
    return out


def agg(folds):
    return {k: float(np.nanmean([f.get(k, np.nan) for f in folds])) for k in METRIC_KEYS}


def run_tuned(args):
    model, seed = args
    X, y, _, names = load_data()
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    t0 = time.time()
    outer = StratifiedKFold(K, shuffle=True, random_state=seed)

    # ---- 普通交叉验证：在这套 5 折上搜索，报告最优配置在这 5 折上的指标 ----
    bp, best_value = tune(X, y, model, seed)
    flat_folds, flat_preds = eval_folds(lambda: build(model, bp), X, y, outer, classes, rare)
    flat = agg(flat_folds)
    assert abs(flat['macro_f1'] - best_value) < 1e-9, \
        f'普通组 macro-F1 与 best_value 不一致: {flat["macro_f1"]} vs {best_value}'
    save_preds(model, '普通交叉验证', seed, flat_preds, bp)

    # ---- 嵌套交叉验证：外层折评估，超参数在外层训练子集内的内层 5 折搜索 ----
    nested_folds, nested_preds, nested_params = [], [], []
    for k, (tr, te) in enumerate(outer.split(X, y)):
        bp_in, _ = tune(X[tr], y[tr], model, seed)
        pred, proba = fit_predict(lambda: build(model, bp_in), X[tr], y[tr], X[te])
        nested_folds.append(metrics(y[te], pred, proba, classes, rare))
        nested_preds.append(dict(fold=k, test_idx=te, y_true=y[te], y_pred=pred, y_prob=proba))
        nested_params.append(bp_in)
    nested = agg(nested_folds)
    save_preds(model, '嵌套交叉验证', seed, nested_preds, nested_params)

    rows = [dict(model=model, protocol='普通交叉验证', seed=seed, **flat),
            dict(model=model, protocol='嵌套交叉验证', seed=seed, **nested)]
    print(f'  {model:13s} seed{seed}  普通={flat["macro_f1"]:.4f} 嵌套={nested["macro_f1"]:.4f} '
          f'偏差率={(flat["macro_f1"]-nested["macro_f1"])/nested["macro_f1"]*100:+.1f}%  '
          f'({time.time()-t0:.0f}s)', flush=True)
    return rows


def run_fm(model):
    """免调参基础模型：无内外层之分，仅作参照行"""
    X, y, _, names = load_data()
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    mk = model_zoo(include_fm=True)[model][1]
    rows = []
    for seed in SEEDS:
        cv = StratifiedKFold(K, shuffle=True, random_state=seed)
        folds, preds = eval_folds(mk, X, y, cv, classes, rare)
        save_preds(model, '免调参', seed, preds, None)
        rows.append(dict(model=model, protocol='免调参（参照）', seed=seed, **agg(folds)))
    print(f'  {model:13s} 10 种子完成', flush=True)
    return rows


def main():
    t0 = time.time()
    tasks = [(m, s) for m in TUNED for s in SEEDS]
    print(f'实验 1：{len(TUNED)} 可调模型 × 2 协议 × {len(SEEDS)} 种子（预算 {BUDGET}）'
          f' + {len(FM)} 免调参参照', flush=True)
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(exist_ok=True)
    dst = OUT / '逐种子结果.csv'
    part = OUT / '逐种子结果_部分.csv'
    # 可调模型部分：支持断点续跑——已有结果直接复用
    if part.exists():
        done = pd.read_csv(part)
        have = set(zip(done.model, done.seed))
        tasks = [t for t in tasks if t not in have]
        rows = done.to_dict('records')
        print(f'  复用已有 {len(done)//2} 个任务结果，剩余 {len(tasks)} 个待跑', flush=True)
    else:
        rows = []
    if tasks:
        with ProcessPoolExecutor(max_workers=max(1, min(20, (os.cpu_count() or 4) - 4))) as ex:
            for r in ex.map(run_tuned, tasks):
                rows += r
                pd.DataFrame(rows).to_csv(part, index=False, encoding='utf-8-sig')   # 边跑边存
    for m in FM:
        rows += run_fm(m)
    pd.DataFrame(rows).to_csv(dst, index=False, encoding='utf-8-sig')
    print(f'\n完成，用时 {(time.time()-t0)/60:.1f} 分钟 → 结果/逐种子结果.csv', flush=True)


if __name__ == '__main__':
    main()
