# -*- coding: utf-8 -*-
"""嵌套调优：12 个可调参模型 × 10 个随机种子 —— 论文图 2 的「嵌套调优」一侧

12 个可调参模型（与 run_default.py 完全相同的类与默认定义），每个在嵌套五折下调优：
  外层 StratifiedKFold(5, shuffle, seed) —— 与 run_default.py（默认超参数）同一套折，可按种子配对
  内层 StratifiedKFold(5, shuffle, seed)，Optuna TPE（sampler seed = seed），预算 50 次评估，目标 macro-F1
  以内层最优配置在外层训练子集重训，于外层测试折评估；报告 5 个外层折的均值
预算 50 对应论文所说「参数调优不充分」的情形（论文推荐每个候选模型不少于 200 次评估）。

搜索空间按文献锚定原则：跨数量级的连续参数在对数空间采样；离散参数覆盖常用推荐区间的并集；
边界以原论文/常用实践为锚点，并按样本量（213 例）收缩明显无意义的极端取值（如 CatBoost 树深上限 8）。

并行粒度为「模型 × 种子 × 外层折」（600 个任务），任务之间完全独立；每个外层折内的 TPE 搜索串行、
采样器种子固定，故并行度不影响结果。

【预测落盘】预测/调优/{模型}_嵌套调优_seed{种子}.npz：
  fold、test_idx、y_true、y_pred、y_prob（N×C）、best_params（逐外层折的最优配置，JSON）
任何指标可据此离线重算（recompute()），无需重跑搜索。
"""
from __future__ import annotations
import os, sys, time, json, warnings
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # 每个进程单线程，避免过度订阅
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from common import load_data, metrics, fit_predict, model_zoo, OUT, ROOT, SEEDS, K

PRED = ROOT / '预测' / '调优'
BUDGET = 50
PROTOCOL = '嵌套调优'
# 按预期耗时降序排列，便于并行时先启动重任务
MODELS = ['CatBoost', 'GradientBoosting', 'ExtraTrees', 'RandomForest', 'XGBoost', 'LightGBM',
          'AdaBoost', 'SVM', 'LogisticRegression', 'KNN', 'DecisionTree', 'NaiveBayes']
METRIC_KEYS = ['macro_f1', 'micro_f1', 'accuracy', 'weighted_f1', 'macro_recall', 'macro_precision',
               'balanced_accuracy', 'mcc', 'auroc', 'auprc', 'logloss', 'brier', 'ece',
               'rare_f1', 'rare_recall', 'rare_precision']


# ---------------------------------------------------------------- 搜索空间
def space(trial, model):
    f, i, c = trial.suggest_float, trial.suggest_int, trial.suggest_categorical
    if model == 'SVM':                       # LIBSVM 实用指南：C、gamma 对数网格；核与类权重
        return dict(C=f('C', 1e-3, 1e3, log=True), gamma=f('gamma', 1e-5, 1e1, log=True),
                    kernel=c('kernel', ['rbf', 'poly', 'sigmoid']),
                    class_weight=c('class_weight', [None, 'balanced']))
    if model in ('RandomForest', 'ExtraTrees'):     # Probst et al. 2019 可调性研究的范围
        return dict(n_estimators=i('n_estimators', 50, 1000, log=True), max_depth=i('max_depth', 2, 32),
                    min_samples_split=i('min_samples_split', 2, 20), min_samples_leaf=i('min_samples_leaf', 1, 10),
                    max_features=f('max_features', 0.1, 1.0), class_weight=c('class_weight', [None, 'balanced']))
    if model == 'LightGBM':                  # Ke et al. 2017 + Optuna 官方示例范围
        return dict(n_estimators=i('n_estimators', 50, 1000, log=True), learning_rate=f('learning_rate', 1e-3, 3e-1, log=True),
                    num_leaves=i('num_leaves', 4, 128, log=True), max_depth=i('max_depth', 2, 12),
                    min_child_samples=i('min_child_samples', 2, 40), subsample=f('subsample', 0.5, 1.0),
                    colsample_bytree=f('colsample_bytree', 0.4, 1.0),
                    reg_alpha=f('reg_alpha', 1e-8, 10.0, log=True), reg_lambda=f('reg_lambda', 1e-8, 10.0, log=True))
    if model == 'XGBoost':                   # Chen & Guestrin 2016 + Optuna 官方示例范围
        return dict(n_estimators=i('n_estimators', 50, 1000, log=True), learning_rate=f('learning_rate', 1e-3, 3e-1, log=True),
                    max_depth=i('max_depth', 2, 12), min_child_weight=f('min_child_weight', 1.0, 20.0, log=True),
                    subsample=f('subsample', 0.5, 1.0), colsample_bytree=f('colsample_bytree', 0.4, 1.0),
                    gamma=f('gamma', 1e-8, 10.0, log=True),
                    reg_alpha=f('reg_alpha', 1e-8, 10.0, log=True), reg_lambda=f('reg_lambda', 1e-8, 10.0, log=True))
    if model == 'CatBoost':                  # Prokhorenkova et al. 2018 + CatBoost 官方调参建议（深度 4–10，按样本量收至 8）
        return dict(iterations=i('iterations', 50, 1000, log=True), learning_rate=f('learning_rate', 1e-3, 3e-1, log=True),
                    depth=i('depth', 2, 8), l2_leaf_reg=f('l2_leaf_reg', 1e-2, 1e2, log=True),
                    random_strength=f('random_strength', 1e-3, 10.0, log=True),
                    bagging_temperature=f('bagging_temperature', 0.0, 1.0),
                    auto_class_weights=c('auto_class_weights', [None, 'Balanced']))
    if model == 'GradientBoosting':          # Friedman 2001 + sklearn 常用范围
        return dict(n_estimators=i('n_estimators', 50, 1000, log=True), learning_rate=f('learning_rate', 1e-3, 3e-1, log=True),
                    max_depth=i('max_depth', 2, 8), min_samples_leaf=i('min_samples_leaf', 1, 20),
                    subsample=f('subsample', 0.5, 1.0), max_features=f('max_features', 0.1, 1.0))
    if model == 'AdaBoost':                  # Freund & Schapire；弱学习器深度 1–4
        return dict(n_estimators=i('n_estimators', 50, 500, log=True), learning_rate=f('learning_rate', 1e-2, 2.0, log=True),
                    base_depth=i('base_depth', 1, 4))
    if model == 'LogisticRegression':        # 正则强度跨数量级对数采样；L1/L2；类权重
        return dict(C=f('C', 1e-4, 1e3, log=True), penalty=c('penalty', ['l1', 'l2']),
                    class_weight=c('class_weight', [None, 'balanced']))
    if model == 'KNN':
        return dict(n_neighbors=i('n_neighbors', 1, 50, log=True), weights=c('weights', ['uniform', 'distance']),
                    p=c('p', [1, 2]))
    if model == 'DecisionTree':
        return dict(criterion=c('criterion', ['gini', 'entropy']), max_depth=i('max_depth', 2, 32),
                    min_samples_split=i('min_samples_split', 2, 20), min_samples_leaf=i('min_samples_leaf', 1, 20),
                    max_features=c('max_features', [None, 'sqrt', 'log2']),
                    class_weight=c('class_weight', [None, 'balanced']))
    if model == 'NaiveBayes':                # BernoulliNB：平滑系数对数采样；是否学习先验
        return dict(alpha=f('alpha', 1e-3, 10.0, log=True), fit_prior=c('fit_prior', [True, False]))
    raise KeyError(model)


def build(model, p, proba=True):
    """与 common.model_zoo 相同的类、相同的 random_state；单进程内 n_jobs=1"""
    if model == 'SVM':
        from sklearn.svm import SVC
        return SVC(random_state=0, probability=proba, **p)
    if model == 'RandomForest':
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(random_state=0, n_jobs=1, **p)
    if model == 'ExtraTrees':
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(random_state=0, n_jobs=1, **p)
    if model == 'LightGBM':
        import lightgbm as lgb
        return lgb.LGBMClassifier(verbose=-1, random_state=0, n_jobs=1, **p)
    if model == 'XGBoost':
        import xgboost as xgb
        return xgb.XGBClassifier(tree_method='hist', random_state=0, verbosity=0, n_jobs=1, **p)
    if model == 'CatBoost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(verbose=0, random_seed=0, allow_writing_files=False, thread_count=1, **p)
    if model == 'GradientBoosting':
        from sklearn.ensemble import GradientBoostingClassifier
        return GradientBoostingClassifier(random_state=0, **p)
    if model == 'AdaBoost':
        from sklearn.ensemble import AdaBoostClassifier
        from sklearn.tree import DecisionTreeClassifier
        q = dict(p); d = q.pop('base_depth')
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=d, random_state=0), random_state=0, **q)
    if model == 'LogisticRegression':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(solver='saga', max_iter=5000, **p)
    if model == 'KNN':
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(**p)
    if model == 'DecisionTree':
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(random_state=0, **p)
    if model == 'NaiveBayes':
        from sklearn.naive_bayes import BernoulliNB
        return BernoulliNB(**p)
    raise KeyError(model)


# ---------------------------------------------------------------- 搜索与评估
def tune(X, y, model, seed):
    """在给定数据上跑一次完整 TPE 搜索（内层 5 折），返回 (最优参数, 最优内层均分)"""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(K, shuffle=True, random_state=seed)

    def obj(t):
        try:
            return cross_val_score(build(model, space(t, model), proba=False), X, y,
                                   cv=cv, scoring='f1_macro', n_jobs=1, error_score=0.0).mean()
        except Exception as e:      # 个别非法配置不中断搜索
            print(f'    [{model} seed{seed}] 配置失败: {type(e).__name__}: {str(e)[:80]}', flush=True)
            return 0.0

    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=BUDGET, show_progress_bar=False)
    return st.best_params, st.best_value


def save_preds(model, seed, preds, params):
    PRED.mkdir(parents=True, exist_ok=True)
    fold = np.concatenate([np.full(len(p['test_idx']), p['fold']) for p in preds])
    idx = np.concatenate([p['test_idx'] for p in preds])
    yt = np.concatenate([p['y_true'] for p in preds]); yp = np.concatenate([p['y_pred'] for p in preds])
    C = preds[0]['y_prob'].shape[1] if preds[0]['y_prob'] is not None else 0
    prob = np.concatenate([p['y_prob'] for p in preds]) if C else np.zeros((len(idx), 0))
    np.savez_compressed(PRED / f'{model}_{PROTOCOL}_seed{seed}.npz', fold=fold, test_idx=idx, y_true=yt,
                        y_pred=yp, y_prob=prob, best_params=json.dumps(params, ensure_ascii=False, default=str))


def recompute(model, seed, metric_fn=None):
    """离线重算：按折调用 metric_fn(y_true, y_pred, y_prob)；缺省用 common.metrics 全部指标"""
    z = np.load(PRED / f'{model}_{PROTOCOL}_seed{seed}.npz', allow_pickle=True)
    X, y, _, names = load_data()
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    out = []
    for k in np.unique(z['fold']):
        m = z['fold'] == k
        prob = z['y_prob'][m] if z['y_prob'].shape[1] else None
        out.append(metrics(z['y_true'][m], z['y_pred'][m], prob, classes, rare) if metric_fn is None
                   else metric_fn(z['y_true'][m], z['y_pred'][m], prob))
    return out


def agg(folds):
    return {k: float(np.nanmean([f.get(k, np.nan) for f in folds])) for k in METRIC_KEYS}


def run_fold(args):
    """一个任务 = (模型, 种子, 外层折)：在该外层训练子集内搜索，重训后于外层测试折评估"""
    model, seed, k = args
    X, y, _, names = load_data()
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    tr, te = list(StratifiedKFold(K, shuffle=True, random_state=seed).split(X, y))[k]
    t0 = time.time()
    bp, bv = tune(X[tr], y[tr], model, seed)
    pred, proba = fit_predict(lambda: build(model, bp), X[tr], y[tr], X[te])
    return dict(model=model, seed=int(seed), fold=int(k), metrics=metrics(y[te], pred, proba, classes, rare),
                pred=dict(fold=k, test_idx=te, y_true=y[te], y_pred=pred, y_prob=proba),
                params=bp, inner_best=float(bv), secs=time.time() - t0)


def main():
    t0 = time.time()
    from concurrent.futures import ProcessPoolExecutor, as_completed
    OUT.mkdir(exist_ok=True)
    dst = OUT / '调优_逐种子.csv'
    part = OUT / '调优_逐种子_部分.csv'
    groups = {m: model_zoo(include_fm=False)[m][0] for m in MODELS}
    rows, have = [], set()
    if part.exists():                                  # 断点续跑：已完成的 (模型, 种子) 直接复用
        done = pd.read_csv(part); rows = done.to_dict('records'); have = set(zip(done.model, done.seed))
    tasks = [(m, s, k) for m in MODELS for s in SEEDS for k in range(K) if (m, s) not in have]
    n_proc = int(os.environ.get('E_WORKERS', max(1, (os.cpu_count() or 4) - 2)))
    n_proc = max(1, min(n_proc, len(tasks) or 1))
    print(f'嵌套调优：{len(MODELS)} 模型 × {len(SEEDS)} 种子 × {K} 外层折 = {len(tasks)} 个任务'
          f'（已完成 {len(have)} 个模型×种子），TPE 预算 {BUDGET}，{n_proc} 进程', flush=True)
    buckets, n_done = {}, 0
    if tasks:
        with ProcessPoolExecutor(max_workers=n_proc) as ex:
            futs = [ex.submit(run_fold, t) for t in tasks]
            for fu in as_completed(futs):
                r = fu.result(); n_done += 1
                key = (r['model'], r['seed'])
                buckets.setdefault(key, []).append(r)
                if len(buckets[key]) == K:
                    rs = sorted(buckets.pop(key), key=lambda d: d['fold'])
                    save_preds(key[0], key[1], [d['pred'] for d in rs], [d['params'] for d in rs])
                    row = dict(model=key[0], group=groups[key[0]], protocol=PROTOCOL, budget=BUDGET, seed=key[1],
                               **agg([d['metrics'] for d in rs]),
                               inner_best_mean=float(np.mean([d['inner_best'] for d in rs])),
                               seconds=float(sum(d['secs'] for d in rs)))
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(part, index=False, encoding='utf-8-sig')     # 边跑边存
                    print(f'  [{n_done:4d}/{len(tasks)} 折] {key[0]:18s} seed{key[1]}  macro-F1={row["macro_f1"]:.4f}  '
                          f'micro-F1={row["micro_f1"]:.4f}  内层最优均值={row["inner_best_mean"]:.4f}  '
                          f'({row["seconds"]:.0f}s 累计)  已用 {(time.time()-t0)/60:.1f} 分钟', flush=True)
    df = pd.DataFrame(rows).sort_values(['model', 'seed'])
    df.to_csv(dst, index=False, encoding='utf-8-sig')
    print(f'\n完成，用时 {(time.time()-t0)/60:.1f} 分钟 → {dst.name}（{len(df)} 行）', flush=True)
    g = df.groupby('model')[['macro_f1', 'micro_f1']].mean().round(4).sort_values('micro_f1', ascending=False)
    print('\n===== 嵌套调优后 10 种子均值 =====\n' + g.to_string(), flush=True)


if __name__ == '__main__':
    main()
