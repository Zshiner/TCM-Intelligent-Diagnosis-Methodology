# -*- coding: utf-8 -*-
"""默认超参数 / 免调参基线：15 个模型 × 10 个随机种子 × 分层五折
—— 论文图 2「默认超参数」一侧与论文图 3 共用的同一份结果矩阵（实验 3 与实验 4 两个目录各保存一份完全相同的脚本与结果）。

  ① 指标见 common.metrics（macro/micro/weighted-F1、Accuracy、macro-Recall/Precision、AUROC、Brier、ECE 等）
  ② 逐折预测落盘：预测/默认/{模型}_默认_seed{种子}.npz（fold、test_idx、y_true、y_pred、y_prob）
种子只控制数据划分（StratifiedKFold），模型内部随机数固定（random_state=0）。
"""
from __future__ import annotations
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from common import load_data, model_zoo, metrics, fit_predict, OUT, ROOT, SEEDS, K

PRED = ROOT / '预测' / '默认'
PROTOCOL = '默认'
RESULT = OUT / '默认_逐种子.csv'


def save_preds(model, seed, preds):
    PRED.mkdir(parents=True, exist_ok=True)
    fold = np.concatenate([np.full(len(p['test_idx']), p['fold']) for p in preds])
    idx = np.concatenate([p['test_idx'] for p in preds])
    yt = np.concatenate([p['y_true'] for p in preds]); yp = np.concatenate([p['y_pred'] for p in preds])
    C = preds[0]['y_prob'].shape[1] if preds[0]['y_prob'] is not None else 0
    prob = np.concatenate([p['y_prob'] for p in preds]) if C else np.zeros((len(idx), 0))
    np.savez_compressed(PRED / f'{model}_{PROTOCOL}_seed{seed}.npz', fold=fold, test_idx=idx,
                        y_true=yt, y_pred=yp, y_prob=prob, meta=json.dumps(dict(protocol=PROTOCOL, seed=int(seed))))


def recompute(model, seed, metric_fn=None):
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


def main():
    X, y, _, names = load_data()
    classes = np.arange(len(names)); rare = int(np.argmin(np.bincount(y)))
    print(f'数据 {X.shape}  证型 {len(names)}  最小类={names[rare]}({np.bincount(y)[rare]}例)', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)          # 结果/ 可能尚不存在（首次运行或已清空）
    zoo = model_zoo(include_fm=True)
    rows, t0 = [], time.time()
    for name, (grp, mk) in zoo.items():
        t1 = time.time()
        for seed in SEEDS:
            cv = StratifiedKFold(K, shuffle=True, random_state=seed)
            folds, preds = [], []
            for k, (tr, te) in enumerate(cv.split(X, y)):
                pred, proba = fit_predict(mk, X[tr], y[tr], X[te])
                folds.append(metrics(y[te], pred, proba, classes, rare))
                preds.append(dict(fold=k, test_idx=te, y_true=y[te], y_pred=pred, y_prob=proba))
            save_preds(name, seed, preds)
            row = {k: float(np.nanmean([f.get(k, np.nan) for f in folds])) for k in folds[0]}
            row['fold_std_macro_f1'] = float(np.std([f['macro_f1'] for f in folds]))
            row.update(model=name, group=grp, protocol=PROTOCOL, seed=seed)
            rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / '默认_逐种子_部分.csv', index=False, encoding='utf-8-sig')
        print(f'  {name:20s} 完成 ({time.time()-t1:.0f}s)', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULT, index=False, encoding='utf-8-sig')
    print(f'\n完成，用时 {(time.time()-t0)/60:.1f} 分钟 → {RESULT.name}（{len(df)} 行）', flush=True)

    g = df.groupby(['group', 'model'])[['micro_f1', 'macro_f1']].mean().round(4).sort_values('micro_f1', ascending=False)
    print('\n===== 10 种子均值 =====\n' + g.to_string(), flush=True)


if __name__ == '__main__':
    main()
