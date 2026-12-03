# -*- coding: utf-8 -*-
"""随机种子统计：由 结果/默认_逐种子.csv（15 模型 × 10 种子 × 分层五折，默认超参数 / 免调参）
计算论文图 3 及其正文所引用的全部统计量。

单种子 = 固定一个随机种子做一次分层五折、以五折均值为性能代表值（研究者常见做法）；
十种子 = seed 0–9 各自五折均值的均值 ± 种子间标准差。种子只控制数据划分，模型内部随机数固定。

输出：
  结果/单种子vs十种子.csv      一行一模型：十种子 macro-F1 / 十种子排名 / 单种子范围 / 单种子排名范围 / 夺冠次数
  结果/随机种子统计摘要.txt     审阅用（相邻名次翻转、两两比较翻转率、Kendall τ、种子数-稳定性曲线等）
所有数字由 compute() 一次算出，供 make_figure.py 使用，保证图与统计摘要一致。
"""
from __future__ import annotations
import os, sys, itertools, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from common import OUT, SEEDS

SRC = OUT / '默认_逐种子.csv'
COLS = [('macro_f1', 'macro-F1'), ('accuracy', 'Accuracy'),
        ('macro_recall', 'macro-Recall'), ('macro_precision', 'macro-Precision')]
SINGLE_SEED = 0
TOPN = 5
BIN_EDGES = [0.0, 0.02, 0.05, 0.10, 9.9]
BIN_LABELS = ['<0.02', '0.02~0.05', '0.05~0.10', '>=0.10']


def ms(s, n=3):
    return f'{s.mean():.{n}f}±{s.std():.{n}f}'


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


def compute(df, partial=False):
    """从逐种子结果算出全部统计量。返回 dict。"""
    models_all = sorted(df.model.unique())
    if not partial:
        assert len(models_all) == 15, f'应有 15 个模型，实际 {len(models_all)}'
        assert (df.groupby('model').seed.count() == len(SEEDS)).all(), '存在种子数不足 10 的模型'
    piv = df.pivot(index='seed', columns='model', values='macro_f1').sort_index()
    mean = piv.mean().sort_values(ascending=False)
    models = list(mean.index)                                  # 按十种子均值降序
    sd = piv.std()
    rank10 = mean.rank(ascending=False).astype(int)
    rk = piv.rank(axis=1, ascending=False).astype(int)         # 每个种子下的排名
    champ = piv.idxmax(axis=1)                                 # 各种子冠军
    champ_cnt = champ.value_counts()
    R = {}
    R['models'], R['mean'], R['sd'], R['rank10'], R['rank_by_seed'], R['piv'] = models, mean, sd, rank10, rk, piv
    R['champ'], R['champ_cnt'] = champ, champ_cnt
    R['n_champ'] = int(champ.nunique())
    R['n_seed'] = len(piv)

    # ---- 一行一模型 ----
    rowsA = []
    for m in models:
        r = rk[m]
        rowsA.append({'模型': m, '十种子 macro-F1': ms(piv[m]), '十种子排名': int(rank10[m]),
                      '单种子 macro-F1 范围': f'{piv[m].min():.3f}～{piv[m].max():.3f}',
                      '单种子排名范围': f'{r.min()}～{r.max()}',
                      '单种子夺冠次数': f'{int((r == 1).sum())}/{len(piv)}',
                      '_极差': float(piv[m].max() - piv[m].min()), '_rmin': int(r.min()), '_rmax': int(r.max()),
                      '_seed0': float(piv.loc[SINGLE_SEED, m]), '_seed0排名': int(rk.loc[SINGLE_SEED, m])})
    R['tableA'] = pd.DataFrame(rowsA)

    # ---- 三行式（十种子前 N ∪ 单种子前 N；仅作摘要）----
    s0 = piv.loc[SINGLE_SEED].sort_values(ascending=False)
    setB = list(mean.head(TOPN).index) + [m for m in s0.head(TOPN).index if m not in mean.head(TOPN).index]
    setB = [m for m in models if m in setB]                    # 按十种子排名排列
    R['modelsB'] = setB
    R['s0_order'] = [m for m in s0.index if m in setB]
    rowsB, diffB = [], {}
    for m in setB:
        d = df[df.model == m].sort_values('seed').set_index('seed')
        single = d.loc[SINGLE_SEED]
        rowsB.append({'模型': m, '协议': '单种子', **{n: f'{single[k]:.3f}' for k, n in COLS}})
        rowsB.append({'模型': m, '协议': '十种子', **{n: ms(d[k]) for k, n in COLS}})
        diffB[m] = {n: float(single[k] - d[k].mean()) for k, n in COLS}
        rowsB.append({'模型': m, '协议': '差值', **{n: f'{diffB[m][n]:+.3f}'.replace('-', '−') for k, n in COLS}})
    R['tableB'], R['diffB'] = pd.DataFrame(rowsB), diffB
    R['sdB'] = {m: {n: float(df[df.model == m][k].std()) for k, n in COLS} for m in setB}
    R['rankB_10'] = {m: int(rank10[m]) for m in setB}
    R['rankB_s0'] = {m: int(rk.loc[SINGLE_SEED, m]) for m in setB}

    # ---- 统计摘要 ----
    adj = []
    for i in range(len(models) - 1):
        a, b = models[i], models[i + 1]
        dseed = piv[a] - piv[b]
        adj.append(dict(a=a, b=b, d10=float(mean[a] - mean[b]), flips=int((dseed < 0).sum()), sd=float(dseed.std())))
    R['adjacent'] = pd.DataFrame(adj)
    pairs = []
    for a, b in itertools.combinations(models, 2):
        d10 = float(mean[a] - mean[b]); dseed = piv[a] - piv[b]
        pairs.append(dict(a=a, b=b, d10=d10, flips=int((np.sign(dseed) != np.sign(d10)).sum()),
                          p=float(stats.ttest_rel(piv[a], piv[b])[1])))
    pp = pd.DataFrame(pairs)
    pp['bin'] = pd.cut(pp.d10.abs(), bins=BIN_EDGES, right=False, labels=BIN_LABELS)
    R['pairs'] = pp
    R['bins'] = pp.groupby('bin', observed=False).agg(
        对数=('flips', 'size'),
        相反种子比例=('flips', lambda x: x.sum() / (len(x) * len(piv)) if len(x) else np.nan),
        至少翻转一次的对数=('flips', lambda x: int((x > 0).sum())))
    R['tau'] = {int(s): float(stats.kendalltau(rk.loc[s].reindex(models).values, rank10.reindex(models).values)[0])
                for s in piv.index}
    R['margin'] = {}
    for s in piv.index:
        v = piv.loc[s].sort_values(ascending=False)
        R['margin'][int(s)] = float(v.iloc[0] - v.iloc[1])
    top1, top3 = models[0], set(models[:3])
    kc = {}
    for k in range(1, len(piv)):
        h1 = h3 = tot = 0
        for comb in itertools.combinations(piv.index, k):
            mm = piv.loc[list(comb)].mean().sort_values(ascending=False)
            tot += 1; h1 += mm.index[0] == top1; h3 += set(mm.index[:3]) == top3
        kc[k] = (h1 / tot, h3 / tot, tot)
    R['kcurve'] = kc
    pa = df.pivot(index='seed', columns='model', values='accuracy')
    R['acc_champ_cnt'] = pa.idxmax(axis=1).value_counts()
    R['acc_top1'] = pa.mean().idxmax()
    if 'fold_std_macro_f1' in df:
        R['fold_sd'] = df.groupby('model').fold_std_macro_f1.mean()
    return R


def print_version(R):
    piv, models, mean = R['piv'], R['models'], R['mean']
    n = R['n_seed']
    L = ['随机种子统计摘要（论文图 3 数据；示例数据，默认超参数 / 免调参，分层五折，seed 0–9）', '',
         '【一行一模型：单种子 vs 十种子】']
    L.append(R['tableA'][['模型', '十种子 macro-F1', '十种子排名', '单种子 macro-F1 范围', '单种子排名范围', '单种子夺冠次数']]
             .to_string(index=False))
    L += ['', f'【三行式：模型 = 十种子前 {TOPN} 名 ∪ seed {SINGLE_SEED} 前 {TOPN} 名】']
    L.append(R['tableB'].to_string(index=False))
    L += ['', '===== 统计摘要 =====',
          '各种子冠军: ' + '，'.join(f'seed{s}={m}' for s, m in R['champ'].items()),
          '冠军分布: ' + '、'.join(f'{m} {c} 次' for m, c in R['champ_cnt'].items()),
          f'seed {SINGLE_SEED} 前 5: ' + ' > '.join(f'{m}({piv.loc[SINGLE_SEED, m]:.3f})'
                                                  for m in piv.loc[SINGLE_SEED].sort_values(ascending=False).index[:5]),
          '十种子 前 5: ' + ' > '.join(f'{m}({mean[m]:.3f})' for m in models[:5]), '',
          '相邻名次对（十种子均值差 / 单种子翻转次数 / 逐种子差值 SD）:']
    for r in R['adjacent'].itertuples():
        L.append(f'  {r.a:>18s} vs {r.b:<18s} Δ={r.d10:+.4f}  翻转 {r.flips}/{n}  SD={r.sd:.4f}')
    L += ['', '两两比较翻转率（按十种子均值差分档）:', R['bins'].round(3).to_string(), '',
          '前 7 名簇内两两（Δ十种子 / 翻转 / 配对 t 检验 P）:']
    top7 = models[:7]
    for r in R['pairs'].itertuples():
        if r.a in top7 and r.b in top7:
            L.append(f'  {r.a:>18s} vs {r.b:<18s} Δ={r.d10:+.4f}  翻转 {r.flips}/{n}  P={r.p:.4f}{stars(r.p)}')
    tau = list(R['tau'].values())
    L += ['', 'Kendall τ（单种子排序 vs 十种子排序）: ' + '，'.join(f'seed{s}={t:.3f}' for s, t in R['tau'].items()),
          f'  均值 {np.mean(tau):.3f}，范围 {min(tau):.3f}～{max(tau):.3f}',
          '单种子冠军领先第二名: ' + '，'.join(f'seed{s}={v:+.3f}' for s, v in R['margin'].items()),
          '', 'k 个种子时（枚举全部子集）冠军 / 前三名集合 与十种子一致的比例:']
    for k, (h1, h3, tot) in R['kcurve'].items():
        L.append(f'  k={k}: 冠军 {h1:.1%}  前三名集合 {h3:.1%}  （{tot} 个子集）')
    L += ['', f'Accuracy 排序: 十种子冠军 {R["acc_top1"]}；单种子冠军分布 ' +
          '、'.join(f'{m} {c} 次' for m, c in R['acc_champ_cnt'].items())]
    if 'fold_sd' in R:
        L += ['', '折间 SD / 种子间 SD:']
        for m in models:
            L.append(f'  {m:>18s} 种子间 {R["sd"][m]:.4f}  折间 {R["fold_sd"][m]:.4f}  比 {R["fold_sd"][m] / R["sd"][m]:.2f}')
    return '\n'.join(L)


def main():
    partial = '--partial' in sys.argv
    df = pd.read_csv(SRC)
    R = compute(df, partial=partial)
    R['tableA'][[c for c in R['tableA'].columns if not c.startswith('_')]].to_csv(
        OUT / '单种子vs十种子.csv', index=False, encoding='utf-8-sig')
    txt = print_version(R)
    (OUT / '随机种子统计摘要.txt').write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
