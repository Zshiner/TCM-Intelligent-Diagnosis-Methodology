# -*- coding: utf-8 -*-
"""论文图 3：随机种子造成的辨证性能波动——每模型一列的"雨云图"（横向布局为论文定稿版）。

数据：结果/默认_逐种子.csv（15 模型 × 10 种子 × 分层五折，默认超参数 / 免调参；种子只控制数据划分）。
数字经 seed_stats.compute() 统一计算，与 结果/随机种子统计摘要.txt 一致。

每列（一个模型，按十种子均值从左到右降序）：
  左半：半边小提琴（核密度估计）—— variant='violin'；或箱线（四分位距与中位数，须线到最小/最大值）—— variant='box'
  中线：十种子均值（实心点）± 95% 置信区间（bootstrap，10 000 次重采样）；空心菱形 = seed 0 的结果
  右半：10 个种子各自的结果（抖动散点）
列顶标注：该模型在 10 个单种子实验中的排名范围（最好～最差）。

输出：图/图3_随机种子_violin_横向.png / .pdf（论文用），结果/图3_数据.csv
      加 --alt 参数另输出纵向小提琴版与箱线版（备选，不进论文）。
"""
from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
from scipy.stats import gaussian_kde
from common import OUT, ROOT
from seed_stats import compute, SRC, SINGLE_SEED

FIG = ROOT / '图'
NAME = '图3_随机种子'
FM = '最新表格基础模型'
COLORS = {'中医文献常用': '#8c8c8c', '现代强基线': '#3b6fb6', FM: '#d1452c'}
FAMILY_LABEL = {'中医文献常用': '中医文献常用基线', '现代强基线': '现代强基线', FM: '表格基础模型（免调参）'}
INK, INK2, GRID = '#222222', '#555555', '#dddddd'
N_BOOT = 10000
plt.rcParams.update({'font.family': ['Arial', 'Microsoft YaHei', 'SimHei'], 'axes.unicode_minus': False,
                     'font.size': 8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6})


def boot_ci(vals, rng, n=N_BOOT):
    idx = rng.randint(0, len(vals), size=(n, len(vals)))
    means = vals[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def draw(variant='violin', family_legend=False):
    """纵向布局（备选）：模型在纵轴。variant：'violin' 或 'box'；family_legend：图例中是否列出三个模型族"""
    df = pd.read_csv(SRC)
    R = compute(df)
    piv, models, mean, sd, rk = R['piv'], R['models'], R['mean'], R['sd'], R['rank_by_seed']
    group = df.drop_duplicates('model').set_index('model')['group']
    n_seed, n_model = len(piv), len(models)
    y = {m: n_model - 1 - i for i, m in enumerate(models)}          # 最优在上
    rng = np.random.RandomState(0)

    fig, ax = plt.subplots(figsize=(10.5 / 2.54, 11.2 / 2.54))
    rows = []
    for m in models:
        vals = piv[m].values.astype(float); yi = y[m]; c = COLORS[group[m]]
        lo, hi = boot_ci(vals, rng)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        if variant == 'box':
            ax.add_patch(Rectangle((q1, yi + 0.06), q3 - q1, 0.36, facecolor=c, alpha=0.22, edgecolor=c, lw=0.6, zorder=1))
            ax.plot([med, med], [yi + 0.06, yi + 0.42], color=c, lw=1.0, zorder=2)
            ax.plot([vals.min(), q1], [yi + 0.24, yi + 0.24], color=c, lw=0.6, zorder=1)
            ax.plot([q3, vals.max()], [yi + 0.24, yi + 0.24], color=c, lw=0.6, zorder=1)
        else:
            kde = gaussian_kde(vals)
            xs = np.linspace(vals.min(), vals.max(), 120)
            dens = kde(xs); dens = dens / dens.max() * 0.42
            ax.fill_between(xs, yi + 0.04, yi + 0.04 + dens, color=c, alpha=0.28, lw=0, zorder=1)
            ax.plot(xs, yi + 0.04 + dens, color=c, lw=0.6, zorder=2)
        ax.scatter(vals, yi - 0.24 + rng.uniform(-0.15, 0.15, n_seed), s=10, color=c, alpha=0.8,
                   edgecolors='white', linewidths=0.3, zorder=3)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=1.3, zorder=4, solid_capstyle='butt')
        ax.scatter(mean[m], yi, s=16, color=INK, zorder=5)
        ax.scatter(piv.loc[SINGLE_SEED, m], yi, marker='D', s=26, facecolors='white', edgecolors=INK,
                   linewidths=0.8, zorder=6)
        r = rk[m]
        ax.text(1.015, yi, f'{r.min()}～{r.max()}', transform=mtransforms.blended_transform_factory(ax.transAxes, ax.transData),
                fontsize=6.8, color=INK2, va='center', ha='left')
        rows.append(dict(模型=m, 分组=group[m], 十种子均值=mean[m], 种子间SD=sd[m], CI95下=lo, CI95上=hi,
                         中位数=med, Q1=q1, Q3=q3, 最小=vals.min(), 最大=vals.max(), 极差=vals.max() - vals.min(),
                         seed0=piv.loc[SINGLE_SEED, m], 十种子排名=R['rank10'][m], 单种子排名最好=r.min(), 单种子排名最差=r.max()))
    ax.text(1.015, n_model - 0.25, '单种子\n排名范围', transform=mtransforms.blended_transform_factory(ax.transAxes, ax.transData),
            fontsize=6.8, color=INK2, va='bottom', ha='left', linespacing=1.1)

    ax.set_yticks([y[m] for m in models]); ax.set_yticklabels(models, fontsize=7.5)
    for tick, m in zip(ax.get_yticklabels(), models):
        if group[m] == FM:
            tick.set_fontweight('bold')
    ax.set_ylim(-0.6, n_model - 0.4)
    ax.set_xlim(piv.values.min() - 0.015, piv.values.max() + 0.015)
    ax.set_xlabel('macro-F1（分层五折均值）')
    ax.grid(axis='x', color=GRID, lw=0.5, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    dist_label = '箱线：四分位距、中位数与全距' if variant == 'box' else '半边小提琴：核密度估计'
    handles = ([Patch(facecolor=COLORS[g], alpha=0.35, edgecolor=COLORS[g], label=FAMILY_LABEL[g]) for g in COLORS]
               if family_legend else [])
    handles += [Line2D([], [], marker='o', ls='', color=INK2, ms=2.8, alpha=0.8, label='单个随机种子（10 个）'),
                Line2D([], [], marker='o', ls='-', color=INK, ms=3.6, lw=1.3, label='十种子均值 ± 95% CI（bootstrap）'),
                Line2D([], [], marker='D', ls='', markerfacecolor='white', markeredgecolor=INK, ms=4.5, label=f'seed {SINGLE_SEED}'),
                Patch(facecolor='#bbbbbb', alpha=0.5, edgecolor='#999999', label=dist_label)]
    ax.legend(handles=handles, loc='upper left', fontsize=6.3, frameon=False, handletextpad=0.5, borderaxespad=0.3,
              labelspacing=0.4)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{NAME}_{variant}_纵向.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)
    out = pd.DataFrame(rows)
    print('已输出', FIG / f'{NAME}_{variant}_纵向.png')
    return out


def draw_landscape(variant='violin', family_legend=False):
    """横向布局（论文定稿）：模型在横轴（按十种子均值降序），macro-F1 在纵轴。
    每列左半为半边小提琴（或箱线），中线为十种子均值 ± 95% CI 与 seed 0 菱形，右半为 10 个种子的散点；
    列顶标注该模型在 10 个单种子实验中的排名范围。输出 图/图3_随机种子_{variant}_横向.png/.pdf"""
    df = pd.read_csv(SRC)
    R = compute(df)
    piv, models, mean, sd, rk = R['piv'], R['models'], R['mean'], R['sd'], R['rank_by_seed']
    group = df.drop_duplicates('model').set_index('model')['group']
    n_seed, n_model = len(piv), len(models)
    rng = np.random.RandomState(0)

    fig, ax = plt.subplots(figsize=(17 / 2.54, 8.8 / 2.54))
    ymin, ymax = piv.values.min() - 0.015, piv.values.max() + 0.015
    ytop = ymax + 0.028                                              # 列顶标注所在高度
    rows = []
    for i, m in enumerate(models):
        vals = piv[m].values.astype(float); c = COLORS[group[m]]
        lo, hi = boot_ci(vals, rng)
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        if variant == 'box':
            ax.add_patch(Rectangle((i - 0.42, q1), 0.36, q3 - q1, facecolor=c, alpha=0.22, edgecolor=c, lw=0.6, zorder=1))
            ax.plot([i - 0.42, i - 0.06], [med, med], color=c, lw=1.0, zorder=2)
            ax.plot([i - 0.24, i - 0.24], [vals.min(), q1], color=c, lw=0.6, zorder=1)
            ax.plot([i - 0.24, i - 0.24], [q3, vals.max()], color=c, lw=0.6, zorder=1)
        else:
            kde = gaussian_kde(vals)
            ys = np.linspace(vals.min(), vals.max(), 120)
            dens = kde(ys); dens = dens / dens.max() * 0.42
            ax.fill_betweenx(ys, i - 0.04 - dens, i - 0.04, color=c, alpha=0.28, lw=0, zorder=1)
            ax.plot(i - 0.04 - dens, ys, color=c, lw=0.6, zorder=2)
        ax.scatter(i + 0.24 + rng.uniform(-0.15, 0.15, n_seed), vals, s=10, color=c, alpha=0.8,
                   edgecolors='white', linewidths=0.3, zorder=3)
        ax.plot([i, i], [lo, hi], color=INK, lw=1.3, zorder=4, solid_capstyle='butt')
        ax.scatter(i, mean[m], s=16, color=INK, zorder=5)
        ax.scatter(i, piv.loc[SINGLE_SEED, m], marker='D', s=26, facecolors='white', edgecolors=INK,
                   linewidths=0.8, zorder=6)
        r = rk[m]
        ax.text(i, ytop, f'{r.min()}～{r.max()}', fontsize=6.5, color=INK2, ha='center', va='center')
        rows.append(dict(模型=m, 分组=group[m], 十种子均值=mean[m], 种子间SD=sd[m], CI95下=lo, CI95上=hi,
                         中位数=med, Q1=q1, Q3=q3, 最小=vals.min(), 最大=vals.max(), 极差=vals.max() - vals.min(),
                         seed0=piv.loc[SINGLE_SEED, m], 十种子排名=R['rank10'][m], 单种子排名最好=r.min(), 单种子排名最差=r.max()))
    ax.text(1.006, ytop, '单种子\n排名范围', transform=mtransforms.blended_transform_factory(ax.transAxes, ax.transData),
            fontsize=6.5, color=INK2, va='center', ha='left', linespacing=1.1)
    ax.axhline(ymax + 0.006, color=GRID, lw=0.5, zorder=0)           # 标注行与数据区之间的分隔线

    ax.set_xticks(range(n_model)); ax.set_xticklabels(models, fontsize=7.5, rotation=40, ha='right', rotation_mode='anchor')
    for tick, m in zip(ax.get_xticklabels(), models):
        if group[m] == FM:
            tick.set_fontweight('bold')
    ax.set_xlim(-0.75, n_model - 0.25)
    ax.set_ylim(ymin, ytop + 0.02)
    ax.set_ylabel('macro-F1（分层五折均值）')
    ax.set_yticks(np.arange(0.35, 0.70, 0.05))
    ax.grid(axis='y', color=GRID, lw=0.5, zorder=0)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(axis='x', length=0)
    dist_label = '箱线：四分位距、中位数与全距' if variant == 'box' else '半边小提琴：核密度估计'
    handles = ([Patch(facecolor=COLORS[g], alpha=0.35, edgecolor=COLORS[g], label=FAMILY_LABEL[g]) for g in COLORS]
               if family_legend else [])
    handles += [Line2D([], [], marker='o', ls='', color=INK2, ms=2.8, alpha=0.8, label='单个随机种子（10 个）'),
                Line2D([], [], marker='o', ls='-', color=INK, ms=3.6, lw=1.3, label='十种子均值 ± 95% CI（bootstrap）'),
                Line2D([], [], marker='D', ls='', markerfacecolor='white', markeredgecolor=INK, ms=4.5, label=f'seed {SINGLE_SEED}'),
                Patch(facecolor='#bbbbbb', alpha=0.5, edgecolor='#999999', label=dist_label)]
    ax.legend(handles=handles, loc='upper right', bbox_to_anchor=(1.0, 0.93), fontsize=6.3, frameon=False,
              handletextpad=0.5, borderaxespad=0.3, labelspacing=0.4)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'{NAME}_{variant}_横向.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / f'{NAME}_数据.csv'.replace(NAME, '图3'), index=False, encoding='utf-8-sig')
    print('已输出', FIG / f'{NAME}_{variant}_横向.png')
    return out


if __name__ == '__main__':
    out = draw_landscape('violin')            # 论文定稿版：横向布局，小提琴，图例不列模型族
    if '--alt' in sys.argv:
        draw('violin')                        # 纵向版（备选）
        draw('box')                           # 箱线版（备选）
    print(out.round(4).to_string(index=False))
