# -*- coding: utf-8 -*-
"""论文图 2：超参数调优对 12 个可调模型辨证性能与排序的影响（默认超参数 vs 嵌套调优，预算 50，10 个随机种子）。

(a) 连点图（dumbbell）：每个模型 默认超参数（空心）→ 嵌套调优（实心），连线颜色编码方向与显著性
    （蓝 = 显著提升，朱红 = 显著下降，灰 = 无显著差异；10 种子配对 t 检验，P<0.05）；
    淡色小点为 10 个种子的逐种子值（小样本应展示个体数据点）；右侧单独一列对齐的 Δ 与显著性。
(b) 名次坡度图（slope chart）：默认 → 调优 的名次连线，直观显示"调优重排了模型排序"。

版式按 Nature 双栏规格：宽 183 mm，Arial 5–7 pt（中文字形回退到微软雅黑），面板字母 8 pt 粗体，
Okabe–Ito 色盲友好配色，不用网格线，文字一律黑色；输出 600 dpi PNG + 嵌入 TrueType 的矢量 PDF。
输出：图/图2_参数调优深度_{metric}.png/.pdf；结果/图2_数据_{metric}.csv
论文采用 macro_f1 版本；micro_f1 版本为备用图（Micro-F1 在单标签多分类下等于 Accuracy）。
"""
from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from common import OUT, ROOT

FIG = ROOT / '图'
SRC_C = OUT / '默认_逐种子.csv'
SRC_E = OUT / '调优_逐种子.csv'
UP, DOWN, NS = '#0072B2', '#D55E00', '#8C8C8C'          # Okabe–Ito：蓝、朱红；灰
LABEL = {'micro_f1': 'Micro-F1', 'macro_f1': 'macro-F1'}
plt.rcParams.update({
    'font.family': ['Arial', 'Microsoft YaHei', 'SimHei'],   # 字形级回退：西文 Arial，中文雅黑
    'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 7,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.unicode_minus': False,
    'pdf.fonttype': 42, 'ps.fonttype': 42,                     # 嵌入 TrueType，期刊可编辑
})
MM = 1 / 25.4


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def load(metric):
    C = pd.read_csv(SRC_C); E = pd.read_csv(SRC_E)
    rows = []
    for m in sorted(E.model.unique()):
        d = C[C.model == m].sort_values('seed')[metric].values
        t = E[E.model == m].sort_values('seed')[metric].values
        rows.append(dict(model=m, default=d.mean(), tuned=t.mean(), delta=(t - d).mean(),
                         delta_sd=(t - d).std(ddof=1), p=stats.ttest_rel(t, d)[1], wins=int((t > d).sum()),
                         default_seeds=d, tuned_seeds=t))
    R = pd.DataFrame(rows).set_index('model')
    R['rank_default'] = R.default.rank(ascending=False).astype(int)
    R['rank_tuned'] = R.tuned.rank(ascending=False).astype(int)
    R['color'] = [NS if p >= 0.05 else (UP if d > 0 else DOWN) for p, d in zip(R.p, R.delta)]
    return R.sort_values('tuned')                                   # 绘图自下而上，故顶部为调优后最高


def draw(metric='macro_f1'):
    R = load(metric); lab = LABEL[metric]
    FIG.mkdir(exist_ok=True)
    n = len(R); y = np.arange(n)
    fig = plt.figure(figsize=(183 * MM, 96 * MM))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.55, 0.36, 1.45], wspace=0.06,
                          left=0.135, right=0.985, top=0.9, bottom=0.17)
    ax, axd, ax2 = (fig.add_subplot(gs[i]) for i in range(3))
    rng = np.random.default_rng(0)

    # ---------------- (a) 连点图 ----------------
    for yi, (m, r) in zip(y, R.iterrows()):
        jit = rng.uniform(-0.2, 0.2, size=len(r.default_seeds))
        ax.scatter(r.default_seeds, yi + jit, s=5, facecolors='none', edgecolors=r.color, linewidths=0.4, alpha=0.45, zorder=1)
        ax.scatter(r.tuned_seeds, yi + jit, s=5, color=r.color, alpha=0.35, linewidths=0, zorder=1)
        ax.plot([r.default, r.tuned], [yi, yi], color=r.color, lw=1.6, solid_capstyle='round', zorder=2)
        ax.scatter(r.default, yi, s=30, facecolors='white', edgecolors=r.color, linewidths=1.2, zorder=3)
        ax.scatter(r.tuned, yi, s=30, color=r.color, linewidths=0, zorder=4)
    ax.set_yticks(y); ax.set_yticklabels(R.index)
    ax.set_ylim(-0.7, n - 0.3)
    lo = min(R.default_seeds.apply(min).min(), R.tuned_seeds.apply(min).min())
    hi = max(R.default_seeds.apply(max).max(), R.tuned_seeds.apply(max).max())
    ax.set_xlim(np.floor(lo * 20) / 20 - 0.01, np.ceil(hi * 20) / 20 + 0.005)
    ax.set_xlabel(f'{lab}（10 个随机种子；小点为逐种子值，大点为均值）')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', markerfacecolor='white', markeredgecolor='#333333', markersize=5, label='默认超参数'),
                       Line2D([], [], marker='o', ls='', color='#333333', markersize=5, label='嵌套调优（TPE 预算 50）'),
                       Line2D([], [], color=UP, lw=1.6, label='显著提升'),
                       Line2D([], [], color=DOWN, lw=1.6, label='显著下降'),
                       Line2D([], [], color=NS, lw=1.6, label='无显著差异')],
              loc='upper left', bbox_to_anchor=(-0.02, -0.14), ncol=5, fontsize=6, frameon=False,
              handlelength=1.3, columnspacing=0.8, handletextpad=0.4)

    # ---------------- Δ 列（独立坐标轴，黑字；显著者加粗）----------------
    axd.set_ylim(ax.get_ylim()); axd.set_xlim(0, 1); axd.axis('off')
    axd.text(0.0, n - 0.05, 'Δ（调优 − 默认）', fontsize=6.5, ha='left', va='bottom')
    for yi, (m, r) in zip(y, R.iterrows()):
        txt = f'{r.delta:+.3f}'.replace('-', '−') + ('' if r.p >= 0.05 else ' ' + stars(r.p))
        axd.text(0.0, yi, txt, fontsize=6.5, ha='left', va='center', fontweight='bold' if r.p < 0.05 else 'normal')

    # ---------------- (b) 名次坡度图 ----------------
    for m, r in R.iterrows():
        y0, y1 = n - r.rank_default, n - r.rank_tuned            # 名次 1 在最上
        ax2.plot([0, 1], [y0, y1], color=r.color, lw=1.4, solid_capstyle='round', zorder=2)
        ax2.scatter([0, 1], [y0, y1], s=14, color=r.color, zorder=3, linewidths=0)
        ax2.text(-0.07, y0, f'{r.rank_default}  {m}', ha='right', va='center', fontsize=6.5)
        ax2.text(1.07, y1, f'{m}  {r.rank_tuned}', ha='left', va='center', fontsize=6.5)
    ax2.set_xlim(-1.35, 2.35); ax2.set_ylim(-0.7, n - 0.3)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(['默认超参数', '嵌套调优'], fontsize=7)
    ax2.tick_params(axis='x', length=0, pad=3)
    ax2.set_yticks([])
    for s in ('top', 'right', 'left', 'bottom'):
        ax2.spines[s].set_visible(False)
    ax2.text(0.5, n - 0.05, f'名次（按 {lab} 均值；1 在上）', ha='center', va='bottom', fontsize=6.5)

    fig.text(0.005, 0.965, 'a', fontsize=8, fontweight='bold', ha='left', va='top')
    fig.text(ax2.get_position().x0 + 0.01, 0.965, 'b', fontsize=8, fontweight='bold', ha='left', va='top')
    for ext in ('png', 'pdf'):
        fig.savefig(FIG / f'图2_参数调优深度_{metric}.{ext}', dpi=600 if ext == 'png' else None)
    plt.close(fig)

    out = R.drop(columns=['default_seeds', 'tuned_seeds']).sort_values('tuned', ascending=False)
    out.to_csv(OUT / f'图2_数据_{metric}.csv', encoding='utf-8-sig')
    print(f'===== {lab}：默认 → 调优（按调优后降序）=====')
    print(out.round(4).to_string())
    return out


if __name__ == '__main__':
    draw('micro_f1')
    draw('macro_f1')
    print('\n图已输出到', FIG)
