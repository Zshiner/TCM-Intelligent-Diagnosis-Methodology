# -*- coding: utf-8 -*-
"""由 结果/逐种子结果.csv 生成论文表 3（划分后增强 vs 划分前增强，默认超参数，4 指标 + 乐观偏差）。

表中「划分前增强」一行采用**仅以真实测试样本计算**的口径（结果 CSV 中的 '划分前增强·仅真实测试样本'）：
流程与研究者"先全量 SMOTE 再分折"的做法完全相同，只是评价时剔除测试折中的合成样本。
含合成测试样本的口径（'划分前增强'）、不增强、按原始样本分折 三组仅作为补充行输出到打印版。

输出：
  结果/表3.csv   机读版（均值±SD 文本）
  结果/表3_打印版.txt         终端/审阅用（含补充行与统计检验）
"""
from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from common import OUT

SRC = OUT / '逐种子结果.csv'
COLS = [('macro_f1', 'macro-F1'), ('accuracy', 'Accuracy'),
        ('macro_recall', 'macro-Recall'), ('macro_precision', 'macro-Precision')]
MODELS = ['SVM', 'RandomForest', 'LightGBM']
NONE, POST, PRE_ALL = '不增强', '划分后增强', '划分前增强'          # PRE_ALL：含合成测试样本（不进表）
PRE_REAL, PRE_ORIG = '划分前增强·仅真实测试样本', '划分前增强·按原始样本分折'
LABEL_PRE, BIAS = '划分前增强', '乐观偏差'                        # 表内标签


def ms(s, n=3):
    return f'{s.mean():.{n}f}±{s.std():.{n}f}'


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''


def sub(df, m, prot):
    return df[(df.model == m) & (df.protocol == prot)].sort_values('seed')


def bias_row(m, label, a, b):
    """a − b 的逐种子配对差：均值、配对 t 检验 P、a 更高的种子数"""
    r = {'模型': m, '协议': label}
    for k, name in COLS:
        diff = a[k].values - b[k].values
        r[name] = f'{diff.mean():+.3f}'
        r[name + '_P'] = stats.ttest_rel(a[k].values, b[k].values)[1]
        r[name + '_胜'] = int((diff > 0).sum())
    return r


def main():
    df = pd.read_csv(SRC)
    rows, stat = [], []
    for m in MODELS:
        none, post, pre_all, real, po = (sub(df, m, x) for x in (NONE, POST, PRE_ALL, PRE_REAL, PRE_ORIG))
        rows.append({'模型': m, '协议': POST, **{name: ms(post[k]) for k, name in COLS}})
        rows.append({'模型': m, '协议': LABEL_PRE, **{name: ms(real[k]) for k, name in COLS}})
        rows.append(bias_row(m, BIAS, real, post))
        f = 'macro_f1'
        stat.append(dict(模型=m,
                         真实样本虚高=(real[f].values - post[f].values).mean(),
                         真实样本虚高_P=stats.ttest_rel(real[f], post[f])[1],
                         Wilcoxon_P=stats.wilcoxon(real[f], post[f])[1],
                         含合成样本虚高=(pre_all[f].values - post[f].values).mean(),
                         含合成样本虚高_P=stats.ttest_rel(pre_all[f], post[f])[1],
                         按原始分折构造=(po[f].values - post[f].values).mean(),
                         增强净效=(post[f].values - none[f].values).mean(),
                         增强净效_P=stats.ttest_rel(post[f], none[f])[1],
                         罕见证F1_不增强=none['rare_f1'].mean(), 罕见证F1_划分后=post['rare_f1'].mean(),
                         罕见证F1_划分前真实样本=real['rare_f1'].mean(),
                         罕见证F1_划分前含合成=pre_all['rare_f1'].mean()))

    t = pd.DataFrame(rows)
    t[['模型', '协议'] + [n for _, n in COLS]].to_csv(OUT / '表3.csv', index=False, encoding='utf-8-sig')

    # ---- 打印版 ----
    lines = ['表 3  划分后与划分前数据增强（SMOTE）辨证性能对比（示例数据，默认超参数，10 个随机种子的均值±标准差）', '']
    w0, w1, wc = 13, 26, 17
    head = f'{"模型":<{w0}}{"协议":<{w1}}' + ''.join(f'{n:>{wc}}' for _, n in COLS)
    lines += [head, '─' * len(head)]
    for _, r in t.iterrows():
        vals = []
        for _, n in COLS:
            v = r[n]
            if r['协议'] == BIAS:
                v = f'{v}{stars(r[n + "_P"])}({int(r[n + "_胜"])}/10)'
            vals.append(v)
        lines.append(f'{r["模型"]:<{w0}}{r["协议"]:<{w1}}' + ''.join(f'{v:>{wc}}' for v in vals))
        if r['协议'] == BIAS:
            lines.append('')
    lines += ['─' * len(head),
              '注：划分后增强 = SMOTE 仅在每折训练子集内拟合，测试折全为真实样本（规范）；划分前增强 = 先对全量数据 SMOTE',
              '    再分折（违规），指标仅以测试折中的真实样本计算（剔除合成样本）。乐观偏差 = 划分前 − 划分后；',
              '    括号内为 10 种子中划分前更高的种子数；* P<0.05，** P<0.01，*** P<0.001（配对 t 检验）。', '',
              '===== 补充：主指标 macro-F1 的统计检验与罕见证型 F1（10 种子均值）=====']
    s = pd.DataFrame(stat)
    lines.append(s.round(4).to_string(index=False))
    lines += ['', '补充行（均值±SD，不进表）：']
    for m in MODELS:
        for prot, label in [(NONE, '不增强'), (PRE_ALL, '划分前增强·含合成测试样本'), (PRE_ORIG, '划分前增强·按原始样本分折')]:
            d = sub(df, m, prot)
            lines.append(f'{m:<{w0}}{label:<{w1}}' + ''.join(f'{ms(d[k]):>{wc}}' for k, _ in COLS))
    txt = '\n'.join(lines)
    (OUT / '表3_打印版.txt').write_text(txt, encoding='utf-8')
    print(txt)


if __name__ == '__main__':
    main()
