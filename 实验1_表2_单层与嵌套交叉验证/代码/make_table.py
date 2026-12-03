# -*- coding: utf-8 -*-
"""由 结果/逐种子结果.csv 生成论文表 2（普通 vs 嵌套交叉验证，预算 200，多指标 + 乐观偏差）。

输出：
  结果/表2.csv           机读版（均值 ± SD 文本）
  结果/表2_打印版.txt     终端/审阅用
"""
from __future__ import annotations
import os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy import stats
from common import OUT

SRC = OUT / '逐种子结果.csv'
COLS = [('macro_f1', 'macro-F1'), ('weighted_f1', 'weighted-F1'), ('accuracy', 'Accuracy'),
        ('macro_recall', 'macro-Recall'), ('macro_precision', 'macro-Precision')]
TUNED = ['SVM', 'RandomForest', 'LightGBM']
FM = ['TabPFN-v3', 'TabICL', 'TabDPT']
FLAT, NEST, REF = '普通交叉验证', '嵌套交叉验证', '免调参（参照）'


def ms(s, n=3):
    return f'{s.mean():.{n}f} ± {s.std():.{n}f}'


def main():
    df = pd.read_csv(SRC)
    rows, bias_rows = [], []

    for m in TUNED:
        f = df[(df.model == m) & (df.protocol == FLAT)].sort_values('seed')
        n = df[(df.model == m) & (df.protocol == NEST)].sort_values('seed')
        for label, d in [(FLAT, f), (NEST, n)]:
            r = {'模型': m, '协议': label}
            for k, name in COLS:
                r[name] = ms(d[k])
            rows.append(r)
        # 乐观偏差率（逐种子配对：(普通−嵌套)/嵌套），主指标 + 各指标
        r = {'模型': m, '协议': '乐观偏差'}
        for k, name in COLS:
            fv, nv = f[k].values, n[k].values
            diff = fv - nv                       # 绝对差：普通 − 嵌套
            _, p = stats.ttest_rel(fv, nv)
            star = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
            r[name] = f'{diff.mean():+.3f}{star}'
            if k == 'macro_f1':
                try:
                    _, pw = stats.wilcoxon(fv, nv)
                except Exception:
                    pw = np.nan
                bias_rows.append(dict(模型=m, 偏差均值=diff.mean(), 偏差SD=diff.std(),
                                      相对偏差率=diff.mean()/nv.mean()*100,
                                      配对t_p=p, Wilcoxon_p=pw, 普通更高的种子数=int((fv > nv).sum())))
        rows.append(r)

    t = pd.DataFrame(rows)
    t.to_csv(OUT / '表2.csv', index=False, encoding='utf-8-sig')

    # 打印版
    lines = ['表 2  普通交叉验证与嵌套交叉验证所报告的辨证性能（示例数据，TPE 搜索预算 200，'
             '10 个随机种子的均值 ± 标准差）', '']
    w0, w1, wc = 13, 14, 17
    head = f'{"模型":<{w0}}{"协议":<{w1}}' + ''.join(f'{n:>{wc}}' for _, n in COLS)
    lines.append(head); lines.append('─' * len(head))
    for i, r in t.iterrows():
        line = f'{r["模型"]:<{w0}}{r["协议"]:<{w1}}' + ''.join(f'{r[n]:>{wc}}' for _, n in COLS)
        lines.append(line)
        if r['协议'] == '乐观偏差':
            lines.append('')
    lines.append('─' * len(head))
    lines += ['注：普通交叉验证在 5 折上完成 TPE 超参数搜索，并以最优配置在这 5 折上的指标均值作为性能报告；',
              '    嵌套交叉验证外层 5 折估计性能、内层 5 折独立搜索超参数，报告 5 个外层折的均值。二者共用同一套',
              '    划分、搜索算法、预算与搜索空间。乐观偏差 = 普通 − 嵌套；Recall 与 Precision 均为各证型等权的宏平均；',
              '    * P<0.05，** P<0.01，*** P<0.001（10 种子配对 t 检验）。SVM / RandomForest / LightGBM',
              '    搜索空间分别为 4 / 6 / 9 维。']
    txt = '\n'.join(lines)
    (OUT / '表2_打印版.txt').write_text(txt, encoding='utf-8')
    print(txt)
    print('\n===== 主指标 macro-F1 乐观偏差率的统计检验 =====')
    print(pd.DataFrame(bias_rows).round(4).to_string(index=False))


if __name__ == '__main__':
    main()
