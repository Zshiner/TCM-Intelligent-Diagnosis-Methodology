# -*- coding: utf-8 -*-
"""补充实验公共模块：数据加载、模型工厂、指标计算。

数据：慢性结肠炎_清洗后.xlsx（真实世界中医证型数据，213 例 / 65 特征 / 7 证型）
本包提供的数据已完成清洗（剔除零方差特征、修正录入错误），可直接使用。
"""
from __future__ import annotations
import os, warnings
warnings.filterwarnings('ignore')
os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')

import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent   # 本实验目录（含 数据.xlsx、结果/、预测/）
DATA = ROOT / '数据.xlsx'
OUT  = ROOT / '结果'
FIG  = ROOT / '结果'
# 表格基础模型权重目录。优先级：环境变量 TCM_WEIGHTS > 本实验目录内 weights/ 目录。
# 若权重不存在，则回落为 None，由各库自行从 HuggingFace 下载（需联网）。
WEIGHTS = Path(os.environ.get('TCM_WEIGHTS', ROOT / 'weights'))
_CKPT_REL = {
    'tabpfn3': ('tabpfn_3', 'tabpfn-v3-classifier-v3_default.ckpt'),
    'tabicl':  ('tabicl',   'tabicl-classifier-v2-20260212.ckpt'),
    'tabdpt':  ('tabdpt',   'tabdpt1_2.safetensors'),
}


def ckpt(name):
    """返回本地权重路径；不存在则返回 None（触发库内置的自动下载）。"""
    sub, fn = _CKPT_REL[name]
    p = WEIGHTS / sub / fn
    return str(p) if p.exists() else None
SEEDS = list(range(10))
K = 5


def load_data():
    """返回 X(float ndarray), y(int ndarray), 特征名, 证型名"""
    df = pd.read_excel(DATA)
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    yv, names = pd.factorize(y)
    return X.values.astype(float), np.asarray(yv), list(X.columns), list(names)


# ---------------- 模型工厂 ----------------
def _sk():
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                                  AdaBoostClassifier, GradientBoostingClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import BernoulliNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    return dict(
        NaiveBayes=('中医文献常用', lambda: BernoulliNB()),
        DecisionTree=('中医文献常用', lambda: DecisionTreeClassifier(random_state=0)),
        KNN=('中医文献常用', lambda: KNeighborsClassifier(5)),
        SVM=('中医文献常用', lambda: SVC(probability=True, random_state=0)),
        LogisticRegression=('现代强基线', lambda: LogisticRegression(max_iter=2000)),
        RandomForest=('现代强基线', lambda: RandomForestClassifier(500, random_state=0, n_jobs=-1)),
        ExtraTrees=('现代强基线', lambda: ExtraTreesClassifier(500, random_state=0, n_jobs=-1)),
        AdaBoost=('现代强基线', lambda: AdaBoostClassifier(random_state=0)),
        GradientBoosting=('现代强基线', lambda: GradientBoostingClassifier(random_state=0)),
    )


def model_zoo(include_fm=True):
    """全部候选模型：{名称: (分组, 构造函数)}"""
    import lightgbm as lgb, xgboost as xgb
    from catboost import CatBoostClassifier
    z = _sk()
    z['XGBoost']  = ('现代强基线', lambda: xgb.XGBClassifier(tree_method='hist', random_state=0, verbosity=0))
    z['LightGBM'] = ('现代强基线', lambda: lgb.LGBMClassifier(verbose=-1, random_state=0))
    z['CatBoost'] = ('现代强基线', lambda: CatBoostClassifier(verbose=0, random_seed=0, allow_writing_files=False))
    if include_fm:
        z['TabPFN-v3'] = ('最新表格基础模型', _mk_tabpfn)
        z['TabICL']    = ('最新表格基础模型', _mk_tabicl)
        z['TabDPT']    = ('最新表格基础模型', _mk_tabdpt)
    return z


def _device(prefer='cuda'):
    try:
        import torch
        return prefer if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def _mk_tabpfn():
    from tabpfn import TabPFNClassifier
    kw = {'device': _device()}
    c = ckpt('tabpfn3')
    if c:
        kw['model_path'] = c
    return TabPFNClassifier(**kw)


def _mk_tabicl():
    from tabicl import TabICLClassifier
    kw = {'device': _device('cuda:0')}
    c = ckpt('tabicl')
    if c:
        kw['model_path'] = c
    return TabICLClassifier(**kw)


def _mk_tabdpt():
    # 注：TabDPT 的 scaled_dot_product_attention 内核在部分新架构 GPU（如 Blackwell）
    # 上不可用，且依赖 triton；本实验统一在 CPU 上运行该模型，结果不受影响。
    import torch
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    from tabdpt import TabDPTClassifier
    kw = {'device': 'cpu'}
    c = ckpt('tabdpt')
    if c:
        kw['model_weight_path'] = c
    return TabDPTClassifier(**kw)


# ---------------- 指标 ----------------
def metrics(y_true, y_pred, proba, classes, rare_idx):
    from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score,
                                 matthews_corrcoef, roc_auc_score, recall_score,
                                 precision_score, average_precision_score, log_loss)
    d = dict(
        macro_f1=f1_score(y_true, y_pred, average='macro', labels=classes, zero_division=0),
        macro_recall=recall_score(y_true, y_pred, average='macro', labels=classes, zero_division=0),
        macro_precision=precision_score(y_true, y_pred, average='macro', labels=classes, zero_division=0),
        micro_f1=f1_score(y_true, y_pred, average='micro', labels=classes, zero_division=0),
        weighted_f1=f1_score(y_true, y_pred, average='weighted', labels=classes, zero_division=0),
        accuracy=accuracy_score(y_true, y_pred),
        balanced_accuracy=balanced_accuracy_score(y_true, y_pred),
        mcc=matthews_corrcoef(y_true, y_pred),
        rare_f1=f1_score(y_true, y_pred, average=None, labels=classes, zero_division=0)[rare_idx],
        rare_recall=recall_score(y_true, y_pred, average=None, labels=classes, zero_division=0)[rare_idx],
        rare_precision=precision_score(y_true, y_pred, average=None, labels=classes, zero_division=0)[rare_idx],
    )
    per = f1_score(y_true, y_pred, average=None, labels=classes, zero_division=0)
    for i, c in enumerate(classes):
        d[f'f1_cls{c}'] = per[i]
    if proba is not None and proba.shape[1] == len(classes):
        Yb = np.eye(len(classes))[y_true]
        try:    d['auroc'] = roc_auc_score(Yb, proba, average='macro', multi_class='ovr')
        except Exception: d['auroc'] = np.nan
        try:    d['auprc'] = average_precision_score(Yb, proba, average='macro')
        except Exception: d['auprc'] = np.nan
        try:    d['logloss'] = log_loss(y_true, proba, labels=classes)
        except Exception: d['logloss'] = np.nan
        d['brier'] = float(np.mean(np.sum((proba - Yb) ** 2, axis=1)))
        d['ece']   = _ece(y_true, proba)
    return d


def _ece(y_true, proba, n_bins=10):
    conf = proba.max(1); pred = proba.argmax(1); acc = (pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1); e = 0.0
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.sum() > 0:
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_predict(make, Xtr, ytr, Xte):
    m = make(); m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    try:    proba = m.predict_proba(Xte)
    except Exception: proba = None
    return pred, proba
