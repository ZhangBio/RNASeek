from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score,r2_score
from scipy.stats import pearsonr, spearmanr
from benchrna.core.registry import register_metric

@register_metric("pearson")
def m_pearson(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return float("nan")
    return float(pearsonr(y_true, y_pred)[0])

@register_metric("pearsonr")
def m_pearsonr(y_true, y_pred) -> float:
    return m_pearson(y_true, y_pred)

@register_metric("spearman")
def m_spearman(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2:
        return float("nan")
    return float(spearmanr(y_true, y_pred)[0])

@register_metric("auc")
def m_auc(y_true, y_score) -> float:
    return float(roc_auc_score(y_true, y_score))

@register_metric("f1")
def m_f1(y_true, y_pred_label) -> float:
    return float(f1_score(y_true, y_pred_label, average="binary", zero_division=0))
    #return float(f1_score(y_true, y_pred_label, average="macro"))

@register_metric("acc")
def m_acc(y_true, y_pred_label) -> float:
    return float(accuracy_score(y_true, y_pred_label))

@register_metric("r2")
def m_r2(y_true, y_pred) -> float:
    return float(r2_score(y_true, y_pred, multioutput="uniform_average"))

@register_metric("pair_f1")
def m_pair_f1(y_true, y_pred):
    """
    y_true, y_pred: boolean numpy arrays of shape [N]
    (已经 flatten + mask 过滤后的)
    """
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    return float(2 * tp / (2 * tp + fp + fn + 1e-8))

@register_metric("mse")
def m_mse(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))

@register_metric("mae")
def m_mae(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))

@register_metric("top1_acc")
def m_top1_acc(y_true, y_pred_label) -> float:
    return float(accuracy_score(y_true, y_pred_label))

@register_metric("top2_acc")
def m_top2_acc(y_true, y_pred_label) -> float:
    return float(accuracy_score(y_true, y_pred_label))

@register_metric("topk_acc")
def m_topk_acc(y_true, y_pred_label) -> float:
    return float(accuracy_score(y_true, y_pred_label))

@register_metric("p_at_l")
def m_p_at_l(y_true, y_pred) -> float:
    return float("nan")

@register_metric("pl")
def m_pl(y_true, y_pred) -> float:
    return float("nan")

@register_metric("top_l_precision")
def m_top_l_precision(y_true, y_pred) -> float:
    return float("nan")

@register_metric("short_l5")
def m_short_l5(y_true, y_pred) -> float:
    return float("nan")

@register_metric("long_l5")
def m_long_l5(y_true, y_pred) -> float:
    return float("nan")
