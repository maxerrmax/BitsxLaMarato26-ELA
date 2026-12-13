"""Mètriques, intervals bootstrap per participant, proves de permutació i ECE."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, roc_auc_score)

N_BOOT = 2000


def ece(y, p, bins: int = 10) -> float:
    """Error de calibratge esperat amb intervals d'amplada fixa."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def point(y, p, thr: float) -> dict:
    y = np.asarray(y, int)
    p = np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    two = len(np.unique(y)) == 2
    return dict(auc=roc_auc_score(y, p) if two else np.nan,
                ap=average_precision_score(y, p) if two else np.nan,
                bal_acc=balanced_accuracy_score(y, yh) if two else np.nan,
                sens=tp / (tp + fn) if tp + fn else np.nan,
                spec=tn / (tn + fp) if tn + fp else np.nan,
                f1=f1_score(y, yh, zero_division=0), brier=brier_score_loss(y, p), ece=ece(y, p),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


KEYS = ["auc", "ap", "bal_acc", "sens", "spec", "f1", "brier", "ece"]


def boot_idx(y, n_boot=N_BOOT, seed=0):
    """Remostreig per participant estratificat per classe (cada fila és una persona)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for _ in range(n_boot):
        yield np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]


def evaluate(y, p, thr: float, n_boot=N_BOOT, seed=0) -> dict:
    """Mètriques puntuals + IC95% percentil per bootstrap de participants."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    t = np.broadcast_to(np.asarray(thr, float), p.shape)  # llindar únic o un per participant (per fold)
    out = point(y, p, t)
    samples = np.array([[point(y[i], p[i], t[i])[k] for k in KEYS] for i in boot_idx(y, n_boot, seed)])
    lo, hi = np.nanquantile(samples, [.025, .975], axis=0)
    for k, a, b in zip(KEYS, lo, hi):
        out[k + "_lo"], out[k + "_hi"] = a, b
    out.update(n=len(y), pos=int(y.sum()), thr=float(np.mean(t)))
    return out


def paired_auc_diff(y, p1, p2, n_boot=N_BOOT, seed=0) -> dict:
    """Diferència d'AUC (p1 − p2) amb bootstrap aparellat per participant."""
    y = np.asarray(y, int)
    d = roc_auc_score(y, p1) - roc_auc_score(y, p2)
    s = np.array([roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]) for i in boot_idx(y, n_boot, seed)])
    lo, hi = np.quantile(s, [.025, .975])
    return dict(delta_auc=d, lo=lo, hi=hi, p_bilateral=float(min(1, 2 * min((s <= 0).mean(), (s >= 0).mean()))))


def perm_auc(y, p, n_perm=N_BOOT, seed=0) -> float:
    """p unilateral de l'AUC observada amb etiquetes permutades (model fix)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, int)
    obs = roc_auc_score(y, p)
    null = np.array([roc_auc_score(rng.permutation(y), p) for _ in range(n_perm)])
    return float((1 + (null >= obs).sum()) / (1 + n_perm))


def youden_threshold(y, p) -> float:
    """Llindar que maximitza l'exactitud equilibrada (només amb dades d'entrenament)."""
    y, p = np.asarray(y, int), np.asarray(p, float)
    cand = np.unique(p)
    ba = [balanced_accuracy_score(y, (p >= t).astype(int)) for t in cand]
    return float(cand[int(np.argmax(ba))])


def fmt(row, k) -> str:
    return f"{row[k]:.3f} [{row[k + '_lo']:.3f}–{row[k + '_hi']:.3f}]"


def table(rows) -> pd.DataFrame:
    return pd.DataFrame(rows)
