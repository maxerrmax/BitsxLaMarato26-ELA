"""Reproducció fidel del receptari de V0/V5 (codi original importat en mode de només lectura).

- V0: imputació per mediana + estandardització + regressió logística; regularització triada
  amb 3 folds interns i puntuació de Brier (`experiments.audio_compare.select`).
- V5: el mateix amb una còpia sorollosa (12–24 dB) de cada participant d'entrenament.
- Particions externes: StratifiedKFold(5, shuffle=True, random_state=42), com l'original.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import PRIV, TASKS, VOWELS, vocals_table
from experiments.audio_compare import fit, select  # codi original
from features import aggregate
from metrics import youden_threshold

A, I = "phonationA", "phonationI"
MASKS = {"vuit_tasques": TASKS, "cinc_vocals": VOWELS, "vocals_A_I": [A, I], "vocal_A": [A], "vocal_I": [I]}
# Variables de vocal que depenen de la durada del protocol (no transportables a Minsk)
PROTOCOL_AGG = ["vowel_mpt_mean", "vowel_mpt_max", "vowel_mpt_std", "vowel_silence_ratio_mean",
                "vowel_rms_decay_mean", "vowel_rms_decay_std"]
ACROSS_VOWEL_STD = ["vowel_mpt_std", "vowel_f0_mean_std", "vowel_rms_decay_std", "vowel_h1_h2_std"]


def masked_matrix(tasks_df: pd.DataFrame, ids, keep, cols, drop=()) -> np.ndarray:
    """Agrega només les tasques de `keep` i retorna la matriu amb l'ordre de columnes `cols`.

    Amb una sola vocal, les desviacions entre vocals no estan definides i es deixen NaN.
    Les columnes de `drop` es deixen NaN (s'imputaran amb la mediana d'entrenament).
    """
    agg = aggregate(tasks_df[tasks_df.ID.isin(set(ids))], keep).set_index("ID").reindex(list(ids))
    for c in cols:
        if c not in agg:
            agg[c] = np.nan
    if sum(t in VOWELS for t in keep) < 2:
        agg[ACROSS_VOWEL_STD] = np.nan
    agg[list(drop)] = np.nan
    return agg[cols].replace([np.inf, -np.inf], np.nan).to_numpy(float)


def vocals_q3():
    v = vocals_table()
    als = v.loc[v.Category.eq("ALS") & v.Q3_Swallowing.notna()].reset_index(drop=True)
    assert als.ID.is_unique and len(als) == 102
    return v, als, (als.Q3_Swallowing <= 2).to_numpy(int)


def load_tasks():
    return pd.read_pickle(PRIV / "vocals_dsp_clean.pkl"), pd.read_pickle(PRIV / "vocals_dsp_augment.pkl")


def splits(y, seed=42):
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def inner_threshold(model, x, y, ids, aug):
    """Llindar de màxima exactitud equilibrada amb prediccions internes (3 folds) de l'entrenament."""
    alpha = model[-1].alpha
    p = np.zeros(len(ids))
    for tr, va in StratifiedKFold(3, shuffle=True, random_state=21).split(ids, y[ids]):
        p[va] = fit(x, y, ids[tr], aug, alpha).predict_proba(x[ids[va]])[:, 1]
    return youden_threshold(y[ids], p)


def oof(x, y, aug=None, seed=42, alt: dict | None = None, thresholds=False):
    """Prediccions fora de mostra amb el receptari original. `alt` = matrius alternatives dels
    mateixos participants puntuades pel model del fold (models congelats amb entrada parcial)."""
    p = np.zeros(len(y))
    t = np.zeros(len(y))
    a = {k: np.zeros(len(y)) for k in (alt or {})}
    for tr, va in splits(y, seed):
        m = select(x, y, tr, aug)
        p[va] = m.predict_proba(x[va])[:, 1]
        if thresholds:
            t[va] = inner_threshold(m, x, y, tr, aug)
        for k, M in (alt or {}).items():
            a[k][va] = m.predict_proba(M[va])[:, 1]
    return p, t, a
