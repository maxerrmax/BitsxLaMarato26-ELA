"""Famílies de models i validació creuada niada per participant (una fila = una persona).

Selecció interna: totes les configuracions (família × hiperparàmetres) es comparen amb
l'AUC de predicció fora de mostra d'una validació creuada interna estratificada de 5 folds.
El llindar es tria amb les mateixes prediccions internes (màxima exactitud equilibrada).
"""
from __future__ import annotations

import warnings

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from xgboost import XGBClassifier

from metrics import youden_threshold

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)


def _pre():
    return [SimpleImputer(strategy="median"), StandardScaler()]


def zoo(seed: int = 0) -> dict:
    """Configuracions candidates: nom → estimador no ajustat."""
    c = {}
    for a in (0.1, 1.0, 10.0, 100.0):
        for l1 in (0.0, 0.5):
            c[f"logreg|alpha={a}|l1={l1}"] = make_pipeline(
                *_pre(), LogisticRegression(alpha=a, l1_ratio=l1, solver="saga" if l1 else "lbfgs", max_iter=5000))
    for d in (3, None):
        for leaf in (1, 5):
            c[f"rf|depth={d}|leaf={leaf}"] = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
                n_estimators=300, max_depth=d, min_samples_leaf=leaf, random_state=seed, n_jobs=1))
            c[f"et|depth={d}|leaf={leaf}"] = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesClassifier(
                n_estimators=300, max_depth=d, min_samples_leaf=leaf, random_state=seed, n_jobs=1))
    for d in (2, 3):
        for lr in (0.03, 0.1):
            c[f"xgb|depth={d}|lr={lr}"] = XGBClassifier(n_estimators=200, max_depth=d, learning_rate=lr,
                                                        subsample=.8, colsample_bytree=.8, random_state=seed,
                                                        n_jobs=1, verbosity=0)
    for C in (0.01, 0.1, 1.0):
        c[f"svm_lineal|C={C}"] = make_pipeline(*_pre(), CalibratedClassifierCV(
            LinearSVC(C=C, max_iter=20000), cv=3, method="sigmoid"))
    for C in (0.3, 1.0, 3.0):
        c[f"svm_rbf|C={C}"] = make_pipeline(*_pre(), CalibratedClassifierCV(
            SVC(C=C, gamma="scale"), cv=3, method="sigmoid"))
    return c


FAMILIES = ["logreg", "rf", "xgb", "svm_lineal", "svm_rbf", "et"]


def _oof(est, X, y, splits):
    p = np.zeros(len(y))
    for tr, va in splits:
        p[va] = clone(est).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    return p


def select(X, y, cfgs: dict, seed: int = 0, n_jobs: int = 6):
    """Tria la millor configuració amb CV interna i la reajusta amb totes les dades donades."""
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y))
    names = list(cfgs)
    oofs = joblib.Parallel(n_jobs=n_jobs)(joblib.delayed(_oof)(cfgs[n], X, y, splits) for n in names)
    aucs = np.array([roc_auc_score(y, o) for o in oofs])
    b = int(np.argmax(aucs))
    model = clone(cfgs[names[b]]).fit(X, y)
    return dict(model=model, name=names[b], thr=youden_threshold(y, oofs[b]), inner_auc=aucs[b],
                inner=dict(zip(names, aucs)))


def nested(X, y, cfgs: dict, repeats: int = 3, n_jobs: int = 6, X_ext: dict | None = None):
    """CV niada (5 folds externs × repeticions). Retorna prediccions fora de mostra per repetició.

    X_ext: matrius alternatives per als mateixos participants (p. ex. tasques emmascarades)
    que es puntuen amb el model del fold, sense reajustar res.
    """
    out = []
    for r in range(repeats):
        p = np.zeros(len(y))
        thr = np.zeros(len(y))
        alt = {k: np.zeros(len(y)) for k in (X_ext or {})}
        chosen = []
        for f, (tr, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42 + r).split(X, y)):
            s = select(X[tr], y[tr], cfgs, seed=100 * r + f, n_jobs=n_jobs)
            p[va] = s["model"].predict_proba(X[va])[:, 1]
            thr[va] = s["thr"]
            for k, M in (X_ext or {}).items():
                alt[k][va] = s["model"].predict_proba(M[va])[:, 1]
            chosen.append(s["name"])
        out.append(dict(p=p, thr=thr, alt=alt, chosen=chosen))
    return out
