"""Inici bulbar: un altre tipus de model ho faria millor? (exp14)

Pregunta directa per a la deglució (nutrició primer) a 6 mesos, en pacients d'inici bulbar. Es compara el
model de cinc estats de l'app (prediccions de validació creuada de l'exp13, mateixes visites i particions)
amb classificadors binaris de famílies diferents, entrenats amb les mateixes 45 variables:
  logística L2 · bosc aleatori · HistGradientBoosting · LightGBM · xarxa neuronal (MLP)
cadascun de dues maneres: amb tots els pacients, i només amb els d'inici bulbar (especialista).

Etiqueta binària: cas = nutrició primer en ≤6 mesos; control = cap esdeveniment en 6 mesos; la resta
(un altre esdeveniment abans o censura) no entra a l'entrenament, igual que a l'AUC. Validació creuada
de 5 particions per pacient, només entrenament. El test no es toca. Requereix l'exp13 fet.
    python -m experiments.exp14_bulbar_families
"""
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.anticipacio_app import FORM
from experiments.exp7_tuning import frame, paired_bootstrap
from src import features_pipeline as fp

OUT = Path("results/exp14_bulbar_families")
CACHE = Path("data_proc/exp13")
H = 6


def models():
    lin = lambda est: make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), est)
    return {
        "logistica": lambda: lin(LogisticRegression(C=0.1, max_iter=2000)),
        "bosc": lambda: make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      RandomForestClassifier(400, min_samples_leaf=20, n_jobs=-1, random_state=0)),
        "histgbm": lambda: HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300,
                                                          l2_regularization=1.0, random_state=0),
        "lightgbm": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15,
                                           min_child_samples=30, subsample=0.8, subsample_freq=1,
                                           colsample_bytree=0.8, verbose=-1, random_state=0),
        "mlp": lambda: lin(MLPClassifier((32, 16), alpha=1e-2, early_stopping=True, max_iter=500, random_state=0)),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle = fp.load_split_bundle("data_proc/train")
    rows = []
    for target in ["joint_nec", "joint_proc"]:
        z = np.load(CACHE / f"{target}.npz", allow_pickle=True)
        d = frame(bundle, target)
        assert (d.subject_id.to_numpy() == z["subject_id"]).all() and np.allclose(d["T"], z["T"].astype(float))
        case = (d.causa.eq(1) & d["T"].le(H)).to_numpy()
        label = case | d["T"].gt(H).to_numpy()
        bul = d.inici_bulbar.eq(1).to_numpy()
        preds = {}
        for name, make in models().items():
            for scope in ("tots", "nomes_bulbars"):
                p = np.full(len(d), np.nan)
                for fold in range(5):
                    tr = (d.fold != fold).to_numpy() & label & (bul if scope == "nomes_bulbars" else True)
                    va = (d.fold == fold).to_numpy() & bul
                    m = make().fit(d.loc[tr, FORM], case[tr])
                    p[va] = m.predict_proba(d.loc[va, FORM])[:, 1]
                preds[f"{name}/{scope}"] = p
                print(target, name, scope, flush=True)
        s = d[bul].reset_index(drop=True)
        base = z["base"][bul]
        auc0, cases = fp.auc_t(base[:, 0], s, 1, H)
        rows.append(dict(objectiu=target, model="cinc estats (app)", entrenament="tots", auc=auc0,
                         delta=0.0, delta_inf=0.0, delta_sup=0.0, pacients=s.subject_id.nunique(),
                         visites=len(s), casos=cases))
        for key, p in preds.items():
            new = base.copy()
            new[:, 0] = p[bul]
            ci = paired_bootstrap(s, base, new)["nut_6"]
            rows.append(dict(objectiu=target, model=key.split("/")[0], entrenament=key.split("/")[1],
                             auc=fp.auc_t(p[bul], s, 1, H)[0], delta=ci[0], delta_inf=ci[1], delta_sup=ci[2],
                             pacients=s.subject_id.nunique(), visites=len(s), casos=cases))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "metriques.tsv", sep="\t", index=False, float_format="%.4f")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
