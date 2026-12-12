"""Cerca d'hiperparàmetres del model de cinc estats de l'app (45 variables). Només data_proc/train.

Disseny per no inflar la xifra: la configuració es tria amb els folds 0-2 (selecció) i es confirma
amb els folds 3-4 (confirmació), que no han intervingut en la tria. Cada fold es prediu amb un model
entrenat amb els altres quatre, com a la validació creuada habitual. El test no es toca.

    python -m experiments.exp7_tuning fit <index>     # una configuració (array de Slurm)
    python -m experiments.exp7_tuning summary         # tria i confirmació amb bootstrap de pacients
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.anticipacio_app import FORM
from experiments.exp5_intervals import auc_samples
from experiments.exp6_data import joint_landmarks, transition_data
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src.state_inference import predict_states

OUT = Path("results/exp7_tuning")
CACHE = Path("data_proc/exp7")  # prediccions per visita: es queden a la màquina de càlcul
TARGETS = ["joint_proc", "joint_nec"]
SEL, CONF = (0, 1, 2), (3, 4)
BASELINE = dict(max_depth=4, min_child_weight=100, n_estimators=250, learning_rate=0.05)
GRID = [BASELINE] + [dict(max_depth=d, min_child_weight=w, n_estimators=n, learning_rate=lr)
                     for d, w, (n, lr) in itertools.product([3, 4, 5, 6], [30, 100, 300],
                                                           [(250, .05), (500, .05), (800, .03)])
                     if (d, w, n) != (4, 100, 250)]


def frame(bundle, target):
    d = joint_landmarks(bundle, target).sort_values(["subject_id", "L"]).reset_index(drop=True)
    transition_data(bundle, d, target)
    assert d.subject_id.map(bundle["pac"].fold).eq(d.fold).all()
    return d


def metrics(d, nut6, resp6, nut12, resp12, both12):
    out = dict(auc_nut_6=fp.auc_t(nut6, d, 1, 6)[0], auc_resp_6=fp.auc_t(resp6, d, 2, 6)[0],
               ece_nut_6=fp.calib_ece_aj(nut6, d, 1, 6)[0], ece_resp_6=fp.calib_ece_aj(resp6, d, 2, 6)[0])
    m = (d.causa.isin([1, 2]) & (d["T"] <= 12)).to_numpy()
    out["order_auc"] = roc_auc_score(d.causa[m] == 2, resp12[m] / (nut12[m] + resp12[m]))
    event = d["next"].isin([1, 2]) & (d.after <= 12)
    negative = (d["T"] > 12) | (d.causa == 3) | (d.after > 12) | (d["next"] == 3)
    known = (event | negative).to_numpy()
    out["both_auc"] = roc_auc_score(event[known], both12[known])
    return out


def fit(index):
    params = GRID[index]
    bundle = fp.load_split_bundle("data_proc/train")
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in TARGETS:
        d = frame(bundle, target)
        pred = np.full((len(d), 5), np.nan)
        for fold in range(5):
            tr, va = d[d.fold != fold], d[d.fold == fold]
            assert not set(tr.subject_id) & set(va.subject_id)
            first, both, _ = predict_states(fit_states(tr, FORM, params), va, FORM)
            pred[va.index] = np.c_[first[:, 5, 1], first[:, 5, 2], first[:, 11, 1], first[:, 11, 2], both[:, 11]]
            print(target, index, "fold", fold, flush=True)
        np.save(CACHE / f"{target}_{index}.npy", pred)
        for name, folds in [("sel", SEL), ("conf", CONF), ("tots", range(5))]:
            g = d.fold.isin(folds).to_numpy()
            rows.append(dict(config=index, target=target, part=name, **params,
                             **metrics(d[g], *pred[g].T)))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"grid_{index:02d}.csv", index=False)


def paired_bootstrap(d, ref, new, reps=1000, seed=42):
    """IC95% de la diferència d'AUC (nou - referència) remostrejant pacients, amb els models fixos."""
    defs = {"nut_6": (0, 1, 6), "resp_6": (1, 2, 6)}
    patients, idx = np.unique(d.subject_id, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones((1, len(patients)), int),
                   rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=reps)])
    out = {}
    for key, (col, cause, h) in defs.items():
        case = (d.causa.eq(cause) & d["T"].le(h)).to_numpy()
        known = case | d["T"].gt(h).to_numpy()
        a = [auc_samples(case[known], p[known, col], w[:, idx[known]]) for p in (ref, new)]
        out[key] = a[1] - a[0]
    m = (d.causa.isin([1, 2]) & d["T"].le(12)).to_numpy()
    y = (d.causa[m] == 2).to_numpy()
    a = [auc_samples(y, p[m, 3] / (p[m, 2] + p[m, 3]), w[:, idx[m]]) for p in (ref, new)]
    out["ordre"] = a[1] - a[0]
    return {k: (v[0], *np.nanquantile(v[1:], [.025, .975])) for k, v in out.items()}


def summary():
    grid = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("grid_*.csv"))], ignore_index=True)
    grid.to_csv(OUT / "grid.csv", index=False)
    auc = ["auc_nut_6", "auc_resp_6", "order_auc"]
    sel = grid[grid.part.eq("sel")].assign(score=lambda g: g[auc].mean(axis=1))
    score = sel.groupby("config").score.mean().sort_values(ascending=False)
    best = int(score.index[0])
    bundle = fp.load_split_bundle("data_proc/train")
    lines = [f"Configuracions provades: {grid.config.nunique()}. Criteri de tria: mitjana de les AUC de nutrició "
             "a 6 mesos, respiració a 6 mesos i ordre a 12 mesos, als dos objectius, només als folds 0-2.",
             f"Referència (app actual): {json.dumps(GRID[0])}",
             f"Millor als folds de selecció: config {best} {json.dumps(GRID[best])} "
             f"(puntuació {score.iloc[0]:.4f} contra {score.loc[0]:.4f}).", "",
             "Confirmació als folds 3-4 (no usats per triar). Diferència d'AUC nou - referència [IC95% bootstrap de pacients]:"]
    for target in TARGETS:
        d = frame(bundle, target)
        g = d.fold.isin(CONF).to_numpy()
        ref, new = (np.load(CACHE / f"{target}_{i}.npy")[g] for i in (0, best))
        for key, (est, lo, hi) in paired_bootstrap(d[g].reset_index(drop=True), ref, new).items():
            lines.append(f"  {target} {key}: {est:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    cols = ["config", "target", "max_depth", "min_child_weight", "n_estimators", "learning_rate", *auc,
            "both_auc", "ece_nut_6", "ece_resp_6"]
    conf = grid[grid.part.eq("conf") & grid.config.isin([0, best])][cols]
    lines += ["", "Mètriques als folds de confirmació:", conf.round(4).to_string(index=False), "",
              "Rànquing als folds de selecció (10 primeres):", score.head(10).round(4).to_string()]
    (OUT / "resum.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(int(sys.argv[2]))
    elif sys.argv[1] == "list":
        print(len(GRID))
    else:
        summary()
