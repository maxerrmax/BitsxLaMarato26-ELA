"""
exp4_fuites_q3.py - Quant del rendiment ve de Q3 (que també defineix l'etiqueta) i de variables de registre?

Nomes 5-fold CV dins data_proc/train/ (no toca test). Per a gastro_proc i joint_proc compara:
  v5_full            tal com està
  sense_Q3           treu Q3_Swallowing i pend_Q3
  sense_bulbar_deriv treu també bulbar3, pendents/acceleració bulbar, bulbar_ratio, dfs_inici
  sense_bulbar_tot   treu també Q1_Speech i Q2_Salivation (cap informació bulbar de l'ALSFRS)
  sense_registre     v5_full sense escala_R, branca_activa, riluzole, n_visites, mesos_estudi
I a més de l'AUC global, l'AUC dins dels pacients d'inici bulbar i espinal (treu l'efecte case-mix).

Us (des de l'arrel):
    python experiments/exp4_fuites_q3.py --data-proc data_proc --n-jobs 8
Surt: results/experiments/exp4_fuites/fuites_q3.csv, fuites_q3.txt, fig_fuites_q3.png
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from experiments.exp1_feature_ablation import make_hgb_small, make_logistic  # noqa: E402
from src.features_pipeline import (  # noqa: E402
    FEATURE_SETS,
    auc_t,
    build_landmarks,
    calib_ece_aj,
    eval_cv_5fold,
    load_split_bundle,
)

warnings.filterwarnings("ignore")

FULL = list(FEATURE_SETS["v5_full"])
TREU = {
    "v5_full": [],
    "sense_Q3": ["Q3_Swallowing", "pend_Q3"],
    "sense_bulbar_deriv": ["Q3_Swallowing", "pend_Q3", "bulbar3", "pend_bulbar", "pend_bulbar_90d",
                           "accel_bulbar", "bulbar_ratio", "dfs_inici"],
    "sense_bulbar_tot": ["Q3_Swallowing", "pend_Q3", "bulbar3", "pend_bulbar", "pend_bulbar_90d",
                         "accel_bulbar", "bulbar_ratio", "dfs_inici", "Q1_Speech", "Q2_Salivation"],
    "sense_registre": ["escala_R", "branca_activa", "riluzole", "n_visites", "mesos_estudi"],
}
TARGETS = {"gastro_proc": (3, (1,)), "joint_proc": (4, (1, 2, 3))}
NOM_CAUSA = {"gastro_proc": {1: "gastrostomia"}, "joint_proc": {1: "nutricio", 2: "respiracio", 3: "mort"}}


def _una(target, variant, model, lm):
    feats = [c for c in FULL if c not in TREU[variant]]
    n_cl, causes = TARGETS[target]
    mk = (lambda: make_logistic(feats)) if model == "logistic" else make_hgb_small
    res = eval_cv_5fold(mk, lm, feats, n_classes=n_cl, causes=causes)
    oof = res["oof"]
    rows = []
    bul = lm["inici_bulbar"].to_numpy()
    for k in causes:
        for t in (6, 12):
            r = {"target": target, "variant": variant, "model": model, "n_feats": len(feats),
                 "causa": NOM_CAUSA[target][k], "mesos": t}
            r["auc"], r["n_casos"] = auc_t(oof[:, t - 1, k], lm, k=k, t=t)
            r["ece"], r["pred"], r["obs_aj"] = calib_ece_aj(oof[:, t - 1, k], lm, k=k, t=t)
            for nom, m in (("bulbar", bul == 1), ("espinal", bul == 0)):
                r[f"auc_{nom}"], r[f"n_casos_{nom}"] = auc_t(oof[m, t - 1, k], lm[m], k=k, t=t)
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-proc", default="data_proc")
    ap.add_argument("--out-dir", default="results/experiments/exp4_fuites")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    bundle = load_split_bundle(os.path.join(a.data_proc, "train"))
    lms = {t: build_landmarks(bundle, target=t, censor_mode="mid") for t in TARGETS}
    for t, lm in lms.items():
        print(f"{t}: {len(lm)} landmarks, {lm['subject_id'].nunique()} pacients", flush=True)

    tasques = [(t, v, m) for t in TARGETS for v in TREU for m in ("logistic", "hgb_small")]
    out = Parallel(n_jobs=a.n_jobs, verbose=5)(delayed(_una)(t, v, m, lms[t]) for t, v, m in tasques)
    df = pd.DataFrame([r for rows in out for r in rows])
    base = df[df.variant == "v5_full"].set_index(["target", "model", "causa", "mesos"])["auc"]
    df["delta_auc"] = df["auc"] - df.set_index(["target", "model", "causa", "mesos"]).index.map(base).to_numpy()
    df.to_csv(os.path.join(a.out_dir, "fuites_q3.csv"), index=False)

    with open(os.path.join(a.out_dir, "fuites_q3.txt"), "w", encoding="utf-8") as fh:
        fh.write("=== EXP4: pes de Q3 / informació bulbar i de les variables de registre (5-fold CV, train) ===\n")
        for (t, m), g in df.groupby(["target", "model"], sort=False):
            fh.write(f"\n{t} · {m}\n")
            fh.write(g[["variant", "causa", "mesos", "auc", "delta_auc", "auc_bulbar", "auc_espinal", "ece", "pred", "obs_aj"]]
                     .round(4).to_string(index=False) + "\n")
        fh.write("\nLectura: si sense_Q3 perd poc (<0,02), el model no viu de la proximitat al llindar Q3<=1. "
                 "auc_bulbar és l'AUC dins dels pacients d'inici bulbar: la xifra clínicament més exigent.\n")
    print(open(os.path.join(a.out_dir, "fuites_q3.txt"), encoding="utf-8").read())

    sub = df[(df.mesos == 6) & (df.model == "hgb_small")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, (nom_col, titol) in zip(axes, (("auc", "Tots els pacients"), ("auc_bulbar", "Només inici bulbar"))):
        for i, ((t, c), g) in enumerate(sub.groupby(["target", "causa"], sort=False)):
            g = g.set_index("variant").loc[list(TREU)]
            ax.plot(g[nom_col].to_numpy(), range(len(TREU)), "o-", label=f"{t}: {c}", ms=5)
        ax.set_yticks(range(len(TREU)), list(TREU))
        ax.invert_yaxis()
        ax.set_title(titol)
        ax.set_xlabel("AUC 6 mesos (5-fold CV, HGB)")
        ax.grid(axis="x", color="0.9")
    axes[1].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "fig_fuites_q3.png"), dpi=200)
    print("Fitxers a", a.out_dir)


if __name__ == "__main__":
    main()
