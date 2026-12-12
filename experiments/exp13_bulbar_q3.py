"""Inici bulbar: el model sap ON és la deglució (Q3), però no QUANT DE TEMPS fa que hi és ni com de
de pressa ha baixat darrerament. El 71% de les visites bulbars ja són a Q3 = 3, i el problema és predir el
mes del pas de 3 a 2 (exploracio_bulbar/resultats/q3.tsv). Hipòtesi: variables d'historial bulbar ajuden.

Variables noves (només amb visites fins a la data de la visita, sense mirar el futur):
  q3_mesos_nivell  mesos des que Q3 va arribar al valor actual (o per sota)
  q3_mesos_le3     mesos des que Q3 va ser ≤3 per primer cop (NaN si mai)
  pend_Q3_120d     pendent de Q3 als darrers 120 dies
  pend_Q1, pend_Q2 pendents de parla i salivació
  perdua_bulbar    punts bulbars perduts des de la primera visita

Model de cinc estats de l'app (FORM, 45 variables) contra el mateix + aquestes 6, amb validació creuada
de 5 folds per pacient (només entrenament). El test no es toca. Ús:
    python -m experiments.exp13_bulbar_q3 fit       # 20 ajustos XGBoost, memòria cau privada
    python -m experiments.exp13_bulbar_q3 summary   # escriu results/exp13_bulbar_q3/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.anticipacio_app import FORM
from experiments.exp6_states import fit_states
from experiments.exp7_tuning import frame, paired_bootstrap
from src import features_pipeline as fp
from src.state_inference import predict_states

OUT = Path("results/exp13_bulbar_q3")
CACHE = Path("data_proc/exp13")
TARGETS = ["joint_nec", "joint_proc"]
NEW = ["q3_mesos_nivell", "q3_mesos_le3", "pend_Q3_120d", "pend_Q1", "pend_Q2", "perdua_bulbar"]
MES = fp.MES


def add_history(d, bundle):
    out = np.full((len(d), len(NEW)), np.nan)
    for sid, rows in d.groupby("subject_id").groups.items():
        g = bundle["fr_map"][sid]
        tt = g["t"].to_numpy(float)
        q3, q1, q2 = (g[c].to_numpy(float) for c in ("Q3_Swallowing", "Q1_Speech", "Q2_Salivation"))
        b3 = g["bulbar3"].to_numpy(float)
        for r in rows:
            L = d.at[r, "L"]
            m = (tt <= L) & ~np.isnan(q3)
            if m.any():
                tq, vq = tt[m], q3[m]
                cur = vq[-1]
                out[r, 0] = (L - tq[np.argmax(vq <= cur)]) / MES
                if (vq <= 3).any():
                    out[r, 1] = (L - tq[np.argmax(vq <= 3)]) / MES
            out[r, 2] = fp._pendent_win(tt, q3, L, win=120.0, minim=25.0)
            out[r, 3] = fp._pendent(tt, q1, L)
            out[r, 4] = fp._pendent(tt, q2, L)
            mb = (tt <= L) & ~np.isnan(b3)
            if mb.any():
                out[r, 5] = b3[mb][0] - b3[mb][-1]
    d[NEW] = out
    return d


def cols(first, both):
    return np.c_[first[:, 5, 0], first[:, 5, 1], first[:, 11, 0], first[:, 11, 1], both[:, 11]]


def fit():
    bundle = fp.load_split_bundle("data_proc/train")
    CACHE.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        dest = CACHE / f"{target}.npz"
        if dest.exists():
            print(target, "ja calculat", flush=True)
            continue
        d = add_history(frame(bundle, target), bundle)
        out = {k: np.full((len(d), 5), np.nan) for k in ("base", "hist")}
        for fold in range(5):
            tr, va = d[d.fold != fold], d[d.fold == fold]
            assert not set(tr.subject_id) & set(va.subject_id)
            for key, feats in (("base", FORM), ("hist", FORM + NEW)):
                first, both, _ = predict_states(fit_states(tr, feats), va, feats)
                out[key][va.index] = cols(first[:, :, 1:3], both)
            print(target, "fold", fold, flush=True)
        keep = ["subject_id", "fold", "T", "causa", "inici_bulbar", "Q3_Swallowing"]
        np.savez(dest, **out, **{k: d[k].to_numpy() for k in keep})


def summary():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in TARGETS:
        z = np.load(CACHE / f"{target}.npz", allow_pickle=True)
        d = pd.DataFrame({k: z[k] for k in ["subject_id", "fold", "T", "causa", "inici_bulbar", "Q3_Swallowing"]})
        groups = {"global": np.ones(len(d), bool), "bulbar": d.inici_bulbar.eq(1).to_numpy(),
                  "no_bulbar": d.inici_bulbar.eq(0).to_numpy(),
                  "bulbar_q3_3": (d.inici_bulbar.eq(1) & d.Q3_Swallowing.eq(3)).to_numpy()}
        for g, m in groups.items():
            s = d[m].reset_index(drop=True)
            ci = paired_bootstrap(s, z["base"][m], z["hist"][m])
            for key, (col, cause) in {"nut_6": (0, 1), "resp_6": (1, 2)}.items():
                auc_b, cases = fp.auc_t(z["base"][m, col], s, cause, 6)
                auc_h, _ = fp.auc_t(z["hist"][m, col], s, cause, 6)
                ece_b, pred_b, obs = fp.calib_ece_aj(z["base"][m, col], s, cause, 6)
                ece_h, pred_h, _ = fp.calib_ece_aj(z["hist"][m, col], s, cause, 6)
                rows.append(dict(objectiu=target, grup=g, metrica=key, pacients=s.subject_id.nunique(),
                                 visites=len(s), casos=cases, auc_base=auc_b, auc_hist=auc_h,
                                 delta=ci[key][0] if np.isfinite(ci[key][0]) else auc_h - auc_b,
                                 delta_inf=ci[key][1], delta_sup=ci[key][2],
                                 ece_base=ece_b, ece_hist=ece_h, predit_base=pred_b, predit_hist=pred_h,
                                 observat=obs))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "metriques.tsv", sep="\t", index=False, float_format="%.4f")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    {"fit": fit, "summary": summary}[sys.argv[1]]()
