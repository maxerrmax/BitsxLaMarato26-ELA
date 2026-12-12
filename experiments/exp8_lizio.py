"""Comparació amb Lizio 2026 (AF-PM) sobre les mateixes visites que el model de l'app. Només data_proc/train.

Executar després de `experiments.exp7_tuning` (reutilitza les prediccions fora de fold de la configuració 0,
que és el model de cinc estats de l'app amb 45 variables).

- Visites de joint_proc amb FVC% de com a màxim 120 dies abans, edat i subescala bulbar.
- Desenllaç: gastrostomia deduïda com a primer esdeveniment en 6 mesos (casos) contra visites lliures
  d'esdeveniments als 6 mesos (controls), la mateixa definició que la resta de l'AUC del projecte.
- Lizio publicat: coeficients de la taula 3 (intercept 3,324; edat 0,073; bulbar −0,694; FVC% −0,032).
- Lizio reajustat: logística amb les mateixes 3 variables, ajustada a cada fold amb els altres quatre
  (visites amb el desenllaç conegut). Separa l'efecte del calibratge de l'efecte de les variables.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from experiments.exp5_intervals import auc_samples
from experiments.exp7_tuning import CACHE, frame
from src import features_pipeline as fp

OUT = Path("results/exp8_lizio")
COEF = (3.324, 0.073, -0.694, -0.032)
VARS = ["edat", "bulbar3", "fvc_pct"]


def main(reps=1000):
    bundle = fp.load_split_bundle("data_proc/train")
    d = frame(bundle, "joint_proc")
    ours = np.load(CACHE / "joint_proc_0.npy")[:, 0]
    keep = (d[VARS].notna().all(axis=1) & d.dies_fvc.le(120)).to_numpy()
    d, ours = d[keep].reset_index(drop=True), ours[keep]
    case = (d.causa.eq(1) & d["T"].le(6)).to_numpy()
    known = case | d["T"].gt(6).to_numpy()
    z = COEF[0] + sum(c * d[v] for c, v in zip(COEF[1:], VARS))
    published = 1 / (1 + np.exp(-z.to_numpy()))
    refit = np.full(len(d), np.nan)
    for fold in range(5):
        tr = (d.fold != fold).to_numpy() & known
        va = (d.fold == fold).to_numpy()
        m = LogisticRegression(max_iter=1000).fit(d.loc[tr, VARS], case[tr])
        refit[va] = m.predict_proba(d.loc[va, VARS])[:, 1]
    scores = {"lizio_publicat": published, "lizio_reajustat": refit, "app_5estats_45var": ours}
    groups = {"global": np.ones(len(d), bool), "inici_bulbar": d.inici_bulbar.eq(1).to_numpy(),
              "inici_espinal": d.inici_bulbar.eq(0).to_numpy(), "q3_normal": d.Q3_Swallowing.eq(4).to_numpy()}
    rng = np.random.default_rng(42)
    rows = []
    for name, g in groups.items():
        sel = g & known
        sub = d[sel]
        patients, idx = np.unique(sub.subject_id, return_inverse=True)
        w = np.vstack([np.ones((1, len(patients)), int),
                       rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=reps)])
        y = case[sel]
        auc = {k: auc_samples(y, s[sel], w[:, idx]) for k, s in scores.items()}
        row = dict(grup=name, visites=int(sel.sum()), pacients=len(patients), visites_cas=int(y.sum()),
                   pacients_cas=sub.subject_id[y].nunique())
        for k, a in auc.items():
            row[f"auc_{k}"] = a[0]
            row[f"lo_{k}"], row[f"hi_{k}"] = np.nanquantile(a[1:], [.025, .975])
        for ref in ("lizio_publicat", "lizio_reajustat"):
            delta = auc["app_5estats_45var"] - auc[ref]
            row[f"delta_vs_{ref}"] = delta[0]
            row[f"delta_lo_vs_{ref}"], row[f"delta_hi_vs_{ref}"] = np.nanquantile(delta[1:], [.025, .975])
        if name == "global":
            for k, s in scores.items():
                ece, pred, obs = fp.calib_ece_aj(s[g], d[g], 1, 6)
                row[f"ece_{k}"], row[f"pred_{k}"] = ece, pred
            row["observat_aj"] = obs
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "lizio.csv", index=False)
    g = r.iloc[0]
    lines = [
        "Lizio 2026 (AF-PM) contra el model de cinc estats de l'app (45 variables), mateixes visites de joint_proc.",
        "Visites amb FVC% <=120 dies, edat i subescala bulbar. Cas: gastrostomia deduïda primer en 6 mesos; "
        "control: lliure d'esdeveniments als 6 mesos. Prediccions fora de fold (5 folds per pacient, només train).",
        f"IC95% per bootstrap de pacients ({reps} rèpliques), models fixos.", "",
        f"Global: {int(g.visites)} visites de {int(g.pacients)} pacients, {int(g.pacients_cas)} pacients amb el cas.",
        f"  Lizio publicat:  AUC {g.auc_lizio_publicat:.3f} [{g.lo_lizio_publicat:.3f}-{g.hi_lizio_publicat:.3f}], "
        f"risc mitjà predit {g.pred_lizio_publicat:.3f} contra {g.observat_aj:.3f} observat (Aalen-Johansen), ECE {g.ece_lizio_publicat:.3f}",
        f"  Lizio reajustat: AUC {g.auc_lizio_reajustat:.3f} [{g.lo_lizio_reajustat:.3f}-{g.hi_lizio_reajustat:.3f}], "
        f"ECE {g.ece_lizio_reajustat:.3f}",
        f"  App (5 estats):  AUC {g.auc_app_5estats_45var:.3f} [{g.lo_app_5estats_45var:.3f}-{g.hi_app_5estats_45var:.3f}], "
        f"ECE {g.ece_app_5estats_45var:.3f}",
        "", "Diferència d'AUC app - Lizio reajustat per subgrups:"]
    for _, x in r.iterrows():
        lines.append(f"  {x.grup:14s} ({int(x.pacients_cas)} pacients cas): {x.delta_vs_lizio_reajustat:+.3f} "
                     f"[{x.delta_lo_vs_lizio_reajustat:+.3f}, {x.delta_hi_vs_lizio_reajustat:+.3f}]; "
                     f"app {x.auc_app_5estats_45var:.3f}, Lizio reajustat {x.auc_lizio_reajustat:.3f}")
    lines += ["", "Lizio es va desenvolupar en una cohort clínica amb un 52,5% de PEG a 6 mesos i sense riscos competitius:",
              "la comparació avalua el transport de la seva fórmula a PRO-ACT, no la qualitat del seu estudi."]
    (OUT / "resum.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
