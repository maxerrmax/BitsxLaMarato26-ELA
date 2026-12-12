"""Avaluació declarada del model de l'app al test històric (1.951 pacients), una sola vegada.

El model és exactament el paquet que fa servir l'app (`clinical_form.joblib`: cinc estats, 45 variables, entrenat
amb els 7.800 pacients d'entrenament amb els paràmetres congelats). Totes les decisions (variables, paràmetres,
etiquetes, mètriques) es van prendre abans amb la validació creuada. Aquí no es tria res: es calcula, s'escriu
i no es torna a executar. El fitxer `avaluacio_declarada.txt` s'obre en mode exclusiu abans de llegir el test.

Mètriques declarades, per a joint_proc i joint_nec:
  - AUC de nutrició primer i de respiració primer a 6 mesos, amb ECE per decils contra Aalen–Johansen;
  - AUC de l'ordre a 12 mesos, amb la censura dels solapaments (com a la validació creuada) i amb el punt mig
    (la xifra conservadora de results/sensibilitat_censura);
  - AUC de tots dos esdeveniments en 12 mesos;
  - els mateixos càlculs amb els camps de la demo (només FVC%), i els subgrups inici bulbar i Q3 = 4.

    python -m experiments.exp10_test_app --prova   # prova el codi amb 300 pacients d'entrenament; no escriu res
    python -m experiments.exp10_test_app            # avaluació declarada (falla si ja s'ha fet)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import sens_censura as sc
from experiments.anticipacio_app import FORM, validation_views
from experiments.exp4_joint import joint_landmarks
from experiments.exp6_data import transition_data
from experiments.exp9_robustesa import columns, describe
from src import features_pipeline as fp
from src import inference as inf
from src.state_inference import predict_states

OUT = Path("results/test_app")
DECLARACIO = """Avaluació declarada al test històric (data_proc/test, 1.951 pacients), una sola vegada.
Model: paquet de l'app clinical_form.joblib (cinc estats, 45 variables sense analítiques), entrenat amb els 7.800
pacients d'entrenament amb els paràmetres congelats (experiments/export_app.py --sense-analitiques).
Decisions preses abans, només amb validació creuada: variables (results/anticipacio_app), paràmetres
(results/exp7_tuning), política de censura (results/sensibilitat_censura). Cap selecció posterior.
Mètriques: les de la capçalera de experiments/exp10_test_app.py.
"""


def frames(bundle, target):
    d = joint_landmarks(bundle, target).sort_values(["subject_id", "L"]).reset_index(drop=True)
    transition_data(bundle, d, target)
    mid = sc.joint_landmarks(bundle, target, "punt_mig", fp.SEP_LANDMARK)
    sc.transition_data(bundle, mid, target, fp.SEP_LANDMARK)
    return d, mid


def evaluate(bundle, models, features):
    rows = []
    for target in ("joint_proc", "joint_nec"):
        model = models[target]["states"]
        d, mid = frames(bundle, target)
        for overlap, frame in (("censura", d), ("punt_mig", mid)):
            for view, x in validation_views(frame).items():
                first, both, _ = predict_states(model, x, features)
                P = columns(first, both)
                groups = {"global": np.ones(len(frame), bool)}
                if overlap == "censura" and view == "api":
                    groups.update(inici_bulbar=frame.inici_bulbar.eq(1).to_numpy(),
                                  q3_normal=frame.Q3_Swallowing.eq(4).to_numpy())
                for name, g in groups.items():
                    sub = frame[g].reset_index(drop=True)
                    row = dict(objectiu=target, solapaments=overlap, camps=view, grup=name,
                               visites=len(sub), pacients=sub.subject_id.nunique(), **describe(sub, P[g]))
                    if name == "global":
                        m = sc.metrics(sub, first[g], both[g])
                        row.update(auc_tots_dos=m["both_auc"], casos_tots_dos=m["both_cases"])
                    rows.append(row)
                print(target, overlap, view, flush=True)
    return pd.DataFrame(rows)


def report(r):
    lines = [DECLARACIO.strip(), "",
             "Resultats (IC95% per bootstrap de pacients, 1000 rèpliques, model fix):"]
    for target in ("joint_proc", "joint_nec"):
        lines.append(f"\n=== {target} ===")
        for _, x in r[r.objectiu.eq(target)].iterrows():
            head = f"{x.solapaments}/{x.camps}/{x.grup} ({x.pacients} pacients, {x.visites} visites)"
            txt = (f"  {head}: nutrició {x.auc_nut_6:.3f} [{x.lo_nut:.3f}-{x.hi_nut:.3f}] ({x.cases_nut} casos), "
                   f"respiració {x.auc_resp_6:.3f} [{x.lo_resp:.3f}-{x.hi_resp:.3f}] ({x.cases_resp} casos), "
                   f"ordre {x.auc_ordre:.3f} [{x.lo_ordre:.3f}-{x.hi_ordre:.3f}]")
            if pd.notna(x.get("auc_tots_dos")):
                txt += f", tots dos {x.auc_tots_dos:.3f}"
            txt += (f"; ECE {x.ece_nut_6:.3f}/{x.ece_resp_6:.3f}, predit/observat a 6 mesos "
                    f"{x.pred_nut_6:.3f}/{x.obs_nut_6:.3f} i {x.pred_resp_6:.3f}/{x.obs_resp_6:.3f}")
            lines.append(txt)
    cv = pd.read_csv("results/anticipacio_app/metriques.csv")
    cv = cv[cv.escenari.eq("api") & cv.grup.eq("global")].pivot(index="objectiu", columns="metrica",
                                                                    values="auc_sense_analitiques")
    lines += ["", "Referència de la validació creuada (results/anticipacio_app, mateix model, censura):"]
    lines += [f"  {t}: nutrició {cv.loc[t, 'nut']:.3f}, respiració {cv.loc[t, 'resp']:.3f}, "
              f"ordre {cv.loc[t, 'ordre']:.3f}, tots dos {cv.loc[t, 'tots_dos']:.3f}" for t in cv.index]
    import xgboost
    lines += ["", f"Entorn: Python {sys.version.split()[0]}, pandas {pd.__version__}, NumPy {np.__version__}, "
                  f"XGBoost {xgboost.__version__}."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prova", action="store_true")
    a = ap.parse_args()
    pkg = inf._load("clinical")
    assert pkg["version"] == 2 and list(pkg["features"]) == list(FORM), "Cal el paquet clinical_form.joblib"
    train = fp.load_split_bundle("data_proc/train")
    if a.prova:
        keep = set(train["pac"].index[:300])
        sub = dict(train)
        sub["pac"] = train["pac"].loc[list(keep)]
        r = evaluate(sub, pkg["models"], FORM)  # in-sample: només prova el codi
        print(r[["objectiu", "solapaments", "camps", "grup", "pacients"]].to_string())
        report(r)
        print("Prova correcta (xifres in-sample, sense valor). No s'ha escrit res.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "avaluacio_declarada.txt", "x", encoding="utf-8") as fh:
        fh.write(DECLARACIO)
    test = fp.load_split_bundle("data_proc/test")
    assert len(test["pac"]) == 1951 and train["pac"].index.intersection(test["pac"].index).empty
    r = evaluate(test, pkg["models"], FORM)
    r.to_csv(OUT / "metriques.csv", index=False)
    text = report(r)
    (OUT / "resum.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
