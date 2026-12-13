"""Experiment C — model auxiliar ELA vs control entrenat només amb VOC-ALS i congelat abans
d'avaluar-lo a Minsk (validació externa sense recalibratge).

Conjunts pre-especificats (cap selecció amb dades de Minsk):
- acustica: 66 variables comunes (28 DSP × {A, I} + 5 Praat × {A, I}), protocol harmonitzat.
- demografia: edat i sexe.
- acustica_demografia: les dues coses.
- praat: només les 10 mesures Praat clàssiques (sensibilitat).
- totes_vocals (només intern): 59 DSP de les 8 tasques + 55 Praat del full de càlcul.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json  # noqa: E402

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402

import cohorts  # noqa: E402
from common import FIG, MET, MODELS, ORIG_MODELS, PRIV, TAB, provenance, save_tsv, setup_dirs, vocals_table  # noqa: E402
from metrics import evaluate, paired_auc_diff, perm_auc  # noqa: E402
from models import FAMILIES, nested, select, zoo  # noqa: E402
from recipe import MASKS, masked_matrix  # noqa: E402

REPEATS = 3


def main():
    setup_dirs()
    v, m, ac = cohorts.load(True)
    _, mn, _ = cohorts.load(False)  # Minsk sense harmonitzar (sensibilitat)
    y, ym = v.als.to_numpy(int), m.als.to_numpy(int)
    praat = [c for c in ac if c.startswith("praat_")]
    sets = {"acustica": ac, "demografia": cohorts.DEMO, "acustica_demografia": ac + cohorts.DEMO, "praat": praat}
    # Conjunt complet intern (no transportable)
    vt = vocals_table()
    cols59 = joblib.load(ORIG_MODELS / "voice.joblib")["cols"]
    X59 = masked_matrix(pd.read_pickle(PRIV / "vocals_dsp_clean.pkl"), vt.ID, MASKS["vuit_tasques"], cols59)
    Xall = np.c_[X59, vt[vt.attrs["praat_cols"]].to_numpy(float)]
    assert (vt.ID.to_numpy() == v.ID.to_numpy()).all()
    cfgs = zoo()
    rows, frozen, ext_scores, int_scores = [], {}, {}, {}
    for name in ["totes_vocals"] + list(sets):
        X = Xall if name == "totes_vocals" else v[sets[name]].to_numpy(float)
        res = nested(X, y, cfgs, repeats=REPEATS)
        aucs = [roc_auc_score(y, r["p"]) for r in res]
        r0 = res[0]
        int_scores[name] = r0["p"]
        rows.append(dict(conjunt=name, avaluacio="intern VOC-ALS (CV niada)", n_variables=X.shape[1],
                         auc_mitjana_repeticions=np.mean(aucs), auc_de_repeticions=np.std(aucs),
                         configs_triades=";".join(sorted(set(sum([r["chosen"] for r in res], [])))),
                         **evaluate(y, r0["p"], r0["thr"])))
        print(name, "intern", np.round(aucs, 3), flush=True)
        if name == "totes_vocals":
            continue
        # Selecció final i congelació amb tot VOC-ALS
        s = select(X, y, cfgs, seed=7)
        frozen[name] = s
        joblib.dump(dict(model=s["model"], features=sets[name], config=s["name"], llindar=s["thr"],
                         entrenat_amb="VOC-ALS (153 participants)", objectiu="ELA vs control",
                         proveniencia=provenance()), MODELS / f"expC_{name}.joblib")
        for tag, mm in (("extern Minsk (harmonitzat)", m), ("extern Minsk (sense harmonitzar)", mn)):
            if name == "demografia" and "sense" in tag:
                continue
            p = s["model"].predict_proba(mm[sets[name]].to_numpy(float))[:, 1]
            ext_scores[(name, tag)] = p
            rows.append(dict(conjunt=name, avaluacio=tag, n_variables=X.shape[1], config_congelada=s["name"],
                             auc_intern_cv_seleccio=s["inner_auc"], p_permutacio=perm_auc(ym, p),
                             **evaluate(ym, p, s["thr"])))
        print(name, "extern", s["name"], round(roc_auc_score(ym, ext_scores[(name, 'extern Minsk (harmonitzat)')]), 3), flush=True)
    res = pd.DataFrame(rows)
    save_tsv(res, TAB / "expC_metriques.tsv")

    # Sensibilitat: millor configuració dins de cada família (seleccionada només amb VOC-ALS)
    fam = []
    for name in ("acustica", "acustica_demografia"):
        X = v[sets[name]].to_numpy(float)
        for f in FAMILIES:
            s = select(X, y, {k: c for k, c in cfgs.items() if k.split("|")[0] == f}, seed=7)
            p = s["model"].predict_proba(m[sets[name]].to_numpy(float))[:, 1]
            fam.append(dict(conjunt=name, familia=f, config=s["name"], auc_intern_cv=s["inner_auc"],
                            **evaluate(ym, p, s["thr"], n_boot=1000)))
    fam = pd.DataFrame(fam)
    save_tsv(fam, TAB / "expC_per_familia.tsv")

    # Comparacions aparellades a Minsk
    H = "extern Minsk (harmonitzat)"
    comp = [dict(comparacio="acustica − demografia", **paired_auc_diff(ym, ext_scores[("acustica", H)], ext_scores[("demografia", H)])),
            dict(comparacio="acustica_demografia − demografia", **paired_auc_diff(ym, ext_scores[("acustica_demografia", H)], ext_scores[("demografia", H)])),
            dict(comparacio="acustica_demografia − acustica", **paired_auc_diff(ym, ext_scores[("acustica_demografia", H)], ext_scores[("acustica", H)])),
            dict(comparacio="acustica harmonitzat − sense harmonitzar", **paired_auc_diff(ym, ext_scores[("acustica", H)], ext_scores[("acustica", "extern Minsk (sense harmonitzar)")]))]
    comp = pd.DataFrame(comp)
    save_tsv(comp, TAB / "expC_comparacions.tsv")

    # Subgrups a Minsk (model acústic congelat)
    sub = []
    p = ext_scores[("acustica", H)]
    med = np.median(m.age)
    for lab, mask in (("dones", m.male == 0), ("homes", m.male == 1),
                      (f"edat < {med:.0f}", m.age < med), (f"edat ≥ {med:.0f}", m.age >= med)):
        mask = mask.to_numpy()
        if len(np.unique(ym[mask])) == 2:
            sub.append(dict(subgrup=lab, **evaluate(ym[mask], p[mask], frozen["acustica"]["thr"], n_boot=1000)))
    # Sensibilitat amb l'edat i el sexe de la taula clínica (discrepàncies del CSV)
    m2 = m.copy()
    al = m2.als == 1
    m2.loc[al, "age"] = m2.loc[al, "age_table"].astype(float)
    m2.loc[al, "male"] = (m2.loc[al, "sex_table"].str.lower() == "m").astype(int)
    for name in ("demografia", "acustica_demografia"):
        pp = frozen[name]["model"].predict_proba(m2[sets[name]].to_numpy(float))[:, 1]
        sub.append(dict(subgrup=f"{name}: edat/sexe de la taula clínica", **evaluate(ym, pp, frozen[name]["thr"], n_boot=1000)))
    sub = pd.DataFrame(sub)
    save_tsv(sub, TAB / "expC_subgrups.tsv")

    # Descomposició de la pèrdua
    g = lambda c, a: res[(res.conjunt == c) & (res.avaluacio == a)].auc.iloc[0]  # noqa: E731
    dec = dict(auc_intern_totes=g("totes_vocals", "intern VOC-ALS (CV niada)"),
               auc_intern_comunes=g("acustica", "intern VOC-ALS (CV niada)"),
               auc_extern_comunes=g("acustica", H))
    dec["perdua_per_variables"] = dec["auc_intern_totes"] - dec["auc_intern_comunes"]
    dec["perdua_per_poblacio"] = dec["auc_intern_comunes"] - dec["auc_extern_comunes"]
    (MET / "expC_descomposicio.json").write_text(json.dumps(dec, indent=2))
    # Prediccions agregades no identificatives per a l'experiment E (Minsk és públic)
    pd.DataFrame({f"{k[0]}|{k[1]}": v_ for k, v_ in ext_scores.items()}).assign(als=ym).to_pickle(
        cohorts.PROC / "expC_puntuacions_minsk.pkl")
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(res[["conjunt", "avaluacio", "auc", "auc_lo", "auc_hi", "ap", "bal_acc", "sens", "spec", "brier", "ece", "thr"]].round(3).to_string(index=False))
        print(fam[["conjunt", "familia", "config", "auc_intern_cv", "auc", "auc_lo", "auc_hi"]].round(3).to_string(index=False))
        print(comp.round(3).to_string(index=False))
        print(sub[["subgrup", "n", "pos", "auc", "auc_lo", "auc_hi", "bal_acc"]].round(3).to_string(index=False))
        print(dec)

    # Figures: ROC, PR i calibratge
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.8))
    colors = {"acustica": "#c0392b", "demografia": "#7f8c8d", "acustica_demografia": "#8e44ad", "praat": "#16a085"}
    for name, col in colors.items():
        for scores, yy, ls, lab in ((int_scores[name], y, "--", "intern"), (ext_scores[(name, H)], ym, "-", "Minsk")):
            fpr, tpr, _ = roc_curve(yy, scores)
            ax[0].plot(fpr, tpr, ls, color=col, label=f"{name} · {lab} ({roc_auc_score(yy, scores):.2f})")
        pr, rc, _ = precision_recall_curve(ym, ext_scores[(name, H)])
        ax[1].plot(rc, pr, color=col, label=name)
        fp, mp = calibration_curve(ym, ext_scores[(name, H)], n_bins=5, strategy="quantile")
        ax[2].plot(mp, fp, "o-", color=col, label=name)
    ax[0].plot([0, 1], [0, 1], ":", color="grey")
    ax[0].set(title="ROC: intern (CV niada) vs extern (Minsk)", xlabel="1 − especificitat", ylabel="Sensibilitat")
    ax[0].legend(fontsize=7)
    ax[1].axhline(ym.mean(), ls=":", color="grey", label="prevalença Minsk")
    ax[1].set(title="Precisió–exhaustivitat a Minsk", xlabel="Sensibilitat (recall)", ylabel="Precisió")
    ax[1].legend(fontsize=7)
    ax[2].plot([0, 1], [0, 1], ":", color="grey")
    ax[2].set(title="Calibratge a Minsk (quintils)", xlabel="Probabilitat predita d'ELA", ylabel="Fracció observada d'ELA")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig05_expC_roc_pr_calibratge.png", dpi=150)

    fig, ax = plt.subplots(figsize=(7, 4))
    labs = ["Intern\ntotes les variables", "Intern\nvariables comunes", "Extern Minsk\nvariables comunes"]
    vals = [dec["auc_intern_totes"], dec["auc_intern_comunes"], dec["auc_extern_comunes"]]
    ci = [res[(res.conjunt == c) & (res.avaluacio == a)][["auc_lo", "auc_hi"]].iloc[0].to_numpy()
          for c, a in (("totes_vocals", "intern VOC-ALS (CV niada)"), ("acustica", "intern VOC-ALS (CV niada)"), ("acustica", H))]
    ax.bar(labs, vals, color=["#5d6d7e", "#2e86c1", "#c0392b"],
           yerr=np.array([[v_ - c[0], c[1] - v_] for v_, c in zip(vals, ci)]).T, capsize=5)
    ax.axhline(.5, ls=":", color="grey")
    ax.set(ylim=(.3, 1), ylabel="ROC-AUC (IC 95%)", title="ELA vs control: d'on ve la pèrdua de rendiment")
    for i, v_ in enumerate(vals):
        ax.text(i, .33, f"{v_:.2f}", ha="center", color="white", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG / "fig06_expC_descomposicio.png", dpi=150)


if __name__ == "__main__":
    main()
