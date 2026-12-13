"""Experiment D — canvi de domini entre VOC-ALS i Minsk amb les 66 variables acústiques comunes.

Diferències de mitjanes estandarditzades (SMD), Wasserstein (en unitats de DE de VOC-ALS),
Kolmogorov–Smirnov amb correcció de Benjamini–Hochberg, PCA, UMAP i un classificador de
procedència (VOC-ALS vs Minsk) estratificat per diagnòstic i sexe. Només resultats agregats.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import json  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_predict, StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from scipy.stats import false_discovery_control as bh  # noqa: E402  (Benjamini–Hochberg)

import cohorts  # noqa: E402
from common import FIG, MET, TAB, save_tsv, setup_dirs  # noqa: E402


def smd(a, b):
    s = np.sqrt((np.nanvar(a, ddof=1) + np.nanvar(b, ddof=1)) / 2)
    return (np.nanmean(b) - np.nanmean(a)) / s if s > 0 else 0.0


def shift_table(V, M, cols, mu, sd):
    rows = []
    for c in cols:
        a, b = V[c].dropna().to_numpy(), M[c].dropna().to_numpy()
        ks = ks_2samp(a, b)
        rows.append(dict(variable=c, smd=smd(a, b), wasserstein_de=wasserstein_distance((a - mu[c]) / sd[c], (b - mu[c]) / sd[c]),
                         ks=ks.statistic, ks_p=ks.pvalue))
    t = pd.DataFrame(rows)
    t["ks_q_bh"] = bh(t.ks_p.to_numpy())
    return t


def domain_auc(X, d, model, reps=5):
    aucs = []
    for r in range(reps):
        p = cross_val_predict(model, X, d, cv=StratifiedKFold(5, shuffle=True, random_state=r), method="predict_proba")[:, 1]
        aucs.append(roc_auc_score(d, p))
    return float(np.mean(aucs)), float(np.std(aucs))


def lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(alpha=1.0, max_iter=5000))


def rf():
    return make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=4))


def main():
    setup_dirs()
    out = {}
    v, m, ac = cohorts.load(True)
    vn, mn, _ = cohorts.load(False)
    mu, sd = v[ac].mean(), v[ac].std().replace(0, 1)
    strata = {"tots": (v, m), "controls": (v[v.als == 0], m[m.als == 0]), "ELA": (v[v.als == 1], m[m.als == 1]),
              "dones": (v[v.male == 0], m[m.male == 0]), "homes": (v[v.male == 1], m[m.male == 1])}
    tabs = []
    for name, (a, b) in strata.items():
        t = shift_table(a, b, ac, mu, sd).assign(estrat=name)
        tabs.append(t)
    tn = shift_table(vn, mn, ac, vn[ac].mean(), vn[ac].std().replace(0, 1)).assign(estrat="tots (sense harmonitzar)")
    tabs.append(tn)
    T = pd.concat(tabs)
    save_tsv(T, TAB / "expD_canvi_per_variable.tsv")
    summ = T.groupby("estrat").apply(lambda t: pd.Series(dict(
        n_variables=len(t), smd_abs_mediana=t.smd.abs().median(), n_smd_abs_gt_0_5=int((t.smd.abs() > .5).sum()),
        n_smd_abs_gt_0_8=int((t.smd.abs() > .8).sum()), wasserstein_mediana=t.wasserstein_de.median(),
        n_ks_q_lt_0_05=int((t.ks_q_bh < .05).sum()))), include_groups=False).reset_index()
    save_tsv(summ, TAB / "expD_resum_canvi.tsv")

    # Senyal de malaltia: coincideix la direcció ELA − control entre cohorts?
    ev = np.array([smd(v.loc[v.als == 0, c], v.loc[v.als == 1, c]) for c in ac])
    em = np.array([smd(m.loc[m.als == 0, c], m.loc[m.als == 1, c]) for c in ac])
    r = spearmanr(ev, em)
    out["efecte_ELA_menys_control_spearman_entre_cohorts"] = dict(rho=r.statistic, p=r.pvalue,
                                                                  signe_coincident=float(np.mean(np.sign(ev) == np.sign(em))))
    eff = pd.DataFrame(dict(variable=ac, smd_ela_vocals=ev, smd_ela_minsk=em))
    save_tsv(eff, TAB / "expD_efecte_malaltia_per_cohort.tsv")

    # Classificador de procedència
    dom = []
    for name, (a, b) in strata.items():
        X = pd.concat([a[ac], b[ac]]).to_numpy(float)
        d = np.r_[np.zeros(len(a)), np.ones(len(b))].astype(int)
        for mname, mk in (("regressio_logistica", lr), ("random_forest", rf)):
            mu_, sd_ = domain_auc(X, d, mk())
            dom.append(dict(estrat=name, variables="acustiques comunes (harmonitzades)", model=mname, auc=mu_, de=sd_))
        if name == "tots":
            Xd = pd.concat([a[cohorts.DEMO], b[cohorts.DEMO]]).to_numpy(float)
            dom.append(dict(estrat=name, variables="edat i sexe", model="regressio_logistica", **dict(zip(("auc", "de"), domain_auc(Xd, d, lr())))))
            Xn = pd.concat([vn[ac], mn[ac]]).to_numpy(float)
            dom.append(dict(estrat=name, variables="acustiques comunes (sense harmonitzar)", model="regressio_logistica", **dict(zip(("auc", "de"), domain_auc(Xn, d, lr())))))
            for fam in ("dsp_", "praat_"):
                cs = [c for c in ac if c.startswith(fam)]
                Xf = pd.concat([a[cs], b[cs]]).to_numpy(float)
                dom.append(dict(estrat=name, variables=f"només {fam[:-1]}", model="regressio_logistica", **dict(zip(("auc", "de"), domain_auc(Xf, d, lr())))))
            # Importància: AUC univariant de procedència i coeficients estandarditzats de la regressió logística
            fitted = lr().fit(X, d)
            uni = [max(roc_auc_score(d, np.nan_to_num(X[:, j], nan=np.nanmedian(X[:, j]))),
                       1 - roc_auc_score(d, np.nan_to_num(X[:, j], nan=np.nanmedian(X[:, j])))) for j in range(X.shape[1])]
            imp = pd.DataFrame(dict(variable=ac, auc_univariant_procedencia=uni, coef_lr=fitted[-1].coef_[0])).merge(
                T[T.estrat == "tots"][["variable", "smd", "wasserstein_de", "ks_q_bh"]], on="variable").sort_values(
                "auc_univariant_procedencia", ascending=False)
            save_tsv(imp, TAB / "expD_importancia_procedencia.tsv")
    dom = pd.DataFrame(dom)
    save_tsv(dom, TAB / "expD_classificador_procedencia.tsv")
    (MET / "expD_resum.json").write_text(json.dumps(out, indent=2, default=float))
    with pd.option_context("display.width", 200):
        print(summ.round(3).to_string(index=False))
        print(dom.round(3).to_string(index=False))
        print(imp.head(12).round(3).to_string(index=False))
        print(out)

    # Figures
    t = T[T.estrat == "tots"].assign(a=lambda x: x.smd.abs()).sort_values("a", ascending=False).head(20)
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].barh(t.variable, t.smd, color=np.where(t.ks_q_bh < .05, "#c0392b", "#95a5a6"))
    ax[0].axvline(0, color="k", lw=.8)
    for x in (-.5, .5):
        ax[0].axvline(x, color="grey", ls=":")
    ax[0].invert_yaxis()
    ax[0].set(title="20 variables amb més canvi (Minsk − VOC-ALS)\nvermell: KS significatiu després de BH", xlabel="Diferència de mitjanes estandarditzada")
    ax[0].tick_params(axis="y", labelsize=7)
    ax[1].scatter(ev, em, s=18, c="#8e44ad")
    lim = max(np.abs(ev).max(), np.abs(em).max()) * 1.05
    ax[1].plot([-lim, lim], [-lim, lim], ":", color="grey")
    ax[1].axhline(0, color="k", lw=.5); ax[1].axvline(0, color="k", lw=.5)
    ax[1].set(xlabel="Efecte ELA − control a VOC-ALS (SMD)", ylabel="Efecte ELA − control a Minsk (SMD)",
              title=f"Coherència del senyal de malaltia entre cohorts\nSpearman ρ = {r.statistic:.2f}")
    fig.tight_layout()
    fig.savefig(FIG / "fig07_expD_canvi_variables.png", dpi=150)

    Z = pd.concat([v[ac], m[ac]])
    Zs = SimpleImputer(strategy="median").fit_transform((Z - mu) / sd)
    lab = np.r_[np.where(v.als == 1, "VOC-ALS ELA", "VOC-ALS control"), np.where(m.als == 1, "Minsk ELA", "Minsk control")]
    pca = PCA(2).fit(Zs[:len(v)])
    P = pca.transform(Zs)
    # VOC-ALS (privat) es mostra només com a densitat; Minsk (públic) com a punts sense identificadors
    from scipy.stats import gaussian_kde
    sty = {"ELA": "#c0392b", "control": "#2e86c1"}
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))

    def panel(a, E, title):
        for g, c in sty.items():
            V = E[:len(v)][lab[:len(v)] == f"VOC-ALS {g}"]
            k = gaussian_kde(V.T)
            gx, gy = np.mgrid[E[:, 0].min():E[:, 0].max():80j, E[:, 1].min():E[:, 1].max():80j]
            z = k(np.vstack([gx.ravel(), gy.ravel()])).reshape(gx.shape)
            a.contour(gx, gy, z, levels=4, colors=c, linewidths=1, alpha=.8)
            a.plot([], [], color=c, label=f"VOC-ALS {g} (densitat)")
            M = E[len(v):][lab[len(v):] == f"Minsk {g}"]
            a.scatter(M[:, 0], M[:, 1], c=c, marker="^", s=24, edgecolors="k", lw=.4, label=f"Minsk {g}")
        a.set_title(title)
        a.legend(fontsize=8)

    panel(ax[0], P, "PCA ajustada a VOC-ALS (variables comunes)")
    ax[0].set(xlabel=f"CP1 ({pca.explained_variance_ratio_[0]:.0%})", ylabel=f"CP2 ({pca.explained_variance_ratio_[1]:.0%})")
    try:
        import umap
        U = umap.UMAP(n_neighbors=15, min_dist=.3, random_state=0).fit_transform(Zs)
        panel(ax[1], U, "UMAP (les dues cohorts juntes)")
        ax[1].set(xticks=[], yticks=[])
    except Exception as e:  # pragma: no cover
        ax[1].text(.5, .5, f"UMAP no disponible: {type(e).__name__}", ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "fig08_expD_pca_umap.png", dpi=150)


if __name__ == "__main__":
    main()
