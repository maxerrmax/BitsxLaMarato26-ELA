"""Robustesa del model de l'app (cinc estats, 45 variables). Validació creuada per pacient, només data_proc/train.

Mateixes visites (exp4_joint.joint_landmarks) i mateixos folds que la resta d'experiments. Tres preguntes:

1. Model estadístic clàssic. Cox per causa (nutrició, respiració i mort com a riscos competitius), amb la
   incidència acumulada calculada a partir dels tres riscos. Dues versions:
   - cox_clinic: les variables pronòstiques clàssiques (edat, sexe, inici bulbar, durada, ΔFS, subescala bulbar,
     Q3, funció motora, subescala respiratòria, capacitat vital i canvi de pes);
   - cox_45: les mateixes 45 variables que l'app (mediana i indicador d'absència, penalització ridge).
2. Dades absents en una consulta real. El model entrenat amb PRO-ACT s'aplica a les visites de validació
   esborrant-hi grups de mesures (espirometria, pes, constants), sense reentrenar.
3. Població d'una unitat clínica. Es repesen els pacients de PRO-ACT (rànquing iteratiu sobre dos marges)
   perquè s'assemblin a cohorts clíniques publicades, i es recalculen discriminació i calibratge:
   - PRECISION-ALS (Caravaca 2024; 21.820 pacients de 9 centres europeus): inici bulbar 27,8 %, mediana d'edat
     d'inici 63,9 anys;
   - Lizio 2026 (cohort de desenvolupament): inici bulbar 30,8 %, mediana d'edat a l'avaluació 63,8 anys.
   A més, subgrups sense pesos: ≥65 anys, inici bulbar, primera visita, Q3 = 4 i durada >24 mesos.

    python -m experiments.exp9_robustesa fit       # prediccions fora de fold a data_proc/exp9 (privat)
    python -m experiments.exp9_robustesa summary   # només agregats a results/exp9_robustesa
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from experiments.anticipacio_app import FORM
from experiments.exp5_intervals import auc_samples
from experiments.exp6_states import fit_states
from experiments.exp7_tuning import frame, paired_bootstrap
from src import features_pipeline as fp
from src.state_inference import predict_states

OUT = Path("results/exp9_robustesa")
CACHE = Path("data_proc/exp9")
TARGETS = ["joint_proc", "joint_nec"]
COX_CLINIC = ["edat", "home", "inici_bulbar", "mesos_inici", "dfs_inici", "bulbar3", "Q3_Swallowing",
              "motor", "escala_R", "vc_pct", "pes_canvi_pct"]
VC = ["fvc_L", "fvc_pct", "fvc_rel", "pend_fvc_L", "dies_fvc", "vc_L", "vc_pct", "vc_rel", "pend_vc_L",
      "dies_vc", "es_svc", "pend_vc_90d"]
WEIGHT = ["pes_kg", "pes_canvi_pct", "pend_pes_pct"]
VITALS = ["resp_rate", "pend_resp_rate", "pulse"]
SCENARIOS = {
    "complet": [],
    "sense_espirometria": VC,
    "sense_pes": WEIGHT,
    "sense_constants": VITALS,
    "nomes_alsfrs_i_perfil": VC + WEIGHT + VITALS,
}
POPULATIONS = {  # (proporció d'inici bulbar, mediana d'edat, quina edat)
    "precision_als": (0.278, 63.9, "inici"),
    "lizio_2026": (0.308, 63.8, "avaluacio"),
}
GRID = np.arange(0.25, 12.01, 0.25)  # mesos


def columns(first, both):
    """[nut6, resp6, nut12, resp12, both12], el format de exp7_tuning.paired_bootstrap."""
    both = np.full(len(first), np.nan) if both is None else both[:, 11]
    return np.c_[first[:, 5, 1], first[:, 5, 2], first[:, 11, 1], first[:, 11, 2], both]


# ------------------------------------------------------------------ Cox per causa
class CauseSpecificCox:
    def __init__(self, features, penalizer):
        self.features, self.penalizer = features, penalizer

    def _design(self, d):
        x = d[self.features].astype(float)
        out = (x.fillna(self.median) - self.mean) / self.sd
        for c in self.flags:
            out["nan_" + c] = d[c].isna().astype(float)
        return out

    def fit(self, d):
        x = d[self.features].astype(float)
        self.median = x.median()
        filled = x.fillna(self.median)
        self.mean, self.sd = filled.mean(), filled.std().replace(0, 1)
        self.flags = [c for c in self.features if x[c].isna().mean() > 0.01]
        design = self._design(d)
        # Fora columnes constants o duplicades (p. ex. indicadors d'absència idèntics): fan singular la matriu.
        self.keep = list(design.loc[:, design.std() > 1e-9].T.drop_duplicates().index)
        design = design[self.keep]
        self.models = {}
        for k in (1, 2, 3):
            data = design.assign(T=d["T"].clip(lower=1e-3).to_numpy(), E=d.causa.eq(k).astype(int).to_numpy())
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.models[k] = CoxPHFitter(penalizer=self.penalizer).fit(data, "T", "E")
        return self

    def cif(self, d):
        """Incidència acumulada [n, 12, 4] (0 = cap) a partir dels tres riscos específics."""
        design = self._design(d)[self.keep]
        H = np.stack([self.models[k].predict_cumulative_hazard(design, times=GRID).to_numpy().T
                      for k in (1, 2, 3)], axis=2)  # [n, len(GRID), 3]
        dH = np.diff(np.concatenate([np.zeros((len(d), 1, 3)), H], axis=1), axis=1).clip(min=0)
        tot = dH.sum(axis=2)
        S = np.exp(-np.cumsum(tot, axis=1))
        S_prev = np.concatenate([np.ones((len(d), 1)), S[:, :-1]], axis=1)
        share = np.divide(dH, tot[:, :, None], out=np.zeros_like(dH), where=tot[:, :, None] > 0)
        F = np.cumsum((S_prev * (1 - np.exp(-tot)))[:, :, None] * share, axis=1)
        months = np.searchsorted(GRID, np.arange(1, 13))
        out = np.zeros((len(d), 12, 4))
        out[:, :, 1:] = F[:, months]
        return out


# ------------------------------------------------------------------ Prediccions fora de fold
def fit():
    bundle = fp.load_split_bundle("data_proc/train")
    CACHE.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        if (CACHE / f"{target}_v2.npz").exists():
            print(target, "ja calculat", flush=True)
            continue
        d = frame(bundle, target)
        preds = {name: np.full((len(d), 5), np.nan) for name in [*SCENARIOS, "cox_clinic", "cox_45"]}
        for fold in range(5):
            tr, va = d[d.fold != fold], d[d.fold == fold]
            assert not set(tr.subject_id) & set(va.subject_id)
            model = fit_states(tr, FORM)
            for name, drop in SCENARIOS.items():
                view = va.copy()
                view[drop] = np.nan
                first, both, _ = predict_states(model, view, FORM)
                preds[name][va.index] = columns(first, both)
            for name, feats, pen in [("cox_clinic", COX_CLINIC, 0.01), ("cox_45", FORM, 0.05)]:
                preds[name][va.index] = columns(CauseSpecificCox(feats, pen).fit(tr).cif(va), None)
            print(target, "fold", fold, flush=True)
        np.savez(CACHE / f"{target}_v2.npz", **preds)


# ------------------------------------------------------------------ Mètriques ponderades
def aj_weighted(T, c, w, k, h):
    order = np.argsort(T, kind="mergesort")
    T, c, w = T[order], c[order], w[order]
    at_risk = np.cumsum(w[::-1])[::-1]
    ev = (c > 0) & (T <= h)
    if not ev.any():
        return 0.0
    t_uniq, first_idx = np.unique(T[ev], return_index=True)
    idx = np.flatnonzero(ev)
    pos = np.searchsorted(T, t_uniq, side="left")
    Y = at_risk[pos]
    groups = np.searchsorted(t_uniq, T[idx])
    d_all = np.bincount(groups, weights=w[idx], minlength=len(t_uniq))
    d_k = np.bincount(groups, weights=w[idx] * (c[idx] == k), minlength=len(t_uniq))
    S_prev = np.concatenate([[1.0], np.cumprod(1 - d_all / Y)[:-1]])
    return float(np.sum(S_prev * d_k / Y))


def calibration_weighted(p, d, w, k, h=6, bins=10):
    T, c = d["T"].to_numpy(float), d.causa.to_numpy(int)
    q = np.asarray(pd.qcut(p, bins, labels=False, duplicates="drop"))
    ece = sum(w[q == b].sum() * abs(np.average(p[q == b], weights=w[q == b]) -
                                    aj_weighted(T[q == b], c[q == b], w[q == b], k, h))
              for b in np.unique(q)) / w.sum()
    return ece, float(np.average(p, weights=w)), aj_weighted(T, c, w, k, h)


def rake(d, bulbar_target, age, age_target, iters=50):
    """Pesos per pacient que reprodueixen la proporció d'inici bulbar i la mediana d'edat."""
    pac = d.groupby("subject_id").agg(bulbar=("inici_bulbar", "first"), age=(age, "first"))
    b = pac.bulbar.fillna(0).astype(bool).to_numpy()
    old = (pac.age >= age_target).to_numpy()
    w = np.ones(len(pac))
    for _ in range(iters):
        for mask, target in ((b, bulbar_target), (old, 0.5)):
            share = w[mask].sum() / w.sum()
            w[mask] *= target / share
            w[~mask] *= (1 - target) / (1 - share)
    w /= w.mean()
    return pd.Series(w, index=pac.index), dict(bulbar=float(b.mean()), age_median=float(pac.age.median()))


def auc_ci(y, score, groups, w_pat=None, reps=1000, seed=42):
    """AUC (ponderada si cal) amb IC95% per bootstrap de pacients."""
    ids, idx = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    base = np.ones(len(ids)) if w_pat is None else np.asarray(w_pat, float)
    boot = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=reps) * base
    weights = np.vstack([base, boot])
    a = auc_samples(np.asarray(y, bool), np.asarray(score, float), weights[:, idx])
    return a[0], *np.nanquantile(a[1:], [.025, .975])


def describe(d, p, w=None):
    """AUC i calibratge de nutrició i respiració a 6 mesos, i ordre a 12 mesos."""
    w = np.ones(len(d)) if w is None else np.asarray(w, float)
    T, c = d["T"].to_numpy(float), d.causa.to_numpy(int)
    out = {}
    for col, k, lab in ((0, 1, "nut"), (1, 2, "resp")):
        case = (c == k) & (T <= 6)
        known = case | (T > 6)
        out[f"cases_{lab}"] = int(d.subject_id[case].nunique())
        wp = pd.Series(w[known], index=d.subject_id[known]).groupby(level=0).first()
        est = auc_ci(case[known], p[known, col], d.subject_id[known].to_numpy(),
                     None if np.allclose(w, 1) else wp.reindex(np.unique(d.subject_id[known])).to_numpy())
        out[f"auc_{lab}_6"], out[f"lo_{lab}"], out[f"hi_{lab}"] = est
        out[f"ece_{lab}_6"], out[f"pred_{lab}_6"], out[f"obs_{lab}_6"] = calibration_weighted(p[:, col], d, w, k)
    m = np.isin(c, [1, 2]) & (T <= 12)
    if m.sum() > 20:
        wp = pd.Series(w[m], index=d.subject_id[m]).groupby(level=0).first()
        est = auc_ci(c[m] == 2, p[m, 3] / (p[m, 2] + p[m, 3]), d.subject_id[m].to_numpy(),
                     None if np.allclose(w, 1) else wp.reindex(np.unique(d.subject_id[m])).to_numpy())
        out["auc_ordre"], out["lo_ordre"], out["hi_ordre"] = est
    return out


# ------------------------------------------------------------------ Resum
def summary():
    bundle = fp.load_split_bundle("data_proc/train")
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["Robustesa del model de l'app (cinc estats, 45 variables). Validació creuada de 5 folds per pacient, "
             "només entrenament (7.800 pacients). Prediccions fora de fold; IC95% per bootstrap de pacients "
             "(1000 rèpliques) amb els models fixos.", ""]
    cox_rows, miss_rows, pop_rows, sub_rows = [], [], [], []
    for target in TARGETS:
        d = frame(bundle, target)
        d["edat_inici"] = d.edat - d.mesos_inici / 12
        P = dict(np.load(CACHE / f"{target}_v2.npz"))
        app = P["complet"]
        lines.append(f"=== {target}: {len(d)} visites de {d.subject_id.nunique()} pacients ===")

        # 1. Cox
        lines.append("1. Model estadístic clàssic (Cox per causa amb riscos competitius) contra l'app:")
        for name in ("complet", "cox_clinic", "cox_45"):
            row = dict(target=target, model="app_5estats" if name == "complet" else name, **describe(d, P[name]))
            if name != "complet":
                diff = paired_bootstrap(d, P[name], app)
                row.update({f"app_menys_model_{k}": v[0] for k, v in diff.items()})
                row.update({f"app_menys_model_{k}_ic": f"[{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in diff.items()})
            cox_rows.append(row)
            txt = (f"   {row['model']:<12} nutrició {row['auc_nut_6']:.3f} [{row['lo_nut']:.3f}-{row['hi_nut']:.3f}]"
                   f"  respiració {row['auc_resp_6']:.3f} [{row['lo_resp']:.3f}-{row['hi_resp']:.3f}]"
                   f"  ordre {row['auc_ordre']:.3f}  ECE {row['ece_nut_6']:.3f}/{row['ece_resp_6']:.3f}")
            if name != "complet":
                txt += "  | app − model: " + ", ".join(f"{k} {row[f'app_menys_model_{k}']:+.3f} "
                                                     f"{row[f'app_menys_model_{k}_ic']}" for k in diff)
            lines.append(txt)

        # 2. Dades absents
        lines.append("2. Dades absents a la consulta (mateix model, sense reentrenar):")
        for name in SCENARIOS:
            row = dict(target=target, escenari=name, **describe(d, P[name]))
            if name != "complet":
                diff = paired_bootstrap(d, app, P[name])
                row.update({f"delta_{k}": v[0] for k, v in diff.items()})
                row.update({f"delta_{k}_ic": f"[{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in diff.items()})
            miss_rows.append(row)
            txt = (f"   {name:<22} nutrició {row['auc_nut_6']:.3f}  respiració {row['auc_resp_6']:.3f}"
                   f"  ordre {row['auc_ordre']:.3f}  ECE {row['ece_nut_6']:.3f}/{row['ece_resp_6']:.3f}")
            if name != "complet":
                txt += "  | canvi: " + ", ".join(f"{k} {row[f'delta_{k}']:+.3f} {row[f'delta_{k}_ic']}" for k in diff)
            lines.append(txt)

        # 3. Població clínica
        lines.append("3. Població d'una unitat clínica (repesada):")
        base = dict(target=target, poblacio="pro_act", **describe(d, app))
        pop_rows.append(base)
        for name, (bulbar, age_med, which) in POPULATIONS.items():
            age = "edat_inici" if which == "inici" else "edat"
            wp, orig = rake(d, bulbar, age, age_med)
            w = d.subject_id.map(wp).to_numpy()
            n_eff = wp.sum() ** 2 / (wp ** 2).sum()
            row = dict(target=target, poblacio=name, bulbar_original=orig["bulbar"],
                       edat_mediana_original=orig["age_median"], bulbar_objectiu=bulbar, edat_objectiu=age_med,
                       pacients_efectius=n_eff, **describe(d, app, w))
            pop_rows.append(row)
        for row in pop_rows[-3:]:
            extra = (f" (PRO-ACT: bulbar {row['bulbar_original']:.1%}, mediana d'edat {row['edat_mediana_original']:.1f};"
                     f" pacients efectius {row['pacients_efectius']:.0f})") if row["poblacio"] != "pro_act" else ""
            lines.append(f"   {row['poblacio']:<14} nutrició {row['auc_nut_6']:.3f} [{row['lo_nut']:.3f}-{row['hi_nut']:.3f}]"
                         f"  respiració {row['auc_resp_6']:.3f} [{row['lo_resp']:.3f}-{row['hi_resp']:.3f}]"
                         f"  ordre {row['auc_ordre']:.3f}"
                         f"  predit/observat nutr. {row['pred_nut_6']:.3f}/{row['obs_nut_6']:.3f}"
                         f" resp. {row['pred_resp_6']:.3f}/{row['obs_resp_6']:.3f}"
                         f"  ECE {row['ece_nut_6']:.3f}/{row['ece_resp_6']:.3f}{extra}")

        # Subgrups sense pesos
        lines.append("   Subgrups (sense pesos):")
        first_visit = d.groupby("subject_id").L.transform("min").eq(d.L)
        groups = {"edat_65_o_mes": d.edat >= 65, "inici_bulbar": d.inici_bulbar.eq(1),
                  "bulbar_i_65_o_mes": d.inici_bulbar.eq(1) & (d.edat >= 65), "primera_visita": first_visit,
                  "q3_normal": d.Q3_Swallowing.eq(4), "durada_mes_24_mesos": d.mesos_inici > 24}
        for name, g in groups.items():
            g = g.to_numpy()
            row = dict(target=target, subgrup=name, visites=int(g.sum()), pacients=int(d.subject_id[g].nunique()),
                       **describe(d[g].reset_index(drop=True), app[g]))
            sub_rows.append(row)
            lines.append(f"   {name:<20} ({row['pacients']} pacients) nutrició {row['auc_nut_6']:.3f}"
                         f" [{row['lo_nut']:.3f}-{row['hi_nut']:.3f}] ({row['cases_nut']} casos)"
                         f"  respiració {row['auc_resp_6']:.3f} [{row['lo_resp']:.3f}-{row['hi_resp']:.3f}]"
                         f" ({row['cases_resp']} casos)  ECE {row['ece_nut_6']:.3f}/{row['ece_resp_6']:.3f}")
        lines.append("")
    for name, rows in (("cox", cox_rows), ("dades_absents", miss_rows), ("poblacio", pop_rows), ("subgrups", sub_rows)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    import lifelines, xgboost
    lines += ["Notes:",
              "- Cox: model de riscos proporcionals per a cada causa (lifelines), amb la incidència acumulada de primer "
              "esdeveniment calculada sobre una graella de 0,25 mesos. cox_45 imputa la mediana d'entrenament, afegeix "
              "indicadors d'absència i usa penalització ridge 0,05; cox_clinic, ridge 0,01 (només per estabilitat numèrica).",
              "- Dades absents: les columnes del grup s'esborren només a les visites de validació; el model és el mateix.",
              "- Població: rànquing iteratiu per pacient sobre dos marges (inici bulbar; edat per sobre o per sota de la "
              "mediana publicada). Només es corregeixen aquestes dues característiques: altres diferències entre un "
              "assaig i una consulta (comorbiditat, seguiment més llarg, criteris de PEG del centre) no es poden simular.",
              f"- Entorn: lifelines {lifelines.__version__}, XGBoost {xgboost.__version__}."]
    (OUT / "resum.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"fit": fit, "summary": summary}[sys.argv[1]]()
