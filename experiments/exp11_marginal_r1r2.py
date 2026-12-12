"""Dues preguntes del resum de l'equip, amb validació creuada de 5 folds per pacient (només entrenament).

1. Probabilitat marginal de cada esdeveniment: P(gastrostomia/deglució en 12 mesos, sigui el primer o
   el segon) i el mateix per a la VNI/CV<50%. Surt del mateix model de cinc estats de l'app
   (`predict_states(..., ever=True)`), sense entrenar res de nou.
2. Possible fuga per R1/R2: es reentrena el model de l'app sense dispnea (R1, amb Q10 a l'escala antiga),
   ortopnea (R2) ni el pendent de dispnea, i es comparen les mètriques.

El test no es toca. Ús:
    python -m experiments.exp11_marginal_r1r2 fit       # ~20 ajustos XGBoost, deixa la memòria cau privada
    python -m experiments.exp11_marginal_r1r2 summary   # escriu results/exp11_marginal_r1r2/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.anticipacio_app import FORM
from experiments.exp6_states import fit_states
from experiments.exp7_tuning import frame, paired_bootstrap
from experiments.exp9_robustesa import auc_ci, describe
from src import features_pipeline as fp
from src.state_inference import predict_states

OUT = Path("results/exp11_marginal_r1r2")
CACHE = Path("data_proc/exp11")
TARGETS = ["joint_proc", "joint_nec"]
R12 = ["disp", "R_2_Orthopnea", "pend_disp"]
NOR = [f for f in FORM if f not in R12]
NAMES = {"joint_proc": ("gastrostomia", "VNI"), "joint_nec": ("deglució Q3≤2", "CV<50%")}


def fit():
    bundle = fp.load_split_bundle("data_proc/train")
    CACHE.mkdir(parents=True, exist_ok=True)
    for target in TARGETS:
        dest = CACHE / f"{target}.npz"
        if dest.exists():
            print(target, "ja calculat", flush=True)
            continue
        d = frame(bundle, target)
        out = {k: np.full((len(d), 12, s), np.nan) for k, s in
               [("first", 2), ("both", 1), ("ever", 2), ("first_nor", 2), ("both_nor", 1)]}
        for fold in range(5):
            tr, va = d[d.fold != fold], d[d.fold == fold]
            assert not set(tr.subject_id) & set(va.subject_id)
            first, both, _, ever = predict_states(fit_states(tr, FORM), va, FORM, ever=True)
            out["first"][va.index], out["both"][va.index, :, 0], out["ever"][va.index] = first[:, :, 1:3], both, ever
            first, both, _ = predict_states(fit_states(tr, NOR), va, NOR)
            out["first_nor"][va.index], out["both_nor"][va.index, :, 0] = first[:, :, 1:3], both
            print(target, "fold", fold, flush=True)
        np.savez(dest, **out)


def cols(first, both):
    return np.c_[first[:, 5, 0], first[:, 5, 1], first[:, 11, 0], first[:, 11, 1], both[:, 11, 0]]


def marginal_outcome(d, k, h):
    """1 si l'esdeveniment k (1 nutrició, 2 respiració) arriba abans de h mesos, primer o segon;
    0 si se sap que no; NaN si la censura no deixa saber-ho. Temps fins que se sap l'estat."""
    T, c, nxt, after = d["T"].to_numpy(float), d.causa.to_numpy(int), d["next"].to_numpy(int), d.after.to_numpy(float)
    other = 3 - k
    first_k = (c == k) & (T <= h)
    second_k = (c == other) & (T <= h) & (nxt == k) & (after <= h)
    event = first_k | second_k
    negative = (T > h) | ((c == 3) & (T <= h)) | \
               ((c == other) & (T <= h) & ((after > h) | ((nxt == 3) & (after <= h))))
    y = np.where(event, 1.0, np.where(negative, 0.0, np.nan))
    known_at = np.where(first_k, T, np.where(second_k, after, np.where(c == 3, T, h)))
    stop = np.where(np.isnan(y), np.where(np.isnan(after), T, after), known_at)  # censura: últim temps vist
    return y, np.minimum(stop, h)


def ipcw(y, stop, h):
    """Pesos d'IPCW: 1/G(t-) amb G la supervivència de Kaplan-Meier de la censura (censura independent)."""
    cens = np.isnan(y)
    order = np.argsort(stop, kind="mergesort")
    t, e = stop[order], cens[order]
    times = np.unique(t[e])
    G = np.ones(len(times))
    s = 1.0
    for i, u in enumerate(times):
        at_risk = (t >= u).sum()
        s *= 1 - ((t == u) & e).sum() / at_risk
        G[i] = s
    idx = np.searchsorted(times, stop, side="left") - 1  # G(t-)
    g = np.where(idx >= 0, G[np.clip(idx, 0, None)], 1.0)
    return np.where(cens, 0.0, 1 / np.maximum(g, 0.05))


def calib(p, y, w, bins=10):
    m = w > 0
    q = np.asarray(pd.qcut(p[m], bins, labels=False, duplicates="drop"))
    pm, ym, wm = p[m], y[m], w[m]
    ece = sum(wm[q == b].sum() * abs(np.average(pm[q == b], weights=wm[q == b]) - np.average(ym[q == b], weights=wm[q == b]))
              for b in np.unique(q)) / wm.sum()
    return ece, float(np.average(p, weights=None)), float(np.average(ym, weights=wm))


def summary():
    sys.stdout.reconfigure(encoding="utf-8")
    bundle = fp.load_split_bundle("data_proc/train")
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["Model de l'app (cinc estats, 45 variables). Validació creuada de 5 folds per pacient, només "
             "entrenament. IC95% per bootstrap de pacients (1000 rèpliques). El test no s'ha fet servir.", ""]
    rows_m, rows_r = [], []
    for target in TARGETS:
        d = frame(bundle, target)
        P = dict(np.load(CACHE / f"{target}.npz"))
        lab = NAMES[target]
        lines.append(f"=== {target}: {len(d)} visites de {d.subject_id.nunique()} pacients ===")

        # 1. Marginals
        lines.append("1. P(esdeveniment en h mesos, sigui el primer o el segon), del mateix model de cinc estats.")
        lines.append("   Resultat observat amb la segona fita de l'interval (punt mig); visites sense estat conegut per "
                     "censura: fora de l'AUC i corregides amb IPCW al calibratge.")
        for k in (1, 2):
            for h in (6, 12):
                y, stop = marginal_outcome(d, k, h)
                known = ~np.isnan(y)
                g = d.subject_id.to_numpy()
                ever, first = P["ever"][:, h - 1, k - 1], P["first"][:, h - 1, k - 1]
                a, lo, hi = auc_ci(y[known].astype(bool), ever[known], g[known])
                af = auc_ci(y[known].astype(bool), first[known], g[known])[0]
                w = ipcw(y, stop, h)
                ece, pred, obs = calib(ever, np.nan_to_num(y), w)
                second = (y == 1) & ~(((d.causa == k) & (d["T"] <= h)).to_numpy())
                row = dict(target=target, event=lab[k - 1], h=h, n_known=int(known.sum()), cases=int(np.nansum(y)),
                           of_which_second=int(second.sum()), auc=a, lo=lo, hi=hi, auc_first_only=af,
                           pred_mean=pred, obs_ipcw=obs, ece_ipcw=ece, pred_first_mean=float(first.mean()))
                rows_m.append(row)
                lines.append(f"   {lab[k-1]:>14} {h:>2} m: AUC {a:.3f} [{lo:.3f}-{hi:.3f}] (només 'primer': {af:.3f}); "
                             f"predit {pred:.1%} vs observat (IPCW) {obs:.1%}, ECE {ece:.3f}; "
                             f"{row['cases']} casos, {row['of_which_second']} com a segon esdeveniment; "
                             f"'primer' sol prediu {first.mean():.1%}")
        # coherència
        e, f, b = P["ever"][:, 11], P["first"][:, 11], P["both"][:, 11, 0]
        gap = np.abs(e.sum(1) - (f.sum(1) + b)).max()
        lines.append(f"   Coherència: P(nut)+P(resp) = P(nut primer)+P(resp primer)+P(tots dos), error màx. {gap:.1e}")

        # 2. R1/R2
        lines.append(f"2. Sense R1/R2 ({', '.join(R12)}; {len(NOR)} variables) contra el model de l'app:")
        full, nor = cols(P["first"], P["both"]), cols(P["first_nor"], P["both_nor"])
        diff = paired_bootstrap(d, full, nor)
        for name, p in (("app_45", full), ("sense_R1R2", nor)):
            r = dict(target=target, model=name, **describe(d, p))
            rows_r.append(r)
            lines.append(f"   {name:>11}: {lab[0]} 6 m {r['auc_nut_6']:.3f} | {lab[1]} 6 m {r['auc_resp_6']:.3f} "
                         f"[{r['lo_resp']:.3f}-{r['hi_resp']:.3f}] | ordre {r['auc_ordre']:.3f} | "
                         f"ECE resp {r['ece_resp_6']:.3f}")
        for k, (v, lo, hi) in diff.items():
            lines.append(f"      Δ {k}: {v:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            rows_r.append(dict(target=target, model="delta_" + k, value=v, lo=lo, hi=hi))
        lines.append("")
    lines += ["Limitacions:",
              "- La segona fita (sobretot la VNI inferida d'R3≤3 i la gastrostomia inferida de Q3/Q5b) es data al punt "
              "mig de l'interval entre visites, com a l'app.",
              "- IPCW suposa censura independent; les visites amb l'estat desconegut no entren a l'AUC.",
              "- Les prediccions de cada visita del mateix pacient no són independents: per això el bootstrap és per pacient."]
    (OUT / "resum.txt").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame(rows_m).to_csv(OUT / "marginal.csv", index=False)
    pd.DataFrame(rows_r).to_csv(OUT / "sense_r1r2.csv", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    {"fit": fit, "summary": summary}[sys.argv[1]]()
