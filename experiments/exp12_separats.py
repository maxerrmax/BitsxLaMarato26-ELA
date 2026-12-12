"""Comparació justa: models separats (un per esdeveniment) contra el model de cinc estats de l'app.

Mateixes 45 variables (FORM), mateixos folds per pacient, només entrenament (el test no es toca).
Per a cada esdeveniment (gastro_proc, vni_proc, deglucio2, vc50) s'entrena l'XGBoost individual de riscos
competitius (esdeveniment contra mort, paràmetres congelats de src.train_final) amb els seus landmarks, i:

  A. Sobre les MATEIXES visites del model conjunt i el MATEIX resultat "en qualsevol ordre" que l'exp11, es
     compara amb P(esdeveniment, primer o segon) del model de cinc estats. Diferència aparellada amb bootstrap
     de pacients.
  B. Sobre les visites on l'ALTRE esdeveniment ja ha passat (p. ex. ja porta VNI: i la gastrostomia?), que el
     model de cinc estats no cobreix, s'avalua el model separat (AUC i calibratge a 6 i 12 mesos).

Ús:
    python -m experiments.exp12_separats fit       # 20 ajustos, memòria cau privada a data_proc/exp12
    python -m experiments.exp12_separats summary   # results/exp12_separats/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.anticipacio_app import FORM
from experiments.exp5_intervals import auc_samples
from experiments.exp7_tuning import frame
from experiments.exp11_marginal_r1r2 import CACHE as CACHE11, calib, ipcw, marginal_outcome
from src import features_pipeline as fp
from src.train_final import make_xgb

OUT = Path("results/exp12_separats")
CACHE = Path("data_proc/exp12")
PAIRS = {"joint_proc": ("gastro_proc", "vni_proc"), "joint_nec": ("deglucio2", "vc50")}
LABEL = {"gastro_proc": "gastrostomia", "vni_proc": "VNI", "deglucio2": "deglució ≤2", "vc50": "CV<50%"}
REPS = 1000


def other_seen(bundle, lm, other):
    """1 si a la data del landmark ja consta l'altre esdeveniment (límit superior de l'interval ≤ L)."""
    pac = bundle["pac"]
    hi = lm.subject_id.map(pac[other + "_thi"].where(pac[other + "_estat"].eq("esdeveniment")))
    return (hi <= lm.L).to_numpy()


def fit():
    bundle = fp.load_split_bundle("data_proc/train")
    CACHE.mkdir(parents=True, exist_ok=True)
    for joint, events in PAIRS.items():
        d = frame(bundle, joint)
        for k, ev in enumerate(events):
            dest = CACHE / f"{ev}.npz"
            if dest.exists():
                print(ev, "ja calculat", flush=True)
                continue
            lm = fp.build_landmarks(bundle, ev, censor_mode="mid").reset_index(drop=True)
            assert lm.subject_id.map(bundle["pac"].fold).eq(lm.fold).all()
            on_joint = np.full((len(d), 12), np.nan)
            on_own = np.full((len(lm), 12), np.nan)
            for fold in range(5):
                tr = lm[lm.fold != fold]
                assert not set(tr.subject_id) & set(d.subject_id[d.fold == fold])
                x, y = fp.expandeix(tr, FORM)
                model = make_xgb(ev, n_jobs=8).fit(x, y)
                va = d.fold == fold
                on_joint[va.to_numpy()] = fp.cif(model, d[va], FORM, n_classes=3)[:, :, 1]
                vo = lm.fold == fold
                on_own[vo.to_numpy()] = fp.cif(model, lm[vo], FORM, n_classes=3)[:, :, 1]
                print(ev, "fold", fold, flush=True)
            np.savez(dest, on_joint=on_joint, on_own=on_own)


def paired(y, a, b, groups, reps=REPS, seed=42):
    ids, idx = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    w = np.vstack([np.ones(len(ids)), rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=reps)])[:, idx]
    sa, sb = auc_samples(y, a, w), auc_samples(y, b, w)
    d = sb - sa
    return sa[0], np.nanquantile(sa[1:], [.025, .975]), sb[0], np.nanquantile(sb[1:], [.025, .975]), d[0], \
        np.nanquantile(d[1:], [.025, .975])


def summary():
    sys.stdout.reconfigure(encoding="utf-8")
    bundle = fp.load_split_bundle("data_proc/train")
    OUT.mkdir(parents=True, exist_ok=True)
    L = ["Models separats (un XGBoost per esdeveniment, riscos competitius amb la mort) contra el model de cinc "
         "estats de l'app. Mateixes 45 variables i folds per pacient; només entrenament; IC95% per bootstrap de "
         f"pacients ({REPS} rèpliques).", ""]
    rows_a, rows_b = [], []
    for joint, events in PAIRS.items():
        d = frame(bundle, joint)
        P11 = dict(np.load(CACHE11 / f"{joint}.npz"))
        g = d.subject_id.to_numpy()
        L.append(f"=== {joint} ===")
        L.append("A. Mateixes visites (abans de cap esdeveniment), resultat 'en qualsevol ordre':")
        for k, ev in enumerate(events):
            P = dict(np.load(CACHE / f"{ev}.npz"))
            for h in (6, 12):
                y, stop = marginal_outcome(d, k + 1, h)
                known = ~np.isnan(y)
                states, sep = P11["ever"][:, h - 1, k], P["on_joint"][:, h - 1]
                a, ai, b, bi, dd, di = paired(y[known].astype(bool), states[known], sep[known], g[known])
                w = ipcw(y, stop, h)
                ece_s, pred_s, obs = calib(states, np.nan_to_num(y), w)
                ece_p, pred_p, _ = calib(sep, np.nan_to_num(y), w)
                incoh = float((sep < P11["first"][:, h - 1, k] - 1e-9).mean())
                rows_a.append(dict(target=joint, event=ev, h=h, auc_states=a, auc_states_lo=ai[0], auc_states_hi=ai[1],
                                   auc_separat=b, auc_separat_lo=bi[0], auc_separat_hi=bi[1], delta=dd, delta_lo=di[0],
                                   delta_hi=di[1], obs_ipcw=obs, pred_states=pred_s, pred_separat=pred_p,
                                   ece_states=ece_s, ece_separat=ece_p, incoherent=incoh))
                L.append(f"   {LABEL[ev]:>13} {h:>2} m: 5 estats {a:.3f} [{ai[0]:.3f}-{ai[1]:.3f}] | separat {b:.3f} "
                         f"[{bi[0]:.3f}-{bi[1]:.3f}] | Δ separat−5 estats {dd:+.3f} [{di[0]:+.3f}, {di[1]:+.3f}] | "
                         f"observat {obs:.1%}, predit {pred_s:.1%} (5 estats) / {pred_p:.1%} (separat), ECE "
                         f"{ece_s:.3f} / {ece_p:.3f} | separat < 'primer' del 5 estats en {incoh:.1%} visites")
        L.append("B. Visites on l'altre esdeveniment ja consta (el model de cinc estats no hi prediu res):")
        for k, ev in enumerate(events):
            other = events[1 - k]
            lm = fp.build_landmarks(bundle, ev, censor_mode="mid").reset_index(drop=True)
            P = dict(np.load(CACHE / f"{ev}.npz"))
            after = other_seen(bundle, lm, other)
            for subset, m in (("tots els landmarks", np.ones(len(lm), bool)), ("després de l'altre", after),
                              ("abans de l'altre", ~after)):
                sub = lm[m].reset_index(drop=True)
                for h in (6, 12):
                    p = P["on_own"][m, h - 1]
                    auc, cases = fp.auc_t(p, sub, 1, h)
                    T, c = sub["T"].to_numpy(), sub.causa.to_numpy()
                    yb = (c == 1) & (T <= h)
                    known = yb | (T > h)
                    ids = sub.subject_id.to_numpy()[known]
                    a = auc_samples(yb[known], p[known], np.vstack([np.ones(known.sum()), np.random.default_rng(1)
                                    .multinomial(len(np.unique(ids)), np.full(len(np.unique(ids)), 1 / len(np.unique(ids))),
                                                 size=REPS)[:, np.unique(ids, return_inverse=True)[1]]]))
                    ece = fp.calib_ece_aj(p, sub, 1, h)[0]
                    obs = fp.aalen_johansen_cif(T, c, 1, h)
                    rows_b.append(dict(target=joint, event=ev, subset=subset, h=h, visits=int(len(sub)),
                                       patients=int(sub.subject_id.nunique()), cases=int(cases), auc=auc,
                                       lo=np.nanquantile(a[1:], .025), hi=np.nanquantile(a[1:], .975), ece=ece,
                                       pred=float(p.mean()), obs_aj=obs))
                    r = rows_b[-1]
                    L.append(f"   {LABEL[ev]:>13} | {subset:>18} | {h:>2} m: {r['visits']} visites, {r['cases']} casos, "
                             f"AUC {auc:.3f} [{r['lo']:.3f}-{r['hi']:.3f}], predit {r['pred']:.1%} / observat {obs:.1%}, "
                             f"ECE {ece:.3f}")
        L.append("")
    L += ["Notes:",
          "- A: el resultat 'en qualsevol ordre' i l'IPCW són els de l'exp11; el model separat s'entrena amb els seus "
          "propis landmarks (inclou visites posteriors a l'altre esdeveniment) i s'avalua sobre les visites del conjunt.",
          "- 'separat < primer': visites on el model separat dona menys probabilitat de l'esdeveniment en qualsevol ordre "
          "que la del cinc estats de tenir-lo primer (incoherència si es mostressin junts).",
          "- B: AUC dependent del temps i ECE contra Aalen–Johansen, com al bloc A; 'després de l'altre' = el límit "
          "superior de l'interval de l'altre esdeveniment és anterior o igual al landmark."]
    (OUT / "resum.txt").write_text("\n".join(L), encoding="utf-8")
    pd.DataFrame(rows_a).to_csv(OUT / "mateixes_visites.csv", index=False)
    pd.DataFrame(rows_b).to_csv(OUT / "despres_primer.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    {"fit": fit, "summary": summary}[sys.argv[1]]()
