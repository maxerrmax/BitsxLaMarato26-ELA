"""Llindars de l'alerta de veu a partir de dades (VOC-ALS, 102 persones amb ELA, objectiu Q3 ≤ 2).

1. Prediccions fora de fold del model de l'app (voice_aug = V5: logística amb còpies augmentades només dels
   participants d'entrenament; mateixes particions que experiments.voice_local). Llindar amb sensibilitat ≥80%
   i especificitat, amb IC per bootstrap de persones.
2. SEM i MDC95 = 1,96·√2·SEM de la puntuació dins de cada persona entre condicions acústiques simulades
   (results/audio_stress). Són re-gravacions SIMULADES de la mateixa veu, no una fiabilitat test-retest real.

Ús: python -m experiments.veu_llindars   →   results/veu_llindars/{resum.txt, llindars.csv, mdc.csv}
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.audio_compare import select
from experiments.audio_stress import ROOT

OUT = Path("results/veu_llindars")
# Condicions que corresponen al que fa l'app: original, sala, soroll d'alta freqüència i canal de telèfon amb
# l'ajust de banda que aplica src.inference.predict_voice(robust=True). 'phone' sense ajust i 'augment' (el soroll
# amb què s'entrena V5) es reporten com a sensibilitat.
MAIN = ["clean", "room", "band", "phone_matched"]
EXTRA = ["phone", "augment"]
CURRENT = dict(alert=0.40, drop=0.12, k_sd=2.0, sd_floor=0.03)
SENS_TARGET = 0.80
REPS = 2000


def extract_missing(als):
    """Crea a la memòria cau privada les condicions que falten (mateix codi i llavors que audio_stress/audio_phone)."""
    import joblib
    from experiments.audio_phone import phone
    from experiments.audio_stress import TASKS, extract, vf
    root = next(Path("data").rglob("*_phonationA.wav")).parent
    paths = [root / f"{sid}_{task}.wav" for sid in als.ID for task in TASKS]
    assert all(q.is_file() for q in paths)
    ROOT.mkdir(parents=True, exist_ok=True)
    with joblib.Parallel(n_jobs=4) as workers:
        for scene in ("room", "band"):
            dest = ROOT / f"V0_{scene}.pkl"
            if not dest.exists():
                rows = workers(joblib.delayed(extract)(q, scene, "V0") for q in paths)
                data, _ = vf._aggregate_participant_features(pd.DataFrame(rows))
                assert list(data.ID) == list(als.ID)
                data.to_pickle(dest)
                print("extret", scene, flush=True)
        if not (ROOT / "V0_phone_matched.pkl").exists():
            rows = workers(joblib.delayed(phone)(q) for q in paths)
            for i, scene in enumerate(("phone", "phone_matched")):
                data, _ = vf._aggregate_participant_features(pd.DataFrame([r[i] for r in rows]))
                assert list(data.ID) == list(als.ID)
                data.to_pickle(ROOT / f"V0_{scene}.pkl")
            print("extret phone", flush=True)


def load():
    data = pd.read_csv("data_proc/vocals_wav_features.csv")
    als = data.loc[data.Category.eq("ALS") & data.Q3_Swallowing.notna()]
    assert len(als) == 102 and als.ID.is_unique
    extract_missing(als)
    cols = list(als.filter(regex="^(vowel_|ddk_)"))
    assert len(cols) == 59
    y = (als.Q3_Swallowing <= 2).to_numpy(int)
    scenes = {}
    for s in MAIN + EXTRA:
        f = ROOT / f"V0_{s}.pkl"
        if f.exists():
            df = pd.read_pickle(f)
            assert list(df.ID) == list(als.ID)
            scenes[s] = df[cols].to_numpy(float)
    scenes["clean"] = als[cols].to_numpy(float)
    return y, scenes


def oof(y, scenes):
    aug = scenes["augment"]
    pred = {s: np.zeros(len(y)) for s in scenes}
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(scenes["clean"], y):
        model = select(scenes["clean"], y, tr, aug)
        for s, x in scenes.items():
            pred[s][va] = model.predict_proba(x[va])[:, 1]
    return pred


def threshold_for(y, p, sens):
    """Llindar més alt amb sensibilitat ≥ sens (puntuació ≥ llindar → positiu)."""
    pos = np.sort(p[y == 1])[::-1]
    k = int(np.ceil(sens * len(pos)))
    return pos[k - 1]


def rates(y, p, t):
    return (p[y == 1] >= t).mean(), (p[y == 0] < t).mean()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    y, scenes = load()
    pred = oof(y, scenes)
    p = pred["clean"]
    rng = np.random.default_rng(42)
    n = len(y)

    # ---------------------------------------------------------------- 1. llindar d'alerta
    t80 = threshold_for(y, p, SENS_TARGET)
    se, sp = rates(y, p, t80)
    se0, sp0 = rates(y, p, CURRENT["alert"])
    boot = []
    for _ in range(REPS):
        i = rng.integers(0, n, n)
        if y[i].sum() < 2 or y[i].sum() == n:
            continue
        tb = threshold_for(y[i], p[i], SENS_TARGET)
        boot.append((tb, *rates(y[i], p[i], tb), *rates(y[i], p[i], t80), *rates(y[i], p[i], CURRENT["alert"]),
                     roc_auc_score(y[i], p[i])))
    B = np.array(boot)
    q = lambda c: np.quantile(B[:, c], [.025, .975])
    auc = roc_auc_score(y, p)
    thr_rows = [
        dict(llindar="sens80_oof", valor=t80, sens=se, spec=sp, sens_lo=q(3)[0], sens_hi=q(3)[1],
             spec_lo=q(4)[0], spec_hi=q(4)[1], llindar_lo=q(0)[0], llindar_hi=q(0)[1]),
        dict(llindar="actual_0.40", valor=CURRENT["alert"], sens=se0, spec=sp0, sens_lo=q(5)[0], sens_hi=q(5)[1],
             spec_lo=q(6)[0], spec_hi=q(6)[1]),
    ]
    # Corba completa per si l'equip vol triar un altre punt de treball
    for t in np.round(np.arange(0.10, 0.61, 0.05), 2):
        a, b = rates(y, p, t)
        thr_rows.append(dict(llindar="corba", valor=t, sens=a, spec=b))

    # ---------------------------------------------------------------- 2. SEM i MDC
    def sem(names, mask=slice(None)):
        S = np.c_[[pred[s] for s in names]].T[mask]  # [persones, condicions]
        within = S.var(axis=1, ddof=1)
        sem_ = np.sqrt(within.mean())
        between = S.mean(axis=1).var(ddof=1)
        icc = max(0.0, (between - within.mean() / S.shape[1]) / (between - within.mean() / S.shape[1] + within.mean()))
        return sem_, 1.96 * np.sqrt(2) * sem_, icc, np.sqrt(within)

    main_names = [s for s in MAIN if s in pred]
    assert main_names == MAIN, main_names
    sets = {"principal": main_names,
            "principal+phone": main_names + [s for s in ["phone"] if s in pred],
            "principal+augment": main_names + [s for s in ["augment"] if s in pred]}
    mdc_rows = []
    for lab, names in sets.items():
        for grp, m in (("tots", np.ones(n, bool)), ("Q3<=2", y == 1), ("Q3>2", y == 0)):
            s_, mdc, icc, sd_i = sem(names, m)
            mdc_rows.append(dict(conjunt=lab, condicions="+".join(names), grup=grp, n=int(m.sum()), sem=s_,
                                 mdc95=mdc, icc=icc, sd_persona_mediana=float(np.median(sd_i)),
                                 sd_persona_p90=float(np.quantile(sd_i, .9))))
    # IC del MDC principal per bootstrap de persones
    S = np.c_[[pred[s] for s in main_names]].T
    w = S.var(axis=1, ddof=1)
    mdc_boot = [1.96 * np.sqrt(2) * np.sqrt(w[rng.integers(0, n, n)].mean()) for _ in range(REPS)]
    mdc_lo, mdc_hi = np.quantile(mdc_boot, [.025, .975])
    main_row = mdc_rows[0]
    sem_main, mdc_main = main_row["sem"], main_row["mdc95"]

    # Falses alarmes de la regla actual i de la proposada amb soroll pur (re-gravacions sense canvi real):
    # referència = mitjana de 3 condicions, nova gravació = la 4a condició (deixant-ne una fora cada cop).
    def false_alarm(limit_fn, drop):
        fa = dr = tot = 0
        for j in range(len(main_names)):
            base = np.delete(S, j, axis=1)[:, :3]
            new = S[:, j]
            mu, sd = base.mean(1), base.std(1, ddof=1)
            fa += (new > limit_fn(mu, sd)).sum()
            dr += (new < np.median(base, axis=1) - drop).sum()
            tot += n
        return fa / tot, dr / tot
    fa_now, drop_now = false_alarm(lambda mu, sd: mu + CURRENT["k_sd"] * np.maximum(CURRENT["sd_floor"], sd),
                                   CURRENT["drop"])
    fa_mdc, drop_mdc = false_alarm(lambda mu, sd: mu + mdc_main, mdc_main)

    # ---------------------------------------------------------------- resum
    L = []
    L.append("Llindars de l'alerta de veu a partir de dades. VOC-ALS: 102 persones amb ELA, 18 amb Q3 ≤ 2.")
    L.append("Model de l'app: voice_aug (V5). Prediccions fora de fold (5 particions estratificades per persona, "
             "random_state=42, com experiments.voice_local). El test clínic de PRO-ACT no hi intervé.")
    L.append(f"AUC fora de fold (gravació original): {auc:.3f} [{q(7)[0]:.3f}-{q(7)[1]:.3f}].")
    L.append("")
    L.append("1. Llindar d'alerta (sensibilitat objectiu ≥80%, bootstrap de persones, "
             f"{len(B)} rèpliques vàlides de {REPS})")
    L.append(f"   Proposat: puntuació ≥ {t80:.2f} → sensibilitat {se:.0%} ({int((p[y==1]>=t80).sum())}/18) "
             f"[{q(3)[0]:.0%}-{q(3)[1]:.0%}], especificitat {sp:.0%} [{q(4)[0]:.0%}-{q(4)[1]:.0%}].")
    L.append(f"   IC95% del propi llindar (tornant-lo a triar a cada rèplica): {q(0)[0]:.2f}-{q(0)[1]:.2f}.")
    L.append(f"   Actual 0,40 → sensibilitat {se0:.0%} [{q(5)[0]:.0%}-{q(5)[1]:.0%}], "
             f"especificitat {sp0:.0%} [{q(6)[0]:.0%}-{q(6)[1]:.0%}].")
    L.append("   Amb 18 positius cada positiu val 5,6 punts de sensibilitat: l'IC és ample i el llindar és orientatiu.")
    L.append("")
    L.append("2. Variabilitat de la puntuació dins de cada persona (SEM) i canvi mínim detectable (MDC95 = 1,96·√2·SEM)")
    L.append(f"   Condicions principals: {', '.join(main_names)} (original; sala amb reflexió i soroll greu a 10 dB; "
             "soroll >4,2 kHz a 20 dB; canal de telèfon simulat amb l'ajust de banda de l'app).")
    L.append("   ATENCIÓ: són re-gravacions SIMULADES (la mateixa veu amb soroll afegit), no gravacions repetides de la "
             "mateixa persona en dies diferents. No capturen la variabilitat biològica ni la de fer la prova; el SEM "
             "real serà més gran (Stegmann 2020: CV dins de la persona del 29–79% en eines de codi obert).")
    for r in mdc_rows:
        L.append(f"   {r['conjunt']:>18} | {r['grup']:>5} (n={r['n']:>3}): SEM {r['sem']:.3f}, MDC95 {r['mdc95']:.3f}, "
                 f"ICC {r['icc']:.2f}, DE per persona mediana {r['sd_persona_mediana']:.3f} (p90 {r['sd_persona_p90']:.3f})")
    L.append(f"   MDC95 principal: {mdc_main:.3f} [IC95% {mdc_lo:.3f}-{mdc_hi:.3f}].")
    L.append("")
    L.append("3. Falses alarmes només per soroll (referència = 3 condicions, nova gravació = la 4a; sense canvi real)")
    L.append(f"   Regla actual (límit = ref + 2·max(0,03; DE)): supera el límit {fa_now:.1%} de les vegades; "
             f"baixada > 0,12 (no comparable): {drop_now:.1%}.")
    L.append(f"   Regla MDC (límit = ref + MDC95 = ref + {mdc_main:.2f}; baixada > MDC95): supera el límit {fa_mdc:.1%}; "
             f"baixada: {drop_mdc:.1%}.")
    L.append("   (L'alerta real demana 2 gravacions seguides per sobre del límit i la darrera ≥ llindar d'alerta, així "
             "que la taxa de falses alertes és més baixa que aquestes xifres per gravació.)")
    L.append("")
    L.append("Referències:")
    L += ["- Stipancic KL et al. 2018, doi:10.1044/2018_JSLHR-S-17-0366 (MDC = 1,96·√2·SEM en parla d'ELA).",
          "- Stegmann GM et al. 2024, doi:10.1080/21678421.2024.2371986 (MDC contra MCID d'una mesura automàtica).",
          "- Stegmann GM et al. 2020, doi:10.1159/000511671 (fiabilitat baixa de les variables acústiques de codi obert).",
          "- Tabor Gray L et al. 2023, doi:10.1044/2022_JSLHR-22-00522 (temps màxim de fonació).",
          "- Motta 2026, doi:10.1007/s10072-026-09076-3 (triatge, no diagnòstic).",
          "- Burke 2026, doi:10.2196/85142 (efecte d'aprenentatge en proves repetides).",
          "(DOIs facilitats per l'equip a partir de PubMed; no verificats en aquest script.)"]
    L.append("")
    L.append("Limitacions: VOC-ALS no té gravacions repetides; 18 positius; Q3 ≤ 2 autoinformat el mateix dia; les "
             "condicions acústiques són sintètiques (una realització per fitxer i condició); el model és el de l'app "
             "però les prediccions fora de fold vénen de models reentrenats sense cada persona.")
    (OUT / "resum.txt").write_text("\n".join(L), encoding="utf-8")
    pd.DataFrame(thr_rows).to_csv(OUT / "llindars.csv", index=False)
    pd.DataFrame(mdc_rows).to_csv(OUT / "mdc.csv", index=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()
