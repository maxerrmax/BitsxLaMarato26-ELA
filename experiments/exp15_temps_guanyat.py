"""Què guanya el metge, en temps (exp15). Validació creuada i, una sola vegada, el test reservat (autoritzat 13/12).

Fa servir les prediccions fora de fold del model de l'app (cinc estats, 45 variables) que deixa l'exp13
(`data_proc/exp13/joint_proc.npz`, mateixes visites i particions). Per a cada pacient que arriba a la fita
(gastrostomia o VNI com a primer esdeveniment), mira la primera visita en què el model avisa (risc a 6 mesos
≥ llindar) i quant faltava per a la fita: és l'antelació. Ho compara amb el senyal clínic clàssic:
  gastrostomia → deglució ≤ 2 (ítem 3 de l'ALSFRS-R)
  VNI          → capacitat vital < 50%
També dona les falses alarmes: quants pacients sense cap fita en el seguiment el model avisa alguna vegada.
    python -m experiments.exp15_temps_guanyat           # validació creuada
    python -m experiments.exp15_temps_guanyat --prova   # prova el codi del test (no escriu res)
    python -m experiments.exp15_temps_guanyat --test    # test reservat, una sola vegada (autoritzat 13/12)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.anticipacio_app import FORM
from experiments.exp4_joint import joint_landmarks
from experiments.exp6_data import transition_data
from experiments.exp7_tuning import frame
from src import inference as inf
from src.state_inference import predict_states
from src import features_pipeline as fp

OUT = Path("results/exp15_temps_guanyat")
CACHE = Path("data_proc/exp13/joint_proc.npz")
LLINDARS = [0.10, 0.15, 0.20]
REPS = 1000


def per_pacient(d, risk, cause, clinic):
    """Una fila per pacient que arriba a la fita `cause`: antelació del model i del senyal clínic (mesos)."""
    d = d.assign(risk=risk, clinic=clinic)
    ev = d[d.causa.eq(cause)]
    rows = []
    for sid, g in ev.groupby("subject_id"):
        g = g.sort_values("L")
        row = {"subject_id": sid, "primera": g["T"].iloc[0], "bulbar": g.inici_bulbar.iloc[0]}
        for thr in LLINDARS:
            hit = g[g.risk >= thr]
            row[f"model_{thr}"] = hit["T"].iloc[0] if len(hit) else 0.0
        c = g[g.clinic]
        row["clinic"] = c["T"].iloc[0] if len(c) else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def falses(d, risk, months=12):
    """Pacients seguits ≥12 mesos sense cap fita ni mort: quants el model avisa alguna vegada."""
    d = d.assign(risk=risk)
    free = d.groupby("subject_id").filter(lambda g: g.causa.isin([1, 2, 3]).sum() == 0 and g["T"].max() >= months)
    return {thr: free.groupby("subject_id").risk.max().ge(thr).mean() for thr in LLINDARS}, free.subject_id.nunique()


def vpp(d, risk, cause, thr, h=6):
    """Per visita: dels avisos (risc a 6 m >= llindar), quants tenen la fita en 6 mesos (sense els censurats abans)."""
    known = (d["T"] > h) | d.causa.ne(0)
    ev = d.causa.eq(cause) & d["T"].le(h)
    a = (risk >= thr) & known.to_numpy()
    return {"visites_avis": a.mean() / known.mean(), "vpp_6m": ev.to_numpy()[a].mean(),
            "vpn_6m": 1 - ev.to_numpy()[~(risk >= thr) & known.to_numpy()].mean()}


def boot_median(x, rng):
    x = np.asarray(x, float)
    m = [np.median(rng.choice(x, len(x))) for _ in range(REPS)]
    return np.median(x), *np.quantile(m, [.025, .975])


def analyse(d, base, rng):
    rows, lines = [], []
    vc = d.vc_pct if "vc_pct" in d else d.fvc_pct
    for cause, name, col, clinic, cname in [(1, "gastrostomia", 0, d.Q3_Swallowing.le(2).to_numpy(), "deglució ≤ 2"),
                                            (2, "VNI", 1, vc.lt(50).to_numpy(), "capacitat vital < 50%")]:
        p = per_pacient(d, base[:, col], cause, clinic)
        fa, nfree = falses(d, base[:, col])
        n = len(p)
        for thr in LLINDARS:
            lead = p[f"model_{thr}"]
            gain = lead - p["clinic"]
            med, lo, hi = boot_median(lead, rng)
            gmed, glo, ghi = boot_median(gain, rng)
            rows.append(dict(fita=name, llindar=thr, pacients=n, avisats=(lead > 0).mean(), avisats_3m=(lead >= 3).mean(),
                             antelacio_mediana=med, antelacio_inf=lo, antelacio_sup=hi,
                             clinic_avisats=(p.clinic > 0).mean(), clinic_mediana=np.median(p.clinic),
                             guany_mediana=gmed, guany_inf=glo, guany_sup=ghi, abans_que_clinic=(lead > p.clinic).mean(),
                             alhora_que_clinic=((lead == p.clinic) & (lead > 0)).mean(), despres_que_clinic=(lead < p.clinic).mean(),
                             cap_avisa=((lead == 0) & (p.clinic == 0)).mean(),
                             nomes_model=((lead > 0) & (p.clinic == 0)).mean(), **vpp(d, base[:, col], cause, thr),
                             pacients_sense_fita=nfree, falsa_alarma=fa[thr]))
        lines.append(f"{name}: {n} pacients amb la fita; senyal clínic: {cname}")
    return pd.DataFrame(rows), lines


def save(t, lines, out, head=""):
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "metriques.tsv", sep="\t", index=False, float_format="%.4f")
    (out / "notes.txt").write_text(head + "\n".join(lines) + "\n", encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n".join(lines)); print(t.round(3).to_string(index=False))


DECLARACIO = """Avaluació declarada del temps d'avís al test històric (data_proc/test, 1.951 pacients), una sola vegada.
Autoritzada per en Marcel el 13/12, després de l'exp10. No es tria res: el model és el paquet de l'app
clinical_form.joblib (cinc estats, 45 variables, entrenat amb els 7.800 pacients d'entrenament), objectiu
joint_proc, i les mètriques i els llindars (10, 15 i 20%; principal 15%) són exactament els de la validació
creuada (results/exp15_temps_guanyat/metriques.tsv), calculats abans. Les xifres es reporten tal com surtin.
"""


def corregeix_test():
    """La primera versió comptava com a «alhora» els pacients en què no avisava cap dels dos (antelació 0 = 0).
    Es corregeix amb identitats sobre els agregats del test ja escrits; el test no es torna a llegir."""
    t = pd.read_csv(OUT / "test" / "metriques.tsv", sep="\t")
    tots_dos = t.avisats - t.nomes_model                       # avisen el model i el senyal clínic
    t["cap_avisa"] = 1 - (t.avisats + t.clinic_avisats - tots_dos)
    t["alhora_que_clinic"] = t.alhora_que_clinic - t.cap_avisa
    t.to_csv(OUT / "test" / "metriques_corregides.tsv", sep="\t", index=False, float_format="%.4f")
    (OUT / "test" / "correccio.txt").write_text(corregeix_test.__doc__.strip() + "\n", encoding="utf-8")
    print(t[["fita", "llindar", "abans_que_clinic", "alhora_que_clinic", "despres_que_clinic", "cap_avisa"]].round(3).to_string(index=False))


def test_frame(bundle):
    d = joint_landmarks(bundle, "joint_proc").sort_values(["subject_id", "L"]).reset_index(drop=True)
    transition_data(bundle, d, "joint_proc")
    return d


def predict_app(d, pkg):
    first, both, _ = predict_states(pkg["models"]["joint_proc"]["states"], d, FORM)
    return np.c_[first[:, 5, 1], first[:, 5, 2]]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", action="store_true", help="avaluació declarada al test (falla si ja s'ha fet)")
    ap.add_argument("--corregeix-test", action="store_true",
                    help="recalcula «alhora» i «cap avisa» del test a partir de metriques.tsv (no llegeix el test)")
    ap.add_argument("--prova", action="store_true", help="prova el codi del test amb 300 pacients d'entrenament")
    a = ap.parse_args()
    rng = np.random.default_rng(42)
    if a.corregeix_test:
        corregeix_test()
        return
    if a.test or a.prova:
        pkg = inf._load("clinical")
        assert pkg["version"] == 2 and list(pkg["features"]) == list(FORM), "Cal el paquet clinical_form.joblib"
        train = fp.load_split_bundle("data_proc/train")
        if a.prova:
            sub = dict(train); sub["pac"] = train["pac"].loc[list(train["pac"].index[:300])]
            d = test_frame(sub)
            t, lines = analyse(d, predict_app(d, pkg), rng)
            print(t.round(3).to_string()); print("Prova correcta (in-sample, sense valor). No s'ha escrit res.")
            return
        out = OUT / "test"
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "avaluacio_declarada.txt", "x", encoding="utf-8") as fh:
            fh.write(DECLARACIO)
        test = fp.load_split_bundle("data_proc/test")
        assert len(test["pac"]) == 1951 and train["pac"].index.intersection(test["pac"].index).empty
        d = test_frame(test)
        t, lines = analyse(d, predict_app(d, pkg), rng)
        save(t, lines, out, DECLARACIO + "\n")
        return
    z = np.load(CACHE, allow_pickle=True)
    d = frame(fp.load_split_bundle("data_proc/train"), "joint_proc")
    assert (d.subject_id.to_numpy() == z["subject_id"]).all()
    t, lines = analyse(d, z["base"], rng)
    save(t, lines, OUT)


if __name__ == "__main__":
    main()
