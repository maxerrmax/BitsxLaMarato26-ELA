"""
00_eda.py  -  bitsxLaMarato 2026, Repte 1: analisi exploratoria de PRO-ACT

Us:
    python 00_eda.py "data\\2026_07_28_PROACT_ALL_FORMS"

Surt (nomes resums agregats, es poden compartir):
    eda_resum.txt
    eda_buits.csv                 (% de buits per taula i columna)
    eda_alsfrs_items.png          (distribucio de cada item de l'ALSFRS / ALSFRS-R)
    eda_distribucions.png         (edat, temps des de l'inici, FVC%, pes, visites, seguiment...)
    eda_disponibilitat.png        (% de pacients amb cada variable clau)
"""
import os
import sys

import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "."
MES = 30.44
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def rd(nom):
    f = os.path.join(D, f"F_PROACT_{nom}.csv")
    return pd.read_csv(f, low_memory=False) if os.path.exists(f) else None


def num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def q(x, nom=""):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return f"{nom} n=0"
    return (f"{nom} mediana {x.median():.1f} [RIQ {x.quantile(.25):.1f}-{x.quantile(.75):.1f}], "
            f"min {x.min():.1f}, max {x.max():.1f} (n={len(x)})")


# ------------------------------------------------------------------ 1. BUITS PER TAULA
TAULES = ["ALSFRS", "FVC", "SVC", "VITALSIGNS", "DEMOGRAPHICS", "ALSHISTORY", "DEATHDATA",
          "RILUZOLE", "TREATMENT", "ELESCORIAL", "NEUROFILAMENT", "LABS", "ADVERSEEVENTS"]
T = {n: rd(n) for n in TAULES}
p("=== 1. TAULES: files, pacients, duplicats pacient+dia")
buits = []
DELTA = {"ALSFRS": "ALSFRS_Delta", "FVC": "Forced_Vital_Capacity_Delta", "SVC": "Slow_vital_Capacity_Delta",
         "VITALSIGNS": "Vital_Signs_Delta", "LABS": "Laboratory_Delta", "NEUROFILAMENT": "Collection_Delta"}
for n, df in T.items():
    if df is None:
        p(f"  {n}: (no trobat)")
        continue
    dup = ""
    if n in DELTA and DELTA[n] in df.columns:
        dup = f"| files duplicades pacient+dia: {int(df.duplicated(['subject_id', DELTA[n]]).sum())}"
    p(f"  {n}: {len(df)} files | {df.subject_id.nunique()} pacients {dup}")
    for c in df.columns:
        buits.append({"taula": n, "columna": c, "pct_buits": round(100 * df[c].isna().mean(), 1)})
pd.DataFrame(buits).to_csv("eda_buits.csv", index=False)
p("  (detall de buits per columna a eda_buits.csv)")

# ------------------------------------------------------------------ 2. ALSFRS
fr = T["ALSFRS"]
ITEMS = ["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting",
         "Q5a_Cutting_without_Gastrostomy", "Q5b_Cutting_with_Gastrostomy",
         "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs",
         "Q10_Respiratory", "R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency"]
fr = num(fr, ITEMS + ["ALSFRS_Delta", "ALSFRS_Total", "ALSFRS_R_Total"])
p("\n=== 2. ALSFRS")
p(q(fr.ALSFRS_Delta, "dia de la visita respecte a l'entrada:"))
p("  visites amb dia negatiu (abans de l'entrada):", int((fr.ALSFRS_Delta < 0).sum()))
es_R = fr[["R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency"]].notna().all(axis=1)
es_old = fr.Q10_Respiratory.notna() & ~es_R
p(f"  visites ALSFRS-R: {es_R.mean():.0%} | ALSFRS antiga: {es_old.mean():.0%} | sense part respiratoria: {(~es_R & ~es_old).mean():.0%}")
pac_tipus = pd.DataFrame({"s": fr.subject_id, "R": es_R, "O": es_old}).groupby("s").agg(R=("R", "any"), O=("O", "any"))
p(f"  pacients nomes ALSFRS-R: {(pac_tipus.R & ~pac_tipus.O).sum()} | nomes antiga: {(~pac_tipus.R & pac_tipus.O).sum()} "
  f"| barreja: {(pac_tipus.R & pac_tipus.O).sum()}")
fora = {c: int(((fr[c] < 0) | (fr[c] > 4)).sum()) for c in ITEMS}
p("  valors fora de 0-4:", {k: v for k, v in fora.items() if v} or "cap")
p("  Q5a i Q5b omplerts alhora:", int((fr.Q5a_Cutting_without_Gastrostomy.notna() & fr.Q5b_Cutting_with_Gastrostomy.notna()).sum()))
# coherencia del total registrat amb la suma dels items (ALSFRS-R)
suma = fr[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting", "Q6_Dressing_and_Hygiene",
           "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs", "R_1_Dyspnea", "R_2_Orthopnea",
           "R_3_Respiratory_Insufficiency"]].sum(axis=1, min_count=11) + \
    fr.Q5a_Cutting_without_Gastrostomy.fillna(fr.Q5b_Cutting_with_Gastrostomy)
dif = (suma - fr.ALSFRS_R_Total).dropna()
p(f"  ALSFRS_R_Total vs suma d'items: coincideix en {(dif == 0).mean():.1%} de {len(dif)} visites comparables")
g = fr.dropna(subset=["ALSFRS_Delta"]).sort_values(["subject_id", "ALSFRS_Delta"])
nv = g.groupby("subject_id").size()
seg = g.groupby("subject_id").ALSFRS_Delta.agg(lambda s: s.max() - s.min()) / MES
gap = g.groupby("subject_id").ALSFRS_Delta.diff().dropna()
p(q(nv, "  visites per pacient:"))
p(q(seg, "  seguiment amb ALSFRS (mesos):"))
p(q(gap, "  dies entre visites:"))
p("  pacients amb 1 sola visita:", int((nv == 1).sum()))

# ------------------------------------------------------------------ 3. FVC
fv = T["FVC"]
cols_fvc = ["Forced_Vital_Capacity_Delta", "subject_normal"] + \
    [f"{a}_Trial_{i}" for a in ("Subject_Liters", "pct_of_Normal") for i in (1, 2, 3)]
fv = num(fv, cols_fvc)
p("\n=== 3. FVC")
p("  unitats:", fv.Forced_Vital_Capacity_Units.value_counts(dropna=False).to_dict())
pct_raw = fv[[f"pct_of_Normal_Trial_{i}" for i in (1, 2, 3)]].max(axis=1)
lit = fv[[f"Subject_Liters_Trial_{i}" for i in (1, 2, 3)]].max(axis=1)
p(f"  % informat directament: {pct_raw.notna().mean():.0%} | litres informats: {lit.notna().mean():.0%} "
  f"| predit (subject_normal) informat: {fv.subject_normal.notna().mean():.0%}")
p(q(lit, "  litres (max dels intents):"))
p("  litres > 20 (probablement mL):", int((lit > 20).sum()))
lit_l = np.where(lit > 20, lit / 1000, lit)
pct = pct_raw.fillna(pd.Series(100 * lit_l / fv.subject_normal.where(fv.subject_normal > 0), index=fv.index))
p(q(pct, "  FVC% (informat o calculat):"))
p("  FVC% < 5 o > 200 (sospitos):", int(((pct < 5) | (pct > 200)).sum()))

# ------------------------------------------------------------------ 4. PES
vs = num(T["VITALSIGNS"], ["Weight", "Height", "Vital_Signs_Delta"])
p("\n=== 4. PES I ALCADA")
p("  unitats pes:", vs.Weight_Units.value_counts(dropna=False).to_dict())
lb = vs.Weight_Units.astype(str).str.lower().str.contains("pound|lb", regex=True)
kg = pd.Series(np.where(lb, vs.Weight * 0.4536, vs.Weight), index=vs.index)
p(q(kg, "  pes (kg):"))
p("  pes < 25 o > 250 kg:", int(((kg < 25) | (kg > 250)).sum()))
w = pd.DataFrame({"s": vs.subject_id, "t": vs.Vital_Signs_Delta, "kg": kg}).dropna()
w = w[(w.kg > 25) & (w.kg < 250)].sort_values(["s", "t"])
salt = w.groupby("s").kg.pct_change().abs()
p("  salts de pes >20% entre mesures consecutives:", int((salt > .20).sum()), "de", int(salt.notna().sum()))
if "Height" in vs.columns:
    p(f"  alcada informada: {vs.Height.notna().mean():.0%} de les files (per IMC)")

# ------------------------------------------------------------------ 5. DEMOGRAFIA, HISTORIA, MORT
dm = num(T["DEMOGRAPHICS"], ["Age"])
p("\n=== 5. DEMOGRAFIA I HISTORIA")
p(q(dm.Age, "  edat:"))
p("  sexe (cru):", dm.Sex.value_counts(dropna=False).to_dict())
hx = num(T["ALSHISTORY"], ["Onset_Delta", "Diagnosis_Delta"])
p("  files ALSHISTORY per pacient > 1:", int((hx.groupby("subject_id").size() > 1).sum()))
p("  Site_of_Onset:", hx.Site_of_Onset.value_counts(dropna=False).to_dict())
on = hx.groupby("subject_id").Onset_Delta.min()
dg = hx.groupby("subject_id").Diagnosis_Delta.min()
p(q(-on / MES, "  mesos des de l'inici de simptomes fins a l'entrada:"))
p("  inici posterior a l'entrada (Onset_Delta > 0):", int((on > 0).sum()))
p(q((dg - on).dropna() / MES, "  retard diagnostic (mesos):"))
p("  diagnostic abans de l'inici (impossible):", int(((dg - on) < 0).sum()))

dd = num(T["DEATHDATA"], ["Death_Days"])
died = dd.Subject_Died.astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1"])
p("\n=== 6. MORT")
p("  Subject_Died:", dd.Subject_Died.value_counts(dropna=False).to_dict())
p(q(dd.Death_Days[died] / MES, "  mesos fins a la mort (morts):"))
ult = g.groupby("subject_id").ALSFRS_Delta.max()
dmort = dd[died].groupby("subject_id").Death_Days.min()
x = pd.concat([ult, dmort], axis=1, keys=["ult", "mort"]).dropna()
p("  morts amb visita ALSFRS posterior a la mort (incoherent):", int((x.ult > x.mort).sum()), "de", len(x))
p(q((x.mort - x.ult) / MES, "  mesos entre l'ultima visita i la mort:"))

# ------------------------------------------------------------------ 7. TRACTAMENT, RILUZOLE
p("\n=== 7. ASSAIG I TRACTAMENT")
if T["TREATMENT"] is not None:
    p("  Study_Arm (pacients):", T["TREATMENT"].groupby("subject_id").Study_Arm.first().value_counts(dropna=False).to_dict())
if T["RILUZOLE"] is not None:
    p("  Riluzole (pacients):", T["RILUZOLE"].groupby("subject_id").Subject_used_Riluzole.first().value_counts(dropna=False).to_dict())

# ------------------------------------------------------------------ 8. DISPONIBILITAT PER PACIENT
pac = pd.Index(g.subject_id.unique(), name="subject_id")
fv_ok = pd.DataFrame({"s": fv.subject_id, "pct": pct}).dropna()
disp = {
    "ALSFRS (>=1 visita)": 1.0,
    "ALSFRS (>=2 visites)": (nv >= 2).mean(),
    "ALSFRS-R (alguna visita)": pac.isin(fr.loc[es_R, "subject_id"]).mean(),
    "FVC% (>=1)": pac.isin(fv_ok.s).mean(),
    "FVC% (>=2)": pac.isin(fv_ok.s.value_counts()[lambda v: v >= 2].index).mean(),
    "Pes (>=1)": pac.isin(w.s).mean(),
    "Pes (>=2)": pac.isin(w.s.value_counts()[lambda v: v >= 2].index).mean(),
    "Edat": pac.isin(dm.loc[dm.Age.notna(), "subject_id"]).mean(),
    "Data d'inici": pac.isin(on.dropna().index).mean(),
    "Data de diagnostic": pac.isin(dg.dropna().index).mean(),
    "Lloc d'inici": pac.isin(hx.loc[hx.Site_of_Onset.notna(), "subject_id"]).mean(),
    "Estat vital (DEATHDATA)": pac.isin(dd.subject_id).mean(),
}
if T["NEUROFILAMENT"] is not None:
    disp["Neurofilament"] = pac.isin(T["NEUROFILAMENT"].subject_id).mean()
if T["SVC"] is not None:
    disp["SVC"] = pac.isin(T["SVC"].subject_id).mean()
p("\n=== 8. DISPONIBILITAT PER PACIENT (sobre", len(pac), "pacients amb ALSFRS)")
for k, v in disp.items():
    p(f"  {k}: {v:.0%}")

with open("eda_resum.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG))

# ------------------------------------------------------------------ FIGURES
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("(per a les figures: pip install matplotlib)")
    sys.exit(0)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Figura A: distribucio de cada item (proporcio de visites amb cada puntuacio, incloent buits)
noms = {"Q1_Speech": "1 Parla", "Q2_Salivation": "2 Salivació", "Q3_Swallowing": "3 Deglució",
        "Q4_Handwriting": "4 Escriptura", "Q5a_Cutting_without_Gastrostomy": "5a Tallar (sense GT)",
        "Q5b_Cutting_with_Gastrostomy": "5b Tallar (amb GT)", "Q6_Dressing_and_Hygiene": "6 Vestir-se",
        "Q7_Turning_in_Bed": "7 Girar-se", "Q8_Walking": "8 Caminar", "Q9_Climbing_Stairs": "9 Escales",
        "Q10_Respiratory": "10 Respiració (antiga)", "R_1_Dyspnea": "R1 Dispnea", "R_2_Orthopnea": "R2 Ortopnea",
        "R_3_Respiratory_Insufficiency": "R3 Insuf. resp."}
cats = [4, 3, 2, 1, 0, "buit"]
cols = ["#1a9850", "#91cf60", "#fee08b", "#fc8d59", "#d73027", "#d9d9d9"]
tab = pd.DataFrame({c: [((fr[c] == k).mean() if k != "buit" else fr[c].isna().mean()) for k in cats] for c in ITEMS},
                   index=cats).T
fig, ax = plt.subplots(figsize=(8, 5))
left = np.zeros(len(tab))
for k, col in zip(cats, cols):
    ax.barh([noms[c] for c in tab.index], tab[k], left=left, color=col, label=str(k), edgecolor="white", lw=.5)
    left += tab[k].values
ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xlabel(f"Proporció de visites (n={len(fr)})")
ax.legend(title="Puntuació", ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0))
fig.tight_layout(); fig.savefig("eda_alsfrs_items.png", dpi=200); plt.close(fig)

# Figura B: distribucions principals
panels = [
    (dm.Age.dropna(), "Edat a l'entrada (anys)", None),
    ((-on.dropna() / MES).clip(0, 120), "Mesos des de l'inici fins a l'entrada", None),
    ((dg - on).dropna().clip(lower=0) / MES, "Retard diagnòstic (mesos)", None),
    (pct.dropna().clip(0, 200), "FVC (% del predit), totes les mesures", 50),
    (w.groupby("s").kg.first(), "Pes a la primera mesura (kg)", None),
    (nv, "Visites ALSFRS per pacient", None),
    (seg.clip(0, 60), "Seguiment amb ALSFRS (mesos)", None),
    (gap.clip(0, 200), "Dies entre visites consecutives", None),
    (dd.Death_Days[died].dropna() / MES, "Mesos des de l'entrada fins a la mort", None),
]
fig, axs = plt.subplots(3, 3, figsize=(11, 8))
for ax, (x, tit, vl) in zip(axs.flat, panels):
    ax.hist(x, bins=40, color="#4575b4", edgecolor="white", lw=.3)
    if vl:
        ax.axvline(vl, color="#d73027", ls="--", lw=1)
    ax.set_title(f"{tit}\n(n={len(x)}, mediana {np.median(x):.1f})", fontsize=8.5)
fig.tight_layout(); fig.savefig("eda_distribucions.png", dpi=200); plt.close(fig)

# Figura C: disponibilitat
fig, ax = plt.subplots(figsize=(7, 4.5))
ks = list(disp.keys())[::-1]; vs_ = [disp[k] for k in ks]
ax.barh(ks, vs_, color=["#4575b4" if v >= .6 else "#fc8d59" for v in vs_])
for i, v in enumerate(vs_):
    ax.text(v + .01, i, f"{v:.0%}", va="center", fontsize=8)
ax.set_xlim(0, 1.1); ax.set_xlabel(f"% de pacients amb la variable (n={len(pac)})")
fig.tight_layout(); fig.savefig("eda_disponibilitat.png", dpi=200); plt.close(fig)
print("\nFigures: eda_alsfrs_items.png, eda_distribucions.png, eda_disponibilitat.png")