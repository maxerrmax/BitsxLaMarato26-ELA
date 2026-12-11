"""
01_etiquetes.py  -  bitsxLaMarato 2026, Repte 1 (ELA i gastrostomia)

Construeix, per a cada pacient de PRO-ACT, els esdeveniments:
  - gastro_proc : gastrostomia (procediment)  -> Q5b informat sense Q5a, o Q3_Swallowing <= 1
  - vni_proc    : VNI (procediment)           -> R_3 <= 3 (ALSFRS-R) o Q10_Respiratory <= 1 (ALSFRS antic)
  - deglucio2   : necessitat nutricional      -> Q3_Swallowing <= 2 (canvis de consistencia)
  - fvc50       : necessitat respiratoria     -> FVC < 50% del predit
  - pes5        : necessitat nutricional      -> perdua >= 5% del primer pes registrat
  - mort        : Death_Days
Cada esdeveniment queda censurat per intervals: [ultima visita sense, primera visita amb].

Us:
    python 01_etiquetes.py "data\\2026_07_28_PROACT_ALL_FORMS"

Surt (a la carpeta actual):
    data_proc/esdeveniments_pacient.csv   (una fila per pacient; NO compartir: dades individuals)
    data_proc/visites_alsfrs.csv          (visites netejades;    NO compartir)
    resum_etiquetes.txt                   (nomes recomptes agregats: aquest si)
    fig_km_vs_aj.png, fig_necessitat_vs_procediment.png   (corbes agregades: aquestes si)
"""
import os
import sys

import numpy as np
import pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = "data_proc"
os.makedirs(OUT, exist_ok=True)
MES = 30.44
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


def rd(nom):
    return pd.read_csv(os.path.join(D, f"F_PROACT_{nom}.csv"), low_memory=False)


def num(df, cols, taula):
    """Converteix columnes a numero; informa dels textos no numerics trobats (son codis, no dades de pacients)."""
    for c in cols:
        if c not in df.columns:
            continue
        orig = df[c]
        conv = pd.to_numeric(orig, errors="coerce")
        dolents = orig[conv.isna() & orig.notna()].astype(str).str.strip()
        dolents = dolents[dolents != ""]
        if len(dolents):
            p(f"  [{taula}] {c}: {len(dolents)} valors no numerics -> buits. Exemples: "
              f"{dolents.value_counts().head(5).to_dict()}")
        df[c] = conv
    return df


def q(x, nom=""):
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return f"{nom} n=0"
    return f"{nom} mediana {x.median():.1f} [RIQ {x.quantile(.25):.1f}-{x.quantile(.75):.1f}] (n={len(x)})"


# ------------------------------------------------------------------ ALSFRS
fr = rd("ALSFRS").rename(columns={"ALSFRS_Delta": "t"})
ITEMS = ["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting",
         "Q5a_Cutting_without_Gastrostomy", "Q5b_Cutting_with_Gastrostomy",
         "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs",
         "Q10_Respiratory", "R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency"]
p("=== ALSFRS")
fr = num(fr, ITEMS + ["t"], "ALSFRS")
p("files originals:", len(fr), "| pacients:", fr.subject_id.nunique(),
  "| files sense data (t):", int(fr.t.isna().sum()))
fuera = fr[ITEMS].apply(lambda s: ((s < 0) | (s > 4)).sum())
if fuera.sum():
    p("  valors fora de 0-4 -> buits:", fuera[fuera > 0].to_dict())
    fr[ITEMS] = fr[ITEMS].where((fr[ITEMS] >= 0) & (fr[ITEMS] <= 4))
fr = fr.dropna(subset=["t"])
# si hi ha dues files el mateix dia, ens quedem amb la puntuacio mes baixa de cada item
fr = fr.groupby(["subject_id", "t"], as_index=False)[ITEMS].min()
fr = fr.sort_values(["subject_id", "t"]).reset_index(drop=True)

fr["es_R"] = fr[["R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency"]].notna().all(axis=1)
fr["Q5"] = fr["Q5a_Cutting_without_Gastrostomy"].fillna(fr["Q5b_Cutting_with_Gastrostomy"])
fr["bulbar"] = fr[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing"]].sum(axis=1, min_count=3)
fr["motor_fi"] = fr[["Q4_Handwriting", "Q5", "Q6_Dressing_and_Hygiene"]].sum(axis=1, min_count=3)
fr["motor_gros"] = fr[["Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs"]].sum(axis=1, min_count=3)
fr["resp_R"] = fr[["R_1_Dyspnea", "R_2_Orthopnea", "R_3_Respiratory_Insufficiency"]].sum(axis=1, min_count=3)
fr["total_R"] = fr[["bulbar", "motor_fi", "motor_gros", "resp_R"]].sum(axis=1, min_count=4)

nv = fr.groupby("subject_id").size()
p("visites (dies unics):", len(fr), "| pacients:", fr.subject_id.nunique())
p(q(nv, "visites per pacient:"))
p("visites amb ALSFRS-R complet (R1-R3):", int(fr.es_R.sum()),
  f"({fr.es_R.mean():.0%}) | pacients amb alguna visita ALSFRS-R:", fr.loc[fr.es_R, "subject_id"].nunique())
gaps = fr.groupby("subject_id")["t"].diff().dropna()
p(q(gaps, "dies entre visites consecutives:"))
both5 = (fr.Q5a_Cutting_without_Gastrostomy.notna() & fr.Q5b_Cutting_with_Gastrostomy.notna()).sum()
p("visites amb Q5a i Q5b informats alhora (ambigu):", int(both5))

# indicadors per visita (NaN = no avaluable en aquella visita)
def flag(cond, avaluable):
    return np.where(avaluable, cond.astype(float), np.nan)

q3 = fr.Q3_Swallowing
q5a, q5b = fr.Q5a_Cutting_without_Gastrostomy, fr.Q5b_Cutting_with_Gastrostomy
r3, q10 = fr.R_3_Respiratory_Insufficiency, fr.Q10_Respiratory
fr["f_gastro_proc"] = flag(((q5b.notna() & q5a.isna()) | (q3 <= 1)), q3.notna() | q5a.notna() | q5b.notna())
fr["f_vni_proc"] = flag(((r3 <= 3) | (q10 <= 1)), r3.notna() | q10.notna())
fr["f_deglucio2"] = flag(q3 <= 2, q3.notna())

# ------------------------------------------------------------------ FVC
p("\n=== FVC")
fv = rd("FVC").rename(columns={"Forced_Vital_Capacity_Delta": "t"})
fv = num(fv, ["t", "subject_normal"] + [f"{a}_Trial_{i}" for a in ("Subject_Liters", "pct_of_Normal") for i in (1, 2, 3)], "FVC")
fv = fv.dropna(subset=["t"])
p("unitats:", fv.Forced_Vital_Capacity_Units.value_counts(dropna=False).to_dict())
lit = fv[["Subject_Liters_Trial_1", "Subject_Liters_Trial_2", "Subject_Liters_Trial_3"]].max(axis=1)
lit = np.where(lit > 20, lit / 1000, lit)  # mL -> L
pct = fv[["pct_of_Normal_Trial_1", "pct_of_Normal_Trial_2", "pct_of_Normal_Trial_3"]].max(axis=1)
pct_calc = 100 * lit / fv.subject_normal.where(fv.subject_normal > 0)
fv["fvc_pct"] = pct.fillna(pd.Series(pct_calc, index=fv.index))
fv.loc[(fv.fvc_pct < 5) | (fv.fvc_pct > 200), "fvc_pct"] = np.nan
fv = fv.groupby(["subject_id", "t"], as_index=False)["fvc_pct"].max().dropna()
p("mesures amb FVC% valida:", len(fv), "| pacients:", fv.subject_id.nunique())
p(q(fv.groupby("subject_id").fvc_pct.first(), "FVC% a la primera mesura:"))
fv["f_fvc50"] = (fv.fvc_pct < 50).astype(float)

# ------------------------------------------------------------------ PES
p("\n=== PES")
vs = rd("VITALSIGNS").rename(columns={"Vital_Signs_Delta": "t"})
vs = num(vs, ["t", "Weight"], "VITALSIGNS").dropna(subset=["t", "Weight"])
p("unitats:", vs.Weight_Units.value_counts(dropna=False).to_dict())
lb = vs.Weight_Units.astype(str).str.lower().str.contains("pound|lb", regex=True)
vs["kg"] = np.where(lb, vs.Weight * 0.4536, vs.Weight)
vs = vs[(vs.kg > 25) & (vs.kg < 250)]
vs = vs.groupby(["subject_id", "t"], as_index=False)["kg"].median().sort_values(["subject_id", "t"])
vs["kg0"] = vs.groupby("subject_id")["kg"].transform("first")
vs["perdua_pct"] = 100 * (vs.kg0 - vs.kg) / vs.kg0
vs["f_pes5"] = (vs.perdua_pct >= 5).astype(float)
p("mesures de pes valides:", len(vs), "| pacients:", vs.subject_id.nunique())

# ------------------------------------------------------------------ MORT, DEMOGRAFIA, HISTORIA
dd = num(rd("DEATHDATA"), ["Death_Days"], "DEATHDATA")
dd["mort"] = dd.Subject_Died.astype(str).str.strip().str.lower().isin(["yes", "y", "true", "1"])
dd = dd.groupby("subject_id", as_index=False).agg(mort=("mort", "max"), t_mort=("Death_Days", "min"))
p("\n=== MORT")
p("pacients a DEATHDATA:", len(dd), "| morts:", int(dd.mort.sum()),
  "| morts sense dia:", int((dd.mort & dd.t_mort.isna()).sum()))

dm = num(rd("DEMOGRAPHICS"), ["Age"], "DEMOGRAPHICS")
dm.loc[(dm.Age < 18) | (dm.Age > 100), "Age"] = np.nan
dm["Sex"] = dm.Sex.astype(str).str.strip().str.capitalize().replace({"Nan": np.nan})
dm = dm.groupby("subject_id", as_index=False).agg(edat=("Age", "first"), sexe=("Sex", "first"))
hx = num(rd("ALSHISTORY"), ["Onset_Delta", "Diagnosis_Delta", "Site_of_Onset___Bulbar",
                              "Site_of_Onset___Limb", "Site_of_Onset___Spine"], "ALSHISTORY")
site = hx.Site_of_Onset.astype(str).str.lower()
hx["inici_bulbar"] = np.where(site.str.contains("bulbar") & ~site.str.contains("limb"), 1.0,
                     np.where(site.str.contains("limb|spin|other"), 0.0, np.nan))
hx.loc[hx.inici_bulbar.isna() & (hx.Site_of_Onset___Bulbar == 1), "inici_bulbar"] = 1.0
hx.loc[hx.inici_bulbar.isna() & ((hx.Site_of_Onset___Limb == 1) | (hx.Site_of_Onset___Spine == 1)), "inici_bulbar"] = 0.0
hx = hx.groupby("subject_id", as_index=False).agg(onset_delta=("Onset_Delta", "min"),
                                                  diagnosis_delta=("Diagnosis_Delta", "min"),
                                                  inici_bulbar=("inici_bulbar", "max"))

# ------------------------------------------------------------------ ESDEVENIMENTS
def esdeveniment(df, col, nom):
    d = df[["subject_id", "t", col]].dropna().sort_values(["subject_id", "t"])
    files = []
    for sid, g in d.groupby("subject_id", sort=False):
        tt, ff = g.t.to_numpy(), g[col].to_numpy() > 0.5
        if ff[0]:
            files.append((sid, "prevalent", tt[0], tt[0], tt[-1]))
        elif ff.any():
            i = int(ff.argmax())
            files.append((sid, "esdeveniment", tt[i - 1], tt[i], tt[-1]))
        else:
            files.append((sid, "cap", np.nan, np.nan, tt[-1]))
    return pd.DataFrame(files, columns=["subject_id", f"{nom}_estat", f"{nom}_tlo", f"{nom}_thi", f"{nom}_tult"])

pac = fr.groupby("subject_id", as_index=False).agg(t0=("t", "min"), t_ult_alsfrs=("t", "max"))
for df, col, nom in [(fr, "f_gastro_proc", "gastro_proc"), (fr, "f_vni_proc", "vni_proc"),
                     (fr, "f_deglucio2", "deglucio2"), (fv, "f_fvc50", "fvc50"), (vs, "f_pes5", "pes5")]:
    pac = pac.merge(esdeveniment(df, col, nom), on="subject_id", how="left")
pac = pac.merge(dd, on="subject_id", how="left").merge(dm, on="subject_id", how="left").merge(hx, on="subject_id", how="left")
pac["mort"] = pac.mort.fillna(False).astype(bool)


def riscos_competitius(pac, nom):
    """status 1 = esdeveniment, 2 = mort sense esdeveniment observat, 0 = censurat. Temps en mesos des de t0."""
    e = pac[pac[f"{nom}_estat"].isin(["esdeveniment", "cap"])].copy()
    obs = e[f"{nom}_estat"] == "esdeveniment"
    t_mig = (e[f"{nom}_tlo"] + e[f"{nom}_thi"]) / 2
    mort_ok = e.mort & e.t_mort.notna()
    e["status"] = np.where(obs, 1, np.where(mort_ok, 2, 0))
    e["T"] = np.where(obs, t_mig, np.where(mort_ok, e.t_mort, e[f"{nom}_tult"])) - e.t0
    e["T"] = np.maximum(e["T"], 0.5) / MES
    e["amplada_interval"] = (e[f"{nom}_thi"] - e[f"{nom}_tlo"]) / MES
    return e.dropna(subset=["T"])


p("\n=== ESDEVENIMENTS (temps des de la primera visita ALSFRS)")
CR = {}
for nom in ["gastro_proc", "vni_proc", "deglucio2", "fvc50", "pes5"]:
    vc = pac[f"{nom}_estat"].value_counts(dropna=False).to_dict()
    e = riscos_competitius(pac, nom)
    CR[nom] = e
    p(f"\n-- {nom}: {vc}")
    p(f"   en risc: {len(e)} | esdeveniment: {(e.status == 1).sum()} | mort abans: {(e.status == 2).sum()} "
      f"| censurats: {(e.status == 0).sum()}")
    p("  ", q(e.loc[e.status == 1, "T"], "temps fins a l'esdeveniment (mesos):"))
    p("  ", q(e.loc[e.status == 1, "amplada_interval"], "amplada de l'interval de censura (mesos):"))
    p("  ", q(e["T"], "seguiment total (mesos):"))

# quin arriba primer (descriptiu, nomes entre qui en te algun observat)
def primer(a, b, etiqueta):
    x = pac[(pac[f"{a}_estat"] != "prevalent") & (pac[f"{b}_estat"] != "prevalent")]
    ta = x[f"{a}_thi"].fillna(np.inf)
    tb = x[f"{b}_thi"].fillna(np.inf)
    alg = np.isfinite(ta) | np.isfinite(tb)
    p(f"\n{etiqueta} (n amb almenys un observat = {int(alg.sum())}): "
      f"{a} primer {int(((ta < tb) & alg).sum())} | {b} primer {int(((tb < ta) & alg).sum())} "
      f"| mateixa visita {int(((ta == tb) & alg).sum())}")

primer("gastro_proc", "vni_proc", "Procediment: quin primer")
primer("deglucio2", "fvc50", "Necessitat: quin primer")

p("\n=== CARACTERISTIQUES BASALS (pacients amb ALSFRS)")
p(q(pac.edat, "edat:"))
p("sexe:", pac.sexe.value_counts(dropna=False).to_dict())
p("inici bulbar:", pac.inici_bulbar.value_counts(dropna=False).to_dict())
p(q(-pac.onset_delta / MES, "mesos des de l'inici de simptomes fins a l'entrada:"))
p("morts amb data:", int((pac.mort & pac.t_mort.notna()).sum()), "de", len(pac))

pac.to_csv(os.path.join(OUT, "esdeveniments_pacient.csv"), index=False)
fr.to_csv(os.path.join(OUT, "visites_alsfrs.csv"), index=False)
with open("resum_etiquetes.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG))

# ------------------------------------------------------------------ FIGURES
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lifelines import AalenJohansenFitter, KaplanMeierFitter
except ImportError:
    print("\n(per a les figures: pip install matplotlib lifelines)")
    sys.exit(0)

HORITZO = 24  # mesos

def aj(e, ev=1):
    a = AalenJohansenFitter(seed=0)
    a.fit(e["T"], e["status"], event_of_interest=ev)
    c = a.cumulative_density_
    return c.index.values, c.iloc[:, 0].values

def km_naiu(e):
    k = KaplanMeierFitter().fit(e["T"], (e["status"] == 1).astype(int))
    return k.survival_function_.index.values, 1 - k.survival_function_.iloc[:, 0].values

# Figura 1: KM (mort = censura) vs Aalen-Johansen (mort = competidor)
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, nom, tit in [(axs[0], "gastro_proc", "Gastrostomia (procediment)"),
                     (axs[1], "vni_proc", "VNI (procediment)")]:
    e = CR[nom]
    x, y = km_naiu(e); ax.step(x, y, where="post", color="0.5", ls="--", label="1 − Kaplan–Meier (mort = censura)")
    x, y = aj(e, 1); ax.step(x, y, where="post", color="C0", label="Aalen–Johansen: esdeveniment")
    x, y = aj(e, 2); ax.step(x, y, where="post", color="C3", alpha=.7, label="Aalen–Johansen: mort abans")
    ax.set_xlim(0, HORITZO); ax.set_title(f"{tit}  (n={len(e)})"); ax.set_xlabel("Mesos des de l'entrada")
    ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Incidència acumulada"); axs[0].legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("fig_km_vs_aj.png", dpi=200); plt.close(fig)

# Figura 2: necessitat vs procediment
fig, axs = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, (nec, proc, tit) in zip(axs, [("deglucio2", "gastro_proc", "Nutrició"), ("fvc50", "vni_proc", "Respiració")]):
    for nom, col, lab in [(nec, "C2", f"Necessitat ({nec})"), (proc, "C0", f"Procediment ({proc})")]:
        x, y = aj(CR[nom], 1); ax.step(x, y, where="post", color=col, label=lab)
    if tit == "Nutrició":
        x, y = aj(CR["pes5"], 1); ax.step(x, y, where="post", color="C1", ls=":", label="Necessitat (pes −5%)")
    ax.set_xlim(0, HORITZO); ax.set_title(tit); ax.set_xlabel("Mesos des de l'entrada")
    ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.spines[["top", "right"]].set_visible(False)
axs[0].set_ylabel("Incidència acumulada (Aalen–Johansen)")
fig.tight_layout(); fig.savefig("fig_necessitat_vs_procediment.png", dpi=200); plt.close(fig)
print("\nFigures desades: fig_km_vs_aj.png, fig_necessitat_vs_procediment.png")