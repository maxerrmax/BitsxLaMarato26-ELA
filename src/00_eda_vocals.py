"""
00_eda_vocals.py  -  bitsxLaMarato 2026, Repte 1: analisi exploratoria de VOC-ALS

Us:
    python 00_eda_vocals.py "data\\VOC-ALS.xlsx"

Surt (nomes resums agregats, es poden compartir):
    eda_vocals_resum.txt
    eda_vocals_buits.csv
    eda_vocals_clinica.png       (edat, ALSFRS-R, items bulbars, estadi de King per grup)
    eda_vocals_correlacions.png  (correlacio de cada caracteristica de veu amb la degluticio i la parla, nomes ELA)
    eda_vocals_top.png           (les caracteristiques mes correlacionades, per puntuacio de degluticio)
"""
import re
import sys

import numpy as np
import pandas as pd

F = sys.argv[1] if len(sys.argv) > 1 else "VOC-ALS.xlsx"
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LOG.append(s)


# ------------------------------------------------------------------ llegir i trobar la capcalera real
raw = pd.read_excel(F, sheet_name="VOC-ALS_Data", header=None)
CLAUS = ("ALSFRS", "meanF0", "HNR", "Jitter", "Shimmer", "Sex", "Age")
fila_cap = None
for i in range(min(10, len(raw))):
    vals = raw.iloc[i].astype(str)
    if sum(any(k.lower() in v.lower() for k in CLAUS) for v in vals) >= 5:
        fila_cap = i
# l'ultima fila que sembla capcalera (pot haver-hi una fila "Column-1, Column-2..." abans)
if fila_cap is None:
    p("No he trobat la fila de capcalera. Primeres files (nomes noms de columna):")
    p(raw.head(3).T.to_string())
    sys.exit(1)
cap = raw.iloc[fila_cap].astype(str).str.strip().tolist()
# noms unics (les 5 caracteristiques es repeteixen per a cada tasca: hi afegim el nom de la tasca si hi ha una fila superior)
if fila_cap > 0:
    sup = raw.iloc[fila_cap - 1].ffill().astype(str).str.strip().tolist()
else:
    sup = [""] * len(cap)
noms, vistos = [], {}
for a, b in zip(sup, cap):
    nom = b
    if nom in vistos or (a and not a.lower().startswith(("column", "nan")) and a != b):
        nom = f"{a}__{b}" if a and not a.lower().startswith(("column", "nan")) else nom
    vistos[nom] = vistos.get(nom, 0) + 1
    if vistos[nom] > 1:
        nom = f"{nom}__{vistos[nom]}"
    noms.append(nom)
df = raw.iloc[fila_cap + 1:].copy()
df.columns = noms
df = df.dropna(how="all").reset_index(drop=True)
p(f"Capcalera a la fila {fila_cap}; {len(df)} participants; {df.shape[1]} columnes")
p("Columnes:", noms)

# ------------------------------------------------------------------ identificar columnes
def troba(pat):
    return [c for c in df.columns if re.search(pat, c, re.I)]

col_id = df.columns[0]
col_grup = next((c for c in df.columns if df[c].astype(str).str.strip().isin(["ALS", "HC"]).mean() > .8), None)
col_sexe = next((c for c in df.columns if df[c].astype(str).str.strip().isin(["F", "M"]).mean() > .8), None)
col_edat = next(iter(troba(r"^age|_age|age$")), None)
ITEMS = troba(r"ALSFRS-R_.*Subscore")
col_total = next(iter(troba(r"ALSFRS-R_TotalScore")), None)
col_king = next((c for c in df.columns if re.search(r"King", c)), None)  # majuscula: evita "Walking"
col_fvc = next(iter(troba(r"FVC")), None)
ACUS = [c for c in df.columns if re.search(r"meanF0|stdevF0|HNR|Jitter|Shimmer", c, re.I)]
p("\nGrup:", col_grup, "| Sexe:", col_sexe, "| Edat:", col_edat, "| Total ALSFRS-R:", col_total,
  "| King:", col_king, "| FVC:", col_fvc)
p("Items ALSFRS-R trobats:", len(ITEMS), "| caracteristiques acustiques:", len(ACUS))


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip()
                         .replace({"nan": np.nan, "": np.nan, "-": np.nan, "NA": np.nan, "N/A": np.nan}),
                         errors="coerce")


for c in ITEMS + ACUS + [x for x in (col_total, col_fvc, col_edat) if x]:
    df[c] = num(df[c])

# ------------------------------------------------------------------ resum
p("\n=== GRUPS")
if col_grup:
    p("  ", df[col_grup].value_counts(dropna=False).to_dict())
if col_sexe and col_grup:
    p("   sexe per grup:", pd.crosstab(df[col_grup], df[col_sexe]).to_dict())
if col_edat and col_grup:
    for g, x in df.groupby(col_grup)[col_edat]:
        p(f"   edat {g}: mediana {x.median():.0f} [RIQ {x.quantile(.25):.0f}-{x.quantile(.75):.0f}] (n={x.notna().sum()})")

als = df[df[col_grup].astype(str).str.strip() == "ALS"] if col_grup else df
p("\n=== CLINICA (nomes ELA, n=%d)" % len(als))
for c in ITEMS:
    p(f"   {c}: {als[c].value_counts(dropna=False).sort_index().to_dict()}")
if col_total:
    x = als[col_total]
    p(f"   ALSFRS-R total: mediana {x.median():.0f} [RIQ {x.quantile(.25):.0f}-{x.quantile(.75):.0f}]")
if col_king:
    p("   Estadi de King:", als[col_king].astype(str).value_counts().to_dict())
if col_fvc:
    x = als[col_fvc]
    p(f"   FVC%: mediana {x.median():.0f} [RIQ {x.quantile(.25):.0f}-{x.quantile(.75):.0f}] (n={x.notna().sum()})")

# buits
b = pd.DataFrame({"columna": df.columns, "pct_buits": [round(100 * df[c].isna().mean(), 1) for c in df.columns]})
b.to_csv("eda_vocals_buits.csv", index=False)
p("\n=== BUITS: columnes amb >0% buits:", b[b.pct_buits > 0].set_index("columna").pct_buits.to_dict())

# correlacions (Spearman) entre caracteristiques acustiques i items bulbars, nomes ELA
from scipy.stats import spearmanr  # noqa: E402

c_degl = next(iter([c for c in ITEMS if re.search("Swallow", c, re.I)]), None)
c_parla = next(iter([c for c in ITEMS if re.search("Speech", c, re.I)]), None)
corr = []
for a in ACUS:
    fila = {"caracteristica": a}
    for nom, c in [("degluticio", c_degl), ("parla", c_parla)]:
        m = als[[a, c]].dropna()
        if len(m) > 10 and m[c].nunique() > 1:
            r, pv = spearmanr(m[a], m[c])
            fila[f"rho_{nom}"], fila[f"p_{nom}"] = r, pv
    corr.append(fila)
corr = pd.DataFrame(corr)
if "rho_degluticio" in corr:
    corr = corr.sort_values("rho_degluticio", key=lambda s: -s.abs())
    p("\n=== TOP 10 caracteristiques de veu correlacionades amb la degluticio (Spearman, ELA)")
    p(corr.head(10).round(3).to_string(index=False))
    p(f"   (amb {len(ACUS)} proves, esperem ~{0.05 * len(ACUS):.0f} p<0.05 per atzar; "
      f"n p<0.05 observats: {(corr.p_degluticio < 0.05).sum()})")
    corr.to_csv("eda_vocals_correlacions.csv", index=False)

with open("eda_vocals_resum.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG))

# ------------------------------------------------------------------ figures
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

fig, axs = plt.subplots(1, 3, figsize=(11, 3.5))
if col_edat and col_grup:
    for g, col in [("ALS", "#d73027"), ("HC", "#4575b4")]:
        x = df.loc[df[col_grup].astype(str).str.strip() == g, col_edat].dropna()
        axs[0].hist(x, bins=15, alpha=.6, color=col, label=f"{g} (n={len(x)})")
    axs[0].set_title("Edat"); axs[0].legend(frameon=False)
bulb = [c for c in (c_parla, next(iter([c for c in ITEMS if re.search("Saliv", c, re.I)]), None), c_degl) if c]
w = .25
for i, c in enumerate(bulb):
    vc = als[c].value_counts().reindex([0, 1, 2, 3, 4], fill_value=0)
    axs[1].bar(np.arange(5) + (i - 1) * w, vc.values, width=w, label=re.sub(r"ALSFRS-R_|Subscore", "", c))
axs[1].set_xticks(range(5)); axs[1].set_xlabel("Puntuació"); axs[1].set_title(f"Ítems bulbars (ELA, n={len(als)})")
axs[1].legend(frameon=False)
if col_king:
    vc = als[col_king].astype(str).value_counts().sort_index()
    axs[2].bar(vc.index, vc.values, color="#4575b4"); axs[2].set_title("Estadi de King (ELA)")
fig.tight_layout(); fig.savefig("eda_vocals_clinica.png", dpi=200); plt.close(fig)

if "rho_degluticio" in corr:
    cc = corr.set_index("caracteristica")[["rho_degluticio", "rho_parla"]].sort_values("rho_degluticio")
    fig, ax = plt.subplots(figsize=(6, max(4, .16 * len(cc))))
    im = ax.imshow(cc.values, cmap="RdBu_r", vmin=-.6, vmax=.6, aspect="auto")
    ax.set_yticks(range(len(cc))); ax.set_yticklabels(cc.index, fontsize=6)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Deglució", "Parla"])
    fig.colorbar(im, ax=ax, label="ρ de Spearman (ELA)", shrink=.5)
    ax.set_title("Veu vs ítems bulbars de l'ALSFRS-R")
    fig.tight_layout(); fig.savefig("eda_vocals_correlacions.png", dpi=200); plt.close(fig)

    top = corr.head(4).caracteristica.tolist()
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, a in zip(axs, top):
        grups = [als.loc[als[c_degl] == k, a].dropna() for k in range(5)]
        ks = [k for k in range(5) if len(grups[k])]
        ax.boxplot([grups[k] for k in ks], showfliers=False)
        ax.set_xticks(range(1, len(ks) + 1), [f"{k}\n(n={len(grups[k])})" for k in ks])
        if col_grup:
            hc = df.loc[df[col_grup].astype(str).str.strip() == "HC", a].dropna()
            ax.axhspan(hc.quantile(.25), hc.quantile(.75), color="#4575b4", alpha=.15, label="RIQ controls")
        ax.set_title(a, fontsize=7.5); ax.set_xlabel("Ítem de deglució")
    axs[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig("eda_vocals_top.png", dpi=200); plt.close(fig)
print("\nFigures: eda_vocals_clinica.png, eda_vocals_correlacions.png, eda_vocals_top.png")