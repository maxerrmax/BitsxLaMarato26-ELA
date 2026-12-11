"""
02_model.py  -  bitsxLaMarato 2026, Repte 1: model dinamic de riscos competitius

Pregunta: a cada visita, quina probabilitat te el pacient que el PRIMER esdeveniment en els propers
3/6/12 mesos sigui (1) gastrostomia, (2) VNI o (3) mort?  -> i, per tant, la respiracio arribara abans?

Metode
  - Landmarking: cada visita ALSFRS sense gastrostomia ni VNI es un punt de prediccio (temps zero = la visita),
    amb nomes informacio anterior o igual a aquell dia. Visites separades >= 60 dies, fins a 24 mesos d'estudi.
  - Riscos competitius en temps discret (mesos 1..12): un classificador multiclasse estima, per a cada mes,
    la probabilitat de cada causa condicionada a no haver tingut cap esdeveniment abans (hazard per causa).
    CIF_k(t) = sum_j S(j-1) * h_k(j). Es la familia "logistic hazard".
  - Dos models: regressio logistica multinomial (interpretable) i HistGradientBoosting (no lineal, accepta buits).
  - Validacio creuada per pacient (GroupKFold, 5 particions). Metriques a 6 i 12 mesos:
    AUC dependent del temps per causa (casos = causa k fins a t; controls = sense cap esdeveniment i seguits fins a t),
    calibracio per decils contra Aalen-Johansen observat, i comparacio amb el model de Lizio 2026 (AF-PM).
  - Items exclosos dels predictors: Q5a/Q5b (defineixen gastrostomia) i R_3 (defineix VNI).
  - Gastrostomia: data refinada amb els esdeveniments adversos (data exacta) quan n'hi ha.

Us (despres d'executar 01_etiquetes.py):
    pip install scikit-learn joblib lifelines matplotlib
    python 02_model.py "data\\2026_07_28_PROACT_ALL_FORMS"

Surt:
    metriques_model.txt, metriques_model.csv          (agregat: es pot compartir)
    fig_calibracio.png, fig_auc.png, fig_coeficients.png  (agregat: es pot compartir)
    model_final.joblib                                 (model entrenat amb tothom, per al tauler)
    data_proc/landmarks.csv, data_proc/prediccions_oof.csv  (individual: NO compartir)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
D = sys.argv[1] if len(sys.argv) > 1 else "."
P = "data_proc"
MES = 30.44
H = 12                  # horitzo en mesos
SEP_LANDMARK = 60       # dies minims entre landmarks del mateix pacient
MAX_LANDMARK = 24       # mesos des de l'entrada
SEED = 0
LOG = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def rd(nom):
    f = os.path.join(D, f"F_PROACT_{nom}.csv")
    return pd.read_csv(f, low_memory=False) if os.path.exists(f) else None


def num(df, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# ======================================================================= 1. DADES
fr = pd.read_csv(os.path.join(P, "visites_alsfrs.csv"))
pac = pd.read_csv(os.path.join(P, "esdeveniments_pacient.csv")).set_index("subject_id")
p(f"Visites: {len(fr)} | pacients: {fr.subject_id.nunique()}")

# FVC (litres i %)
fv = rd("FVC").rename(columns={"Forced_Vital_Capacity_Delta": "t"})
fv = num(fv, ["t", "subject_normal"] + [f"{a}_Trial_{i}" for a in ("Subject_Liters", "pct_of_Normal") for i in (1, 2, 3)])
lit = fv[[f"Subject_Liters_Trial_{i}" for i in (1, 2, 3)]].max(axis=1)
fv["L"] = np.where(lit > 20, lit / 1000, lit)
fv.loc[(fv.L < 0.2) | (fv.L > 8), "L"] = np.nan
pct = fv[[f"pct_of_Normal_Trial_{i}" for i in (1, 2, 3)]].max(axis=1)
fv["pct"] = pct.fillna(100 * fv.L / fv.subject_normal.where(fv.subject_normal > 0))
fv.loc[(fv.pct < 5) | (fv.pct > 200), "pct"] = np.nan
fv = fv.dropna(subset=["t"]).groupby(["subject_id", "t"], as_index=False)[["L", "pct"]].max()
fv = fv.dropna(subset=["L", "pct"], how="all").sort_values(["subject_id", "t"])

# pes
vs = rd("VITALSIGNS").rename(columns={"Vital_Signs_Delta": "t"})
vs = num(vs, ["t", "Weight"])
lb = vs.Weight_Units.astype(str).str.lower().str.contains("pound|lb", regex=True)
vs["kg"] = np.where(lb, vs.Weight * 0.4536, vs.Weight)
vs = vs[(vs.kg > 25) & (vs.kg < 250)].dropna(subset=["t"])
vs = vs.groupby(["subject_id", "t"], as_index=False)["kg"].median().sort_values(["subject_id", "t"])

# branca de l'assaig i riluzole
tr = rd("TREATMENT")
arm = tr.groupby("subject_id").Study_Arm.first().astype(str).str.lower().eq("active").astype(float) if tr is not None else pd.Series(dtype=float)
rl = rd("RILUZOLE")
ril = rl.groupby("subject_id").Subject_used_Riluzole.first().astype(str).str.lower().eq("yes").astype(float) if rl is not None else pd.Series(dtype=float)

# gastrostomia als esdeveniments adversos (data exacta)
ae = rd("ADVERSEEVENTS")
t_ae = pd.Series(dtype=float)
if ae is not None:
    ae = num(ae, ["Start_Date_Delta"])
    txt = (ae.Lowest_Level_Term.astype(str) + " | " + ae.Preferred_Term.astype(str)).str.lower()
    es_gt = txt.str.contains(r"gastrostom|feeding tube insertion|peg placement") & \
        ~txt.str.contains(r"complicat|site|dislodg|infect|failure|reaction|granuloma|intoleran|removal")
    t_ae = ae[es_gt].groupby("subject_id").Start_Date_Delta.min()
    p(f"Pacients amb gastrostomia als esdeveniments adversos: {t_ae.notna().sum()}")

# ======================================================================= 2. TEMPS DELS ESDEVENIMENTS (dies)
pac["Tg"] = (pac.gastro_proc_tlo + pac.gastro_proc_thi) / 2      # punt mig de l'interval
pac["Kg"] = pac.gastro_proc_thi                                  # dia en que se sap
pac["Tv"] = (pac.vni_proc_tlo + pac.vni_proc_thi) / 2
pac["Kv"] = pac.vni_proc_thi
pac.loc[pac.gastro_proc_estat == "prevalent", ["Tg", "Kg"]] = -np.inf
pac.loc[pac.vni_proc_estat == "prevalent", ["Tv", "Kv"]] = -np.inf
# refinament amb la data exacta dels esdeveniments adversos
ae_j = t_ae.reindex(pac.index)
n_ref = n_nou = 0
for sid, ta in ae_j.dropna().items():
    if ta <= pac.at[sid, "t0"]:
        pac.loc[sid, ["Tg", "Kg"]] = -np.inf
    elif not np.isfinite(pac.at[sid, "Tg"]) and pac.at[sid, "Tg"] != -np.inf:
        if ta <= pac.at[sid, "t_ult_alsfrs"]:
            pac.loc[sid, ["Tg", "Kg"]] = ta
            n_nou += 1
    elif np.isfinite(pac.at[sid, "Tg"]) and ta < pac.at[sid, "Kg"]:
        pac.loc[sid, ["Tg", "Kg"]] = ta
        n_ref += 1
p(f"Gastrostomies refinades amb data exacta: {n_ref} | noves detectades nomes als AE: {n_nou}")
pac["Td"] = np.where(pac.mort.astype(bool) & pac.t_mort.notna(), pac.t_mort, np.nan)

# ======================================================================= 3. LANDMARKS I PREDICTORS
fr = fr.sort_values(["subject_id", "t"])
fr["disp"] = fr.R_1_Dyspnea.fillna(fr.Q10_Respiratory)        # dispnea harmonitzada (ALSFRS-R o antiga)
fr["motor"] = fr[["Q4_Handwriting", "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed",
                  "Q8_Walking", "Q9_Climbing_Stairs"]].sum(axis=1, min_count=5)
fr["bulbar3"] = fr[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing"]].sum(axis=1, min_count=3)
ITEMS_X = ["Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting", "Q6_Dressing_and_Hygiene",
           "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs", "disp", "R_2_Orthopnea"]
FVG = {s: g for s, g in fv.groupby("subject_id")}
VSG = {s: g for s, g in vs.groupby("subject_id")}


def pendent(t, y, L, minim=30):
    m = (t <= L) & ~np.isnan(y)
    if m.sum() < 2 or (t[m].max() - t[m].min()) < minim:
        return np.nan
    tt, yy = t[m] / MES, y[m]
    return np.polyfit(tt, yy, 1)[0]


files = []
for sid, g in fr.groupby("subject_id", sort=False):
    if sid not in pac.index:
        continue
    r = pac.loc[sid]
    t0 = r.t0
    if not np.isfinite(r.Tg) and r.Tg == -np.inf or not np.isfinite(r.Tv) and r.Tv == -np.inf:
        continue  # gastrostomia o VNI ja a l'entrada
    tt = g.t.to_numpy()
    ult_l = -1e9
    fvg, vsg = FVG.get(sid), VSG.get(sid)
    for i, L in enumerate(tt):
        if (L - t0) / MES > MAX_LANDMARK:
            break
        kg_ok = not (np.isfinite(r.Kg) and r.Kg <= L) and not (np.isfinite(r.Tg) and r.Tg <= L)
        kv_ok = not (np.isfinite(r.Kv) and r.Kv <= L)
        if not (kg_ok and kv_ok) or (np.isfinite(r.Td) and r.Td <= L):
            break
        if L - ult_l < SEP_LANDMARK:
            continue
        ult_l = L
        row = g.iloc[i]
        f = {"subject_id": sid, "L": L, "mesos_estudi": (L - t0) / MES, "primer_landmark": float(len(files) == 0 or files[-1]["subject_id"] != sid),
             "n_visites": i + 1, "escala_R": float(row.es_R)}
        for c in ITEMS_X:
            f[c] = row[c]
        f["bulbar3"], f["motor"] = row.bulbar3, row.motor
        for c, nom in [("bulbar3", "pend_bulbar"), ("motor", "pend_motor"), ("Q3_Swallowing", "pend_Q3"), ("disp", "pend_disp")]:
            f[nom] = pendent(tt, g[c].to_numpy(dtype=float), L)
        f["edat"] = r.edat + (L - t0) / 365.25 if pd.notna(r.edat) else np.nan
        f["home"] = 1.0 if r.sexe == "Male" else (0.0 if r.sexe == "Female" else np.nan)
        f["inici_bulbar"] = r.inici_bulbar
        f["mesos_inici"] = (L - r.onset_delta) / MES if pd.notna(r.onset_delta) else np.nan
        f["retard_diag"] = (r.diagnosis_delta - r.onset_delta) / MES if pd.notna(r.diagnosis_delta) and pd.notna(r.onset_delta) else np.nan
        f["dfs_inici"] = (32 - (row.bulbar3 + row.motor)) / f["mesos_inici"] if pd.notna(f["mesos_inici"]) and f["mesos_inici"] > 1 else np.nan
        f["branca_activa"] = arm.get(sid, np.nan)
        f["riluzole"] = ril.get(sid, np.nan)
        # FVC
        f.update({"fvc_L": np.nan, "fvc_pct": np.nan, "fvc_rel": np.nan, "pend_fvc_L": np.nan, "dies_fvc": np.nan})
        if fvg is not None:
            m = fvg.t.to_numpy() <= L
            if m.any():
                h = fvg[m]
                Lh = h.L.to_numpy(dtype=float)
                last = h.iloc[-1]
                f["dies_fvc"] = L - last.t
                f["fvc_L"], f["fvc_pct"] = last.L, last.pct
                first_ok = Lh[~np.isnan(Lh)]
                if len(first_ok) and pd.notna(last.L):
                    f["fvc_rel"] = last.L / first_ok[0]
                f["pend_fvc_L"] = pendent(h.t.to_numpy(), Lh, L)
        # pes
        f.update({"pes_kg": np.nan, "pes_canvi_pct": np.nan, "pend_pes_pct": np.nan})
        if vsg is not None:
            m = vsg.t.to_numpy() <= L
            if m.any():
                h = vsg[m]
                k0 = h.kg.iloc[0]
                f["pes_kg"] = h.kg.iloc[-1]
                f["pes_canvi_pct"] = 100 * (h.kg.iloc[-1] - k0) / k0
                f["pend_pes_pct"] = pendent(h.t.to_numpy(), 100 * h.kg.to_numpy() / k0, L)
        # desenllac: primer esdeveniment despres de L
        cand = []
        if np.isfinite(r.Tg):
            cand.append((r.Tg, 1))
        if np.isfinite(r.Tv):
            cand.append((r.Tv, 2))
        if cand:
            T, k = min(cand)
        elif np.isfinite(r.Td):
            T, k = r.Td, 3
        else:
            T, k = r.t_ult_alsfrs, 0
        f["T"] = max(T - L, 1.0) / MES
        f["causa"] = k
        files.append(f)

lm = pd.DataFrame(files)
lm.to_csv(os.path.join(P, "landmarks.csv"), index=False)
p(f"\nLandmarks: {len(lm)} de {lm.subject_id.nunique()} pacients "
  f"(mediana {lm.groupby('subject_id').size().median():.0f} per pacient)")
p("Primer esdeveniment despres del landmark:", lm.causa.map({0: "censurat", 1: "gastrostomia", 2: "VNI", 3: "mort"}).value_counts().to_dict())

FEATS = ITEMS_X + ["bulbar3", "motor", "pend_bulbar", "pend_motor", "pend_Q3", "pend_disp", "edat", "home",
                   "inici_bulbar", "mesos_inici", "retard_diag", "dfs_inici", "branca_activa", "riluzole",
                   "fvc_L", "fvc_pct", "fvc_rel", "pend_fvc_L", "dies_fvc", "pes_kg", "pes_canvi_pct",
                   "pend_pes_pct", "escala_R", "mesos_estudi", "n_visites"]
p("\nBuits dels predictors als landmarks (%):")
p((100 * lm[FEATS].isna().mean()).round(0).sort_values(ascending=False).to_dict())

# ======================================================================= 4. TEMPS DISCRET
def expandeix(df):
    n = np.minimum(np.ceil(df["T"].to_numpy()), H).astype(int)
    n = np.maximum(n, 1)
    idx = np.repeat(np.arange(len(df)), n)
    j = np.concatenate([np.arange(1, k + 1) for k in n])
    X = df.iloc[idx][FEATS].reset_index(drop=True)
    X["mes"] = j
    ultim = j == n[idx]
    dins = df["T"].to_numpy()[idx] <= H
    y = np.where(ultim & dins, df["causa"].to_numpy()[idx], 0)
    return X, y


def cif(model, df, prep=None):
    """CIF per causa (1,2,3) als mesos 1..H per a cada fila de df."""
    n = len(df)
    Xr = df[FEATS].reset_index(drop=True)
    X = pd.concat([Xr] * H, ignore_index=True)
    X["mes"] = np.repeat(np.arange(1, H + 1), n)
    if prep is not None:
        X = prep(X)
    pr = model.predict_proba(X)
    cls = list(model.classes_)
    hz = np.zeros((H, n, 4))
    for k in range(4):
        if k in cls:
            hz[:, :, k] = pr[:, cls.index(k)].reshape(H, n)
    S = np.ones(n)
    out = np.zeros((n, H, 4))
    for j in range(H):
        for k in (1, 2, 3):
            out[:, j, k] = (out[:, j - 1, k] if j else 0) + S * hz[j, :, k]
        S = S * (1 - hz[j, :, 1:].sum(axis=1))
    return out  # out[i, mes-1, causa]


from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402


def model_logistic():
    num_cols = FEATS
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num_cols),
        ("mes", OneHotEncoder(handle_unknown="ignore"), ["mes"]),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))


def model_gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=SEED)


MODELS = {"logistic": model_logistic, "gbm": model_gbm}

# ======================================================================= 5. VALIDACIO CREUADA PER PACIENT
gkf = GroupKFold(n_splits=5)
oof = {m: np.zeros((len(lm), H, 4)) for m in MODELS}
for fold, (tr_i, te_i) in enumerate(gkf.split(lm, groups=lm.subject_id)):
    Xtr, ytr = expandeix(lm.iloc[tr_i])
    for nom, mk in MODELS.items():
        m = mk().fit(Xtr, ytr)
        oof[nom][te_i] = cif(m, lm.iloc[te_i])
    p(f"  particio {fold + 1}/5 feta ({len(Xtr)} files persona-mes d'entrenament)")


# ======================================================================= 6. METRIQUES
def auc_t(pred, df, k, t):
    T, c = df["T"].to_numpy(), df["causa"].to_numpy()
    cas = (c == k) & (T <= t)
    ctl = (T > t)                               # sense cap esdeveniment i seguit fins a t
    m = cas | ctl
    if cas.sum() < 10 or ctl.sum() < 10:
        return np.nan, int(cas.sum())
    return roc_auc_score(cas[m], pred[m]), int(cas.sum())


def boot_ci(pred, df, k, t, B=100):
    rng = np.random.default_rng(SEED)
    pacs = df.subject_id.unique()
    grups = df.groupby("subject_id").indices
    v = []
    for _ in range(B):
        s = rng.choice(pacs, len(pacs), replace=True)
        idx = np.concatenate([grups[x] for x in s])
        a, _ = auc_t(pred[idx], df.iloc[idx], k, t)
        v.append(a)
    v = np.array(v, dtype=float)
    return np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5)


NOM_C = {1: "gastrostomia", 2: "VNI", 3: "mort"}
res = []
p("\n=== AUC dependent del temps (validacio creuada per pacient)")
for nom in MODELS:
    for subset, mask in [("tots els landmarks", np.ones(len(lm), bool)),
                         ("nomes primera visita", lm.primer_landmark.to_numpy() == 1)]:
        for k in (1, 2, 3):
            for t in (6, 12):
                pred = oof[nom][mask, t - 1, k]
                df = lm[mask]
                a, ncas = auc_t(pred, df, k, t)
                lo, hi = boot_ci(pred, df, k, t) if subset == "tots els landmarks" else (np.nan, np.nan)
                res.append({"model": nom, "landmarks": subset, "causa": NOM_C[k], "mesos": t,
                            "auc": a, "ic95_lo": lo, "ic95_hi": hi, "n_casos": ncas})
                p(f"  {nom:8s} | {subset:20s} | {NOM_C[k]:12s} {t:2d}m: AUC {a:.3f}"
                  + (f" [{lo:.3f}-{hi:.3f}]" if not np.isnan(lo) else "") + f" (casos {ncas})")

# Lizio AF-PM com a referencia (gastrostomia a 6 mesos; requereix FVC%)
lz = lm.fvc_pct.notna() & lm.edat.notna() & lm.bulbar3.notna() & (lm.dies_fvc <= 120)
if lz.sum() > 100:
    z = 3.324 + 0.073 * lm.edat - 0.694 * lm.bulbar3 - 0.032 * lm.fvc_pct
    p_lz = 1 / (1 + np.exp(-z))
    a_lz, n_lz = auc_t(p_lz[lz].to_numpy(), lm[lz], 1, 6)
    p(f"\n=== Comparacio amb Lizio 2026 (AF-PM), gastrostomia a 6 mesos, landmarks amb FVC% recent (n={lz.sum()}, casos {n_lz})")
    p(f"  Lizio AF-PM: AUC {a_lz:.3f}")
    res.append({"model": "lizio_afpm", "landmarks": "amb FVC%", "causa": "gastrostomia", "mesos": 6, "auc": a_lz, "n_casos": n_lz})
    for nom in MODELS:
        a, _ = auc_t(oof[nom][lz.to_numpy(), 5, 1], lm[lz], 1, 6)
        p(f"  {nom}: AUC {a:.3f}")
        res.append({"model": nom, "landmarks": "amb FVC%", "causa": "gastrostomia", "mesos": 6, "auc": a, "n_casos": n_lz})
    # calibracio en gran de Lizio: mitjana predita vs observada (aproximada)
    obs = ((lm.causa == 1) & (lm["T"] <= 6))[lz].mean()
    p(f"  risc mitja predit per Lizio: {p_lz[lz].mean():.2f} | proporcio observada de gastrostomia <=6m: {obs:.2f}")

pd.DataFrame(res).to_csv("metriques_model.csv", index=False)

# ======================================================================= 7. FIGURES
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lifelines import AalenJohansenFitter  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
millor = max(MODELS, key=lambda m: np.nanmean([r["auc"] for r in res if r["model"] == m and r["landmarks"] == "tots els landmarks"]))
p(f"\nModel amb millor AUC mitjana: {millor}")


def obs_aj(df, k, t):
    if (df["causa"] == k).sum() == 0:
        return 0.0
    a = AalenJohansenFitter(seed=SEED, calculate_variance=False)
    a.fit(df["T"], df["causa"], event_of_interest=k)
    c = a.cumulative_density_
    return float(c[c.index <= t].iloc[-1, 0]) if (c.index <= t).any() else 0.0


fig, axs = plt.subplots(2, 3, figsize=(11, 7))
p("\n=== Calibracio (decils de risc predit vs Aalen-Johansen observat)")
for j, t in enumerate((6, 12)):
    for i, k in enumerate((1, 2, 3)):
        ax = axs[j, i]
        for nom, col in [("logistic", "#4575b4"), ("gbm", "#d73027")]:
            pr = oof[nom][:, t - 1, k]
            dec = pd.qcut(pr, 10, labels=False, duplicates="drop")
            xs, ys = [], []
            for d in np.unique(dec):
                m = dec == d
                xs.append(pr[m].mean())
                ys.append(obs_aj(lm[m], k, t))
            ax.plot(xs, ys, "o-", color=col, ms=3, label=nom)
            p(f"  {nom} {NOM_C[k]} {t}m: predit mitja {pr.mean():.3f} | observat AJ {obs_aj(lm, k, t):.3f}")
        mx = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, mx], [0, mx], color="0.6", ls="--", lw=.8)
        ax.set_title(f"{NOM_C[k].capitalize()} a {t} mesos")
        ax.set_xlabel("Risc predit"); ax.set_ylabel("Observat (Aalen–Johansen)")
axs[0, 0].legend(frameon=False)
fig.tight_layout(); fig.savefig("fig_calibracio.png", dpi=200); plt.close(fig)

rr = pd.DataFrame([r for r in res if r["landmarks"] == "tots els landmarks"])
fig, ax = plt.subplots(figsize=(7, 3.8))
xt = [f"{c}\n{m}m" for c in NOM_C.values() for m in (6, 12)]
for o, (nom, col) in enumerate([("logistic", "#4575b4"), ("gbm", "#d73027")]):
    s = rr[rr.model == nom].set_index(["causa", "mesos"]).loc[[(c, m) for c in NOM_C.values() for m in (6, 12)]]
    x = np.arange(len(xt)) + (o - .5) * .3
    ax.errorbar(x, s.auc, yerr=[s.auc - s.ic95_lo, s.ic95_hi - s.auc], fmt="o", color=col, label=nom, capsize=2)
ax.axhline(.5, color="0.7", lw=.8)
ax.set_xticks(range(len(xt)), xt); ax.set_ylabel("AUC dependent del temps (IC 95%)"); ax.set_ylim(.5, 1)
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig("fig_auc.png", dpi=200); plt.close(fig)

# ======================================================================= 8. MODEL FINAL I COEFICIENTS
Xall, yall = expandeix(lm)
finals = {nom: mk().fit(Xall, yall) for nom, mk in MODELS.items()}
import joblib  # noqa: E402
joblib.dump({"models": finals, "feats": FEATS, "H": H, "millor": millor}, "model_final.joblib")

lg = finals["logistic"]
noms = lg[0].get_feature_names_out()
coef = pd.DataFrame(lg[-1].coef_, index=lg[-1].classes_, columns=noms)
fig, axs = plt.subplots(1, 3, figsize=(12, 5), sharey=True)
sel = [c for c in noms if c.startswith("num__") and "missingindicator" not in c]
for ax, k in zip(axs, (1, 2, 3)):
    v = (coef.loc[k, sel] - coef.loc[0, sel]).rename(lambda s: s.replace("num__", ""))
    v = v.reindex(v.abs().sort_values().index)[-15:]
    ax.barh(v.index, v.values, color=["#d73027" if x > 0 else "#4575b4" for x in v.values])
    ax.axvline(0, color="0.5", lw=.8); ax.set_title(f"{NOM_C[k]} (vs cap esdeveniment)")
    ax.set_xlabel("log-odds per 1 DE")
fig.tight_layout(); fig.savefig("fig_coeficients.png", dpi=200); plt.close(fig)

pd.DataFrame({"subject_id": lm.subject_id, "L": lm.L,
              **{f"{nom}_cif_{NOM_C[k]}_{t}m": oof[nom][:, t - 1, k] for nom in MODELS for k in (1, 2, 3) for t in (3, 6, 12)}}
             ).to_csv(os.path.join(P, "prediccions_oof.csv"), index=False)
with open("metriques_model.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG))
print("\nFet: metriques_model.txt, metriques_model.csv, fig_calibracio.png, fig_auc.png, fig_coeficients.png, model_final.joblib")