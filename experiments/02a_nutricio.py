"""
02a_nutricio.py  -  bitsxLaMarato 2026, Repte 1: models dinamics nutricionals (procediment vs necessitat)

Modela, sobre la particio fixa per pacient (data_proc/splits_pacients.csv: 80% train en 5 folds + 20% test hold-out),
tres objectius nutricionals amb la mort com a risc competitiu (status: 1=nutricio, 2=mort, 0=censurat):
  - gastro_proc : procediment (gastrostomia, refinada amb ADVERSEEVENTS)
  - deglucio2   : necessitat (Q3_Swallowing <= 2)
  - pes5        : necessitat (perdua de pes >= 5%)

Us:
    python src/02a_nutricio.py [carpeta_raw_proact]

Surt:
    results/nutricio/metriques_nutricio.csv   (agregat)
    results/nutricio/metriques_nutricio.txt   (agregat)
    data_proc/models/nutricio_models.joblib   (models finals entrenats sobre train)
"""
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from lifelines import AalenJohansenFitter
    HAS_LIFELINES = True
except ImportError:
    HAS_LIFELINES = False

warnings.filterwarnings("ignore")

D = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "2026_07_28_PROACT_ALL_FORMS")
P = "data_proc"
RES_DIR = os.path.join("results", "nutricio")
MOD_DIR = os.path.join(P, "models")
MES = 30.44
H = 12
SEP_LANDMARK = 60
MAX_LANDMARK = 24
SEED = 42
OBJECTIUS = ["gastro_proc", "deglucio2", "pes5"]
HORITZONS = (3, 6, 12)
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


def pendent(t, y, L, minim=30):
    m = (t <= L) & ~np.isnan(y)
    if m.sum() < 2 or (t[m].max() - t[m].min()) < minim:
        return np.nan
    return np.polyfit(t[m] / MES, y[m], 1)[0]


ITEMS_X = [
    "Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting",
    "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking",
    "Q9_Climbing_Stairs", "disp", "R_2_Orthopnea",
]
FEATS = ITEMS_X + [
    "bulbar3", "motor", "pend_bulbar", "pend_motor", "pend_Q3", "pend_disp",
    "edat", "home", "inici_bulbar", "mesos_inici", "retard_diag", "dfs_inici",
    "branca_activa", "riluzole", "fvc_L", "fvc_pct", "fvc_rel", "pend_fvc_L",
    "dies_fvc", "pes_kg", "pes_canvi_pct", "pend_pes_pct", "escala_R",
    "mesos_estudi", "n_visites",
]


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


def cif(model, df):
    """CIF per causa (1=nutricio, 2=mort) als mesos 1..H per a cada fila de df."""
    n = len(df)
    Xr = df[FEATS].reset_index(drop=True)
    X = pd.concat([Xr] * H, ignore_index=True)
    X["mes"] = np.repeat(np.arange(1, H + 1), n)
    pr = model.predict_proba(X)
    cls = list(model.classes_)
    hz = np.zeros((H, n, 3))
    for k in range(3):
        if k in cls:
            hz[:, :, k] = pr[:, cls.index(k)].reshape(H, n)
    S = np.ones(n)
    out = np.zeros((n, H, 3))
    for j in range(H):
        for k in (1, 2):
            out[:, j, k] = (out[:, j - 1, k] if j else 0) + S * hz[j, :, k]
        S = S * (1 - hz[j, :, 1:].sum(axis=1))
    return out


def model_logistic():
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), FEATS),
        ("mes", OneHotEncoder(handle_unknown="ignore"), ["mes"]),
    ])
    return make_pipeline(pre, LogisticRegression(max_iter=2000, C=0.5))


def model_gbm():
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        random_state=SEED,
    )


MODELS = {"logistic": model_logistic, "gbm": model_gbm}


def auc_t(pred, df, k, t):
    T, c = df["T"].to_numpy(), df["causa"].to_numpy()
    cas = (c == k) & (T <= t)
    ctl = T > t
    m = cas | ctl
    if cas.sum() < 10 or ctl.sum() < 10:
        return np.nan, int(cas.sum())
    return float(roc_auc_score(cas[m], pred[m])), int(cas.sum())


def obs_aj_t(df, k, t):
    if not HAS_LIFELINES or len(df) == 0:
        return np.nan
    if (df["causa"] == k).sum() == 0:
        return 0.0
    a = AalenJohansenFitter(seed=SEED, calculate_variance=False)
    a.fit(df["T"], df["causa"], event_of_interest=k)
    c = a.cumulative_density_
    return float(c[c.index <= t].iloc[-1, 0]) if (c.index <= t).any() else 0.0


def avalua_bloc(df, pred_cif, obj, avaluacio, subgrup, res, log_linies=True):
    for t in HORITZONS:
        obs_p = float(((df["causa"] == 1) & (df["T"] <= t)).mean()) if len(df) else np.nan
        obs_a = obs_aj_t(df, 1, t)
        for nom in MODELS:
            pr = pred_cif[nom][:, t - 1, 1]
            a, ncas = auc_t(pr, df, 1, t)
            pm = float(np.mean(pr)) if len(pr) else np.nan
            res.append({
                "objectiu": obj, "avaluacio": avaluacio, "subgrup": subgrup,
                "model": nom, "mesos": t, "n": len(df), "n_casos": ncas,
                "auc": a, "pred_mean": pm, "obs_prop": obs_p, "obs_aj": obs_a,
            })
            if log_linies:
                aj_txt = f"{obs_a:.3f}" if pd.notna(obs_a) else "nan"
                p(f"  [{avaluacio:8s}] {nom:8s} {t:2d}m | AUC {a:.3f} | pred {pm:.3f} | obs {obs_p:.3f} | AJ {aj_txt} (casos {ncas}/{len(df)})")


def construeix_landmarks(obj, fr, pac, splits_idx, fvg_map, vsg_map, arm, ril, t_ae):
    ae_j = t_ae.reindex(pac.index) if obj == "gastro_proc" else pd.Series(dtype=float)
    files = []
    n_ref = n_nou = 0

    for sid, g in fr.groupby("subject_id", sort=False):
        if sid not in pac.index or sid not in splits_idx.index:
            continue
        r = pac.loc[sid]
        estat = r[f"{obj}_estat"]
        if estat not in ("esdeveniment", "cap"):
            continue

        t0 = r.t0
        tlo = r[f"{obj}_tlo"] if estat == "esdeveniment" else np.nan
        thi = r[f"{obj}_thi"] if estat == "esdeveniment" else np.nan
        T_ev = (tlo + thi) / 2.0 if estat == "esdeveniment" else np.nan
        es_ae = False

        if obj == "gastro_proc":
            ta = ae_j.get(sid, np.nan)
            if pd.notna(ta):
                if ta <= t0:
                    continue
                elif estat == "cap" and ta <= r.t_ult_alsfrs:
                    T_ev = float(ta)
                    es_ae = True
                    n_nou += 1
                elif estat == "esdeveniment" and ta < thi:
                    T_ev = float(ta)
                    es_ae = True
                    n_ref += 1

        Td = r.Td
        tt = g.t.to_numpy()
        ult_l = -1e9
        fvg, vsg = fvg_map.get(sid), vsg_map.get(sid)
        sp = splits_idx.loc[sid]

        for i, L in enumerate(tt):
            if (L - t0) / MES > MAX_LANDMARK:
                break
            if np.isfinite(T_ev):
                if es_ae:
                    if L >= T_ev:
                        break
                else:
                    if L > tlo or L >= T_ev:
                        break
            if np.isfinite(Td) and L >= Td:
                break
            if L - ult_l < SEP_LANDMARK:
                continue
            ult_l = L

            row = g.iloc[i]
            f = {
                "subject_id": sid,
                "split": sp["split"],
                "fold": int(sp["fold"]),
                "L": L,
                "mesos_estudi": (L - t0) / MES,
                "primer_landmark": float(len(files) == 0 or files[-1]["subject_id"] != sid),
                "n_visites": i + 1,
                "escala_R": float(row.es_R),
            }
            for c in ITEMS_X:
                f[c] = row[c]
            f["bulbar3"], f["motor"] = row.bulbar3, row.motor
            for c, nom in [("bulbar3", "pend_bulbar"), ("motor", "pend_motor"),
                           ("Q3_Swallowing", "pend_Q3"), ("disp", "pend_disp")]:
                f[nom] = pendent(tt, g[c].to_numpy(dtype=float), L)
            f["edat"] = r.edat + (L - t0) / 365.25 if pd.notna(r.edat) else np.nan
            f["home"] = 1.0 if r.sexe == "Male" else (0.0 if r.sexe == "Female" else np.nan)
            f["inici_bulbar"] = r.inici_bulbar
            f["mesos_inici"] = (L - r.onset_delta) / MES if pd.notna(r.onset_delta) else np.nan
            f["retard_diag"] = (r.diagnosis_delta - r.onset_delta) / MES if pd.notna(r.diagnosis_delta) and pd.notna(r.onset_delta) else np.nan
            f["dfs_inici"] = (32 - (row.bulbar3 + row.motor)) / f["mesos_inici"] if pd.notna(f["mesos_inici"]) and f["mesos_inici"] > 1 else np.nan
            f["branca_activa"] = arm.get(sid, np.nan)
            f["riluzole"] = ril.get(sid, np.nan)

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

            f.update({"pes_kg": np.nan, "pes_canvi_pct": np.nan, "pend_pes_pct": np.nan})
            if vsg is not None:
                m = vsg.t.to_numpy() <= L
                if m.any():
                    h = vsg[m]
                    k0 = h.kg.iloc[0]
                    f["pes_kg"] = h.kg.iloc[-1]
                    f["pes_canvi_pct"] = 100 * (h.kg.iloc[-1] - k0) / k0
                    f["pend_pes_pct"] = pendent(h.t.to_numpy(), 100 * h.kg.to_numpy() / k0, L)

            cand = []
            if np.isfinite(T_ev):
                cand.append((T_ev, 1))
            if np.isfinite(Td):
                cand.append((Td, 2))
            if cand:
                T_out, causa = min(cand, key=lambda x: x[0])
            else:
                t_ult = r[f"{obj}_tult"]
                T_out = t_ult if pd.notna(t_ult) else r.t_ult_alsfrs
                causa = 0
            f["T"] = max(T_out - L, 1.0) / MES
            f["causa"] = causa
            files.append(f)

    lm = pd.DataFrame(files)
    assert set(lm.loc[lm["split"] == "train", "subject_id"]).isdisjoint(
        set(lm.loc[lm["split"] == "test", "subject_id"])
    ), f"Fuga de pacients entre train i test a {obj}"
    if obj == "gastro_proc":
        p(f"  Gastrostomies refinades amb AE: {n_ref} | noves detectades nomes als AE: {n_nou}")
    return lm


def main():
    os.makedirs(RES_DIR, exist_ok=True)
    os.makedirs(MOD_DIR, exist_ok=True)

    # 1. Entrades i comprovacio de splits
    splits = pd.read_csv(os.path.join(P, "splits_pacients.csv"))
    train_ids = set(splits.loc[splits["split"] == "train", "subject_id"])
    test_ids = set(splits.loc[splits["split"] == "test", "subject_id"])
    assert train_ids.isdisjoint(test_ids), "train i test de splits_pacients.csv no son disjunts!"
    splits_idx = splits.set_index("subject_id")

    fr = pd.read_csv(os.path.join(P, "visites_alsfrs.csv"))
    pac = pd.read_csv(os.path.join(P, "esdeveniments_pacient.csv")).set_index("subject_id")
    pac["Td"] = np.where(pac.mort.astype(bool) & pac.t_mort.notna(), pac.t_mort, np.nan)
    p(f"Visites: {len(fr)} | pacients: {fr.subject_id.nunique()} | train: {len(train_ids)} | test: {len(test_ids)} | lifelines: {HAS_LIFELINES}")

    # Neteja taules raw (mateixa logica de 02_model.py)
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

    vs = rd("VITALSIGNS").rename(columns={"Vital_Signs_Delta": "t"})
    vs = num(vs, ["t", "Weight"])
    lb = vs.Weight_Units.astype(str).str.lower().str.contains("pound|lb", regex=True)
    vs["kg"] = np.where(lb, vs.Weight * 0.4536, vs.Weight)
    vs = vs[(vs.kg > 25) & (vs.kg < 250)].dropna(subset=["t"])
    vs = vs.groupby(["subject_id", "t"], as_index=False)["kg"].median().sort_values(["subject_id", "t"])

    tr = rd("TREATMENT")
    arm = tr.groupby("subject_id").Study_Arm.first().astype(str).str.lower().eq("active").astype(float) if tr is not None else pd.Series(dtype=float)
    rl = rd("RILUZOLE")
    ril = rl.groupby("subject_id").Subject_used_Riluzole.first().astype(str).str.lower().eq("yes").astype(float) if rl is not None else pd.Series(dtype=float)

    ae = rd("ADVERSEEVENTS")
    t_ae = pd.Series(dtype=float)
    if ae is not None:
        ae = num(ae, ["Start_Date_Delta"])
        txt = (ae.Lowest_Level_Term.astype(str) + " | " + ae.Preferred_Term.astype(str)).str.lower()
        es_gt = txt.str.contains(r"gastrostom|feeding tube insertion|peg placement") & \
            ~txt.str.contains(r"complicat|site|dislodg|infect|failure|reaction|granuloma|intoleran|removal")
        t_ae = ae[es_gt].groupby("subject_id").Start_Date_Delta.min()
        p(f"Pacients amb gastrostomia als esdeveniments adversos: {t_ae.notna().sum()}")

    fr = fr.sort_values(["subject_id", "t"])
    fr["disp"] = fr.R_1_Dyspnea.fillna(fr.Q10_Respiratory)
    fr["motor"] = fr[["Q4_Handwriting", "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed",
                      "Q8_Walking", "Q9_Climbing_Stairs"]].sum(axis=1, min_count=5)
    fr["bulbar3"] = fr[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing"]].sum(axis=1, min_count=3)
    fvg_map = {s: g for s, g in fv.groupby("subject_id")}
    vsg_map = {s: g for s, g in vs.groupby("subject_id")}

    # 2. Modelatge i avaluacio per als 3 objectius
    res = []
    all_finals = {}
    millors = {}

    for obj in OBJECTIUS:
        p(f"\n==================== OBJECTIU: {obj} ====================")
        lm = construeix_landmarks(obj, fr, pac, splits_idx, fvg_map, vsg_map, arm, ril, t_ae)
        lm_tr = lm[lm["split"] == "train"].reset_index(drop=True)
        lm_te = lm[lm["split"] == "test"].reset_index(drop=True)
        assert lm_tr["fold"].isin([0, 1, 2, 3, 4]).all(), f"Folds invalids a train per {obj}"
        p(f"  Landmarks total: {len(lm)} ({lm.subject_id.nunique()} pacients) | "
          f"train: {len(lm_tr)} ({lm_tr.subject_id.nunique()} pac) | "
          f"test: {len(lm_te)} ({lm_te.subject_id.nunique()} pac)")
        p("  Esdeveniments train:", lm_tr.causa.map({0: "censurat", 1: obj, 2: "mort"}).value_counts().to_dict())
        p("  Esdeveniments test :", lm_te.causa.map({0: "censurat", 1: obj, 2: "mort"}).value_counts().to_dict())

        # Validacio creuada 5-fold dins train
        oof = {nom: np.zeros((len(lm_tr), H, 3)) for nom in MODELS}
        for fold in range(5):
            tr_m = (lm_tr["fold"] != fold).to_numpy()
            va_m = (lm_tr["fold"] == fold).to_numpy()
            Xtr, ytr = expandeix(lm_tr[tr_m])
            for nom, mk in MODELS.items():
                m = mk().fit(Xtr, ytr)
                oof[nom][va_m] = cif(m, lm_tr[va_m])

        # Entrenament final sobre 100% train i prediccio a test
        Xtr_all, ytr_all = expandeix(lm_tr)
        finals = {nom: mk().fit(Xtr_all, ytr_all) for nom, mk in MODELS.items()}
        pred_te = {nom: cif(finals[nom], lm_te) for nom in MODELS}
        all_finals[obj] = finals

        # Metriques globals train_cv i test (3m, 6m, 12m)
        avalua_bloc(lm_tr, oof, obj, "train_cv", "tots", res)
        avalua_bloc(lm_te, pred_te, obj, "test", "tots", res)

        # Seleccio del millor model segons AUC mitjana a train_cv
        millor = max(
            MODELS,
            key=lambda m: np.nanmean([
                r["auc"] for r in res
                if r["objectiu"] == obj and r["avaluacio"] == "train_cv"
                and r["subgrup"] == "tots" and r["model"] == m
            ]),
        )
        millors[obj] = millor
        p(f"  -> Millor model ({obj}, per AUC train_cv): {millor}")

        # Comparacio amb Lizio 2026 (AF-PM) per gastro_proc a 6 mesos
        if obj == "gastro_proc":
            for avaluacio, df_av, pr_av in [("train_cv", lm_tr, oof), ("test", lm_te, pred_te)]:
                lz = (df_av.fvc_pct.notna() & df_av.edat.notna() &
                      df_av.bulbar3.notna() & (df_av.dies_fvc <= 120)).to_numpy()
                if lz.sum() > 20:
                    df_lz = df_av[lz]
                    z = 3.324 + 0.073 * df_lz.edat - 0.694 * df_lz.bulbar3 - 0.032 * df_lz.fvc_pct
                    p_lz = (1.0 / (1.0 + np.exp(-z))).to_numpy()
                    obs_p = float(((df_lz["causa"] == 1) & (df_lz["T"] <= 6)).mean())
                    obs_a = obs_aj_t(df_lz, 1, 6)
                    a_lz, n_lz = auc_t(p_lz, df_lz, 1, 6)
                    res.append({
                        "objectiu": obj, "avaluacio": avaluacio, "subgrup": "amb_FVC",
                        "model": "lizio_afpm", "mesos": 6, "n": int(lz.sum()), "n_casos": n_lz,
                        "auc": a_lz, "pred_mean": float(np.mean(p_lz)), "obs_prop": obs_p, "obs_aj": obs_a,
                    })
                    p(f"  [Lizio 6m {avaluacio}] n={lz.sum()}, casos={n_lz} | lizio_afpm AUC {a_lz:.3f} (pred {np.mean(p_lz):.3f}, obs {obs_p:.3f})")
                    for nom in MODELS:
                        pr = pr_av[nom][lz, 5, 1]
                        a_m, _ = auc_t(pr, df_lz, 1, 6)
                        res.append({
                            "objectiu": obj, "avaluacio": avaluacio, "subgrup": "amb_FVC",
                            "model": nom, "mesos": 6, "n": int(lz.sum()), "n_casos": n_lz,
                            "auc": a_m, "pred_mean": float(np.mean(pr)), "obs_prop": obs_p, "obs_aj": obs_a,
                        })
                        p(f"  [Lizio 6m {avaluacio}] {nom:8s} AUC {a_m:.3f} (pred {np.mean(pr):.3f})")

        # Desglossament per subgrups a test (6m i 12m) del millor model
        p(f"  -- Subgrups a test ({millor}):")
        subgrups = [
            ("inici_bulbar==1", (lm_te["inici_bulbar"] == 1).to_numpy()),
            ("inici_bulbar==0", (lm_te["inici_bulbar"] == 0).to_numpy()),
            ("home==1", (lm_te["home"] == 1).to_numpy()),
            ("home==0", (lm_te["home"] == 0).to_numpy()),
        ]
        for sg_nom, sg_mask in subgrups:
            df_sg = lm_te[sg_mask]
            pr_sg = pred_te[millor][sg_mask]
            for t in (6, 12):
                pr_t = pr_sg[:, t - 1, 1]
                a, ncas = auc_t(pr_t, df_sg, 1, t)
                obs_p = float(((df_sg["causa"] == 1) & (df_sg["T"] <= t)).mean()) if len(df_sg) else np.nan
                obs_a = obs_aj_t(df_sg, 1, t)
                pm = float(np.mean(pr_t)) if len(pr_t) else np.nan
                res.append({
                    "objectiu": obj, "avaluacio": "test", "subgrup": sg_nom,
                    "model": millor, "mesos": t, "n": int(sg_mask.sum()), "n_casos": ncas,
                    "auc": a, "pred_mean": pm, "obs_prop": obs_p, "obs_aj": obs_a,
                })
                aj_txt = f"{obs_a:.3f}" if pd.notna(obs_a) else "nan"
                p(f"     {sg_nom:15s} {t:2d}m | AUC {a:.3f} | pred {pm:.3f} | obs {obs_p:.3f} | AJ {aj_txt} (casos {ncas}/{len(df_sg)})")

    # 3. Desat de resultats agregats i models
    pd.DataFrame(res).to_csv(os.path.join(RES_DIR, "metriques_nutricio.csv"), index=False)
    with open(os.path.join(RES_DIR, "metriques_nutricio.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG))
    joblib.dump({"models": all_finals, "feats": FEATS, "H": H, "millor": millors},
                os.path.join(MOD_DIR, "nutricio_models.joblib"))
    p("\nFet: results/nutricio/metriques_nutricio.csv, results/nutricio/metriques_nutricio.txt, data_proc/models/nutricio_models.joblib")


if __name__ == "__main__":
    main()
