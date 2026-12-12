"""
mn5_nutricio_benchmark.py - Benchmark i tests de robustesa per a nutricio (MareNostrum 5).

Executa sobre particio fisica separada (data_proc/train/ 5 folds + data_proc/test/ hold-out)
sense lifelines:
  1. Cerca 2D en paral·lel sobre 5 families explicables (logistic, spline_gam, tree, hgb, xgb).
  2. Estabilitat en plateau, comparacio final a test (+ Lizio 2026 AF-PM si gastro_proc),
     calibracio per decils, ablacio de parsimonia, multi-seed, sensibilitat a censura
     per intervals, robustesa per subgrups i exportacio d'explicabilitat.

Us:
    python src/mn5_nutricio_benchmark.py --target gastro_proc --n-jobs 8
"""
from __future__ import annotations

import argparse
import json
import os
import warnings
from typing import Callable

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

warnings.filterwarnings("ignore")

MES = 30.44
H = 12
SEP_LANDMARK = 60
MAX_LANDMARK = 24
SEED = 42
TARGETS = ("gastro_proc", "deglucio2", "pes5")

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
SPLINE_COLS = [
    "Q3_Swallowing", "bulbar3", "motor", "fvc_L", "fvc_rel",
    "pes_canvi_pct", "edat", "mesos_inici", "dfs_inici",
]
FEATURE_SETS = {
    "full": FEATS,
    "clinical_core": [
        "Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "bulbar3", "motor", "disp",
        "edat", "inici_bulbar", "mesos_inici", "fvc_L", "pes_canvi_pct", "pend_bulbar",
    ],
    "bedside_5": ["Q3_Swallowing", "bulbar3", "fvc_L", "pes_canvi_pct", "edat"],
}


def _num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _pendent(t: np.ndarray, y: np.ndarray, L: float, minim: float = 30.0) -> float:
    m = (t <= L) & ~np.isnan(y)
    if m.sum() < 2 or (t[m].max() - t[m].min()) < minim:
        return np.nan
    return float(np.polyfit(t[m] / MES, y[m], 1)[0])


def load_split_data(split_dir: str, split_name: str) -> dict:
    """Llegeix totes les taules d'un directori (train o test) sense fuga fisica."""
    def rd(nom: str) -> pd.DataFrame | None:
        p = os.path.join(split_dir, f"F_PROACT_{nom}.csv")
        return pd.read_csv(p, low_memory=False) if os.path.exists(p) else None

    pac = pd.read_csv(os.path.join(split_dir, "esdeveniments_pacient.csv")).set_index("subject_id")
    pac["Td"] = np.where(pac["mort"].astype(bool) & pac["t_mort"].notna(), pac["t_mort"], np.nan)
    if split_name == "train":
        assert "fold" in pac.columns and pac["fold"].isin([0, 1, 2, 3, 4]).all(), (
            "esdeveniments_pacient.csv de train ha de tenir columna fold en 0..4"
        )
    else:
        pac["fold"] = -1

    fr = pd.read_csv(os.path.join(split_dir, "visites_alsfrs.csv")).sort_values(["subject_id", "t"])
    fr["disp"] = fr["R_1_Dyspnea"].fillna(fr["Q10_Respiratory"])
    fr["motor"] = fr[
        ["Q4_Handwriting", "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs"]
    ].sum(axis=1, min_count=5)
    fr["bulbar3"] = fr[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing"]].sum(axis=1, min_count=3)

    fv = rd("FVC")
    fvg_map: dict = {}
    if fv is not None:
        fv = fv.rename(columns={"Forced_Vital_Capacity_Delta": "t"})
        fv = _num(fv, ["t", "subject_normal"] + [f"{a}_Trial_{i}" for a in ("Subject_Liters", "pct_of_Normal") for i in (1, 2, 3)])
        lit = fv[[f"Subject_Liters_Trial_{i}" for i in (1, 2, 3)]].max(axis=1)
        fv["L"] = np.where(lit > 20, lit / 1000.0, lit)
        fv.loc[(fv["L"] < 0.2) | (fv["L"] > 8.0), "L"] = np.nan
        pct = fv[[f"pct_of_Normal_Trial_{i}" for i in (1, 2, 3)]].max(axis=1)
        fv["pct"] = pct.fillna(100.0 * fv["L"] / fv["subject_normal"].where(fv["subject_normal"] > 0))
        fv.loc[(fv["pct"] < 5) | (fv["pct"] > 200), "pct"] = np.nan
        fv = fv.dropna(subset=["t"]).groupby(["subject_id", "t"], as_index=False)[["L", "pct"]].max()
        fv = fv.dropna(subset=["L", "pct"], how="all").sort_values(["subject_id", "t"])
        fvg_map = {s: g for s, g in fv.groupby("subject_id")}

    vs = rd("VITALSIGNS")
    vsg_map: dict = {}
    if vs is not None:
        vs = vs.rename(columns={"Vital_Signs_Delta": "t"})
        vs = _num(vs, ["t", "Weight"])
        lb = vs["Weight_Units"].astype(str).str.lower().str.contains("pound|lb", regex=True)
        vs["kg"] = np.where(lb, vs["Weight"] * 0.4536, vs["Weight"])
        vs = vs[(vs["kg"] > 25) & (vs["kg"] < 250)].dropna(subset=["t"])
        vs = vs.groupby(["subject_id", "t"], as_index=False)["kg"].median().sort_values(["subject_id", "t"])
        vsg_map = {s: g for s, g in vs.groupby("subject_id")}

    tr = rd("TREATMENT")
    arm = (
        tr.groupby("subject_id").Study_Arm.first().astype(str).str.lower().eq("active").astype(float)
        if tr is not None else pd.Series(dtype=float)
    )
    rl = rd("RILUZOLE")
    ril = (
        rl.groupby("subject_id").Subject_used_Riluzole.first().astype(str).str.lower().eq("yes").astype(float)
        if rl is not None else pd.Series(dtype=float)
    )

    ae = rd("ADVERSEEVENTS")
    t_ae = pd.Series(dtype=float)
    if ae is not None:
        ae = _num(ae, ["Start_Date_Delta"])
        txt = (ae["Lowest_Level_Term"].astype(str) + " | " + ae["Preferred_Term"].astype(str)).str.lower()
        es_gt = txt.str.contains(r"gastrostom|feeding tube insertion|peg placement") & ~txt.str.contains(
            r"complicat|site|dislodg|infect|failure|reaction|granuloma|intoleran|removal"
        )
        t_ae = ae[es_gt].groupby("subject_id").Start_Date_Delta.min()

    return {
        "split": split_name,
        "pac": pac,
        "fr": fr,
        "fvg_map": fvg_map,
        "vsg_map": vsg_map,
        "arm": arm,
        "ril": ril,
        "t_ae": t_ae,
    }


def construeix_landmarks(obj: str, data: dict, censor_mode: str = "mid") -> pd.DataFrame:
    """Construeix landmarks i les 35 features exactes de 02a_nutricio.py."""
    assert censor_mode in ("mid", "hi", "lo"), f"censor_mode invalid: {censor_mode}"
    pac, fr = data["pac"], data["fr"]
    fvg_map, vsg_map = data["fvg_map"], data["vsg_map"]
    arm, ril, t_ae = data["arm"], data["ril"], data["t_ae"]
    split_name = data["split"]

    ae_j = t_ae.reindex(pac.index) if obj == "gastro_proc" else pd.Series(dtype=float)
    files = []

    for sid, g in fr.groupby("subject_id", sort=False):
        if sid not in pac.index:
            continue
        r = pac.loc[sid]
        estat = r[f"{obj}_estat"]
        if estat not in ("esdeveniment", "cap"):
            continue

        t0 = r["t0"]
        tlo = r[f"{obj}_tlo"] if estat == "esdeveniment" else np.nan
        thi = r[f"{obj}_thi"] if estat == "esdeveniment" else np.nan
        if estat == "esdeveniment":
            if censor_mode == "mid":
                T_ev = (tlo + thi) / 2.0
            elif censor_mode == "hi":
                T_ev = float(thi)
            else:
                T_ev = float(tlo)
        else:
            T_ev = np.nan
        es_ae = False

        if obj == "gastro_proc":
            ta = ae_j.get(sid, np.nan)
            if pd.notna(ta):
                if ta <= t0:
                    continue
                elif estat == "cap" and ta <= r["t_ult_alsfrs"]:
                    T_ev = float(ta)
                    es_ae = True
                elif estat == "esdeveniment" and ta < thi:
                    T_ev = float(ta)
                    es_ae = True

        Td = r["Td"]
        tt = g["t"].to_numpy()
        ult_l = -1e9
        fvg, vsg = fvg_map.get(sid), vsg_map.get(sid)
        fold_val = int(r["fold"])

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
                "split": split_name,
                "fold": fold_val,
                "L": L,
                "mesos_estudi": (L - t0) / MES,
                "primer_landmark": float(len(files) == 0 or files[-1]["subject_id"] != sid),
                "n_visites": i + 1,
                "escala_R": float(row["es_R"]),
            }
            for c in ITEMS_X:
                f[c] = row[c]
            f["bulbar3"], f["motor"] = row["bulbar3"], row["motor"]
            for c, nom in [
                ("bulbar3", "pend_bulbar"), ("motor", "pend_motor"),
                ("Q3_Swallowing", "pend_Q3"), ("disp", "pend_disp"),
            ]:
                f[nom] = _pendent(tt, g[c].to_numpy(dtype=float), L)
            f["edat"] = r["edat"] + (L - t0) / 365.25 if pd.notna(r["edat"]) else np.nan
            f["home"] = 1.0 if r["sexe"] == "Male" else (0.0 if r["sexe"] == "Female" else np.nan)
            f["inici_bulbar"] = r["inici_bulbar"]
            f["mesos_inici"] = (L - r["onset_delta"]) / MES if pd.notna(r["onset_delta"]) else np.nan
            f["retard_diag"] = (
                (r["diagnosis_delta"] - r["onset_delta"]) / MES
                if pd.notna(r["diagnosis_delta"]) and pd.notna(r["onset_delta"]) else np.nan
            )
            f["dfs_inici"] = (
                (32.0 - (row["bulbar3"] + row["motor"])) / f["mesos_inici"]
                if pd.notna(f["mesos_inici"]) and f["mesos_inici"] > 1 else np.nan
            )
            f["branca_activa"] = arm.get(sid, np.nan)
            f["riluzole"] = ril.get(sid, np.nan)

            f.update({"fvc_L": np.nan, "fvc_pct": np.nan, "fvc_rel": np.nan, "pend_fvc_L": np.nan, "dies_fvc": np.nan})
            if fvg is not None:
                m = fvg["t"].to_numpy() <= L
                if m.any():
                    h = fvg[m]
                    Lh = h["L"].to_numpy(dtype=float)
                    last = h.iloc[-1]
                    f["dies_fvc"] = L - last["t"]
                    f["fvc_L"], f["fvc_pct"] = last["L"], last["pct"]
                    first_ok = Lh[~np.isnan(Lh)]
                    if len(first_ok) and pd.notna(last["L"]):
                        f["fvc_rel"] = last["L"] / first_ok[0]
                    f["pend_fvc_L"] = _pendent(h["t"].to_numpy(), Lh, L)

            f.update({"pes_kg": np.nan, "pes_canvi_pct": np.nan, "pend_pes_pct": np.nan})
            if vsg is not None:
                m = vsg["t"].to_numpy() <= L
                if m.any():
                    h = vsg[m]
                    k0 = h["kg"].iloc[0]
                    f["pes_kg"] = h["kg"].iloc[-1]
                    f["pes_canvi_pct"] = 100.0 * (h["kg"].iloc[-1] - k0) / k0
                    f["pend_pes_pct"] = _pendent(h["t"].to_numpy(), 100.0 * h["kg"].to_numpy() / k0, L)

            cand = []
            if np.isfinite(T_ev):
                cand.append((T_ev, 1))
            if np.isfinite(Td):
                cand.append((Td, 2))
            if cand:
                T_out, causa = min(cand, key=lambda x: x[0])
            else:
                t_ult = r[f"{obj}_tult"]
                T_out = t_ult if pd.notna(t_ult) else r["t_ult_alsfrs"]
                causa = 0
            f["T"] = max(T_out - L, 1.0) / MES
            f["causa"] = causa
            files.append(f)

    lm = pd.DataFrame(files)
    if len(lm):
        lm[FEATS] = lm[FEATS].replace([np.inf, -np.inf], np.nan)
    return lm


def aalen_johansen_cif(T, status, event_of_interest: int = 1, horizon: float = 6.0) -> float:
    """Calcul exacte d'Aalen-Johansen CIF en NumPy pur (np.unique + np.searchsorted)."""
    T_arr = np.asarray(T, dtype=float)
    st_arr = np.asarray(status, dtype=int)
    valid = np.isfinite(T_arr)
    T_arr = T_arr[valid]
    st_arr = st_arr[valid]
    n = len(T_arr)
    if n == 0:
        return np.nan

    order = np.argsort(T_arr, kind="mergesort")
    T_sorted = T_arr[order]
    st_sorted = st_arr[order]

    ev_mask = st_sorted != 0
    if not np.any(ev_mask):
        return 0.0

    t_uniq, inv = np.unique(T_sorted[ev_mask], return_inverse=True)
    m_h = t_uniq <= horizon
    if not np.any(m_h):
        return 0.0

    t_eval = t_uniq[m_h]
    d_total = np.bincount(inv)[m_h].astype(float)
    d_k = np.bincount(inv, weights=(st_sorted[ev_mask] == event_of_interest).astype(float))[m_h]
    Y = (n - np.searchsorted(T_sorted, t_eval, side="left")).astype(float)

    surv_step = 1.0 - d_total / Y
    S_prev = np.concatenate(([1.0], np.cumprod(surv_step[:-1])))
    return float(np.sum(S_prev * (d_k / Y)))


def auc_t(pred: np.ndarray, df: pd.DataFrame, k: int = 1, t: int = 6) -> tuple[float, int]:
    """AUC dependent del temps: casos=(causa==k & T<=t), controls=(T>t)."""
    T = df["T"].to_numpy()
    c = df["causa"].to_numpy()
    cas = (c == k) & (T <= t)
    ctl = T > t
    m = cas | ctl
    if cas.sum() < 10 or ctl.sum() < 10:
        return np.nan, int(cas.sum())
    return float(roc_auc_score(cas[m], np.asarray(pred, dtype=float)[m])), int(cas.sum())


def _decile_bins(pred: np.ndarray, n_bins: int = 10) -> np.ndarray:
    bins = pd.qcut(pred, q=n_bins, labels=False, duplicates="drop")
    bins_arr = np.asarray(bins, dtype=float)
    if np.isnan(bins_arr).all():
        return np.zeros(len(pred), dtype=int)
    return bins_arr


def calib_ece_aj(pred: np.ndarray, df: pd.DataFrame, k: int = 1, t: int = 6, n_bins: int = 10) -> tuple[float, float, float]:
    """Retorna (ece_aj, pred_mean, obs_aj) sobre decils de pred."""
    if len(df) == 0:
        return np.nan, np.nan, np.nan
    pred_arr = np.asarray(pred, dtype=float)
    T = df["T"].to_numpy()
    c = df["causa"].to_numpy()
    pred_mean = float(np.mean(pred_arr))
    obs_aj = aalen_johansen_cif(T, c, event_of_interest=k, horizon=float(t))

    bins = _decile_bins(pred_arr, n_bins=n_bins)
    ece = 0.0
    n_tot = 0
    for b in np.unique(bins[~np.isnan(bins)]):
        m = bins == b
        nb = int(m.sum())
        if nb == 0:
            continue
        p_b = float(np.mean(pred_arr[m]))
        o_b = aalen_johansen_cif(T[m], c[m], event_of_interest=k, horizon=float(t))
        if np.isfinite(o_b):
            ece += nb * abs(p_b - o_b)
            n_tot += nb
    return (ece / n_tot if n_tot > 0 else np.nan), pred_mean, obs_aj


def brier_t(pred: np.ndarray, df: pd.DataFrame, k: int = 1, t: int = 6) -> float:
    """Brier score sobre pacients avaluables ((c==k & T<=t) | (T>t))."""
    T = df["T"].to_numpy()
    c = df["causa"].to_numpy()
    cas = (c == k) & (T <= t)
    ctl = T > t
    m = cas | ctl
    if m.sum() == 0:
        return np.nan
    y = cas[m].astype(float)
    p_m = np.asarray(pred, dtype=float)[m]
    return float(np.mean((y - p_m) ** 2))


def expandeix(df: pd.DataFrame, feat_cols: list[str] = FEATS) -> tuple[pd.DataFrame, np.ndarray]:
    """Expandeix landmarks a format persona-mes (1..H) per logistic hazard."""
    n = np.minimum(np.ceil(df["T"].to_numpy()), H).astype(int)
    n = np.maximum(n, 1)
    idx = np.repeat(np.arange(len(df)), n)
    j = np.concatenate([np.arange(1, k + 1) for k in n])
    X = df.iloc[idx][list(feat_cols)].reset_index(drop=True)
    X["mes"] = j
    ultim = j == n[idx]
    dins = df["T"].to_numpy()[idx] <= H
    y = np.where(ultim & dins, df["causa"].to_numpy()[idx], 0)
    return X, y


def cif(model, df: pd.DataFrame, feat_cols: list[str] = FEATS, max_h: int = H) -> np.ndarray:
    """CIF per causa (1=nutricio, 2=mort) als mesos 1..max_h per a cada fila de df."""
    n = len(df)
    if n == 0:
        return np.zeros((0, max_h, 3))
    Xr = df[list(feat_cols)].reset_index(drop=True)
    X = pd.concat([Xr] * max_h, ignore_index=True)
    X["mes"] = np.repeat(np.arange(1, max_h + 1), n)
    pr = model.predict_proba(X)
    cls = list(model.classes_)
    hz = np.zeros((max_h, n, 3))
    for k in range(3):
        if k in cls:
            hz[:, :, k] = pr[:, cls.index(k)].reshape(max_h, n)
    S = np.ones(n)
    out = np.zeros((n, max_h, 3))
    for j in range(max_h):
        for k in (1, 2):
            out[:, j, k] = (out[:, j - 1, k] if j else 0.0) + S * hz[j, :, k]
        S = S * (1.0 - hz[j, :, 1:].sum(axis=1))
    return out


def eval_predictions_summary(pred_cif: np.ndarray, df: pd.DataFrame) -> dict:
    """Calcula metriques a 3, 6 i 12 mesos donada la matriu CIF (n, H, 3)."""
    p3 = pred_cif[:, 2, 1]
    p6 = pred_cif[:, 5, 1]
    p12 = pred_cif[:, 11, 1]
    auc_3m, _ = auc_t(p3, df, 1, 3)
    auc_6m, _ = auc_t(p6, df, 1, 6)
    auc_12m, _ = auc_t(p12, df, 1, 12)
    brier_6m = brier_t(p6, df, 1, 6)
    brier_12m = brier_t(p12, df, 1, 12)
    ece_6m, pred_6m, obs_aj_6m = calib_ece_aj(p6, df, 1, 6)
    ece_12m, _, _ = calib_ece_aj(p12, df, 1, 12)
    return {
        "auc_3m": auc_3m,
        "auc_6m": auc_6m,
        "auc_12m": auc_12m,
        "brier_6m": brier_6m,
        "brier_12m": brier_12m,
        "ece_6m": ece_6m,
        "ece_12m": ece_12m,
        "pred_6m": pred_6m,
        "obs_aj_6m": obs_aj_6m,
    }


def _prepare_cv_folds(lm_train: pd.DataFrame, feat_cols: list[str]) -> list[tuple]:
    folds = []
    fold_arr = lm_train["fold"].to_numpy()
    for fold in range(5):
        tr_m = fold_arr != fold
        va_m = fold_arr == fold
        Xtr, ytr = expandeix(lm_train[tr_m], feat_cols)
        folds.append((va_m, Xtr, ytr, lm_train[va_m]))
    return folds


def eval_cv_5fold(
    mk_model: Callable[[], object],
    lm_train: pd.DataFrame,
    feat_cols: list[str],
    precomputed_folds: list[tuple] | None = None,
) -> dict:
    """Avalua sobre els 5 folds fixos (0..4) i retorna metriques OOF i std inter-fold."""
    folds = precomputed_folds if precomputed_folds is not None else _prepare_cv_folds(lm_train, feat_cols)
    oof = np.zeros((len(lm_train), H, 3))
    fold_aucs_6m = []
    fold_aucs_12m = []

    for va_m, Xtr, ytr, df_va in folds:
        m = mk_model().fit(Xtr, ytr)
        pr_va = cif(m, df_va, feat_cols)
        oof[va_m] = pr_va
        a6, _ = auc_t(pr_va[:, 5, 1], df_va, 1, 6)
        a12, _ = auc_t(pr_va[:, 11, 1], df_va, 1, 12)
        fold_aucs_6m.append(a6)
        fold_aucs_12m.append(a12)

    res = eval_predictions_summary(oof, lm_train)
    f6 = np.asarray(fold_aucs_6m, dtype=float)
    f12 = np.asarray(fold_aucs_12m, dtype=float)
    res["fold_std_auc_6m"] = float(np.nanstd(f6, ddof=1)) if np.isfinite(f6).sum() >= 2 else np.nan
    res["fold_std_auc_12m"] = float(np.nanstd(f12, ddof=1)) if np.isfinite(f12).sum() >= 2 else np.nan
    return res


def mk_logistic(feat_cols: list[str], C: float, l1_ratio: float):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), list(feat_cols)),
        ("mes", OneHotEncoder(handle_unknown="ignore"), ["mes"]),
    ])
    if l1_ratio == 0.0:
        clf = LogisticRegression(penalty="l2", solver="lbfgs", C=C, max_iter=1000)
    else:
        clf = LogisticRegression(
            penalty="elasticnet", solver="saga", l1_ratio=l1_ratio, C=C,
            max_iter=250, tol=2e-3, random_state=SEED,
        )
    return make_pipeline(pre, clf)


def mk_spline_gam(feat_cols: list[str], n_knots: int, C: float):
    sp_cols = [c for c in SPLINE_COLS if c in feat_cols]
    lin_cols = [c for c in feat_cols if c not in sp_cols]
    transformers = []
    if sp_cols:
        transformers.append((
            "spline",
            make_pipeline(
                SimpleImputer(strategy="median"),
                SplineTransformer(n_knots=n_knots, degree=3, include_bias=False),
                StandardScaler(),
            ),
            sp_cols,
        ))
        transformers.append((
            "spline_miss",
            MissingIndicator(features="missing-only", error_on_new=False),
            sp_cols,
        ))
    if lin_cols:
        transformers.append((
            "lin",
            make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
            lin_cols,
        ))
    transformers.append(("mes", OneHotEncoder(handle_unknown="ignore"), ["mes"]))
    pre = ColumnTransformer(transformers)
    return make_pipeline(pre, LogisticRegression(C=C, max_iter=1000))


def mk_tree(max_depth: int, min_samples_leaf: int):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=SEED),
    )


def mk_hgb(
    max_depth: int,
    min_samples_leaf: int,
    learning_rate: float = 0.05,
    l2_regularization: float = 1.0,
    seed: int = SEED,
):
    return HistGradientBoostingClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        learning_rate=learning_rate,
        max_iter=250,
        l2_regularization=l2_regularization,
        random_state=seed,
    )


def mk_xgb(max_depth: int, reg_lambda: float, seed: int = SEED):
    if XGBClassifier is None:
        raise ImportError("xgboost no esta instal·lat en aquest entorn")
    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        n_estimators=250,
        learning_rate=0.05,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.8,
        max_depth=max_depth,
        reg_lambda=reg_lambda,
        n_jobs=1,
        random_state=seed,
    )


def make_model_from_spec(family: str, params: dict, feat_cols: list[str], seed: int = SEED):
    if family == "logistic":
        return mk_logistic(feat_cols, C=params["C"], l1_ratio=params["l1_ratio"])
    if family == "spline_gam":
        return mk_spline_gam(feat_cols, n_knots=params["n_knots"], C=params["C"])
    if family == "tree":
        return mk_tree(max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"])
    if family in ("hgb", "hgb_struct", "hgb_reg"):
        return mk_hgb(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            learning_rate=params.get("learning_rate", 0.05),
            l2_regularization=params.get("l2_regularization", 1.0),
            seed=seed,
        )
    if family == "xgb":
        return mk_xgb(max_depth=params["max_depth"], reg_lambda=params["reg_lambda"], seed=seed)
    raise ValueError(f"Familia desconeguda: {family}")


def _run_grid(
    target: str,
    family: str,
    param_list: list[dict],
    lm_tr: pd.DataFrame,
    folds: list[tuple],
    n_jobs: int,
) -> list[dict]:
    def _eval_one(p: dict) -> dict:
        res = eval_cv_5fold(lambda: make_model_from_spec(family, p, FEATS), lm_tr, FEATS, precomputed_folds=folds)
        row = {"target": target, "family": family, "params_json": json.dumps(p, sort_keys=True)}
        row.update(p)
        row.update(res)
        return row

    return Parallel(n_jobs=n_jobs)(delayed(_eval_one)(p) for p in param_list)


def _select_best(rows: list[dict]) -> dict:
    return max(
        rows,
        key=lambda r: (
            r["auc_6m"] if np.isfinite(r["auc_6m"]) else -1.0,
            r["auc_12m"] if np.isfinite(r["auc_12m"]) else -1.0,
            -(r["ece_6m"] if np.isfinite(r["ece_6m"]) else 1e9),
        ),
    )


def _decile_rows(target: str, model_name: str, subset: str, horizon_m: int, pred: np.ndarray, df: pd.DataFrame) -> list[dict]:
    if len(df) == 0:
        return []
    pred_arr = np.asarray(pred, dtype=float)
    T = df["T"].to_numpy()
    c = df["causa"].to_numpy()
    bins = _decile_bins(pred_arr, n_bins=10)
    rows = []
    for b in sorted(np.unique(bins[~np.isnan(bins)])):
        m = bins == b
        p_b = float(np.mean(pred_arr[m]))
        o_b = aalen_johansen_cif(T[m], c[m], event_of_interest=1, horizon=float(horizon_m))
        n_ev = int(((c[m] == 1) & (T[m] <= horizon_m)).sum())
        rows.append({
            "target": target,
            "model": model_name,
            "subset": subset,
            "horizon_m": horizon_m,
            "decile": int(b),
            "n": int(m.sum()),
            "n_events_k": n_ev,
            "pred_mean": p_b,
            "obs_aj": o_b,
            "abs_err": abs(p_b - o_b) if np.isfinite(o_b) else np.nan,
        })
    return rows


def _eval_subset_rows(target: str, model_name: str, subset: str, pred_cif: np.ndarray, df: pd.DataFrame, best_params_str: str) -> list[dict]:
    rows = []
    for t in (3, 6, 12):
        pr = pred_cif[:, t - 1, 1]
        auc, n_ev = auc_t(pr, df, 1, t)
        brier = brier_t(pr, df, 1, t)
        ece, pm, oaj = calib_ece_aj(pr, df, 1, t)
        rows.append({
            "target": target,
            "model": model_name,
            "subset": subset,
            "horizon_m": t,
            "n": len(df),
            "n_events": n_ev,
            "auc": auc,
            "brier": brier,
            "ece_aj": ece,
            "pred_mean": pm,
            "obs_aj": oaj,
            "best_params": best_params_str,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark i robustesa nutricio MN5")
    ap.add_argument("--target", required=True, choices=list(TARGETS))
    ap.add_argument("--data-proc", default="data_proc")
    ap.add_argument("--out-dir", default="results/nutricio/robustness")
    ap.add_argument("--n-jobs", type=int, default=8)
    args = ap.parse_args()

    target = args.target
    out_target_dir = os.path.join(args.out_dir, target)
    os.makedirs(out_target_dir, exist_ok=True)

    # 1. Carrega separada train i test sense fuga fisica
    tr_data = load_split_data(os.path.join(args.data_proc, "train"), "train")
    te_data = load_split_data(os.path.join(args.data_proc, "test"), "test")

    assert set(tr_data["pac"].index).isdisjoint(set(te_data["pac"].index)), "Fuga de subject_id entre train i test (pacients)!"
    assert set(tr_data["fr"]["subject_id"]).isdisjoint(set(te_data["fr"]["subject_id"])), "Fuga de subject_id entre train i test (visites)!"

    lm_tr = construeix_landmarks(target, tr_data, censor_mode="mid")
    lm_te = construeix_landmarks(target, te_data, censor_mode="mid")
    assert set(lm_tr["subject_id"]).isdisjoint(set(lm_te["subject_id"])), "Fuga de subject_id als landmarks!"
    assert lm_tr["fold"].isin([0, 1, 2, 3, 4]).all() and (lm_te["fold"] == -1).all()

    print(
        f"[{target}] Landmarks train={len(lm_tr)} ({lm_tr['subject_id'].nunique()} pac) | "
        f"test={len(lm_te)} ({lm_te['subject_id'].nunique()} pac)",
        flush=True,
    )

    # 2. Grids 2D en paral·lel sobre train (5-fold CV)
    folds_full = _prepare_cv_folds(lm_tr, FEATS)

    grid_logistic = [
        {"C": C, "l1_ratio": l1}
        for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
        for l1 in [0.0, 0.25, 0.5, 0.75, 1.0]
    ]
    grid_spline = [
        {"n_knots": nk, "C": C}
        for nk in [3, 4, 5, 6]
        for C in [0.01, 0.05, 0.2, 1.0, 5.0]
    ]
    grid_tree = [
        {"max_depth": md, "min_samples_leaf": msl}
        for md in [2, 3, 4, 5, 6, 8]
        for msl in [100, 250, 500, 1000, 2000]
    ]
    grid_hgb_struct = [
        {"max_depth": md, "min_samples_leaf": msl, "learning_rate": 0.05, "l2_regularization": 1.0}
        for md in [2, 3, 4, 5, 6]
        for msl in [50, 100, 200, 400, 800]
    ]
    grid_xgb = [
        {"max_depth": md, "reg_lambda": rl}
        for md in [2, 3, 4, 5]
        for rl in [0.5, 2.0, 10.0, 50.0]
    ]

    all_grid_rows: list[dict] = []
    rows_by_family: dict[str, list[dict]] = {}

    for fam, plist in [
        ("logistic", grid_logistic),
        ("spline_gam", grid_spline),
        ("tree", grid_tree),
        ("hgb_struct", grid_hgb_struct),
    ]:
        print(f"  Grid {fam} ({len(plist)} configs)...", flush=True)
        r = _run_grid(target, fam, plist, lm_tr, folds_full, args.n_jobs)
        rows_by_family[fam] = r
        all_grid_rows.extend(r)

    best_hgb_struct = _select_best(rows_by_family["hgb_struct"])
    grid_hgb_reg = [
        {
            "max_depth": int(best_hgb_struct["max_depth"]),
            "min_samples_leaf": int(best_hgb_struct["min_samples_leaf"]),
            "learning_rate": lr,
            "l2_regularization": l2,
        }
        for lr in [0.02, 0.05, 0.1, 0.2]
        for l2 in [0.0, 0.5, 2.0, 10.0, 50.0]
    ]
    print(f"  Grid hgb_reg ({len(grid_hgb_reg)} configs, depth={best_hgb_struct['max_depth']}, leaf={best_hgb_struct['min_samples_leaf']})...", flush=True)
    rows_hgb_reg = _run_grid(target, "hgb_reg", grid_hgb_reg, lm_tr, folds_full, args.n_jobs)
    rows_by_family["hgb_reg"] = rows_hgb_reg
    all_grid_rows.extend(rows_hgb_reg)

    print(f"  Grid xgb ({len(grid_xgb)} configs)...", flush=True)
    rows_xgb = _run_grid(target, "xgb", grid_xgb, lm_tr, folds_full, args.n_jobs)
    rows_by_family["xgb"] = rows_xgb
    all_grid_rows.extend(rows_xgb)

    pd.DataFrame(all_grid_rows).to_csv(os.path.join(out_target_dir, "grid_results.csv"), index=False)

    # 3. Plateau stability per familia
    stab_rows = []
    for fam in ["logistic", "spline_gam", "tree", "hgb_struct", "hgb_reg", "xgb"]:
        df_f = pd.DataFrame(rows_by_family[fam])
        a6 = df_f["auc_6m"].dropna().to_numpy()
        e6 = df_f["ece_6m"].dropna().to_numpy()
        best_a = float(np.max(a6)) if len(a6) else np.nan
        q75, q25 = np.percentile(a6, [75, 25]) if len(a6) else (np.nan, np.nan)
        stab_rows.append({
            "target": target,
            "family": fam,
            "n_configs": len(df_f),
            "best_auc_6m": best_a,
            "median_auc_6m": float(np.median(a6)) if len(a6) else np.nan,
            "std_auc_6m": float(np.std(a6, ddof=1)) if len(a6) >= 2 else np.nan,
            "iqr_auc_6m": float(q75 - q25) if len(a6) else np.nan,
            "range_auc_6m": float(np.max(a6) - np.min(a6)) if len(a6) else np.nan,
            "pct_within_005": float(100.0 * np.mean(a6 >= best_a - 0.005)) if len(a6) else np.nan,
            "best_ece_6m": float(np.min(e6)) if len(e6) else np.nan,
            "median_ece_6m": float(np.median(e6)) if len(e6) else np.nan,
        })
    pd.DataFrame(stab_rows).to_csv(os.path.join(out_target_dir, "grid_stability.csv"), index=False)

    # Millors hiperparametres per familia
    best_params = {
        "logistic": json.loads(_select_best(rows_by_family["logistic"])["params_json"]),
        "spline_gam": json.loads(_select_best(rows_by_family["spline_gam"])["params_json"]),
        "tree": json.loads(_select_best(rows_by_family["tree"])["params_json"]),
        "hgb": json.loads(_select_best(rows_by_family["hgb_struct"] + rows_by_family["hgb_reg"])["params_json"]),
        "xgb": json.loads(_select_best(rows_by_family["xgb"])["params_json"]),
    }

    # 4. Entrenament final sobre 100% train i avaluacio a test
    Xtr_all, ytr_all = expandeix(lm_tr, FEATS)
    final_models = {}
    pred_te = {}
    test_comp_rows = []
    decile_rows = []

    for fam in ("logistic", "spline_gam", "tree", "hgb", "xgb"):
        m = make_model_from_spec(fam, best_params[fam], FEATS, seed=SEED).fit(Xtr_all, ytr_all)
        final_models[fam] = m
        pr = cif(m, lm_te, FEATS)
        pred_te[fam] = pr
        test_comp_rows.extend(_eval_subset_rows(target, fam, "all", pr, lm_te, json.dumps(best_params[fam], sort_keys=True)))
        for hm in (6, 12):
            decile_rows.extend(_decile_rows(target, fam, "all", hm, pr[:, hm - 1, 1], lm_te))

    # Lizio 2026 AF-PM (nomes si gastro_proc, sobre landmarks amb FVC% recent)
    if target == "gastro_proc":
        lz = (
            lm_te["fvc_pct"].notna() & lm_te["edat"].notna()
            & lm_te["bulbar3"].notna() & (lm_te["dies_fvc"] <= 120)
        ).to_numpy()
        if lz.sum() > 20:
            df_lz = lm_te[lz]
            z = 3.324 + 0.073 * df_lz["edat"] - 0.694 * df_lz["bulbar3"] - 0.032 * df_lz["fvc_pct"]
            p_lz = (1.0 / (1.0 + np.exp(-z))).to_numpy()
            auc_lz, nev_lz = auc_t(p_lz, df_lz, 1, 6)
            br_lz = brier_t(p_lz, df_lz, 1, 6)
            ece_lz, pm_lz, oaj_lz = calib_ece_aj(p_lz, df_lz, 1, 6)
            test_comp_rows.append({
                "target": target, "model": "lizio_afpm", "subset": "amb_FVC", "horizon_m": 6,
                "n": len(df_lz), "n_events": nev_lz, "auc": auc_lz, "brier": br_lz,
                "ece_aj": ece_lz, "pred_mean": pm_lz, "obs_aj": oaj_lz, "best_params": "{}",
            })
            decile_rows.extend(_decile_rows(target, "lizio_afpm", "amb_FVC", 6, p_lz, df_lz))
            for fam in ("logistic", "spline_gam", "tree", "hgb", "xgb"):
                pr_f = pred_te[fam][lz, 5, 1]
                auc_f, _ = auc_t(pr_f, df_lz, 1, 6)
                br_f = brier_t(pr_f, df_lz, 1, 6)
                ece_f, pm_f, _ = calib_ece_aj(pr_f, df_lz, 1, 6)
                test_comp_rows.append({
                    "target": target, "model": fam, "subset": "amb_FVC", "horizon_m": 6,
                    "n": len(df_lz), "n_events": nev_lz, "auc": auc_f, "brier": br_f,
                    "ece_aj": ece_f, "pred_mean": pm_f, "obs_aj": oaj_lz,
                    "best_params": json.dumps(best_params[fam], sort_keys=True),
                })

    pd.DataFrame(test_comp_rows).to_csv(os.path.join(out_target_dir, "test_comparison.csv"), index=False)
    pd.DataFrame(decile_rows).to_csv(os.path.join(out_target_dir, "test_calibration_deciles.csv"), index=False)

    # 5. Parsimony ablation (full, clinical_core, bedside_5) per logistic, spline_gam, hgb
    pars_rows = []
    for fs_name, fcols in FEATURE_SETS.items():
        folds_fs = folds_full if fs_name == "full" else _prepare_cv_folds(lm_tr, fcols)
        Xtr_fs, ytr_fs = (Xtr_all, ytr_all) if fs_name == "full" else expandeix(lm_tr, fcols)
        for fam in ("logistic", "spline_gam", "hgb"):
            cv_res = eval_cv_5fold(
                lambda fam=fam, fcols=fcols: make_model_from_spec(fam, best_params[fam], fcols, seed=SEED),
                lm_tr, fcols, precomputed_folds=folds_fs,
            )
            pars_rows.append({
                "target": target, "model": fam, "feature_set": fs_name,
                "n_features": len(fcols), "eval_split": "train_cv", **cv_res,
            })
            m_fs = make_model_from_spec(fam, best_params[fam], fcols, seed=SEED).fit(Xtr_fs, ytr_fs)
            te_res = eval_predictions_summary(cif(m_fs, lm_te, fcols), lm_te)
            pars_rows.append({
                "target": target, "model": fam, "feature_set": fs_name,
                "n_features": len(fcols), "eval_split": "test",
                **te_res, "fold_std_auc_6m": np.nan, "fold_std_auc_12m": np.nan,
            })
    pd.DataFrame(pars_rows).to_csv(os.path.join(out_target_dir, "parsimony_ablation.csv"), index=False)

    # 6. Multi-seed stability (seeds 0..4) per hgb i xgb a test
    ms_rows = []
    for fam in ("hgb", "xgb"):
        seed_metrics = []
        for s in range(5):
            m_s = make_model_from_spec(fam, best_params[fam], FEATS, seed=s).fit(Xtr_all, ytr_all)
            res_s = eval_predictions_summary(cif(m_s, lm_te, FEATS), lm_te)
            row_s = {
                "target": target, "model": fam, "row_type": "per_seed", "seed": str(s),
                "auc_6m": res_s["auc_6m"], "auc_12m": res_s["auc_12m"],
                "ece_6m": res_s["ece_6m"], "brier_6m": res_s["brier_6m"],
            }
            ms_rows.append(row_s)
            seed_metrics.append(row_s)
        df_ms = pd.DataFrame(seed_metrics)
        for stat_name, fn in [("summary_mean", np.mean), ("summary_std", lambda x: np.std(x, ddof=1))]:
            ms_rows.append({
                "target": target, "model": fam, "row_type": stat_name, "seed": stat_name.replace("summary_", ""),
                "auc_6m": float(fn(df_ms["auc_6m"])),
                "auc_12m": float(fn(df_ms["auc_12m"])),
                "ece_6m": float(fn(df_ms["ece_6m"])),
                "brier_6m": float(fn(df_ms["brier_6m"])),
            })
    pd.DataFrame(ms_rows).to_csv(os.path.join(out_target_dir, "multiseed_stability.csv"), index=False)

    # 7. Interval-censoring sensitivity a test (mid, hi, lo)
    cens_rows = []
    for mode in ("mid", "hi", "lo"):
        lm_te_c = lm_te if mode == "mid" else construeix_landmarks(target, te_data, censor_mode=mode)
        for fam in ("logistic", "spline_gam", "hgb"):
            pr_c = cif(final_models[fam], lm_te_c, FEATS)
            res_c = eval_predictions_summary(pr_c, lm_te_c)
            cens_rows.append({
                "target": target, "model": fam, "censor_mode": mode,
                "n_test": len(lm_te_c), **res_c,
            })
    pd.DataFrame(cens_rows).to_csv(os.path.join(out_target_dir, "censoring_sensitivity.csv"), index=False)

    # 8. Subgroup robustness a test (6m i 12m) per logistic, spline_gam, hgb
    dfs_med = float(lm_te["dfs_inici"].median())
    subgroups = [
        ("inici_bulbar==1", (lm_te["inici_bulbar"] == 1).to_numpy()),
        ("inici_bulbar==0", (lm_te["inici_bulbar"] == 0).to_numpy()),
        ("home==1", (lm_te["home"] == 1).to_numpy()),
        ("home==0", (lm_te["home"] == 0).to_numpy()),
        ("escala_R==1", (lm_te["escala_R"] == 1).to_numpy()),
        ("escala_R==0", (lm_te["escala_R"] == 0).to_numpy()),
        ("fast_progressor==1", (lm_te["dfs_inici"].notna() & (lm_te["dfs_inici"] > dfs_med)).to_numpy()),
        ("fast_progressor==0", (lm_te["dfs_inici"].notna() & (lm_te["dfs_inici"] <= dfs_med)).to_numpy()),
        ("primer_landmark==1", (lm_te["primer_landmark"] == 1).to_numpy()),
        ("primer_landmark==0", (lm_te["primer_landmark"] == 0).to_numpy()),
    ]
    sg_rows = []
    for sg_name, sg_mask in subgroups:
        df_sg = lm_te[sg_mask]
        for fam in ("logistic", "spline_gam", "hgb"):
            pr_sg = pred_te[fam][sg_mask]
            for hm in (6, 12):
                pr_h = pr_sg[:, hm - 1, 1]
                auc_sg, nev_sg = auc_t(pr_h, df_sg, 1, hm)
                br_sg = brier_t(pr_h, df_sg, 1, hm)
                ece_sg, pm_sg, oaj_sg = calib_ece_aj(pr_h, df_sg, 1, hm)
                sg_rows.append({
                    "target": target, "model": fam, "subgroup": sg_name, "horizon_m": hm,
                    "n": len(df_sg), "n_events": nev_sg, "auc": auc_sg,
                    "brier": br_sg, "ece_aj": ece_sg, "pred_mean": pm_sg, "obs_aj": oaj_sg,
                })
    pd.DataFrame(sg_rows).to_csv(os.path.join(out_target_dir, "subgroup_robustness.csv"), index=False)

    # 9. Explainability exports
    # 9a. Logistic standardized coefficients (causa 1 vs causa 0) across 5 folds
    coef_folds = []
    for _, Xtr_f, ytr_f, _ in folds_full:
        m_f = make_model_from_spec("logistic", best_params["logistic"], FEATS, seed=SEED).fit(Xtr_f, ytr_f)
        pre_f = m_f.named_steps["columntransformer"]
        clf_f = m_f.named_steps["logisticregression"]
        cls_f = list(clf_f.classes_)
        i0, i1 = cls_f.index(0), cls_f.index(1)
        beta_f = clf_f.coef_[i1] - clf_f.coef_[i0]
        coef_folds.append(pd.Series(beta_f, index=pre_f.get_feature_names_out()))
    df_coef = pd.concat(coef_folds, axis=1)
    c_mean = df_coef.mean(axis=1)
    c_std = df_coef.std(axis=1, ddof=1)
    se = c_std / np.sqrt(df_coef.notna().sum(axis=1))
    ci_lo = c_mean - 1.96 * se
    ci_hi = c_mean + 1.96 * se
    out_coef = pd.DataFrame({
        "target": target,
        "feature": df_coef.index,
        "coef_mean": c_mean.values,
        "coef_std": c_std.values,
        "ci95_lo": ci_lo.values,
        "ci95_hi": ci_hi.values,
        "odds_ratio": np.exp(c_mean.values),
        "or_ci95_lo": np.exp(ci_lo.values),
        "or_ci95_hi": np.exp(ci_hi.values),
    }).sort_values("coef_mean", key=lambda s: s.abs(), ascending=False)
    out_coef.to_csv(os.path.join(out_target_dir, "logistic_coefficients.csv"), index=False)

    # 9b. Spline partial effects (40 punts q05..q95 per SPLINE_COLS al mes 6)
    med_row = lm_tr[FEATS].median(numeric_only=True)
    sp_eff_rows = []
    best_sp_model = final_models["spline_gam"]
    sp_cls = list(best_sp_model.classes_)
    sp_i0, sp_i1 = sp_cls.index(0), sp_cls.index(1)
    for col in SPLINE_COLS:
        if col not in FEATS:
            continue
        vals = lm_tr[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        q05, q95 = np.quantile(vals, [0.05, 0.95])
        grid = np.linspace(q05, q95, 40)
        df_grid = pd.DataFrame([med_row.to_dict()] * len(grid))
        df_grid[col] = grid
        cif_g = cif(best_sp_model, df_grid, FEATS, max_h=6)[:, 5, 1]
        X_m6 = df_grid[FEATS].copy()
        X_m6["mes"] = 6
        pr_m6 = best_sp_model.predict_proba(X_m6)
        p0 = np.clip(pr_m6[:, sp_i0], 1e-12, 1.0)
        p1 = np.clip(pr_m6[:, sp_i1], 1e-12, 1.0)
        for idx_pt, (v, c6, h6, lo6) in enumerate(zip(grid, cif_g, p1, np.log(p1 / p0))):
            sp_eff_rows.append({
                "target": target, "feature": col, "point_idx": idx_pt,
                "value": float(v), "cif_6m": float(c6),
                "hazard_1_m6": float(h6), "log_odds_1vs0_m6": float(lo6),
            })
    pd.DataFrame(sp_eff_rows).to_csv(os.path.join(out_target_dir, "spline_partial_effects.csv"), index=False)

    # 9c. Tree clinical rules
    dt = final_models["tree"].named_steps["decisiontreeclassifier"]
    rules_txt = export_text(dt, feature_names=FEATS + ["mes"], decimals=3)
    with open(os.path.join(out_target_dir, "tree_rules.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"# target={target} | params={best_params['tree']}\n")
        fh.write(rules_txt)

    # 9d. HGB permutation importance respecte AUC 6m sobre max 3000 landmarks de test
    rng = np.random.RandomState(SEED)
    if len(lm_te) > 3000:
        sub_idx = rng.choice(len(lm_te), size=3000, replace=False)
        lm_sub = lm_te.iloc[sub_idx].reset_index(drop=True)
    else:
        lm_sub = lm_te.reset_index(drop=True)
    best_hgb_model = final_models["hgb"]
    base_pred = cif(best_hgb_model, lm_sub, FEATS, max_h=6)[:, 5, 1]
    base_auc, _ = auc_t(base_pred, lm_sub, 1, 6)
    imp_rows = []
    for col in FEATS:
        drops = []
        lm_perm = lm_sub.copy()
        orig_col = lm_sub[col].to_numpy()
        for _ in range(5):
            lm_perm[col] = orig_col[rng.permutation(len(lm_sub))]
            pr_p = cif(best_hgb_model, lm_perm, FEATS, max_h=6)[:, 5, 1]
            auc_p, _ = auc_t(pr_p, lm_sub, 1, 6)
            drops.append(base_auc - auc_p)
        imp_rows.append({
            "target": target,
            "feature": col,
            "base_auc_6m": base_auc,
            "importance_mean": float(np.nanmean(drops)),
            "importance_std": float(np.nanstd(drops, ddof=1)),
        })
    pd.DataFrame(imp_rows).sort_values("importance_mean", ascending=False).to_csv(
        os.path.join(out_target_dir, "hgb_perm_importance.csv"), index=False
    )

    print(f"[{target}] Benchmark complet desat a {out_target_dir}", flush=True)


if __name__ == "__main__":
    main()
