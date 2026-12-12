"""
clustering.py - Clustering longitudinal de trajectòries de pacients amb ELA.

Construeix perfils basals + pendents de progressió (<= 12 mesos) sense cap
fuita d'etiquetes futures, avalua KMeans vs GaussianMixture per K in [3..7]
amb Bootstrap ARI (80% x 10) i mètriques internes, caracteritza els clústers
clínicament i estima corbes d'incidència acumulada d'Aalen-Johansen (0-24m)
per a gastrostomia, VNI i mortalitat.

Ús:
    python src/clustering.py
    python src/clustering.py --eval-test
    python src/clustering.py --k 4 --eval-test
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

try:
    import seaborn as sns
except ImportError:
    sns = None

warnings.filterwarnings("ignore")

# Permet executar tant `python src/clustering.py` com `python -m src.clustering`
_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from features_pipeline import MES, SEED, _pendent, aalen_johansen_cif, load_split_bundle

CLUSTER_FEATURES: list[str] = [
    "bulbar3_0",
    "motor_0",
    "disp_0",
    "vc_pct_0",
    "vc_L_0",
    "bmi_0",
    "edat",
    "inici_bulbar",
    "mesos_inici_0",
    "pend_bulbar",
    "pend_motor",
    "pend_disp",
    "pend_vc_L",
    "pend_pes_pct",
    "bulbar_ratio_0",
]

ALIGNED_MONTHS: tuple[int, ...] = (0, 3, 6, 9, 12)
TRAJ_METRICS: tuple[str, ...] = ("bulbar3", "motor", "vc_pct", "pes_canvi_pct")
K_CANDIDATES: tuple[int, ...] = (3, 4, 5, 6, 7)
K_AUTO_RANGE: tuple[int, ...] = (3, 4, 5, 6)

PALETTE = [
    "#D62728",  # vermell (més ràpid)
    "#FF7F0E",  # taronja
    "#1F77B4",  # blau
    "#2CA02C",  # verd (més lent)
    "#9467BD",  # lila
    "#8C564B",  # marró
    "#17BECF",  # cian
]


# ------------------------------------------------------------------ Helpers
def _first_valid_near_t0(
    t_arr: np.ndarray,
    val_arr: np.ndarray,
    t0: float,
    max_days: float = 45.0,
) -> float:
    """Retorna la primera mesura vàlida fins a t0 + max_days (sense mirar el futur)."""
    m = (t_arr <= t0 + max_days) & np.isfinite(val_arr)
    if not np.any(m):
        return np.nan
    return float(val_arr[m][0])


def _aligned_value(
    t_arr: np.ndarray,
    val_arr: np.ndarray,
    t0: float,
    target_month: float,
    half_win_months: float = 1.5,
) -> float:
    """Valor observat més proper a `target_month` dins +-half_win_months."""
    dt_m = (t_arr - t0) / MES
    m = (dt_m >= target_month - half_win_months) & (dt_m <= target_month + half_win_months) & np.isfinite(val_arr)
    if not np.any(m):
        return np.nan
    idx = int(np.argmin(np.abs(dt_m[m] - target_month)))
    return float(val_arr[m][idx])


def _traj_col(metric: str, month: int) -> str:
    return f"_traj_{metric}_m{month}"


# ------------------------------------------------------------------ 1. Perfils per pacient
def build_patient_trajectories(bundle: dict) -> pd.DataFrame:
    """
    Construeix perfils basals + pendents (<= 12 mesos) i trajectòries alineades
    a [0, 3, 6, 9, 12] mesos per a pacients amb >= 2 visites ALSFRS i >= 30 dies.
    No consulta cap etiqueta futura (`gastro_proc`, `vni_proc`, `mort`).
    """
    pac: pd.DataFrame = bundle["pac"]
    fr_map: dict[int, pd.DataFrame] = bundle["fr_map"]
    vcg_map: dict[int, dict[str, np.ndarray]] = bundle["vcg_map"]
    vsg_map: dict[int, dict[str, np.ndarray]] = bundle["vsg_map"]

    rows: list[dict] = []
    for sid, g in fr_map.items():
        if sid not in pac.index or len(g) < 2:
            continue

        tt = g["t"].to_numpy(dtype=float)
        if not (np.isfinite(tt[0]) and np.isfinite(tt[-1])) or (tt[-1] - tt[0]) < 30.0:
            continue

        r = pac.loc[sid]
        t0 = float(r["t0"]) if pd.notna(r["t0"]) else float(tt[0])
        cutoff_12m = t0 + 12.0 * MES

        bulbar_arr = g["bulbar3"].to_numpy(dtype=float)
        motor_arr = g["motor"].to_numpy(dtype=float)
        disp_arr = g["disp"].to_numpy(dtype=float)

        bulbar3_0 = float(bulbar_arr[0]) if np.isfinite(bulbar_arr[0]) else np.nan
        motor_0 = float(motor_arr[0]) if np.isfinite(motor_arr[0]) else np.nan
        disp_0 = float(disp_arr[0]) if np.isfinite(disp_arr[0]) else np.nan

        bulbar_ratio_0 = (
            bulbar3_0 / (bulbar3_0 + motor_0 + 1e-6)
            if np.isfinite(bulbar3_0) and np.isfinite(motor_0)
            else np.nan
        )

        edat = float(r["edat"]) if pd.notna(r["edat"]) else np.nan
        inici_bulbar = float(r["inici_bulbar"]) if pd.notna(r["inici_bulbar"]) else np.nan
        onset_delta = float(r["onset_delta"]) if pd.notna(r["onset_delta"]) else np.nan
        mesos_inici_0 = (t0 - onset_delta) / MES if np.isfinite(onset_delta) else np.nan

        pend_bulbar = _pendent(tt, bulbar_arr, cutoff_12m, minim=30.0)
        pend_motor = _pendent(tt, motor_arr, cutoff_12m, minim=30.0)
        pend_disp = _pendent(tt, disp_arr, cutoff_12m, minim=30.0)

        # VC unificat (FVC/SVC)
        vc_pct_0 = vc_L_0 = pend_vc_L = np.nan
        vcg = vcg_map.get(sid)
        if vcg is not None:
            vt = vcg["t"]
            vl = vcg["L"]
            vp = vcg["pct"]
            vc_pct_0 = _first_valid_near_t0(vt, vp, t0)
            vc_L_0 = _first_valid_near_t0(vt, vl, t0)
            pend_vc_L = _pendent(vt, vl, cutoff_12m, minim=30.0)

        # Pes i BMI
        bmi_0 = pend_pes_pct = np.nan
        vsg = vsg_map.get(sid)
        wt_arr = kg_arr = pes_pct_arr = None
        if vsg is not None:
            wt_arr = vsg["t"]
            kg_arr = vsg["kg"]
            bmi_0 = _first_valid_near_t0(wt_arr, vsg["bmi"], t0)

            m_12m = (wt_arr <= cutoff_12m) & np.isfinite(kg_arr)
            if np.any(m_12m):
                k0_12m = float(kg_arr[m_12m][0])
                if k0_12m > 0:
                    pend_pes_pct = _pendent(wt_arr, 100.0 * kg_arr / k0_12m, cutoff_12m, minim=30.0)

            k0_base = _first_valid_near_t0(wt_arr, kg_arr, t0)
            if np.isfinite(k0_base) and k0_base > 0:
                pes_pct_arr = 100.0 * (kg_arr - k0_base) / k0_base

        row: dict = {
            "subject_id": int(sid),
            "t0": t0,
            "bulbar3_0": bulbar3_0,
            "motor_0": motor_0,
            "disp_0": disp_0,
            "vc_pct_0": vc_pct_0,
            "vc_L_0": vc_L_0,
            "bmi_0": bmi_0,
            "edat": edat,
            "inici_bulbar": inici_bulbar,
            "mesos_inici_0": mesos_inici_0,
            "pend_bulbar": pend_bulbar,
            "pend_motor": pend_motor,
            "pend_disp": pend_disp,
            "pend_vc_L": pend_vc_L,
            "pend_pes_pct": pend_pes_pct,
            "bulbar_ratio_0": bulbar_ratio_0,
        }

        # Trajectòries alineades als punts [0, 3, 6, 9, 12] mesos (+-1.5m)
        for m in ALIGNED_MONTHS:
            row[_traj_col("bulbar3", m)] = _aligned_value(tt, bulbar_arr, t0, float(m))
            row[_traj_col("motor", m)] = _aligned_value(tt, motor_arr, t0, float(m))
            row[_traj_col("vc_pct", m)] = (
                _aligned_value(vcg["t"], vcg["pct"], t0, float(m)) if vcg is not None else np.nan
            )
            row[_traj_col("pes_canvi_pct", m)] = (
                _aligned_value(wt_arr, pes_pct_arr, t0, float(m))
                if (wt_arr is not None and pes_pct_arr is not None)
                else np.nan
            )

        rows.append(row)

    df = pd.DataFrame(rows)
    if len(df):
        df[CLUSTER_FEATURES] = df[CLUSTER_FEATURES].replace([np.inf, -np.inf], np.nan)
    return df


# ------------------------------------------------------------------ 2. Resolució d'outcomes (post-clustering)
def _resolve_outcome_times(
    r: pd.Series,
    ev_name: str,
    t0: float,
    t_ae: float,
    apply_ae: bool,
) -> tuple[bool, float, float]:
    """
    Retorna (aj_valid, T_ev_days, T_order_days).
    `aj_valid` és True si el pacient està en risc a t0 (estat in {'esdeveniment', 'cap'}
    i cap AE previ a t0). `T_order_days` inclou incidents i prevalents per a l'ordre VNI/Gastro.
    """
    estat = r.get(f"{ev_name}_estat", np.nan)
    t_ult_als = float(r["t_ult_alsfrs"]) if pd.notna(r["t_ult_alsfrs"]) else t0

    if estat == "prevalent":
        t_ord = float(t_ae) if (apply_ae and np.isfinite(t_ae)) else t0
        return False, np.nan, t_ord

    if estat not in ("esdeveniment", "cap"):
        return False, np.nan, np.nan

    if estat == "esdeveniment":
        tlo = float(r[f"{ev_name}_tlo"])
        thi = float(r[f"{ev_name}_thi"])
        t_ev = 0.5 * (tlo + thi)
    else:
        t_ev = np.nan

    if apply_ae and np.isfinite(t_ae):
        if t_ae <= t0:
            return False, np.nan, float(t_ae)
        if estat == "cap" and t_ae <= t_ult_als:
            t_ev = float(t_ae)
        elif estat == "esdeveniment" and t_ae < float(r[f"{ev_name}_thi"]):
            t_ev = float(t_ae)

    return True, t_ev, t_ev


def extract_patient_outcomes(bundle: dict, df_patients: pd.DataFrame) -> pd.DataFrame:
    """Extreu desenllaços per als pacients ja seleccionats (mai usat com a predictor)."""
    pac: pd.DataFrame = bundle["pac"]
    t_ae_gastro: dict = bundle["t_ae_gastro"]

    records: list[dict] = []
    for sid, t0 in zip(df_patients["subject_id"], df_patients["t0"]):
        r = pac.loc[sid]
        td = float(r["Td"]) if pd.notna(r["Td"]) else np.nan
        t_ult_als = float(r["t_ult_alsfrs"]) if pd.notna(r["t_ult_alsfrs"]) else float(t0)

        g_valid, t_g, t_g_ord = _resolve_outcome_times(
            r, "gastro_proc", float(t0), float(t_ae_gastro.get(sid, np.nan)), apply_ae=True
        )
        v_valid, t_v, t_v_ord = _resolve_outcome_times(
            r, "vni_proc", float(t0), np.nan, apply_ae=False
        )

        def _competing_pair(valid: bool, t_ev: float, tult_col: str) -> tuple[float, int]:
            if not valid:
                return np.nan, -1
            if np.isfinite(t_ev) and (not np.isfinite(td) or t_ev <= td):
                return max(t_ev - t0, 1.0) / MES, 1
            if np.isfinite(td):
                return max(td - t0, 1.0) / MES, 2
            t_ult = float(r[tult_col]) if pd.notna(r.get(tult_col, np.nan)) else t_ult_als
            return max(t_ult - t0, 1.0) / MES, 0

        g_T, g_st = _competing_pair(g_valid, t_g, "gastro_proc_tult")
        v_T, v_st = _competing_pair(v_valid, t_v, "vni_proc_tult")

        if bool(r["mort"]) and np.isfinite(td):
            m_T, m_st = max(td - t0, 1.0) / MES, 1
        else:
            m_T, m_st = max(t_ult_als - t0, 1.0) / MES, 0

        has_g = np.isfinite(t_g_ord)
        has_v = np.isfinite(t_v_ord)
        if not (has_g or has_v):
            order_gv = "cap"
        elif has_v and (not has_g or t_v_ord < t_g_ord):
            order_gv = "vni_primer"
        elif has_g and (not has_v or t_g_ord < t_v_ord):
            order_gv = "gastro_primer"
        else:
            order_gv = "simultani"

        records.append(
            {
                "subject_id": int(sid),
                "gastro_T": g_T,
                "gastro_status": g_st,
                "vni_T": v_T,
                "vni_status": v_st,
                "mort_T": m_T,
                "mort_status": m_st,
                "order_gv": order_gv,
            }
        )

    return pd.DataFrame(records)


# ------------------------------------------------------------------ 3. Selecció de K i Estabilitat
def _fit_cluster_model(algo: str, k: int, X: np.ndarray, seed: int = SEED):
    if algo == "KMeans":
        model = KMeans(n_clusters=k, n_init=30, random_state=seed)
        labels = model.fit_predict(X)
    elif algo == "GMM":
        model = GaussianMixture(n_components=k, covariance_type="diag", n_init=10, random_state=seed)
        labels = model.fit_predict(X)
    else:
        raise ValueError(f"Algorisme desconegut: {algo}")
    return model, labels


def evaluate_k_selection(
    X_scaled: np.ndarray,
    k_values: tuple[int, ...] = K_CANDIDATES,
    n_boot: int = 10,
    boot_frac: float = 0.80,
) -> tuple[pd.DataFrame, dict[tuple[str, int], tuple[object, np.ndarray]]]:
    """Avalua KMeans i GMM en K in k_values amb mètriques internes + Bootstrap ARI."""
    n = X_scaled.shape[0]
    n_sub = int(round(boot_frac * n))
    rng = np.random.default_rng(SEED)
    sub_indices = [rng.choice(n, size=n_sub, replace=False) for _ in range(n_boot)]

    rows: list[dict] = []
    fitted: dict[tuple[str, int], tuple[object, np.ndarray]] = {}

    for k in k_values:
        for algo in ("KMeans", "GMM"):
            model, labels_full = _fit_cluster_model(algo, k, X_scaled, seed=SEED)
            fitted[(algo, k)] = (model, labels_full)

            sil = float(silhouette_score(X_scaled, labels_full))
            ch = float(calinski_harabasz_score(X_scaled, labels_full))
            db = float(davies_bouldin_score(X_scaled, labels_full))

            aris = []
            for b_i, idx in enumerate(sub_indices):
                _, sub_labels = _fit_cluster_model(algo, k, X_scaled[idx], seed=SEED + 1 + b_i)
                aris.append(adjusted_rand_score(labels_full[idx], sub_labels))

            rows.append(
                {
                    "k": int(k),
                    "model": algo,
                    "silhouette": sil,
                    "calinski_harabasz": ch,
                    "davies_bouldin": db,
                    "bootstrap_ari_mean": float(np.mean(aris)),
                    "bootstrap_ari_std": float(np.std(aris)),
                }
            )

    metrics_df = pd.DataFrame(rows)

    # Normalització min-max dins K_AUTO_RANGE per combinar Silhouette + Bootstrap ARI
    auto_mask = metrics_df["k"].isin(K_AUTO_RANGE)
    sil_sub = metrics_df.loc[auto_mask, "silhouette"]
    ari_sub = metrics_df.loc[auto_mask, "bootstrap_ari_mean"]

    def _norm(s: pd.Series, ref: pd.Series) -> pd.Series:
        lo, hi = float(ref.min()), float(ref.max())
        return (s - lo) / (hi - lo + 1e-12)

    metrics_df["combined_score"] = 0.5 * _norm(metrics_df["silhouette"], sil_sub) + 0.5 * _norm(
        metrics_df["bootstrap_ari_mean"], ari_sub
    )
    return metrics_df, fitted


def select_best_model(metrics_df: pd.DataFrame, k_override: int | None) -> tuple[str, int]:
    """Selecciona (model, K): si k_override és None, millor combinat dins {3,4,5,6}."""
    if k_override is not None:
        sub = metrics_df[metrics_df["k"] == k_override]
        if sub.empty:
            raise ValueError(f"--k={k_override} fora del rang avaluat {K_CANDIDATES}")
    else:
        sub = metrics_df[metrics_df["k"].isin(K_AUTO_RANGE)]
    best = sub.sort_values("combined_score", ascending=False).iloc[0]
    return str(best["model"]), int(best["k"])


# ------------------------------------------------------------------ 4. Ordenació i noms clínics
def order_and_name_clusters(
    df_traj: pd.DataFrame,
    raw_labels: np.ndarray,
) -> tuple[np.ndarray, dict[int, int], dict[int, str]]:
    """
    Ordena els clústers de major a menor velocitat de deteriorament bulbar/global
    i assigna noms clínics descriptius únics basats en les seves medianes.
    """
    tmp = df_traj[CLUSTER_FEATURES].copy()
    tmp["_raw"] = raw_labels
    meds = tmp.groupby("_raw").median(numeric_only=True)
    cohort_med = df_traj[CLUSTER_FEATURES].median(numeric_only=True)
    cohort_std = df_traj[CLUSTER_FEATURES].std(numeric_only=True).replace(0.0, 1.0)

    # Puntuació de gravetat/velocitat de deteriorament (pendents més negatives = més ràpid)
    speed_score: dict[int, float] = {}
    for raw_id, row in meds.iterrows():
        s_bulbar = -(row["pend_bulbar"] - cohort_med["pend_bulbar"]) / cohort_std["pend_bulbar"]
        s_motor = -(row["pend_motor"] - cohort_med["pend_motor"]) / cohort_std["pend_motor"]
        s_vc = -(row["pend_vc_L"] - cohort_med["pend_vc_L"]) / cohort_std["pend_vc_L"]
        # Prioritza velocitat bulbar i deteriorament global
        speed_score[int(raw_id)] = float(1.25 * s_bulbar + 1.0 * s_motor + 0.75 * s_vc)

    ordered_raw = sorted(speed_score.keys(), key=lambda c: speed_score[c], reverse=True)
    raw_to_ord = {raw_id: idx for idx, raw_id in enumerate(ordered_raw)}

    # Assignació de noms clínics descriptius únics
    n_k = len(ordered_raw)
    used_names: set[str] = set()
    ord_to_name: dict[int, str] = {}

    for ord_id, raw_id in enumerate(ordered_raw):
        row = meds.loc[raw_id]
        z_pb = (row["pend_bulbar"] - cohort_med["pend_bulbar"]) / cohort_std["pend_bulbar"]
        z_pm = (row["pend_motor"] - cohort_med["pend_motor"]) / cohort_std["pend_motor"]
        z_pv = (row["pend_vc_L"] - cohort_med["pend_vc_L"]) / cohort_std["pend_vc_L"]
        z_pd = (row["pend_disp"] - cohort_med["pend_disp"]) / cohort_std["pend_disp"]
        z_br = (row["bulbar_ratio_0"] - cohort_med["bulbar_ratio_0"]) / cohort_std["bulbar_ratio_0"]
        pct_ib = float(df_traj.loc[raw_labels == raw_id, "inici_bulbar"].mean())

        if ord_id == n_k - 1:
            candidates = ["Progressor lent", "Espinal lent", "Estable / Lent"]
        elif (pct_ib >= 0.45 or z_br > 0.35) and z_pb <= min(z_pm, z_pv) + 0.25:
            candidates = ["Bulbar ràpid", "Bulbar predominant", "Bulbar moderat"]
        elif min(z_pv, z_pd) < -0.25 and min(z_pv, z_pd) <= z_pb:
            candidates = ["Respiratori / Ràpid global", "Respiratori predominant", "Ràpid global"]
        elif ord_id == 0:
            candidates = ["Ràpid global", "Bulbar / Ràpid global", "Respiratori / Ràpid global"]
        elif z_br < -0.15 and z_pm <= 0.1:
            candidates = ["Espinal moderat", "Motor predominant", "Progressor intermedi"]
        else:
            candidates = ["Progressor intermedi", "Mixt moderat", "Espinal moderat"]

        chosen = next((c for c in candidates if c not in used_names), f"Fenotip {ord_id + 1}")
        used_names.add(chosen)
        ord_to_name[ord_id] = chosen

    ordered_labels = np.array([raw_to_ord[int(r)] for r in raw_labels], dtype=int)
    return ordered_labels, raw_to_ord, ord_to_name


# ------------------------------------------------------------------ 5. Taules resum i corbes AJ
def compute_cluster_tables(
    df_traj: pd.DataFrame,
    df_out: pd.DataFrame,
    labels: np.ndarray,
    cluster_names: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Genera `cluster_profiles`, `cluster_trajectories_0_12m` i `cluster_aj_curves`."""
    n_total = len(df_traj)
    k_vals = sorted(cluster_names.keys())

    # 1) Profiles + AJ 12m + ordre VNI/Gastro
    prof_rows: list[dict] = []
    aj_rows: list[dict] = []
    traj_rows: list[dict] = []

    for cid in k_vals:
        mask = labels == cid
        sub_t = df_traj.loc[mask]
        sub_o = df_out.loc[mask]
        cname = cluster_names[cid]

        # AJ curves 0..24m
        g_m = sub_o["gastro_status"].to_numpy() >= 0
        v_m = sub_o["vni_status"].to_numpy() >= 0

        g_12 = np.nan
        v_12 = np.nan
        m_12 = np.nan
        for mes in range(0, 25):
            cif_g = (
                aalen_johansen_cif(
                    sub_o.loc[g_m, "gastro_T"], sub_o.loc[g_m, "gastro_status"], 1, float(mes)
                )
                if np.any(g_m)
                else np.nan
            )
            cif_v = (
                aalen_johansen_cif(
                    sub_o.loc[v_m, "vni_T"], sub_o.loc[v_m, "vni_status"], 1, float(mes)
                )
                if np.any(v_m)
                else np.nan
            )
            cif_m = aalen_johansen_cif(sub_o["mort_T"], sub_o["mort_status"], 1, float(mes))
            if mes == 12:
                g_12, v_12, m_12 = cif_g, cif_v, cif_m
            aj_rows.append(
                {
                    "cluster_id": cid,
                    "cluster_name": cname,
                    "mes": mes,
                    "cif_gastro": cif_g,
                    "cif_vni": cif_v,
                    "cif_mort": cif_m,
                }
            )

        # Ordre VNI vs Gastro entre qui té almenys un dels dos
        has_any = sub_o["order_gv"] != "cap"
        n_any = int(has_any.sum())
        if n_any > 0:
            prop_vni_1 = float((sub_o.loc[has_any, "order_gv"] == "vni_primer").mean())
            prop_gas_1 = float((sub_o.loc[has_any, "order_gv"] == "gastro_primer").mean())
            prop_sim = float((sub_o.loc[has_any, "order_gv"] == "simultani").mean())
        else:
            prop_vni_1 = prop_gas_1 = prop_sim = np.nan

        p_row: dict = {
            "cluster_id": cid,
            "cluster_name": cname,
            "n_pacients": int(mask.sum()),
            "pct_pacients": 100.0 * float(mask.sum()) / max(n_total, 1),
        }
        for feat in CLUSTER_FEATURES:
            if feat == "inici_bulbar":
                p_row["pct_inici_bulbar"] = 100.0 * float(sub_t[feat].mean())
            else:
                p_row[f"med_{feat}"] = float(sub_t[feat].median())

        p_row.update(
            {
                "gastro_12m_aj_pct": 100.0 * g_12 if np.isfinite(g_12) else np.nan,
                "vni_12m_aj_pct": 100.0 * v_12 if np.isfinite(v_12) else np.nan,
                "mort_12m_aj_pct": 100.0 * m_12 if np.isfinite(m_12) else np.nan,
                "n_amb_gastro_o_vni": n_any,
                "prop_vni_abans_gastro": prop_vni_1,
                "prop_gastro_abans_vni": prop_gas_1,
                "prop_simultani": prop_sim,
            }
        )
        prof_rows.append(p_row)

        # 2) Trajectòries alineades 0..12m
        for metric in TRAJ_METRICS:
            for m in ALIGNED_MONTHS:
                vals = sub_t[_traj_col(metric, m)].dropna().to_numpy(dtype=float)
                n_obs = len(vals)
                if n_obs >= 2:
                    mu = float(np.mean(vals))
                    sd = float(np.std(vals, ddof=1))
                    se = 1.96 * sd / np.sqrt(n_obs)
                    lo, hi = mu - se, mu + se
                elif n_obs == 1:
                    mu = float(vals[0])
                    sd = 0.0
                    lo = hi = mu
                else:
                    mu = sd = lo = hi = np.nan
                traj_rows.append(
                    {
                        "cluster_id": cid,
                        "cluster_name": cname,
                        "metrica": metric,
                        "mes": m,
                        "n": n_obs,
                        "mean": mu,
                        "sd": sd,
                        "ic95_lo": lo,
                        "ic95_hi": hi,
                    }
                )

    return pd.DataFrame(prof_rows), pd.DataFrame(traj_rows), pd.DataFrame(aj_rows)


# ------------------------------------------------------------------ 6. Gràfics (dpi=200)
def _setup_style() -> None:
    if sns is not None:
        sns.set_theme(style="whitegrid", context="notebook")
    else:
        plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")


def plot_cluster_selection(metrics_df: pd.DataFrame, best_k: int, out_path: str) -> None:
    _setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=200)

    specs = [
        ("silhouette", "Silhouette Score", axes[0]),
        ("bootstrap_ari_mean", "Bootstrap ARI (80% × 10)", axes[1]),
    ]
    colors = {"KMeans": "#1F77B4", "GMM": "#D62728"}
    markers = {"KMeans": "o", "GMM": "s"}

    for col, title, ax in specs:
        for algo in ("KMeans", "GMM"):
            sub = metrics_df[metrics_df["model"] == algo].sort_values("k")
            ax.plot(
                sub["k"],
                sub[col],
                marker=markers[algo],
                color=colors[algo],
                linewidth=2.0,
                label=algo,
            )
            if col == "bootstrap_ari_mean":
                ax.fill_between(
                    sub["k"],
                    sub[col] - sub["bootstrap_ari_std"],
                    sub[col] + sub["bootstrap_ari_std"],
                    color=colors[algo],
                    alpha=0.14,
                )
        ax.axvline(best_k, color="#2CA02C", linestyle="--", linewidth=1.6, label=f"K seleccionat = {best_k}")
        ax.set_xticks(list(K_CANDIDATES))
        ax.set_xlabel("Nombre de clústers (K)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.legend(frameon=True, fontsize=8.5)
        ax.grid(True, alpha=0.35)

    fig.suptitle("Selecció de K i Estabilitat Bootstrap (train)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_trajectories(
    traj_df: pd.DataFrame,
    cluster_names: dict[int, str],
    out_path: str,
) -> None:
    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.2), dpi=200, sharex=True)
    panels = [
        ("bulbar3", "ALSFRS-R Bulbar (0–12)", axes[0, 0]),
        ("motor", "ALSFRS-R Motor (0–20)", axes[0, 1]),
        ("vc_pct", "Capacitat Vital (% predita)", axes[1, 0]),
        ("pes_canvi_pct", "Canvi de pes (% respecte t0)", axes[1, 1]),
    ]

    for metric, title, ax in panels:
        sub_m = traj_df[traj_df["metrica"] == metric]
        for cid, cname in cluster_names.items():
            sub_c = sub_m[sub_m["cluster_id"] == cid].sort_values("mes")
            col = PALETTE[cid % len(PALETTE)]
            ax.plot(sub_c["mes"], sub_c["mean"], marker="o", color=col, linewidth=2.0, label=f"C{cid}: {cname}")
            ax.fill_between(sub_c["mes"], sub_c["ic95_lo"], sub_c["ic95_hi"], color=col, alpha=0.16)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(list(ALIGNED_MONTHS))
        ax.set_ylabel("Mitjana ± IC95%")
        ax.grid(True, alpha=0.35)
        if metric == "pes_canvi_pct":
            ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)

    axes[1, 0].set_xlabel("Mesos des de la primera visita (t0)")
    axes[1, 1].set_xlabel("Mesos des de la primera visita (t0)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=min(len(cluster_names), 4), frameon=True)
    fig.suptitle("Trajectòries longitudinals 0–12 mesos per clúster", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_outcomes_aj(
    aj_df: pd.DataFrame,
    cluster_names: dict[int, str],
    out_path: str,
) -> None:
    _setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=200, sharey=True)
    panels = [
        ("cif_gastro", "Gastrostomia (AJ)"),
        ("cif_vni", "Ventilació No Invasiva (AJ)"),
        ("cif_mort", "Mortalitat (AJ)"),
    ]

    for (col_name, title), ax in zip(panels, axes):
        for cid, cname in cluster_names.items():
            sub_c = aj_df[aj_df["cluster_id"] == cid].sort_values("mes")
            col = PALETTE[cid % len(PALETTE)]
            ax.step(
                sub_c["mes"],
                100.0 * sub_c[col_name],
                where="post",
                color=col,
                linewidth=2.1,
                label=f"C{cid}: {cname}",
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Mesos des de t0")
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 6))
        ax.grid(True, alpha=0.35)

    axes[0].set_ylabel("Incidència acumulada (%)")
    axes[0].set_ylim(0, 100)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=min(len(cluster_names), 4), frameon=True)
    fig.suptitle("Desenllaços clínics Aalen–Johansen (0–24 mesos) per clúster", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_pca_and_order(
    X_pca: np.ndarray,
    pca: PCA,
    labels: np.ndarray,
    prof_df: pd.DataFrame,
    cluster_names: dict[int, str],
    out_path: str,
) -> None:
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200)

    # Esquerra: PCA 2D
    for cid, cname in cluster_names.items():
        m = labels == cid
        col = PALETTE[cid % len(PALETTE)]
        ax1.scatter(
            X_pca[m, 0],
            X_pca[m, 1],
            s=10,
            alpha=0.35,
            color=col,
            edgecolors="none",
            label=f"C{cid}: {cname} (n={int(m.sum())})",
        )
        cx, cy = float(np.mean(X_pca[m, 0])), float(np.mean(X_pca[m, 1]))
        ax1.scatter([cx], [cy], s=140, color=col, edgecolors="black", linewidth=1.4, marker="X", zorder=5)

    evr = 100.0 * pca.explained_variance_ratio_
    ax1.set_xlabel(f"PC1 ({evr[0]:.1f}% variància)")
    ax1.set_ylabel(f"PC2 ({evr[1]:.1f}% variància)")
    ax1.set_title("Projecció PCA 2D dels fenotips longitudinals", fontweight="bold")
    ax1.legend(frameon=True, fontsize=8.0, loc="best")
    ax1.grid(True, alpha=0.35)

    # Dreta: Barres apilades Gastrostomia primer vs VNI primer
    sub = prof_df.sort_values("cluster_id")
    x = np.arange(len(sub))
    gas_pct = 100.0 * sub["prop_gastro_abans_vni"].fillna(0.0).to_numpy()
    sim_pct = 100.0 * sub["prop_simultani"].fillna(0.0).to_numpy()
    vni_pct = 100.0 * sub["prop_vni_abans_gastro"].fillna(0.0).to_numpy()

    ax2.bar(x, gas_pct, color="#D62728", alpha=0.85, label="Gastrostomia primer")
    if np.any(sim_pct > 0):
        ax2.bar(x, sim_pct, bottom=gas_pct, color="#B0B0B0", alpha=0.85, label="Simultani")
    ax2.bar(x, vni_pct, bottom=gas_pct + sim_pct, color="#1F77B4", alpha=0.85, label="VNI primer")

    for xi, gp, sp, vp in zip(x, gas_pct, sim_pct, vni_pct):
        if gp >= 8:
            ax2.text(xi, gp / 2, f"{gp:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        if vp >= 8:
            ax2.text(xi, gp + sp + vp / 2, f"{vp:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"C{int(r.cluster_id)}\n{r.cluster_name}" for r in sub.itertuples()], fontsize=8.5)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Proporció entre pacients amb >= 1 esdeveniment (%)")
    ax2.set_title("Ordre clínic: Gastrostomia primer vs VNI primer", fontweight="bold")
    ax2.legend(frameon=True, fontsize=8.5, loc="upper right")
    ax2.grid(True, axis="y", alpha=0.35)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ 7. Main pipeline
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Clustering longitudinal de trajectòries ELA.")
    ap.add_argument("--data-proc", default="data_proc", help="Directori base amb train/ i test/ (defecte: data_proc)")
    ap.add_argument("--out-dir", default="results/clustering", help="Directori de sortida (defecte: results/clustering)")
    ap.add_argument("--k", type=int, default=None, help="Nombre fix de clústers K (defecte: selecció automàtica dins {3,4,5,6})")
    ap.add_argument("--eval-test", action="store_true", help="Projecta data_proc/test als clústers apresos a train")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    train_dir = os.path.join(args.data_proc, "train")
    print(f"[1/6] Carregant train des de {train_dir}...")
    train_bundle = load_split_bundle(train_dir)
    df_train_traj = build_patient_trajectories(train_bundle)
    print(f"      Pacients elegibles (>=2 visites ALSFRS i >=30d): {len(df_train_traj)}")

    # Preprocessat directe estandarditzat (sense fuita) + PCA 2D per visualització
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(df_train_traj[CLUSTER_FEATURES])
    X_train_scaled = scaler.fit_transform(X_train_imp)

    pca = PCA(n_components=2, random_state=SEED)
    X_train_pca = pca.fit_transform(X_train_scaled)

    print("[2/6] Avaluant K in [3..7] (KMeans vs GMM + Bootstrap ARI 80% x 10)...")
    metrics_df, fitted_models = evaluate_k_selection(X_train_scaled)
    best_algo, best_k = select_best_model(metrics_df, args.k)
    metrics_df["selected"] = (metrics_df["model"] == best_algo) & (metrics_df["k"] == best_k)
    metrics_df.to_csv(out_dir / "cluster_selection_metrics.csv", index=False)
    print(f"      Model seleccionat: {best_algo} amb K={best_k}")

    best_model, raw_labels_train = fitted_models[(best_algo, best_k)]
    labels_train, raw_to_ord, cluster_names = order_and_name_clusters(df_train_traj, raw_labels_train)

    print("[3/6] Caracteritzant clústers i corbes Aalen-Johansen (train)...")
    df_train_out = extract_patient_outcomes(train_bundle, df_train_traj)
    prof_df, traj_df, aj_df = compute_cluster_tables(df_train_traj, df_train_out, labels_train, cluster_names)

    prof_df.to_csv(out_dir / "cluster_profiles.csv", index=False)
    traj_df.to_csv(out_dir / "cluster_trajectories_0_12m.csv", index=False)
    aj_df.to_csv(out_dir / "cluster_aj_curves.csv", index=False)

    print("[4/6] Generant 4 gràfics (dpi=200)...")
    plot_cluster_selection(metrics_df, best_k, str(plots_dir / "fig_cluster_selection.png"))
    plot_cluster_trajectories(traj_df, cluster_names, str(plots_dir / "fig_cluster_trajectories.png"))
    plot_cluster_outcomes_aj(aj_df, cluster_names, str(plots_dir / "fig_cluster_outcomes_aj.png"))
    plot_cluster_pca_and_order(
        X_train_pca, pca, labels_train, prof_df, cluster_names, str(plots_dir / "fig_cluster_pca_and_order.png")
    )

    if args.eval_test:
        test_dir = os.path.join(args.data_proc, "test")
        print(f"[5/6] Projectant test des de {test_dir} als clústers de train (sense re-ajustar)...")
        test_bundle = load_split_bundle(test_dir)
        df_test_traj = build_patient_trajectories(test_bundle)
        X_test_scaled = scaler.transform(imputer.transform(df_test_traj[CLUSTER_FEATURES]))
        raw_labels_test = best_model.predict(X_test_scaled)
        labels_test = np.array([raw_to_ord[int(r)] for r in raw_labels_test], dtype=int)

        df_test_out = extract_patient_outcomes(test_bundle, df_test_traj)
        prof_test_df, _, _ = compute_cluster_tables(df_test_traj, df_test_out, labels_test, cluster_names)
        prof_test_df.to_csv(out_dir / "cluster_profiles_test.csv", index=False)
        print(f"      Test projectat ({len(df_test_traj)} pacients) -> cluster_profiles_test.csv")
    else:
        print("[5/6] --eval-test no activat; test no avaluat.")

    print(f"[6/6] Fet! Resultats desats a {out_dir}")


if __name__ == "__main__":
    main()
