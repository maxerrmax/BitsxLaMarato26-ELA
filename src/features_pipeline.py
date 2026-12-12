"""
features_pipeline.py - Nucli unic de neteja, landmarking, features i metriques en temps discret.

Usat pels experiments de Menjar, Respirar, Model Conjunt i el pipeline final a src/.
Nomes depen de stdlib + numpy, pandas i scikit-learn (sense lifelines).
"""
from __future__ import annotations

import os
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# ------------------------------------------------------------------ Constants
MES = 30.44
H = 12
SEP_LANDMARK = 60
MAX_LANDMARK = 24
SEED = 42

ITEMS_X = [
    "Q1_Speech",
    "Q2_Salivation",
    "Q3_Swallowing",
    "Q4_Handwriting",
    "Q6_Dressing_and_Hygiene",
    "Q7_Turning_in_Bed",
    "Q8_Walking",
    "Q9_Climbing_Stairs",
    "disp",
    "R_2_Orthopnea",
]

FEATS_BASE = ITEMS_X + [
    "bulbar3",
    "motor",
    "pend_bulbar",
    "pend_motor",
    "pend_Q3",
    "pend_disp",
    "edat",
    "home",
    "inici_bulbar",
    "mesos_inici",
    "retard_diag",
    "dfs_inici",
    "branca_activa",
    "riluzole",
    "fvc_L",
    "fvc_pct",
    "fvc_rel",
    "pend_fvc_L",
    "dies_fvc",
    "pes_kg",
    "pes_canvi_pct",
    "pend_pes_pct",
    "escala_R",
    "mesos_estudi",
    "n_visites",
]

FEATS_SVC = [
    "vc_L",
    "vc_pct",
    "vc_rel",
    "pend_vc_L",
    "dies_vc",
    "es_svc",
]

FEATS_VITALS = [
    "bmi",
    "bmi_canvi_pct",
    "resp_rate",
    "pend_resp_rate",
    "pulse",
]

FEATS_LABS = [
    "creatinine",
    "pend_creatinine",
    "albumin",
    "bicarbonate",
    "pend_bicarbonate",
    "chloride",
    "hemoglobin",
    "bicarb_chlor_ratio",
]

FEATS_TEMPORAL = [
    "pend_bulbar_90d",
    "pend_motor_90d",
    "pend_vc_90d",
    "accel_bulbar",
    "accel_motor",
    "bulbar_ratio",
    "el_escorial_def",
]

FEATURE_SETS: dict[str, list[str]] = {
    "v1_base": list(FEATS_BASE),
    "v2_svc": FEATS_BASE + FEATS_SVC,
    "v3_vitals": FEATS_BASE + FEATS_SVC + FEATS_VITALS,
    "v4_labs": FEATS_BASE + FEATS_SVC + FEATS_VITALS + FEATS_LABS,
    "v5_full": FEATS_BASE + FEATS_SVC + FEATS_VITALS + FEATS_LABS + FEATS_TEMPORAL,
    "clinical_core_menjar": [
        "Q1_Speech",
        "Q2_Salivation",
        "Q3_Swallowing",
        "bulbar3",
        "motor",
        "disp",
        "edat",
        "inici_bulbar",
        "mesos_inici",
        "vc_L",
        "pes_canvi_pct",
        "pend_bulbar",
    ],
    "bedside_5_menjar": [
        "Q3_Swallowing",
        "bulbar3",
        "vc_L",
        "pes_canvi_pct",
        "edat",
    ],
    "clinical_core_respirar": [
        "disp",
        "R_2_Orthopnea",
        "bulbar3",
        "motor",
        "vc_L",
        "vc_pct",
        "vc_rel",
        "pend_vc_L",
        "resp_rate",
        "bicarbonate",
        "edat",
        "mesos_inici",
    ],
    "bedside_5_respirar": [
        "disp",
        "R_2_Orthopnea",
        "vc_pct",
        "vc_L",
        "edat",
    ],
}

ALL_FEATS = FEATURE_SETS["v5_full"]
SINGLE_TARGETS = ("gastro_proc", "deglucio2", "pes5", "vni_proc", "fvc50", "vc50")
JOINT_TARGETS = {
    "joint_proc": ("gastro_proc", "vni_proc"),
    "joint_nec": ("deglucio2", "vc50"),
}
VALID_TARGETS = set(SINGLE_TARGETS) | set(JOINT_TARGETS)

_LAB_RANGES = {
    "Creatinine": (10.0, 300.0),
    "Albumin": (15.0, 65.0),
    "Bicarbonate": (10.0, 50.0),
    "Chloride": (70.0, 130.0),
    "Hemoglobin": (60.0, 220.0),
}


# ------------------------------------------------------------------ Helpers interns
def _num(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _pendent(t: np.ndarray, y: np.ndarray, L: float, minim: float = 30.0) -> float:
    m = (t <= L) & ~np.isnan(y)
    if m.sum() < 2:
        return np.nan
    tm = t[m]
    if (tm[-1] - tm[0]) < minim:
        return np.nan
    return float(np.polyfit(tm / MES, y[m], 1)[0])


def _pendent_win(
    t: np.ndarray,
    y: np.ndarray,
    L: float,
    win: float = 120.0,
    minim: float = 25.0,
) -> float:
    m = (t >= L - win) & (t <= L) & ~np.isnan(y)
    if m.sum() < 2:
        return np.nan
    tm = t[m]
    if (tm[-1] - tm[0]) < minim:
        return np.nan
    return float(np.polyfit(tm / MES, y[m], 1)[0])


def _interval_event(df: pd.DataFrame, col: str, nom: str) -> pd.DataFrame:
    """Mateixa logica d'intervals de 01_etiquetes.py."""
    d = df[["subject_id", "t", col]].dropna().sort_values(["subject_id", "t"])
    files = []
    for sid, g in d.groupby("subject_id", sort=False):
        tt = g["t"].to_numpy()
        ff = g[col].to_numpy() > 0.5
        if ff[0]:
            files.append((sid, "prevalent", float(tt[0]), float(tt[0]), float(tt[-1])))
        elif ff.any():
            i = int(ff.argmax())
            files.append((sid, "esdeveniment", float(tt[i - 1]), float(tt[i]), float(tt[-1])))
        else:
            files.append((sid, "cap", np.nan, np.nan, float(tt[-1])))
    return pd.DataFrame(
        files,
        columns=["subject_id", f"{nom}_estat", f"{nom}_tlo", f"{nom}_thi", f"{nom}_tult"],
    )


def _clean_vc_table(df: pd.DataFrame, delta_col: str, lit_cols: list[str], normal_col: str) -> pd.DataFrame:
    df = df.rename(columns={delta_col: "t"})
    pct_cols = [f"pct_of_Normal_Trial_{i}" for i in (1, 2, 3)]
    df = _num(df, ["t", normal_col] + lit_cols + pct_cols)
    lit = df[lit_cols].max(axis=1)
    df["L"] = np.where(lit > 20.0, lit / 1000.0, lit)
    df.loc[(df["L"] < 0.2) | (df["L"] > 8.0), "L"] = np.nan
    pct = df[pct_cols].max(axis=1)
    df["pct"] = pct.fillna(100.0 * df["L"] / df[normal_col].where(df[normal_col] > 0))
    df.loc[(df["pct"] < 5.0) | (df["pct"] > 200.0), "pct"] = np.nan
    df = df.dropna(subset=["t"]).groupby(["subject_id", "t"], as_index=False)[["L", "pct"]].max()
    df = df.dropna(subset=["L", "pct"], how="all").sort_values(["subject_id", "t"]).reset_index(drop=True)
    return df


def _to_array_map(df: pd.DataFrame, cols: list[str]) -> dict[int, dict[str, np.ndarray]]:
    """Pre-agrupa un DataFrame ordenat per (subject_id, t) en arrays NumPy per pacient."""
    out: dict[int, dict[str, np.ndarray]] = {}
    if df is None or len(df) == 0:
        return out
    for sid, g in df.groupby("subject_id", sort=False):
        out[sid] = {c: g[c].to_numpy(dtype=float) for c in cols}
    return out


# ------------------------------------------------------------------ 2. Carrega neta per split
def load_split_bundle(split_dir: str) -> dict:
    """Llegeix i neteja totes les taules d'un directori (data_proc/train o data_proc/test)."""

    def rd(nom: str, usecols: list[str] | None = None) -> pd.DataFrame | None:
        path = os.path.join(split_dir, f"F_PROACT_{nom}.csv")
        if not os.path.exists(path):
            return None
        return pd.read_csv(path, usecols=usecols, low_memory=False)

    pac = pd.read_csv(os.path.join(split_dir, "esdeveniments_pacient.csv"))
    pac["Td"] = np.where(pac["mort"].astype(bool) & pac["t_mort"].notna(), pac["t_mort"], np.nan)
    if "fold" in pac.columns:
        pac["fold"] = pd.to_numeric(pac["fold"], errors="coerce").fillna(-1).astype(int)
    else:
        pac["fold"] = -1

    fr = pd.read_csv(os.path.join(split_dir, "visites_alsfrs.csv")).sort_values(["subject_id", "t"]).reset_index(drop=True)
    fr["disp"] = fr["R_1_Dyspnea"].fillna(fr["Q10_Respiratory"])
    fr["motor"] = fr[
        ["Q4_Handwriting", "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs"]
    ].sum(axis=1, min_count=5)
    fr["bulbar3"] = fr[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing"]].sum(axis=1, min_count=3)

    # FVC
    fv_raw = rd("FVC")
    if fv_raw is not None:
        fv = _clean_vc_table(
            fv_raw,
            delta_col="Forced_Vital_Capacity_Delta",
            lit_cols=[f"Subject_Liters_Trial_{i}" for i in (1, 2, 3)],
            normal_col="subject_normal",
        )
    else:
        fv = pd.DataFrame(columns=["subject_id", "t", "L", "pct"])

    # SVC
    sv_raw = rd("SVC")
    if sv_raw is not None:
        sv = _clean_vc_table(
            sv_raw,
            delta_col="Slow_vital_Capacity_Delta",
            lit_cols=["Subject_Liters_Trial_1", "Subject_Liters__Trial_2_", "Subject_Liters__Trial_3_"],
            normal_col="Subject_Normal",
        )
    else:
        sv = pd.DataFrame(columns=["subject_id", "t", "L", "pct"])

    # VC unificat (FVC es_svc=0, SVC es_svc=1)
    vc_parts = []
    if len(fv):
        f_tmp = fv.copy()
        f_tmp["es_svc"] = 0.0
        vc_parts.append(f_tmp)
    if len(sv):
        s_tmp = sv.copy()
        s_tmp["es_svc"] = 1.0
        vc_parts.append(s_tmp)
    if vc_parts:
        vc = pd.concat(vc_parts, ignore_index=True)
        vc = (
            vc.groupby(["subject_id", "t"], as_index=False)
            .agg(L=("L", "max"), pct=("pct", "max"), es_svc=("es_svc", "min"))
            .sort_values(["subject_id", "t"])
            .reset_index(drop=True)
        )
        vc_pct_valid = vc.dropna(subset=["pct"]).copy()
        vc_pct_valid["f_vc50"] = (vc_pct_valid["pct"] < 50.0).astype(float)
        ev_vc50 = _interval_event(vc_pct_valid, "f_vc50", "vc50")
        pac = pac.merge(ev_vc50, on="subject_id", how="left")
    else:
        vc = pd.DataFrame(columns=["subject_id", "t", "L", "pct", "es_svc"])
        for c in ("vc50_estat", "vc50_tlo", "vc50_thi", "vc50_tult"):
            pac[c] = np.nan

    pac = pac.set_index("subject_id")

    # VITALSIGNS (Weight, Height->BMI, Respiratory_Rate, Pulse)
    vs_raw = rd("VITALSIGNS")
    vs_kg_df = pd.DataFrame(columns=["subject_id", "t", "kg", "bmi"])
    rr_df = pd.DataFrame(columns=["subject_id", "t", "resp_rate"])
    pulse_df = pd.DataFrame(columns=["subject_id", "t", "pulse"])
    if vs_raw is not None:
        vs_raw = vs_raw.rename(columns={"Vital_Signs_Delta": "t"})
        vs_raw = _num(vs_raw, ["t", "Weight", "Height", "Respiratory_Rate", "Pulse"])

        # Height per pacient (cm -> m)
        ht = vs_raw[["subject_id", "Height", "Height_Units"]].dropna(subset=["Height"]).copy()
        inches = ht["Height_Units"].astype(str).str.lower().str.contains("inch", regex=True)
        ht["cm"] = np.where(inches, ht["Height"] * 2.54, ht["Height"])
        ht = ht[(ht["cm"] >= 120.0) & (ht["cm"] <= 220.0)]
        height_m = ht.groupby("subject_id")["cm"].median() / 100.0

        # Weight -> kg + bmi
        wt = vs_raw[["subject_id", "t", "Weight", "Weight_Units"]].dropna(subset=["t", "Weight"]).copy()
        lb = wt["Weight_Units"].astype(str).str.lower().str.contains("pound|lb", regex=True)
        wt["kg"] = np.where(lb, wt["Weight"] * 0.4536, wt["Weight"])
        wt = wt[(wt["kg"] > 25.0) & (wt["kg"] < 250.0)]
        vs_kg_df = wt.groupby(["subject_id", "t"], as_index=False)["kg"].median().sort_values(["subject_id", "t"])
        hm = vs_kg_df["subject_id"].map(height_m)
        bmi = vs_kg_df["kg"] / (hm ** 2)
        vs_kg_df["bmi"] = bmi.where((bmi >= 12.0) & (bmi <= 60.0))

        # Respiratory Rate
        rr = vs_raw[["subject_id", "t", "Respiratory_Rate"]].dropna(subset=["t", "Respiratory_Rate"])
        rr = rr[(rr["Respiratory_Rate"] >= 6.0) & (rr["Respiratory_Rate"] <= 60.0)]
        rr_df = (
            rr.groupby(["subject_id", "t"], as_index=False)["Respiratory_Rate"]
            .median()
            .rename(columns={"Respiratory_Rate": "resp_rate"})
            .sort_values(["subject_id", "t"])
        )

        # Pulse
        pl = vs_raw[["subject_id", "t", "Pulse"]].dropna(subset=["t", "Pulse"])
        pl = pl[(pl["Pulse"] >= 35.0) & (pl["Pulse"] <= 180.0)]
        pulse_df = (
            pl.groupby(["subject_id", "t"], as_index=False)["Pulse"]
            .median()
            .rename(columns={"Pulse": "pulse"})
            .sort_values(["subject_id", "t"])
        )

    # TREATMENT & RILUZOLE
    tr = rd("TREATMENT")
    arm = (
        tr.groupby("subject_id")["Study_Arm"].first().astype(str).str.lower().eq("active").astype(float)
        if tr is not None
        else pd.Series(dtype=float)
    )
    rl = rd("RILUZOLE")
    ril = (
        rl.groupby("subject_id")["Subject_used_Riluzole"].first().astype(str).str.lower().eq("yes").astype(float)
        if rl is not None
        else pd.Series(dtype=float)
    )

    # ELESCORIAL
    ee = rd("ELESCORIAL")
    ee_map: dict[int, float] = {}
    if ee is not None and "el_escorial" in ee.columns:
        non_null = ee["el_escorial"].notna() & (ee["el_escorial"].astype(str).str.strip() != "")
        is_def = ee["el_escorial"].astype(str).str.lower().str.contains("definite", regex=False)
        ee["el_escorial_def"] = np.where(non_null, np.where(is_def, 1.0, 0.0), np.nan)
        ee_ser = ee.groupby("subject_id")["el_escorial_def"].max().dropna()
        ee_map = ee_ser.to_dict()

    # ADVERSEEVENTS
    ae = rd("ADVERSEEVENTS")
    t_ae_gastro = pd.Series(dtype=float)
    t_ae_vni = pd.Series(dtype=float)
    t_ae_respfail = pd.Series(dtype=float)
    if ae is not None:
        ae = _num(ae, ["Start_Date_Delta"])
        txt = (ae["Lowest_Level_Term"].astype(str) + " | " + ae["Preferred_Term"].astype(str)).str.lower()
        es_gt = txt.str.contains(r"gastrostom|feeding tube insertion|peg placement", regex=True) & ~txt.str.contains(
            r"complicat|site|dislodg|infect|failure|reaction|granuloma|intoleran|removal",
            regex=True,
        )
        t_ae_gastro = ae.loc[es_gt].groupby("subject_id")["Start_Date_Delta"].min().dropna()

        es_vni = txt.str.contains(
            r"bipap|non.?invasive|tracheostom|mechanical ventilation", regex=True
        ) & ~txt.str.contains(r"infection|haemorrhage|complicat", regex=True)
        t_ae_vni = ae.loc[es_vni].groupby("subject_id")["Start_Date_Delta"].min().dropna()

        es_rf = txt.str.contains(
            r"respiratory failure|hypoventil|respiratory arrest|hypercapni", regex=True
        )
        t_ae_respfail = ae.loc[es_rf].groupby("subject_id")["Start_Date_Delta"].min().dropna()

    # LABS (nomes 5 tests)
    labs_raw = rd(
        "LABS",
        usecols=["subject_id", "Test_Name", "Test_Result", "Test_Unit", "Laboratory_Delta"],
    )
    lab_cols = list(_LAB_RANGES.keys())
    labs_df = pd.DataFrame(columns=["subject_id", "t"] + lab_cols)
    if labs_raw is not None:
        labs_raw = labs_raw[labs_raw["Test_Name"].isin(_LAB_RANGES)].copy()
        labs_raw = labs_raw.rename(columns={"Laboratory_Delta": "t"})
        labs_raw = _num(labs_raw, ["t", "Test_Result"])
        labs_raw = labs_raw.dropna(subset=["t", "Test_Result"])

        # Descarta unitat % per Albumin/Hemoglobin
        bad_pct = labs_raw["Test_Name"].isin(["Albumin", "Hemoglobin"]) & (
            labs_raw["Test_Unit"].astype(str).str.strip() == "%"
        )
        labs_raw = labs_raw[~bad_pct]

        # Rangs fisiologics
        keep = np.zeros(len(labs_raw), dtype=bool)
        for name, (lo, hi) in _LAB_RANGES.items():
            m_name = labs_raw["Test_Name"].to_numpy() == name
            vals = labs_raw["Test_Result"].to_numpy()
            keep |= m_name & (vals >= lo) & (vals <= hi)
        labs_raw = labs_raw[keep]

        if len(labs_raw):
            labs_agg = labs_raw.groupby(["subject_id", "t", "Test_Name"], as_index=False)["Test_Result"].median()
            labs_piv = labs_agg.pivot(index=["subject_id", "t"], columns="Test_Name", values="Test_Result").reset_index()
            for c in lab_cols:
                if c not in labs_piv.columns:
                    labs_piv[c] = np.nan
            labs_df = labs_piv[["subject_id", "t"] + lab_cols].sort_values(["subject_id", "t"]).reset_index(drop=True)

    return {
        "pac": pac,
        "fr": fr,
        "fr_map": {sid: g for sid, g in fr.groupby("subject_id", sort=False)},
        "fvg_map": _to_array_map(fv, ["t", "L", "pct"]),
        "vcg_map": _to_array_map(vc, ["t", "L", "pct", "es_svc"]),
        "vsg_map": _to_array_map(vs_kg_df, ["t", "kg", "bmi"]),
        "rr_map": _to_array_map(rr_df, ["t", "resp_rate"]),
        "pulse_map": _to_array_map(pulse_df, ["t", "pulse"]),
        "labs_map": _to_array_map(labs_df, ["t"] + lab_cols),
        "arm_map": arm.to_dict(),
        "ril_map": ril.to_dict(),
        "ee_map": ee_map,
        "t_ae_gastro": t_ae_gastro.to_dict(),
        "t_ae_vni": t_ae_vni.to_dict(),
        "t_ae_respfail": t_ae_respfail.to_dict(),
    }


# ------------------------------------------------------------------ 3. Landmarks i predictors
def _resolve_single_event(
    r: pd.Series,
    nom: str,
    censor_mode: str,
    t_ae_val: float,
    apply_ae: bool,
) -> tuple[bool, float, float, float, bool]:
    """Retorna (valid, tlo, thi, T_ev, es_ae)."""
    estat = r.get(f"{nom}_estat", np.nan)
    if estat not in ("esdeveniment", "cap"):
        return False, np.nan, np.nan, np.nan, False

    t0 = float(r["t0"])
    tlo = float(r[f"{nom}_tlo"]) if estat == "esdeveniment" else np.nan
    thi = float(r[f"{nom}_thi"]) if estat == "esdeveniment" else np.nan
    if estat == "esdeveniment":
        if censor_mode == "mid":
            T_ev = (tlo + thi) / 2.0
        elif censor_mode == "hi":
            T_ev = thi
        else:
            T_ev = tlo
    else:
        T_ev = np.nan

    es_ae = False
    if apply_ae and pd.notna(t_ae_val):
        ta = float(t_ae_val)
        if ta <= t0:
            return False, np.nan, np.nan, np.nan, False
        if estat == "cap" and ta <= float(r["t_ult_alsfrs"]):
            T_ev = ta
            es_ae = True
        elif estat == "esdeveniment" and ta < thi:
            T_ev = ta
            es_ae = True

    return True, tlo, thi, T_ev, es_ae


def build_landmarks(
    bundle: dict,
    target: str | None,
    censor_mode: str = "mid",
    use_ae_vni: bool = False,
) -> pd.DataFrame:
    """Construeix landmarks (t <= L) per a objectius individuals o conjunts."""
    # None demana només la darrera fila de variables, sense consultar cap desenllaç.
    inference = target is None
    if not inference and target not in VALID_TARGETS:
        raise ValueError(f"Valor de target no vàlid: {target}. Valors admesos: {sorted(VALID_TARGETS)}")
    if censor_mode not in ("mid", "hi", "lo"):
        raise ValueError(f"Valor de censor_mode no vàlid: {censor_mode}")

    pac: pd.DataFrame = bundle["pac"]
    fr_map: dict[int, pd.DataFrame] = bundle["fr_map"]
    fvg_map = bundle["fvg_map"]
    vcg_map = bundle["vcg_map"]
    vsg_map = bundle["vsg_map"]
    rr_map = bundle["rr_map"]
    pulse_map = bundle["pulse_map"]
    labs_map = bundle["labs_map"]
    arm_map = bundle["arm_map"]
    ril_map = bundle["ril_map"]
    ee_map = bundle["ee_map"]
    t_ae_gastro = bundle["t_ae_gastro"]
    t_ae_vni = bundle["t_ae_vni"]

    is_joint = target in JOINT_TARGETS
    ev1, ev2 = JOINT_TARGETS[target] if is_joint else (target, None)

    files: list[dict] = []
    for sid, g in fr_map.items():
        if sid not in pac.index:
            continue
        r = pac.loc[sid]
        t0 = float(r["t0"])
        if inference:
            Td = T1 = T2 = np.nan
        else:
            Td = float(r["Td"]) if pd.notna(r["Td"]) else np.nan

        if not inference and not is_joint:
            apply_ae = (ev1 == "gastro_proc") or (ev1 == "vni_proc" and use_ae_vni)
            ta = t_ae_gastro.get(sid, np.nan) if ev1 == "gastro_proc" else t_ae_vni.get(sid, np.nan)
            ok1, tlo1, _, T1, ae1 = _resolve_single_event(r, ev1, censor_mode, ta, apply_ae)
            if not ok1:
                continue
            T2, tlo2, ae2 = np.nan, np.nan, False
        elif not inference:
            apply_ae1 = ev1 == "gastro_proc"
            ta1 = t_ae_gastro.get(sid, np.nan) if apply_ae1 else np.nan
            ok1, tlo1, _, T1, ae1 = _resolve_single_event(r, ev1, censor_mode, ta1, apply_ae1)

            apply_ae2 = (ev2 == "vni_proc") and use_ae_vni
            ta2 = t_ae_vni.get(sid, np.nan) if apply_ae2 else np.nan
            ok2, tlo2, _, T2, ae2 = _resolve_single_event(r, ev2, censor_mode, ta2, apply_ae2)
            if not (ok1 and ok2):
                continue

        tt = g["t"].to_numpy(dtype=float)
        es_r_arr = g["es_R"].to_numpy(dtype=float)
        bulbar_arr = g["bulbar3"].to_numpy(dtype=float)
        motor_arr = g["motor"].to_numpy(dtype=float)
        q3_arr = g["Q3_Swallowing"].to_numpy(dtype=float)
        disp_arr = g["disp"].to_numpy(dtype=float)
        item_arrays = {c: g[c].to_numpy(dtype=float) for c in ITEMS_X}

        fvg = fvg_map.get(sid)
        vcg = vcg_map.get(sid)
        vsg = vsg_map.get(sid)
        rrg = rr_map.get(sid)
        pulseg = pulse_map.get(sid)
        labsg = labs_map.get(sid)

        edat0 = float(r["edat"]) if pd.notna(r["edat"]) else np.nan
        sexe = r["sexe"]
        home = 1.0 if sexe == "Male" else (0.0 if sexe == "Female" else np.nan)
        inici_bulbar = float(r["inici_bulbar"]) if pd.notna(r["inici_bulbar"]) else np.nan
        onset_delta = float(r["onset_delta"]) if pd.notna(r["onset_delta"]) else np.nan
        diag_delta = float(r["diagnosis_delta"]) if pd.notna(r["diagnosis_delta"]) else np.nan
        retard_diag = (
            (diag_delta - onset_delta) / MES
            if np.isfinite(diag_delta) and np.isfinite(onset_delta)
            else np.nan
        )
        branca_activa = arm_map.get(sid, np.nan)
        riluzole = ril_map.get(sid, np.nan)
        el_escorial_def = ee_map.get(sid, np.nan)
        fold_val = int(r["fold"])
        t_ult_alsfrs = float(r["t_ult_alsfrs"])

        ult_l = -1e9
        primera_del_pac = True

        for i, L in enumerate(tt):
            if inference and i != len(tt)-1:
                continue
            if (L - t0) / MES > MAX_LANDMARK:
                break
            if np.isfinite(T1):
                if ae1:
                    if L >= T1:
                        break
                else:
                    if L > tlo1 or L >= T1:
                        break
            if is_joint and np.isfinite(T2):
                if ae2:
                    if L >= T2:
                        break
                else:
                    if L > tlo2 or L >= T2:
                        break
            if np.isfinite(Td) and L >= Td:
                break
            if L - ult_l < SEP_LANDMARK:
                continue
            ult_l = L

            b3 = bulbar_arr[i]
            mot = motor_arr[i]
            mesos_inici = (L - onset_delta) / MES if np.isfinite(onset_delta) else np.nan
            dfs_inici = (
                (32.0 - (b3 + mot)) / mesos_inici
                if np.isfinite(mesos_inici) and mesos_inici > 1.0
                else np.nan
            )

            pend_bulbar = _pendent(tt, bulbar_arr, L)
            pend_motor = _pendent(tt, motor_arr, L)
            pend_bulbar_90d = _pendent_win(tt, bulbar_arr, L, win=120.0, minim=25.0)
            pend_motor_90d = _pendent_win(tt, motor_arr, L, win=120.0, minim=25.0)

            f: dict = {
                "subject_id": sid,
                "fold": fold_val,
                "L": L,
                "mesos_estudi": (L - t0) / MES,
                "primer_landmark": float(primera_del_pac),
                "n_visites": i + 1,
                "escala_R": es_r_arr[i],
                "bulbar3": b3,
                "motor": mot,
                "pend_bulbar": pend_bulbar,
                "pend_motor": pend_motor,
                "pend_Q3": _pendent(tt, q3_arr, L),
                "pend_disp": _pendent(tt, disp_arr, L),
                "edat": edat0 + (L - t0) / 365.25 if np.isfinite(edat0) else np.nan,
                "home": home,
                "inici_bulbar": inici_bulbar,
                "mesos_inici": mesos_inici,
                "retard_diag": retard_diag,
                "dfs_inici": dfs_inici,
                "branca_activa": branca_activa,
                "riluzole": riluzole,
                "pend_bulbar_90d": pend_bulbar_90d,
                "pend_motor_90d": pend_motor_90d,
                "accel_bulbar": pend_bulbar_90d - pend_bulbar,
                "accel_motor": pend_motor_90d - pend_motor,
                "bulbar_ratio": b3 / (b3 + mot + 1e-6),
                "el_escorial_def": el_escorial_def,
            }
            primera_del_pac = False
            for c in ITEMS_X:
                f[c] = item_arrays[c][i]

            # FVC
            fvc_L = fvc_pct = fvc_rel = pend_fvc_L = dies_fvc = np.nan
            if fvg is not None:
                ft = fvg["t"]
                mf = ft <= L
                if mf.any():
                    fl = fvg["L"][mf]
                    fp = fvg["pct"][mf]
                    last_t = ft[mf][-1]
                    dies_fvc = L - last_t
                    fvc_L = fl[-1]
                    fvc_pct = fp[-1]
                    first_ok = fl[~np.isnan(fl)]
                    if len(first_ok) and np.isfinite(fvc_L) and first_ok[0] > 0:
                        fvc_rel = fvc_L / first_ok[0]
                    pend_fvc_L = _pendent(ft, fvg["L"], L)
            f["fvc_L"] = fvc_L
            f["fvc_pct"] = fvc_pct
            f["fvc_rel"] = fvc_rel
            f["pend_fvc_L"] = pend_fvc_L
            f["dies_fvc"] = dies_fvc

            # VC unificat (FVC + SVC)
            vc_L = vc_pct = vc_rel = pend_vc_L = dies_vc = es_svc = pend_vc_90d = np.nan
            if vcg is not None:
                vt = vcg["t"]
                mv = vt <= L
                if mv.any():
                    vl = vcg["L"][mv]
                    vp = vcg["pct"][mv]
                    vs_flag = vcg["es_svc"][mv]
                    dies_vc = L - vt[mv][-1]
                    vc_L = vl[-1]
                    vc_pct = vp[-1]
                    es_svc = vs_flag[-1]
                    first_ok = vl[~np.isnan(vl)]
                    if len(first_ok) and np.isfinite(vc_L) and first_ok[0] > 0:
                        vc_rel = vc_L / first_ok[0]
                    pend_vc_L = _pendent(vt, vcg["L"], L)
                    pend_vc_90d = _pendent_win(vt, vcg["L"], L, win=120.0, minim=25.0)
            f["vc_L"] = vc_L
            f["vc_pct"] = vc_pct
            f["vc_rel"] = vc_rel
            f["pend_vc_L"] = pend_vc_L
            f["dies_vc"] = dies_vc
            f["es_svc"] = es_svc
            f["pend_vc_90d"] = pend_vc_90d

            # Pes & BMI
            pes_kg = pes_canvi_pct = pend_pes_pct = bmi = bmi_canvi_pct = np.nan
            if vsg is not None:
                wt = vsg["t"]
                mw = wt <= L
                if mw.any():
                    wk = vsg["kg"][mw]
                    k0 = wk[0]
                    pes_kg = wk[-1]
                    pes_canvi_pct = 100.0 * (pes_kg - k0) / k0
                    pend_pes_pct = _pendent(wt, 100.0 * vsg["kg"] / k0, L)
                    wb = vsg["bmi"][mw]
                    mb = ~np.isnan(wb)
                    if mb.any():
                        wb_ok = wb[mb]
                        bmi = wb_ok[-1]
                        bmi_canvi_pct = 100.0 * (wb_ok[-1] - wb_ok[0]) / wb_ok[0]
            f["pes_kg"] = pes_kg
            f["pes_canvi_pct"] = pes_canvi_pct
            f["pend_pes_pct"] = pend_pes_pct
            f["bmi"] = bmi
            f["bmi_canvi_pct"] = bmi_canvi_pct

            # Respiratory Rate & Pulse
            resp_rate = pend_resp_rate = pulse = np.nan
            if rrg is not None:
                rt = rrg["t"]
                mr = rt <= L
                if mr.any():
                    resp_rate = rrg["resp_rate"][mr][-1]
                    pend_resp_rate = _pendent(rt, rrg["resp_rate"], L)
            if pulseg is not None:
                pt = pulseg["t"]
                mp = pt <= L
                if mp.any():
                    pulse = pulseg["pulse"][mp][-1]
            f["resp_rate"] = resp_rate
            f["pend_resp_rate"] = pend_resp_rate
            f["pulse"] = pulse

            # Labs
            creat = pend_creat = alb = bicarb = pend_bicarb = chlor = hemo = bc_ratio = np.nan
            if labsg is not None:
                lt = labsg["t"]
                ml = lt <= L
                if ml.any():
                    lt_sub = lt[ml]
                    cr_sub = labsg["Creatinine"][ml]
                    cr_ok = ~np.isnan(cr_sub)
                    if cr_ok.any():
                        creat = cr_sub[cr_ok][-1]
                        pend_creat = _pendent(lt_sub, cr_sub, L)

                    al_sub = labsg["Albumin"][ml]
                    al_ok = ~np.isnan(al_sub)
                    if al_ok.any():
                        alb = al_sub[al_ok][-1]

                    bc_sub = labsg["Bicarbonate"][ml]
                    bc_ok = ~np.isnan(bc_sub)
                    if bc_ok.any():
                        bicarb = bc_sub[bc_ok][-1]
                        pend_bicarb = _pendent(lt_sub, bc_sub, L)

                    cl_sub = labsg["Chloride"][ml]
                    cl_ok = ~np.isnan(cl_sub)
                    if cl_ok.any():
                        chlor = cl_sub[cl_ok][-1]

                    hb_sub = labsg["Hemoglobin"][ml]
                    hb_ok = ~np.isnan(hb_sub)
                    if hb_ok.any():
                        hemo = hb_sub[hb_ok][-1]

                    if np.isfinite(bicarb) and np.isfinite(chlor) and chlor > 0:
                        bc_ratio = bicarb / chlor

            f["creatinine"] = creat
            f["pend_creatinine"] = pend_creat
            f["albumin"] = alb
            f["bicarbonate"] = bicarb
            f["pend_bicarbonate"] = pend_bicarb
            f["chloride"] = chlor
            f["hemoglobin"] = hemo
            f["bicarb_chlor_ratio"] = bc_ratio

            if inference:
                files.append(f)
                continue

            # Desenllac (T, causa)
            cand: list[tuple[float, int]] = []
            if not is_joint:
                if np.isfinite(T1):
                    cand.append((T1, 1))
                if np.isfinite(Td):
                    cand.append((Td, 2))
                if cand:
                    T_out, causa = min(cand, key=lambda x: x[0])
                else:
                    t_ult = r[f"{ev1}_tult"]
                    T_out = float(t_ult) if pd.notna(t_ult) else t_ult_alsfrs
                    causa = 0
            else:
                if np.isfinite(T1):
                    cand.append((T1, 1))
                if np.isfinite(T2):
                    cand.append((T2, 2))
                if np.isfinite(Td):
                    cand.append((Td, 3))
                if cand:
                    T_out, causa = min(cand, key=lambda x: x[0])
                else:
                    tults = [float(r[f"{ev}_tult"]) for ev in (ev1, ev2) if pd.notna(r.get(f"{ev}_tult", np.nan))]
                    T_out = min(tults) if tults else t_ult_alsfrs
                    causa = 0

            f["T"] = max(T_out - L, 1.0) / MES
            f["causa"] = int(causa)
            files.append(f)

    meta_cols = ["subject_id", "fold", "L", "primer_landmark", "T", "causa"]
    if not files:
        return pd.DataFrame(columns=meta_cols + ALL_FEATS)

    lm = pd.DataFrame(files)
    lm[ALL_FEATS] = lm[ALL_FEATS].replace([np.inf, -np.inf], np.nan)
    return lm


# ------------------------------------------------------------------ 4. Temps discret i metriques (pure NumPy)
def expandeix(df: pd.DataFrame, feat_cols: list[str], H: int = H) -> tuple[pd.DataFrame, np.ndarray]:
    """Expandeix landmarks a format persona-mes (1..H) per logistic hazard."""
    feat_list = list(feat_cols)
    if len(df) == 0:
        X = df[feat_list].copy()
        X["mes"] = np.array([], dtype=int)
        return X, np.array([], dtype=int)
    T_arr = df["T"].to_numpy(dtype=float)
    n = np.minimum(np.ceil(T_arr), H).astype(int)
    n = np.maximum(n, 1)
    idx = np.repeat(np.arange(len(df)), n)
    j = np.concatenate([np.arange(1, k + 1) for k in n])
    X = df.iloc[idx][feat_list].reset_index(drop=True)
    X["mes"] = j
    ultim = j == n[idx]
    dins = T_arr[idx] <= H
    y = np.where(ultim & dins, df["causa"].to_numpy(dtype=int)[idx], 0)
    return X, y


def cif(
    model,
    df: pd.DataFrame,
    feat_cols: list[str],
    n_classes: int = 3,
    H: int = H,
) -> np.ndarray:
    """CIF per causa (1..n_classes-1) als mesos 1..H: out[i, mes-1, causa]."""
    n = len(df)
    if n == 0:
        return np.zeros((0, H, n_classes), dtype=float)
    Xr = df[list(feat_cols)].reset_index(drop=True)
    X = pd.concat([Xr] * H, ignore_index=True)
    X["mes"] = np.repeat(np.arange(1, H + 1), n)
    pr = model.predict_proba(X)
    cls = list(model.classes_)
    hz = np.zeros((H, n, n_classes), dtype=float)
    for k in range(n_classes):
        if k in cls:
            hz[:, :, k] = pr[:, cls.index(k)].reshape(H, n)
    S = np.ones(n, dtype=float)
    out = np.zeros((n, H, n_classes), dtype=float)
    for j in range(H):
        for k in range(1, n_classes):
            out[:, j, k] = (out[:, j - 1, k] if j else 0.0) + S * hz[j, :, k]
        S = S * (1.0 - hz[j, :, 1:].sum(axis=1))
    return out


def aalen_johansen_cif(
    T,
    status,
    event_of_interest: int = 1,
    horizon: float = 6.0,
) -> float:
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
    T = df["T"].to_numpy(dtype=float)
    c = df["causa"].to_numpy(dtype=int)
    cas = (c == k) & (T <= t)
    ctl = T > t
    m = cas | ctl
    if cas.sum() < 10 or ctl.sum() < 10:
        return np.nan, int(cas.sum())
    return float(roc_auc_score(cas[m], np.asarray(pred, dtype=float)[m])), int(cas.sum())


def calib_ece_aj(
    pred: np.ndarray,
    df: pd.DataFrame,
    k: int = 1,
    t: int = 6,
    n_bins: int = 10,
) -> tuple[float, float, float]:
    """Retorna (ece_aj, pred_mean, obs_aj) sobre decils de pred."""
    if len(df) == 0:
        return np.nan, np.nan, np.nan
    pred_arr = np.asarray(pred, dtype=float)
    T = df["T"].to_numpy(dtype=float)
    c = df["causa"].to_numpy(dtype=int)
    pred_mean = float(np.mean(pred_arr))
    obs_aj = aalen_johansen_cif(T, c, event_of_interest=k, horizon=float(t))

    bins = np.asarray(pd.qcut(pred_arr, q=n_bins, labels=False, duplicates="drop"), dtype=float)
    if np.isnan(bins).all():
        bins = np.zeros(len(pred_arr), dtype=float)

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
    """Brier score sobre landmarks avaluables ((c==k & T<=t) | (T>t))."""
    T = df["T"].to_numpy(dtype=float)
    c = df["causa"].to_numpy(dtype=int)
    cas = (c == k) & (T <= t)
    ctl = T > t
    m = cas | ctl
    if m.sum() == 0:
        return np.nan
    y = cas[m].astype(float)
    p_m = np.asarray(pred, dtype=float)[m]
    return float(np.mean((y - p_m) ** 2))


def eval_cv_5fold(
    mk_model: Callable[[], object],
    lm_tr: pd.DataFrame,
    feat_cols: list[str],
    n_classes: int = 3,
    causes: tuple[int, ...] = (1,),
) -> dict:
    """Validacio creuada 5-fold usant exactament la columna `fold` (0..4)."""
    fold_arr = lm_tr["fold"].to_numpy(dtype=int)
    if not np.isin(fold_arr, [0, 1, 2, 3, 4]).all():
        raise ValueError("lm_tr['fold'] ha de contenir nomes valors en 0..4")

    oof = np.zeros((len(lm_tr), H, n_classes), dtype=float)
    fold_aucs_6m: dict[int, list[float]] = {k: [] for k in causes}

    for fold in range(5):
        tr_m = fold_arr != fold
        va_m = fold_arr == fold
        Xtr, ytr = expandeix(lm_tr[tr_m], feat_cols, H=H)
        m = mk_model().fit(Xtr, ytr)
        df_va = lm_tr[va_m]
        pr_va = cif(m, df_va, feat_cols, n_classes=n_classes, H=H)
        oof[va_m] = pr_va
        for k in causes:
            a6_f, _ = auc_t(pr_va[:, 5, k], df_va, k=k, t=6)
            fold_aucs_6m[k].append(a6_f)

    by_cause: dict[int, dict[str, float]] = {}
    for k in causes:
        c_res: dict[str, float] = {}
        for t in (3, 6, 12):
            pk = oof[:, t - 1, k]
            auc_val, _ = auc_t(pk, lm_tr, k=k, t=t)
            ece_val, pred_mean, obs_aj = calib_ece_aj(pk, lm_tr, k=k, t=t)
            brier_val = brier_t(pk, lm_tr, k=k, t=t)
            c_res[f"auc_{t}m"] = auc_val
            c_res[f"ece_{t}m"] = ece_val
            c_res[f"brier_{t}m"] = brier_val
            if t == 6:
                c_res["pred_6m"] = pred_mean
                c_res["obs_aj_6m"] = obs_aj
        c_res["fold_std_auc_6m"] = float(np.nanstd(fold_aucs_6m[k]))
        by_cause[k] = c_res

    primary = by_cause[causes[0]]
    out: dict = dict(primary)
    out["by_cause"] = by_cause
    out["oof"] = oof
    return out
