"""
train_final.py - Script final de produccio: entrena els models congelats (seleccionats per CV)
un sol cop sobre el 100% de data_proc/train/ i els avalua un sol cop sobre data_proc/test/.

Inclou avaluacio de discrimacio, calibracio (Aalen-Johansen), baselines publicats
(Lizio 2026 AF-PM, Ackrivo 2019), subgrups, models conjunts (4 classes + AUC
Respiracio abans que Nutricio) i finestra clinica d'alerta (Lead-Time).

Us:
    python -m src.train_final --app-only
    Només per a l'avaluació declarada a MN5, --avaluacio-final en lloc de --app-only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.features_pipeline import (  # noqa: E402
    FEATURE_SETS,
    H,
    SEED,
    aalen_johansen_cif,
    auc_t,
    brier_t,
    build_landmarks,
    calib_ece_aj,
    cif,
    expandeix,
    load_split_bundle,
)

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------ Configuracio congelada
FEATURE_SET = "v5_sense_assaig"
EXCLUDED = {"branca_activa", "mesos_estudi", "n_visites"}
FEATS = [c for c in FEATURE_SETS["v5_full"] if c not in EXCLUDED]
assert len(FEATS) == 58
INDIVIDUAL_TARGETS = ("gastro_proc", "deglucio2", "pes5", "vni_proc", "vc50")
JOINT_TARGETS = ("joint_proc", "joint_nec")
ALERT_TAUS = (0.10, 0.15, 0.20, 0.25, 0.30, 0.40)

TARGET_LABELS = {
    "gastro_proc": "Gastrostomia (procediment)",
    "deglucio2": "Deglucio <= 2 (necessitat)",
    "pes5": "Perdua de pes >= 5% (necessitat)",
    "vni_proc": "VNI (procediment)",
    "vc50": "Capacitat vital < 50% (necessitat)",
    "joint_proc": "Conjunt procediments",
    "joint_nec": "Conjunt necessitats",
}

SPLINE_CANDIDATES = (
    "Q3_Swallowing",
    "bulbar3",
    "motor",
    "vc_L",
    "vc_pct",
    "fvc_L",
    "pes_canvi_pct",
    "bmi",
    "edat",
    "mesos_inici",
    "dfs_inici",
    "bicarbonate",
    "albumin",
    "creatinine",
)

MONO_CONSTRAINTS_MENJAR: dict[str, int] = {
    "Q3_Swallowing": -1,
    "bulbar3": -1,
    "Q1_Speech": -1,
    "vc_L": -1,
    "vc_pct": -1,
    "fvc_L": -1,
    "pes_canvi_pct": -1,
    "albumin": -1,
    "edat": 1,
}

MONO_CONSTRAINTS_RESPIRAR: dict[str, int] = {
    "disp": -1,
    "R_2_Orthopnea": -1,
    "vc_L": -1,
    "vc_pct": -1,
    "vc_rel": -1,
    "fvc_L": -1,
    "fvc_pct": -1,
    "bicarbonate": 1,
    "chloride": -1,
    "resp_rate": 1,
    "edat": 1,
}

ACKRIVO_FEATS = ["edat", "retard_diag", "inici_bulbar", "vc_pct", "total_alsfrs", "disp"]
_SKLEARN_GE_18 = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 8)

FROZEN_XGB_PARAMS: dict[str, dict[str, float | int]] = {
    "gastro_proc": {"max_depth": 4, "reg_lambda": 0.5},
    "deglucio2": {"max_depth": 5, "reg_lambda": 0.5},
    "pes5": {"max_depth": 5, "reg_lambda": 2.0},
    "vni_proc": {"max_depth": 4, "reg_lambda": 10.0},
    "vc50": {"max_depth": 5, "reg_lambda": 2.0},
}

FROZEN_HGB_MONO_PARAMS: dict[str, dict[str, float | int]] = {
    "gastro_proc": {"max_depth": 3, "min_samples_leaf": 500, "l2_regularization": 10.0},
    "deglucio2": {"max_depth": 3, "min_samples_leaf": 200, "l2_regularization": 50.0},
    "pes5": {"max_depth": 4, "min_samples_leaf": 400, "l2_regularization": 10.0},
    "vni_proc": {"max_depth": 3, "min_samples_leaf": 800, "l2_regularization": 10.0},
    "vc50": {"max_depth": 3, "min_samples_leaf": 500, "l2_regularization": 10.0},
}

FROZEN_SPLINE_PARAMS: dict[str, dict[str, float | int]] = {
    "gastro_proc": {"n_knots": 3, "C": 0.05},
    "deglucio2": {"n_knots": 5, "C": 0.01},
    "pes5": {"n_knots": 4, "C": 0.2},
    "vni_proc": {"n_knots": 4, "C": 0.05},
    "vc50": {"n_knots": 3, "C": 0.05},
}

FROZEN_JOINT_PARAMS: dict[str, dict[str, float | int]] = {
    "xgb": {"max_depth": 4, "reg_lambda": 10.0},
    "hgb": {"max_depth": 3, "min_samples_leaf": 500, "l2_regularization": 10.0},
    "spline_gam": {"n_knots": 4, "C": 0.05},
}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


# ------------------------------------------------------------------ Models i factories
class MonotonicCompetingHGB:
    """Wrapper de 2 HistGBM binaris per a riscos competitius amb monotonia sobre causa 1."""

    def __init__(
        self,
        max_depth: int = 3,
        min_samples_leaf: int = 500,
        learning_rate: float = 0.05,
        l2_regularization: float = 10.0,
        mono_cst_c1: list[int] | dict[str, int] | None = None,
        random_state: int = SEED,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.learning_rate = learning_rate
        self.l2_regularization = l2_regularization
        self.mono_cst_c1 = mono_cst_c1
        self.random_state = random_state
        self.classes_ = np.array([0, 1, 2])
        self.m1_: HistGradientBoostingClassifier | None = None
        self.m2_: HistGradientBoostingClassifier | None = None

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=int)
        cst = self.mono_cst_c1
        if isinstance(cst, dict) and hasattr(X, "columns"):
            cst = [int(cst.get(c, 0)) for c in X.columns]

        self.m1_ = HistGradientBoostingClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            learning_rate=self.learning_rate,
            max_iter=250,
            l2_regularization=self.l2_regularization,
            monotonic_cst=cst,
            random_state=self.random_state,
        ).fit(X, (y_arr == 1).astype(int))

        self.m2_ = HistGradientBoostingClassifier(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            learning_rate=self.learning_rate,
            max_iter=250,
            l2_regularization=self.l2_regularization,
            random_state=self.random_state,
        ).fit(X, (y_arr == 2).astype(int))

        self.classes_ = np.array([0, 1, 2])
        return self

    def predict_proba(self, X) -> np.ndarray:
        assert self.m1_ is not None and self.m2_ is not None
        pr1 = self.m1_.predict_proba(X)
        pr2 = self.m2_.predict_proba(X)
        c1 = list(self.m1_.classes_)
        c2 = list(self.m2_.classes_)
        p1 = pr1[:, c1.index(1)] if 1 in c1 else np.zeros(len(X), dtype=float)
        p2 = pr2[:, c2.index(1)] if 1 in c2 else np.zeros(len(X), dtype=float)

        tot = p1 + p2
        scale = np.where(tot > 0.999, 0.999 / np.maximum(tot, 1e-12), 1.0)
        p1 = p1 * scale
        p2 = p2 * scale
        p0 = np.clip(1.0 - p1 - p2, 0.0, 1.0)
        return np.column_stack([p0, p1, p2])


def _get_mono_cst(target: str, feat_cols: list[str]) -> list[int]:
    cmap = MONO_CONSTRAINTS_MENJAR if target in ("gastro_proc", "deglucio2", "pes5") else MONO_CONSTRAINTS_RESPIRAR
    return [int(cmap.get(c, 0)) for c in list(feat_cols) + ["mes"]]


def _make_logreg(C: float, l1_ratio: float = 0.0) -> LogisticRegression:
    if _SKLEARN_GE_18:
        return LogisticRegression(C=C, l1_ratio=l1_ratio, solver="lbfgs", max_iter=1000)
    return LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=1000)


def _make_ackrivo_logistic(C: float = 0.05):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), ACKRIVO_FEATS),
        ("mes", OneHotEncoder(handle_unknown="ignore"), ["mes"]),
    ])
    return make_pipeline(pre, _make_logreg(C=C, l1_ratio=0.0))


def make_xgb(target: str, n_jobs: int = 1):
    if XGBClassifier is None:
        raise ImportError("xgboost no esta instal·lat en aquest entorn")
    p = FROZEN_XGB_PARAMS[target]
    return XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        tree_method="hist",
        n_estimators=250,
        learning_rate=0.05,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.8,
        max_depth=int(p["max_depth"]),
        reg_lambda=float(p["reg_lambda"]),
        n_jobs=n_jobs,
        random_state=SEED,
    )


def make_hgb_mono(target: str, feat_cols: list[str] = FEATS) -> MonotonicCompetingHGB:
    p = FROZEN_HGB_MONO_PARAMS[target]
    return MonotonicCompetingHGB(
        max_depth=int(p["max_depth"]),
        min_samples_leaf=int(p["min_samples_leaf"]),
        learning_rate=0.05,
        l2_regularization=float(p["l2_regularization"]),
        mono_cst_c1=_get_mono_cst(target, feat_cols),
        random_state=SEED,
    )


def make_spline_gam(n_knots: int, C: float, feat_cols: list[str] = FEATS):
    sp_cols = [c for c in SPLINE_CANDIDATES if c in feat_cols]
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
    return make_pipeline(ColumnTransformer(transformers), _make_logreg(C=C, l1_ratio=0.0))


def make_hgb_joint() -> HistGradientBoostingClassifier:
    p = FROZEN_JOINT_PARAMS["hgb"]
    return HistGradientBoostingClassifier(
        max_depth=int(p["max_depth"]),
        min_samples_leaf=int(p["min_samples_leaf"]),
        learning_rate=0.05,
        max_iter=250,
        l2_regularization=float(p["l2_regularization"]),
        random_state=SEED,
    )


def make_xgb_joint(n_jobs: int = 1):
    if XGBClassifier is None:
        raise ImportError("xgboost no esta instal·lat en aquest entorn")
    p = FROZEN_JOINT_PARAMS["xgb"]
    return XGBClassifier(
        objective="multi:softprob",
        num_class=4,
        tree_method="hist",
        n_estimators=250,
        learning_rate=0.05,
        min_child_weight=100,
        subsample=0.8,
        colsample_bytree=0.8,
        max_depth=int(p["max_depth"]),
        reg_lambda=float(p["reg_lambda"]),
        n_jobs=n_jobs,
        random_state=SEED,
    )


# ------------------------------------------------------------------ Helpers d'avaluacio
def _decile_rows(
    target: str,
    model_name: str,
    subset: str,
    horizon_m: int,
    pred: np.ndarray,
    df: pd.DataFrame,
    cause: int = 1,
    cause_name: str | None = None,
) -> list[dict]:
    if len(df) == 0:
        return []
    pred_arr = np.asarray(pred, dtype=float)
    T = df["T"].to_numpy(dtype=float)
    c = df["causa"].to_numpy(dtype=int)
    bins = np.asarray(pd.qcut(pred_arr, q=10, labels=False, duplicates="drop"), dtype=float)
    if np.isnan(bins).all():
        bins = np.zeros(len(pred_arr), dtype=float)

    rows = []
    for b in sorted(np.unique(bins[~np.isnan(bins)])):
        m = bins == b
        p_b = float(np.mean(pred_arr[m]))
        o_b = aalen_johansen_cif(T[m], c[m], event_of_interest=cause, horizon=float(horizon_m))
        n_ev = int(((c[m] == cause) & (T[m] <= horizon_m)).sum())
        row = {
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
        }
        if cause_name is not None:
            row["cause"] = cause
            row["cause_name"] = cause_name
        rows.append(row)
    return rows


def _eval_subset_rows(
    target: str,
    model_name: str,
    subset: str,
    pred_cif: np.ndarray,
    df: pd.DataFrame,
    params_str: str,
    horizons: tuple[int, ...] = (3, 6, 12),
) -> list[dict]:
    rows = []
    for hm in horizons:
        pr = pred_cif[:, hm - 1, 1]
        auc, n_ev = auc_t(pr, df, k=1, t=hm)
        brier = brier_t(pr, df, k=1, t=hm)
        ece, pm, oaj = calib_ece_aj(pr, df, k=1, t=hm)
        rows.append({
            "target": target,
            "model": model_name,
            "subset": subset,
            "horizon_m": hm,
            "n": len(df),
            "n_events": n_ev,
            "auc": auc,
            "brier": brier,
            "ece_aj": ece,
            "pred_mean": pm,
            "obs_aj": oaj,
            "params_json": params_str,
        })
    return rows


def _eval_lead_time(
    target: str,
    model_name: str,
    pred_cif: np.ndarray,
    lm_te: pd.DataFrame,
) -> list[dict]:
    """Calcula metriques de finestra clinica d'alerta sobre CIF_6m i expected TTE MAE."""
    c1 = pred_cif[:, :, 1]
    p_j = np.diff(np.column_stack([np.zeros(len(lm_te), dtype=float), c1]), axis=1)
    obs_m = ((lm_te["causa"] == 1) & (lm_te["T"] <= float(H))).to_numpy()
    expected_tte_mae_m = np.nan
    if obs_m.any():
        pj_obs = p_j[obs_m]
        sum_p = pj_obs.sum(axis=1)
        valid = sum_p > 1e-12
        if valid.any():
            months = np.arange(1, H + 1, dtype=float)
            e_t = (pj_obs[valid] @ months) / sum_p[valid]
            actual_t = lm_te["T"].to_numpy(dtype=float)[obs_m][valid]
            expected_tte_mae_m = float(np.mean(np.abs(e_t - actual_t)))

    df_lt = pd.DataFrame({
        "subject_id": lm_te["subject_id"].to_numpy(),
        "L": lm_te["L"].to_numpy(dtype=float),
        "T": lm_te["T"].to_numpy(dtype=float),
        "causa": lm_te["causa"].to_numpy(dtype=int),
        "cif_6m": pred_cif[:, 5, 1],
    }).sort_values(["subject_id", "L"], kind="mergesort")

    event_patients: list[tuple[np.ndarray, np.ndarray]] = []
    cens_max_cif: list[float] = []
    for _, g in df_lt.groupby("subject_id", sort=False):
        ca = g["causa"].to_numpy()
        c6 = g["cif_6m"].to_numpy()
        t_arr = g["T"].to_numpy()
        if (ca == 1).any():
            event_patients.append((c6, t_arr))
        elif (ca == 0).all():
            cens_max_cif.append(float(np.max(c6)))

    n_ev_pat = len(event_patients)
    n_cens_pat = len(cens_max_cif)
    cens_arr = np.asarray(cens_max_cif, dtype=float)

    rows = []
    for tau in ALERT_TAUS:
        lead_times: list[float] = []
        n_detected = 0
        n_opt_1_6 = 0
        n_early_gt9 = 0
        n_late_or_missed = 0

        for c6, t_arr in event_patients:
            hits = np.flatnonzero(c6 >= tau)
            if len(hits) == 0:
                n_late_or_missed += 1
                continue
            lt = float(t_arr[int(hits[0])])
            n_detected += 1
            lead_times.append(lt)
            if 1.0 <= lt <= 6.0:
                n_opt_1_6 += 1
            if lt > 9.0:
                n_early_gt9 += 1
            if lt < 1.0:
                n_late_or_missed += 1

        lt_arr = np.asarray(lead_times, dtype=float)
        rows.append({
            "target": target,
            "model": model_name,
            "tau": tau,
            "n_event_patients": n_ev_pat,
            "n_cens_patients": n_cens_pat,
            "n_detected": n_detected,
            "pct_detected": 100.0 * n_detected / n_ev_pat if n_ev_pat else np.nan,
            "pct_optimal_window_1_6m": 100.0 * n_opt_1_6 / n_ev_pat if n_ev_pat else np.nan,
            "pct_too_early_gt9m": 100.0 * n_early_gt9 / n_ev_pat if n_ev_pat else np.nan,
            "pct_too_late_or_missed": 100.0 * n_late_or_missed / n_ev_pat if n_ev_pat else np.nan,
            "median_lead_time_m": float(np.median(lt_arr)) if len(lt_arr) else np.nan,
            "iqr_lead_time_m": float(np.percentile(lt_arr, 75) - np.percentile(lt_arr, 25)) if len(lt_arr) else np.nan,
            "false_alarm_rate_cens": float(100.0 * np.mean(cens_arr >= tau)) if n_cens_pat else np.nan,
            "expected_tte_mae_m": expected_tte_mae_m,
        })
    return rows


# ------------------------------------------------------------------ Grafics finals
def plot_final_calibration(cal_df: pd.DataFrame, plots_dir: str) -> None:
    sub = cal_df[(cal_df["subset"] == "all") & (cal_df["horizon_m"] == 6)].copy()
    models = [
        ("xgb", "XGBoost", "#7570b3"),
        ("hgb_mono", "HistGBM Mono", "#e7298a"),
        ("spline_gam", "Spline GAM", "#1b9e77"),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(13.5, 8.2))
    axs_flat = list(np.asarray(axs).flat)

    handles, labels = [], []
    for idx, target in enumerate(INDIVIDUAL_TARGETS):
        ax = axs_flat[idx]
        df_t = sub[sub["target"] == target]
        mx = 0.05
        for mod_key, mod_lbl, col in models:
            d = df_t[df_t["model"] == mod_key].sort_values("decile").dropna(subset=["pred_mean", "obs_aj"])
            if d.empty:
                continue
            line, = ax.plot(d["pred_mean"], d["obs_aj"], "o-", ms=4, lw=1.7, color=col, label=mod_lbl)
            if idx == 0:
                handles.append(line)
                labels.append(mod_lbl)
            mx = max(mx, float(d["pred_mean"].max()), float(d["obs_aj"].max()))
        lim = min(1.0, mx * 1.10)
        ideal, = ax.plot([0, lim], [0, lim], "--", color="0.45", lw=1.0, label="Ideal (y=x)")
        if idx == 0:
            handles.append(ideal)
            labels.append("Ideal (y=x)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_title(TARGET_LABELS[target], fontweight="bold")
        ax.set_xlabel("Risc predit mitja (decils)")
        ax.set_ylabel("Incidencia observada (AJ)")

    ax_leg = axs_flat[5]
    ax_leg.axis("off")
    if handles:
        ax_leg.legend(handles, labels, loc="center", frameon=False, fontsize=10.5, title="Models finals (test 6m)", title_fontsize=11)

    fig.suptitle("Calibracio al conjunt test hold-out (horitzo 6 mesos)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "fig_final_calibration_test.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_alert_timing(alert_df: pd.DataFrame, plots_dir: str) -> None:
    targets = ("gastro_proc", "vni_proc")
    models = (("xgb", "XGBoost"), ("hgb_mono", "HistGBM Mono"))
    curves = [
        ("pct_optimal_window_1_6m", "% Finestra optima (1-6m)", "#1b9e77", "o-"),
        ("pct_too_early_gt9m", "% Massa aviat (>9m)", "#7570b3", "s--"),
        ("pct_too_late_or_missed", "% Massa tard / perdut (<1m)", "#d95f02", "^-"),
        ("false_alarm_rate_cens", "% Falsa alarma (censurats)", "#666666", "d:"),
    ]

    fig, axs = plt.subplots(2, 2, figsize=(11.5, 8.0), sharex=True, sharey=True)
    for r_idx, target in enumerate(targets):
        for c_idx, (mod_key, mod_lbl) in enumerate(models):
            ax = axs[r_idx, c_idx]
            d = alert_df[(alert_df["target"] == target) & (alert_df["model"] == mod_key)].sort_values("tau")
            for col_name, lbl, color, fmt in curves:
                ax.plot(d["tau"], d[col_name], fmt, color=color, lw=1.8, ms=5, label=lbl)
            ax.set_ylim(-2, 102)
            ax.set_xticks(list(ALERT_TAUS))
            ax.grid(alpha=0.25, lw=0.6)
            ax.set_title(f"{TARGET_LABELS[target]} — {mod_lbl}", fontweight="bold")
            if r_idx == 1:
                ax.set_xlabel("Llindar d'alerta tau sobre CIF_6m")
            if c_idx == 0:
                ax.set_ylabel("Percentatge de pacients (%)")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.96), fontsize=9)
    fig.suptitle(
        "Finestra clinica d'alerta al conjunt test: «ni massa aviat, ni massa tard»",
        fontsize=12.5,
        fontweight="bold",
        y=1.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(plots_dir, "fig_alert_timing_test.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ Pipeline principal
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Entrenament final congelat (100% train) i avaluacio unica sobre test.")
    ap.add_argument("--data-proc", default="data_proc")
    ap.add_argument("--out-dir", default="results/sense_assaig")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--app-only", action="store_true", help="Només train, refà els models del tauler")
    mode.add_argument("--avaluacio-final", action="store_true", help="Única avaluació de la versió congelada")
    ap.add_argument("--models-out", default="data_proc/models/final_models.joblib")
    ap.add_argument("--n-jobs", type=int, default=8)
    return ap.parse_args()


def train_app(train_bundle, path, jobs):
    """Reajust local, sense transportar paquets de MN5 ni obrir test."""
    bundle = dict(feature_set=FEATURE_SET, features=FEATS, H=H, individual={}, joint={})
    for target in ("gastro_proc", "vni_proc", "deglucio2", "vc50", *JOINT_TARGETS):
        print(f"App · {target}", flush=True)
        lm = build_landmarks(train_bundle, target=target, censor_mode="mid")
        x, y = expandeix(lm, FEATS, H=H)
        if target in JOINT_TARGETS:
            sp = FROZEN_JOINT_PARAMS["spline_gam"]
            bundle["joint"][target] = {
                "hgb": make_hgb_joint().fit(x,y),
                "xgb": make_xgb_joint(n_jobs=jobs).fit(x,y),
                "spline_gam": make_spline_gam(int(sp["n_knots"]),float(sp["C"]),FEATS).fit(x,y),
            }
        else:
            bundle["individual"][target] = {"hgb_mono":make_hgb_mono(target,FEATS).fit(x,y)}
        del x, y, lm
    joblib.dump(bundle, path+".tmp")
    os.replace(path+".tmp", path)


def main() -> None:
    args = parse_args()
    if XGBClassifier is None:
        raise ImportError("xgboost es necessari per a train_final.py")

    train_dir = os.path.join(args.data_proc, "train")
    test_dir = os.path.join(args.data_proc, "test")
    plots_dir = os.path.join(args.out_dir, "plots")
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    models_dir = os.path.dirname(os.path.abspath(args.models_out))
    if models_dir:
        os.makedirs(models_dir, exist_ok=True)

    print(f"Carregant train ({train_dir})...", flush=True)
    train_bundle = load_split_bundle(train_dir)
    train_pac = train_bundle["pac"]
    assert len(train_pac)==7800 and train_pac.index.is_unique and set(train_pac.fold)==set(range(5))
    if args.app_only:
        train_app(train_bundle, args.models_out, args.n_jobs)
        return
    with open(os.path.join(args.out_dir, "avaluacio_declarada.txt"), "x", encoding="utf8") as fh:
        fh.write("Simplificació prèvia segons exp4, sense branca_activa, mesos_estudi ni n_visites.\n"
                 "Mateixos paràmetres congelats. Una avaluació en el test històric, sense selecció posterior.\n")
    test_bundle = load_split_bundle(test_dir)
    test_pac = test_bundle["pac"]
    assert len(test_pac)==1951 and test_pac.index.is_unique and train_pac.index.intersection(test_pac.index).empty

    test_metrics_rows: list[dict] = []
    joint_metrics_rows: list[dict] = []
    subgroups_rows: list[dict] = []
    calibration_rows: list[dict] = []
    alert_timing_rows: list[dict] = []

    saved_individual: dict[str, dict] = {}
    saved_joint: dict[str, dict] = {}
    train_medians: dict[str, float] = {}

    # 1. Objectius individuals
    for target in INDIVIDUAL_TARGETS:
        print(f"\n=== Target individual: {target} ===", flush=True)
        lm_tr = build_landmarks(train_bundle, target=target, censor_mode="mid")
        lm_te = build_landmarks(test_bundle, target=target, censor_mode="mid")
        Xtr, ytr = expandeix(lm_tr, FEATS, H=H)
        dfs_med = float(lm_tr["dfs_inici"].median())
        train_medians[f"{target}_dfs_inici"] = dfs_med

        print(
            f"  Landmarks train={len(lm_tr)} ({lm_tr['subject_id'].nunique()} pac) | "
            f"test={len(lm_te)} ({lm_te['subject_id'].nunique()} pac)",
            flush=True,
        )

        sp_p = FROZEN_SPLINE_PARAMS[target]
        specs = [
            ("xgb", lambda: make_xgb(target, n_jobs=args.n_jobs), json.dumps(FROZEN_XGB_PARAMS[target], sort_keys=True)),
            ("hgb_mono", lambda: make_hgb_mono(target, FEATS), json.dumps(FROZEN_HGB_MONO_PARAMS[target], sort_keys=True)),
            ("spline_gam", lambda: make_spline_gam(int(sp_p["n_knots"]), float(sp_p["C"]), FEATS), json.dumps(sp_p, sort_keys=True)),
        ]

        fitted_models: dict[str, object] = {}
        preds_te: dict[str, np.ndarray] = {}
        for mod_name, mk_fn, p_str in specs:
            model = mk_fn().fit(Xtr, ytr)
            fitted_models[mod_name] = model
            pred_te = cif(model, lm_te, FEATS, n_classes=3, H=H)
            preds_te[mod_name] = pred_te

            test_metrics_rows.extend(_eval_subset_rows(target, mod_name, "all", pred_te, lm_te, p_str))
            for hm in (6, 12):
                calibration_rows.extend(_decile_rows(target, mod_name, "all", hm, pred_te[:, hm - 1, 1], lm_te))

        # Lead-time / Finestra clinica d'alerta (xgb i hgb_mono)
        for mod_name in ("xgb", "hgb_mono"):
            alert_timing_rows.extend(_eval_lead_time(target, mod_name, preds_te[mod_name], lm_te))

        # Subgrups en test (usant mediana de train per fast_progressor)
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
        for sg_name, sg_mask in subgroups:
            df_sg = lm_te[sg_mask]
            for mod_name in ("xgb", "hgb_mono", "spline_gam"):
                pr_sg = preds_te[mod_name][sg_mask]
                for hm in (6, 12):
                    pr_h = pr_sg[:, hm - 1, 1]
                    auc_sg, nev_sg = auc_t(pr_h, df_sg, k=1, t=hm)
                    br_sg = brier_t(pr_h, df_sg, k=1, t=hm)
                    ece_sg, pm_sg, oaj_sg = calib_ece_aj(pr_h, df_sg, k=1, t=hm)
                    subgroups_rows.append({
                        "target": target,
                        "model": mod_name,
                        "subgroup": sg_name,
                        "horizon_m": hm,
                        "n": len(df_sg),
                        "n_events": nev_sg,
                        "auc": auc_sg,
                        "brier": br_sg,
                        "ece_aj": ece_sg,
                        "pred_mean": pm_sg,
                        "obs_aj": oaj_sg,
                    })

        # Baseline Lizio 2026 (AF-PM) sobre gastro_proc (test 6m, subset amb_FVC)
        if target == "gastro_proc":
            lz = (
                lm_te["fvc_pct"].notna()
                & lm_te["edat"].notna()
                & lm_te["bulbar3"].notna()
                & (lm_te["dies_fvc"] <= 120)
            ).to_numpy()
            if lz.sum() > 20:
                df_lz = lm_te[lz]
                z = 3.324 + 0.073 * df_lz["edat"] - 0.694 * df_lz["bulbar3"] - 0.032 * df_lz["fvc_pct"]
                p_lz = (1.0 / (1.0 + np.exp(-z))).to_numpy()
                auc_lz, nev_lz = auc_t(p_lz, df_lz, k=1, t=6)
                br_lz = brier_t(p_lz, df_lz, k=1, t=6)
                ece_lz, pm_lz, oaj_lz = calib_ece_aj(p_lz, df_lz, k=1, t=6)
                test_metrics_rows.append({
                    "target": target,
                    "model": "lizio_afpm",
                    "subset": "amb_FVC",
                    "horizon_m": 6,
                    "n": len(df_lz),
                    "n_events": nev_lz,
                    "auc": auc_lz,
                    "brier": br_lz,
                    "ece_aj": ece_lz,
                    "pred_mean": pm_lz,
                    "obs_aj": oaj_lz,
                    "params_json": "{}",
                })
                calibration_rows.extend(_decile_rows(target, "lizio_afpm", "amb_FVC", 6, p_lz, df_lz))
                for mod_name, _, p_str in specs:
                    pr_f = preds_te[mod_name][lz, 5, 1]
                    auc_f, _ = auc_t(pr_f, df_lz, k=1, t=6)
                    br_f = brier_t(pr_f, df_lz, k=1, t=6)
                    ece_f, pm_f, _ = calib_ece_aj(pr_f, df_lz, k=1, t=6)
                    test_metrics_rows.append({
                        "target": target,
                        "model": mod_name,
                        "subset": "amb_FVC",
                        "horizon_m": 6,
                        "n": len(df_lz),
                        "n_events": nev_lz,
                        "auc": auc_f,
                        "brier": br_f,
                        "ece_aj": ece_f,
                        "pred_mean": pm_f,
                        "obs_aj": oaj_lz,
                        "params_json": p_str,
                    })

        # Baseline Ackrivo 2019 sobre vni_proc i vc50 (entrenat en train, avaluat en test)
        if target in ("vni_proc", "vc50"):
            lm_ack_tr = lm_tr.copy()
            lm_ack_te = lm_te.copy()
            for df_a in (lm_ack_tr, lm_ack_te):
                df_a["total_alsfrs"] = df_a["bulbar3"] + df_a["motor"] + df_a["disp"]
            X_ack_tr, y_ack_tr = expandeix(lm_ack_tr, ACKRIVO_FEATS, H=H)
            m_ack = _make_ackrivo_logistic(C=0.05).fit(X_ack_tr, y_ack_tr)
            fitted_models["ackrivo_2019"] = m_ack
            pr_ack_te = cif(m_ack, lm_ack_te, ACKRIVO_FEATS, n_classes=3, H=H)
            test_metrics_rows.extend(
                _eval_subset_rows(target, "ackrivo_2019", "all", pr_ack_te, lm_te, '{"C": 0.05}')
            )
            for hm in (6, 12):
                calibration_rows.extend(_decile_rows(target, "ackrivo_2019", "all", hm, pr_ack_te[:, hm - 1, 1], lm_te))

        saved_individual[target] = fitted_models

    # 2. Models conjunts (4 classes)
    cause_names = {1: "nutricio", 2: "respiracio", 3: "mort"}
    for target in JOINT_TARGETS:
        print(f"\n=== Target conjunt: {target} (4 classes) ===", flush=True)
        lm_tr = build_landmarks(train_bundle, target=target, censor_mode="mid")
        lm_te = build_landmarks(test_bundle, target=target, censor_mode="mid")
        Xtr, ytr = expandeix(lm_tr, FEATS, H=H)

        print(
            f"  Landmarks train={len(lm_tr)} ({lm_tr['subject_id'].nunique()} pac) | "
            f"test={len(lm_te)} ({lm_te['subject_id'].nunique()} pac)",
            flush=True,
        )

        sp_j = FROZEN_JOINT_PARAMS["spline_gam"]
        joint_specs = [
            ("xgb", lambda: make_xgb_joint(n_jobs=args.n_jobs)),
            ("hgb", lambda: make_hgb_joint()),
            ("spline_gam", lambda: make_spline_gam(int(sp_j["n_knots"]), float(sp_j["C"]), FEATS)),
        ]

        joint_mask = ((lm_te["causa"].isin([1, 2])) & (lm_te["T"] <= 12.0)).to_numpy()
        y_resp_first = (lm_te.loc[joint_mask, "causa"] == 2).astype(int).to_numpy()
        n_joint_12m = int(joint_mask.sum())
        n_resp_first = int((y_resp_first == 1).sum())
        n_nut_first = int((y_resp_first == 0).sum())

        fitted_joint: dict[str, object] = {}
        for mod_name, mk_fn in joint_specs:
            model = mk_fn().fit(Xtr, ytr)
            fitted_joint[mod_name] = model
            pred_te = cif(model, lm_te, FEATS, n_classes=4, H=H)

            if n_resp_first >= 10 and n_nut_first >= 10:
                c1_12 = pred_te[joint_mask, 11, 1]
                c2_12 = pred_te[joint_mask, 11, 2]
                score_rn = c2_12 / (c1_12 + c2_12 + 1e-9)
                resp_before_nut_auc = float(roc_auc_score(y_resp_first, score_rn))
            else:
                resp_before_nut_auc = np.nan

            for k in (1, 2, 3):
                row = {
                    "target": target,
                    "feature_set": FEATURE_SET,
                    "model": mod_name,
                    "cause": k,
                    "cause_name": cause_names[k],
                    "n_test": len(lm_te),
                    "resp_before_nut_auc_12m": resp_before_nut_auc,
                    "n_resp_nut_12m": n_joint_12m,
                    "n_resp_first_12m": n_resp_first,
                    "n_nut_first_12m": n_nut_first,
                }
                for hm in (3, 6, 12):
                    pk = pred_te[:, hm - 1, k]
                    auc_k, _ = auc_t(pk, lm_te, k=k, t=hm)
                    ece_k, pm_k, oaj_k = calib_ece_aj(pk, lm_te, k=k, t=hm)
                    br_k = brier_t(pk, lm_te, k=k, t=hm)
                    row[f"auc_{hm}m"] = auc_k
                    row[f"ece_{hm}m"] = ece_k
                    row[f"brier_{hm}m"] = br_k
                    if hm == 6:
                        row["pred_6m"] = pm_k
                        row["obs_aj_6m"] = oaj_k
                joint_metrics_rows.append(row)

                for hm in (6, 12):
                    calibration_rows.extend(
                        _decile_rows(
                            target, mod_name, "all", hm, pred_te[:, hm - 1, k], lm_te, cause=k, cause_name=cause_names[k]
                        )
                    )

        saved_joint[target] = fitted_joint

    # 3. Exporta CSVs, grafics i paquet joblib
    df_test_metrics = pd.DataFrame(test_metrics_rows)
    df_joint_metrics = pd.DataFrame(joint_metrics_rows)
    df_subgroups = pd.DataFrame(subgroups_rows)
    df_calibration = pd.DataFrame(calibration_rows)
    df_alert_timing = pd.DataFrame(alert_timing_rows)

    df_test_metrics.to_csv(os.path.join(args.out_dir, "final_test_metrics.csv"), index=False)
    df_joint_metrics.to_csv(os.path.join(args.out_dir, "final_joint_test_metrics.csv"), index=False)
    df_subgroups.to_csv(os.path.join(args.out_dir, "final_test_subgroups.csv"), index=False)
    df_calibration.to_csv(os.path.join(args.out_dir, "final_test_calibration.csv"), index=False)
    df_alert_timing.to_csv(os.path.join(args.out_dir, "alert_timing_test.csv"), index=False)

    plot_final_calibration(df_calibration, plots_dir)
    plot_alert_timing(df_alert_timing, plots_dir)

    bundle_out = {
        "feature_set": FEATURE_SET,
        "features": FEATS,
        "ackrivo_features": ACKRIVO_FEATS,
        "H": H,
        "individual": saved_individual,
        "joint": saved_joint,
        "frozen_params": {
            "xgb": FROZEN_XGB_PARAMS,
            "hgb_mono": FROZEN_HGB_MONO_PARAMS,
            "spline_gam": FROZEN_SPLINE_PARAMS,
            "joint": FROZEN_JOINT_PARAMS,
        },
        "train_medians": train_medians,
    }
    joblib.dump(bundle_out, args.models_out)
    with open(os.path.join(args.out_dir,"resum.txt"),"w",encoding="utf8") as fh:
        fh.write(f"{FEATURE_SET} · {len(FEATS)} variables · train 7800 · test històric 1951.\n")
        fh.write("Procediments inferits. Els models de necessitat tenen objectius diferents.\n")
        fh.write(df_test_metrics.query("horizon_m == 6 and subset == 'all'").drop(columns="params_json").round(5).to_string(index=False))
        fh.write("\n"+df_joint_metrics.round(5).to_string(index=False)+"\n")

    print("\n=== Resum Test Hold-Out (6m, subset=all) ===", flush=True)
    m6 = df_test_metrics[(df_test_metrics["horizon_m"] == 6) & (df_test_metrics["subset"] == "all")]
    for _, r in m6.iterrows():
        print(
            f"  {r['target']:12s} | {r['model']:12s} | AUC={r['auc']:.3f} | "
            f"ECE={r['ece_aj']:.4f} | Brier={r['brier']:.4f}",
            flush=True,
        )
    print(f"\nFitxers desats a {args.out_dir} i models a {args.models_out}", flush=True)


if __name__ == "__main__":
    main()
