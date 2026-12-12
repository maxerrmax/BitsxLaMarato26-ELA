"""
exp2_mn5_cv_benchmark.py - Benchmark de models explicables i tests de robustesa (ESTRICTAMENT 5-fold CV en train).

NO toca MAI data_proc/test/. Totes les metriques, seleccio d'hiperparametres,
baselines (Lizio 2026 / Ackrivo 2019), calibracio, ablacio de parsimonia,
estabilitat multi-seed, sensibilitat a censura, subgrups i explicabilitat
es calculen sobre els 5 folds de data_proc/train/.

Us:
    python experiments/exp2_mn5_cv_benchmark.py --target gastro_proc --n-jobs 20
    python experiments/exp2_mn5_cv_benchmark.py --target joint_proc --n-jobs 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import sklearn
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
    eval_cv_5fold,
    expandeix,
    load_split_bundle,
)

warnings.filterwarnings("ignore")

INDIVIDUAL_TARGETS = ("gastro_proc", "deglucio2", "pes5", "vni_proc", "vc50")
JOINT_TARGETS = ("joint_proc", "joint_nec")
ALL_TARGETS = INDIVIDUAL_TARGETS + JOINT_TARGETS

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


def _get_spline_cols(feat_cols: list[str]) -> list[str]:
    return [c for c in SPLINE_CANDIDATES if c in feat_cols]


def _get_mono_cst(target: str, feat_cols: list[str]) -> list[int]:
    cmap = MONO_CONSTRAINTS_MENJAR if target in ("gastro_proc", "deglucio2", "pes5") else MONO_CONSTRAINTS_RESPIRAR
    return [int(cmap.get(c, 0)) for c in list(feat_cols) + ["mes"]]


def _make_logreg(C: float, l1_ratio: float = 0.0) -> LogisticRegression:
    if l1_ratio == 0.0:
        if _SKLEARN_GE_18:
            return LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs", max_iter=1000)
        return LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=1000)
    if _SKLEARN_GE_18:
        return LogisticRegression(
            C=C, l1_ratio=l1_ratio, solver="saga", max_iter=250, tol=2e-3, random_state=SEED
        )
    return LogisticRegression(
        penalty="elasticnet", C=C, l1_ratio=l1_ratio, solver="saga", max_iter=250, tol=2e-3, random_state=SEED
    )


def mk_logistic(feat_cols: list[str], C: float, l1_ratio: float = 0.0):
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), list(feat_cols)),
        ("mes", OneHotEncoder(handle_unknown="ignore"), ["mes"]),
    ])
    return make_pipeline(pre, _make_logreg(C=C, l1_ratio=l1_ratio))


def mk_spline_gam(feat_cols: list[str], n_knots: int, C: float):
    sp_cols = _get_spline_cols(feat_cols)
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
    return make_pipeline(pre, _make_logreg(C=C, l1_ratio=0.0))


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


def mk_xgb(max_depth: int, reg_lambda: float, n_classes: int = 3, seed: int = SEED):
    if XGBClassifier is None:
        raise ImportError("xgboost no esta instal·lat en aquest entorn")
    return XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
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


def make_model_from_spec(
    family: str,
    params: dict,
    feat_cols: list[str],
    target: str,
    n_classes: int = 3,
    seed: int = SEED,
):
    if family == "logistic":
        return mk_logistic(feat_cols, C=params["C"], l1_ratio=params.get("l1_ratio", 0.0))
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
    if family == "hgb_mono":
        return MonotonicCompetingHGB(
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            learning_rate=params.get("learning_rate", 0.05),
            l2_regularization=params.get("l2_regularization", 10.0),
            mono_cst_c1=_get_mono_cst(target, feat_cols),
            random_state=seed,
        )
    if family == "xgb":
        return mk_xgb(
            max_depth=params["max_depth"],
            reg_lambda=params["reg_lambda"],
            n_classes=n_classes,
            seed=seed,
        )
    raise ValueError(f"Familia desconeguda: {family}")


def _extract_metrics_dict(res: dict) -> dict[str, float]:
    keys = (
        "auc_3m", "ece_3m", "brier_3m",
        "auc_6m", "ece_6m", "brier_6m", "pred_6m", "obs_aj_6m",
        "auc_12m", "ece_12m", "brier_12m", "fold_std_auc_6m",
    )
    return {k: res[k] for k in keys if k in res}


def _select_best(rows: list[dict]) -> dict:
    """Maxim auc_6m en CV; en cas d'empat dins 0.001, menor ece_6m."""
    valid = [r for r in rows if np.isfinite(r.get("auc_6m", np.nan))]
    if not valid:
        return rows[0]
    best_auc = max(r["auc_6m"] for r in valid)
    near = [r for r in valid if r["auc_6m"] >= best_auc - 0.001]
    return min(
        near,
        key=lambda r: (
            r["ece_6m"] if np.isfinite(r.get("ece_6m", np.nan)) else 1e9,
            -r["auc_6m"],
        ),
    )


def _run_grid(
    target: str,
    family: str,
    param_list: list[dict],
    lm_sub: pd.DataFrame,
    feat_cols: list[str],
    n_jobs: int,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    def _eval_one(p: dict) -> tuple[dict, np.ndarray]:
        res = eval_cv_5fold(
            lambda p=p: make_model_from_spec(family, p, feat_cols, target, n_classes=3, seed=SEED),
            lm_sub,
            feat_cols,
            n_classes=3,
            causes=(1,),
        )
        p_key = json.dumps(p, sort_keys=True)
        row = {"target": target, "family": family, "params_json": p_key}
        row.update(p)
        row.update(_extract_metrics_dict(res))
        return row, res["oof"]

    outputs = Parallel(n_jobs=n_jobs)(delayed(_eval_one)(p) for p in param_list)
    rows = [r for r, _ in outputs]
    oof_map = {r["params_json"]: oof for r, oof in outputs}
    return rows, oof_map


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


def _eval_oof_subset_rows(
    target: str,
    model_name: str,
    subset: str,
    pred_cif: np.ndarray,
    df: pd.DataFrame,
    best_params_str: str,
    fold_std_6m: float = np.nan,
) -> list[dict]:
    rows = []
    for t in (3, 6, 12):
        pr = pred_cif[:, t - 1, 1]
        auc, n_ev = auc_t(pr, df, k=1, t=t)
        brier = brier_t(pr, df, k=1, t=t)
        ece, pm, oaj = calib_ece_aj(pr, df, k=1, t=t)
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
            "fold_std_auc_6m": fold_std_6m if t == 6 else np.nan,
            "best_params": best_params_str,
        })
    return rows


def _eval_oof_summary(oof: np.ndarray, df: pd.DataFrame, fold_std_6m: float = np.nan) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in (3, 6, 12):
        pr = oof[:, t - 1, 1]
        auc, _ = auc_t(pr, df, k=1, t=t)
        ece, pm, oaj = calib_ece_aj(pr, df, k=1, t=t)
        br = brier_t(pr, df, k=1, t=t)
        out[f"auc_{t}m"] = auc
        out[f"ece_{t}m"] = ece
        out[f"brier_{t}m"] = br
        if t == 6:
            out["pred_6m"] = pm
            out["obs_aj_6m"] = oaj
    out["fold_std_auc_6m"] = fold_std_6m
    return out


def run_individual_benchmark(
    target: str,
    feature_set_name: str,
    bundle: dict,
    out_target_dir: str,
    n_jobs: int,
) -> None:
    feat_cols = list(FEATURE_SETS[feature_set_name])
    lm_tr = build_landmarks(bundle, target=target, censor_mode="mid")
    assert lm_tr["fold"].isin([0, 1, 2, 3, 4]).all(), "Train ha de tenir fold en 0..4"
    lm_sub = lm_tr[feat_cols + ["fold", "T", "causa"]].copy()

    print(
        f"[{target} | {feature_set_name}] Landmarks train={len(lm_tr)} "
        f"({lm_tr['subject_id'].nunique()} pac, p={len(feat_cols)})",
        flush=True,
    )

    # 1. Grids 2D en 5-fold CV
    grid_logistic = [
        {"C": C, "l1_ratio": l1}
        for C in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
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
    oof_by_family_param: dict[str, dict[str, np.ndarray]] = {}

    for fam, plist in [
        ("logistic", grid_logistic),
        ("spline_gam", grid_spline),
        ("tree", grid_tree),
        ("hgb_struct", grid_hgb_struct),
    ]:
        print(f"  Grid {fam} ({len(plist)} configs)...", flush=True)
        rows, oof_map = _run_grid(target, fam, plist, lm_sub, feat_cols, n_jobs)
        rows_by_family[fam] = rows
        oof_by_family_param[fam] = oof_map
        all_grid_rows.extend(rows)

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
    print(
        f"  Grid hgb_reg ({len(grid_hgb_reg)} configs, "
        f"depth={best_hgb_struct['max_depth']}, leaf={best_hgb_struct['min_samples_leaf']})...",
        flush=True,
    )
    rows_hgb_reg, oof_hgb_reg = _run_grid(target, "hgb_reg", grid_hgb_reg, lm_sub, feat_cols, n_jobs)
    rows_by_family["hgb_reg"] = rows_hgb_reg
    oof_by_family_param["hgb_reg"] = oof_hgb_reg
    all_grid_rows.extend(rows_hgb_reg)

    best_hgb_reg = _select_best(rows_hgb_reg)
    grid_hgb_mono = [
        {
            "max_depth": int(best_hgb_reg["max_depth"]),
            "min_samples_leaf": int(best_hgb_reg["min_samples_leaf"]),
            "learning_rate": float(best_hgb_reg["learning_rate"]),
            "l2_regularization": float(best_hgb_reg["l2_regularization"]),
        },
        {
            "max_depth": 3,
            "min_samples_leaf": 500,
            "learning_rate": 0.05,
            "l2_regularization": 10.0,
        },
    ]
    print(f"  Eval hgb_mono ({len(grid_hgb_mono)} configs)...", flush=True)
    rows_hgb_mono, oof_hgb_mono = _run_grid(target, "hgb_mono", grid_hgb_mono, lm_sub, feat_cols, n_jobs)
    rows_by_family["hgb_mono"] = rows_hgb_mono
    oof_by_family_param["hgb_mono"] = oof_hgb_mono
    all_grid_rows.extend(rows_hgb_mono)

    has_xgb = XGBClassifier is not None
    if has_xgb:
        print(f"  Grid xgb ({len(grid_xgb)} configs)...", flush=True)
        rows_xgb, oof_xgb = _run_grid(target, "xgb", grid_xgb, lm_sub, feat_cols, n_jobs)
        rows_by_family["xgb"] = rows_xgb
        oof_by_family_param["xgb"] = oof_xgb
        all_grid_rows.extend(rows_xgb)
    else:
        print("  [AVIS] xgboost no instal·lat: s'omet la familia xgb en aquest entorn.", flush=True)

    pd.DataFrame(all_grid_rows).to_csv(os.path.join(out_target_dir, "grid_results.csv"), index=False)

    # 2. Plateau stability per familia
    stab_families = ["logistic", "spline_gam", "tree", "hgb_struct", "hgb_reg", "hgb_mono"] + (["xgb"] if has_xgb else [])
    stab_rows = []
    for fam in stab_families:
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

    # Millor config i OOF per familia
    best_rows = {
        "logistic": _select_best(rows_by_family["logistic"]),
        "spline_gam": _select_best(rows_by_family["spline_gam"]),
        "tree": _select_best(rows_by_family["tree"]),
        "hgb": _select_best(rows_by_family["hgb_struct"] + rows_by_family["hgb_reg"]),
        "hgb_mono": _select_best(rows_by_family["hgb_mono"]),
    }
    if has_xgb:
        best_rows["xgb"] = _select_best(rows_by_family["xgb"])

    best_params = {fam: json.loads(row["params_json"]) for fam, row in best_rows.items()}
    oof_best: dict[str, np.ndarray] = {}
    for fam, row in best_rows.items():
        src_fam = row["family"]
        oof_best[fam] = oof_by_family_param[src_fam][row["params_json"]]

    # 3. CV comparison + calibration deciles (sobre OOF de train)
    eval_fams = ["logistic", "spline_gam", "tree", "hgb", "hgb_mono"] + (["xgb"] if has_xgb else [])
    cv_comp_rows: list[dict] = []
    decile_rows: list[dict] = []

    for fam in eval_fams:
        pr = oof_best[fam]
        cv_comp_rows.extend(
            _eval_oof_subset_rows(
                target,
                fam,
                "all",
                pr,
                lm_tr,
                best_rows[fam]["params_json"],
                fold_std_6m=float(best_rows[fam]["fold_std_auc_6m"]),
            )
        )
        for hm in (6, 12):
            decile_rows.extend(_decile_rows(target, fam, "all", hm, pr[:, hm - 1, 1], lm_tr))

    # Baseline Lizio 2026 AF-PM (nomes gastro_proc, OOF train amb FVC% recent)
    if target == "gastro_proc":
        lz = (
            lm_tr["fvc_pct"].notna()
            & lm_tr["edat"].notna()
            & lm_tr["bulbar3"].notna()
            & (lm_tr["dies_fvc"] <= 120)
        ).to_numpy()
        if lz.sum() > 20:
            df_lz = lm_tr[lz]
            z = 3.324 + 0.073 * df_lz["edat"] - 0.694 * df_lz["bulbar3"] - 0.032 * df_lz["fvc_pct"]
            p_lz = (1.0 / (1.0 + np.exp(-z))).to_numpy()
            auc_lz, nev_lz = auc_t(p_lz, df_lz, k=1, t=6)
            br_lz = brier_t(p_lz, df_lz, k=1, t=6)
            ece_lz, pm_lz, oaj_lz = calib_ece_aj(p_lz, df_lz, k=1, t=6)
            cv_comp_rows.append({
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
                "fold_std_auc_6m": np.nan,
                "best_params": "{}",
            })
            decile_rows.extend(_decile_rows(target, "lizio_afpm", "amb_FVC", 6, p_lz, df_lz))
            for fam in eval_fams:
                pr_f = oof_best[fam][lz, 5, 1]
                auc_f, _ = auc_t(pr_f, df_lz, k=1, t=6)
                br_f = brier_t(pr_f, df_lz, k=1, t=6)
                ece_f, pm_f, _ = calib_ece_aj(pr_f, df_lz, k=1, t=6)
                cv_comp_rows.append({
                    "target": target,
                    "model": fam,
                    "subset": "amb_FVC",
                    "horizon_m": 6,
                    "n": len(df_lz),
                    "n_events": nev_lz,
                    "auc": auc_f,
                    "brier": br_f,
                    "ece_aj": ece_f,
                    "pred_mean": pm_f,
                    "obs_aj": oaj_lz,
                    "fold_std_auc_6m": np.nan,
                    "best_params": best_rows[fam]["params_json"],
                })

    # Baseline Ackrivo 2019 (vni_proc i vc50, OOF 5-fold CV en train)
    if target in ("vni_proc", "vc50"):
        lm_ack = lm_tr.copy()
        lm_ack["total_alsfrs"] = lm_ack["bulbar3"] + lm_ack["motor"] + lm_ack["disp"]
        lm_ack_sub = lm_ack[ACKRIVO_FEATS + ["fold", "T", "causa"]].copy()
        res_ack = eval_cv_5fold(
            lambda: mk_logistic(ACKRIVO_FEATS, C=0.05, l1_ratio=0.0),
            lm_ack_sub,
            ACKRIVO_FEATS,
            n_classes=3,
            causes=(1,),
        )
        oof_ack = res_ack["oof"]
        cv_comp_rows.extend(
            _eval_oof_subset_rows(
                target,
                "ackrivo_2019",
                "all",
                oof_ack,
                lm_tr,
                '{"C": 0.05, "l1_ratio": 0.0}',
                fold_std_6m=float(res_ack["fold_std_auc_6m"]),
            )
        )
        for hm in (6, 12):
            decile_rows.extend(_decile_rows(target, "ackrivo_2019", "all", hm, oof_ack[:, hm - 1, 1], lm_tr))

    pd.DataFrame(cv_comp_rows).to_csv(os.path.join(out_target_dir, "cv_comparison.csv"), index=False)
    pd.DataFrame(decile_rows).to_csv(os.path.join(out_target_dir, "cv_calibration_deciles.csv"), index=False)

    # 4. Parsimony ablation en 5-fold CV (logistic, spline_gam, hgb)
    dom = "menjar" if target in ("gastro_proc", "deglucio2", "pes5") else "respirar"
    pars_sets = list(dict.fromkeys([feature_set_name, f"clinical_core_{dom}", f"bedside_5_{dom}"]))
    pars_tasks = [
        (fs_name, fam)
        for fs_name in pars_sets
        for fam in ("logistic", "spline_gam", "hgb")
        if fs_name != feature_set_name
    ]

    def _run_pars_task(fs_name: str, fam: str) -> dict:
        fcols = list(FEATURE_SETS[fs_name])
        lm_fs = lm_tr[fcols + ["fold", "T", "causa"]].copy()
        res_fs = eval_cv_5fold(
            lambda fam=fam, fcols=fcols: make_model_from_spec(
                fam, best_params[fam], fcols, target, n_classes=3, seed=SEED
            ),
            lm_fs,
            fcols,
            n_classes=3,
            causes=(1,),
        )
        return {
            "target": target,
            "model": fam,
            "feature_set": fs_name,
            "n_features": len(fcols),
            **_extract_metrics_dict(res_fs),
        }

    pars_rows = []
    for fam in ("logistic", "spline_gam", "hgb"):
        pars_rows.append({
            "target": target,
            "model": fam,
            "feature_set": feature_set_name,
            "n_features": len(feat_cols),
            **_extract_metrics_dict(best_rows[fam]),
        })
    if pars_tasks:
        pars_rows.extend(Parallel(n_jobs=n_jobs)(delayed(_run_pars_task)(fs, fam) for fs, fam in pars_tasks))
    pd.DataFrame(pars_rows).to_csv(os.path.join(out_target_dir, "parsimony_ablation_cv.csv"), index=False)

    # 5. Multi-seed stability en 5-fold CV (seeds 0..4 per hgb, hgb_mono, xgb)
    ms_fams = ["hgb", "hgb_mono"] + (["xgb"] if has_xgb else [])
    ms_tasks = [(fam, s) for fam in ms_fams for s in range(5)]

    def _run_ms_task(fam: str, seed: int) -> dict:
        res_s = eval_cv_5fold(
            lambda fam=fam, seed=seed: make_model_from_spec(
                fam, best_params[fam], feat_cols, target, n_classes=3, seed=seed
            ),
            lm_sub,
            feat_cols,
            n_classes=3,
            causes=(1,),
        )
        return {
            "target": target,
            "model": fam,
            "row_type": "per_seed",
            "seed": str(seed),
            "auc_6m": res_s["auc_6m"],
            "auc_12m": res_s["auc_12m"],
            "ece_6m": res_s["ece_6m"],
            "brier_6m": res_s["brier_6m"],
            "fold_std_auc_6m": res_s["fold_std_auc_6m"],
        }

    ms_per_seed = Parallel(n_jobs=n_jobs)(delayed(_run_ms_task)(fam, s) for fam, s in ms_tasks)
    ms_rows: list[dict] = []
    for fam in ms_fams:
        fam_rows = [r for r in ms_per_seed if r["model"] == fam]
        ms_rows.extend(fam_rows)
        df_ms = pd.DataFrame(fam_rows)
        for stat_name, fn in [("summary_mean", np.mean), ("summary_std", lambda x: np.std(x, ddof=1))]:
            ms_rows.append({
                "target": target,
                "model": fam,
                "row_type": stat_name,
                "seed": stat_name.replace("summary_", ""),
                "auc_6m": float(fn(df_ms["auc_6m"])),
                "auc_12m": float(fn(df_ms["auc_12m"])),
                "ece_6m": float(fn(df_ms["ece_6m"])),
                "brier_6m": float(fn(df_ms["brier_6m"])),
                "fold_std_auc_6m": float(fn(df_ms["fold_std_auc_6m"])),
            })
    pd.DataFrame(ms_rows).to_csv(os.path.join(out_target_dir, "multiseed_stability_cv.csv"), index=False)

    # 6. Interval-censoring sensitivity en 5-fold CV (mid / hi / lo per logistic, spline_gam, hgb)
    cens_rows: list[dict] = []
    for fam in ("logistic", "spline_gam", "hgb"):
        cens_rows.append({
            "target": target,
            "model": fam,
            "censor_mode": "mid",
            "n_landmarks": len(lm_tr),
            **_extract_metrics_dict(best_rows[fam]),
        })

    cens_lms = {mode: build_landmarks(bundle, target=target, censor_mode=mode) for mode in ("hi", "lo")}

    def _run_cens_task(mode: str, fam: str) -> dict:
        lm_c = cens_lms[mode]
        lm_c_sub = lm_c[feat_cols + ["fold", "T", "causa"]].copy()
        res_c = eval_cv_5fold(
            lambda fam=fam: make_model_from_spec(
                fam, best_params[fam], feat_cols, target, n_classes=3, seed=SEED
            ),
            lm_c_sub,
            feat_cols,
            n_classes=3,
            causes=(1,),
        )
        return {
            "target": target,
            "model": fam,
            "censor_mode": mode,
            "n_landmarks": len(lm_c),
            **_extract_metrics_dict(res_c),
        }

    cens_tasks = [(mode, fam) for mode in ("hi", "lo") for fam in ("logistic", "spline_gam", "hgb")]
    cens_rows.extend(Parallel(n_jobs=n_jobs)(delayed(_run_cens_task)(m, f) for m, f in cens_tasks))
    pd.DataFrame(cens_rows).to_csv(os.path.join(out_target_dir, "censoring_sensitivity_cv.csv"), index=False)

    # 7. Subgroup robustness sobre OOF (6m i 12m)
    dfs_med = float(lm_tr["dfs_inici"].median())
    subgroups = [
        ("inici_bulbar==1", (lm_tr["inici_bulbar"] == 1).to_numpy()),
        ("inici_bulbar==0", (lm_tr["inici_bulbar"] == 0).to_numpy()),
        ("home==1", (lm_tr["home"] == 1).to_numpy()),
        ("home==0", (lm_tr["home"] == 0).to_numpy()),
        ("escala_R==1", (lm_tr["escala_R"] == 1).to_numpy()),
        ("escala_R==0", (lm_tr["escala_R"] == 0).to_numpy()),
        ("fast_progressor==1", (lm_tr["dfs_inici"].notna() & (lm_tr["dfs_inici"] > dfs_med)).to_numpy()),
        ("fast_progressor==0", (lm_tr["dfs_inici"].notna() & (lm_tr["dfs_inici"] <= dfs_med)).to_numpy()),
        ("primer_landmark==1", (lm_tr["primer_landmark"] == 1).to_numpy()),
        ("primer_landmark==0", (lm_tr["primer_landmark"] == 0).to_numpy()),
    ]
    sg_rows: list[dict] = []
    for sg_name, sg_mask in subgroups:
        df_sg = lm_tr[sg_mask]
        for fam in ("logistic", "spline_gam", "hgb", "hgb_mono"):
            pr_sg = oof_best[fam][sg_mask]
            for hm in (6, 12):
                pr_h = pr_sg[:, hm - 1, 1]
                auc_sg, nev_sg = auc_t(pr_h, df_sg, k=1, t=hm)
                br_sg = brier_t(pr_h, df_sg, k=1, t=hm)
                ece_sg, pm_sg, oaj_sg = calib_ece_aj(pr_h, df_sg, k=1, t=hm)
                sg_rows.append({
                    "target": target,
                    "model": fam,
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
    pd.DataFrame(sg_rows).to_csv(os.path.join(out_target_dir, "subgroup_robustness_cv.csv"), index=False)

    # 8. Explainability exports (nomes train / CV)
    # 8a. Logistic coefficients (causa 1 vs 0 across 5 folds)
    fold_arr = lm_tr["fold"].to_numpy(dtype=int)
    coef_folds = []
    for fold in range(5):
        Xtr_f, ytr_f = expandeix(lm_sub[fold_arr != fold], feat_cols, H=H)
        m_f = make_model_from_spec("logistic", best_params["logistic"], feat_cols, target, seed=SEED).fit(Xtr_f, ytr_f)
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

    # 8b. Spline partial effects (40 punts q05..q95 per SPLINE_COLS al mes 6 sobre train)
    Xtr_all, ytr_all = expandeix(lm_sub, feat_cols, H=H)
    best_sp_model = make_model_from_spec("spline_gam", best_params["spline_gam"], feat_cols, target, seed=SEED).fit(
        Xtr_all, ytr_all
    )
    sp_cls = list(best_sp_model.classes_)
    sp_i0, sp_i1 = sp_cls.index(0), sp_cls.index(1)
    med_row = lm_tr[feat_cols].median(numeric_only=True)
    sp_eff_rows = []
    for col in _get_spline_cols(feat_cols):
        vals = lm_tr[col].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        q05, q95 = np.quantile(vals, [0.05, 0.95])
        grid = np.linspace(q05, q95, 40)
        df_grid = pd.DataFrame([med_row.to_dict()] * len(grid))
        df_grid[col] = grid
        cif_g = cif(best_sp_model, df_grid, feat_cols, n_classes=3, H=6)[:, 5, 1]
        X_m6 = df_grid[feat_cols].copy()
        X_m6["mes"] = 6
        pr_m6 = best_sp_model.predict_proba(X_m6)
        p0 = np.clip(pr_m6[:, sp_i0], 1e-12, 1.0)
        p1 = np.clip(pr_m6[:, sp_i1], 1e-12, 1.0)
        for idx_pt, (v, c6, h6, lo6) in enumerate(zip(grid, cif_g, p1, np.log(p1 / p0))):
            sp_eff_rows.append({
                "target": target,
                "feature": col,
                "point_idx": idx_pt,
                "value": float(v),
                "cif_6m": float(c6),
                "hazard_1_m6": float(h6),
                "log_odds_1vs0_m6": float(lo6),
            })
    pd.DataFrame(sp_eff_rows).to_csv(os.path.join(out_target_dir, "spline_partial_effects.csv"), index=False)

    # 8c. Tree rules sobre train
    best_tree = make_model_from_spec("tree", best_params["tree"], feat_cols, target, seed=SEED).fit(Xtr_all, ytr_all)
    dt = best_tree.named_steps["decisiontreeclassifier"]
    fnames = feat_cols + ["mes"]
    if len(fnames) != dt.n_features_in_:
        fnames = [f"f{i}" for i in range(dt.n_features_in_)]
    rules_txt = export_text(dt, feature_names=fnames, decimals=3)
    with open(os.path.join(out_target_dir, "tree_rules.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"# target={target} | params={best_params['tree']}\n")
        fh.write(rules_txt)

    # 8d. HGB permutation importance sobre fold 0 val (max 3000 landmarks)
    Xtr_f0, ytr_f0 = expandeix(lm_sub[fold_arr != 0], feat_cols, H=H)
    m_hgb_f0 = make_model_from_spec("hgb", best_params["hgb"], feat_cols, target, seed=SEED).fit(Xtr_f0, ytr_f0)
    df_val0 = lm_sub[fold_arr == 0].reset_index(drop=True)
    rng = np.random.RandomState(SEED)
    if len(df_val0) > 3000:
        sub_idx = rng.choice(len(df_val0), size=3000, replace=False)
        lm_perm_base = df_val0.iloc[sub_idx].reset_index(drop=True)
    else:
        lm_perm_base = df_val0
    base_pred = cif(m_hgb_f0, lm_perm_base, feat_cols, n_classes=3, H=6)[:, 5, 1]
    base_auc, _ = auc_t(base_pred, lm_perm_base, k=1, t=6)
    imp_rows = []
    for col in feat_cols:
        drops = []
        lm_perm = lm_perm_base.copy()
        orig_col = lm_perm_base[col].to_numpy()
        for _ in range(5):
            lm_perm[col] = orig_col[rng.permutation(len(lm_perm_base))]
            pr_p = cif(m_hgb_f0, lm_perm, feat_cols, n_classes=3, H=6)[:, 5, 1]
            auc_p, _ = auc_t(pr_p, lm_perm_base, k=1, t=6)
            drops.append(base_auc - auc_p)
        imp_rows.append({
            "target": target,
            "feature": col,
            "base_auc_6m": base_auc,
            "importance_mean": float(np.nanmean(drops)),
            "importance_std": float(np.nanstd(drops, ddof=1)),
        })
    pd.DataFrame(imp_rows).sort_values("importance_mean", ascending=False).to_csv(
        os.path.join(out_target_dir, "hgb_perm_importance_cv.csv"), index=False
    )

    print(f"[{target}] Benchmark CV complet desat a {out_target_dir}", flush=True)


def run_joint_benchmark(
    target: str,
    feature_set_name: str,
    bundle: dict,
    out_target_dir: str,
    n_jobs: int,
) -> None:
    feat_cols = list(FEATURE_SETS[feature_set_name])
    lm_tr = build_landmarks(bundle, target=target, censor_mode="mid")
    assert lm_tr["fold"].isin([0, 1, 2, 3, 4]).all(), "Train ha de tenir fold en 0..4"
    lm_sub = lm_tr[feat_cols + ["fold", "T", "causa"]].copy()

    print(
        f"[{target} | {feature_set_name}] Landmarks train={len(lm_tr)} "
        f"({lm_tr['subject_id'].nunique()} pac, p={len(feat_cols)}, 4 classes)",
        flush=True,
    )

    specs: list[tuple[str, dict]] = [
        ("logistic", {"C": 0.03, "l1_ratio": 0.0}),
        ("spline_gam", {"n_knots": 4, "C": 0.05}),
        ("hgb", {"max_depth": 3, "min_samples_leaf": 500, "learning_rate": 0.05, "l2_regularization": 10.0}),
    ]
    if XGBClassifier is not None:
        specs.append(("xgb", {"max_depth": 4, "reg_lambda": 10.0}))
    else:
        print("  [AVIS] xgboost no instal·lat: s'omet xgb al model conjunt.", flush=True)

    def _eval_joint(fam: str, params: dict) -> tuple[str, dict]:
        res = eval_cv_5fold(
            lambda fam=fam, params=params: make_model_from_spec(
                fam, params, feat_cols, target, n_classes=4, seed=SEED
            ),
            lm_sub,
            feat_cols,
            n_classes=4,
            causes=(1, 2, 3),
        )
        return fam, res

    outputs = Parallel(n_jobs=min(n_jobs, len(specs)))(delayed(_eval_joint)(f, p) for f, p in specs)

    cause_names = {1: "nutricio", 2: "respiracio", 3: "mort"}
    joint_mask = ((lm_tr["causa"].isin([1, 2])) & (lm_tr["T"] <= 12.0)).to_numpy()
    y_resp_first = (lm_tr.loc[joint_mask, "causa"] == 2).astype(int).to_numpy()
    n_joint_12m = int(joint_mask.sum())
    n_resp_first = int((y_resp_first == 1).sum())
    n_nut_first = int((y_resp_first == 0).sum())

    res_rows: list[dict] = []
    dec_rows: list[dict] = []

    for fam, res in outputs:
        oof = res["oof"]
        if n_resp_first >= 10 and n_nut_first >= 10:
            c1_12 = oof[joint_mask, 11, 1]
            c2_12 = oof[joint_mask, 11, 2]
            score_rn = c2_12 / (c1_12 + c2_12 + 1e-9)
            resp_before_nut_auc = float(roc_auc_score(y_resp_first, score_rn))
        else:
            resp_before_nut_auc = np.nan

        for k in (1, 2, 3):
            ck = res["by_cause"][k]
            res_rows.append({
                "target": target,
                "feature_set": feature_set_name,
                "model": fam,
                "cause": k,
                "cause_name": cause_names[k],
                "auc_3m": ck["auc_3m"],
                "auc_6m": ck["auc_6m"],
                "auc_12m": ck["auc_12m"],
                "fold_std_auc_6m": ck["fold_std_auc_6m"],
                "ece_3m": ck["ece_3m"],
                "ece_6m": ck["ece_6m"],
                "ece_12m": ck["ece_12m"],
                "brier_3m": ck["brier_3m"],
                "brier_6m": ck["brier_6m"],
                "brier_12m": ck["brier_12m"],
                "pred_6m": ck["pred_6m"],
                "obs_aj_6m": ck["obs_aj_6m"],
                "resp_before_nut_auc_12m": resp_before_nut_auc,
                "n_resp_nut_12m": n_joint_12m,
                "n_resp_first_12m": n_resp_first,
                "n_nut_first_12m": n_nut_first,
            })
            for hm in (6, 12):
                dec_rows.extend(
                    _decile_rows(
                        target,
                        fam,
                        "all",
                        hm,
                        oof[:, hm - 1, k],
                        lm_tr,
                        cause=k,
                        cause_name=cause_names[k],
                    )
                )

    pd.DataFrame(res_rows).to_csv(os.path.join(out_target_dir, "joint_cv_results.csv"), index=False)
    pd.DataFrame(dec_rows).to_csv(os.path.join(out_target_dir, "joint_calibration_deciles.csv"), index=False)
    print(f"[{target}] Benchmark conjunt CV complet desat a {out_target_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp2: benchmark explicable i robustesa estrictament en 5-fold CV dins data_proc/train/."
    )
    ap.add_argument("--target", required=True, choices=list(ALL_TARGETS))
    ap.add_argument("--feature-set", default="v5_full", choices=list(FEATURE_SETS.keys()))
    ap.add_argument("--data-proc", default="data_proc")
    ap.add_argument("--out-dir", default="results/experiments/exp2_cv_benchmark")
    ap.add_argument("--n-jobs", type=int, default=20)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    train_dir = os.path.join(args.data_proc, "train")
    out_target_dir = os.path.join(args.out_dir, args.target)
    os.makedirs(out_target_dir, exist_ok=True)

    print(f"Carregant bundle de train des de: {train_dir} (NO es toca test)", flush=True)
    bundle = load_split_bundle(train_dir)
    assert bundle["pac"]["fold"].isin([0, 1, 2, 3, 4]).all(), "train ha de tenir fold en 0..4"

    if args.target in INDIVIDUAL_TARGETS:
        run_individual_benchmark(args.target, args.feature_set, bundle, out_target_dir, args.n_jobs)
    else:
        run_joint_benchmark(args.target, args.feature_set, bundle, out_target_dir, args.n_jobs)


if __name__ == "__main__":
    main()
