"""
train_voice.py - Entrenament dels models explicables de veu (VOC-ALS) i pont
quantitatiu cap al telemonitoratge entre visites a PRO-ACT.

Us:
    python src/train_voice.py --cache data_proc/vocals_wav_features.csv \
        --proact-models data_proc/models/final_models.joblib \
        --data-proc data_proc --out-dir results/voice \
        --models-out data_proc/models/voice_models.joblib
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.features_pipeline import (  # noqa: E402
    H,
    SEED,
    auc_t,
    brier_t,
    build_landmarks,
    calib_ece_aj,
    cif,
    load_split_bundle,
)
from src.train_final import MonotonicCompetingHGB  # noqa: E402, F401
from src.voice_features import build_vocals_dataset  # noqa: E402

warnings.filterwarnings("ignore")

_SKLEARN_GE_18 = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 8)
_EXCEL_PRAAT_RE = re.compile(r"^(meanF0Hz|stdevF0Hz|HNR|localJitter|localShimmer)_")

REGRESSION_BOUNDS: dict[str, tuple[float, float]] = {
    "q1_reg": (0.0, 4.0),
    "q3_reg": (0.0, 4.0),
    "bulbar3_reg": (0.0, 12.0),
    "fvc_reg": (0.0, 150.0),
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


# ------------------------------------------------------------------ Helpers de models VOC-ALS
def _make_logreg(C: float, l1_ratio: float = 0.0) -> LogisticRegression:
    """Crea una regressió logística regularitzada compatible amb sklearn anterior i posterior a la versió 1.8."""
    solver = "saga" if l1_ratio > 0 else "lbfgs"
    if _SKLEARN_GE_18:
        return LogisticRegression(
            C=C, l1_ratio=l1_ratio, solver=solver, max_iter=1500, tol=1e-2, random_state=SEED
        )
    if l1_ratio > 0:
        return LogisticRegression(
            penalty="elasticnet", l1_ratio=l1_ratio, C=C, solver="saga", max_iter=1500, tol=1e-2, random_state=SEED
        )
    return LogisticRegression(penalty="l2", C=C, solver="lbfgs", max_iter=1500, random_state=SEED)


def _make_pipeline(estimator: Any) -> Pipeline:
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)


def _infer_feature_cols(df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
    excel_praat_cols = [c for c in df.columns if _EXCEL_PRAAT_RE.match(c)]
    wav_dsp_cols = [c for c in df.columns if c.startswith(("vowel_", "ddk_")) or c == "mpt_to_age_ratio"]
    return excel_praat_cols + wav_dsp_cols, excel_praat_cols, wav_dsp_cols


def _clf_candidates(kind: str) -> list[tuple[dict[str, Any], Pipeline]]:
    if kind == "l2":
        return [
            ({"model": "LogisticL2", "C": C}, _make_pipeline(_make_logreg(C=C, l1_ratio=0.0)))
            for C in (0.01, 0.05, 0.1, 0.25, 0.5, 1.0)
        ]
    return [
        ({"model": "LogisticElasticNet", "C": C, "l1_ratio": l1}, _make_pipeline(_make_logreg(C=C, l1_ratio=l1)))
        for C in (0.05, 0.1, 0.25, 0.5)
        for l1 in (0.2, 0.5)
    ]


def _reg_candidates() -> list[tuple[dict[str, Any], Pipeline]]:
    cands: list[tuple[dict[str, Any], Pipeline]] = [
        ({"model": "Ridge", "alpha": a}, _make_pipeline(Ridge(alpha=a)))
        for a in (1.0, 5.0, 10.0, 50.0, 100.0)
    ]
    cands.extend(
        (
            {"model": "ElasticNet", "alpha": a, "l1_ratio": l1},
            _make_pipeline(ElasticNet(alpha=a, l1_ratio=l1, max_iter=3000, tol=1e-2, random_state=SEED)),
        )
        for a in (0.1, 0.5, 1.0)
        for l1 in (0.2, 0.5)
    )
    return cands


def _fit_cv_task(
    name: str,
    df_sub: pd.DataFrame,
    feature_cols: list[str],
    y: np.ndarray,
    task_type: str,
    cands: list[tuple[dict[str, Any], Pipeline]],
    clip_bounds: tuple[float, float] | None = None,
) -> tuple[Pipeline, dict[str, Any], dict[str, Any]]:
    """Tria hiperparàmetres amb validació creuada de cinc particions, recull prediccions fora de mostra i ajusta el model final amb totes les dades."""
    X = df_sub[feature_cols].apply(pd.to_numeric, errors="coerce").reset_index(drop=True)
    cv = (
        StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        if task_type == "clf"
        else KFold(n_splits=5, shuffle=True, random_state=SEED)
    )
    splits = list(cv.split(X, y))

    best_score = -np.inf
    best_params, best_pipe, best_oof = cands[0][0], cands[0][1], np.zeros(len(y), dtype=float)

    for params, pipe in cands:
        oof = np.empty(len(y), dtype=float)
        for tr_idx, va_idx in splits:
            m = clone(pipe).fit(X.iloc[tr_idx], y[tr_idx])
            if task_type == "clf":
                oof[va_idx] = m.predict_proba(X.iloc[va_idx])[:, 1]
            else:
                pred = m.predict(X.iloc[va_idx])
                if clip_bounds is not None:
                    pred = np.clip(pred, clip_bounds[0], clip_bounds[1])
                oof[va_idx] = pred

        score = float(roc_auc_score(y, oof)) if task_type == "clf" else -float(root_mean_squared_error(y, oof))
        if score > best_score:
            best_score = score
            best_params, best_pipe, best_oof = params, pipe, oof

    final_model = clone(best_pipe).fit(X, y)
    oof_pred = best_oof

    metrics: dict[str, Any] = {
        "target": name,
        "task_type": task_type,
        "n": int(len(y)),
        "best_params": best_params,
    }
    if task_type == "clf":
        metrics["n_pos"] = int(np.sum(y == 1))
        metrics["auc_oof"] = float(roc_auc_score(y, oof_pred))
        metrics["pr_auc_oof"] = float(average_precision_score(y, oof_pred))
        metrics["brier_oof"] = float(brier_score_loss(y, oof_pred))
    else:
        resid = y - oof_pred
        rho, pval = spearmanr(y, oof_pred)
        metrics["rmse_oof"] = float(root_mean_squared_error(y, oof_pred))
        metrics["mae_oof"] = float(mean_absolute_error(y, oof_pred))
        metrics["r2_oof"] = float(r2_score(y, oof_pred))
        metrics["sigma_resid"] = float(np.std(resid, ddof=1))
        metrics["spearman_rho"] = float(rho) if np.isfinite(rho) else np.nan
        metrics["spearman_p"] = float(pval) if np.isfinite(pval) else np.nan

    oof_payload = {
        "ids": df_sub["ID"].astype(str).tolist() if "ID" in df_sub.columns else list(range(len(y))),
        "y_true": y.astype(float),
        "y_pred": oof_pred,
        "metrics": metrics,
    }
    return final_model, oof_payload, metrics


def train_voice_bundle(df_vocals: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Entrena els vuit models VOC-ALS amb cinc particions en un sol nivell i desa el conjunt definitiu."""
    feature_cols, excel_praat_cols, wav_dsp_cols = _infer_feature_cols(df_vocals)
    if not feature_cols:
        raise ValueError("No s’han trobat columnes de variables acústiques a VOC-ALS.")

    df = df_vocals.copy()
    df["Category"] = df["Category"].astype(str).str.strip()
    df_als = df[df["Category"] == "ALS"].copy()
    df_all = df[df["Category"].isin(["ALS", "HC"])].copy()

    specs: list[tuple[str, pd.DataFrame, str, str, list[tuple[dict[str, Any], Pipeline]], tuple[float, float] | None]] = [
        ("swallowing_early", df_als, "Q3_Swallowing", "clf", _clf_candidates("elasticnet"), None),
        ("swallowing_need", df_als, "Q3_Swallowing", "clf", _clf_candidates("elasticnet"), None),
        ("speech_impairment", df_als, "Q1_Speech", "clf", _clf_candidates("elasticnet"), None),
        ("bulbar3_reg", df_als, "bulbar3", "reg", _reg_candidates(), REGRESSION_BOUNDS["bulbar3_reg"]),
        ("q1_reg", df_als, "Q1_Speech", "reg", _reg_candidates(), REGRESSION_BOUNDS["q1_reg"]),
        ("q3_reg", df_als, "Q3_Swallowing", "reg", _reg_candidates(), REGRESSION_BOUNDS["q3_reg"]),
        ("fvc_reg", df_als, "FVC%", "reg", _reg_candidates(), REGRESSION_BOUNDS["fvc_reg"]),
        ("als_vs_hc", df_all, "Category", "clf", _clf_candidates("l2"), None),
    ]

    models: dict[str, Pipeline] = {}
    oof_dict: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for name, sub_df, col, task_type, cands, bounds in specs:
        if col == "Category":
            valid = sub_df[col].isin(["ALS", "HC"])
            d_use = sub_df.loc[valid].reset_index(drop=True)
            y = (d_use[col] == "ALS").to_numpy(dtype=int)
        else:
            num_s = pd.to_numeric(sub_df[col], errors="coerce")
            valid = num_s.notna()
            d_use = sub_df.loc[valid].reset_index(drop=True)
            vals = num_s.loc[valid].to_numpy(dtype=float)
            if name == "swallowing_early":
                y = (vals <= 3.0).astype(int)
            elif name == "swallowing_need":
                y = (vals <= 2.0).astype(int)
            elif name == "speech_impairment":
                y = (vals <= 3.0).astype(int)
            else:
                y = vals

        model, oof_payload, metrics = _fit_cv_task(
            name=name,
            df_sub=d_use,
            feature_cols=feature_cols,
            y=y,
            task_type=task_type,
            cands=cands,
            clip_bounds=bounds,
        )
        models[name] = model
        oof_dict[name] = oof_payload
        summary_rows.append(metrics)

    sigmas = {
        "sigma_Q1": float(oof_dict["q1_reg"]["metrics"]["rmse_oof"]),
        "sigma_Q3": float(oof_dict["q3_reg"]["metrics"]["rmse_oof"]),
        "sigma_bulbar3": float(oof_dict["bulbar3_reg"]["metrics"]["rmse_oof"]),
        "sigma_fvc_pct": float(oof_dict["fvc_reg"]["metrics"]["rmse_oof"]),
    }

    bundle: dict[str, Any] = {
        "models": models,
        "feature_cols": feature_cols,
        "excel_praat_cols": excel_praat_cols,
        "wav_dsp_cols": wav_dsp_cols,
        "oof": oof_dict,
        "sigmas": sigmas,
        "regression_bounds": REGRESSION_BOUNDS,
        "seed": SEED,
    }
    return bundle, pd.DataFrame(summary_rows)


# ------------------------------------------------------------------ Funcio publica d'inferencia
def predict_from_voice(features_df: pd.DataFrame, bundle: dict[str, Any]) -> pd.DataFrame:
    """Prediu puntuacions bulbars, FVC% i probabilitats d’ELA i de dificultats de deglució a partir de la veu."""
    feature_cols: list[str] = bundle["feature_cols"]
    models: dict[str, Pipeline] = bundle["models"]
    bounds: dict[str, tuple[float, float]] = bundle.get("regression_bounds", REGRESSION_BOUNDS)

    X = features_df.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")

    def _clip_reg(key: str) -> np.ndarray:
        pred = models[key].predict(X)
        lo, hi = bounds[key]
        return np.clip(pred, lo, hi)

    return pd.DataFrame(
        {
            "P_swallowing_early": models["swallowing_early"].predict_proba(X)[:, 1],
            "P_swallowing_need": models["swallowing_need"].predict_proba(X)[:, 1],
            "P_speech_impairment": models["speech_impairment"].predict_proba(X)[:, 1],
            "Q1_hat": _clip_reg("q1_reg"),
            "Q3_hat": _clip_reg("q3_reg"),
            "bulbar3_hat": _clip_reg("bulbar3_reg"),
            "FVC_pct_hat": _clip_reg("fvc_reg"),
            "P_als": models["als_vs_hc"].predict_proba(X)[:, 1],
        },
        index=features_df.index,
    )


# ------------------------------------------------------------------ Pont quantitatiu Veu -> PRO-ACT
def _eval_proact_scenario(
    model: Any,
    lm_df: pd.DataFrame,
    feats: list[str],
    n_classes: int,
    cause_k: int,
    horizon_m: int,
    ref_pred: np.ndarray | None = None,
) -> dict[str, float]:
    pred_cif = cif(model, lm_df, feats, n_classes=n_classes, H=H)
    pr = pred_cif[:, horizon_m - 1, cause_k]
    auc, n_ev = auc_t(pr, lm_df, k=cause_k, t=horizon_m)
    ece, pm, oaj = calib_ece_aj(pr, lm_df, k=cause_k, t=horizon_m)
    br = brier_t(pr, lm_df, k=cause_k, t=horizon_m)
    rho = 1.0 if ref_pred is None else float(spearmanr(ref_pred, pr).statistic)
    return {
        "n": float(len(lm_df)),
        "n_events": float(n_ev),
        "auc_6m": float(auc),
        "ece_aj_6m": float(ece),
        "brier_6m": float(br),
        "pred_mean": float(pm),
        "obs_aj": float(oaj),
        "spearman_rho": rho,
        "pr": pr,
    }


def _perturb_col(df: pd.DataFrame, col: str, sigma: float, bounds: tuple[float, float], rng: np.random.Generator) -> None:
    if col not in df.columns:
        return
    mask = df[col].notna().to_numpy()
    if not mask.any():
        return
    vals = df.loc[mask, col].to_numpy(dtype=float) + rng.normal(0.0, sigma, size=int(mask.sum()))
    df.loc[mask, col] = np.clip(vals, bounds[0], bounds[1])


def run_voice_to_proact_bridge(
    voice_bundle: dict[str, Any],
    proact_models_path: str,
    data_proc_dir: str,
    out_dir: str,
    n_reps: int = 5,
) -> pd.DataFrame | None:
    """Simula el seguiment remot per veu a les visites de prova de PRO-ACT amb desviacions estàndard empíriques de VOC-ALS."""
    test_dir = os.path.join(data_proc_dir, "test")
    if not os.path.exists(proact_models_path) or not os.path.isdir(test_dir):
        print(
            f"[Bridge skip] No s'ha trobat {proact_models_path} o {test_dir}. "
            "Executa en un entorn amb final_models.joblib i data_proc/test/ per al pont PRO-ACT.",
            flush=True,
        )
        return None

    proact_bundle = joblib.load(proact_models_path)
    feats: list[str] = list(proact_bundle["features"])
    test_bundle = load_split_bundle(test_dir)
    sigmas: dict[str, float] = voice_bundle["sigmas"]

    eval_specs: list[tuple[str, str, str, int, str]] = []
    indiv = proact_bundle.get("individual", {})
    if "gastro_proc" in indiv:
        for mkey in ("hgb_mono", "xgb"):
            if mkey in indiv["gastro_proc"]:
                eval_specs.append(("gastro_proc", mkey, f"Gastrostomia ({mkey})", 3, 1))
    joint = proact_bundle.get("joint", {})
    if "joint_proc" in joint and "xgb" in joint["joint_proc"]:
        eval_specs.append(("joint_proc", "xgb", "Conjunt Nutricio (xgb)", 4, 1))
        eval_specs.append(("joint_proc", "xgb", "Conjunt VNI/Resp (xgb)", 4, 2))

    if not eval_specs:
        raise KeyError("No s'han trobat els models gastro_proc ni joint_proc dins final_models.joblib.")

    lm_cache: dict[str, pd.DataFrame] = {}
    rows: list[dict[str, Any]] = []
    bulbar_cols = ["Q1_Speech", "Q3_Swallowing", "bulbar3"]

    for target, mod_key, label, n_classes, cause_k in eval_specs:
        if target not in lm_cache:
            lm_cache[target] = build_landmarks(test_bundle, target=target, censor_mode="mid")
        lm_te = lm_cache[target]
        model = indiv[target][mod_key] if n_classes == 3 else joint[target][mod_key]

        # 1. Visita presencial completa
        res_pres = _eval_proact_scenario(model, lm_te, feats, n_classes=n_classes, cause_k=cause_k, horizon_m=6)
        pr_ref = res_pres.pop("pr")

        # 2. Sense avaluacio bulbar ni veu (Q1, Q3, bulbar3 -> NaN)
        lm_nobulb = lm_te.copy()
        for c in bulbar_cols:
            if c in lm_nobulb.columns:
                lm_nobulb[c] = np.nan
        res_nobulb = _eval_proact_scenario(
            model, lm_nobulb, feats, n_classes=n_classes, cause_k=cause_k, horizon_m=6, ref_pred=pr_ref
        )
        res_nobulb.pop("pr")

        # 3. Telemonitoratge veu (mitjana de n_reps repeticions amb soroll N(0, sigma) de VOC-ALS)
        tele_reps: list[dict[str, float]] = []
        tele_fvc_reps: list[dict[str, float]] = []
        for rep in range(n_reps):
            rng = np.random.default_rng(SEED + rep)
            lm_tele = lm_te.copy()
            _perturb_col(lm_tele, "Q1_Speech", sigmas["sigma_Q1"], (0.0, 4.0), rng)
            _perturb_col(lm_tele, "Q3_Swallowing", sigmas["sigma_Q3"], (0.0, 4.0), rng)
            _perturb_col(lm_tele, "bulbar3", sigmas["sigma_bulbar3"], (0.0, 12.0), rng)
            r_t = _eval_proact_scenario(
                model, lm_tele, feats, n_classes=n_classes, cause_k=cause_k, horizon_m=6, ref_pred=pr_ref
            )
            r_t.pop("pr")
            tele_reps.append(r_t)

            rng_fvc = np.random.default_rng(SEED + 100 + rep)
            lm_tele_fvc = lm_tele.copy()
            _perturb_col(lm_tele_fvc, "vc_pct", sigmas["sigma_fvc_pct"], (0.0, 150.0), rng_fvc)
            _perturb_col(lm_tele_fvc, "fvc_pct", sigmas["sigma_fvc_pct"], (0.0, 150.0), rng_fvc)
            r_tf = _eval_proact_scenario(
                model, lm_tele_fvc, feats, n_classes=n_classes, cause_k=cause_k, horizon_m=6, ref_pred=pr_ref
            )
            r_tf.pop("pr")
            tele_fvc_reps.append(r_tf)

        def _agg_reps(reps_list: list[dict[str, float]]) -> dict[str, float]:
            keys = reps_list[0].keys()
            out = {k: float(np.mean([d[k] for d in reps_list])) for k in keys}
            out["auc_6m_std"] = float(np.std([d["auc_6m"] for d in reps_list], ddof=1)) if len(reps_list) > 1 else 0.0
            out["ece_aj_6m_std"] = (
                float(np.std([d["ece_aj_6m"] for d in reps_list], ddof=1)) if len(reps_list) > 1 else 0.0
            )
            return out

        res_tele = _agg_reps(tele_reps)
        res_tele_fvc = _agg_reps(tele_fvc_reps)

        denom = res_pres["auc_6m"] - res_nobulb["auc_6m"]
        rec_pct = 100.0 * (res_tele["auc_6m"] - res_nobulb["auc_6m"]) / denom if denom > 1e-6 else np.nan
        rec_fvc_pct = 100.0 * (res_tele_fvc["auc_6m"] - res_nobulb["auc_6m"]) / denom if denom > 1e-6 else np.nan

        for scen_name, res_dict, rec in [
            ("visita_presencial_completa", res_pres, 100.0),
            ("telemonitoratge_veu", res_tele, rec_pct),
            ("telemonitoratge_veu_amb_vc", res_tele_fvc, rec_fvc_pct),
            ("sense_bulbar_ni_veu", res_nobulb, 0.0),
        ]:
            rows.append({
                "target": target,
                "model": mod_key,
                "label": label,
                "cause_k": cause_k,
                "scenario": scen_name,
                "n_reps": n_reps if "telemonitoratge" in scen_name else 1,
                "auc_recovery_pct": rec,
                "sigma_Q1": sigmas["sigma_Q1"],
                "sigma_Q3": sigmas["sigma_Q3"],
                "sigma_bulbar3": sigmas["sigma_bulbar3"],
                "sigma_fvc_pct": sigmas["sigma_fvc_pct"],
                **res_dict,
            })

    bridge_df = pd.DataFrame(rows)
    bridge_csv = os.path.join(out_dir, "voice_to_proact_bridge.csv")
    bridge_df.to_csv(bridge_csv, index=False)
    plot_voice_proact_bridge(bridge_df, os.path.join(out_dir, "plots"))
    return bridge_df


def plot_voice_proact_bridge(bridge_df: pd.DataFrame, plots_dir: str) -> None:
    """Compara l’AUC i l’ECE-AJ a sis mesos en els escenaris presencial, remot per veu i sense informació bulbar."""
    os.makedirs(plots_dir, exist_ok=True)
    scenarios = [
        ("visita_presencial_completa", "Presencial", "#1b9e77"),
        ("telemonitoratge_veu", "Telemonitoratge Veu", "#7570b3"),
        ("sense_bulbar_ni_veu", "Sense avaluació bulbar", "#d95f02"),
    ]
    sub = bridge_df[bridge_df["scenario"].isin([s[0] for s in scenarios])].copy()
    # Evitar duplicar gastro_proc si hi ha hgb_mono i xgb: prioritzar hgb_mono per gastro_proc
    if ((sub["target"] == "gastro_proc") & (sub["model"] == "hgb_mono")).any():
        sub = sub[~((sub["target"] == "gastro_proc") & (sub["model"] != "hgb_mono"))].copy()

    labels = list(dict.fromkeys(sub["label"].tolist()))
    x = np.arange(len(labels))
    w = 0.25

    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for ax, metric, title, ylabel in [
        (axs[0], "auc_6m", "Discriminació a 6 mesos (AUC)", "AUC 6m"),
        (axs[1], "ece_aj_6m", "Error de calibració a 6 mesos (ECE-AJ)", "ECE-AJ 6m (menor = millor)"),
    ]:
        for idx, (s_key, s_lbl, col) in enumerate(scenarios):
            vals = []
            for lbl in labels:
                row = sub[(sub["label"] == lbl) & (sub["scenario"] == s_key)]
                vals.append(float(row[metric].iloc[0]) if not row.empty else np.nan)
            bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=col, label=s_lbl, alpha=0.9)
            for b, v in zip(bars, vals):
                if np.isfinite(v):
                    fmt = f"{v:.3f}" if metric == "auc_6m" else f"{v:.4f}"
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        b.get_height(),
                        fmt,
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=10, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        if metric == "auc_6m":
            ymin = max(0.5, float(np.nanmin(sub[metric]) - 0.06))
            ax.set_ylim(ymin, min(1.0, float(np.nanmax(sub[metric]) + 0.05)))
        else:
            ax.set_ylim(0.0, float(np.nanmax(sub[metric]) * 1.25 + 0.005))

    handles, leg_labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.99))
    fig.suptitle(
        "Pont Veu (VOC-ALS) → PRO-ACT: recuperació predictiva mitjançant telemonitoratge",
        fontsize=11.5,
        fontweight="bold",
        y=1.04,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(os.path.join(plots_dir, "fig_voice_proact_bridge.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ CLI
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Entrena models VOC-ALS i avalua el pont Veu -> PRO-ACT.")
    ap.add_argument("--cache", default="data_proc/vocals_wav_features.csv", help="CSV cache de features VOC-ALS")
    ap.add_argument("--vocals-dir", default="data/VOC-ALS_Synapse", help="Directori VOC-ALS si cal extreure features")
    ap.add_argument("--xlsx-path", default=None, help="Ruta opcional a VOC-ALS.xlsx")
    ap.add_argument("--proact-models", default="data_proc/models/final_models.joblib", help="Joblib models PRO-ACT")
    ap.add_argument("--data-proc", default="data_proc", help="Directori data_proc amb split test/")
    ap.add_argument("--out-dir", default="results/voice", help="Directori de sortida de metriques i grafics")
    ap.add_argument("--models-out", default="data_proc/models/voice_models.joblib", help="Ruta sortida joblib de veu")
    ap.add_argument("--n-jobs", type=int, default=8, help="Workers per a extraccio .wav si no existeix cache")
    ap.add_argument("--n-reps", type=int, default=5, help="Repeticions Monte Carlo pel pont Veu -> PRO-ACT")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    models_dir = os.path.dirname(os.path.abspath(args.models_out))
    if models_dir:
        os.makedirs(models_dir, exist_ok=True)

    cache_path = Path(args.cache)
    if cache_path.exists():
        print(f"Carregant cache VOC-ALS: {cache_path}", flush=True)
        df_vocals = pd.read_csv(cache_path)
    else:
        print(f"Cache {cache_path} no trobat. Extraient features amb src/voice_features.py...", flush=True)
        df_vocals, _, _ = build_vocals_dataset(
            vocals_dir=args.vocals_dir, xlsx_path=args.xlsx_path, n_jobs=args.n_jobs
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df_vocals.to_csv(cache_path, index=False)

    bundle, cv_df = train_voice_bundle(df_vocals)
    joblib.dump(bundle, args.models_out)
    cv_csv = os.path.join(args.out_dir, "voice_cv_metrics.csv")
    cv_df.to_csv(cv_csv, index=False)

    print("\n=== Resum OOF (5-fold CV) Mòdul de Veu VOC-ALS ===", flush=True)
    for _, r in cv_df.iterrows():
        if r["task_type"] == "clf":
            print(
                f"  {r['target']:18s} | n={int(r['n']):3d} (pos={int(r['n_pos']):3d}) | "
                f"AUC={r['auc_oof']:.3f} | PR-AUC={r['pr_auc_oof']:.3f} | Brier={r['brier_oof']:.3f}",
                flush=True,
            )
        else:
            print(
                f"  {r['target']:18s} | n={int(r['n']):3d} | RMSE={r['rmse_oof']:.3f} | "
                f"MAE={r['mae_oof']:.3f} | R2={r['r2_oof']:.3f} | rho={r['spearman_rho']:.3f}",
                flush=True,
            )
    print(f"Sigmas OOF: {bundle['sigmas']}", flush=True)
    print(f"Models de veu desats a {args.models_out}", flush=True)

    # Self-check de predict_from_voice
    preds_check = predict_from_voice(df_vocals.head(5), bundle)
    expected_cols = [
        "P_swallowing_early",
        "P_swallowing_need",
        "P_speech_impairment",
        "Q1_hat",
        "Q3_hat",
        "bulbar3_hat",
        "FVC_pct_hat",
        "P_als",
    ]
    assert list(preds_check.columns) == expected_cols
    assert preds_check.notna().all().all()

    bridge_df = run_voice_to_proact_bridge(
        voice_bundle=bundle,
        proact_models_path=args.proact_models,
        data_proc_dir=args.data_proc,
        out_dir=args.out_dir,
        n_reps=args.n_reps,
    )
    if bridge_df is not None:
        print("\n=== Pont Veu -> PRO-ACT (test 6m) ===", flush=True)
        for _, r in bridge_df.iterrows():
            print(
                f"  {r['label']:24s} | {r['scenario']:26s} | AUC={r['auc_6m']:.3f} | "
                f"ECE={r['ece_aj_6m']:.4f} | rho={r['spearman_rho']:.3f} | rec={r['auc_recovery_pct']:.1f}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
