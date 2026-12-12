"""
exp4_voice_benchmark_cv.py - Benchmark del Mòdul de Veu (VOC-ALS: 1.224 .wav + VOC-ALS.xlsx).

Evalua 7 tasques clíniques (5 classificació binària, 2 regressió contínua) amb
Repeated 5x5-fold CV per participant ID (imputació + escalat estrictament dins
de cada fold via Pipeline), ablació de blocs (excel_praat vs wav_dsp vs combined
vs combined_demo), grids 2D per heatmaps de robustesa i tests de permutació (n=100).

Ús:
    python experiments/exp4_voice_benchmark_cv.py \
        --vocals-dir data/VOC-ALS_Synapse \
        --cache data_proc/vocals_wav_features.csv \
        --out-dir results/voice \
        --n-jobs 20
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    import seaborn as sns
except ImportError:
    sns = None

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.voice_features import build_vocals_dataset  # noqa: E402

warnings.filterwarnings("ignore")

SEED = 42
N_PERM = 100
_SKLEARN_GE_18 = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 8)
_IMPUTER_KEEP_EMPTY = "keep_empty_features" in SimpleImputer.__init__.__code__.co_varnames

FEATURE_BLOCKS = ("excel_praat", "wav_dsp", "combined", "combined_demo")

CLF_TASKS = (
    "swallowing_need",
    "swallowing_early",
    "speech_impairment",
    "fvc_low70",
    "als_vs_hc",
)
REG_TASKS = ("bulbar3_reg", "fvc_reg")
ALL_TASKS = CLF_TASKS + REG_TASKS
MAIN_PERM_TASKS = (
    "swallowing_early",
    "swallowing_need",
    "speech_impairment",
    "fvc_low70",
    "bulbar3_reg",
    "fvc_reg",
)
TOP_COEF_TASKS = ("swallowing_early", "swallowing_need", "speech_impairment", "fvc_reg")

TASK_LABELS = {
    "swallowing_need": "Deglució <= 2 (necessitat)",
    "swallowing_early": "Deglució <= 3 (disfàgia primerenca)",
    "speech_impairment": "Parla <= 3 (afectació parla)",
    "fvc_low70": "FVC% < 70%",
    "als_vs_hc": "ELA vs Controls (qualitat)",
    "bulbar3_reg": "Bulbar3 (0–12)",
    "fvc_reg": "FVC% (contínua)",
}

BLOCK_LABELS = {
    "excel_praat": "Excel Praat (55)",
    "wav_dsp": ".wav DSP",
    "combined": "Combinat",
    "combined_demo": "Combinat + Edat/Sexe",
}

LOGISTIC_GRID = [
    {"C": c, "l1_ratio": l1}
    for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
    for l1 in (0.0, 0.25, 0.5, 0.75, 1.0)
]
RF_GRID = [
    {"max_depth": d, "min_samples_leaf": m}
    for d in (2, 3, 4, 6)
    for m in (3, 5, 10, 15)
]
ELASTICNET_GRID = [
    {"alpha": a, "l1_ratio": l1}
    for a in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
    for l1 in (0.0, 0.25, 0.5, 0.75, 1.0)
]


def _make_imputer() -> SimpleImputer:
    if _IMPUTER_KEEP_EMPTY:
        return SimpleImputer(strategy="median", keep_empty_features=True)
    return SimpleImputer(strategy="median")


def _make_estimator(task_type: str, model_family: str, params: dict):
    if task_type == "clf":
        if model_family == "logistic_en":
            c_val = float(params["C"])
            l1 = float(params["l1_ratio"])
            if l1 == 0.0:
                if _SKLEARN_GE_18:
                    return LogisticRegression(C=c_val, l1_ratio=0.0, solver="lbfgs", max_iter=1000)
                return LogisticRegression(penalty="l2", C=c_val, solver="lbfgs", max_iter=1000)
            if _SKLEARN_GE_18:
                return LogisticRegression(
                    C=c_val, l1_ratio=l1, solver="saga", max_iter=1000, random_state=SEED
                )
            return LogisticRegression(
                penalty="elasticnet", C=c_val, l1_ratio=l1, solver="saga", max_iter=1000, random_state=SEED
            )
        if model_family == "rf_small":
            return RandomForestClassifier(
                n_estimators=200,
                max_depth=int(params["max_depth"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                class_weight="balanced",
                random_state=SEED,
                n_jobs=1,
            )
    else:
        if model_family == "elasticnet":
            return ElasticNet(
                alpha=float(params["alpha"]),
                l1_ratio=float(params["l1_ratio"]),
                max_iter=2000,
                random_state=SEED,
            )
        if model_family == "rf_reg":
            return RandomForestRegressor(
                n_estimators=200,
                max_depth=int(params["max_depth"]),
                min_samples_leaf=int(params["min_samples_leaf"]),
                random_state=SEED,
                n_jobs=1,
            )
    raise ValueError(f"Model desconegut: {task_type}/{model_family}")


def _make_pipeline(task_type: str, model_family: str, params: dict) -> Pipeline:
    return Pipeline([
        ("imputer", _make_imputer()),
        ("scaler", StandardScaler()),
        ("model", _make_estimator(task_type, model_family, params)),
    ])


def load_or_build_dataset(
    vocals_dir: str, cache_path: str | None, n_jobs: int
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Carrega el dataset cachejat si existeix; altrament executa build_vocals_dataset i guarda caché."""
    req_clinical = {"Category", "Age", "Sex", "FVC%", "Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "bulbar3"}
    if cache_path and os.path.exists(cache_path):
        meta_path = cache_path + ".meta.json"
        cached = pd.read_csv(cache_path)
        if os.path.exists(meta_path) and req_clinical.issubset(cached.columns):
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            excel_cols = [c for c in meta.get("excel_praat_cols", []) if c in cached.columns]
            wav_cols = [c for c in meta.get("wav_dsp_cols", []) if c in cached.columns]
            if excel_cols and wav_cols:
                print(f"[CACHE] Carregat {cache_path} ({len(cached)} files, {len(excel_cols)} Excel, {len(wav_cols)} WAV)", flush=True)
                return cached, excel_cols, wav_cols
        if req_clinical.issubset(cached.columns):
            excel_cols = [
                c for c in cached.columns
                if re.match(r"^(meanF0Hz|stdevF0Hz|HNR|localJitter|localShimmer)_", c)
            ]
            wav_cols = [
                c for c in cached.columns
                if c.startswith(("vowel_", "ddk_")) or c == "mpt_to_age_ratio"
            ]
            assert not any(
                k in c for c in (excel_cols + wav_cols)
                for k in ("ALSFRS", "Swallow", "Speech", "FVC", "PUMNS", "MRC", "King", "bulbar3")
            ), "Fuga de variables cliniques detectada als predictors acoustics!"
            if excel_cols and wav_cols:
                print(f"[CACHE] Carregat {cache_path} ({len(cached)} files, {len(excel_cols)} Excel, {len(wav_cols)} WAV)", flush=True)
                return cached, excel_cols, wav_cols

    print(f"[EXTRACT] Executant build_vocals_dataset({vocals_dir}, n_jobs={n_jobs})...", flush=True)
    df, excel_cols, wav_cols = build_vocals_dataset(vocals_dir, xlsx_path=None, n_jobs=n_jobs)
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        df.to_csv(cache_path, index=False)
        with open(cache_path + ".meta.json", "w", encoding="utf-8") as fh:
            json.dump({"excel_praat_cols": excel_cols, "wav_dsp_cols": wav_cols}, fh, indent=2)
        print(f"[CACHE] Guardat {cache_path}", flush=True)
    return df, excel_cols, wav_cols


def prepare_dataframe(
    df: pd.DataFrame, excel_cols: list[str], wav_cols: list[str]
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Normalitza ID, Category, Age, Sex_num i converteix totes les features a float64."""
    out = df.copy()
    if "ID" in out.columns:
        out = out.drop_duplicates(subset=["ID"]).reset_index(drop=True)
    out["Category"] = out["Category"].astype(str).str.strip().str.upper()

    for c in ("Age", "FVC%", "Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "bulbar3", "ALSFRS_R_Total"):
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    if "Sex" in out.columns:
        if pd.api.types.is_numeric_dtype(out["Sex"]):
            out["Sex_num"] = pd.to_numeric(out["Sex"], errors="coerce")
        else:
            s_norm = out["Sex"].astype(str).str.strip().str.upper()
            out["Sex_num"] = s_norm.map({"M": 1.0, "MALE": 1.0, "H": 1.0, "1": 1.0, "F": 0.0, "FEMALE": 0.0, "D": 0.0, "0": 0.0})
    else:
        out["Sex_num"] = np.nan

    all_feat = list(dict.fromkeys(excel_cols + wav_cols))
    for c in all_feat:
        out[c] = pd.to_numeric(out[c], errors="coerce").replace([np.inf, -np.inf], np.nan)

    excel_clean = [c for c in excel_cols if c in out.columns and out[c].notna().any()]
    wav_clean = [c for c in wav_cols if c in out.columns and out[c].notna().any()]
    return out, excel_clean, wav_clean


def build_task_data(
    df: pd.DataFrame, task: str, feature_cols: list[str]
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]], str]:
    """Construeix (X, y, splits, task_type) sense fuga entre folds i sense NaNs al target."""
    if task == "als_vs_hc":
        sub = df[df["Category"].isin(["ALS", "HC"])].copy()
        y_ser = (sub["Category"] == "ALS").astype(int)
        task_type = "clf"
    else:
        sub = df[df["Category"] == "ALS"].copy()
        if task == "swallowing_need":
            sub = sub.dropna(subset=["Q3_Swallowing"])
            y_ser = (sub["Q3_Swallowing"] <= 2).astype(int)
            task_type = "clf"
        elif task == "swallowing_early":
            sub = sub.dropna(subset=["Q3_Swallowing"])
            y_ser = (sub["Q3_Swallowing"] <= 3).astype(int)
            task_type = "clf"
        elif task == "speech_impairment":
            sub = sub.dropna(subset=["Q1_Speech"])
            y_ser = (sub["Q1_Speech"] <= 3).astype(int)
            task_type = "clf"
        elif task == "fvc_low70":
            sub = sub.dropna(subset=["FVC%"])
            y_ser = (sub["FVC%"] < 70.0).astype(int)
            task_type = "clf"
        elif task == "bulbar3_reg":
            sub = sub.dropna(subset=["bulbar3"])
            y_ser = sub["bulbar3"].astype(float)
            task_type = "reg"
        elif task == "fvc_reg":
            sub = sub.dropna(subset=["FVC%"])
            y_ser = sub["FVC%"].astype(float)
            task_type = "reg"
        else:
            raise ValueError(f"Tasca desconeguda: {task}")

    X = sub[feature_cols].to_numpy(dtype=float)
    y = y_ser.to_numpy()
    if task_type == "clf":
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
        splits = list(cv.split(X, y))
    else:
        cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
        splits = list(cv.split(X))
    return X, y, splits, task_type


def _eval_cv_config(
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    task_type: str,
    model_family: str,
    params: dict,
    return_coefs: bool = False,
) -> tuple[dict, np.ndarray | None]:
    """Avalua una configuració al llarg dels 25 folds (5x5 CV)."""
    fold_metrics = []
    coefs = []
    for tr_idx, te_idx in splits:
        pipe = _make_pipeline(task_type, model_family, params)
        pipe.fit(X[tr_idx], y[tr_idx])
        if task_type == "clf":
            prob = pipe.predict_proba(X[te_idx])[:, 1]
            y_te = y[te_idx]
            roc = roc_auc_score(y_te, prob) if len(np.unique(y_te)) > 1 else np.nan
            pr = average_precision_score(y_te, prob) if len(np.unique(y_te)) > 1 else np.nan
            brier = brier_score_loss(y_te, prob)
            bal = balanced_accuracy_score(y_te, (prob >= 0.5).astype(int))
            fold_metrics.append((roc, pr, brier, bal))
        else:
            pred = pipe.predict(X[te_idx])
            y_te = y[te_idx]
            mae = mean_absolute_error(y_te, pred)
            rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
            rho = float(spearmanr(y_te, pred).statistic) if np.std(pred) > 1e-12 else 0.0
            if not np.isfinite(rho):
                rho = 0.0
            r2 = r2_score(y_te, pred)
            fold_metrics.append((mae, rmse, rho, r2))

        if return_coefs:
            est = pipe.named_steps["model"]
            c = est.coef_.ravel() if hasattr(est, "coef_") else np.zeros(X.shape[1])
            coefs.append(c)

    arr = np.asarray(fold_metrics, dtype=float)
    if task_type == "clf":
        names = ("roc_auc", "pr_auc", "brier", "bal_acc")
    else:
        names = ("mae", "rmse", "spearman_rho", "r2")

    res = {}
    for i, nm in enumerate(names):
        col = arr[:, i]
        res[f"{nm}_mean"] = float(np.nanmean(col))
        res[f"{nm}_std"] = float(np.nanstd(col, ddof=1)) if np.isfinite(col).sum() > 1 else 0.0

    coef_mat = np.vstack(coefs) if return_coefs and coefs else None
    return res, coef_mat


def _run_grid_item(
    task: str,
    block: str,
    task_type: str,
    model_family: str,
    params: dict,
    X: np.ndarray,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    metrics, _ = _eval_cv_config(X, y, splits, task_type, model_family, params, return_coefs=False)
    row = {
        "task": task,
        "task_type": task_type,
        "feature_block": block,
        "n_samples": int(len(y)),
        "n_positives": int(np.sum(y)) if task_type == "clf" else np.nan,
        "n_features": int(X.shape[1]),
        "model_family": model_family,
        "params_json": json.dumps(params, sort_keys=True),
        **params,
        **metrics,
    }
    return row


def _run_single_perm(
    perm_idx: int,
    X: np.ndarray,
    y: np.ndarray,
    task_type: str,
    model_family: str,
    params: dict,
) -> float:
    rng = np.random.default_rng(SEED + 1000 + perm_idx)
    y_perm = rng.permutation(y)
    if task_type == "clf":
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
        splits = list(cv.split(X, y_perm))
        metrics, _ = _eval_cv_config(X, y_perm, splits, task_type, model_family, params)
        return metrics["roc_auc_mean"]
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    splits = list(cv.split(X))
    metrics, _ = _eval_cv_config(X, y_perm, splits, task_type, model_family, params)
    return metrics["spearman_rho_mean"]


def _select_best_row(sub: pd.DataFrame, task_type: str) -> pd.Series:
    if task_type == "clf":
        return sub.sort_values(["roc_auc_mean", "brier_mean"], ascending=[False, True]).iloc[0]
    return sub.sort_values(["spearman_rho_mean", "rmse_mean"], ascending=[False, True]).iloc[0]


def _draw_heatmap(
    ax: plt.Axes,
    mat: pd.DataFrame,
    title: str,
    row_label: str,
    col_label: str,
    cmap: str,
    best_mode: str,
) -> None:
    vals = mat.to_numpy(dtype=float)
    if sns is not None:
        sns.heatmap(
            mat,
            ax=ax,
            annot=True,
            fmt=".3f",
            cmap=cmap,
            cbar_kws={"shrink": 0.85},
            annot_kws={"size": 8},
        )
    else:
        im = ax.imshow(vals, cmap=cmap, aspect="auto")
        plt.colorbar(im, ax=ax, shrink=0.85)
        ax.set_xticks(np.arange(len(mat.columns)))
        ax.set_xticklabels([str(v) for v in mat.columns])
        ax.set_yticks(np.arange(len(mat.index)))
        ax.set_yticklabels([str(v) for v in mat.index])
        vmin = float(np.nanmin(vals)) if np.isfinite(vals).any() else 0.0
        vmax = float(np.nanmax(vals)) if np.isfinite(vals).any() else 1.0
        mid = 0.5 * (vmin + vmax)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                if np.isfinite(v):
                    col = "white" if v > mid and cmap in ("YlGnBu", "YlOrRd") else "black"
                    ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color=col)
    if np.isfinite(vals).any():
        idx = int(np.nanargmax(vals) if best_mode == "max" else np.nanargmin(vals))
        bi, bj = np.unravel_index(idx, vals.shape)
        offset = 0.0 if sns is not None else -0.5
        ax.add_patch(Rectangle((bj + offset, bi + offset), 1, 1, fill=False, edgecolor="#111111", lw=2.2))
    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_xlabel(col_label)
    ax.set_ylabel(row_label)


def plot_ablation(ablation_df: pd.DataFrame, plots_dir: str) -> None:
    """Genera fig_voice_ablation.png comparant Excel vs .wav vs Combinat per tasca."""
    best_per_block = []
    for (task, block), grp in ablation_df.groupby(["task", "feature_block"], sort=False):
        ttype = grp["task_type"].iloc[0]
        best_per_block.append(_select_best_row(grp, ttype))
    bdf = pd.DataFrame(best_per_block)

    clf_t = [t for t in CLF_TASKS if t in set(bdf["task"])]
    reg_t = [t for t in REG_TASKS if t in set(bdf["task"])]
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [len(clf_t), max(2, len(reg_t))]})
    colors = {
        "excel_praat": "#4575b4",
        "wav_dsp": "#f46d43",
        "combined": "#1a9850",
        "combined_demo": "#762a83",
    }

    for ax, tasks, metric, ylabel, title in [
        (axs[0], clf_t, "roc_auc", "ROC-AUC (5×5 CV, mitjana ± DE)", "Classificació clínica (millor model per bloc)"),
        (axs[1], reg_t, "spearman_rho", "Spearman ρ (5×5 CV, mitjana ± DE)", "Regressió contínua (millor model per bloc)"),
    ]:
        x = np.arange(len(tasks))
        w = 0.19
        for bi, blk in enumerate(FEATURE_BLOCKS):
            sub = bdf[(bdf["feature_block"] == blk) & (bdf["task"].isin(tasks))].set_index("task").reindex(tasks)
            means = sub[f"{metric}_mean"].to_numpy(dtype=float)
            stds = sub[f"{metric}_std"].to_numpy(dtype=float)
            ax.bar(
                x + (bi - 1.5) * w,
                means,
                width=w,
                yerr=stds,
                capsize=2.5,
                color=colors[blk],
                alpha=0.9,
                label=BLOCK_LABELS[blk],
            )
        if metric == "roc_auc":
            ax.axhline(0.5, ls="--", color="0.45", lw=1.0)
            ax.set_ylim(0.35, 1.02)
        else:
            ax.axhline(0.0, ls="--", color="0.45", lw=1.0)
            ax.set_ylim(-0.2, 0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([TASK_LABELS.get(t, t).replace(" (", "\n(") for t in tasks], fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axs[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.suptitle("Ablació de modalitats de veu (VOC-ALS · 5×5-fold CV)", fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "fig_voice_ablation.png"), dpi=200)
    plt.close(fig)


def plot_logistic_heatmaps(grid_df: pd.DataFrame, plots_dir: str) -> None:
    """Genera heatmap_voice_swallowing_early.png i heatmap_voice_speech.png."""
    specs = [
        ("swallowing_early", "heatmap_voice_swallowing_early.png", "Deglució <= 3 (Disfàgia primerenca)"),
        ("speech_impairment", "heatmap_voice_speech.png", "Parla <= 3 (Afectació de la parla)"),
    ]
    for task, fname, title in specs:
        sub = grid_df[
            (grid_df["task"] == task)
            & (grid_df["feature_block"] == "combined")
            & (grid_df["model_family"] == "logistic_en")
        ]
        if sub.empty:
            continue
        mat_auc = sub.pivot_table(index="C", columns="l1_ratio", values="roc_auc_mean", aggfunc="mean")
        mat_brier = sub.pivot_table(index="C", columns="l1_ratio", values="brier_mean", aggfunc="mean")
        fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.5))
        _draw_heatmap(axs[0], mat_auc, "ROC-AUC (5×5 CV)", "C", "l1_ratio", "YlGnBu", "max")
        _draw_heatmap(axs[1], mat_brier, "Brier Score (5×5 CV)", "C", "l1_ratio", "YlOrRd_r", "min")
        fig.suptitle(f"Robustesa Logistic ElasticNet (Combinat) — {title}", fontweight="bold", y=0.99)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, fname), dpi=200)
        plt.close(fig)


def plot_top_biomarkers(top_df: pd.DataFrame, plots_dir: str) -> None:
    """Genera fig_voice_top_biomarkers.png amb top-12 biomarcadors per disfàgia i parla."""
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.4))
    panels = [
        ("swallowing_early", "Disfàgia primerenca (Q3_Swallowing <= 3)"),
        ("speech_impairment", "Afectació de la parla (Q1_Speech <= 3)"),
    ]
    for ax, (task, title) in zip(axs, panels):
        sub = top_df[top_df["task"] == task].head(12).iloc[::-1]
        if sub.empty:
            ax.set_visible(False)
            continue
        y_pos = np.arange(len(sub))
        vals = sub["coef_mean"].to_numpy(dtype=float)
        errs = sub["coef_std"].to_numpy(dtype=float)
        cols = ["#d73027" if v >= 0 else "#4575b4" for v in vals]
        labels = [
            f"{row['feature']} [{'WAV' if row['source_block'] == 'wav_dsp' else 'XLS'}]"
            for _, row in sub.iterrows()
        ]
        ax.barh(y_pos, vals, xerr=errs, color=cols, alpha=0.88, capsize=2.5)
        ax.axvline(0.0, color="0.3", lw=1.0, ls="--")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel("Coeficient estandarditzat (mitjana ± DE, 25 folds)")
        ax.set_title(title, fontweight="bold")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Top-12 biomarcadors acústics (Logistic ElasticNet · bloc combinat)", fontweight="bold", y=0.99)
    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "fig_voice_top_biomarkers.png"), dpi=200)
    plt.close(fig)


def _find_best_col(
    df: pd.DataFrame, candidates: list[str], patterns: list[str], target_col: str | None = None
) -> str | None:
    matches = []
    for pat in patterns:
        found = [c for c in candidates if re.search(pat, c, re.I) and df[c].notna().sum() >= 10]
        if found:
            matches = found
            break
    if not matches:
        return None
    if target_col and target_col in df.columns:
        best_c, best_rho = matches[0], -1.0
        for c in matches:
            m = df[[c, target_col]].dropna()
            if len(m) >= 10 and m[c].nunique() > 1 and m[target_col].nunique() > 1:
                r = abs(float(spearmanr(m[c], m[target_col]).statistic))
                if np.isfinite(r) and r > best_rho:
                    best_rho, best_c = r, c
        return best_c
    return matches[0]


def plot_clinical_scatter(
    df: pd.DataFrame, excel_cols: list[str], wav_cols: list[str], plots_dir: str
) -> None:
    """Genera fig_voice_clinical_scatter.png: MPT vs FVC% i DDK rate / stdevF0 vs Q3_Swallowing."""
    als = df[df["Category"] == "ALS"].copy()
    hc = df[df["Category"] == "HC"].copy()
    all_feat = wav_cols + excel_cols

    mpt_col = _find_best_col(
        als,
        wav_cols + excel_cols,
        [r"mpt.*mean", r"mpt.*phon", r"\bmpt\b", r"phonation.*dur", r"max_phonation"],
        target_col="FVC%",
    )
    ddk_col = _find_best_col(
        als,
        wav_cols + excel_cols,
        [r"ddk.*rate", r"rhythm.*rate", r"syllable.*rate", r"\bddk\b"],
        target_col="Q3_Swallowing",
    )
    if ddk_col is None:
        ddk_col = _find_best_col(als, all_feat, [r"stdevF0"], target_col="Q3_Swallowing")

    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Panell 1: MPT vs FVC%
    ax0 = axs[0]
    if mpt_col and "FVC%" in als.columns:
        m = als[[mpt_col, "FVC%", "Q3_Swallowing"]].dropna(subset=[mpt_col, "FVC%"])
        if len(m) >= 5:
            rho, pval = spearmanr(m[mpt_col], m["FVC%"])
            ax0.scatter(m[mpt_col], m["FVC%"], c="#4575b4", alpha=0.78, edgecolors="white", s=45)
            if m[mpt_col].nunique() > 1:
                slope, intercept = np.polyfit(m[mpt_col], m["FVC%"], 1)
                xs = np.linspace(m[mpt_col].min(), m[mpt_col].max(), 100)
                ax0.plot(xs, slope * xs + intercept, color="#d73027", lw=1.6, ls="-")
            ax0.axhline(70.0, color="0.45", ls="--", lw=1.0, label="FVC% = 70%")
            ax0.set_title(f"{mpt_col} vs FVC% (ELA, n={len(m)})\nSpearman ρ = {rho:.3f} (p = {pval:.3g})", fontweight="bold")
            ax0.set_xlabel(mpt_col)
            ax0.set_ylabel("FVC%")
            ax0.legend(frameon=False, fontsize=8)
    else:
        ax0.text(0.5, 0.5, "MPT o FVC% no disponible", ha="center", va="center", transform=ax0.transAxes)
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    # Panell 2: DDK rate / stdevF0 vs Q3_Swallowing
    ax1 = axs[1]
    if ddk_col and "Q3_Swallowing" in als.columns:
        m2 = als[[ddk_col, "Q3_Swallowing"]].dropna()
        ks = [k for k in (0, 1, 2, 3, 4) if (m2["Q3_Swallowing"] == k).sum() > 0]
        if ks:
            groups = [m2.loc[m2["Q3_Swallowing"] == k, ddk_col].to_numpy() for k in ks]
            ax1.boxplot(groups, showfliers=False, patch_artist=True, boxprops={"facecolor": "#a6bddb", "alpha": 0.85})
            ax1.set_xticks(range(1, len(ks) + 1))
            ax1.set_xticklabels([f"{k}\n(n={len(g)})" for k, g in zip(ks, groups)])
            if not hc.empty and hc[ddk_col].notna().sum() >= 5:
                hc_vals = hc[ddk_col].dropna()
                ax1.axhspan(hc_vals.quantile(0.25), hc_vals.quantile(0.75), color="#1a9850", alpha=0.14, label="RIQ Controls (HC)")
                ax1.legend(frameon=False, fontsize=8)
            rho2, pval2 = spearmanr(m2[ddk_col], m2["Q3_Swallowing"])
            ax1.set_title(f"{ddk_col} vs Q3_Swallowing (ELA, n={len(m2)})\nSpearman ρ = {rho2:.3f} (p = {pval2:.3g})", fontweight="bold")
            ax1.set_xlabel("Q3_Swallowing (ALSFRS-R)")
            ax1.set_ylabel(ddk_col)
    else:
        ax1.text(0.5, 0.5, "DDK / stdevF0 o Q3_Swallowing no disponible", ha="center", va="center", transform=ax1.transAxes)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(os.path.join(plots_dir, "fig_voice_clinical_scatter.png"), dpi=200)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp4: Benchmark 5x5-fold CV per al Mòdul de Veu (VOC-ALS).")
    ap.add_argument("--vocals-dir", default="data/VOC-ALS_Synapse")
    ap.add_argument("--cache", default="data_proc/vocals_wav_features.csv")
    ap.add_argument("--out-dir", default="results/voice")
    ap.add_argument("--n-jobs", type=int, default=20)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    plots_dir = os.path.join(args.out_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    cache_path = args.cache if args.cache and args.cache.lower() != "none" else None
    raw_df, excel_cols, wav_cols = load_or_build_dataset(args.vocals_dir, cache_path, args.n_jobs)
    df, excel_cols, wav_cols = prepare_dataframe(raw_df, excel_cols, wav_cols)

    combined_cols = list(dict.fromkeys(excel_cols + wav_cols))
    demo_cols = [c for c in ("Age", "Sex_num") if c in df.columns and df[c].notna().any()]
    block_features = {
        "excel_praat": excel_cols,
        "wav_dsp": wav_cols,
        "combined": combined_cols,
        "combined_demo": combined_cols + demo_cols,
    }
    print(
        f"[DATA] Participants={len(df)} (ALS={(df['Category'] == 'ALS').sum()}, HC={(df['Category'] == 'HC').sum()}) | "
        f"Excel={len(excel_cols)}, WAV={len(wav_cols)}, Combined+Demo={len(block_features['combined_demo'])}",
        flush=True,
    )

    # 1. Grid complet per a totes les tasques x blocs x models
    grid_rows = []
    task_cache = {}
    for task in ALL_TASKS:
        for blk in FEATURE_BLOCKS:
            fcols = block_features[blk]
            X, y, splits, ttype = build_task_data(df, task, fcols)
            task_cache[(task, blk)] = (X, y, splits, ttype, fcols)
            model_specs = (
                [("logistic_en", LOGISTIC_GRID), ("rf_small", RF_GRID)]
                if ttype == "clf"
                else [("elasticnet", ELASTICNET_GRID), ("rf_reg", RF_GRID)]
            )
            jobs = [
                delayed(_run_grid_item)(task, blk, ttype, mf, params, X, y, splits)
                for mf, grid in model_specs
                for params in grid
            ]
            res = Parallel(n_jobs=args.n_jobs)(jobs)
            grid_rows.extend(res)
            print(f"[GRID] {task:18s} | {blk:14s} | n={len(y):3d} p={X.shape[1]:3d} | configs={len(res)}", flush=True)

    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(os.path.join(args.out_dir, "voice_grid_cv.csv"), index=False)

    # 2. Taula resum d'ablació (millor config per task x feature_block x model_family)
    ablation_rows = []
    for (task, blk, mf), grp in grid_df.groupby(["task", "feature_block", "model_family"], sort=False):
        ttype = grp["task_type"].iloc[0]
        ablation_rows.append(_select_best_row(grp, ttype).to_dict())
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(os.path.join(args.out_dir, "voice_ablation_cv.csv"), index=False)

    # 3. Tests de permutació (100 permutacions) per al millor model de cada tasca principal
    perm_rows = []
    for task in MAIN_PERM_TASKS:
        sub = ablation_df[ablation_df["task"] == task]
        ttype = sub["task_type"].iloc[0]
        best = _select_best_row(sub, ttype)
        blk = str(best["feature_block"])
        mf = str(best["model_family"])
        params = json.loads(best["params_json"])
        X, y, _, _, _ = task_cache[(task, blk)]
        score_real = float(best["roc_auc_mean"] if ttype == "clf" else best["spearman_rho_mean"])
        metric_name = "roc_auc" if ttype == "clf" else "spearman_rho"

        perm_scores = Parallel(n_jobs=args.n_jobs)(
            delayed(_run_single_perm)(i, X, y, ttype, mf, params) for i in range(N_PERM)
        )
        perm_arr = np.asarray(perm_scores, dtype=float)
        p_perm = float((np.sum(perm_arr >= score_real) + 1) / (N_PERM + 1))
        perm_rows.append({
            "task": task,
            "task_type": ttype,
            "best_feature_block": blk,
            "best_model_family": mf,
            "best_params_json": best["params_json"],
            "n_samples": int(len(y)),
            "metric": metric_name,
            "score_real": score_real,
            "perm_mean": float(np.nanmean(perm_arr)),
            "perm_std": float(np.nanstd(perm_arr, ddof=1)),
            "n_permutations": N_PERM,
            "p_perm": p_perm,
        })
        print(
            f"[PERM] {task:18s} | {blk:13s} {mf:11s} | {metric_name}={score_real:.3f} | "
            f"null={np.nanmean(perm_arr):.3f}±{np.nanstd(perm_arr, ddof=1):.3f} | p_perm={p_perm:.4f}",
            flush=True,
        )

    perm_df = pd.DataFrame(perm_rows)
    perm_df.to_csv(os.path.join(args.out_dir, "voice_permutation_tests.csv"), index=False)

    # 4. Top coeficients estandarditzats (25 folds) sobre bloc combinat
    top_rows = []
    excel_set = set(excel_cols)
    for task in TOP_COEF_TASKS:
        ttype = "reg" if task in REG_TASKS else "clf"
        mf = "elasticnet" if ttype == "reg" else "logistic_en"
        sub = ablation_df[
            (ablation_df["task"] == task)
            & (ablation_df["feature_block"] == "combined")
            & (ablation_df["model_family"] == mf)
        ]
        best = _select_best_row(sub, ttype)
        params = json.loads(best["params_json"])
        X, y, splits, _, fcols = task_cache[(task, "combined")]
        _, coef_mat = _eval_cv_config(X, y, splits, ttype, mf, params, return_coefs=True)
        if coef_mat is None:
            continue
        c_mean = np.mean(coef_mat, axis=0)
        c_std = np.std(coef_mat, axis=0, ddof=1)
        nz = np.sum(np.abs(coef_mat) > 1e-8, axis=0)
        order = np.argsort(-np.abs(c_mean))
        for idx in order:
            feat = fcols[idx]
            top_rows.append({
                "task": task,
                "model_family": mf,
                "params_json": best["params_json"],
                "feature": feat,
                "source_block": "excel_praat" if feat in excel_set else "wav_dsp",
                "coef_mean": float(c_mean[idx]),
                "coef_std": float(c_std[idx]),
                "abs_coef_mean": float(abs(c_mean[idx])),
                "nonzero_folds": int(nz[idx]),
            })

    top_df = pd.DataFrame(top_rows)
    top_df.to_csv(os.path.join(args.out_dir, "voice_top_features.csv"), index=False)

    # 5. Gràfics
    plot_ablation(ablation_df, plots_dir)
    plot_logistic_heatmaps(grid_df, plots_dir)
    plot_top_biomarkers(top_df, plots_dir)
    plot_clinical_scatter(df, excel_cols, wav_cols, plots_dir)
    print(f"[DONE] Resultats i gràfics guardats a {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
