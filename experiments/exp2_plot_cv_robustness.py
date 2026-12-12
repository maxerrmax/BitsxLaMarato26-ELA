"""
exp2_plot_cv_robustness.py - Visualitzacions i informe resum (5-fold CV) per a Exp2.

Llegeix els CSVs generats per `experiments/exp2_mn5_cv_benchmark.py` dins `--in-dir`
(per defecte `results/experiments/exp2_cv_benchmark`), detecta automàticament qualsevol
subcarpeta present (`gastro_proc`, `deglucio2`, `pes5`, `vni_proc`, `vc50`,
`joint_proc`, `joint_nec`) i genera:
  - Per cada target individual, dins `<in_dir>/<target>/plots/` (`dpi=200`):
      * 6 heatmaps 2D (`5-fold CV AUC (6m)` | `CV Calibration Error ECE-AJ (6m)`)
      * `fig_calibration_cv.png`
      * `fig_logistic_coefs.png`
      * `fig_spline_partial_effects.png`
      * `fig_hgb_perm_importance.png`
      * `fig_parsimony_cv.png`
      * `fig_subgroups_cv.png`
  - Gràfics resum globals a `<in_dir>/`:
      * `fig_summary_menjar_cv.png`
      * `fig_summary_respirar_cv.png`
      * `fig_summary_joint_cv.png` (si existeix `joint_proc` o `joint_nec`)
  - Informe resum en català a `<in_dir>/cv_benchmark_summary.md`

Ús:
    python experiments/exp2_plot_cv_robustness.py --in-dir results/experiments/exp2_cv_benchmark
"""
from __future__ import annotations

import argparse
import math
import os
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

MENJAR_TARGETS = ("gastro_proc", "deglucio2", "pes5")
RESPIRAR_TARGETS = ("vni_proc", "vc50")
INDIVIDUAL_TARGETS = MENJAR_TARGETS + RESPIRAR_TARGETS
JOINT_TARGETS = ("joint_proc", "joint_nec")
ALL_TARGETS = INDIVIDUAL_TARGETS + JOINT_TARGETS

TARGET_LABELS = {
    "gastro_proc": "Gastrostomia (procediment)",
    "deglucio2": "Deglució <= 2 (necessitat)",
    "pes5": "Pèrdua de pes >= 5% (necessitat)",
    "vni_proc": "VNI (procediment)",
    "vc50": "Capacitat vital < 50% (necessitat)",
    "joint_proc": "Model conjunt procediments (Nutrició / Respiració / Mort)",
    "joint_nec": "Model conjunt necessitats (Nutrició / Respiració / Mort)",
}

TARGET_SHORT_LABELS = {
    "gastro_proc": "gastro_proc\n(Gastrostomia)",
    "deglucio2": "deglucio2\n(Deglució <= 2)",
    "pes5": "pes5\n(Pes >= 5%)",
    "vni_proc": "vni_proc\n(VNI proc.)",
    "vc50": "vc50\n(CV < 50%)",
}

FAMILIES_ORDER = ("logistic", "spline_gam", "tree", "hgb", "hgb_mono", "xgb", "ackrivo_2019")
MAIN_FAMILIES = ("logistic", "spline_gam", "hgb")
SUBGROUP_FAMILIES = ("logistic", "spline_gam", "hgb", "hgb_mono")
JOINT_FAMILIES = ("logistic", "spline_gam", "hgb", "xgb")

FAMILY_LABELS = {
    "logistic": "Logistic",
    "spline_gam": "Spline GAM",
    "tree": "Decision Tree",
    "hgb": "HistGBM",
    "hgb_mono": "HistGBM Mono",
    "xgb": "XGBoost",
    "ackrivo_2019": "Ackrivo 2019",
    "lizio_afpm": "Lizio 2026 (AF-PM)",
}

FAMILY_COLORS = {
    "logistic": "#2b5c8f",
    "spline_gam": "#1b9e77",
    "tree": "#e6ab02",
    "hgb": "#d95f02",
    "hgb_mono": "#e7298a",
    "xgb": "#7570b3",
    "ackrivo_2019": "#666666",
    "lizio_afpm": "#444444",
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

HEATMAP_SPECS = (
    ("logistic", "heatmap_logistic.png", "C", "l1_ratio", "Logistic Regression"),
    ("spline_gam", "heatmap_spline_gam.png", "n_knots", "C", "Spline GAM"),
    ("tree", "heatmap_tree.png", "max_depth", "min_samples_leaf", "Decision Tree"),
    ("hgb_struct", "heatmap_hgb_struct.png", "max_depth", "min_samples_leaf", "HistGBM (estructura)"),
    ("hgb_reg", "heatmap_hgb_reg.png", "learning_rate", "l2_regularization", "HistGBM (regularització)"),
    ("xgb", "heatmap_xgb.png", "max_depth", "reg_lambda", "XGBoost"),
)

SUBGROUP_ORDER = (
    "inici_bulbar==1",
    "inici_bulbar==0",
    "home==1",
    "home==0",
    "escala_R==1",
    "escala_R==0",
    "fast_progressor==1",
    "fast_progressor==0",
    "primer_landmark==1",
    "primer_landmark==0",
)

CAUSE_ORDER = ("nutricio", "respiracio", "mort")
CAUSE_LABELS = {
    "nutricio": "Nutrició",
    "respiracio": "Respiració",
    "mort": "Mort",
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


def _read_csv_safe(path: str) -> pd.DataFrame | None:
    if not os.path.isfile(path):
        return None
    df = pd.read_csv(path)
    return df if not df.empty else None


def _fmt_tick(val) -> str:
    if pd.isna(val):
        return "NA"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if float(val).is_integer():
            return str(int(val))
        return f"{val:g}"
    return str(val)


def _ordered_present(present: set[str], preferred: tuple[str, ...]) -> list[str]:
    out = [x for x in preferred if x in present]
    out.extend(sorted(x for x in present if x not in out))
    return out


def _draw_heatmap_panel(
    ax: plt.Axes,
    mat: pd.DataFrame,
    title: str,
    row_label: str,
    col_label: str,
    cmap: str,
    fmt: str,
    best_mode: str,
) -> None:
    vals = mat.to_numpy(dtype=float)
    row_ticks = [_fmt_tick(v) for v in mat.index]
    col_ticks = [_fmt_tick(v) for v in mat.columns]

    im = ax.imshow(vals, cmap=cmap, aspect="auto")
    plt.colorbar(im, ax=ax, shrink=0.88)
    ax.set_xticks(np.arange(len(col_ticks)))
    ax.set_xticklabels(col_ticks)
    ax.set_yticks(np.arange(len(row_ticks)))
    ax.set_yticklabels(row_ticks)

    vmin = float(np.nanmin(vals)) if np.isfinite(vals).any() else 0.0
    vmax = float(np.nanmax(vals)) if np.isfinite(vals).any() else 1.0
    mid = (vmin + vmax) / 2.0
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            if np.isfinite(v):
                txt = format(v, fmt.lstrip(".")) if fmt.startswith(".") else format(v, fmt)
                txt_color = "white" if v > mid and cmap in ("YlGnBu", "YlOrRd") else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=txt_color)
            else:
                ax.text(j, i, "NA", ha="center", va="center", fontsize=8, color="0.5")

    if np.isfinite(vals).any():
        idx_flat = int(np.nanargmax(vals) if best_mode == "max" else np.nanargmin(vals))
        bi, bj = np.unravel_index(idx_flat, vals.shape)
        ax.add_patch(Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor="#111111", lw=2.0))

    ax.set_title(title, pad=8, fontweight="bold")
    ax.set_xlabel(col_label)
    ax.set_ylabel(row_label)


def plot_heatmaps(grid_df: pd.DataFrame, target: str, plots_dir: str) -> list[str]:
    generated = []
    for fam, fname, row_col, col_col, label in HEATMAP_SPECS:
        sub = grid_df[grid_df["family"] == fam].copy()
        if sub.empty or row_col not in sub.columns or col_col not in sub.columns:
            continue
        mat_auc = (
            sub.pivot_table(index=row_col, columns=col_col, values="auc_6m", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        mat_ece = (
            sub.pivot_table(index=row_col, columns=col_col, values="ece_6m", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        if mat_auc.empty or mat_ece.empty:
            continue

        fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.6))
        _draw_heatmap_panel(
            axs[0],
            mat_auc,
            "5-fold CV AUC (6m)",
            row_col,
            col_col,
            cmap="YlGnBu",
            fmt=".3f",
            best_mode="max",
        )
        _draw_heatmap_panel(
            axs[1],
            mat_ece,
            "CV Calibration Error ECE-AJ (6m)",
            row_col,
            col_col,
            cmap="YlOrRd",
            fmt=".4f",
            best_mode="min",
        )
        extra = ""
        if fam == "hgb_reg" and {"max_depth", "min_samples_leaf"}.issubset(sub.columns):
            md = _fmt_tick(sub["max_depth"].iloc[0])
            msl = _fmt_tick(sub["min_samples_leaf"].iloc[0])
            extra = f" (max_depth={md}, min_samples_leaf={msl})"
        fig.suptitle(f"{target} — {label}{extra}", fontsize=11.5, fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated.append(fname)
    return generated


def plot_calibration_cv(dec_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    sub = dec_df[dec_df["subset"] == "all"].copy()
    if sub.empty:
        return None
    models = _ordered_present(set(sub["model"].astype(str)), FAMILIES_ORDER)
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.7))
    for ax, hm in zip(axs, (6, 12)):
        df_h = sub[sub["horizon_m"] == hm]
        mx = 0.05
        for fam in models:
            d = df_h[df_h["model"] == fam].sort_values("decile").dropna(subset=["pred_mean", "obs_aj"])
            if d.empty:
                continue
            ax.plot(
                d["pred_mean"],
                d["obs_aj"],
                "o-",
                ms=4,
                lw=1.6,
                color=FAMILY_COLORS.get(fam),
                label=FAMILY_LABELS.get(fam, fam),
            )
            mx = max(mx, float(d["pred_mean"].max()), float(d["obs_aj"].max()))
        lim = min(1.0, mx * 1.08)
        ax.plot([0, lim], [0, lim], "--", color="0.45", lw=1.0, label="Ideal (y=x)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_title(f"Calibració OOF (CV) — {hm} mesos", fontweight="bold")
        ax.set_xlabel("Risc predit mitjà (decils OOF)")
        ax.set_ylabel("Incidència observada (Aalen–Johansen)")
    axs[0].legend(frameon=False, fontsize=7.8, loc="upper left")
    fig.suptitle(f"{target} — Corbes de calibració OOF (5-fold CV)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fname = "fig_calibration_cv.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_logistic_coefs(coef_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    df = coef_df.copy()
    feat_s = df["feature"].astype(str)
    non_mes = df[~feat_s.str.startswith("mes__") & ~feat_s.str.contains("missingindicator")]
    if len(non_mes) >= 10:
        df = non_mes.copy()
    else:
        df = df[~feat_s.str.startswith("mes__")].copy()
    if df.empty:
        return None
    df["clean_feat"] = (
        df["feature"]
        .astype(str)
        .str.replace("num__missingindicator_", "miss: ", regex=False)
        .str.replace("num__", "", regex=False)
    )
    df = df.assign(abs_c=df["coef_mean"].abs()).sort_values("abs_c", ascending=False).head(15)
    df = df.sort_values("abs_c", ascending=True)

    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    colors = ["#d73027" if v > 0 else "#4575b4" for v in df["coef_mean"]]
    xerr = df["coef_std"].fillna(0.0).to_numpy()
    ax.barh(df["clean_feat"], df["coef_mean"], xerr=xerr, color=colors, ecolor="0.25", capsize=2.5, alpha=0.9)
    ax.axvline(0.0, color="0.4", lw=0.9)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_xlabel("Coeficient estandarditzat log-odds (causa 1 vs 0) ± 1 DE (5 folds)")
    ax.set_title(f"{target} — Top-15 coeficients logístics (causa 1 vs 0)", fontweight="bold")
    fig.tight_layout()
    fname = "fig_logistic_coefs.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_spline_partial_effects(sp_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    present = set(sp_df["feature"].astype(str))
    cols = _ordered_present(present, SPLINE_CANDIDATES)
    if not cols:
        return None
    n_cols = len(cols)
    if n_cols <= 9:
        nrows, ncols = 3, 3
        figsize = (11.5, 8.8)
    elif n_cols <= 12:
        nrows, ncols = 3, 4
        figsize = (14.2, 8.8)
    else:
        ncols = 4
        nrows = math.ceil(n_cols / ncols)
        figsize = (14.2, 2.9 * nrows)

    fig, axs = plt.subplots(nrows, ncols, figsize=figsize)
    axs_flat = list(np.asarray(axs).flat)
    for ax, col in zip(axs_flat, cols):
        d = sp_df[sp_df["feature"] == col].sort_values("value")
        if d.empty:
            ax.set_visible(False)
            continue
        y_pct = 100.0 * d["cif_6m"]
        ax.plot(d["value"], y_pct, color="#1b9e77", lw=2.0)
        ax.fill_between(d["value"], y_pct.min(), y_pct, color="#1b9e77", alpha=0.12)
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_title(col, fontweight="bold")
        ax.set_xlabel("Valor (q05–q95)")
        ax.set_ylabel("CIF 6m (%)")
    for ax in axs_flat[len(cols):]:
        ax.set_visible(False)
    fig.suptitle(
        f"{target} — Efectes parcials del Spline GAM (mes 6, resta a la mediana)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fname = "fig_spline_partial_effects.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_hgb_perm_importance(imp_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    if imp_df.empty:
        return None
    df = imp_df.sort_values("importance_mean", ascending=False).head(15).sort_values("importance_mean", ascending=True)
    base_auc = float(df["base_auc_6m"].iloc[0]) if "base_auc_6m" in df.columns else np.nan
    fig, ax = plt.subplots(figsize=(7.8, 5.2))
    xerr = df["importance_std"].fillna(0.0).to_numpy() if "importance_std" in df.columns else None
    ax.barh(df["feature"], df["importance_mean"], xerr=xerr, color="#d95f02", ecolor="0.25", capsize=2.5, alpha=0.9)
    ax.axvline(0.0, color="0.4", lw=0.9)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_xlabel("Caiguda d'AUC a 6m per permutació (mitjana ± DE, fold 0 val)")
    subt = f" (AUC base CV = {base_auc:.3f})" if np.isfinite(base_auc) else ""
    ax.set_title(f"{target} — Top-15 importància per permutació HGB{subt}", fontweight="bold")
    fig.tight_layout()
    fname = "fig_hgb_perm_importance.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def _short_fs_label(fs_name: str, n_feats: int) -> str:
    if fs_name.startswith("clinical_core"):
        return f"clinical_core\n({n_feats} vars)"
    if fs_name.startswith("bedside_5"):
        return f"bedside_5\n({n_feats} vars)"
    return f"{fs_name}\n({n_feats} vars)"


def plot_parsimony_cv(pars_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    if pars_df.empty:
        return None
    fs_pairs = (
        pars_df[["feature_set", "n_features"]]
        .drop_duplicates()
        .sort_values("n_features", ascending=False)
        .itertuples(index=False, name=None)
    )
    fs_order = [(fs, _short_fs_label(fs, int(nf))) for fs, nf in fs_pairs]
    models = _ordered_present(set(pars_df["model"].astype(str)), MAIN_FAMILIES)
    if not models or not fs_order:
        return None

    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.5))
    x = np.arange(len(fs_order))
    width = 0.24
    for ax, metric, title in zip(axs, ("auc_6m", "auc_12m"), ("AUC 6m (5-fold CV)", "AUC 12m (5-fold CV)")):
        vals_all = pars_df[metric].dropna().to_numpy()
        ymin = max(0.45, float(np.min(vals_all)) - 0.05) if len(vals_all) else 0.5
        ymax = min(1.0, float(np.max(vals_all)) + 0.045) if len(vals_all) else 1.0
        for idx_m, fam in enumerate(models):
            offset = (idx_m - (len(models) - 1) / 2.0) * width
            ys = []
            for fs_key, _ in fs_order:
                row = pars_df[(pars_df["model"] == fam) & (pars_df["feature_set"] == fs_key)]
                ys.append(float(row[metric].iloc[0]) if not row.empty else np.nan)
            bars = ax.bar(
                x + offset,
                ys,
                width=width * 0.92,
                color=FAMILY_COLORS.get(fam),
                label=FAMILY_LABELS.get(fam, fam),
            )
            for b, v in zip(bars, ys):
                if np.isfinite(v):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + (ymax - ymin) * 0.015,
                        f"{v:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in fs_order])
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("AUC dependent del temps (OOF)")
    axs[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(f"{target} — Ablació de parsimònia en 5-fold CV", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fname = "fig_parsimony_cv.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_subgroups_cv(sg_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    df = sg_df[sg_df["horizon_m"] == 6].copy()
    if df.empty:
        return None
    present_sgs = [s for s in SUBGROUP_ORDER if s in set(df["subgroup"])]
    if not present_sgs:
        present_sgs = sorted(df["subgroup"].unique())
    models = _ordered_present(set(df["model"].astype(str)), SUBGROUP_FAMILIES)
    if not models:
        return None

    sgs_plot = list(reversed(present_sgs))
    y = np.arange(len(sgs_plot))
    height = 0.82 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(9.6, 6.8))
    vals_all = df["auc"].dropna().to_numpy()
    xmin = max(0.45, float(np.min(vals_all)) - 0.06) if len(vals_all) else 0.5
    xmax = min(1.03, float(np.max(vals_all)) + 0.055) if len(vals_all) else 1.0

    for idx_m, fam in enumerate(models):
        offset = ((len(models) - 1) / 2.0 - idx_m) * height
        xs = []
        for sg in sgs_plot:
            row = df[(df["model"] == fam) & (df["subgroup"] == sg)]
            xs.append(float(row["auc"].iloc[0]) if not row.empty else np.nan)
        bars = ax.barh(
            y + offset,
            xs,
            height=height * 0.9,
            color=FAMILY_COLORS.get(fam),
            label=FAMILY_LABELS.get(fam, fam),
        )
        for b, v in zip(bars, xs):
            if np.isfinite(v):
                ax.text(
                    v + (xmax - xmin) * 0.008,
                    b.get_y() + b.get_height() / 2.0,
                    f"{v:.3f}",
                    va="center",
                    ha="left",
                    fontsize=7.2,
                )

    ylabels = []
    for sg in sgs_plot:
        r0 = df[df["subgroup"] == sg].iloc[0]
        ylabels.append(f"{sg}  (n={int(r0['n'])}, ev={int(r0['n_events'])})")
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(xmin, xmax)
    ax.axvline(0.5, color="0.6", ls="--", lw=0.8)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_xlabel("AUC a 6 mesos (OOF 5-fold CV)")
    ax.set_title(f"{target} — Robustesa per subgrups en 5-fold CV (6m)", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fname = "fig_subgroups_cv.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def _plot_domain_summary_cv(
    in_dir: str,
    domain_targets: tuple[str, ...],
    fname: str,
    suptitle: str,
) -> str | None:
    rows = []
    present_targets = []
    for t in domain_targets:
        df = _read_csv_safe(os.path.join(in_dir, t, "cv_comparison.csv"))
        if df is None:
            continue
        sub = df[(df["subset"] == "all") & (df["horizon_m"] == 6)]
        if not sub.empty:
            rows.append(sub)
            present_targets.append(t)
    if not rows:
        return None

    df_all = pd.concat(rows, ignore_index=True)
    families = _ordered_present(set(df_all["model"].astype(str)), FAMILIES_ORDER)
    if not families:
        return None

    fig_w = 13.4 if len(present_targets) >= 3 else 11.6
    fig, axs = plt.subplots(1, 2, figsize=(fig_w, 5.2))
    x = np.arange(len(present_targets))
    width = 0.82 / max(len(families), 1)

    for ax, metric, title, fmt, is_auc in [
        (axs[0], "auc", "AUC 6m (5-fold CV)", ".3f", True),
        (axs[1], "ece_aj", "Calibration Error ECE-AJ 6m (5-fold CV)", ".4f", False),
    ]:
        vals = df_all[metric].dropna().to_numpy()
        if is_auc:
            ymin = max(0.45, float(np.min(vals)) - 0.04) if len(vals) else 0.5
            ymax = min(1.03, float(np.max(vals)) + 0.065) if len(vals) else 1.0
        else:
            ymin = 0.0
            ymax = (float(np.max(vals)) * 1.28) if len(vals) and np.max(vals) > 0 else 0.1

        for idx_f, fam in enumerate(families):
            offset = (idx_f - (len(families) - 1) / 2.0) * width
            ys = []
            for t in present_targets:
                r = df_all[(df_all["target"] == t) & (df_all["model"] == fam)]
                ys.append(float(r[metric].iloc[0]) if not r.empty else np.nan)
            bars = ax.bar(
                x + offset,
                ys,
                width=width * 0.90,
                color=FAMILY_COLORS.get(fam),
                label=FAMILY_LABELS.get(fam, fam),
            )
            for b, v in zip(bars, ys):
                if np.isfinite(v):
                    ax.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + (ymax - ymin) * 0.015,
                        format(v, fmt),
                        ha="center",
                        va="bottom",
                        fontsize=7.0,
                        rotation=60 if len(families) >= 4 else 0,
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([TARGET_SHORT_LABELS.get(t, t) for t in present_targets], fontsize=9.0)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_title(title, fontweight="bold", pad=10)
        ax.set_ylabel("AUC (OOF)" if is_auc else "ECE-AJ (OOF)")

    handles, labels = axs[0].get_legend_handles_labels()
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.98)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.925),
        ncol=len(families),
        frameon=False,
        fontsize=8.5,
        columnspacing=1.1,
        handletextpad=0.5,
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.86])
    fig.savefig(os.path.join(in_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_summary_joint_cv(in_dir: str, joint_targets: list[str]) -> str | None:
    data_by_t: list[tuple[str, pd.DataFrame]] = []
    for jt in joint_targets:
        df = _read_csv_safe(os.path.join(in_dir, jt, "joint_cv_results.csv"))
        if df is not None:
            data_by_t.append((jt, df))
    if not data_by_t:
        return None

    nrows = len(data_by_t)
    fig, axs = plt.subplots(nrows, 2, figsize=(12.2, 4.6 * nrows), squeeze=False)
    all_models_seen: set[str] = set()
    for _, df in data_by_t:
        all_models_seen.update(df["model"].astype(str))
    models = _ordered_present(all_models_seen, JOINT_FAMILIES)

    for row_idx, (jt, df) in enumerate(data_by_t):
        ax_cause, ax_rn = axs[row_idx, 0], axs[row_idx, 1]
        causes = _ordered_present(set(df["cause_name"].astype(str)), CAUSE_ORDER)
        x = np.arange(len(causes))
        width = 0.80 / max(len(models), 1)

        vals_c = df["auc_6m"].dropna().to_numpy()
        ymin_c = max(0.45, float(np.min(vals_c)) - 0.05) if len(vals_c) else 0.5
        ymax_c = min(1.03, float(np.max(vals_c)) + 0.06) if len(vals_c) else 1.0

        for idx_m, fam in enumerate(models):
            offset = (idx_m - (len(models) - 1) / 2.0) * width
            ys = []
            for cn in causes:
                r = df[(df["model"] == fam) & (df["cause_name"] == cn)]
                ys.append(float(r["auc_6m"].iloc[0]) if not r.empty else np.nan)
            bars = ax_cause.bar(
                x + offset,
                ys,
                width=width * 0.90,
                color=FAMILY_COLORS.get(fam),
                label=FAMILY_LABELS.get(fam, fam),
            )
            for b, v in zip(bars, ys):
                if np.isfinite(v):
                    ax_cause.text(
                        b.get_x() + b.get_width() / 2.0,
                        v + (ymax_c - ymin_c) * 0.015,
                        f"{v:.3f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                        rotation=45 if len(models) >= 4 else 0,
                    )
        ax_cause.set_xticks(x)
        ax_cause.set_xticklabels([CAUSE_LABELS.get(c, c) for c in causes], fontsize=9.2)
        ax_cause.set_ylim(ymin_c, ymax_c)
        ax_cause.grid(axis="y", alpha=0.25, lw=0.6)
        ax_cause.set_ylabel("AUC 6m (OOF)")
        ax_cause.set_title(f"{jt} — AUC 6m per causa", fontweight="bold")

        # Panell dret: AUC Respiracio abans que Nutricio a 12m
        df_rn = df.drop_duplicates(subset=["model"])
        xm = np.arange(len(models))
        ys_rn = []
        for fam in models:
            r = df_rn[df_rn["model"] == fam]
            ys_rn.append(float(r["resp_before_nut_auc_12m"].iloc[0]) if not r.empty else np.nan)
        vals_rn = [v for v in ys_rn if np.isfinite(v)]
        ymin_rn = max(0.45, min(vals_rn) - 0.06) if vals_rn else 0.45
        ymax_rn = min(1.03, max(vals_rn) + 0.06) if vals_rn else 1.0
        bars_rn = ax_rn.bar(
            xm,
            ys_rn,
            width=0.55,
            color=[FAMILY_COLORS.get(fam) for fam in models],
        )
        for b, v in zip(bars_rn, ys_rn):
            if np.isfinite(v):
                ax_rn.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + (ymax_rn - ymin_rn) * 0.018,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.0,
                )
        ax_rn.axhline(0.5, color="0.6", ls="--", lw=0.8)
        ax_rn.set_xticks(xm)
        ax_rn.set_xticklabels([FAMILY_LABELS.get(m, m) for m in models], fontsize=8.8)
        ax_rn.set_ylim(ymin_rn, ymax_rn)
        ax_rn.grid(axis="y", alpha=0.25, lw=0.6)
        ax_rn.set_ylabel("AUC 12m (OOF)")
        n_rn = int(df_rn["n_resp_nut_12m"].iloc[0]) if "n_resp_nut_12m" in df_rn.columns and not df_rn.empty else 0
        ax_rn.set_title(f"{jt} — Respiració abans que Nutrició (12m, n={n_rn})", fontweight="bold")

    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.suptitle("Models conjunts de riscos competitius — 5-fold CV", fontsize=12, fontweight="bold", y=0.985)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945 if nrows == 1 else 0.96),
        ncol=len(models),
        frameon=False,
        fontsize=8.5,
    )
    top_rect = 0.86 if nrows == 1 else 0.92
    fig.tight_layout(rect=[0.0, 0.0, 1.0, top_rect])
    fname = "fig_summary_joint_cv.png"
    fig.savefig(os.path.join(in_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def _md_table(headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_Sense dades disponibles._\n"
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) + "\n"


def _fmt_num(val, decimals: int = 3) -> str:
    if val is None or pd.isna(val):
        return "—"
    return f"{float(val):.{decimals}f}"


def _build_individual_section(in_dir: str, target: str, plot_files: dict[str, list[str]]) -> list[str]:
    t_dir = os.path.join(in_dir, target)
    lines = [
        f"## {target} — {TARGET_LABELS.get(target, target)}",
        "",
    ]

    # 1. Comparativa de famílies en 5-fold CV
    cv_df = _read_csv_safe(os.path.join(t_dir, "cv_comparison.csv"))
    lines.append("### 1. Comparativa de famílies (5-fold CV sobre `train`)")
    lines.append("")
    if cv_df is not None:
        all_df = cv_df[cv_df["subset"] == "all"]
        fams = _ordered_present(set(all_df["model"].astype(str)), FAMILIES_ORDER)
        rows = []
        for fam in fams:
            sub = all_df[all_df["model"] == fam]
            if sub.empty:
                continue
            by_h = sub.set_index("horizon_m")
            a3 = by_h.loc[3, "auc"] if 3 in by_h.index else np.nan
            a6 = by_h.loc[6, "auc"] if 6 in by_h.index else np.nan
            a12 = by_h.loc[12, "auc"] if 12 in by_h.index else np.nan
            fstd = by_h.loc[6, "fold_std_auc_6m"] if 6 in by_h.index else np.nan
            ece6 = by_h.loc[6, "ece_aj"] if 6 in by_h.index else np.nan
            br6 = by_h.loc[6, "brier"] if 6 in by_h.index else np.nan
            pm6 = by_h.loc[6, "pred_mean"] if 6 in by_h.index else np.nan
            oaj6 = by_h.loc[6, "obs_aj"] if 6 in by_h.index else np.nan
            bp = str(by_h.loc[6, "best_params"]) if 6 in by_h.index else "{}"
            rows.append([
                FAMILY_LABELS.get(fam, fam),
                _fmt_num(a3, 3),
                f"{_fmt_num(a6, 3)} ± {_fmt_num(fstd, 3)}" if pd.notna(fstd) else _fmt_num(a6, 3),
                _fmt_num(a12, 3),
                _fmt_num(ece6, 4),
                _fmt_num(br6, 4),
                _fmt_num(pm6, 3),
                _fmt_num(oaj6, 3),
                f"`{bp}`",
            ])
        lines.append(_md_table(
            ["Família", "AUC 3m", "AUC 6m (± DE fold)", "AUC 12m", "ECE-AJ 6m", "Brier 6m", "Pred mitjana 6m", "Obs AJ 6m", "Millors hiperparàmetres"],
            rows,
        ))
        if "fig_calibration_cv.png" in plot_files.get("other", []):
            lines.append(f"![Calibració OOF ({target})]({target}/plots/fig_calibration_cv.png)")
            lines.append("")

        lz_df = cv_df[cv_df["subset"] == "amb_FVC"]
        if not lz_df.empty:
            lines.append("#### Comparació amb Lizio 2026 (AF-PM, landmarks amb FVC recent a 6m)")
            lines.append("")
            lz_fams = _ordered_present(set(lz_df["model"].astype(str)), ("lizio_afpm",) + FAMILIES_ORDER)
            lz_rows = []
            for fam in lz_fams:
                r = lz_df[lz_df["model"] == fam]
                if r.empty:
                    continue
                row = r.iloc[0]
                lz_rows.append([
                    FAMILY_LABELS.get(fam, fam),
                    str(int(row["n"])),
                    str(int(row["n_events"])),
                    _fmt_num(row["auc"], 3),
                    _fmt_num(row["ece_aj"], 4),
                    _fmt_num(row["brier"], 4),
                    _fmt_num(row["pred_mean"], 3),
                    _fmt_num(row["obs_aj"], 3),
                ])
            lines.append(_md_table(
                ["Model", "n", "Esdeveniments 6m", "AUC 6m", "ECE-AJ 6m", "Brier 6m", "Pred mitjana", "Obs AJ"],
                lz_rows,
            ))
    else:
        lines.append("_Fitxer `cv_comparison.csv` no trobat._\n")

    # 2. Estabilitat de l'altiplà d'hiperparàmetres
    gs_df = _read_csv_safe(os.path.join(t_dir, "grid_stability.csv"))
    lines.append("### 2. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)")
    lines.append("")
    if gs_df is not None:
        gs_rows = []
        for _, r in gs_df.iterrows():
            gs_rows.append([
                str(r["family"]),
                str(int(r["n_configs"])),
                _fmt_num(r["best_auc_6m"], 4),
                _fmt_num(r["median_auc_6m"], 4),
                _fmt_num(r["std_auc_6m"], 4),
                _fmt_num(r["iqr_auc_6m"], 4),
                _fmt_num(r["range_auc_6m"], 4),
                f"{_fmt_num(r['pct_within_005'], 1)}%",
                _fmt_num(r["best_ece_6m"], 4),
                _fmt_num(r["median_ece_6m"], 4),
            ])
        lines.append(_md_table(
            ["Grid", "Configs", "Millor AUC 6m", "Mediana AUC", "DE AUC", "IQR AUC", "Rang AUC", "% <=0.005 del millor", "Millor ECE 6m", "Mediana ECE"],
            gs_rows,
        ))
    else:
        lines.append("_Fitxer `grid_stability.csv` no trobat._\n")

    if plot_files.get("heatmaps"):
        lines.append("**Heatmaps 2D per família:**\n")
        for hm_fname in plot_files["heatmaps"]:
            lines.append(f"- [{hm_fname}]({target}/plots/{hm_fname})")
            lines.append(f"  ![{hm_fname}]({target}/plots/{hm_fname})")
        lines.append("")

    # 3. Explicabilitat
    lines.append("### 3. Explicabilitat (CV / train)")
    lines.append("")
    exp_links = []
    for fname, title in [
        ("fig_logistic_coefs.png", "Coeficients estandarditzats Logistic (Top-15, 5 folds)"),
        ("fig_spline_partial_effects.png", "Efectes parcials Spline GAM"),
        ("fig_hgb_perm_importance.png", "Importància per permutació HGB (Top-15, fold 0 val)"),
    ]:
        if fname in plot_files.get("other", []):
            exp_links.append(f"#### {title}\n\n![{title}]({target}/plots/{fname})\n")
    if os.path.isfile(os.path.join(t_dir, "tree_rules.txt")):
        exp_links.append(f"- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`]({target}/tree_rules.txt)\n")
    lines.extend(exp_links if exp_links else ["_Sense gràfics d'explicabilitat._\n"])

    # 4. Ablació de parsimònia
    pars_df = _read_csv_safe(os.path.join(t_dir, "parsimony_ablation_cv.csv"))
    lines.append("### 4. Ablació de parsimònia (5-fold CV)")
    lines.append("")
    if pars_df is not None:
        pars_rows = []
        for _, r in pars_df.sort_values(["model", "n_features"], ascending=[True, False]).iterrows():
            pars_rows.append([
                FAMILY_LABELS.get(r["model"], str(r["model"])),
                f"{r['feature_set']} ({int(r['n_features'])})",
                _fmt_num(r["auc_6m"], 3),
                _fmt_num(r["auc_12m"], 3),
                _fmt_num(r["ece_6m"], 4),
                _fmt_num(r["brier_6m"], 4),
            ])
        lines.append(_md_table(
            ["Model", "Conjunt (vars)", "AUC 6m", "AUC 12m", "ECE-AJ 6m", "Brier 6m"],
            pars_rows,
        ))
        if "fig_parsimony_cv.png" in plot_files.get("other", []):
            lines.append(f"![Ablació de parsimònia ({target})]({target}/plots/fig_parsimony_cv.png)")
            lines.append("")
    else:
        lines.append("_Fitxer `parsimony_ablation_cv.csv` no trobat._\n")

    # 5. Estabilitat multi-seed
    ms_df = _read_csv_safe(os.path.join(t_dir, "multiseed_stability_cv.csv"))
    lines.append("### 5. Estabilitat multi-seed (`seeds 0..4` en 5-fold CV)")
    lines.append("")
    if ms_df is not None:
        ms_models = _ordered_present(set(ms_df["model"].astype(str)), ("hgb", "hgb_mono", "xgb"))
        ms_rows = []
        for fam in ms_models:
            sub = ms_df[ms_df["model"] == fam]
            rm = sub[sub["row_type"] == "summary_mean"]
            rs = sub[sub["row_type"] == "summary_std"]
            if rm.empty or rs.empty:
                continue
            m, s = rm.iloc[0], rs.iloc[0]
            ms_rows.append([
                FAMILY_LABELS.get(fam, fam),
                f"{_fmt_num(m['auc_6m'], 4)} ± {_fmt_num(s['auc_6m'], 4)}",
                f"{_fmt_num(m['auc_12m'], 4)} ± {_fmt_num(s['auc_12m'], 4)}",
                f"{_fmt_num(m['ece_6m'], 4)} ± {_fmt_num(s['ece_6m'], 4)}",
                f"{_fmt_num(m['brier_6m'], 4)} ± {_fmt_num(s['brier_6m'], 4)}",
            ])
        lines.append(_md_table(
            ["Model", "AUC 6m (mitjana ± DE)", "AUC 12m (mitjana ± DE)", "ECE-AJ 6m (mitjana ± DE)", "Brier 6m (mitjana ± DE)"],
            ms_rows,
        ))
    else:
        lines.append("_Fitxer `multiseed_stability_cv.csv` no trobat._\n")

    # 6. Sensibilitat a la censura per intervals
    cens_df = _read_csv_safe(os.path.join(t_dir, "censoring_sensitivity_cv.csv"))
    lines.append("### 6. Sensibilitat a la censura per intervals (`mid / hi / lo` en 5-fold CV)")
    lines.append("")
    if cens_df is not None:
        c_rows = []
        for _, r in cens_df.iterrows():
            c_rows.append([
                FAMILY_LABELS.get(r["model"], str(r["model"])),
                str(r["censor_mode"]),
                str(int(r["n_landmarks"])),
                _fmt_num(r["auc_6m"], 3),
                _fmt_num(r["auc_12m"], 3),
                _fmt_num(r["ece_6m"], 4),
                _fmt_num(r["brier_6m"], 4),
            ])
        lines.append(_md_table(
            ["Model", "Mode censura", "n landmarks", "AUC 6m", "AUC 12m", "ECE-AJ 6m", "Brier 6m"],
            c_rows,
        ))
    else:
        lines.append("_Fitxer `censoring_sensitivity_cv.csv` no trobat._\n")

    # 7. Robustesa per subgrups
    sg_df = _read_csv_safe(os.path.join(t_dir, "subgroup_robustness_cv.csv"))
    lines.append("### 7. Robustesa per subgrups OOF (AUC 6m)")
    lines.append("")
    if sg_df is not None:
        sg6 = sg_df[sg_df["horizon_m"] == 6]
        sgs = [s for s in SUBGROUP_ORDER if s in set(sg6["subgroup"])] or sorted(sg6["subgroup"].unique())
        sg_models = _ordered_present(set(sg6["model"].astype(str)), SUBGROUP_FAMILIES)
        sg_rows = []
        for sg in sgs:
            sub = sg6[sg6["subgroup"] == sg]
            if sub.empty:
                continue
            n_sg = int(sub["n"].iloc[0])
            nev_sg = int(sub["n_events"].iloc[0])
            aucs = []
            for fam in sg_models:
                rf = sub[sub["model"] == fam]
                aucs.append(_fmt_num(rf["auc"].iloc[0], 3) if not rf.empty else "—")
            sg_rows.append([f"`{sg}`", str(n_sg), str(nev_sg)] + aucs)
        lines.append(_md_table(
            ["Subgrup", "n", "Esdev. 6m"] + [f"{FAMILY_LABELS.get(m, m)} AUC 6m" for m in sg_models],
            sg_rows,
        ))
        if "fig_subgroups_cv.png" in plot_files.get("other", []):
            lines.append(f"![Subgrups OOF ({target})]({target}/plots/fig_subgroups_cv.png)")
            lines.append("")
    else:
        lines.append("_Fitxer `subgroup_robustness_cv.csv` no trobat._\n")

    return lines


def _build_joint_section(in_dir: str, target: str) -> list[str]:
    t_dir = os.path.join(in_dir, target)
    lines = [
        f"## {target} — {TARGET_LABELS.get(target, target)}",
        "",
    ]
    j_df = _read_csv_safe(os.path.join(t_dir, "joint_cv_results.csv"))
    if j_df is None:
        lines.append("_Fitxer `joint_cv_results.csv` no trobat._\n")
        return lines

    models = _ordered_present(set(j_df["model"].astype(str)), JOINT_FAMILIES)
    causes = _ordered_present(set(j_df["cause_name"].astype(str)), CAUSE_ORDER)

    # Taula resum per causa i model
    rows = []
    for cn in causes:
        for fam in models:
            r = j_df[(j_df["cause_name"] == cn) & (j_df["model"] == fam)]
            if r.empty:
                continue
            row = r.iloc[0]
            rows.append([
                CAUSE_LABELS.get(cn, cn),
                FAMILY_LABELS.get(fam, fam),
                _fmt_num(row["auc_3m"], 3),
                f"{_fmt_num(row['auc_6m'], 3)} ± {_fmt_num(row['fold_std_auc_6m'], 3)}",
                _fmt_num(row["auc_12m"], 3),
                _fmt_num(row["ece_6m"], 4),
                _fmt_num(row["brier_6m"], 4),
                _fmt_num(row["pred_6m"], 3),
                _fmt_num(row["obs_aj_6m"], 3),
            ])
    lines.append("### Resultats per causa (5-fold CV)")
    lines.append("")
    lines.append(_md_table(
        ["Causa", "Família", "AUC 3m", "AUC 6m (± DE fold)", "AUC 12m", "ECE-AJ 6m", "Brier 6m", "Pred 6m", "Obs AJ 6m"],
        rows,
    ))

    # Taula ordre Respiracio abans que Nutricio a 12m
    rn_rows = []
    for fam in models:
        r = j_df[j_df["model"] == fam]
        if r.empty:
            continue
        row = r.iloc[0]
        rn_rows.append([
            FAMILY_LABELS.get(fam, fam),
            _fmt_num(row["resp_before_nut_auc_12m"], 3),
            str(int(row["n_resp_nut_12m"])),
            str(int(row["n_resp_first_12m"])),
            str(int(row["n_nut_first_12m"])),
        ])
    lines.append("### Discriminació «Respiració abans que Nutrició» a 12 mesos")
    lines.append("")
    lines.append(_md_table(
        ["Família", "AUC 12m (Resp. primer)", "n total", "n Resp. primer", "n Nutr. primer"],
        rn_rows,
    ))
    return lines


def generate_markdown_report(
    in_dir: str,
    indiv_targets: list[str],
    joint_targets: list[str],
    summary_figs: list[str],
    target_plots: dict[str, dict[str, list[str]]],
) -> str:
    all_found = indiv_targets + joint_targets
    lines = [
        "# Informe Benchmark CV (5-fold CV estrictament sobre `train`)",
        "",
        f"Objectius detectats: {', '.join(f'`{t}`' for t in all_found)}.",
        "",
        "> **Nota metodològica:** Totes les mètriques, selecció d'hiperparàmetres, calibració i explicabilitat provenen exclusivament dels 5 folds de `data_proc/train/` (no s'ha tocat `test`).",
        "",
    ]

    if summary_figs:
        lines.append("## Resums globals en 5-fold CV")
        lines.append("")
        for fig_name in summary_figs:
            lines.append(f"![{fig_name}]({fig_name})")
            lines.append("")

    # Taula resum global del millor model per target individual
    sum_rows = []
    for t in indiv_targets:
        cv_df = _read_csv_safe(os.path.join(in_dir, t, "cv_comparison.csv"))
        if cv_df is None:
            continue
        sub6 = cv_df[(cv_df["subset"] == "all") & (cv_df["horizon_m"] == 6)].dropna(subset=["auc"])
        if sub6.empty:
            continue
        best = sub6.sort_values(["auc", "ece_aj"], ascending=[False, True]).iloc[0]
        sum_rows.append([
            f"`{t}`",
            FAMILY_LABELS.get(best["model"], str(best["model"])),
            _fmt_num(best["auc"], 3),
            _fmt_num(best["fold_std_auc_6m"], 3),
            _fmt_num(best["ece_aj"], 4),
            _fmt_num(best["brier"], 4),
        ])
    if sum_rows:
        lines.append("### Millor família per objectiu individual (AUC 6m CV)")
        lines.append("")
        lines.append(_md_table(
            ["Objectiu", "Millor família", "AUC 6m", "DE fold", "ECE-AJ 6m", "Brier 6m"],
            sum_rows,
        ))

    # Taula resum global per targets conjunts
    joint_sum_rows = []
    for jt in joint_targets:
        j_df = _read_csv_safe(os.path.join(in_dir, jt, "joint_cv_results.csv"))
        if j_df is None:
            continue
        for cn in _ordered_present(set(j_df["cause_name"].astype(str)), CAUSE_ORDER):
            sub_c = j_df[j_df["cause_name"] == cn].dropna(subset=["auc_6m"])
            if sub_c.empty:
                continue
            best = sub_c.sort_values(["auc_6m", "ece_6m"], ascending=[False, True]).iloc[0]
            joint_sum_rows.append([
                f"`{jt}`",
                CAUSE_LABELS.get(cn, cn),
                FAMILY_LABELS.get(best["model"], str(best["model"])),
                _fmt_num(best["auc_6m"], 3),
                _fmt_num(best["ece_6m"], 4),
                _fmt_num(best["resp_before_nut_auc_12m"], 3),
            ])
    if joint_sum_rows:
        lines.append("### Resum models conjunts (millor família per causa, 6m CV)")
        lines.append("")
        lines.append(_md_table(
            ["Objectiu conjunt", "Causa", "Millor família", "AUC 6m", "ECE-AJ 6m", "AUC Resp.<Nutr. 12m"],
            joint_sum_rows,
        ))

    for t in indiv_targets:
        lines.extend(_build_individual_section(in_dir, t, target_plots.get(t, {})))

    for jt in joint_targets:
        lines.extend(_build_joint_section(in_dir, jt))

    out_md = os.path.join(in_dir, "cv_benchmark_summary.md")
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")
    return out_md


def process_individual_target(in_dir: str, target: str) -> dict[str, list[str]]:
    t_dir = os.path.join(in_dir, target)
    plots_dir = os.path.join(t_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    heatmaps: list[str] = []
    other: list[str] = []

    grid_df = _read_csv_safe(os.path.join(t_dir, "grid_results.csv"))
    if grid_df is not None:
        heatmaps = plot_heatmaps(grid_df, target, plots_dir)

    dec_df = _read_csv_safe(os.path.join(t_dir, "cv_calibration_deciles.csv"))
    if dec_df is not None:
        f = plot_calibration_cv(dec_df, target, plots_dir)
        if f:
            other.append(f)

    coef_df = _read_csv_safe(os.path.join(t_dir, "logistic_coefficients.csv"))
    if coef_df is not None:
        f = plot_logistic_coefs(coef_df, target, plots_dir)
        if f:
            other.append(f)

    sp_df = _read_csv_safe(os.path.join(t_dir, "spline_partial_effects.csv"))
    if sp_df is not None:
        f = plot_spline_partial_effects(sp_df, target, plots_dir)
        if f:
            other.append(f)

    imp_df = _read_csv_safe(os.path.join(t_dir, "hgb_perm_importance_cv.csv"))
    if imp_df is not None:
        f = plot_hgb_perm_importance(imp_df, target, plots_dir)
        if f:
            other.append(f)

    pars_df = _read_csv_safe(os.path.join(t_dir, "parsimony_ablation_cv.csv"))
    if pars_df is not None:
        f = plot_parsimony_cv(pars_df, target, plots_dir)
        if f:
            other.append(f)

    sg_df = _read_csv_safe(os.path.join(t_dir, "subgroup_robustness_cv.csv"))
    if sg_df is not None:
        f = plot_subgroups_cv(sg_df, target, plots_dir)
        if f:
            other.append(f)

    print(f"[{target}] Generats {len(heatmaps)} heatmaps i {len(other)} gràfics a {plots_dir}", flush=True)
    return {"heatmaps": heatmaps, "other": other}


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Exp2: genera gràfics de robustesa/explicabilitat CV i informe Markdown."
    )
    ap.add_argument("--in-dir", default="results/experiments/exp2_cv_benchmark")
    args = ap.parse_args()

    in_dir = args.in_dir
    indiv_targets = [t for t in INDIVIDUAL_TARGETS if os.path.isdir(os.path.join(in_dir, t))]
    joint_targets = [t for t in JOINT_TARGETS if os.path.isdir(os.path.join(in_dir, t))]
    if not indiv_targets and not joint_targets:
        raise FileNotFoundError(f"No s'ha trobat cap subcarpeta d'objectiu ({ALL_TARGETS}) dins {in_dir}")

    target_plots: dict[str, dict[str, list[str]]] = {}
    for t in indiv_targets:
        target_plots[t] = process_individual_target(in_dir, t)

    summary_figs: list[str] = []
    f_menjar = _plot_domain_summary_cv(
        in_dir,
        MENJAR_TARGETS,
        "fig_summary_menjar_cv.png",
        "Resum 5-fold CV — Domini Menjar (6 mesos)",
    )
    if f_menjar:
        summary_figs.append(f_menjar)

    f_resp = _plot_domain_summary_cv(
        in_dir,
        RESPIRAR_TARGETS,
        "fig_summary_respirar_cv.png",
        "Resum 5-fold CV — Domini Respirar (6 mesos)",
    )
    if f_resp:
        summary_figs.append(f_resp)

    if joint_targets:
        f_joint = plot_summary_joint_cv(in_dir, joint_targets)
        if f_joint:
            summary_figs.append(f_joint)

    out_md = generate_markdown_report(in_dir, indiv_targets, joint_targets, summary_figs, target_plots)
    print(f"Fet: {out_md} | Resums: {summary_figs}", flush=True)


if __name__ == "__main__":
    main()
