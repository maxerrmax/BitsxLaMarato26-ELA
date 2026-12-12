"""
mn5_plot_robustness.py - Heatmaps de robustesa, explicabilitat i informe Markdown (MN5).

Llegeix els CSVs generats per `src/mn5_nutricio_benchmark.py` dins `--in-dir`
(per defecte `results/nutricio/robustness`), detecta automàticament els objectius
presents (`gastro_proc`, `deglucio2`, `pes5`) i genera:
  - Per a cada objectiu, dins `<in_dir>/<target>/plots/`:
      * 6 heatmaps 2D (AUC 6m 5-fold CV | ECE-AJ 6m)
      * fig_calibration_test.png
      * fig_logistic_coefs.png
      * fig_spline_partial_effects.png
      * fig_hgb_perm_importance.png
      * fig_parsimony.png
      * fig_subgroups_test.png
  - Resum global a `<in_dir>/fig_summary_all_targets.png`
  - Informe complet en català a `<in_dir>/robustness_report.md`

Ús:
    python src/mn5_plot_robustness.py --in-dir results/nutricio/robustness
"""
from __future__ import annotations

import argparse
import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except ImportError:
    sns = None

warnings.filterwarnings("ignore")

TARGETS = ("gastro_proc", "deglucio2", "pes5")
TARGET_LABELS = {
    "gastro_proc": "Gastrostomia (procediment)",
    "deglucio2": "Deglució <= 2 (necessitat)",
    "pes5": "Pèrdua de pes >= 5% (necessitat)",
}
FAMILIES_ORDER = ("logistic", "spline_gam", "tree", "hgb", "xgb")
MAIN_FAMILIES = ("logistic", "spline_gam", "hgb")
FAMILY_LABELS = {
    "logistic": "Logistic",
    "spline_gam": "Spline GAM",
    "tree": "Decision Tree",
    "hgb": "HistGBM",
    "xgb": "XGBoost",
    "lizio_afpm": "Lizio 2026 (AF-PM)",
}
FAMILY_COLORS = {
    "logistic": "#2b5c8f",
    "spline_gam": "#1b9e77",
    "tree": "#e6ab02",
    "hgb": "#d95f02",
    "xgb": "#7570b3",
    "lizio_afpm": "#555555",
}
SPLINE_COLS = (
    "Q3_Swallowing", "bulbar3", "motor",
    "fvc_L", "fvc_rel", "pes_canvi_pct",
    "edat", "mesos_inici", "dfs_inici",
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
    "inici_bulbar==1", "inici_bulbar==0",
    "home==1", "home==0",
    "escala_R==1", "escala_R==0",
    "fast_progressor==1", "fast_progressor==0",
    "primer_landmark==1", "primer_landmark==0",
)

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

    if sns is not None:
        sns.heatmap(
            mat,
            ax=ax,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            linewidths=0.6,
            linecolor="white",
            cbar_kws={"shrink": 0.88},
            annot_kws={"fontsize": 8},
        )
        ax.set_xticklabels(col_ticks, rotation=0)
        ax.set_yticklabels(row_ticks, rotation=0)
    else:
        im = ax.imshow(vals, cmap=cmap, aspect="auto")
        plt.colorbar(im, ax=ax, shrink=0.88)
        ax.set_xticks(np.arange(len(col_ticks)))
        ax.set_xticklabels(col_ticks)
        ax.set_yticks(np.arange(len(row_ticks)))
        ax.set_yticklabels(row_ticks)
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        mid = (vmin + vmax) / 2.0 if np.isfinite(vmin) and np.isfinite(vmax) else 0.0
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                txt = format(v, fmt.lstrip(".")) if fmt.startswith(".") else format(v, fmt)
                if np.isfinite(v):
                    txt_color = "white" if v > mid and cmap in ("YlGnBu", "YlOrRd") else "black"
                    ax.text(j, i, txt, ha="center", va="center", fontsize=8, color=txt_color)
                else:
                    ax.text(j, i, "NA", ha="center", va="center", fontsize=8, color="0.5")

    # Ressalta la millor cel·la del panell
    if np.isfinite(vals).any():
        idx_flat = int(np.nanargmax(vals) if best_mode == "max" else np.nanargmin(vals))
        bi, bj = np.unravel_index(idx_flat, vals.shape)
        x0, y0 = (bj, bi) if sns is not None else (bj - 0.5, bi - 0.5)
        ax.add_patch(Rectangle((x0, y0), 1, 1, fill=False, edgecolor="#111111", lw=2.0))

    ax.set_title(title, pad=8, fontweight="bold")
    ax.set_xlabel(col_label)
    ax.set_ylabel(row_label)


def plot_heatmaps(grid_df: pd.DataFrame, target: str, plots_dir: str) -> list[str]:
    generated = []
    for fam, fname, row_col, col_col, label in HEATMAP_SPECS:
        sub = grid_df[grid_df["family"] == fam].copy()
        if sub.empty or row_col not in sub.columns or col_col not in sub.columns:
            continue
        mat_auc = sub.pivot_table(index=row_col, columns=col_col, values="auc_6m", aggfunc="mean").sort_index().sort_index(axis=1)
        mat_ece = sub.pivot_table(index=row_col, columns=col_col, values="ece_6m", aggfunc="mean").sort_index().sort_index(axis=1)
        if mat_auc.empty or mat_ece.empty:
            continue

        fig, axs = plt.subplots(1, 2, figsize=(11.8, 4.6))
        _draw_heatmap_panel(
            axs[0], mat_auc, "5-fold CV AUC (6m)", row_col, col_col,
            cmap="YlGnBu", fmt=".3f", best_mode="max",
        )
        _draw_heatmap_panel(
            axs[1], mat_ece, "Calibration Error ECE-AJ (6m)", row_col, col_col,
            cmap="YlOrRd", fmt=".4f", best_mode="min",
        )
        extra = ""
        if fam == "hgb_reg" and {"max_depth", "min_samples_leaf"}.issubset(sub.columns):
            md = _fmt_tick(sub["max_depth"].iloc[0])
            msl = _fmt_tick(sub["min_samples_leaf"].iloc[0])
            extra = f" (max_depth={md}, min_samples_leaf={msl})"
        fig.suptitle(f"{target} — {label}{extra}", fontsize=11.5, fontweight="bold", y=1.01)
        fig.tight_layout()
        out_path = os.path.join(plots_dir, fname)
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        generated.append(fname)
    return generated


def plot_calibration_test(dec_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    sub = dec_df[dec_df["subset"] == "all"].copy()
    if sub.empty:
        return None
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.6))
    for ax, hm in zip(axs, (6, 12)):
        df_h = sub[sub["horizon_m"] == hm]
        mx = 0.05
        for fam in FAMILIES_ORDER:
            d = df_h[df_h["model"] == fam].sort_values("decile")
            d = d.dropna(subset=["pred_mean", "obs_aj"])
            if d.empty:
                continue
            ax.plot(
                d["pred_mean"], d["obs_aj"], "o-",
                ms=4, lw=1.6, color=FAMILY_COLORS.get(fam, None),
                label=FAMILY_LABELS.get(fam, fam),
            )
            mx = max(mx, float(d["pred_mean"].max()), float(d["obs_aj"].max()))
        lim = min(1.0, mx * 1.08)
        ax.plot([0, lim], [0, lim], "--", color="0.45", lw=1.0, label="Ideal (y=x)")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.25, lw=0.6)
        ax.set_title(f"Calibració a test — {hm} mesos", fontweight="bold")
        ax.set_xlabel("Risc predit mitjà (decils)")
        ax.set_ylabel("Incidència observada (Aalen–Johansen)")
    axs[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"{target} — Corbes de calibració a test", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fname = "fig_calibration_test.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_logistic_coefs(coef_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    df = coef_df.copy()
    non_mes = df[~df["feature"].astype(str).str.startswith("mes__") & ~df["feature"].astype(str).str.contains("missingindicator")]
    if len(non_mes) >= 10:
        df = non_mes.copy()
    else:
        df = df[~df["feature"].astype(str).str.startswith("mes__")].copy()
    if df.empty:
        return None
    df["clean_feat"] = (
        df["feature"].astype(str)
        .str.replace("num__missingindicator_", "miss: ", regex=False)
        .str.replace("num__", "", regex=False)
    )
    df = df.assign(abs_c=df["coef_mean"].abs()).sort_values("abs_c", ascending=False).head(15)
    df = df.sort_values("abs_c", ascending=True)

    fig, ax = plt.subplots(figsize=(7.6, 5.2))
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
    cols = [c for c in SPLINE_COLS if c in set(sp_df["feature"])]
    if not cols:
        return None
    fig, axs = plt.subplots(3, 3, figsize=(11.5, 8.8))
    for ax, col in zip(axs.flat, SPLINE_COLS):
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
    for ax in axs.flat[len(SPLINE_COLS):]:
        ax.set_visible(False)
    fig.suptitle(f"{target} — Efectes parcials del Spline GAM (mes 6, resta a la mediana)", fontsize=11.5, fontweight="bold", y=1.01)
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
    fig, ax = plt.subplots(figsize=(7.6, 5.2))
    xerr = df["importance_std"].fillna(0.0).to_numpy() if "importance_std" in df.columns else None
    ax.barh(df["feature"], df["importance_mean"], xerr=xerr, color="#d95f02", ecolor="0.25", capsize=2.5, alpha=0.9)
    ax.axvline(0.0, color="0.4", lw=0.9)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_xlabel("Caiguda d'AUC a 6m per permutació (mitjana ± DE)")
    subt = f" (AUC base test = {base_auc:.3f})" if np.isfinite(base_auc) else ""
    ax.set_title(f"{target} — Top-15 importància per permutació HGB{subt}", fontweight="bold")
    fig.tight_layout()
    fname = "fig_hgb_perm_importance.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_parsimony(pars_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    df = pars_df[pars_df["eval_split"] == "test"].copy()
    if df.empty:
        return None
    fs_order = [("full", "full (35)"), ("clinical_core", "clinical_core (12)"), ("bedside_5", "bedside_5 (5)")]
    models = [m for m in MAIN_FAMILIES if m in set(df["model"])]
    if not models:
        return None

    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.4))
    x = np.arange(len(fs_order))
    width = 0.24
    for ax, metric, title in zip(axs, ("auc_6m", "auc_12m"), ("AUC 6m (test)", "AUC 12m (test)")):
        vals_all = df[metric].dropna().to_numpy()
        ymin = max(0.45, float(np.min(vals_all)) - 0.05) if len(vals_all) else 0.5
        ymax = min(1.0, float(np.max(vals_all)) + 0.04) if len(vals_all) else 1.0
        for idx_m, fam in enumerate(models):
            offset = (idx_m - (len(models) - 1) / 2.0) * width
            ys = []
            for fs_key, _ in fs_order:
                row = df[(df["model"] == fam) & (df["feature_set"] == fs_key)]
                ys.append(float(row[metric].iloc[0]) if not row.empty else np.nan)
            bars = ax.bar(x + offset, ys, width=width * 0.92, color=FAMILY_COLORS.get(fam), label=FAMILY_LABELS.get(fam, fam))
            for b, v in zip(bars, ys):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2.0, v + (ymax - ymin) * 0.015, f"{v:.3f}",
                            ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in fs_order])
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("AUC dependent del temps")
    axs[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(f"{target} — Ablació de parsimònia a test (35 vs 12 vs 5 variables)", fontsize=11.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fname = "fig_parsimony.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_subgroups_test(sg_df: pd.DataFrame, target: str, plots_dir: str) -> str | None:
    df = sg_df[sg_df["horizon_m"] == 6].copy()
    if df.empty:
        return None
    present_sgs = [s for s in SUBGROUP_ORDER if s in set(df["subgroup"])]
    if not present_sgs:
        present_sgs = sorted(df["subgroup"].unique())
    models = [m for m in MAIN_FAMILIES if m in set(df["model"])]
    if not models:
        return None

    # Ordre de dalt a baix
    sgs_plot = list(reversed(present_sgs))
    y = np.arange(len(sgs_plot))
    height = 0.25

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    vals_all = df["auc"].dropna().to_numpy()
    xmin = max(0.45, float(np.min(vals_all)) - 0.06) if len(vals_all) else 0.5
    xmax = min(1.02, float(np.max(vals_all)) + 0.05) if len(vals_all) else 1.0

    for idx_m, fam in enumerate(models):
        offset = ((len(models) - 1) / 2.0 - idx_m) * height
        xs = []
        for sg in sgs_plot:
            row = df[(df["model"] == fam) & (df["subgroup"] == sg)]
            xs.append(float(row["auc"].iloc[0]) if not row.empty else np.nan)
        bars = ax.barh(y + offset, xs, height=height * 0.9, color=FAMILY_COLORS.get(fam), label=FAMILY_LABELS.get(fam, fam))
        for b, v in zip(bars, xs):
            if np.isfinite(v):
                ax.text(v + (xmax - xmin) * 0.008, b.get_y() + b.get_height() / 2.0, f"{v:.3f}",
                        va="center", ha="left", fontsize=7.5)

    ylabels = []
    for sg in sgs_plot:
        r0 = df[df["subgroup"] == sg].iloc[0]
        ylabels.append(f"{sg}  (n={int(r0['n'])}, ev={int(r0['n_events'])})")
    ax.set_yticks(y)
    ax.set_yticklabels(ylabels)
    ax.set_xlim(xmin, xmax)
    ax.axvline(0.5, color="0.6", ls="--", lw=0.8)
    ax.grid(axis="x", alpha=0.25, lw=0.6)
    ax.set_xlabel("AUC a 6 mesos (test)")
    ax.set_title(f"{target} — Robustesa per subgrups a test (6m)", fontweight="bold")
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fname = "fig_subgroups_test.png"
    fig.savefig(os.path.join(plots_dir, fname), dpi=200, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_summary_all_targets(in_dir: str, targets: list[str]) -> str | None:
    rows = []
    for t in targets:
        df = _read_csv_safe(os.path.join(in_dir, t, "test_comparison.csv"))
        if df is None:
            continue
        sub = df[(df["subset"] == "all") & (df["horizon_m"] == 6)]
        if not sub.empty:
            rows.append(sub)
    if not rows:
        return None
    df_all = pd.concat(rows, ignore_index=True)
    families = [f for f in FAMILIES_ORDER if f in set(df_all["model"])]
    if not families:
        return None

    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(len(targets))
    width = 0.8 / max(len(families), 1)

    for ax, metric, title, fmt, is_auc in [
        (axs[0], "auc", "AUC 6m a test", ".3f", True),
        (axs[1], "ece_aj", "Error de calibració ECE-AJ 6m a test", ".4f", False),
    ]:
        vals = df_all[metric].dropna().to_numpy()
        if is_auc:
            ymin = max(0.45, float(np.min(vals)) - 0.05) if len(vals) else 0.5
            ymax = min(1.0, float(np.max(vals)) + 0.04) if len(vals) else 1.0
        else:
            ymin = 0.0
            ymax = (float(np.max(vals)) * 1.18) if len(vals) and np.max(vals) > 0 else 0.1

        for idx_f, fam in enumerate(families):
            offset = (idx_f - (len(families) - 1) / 2.0) * width
            ys = []
            for t in targets:
                r = df_all[(df_all["target"] == t) & (df_all["model"] == fam)]
                ys.append(float(r[metric].iloc[0]) if not r.empty else np.nan)
            bars = ax.bar(x + offset, ys, width=width * 0.92, color=FAMILY_COLORS.get(fam), label=FAMILY_LABELS.get(fam, fam))
            for b, v in zip(bars, ys):
                if np.isfinite(v):
                    ax.text(b.get_x() + b.get_width() / 2.0, v + (ymax - ymin) * 0.015, format(v, fmt),
                            ha="center", va="bottom", fontsize=7.0, rotation=45 if len(families) >= 4 else 0)
        short_lbls = {
            "gastro_proc": "gastro_proc\n(Procediment)",
            "deglucio2": "deglucio2\n(Deglució <= 2)",
            "pes5": "pes5\n(Pes >= 5%)",
        }
        ax.set_xticks(x)
        ax.set_xticklabels([short_lbls.get(t, t) for t in targets], fontsize=9.0)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.25, lw=0.6)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel("AUC" if is_auc else "ECE-AJ")

    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=len(families), frameon=False, fontsize=8.5)
    fig.suptitle("Comparativa global a test per objectiu i família de models (6 mesos)", fontsize=12, fontweight="bold", y=1.06)
    fig.tight_layout()
    fname = "fig_summary_all_targets.png"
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


def _build_target_section(in_dir: str, target: str, plot_files: dict[str, list[str]]) -> list[str]:
    t_dir = os.path.join(in_dir, target)
    lines = [
        f"## {target} — {TARGET_LABELS.get(target, target)}",
        "",
    ]

    # 1. Comparativa de famílies a test
    tc_df = _read_csv_safe(os.path.join(t_dir, "test_comparison.csv"))
    lines.append("### 1. Comparativa de famílies a `test`")
    lines.append("")
    if tc_df is not None:
        all_df = tc_df[tc_df["subset"] == "all"]
        rows = []
        for fam in FAMILIES_ORDER:
            sub = all_df[all_df["model"] == fam]
            if sub.empty:
                continue
            by_h = sub.set_index("horizon_m")
            a3 = by_h.loc[3, "auc"] if 3 in by_h.index else np.nan
            a6 = by_h.loc[6, "auc"] if 6 in by_h.index else np.nan
            a12 = by_h.loc[12, "auc"] if 12 in by_h.index else np.nan
            ece6 = by_h.loc[6, "ece_aj"] if 6 in by_h.index else np.nan
            br6 = by_h.loc[6, "brier"] if 6 in by_h.index else np.nan
            pm6 = by_h.loc[6, "pred_mean"] if 6 in by_h.index else np.nan
            oaj6 = by_h.loc[6, "obs_aj"] if 6 in by_h.index else np.nan
            bp = str(by_h.loc[6, "best_params"]) if 6 in by_h.index else "{}"
            rows.append([
                FAMILY_LABELS.get(fam, fam),
                _fmt_num(a3, 3), _fmt_num(a6, 3), _fmt_num(a12, 3),
                _fmt_num(ece6, 4), _fmt_num(br6, 4),
                _fmt_num(pm6, 3), _fmt_num(oaj6, 3),
                f"`{bp}`",
            ])
        lines.append(_md_table(
            ["Família", "AUC 3m", "AUC 6m", "AUC 12m", "ECE-AJ 6m", "Brier 6m", "Pred mitjana 6m", "Obs AJ 6m", "Millors hiperparàmetres"],
            rows,
        ))
        if "fig_calibration_test.png" in plot_files.get("other", []):
            lines.append(f"![Calibració a test ({target})]({target}/plots/fig_calibration_test.png)")
            lines.append("")

        # Comparació amb Lizio 2026 si existeix
        lz_df = tc_df[tc_df["subset"] == "amb_FVC"]
        if not lz_df.empty:
            lines.append("### 2. Comparació amb Lizio 2026 (AF-PM, landmarks amb FVC recent a 6m)")
            lines.append("")
            lz_rows = []
            for fam in ("lizio_afpm",) + FAMILIES_ORDER:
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
        lines.append("_Fitxer `test_comparison.csv` no trobat._\n")

    # 3. Estabilitat de l'altiplà d'hiperparàmetres
    gs_df = _read_csv_safe(os.path.join(t_dir, "grid_stability.csv"))
    lines.append("### 3. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)")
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
            ["Grid", "Configs", "Millor AUC 6m", "Mediana AUC", "DE AUC", "IQR AUC", "Rang AUC", "% a <=0.005 del millor", "Millor ECE 6m", "Mediana ECE"],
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

    # 4. Explicabilitat
    lines.append("### 4. Explicabilitat")
    lines.append("")
    exp_links = []
    for fname, title in [
        ("fig_logistic_coefs.png", "Coeficients estandarditzats Logistic (Top-15, 5 folds)"),
        ("fig_spline_partial_effects.png", "Efectes parcials Spline GAM (9 variables clíniques)"),
        ("fig_hgb_perm_importance.png", "Importància per permutació HGB a test (Top-15)"),
    ]:
        if fname in plot_files.get("other", []):
            exp_links.append(f"#### {title}\n\n![{title}]({target}/plots/{fname})\n")
    if os.path.isfile(os.path.join(t_dir, "tree_rules.txt")):
        exp_links.append(f"- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`]({target}/tree_rules.txt)\n")
    lines.extend(exp_links if exp_links else ["_Sense gràfics d'explicabilitat._\n"])

    # 5. Parsimònia
    pars_df = _read_csv_safe(os.path.join(t_dir, "parsimony_ablation.csv"))
    lines.append("### 5. Ablació de parsimònia (`35 vs 12 vs 5`)")
    lines.append("")
    if pars_df is not None:
        pars_rows = []
        for _, r in pars_df.sort_values(["eval_split", "model", "n_features"], ascending=[True, True, False]).iterrows():
            pars_rows.append([
                str(r["eval_split"]),
                FAMILY_LABELS.get(r["model"], str(r["model"])),
                f"{r['feature_set']} ({int(r['n_features'])})",
                _fmt_num(r["auc_6m"], 3),
                _fmt_num(r["auc_12m"], 3),
                _fmt_num(r["ece_6m"], 4),
                _fmt_num(r["brier_6m"], 4),
            ])
        lines.append(_md_table(
            ["Split", "Model", "Conjunt (vars)", "AUC 6m", "AUC 12m", "ECE-AJ 6m", "Brier 6m"],
            pars_rows,
        ))
        if "fig_parsimony.png" in plot_files.get("other", []):
            lines.append(f"![Ablació de parsimònia ({target})]({target}/plots/fig_parsimony.png)")
            lines.append("")
    else:
        lines.append("_Fitxer `parsimony_ablation.csv` no trobat._\n")

    # 6. Estabilitat multi-seed
    ms_df = _read_csv_safe(os.path.join(t_dir, "multiseed_stability.csv"))
    lines.append("### 6. Estabilitat multi-seed (`seeds 0..4` a `test`)")
    lines.append("")
    if ms_df is not None:
        ms_rows = []
        for fam in ("hgb", "xgb"):
            sub = ms_df[ms_df["model"] == fam]
            if sub.empty:
                continue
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
        lines.append("_Fitxer `multiseed_stability.csv` no trobat._\n")

    # 7. Sensibilitat a la censura per intervals
    cens_df = _read_csv_safe(os.path.join(t_dir, "censoring_sensitivity.csv"))
    lines.append("### 7. Sensibilitat a la censura per intervals (`mid / hi / lo` a `test`)")
    lines.append("")
    if cens_df is not None:
        c_rows = []
        for _, r in cens_df.iterrows():
            c_rows.append([
                FAMILY_LABELS.get(r["model"], str(r["model"])),
                str(r["censor_mode"]),
                str(int(r["n_test"])),
                _fmt_num(r["auc_6m"], 3),
                _fmt_num(r["auc_12m"], 3),
                _fmt_num(r["ece_6m"], 4),
                _fmt_num(r["brier_6m"], 4),
            ])
        lines.append(_md_table(
            ["Model", "Mode censura", "n test", "AUC 6m", "AUC 12m", "ECE-AJ 6m", "Brier 6m"],
            c_rows,
        ))
    else:
        lines.append("_Fitxer `censoring_sensitivity.csv` no trobat._\n")

    # 8. Robustesa per subgrups
    sg_df = _read_csv_safe(os.path.join(t_dir, "subgroup_robustness.csv"))
    lines.append("### 8. Robustesa per subgrups a `test` (AUC 6m)")
    lines.append("")
    if sg_df is not None:
        sg6 = sg_df[sg_df["horizon_m"] == 6]
        sgs = [s for s in SUBGROUP_ORDER if s in set(sg6["subgroup"])] or sorted(sg6["subgroup"].unique())
        sg_rows = []
        for sg in sgs:
            sub = sg6[sg6["subgroup"] == sg]
            if sub.empty:
                continue
            n_sg = int(sub["n"].iloc[0])
            nev_sg = int(sub["n_events"].iloc[0])
            aucs = []
            for fam in MAIN_FAMILIES:
                rf = sub[sub["model"] == fam]
                aucs.append(_fmt_num(rf["auc"].iloc[0], 3) if not rf.empty else "—")
            sg_rows.append([f"`{sg}`", str(n_sg), str(nev_sg)] + aucs)
        lines.append(_md_table(
            ["Subgrup", "n", "Esdeveniments 6m", "Logistic AUC 6m", "Spline GAM AUC 6m", "HistGBM AUC 6m"],
            sg_rows,
        ))
        if "fig_subgroups_test.png" in plot_files.get("other", []):
            lines.append(f"![Subgrups a test ({target})]({target}/plots/fig_subgroups_test.png)")
            lines.append("")
    else:
        lines.append("_Fitxer `subgroup_robustness.csv` no trobat._\n")

    return lines


def generate_markdown_report(
    in_dir: str,
    targets: list[str],
    summary_fig: str | None,
    target_plots: dict[str, dict[str, list[str]]],
) -> str:
    lines = [
        "# Informe de robustesa, calibració i explicabilitat — Nutrició (MN5)",
        "",
        f"Objectius analitzats: {', '.join(f'`{t}`' for t in targets)}.",
        "",
    ]

    if summary_fig:
        lines.extend([
            "## Resum global a `test` (6 mesos)",
            "",
            f"![Resum global tots els objectius]({summary_fig})",
            "",
        ])

    # Taula resum global del millor model per objectiu
    sum_rows = []
    for t in targets:
        tc = _read_csv_safe(os.path.join(in_dir, t, "test_comparison.csv"))
        if tc is None:
            continue
        sub6 = tc[(tc["subset"] == "all") & (tc["horizon_m"] == 6)].dropna(subset=["auc"])
        if sub6.empty:
            continue
        best = sub6.sort_values(["auc", "ece_aj"], ascending=[False, True]).iloc[0]
        sum_rows.append([
            f"`{t}`",
            FAMILY_LABELS.get(best["model"], str(best["model"])),
            _fmt_num(best["auc"], 3),
            _fmt_num(best["ece_aj"], 4),
            _fmt_num(best["brier"], 4),
        ])
    if sum_rows:
        lines.append(_md_table(
            ["Objectiu", "Millor família (AUC 6m test)", "AUC 6m", "ECE-AJ 6m", "Brier 6m"],
            sum_rows,
        ))

    for t in targets:
        lines.extend(_build_target_section(in_dir, t, target_plots.get(t, {})))

    out_md = os.path.join(in_dir, "robustness_report.md")
    with open(out_md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines).rstrip() + "\n")
    return out_md


def process_target(in_dir: str, target: str) -> dict[str, list[str]]:
    t_dir = os.path.join(in_dir, target)
    plots_dir = os.path.join(t_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    heatmaps: list[str] = []
    other: list[str] = []

    grid_df = _read_csv_safe(os.path.join(t_dir, "grid_results.csv"))
    if grid_df is not None:
        heatmaps = plot_heatmaps(grid_df, target, plots_dir)

    dec_df = _read_csv_safe(os.path.join(t_dir, "test_calibration_deciles.csv"))
    if dec_df is not None:
        f = plot_calibration_test(dec_df, target, plots_dir)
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

    imp_df = _read_csv_safe(os.path.join(t_dir, "hgb_perm_importance.csv"))
    if imp_df is not None:
        f = plot_hgb_perm_importance(imp_df, target, plots_dir)
        if f:
            other.append(f)

    pars_df = _read_csv_safe(os.path.join(t_dir, "parsimony_ablation.csv"))
    if pars_df is not None:
        f = plot_parsimony(pars_df, target, plots_dir)
        if f:
            other.append(f)

    sg_df = _read_csv_safe(os.path.join(t_dir, "subgroup_robustness.csv"))
    if sg_df is not None:
        f = plot_subgroups_test(sg_df, target, plots_dir)
        if f:
            other.append(f)

    print(f"[{target}] Generats {len(heatmaps)} heatmaps i {len(other)} gràfics a {plots_dir}", flush=True)
    return {"heatmaps": heatmaps, "other": other}


def main() -> None:
    ap = argparse.ArgumentParser(description="Genera gràfics de robustesa i informe Markdown (MN5)")
    ap.add_argument("--in-dir", default="results/nutricio/robustness")
    args = ap.parse_args()

    in_dir = args.in_dir
    targets = [t for t in TARGETS if os.path.isdir(os.path.join(in_dir, t))]
    if not targets:
        raise FileNotFoundError(f"No s'ha trobat cap subcarpeta d'objectiu ({TARGETS}) dins {in_dir}")

    target_plots: dict[str, dict[str, list[str]]] = {}
    for t in targets:
        target_plots[t] = process_target(in_dir, t)

    summary_fig = plot_summary_all_targets(in_dir, targets)
    out_md = generate_markdown_report(in_dir, targets, summary_fig, target_plots)
    print(f"Fet: {out_md}" + (f" i {summary_fig}" if summary_fig else ""), flush=True)


if __name__ == "__main__":
    main()
