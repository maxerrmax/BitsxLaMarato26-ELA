"""
exp1_feature_ablation.py - Ablacio progressiva de features i audit d'etiquetatge en 5-fold CV.

Executa estrictament sobre data_proc/train/ (NO toca mai data_proc/test/):
  1. Ablacio de 5 conjunts progressius (v1_base -> v5_full) amb 2 models (logistic, hgb_small).
  2. Audit d'etiquetatge en 5-fold CV:
     - vni_proc: use_ae_vni=False vs use_ae_vni=True (refinament amb ADVERSEEVENTS).
     - fvc50 (nomes FVC) vs vc50 (FVC+SVC unificat).
     - Baseline publicat Ackrivo 2019 (6 variables amb regressio logistica) per a vni_proc i vc50.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.features_pipeline import (  # noqa: E402
    FEATURE_SETS,
    auc_t,
    brier_t,
    build_landmarks,
    calib_ece_aj,
    eval_cv_5fold,
    load_split_bundle,
)

warnings.filterwarnings("ignore")

DEFAULT_TARGETS = ["gastro_proc", "deglucio2", "pes5", "vni_proc", "vc50"]
ABLATION_SETS = ["v1_base", "v2_svc", "v3_vitals", "v4_labs", "v5_full"]
MODELS = ["logistic", "hgb_small"]
ACKRIVO_FEATS = ["edat", "retard_diag", "inici_bulbar", "vc_pct", "total_alsfrs", "disp"]


def make_logistic(feat_cols: list[str]):
    """Pipeline de regressio logistica multinomial amb imputacio i escalat."""
    cols = list(feat_cols)
    pre = ColumnTransformer([
        (
            "num",
            make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
            cols,
        ),
        ("mes", OneHotEncoder(handle_unknown="ignore"), ["mes"]),
    ])
    return make_pipeline(pre, LogisticRegression(C=0.05, max_iter=1000))


def make_hgb_small():
    """HistGradientBoostingClassifier regularitzat i rapid per a ablacio."""
    return HistGradientBoostingClassifier(
        max_depth=3,
        min_samples_leaf=500,
        learning_rate=0.05,
        max_iter=250,
        l2_regularization=10.0,
        random_state=42,
    )


def _make_model_fn(model_name: str, feat_cols: list[str]):
    if model_name == "logistic":
        return lambda: make_logistic(feat_cols)
    if model_name == "hgb_small":
        return make_hgb_small
    raise ValueError(f"Model desconegut: {model_name}")


def _eval_single_config(
    target: str,
    fset_name: str,
    feat_cols: list[str],
    model_name: str,
    lm_sub: pd.DataFrame,
    n_landmarks: int,
    n_pacients: int,
) -> dict:
    """Executa eval_cv_5fold per a una configuracio (target, feature_set, model)."""
    res = eval_cv_5fold(_make_model_fn(model_name, feat_cols), lm_sub, feat_cols, n_classes=3, causes=(1,))
    return {
        "target": target,
        "feature_set": fset_name,
        "n_feats": len(feat_cols),
        "model": model_name,
        "n_landmarks": n_landmarks,
        "n_pacients": n_pacients,
        "auc_3m": res["auc_3m"],
        "auc_6m": res["auc_6m"],
        "auc_12m": res["auc_12m"],
        "fold_std_auc_6m": res["fold_std_auc_6m"],
        "ece_6m": res["ece_6m"],
        "ece_12m": res["ece_12m"],
        "brier_6m": res["brier_6m"],
        "pred_6m": res["pred_6m"],
        "obs_aj_6m": res["obs_aj_6m"],
    }


def _run_cv_with_counts(
    lm: pd.DataFrame,
    feat_cols: list[str],
    model_name: str,
) -> tuple[dict, int]:
    """Executa 5-fold CV i calcula casos avaluables a 6m sobre prediccions OOF."""
    res = eval_cv_5fold(_make_model_fn(model_name, feat_cols), lm, feat_cols, n_classes=3, causes=(1,))
    p6 = res["oof"][:, 5, 1]
    # Revalidem metrica de casos a 6m i Brier/ECE amb les funcions del nucli
    _, n_casos_6m = auc_t(p6, lm, k=1, t=6)
    _ = calib_ece_aj(p6, lm, k=1, t=6)
    _ = brier_t(p6, lm, k=1, t=6)
    return res, int(n_casos_6m)


def _cohort_counts(lm: pd.DataFrame) -> dict[str, int]:
    return {
        "n_pacients": int(lm["subject_id"].nunique()),
        "n_landmarks": int(len(lm)),
        "n_casos_lm": int((lm["causa"] == 1).sum()),
        "n_casos_pac": int(lm.loc[lm["causa"] == 1, "subject_id"].nunique()),
    }


def _vni_ae_diff(lm_no_ae: pd.DataFrame, lm_ae: pd.DataFrame) -> dict[str, int]:
    """Compara canvis de pacients i casos entre VNI sense AE vs amb AE."""
    def per_pac(lm: pd.DataFrame) -> pd.DataFrame:
        sids = lm["subject_id"].unique()
        ev = lm[lm["causa"] == 1]
        ev_sids = set(ev["subject_id"].unique())
        t_ev = (ev["L"] + ev["T"] * 30.44).groupby(ev["subject_id"]).min()
        out = pd.DataFrame(index=sids)
        out["has_ev"] = out.index.isin(ev_sids)
        out["t_ev"] = out.index.map(t_ev)
        return out

    p_no = per_pac(lm_no_ae)
    p_ae = per_pac(lm_ae)
    both = p_no.join(p_ae, lsuffix="_no", rsuffix="_ae", how="outer")

    excluded_prev = int((both["has_ev_no"].notna() & both["has_ev_ae"].isna()).sum())
    gained_ev = int((~both["has_ev_no"].fillna(False) & both["has_ev_ae"].fillna(False)).sum())
    lost_ev = int((both["has_ev_no"].fillna(False) & ~both["has_ev_ae"].fillna(False)).sum())
    refined_time = int(
        (
            both["has_ev_no"].fillna(False)
            & both["has_ev_ae"].fillna(False)
            & (np.abs(both["t_ev_no"] - both["t_ev_ae"]) > 1.0)
        ).sum()
    )
    return {
        "excluded_prev": excluded_prev,
        "gained_ev": gained_ev,
        "lost_ev": lost_ev,
        "refined_time": refined_time,
        "total_changed": excluded_prev + gained_ev + lost_ev + refined_time,
        "net_delta_casos_pac": int(p_ae["has_ev"].sum() - p_no["has_ev"].sum()),
    }


def _format_summary(
    ablation_df: pd.DataFrame,
    audit_df: pd.DataFrame,
    vni_diff: dict[str, int],
    n_train_total: int,
) -> str:
    lines = [
        "=== EXP1: ABLACIO DE FEATURES I AUDIT D'ETIQUETATGE (5-FOLD CV EN TRAIN) ===",
        f"Pacients totals a train: {n_train_total} (test hold-out intacte)",
        "",
        "--- 1. ABLACIO PROGRESSIVA (v1_base -> v5_full) ---",
    ]
    for target, g_t in ablation_df.groupby("target", sort=False):
        lines.append(f"\nTarget: {target} (n_pac={int(g_t['n_pacients'].iloc[0])}, n_lm={int(g_t['n_landmarks'].iloc[0])})")
        for model, g_m in g_t.groupby("model", sort=False):
            lines.append(f"  Model: {model}")
            for _, row in g_m.iterrows():
                lines.append(
                    f"    {row['feature_set']:10s} (p={int(row['n_feats']):2d}) | "
                    f"AUC 3m/6m/12m: {row['auc_3m']:.4f} / {row['auc_6m']:.4f} / {row['auc_12m']:.4f} "
                    f"(std6={row['fold_std_auc_6m']:.4f}) | "
                    f"ECE 6m/12m: {row['ece_6m']:.4f} / {row['ece_12m']:.4f} | Brier6: {row['brier_6m']:.4f}"
                )
            v1 = g_m[g_m["feature_set"] == "v1_base"]
            v5 = g_m[g_m["feature_set"] == "v5_full"]
            if len(v1) and len(v5):
                r1, r5 = v1.iloc[0], v5.iloc[0]
                lines.append(
                    f"    -> DELTA (v5_full - v1_base): "
                    f"dAUC_6m={r5['auc_6m'] - r1['auc_6m']:+.4f}, "
                    f"dAUC_12m={r5['auc_12m'] - r1['auc_12m']:+.4f}, "
                    f"dECE_6m={r5['ece_6m'] - r1['ece_6m']:+.4f}, "
                    f"dBrier_6m={r5['brier_6m'] - r1['brier_6m']:+.4f}"
                )

    lines.extend([
        "",
        "--- 2. AUDIT D'ETIQUETATGE (5-FOLD CV EN TRAIN) ---",
        (
            f"Canvis VNI (use_ae_vni=True vs False): "
            f"nous_casos_AE={vni_diff['gained_ev']}, "
            f"refinats_temps={vni_diff['refined_time']}, "
            f"exclosos_prevalents={vni_diff['excluded_prev']}, "
            f"perduts={vni_diff['lost_ev']}, "
            f"total_pacients_afectats={vni_diff['total_changed']}, "
            f"delta_net_casos_pac={vni_diff['net_delta_casos_pac']:+d}"
        ),
    ])
    for grp, g in audit_df.groupby("audit_group", sort=False):
        lines.append(f"\n  [{grp}]")
        for _, r in g.iterrows():
            lines.append(
                f"    {r['variant']:18s} | target={r['target']:9s} | model={r['model']:9s} | "
                f"pac={int(r['n_pacients'])} ({r['pct_cohort']:.1f}%) | casos_pac={int(r['n_casos_pac'])} | "
                f"AUC6={r['auc_6m']:.4f} | AUC12={r['auc_12m']:.4f} | ECE6={r['ece_6m']:.4f} | Brier6={r['brier_6m']:.4f}"
            )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Exp1: ablacio de features i audit d'etiquetatge en 5-fold CV (train).")
    ap.add_argument("--data-proc", default="data_proc", help="Directori arrel de data_proc.")
    ap.add_argument("--out-dir", default="results/experiments/exp1_ablation", help="Directori de sortida.")
    ap.add_argument("--n-jobs", type=int, default=8, help="Nombre de processos en paral·lel per joblib.")
    ap.add_argument("--targets", nargs="+", default=DEFAULT_TARGETS, help="Llista d'objectius a avaluar.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    train_dir = os.path.join(args.data_proc, "train")
    print(f"Carregant bundle de train des de: {train_dir}", flush=True)
    bundle = load_split_bundle(train_dir)
    n_train_total = int(len(bundle["pac"]))
    assert bundle["pac"]["fold"].isin([0, 1, 2, 3, 4]).all(), "Train ha de tenir fold en 0..4"

    # 1. Construccio de landmarks per als targets d'ablacio (nomes train)
    landmarks_map: dict[str, pd.DataFrame] = {}
    for target in args.targets:
        print(f"Construint landmarks per a {target}...", flush=True)
        landmarks_map[target] = build_landmarks(bundle, target=target, censor_mode="mid", use_ae_vni=False)

    # 2. Ablacio progressiva en paral·lel
    tasks = []
    for target in args.targets:
        lm = landmarks_map[target]
        n_lm = int(len(lm))
        n_pac = int(lm["subject_id"].nunique())
        for fset_name in ABLATION_SETS:
            feat_cols = FEATURE_SETS[fset_name]
            lm_sub = lm[feat_cols + ["fold", "T", "causa"]].copy()
            for model_name in MODELS:
                tasks.append((target, fset_name, feat_cols, model_name, lm_sub, n_lm, n_pac))

    print(f"Executant {len(tasks)} configuracions d'ablacio en 5-fold CV (n_jobs={args.n_jobs})...", flush=True)
    ablation_rows = Parallel(n_jobs=args.n_jobs)(
        delayed(_eval_single_config)(*t) for t in tasks
    )
    ablation_cols = [
        "target", "feature_set", "n_feats", "model", "n_landmarks", "n_pacients",
        "auc_3m", "auc_6m", "auc_12m", "fold_std_auc_6m", "ece_6m", "ece_12m",
        "brier_6m", "pred_6m", "obs_aj_6m",
    ]
    ablation_df = pd.DataFrame(ablation_rows)[ablation_cols]

    # 3. Audit d'etiquetatge en 5-fold CV (nomes train)
    print("Executant audit d'etiquetatge en 5-fold CV...", flush=True)
    lm_vni_no_ae = landmarks_map.get("vni_proc")
    if lm_vni_no_ae is None:
        lm_vni_no_ae = build_landmarks(bundle, target="vni_proc", censor_mode="mid", use_ae_vni=False)
    lm_vni_ae = build_landmarks(bundle, target="vni_proc", censor_mode="mid", use_ae_vni=True)
    vni_diff = _vni_ae_diff(lm_vni_no_ae, lm_vni_ae)

    lm_fvc50 = build_landmarks(bundle, target="fvc50", censor_mode="mid", use_ae_vni=False)
    lm_vc50 = landmarks_map.get("vc50")
    if lm_vc50 is None:
        lm_vc50 = build_landmarks(bundle, target="vc50", censor_mode="mid", use_ae_vni=False)

    # Prepara variable total_alsfrs aproximada per al baseline Ackrivo 2019
    lm_vni_ack = lm_vni_no_ae.copy()
    lm_vni_ack["total_alsfrs"] = lm_vni_ack["bulbar3"] + lm_vni_ack["motor"] + lm_vni_ack["disp"]
    lm_vc50_ack = lm_vc50.copy()
    lm_vc50_ack["total_alsfrs"] = lm_vc50_ack["bulbar3"] + lm_vc50_ack["motor"] + lm_vc50_ack["disp"]

    v5_feats = FEATURE_SETS["v5_full"]
    audit_specs = [
        ("vni_ae_refinement", "vni_no_ae", "vni_proc", lm_vni_no_ae, v5_feats, "logistic", 0),
        ("vni_ae_refinement", "vni_no_ae", "vni_proc", lm_vni_no_ae, v5_feats, "hgb_small", 0),
        ("vni_ae_refinement", "vni_with_ae", "vni_proc", lm_vni_ae, v5_feats, "logistic", vni_diff["net_delta_casos_pac"]),
        ("vni_ae_refinement", "vni_with_ae", "vni_proc", lm_vni_ae, v5_feats, "hgb_small", vni_diff["net_delta_casos_pac"]),
        ("resp_need_fvc_vs_vc", "fvc50_only", "fvc50", lm_fvc50, v5_feats, "logistic", 0),
        ("resp_need_fvc_vs_vc", "fvc50_only", "fvc50", lm_fvc50, v5_feats, "hgb_small", 0),
        (
            "resp_need_fvc_vs_vc",
            "vc50_unified",
            "vc50",
            lm_vc50,
            v5_feats,
            "logistic",
            _cohort_counts(lm_vc50)["n_casos_pac"] - _cohort_counts(lm_fvc50)["n_casos_pac"],
        ),
        (
            "resp_need_fvc_vs_vc",
            "vc50_unified",
            "vc50",
            lm_vc50,
            v5_feats,
            "hgb_small",
            _cohort_counts(lm_vc50)["n_casos_pac"] - _cohort_counts(lm_fvc50)["n_casos_pac"],
        ),
        ("baseline_ackrivo_2019", "ackrivo_2019", "vni_proc", lm_vni_ack, ACKRIVO_FEATS, "logistic", 0),
        ("baseline_ackrivo_2019", "ackrivo_2019", "vc50", lm_vc50_ack, ACKRIVO_FEATS, "logistic", 0),
    ]

    def _run_audit_spec(spec):
        grp, variant, target, lm_df, fcols, model_name, delta_pac = spec
        counts = _cohort_counts(lm_df)
        res, n_casos_6m = _run_cv_with_counts(lm_df[fcols + ["fold", "T", "causa"]].copy(), fcols, model_name)
        return {
            "audit_group": grp,
            "variant": variant,
            "target": target,
            "model": model_name,
            "n_feats": len(fcols),
            "n_pacients": counts["n_pacients"],
            "pct_cohort": 100.0 * counts["n_pacients"] / max(n_train_total, 1),
            "n_landmarks": counts["n_landmarks"],
            "n_casos_lm": counts["n_casos_lm"],
            "n_casos_pac": counts["n_casos_pac"],
            "n_casos_6m": n_casos_6m,
            "delta_casos_pac": int(delta_pac),
            "auc_3m": res["auc_3m"],
            "auc_6m": res["auc_6m"],
            "auc_12m": res["auc_12m"],
            "fold_std_auc_6m": res["fold_std_auc_6m"],
            "ece_6m": res["ece_6m"],
            "ece_12m": res["ece_12m"],
            "brier_6m": res["brier_6m"],
            "pred_6m": res["pred_6m"],
            "obs_aj_6m": res["obs_aj_6m"],
        }

    audit_rows = Parallel(n_jobs=args.n_jobs)(delayed(_run_audit_spec)(sp) for sp in audit_specs)
    audit_df = pd.DataFrame(audit_rows)

    # 4. Guardar sortides
    ablation_path = os.path.join(args.out_dir, "ablation_cv_results.csv")
    audit_path = os.path.join(args.out_dir, "labeling_audit_cv.csv")
    summary_path = os.path.join(args.out_dir, "ablation_summary.txt")

    ablation_df.to_csv(ablation_path, index=False)
    audit_df.to_csv(audit_path, index=False)

    summary_txt = _format_summary(ablation_df, audit_df, vni_diff, n_train_total)
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write(summary_txt)

    print(summary_txt, flush=True)
    print(f"Fitxers guardats a: {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
