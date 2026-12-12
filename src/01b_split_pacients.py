"""
01b_split_pacients.py  -  bitsxLaMarato 2026, Repte 1 (ELA i gastrostomia)

Separa la cohort de pacients a nivell de `subject_id` (sense fugues entre particions):
  - 80% train (assignat a 5 folds estratificats 0..4)
  - 20% test  (hold-out final, fold = -1)

Estratificacio per combinacio de `gastro_proc_estat`, `vni_proc_estat` i `inici_bulbar`.

Us:
    python src/01b_split_pacients.py [carpeta_raw_proact]

Surt:
    data_proc/splits_pacients.csv
    data_proc/train/esdeveniments_pacient.csv, visites_alsfrs.csv [, F_PROACT_*.csv]
    data_proc/test/esdeveniments_pacient.csv,  visites_alsfrs.csv [, F_PROACT_*.csv]
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split


def _construir_estrat(pac: pd.DataFrame, min_per_estrat: int) -> pd.Series:
    # Estratifica pels 3 esdeveniments competitius (gastro, VNI, mort), inici bulbar i escala ALSFRS-R
    parts = []
    if {"gastro_proc_estat", "vni_proc_estat"}.issubset(pac.columns):
        g_ev = pac["gastro_proc_estat"] == "esdeveniment"
        v_ev = pac["vni_proc_estat"] == "esdeveniment"
        prev = (pac["gastro_proc_estat"] == "prevalent") | (pac["vni_proc_estat"] == "prevalent")
        mort = pac["mort"].fillna(False).astype(bool) if "mort" in pac.columns else pd.Series(False, index=pac.index)
        comp = np.select(
            [prev, g_ev & v_ev, g_ev, v_ev, mort],
            ["prev", "gv", "g", "v", "m"],
            default="c",
        )
        parts.append(pd.Series(comp, index=pac.index, dtype="object"))
    for c in ("inici_bulbar", "te_alsfrs_R"):
        if c in pac.columns:
            parts.append(pac[c].astype(object).where(pac[c].notna(), "na").astype(str))
    if not parts:
        return pd.Series("tot", index=pac.index, dtype="object")
    estrat = parts[0]
    for p in parts[1:]:
        estrat = estrat + "|" + p
    vc = estrat.value_counts()
    rars = vc[vc < min_per_estrat].index
    if len(rars):
        desti = "altres" if int(vc[rars].sum()) >= min_per_estrat else vc.idxmax()
        estrat = estrat.where(~estrat.isin(rars), desti)
    return estrat


def make_patient_splits(
    pac: pd.DataFrame,
    test_size: float = 0.2,
    n_splits: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Genera particions train/test i folds a nivell de pacient (`subject_id` unic)."""
    assert pac["subject_id"].is_unique, "subject_id ha de ser unic (1 fila per pacient)"

    estrat = _construir_estrat(pac, min_per_estrat=max(n_splits * 2, 10))
    vc = estrat.value_counts()
    pot_estrat = len(vc) >= 2 and int(vc.min()) >= n_splits
    if not pot_estrat:
        print(f"AVIS: no es pot estratificar ({vc.to_dict()}); fallback sense estratificar.")

    idx = pac.index.to_numpy()
    idx_train, idx_test = train_test_split(
        idx,
        test_size=test_size,
        random_state=seed,
        stratify=estrat if pot_estrat else None,
    )

    folds = pd.Series(-1, index=pac.index, dtype=int)
    estrat_tr = estrat.loc[idx_train]
    vc_tr = estrat_tr.value_counts()
    pot_estrat_tr = pot_estrat and len(vc_tr) >= 2 and int(vc_tr.min()) >= n_splits
    if pot_estrat and not pot_estrat_tr:
        print(f"AVIS: estrat massa petit a train ({vc_tr.to_dict()}); folds sense estratificar.")

    if pot_estrat_tr:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iter_folds = cv.split(idx_train, estrat_tr)
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        iter_folds = cv.split(idx_train)

    for fold_id, (_, val_pos) in enumerate(iter_folds):
        folds.loc[idx_train[val_pos]] = fold_id

    split_col = pd.Series("test", index=pac.index, dtype="object")
    split_col.loc[idx_train] = "train"

    splits = pd.DataFrame({
        "subject_id": pac["subject_id"].values,
        "split": split_col.values,
        "fold": folds.values,
    })

    train_ids = set(splits.loc[splits["split"] == "train", "subject_id"])
    test_ids = set(splits.loc[splits["split"] == "test", "subject_id"])
    assert train_ids.isdisjoint(test_ids), "Fuga de subject_id entre train i test"
    assert len(train_ids) + len(test_ids) == len(pac), "Suma de pacients train + test incorrecta"

    fold_sets = [set(splits.loc[splits["fold"] == f, "subject_id"]) for f in range(n_splits)]
    for i in range(n_splits):
        assert fold_sets[i].isdisjoint(test_ids), f"Fuga entre fold {i} i test"
        for j in range(i + 1, n_splits):
            assert fold_sets[i].isdisjoint(fold_sets[j]), f"Fuga entre fold {i} i fold {j}"
    assert set().union(*fold_sets) == train_ids, "Els folds no cobreixen exactament train"

    return splits.sort_values("subject_id").reset_index(drop=True)


def split_dataframe(
    df: pd.DataFrame,
    splits: pd.DataFrame,
    keep_fold: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa un DataFrame amb `subject_id` en (df_train, df_test) segons `splits`."""
    train_splits = splits.loc[splits["split"] == "train", ["subject_id", "fold"]]
    train_ids = set(train_splits["subject_id"])
    test_ids = set(splits.loc[splits["split"] == "test", "subject_id"])

    df_train = df[df["subject_id"].isin(train_ids)].copy()
    df_test = df[df["subject_id"].isin(test_ids)].copy()

    if keep_fold:
        fold_map = dict(zip(train_splits["subject_id"], train_splits["fold"]))
        df_train["fold"] = df_train["subject_id"].map(fold_map).astype(int)

    assert set(df_train["subject_id"]).isdisjoint(set(df_test["subject_id"])), (
        "Fuga de subject_id entre df_train i df_test"
    )
    return df_train, df_test


def _resum_grup(df: pd.DataFrame, etiqueta: str) -> str:
    n = len(df)
    parts = [f"{etiqueta:10s} n={n:5d}"]
    for col, nom in [
        ("gastro_proc_estat", "gastro_ev"),
        ("vni_proc_estat", "vni_ev"),
    ]:
        if col in df.columns and n:
            prop = (df[col] == "esdeveniment").mean()
            prev = (df[col] == "prevalent").mean()
            parts.append(f"{nom}={prop:.1%} (prev={prev:.1%})")
    if "mort" in df.columns and n:
        parts.append(f"mort={df['mort'].fillna(False).astype(bool).mean():.1%}")
    if "inici_bulbar" in df.columns and n:
        prop_b = (df["inici_bulbar"] == 1).mean()
        parts.append(f"bulbar={prop_b:.1%}")
    if "te_alsfrs_R" in df.columns and n:
        parts.append(f"ALSFRS-R={df['te_alsfrs_R'].mean():.1%}")
    return " | ".join(parts)


def main() -> None:
    out_dir = "data_proc"
    pac_path = os.path.join(out_dir, "esdeveniments_pacient.csv")
    if not os.path.exists(pac_path):
        print(
            f"ERROR: No s'ha trobat {pac_path}.\n"
            "Executa primer: python src/01_etiquetes.py \"data\\\\2026_07_28_PROACT_ALL_FORMS\""
        )
        sys.exit(1)

    pac = pd.read_csv(pac_path)
    vis_path = os.path.join(out_dir, "visites_alsfrs.csv")
    vis = pd.read_csv(vis_path) if os.path.exists(vis_path) else None
    if vis is not None and "es_R" in vis.columns:
        te_r = vis.groupby("subject_id")["es_R"].any()
        pac["te_alsfrs_R"] = pac["subject_id"].map(te_r).fillna(False).astype(int)

    splits = make_patient_splits(pac)
    splits.to_csv(os.path.join(out_dir, "splits_pacients.csv"), index=False)

    train_dir = os.path.join(out_dir, "train")
    test_dir = os.path.join(out_dir, "test")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    pac_tr, pac_te = split_dataframe(pac, splits, keep_fold=True)
    pac_tr.to_csv(os.path.join(train_dir, "esdeveniments_pacient.csv"), index=False)
    pac_te.to_csv(os.path.join(test_dir, "esdeveniments_pacient.csv"), index=False)

    if vis is not None:
        vis_tr, vis_te = split_dataframe(vis, splits, keep_fold=True)
        vis_tr.to_csv(os.path.join(train_dir, "visites_alsfrs.csv"), index=False)
        vis_te.to_csv(os.path.join(test_dir, "visites_alsfrs.csv"), index=False)

    if len(sys.argv) > 1:
        raw_dir = sys.argv[1]
        for path in sorted(glob.glob(os.path.join(raw_dir, "F_PROACT_*.csv"))):
            nom = os.path.basename(path)
            df = pd.read_csv(path, low_memory=False)
            if "subject_id" not in df.columns:
                continue
            df_tr, df_te = split_dataframe(df, splits, keep_fold=False)
            df_tr.to_csv(os.path.join(train_dir, nom), index=False)
            df_te.to_csv(os.path.join(test_dir, nom), index=False)

    if "--nomes-taules" in sys.argv:
        return
    print("=== RESUM SPLIT PACIENTS")
    print(_resum_grup(pac, "TOTAL"))
    print(_resum_grup(pac_tr, "train"))
    print(_resum_grup(pac_te, "test"))
    print("\n--- Per fold (train)")
    for f in sorted(pac_tr["fold"].unique()):
        print(_resum_grup(pac_tr[pac_tr["fold"] == f], f"fold {f}"))


if __name__ == "__main__":
    main()
