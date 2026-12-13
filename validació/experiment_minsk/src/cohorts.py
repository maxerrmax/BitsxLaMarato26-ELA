"""Matrius de variables comunes VOC-ALS ↔ Minsk (una fila per participant)."""
from __future__ import annotations

import pandas as pd

from common import PRIV, ROOT, minsk_table, vocals_table
from features import common_block

PROC = ROOT / "data" / "processed"
DEMO = ["age", "male"]


def load(harmonized: bool = True):
    """Retorna (vocals, minsk, acoustic_cols).

    harmonized=True: VOC-ALS i Minsk amb segment central de 4 s i Minsk amb banda de 8 kHz.
    harmonized=False: VOC-ALS sencer (8 kHz) i Minsk a resolució nativa i durada original.
    """
    if harmonized:
        vd, vp = PRIV / "vocals_dsp_4s.pkl", PRIV / "vocals_praat_4s.pkl"
        md, mp = PROC / "minsk_dsp_match_4s.pkl", PROC / "minsk_praat_8k_4s.pkl"
    else:
        vd, vp = PRIV / "vocals_dsp_clean.pkl", PRIV / "vocals_praat.pkl"
        md, mp = PROC / "minsk_dsp_native.pkl", PROC / "minsk_praat_native.pkl"
    vc = common_block(pd.read_pickle(vd), pd.read_pickle(vp))
    mc = common_block(pd.read_pickle(md), pd.read_pickle(mp))
    cols = [c for c in vc.columns if c != "ID"]
    assert cols == [c for c in mc.columns if c != "ID"] and len(cols) == 66
    v = vocals_table()[["ID", "als", "age", "male", "Q3_Swallowing"]].merge(vc, on="ID", how="left")
    m = minsk_table()
    m = m[["key", "als", "age", "male", "bulbar_signs", "bulbar_onset", "months_onset", "age_table", "sex_table"]].merge(
        mc.rename(columns={"ID": "key"}), on="key", how="left")
    assert len(v) == 153 and len(m) == 64
    return v, m, cols
