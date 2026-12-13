"""Rutes, càrrega de dades i accés en mode de només lectura al codi del repositori original.

Normes:
- No s'escriu res dins del repositori original (es desactiva la creació de __pycache__).
- Les dades de VOC-ALS són privades: aquest mòdul només les carrega en memòria. Els scripts
  que les fan servir només han d'imprimir i desar resultats agregats.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True  # no crear __pycache__ dins del repositori original


def _excepthook_segur(tipus, valor, tb):
    """Mostra només el tipus d'error i la ubicació: el missatge podria contenir valors de dades."""
    import traceback
    loc = traceback.extract_tb(tb)[-1] if tb else None
    sys.stderr.write(f"Error {tipus.__name__} a {loc.filename}:{loc.lineno} (missatge ocult per privacitat)\n"
                     if loc else f"Error {tipus.__name__}\n")


sys.excepthook = _excepthook_segur

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT.parents[1]
RAW = ROOT / "data" / "raw"
MINSK_CSV = RAW / "Minsk2020_ALS_dataset.csv"
MINSK_GIT = RAW / "github_Minsk2020"
PRIV = ROOT / "data" / "privat"          # memòria cau privada (VOC-ALS per participant), chmod 700
RES = ROOT / "results"
MET, FIG, TAB = RES / "metrics", RES / "figures", RES / "tables"
MODELS = ROOT / "models"
ORIG_MODELS = ORIG / "data_proc" / "models" / "app"
SEED = 42

if str(ORIG) not in sys.path:
    sys.path.insert(0, str(ORIG))
from src import voice_features as vf  # noqa: E402  (codi original, només lectura)
from src import audio_quality as aq  # noqa: E402

VOWELS = vf.VOWEL_TASKS
DDK = vf.DDK_TASKS
TASKS = VOWELS + DDK


def setup_dirs() -> None:
    for d in (MET, FIG, TAB, MODELS):
        d.mkdir(parents=True, exist_ok=True)
    PRIV.mkdir(parents=True, exist_ok=True)
    PRIV.chmod(0o700)


def provenance() -> dict:
    """Commit i empremtes del codi original utilitzat (per a la reproductibilitat)."""
    try:
        commit = subprocess.run(["git", "-C", str(ORIG), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover
        commit = "desconegut"
    files = ["src/voice_features.py", "src/audio_quality.py", "src/inference.py"]
    return {"commit_original": commit,
            **{f"sha256:{f}": hashlib.sha256((ORIG / f).read_bytes()).hexdigest()[:16] for f in files}}


# ---------------------------------------------------------------- Minsk (públic)
def minsk_table() -> pd.DataFrame:
    """Una fila per participant del CSV de Minsk amb clau única (grup, codi) i camins als WAV."""
    d = pd.read_csv(MINSK_CSV)
    d = d.rename(columns={"Diagnosis (ALS)": "als"})
    d["code"] = d["ID"].astype(int).astype(str).str.zfill(3)
    d["group"] = np.where(d.als == 1, "ALS", "HC")
    d["key"] = d.group + "_" + d.code
    assert d.key.is_unique and len(d) == 64
    d["path_a"] = [MINSK_GIT / g / f"{c}_a.wav" for g, c in zip(d.group, d.code)]
    d["path_i"] = [MINSK_GIT / g / f"{c}_i.wav" for g, c in zip(d.group, d.code)]
    assert all(p.exists() for p in d.path_a) and all(p.exists() for p in d.path_i)
    t = pd.read_excel(MINSK_GIT / "ALS_table.xlsx", dtype=str)
    t.columns = ["code", "age_table", "sex_table", "months_onset", "onset", "bulbar_signs"]
    t["group"] = "ALS"
    d = d.merge(t, on=["group", "code"], how="left")
    d["male"] = (d.Sex.str.upper() == "M").astype(int)
    d["age"] = d.Age.astype(float)
    d["bulbar_signs"] = d.bulbar_signs.map({"yes": 1, "no": 0})
    d["bulbar_onset"] = d.onset.map({"bulbar": 1, "spinal": 0})
    d["months_onset"] = pd.to_numeric(d.months_onset, errors="coerce")
    return d


MINSK_FEATURES = [c for c in pd.read_csv(MINSK_CSV, nrows=1).columns if c not in ("ID", "Sex", "Age", "Diagnosis (ALS)")]


# ---------------------------------------------------------------- VOC-ALS (privat)
def vocals_dir() -> Path:
    d, = (ORIG / "data" / "ELA").glob("*VOC-ALS*")
    return d


def vocals_table() -> pd.DataFrame:
    """Taula clínica de VOC-ALS (una fila per participant) amb la lectura original del projecte."""
    d = vocals_dir()
    raw, praat_cols = vf._load_vocals_excel(d / "VOC-ALS.xlsx")
    raw = raw.copy()
    raw["als"] = raw.Category.eq("ALS").astype(int)
    raw["male"] = raw.Sex.str.upper().eq("M").astype(int)
    raw["age"] = pd.to_numeric(raw.Age, errors="coerce")
    raw.attrs["praat_cols"] = praat_cols
    assert raw.ID.is_unique and len(raw) == 153
    return raw


def save_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, float_format="%.4f")
