"""Extracció de característiques per tasca, idèntica per a VOC-ALS i Minsk.

Dues famílies:
1. DSP del projecte: `voice_features.extract_signal` (codi original, sense librosa), el mateix
   que alimenta V0 i V5. Es desa una fila per (participant, tasca) per poder agregar
   subconjunts de tasques (A, I, A+I, cinc vocals, vuit tasques).
2. Praat (parselmouth): F0 mitjana i DE, HNR, jitter local i shimmer local, per comparar amb
   les columnes de Praat del full de càlcul de VOC-ALS i amb J1/S1/HNR de Minsk.

Harmonització de banda: VOC-ALS s'enregistrà a 8 kHz i Minsk a 44,1/48 kHz. La variant
"harmonitzada" de Minsk aplica `audio_quality.match_source_band` (el mateix filtre que V5
fa servir a la inferència) o, per a Praat, un remostreig a 8 kHz.
"""
from __future__ import annotations

import math
import zlib

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call
from scipy.io import wavfile
from scipy.signal import resample_poly

from common import aq, vf

PRAAT_FEATS = ["meanF0Hz", "stdevF0Hz", "HNR", "localJitter", "localShimmer"]


def _read_float(path) -> tuple[np.ndarray, int]:
    sr, raw = wavfile.read(path)
    x = raw.astype(np.float64)
    if raw.ndim > 1:
        x = x.mean(axis=1)
    if np.issubdtype(raw.dtype, np.integer):
        x /= float(-np.iinfo(raw.dtype).min)
    return x, int(sr)


def central(x: np.ndarray, sr: int, sec: float | None) -> np.ndarray:
    """Retalla els silencis (marcs de 25 ms per sota de −30 dB del màxim) i en conserva els
    `sec` segons centrals. Harmonitza el protocol de VOC-ALS (fonació màxima, ~12 s) amb el
    de Minsk (segments de ≤4 s, majoritàriament retallats)."""
    if sec is None:
        return x
    w = max(1, int(.025 * sr))
    n = len(x) // w
    if n < 2:
        return x
    e = 10 * np.log10(np.mean(x[:n * w].reshape(n, w) ** 2, axis=1) + 1e-12)
    act = np.flatnonzero(e > e.max() - 30)
    x = x[act[0] * w:(act[-1] + 1) * w]
    k = int(sec * sr)
    if len(x) <= k:
        return x
    s = (len(x) - k) // 2
    return x[s:s + k]


def dsp_task(path, task: str, *, band: str = "native", scene: str = "clean", crop: float | None = None) -> dict:
    """Característiques DSP del projecte per a un WAV.

    band="native": càrrega directa a 16 kHz (com V0 a la inferència).
    band="match": filtre de banda de 8 kHz quan la font és més ampla (com V5 --robust).
    scene="augment": soroll de color de 12–24 dB amb la llavor original (receptari de V5).
    """
    kind = "vowel" if task in vf.VOWEL_TASKS else "ddk"
    sr = wavfile.read(path, mmap=True)[0]
    y, _ = vf._load_audio_mono(str(path))
    if scene != "clean":
        from experiments.audio_stress import distort  # codi original, només lectura
        stem = path.stem
        y = distort(y, scene, zlib.crc32((stem + scene).encode()))
    if band == "match":
        y = aq.match_source_band(y, sr)
    y = central(y, vf.TARGET_SR, crop).astype(np.float32)
    return {"task": task, "task_type": kind, "sr_orig": sr, **vf.extract_signal(y, kind)}


def praat_task(path, *, to8k: bool, crop: float | None = None) -> dict:
    """Mesures de Praat clàssiques (paràmetres per defecte del 'Voice report')."""
    x, sr = _read_float(path)
    if to8k and sr > 8000:
        g = math.gcd(8000, sr)
        x, sr = resample_poly(x, 8000 // g, sr // g), 8000
    x = central(x, sr, crop)
    snd = parselmouth.Sound(x, sampling_frequency=sr)
    out = {k: np.nan for k in PRAAT_FEATS}
    try:
        pitch = call(snd, "To Pitch", 0.0, 75, 600)
        out["meanF0Hz"] = call(pitch, "Get mean", 0, 0, "Hertz")
        out["stdevF0Hz"] = call(pitch, "Get standard deviation", 0, 0, "Hertz")
        pp = call(snd, "To PointProcess (periodic, cc)", 75, 600)
        out["localJitter"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        out["localShimmer"] = call([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        harm = call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        out["HNR"] = call(harm, "Get mean", 0, 0)
    except Exception:  # gravació sense prou períodes: es deixa NaN
        pass
    return {k: (float(v) if v is not None and np.isfinite(v) else np.nan) for k, v in out.items()}


# --------------------------------------------------------------------------- agregació
def aggregate(tasks_df: pd.DataFrame, keep: list[str]) -> pd.DataFrame:
    """Agrega amb la funció original només les tasques de `keep` (una fila per ID).

    Les variables d'una família absent (p. ex. DDK) queden NaN; el model original les imputa
    amb la mediana apresa a l'entrenament. No es reconstrueix cap tasca.
    """
    sub = tasks_df[tasks_df.task.isin(keep)].copy()
    for c in set(vf._empty_feature_dict("vowel")) | set(vf._empty_feature_dict("ddk")):
        if c not in sub:
            sub[c] = np.nan  # cohort sense tasques DDK: columnes absents
    ids = tasks_df.ID.drop_duplicates()
    agg, cols = vf._aggregate_participant_features(sub)
    return agg.set_index("ID").reindex(ids).reset_index()


def vowel_wide(tasks_df: pd.DataFrame, vowels=("phonationA", "phonationI"), cols=None) -> pd.DataFrame:
    """Característiques per vocal en format ample (ID × [var_A, var_I])."""
    sub = tasks_df[tasks_df.task.isin(vowels)]
    cols = cols or [c for c in sub.columns if c not in ("ID", "task", "task_type", "sr_orig")
                    and sub[c].notna().any()]
    w = sub.pivot(index="ID", columns="task", values=cols)
    w.columns = [f"{c}_{t[-1]}" for c, t in w.columns]
    return w.reindex(tasks_df.ID.drop_duplicates()).reset_index()


# --------------------------------------------------------------------------- conjunt comú
# Variables DSP per vocal que es poden calcular igual a totes dues cohorts. S'exclouen les que
# depenen del protocol de durada (Minsk: segments retallats de ≤4 s, sense silencis):
# dur_total_s, mpt_voiced_s, silence_ratio i rms_decay_slope (fatiga).
DSP_COMMON = (["f0_mean", "f0_std", "f0_iqr", "voiced_frac", "h1_h2_proxy", "rms_mean", "rms_std",
               "spec_centroid_mean", "spec_centroid_std", "spec_flatness_mean", "spec_rolloff_mean", "zcr_mean"]
              + [f"mfcc_{i}_{s}" for i in range(1, 9) for s in ("mean", "std")])
DSP_PROTOCOL = ["dur_total_s", "mpt_voiced_s", "silence_ratio", "rms_decay_slope"]


def common_block(dsp: pd.DataFrame, praat: pd.DataFrame) -> pd.DataFrame:
    """ID + 28 DSP × {A, I} + 5 Praat × {A, I} = 66 variables acústiques comunes."""
    a = vowel_wide(dsp, cols=DSP_COMMON).set_index("ID")
    a.columns = ["dsp_" + c for c in a.columns]
    b = vowel_wide(praat, cols=PRAAT_FEATS).set_index("ID").reindex(a.index)
    b.columns = ["praat_" + c for c in b.columns]
    return pd.concat([a, b], axis=1).reset_index()
