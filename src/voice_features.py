"""Extracció de biomarcadors acústics dels WAV de VOC-ALS i integració amb les dades clíniques de l’Excel."""

from __future__ import annotations

import argparse
import math
import os
import re
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.fft import dct
from scipy.io import wavfile
from scipy.signal import find_peaks, resample_poly

try:
    if os.getenv("VOCALS_BACKEND", "scipy") != "librosa":
        raise ImportError("SciPy")
    import librosa

    _HAS_LIBROSA = True
except ImportError:
    librosa = None  # type: ignore[assignment]
    _HAS_LIBROSA = False


VOWEL_TASKS = ["phonationA", "phonationE", "phonationI", "phonationO", "phonationU"]
DDK_TASKS = ["rhythmPA", "rhythmTA", "rhythmKA"]

TARGET_SR = 16000
N_FFT = 2048
HOP_LENGTH = 256
N_MFCC = 8
_EPS = 1e-12


def _clean_float(val: Any) -> float:
    """Converteix un escalar numèric en un real finit o NaN."""
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return f if np.isfinite(f) else float("nan")


def _load_audio_mono(wav_path: str, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Carrega el WAV en mono float32 a target_sr amb librosa o, si cal, SciPy."""
    if _HAS_LIBROSA:
        y, sr = librosa.load(wav_path, sr=target_sr, mono=True)
        return np.asarray(y, dtype=np.float32), int(sr)

    orig_sr, raw = wavfile.read(wav_path)
    arr = np.asarray(raw)
    if arr.ndim > 1:
        arr = np.mean(arr, axis=1)
    if np.issubdtype(arr.dtype, np.integer):
        if arr.dtype == np.uint8:
            y = (arr.astype(np.float32) - 128.0) / 128.0
        else:
            y = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max)
    else:
        y = arr.astype(np.float32)

    if orig_sr != target_sr and len(y) > 0:
        g = math.gcd(int(target_sr), int(orig_sr))
        y = resample_poly(y, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)
    return y, target_sr


def _frame_signal(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Divideix el senyal unidimensional en trames superposades sense copiar les dades."""
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))
    return sliding_window_view(y, frame_length)[::hop_length].T


def _frame_rms(y: np.ndarray, frame_length: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Calcula l’energia RMS per trama en O(N) amb la suma acumulada dels quadrats."""
    if len(y) < frame_length:
        y = np.pad(y, (0, frame_length - len(y)))
    csum = np.concatenate(([0.0], np.cumsum(y.astype(np.float64) ** 2)))
    starts = np.arange(0, len(y) - frame_length + 1, hop_length)
    mean_sq = (csum[starts + frame_length] - csum[starts]) / float(frame_length)
    return np.sqrt(np.maximum(mean_sq, 0.0) + _EPS)


def _trim_silence(y: np.ndarray, top_db: float = 30.0) -> np.ndarray:
    """Retalla els silencis inicials i finals per sota de -top_db respecte del màxim RMS."""
    if len(y) == 0:
        return y
    if _HAS_LIBROSA:
        y_trim, _ = librosa.effects.trim(y, top_db=top_db, frame_length=N_FFT, hop_length=HOP_LENGTH)
        return y_trim

    rms = _frame_rms(y, N_FFT, HOP_LENGTH)
    ref = max(float(np.max(rms)), _EPS)
    rms_db = 20.0 * np.log10(np.maximum(rms, _EPS) / ref)
    active = np.flatnonzero(rms_db > -top_db)
    if len(active) == 0:
        return y[:0]
    start = int(active[0] * HOP_LENGTH)
    end = min(len(y), int(active[-1] * HOP_LENGTH + N_FFT))
    return y[start:end]


def _active_intervals(y: np.ndarray, top_db: float = 25.0) -> list[tuple[int, int]]:
    """Retorna els intervals de mostres per sobre de -top_db respecte del màxim RMS."""
    if len(y) == 0:
        return []
    if _HAS_LIBROSA:
        intervals = librosa.effects.split(y, top_db=top_db, frame_length=N_FFT, hop_length=HOP_LENGTH)
        return [(int(s), int(e)) for s, e in intervals]

    rms = _frame_rms(y, N_FFT, HOP_LENGTH)
    ref = max(float(np.max(rms)), _EPS)
    rms_db = 20.0 * np.log10(np.maximum(rms, _EPS) / ref)
    mask = rms_db > -top_db
    if not np.any(mask):
        return []

    padded = np.concatenate(([False], mask, [False]))
    starts = np.flatnonzero(~padded[:-1] & padded[1:])
    ends = np.flatnonzero(padded[:-1] & ~padded[1:])
    return [
        (int(s * HOP_LENGTH), min(len(y), int((e - 1) * HOP_LENGTH + N_FFT)))
        for s, e in zip(starts, ends)
    ]


def _stft_mag(y: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Calcula l’espectrograma de magnitud de la STFT (n_fft//2 + 1, n_frames)."""
    if _HAS_LIBROSA:
        return np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    frames = _frame_signal(y, n_fft, hop_length)
    win = np.hanning(n_fft)[:, None]
    return np.abs(np.fft.rfft(frames * win, axis=0))


_MEL_FB_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 40) -> np.ndarray:
    """Construeix i desa a la memòria cau la matriu de filtres triangulars de Mel."""
    key = (sr, n_fft, n_mels)
    if key in _MEL_FB_CACHE:
        return _MEL_FB_CACHE[key]

    def hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def mel_to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_pts = np.linspace(float(hz_to_mel(0.0)), float(hz_to_mel(sr / 2.0)), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
        # La normalització per àrea de Slaney manté estable l’escala dels coeficients entre bandes
        enorm = 2.0 / max(hz_pts[m + 1] - hz_pts[m - 1], _EPS)
        fb[m - 1] *= enorm
    _MEL_FB_CACHE[key] = fb
    return fb


def _compute_mfcc(y: np.ndarray, sr: int, S: np.ndarray) -> np.ndarray:
    """Calcula els primers N_MFCC coeficients (N_MFCC, n_frames)."""
    if _HAS_LIBROSA:
        return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    power = S ** 2
    mel = _mel_filterbank(sr, N_FFT, n_mels=40) @ power
    log_mel = 10.0 * np.log10(np.maximum(mel, 1e-10))
    return dct(log_mel, type=2, axis=0, norm="ortho")[:N_MFCC]


def _estimate_f0_yin_fallback(
    y: np.ndarray, sr: int, fmin: float = 60.0, fmax: float = 400.0
) -> tuple[np.ndarray, np.ndarray]:
    """Estima la freqüència fonamental de cada trama amb YIN CMNDF si librosa no està disponible."""
    frame_len = 1024
    hop = HOP_LENGTH
    frames = _frame_signal(y, frame_len, hop)
    n_frames = frames.shape[1]
    min_lag = max(2, int(sr / fmax))
    max_lag = min(frame_len // 2, int(sr / fmin))

    f0 = np.full(n_frames, np.nan, dtype=np.float64)
    voiced = np.zeros(n_frames, dtype=bool)
    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    energy_thr = max(0.05 * float(np.max(rms)), 1e-4)

    for i in range(n_frames):
        if rms[i] < energy_thr:
            continue
        x = frames[:, i].astype(np.float64) - np.mean(frames[:, i])
        # Funció de diferències per als retards de 0 a max_lag mitjançant correlació creuada per FFT
        w = frame_len - max_lag
        if w <= 16:
            continue
        x0 = x[:w]
        e0 = float(np.sum(x0 * x0))
        csum = np.concatenate(([0.0], np.cumsum(x * x)))
        e_tau = csum[w : w + max_lag + 1] - csum[: max_lag + 1]
        # Correlació creuada vàlida mitjançant FFT
        fft_len = 1 << int(math.ceil(math.log2(frame_len + w)))
        xc = np.fft.irfft(np.fft.rfft(x, fft_len) * np.conj(np.fft.rfft(x0, fft_len)), fft_len)
        diff = np.maximum(0.0, e0 + e_tau[: max_lag + 1] - 2.0 * xc[: max_lag + 1])

        cmndf = np.ones(max_lag + 1, dtype=np.float64)
        running_sum = np.cumsum(diff[1:])
        taus = np.arange(1, max_lag + 1, dtype=np.float64)
        cmndf[1:] = np.where(running_sum > _EPS, diff[1:] * taus / np.maximum(running_sum, _EPS), 1.0)

        seg = cmndf[min_lag : max_lag + 1]
        below = np.flatnonzero(seg < 0.15)
        if len(below) > 0:
            # Des del primer descens per sota del llindar, cerca el mínim local
            k = int(below[0]) + min_lag
            while k + 1 <= max_lag and cmndf[k + 1] < cmndf[k]:
                k += 1
        else:
            k = int(np.argmin(seg)) + min_lag

        if cmndf[k] >= 0.30:
            continue

        # Interpolació parabòlica al voltant del retard k
        if 1 <= k < max_lag:
            denom = 2.0 * (cmndf[k - 1] - 2.0 * cmndf[k] + cmndf[k + 1])
            tau_est = k + (cmndf[k - 1] - cmndf[k + 1]) / denom if abs(denom) > _EPS else float(k)
        else:
            tau_est = float(k)

        if tau_est > 0:
            freq = sr / tau_est
            if fmin <= freq <= fmax:
                f0[i] = freq
                voiced[i] = True

    return f0, voiced


def _detect_ddk_onsets(
    y: np.ndarray, sr: int, min_sep_s: float = 0.080, S_mag: np.ndarray | None = None
) -> np.ndarray:
    """Detecta l’inici de cada síl·laba en segons als enregistraments DDK."""
    if len(y) == 0:
        return np.array([], dtype=np.float64)

    wait_frames = max(1, int(round(min_sep_s * sr / HOP_LENGTH)))
    if _HAS_LIBROSA:
        onsets = librosa.onset.onset_detect(
            y=y,
            sr=sr,
            hop_length=HOP_LENGTH,
            wait=wait_frames,
            backtrack=False,
            units="time",
        )
        return np.asarray(onsets, dtype=np.float64)

    S = S_mag if S_mag is not None else _stft_mag(y, n_fft=N_FFT, hop_length=HOP_LENGTH)
    log_s = np.log1p(10.0 * S)
    flux = np.sum(np.maximum(0.0, np.diff(log_s, axis=1, prepend=log_s[:, :1])), axis=0)
    rms = _frame_rms(y, frame_length=1024, hop_length=HOP_LENGTH)
    # Alinea les longituds si S utilitza N_FFT i rms utilitza 1024
    n = min(len(flux), len(rms))
    flux = flux[:n]
    rms = rms[:n]
    # Combina l’augment de l’RMS amb el flux espectral per destacar les consonants oclusives
    rms_diff = np.maximum(0.0, np.diff(rms, prepend=rms[:1]))
    env = flux / max(float(np.max(flux)), _EPS) + rms_diff / max(float(np.max(rms_diff)), _EPS)
    if len(env) < 3 or np.max(env) <= _EPS:
        return np.array([], dtype=np.float64)

    peaks, _ = find_peaks(
        env,
        distance=wait_frames,
        prominence=0.18 * float(np.max(env)),
        height=0.15 * float(np.max(env)),
    )
    return peaks.astype(np.float64) * (HOP_LENGTH / float(sr))


def _empty_feature_dict(task_type: str) -> dict[str, float]:
    """Retorna totes les claus de les variables inicialitzades a NaN."""
    keys = [
        "dur_total_s",
        "mpt_voiced_s",
        "silence_ratio",
        "rms_mean",
        "rms_std",
        "rms_decay_slope",
        "spec_centroid_mean",
        "spec_centroid_std",
        "spec_flatness_mean",
        "spec_rolloff_mean",
        "zcr_mean",
    ]
    for i in range(1, N_MFCC + 1):
        keys.extend([f"mfcc_{i}_mean", f"mfcc_{i}_std"])
    if task_type == "vowel":
        keys.extend(["f0_mean", "f0_std", "f0_iqr", "voiced_frac", "h1_h2_proxy"])
    elif task_type == "ddk":
        keys.extend(["ddk_rate_hz", "ddk_isi_mean", "ddk_isi_cv", "ddk_n_syllables"])
    return {k: float("nan") for k in keys}


def extract_wav_features(wav_path: str, task_type: str) -> dict[str, float]:
    """Extreu biomarcadors acústics interpretables clínicament d’un fitxer WAV."""
    if task_type not in {"vowel", "ddk"}:
        raise ValueError(f"Tipus de tasca no admès ({task_type!r}). Cal indicar 'vowel' o 'ddk'.")

    y_orig, sr = _load_audio_mono(wav_path, target_sr=TARGET_SR)
    return extract_signal(y_orig, task_type)


def extract_signal(y_orig: np.ndarray, task_type: str, *, activity_db: float = 25.0) -> dict[str, float]:
    """Aplica el mateix processament a un senyal mono en memòria a TARGET_SR."""
    sr = TARGET_SR
    feats = _empty_feature_dict(task_type)
    dur_total_s = float(len(y_orig) / sr) if sr > 0 else 0.0
    feats["dur_total_s"] = _clean_float(dur_total_s)

    if len(y_orig) == 0 or dur_total_s <= 0.0:
        return feats

    peak = float(np.max(np.abs(y_orig)))
    if peak <= 1e-9:
        feats["mpt_voiced_s"] = 0.0
        feats["silence_ratio"] = 1.0
        return feats

    y_norm = (y_orig / peak).astype(np.float32)
    y_trim = _trim_silence(y_norm, top_db=30.0)
    if len(y_trim) == 0:
        feats["mpt_voiced_s"] = 0.0
        feats["silence_ratio"] = 1.0
        return feats

    intervals = _active_intervals(y_trim, top_db=activity_db)
    mpt_voiced_s = min(dur_total_s, float(sum(e - s for s, e in intervals) / sr))
    silence_ratio = float(np.clip(1.0 - mpt_voiced_s / max(dur_total_s, 1e-6), 0.0, 1.0))
    feats["mpt_voiced_s"] = _clean_float(mpt_voiced_s)
    feats["silence_ratio"] = _clean_float(silence_ratio)

    # Energia i pendent de fatiga
    if _HAS_LIBROSA:
        rms = librosa.feature.rms(y=y_trim, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    else:
        rms = _frame_rms(y_trim, frame_length=N_FFT, hop_length=HOP_LENGTH)

    feats["rms_mean"] = _clean_float(np.mean(rms))
    feats["rms_std"] = _clean_float(np.std(rms))

    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-9))
    active_rms = rms_db > (float(np.max(rms_db)) - 25.0)
    if int(np.sum(active_rms)) >= 2:
        t_frames = np.arange(len(rms), dtype=np.float64) * (HOP_LENGTH / float(sr))
        feats["rms_decay_slope"] = _clean_float(np.polyfit(t_frames[active_rms], rms_db[active_rms], 1)[0])
    else:
        feats["rms_decay_slope"] = float("nan")

    # Variables espectrals i cepstrals
    S = _stft_mag(y_trim, n_fft=N_FFT, hop_length=HOP_LENGTH)
    if _HAS_LIBROSA:
        centroid = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
        flatness = librosa.feature.spectral_flatness(S=S)[0]
        rolloff = librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]
        zcr = librosa.feature.zero_crossing_rate(y_trim, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]
    else:
        freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sr)
        s_sum = np.sum(S, axis=0)
        valid = s_sum > _EPS
        centroid = np.where(valid, (freqs[:, None] * S).sum(axis=0) / np.maximum(s_sum, _EPS), 0.0)
        power = S ** 2
        g_mean = np.exp(np.mean(np.log(np.maximum(power, 1e-10)), axis=0))
        a_mean = np.mean(power, axis=0)
        flatness = np.where(a_mean > _EPS, g_mean / np.maximum(a_mean, _EPS), 0.0)
        cum_s = np.cumsum(S, axis=0)
        thr = 0.85 * s_sum
        roll_idx = np.argmax(cum_s >= thr[None, :], axis=0)
        rolloff = freqs[roll_idx]
        frames = _frame_signal(y_trim, N_FFT, HOP_LENGTH)
        signs = np.signbit(frames)
        zcr = np.mean(signs[1:, :] != signs[:-1, :], axis=0)

    feats["spec_centroid_mean"] = _clean_float(np.mean(centroid))
    feats["spec_centroid_std"] = _clean_float(np.std(centroid))
    feats["spec_flatness_mean"] = _clean_float(np.mean(flatness))
    feats["spec_rolloff_mean"] = _clean_float(np.mean(rolloff))
    feats["zcr_mean"] = _clean_float(np.mean(zcr))

    mfcc = _compute_mfcc(y_trim, sr, S)
    for i in range(N_MFCC):
        feats[f"mfcc_{i + 1}_mean"] = _clean_float(np.mean(mfcc[i]))
        feats[f"mfcc_{i + 1}_std"] = _clean_float(np.std(mfcc[i]))

    if task_type == "vowel":
        if _HAS_LIBROSA:
            f0, voiced_flag, _ = librosa.pyin(
                y_trim, fmin=60.0, fmax=400.0, sr=sr, frame_length=N_FFT, hop_length=HOP_LENGTH
            )
            voiced_mask = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0)
        else:
            f0, voiced_mask = _estimate_f0_yin_fallback(y_trim, sr, fmin=60.0, fmax=400.0)

        feats["voiced_frac"] = _clean_float(np.mean(voiced_mask)) if len(voiced_mask) > 0 else float("nan")
        f0_v = f0[voiced_mask]
        if len(f0_v) > 0:
            feats["f0_mean"] = _clean_float(np.mean(f0_v))
            feats["f0_std"] = _clean_float(np.std(f0_v))
            feats["f0_iqr"] = _clean_float(np.percentile(f0_v, 75) - np.percentile(f0_v, 25))

        freqs = np.fft.rfftfreq(N_FFT, d=1.0 / sr)
        p_mean = np.mean(S ** 2, axis=1)
        e_low = float(np.sum(p_mean[(freqs >= 60.0) & (freqs <= 400.0)]))
        e_high = float(np.sum(p_mean[(freqs >= 1000.0) & (freqs <= 4000.0)]))
        feats["h1_h2_proxy"] = _clean_float(10.0 * np.log10((e_low + _EPS) / (e_high + _EPS)))

    elif task_type == "ddk":
        onsets = _detect_ddk_onsets(y_trim, sr, min_sep_s=0.080, S_mag=S)
        n_syl = float(len(onsets))
        feats["ddk_n_syllables"] = _clean_float(n_syl)
        feats["ddk_rate_hz"] = _clean_float(n_syl / mpt_voiced_s) if mpt_voiced_s > 1e-6 else float("nan")
        if len(onsets) >= 2:
            isis = np.diff(onsets)
            isi_mean = float(np.mean(isis))
            feats["ddk_isi_mean"] = _clean_float(isi_mean)
            feats["ddk_isi_cv"] = _clean_float(np.std(isis) / isi_mean) if isi_mean > 1e-9 else float("nan")

    return {k: _clean_float(v) for k, v in feats.items()}


def _to_numeric(s: pd.Series) -> pd.Series:
    """Converteix les cadenes clíniques i de Praat de l’Excel a float64."""
    cleaned = (
        s.astype(str)
        .str.replace(",", ".", regex=False)
        .str.strip()
        .replace({"nan": np.nan, "None": np.nan, "": np.nan, "-": np.nan, "NA": np.nan, "N/A": np.nan})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _load_vocals_excel(xlsx_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Carrega VOC-ALS.xlsx amb la mateixa detecció de capçaleres que 00_eda_vocals.py."""
    raw = pd.read_excel(xlsx_path, sheet_name="VOC-ALS_Data", header=None)
    claus = ("ALSFRS", "meanF0", "HNR", "Jitter", "Shimmer", "Sex", "Age")
    fila_cap = None
    for i in range(min(10, len(raw))):
        vals = raw.iloc[i].astype(str)
        if sum(any(k.lower() in v.lower() for k in claus) for v in vals) >= 5:
            fila_cap = i
    if fila_cap is None:
        raise ValueError(f"No s’ha trobat la capçalera a {xlsx_path} (full VOC-ALS_Data).")

    cap = raw.iloc[fila_cap].astype(str).str.strip().tolist()
    sup = raw.iloc[fila_cap - 1].ffill().astype(str).str.strip().tolist() if fila_cap > 0 else [""] * len(cap)
    noms, vistos = [], {}
    for a, b in zip(sup, cap):
        nom = b
        if nom in vistos or (a and not a.lower().startswith(("column", "nan")) and a != b):
            nom = f"{a}__{b}" if a and not a.lower().startswith(("column", "nan")) else nom
        vistos[nom] = vistos.get(nom, 0) + 1
        if vistos[nom] > 1:
            nom = f"{nom}__{vistos[nom]}"
        noms.append(nom)

    df = raw.iloc[fila_cap + 1 :].copy()
    df.columns = noms
    df = df.dropna(how="all").reset_index(drop=True)

    excel_praat_cols = [
        c for c in df.columns if re.match(r"^(meanF0Hz|stdevF0Hz|HNR|localJitter|localShimmer)_", c)
    ]

    # Adapta els noms de les columnes clíniques als del projecte
    df["ID"] = df[df.columns[0]].astype(str).str.strip()
    df["Category"] = df["Category"].astype(str).str.strip()
    df["Sex"] = df["Sex"].astype(str).str.strip()
    df["OnsetRegion"] = (
        df["OnsetRegion"].astype(str).str.strip().replace({"-": np.nan, "nan": np.nan, "": np.nan})
    )
    df["KingClinicalStage"] = (
        df["KingClinicalStage"].astype(str).str.strip().replace({"-": np.nan, "nan": np.nan, "": np.nan})
    )

    age_col = next((c for c in df.columns if re.search(r"^age", c, re.I)), None)
    df["Age"] = _to_numeric(df[age_col]) if age_col else np.nan
    df["FVC%"] = _to_numeric(df["FVC%"]) if "FVC%" in df.columns else np.nan
    df["Q1_Speech"] = _to_numeric(df["ALSFRS-R_SpeechSubscore"])
    df["Q2_Salivation"] = _to_numeric(df["ALSFRS-R_SalivationSubscore"])
    df["Q3_Swallowing"] = _to_numeric(df["ALSFRS-R_SwallowingSubscore"])
    df["bulbar3"] = df[["Q1_Speech", "Q2_Salivation", "Q3_Swallowing"]].sum(axis=1, min_count=3)
    df["ALSFRS_R_Total"] = _to_numeric(df["ALSFRS-R_TotalScore"])

    for col in excel_praat_cols:
        df[col] = _to_numeric(df[col])

    return df, excel_praat_cols


def _extract_single_wav(pid: str, task: str, wav_path: str, task_type: str) -> dict[str, Any]:
    """Funció auxiliar per a l’extracció en paral·lel amb joblib."""
    row: dict[str, Any] = {"ID": pid, "task": task, "task_type": task_type}
    row.update(extract_wav_features(wav_path, task_type))
    return row


def _safe_stat(arr: np.ndarray, fn: Any) -> float:
    """Aplica una reducció de NumPy ignorant els NaN i retorna NaN si no hi ha dades."""
    valid = arr[np.isfinite(arr)]
    if len(valid) == 0:
        return float("nan")
    return _clean_float(fn(valid))


def _aggregate_participant_features(wav_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Aggregate per-task `.wav` features into 1 compact clinical row per participant ID."""
    rows: list[dict[str, Any]] = []
    for pid, grp in wav_df.groupby("ID", sort=False):
        rec: dict[str, Any] = {"ID": pid}
        vw = grp[grp["task_type"] == "vowel"]
        dk = grp[grp["task_type"] == "ddk"]

        # Vocals sostingudes (fonació A/E/I/O/U)
        rec["vowel_mpt_mean"] = _safe_stat(vw["mpt_voiced_s"].to_numpy(float), np.mean)
        rec["vowel_mpt_max"] = _safe_stat(vw["mpt_voiced_s"].to_numpy(float), np.max)
        rec["vowel_mpt_std"] = _safe_stat(vw["mpt_voiced_s"].to_numpy(float), np.std)
        rec["vowel_silence_ratio_mean"] = _safe_stat(vw["silence_ratio"].to_numpy(float), np.mean)
        rec["vowel_f0_mean"] = _safe_stat(vw["f0_mean"].to_numpy(float), np.mean)
        rec["vowel_f0_mean_std"] = _safe_stat(vw["f0_mean"].to_numpy(float), np.std)
        rec["vowel_f0_std_mean"] = _safe_stat(vw["f0_std"].to_numpy(float), np.mean)
        rec["vowel_f0_iqr_mean"] = _safe_stat(vw["f0_iqr"].to_numpy(float), np.mean)
        rec["vowel_voiced_frac_mean"] = _safe_stat(vw["voiced_frac"].to_numpy(float), np.mean)
        rec["vowel_rms_mean"] = _safe_stat(vw["rms_mean"].to_numpy(float), np.mean)
        rec["vowel_rms_std_mean"] = _safe_stat(vw["rms_std"].to_numpy(float), np.mean)
        rec["vowel_rms_decay_mean"] = _safe_stat(vw["rms_decay_slope"].to_numpy(float), np.mean)
        rec["vowel_rms_decay_std"] = _safe_stat(vw["rms_decay_slope"].to_numpy(float), np.std)
        rec["vowel_spec_centroid_mean"] = _safe_stat(vw["spec_centroid_mean"].to_numpy(float), np.mean)
        rec["vowel_spec_centroid_std_mean"] = _safe_stat(vw["spec_centroid_std"].to_numpy(float), np.mean)
        rec["vowel_spec_flatness_mean"] = _safe_stat(vw["spec_flatness_mean"].to_numpy(float), np.mean)
        rec["vowel_spec_rolloff_mean"] = _safe_stat(vw["spec_rolloff_mean"].to_numpy(float), np.mean)
        rec["vowel_zcr_mean"] = _safe_stat(vw["zcr_mean"].to_numpy(float), np.mean)
        rec["vowel_h1_h2_mean"] = _safe_stat(vw["h1_h2_proxy"].to_numpy(float), np.mean)
        rec["vowel_h1_h2_std"] = _safe_stat(vw["h1_h2_proxy"].to_numpy(float), np.std)
        for i in range(1, N_MFCC + 1):
            rec[f"vowel_mfcc_{i}_mean"] = _safe_stat(vw[f"mfcc_{i}_mean"].to_numpy(float), np.mean)
            rec[f"vowel_mfcc_{i}_std"] = _safe_stat(vw[f"mfcc_{i}_std"].to_numpy(float), np.mean)

        # Tasques DDK (ritme PA/TA/KA)
        rec["ddk_rate_mean"] = _safe_stat(dk["ddk_rate_hz"].to_numpy(float), np.mean)
        rec["ddk_rate_min"] = _safe_stat(dk["ddk_rate_hz"].to_numpy(float), np.min)
        rec["ddk_rate_std"] = _safe_stat(dk["ddk_rate_hz"].to_numpy(float), np.std)
        rec["ddk_n_syllables_mean"] = _safe_stat(dk["ddk_n_syllables"].to_numpy(float), np.mean)
        rec["ddk_isi_mean"] = _safe_stat(dk["ddk_isi_mean"].to_numpy(float), np.mean)
        rec["ddk_isi_cv_mean"] = _safe_stat(dk["ddk_isi_cv"].to_numpy(float), np.mean)
        rec["ddk_mpt_mean"] = _safe_stat(dk["mpt_voiced_s"].to_numpy(float), np.mean)
        rec["ddk_silence_ratio_mean"] = _safe_stat(dk["silence_ratio"].to_numpy(float), np.mean)
        rec["ddk_rms_mean"] = _safe_stat(dk["rms_mean"].to_numpy(float), np.mean)
        rec["ddk_rms_decay_mean"] = _safe_stat(dk["rms_decay_slope"].to_numpy(float), np.mean)
        rec["ddk_spec_centroid_mean"] = _safe_stat(dk["spec_centroid_mean"].to_numpy(float), np.mean)
        rec["ddk_spec_flatness_mean"] = _safe_stat(dk["spec_flatness_mean"].to_numpy(float), np.mean)
        rec["ddk_spec_rolloff_mean"] = _safe_stat(dk["spec_rolloff_mean"].to_numpy(float), np.mean)
        rec["ddk_zcr_mean"] = _safe_stat(dk["zcr_mean"].to_numpy(float), np.mean)
        for i in range(1, 5):
            rec[f"ddk_mfcc_{i}_mean"] = _safe_stat(dk[f"mfcc_{i}_mean"].to_numpy(float), np.mean)
            rec[f"ddk_mfcc_{i}_std"] = _safe_stat(dk[f"mfcc_{i}_std"].to_numpy(float), np.mean)

        # La relació entre labial (PA) i velar (KA) reflecteix l’afectació bulbar anterior respecte de la posterior
        pa_rate = dk.loc[dk["task"] == "rhythmPA", "ddk_rate_hz"].to_numpy(float)
        ka_rate = dk.loc[dk["task"] == "rhythmKA", "ddk_rate_hz"].to_numpy(float)
        pa_val = _safe_stat(pa_rate, np.mean)
        ka_val = _safe_stat(ka_rate, np.mean)
        rec["ddk_pa_vs_ka_ratio"] = (
            _clean_float(pa_val / ka_val)
            if np.isfinite(pa_val) and np.isfinite(ka_val) and ka_val > 1e-6
            else float("nan")
        )
        rows.append(rec)

    agg_df = pd.DataFrame(rows)
    dsp_cols = [c for c in agg_df.columns if c != "ID"]
    return agg_df, dsp_cols


def build_vocals_dataset(
    vocals_dir: str = "data/VOC-ALS_Synapse",
    xlsx_path: str | None = None,
    n_jobs: int = 8,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Combina per participant les variables de Praat de l’Excel i les extretes dels WAV de VOC-ALS."""
    vdir = Path(vocals_dir)
    xpath = Path(xlsx_path) if xlsx_path is not None else vdir / "VOC-ALS.xlsx"
    clin_df, excel_praat_cols = _load_vocals_excel(xpath)

    task_map = {t: "vowel" for t in VOWEL_TASKS}
    task_map.update({t: "ddk" for t in DDK_TASKS})

    jobs: list[tuple[str, str, str, str]] = []
    for wav_path in sorted(vdir.glob("*.wav")):
        if "_" not in wav_path.stem:
            continue
        pid, task = wav_path.stem.rsplit("_", 1)
        if task in task_map:
            jobs.append((pid.strip(), task, str(wav_path), task_map[task]))

    if not jobs:
        raise FileNotFoundError(f"No s’han trobat fitxers WAV de VOC-ALS coincidents a {vdir}")

    results = joblib.Parallel(n_jobs=n_jobs)(
        joblib.delayed(_extract_single_wav)(pid, task, path, ttype) for pid, task, path, ttype in jobs
    )
    wav_df = pd.DataFrame(results)
    agg_df, wav_dsp_cols = _aggregate_participant_features(wav_df)

    df = clin_df.merge(agg_df, on="ID", how="left")
    # Capacitat de fonació normalitzada per edat
    age = pd.to_numeric(df["Age"], errors="coerce")
    mpt = pd.to_numeric(df["vowel_mpt_mean"], errors="coerce")
    df["mpt_to_age_ratio"] = np.where((age > 0) & np.isfinite(mpt), mpt / age, np.nan)
    wav_dsp_cols = wav_dsp_cols + ["mpt_to_age_ratio"]

    # Garanteix valors finits o NaN a totes les columnes numèriques
    df[wav_dsp_cols] = df[wav_dsp_cols].replace([np.inf, -np.inf], np.nan)
    df[excel_praat_cols] = df[excel_praat_cols].replace([np.inf, -np.inf], np.nan)

    assert df["ID"].is_unique, "Merged VOC-ALS dataset contains duplicate IDs."
    return df, excel_praat_cols, wav_dsp_cols


def main() -> None:
    """Extreu variables dels WAV de VOC-ALS i desa el CSV combinat des del terminal."""
    parser = argparse.ArgumentParser(description="Extreu biomarcadors acústics de VOC-ALS dels WAV i de l’Excel.")
    parser.add_argument("--vocals-dir", default="data/VOC-ALS_Synapse", help="Directori amb els WAV i VOC-ALS.xlsx")
    parser.add_argument("--xlsx-path", default=None, help="Camí opcional a VOC-ALS.xlsx")
    parser.add_argument("--out", default="data_proc/vocals_wav_features.csv", help="Camí del CSV de sortida")
    parser.add_argument("--n-jobs", type=int, default=8, help="Nombre de processos paral·lels de joblib")
    args = parser.parse_args()

    df, excel_praat_cols, wav_dsp_cols = build_vocals_dataset(
        vocals_dir=args.vocals_dir,
        xlsx_path=args.xlsx_path,
        n_jobs=args.n_jobs,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(
        f"S’han desat {len(df)} participants ({df['Category'].value_counts().to_dict()}) | "
        f"excel_praat={len(excel_praat_cols)}, wav_dsp={len(wav_dsp_cols)} -> {out_path}"
    )


if __name__ == "__main__":
    main()
