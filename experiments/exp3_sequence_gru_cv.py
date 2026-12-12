"""
exp3_sequence_gru_cv.py - Model sequencial temporal real (TemporalAttentionGRU) en 5-fold CV dins data_proc/train/.

NO toca MAI data_proc/test/. Construeix sequencies cronologiques de visites (fins a MAX_LEN=12
visites estrictament <= L) sense fuga temporal ni entre folds, entrena una GRU amb atencio
additiva sobre riscos competitius en temps discret (NLL exacta), i executa un grid 2D
(hidden_dim x weight_decay) sobre els 5 folds fixos de train.

Us:
    python experiments/exp3_sequence_gru_cv.py --target gastro_proc
    python experiments/exp3_sequence_gru_cv.py --target vni_proc --epochs 25 --batch-size 512
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.features_pipeline import (  # noqa: E402
    H,
    MES,
    SEED,
    aalen_johansen_cif,
    auc_t,
    brier_t,
    build_landmarks,
    calib_ece_aj,
    load_split_bundle,
)

warnings.filterwarnings("ignore")

VALID_TARGETS = ("gastro_proc", "deglucio2", "pes5", "vni_proc", "vc50")
MAX_LEN = 12
HIDDEN_GRID = (16, 32, 64)
WD_GRID = (1e-4, 1e-3, 1e-2)

SEQ_ALSFRS_COLS = [
    "Q1_Speech",
    "Q2_Salivation",
    "Q3_Swallowing",
    "Q4_Handwriting",
    "Q6_Dressing_and_Hygiene",
    "Q7_Turning_in_Bed",
    "Q8_Walking",
    "Q9_Climbing_Stairs",
    "disp",
    "R_2_Orthopnea",
    "bulbar3",
    "motor",
]
SEQ_CONT_COLS = [
    "vc_L",
    "vc_pct",
    "pes_kg",
    "pes_canvi_pct",
    "bmi",
    "resp_rate",
    "creatinine",
    "albumin",
    "bicarbonate",
    "chloride",
]
SEQ_TIME_COLS = ["dt_prev", "months_before_L"]
N_SEQ_NUM = len(SEQ_ALSFRS_COLS) + len(SEQ_CONT_COLS) + len(SEQ_TIME_COLS)
D_SEQ = N_SEQ_NUM + len(SEQ_CONT_COLS)

STAT_COLS = [
    "edat",
    "home",
    "inici_bulbar",
    "mesos_inici",
    "retard_diag",
    "branca_activa",
    "riluzole",
    "el_escorial_def",
    "escala_R",
    "n_visites",
]
D_STAT = len(STAT_COLS)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _locf_at_visits(
    visit_t: np.ndarray,
    series: dict[str, np.ndarray] | None,
    col: str,
) -> np.ndarray:
    """Ultim valor valid <= t_s per a cada visita t_s (vectoritzat, estrictament causal)."""
    out = np.full(len(visit_t), np.nan, dtype=np.float32)
    if series is None or col not in series:
        return out
    t_arr = series["t"]
    v_arr = series[col]
    valid = np.isfinite(t_arr) & np.isfinite(v_arr)
    if not valid.any():
        return out
    t_ok = t_arr[valid]
    v_ok = v_arr[valid]
    idx = np.searchsorted(t_ok, visit_t, side="right") - 1
    hit = idx >= 0
    out[hit] = v_ok[idx[hit]].astype(np.float32)
    return out


def build_sequences_for_landmarks(
    bundle: dict,
    lm: pd.DataFrame,
    max_len: int = MAX_LEN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construeix tensors (X_seq, lengths, X_stat) sense imputar ni escalar (zero fuga).

    - X_seq: (N, max_len, D_SEQ), padding a la dreta; inclou mascara binaria d'observat (1/0)
      per les 10 variables continues abans d'imputar NaNs al fold de train.
    - lengths: (N,), longitud real en 1..max_len.
    - X_stat: (N, D_STAT), vector estatic extret de lm.
    """
    n = len(lm)
    X_seq = np.zeros((n, max_len, D_SEQ), dtype=np.float32)
    lengths = np.ones(n, dtype=np.int64)
    X_stat = lm[STAT_COLS].to_numpy(dtype=np.float32)

    if n == 0:
        return X_seq, lengths, X_stat

    fr_map = bundle["fr_map"]
    vcg_map = bundle["vcg_map"]
    vsg_map = bundle["vsg_map"]
    rr_map = bundle["rr_map"]
    labs_map = bundle["labs_map"]

    # Pre-calcul causal per pacient (un sol pas per pacient, reutilitzat per tots els landmarks)
    patient_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    sids = lm["subject_id"].to_numpy(dtype=np.int64)
    L_vals = lm["L"].to_numpy(dtype=np.float64)

    for sid in np.unique(sids):
        sid_int = int(sid)
        g = fr_map.get(sid_int)
        if g is None or len(g) == 0:
            continue
        vt = g["t"].to_numpy(dtype=np.float64)
        m = len(vt)
        feats = np.full((m, D_SEQ), np.nan, dtype=np.float32)

        for j, c in enumerate(SEQ_ALSFRS_COLS):
            feats[:, j] = g[c].to_numpy(dtype=np.float32)

        vcg = vcg_map.get(sid_int)
        vsg = vsg_map.get(sid_int)
        rrg = rr_map.get(sid_int)
        labsg = labs_map.get(sid_int)

        vc_L = _locf_at_visits(vt, vcg, "L")
        vc_pct = _locf_at_visits(vt, vcg, "pct")
        pes_kg = _locf_at_visits(vt, vsg, "kg")
        pes_canvi_pct = np.full(m, np.nan, dtype=np.float32)
        if vsg is not None and len(vsg["kg"]) > 0 and np.isfinite(vsg["kg"][0]) and vsg["kg"][0] > 0:
            k0 = float(vsg["kg"][0])
            pes_canvi_pct = np.where(np.isfinite(pes_kg), 100.0 * (pes_kg - k0) / k0, np.nan).astype(np.float32)
        bmi = _locf_at_visits(vt, vsg, "bmi")
        resp_rate = _locf_at_visits(vt, rrg, "resp_rate")
        creat = _locf_at_visits(vt, labsg, "Creatinine")
        alb = _locf_at_visits(vt, labsg, "Albumin")
        bicarb = _locf_at_visits(vt, labsg, "Bicarbonate")
        chlor = _locf_at_visits(vt, labsg, "Chloride")

        cont_mat = np.column_stack(
            [vc_L, vc_pct, pes_kg, pes_canvi_pct, bmi, resp_rate, creat, alb, bicarb, chlor]
        ).astype(np.float32)
        off = len(SEQ_ALSFRS_COLS)
        feats[:, off : off + len(SEQ_CONT_COLS)] = cont_mat

        # dt_prev en mesos (0.0 per la primera visita del pacient)
        dt_prev = np.zeros(m, dtype=np.float32)
        if m > 1:
            dt_prev[1:] = ((vt[1:] - vt[:-1]) / MES).astype(np.float32)
        feats[:, off + len(SEQ_CONT_COLS)] = dt_prev
        # months_before_L es reomple per landmark; mascara binaria d'observat ja es fixa
        feats[:, N_SEQ_NUM:] = np.isfinite(cont_mat).astype(np.float32)
        patient_cache[sid_int] = (vt, feats)

    idx_mbl = N_SEQ_NUM - 1
    for i in range(n):
        sid_int = int(sids[i])
        L = float(L_vals[i])
        cached = patient_cache.get(sid_int)
        if cached is None:
            lengths[i] = 1
            X_seq[i, 0, idx_mbl - 1 : N_SEQ_NUM] = 0.0
            X_seq[i, 0, N_SEQ_NUM:] = 0.0
            continue
        vt, feats = cached
        end = int(np.searchsorted(vt, L, side="right"))
        if end == 0:
            end = 1
        start = max(0, end - max_len)
        seq_len = end - start
        lengths[i] = seq_len
        X_seq[i, :seq_len, :] = feats[start:end, :]
        X_seq[i, :seq_len, idx_mbl] = ((L - vt[start:end]) / MES).astype(np.float32)

    return X_seq, lengths, X_stat


def _build_discrete_targets(lm: pd.DataFrame, horizon: int = H) -> np.ndarray:
    """Etiquetes discretes (N, H) amb ignore_index=-100 despres d'esdeveniment/censura."""
    T_arr = lm["T"].to_numpy(dtype=np.float64)
    c_arr = lm["causa"].to_numpy(dtype=np.int64)
    n = len(lm)
    y_seq = np.full((n, horizon), -100, dtype=np.int64)
    n_act = np.clip(np.ceil(T_arr).astype(np.int64), 1, horizon)
    for i in range(n):
        ni = int(n_act[i])
        y_seq[i, :ni] = 0
        if T_arr[i] <= horizon:
            y_seq[i, ni - 1] = int(c_arr[i])
    return y_seq


class TemporalAttentionGRU(nn.Module):
    """GRU d'1 capa amb atencio temporal additiva i capsalera de riscos competitius en temps discret."""

    def __init__(
        self,
        d_seq: int,
        d_stat: int,
        hidden_dim: int = 32,
        horizon: int = H,
        n_classes: int = 3,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.horizon = horizon
        self.n_classes = n_classes
        self.gru = nn.GRU(d_seq, hidden_dim, num_layers=1, batch_first=True)
        self.attn_W = nn.Linear(hidden_dim, hidden_dim)
        self.attn_v = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden_dim + d_stat, horizon * n_classes)

    def forward(
        self,
        x_seq: torch.Tensor,
        lengths: torch.Tensor,
        x_stat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        packed = nn.utils.rnn.pack_padded_sequence(
            x_seq, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        h_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=x_seq.size(1)
        )

        B, T_max, _ = h_out.shape
        pos = torch.arange(T_max, device=h_out.device).unsqueeze(0)
        mask = pos < lengths.unsqueeze(1)

        scores = self.attn_v(torch.tanh(self.attn_W(h_out))).squeeze(-1)
        scores = scores.masked_fill(~mask, -1e9)
        alpha = torch.softmax(scores, dim=-1)

        c = torch.bmm(alpha.unsqueeze(1), h_out).squeeze(1)
        h_last = h_out[torch.arange(B, device=h_out.device), lengths - 1]

        feat = torch.cat([c, h_last, x_stat], dim=-1)
        logits = self.head(self.dropout(feat)).view(B, self.horizon, self.n_classes)
        return logits, alpha


def _preprocess_fold(
    X_seq_raw: np.ndarray,
    lengths: np.ndarray,
    X_stat_raw: np.ndarray,
    tr_idx: np.ndarray,
    eval_indices: tuple[np.ndarray, ...],
) -> tuple[tuple[np.ndarray, np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    """Imputa amb mediana i estandarditza usant nomes tr_idx (zero fuga entre folds)."""
    tr_seq = X_seq_raw[tr_idx].copy()
    tr_len = lengths[tr_idx]
    valid_t = np.arange(tr_seq.shape[1])[None, :] < tr_len[:, None]

    # Mediana per columnes numeriques (les col. de mascara binaria no tenen NaNs)
    seq_vals_tr = tr_seq[:, :, :N_SEQ_NUM][valid_t]
    seq_med = np.nanmedian(seq_vals_tr, axis=0)
    seq_med = np.where(np.isfinite(seq_med), seq_med, 0.0).astype(np.float32)

    def _impute_and_scale_seq(arr: np.ndarray, lens: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        out = arr.copy()
        num_part = out[:, :, :N_SEQ_NUM]
        nan_m = ~np.isfinite(num_part)
        if nan_m.any():
            num_part[nan_m] = np.broadcast_to(seq_med, num_part.shape)[nan_m]
        out[:, :, :N_SEQ_NUM] = (num_part - mean) / std
        pad_m = np.arange(out.shape[1])[None, :] >= lens[:, None]
        out[pad_m] = 0.0
        return out.astype(np.float32)

    # Omplim primer per calcular mean/std sobre passos valids imputats
    num_tr = tr_seq[:, :, :N_SEQ_NUM]
    nan_tr = ~np.isfinite(num_tr)
    if nan_tr.any():
        num_tr[nan_tr] = np.broadcast_to(seq_med, num_tr.shape)[nan_tr]
    seq_mean = np.mean(num_tr[valid_t], axis=0).astype(np.float32)
    seq_std = np.std(num_tr[valid_t], axis=0).astype(np.float32)
    seq_std = np.where(seq_std < 1e-6, 1.0, seq_std).astype(np.float32)

    tr_stat = X_stat_raw[tr_idx].copy()
    stat_med = np.nanmedian(tr_stat, axis=0)
    stat_med = np.where(np.isfinite(stat_med), stat_med, 0.0).astype(np.float32)
    nan_st = ~np.isfinite(tr_stat)
    if nan_st.any():
        tr_stat[nan_st] = np.broadcast_to(stat_med, tr_stat.shape)[nan_st]
    stat_mean = np.mean(tr_stat, axis=0).astype(np.float32)
    stat_std = np.std(tr_stat, axis=0).astype(np.float32)
    stat_std = np.where(stat_std < 1e-6, 1.0, stat_std).astype(np.float32)

    def _impute_and_scale_stat(arr: np.ndarray) -> np.ndarray:
        out = arr.copy()
        m = ~np.isfinite(out)
        if m.any():
            out[m] = np.broadcast_to(stat_med, out.shape)[m]
        return ((out - stat_mean) / stat_std).astype(np.float32)

    tr_out = (_impute_and_scale_seq(X_seq_raw[tr_idx], tr_len, seq_mean, seq_std), _impute_and_scale_stat(X_stat_raw[tr_idx]))
    ev_out = [
        (_impute_and_scale_seq(X_seq_raw[idx], lengths[idx], seq_mean, seq_std), _impute_and_scale_stat(X_stat_raw[idx]))
        for idx in eval_indices
    ]
    return tr_out, ev_out


def _logits_to_cif(logits: torch.Tensor) -> np.ndarray:
    """Converteix logits (N, H, 3) a CIF acumulada exacta (N, H, 3)."""
    hz = torch.softmax(logits, dim=-1).detach().cpu().numpy().astype(np.float64)
    n, horizon, n_classes = hz.shape
    cif_out = np.zeros((n, horizon, n_classes), dtype=np.float64)
    S = np.ones(n, dtype=np.float64)
    for j in range(horizon):
        for k in range(1, n_classes):
            cif_out[:, j, k] = (cif_out[:, j - 1, k] if j > 0 else 0.0) + S * hz[:, j, k]
        S = S * (1.0 - hz[:, j, 1:].sum(axis=1))
    return cif_out


def _predict_in_batches(
    model: TemporalAttentionGRU,
    x_seq: np.ndarray,
    lengths: np.ndarray,
    x_stat: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    n = len(x_seq)
    cifs = []
    alphas = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb_seq = torch.from_numpy(x_seq[start:end]).to(device)
            xb_len = torch.from_numpy(lengths[start:end]).to(device)
            xb_stat = torch.from_numpy(x_stat[start:end]).to(device)
            logits, alpha = model(xb_seq, xb_len, xb_stat)
            cifs.append(_logits_to_cif(logits))
            alphas.append(alpha.detach().cpu().numpy())
    return np.concatenate(cifs, axis=0), np.concatenate(alphas, axis=0)


def _split_internal_train_val(
    sids: np.ndarray,
    tr_idx: np.ndarray,
    seed: int,
    val_frac: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Split 90/10 per pacient dins el fold de train per early stopping (mai toca val ni test)."""
    tr_sids = np.unique(sids[tr_idx])
    rng = np.random.default_rng(seed)
    perm = rng.permutation(tr_sids)
    n_val_p = max(1, int(round(len(perm) * val_frac)))
    if len(perm) > 1 and n_val_p >= len(perm):
        n_val_p = len(perm) - 1
    val_sids = set(perm[:n_val_p].tolist())
    is_es_val = np.array([int(s) in val_sids for s in sids[tr_idx]], dtype=bool)
    return tr_idx[~is_es_val], tr_idx[is_es_val]


def _train_eval_fold(
    fold: int,
    hidden_dim: int,
    weight_decay: float,
    X_seq_raw: np.ndarray,
    lengths: np.ndarray,
    X_stat_raw: np.ndarray,
    y_seq: np.ndarray,
    sids: np.ndarray,
    fold_arr: np.ndarray,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    tr_full_idx = np.where(fold_arr != fold)[0]
    va_idx = np.where(fold_arr == fold)[0]
    tr_fit_idx, es_val_idx = _split_internal_train_val(sids, tr_full_idx, seed=SEED + fold)

    (x_tr_seq, x_tr_stat), [(x_es_seq, x_es_stat), (x_va_seq, x_va_stat)] = _preprocess_fold(
        X_seq_raw, lengths, X_stat_raw, tr_fit_idx, (es_val_idx, va_idx)
    )

    t_tr_seq = torch.from_numpy(x_tr_seq).to(device)
    t_tr_len = torch.from_numpy(lengths[tr_fit_idx]).to(device)
    t_tr_stat = torch.from_numpy(x_tr_stat).to(device)
    t_tr_y = torch.from_numpy(y_seq[tr_fit_idx]).to(device)

    t_es_seq = torch.from_numpy(x_es_seq).to(device)
    t_es_len = torch.from_numpy(lengths[es_val_idx]).to(device)
    t_es_stat = torch.from_numpy(x_es_stat).to(device)
    t_es_y = torch.from_numpy(y_seq[es_val_idx]).to(device)

    _set_seed(SEED + fold)
    model = TemporalAttentionGRU(d_seq=D_SEQ, d_stat=D_STAT, hidden_dim=hidden_dim, horizon=H, n_classes=3).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    patience = 6
    no_improve = 0
    n_tr = len(tr_fit_idx)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            b_idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits, _ = model(t_tr_seq[b_idx], t_tr_len[b_idx], t_tr_stat[b_idx])
            loss = F.cross_entropy(logits.reshape(-1, 3), t_tr_y[b_idx].reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        val_losses = []
        val_counts = []
        with torch.no_grad():
            for start in range(0, len(es_val_idx), batch_size):
                end = min(start + batch_size, len(es_val_idx))
                logits_v, _ = model(t_es_seq[start:end], t_es_len[start:end], t_es_stat[start:end])
                y_v = t_es_y[start:end].reshape(-1)
                n_act = int((y_v != -100).sum().item())
                if n_act > 0:
                    lv = F.cross_entropy(logits_v.reshape(-1, 3), y_v, ignore_index=-100)
                    val_losses.append(float(lv.item()) * n_act)
                    val_counts.append(n_act)
        val_loss = sum(val_losses) / max(1, sum(val_counts))
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    cif_va, alpha_va = _predict_in_batches(model, x_va_seq, lengths[va_idx], x_va_stat, batch_size, device)
    return va_idx, cif_va, alpha_va, n_params


def _attention_lag_rows(
    alphas: np.ndarray,
    lengths: np.ndarray,
    target: str,
    hidden_dim: int,
    weight_decay: float,
) -> list[dict]:
    """Agrega pesos d'atencio OOF per lag relatiu: 0 (t), 1 (t-1), 2 (t-2), 3 (t-3), 4+."""
    buckets = [
        (0, "0 (t)"),
        (1, "1 (t-1)"),
        (2, "2 (t-2)"),
        (3, "3 (t-3)"),
        (4, "4+"),
    ]
    n = len(lengths)
    bucket_sums = np.zeros((n, 5), dtype=np.float64)
    bucket_present = np.zeros((n, 5), dtype=bool)
    visit_weights: list[list[float]] = [[] for _ in range(5)]

    for i in range(n):
        L_i = int(lengths[i])
        for s in range(L_i):
            lag = L_i - 1 - s
            b = min(lag, 4)
            w = float(alphas[i, s])
            bucket_sums[i, b] += w
            bucket_present[i, b] = True
            visit_weights[b].append(w)

    rows = []
    for b, label in buckets:
        pres = bucket_present[:, b]
        rows.append(
            {
                "target": target,
                "hidden_dim": hidden_dim,
                "weight_decay": weight_decay,
                "lag": label,
                "mean_weight_all": float(np.mean(bucket_sums[:, b])),
                "mean_weight_when_present": float(np.mean(bucket_sums[pres, b])) if pres.any() else np.nan,
                "mean_weight_per_visit": float(np.mean(visit_weights[b])) if visit_weights[b] else np.nan,
                "n_landmarks_with_lag": int(pres.sum()),
                "n_visits": len(visit_weights[b]),
            }
        )
    return rows


def _decile_rows(
    target: str,
    model_name: str,
    horizon_m: int,
    pred: np.ndarray,
    df: pd.DataFrame,
    cause: int = 1,
) -> list[dict]:
    if len(df) == 0:
        return []
    pred_arr = np.asarray(pred, dtype=float)
    T = df["T"].to_numpy(dtype=float)
    c = df["causa"].to_numpy(dtype=int)
    bins = np.asarray(pd.qcut(pred_arr, q=10, labels=False, duplicates="drop"), dtype=float)
    if np.isnan(bins).all():
        bins = np.zeros(len(pred_arr), dtype=float)

    rows = []
    for b in sorted(np.unique(bins[~np.isnan(bins)])):
        m = bins == b
        p_b = float(np.mean(pred_arr[m]))
        o_b = aalen_johansen_cif(T[m], c[m], event_of_interest=cause, horizon=float(horizon_m))
        n_ev = int(((c[m] == cause) & (T[m] <= horizon_m)).sum())
        rows.append(
            {
                "target": target,
                "model": model_name,
                "subset": "all",
                "horizon_m": horizon_m,
                "decile": int(b),
                "n": int(m.sum()),
                "n_events_k": n_ev,
                "pred_mean": p_b,
                "obs_aj": o_b,
                "abs_err": abs(p_b - o_b) if np.isfinite(o_b) else np.nan,
            }
        )
    return rows


def run_cv_grid(
    target: str,
    bundle: dict,
    out_target_dir: str,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> None:
    lm_tr = build_landmarks(bundle, target)
    fold_arr = lm_tr["fold"].to_numpy(dtype=np.int64)
    if not np.isin(fold_arr, [0, 1, 2, 3, 4]).all():
        raise ValueError("lm_tr['fold'] ha de contenir nomes valors en 0..4")

    print(f"[{target}] Construint sequencies cronologiques per {len(lm_tr)} landmarks de train (device={device})...", flush=True)
    X_seq_raw, lengths, X_stat_raw = build_sequences_for_landmarks(bundle, lm_tr, max_len=MAX_LEN)
    y_seq = _build_discrete_targets(lm_tr, horizon=H)
    sids = lm_tr["subject_id"].to_numpy(dtype=np.int64)

    grid_rows: list[dict] = []
    best_key: tuple[float, float] = (-1.0, -1e9)
    best_meta: tuple[int, float] | None = None
    best_oof: np.ndarray | None = None
    best_alphas: np.ndarray | None = None

    for hidden_dim in HIDDEN_GRID:
        for wd in WD_GRID:
            oof = np.zeros((len(lm_tr), H, 3), dtype=np.float64)
            oof_alphas = np.zeros((len(lm_tr), MAX_LEN), dtype=np.float32)
            fold_aucs_6m: list[float] = []
            n_params = 0

            for fold in range(5):
                va_idx, cif_va, alpha_va, n_params = _train_eval_fold(
                    fold=fold,
                    hidden_dim=hidden_dim,
                    weight_decay=wd,
                    X_seq_raw=X_seq_raw,
                    lengths=lengths,
                    X_stat_raw=X_stat_raw,
                    y_seq=y_seq,
                    sids=sids,
                    fold_arr=fold_arr,
                    epochs=epochs,
                    batch_size=batch_size,
                    device=device,
                )
                oof[va_idx] = cif_va
                oof_alphas[va_idx] = alpha_va
                a6_f, _ = auc_t(cif_va[:, 5, 1], lm_tr.iloc[va_idx], k=1, t=6)
                fold_aucs_6m.append(a6_f)

            auc_3m, _ = auc_t(oof[:, 2, 1], lm_tr, k=1, t=3)
            auc_6m, _ = auc_t(oof[:, 5, 1], lm_tr, k=1, t=6)
            auc_12m, _ = auc_t(oof[:, 11, 1], lm_tr, k=1, t=12)
            ece_6m, pred_6m, obs_aj_6m = calib_ece_aj(oof[:, 5, 1], lm_tr, k=1, t=6)
            ece_12m, _, _ = calib_ece_aj(oof[:, 11, 1], lm_tr, k=1, t=12)
            brier_6m = brier_t(oof[:, 5, 1], lm_tr, k=1, t=6)
            fold_std = float(np.nanstd(fold_aucs_6m))

            row = {
                "hidden_dim": hidden_dim,
                "weight_decay": wd,
                "auc_3m": auc_3m,
                "auc_6m": auc_6m,
                "auc_12m": auc_12m,
                "fold_std_auc_6m": fold_std,
                "ece_6m": ece_6m,
                "ece_12m": ece_12m,
                "brier_6m": brier_6m,
                "pred_6m": pred_6m,
                "obs_aj_6m": obs_aj_6m,
                "n_params": n_params,
            }
            grid_rows.append(row)
            print(
                f"  [h={hidden_dim:2d}, wd={wd:.0e}] AUC6m={auc_6m:.4f} (std={fold_std:.4f}) "
                f"ECE6m={ece_6m:.4f} Brier6m={brier_6m:.4f} params={n_params}",
                flush=True,
            )

            score_key = (
                float(auc_6m) if np.isfinite(auc_6m) else -1.0,
                -(float(ece_6m) if np.isfinite(ece_6m) else 1e9),
            )
            if score_key > best_key:
                best_key = score_key
                best_meta = (hidden_dim, wd)
                best_oof = oof
                best_alphas = oof_alphas

    pd.DataFrame(grid_rows).to_csv(os.path.join(out_target_dir, "gru_grid_cv.csv"), index=False)

    assert best_meta is not None and best_oof is not None and best_alphas is not None
    best_h, best_wd = best_meta
    attn_rows = _attention_lag_rows(best_alphas, lengths, target, best_h, best_wd)
    pd.DataFrame(attn_rows).to_csv(os.path.join(out_target_dir, "gru_attention_weights.csv"), index=False)

    model_label = f"TemporalAttentionGRU_h{best_h}_wd{best_wd}"
    dec_rows: list[dict] = []
    for hm in (3, 6, 12):
        dec_rows.extend(_decile_rows(target, model_label, hm, best_oof[:, hm - 1, 1], lm_tr, cause=1))
    pd.DataFrame(dec_rows).to_csv(os.path.join(out_target_dir, "gru_calibration_deciles_cv.csv"), index=False)
    print(f"[{target}] Millor config: h={best_h}, wd={best_wd}. Resultats desats a {out_target_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Exp3: TemporalAttentionGRU en 5-fold CV estrictament dins data_proc/train/."
    )
    ap.add_argument("--target", required=True, choices=list(VALID_TARGETS))
    ap.add_argument("--data-proc", default="data_proc")
    ap.add_argument("--out-dir", default="results/experiments/exp3_sequence_gru")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=512)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    _set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_dir = os.path.join(args.data_proc, "train")
    out_target_dir = os.path.join(args.out_dir, args.target)
    os.makedirs(out_target_dir, exist_ok=True)

    print(f"Carregant bundle de train des de: {train_dir} (NO es toca test)", flush=True)
    bundle = load_split_bundle(train_dir)
    assert bundle["pac"]["fold"].isin([0, 1, 2, 3, 4]).all(), "train ha de tenir fold en 0..4"

    run_cv_grid(
        target=args.target,
        bundle=bundle,
        out_target_dir=out_target_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        device=device,
    )


if __name__ == "__main__":
    main()
