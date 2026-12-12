"""Avaluació de la interpretabilitat (src/interpretabilitat.py) i comparació de metodologies.

    python -m experiments.exp7_interpretabilitat cohort [--pacients 300]

Usa només la partició d'entrenament (com el model congelat). Converteix parells de visites
consecutives al format de l'aplicació (sense analítiques), explica el canvi amb quatre mètodes i
desa només agregats a results/interpretabilitat/. No imprimeix cap fila individual.

Mètodes comparats (variació entre visites, sobre les CIF finals):
  owen      valors d'Owen exactes sobre variables d'entrada (mètode escollit)
  un_a_un   canviar un grup cada vegada des de la visita anterior (com la taula «què mou el risc»)
  perm_feat Shapley per permutacions sobre les 53 característiques del model (substitució independent)
  treeshap  TreeSHAP de XGBoost sobre els logits mensuals + regla de la cadena cap a la CIF
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from experiments.exp4_joint import joint_landmarks
from src import features_pipeline as fp
from src import interpretabilitat as I

ROOT = Path('data_proc/pilot/data_proc/train')
OUT = Path('results/interpretabilitat')
SEED = 42
# Agrupació comuna per comparar mètodes que no comparteixen jugadors.
GRUP_GRUIXUT = {'deglucio': 'bulbar', 'parla_salivacio': 'bulbar', 'motor': 'motor',
                'simptomes_respiratoris': 'resp', 'capacitat_vital': 'vc', 'pes': 'pes',
                'constants': 'constants', 'temps': 'temps', 'perfil': 'perfil'}
GRUIXUTS = ['bulbar', 'motor', 'resp', 'vc', 'pes', 'constants', 'temps', 'perfil', 'mixtes']


def grup_caracteristica(c):
    if c in ('bulbar_ratio', 'dfs_inici', 'mes', 'escala_R'):
        return 'mixtes'
    if c in ('Q1_Speech', 'Q2_Salivation', 'Q3_Swallowing') or 'bulbar' in c or c == 'pend_Q3':
        return 'bulbar'
    if c.startswith(('Q4', 'Q6', 'Q7', 'Q8', 'Q9')) or 'motor' in c:
        return 'motor'
    if c in ('disp', 'R_2_Orthopnea', 'pend_disp'):
        return 'resp'
    if 'vc' in c or c == 'es_svc':
        return 'vc'
    if 'pes' in c:
        return 'pes'
    if c in ('resp_rate', 'pend_resp_rate', 'pulse'):
        return 'constants'
    if c in ('edat', 'mesos_inici'):
        return 'temps'
    if c in ('home', 'inici_bulbar'):
        return 'perfil'
    return 'mixtes'  # analítiques: sempre absents


def _quiet(kind, value, tb):
    print('Error', kind.__name__, file=sys.stderr)


# ------------------------------------------------------------------ Cohort → format de l'aplicació
def a_intern(b, sid, L):
    """Historial fins al dia L amb les mesures enganxades a la primera visita ALSFRS posterior (≤30 dies)."""
    g = b['fr_map'][sid]
    g = g[g.t <= L]
    t = g.t.to_numpy(float)
    t1 = t[0]
    v = {k: g[c].to_numpy(float).copy() for k, c in I.ITEMS.items()}
    for k in I.MEASURES:
        v[k] = np.full(len(t), np.nan)

    def enganxa(serie, claus, mask=None):
        if not serie:
            return
        st = serie['t'] if mask is None else serie['t'][mask(serie)]
        for k, col in claus.items():
            vals = serie[col] if mask is None else serie[col][mask(serie)]
            for day, x in zip(st, vals):
                i = np.searchsorted(t, day)
                if i < len(t) and t[i] - day <= 30 and np.isfinite(x):
                    v[k][i] = x
    enganxa(b['fvg_map'].get(sid), {'fvc_l': 'L', 'fvc_pct': 'pct'})
    enganxa(b['vcg_map'].get(sid), {'svc_l': 'L', 'svc_pct': 'pct'}, lambda s: s['es_svc'] == 1)
    enganxa(b['vsg_map'].get(sid), {'weight_kg': 'kg'})
    enganxa(b['pulse_map'].get(sid), {'pulse': 'pulse'})
    enganxa(b['rr_map'].get(sid), {'resp_rate': 'resp_rate'})
    r = b['pac'].loc[sid]
    sexe = {'Male': 1.0, 'Female': 0.0}.get(r.sexe, np.nan)
    p = {'age_at_first': float(r.edat) + (t1 - float(r.t0)) / 365.25, 'sex': sexe,
         'bulbar_onset': float(r.inici_bulbar) if pd.notna(r.inici_bulbar) else np.nan,
         'onset_day': float(r.onset_delta) - t1 if pd.notna(r.onset_delta) else np.nan}
    return t - t1, v, p


def parells(b, target, n, rng):
    d = joint_landmarks(b, target)
    out = []
    for sid in rng.permutation(d.subject_id.unique()):
        dies = b['fr_map'][sid].t.to_numpy(float)
        Ls = [L for L in d.L[d.subject_id == sid] if L > dies[0]]
        if not Ls:
            continue
        L = Ls[rng.integers(len(Ls))]
        prev = dies[dies < L][-1]
        cur, ant = a_intern(b, sid, L), a_intern(b, sid, prev)
        if np.isfinite(cur[2]['age_at_first']):
            out.append((cur, ant))
        if len(out) == n:
            break
    return out


# ------------------------------------------------------------------ Mètodes
def grups_joc(joc):
    gr = [[joc.jugadors.index(j) for j in vs if j in joc.jugadors] for _, vs in I.GRUPS.values()]
    return [g for g in gr if g]


def valors(joc, model, feats, memo):
    return lambda ms: I._cif(model, np.array([I._caracteristiques(*joc.hibrid(m), memo, feats) for m in ms]), feats)


def gruixut_owen(joc, phi):
    out = np.zeros((len(GRUIXUTS), 12, 4))
    for i, j in enumerate(joc.jugadors):
        out[GRUIXUTS.index(GRUP_GRUIXUT[I.GRUP_DE[j]])] += phi[i]
    return out


def metode_owen(joc, model, feats):
    phi, base, act = I.owen(grups_joc(joc), valors(joc, model, feats, {}))
    return gruixut_owen(joc, phi), base, act


def metode_un_a_un(joc, model, feats):
    grups = grups_joc(joc)
    masks = [0] + [sum(1 << i for i in g) for g in grups]
    v = valors(joc, model, feats, {})(masks)
    phi = np.zeros((len(joc.jugadors), 12, 4))
    for k, g in enumerate(grups):
        phi[g[0]] = v[k + 1] - v[0]  # el grup sencer s'assigna al primer membre
    return gruixut_owen(joc, phi)


def metode_perm_feat(x, x0, model, feats, rng, k=32):
    diff = np.flatnonzero(~((x == x0) | (np.isnan(x) & np.isnan(x0))))
    rows = []
    for _ in range(k):
        z = x0.copy()
        rows.append(z.copy())
        for i in rng.permutation(diff):
            z[i] = x[i]
            rows.append(z.copy())
    X = np.array(rows)
    c = I._cif(model, X, feats).reshape(k, len(diff) + 1, 12, 4)
    phi = np.zeros((len(GRUIXUTS), 12, 4))
    # Cada pas canvia exactament una característica: l'identifiquem per acumular-ne la contribució.
    for p in range(k):
        Z = X[p * (len(diff) + 1):(p + 1) * (len(diff) + 1)]
        canviat = np.argmax((Z[1:] != Z[:-1]) & ~(np.isnan(Z[1:]) & np.isnan(Z[:-1])), axis=1)
        for s, i in enumerate(canviat):
            phi[GRUIXUTS.index(grup_caracteristica(feats[i]))] += (c[p, s + 1] - c[p, s]) / k
    f = {c_: feats.index(c_) for c_ in ('bulbar3', 'Q1_Speech', 'Q2_Salivation', 'Q3_Swallowing', 'motor',
                                         'Q4_Handwriting', 'Q6_Dressing_and_Hygiene', 'Q7_Turning_in_Bed',
                                         'Q8_Walking', 'Q9_Climbing_Stairs')}
    b3 = X[:, f['Q1_Speech']] + X[:, f['Q2_Salivation']] + X[:, f['Q3_Swallowing']]
    mot = X[:, [f[c_] for c_ in ('Q4_Handwriting', 'Q6_Dressing_and_Hygiene', 'Q7_Turning_in_Bed',
                                   'Q8_Walking', 'Q9_Climbing_Stairs')]].sum(1)
    viol = (np.abs(X[:, f['bulbar3']] - b3) > 1e-9) | (np.abs(X[:, f['motor']] - mot) > 1e-9)
    return phi, float(viol.mean())


def cif_de_marges(m):
    """m [n, 12, 4] logits → CIF [n, 12, 4] amb la mateixa recursió que fp.cif."""
    h = np.exp(m - m.max(axis=2, keepdims=True))
    h /= h.sum(axis=2, keepdims=True)
    S = np.cumprod(np.concatenate([np.ones_like(h[:, :1, 0]), h[:, :-1, 0]], axis=1), axis=1)
    c = np.cumsum(S[:, :, None] * h[:, :, 1:], axis=1)
    return np.concatenate([c, 1 - c.sum(axis=2, keepdims=True)], axis=2)


def metode_treeshap(x, x0, model, feats):
    booster = model.get_booster()
    X = pd.DataFrame(np.repeat(np.array([x0, x]), 12, axis=0), columns=feats)
    X['mes'] = np.tile(np.arange(1, 13), 2)
    dm = xgb.DMatrix(X)
    marg = booster.predict(dm, output_margin=True).reshape(2, 12, 4)
    psi = booster.predict(dm, pred_contribs=True).reshape(2, 12, 4, -1)  # [visita, mes, classe, feat+biaix]
    dpsi = psi[1] - psi[0]
    mid = marg.mean(0)
    eps = 1e-6
    J = np.zeros((12, 4, 12, 4))  # dCIF[mes,desenllaç] / dmarge[mes, classe]
    for j in range(12):
        for c in range(4):
            e = np.zeros((12, 4))
            e[j, c] = eps
            J[:, :, j, c] = (cif_de_marges((mid + e)[None]) - cif_de_marges((mid - e)[None]))[0] / (2 * eps)
    contrib = np.einsum('abjc,jcf->fab', J, dpsi)  # [feat+biaix, 12, 4]
    noms = feats + ['mes', 'biaix']
    phi = np.zeros((len(GRUIXUTS), 12, 4))
    for i, n in enumerate(noms[:-1]):
        phi[GRUIXUTS.index(grup_caracteristica(n))] += contrib[i]
    real = cif_de_marges(marg[1:]) - cif_de_marges(marg[:1])
    return phi, real[0]


# ------------------------------------------------------------------ Cohort
def cohort(n):
    sys.excepthook = _quiet
    OUT.mkdir(parents=True, exist_ok=True)
    b = fp.load_split_bundle(str(ROOT))
    bundle = I._load('clinical')
    feats = list(bundle['features'])
    rng = np.random.default_rng(SEED)
    files_cmp, files_imp, files_est = [], [], []
    H = [2, 5, 11]  # índexs dels horitzons 3, 6 i 12
    for target in fp.JOINT_TARGETS:
        model = bundle['models'][target]['clinical']
        model.set_params(n_jobs=4)
        pairs = parells(b, target, n, rng)
        print(target, 'parells', len(pairs), flush=True)
        imp = {m: [] for m in ('transversal', 'longitudinal')}
        for cur, prev in pairs:
            joc = I._Joc(cur, prev, 'longitudinal')
            x = I._caracteristiques(*cur, {}, feats)
            x0 = I._caracteristiques(*prev, {}, feats)
            t = time.perf_counter()
            ex, base, act = metode_owen(joc, model, feats)
            t_owen = time.perf_counter() - t
            delta = act - base
            t = time.perf_counter()
            oat = metode_un_a_un(joc, model, feats)
            t_oat = time.perf_counter() - t
            t = time.perf_counter()
            pf, viol = metode_perm_feat(x, x0, model, feats, np.random.default_rng(1))
            t_pf = time.perf_counter() - t
            pf2, _ = metode_perm_feat(x, x0, model, feats, np.random.default_rng(2))
            t = time.perf_counter()
            ts, real = metode_treeshap(x, x0, model, feats)
            t_ts = time.perf_counter() - t
            assert np.abs(real - delta).max() < 1e-5  # la recursió sobre logits reprodueix fp.cif
            ex2, _, _ = metode_owen(joc, model, feats)
            for nom, phi, temps, extra in [('owen', ex, t_owen, dict(estabilitat_llavor=np.abs(ex2 - ex).max())),
                                           ('un_a_un', oat, t_oat, {}),
                                           ('perm_feat', pf, t_pf, dict(estabilitat_llavor=np.abs(pf2 - pf)[:, H, :3].mean(),
                                                                        incoherents=viol)),
                                           ('treeshap', ts, t_ts, {})]:
                sel = phi[:, H, :3]
                ref = ex[:, H, :3]
                gran = np.abs(ref) > .01
                files_cmp.append(dict(
                    target=target, metode=nom, ms=1000 * temps,
                    error_additivitat=np.abs(sel.sum(0) - delta[H, :3]).mean(),
                    error_additivitat_max=np.abs(sel.sum(0) - delta[H, :3]).max(),
                    mae_vs_owen=np.abs(sel - ref).mean(),
                    mateix_principal=np.mean(np.abs(sel).argmax(0) == np.abs(ref).argmax(0)),
                    mateix_signe=np.mean(np.sign(sel[gran]) == np.sign(ref[gran])) if gran.any() else np.nan,
                    abs_delta=np.abs(delta[H, :3]).mean(), **extra))
            imp['longitudinal'].append(ex)
            # Transversal i estabilitat davant d'una perturbació petita (pes +0,1 kg, CV% +0,5).
            jt = I._Joc(cur, (cur[0], *I._base_referencia(cur[0], target)), 'transversal')
            t = time.perf_counter()
            pt, bt, at = I.owen(grups_joc(jt), valors(jt, model, feats, {}))
            imp['transversal'].append(gruixut_owen(jt, pt))
            files_est.append(dict(target=target, mode='transversal_ms', valor=1000 * (time.perf_counter() - t)))
            pert = (cur[0], {k: v.copy() for k, v in cur[1].items()}, cur[2])
            pert[1]['weight_kg'][-1] += .1
            pert[1]['fvc_pct'][-1] += .5
            jp = I._Joc(pert, prev, 'longitudinal')
            if jp.jugadors == joc.jugadors:
                ep, bp, ap = metode_owen(jp, model, feats)
                files_est.append(dict(target=target, mode='canvi_contribucio_max_pp',
                                      valor=100 * np.abs(ep - ex)[:, H, :3].max()))
                files_est.append(dict(target=target, mode='canvi_prediccio_max_pp',
                                      valor=100 * np.abs(ap - act)[H, :3].max()))
        for mode, arr in imp.items():
            arr = np.array(arr)  # [n, grup, mes, desenllaç]
            for gi, g in enumerate(GRUIXUTS):
                for mes in range(12):
                    for k, o in enumerate(I.DESENLLACOS[:3]):
                        files_imp.append(dict(target=target, mode=mode, grup=g, mes=mes + 1, desenllac=o,
                                              mitjana_abs=np.abs(arr[:, gi, mes, k]).mean(),
                                              mitjana=arr[:, gi, mes, k].mean(), n=len(arr)))
        print(target, 'fet', flush=True)
    cmp = pd.DataFrame(files_cmp)
    resum = cmp.groupby(['target', 'metode']).agg(
        n=('ms', 'size'), ms_mediana=('ms', 'median'),
        error_additivitat_pp=('error_additivitat', lambda s: 100 * s.mean()),
        error_additivitat_max_pp=('error_additivitat_max', lambda s: 100 * s.max()),
        mae_vs_owen_pp=('mae_vs_owen', lambda s: 100 * s.mean()),
        mateix_principal=('mateix_principal', 'mean'), mateix_signe=('mateix_signe', 'mean'),
        estabilitat_llavor_pp=('estabilitat_llavor', lambda s: 100 * s.mean()),
        incoherents=('incoherents', 'mean'), abs_delta_pp=('abs_delta', lambda s: 100 * s.mean())).round(4)
    resum.to_csv(OUT / 'comparacio_metodes.csv')
    pd.DataFrame(files_imp).round(6).to_csv(OUT / 'importancia_global.csv', index=False)
    est = pd.DataFrame(files_est).groupby(['target', 'mode']).valor.describe(percentiles=[.5, .95]).round(4)
    est.to_csv(OUT / 'estabilitat_i_temps.csv')
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(resum)
        print(est)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ordre', choices=['cohort'])
    parser.add_argument('--pacients', type=int, default=300)
    a = parser.parse_args()
    cohort(a.pacients)
