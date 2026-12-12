"""Interpretabilitat individual i longitudinal dels models clínics conjunts (joint_nec, joint_proc).

Explica directament les incidències acumulades finals (CIF) que retorna src.inference.predict,
no els logits mensuals de XGBoost. Mètode: valors d'Owen exactes (Shapley jeràrquic) d'un joc
definit sobre les variables d'entrada del contracte d'inferència:

    v(S) = CIF_{k,h}( pipeline( historial híbrid amb les variables de S del pacient
                                 i la resta de la línia de base ) )

- Transversal: línia de base = perfil de referència (medianes de la cohort d'entrenament,
  src/interpretabilitat_referencia.json) sobre els mateixos dies de visita del pacient.
- Longitudinal: línia de base = la visita anterior. Si una variable no és a S, la visita nova
  repeteix el valor anterior; si el jugador «temps» no és a S, la visita nova se situa al dia
  de l'anterior. Els extrems són exactament les dues prediccions de l'aplicació.

Les característiques derivades (sumes, pendents, ràtios) mai són jugadors: es recalculen amb el
mateix codi del pipeline per a cada híbrid. Així no es compta dues vegades la mateixa informació
ni s'avaluen vectors impossibles (p. ex. bulbar3 diferent de Q1+Q2+Q3).

Garanties (vegeu docs/interpretabilitat.md): eficiència exacta Σφ = F(x) − F(base) per a cada
causa i horitzó, jugador nul (variables sense canvi = 0), simetria, linealitat, propietat del
quocient (el total del grup és el valor de Shapley del joc entre grups).

Ús:
    from src.interpretabilitat import explicar
    resultat = explicar(cas)          # mateix JSON d'entrada que src.inference.predict
    python -m src.interpretabilitat --case examples/visit.json

Contribucions predictives del model. No són efectes causals ni recomanacions clíniques.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src import features_pipeline as fp
from src.inference import ITEMS, MEASURES, _load, predict
from src.state_inference import predict_states

VERSIO = 1
HORITZONS = (3, 6, 12)
DESENLLACOS = ('nutrition_first', 'respiration_first', 'death_first', 'event_free')
LLINDAR_TEXT = 0.005  # contribucions inferiors a 0,5 punts percentuals no s'esmenten al text
MAX_TEXT = 3
REFERENCIA = Path(__file__).with_name('interpretabilitat_referencia.json')

# Jugadors: variables d'entrada del contracte (claus de visita), mai característiques derivades.
VARIABLES = {
    'q1': (('q1',), 'Parla (ítem 1)'),
    'q2': (('q2',), 'Salivació (ítem 2)'),
    'q3': (('q3',), 'Deglució (ítem 3)'),
    'q4': (('q4',), 'Escriptura (ítem 4)'),
    'q6': (('q6',), 'Vestir-se i higiene (ítem 6)'),
    'q7': (('q7',), 'Girar-se al llit (ítem 7)'),
    'q8': (('q8',), 'Caminar (ítem 8)'),
    'q9': (('q9',), 'Pujar escales (ítem 9)'),
    'r1': (('r1',), 'Dispnea (ítem R1)'),
    'r2': (('r2',), 'Ortopnea (ítem R2)'),
    'vc': (('fvc_l', 'fvc_pct', 'svc_l', 'svc_pct'), 'Capacitat vital'),
    'weight_kg': (('weight_kg',), 'Pes'),
    'pulse': (('pulse',), 'Pols'),
    'resp_rate': (('resp_rate',), 'Freqüència respiratòria'),
}
PERFIL = {
    'age_at_first': 'Edat',
    'sex': 'Sexe',
    'bulbar_onset': 'Inici bulbar',
    'onset_day': "Temps des de l'inici dels símptomes",
}
TEMPS = 'temps'
ETIQUETES = {**{k: v[1] for k, v in VARIABLES.items()}, **PERFIL, TEMPS: 'Temps transcorregut entre visites'}
GRUPS = {
    'deglucio': ('Deglució', ['q3']),
    'parla_salivacio': ('Parla i salivació', ['q1', 'q2']),
    'motor': ('Funció motora', ['q4', 'q6', 'q7', 'q8', 'q9']),
    'simptomes_respiratoris': ('Símptomes respiratoris', ['r1', 'r2']),
    'capacitat_vital': ('Capacitat vital', ['vc']),
    'pes': ('Pes', ['weight_kg']),
    'constants': ('Constants vitals', ['pulse', 'resp_rate']),
    'perfil': ('Perfil i durada de la malaltia', list(PERFIL)),
    'temps': ('Temps transcorregut', [TEMPS]),
}
GRUP_DE = {v: g for g, (_, vs) in GRUPS.items() for v in vs}
CLAU_DE = {k: var for var, (claus, _) in VARIABLES.items() for k in claus}
FRASES = {
    'joint_nec': {'nutrition_first': 'el primer esdeveniment sigui la deglució ≤ 2',
                  'respiration_first': 'el primer esdeveniment sigui la capacitat vital < 50%',
                  'death_first': 'la mort arribi abans de cap dels dos esdeveniments',
                  'event_free': 'no es produeixi cap dels tres esdeveniments'},
    'joint_proc': {'nutrition_first': 'la primera intervenció inferida sigui la gastrostomia',
                   'respiration_first': 'la primera intervenció inferida sigui el suport ventilatori',
                   'death_first': 'la mort arribi abans de cap de les dues intervencions',
                   'event_free': 'no es produeixi cap dels tres esdeveniments'},
}
AVIS = ('Contribucions predictives del model: descriuen com ha arribat a l’estimació, no efectes '
        'causals. No és una recomanació clínica. Eina de recerca.')
LIMITACIONS = [
    'Les contribucions descriuen el comportament del model, no efectes causals: modificar una variable '
    'a la pràctica no garanteix el canvi de risc indicat.',
    'La referència transversal és un perfil sintètic amb les medianes de la cohort d’entrenament de '
    'PRO-ACT (pacients d’assaig clínic). Una altra referència canviaria les contribucions, però no la predicció.',
    'Els historials híbrids combinen, per a cada variable d’entrada, valors del pacient i de la línia de '
    'base. Es calculen amb el pipeline real, però algunes combinacions poden ser poc habituals clínicament.',
    'Entre visites, cada predicció es refereix als mesos posteriors a la seva visita; les finestres no '
    'coincideixen i el pas del temps apareix com a factor propi.',
    'Les variables correlacionades es reparteixen el crèdit; l’agrupació clínica s’ha fixat a priori.',
    'L’estimació multiestat states_both_12m no s’explica.',
    'Sense validació externa: les explicacions hereten els biaixos i límits del model.',
]


# ------------------------------------------------------------------ Representació interna
def _intern(case: dict) -> tuple[np.ndarray, dict, dict]:
    """Cas validat → (dies, valors per clau de visita, perfil). Mateixa conversió que visit_features."""
    visits = case['visits']
    days = np.array([v['day'] for v in visits], float)
    vals = {k: np.array([np.nan if v.get(k) is None else v[k] for v in visits], float)
            for k in [*ITEMS, *MEASURES]}
    sex = case.get('sex')
    bulbar = case.get('bulbar_onset')
    onset = case.get('onset_day')
    prof = {'age_at_first': float(case['age_at_first']),
            'sex': {'Male': 1.0, 'Female': 0.0}.get(sex, np.nan),
            'bulbar_onset': np.nan if bulbar is None else float(bulbar),
            'onset_day': np.nan if onset is None else float(onset)}
    return days, vals, prof


def _caracteristiques(days, v, p, memo, features):
    """Rèplica NumPy de visit_features + build_landmarks(target=None) per a la darrera visita.

    Mateixes funcions de pendent del pipeline (fp._pendent, fp._pendent_win), amb memòria cau.
    tests/test_interpretabilitat.py comprova la paritat exacta amb src.inference.visit_features.
    """
    L = days[-1]

    def pend(t, y, win=False):
        key = (win, L, t.tobytes(), y.tobytes())
        if key not in memo:
            memo[key] = fp._pendent_win(t, y, L, win=120.0, minim=25.0) if win else fp._pendent(t, y, L)
        return memo[key]

    nan = np.nan
    f = dict.fromkeys(features, nan)
    it = {c: v[k] for k, c in ITEMS.items()}
    for c in fp.ITEMS_X:
        f[c] = it[c][-1]
    b3 = np.nansum([it[c] for c in fp.ITEMS_X[:3]], axis=0)
    mot = np.sum([it[c] for c in fp.ITEMS_X[3:8]], axis=0)
    f['bulbar3'], f['motor'] = b3[-1], mot[-1]
    mi = (L - p['onset_day']) / fp.MES if np.isfinite(p['onset_day']) else nan
    f['mesos_inici'] = mi
    f['dfs_inici'] = (32.0 - (b3[-1] + mot[-1])) / mi if np.isfinite(mi) and mi > 1.0 else nan
    f['pend_bulbar'], f['pend_motor'] = pend(days, b3), pend(days, mot)
    f['pend_bulbar_90d'], f['pend_motor_90d'] = pend(days, b3, True), pend(days, mot, True)
    f['pend_Q3'], f['pend_disp'] = pend(days, it['Q3_Swallowing']), pend(days, it['disp'])
    f['accel_bulbar'] = f['pend_bulbar_90d'] - f['pend_bulbar']
    f['accel_motor'] = f['pend_motor_90d'] - f['pend_motor']
    f['bulbar_ratio'] = b3[-1] / (b3[-1] + mot[-1] + 1e-6)
    f['edat'] = p['age_at_first'] + L / 365.25
    f['home'], f['inici_bulbar'], f['escala_R'] = p['sex'], p['bulbar_onset'], 1.0

    def vc(prefix, t, litres, pct, es=None):
        if not t.size:
            return
        f[prefix + '_L'], f[prefix + '_pct'], f['dies_' + prefix] = litres[-1], pct[-1], L - t[-1]
        ok = litres[~np.isnan(litres)]
        if ok.size and np.isfinite(litres[-1]) and ok[0] > 0:
            f[prefix + '_rel'] = litres[-1] / ok[0]
        f['pend_' + prefix + '_L'] = pend(t, litres)
        if es is not None:
            f['es_svc'], f['pend_vc_90d'] = es[-1], pend(t, litres, True)

    fm = ~(np.isnan(v['fvc_l']) & np.isnan(v['fvc_pct']))
    sm = ~(np.isnan(v['svc_l']) & np.isnan(v['svc_pct']))
    vc('fvc', days[fm], v['fvc_l'][fm], v['fvc_pct'][fm])
    any_vc = fm | sm
    with np.errstate(invalid='ignore'):
        litres = np.fmax(np.where(fm, v['fvc_l'], nan), np.where(sm, v['svc_l'], nan))
        pct = np.fmax(np.where(fm, v['fvc_pct'], nan), np.where(sm, v['svc_pct'], nan))
    vc('vc', days[any_vc], litres[any_vc], pct[any_vc], np.where(fm, 0.0, 1.0)[any_vc])

    w = v['weight_kg']
    wm = ~np.isnan(w)
    if wm.any():
        k0 = w[wm][0]
        f['pes_kg'] = w[wm][-1]
        f['pes_canvi_pct'] = 100.0 * (w[wm][-1] - k0) / k0
        f['pend_pes_pct'] = pend(days[wm], 100.0 * w[wm] / k0)
    for key, col in (('resp_rate', 'resp_rate'), ('pulse', 'pulse')):
        m = ~np.isnan(v[key])
        if m.any():
            f[col] = v[key][m][-1]
            if key == 'resp_rate':
                f['pend_resp_rate'] = pend(days[m], v[key][m])
    out = np.array([f[c] for c in features], float)
    out[~np.isfinite(out)] = nan
    return out


# ------------------------------------------------------------------ Jocs i valors d'Owen
@lru_cache(maxsize=1)
def _referencia_estadistiques():
    return json.loads(REFERENCIA.read_text())


def _base_referencia(days, target):
    """Trajectòria de referència anclada al dia de la visita actual (nivell i pendent medians)."""
    ref = _referencia_estadistiques()[target]
    nv, sl, pr = ref['nivell'], ref['pendent_mensual'], ref['proporcio']
    L = days[-1]
    dm = (days - L) / fp.MES
    v = {k: np.clip(nv[k] + sl[k] * dm, 0, 4) for k in ITEMS}
    v.update(fvc_pct=nv['vc_pct'] + sl['vc_pct'] * dm, fvc_l=nv['vc_l'] + sl['vc_l'] * dm,
             svc_pct=np.full_like(days, np.nan), svc_l=np.full_like(days, np.nan),
             weight_kg=nv['pes_kg'] * (1 + sl['pes_pct'] / 100 * dm),
             pulse=np.full_like(days, nv['pulse']), resp_rate=np.full_like(days, nv['resp_rate']))
    p = {'age_at_first': nv['edat'] - L / 365.25, 'sex': float(pr['home'] >= .5),
         'bulbar_onset': float(pr['inici_bulbar'] >= .5), 'onset_day': L - nv['mesos_inici'] * fp.MES}
    return v, p


def _igual(a, b):
    return np.array_equal(np.asarray(a, float), np.asarray(b, float), equal_nan=True)


class _Joc:
    """Historials híbrids per a una coalició (bitmask sobre self.jugadors)."""

    def __init__(self, actual, base, mode):
        self.days, self.v, self.p = actual
        self.base, self.mode = base, mode
        bv, bp = base[1], base[2]
        candidats = list(VARIABLES) + (list(PERFIL) if mode == 'transversal' else [TEMPS])
        self.jugadors, self.nuls = [], []
        for j in candidats:
            if j == TEMPS:
                nul = False
            elif j in PERFIL:
                nul = _igual(self.p[j], bp[j])
            elif mode == 'transversal':
                nul = all(_igual(self.v[k], bv[k]) for k in VARIABLES[j][0])
            else:
                nul = all(_igual(self.v[k][-1], bv[k][-1]) for k in VARIABLES[j][0])
            (self.nuls if nul else self.jugadors).append(j)
        self.bit = {j: 1 << i for i, j in enumerate(self.jugadors)}

    def hibrid(self, mask):
        on = {j for j, b in self.bit.items() if mask & b}
        bdays, bv, bp = self.base
        p = {k: (self.p[k] if k in on else bp[k]) for k in PERFIL}
        if self.mode == 'transversal':
            v = {k: (self.v[k] if CLAU_DE[k] in on else bv[k]) for k in self.v}
            return self.days, v, p
        # Amb «temps», la visita nova va al seu dia; sense, substitueix l'anterior al dia de l'anterior.
        days, hist = (self.days, self.v) if TEMPS in on else (bdays, bv)
        v = {k: np.append(hist[k][:-1], self.v[k][-1] if CLAU_DE[k] in on else bv[k][-1]) for k in self.v}
        return days, v, p


def _cif(model, X, features):
    """Incidències acumulades [n, 12, 4] = (nutrició, respiració, mort, sense esdeveniment).

    Accepta el model de cinc estats (el que dona les xifres oficials de src.inference.predict)
    o el de primer esdeveniment; es distingeixen per la variable `state` de l'entrenament.
    """
    X = pd.DataFrame(X, columns=features)
    if 'state' in getattr(model, 'feature_names_in_', ()):
        c = predict_states(model, X, features)[0][:, :, 1:]
    else:
        c = fp.cif(model, X, features, n_classes=4)[:, :, 1:]
    return np.concatenate([c, 1 - c.sum(axis=2, keepdims=True)], axis=2)


def _mascares_owen(grups):
    """Coalicions necessàries per al valor d'Owen exacte i termes (jugador, pes, amb, sense)."""
    gm = [sum(1 << i for i in g) for g in grups]
    G = len(grups)
    termes = []
    for gi, g in enumerate(grups):
        altres = [gm[j] for j in range(G) if j != gi]
        m = len(g)
        for r in range(G):
            wr = math.factorial(r) * math.factorial(G - r - 1) / math.factorial(G)
            for R in combinations(altres, r):
                base = sum(R)
                for i in g:
                    resta = [j for j in g if j != i]
                    for t in range(m):
                        wt = math.factorial(t) * math.factorial(m - t - 1) / math.factorial(m)
                        for T in combinations(resta, t):
                            s = base | sum(1 << j for j in T)
                            termes.append((i, wr * wt, s | 1 << i, s))
    return termes


def owen(jugadors_per_grup: list[list[int]], valor) -> np.ndarray:
    """Valor d'Owen exacte. valor(mascares) → array [n_mascares, ...]. Retorna [n_jugadors, ...]."""
    termes = _mascares_owen(jugadors_per_grup)
    mascares = sorted({t[2] for t in termes} | {t[3] for t in termes})
    idx = {m: i for i, m in enumerate(mascares)}
    vals = valor(mascares)
    jug, pes, amb, sense = (np.array(c) for c in zip(*termes))
    n = sum(len(g) for g in jugadors_per_grup)
    phi = np.zeros((n,) + vals.shape[1:])
    delta = vals[[idx[m] for m in amb]] - vals[[idx[m] for m in sense]]
    np.add.at(phi, jug, pes.reshape(-1, *[1] * (vals.ndim - 1)) * delta)
    return phi, vals[idx[0]], vals[idx[max(mascares)]]


def _explicar_joc(joc, models_features):
    """Retorna, per a cada model, (φ per jugador [n,12,4], base [12,4], actual [12,4])."""
    grups = []
    for _, vs in GRUPS.values():
        g = [joc.jugadors.index(j) for j in vs if j in joc.jugadors]
        if g:
            grups.append(g)
    memo, cache = {}, {}

    def features(mascares):
        key = tuple(mascares)
        if key not in cache:
            feats = models_features[0][1]
            cache[key] = np.array([_caracteristiques(*joc.hibrid(m), memo, feats) for m in mascares])
        return cache[key]

    out = []
    for model, feats in models_features:
        if not grups:  # cap variable difereix: totes les contribucions són zero
            x = features([0])
            c = _cif(model, x, feats)[0]
            out.append((np.zeros((0, 12, 4)), c, c))
            continue
        out.append(owen(grups, lambda ms, m=model, f=feats: _cif(m, features(ms), f)))
    return out


# ------------------------------------------------------------------ Format i textos
def _num(x, dec=1):
    return f'{x:.{dec}f}'.replace('.', ',')


def _pct(p):
    return _num(100 * p, 1 if p < .1 else 0) + '%'


def _pp(x):
    return ('+' if x >= 0 else '−') + _num(abs(100 * x)) + ' pp'


def _valor_variable(j, days, v, p):
    """Valor que veu el model a la darrera visita, en text i en número."""
    if j == TEMPS:
        return None, None
    if j in PERFIL:
        x = p[j]
        if np.isnan(x):
            return None, 'no consta'
        if j == 'age_at_first':
            return round(x + days[-1] / 365.25, 1), _num(x + days[-1] / 365.25, 0) + ' anys'
        if j == 'sex':
            return x, 'home' if x == 1 else 'dona'
        if j == 'bulbar_onset':
            return x, 'sí' if x == 1 else 'no'
        m = (days[-1] - x) / fp.MES
        return round(m, 1), _num(m) + ' mesos'
    if j == 'vc':
        for tipus in ('fvc', 'svc'):
            pc, lt = v[tipus + '_pct'], v[tipus + '_l']
            ok = ~(np.isnan(pc) & np.isnan(lt))
            if ok[-1]:
                txt = tipus.upper() + ' ' + ' · '.join(
                    s for s in [None if np.isnan(pc[-1]) else _num(pc[-1], 0) + '%',
                                None if np.isnan(lt[-1]) else _num(lt[-1], 2) + ' L'] if s)
                return (None if np.isnan(pc[-1]) else float(pc[-1])), txt
        return None, 'sense mesura'
    x = v[VARIABLES[j][0][0]][-1]
    if np.isnan(x):
        return None, 'sense dada'
    unitats = {'weight_kg': ' kg', 'pulse': ' bpm', 'resp_rate': ' /min'}
    dec = 1 if j == 'weight_kg' or x != round(x) else 0
    return float(x), _num(x, dec) + unitats.get(j, '')


def _absent(j, v, p):
    """Variable sense cap observació que el model pugui utilitzar a la darrera visita."""
    if j in PERFIL:
        return bool(np.isnan(p[j]))
    if j == TEMPS:
        return False
    claus = VARIABLES[j][0]
    if j in ITEMS:  # els ítems no s'arrosseguen: compta la darrera visita
        return bool(np.isnan(v[claus[0]][-1]))
    return bool(all(np.isnan(v[k]).all() for k in claus))


def _contrib(phi):
    """[12, 4] → {"3": {desenllaç: φ}, ...} als horitzons de l'aplicació."""
    return {str(h): {o: round(float(phi[h - 1, k]), 6) for k, o in enumerate(DESENLLACOS)} for h in HORITZONS}


def _principals(grups, h, o):
    vals = [(g, g['contribucio'][str(h)][o]) for g in grups]
    up = sorted([x for x in vals if x[1] >= LLINDAR_TEXT], key=lambda x: -x[1])[:MAX_TEXT]
    down = sorted([x for x in vals if x[1] <= -LLINDAR_TEXT], key=lambda x: x[1])[:MAX_TEXT]
    fmt = lambda xs: [{'id': g['id'], 'etiqueta': g['etiqueta'], 'contribucio': c, 'detall': g['detall']} for g, c in xs]  # noqa: E731
    return {'augmenten': fmt(up), 'redueixen': fmt(down)}


def _llista(items):
    parts = [f"{x['etiqueta'].lower() if i else x['etiqueta']}" + (f" ({x['detall']})" if x['detall'] else '')
             + f" {_pp(x['contribucio'])}" for i, x in enumerate(items)]
    return '; '.join(parts)


def _text(target, mode, h, o, actual, base, princ, dia_anterior=None, dia=None):
    frase = FRASES[target][o]
    if mode == 'transversal':
        t = (f'A {h} mesos, la probabilitat estimada que {frase} és del {_pct(actual)} '
             f'(perfil de referència: {_pct(base)}).')
    else:
        mesos = (dia - dia_anterior) / fp.MES
        t = (f'Entre la visita del dia {dia_anterior} i la del dia {dia} ({_num(mesos)} mesos), la probabilitat '
             f'a {h} mesos que {frase} ha passat del {_pct(base)} al {_pct(actual)} ({_pp(actual - base)}).')
    nom = 'Factors' if mode == 'transversal' else 'Canvis'
    if princ['augmenten']:
        t += f" {nom} que més l'augmenten segons el model: {_llista(princ['augmenten'])}."
    if princ['redueixen']:
        t += f" {nom} que més la redueixen: {_llista(princ['redueixen'])}."
    if not princ['augmenten'] and not princ['redueixen']:
        t += ' Cap factor no hi contribueix més de 0,5 punts percentuals.'
    if mode == 'longitudinal':
        t += f' Cada estimació es refereix als {h} mesos posteriors a la seva visita; les finestres no coincideixen.'
    return t


def _bloc(target, mode, joc, phi, base, actual, dia_anterior=None):
    days, v, p = joc.days, joc.v, joc.p
    bdays, bv, bp = joc.base
    jugadors = joc.jugadors + joc.nuls
    phis = {j: phi[i] for i, j in enumerate(joc.jugadors)}
    variables = []
    for j in jugadors:
        if mode == 'longitudinal' and j in PERFIL:
            continue
        valor, text = _valor_variable(j, days, v, p)
        item = {'id': j, 'etiqueta': ETIQUETES[j], 'grup': GRUP_DE[j], 'valor': valor, 'valor_text': text,
                'absent': _absent(j, v, p), 'sense_canvi': j in joc.nuls,
                'contribucio': _contrib(phis.get(j, np.zeros((12, 4))))}
        if mode == 'transversal':
            item['referencia'], item['referencia_text'] = _valor_variable(j, days, bv, bp)
        else:
            item['anterior'], item['anterior_text'] = (None, None) if j == TEMPS else _valor_variable(j, bdays, bv, bp)
            if j == TEMPS:
                item['valor'] = int(days[-1] - bdays[-1])
                item['valor_text'] = f"{_num((days[-1] - bdays[-1]) / fp.MES)} mesos"
        variables.append(item)
    grups = []
    for g, (etiqueta, vs) in GRUPS.items():
        membres = [x for x in variables if x['grup'] == g]
        if not membres:
            continue
        total = sum((phis.get(j, np.zeros((12, 4))) for j in vs), np.zeros((12, 4)))
        actius = [x for x in membres if not x['sense_canvi']]
        parts = []
        for x in actius:
            # Grup d'un sol membre: «ítem 3: 4 → 3» o només el valor si l'etiqueta coincideix amb el grup.
            nom = x['etiqueta'].split(' (')[0].lower()
            if len(membres) == 1:
                nom = x['etiqueta'][x['etiqueta'].find('(') + 1:-1] if '(' in x['etiqueta'] else ''
            valor = x['valor_text'] if mode == 'transversal' or x['id'] == TEMPS else \
                f"{x['anterior_text']} → {x['valor_text']}"
            parts.append(f'{nom}: {valor}' if nom else valor)
        detall = ', '.join(parts)
        if mode == 'transversal' and actius and all(x['absent'] for x in actius):
            detall = 'sense dades'
        grups.append({'id': g, 'etiqueta': etiqueta, 'variables': [x['id'] for x in membres],
                      'detall': detall, 'contribucio': _contrib(total)})
    out = {'linia_base': _contrib(base), 'grups': grups, 'variables': variables,
           'principals': {}, 'text': {}}
    for h in HORITZONS:
        out['principals'][str(h)], out['text'][str(h)] = {}, {}
        for k, o in enumerate(DESENLLACOS):
            pr = _principals(grups, h, o)
            out['principals'][str(h)][o] = pr
            out['text'][str(h)][o] = _text(target, mode, h, o, actual[h - 1, k], base[h - 1, k], pr,
                                           dia_anterior, int(days[-1]))
    return out


# ------------------------------------------------------------------ API pública
def _clinical(c):
    return {str(h): {o: float(c[h - 1, k]) for k, o in enumerate(DESENLLACOS)} for h in HORITZONS}


def _desviacio(c, oficial):
    return max(abs(c[h - 1, k] - oficial[str(h)][o]) for h in HORITZONS for k, o in enumerate(DESENLLACOS))


def explicar(case: dict, *, transversal: bool = True, longitudinal: bool = True) -> dict:
    """Predicció actual, anterior, variació i explicacions transversal i longitudinal en JSON.

    Accepta exactament el mateix cas que src.inference.predict (valida amb el mateix codi).
    La visita anterior és l'historial sense la darrera visita: no s'utilitza cap informació futura.
    """
    inici = time.perf_counter()
    actual_pred = predict(case)  # valida el cas i dona les probabilitats oficials
    visits = case['visits']
    anterior_case = {**case, 'visits': visits[:-1]} if len(visits) > 1 else None
    anterior_pred = predict(anterior_case) if anterior_case else None
    bundle = _load('clinical')
    feats = list(bundle['features'])
    cur = _intern(case)
    prev = _intern(anterior_case) if anterior_case else None
    result = {'version': VERSIO, 'model_version': actual_pred['version'], 'research_only': True,
              'metode': 'valors_owen_exactes_sobre_cif', 'day': visits[-1]['day'],
              'previous_day': visits[-2]['day'] if anterior_case else None, 'avis': AVIS,
              'dades_absents': {'variables': [j for j in (*VARIABLES, *PERFIL) if _absent(j, cur[1], cur[2])],
                                'analitiques': True,
                                'nota': 'Les dades absents es tracten com a desconegudes pel model. La seva '
                                        'contribució reflecteix l’absència, no un valor clínic. Les analítiques '
                                        'no s’utilitzen en aquest adaptador.'},
              'limitacions': LIMITACIONS}
    # Els híbrids longitudinals són comuns als dos objectius: es calculen una sola vegada.
    long_targets = [t for t in bundle['models'] if longitudinal and anterior_pred
                    and actual_pred[t]['status'] == anterior_pred[t]['status'] == 'ok']
    joc_long = _Joc(cur, prev, 'longitudinal') if long_targets else None
    long_res = dict(zip(long_targets, _explicar_joc(
        joc_long, [(bundle['models'][t]['states'], feats) for t in long_targets]))) if long_targets else {}
    for target, models in bundle['models'].items():
        status = actual_pred[target]['status']
        out = {'status': status}
        if status != 'ok':
            out['motiu'] = 'Sense predicció en aquest estat; no es calcula cap explicació.'
            result[target] = out
            continue
        oficial = out['actual'] = actual_pred[target]['clinical']
        out['states_both_12m'] = actual_pred[target]['states_both_12m']
        fidelitat = {}
        if anterior_pred is None:
            out['anterior'] = None
        else:
            st = anterior_pred[target]['status']
            out['anterior'] = {'status': st, 'day': visits[-2]['day'],
                               **({'clinical': anterior_pred[target]['clinical']} if st == 'ok' else {})}
        if transversal:
            joc = _Joc(cur, (cur[0], *_base_referencia(cur[0], target)), 'transversal')
            (phi, base, act), = _explicar_joc(joc, [(models['states'], feats)])
            fidelitat['transversal_paritat'] = float(_desviacio(act, oficial))
            fidelitat['transversal_additivitat'] = float(np.abs(phi.sum(0) - (act - base)).max()) if len(phi) else 0.0
            out['transversal'] = _bloc(target, 'transversal', joc, phi, base, act)
        if target in long_res:
            phi, base, act = long_res[target]
            fidelitat['longitudinal_paritat'] = float(max(_desviacio(act, oficial),
                                                          _desviacio(base, anterior_pred[target]['clinical'])))
            fidelitat['longitudinal_additivitat'] = float(np.abs(phi.sum(0) - (act - base)).max()) if len(phi) else 0.0
            out['canvi'] = {h: {o: round(oficial[h][o] - anterior_pred[target]['clinical'][h][o], 6)
                                for o in DESENLLACOS} for h in oficial}
            out['longitudinal'] = _bloc(target, 'longitudinal', joc_long, phi, base, act, visits[-2]['day'])
        else:
            out['canvi'] = None
            out['longitudinal'] = {'status': 'no_disponible', 'motiu':
                                   'Cal una visita anterior amb predicció vàlida per a aquest objectiu.'
                                   if longitudinal else 'No sol·licitada.'}
        if max(fidelitat.values(), default=0) > 1e-9:
            raise RuntimeError('L’explicació no reprodueix la predicció oficial')
        out['fidelitat'] = fidelitat
        result[target] = out
    result['temps_ms'] = round(1000 * (time.perf_counter() - inici), 1)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--case', type=Path, required=True, metavar='FITXER', help='Cas clínic en format JSON')
    a = parser.parse_args()
    print(json.dumps(explicar(json.loads(a.case.read_text())), indent=1, ensure_ascii=False, allow_nan=False))
