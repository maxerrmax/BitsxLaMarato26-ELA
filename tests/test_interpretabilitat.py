"""Proves de src/interpretabilitat.py. Casos sintètics; cap dada de pacients.

python -m unittest tests.test_interpretabilitat
"""
import copy
import itertools
import json
import math
import time
import unittest
from pathlib import Path

import numpy as np

from experiments.exp5_bulbar import BASE
from src import interpretabilitat as I
from src.inference import MODELS, predict, visit_features

MODEL = (MODELS / 'clinical.joblib').exists()
OPCIONALS = ['q4', 'q6', 'q7', 'q8', 'q9', 'weight_kg', 'fvc_l', 'fvc_pct', 'svc_l', 'svc_pct', 'pulse', 'resp_rate']
RANGS = {'weight_kg': (45, 95), 'fvc_l': (1.5, 5), 'fvc_pct': (55, 110), 'svc_l': (1.5, 5),
         'svc_pct': (55, 110), 'pulse': (55, 100), 'resp_rate': (12, 24)}


def cas_aleatori(rng, n=None, absents=.3):
    """Cas vàlid per al contracte d'inferència, amb patrons de dades absents aleatoris."""
    n = n or int(rng.integers(1, 6))
    days = np.cumsum(np.r_[0, rng.integers(20, 120, n - 1)]).tolist()
    visits = []
    for d in days:
        v = {'day': int(d), 'tube': False, 'r3': 4,
             **{k: int(rng.integers(3, 5)) for k in ('q1', 'q2', 'q3', 'r1', 'r2')}}
        for k in OPCIONALS:
            if rng.random() > absents:
                v[k] = int(rng.integers(0, 5)) if k.startswith('q') else round(float(rng.uniform(*RANGS[k])), 2)
        visits.append(v)
    case = {'age_at_first': int(rng.integers(30, 80)), 'visits': visits}
    if rng.random() > .2:
        case['sex'] = str(rng.choice(['Male', 'Female']))
    if rng.random() > .2:
        case['bulbar_onset'] = bool(rng.random() < .3)
    if rng.random() > .2:
        case['onset_day'] = -int(rng.integers(30, 1500))
    return case


def owen_per_permutacions(grups, v):
    """Definició: mitjana de contribucions marginals sobre ordres compatibles amb els grups."""
    n = sum(len(g) for g in grups)
    phi, total = np.zeros(n), 0
    for ordre_grups in itertools.permutations(range(len(grups))):
        for interns in itertools.product(*[itertools.permutations(grups[g]) for g in ordre_grups]):
            mask = 0
            for i in itertools.chain(*interns):
                phi[i] += v[mask | 1 << i] - v[mask]
                mask |= 1 << i
            total += 1
    return phi / total


def a_cas(case, days, v, p):
    """Híbrid intern → cas JSON (per comprovar que és un historial vàlid del contracte)."""
    visits = []
    for i, d in enumerate(days):
        visit = {'day': int(d), 'tube': False, 'r3': 4}
        for k, x in v.items():
            if not np.isnan(x[i]):
                visit[k] = int(x[i]) if k in I.ITEMS else float(x[i])
        visits.append(visit)
    return {**{k: case[k] for k in case if k != 'visits'}, 'visits': visits}


class OwenTest(unittest.TestCase):
    def test_owen_coincideix_amb_la_definicio(self):
        rng = np.random.default_rng(0)
        for grups in ([[0, 1], [2], [3, 4]], [[0], [1], [2], [3]], [[0, 1, 2, 3]], [[0, 1, 2], [3, 4]]):
            n = sum(len(g) for g in grups)
            v = rng.normal(size=2 ** n)
            phi, base, full = I.owen(grups, lambda ms: v[np.array(ms)])
            np.testing.assert_allclose(phi, owen_per_permutacions(grups, v), atol=1e-12)
            self.assertAlmostEqual(phi.sum(), v[-1] - v[0], places=12)
            self.assertEqual((base, full), (v[0], v[-1]))

    def test_shapley_si_els_grups_son_unitaris(self):
        rng = np.random.default_rng(1)
        v = rng.normal(size=16)
        phi, _, _ = I.owen([[0], [1], [2], [3]], lambda ms: v[np.array(ms)])
        shapley = np.zeros(4)
        for i in range(4):
            for s in range(16):
                if not s >> i & 1:
                    k = bin(s).count('1')
                    shapley[i] += math.factorial(k) * math.factorial(3 - k) / 24 * (v[s | 1 << i] - v[s])
        np.testing.assert_allclose(phi, shapley, atol=1e-12)

    def test_jugador_nul_es_pot_eliminar(self):
        # Treure un jugador nul no canvia la resta de valors (justifica la poda de variables sense canvi).
        rng = np.random.default_rng(2)
        w = rng.normal(size=16)  # joc de 4 jugadors; el jugador 4 (bit 16) és nul
        v = np.r_[w, w]
        amb, _, _ = I.owen([[0, 4], [1], [2, 3]], lambda ms: v[np.array(ms)])
        sense, _, _ = I.owen([[0], [1], [2, 3]], lambda ms: w[np.array(ms)])
        np.testing.assert_allclose(amb[:4], sense, atol=1e-12)
        self.assertAlmostEqual(amb[4], 0, places=12)


class ParitatTest(unittest.TestCase):
    def test_caracteristiques_identiques_al_pipeline(self):
        rng = np.random.default_rng(42)
        for _ in range(300):
            case = cas_aleatori(rng)
            oficial = visit_features(case)[BASE].to_numpy(float)[0]
            propi = I._caracteristiques(*I._intern(case), {}, BASE)
            np.testing.assert_array_equal(oficial, propi)

    def test_hibrids_longitudinals_son_historials_valids(self):
        # Cada coalició és un cas acceptat pel contracte i processat igual que pel pipeline oficial.
        rng = np.random.default_rng(7)
        for _ in range(15):
            case = cas_aleatori(rng, n=int(rng.integers(2, 5)))
            prev = {**case, 'visits': case['visits'][:-1]}
            joc = I._Joc(I._intern(case), I._intern(prev), 'longitudinal')
            full = (1 << len(joc.jugadors)) - 1
            for mask in sorted({0, full, *rng.integers(0, full + 1, 20).tolist()}):
                h = joc.hibrid(mask)
                self.assertLessEqual(h[0][-1], case['visits'][-1]['day'])
                oficial = visit_features(a_cas(case, *h))[BASE].to_numpy(float)[0]
                np.testing.assert_array_equal(oficial, I._caracteristiques(*h, {}, BASE))
            np.testing.assert_array_equal(I._caracteristiques(*joc.hibrid(0), {}, BASE),
                                          visit_features(prev)[BASE].to_numpy(float)[0])
            np.testing.assert_array_equal(I._caracteristiques(*joc.hibrid(full), {}, BASE),
                                          visit_features(case)[BASE].to_numpy(float)[0])


@unittest.skipUnless(MODEL, 'model local')
class ExplicacioTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(Path('examples/visit.json').read_text())

    def blocs(self, r):
        for t in ('joint_nec', 'joint_proc'):
            if r[t]['status'] == 'ok':
                for mode in ('transversal', 'longitudinal'):
                    if 'grups' in r[t].get(mode, {}):
                        yield t, mode, r[t][mode]

    def test_fidelitat_i_additivitat(self):
        r = I.explicar(self.case)
        p = predict(self.case)
        prev = predict({**self.case, 'visits': self.case['visits'][:1]})
        for t, mode, b in self.blocs(r):
            self.assertEqual(r[t]['actual'], p[t]['clinical'])
            for h in ('3', '6', '12'):
                for o in I.DESENLLACOS:
                    total = sum(g['contribucio'][h][o] for g in b['grups'])
                    inici = b['linia_base'][h][o]
                    self.assertAlmostEqual(inici + total, p[t]['clinical'][h][o], places=5)
                    if mode == 'longitudinal':
                        self.assertAlmostEqual(inici, prev[t]['clinical'][h][o], places=5)
                    # Els grups sumen les seves variables.
                    for g in b['grups']:
                        suma = sum(x['contribucio'][h][o] for x in b['variables'] if x['grup'] == g['id'])
                        self.assertAlmostEqual(suma, g['contribucio'][h][o], places=5)
                # Les quatre categories sumen 1: les contribucions de cada factor sumen 0.
                for g in b['grups']:
                    self.assertAlmostEqual(sum(g['contribucio'][h].values()), 0, places=5)
            self.assertLess(max(r[t]['fidelitat'].values()), 1e-9)

    def test_variables_sense_canvi_contribueixen_zero(self):
        r = I.explicar(self.case)
        for t, mode, b in self.blocs(r):
            if mode == 'longitudinal':
                for x in b['variables']:
                    if x['sense_canvi']:
                        self.assertTrue(all(c == 0 for h in x['contribucio'].values() for c in h.values()))
                ids = {x['id'] for x in b['variables'] if x['sense_canvi']}
                self.assertTrue({'r2', 'pulse'} <= ids)  # no canvien a l'exemple

    def test_sense_informacio_futura(self):
        r = I.explicar(self.case)
        modificat = copy.deepcopy(self.case)
        modificat['visits'][-1].update(q3=4, weight_kg=90)
        r2 = I.explicar(modificat)
        for t in ('joint_nec', 'joint_proc'):
            # La predicció anterior no depèn de la visita actual.
            self.assertEqual(r[t]['anterior'], r2[t]['anterior'])
            self.assertEqual(r[t]['longitudinal']['linia_base'], r2[t]['longitudinal']['linia_base'])
        # Explicar la primera visita no veu la segona.
        primera = I.explicar({**self.case, 'visits': self.case['visits'][:1]})
        self.assertIsNone(primera['previous_day'])
        self.assertEqual(primera['joint_nec']['longitudinal']['status'], 'no_disponible')

    def test_dades_absents(self):
        case = copy.deepcopy(self.case)
        for v in case['visits']:
            for k in ('weight_kg', 'fvc_pct', 'fvc_l'):
                v.pop(k)
        r = I.explicar(case)
        self.assertEqual(r['joint_nec']['status'], 'missing_vc_pct')
        self.assertNotIn('transversal', r['joint_nec'])
        self.assertTrue({'vc', 'weight_kg', 'q4'} <= set(r['dades_absents']['variables']))
        variables = {x['id']: x for x in r['joint_proc']['transversal']['variables']}
        self.assertTrue(variables['weight_kg']['absent'] and variables['vc']['absent'])
        self.assertFalse(variables['q3']['absent'])
        self.assertLess(max(r['joint_proc']['fidelitat'].values()), 1e-9)

    def test_perfil_absent_i_valors_zero(self):
        cas = copy.deepcopy(self.case)
        cas.pop('sex', None)
        cas.update(bulbar_onset=None, onset_day=None)
        for absents in ({'sex', 'bulbar_onset', 'onset_day'}, set()):
            r = I.explicar(cas)
            resum = set(r['dades_absents']['variables'])
            self.assertEqual(resum.intersection(I.PERFIL), absents)
            for objectiu in ('joint_nec', 'joint_proc'):
                variables = r[objectiu]['transversal']['variables']
                for x in variables:
                    if x['id'] in I.PERFIL:
                        self.assertEqual(x['absent'], x['id'] in absents)
                        self.assertEqual(x['absent'], x['valor'] is None)
            cas.update(sex='Female', bulbar_onset=False, onset_day=0)

    def test_estats_sense_prediccio(self):
        case = copy.deepcopy(self.case)
        case['visits'][-1]['tube'] = True
        r = I.explicar(case)
        self.assertEqual(r['joint_proc']['status'], 'already_observed')
        self.assertEqual(set(r['joint_proc']), {'status', 'motiu'})

    def test_estabilitat_davant_perturbacions(self):
        # |φ'_i − φ_i| ≤ 2·max_S |v'(S) − v(S)|: les explicacions són tan estables com el model.
        model, feats = I._load('clinical')['models']['joint_proc']['states'], I._load('clinical')['features']
        pert = copy.deepcopy(self.case)
        pert['visits'][-1].update(weight_kg=64.2, fvc_pct=74.5)
        jocs = [I._Joc(I._intern(c), I._intern({**c, 'visits': c['visits'][:-1]}), 'longitudinal')
                for c in (self.case, pert)]
        self.assertEqual(jocs[0].jugadors, jocs[1].jugadors)
        grups = [[jocs[0].jugadors.index(j) for j in vs if j in jocs[0].jugadors] for _, vs in I.GRUPS.values()]
        grups = [g for g in grups if g]
        resultats = []
        for joc in jocs:
            memo = {}
            valors = {}

            def valor(ms, joc=joc, memo=memo, valors=valors):
                x = np.array([I._caracteristiques(*joc.hibrid(m), memo, feats) for m in ms])
                out = I._cif(model, x, feats)
                valors.update(zip(ms, out))
                return out
            resultats.append((I.owen(grups, valor)[0], valors))
        (phi0, v0), (phi1, v1) = resultats
        cota = 2 * max(np.abs(v0[m] - v1[m]).max() for m in v0)
        self.assertLessEqual(np.abs(phi0 - phi1).max(), cota + 1e-12)

    def test_coherencia_entre_visites(self):
        rng = np.random.default_rng(3)
        case = cas_aleatori(rng, n=4, absents=0)
        for v in case['visits']:
            v.update(q3=4, fvc_pct=80.0)
        canvis, inici = 0, None
        for n in range(2, 5):
            r = I.explicar({**case, 'visits': case['visits'][:n]})['joint_proc']
            b = r['longitudinal']
            inici = inici if inici is not None else b['linia_base']['12']['nutrition_first']
            canvis += sum(g['contribucio']['12']['nutrition_first'] for g in b['grups'])
        final = r['actual']['12']['nutrition_first']
        self.assertAlmostEqual(inici + canvis, final, places=5)  # telescòpica

    def test_determinisme_json_i_textos(self):
        a, b = I.explicar(self.case), I.explicar(self.case)
        a.pop('temps_ms'), b.pop('temps_ms')
        self.assertEqual(json.dumps(a, allow_nan=False), json.dumps(b, allow_nan=False))
        textos = json.dumps([x['text'] for _, _, x in self.blocs(a)], ensure_ascii=False).lower()
        for prohibit in ('recoman', 'hauria', 'caldria', 'provoca', 'causa '):
            self.assertNotIn(prohibit, textos)

    def test_temps_per_pacient(self):
        inici = time.perf_counter()
        I.explicar(self.case)
        self.assertLess(time.perf_counter() - inici, 10)

    def test_no_altera_la_inferencia(self):
        esperat = predict(self.case)  # el paquet actiu (53 o 45 variables) depèn de cada màquina
        I.explicar(self.case)
        self.assertEqual(predict(self.case), esperat)


if __name__ == '__main__':
    unittest.main()
