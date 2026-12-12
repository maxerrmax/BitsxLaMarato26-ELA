"""Comprovacions del seguiment amb una puntuació de veu simulada."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from src.inference import MODELS, predict
from src.seguiment import seguiment


@unittest.skipUnless((MODELS / 'clinical.joblib').exists(), 'Cal el model clínic local')
class Seguiment(unittest.TestCase):
    def setUp(self):
        self.cas = json.loads(Path('examples/visit.json').read_text())
        self.visita = self.cas['visits'].pop()
        self.dia = self.visita.pop('day')

    @patch('src.seguiment.predict_voice')
    def test_veu_sola(self, veu):
        veu.return_value = {'current_q3_le_2_score': .99}
        r = seguiment(self.cas, self.dia, {})
        veu.assert_called_once_with({}, robust=True)
        self.assertEqual(r['previous'], predict(self.cas))
        self.assertIsNone(r['confirmed'])
        self.assertFalse(r['scenarios'])
        with self.assertRaises(ValueError):
            seguiment(self.cas, 0, {})

    @patch('src.seguiment.predict_voice')
    def test_escenaris_i_confirmacio(self, veu):
        original = copy.deepcopy(self.cas)
        q3 = self.visita.pop('q3')
        veu.return_value = {'current_q3_le_2_score': .01}
        r = seguiment(self.cas, self.dia, {}, visita=self.visita)
        self.assertIsNone(r['confirmed'])
        esc = r['scenarios']
        self.assertEqual(len(esc), 5)
        self.assertEqual(esc['2']['joint_nec']['status'], 'already_observed')
        self.assertEqual(esc['2']['joint_proc']['status'], 'ok')
        self.assertEqual(esc['1']['joint_proc']['status'], 'already_observed')
        veu.return_value = {'current_q3_le_2_score': .99}
        self.assertEqual(esc, seguiment(self.cas, self.dia, {}, visita=self.visita)['scenarios'])
        confirmat = seguiment(self.cas, self.dia, {}, visita=dict(self.visita, q3=q3))
        self.assertEqual(confirmat['confirmed'], esc[str(q3)])
        self.assertFalse(confirmat['scenarios'])
        self.assertEqual(self.cas, original)
        self.assertNotIn('q3', self.visita)
        with self.assertRaises(ValueError):
            seguiment(self.cas, self.dia, {}, visita={'tube': False})
