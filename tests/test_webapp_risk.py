import json
import unittest
from pathlib import Path

from src.inference import MODELS


class WebRiskTest(unittest.TestCase):
    def setUp(self):
        try:
            from webapp.server import predict
        except ImportError as exc:
            self.skipTest(str(exc))
        if not any((MODELS / f).exists() for f in ('clinical_form.joblib', 'clinical.joblib')):
            self.skipTest('Cal un paquet clínic local')
        self.endpoint = predict
        self.case = json.loads(Path('examples/visit.json').read_text())

    def predict(self, target):
        return self.endpoint({'case': self.case, 'target': target})

    def test_api_already_observed_in_history(self):
        self.case['visits'][0]['tube'] = True
        self.assertEqual(self.predict('joint_proc'), {'status': 'already_observed'})

    def test_api_missing_vc(self):
        for visit in self.case['visits']:
            visit.pop('fvc_pct', None)
            visit.pop('svc_pct', None)
        self.assertEqual(self.predict('joint_nec'), {'status': 'missing_vc_pct'})

    def test_api_matches_cli_and_aggregates_same_day_vc(self):
        from src.inference import predict
        self.case['visits'][0].update(svc_pct=48, fvc_pct=72)
        api = self.predict('joint_nec')
        self.assertEqual(api['status'], 'ok')
        self.assertAlmostEqual(api['cif'][6][0], predict(self.case)['joint_nec']['clinical']['6']['nutrition_first'])
        self.assertLessEqual(api['both'], sum(api['cif'][12][:2]))


class WebExplainTest(unittest.TestCase):
    def test_explain_is_additive_and_matches_the_app(self):
        try:
            from webapp.server import explain, predict
        except ImportError as exc:
            self.skipTest(str(exc))
        if not any((MODELS / f).exists() for f in ('clinical_form.joblib', 'clinical.joblib')):
            self.skipTest('Cal un paquet clínic local')
        case = json.loads(Path('examples/visit.json').read_text())
        for target in ('joint_proc', 'joint_nec'):
            e, p = explain({'case': case, 'target': target}), predict({'case': case, 'target': target})
            self.assertEqual(e['status'], 'ok')
            for k in (0, 1):
                self.assertAlmostEqual(e['actual']['12'][k], p['cif'][12][k], places=9)
                for mode in ('transversal', 'longitudinal'):
                    b = e[mode]
                    total = b['base']['12'][k] + sum(g['c']['12'][k] for g in b['groups'])
                    self.assertAlmostEqual(total, e['actual']['12'][k], places=5)
