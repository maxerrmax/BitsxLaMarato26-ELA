import json
import unittest
from pathlib import Path
import numpy as np
from src.inference import MODELS, predict, predict_voice, visit_features


class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(Path('examples/visit.json').read_text())

    def test_visit(self):
        self.case['visits'][1]['day'] = 35
        row = visit_features(self.case)
        self.assertEqual(len(row),1)
        self.assertEqual(row.L.iloc[0],35)
        self.assertEqual(row.bulbar3.iloc[0], 9)
        self.assertAlmostEqual(row.pend_bulbar.iloc[0], -3*30.44/35)
        self.assertFalse({'causa','T'} & set(row.columns))

    def test_bad_input(self):
        for key, value in [('day',0),('q3',5),('fold',2),('tube',None),('weight_kg',np.nan)]:
            v = self.case['visits'][1]
            original = v.copy()
            v[key] = value
            with self.assertRaises(ValueError):
                visit_features(self.case)
            self.case['visits'][1] = original
        with self.assertRaises(ValueError):
            predict_voice({})

    @unittest.skipUnless((MODELS/'clinical.joblib').exists(),'model local')
    def test_competing_events(self):
        result = predict(self.case)
        for t in ['joint_proc','joint_nec']:
            probs = list(result[t]['clinical'].values())
            self.assertTrue(all(abs(sum(v.values())-1)<1e-8 for v in probs))
            for key in ('nutrition_first','respiration_first','death_first'):
                self.assertTrue(all(np.diff([v[key] for v in probs])>=0))
        self.case['visits'][0]['q3'] = 2
        self.assertEqual(predict(self.case)['joint_nec']['status'],'already_observed')
        self.case['visits'][0]['tube'] = True
        self.assertEqual(predict(self.case)['joint_proc']['status'],'already_observed')

    @unittest.skipUnless((MODELS/'clinical.joblib').exists(),'model local')
    def test_unknown_vc(self):
        for v in self.case['visits']:
            del v['fvc_pct']
        self.assertEqual(predict(self.case)['joint_nec']['status'],'missing_vc_pct')
