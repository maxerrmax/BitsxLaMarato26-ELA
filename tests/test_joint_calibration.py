import unittest

import numpy as np
import pandas as pd

from experiments.joint_calibration import combine, hazards
from experiments.exp4_joint import add_history


class TestJointCalibration(unittest.TestCase):
    def test_round_trip_and_separate_validation(self):
        monthly = np.array([.94, .03, .02, .01])
        cif = np.zeros((100, 12, 4))
        cif[:, :, 1:] = (1 - monthly[0]**np.arange(1, 13))[:, None] * monthly[1:] / .06
        np.testing.assert_allclose(hazards(cif), np.broadcast_to(monthly, cif.shape))
        cal = pd.DataFrame({'T': [2.3]*80, 'causa': [0, 1, 2, 3]*20})
        second = cif * .7
        output, weights = combine(cal, {'xgb': cif, 'other': second})
        self.assertEqual(output.shape, (20, 12, 4))
        self.assertTrue((np.diff(output, axis=1) >= 0).all())
        self.assertTrue((output.sum(axis=2) <= 1).all())
        self.assertAlmostEqual(weights.sum(), 1)
        second[80:] *= .1
        _, updated = combine(cal, {'xgb': cif, 'other': second})
        np.testing.assert_allclose(updated, weights)

    def test_history_does_not_use_later_visits_or_other_patients(self):
        frame = pd.DataFrame({'subject_id': [1, 1, 1, 2], 'L': [0, 62, 130, 0]})
        for col in ['Q1_Speech', 'Q2_Salivation', 'Q3_Swallowing', 'disp',
                    'R_2_Orthopnea', 'bulbar3', 'vc_pct', 'pes_canvi_pct']:
            frame[col] = [4, 3, 0, 3]
        full, extra = add_history(frame)
        early, _ = add_history(frame.iloc[:2])
        pd.testing.assert_frame_equal(full.loc[:1, extra], early[extra])
        self.assertTrue(full.loc[[0, 3], extra].isna().all().all())


if __name__ == '__main__':
    unittest.main()
