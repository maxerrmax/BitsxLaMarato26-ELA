import unittest
import pandas as pd
import numpy as np
from experiments.exp6_neural import history
from experiments.exp6_states import propagate


class Experiment6Test(unittest.TestCase):
    def test_history_is_past_only_and_patient_specific(self):
        d = pd.DataFrame({'subject_id':[1,1,1,2,2]})
        np.testing.assert_array_equal(history(d,3), [[5,5,0],[5,0,1],[0,1,2],[5,5,3],[5,3,4]])

    def test_known_paths(self):
        h = np.zeros((3,3,12,4))
        h[:,:,:,0] = 1
        h[0,0,0] = [0,1,0,0]
        h[1,0,3] = [0,0,1,0]
        h[0,1,0] = [0,0,0,1]
        h[0,2,1] = [0,0,1,0]
        h[2,2,6] = [0,1,0,0]
        first, both, gap = propagate(h)
        np.testing.assert_array_equal(first[:,-1,1:],[[1,0,0],[0,0,1],[0,1,0]])
        np.testing.assert_array_equal(both[:,-1],[1,0,1])
        np.testing.assert_array_equal(gap,[3,0,5])
