import unittest

import numpy as np
from sklearn.metrics import roc_auc_score

from experiments.exp5_bulbar import BASE
from experiments.exp5_intervals import auc_samples


class TestBulbar(unittest.TestCase):
    def test_trial_features_excluded(self):
        self.assertTrue(set(BASE).isdisjoint({'mesos_estudi', 'n_visites', 'branca_activa'}))

    def test_weighted_ties(self):
        x = np.array([.1, .1, .4, .7, .7, .9])
        y = np.array([1, 0, 1, 1, 0, 0], bool)
        w = np.array([[1]*6, [1, 1, 0, 1, 3, 2], [2, 1, 1, 1, 2, 1]])
        expected = [roc_auc_score(y, x, sample_weight=v) for v in w]
        np.testing.assert_allclose(auc_samples(y, x, w), expected)
