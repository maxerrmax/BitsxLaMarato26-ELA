import unittest
import numpy as np
from src.state_inference import propagate


class StatesCoherence(unittest.TestCase):
    def test_both_never_exceeds_first_events(self):
        rng = np.random.default_rng(0)
        for _ in range(200):
            n = 50
            h = rng.dirichlet([20, 1, 1, .5], size=(3, n, 12))   # hazards per estat, pacient i mes
            h[1, :, :, 1] = 0; h[2, :, :, 2] = 0                 # no es repeteix el primer esdeveniment
            h /= h.sum(axis=-1, keepdims=True)
            first, both, _ = propagate(h)
            self.assertTrue((both[:, -1] <= first[:, -1, 1] + first[:, -1, 2] + 1e-9).all())
            self.assertTrue((np.diff(first, axis=1) >= -1e-12).all())

    def test_any_order_marginals(self):
        # P(nutrició en qualsevol ordre) + P(respiració en qualsevol ordre) = P(alguna primera) + P(tots dos);
        # cada marginal està entre "primer" i "primer + tots dos", i creix amb el temps.
        rng = np.random.default_rng(1)
        for _ in range(100):
            h = rng.dirichlet([20, 1, 1, .5], size=(3, 40, 12))
            h[1, :, :, 1] = 0; h[2, :, :, 2] = 0
            h /= h.sum(axis=-1, keepdims=True)
            first, both, gap, ever = propagate(h, ever=True)
            np.testing.assert_allclose(ever.sum(-1), first[:, :, 1] + first[:, :, 2] + both, atol=1e-12)
            for k in (0, 1):
                self.assertTrue((ever[:, :, k] >= first[:, :, k + 1] - 1e-12).all())
                self.assertTrue((ever[:, :, k] <= first[:, :, k + 1] + both + 1e-12).all())
            self.assertTrue((np.diff(ever, axis=1) >= -1e-12).all())
            np.testing.assert_allclose(propagate(h)[0], first)


if __name__ == '__main__':
    unittest.main()
