import logging
import unittest

from sklearn.metrics import make_scorer
from sklearn.model_selection import cross_val_score, RepeatedKFold

from pyldl.utils import make_ldl
from pyldl.metrics import kl_divergence, worst_kl_divergence

from pyldl.algorithms import *

import numpy as np
from pyldl.metrics import wasserstein_ld,wasserstein_1d,score



class Test(unittest.TestCase):

    def test(self):

        logging.getLogger().setLevel(logging.INFO)

        random_state = 42

        n_splits = 10
        n_repeats = 5

        methods = [SA_BFGS(), SA_IIS(), AA_KNN(), AA_BP(), PT_Bayes(), PT_SVM(),
                   LDSVR(), LALOT(), BD_LDL(), LDLF(), LDL_SCL(), LDL_LRR(), LDLSF(),
                   RG4LDL(), DF_LDL(), StructRF(), StructRF.StructTree(), LDLogitBoost()]

        X, D = make_ldl(random_state=random_state)
        worst_kl = worst_kl_divergence(D)
        logging.info(f'Worst case: {worst_kl}')
        for method in methods:
            results = cross_val_score(
                method, X, D, cv=RepeatedKFold(
                    n_splits=n_splits, n_repeats=n_repeats, random_state=random_state
                ), scoring=make_scorer(kl_divergence)
            )
            logging.info(
                f'{method.__class__.__name__} on the artificial dataset: {results.mean()}'
            )
            self.assertLess(results.mean(), worst_kl)



# NEW CONTRIBUTION
class TestWasserstein(unittest.TestCase):

    def test_wasserstein_ld_and_1d(self):
        D = np.array([
            [1.0,0.0,0.0],
            [0.0,1.0,0.0],
        ])

        D_pred = np.array([
            [0.0,1.0,0.0],
            [0.0,1.0,0.0],
        ])

        dist_1d = wasserstein_1d([0.0,1.0,2.0],[0.0,1.0,2.0],D[0],D_pred[0],p=1)
        per_sample = wasserstein_ld(D,D_pred,p=1,return_per_sample=True)
        mean_dist = wasserstein_ld(D,D_pred,p=1,return_per_sample=False)

        self.assertAlmostEqual(dist_1d,1.0)
        self.assertTrue(np.allclose(per_sample,[1.0,0.0]))
        self.assertAlmostEqual(mean_dist,0.5)

        scored = score(D,D_pred,metrics=["wasserstein_ld"])
        self.assertAlmostEqual(scored[0],0.5)

