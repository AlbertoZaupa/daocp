"""Compare the single-OCP examples with trajectories from solver commit 02edba0."""

from pathlib import Path
import unittest

import daocp
import numpy as np

from examples.python import atlas, chom, di, di_slacks, quadruped


class ExampleRegressionTests(unittest.TestCase):
    def check_solution(self, example, **kwargs):
        solver = daocp.OCPsolver(A=example.A, B=example.B, R=example.R,
                                 lbu=example.lbu, ubu=example.ubu, N=example.N,
                                 **kwargs)
        result = solver.solve()
        reference = Path(__file__).parent / "reference" / (Path(example.__file__).stem + ".npz")
        with np.load(reference) as expected:
            self.assertEqual(result.info.status, expected["status"].item())
            for field in ("x", "u"):
                actual = getattr(result, field)
                self.assertEqual(actual.shape, expected[field].shape)
                np.testing.assert_allclose(actual, expected[field], rtol=1e-7,
                                           atol=1e-7, equal_nan=False, err_msg=field)

    def test_di(self):
        self.check_solution(di, Q=di.Ql, x0=di.x0, lbx=di.lbx, ubx=di.ubx,
                            max_iter=di.max_iter, greedy=False)

    def test_di_slacks(self):
        self.check_solution(di_slacks, Q=di_slacks.Q, x0=di_slacks.x0,
                            lbx=di_slacks.lbx, ubx=di_slacks.ubx,
                            Zbx=di_slacks.Zbx, zbx=di_slacks.zbx)

    def test_chom(self):
        self.check_solution(chom, Q=chom.Q, x0=chom.x0, lbx=chom.lbx, ubx=chom.ubx)

    def test_atlas(self):
        self.check_solution(atlas, Q=atlas.Ql, x0=atlas.dx0, greedy=False)

    def test_quadruped(self):
        # The wrapper takes Cu at stage zero and [Cu, Cx] thereafter.
        # The terminal Cu block from the example already has zero columns.
        C = [quadruped.C[0][0], *(np.hstack(blocks) for blocks in quadruped.C[1:])]
        self.check_solution(quadruped, Q=quadruped.Ql, x0=quadruped.dx0, C=C,
                            c_l=quadruped.c_l, c_u=quadruped.c_u, greedy=True)
