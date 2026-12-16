#!/usr/bin/env python3
"""Tests for cancellation-free shell-operator residual verification (#208)."""
import cmath
import math
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "oracles"))
from check_projector_operator_residual import (  # noqa: E402
    shell_operator_residual,
    verify_same_shell_operator,
)


class ProjectorOperatorResidualTest(unittest.TestCase):
    def test_scaling_negative_control_prevents_cancellation_false_pass(self):
        # Naive Tr((P^H P)^2) + Tr((Q^H Q)^2) - 2||P^H Q||_F^2 cancels to 0.0 in binary64.
        p = [[1.0]]
        q = [[1.0 + 1e-10]]
        naive = (1.0**4) + ((1.0 + 1e-10) ** 4) - 2.0 * ((1.0 + 1e-10) ** 2)
        self.assertEqual(naive, 0.0)

        res = verify_same_shell_operator(p, q, rel_tol=1e-10)
        self.assertFalse(res["passed"])
        self.assertAlmostEqual(res["abs_frobenius"], 2.000000165480742e-10, delta=1e-18)
        self.assertGreater(res["rel_frobenius"], 1e-10)

    def test_within_shell_unitary_invariance_and_rotated_scaling_negative_control(self):
        p = [
            [0.6 + 0.1j, -0.2 + 0.3j],
            [0.3 - 0.4j, 0.5 + 0.1j],
            [-0.1 + 0.2j, 0.4 - 0.5j],
            [0.4 + 0.3j, 0.1 + 0.2j],
        ]
        theta = 0.73
        phase = cmath.exp(0.41j)
        u = [
            [math.cos(theta) * phase, -math.sin(theta) * phase],
            [math.sin(theta) * phase.conjugate(), math.cos(theta) * phase.conjugate()],
        ]
        q_rot = [
            [sum(p[r][k] * u[k][c] for k in range(2)) for c in range(2)]
            for r in range(len(p))
        ]
        res_rot = verify_same_shell_operator(p, q_rot, rel_tol=1e-10)
        self.assertTrue(res_rot["passed"])
        self.assertLess(res_rot["rel_frobenius"], 1e-14)

        # Simultaneous unitary rotation + 1e-10 scaling must still FAIL the 1e-10 gate.
        q_rot_scaled = [[(1.0 + 1e-10) * v for v in row] for row in q_rot]
        res_scaled = verify_same_shell_operator(p, q_rot_scaled, rel_tol=1e-10)
        self.assertFalse(res_scaled["passed"])
        self.assertAlmostEqual(res_scaled["rel_frobenius"], 2e-10, delta=1e-14)

    def test_multidim_scaling_negative_control_fails_1e10_gate(self):
        p = [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
        q = [[1.0 + 1e-10, 0.0], [0.0, 1.0 + 1e-10], [0.0, 0.0]]
        abs_err, rel_err = shell_operator_residual(p, q)
        self.assertGreater(rel_err, 1e-10)
        self.assertAlmostEqual(abs_err, math.sqrt(2.0) * 2.000000165480742e-10, delta=1e-18)


if __name__ == "__main__":
    unittest.main()
