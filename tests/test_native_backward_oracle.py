"""CPU checks for finite-difference convergence and strict gradient comparison."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_native_backward import Parameter, compare_probe, finite_difference


class CubicObjective:
    def __init__(self, values):
        self.values = values

    def loss(self):
        return float(np.sum(self.values ** 3 / 3))


class NativeBackwardOracleTests(unittest.TestCase):
    def test_central_difference_and_restoration(self):
        values = np.array([[0.125, -0.5], [0.25, 0.75]], dtype=np.float64)
        original = values.copy()
        parameter = Parameter("cubic", values, values ** 2, "test")
        direction = np.array([[1, -1], [1, 1]], dtype=np.float64)
        model = CubicObjective(values)
        result = compare_probe(model, parameter, direction, "direction", 1e-5)
        self.assertAlmostEqual(result["reference"], float(np.sum(original ** 2 * direction)), places=10)
        np.testing.assert_array_equal(values, original)

    def test_wrong_scale_is_rejected(self):
        values = np.array([0.5, 0.25])
        parameter = Parameter("wrong_mean", values, 32 * values ** 2, "test")
        with self.assertRaisesRegex(AssertionError, "gradient mismatch"):
            compare_probe(CubicObjective(values), parameter, np.ones_like(values), "scale", 0.01)

    def test_small_wrong_sign_is_rejected(self):
        # A broad absolute tolerance would silently accept this error.
        values = np.array([1e-3])
        parameter = Parameter("sign", values, -(values ** 2), "test")
        with self.assertRaisesRegex(AssertionError, "gradient sign mismatch"):
            compare_probe(CubicObjective(values), parameter, np.ones_like(values), "sign", 0.01)

    def test_zero_native_gradient_does_not_disable_reference_probe(self):
        values = np.array([0.5, -0.25])
        parameter = Parameter("missing_chain", values, np.zeros_like(values), "test")
        with self.assertRaisesRegex(AssertionError, "gradient sign mismatch"):
            compare_probe(CubicObjective(values), parameter, np.ones_like(values), "dense", 0.01)

    def test_values_restored_if_forward_fails(self):
        values = np.array([0.25])
        parameter = Parameter("failure", values, values.copy(), "test")

        class Failure:
            def loss(self):
                raise ValueError("test forward failure")

        with self.assertRaisesRegex(ValueError, "forward failure"):
            finite_difference(Failure(), parameter, np.ones_like(values), 1e-4)
        np.testing.assert_array_equal(values, [0.25])


if __name__ == "__main__":
    unittest.main()
