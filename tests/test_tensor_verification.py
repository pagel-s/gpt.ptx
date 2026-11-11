"""Exercise failure cases that can otherwise make a numerical gate pass falsely."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


class TensorVerificationTests(unittest.TestCase):
    def compare(self, left, right, *, extra=b"", threshold="0.0001"):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.bin", Path(directory) / "b.bin"
            a.write_bytes(np.asarray(left, dtype=np.float32).tobytes())
            b.write_bytes(np.asarray(right, dtype=np.float32).tobytes() + extra)
            return subprocess.run(
                [sys.executable, "tools/diff_tensors.py", str(a), str(b), threshold],
                capture_output=True,
            ).returncode

    def test_nans_fail_even_when_matching(self):
        self.assertNotEqual(self.compare([float("nan")], [float("nan")]), 0)
        self.assertNotEqual(self.compare([1], [float("nan")]), 0)

    def test_infinity_masks_require_matching_signs(self):
        self.assertEqual(self.compare([-float("inf"), 1], [-float("inf"), 1]), 0)
        self.assertNotEqual(self.compare([float("inf")], [-float("inf")]), 0)
        self.assertNotEqual(self.compare([float("inf")], [1]), 0)

    def test_empty_partial_and_bad_threshold_fail(self):
        self.assertNotEqual(self.compare([], []), 0)
        self.assertNotEqual(self.compare([1], [1], extra=b"x"), 0)
        self.assertNotEqual(self.compare([1], [2], threshold="nan"), 0)


if __name__ == "__main__":
    unittest.main()
