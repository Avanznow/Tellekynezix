"""Tests for the GaussianNB parameters set from the AI tab (issue #10). Author: Usama Hashmi"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "predictions_local"))
from gnb_params import default_gnb_params, format_priors, parse_priors, parse_var_smoothing  # noqa: E402


class VarSmoothingTests(unittest.TestCase):
    def test_default(self):
        self.assertEqual(default_gnb_params(), {"var_smoothing": 1e-9, "priors": None})

    def test_accepts_range_and_edges(self):
        for v in ("1e-12", "1e-9", "0.001", "1e-1", 1e-8):
            self.assertEqual(parse_var_smoothing(v), float(v))

    def test_rejects_out_of_range_and_text(self):
        for v in ("1e-13", "0.2", "0", "-1e-9", "abc", "", None):
            with self.assertRaises(ValueError):
                parse_var_smoothing(v)


class PriorsTests(unittest.TestCase):
    def test_empty_means_none(self):
        for t in ("", "  ", "None", "none", None):
            self.assertIsNone(parse_priors(t))

    def test_valid_priors(self):
        self.assertEqual(parse_priors("0.2, 0.2, 0.1, 0.1, 0.2, 0.2"), [0.2, 0.2, 0.1, 0.1, 0.2, 0.2])
        self.assertEqual(parse_priors("0.5;0.5"), [0.5, 0.5])

    def test_invalid_priors(self):
        for t in ("0.5, 0.6", "1", "-0.5, 1.5", "a, b", "0.3, x"):
            with self.assertRaises(ValueError):
                parse_priors(t)

    def test_format(self):
        self.assertEqual(format_priors(None), "None")
        self.assertEqual(format_priors([0.25, 0.75]), "0.25, 0.75")


if __name__ == "__main__":
    unittest.main()
