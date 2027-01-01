"""Independent component regressions for the W8 oracle; also runs under -I."""
from fractions import Fraction
import math
from pathlib import Path
import unittest

_sumprod = getattr(math, "sumprod", lambda u, v: sum(a * b for a, b in zip(u, v, strict=True)))


# Isolated Python deliberately leaves the script directory off sys.path.
source = Path(__file__).with_name("verify_w8_pr_wwhite.py")
api = {"__file__": str(source), "__name__": "w8_oracle_under_test"}
exec(compile(source.read_bytes(), source.name, "exec"), api)


class ExactTests(unittest.TestCase):
    def test_pr_endpoints(self):
        self.assertEqual(api["pr"]([0, 5, 0]), 1)
        self.assertEqual(api["pr"]([Fraction(2, 7)] * 17), 17)
        self.assertEqual(api["pr"]([1, 2]), Fraction(9, 5))

    def test_invalid_spectra(self):
        for s in ([], [0, 0], [2, -1]):
            with self.subTest(s=s), self.assertRaises(ValueError):
                api["pr"](s)

    def test_requested_five_spike_counterexample(self):
        value, upper = api["spike"](64, 5, 40)
        self.assertEqual(value, Fraction(67081, 8059))
        self.assertGreater(value, 6)
        self.assertLess(value, upper)
        self.assertLess(api["spike"](64, 5, 150)[0], 6)

    def test_transverse_collapse(self):
        p, upper = api["spike"](64, 3, 6000)
        self.assertTrue(Fraction(302, 100) < p < Fraction(3021, 1000))
        self.assertLessEqual(p, upper)

    def test_margin_recovery(self):
        stages = api["exact"]()["obstruction"]
        self.assertEqual(stages["iso"], stages["white"])
        self.assertEqual(stages["spike"]["cos2_margin"], "-9699/1053026")
        self.assertEqual(stages["white"]["cos2_margin"], "54/85")
        self.assertEqual(stages["spike"]["integer_margin"], "-1/2")
        self.assertEqual(stages["white"]["integer_margin"], "3/25")

    def test_krein_preimages(self):
        forms = api["krein"]()["congruences"]
        self.assertEqual(len(forms), 20)
        for form in forms:
            a, b, c, d = map(Fraction, form["W"])
            u, v = map(Fraction, form["preimage"])
            self.assertEqual((a*u+b*v, c*u+d*v), (1, 1))
            self.assertEqual(Fraction(form["det_form"]), -(a*d-b*c)**2)
            self.assertLess(Fraction(form["det_form"]), 0)


class NumericTests(unittest.TestCase):
    def test_rotated_eigensystem(self):
        a = [[2, 1, 0], [1, 2, 1], [0, 1, 2]]
        vals, cols = api["jacobi"](a)
        for actual, want in zip(sorted(vals), (2-math.sqrt(2), 2, 2+math.sqrt(2))):
            self.assertAlmostEqual(actual, want, places=10)
        for k, v in enumerate(zip(*cols)):
            self.assertAlmostEqual(_sumprod(v, v), 1., places=12)
            for i, row in enumerate(a):
                self.assertAlmostEqual(_sumprod(row, v), vals[k]*v[i], places=9)

    def test_pr_of_covariance_in_nonprincipal_basis(self):
        self.assertAlmostEqual(api["frob_pr"]([[2., 1.], [1., 2.]]), 1.6)

    def test_zca_composition(self):
        w = api["compute_zca_whitener"]([[5, 4], [4, 5]], reg=0.)
        for i, row in enumerate(((2/3, -1/3), (-1/3, 2/3))):
            for j, value in enumerate(row):
                self.assertAlmostEqual(w[i][j], value, places=12)

    def test_reject_indefinite_before_ridge(self):
        with self.assertRaises(ValueError):
            api["compute_zca_whitener"]([[1, 2], [2, 1]], reg=100.)

    def test_top_ten_excludes_truth_and_auroc_ties(self):
        m = api["metrics"]([[.5, .5] + [0.]*9 + [-1.]], [0])
        self.assertAlmostEqual(m["margin10"], .45)
        self.assertAlmostEqual(m["auroc"], 10.5/11)
        self.assertEqual(m["coactivation"], 0.)

    def test_bank_reversal(self):
        row = [1., .5, .5, .5]
        for avg, want in ((True, (3., 3.)), (False, (2, 4))):
            self.assertEqual((api["rank"](row, 1, avg), api["rank"](row[::-1], 2, avg)), want)

    def test_rank_deficient_calibration_prefix(self):
        n, matrices = next(api["calibration"](101, [1.]*64))
        self.assertEqual(n, 24)
        rank = sum(x > 1e-8 for m in matrices for x in api["jacobi"](m)[0])
        self.assertLessEqual(rank, n-1)
        self.assertGreater(rank, 0)

    def test_same_seed_sweep(self):
        r = api["benchmark"](101)
        self.assertTrue(all(r["gates"].values()), r["gates"])
        self.assertTrue(all(r["control_pass"]))
        self.assertEqual(set(r["sweep"]), {"24", "32", "48", "64", "128", "512"})


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ExactTests)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(NumericTests))
    result = unittest.TestResult()
    suite.run(result)
    for case, detail in result.failures + result.errors:
        print(case, detail)
    print(f"{result.testsRun} tests; {len(result.failures)} failures; {len(result.errors)} errors")
    raise SystemExit(int(not result.wasSuccessful()))
