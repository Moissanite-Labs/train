"""Independent differential and integration checks for the W3 experiment."""
import importlib.util
import io
import json
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NAME = 'w3_under_test'
SPEC = importlib.util.spec_from_file_location(NAME, ROOT / 'w3_micro_braid.py')
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[NAME] = MOD
SPEC.loader.exec_module(MOD)
t = MOD.torch


class BraidTests(unittest.TestCase):
    def test_dense_autograd_reference(self):
        gen = t.Generator().manual_seed(405)
        q, k, v = [t.randn(shape, generator=gen, dtype=t.float64).requires_grad_()
                   for shape in ((2, 3), (5, 3), (5, 2))]
        uq, uk, uv = [t.rand(x.shape, generator=gen, dtype=t.float64) for x in (q, k, v)]
        y = ((q @ k.T) / 3**0.5).softmax(-1) @ v
        _, predicted = MOD.attention(q, k, v, uq, uk, uv, True)
        for i in range(2):
            for d in range(2):
                grads = t.autograd.grad(y[i, d], (q, k, v), retain_graph=True)
                dense = sum((g.square() * u).sum() for g, u in zip(grads, (uq, uk, uv)))
                self.assertAlmostEqual(predicted[i, d].item(), dense.item(), places=13)

    def test_constant_values(self):
        q = t.ones((2, 2), dtype=t.float64)
        k = t.eye(2, dtype=t.float64)
        v = t.full((2, 1), 37.0, dtype=t.float64)
        args = (q, k, v, q, t.ones_like(k), t.zeros_like(v))
        self.assertTrue(t.equal(MOD.attention(*args, True)[1], t.zeros_like(v)))
        self.assertTrue(bool((MOD.attention(*args, False)[1] > 0).all()))

    def test_topology_on_rectangular_grid(self):
        x = t.arange(24).reshape(1, 1, 4, 6)
        pad = MOD.sphere_pad_v2(x)[0, 0]
        for i in range(6):
            for j in range(8):
                row = min(max(i - 1, 0), 3)
                col = (j - 1 + (3 if i in (0, 5) else 0)) % 6
                self.assertEqual(pad[i, j].item(), x[0, 0, row, col].item())

    def test_spherical_band_masses(self):
        w = MOD.weatherbench_lat_weights(3)
        self.assertTrue(t.allclose(w, t.tensor([0.75, 1.5, 0.75], dtype=t.float64), atol=1e-14, rtol=0))

    def test_rejected_mutants(self):
        counts = MOD.negative_controls()
        self.assertEqual(counts, {'E_SHIFT': 1, 'E_TOPOLOGY': 1, 'E_PERSIST': 1, 'E_READ_NULL': 2,
                                  'E_QUADRATURE': 1, 'E_NEG_VAR': 3, 'E_NONFINITE': 3})
        self.assertEqual(sum(counts.values()), 12)

    def test_eq33_rational_witness(self):
        self.assertEqual(Fraction(MOD.exact_oracle()['constant_eq33']), Fraction(133722607, 694575))

    @t.no_grad()
    def test_variance_only_read_null(self):
        cur, target, solar, nuisance = MOD.trajectories(MOD.TEST[:1], True)[0]
        # With zero nuisance mean, strength changes only u_nuis = (0.015 * strength)**2.
        row = (cur, target, solar, t.zeros_like(nuisance))
        for hbri in (True, False):
            with self.subTest(hbri=hbri):
                model = MOD.Micro(ws=True, hbri=hbri)
                model.head[:, -1].fill_(1.)  # Expose attention variance at the forecast output.
                mean1, var1, _ = model(row, fixed=True, strength=1)
                mean2, var2, _ = model(row, fixed=True, strength=100)
                self.assertEqual((mean2 - mean1).abs().max().item(), 0.0)
                variance_drift = (var2 - var1).abs().max().item()
                if hbri:
                    self.assertEqual(variance_drift, 0.0)
                else:
                    self.assertGreater(variance_drift, 0.0)

    def test_help_without_site_packages(self):
        proc = subprocess.run([sys.executable, '-I', '-B', '-S', str(ROOT / 'w3_micro_braid.py'), '--help'],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, '')
        self.assertIn('--write-json', proc.stdout)

    def test_rational_rows_of_different_lengths(self):
        r = Fraction
        for n in (1, 2, 5, 8):
            a = [r(i+1, n*(n+1)//2) for i in range(n)]
            v = [r(i-3, 7) for i in range(n)]
            k = [r(i*i+1, 3) for i in range(n)]
            shift, constant, buggy = MOD.rational_row_certificate(
                a, v, k, r(2), r(1, 3), [r(2, 7)]*n, [r(1, 17)]*n, r(-10**15, 19))
            self.assertEqual((shift, constant), (r(0), r(0)))
            self.assertEqual(buggy > 0, n > 1)

    def test_interference_rejects_each_axis(self):
        metrics = dict(rmse=1., shift_10=0., shift_50=0., mean_ratio=1., max_rel_err=0.,
                       coverage_1sigma=0.68, coverage_2sigma=0.95, nll=0., nll_excess=0.,
                       null_mean_drift=0., null_variance_drift=0.)
        for axis, key in [('forecast', 'rmse'), ('shift', 'shift_50'), ('spread', 'max_rel_err'),
                          ('read_null', 'null_variance_drift')]:
            full = dict(metrics)
            full[key] += 0.125
            verdict = MOD.interference({'FULL_BRAID': full, 'alternative': metrics})
            self.assertFalse(verdict['matches_or_beats_all'])
            self.assertEqual([k for k, ok in verdict['axis_pass'].items() if not ok], [axis])

    def test_canonical_experiment(self):
        result = MOD.experiment()
        canon = json.loads(json.dumps(result, sort_keys=True, allow_nan=False))
        MOD.compare_cross_cpu(canon, json.loads((ROOT / 'w3_results.json').read_bytes()))
        self.assertEqual(len(result['arms']), 8)
        self.assertGreaterEqual(result['protocol']['mc_samples_per_probe'], 10000)
        self.assertEqual(result['arms']['FULL_BRAID']['null_mean_drift'], 0)
        self.assertEqual(result['arms']['FULL_BRAID']['null_variance_drift'], 0)
        self.assertLess(result['arms']['FULL_BRAID']['max_rel_err'], 0.08)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BraidTests)
    buf = io.StringIO()
    result = unittest.TextTestRunner(stream=buf, verbosity=1).run(suite)
    if not result.wasSuccessful():
        sys.stderr.write(buf.getvalue())
    print(f"{result.testsRun} tests; {len(result.failures)} failures; {len(result.errors)} errors")
    raise SystemExit(int(not result.wasSuccessful()))
