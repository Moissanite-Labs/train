import importlib.util
import io
import sys
import unittest
from unittest import mock
from pathlib import Path

import numpy as np


MODULE_PATH = Path(__file__).with_name("w2_lora_surgery.py")
SPEC = importlib.util.spec_from_file_location("w2_lora_surgery", MODULE_PATH)
MOD = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)


class SurgeryPrimitiveTests(unittest.TestCase):
    def assert_error(self, code, func, *args, **kwargs):
        with self.assertRaises(ValueError) as ctx:
            func(*args, **kwargs)
        self.assertEqual(str(ctx.exception), code)

    def test_compact_matches_dense_svd_optimal_residual(self):
        rng = np.random.default_rng(20251205)
        left = rng.normal(size=(9, 6))
        right = rng.normal(size=(6, 8))
        keep = 3
        cl, cr = MOD.compact(left, right, keep)
        dense = left @ right
        u, sigma, vt = np.linalg.svd(dense, full_matrices=False)
        dense_keep = (u[:, :keep] * sigma[:keep]) @ vt[:keep]
        np.testing.assert_allclose(cl @ cr, dense_keep, atol=2e-11, rtol=2e-11)
        residual = np.linalg.norm(dense - cl @ cr)
        expected = float(np.sqrt(np.sum(sigma[keep:] ** 2)))
        self.assertAlmostEqual(residual, expected, places=11)

    def test_rank_one_anchored_recovers_protected_mode(self):
        left = np.diag([1.0, 3.0])
        right = np.eye(2)
        u = np.array([[1.0], [0.0]])
        cl, cr = MOD.compact(left, right, 1)
        np.testing.assert_allclose(cl @ cr, np.diag([0.0, 3.0]), atol=2e-12, rtol=0)
        bout, aout = MOD.anchored(left, right, u, u.copy(), 1, 1.0)
        np.testing.assert_allclose(bout @ aout, np.diag([1.0, 0.0]), atol=2e-11, rtol=0)

    def test_mixed_c_matches_dense_constrained_formula(self):
        rng = np.random.default_rng(91)
        nout = 5
        din = 4
        inner = 3
        rank = 3
        left = rng.normal(size=(nout, inner))
        right = rng.normal(size=(inner, din))
        u = np.zeros((din, 2))
        u[0, 0] = 1.0
        u[1, 1] = 1.0
        mix = rng.normal(size=(nout, 2))
        cmat = 0.7 * left[:, :2] @ np.array([[0.8, -0.4], [0.2, 0.9]]) + 0.4 * mix
        alpha = 1.5
        bout, aout = MOD.anchored(left, right, u, cmat, rank, alpha)
        got = (alpha / rank) * (bout @ aout)

        projector = u @ u.T
        null_projector = np.eye(din) - projector
        uc, sc, _vt = np.linalg.svd(cmat, full_matrices=False)
        tol = float(np.finfo(np.float64).eps) * max(cmat.shape) * sc[0]
        t = int(np.sum(sc > tol))
        hmat = uc[:, :t]
        fixed = hmat @ ((hmat.T @ cmat) @ u.T + (hmat.T @ left) @ (right @ null_projector))
        free_base = (np.eye(nout) - hmat @ hmat.T) @ left @ right @ null_projector
        uf, sf, vf = np.linalg.svd(free_base, full_matrices=False)
        keep = rank - t
        free = (uf[:, :keep] * sf[:keep]) @ vf[:keep]
        expected = fixed + free
        np.testing.assert_allclose(got, expected, atol=3e-10, rtol=3e-10)

    def test_c_rank_above_budget_fails_closed(self):
        left = np.eye(3)
        right = np.eye(3)
        u = np.eye(3)[:, :2]
        cmat = np.eye(3)[:, :2]
        self.assert_error("ERR_BUDGET", MOD.anchored, left, right, u, cmat, 1, 1.0)

    def test_zero_c_nulls_constraint_and_truncates_free_side(self):
        rng = np.random.default_rng(17)
        nout = 4
        din = 5
        left = rng.normal(size=(nout, 3))
        right = rng.normal(size=(3, din))
        u = np.zeros((din, 2))
        u[0, 0] = 1.0
        u[1, 1] = 1.0
        cmat = np.zeros((nout, 2))
        bout, aout = MOD.anchored(left, right, u, cmat, 2, 2.0)
        got = bout @ aout
        np.testing.assert_allclose(got @ u, cmat, atol=3e-10, rtol=0)
        null_projector = np.eye(din) - u @ u.T
        free_base = left @ right @ null_projector
        uf, sf, vf = np.linalg.svd(free_base, full_matrices=False)
        expected = (uf[:, :2] * sf[:2]) @ vf[:2]
        np.testing.assert_allclose(got, expected, atol=3e-10, rtol=3e-10)

    def test_rank_equal_constraint_rank_retains_aligned_free_part(self):
        rng = np.random.default_rng(23)
        left = rng.normal(size=(4, 3))
        right = rng.normal(size=(3, 4))
        u = np.zeros((4, 1))
        u[0, 0] = 1.0
        cmat = left[:, [0]].copy()
        bout, aout = MOD.anchored(left, right, u, cmat, 1, 1.0)
        got = bout @ aout
        uc, _sc, _vt = np.linalg.svd(cmat, full_matrices=False)
        hmat = uc[:, :1]
        null_projector = np.eye(4) - u @ u.T
        expected_free = hmat @ (hmat.T @ left) @ right @ null_projector
        self.assertGreater(np.linalg.norm(expected_free), 1e-3)
        np.testing.assert_allclose(got @ null_projector, expected_free, atol=3e-10, rtol=3e-10)

    def test_two_sided_shared_input_preserves_readout_and_allows_drift(self):
        rank = 2
        alpha = 2.0
        bu = np.zeros((2, rank))
        bu[0, 0] = 1.0
        au = np.zeros((rank, 2))
        au[0, 0] = 1.0
        bs = np.zeros((2, rank))
        bs[1, 0] = 1.0
        asg = np.zeros((rank, 2))
        asg[0, 0] = 1.0
        asg[0, 1] = 1.0
        u = np.array([[1.0], [0.0]])
        v = np.array([[1.0], [0.0]])
        bout, aout = MOD.surgery(bu, au, bs, asg, u, rank, alpha, V=v)
        got = bout @ aout
        np.testing.assert_allclose(got, np.array([[1.0, 0.0], [1.0, 1.0]]), atol=3e-10, rtol=3e-10)
        np.testing.assert_allclose(v.T @ got, np.array([[1.0, 0.0]]), atol=3e-10, rtol=3e-10)
        drift = np.linalg.norm(np.array([[0.0, 1.0]]) @ got)
        self.assertAlmostEqual(float(drift), float(np.sqrt(2.0)), places=10)

    def test_module_dicts_and_negative_controls(self):
        muse_shapes = MOD.module_shapes("muse")
        self.assertEqual(len(muse_shapes), 21)
        self.assertIn("language_model.layers.0.self_attn.original_attention.q_proj", muse_shapes)
        self.assertIn("language_model.layers.2.self_attn.original_attention.q_proj", muse_shapes)
        self.assertIn("language_model.layers.1.self_attn.q_proj", muse_shapes)
        self.assertNotIn("language_model.layers.1.self_attn.original_attention.q_proj", muse_shapes)
        adapters = {}
        for name, dims in muse_shapes.items():
            adapters[name] = (np.zeros((dims[0], 32)), np.zeros((32, dims[1])))
        validated = MOD.validate_dict("muse", adapters)
        self.assertEqual(list(validated), list(muse_shapes))

        missing = dict(adapters)
        missing.pop(next(iter(muse_shapes)))
        self.assert_error("ERR_KEYS", MOD.validate_dict, "muse", missing)
        extra = dict(adapters)
        extra["wrong.path"] = extra[next(iter(muse_shapes))]
        self.assert_error("ERR_KEYS", MOD.validate_dict, "muse", extra)
        corrupt = dict(adapters)
        first = next(iter(muse_shapes))
        dims = muse_shapes[first]
        corrupt[first] = (np.zeros((dims[0], 31)), np.zeros((32, dims[1])))
        self.assert_error("ERR_SHAPE", MOD.validate_dict, "muse", corrupt)
        self.assert_error("ERR_KEYS", MOD.module_shapes, "unknown")

        self.assert_error("ERR_BASIS", MOD.basis, np.array([[1.0, 0.0], [0.0, 2.0]]), 2)
        self.assert_error("ERR_FINITE", MOD.basis, np.array([[np.nan]]), 1)
        z_b = np.zeros((2, 1))
        z_a = np.zeros((1, 2))
        self.assert_error("ERR_RANK", MOD.factors, z_b, z_a, 0, 1.0)
        self.assert_error("ERR_RANK", MOD.factors, z_b, z_a, True, 1.0)
        self.assert_error("ERR_ALPHA", MOD.factors, z_b, z_a, 1, 0.0)
        self.assert_error("ERR_ALPHA", MOD.factors, z_b, z_a, 1, np.nan)
        self.assert_error("ERR_SHAPE", MOD.factors, np.zeros((2, 2)), z_a, 1, 1.0)
        bad = z_b.copy()
        bad[0, 0] = np.nan
        self.assert_error("ERR_FINITE", MOD.factors, bad, z_a, 1, 1.0)
        self.assert_error("ERR_ALLOW_DRIFT", MOD.verify_allow, np.array([[1e-5]]), np.array([[0.0]]))

    def test_right_null_and_zero_width_peft(self):
        u = np.eye(3)[:, :1]
        amat = np.array([[2.0, 3.0, 4.0]])
        projected = MOD.right_null(amat, u)
        np.testing.assert_allclose(projected @ u, np.zeros((1, 1)), atol=2e-12, rtol=0)
        left = np.zeros((4, 0))
        right = np.zeros((0, 3))
        bout, aout = MOD.peft(left, right, 2, 4.0)
        self.assertEqual(bout.shape, (4, 2))
        self.assertEqual(aout.shape, (2, 3))
        self.assertTrue(np.all(bout == 0.0))
        self.assertTrue(np.all(aout == 0.0))

    def test_independent_q_certificate(self):
        report = MOD.check_oracle_bridge()
        self.assertEqual(report['allow_squared_drift'], '0')
        self.assertEqual(report['null_energies'], ['16/25', '9/25'])
        self.assertEqual(report['qr_core_singular_values'], ['32/5', '12/5'])
        self.assertEqual(report['rank1_tail_squared'], '144/25')

    def test_unequal_rank_principal_angles(self):
        u = np.eye(6)[:, :2]
        risk = np.array([[1., 0., 0.], [0., .6, 0.], [0., .8, 0.], [0., 0., 1.], [0., 0., 0.], [0., 0., 0.]])
        cs = np.linalg.svd(u.T @ risk, compute_uv=False)
        proj = MOD.right_null(risk.T, u)
        self.assertAlmostEqual(float(np.sum(proj**2)), 1.64, places=13)
        self.assertAlmostEqual(float(np.sum(proj**2)), float(3 - np.sum(cs**2)), places=13)



    def test_allow_guard_scales_before_subtraction_and_norm(self):
        self.assert_error("ERR_ALLOW_DRIFT", MOD.verify_allow, [[0.]], [[1e200]])
        self.assertEqual(MOD.negative_controls()["huge_finite_target"], "ERR_ALLOW_DRIFT")
        extreme = np.finfo(np.float64).max
        self.assert_error("ERR_ALLOW_DRIFT", MOD.verify_allow, [[extreme]], [[-extreme]])
        self.assertTrue(MOD.verify_allow([[1e200 * (1 + 1e-10)]], [[1e200]]))
        self.assertTrue(MOD.verify_allow([[2e-10]], [[0.]]))
        self.assertTrue(MOD.verify_allow(np.empty((2, 0)), np.empty((2, 0))))

    def test_anchored_rejects_corrupt_deployed_factors(self):
        u = np.eye(2)[:, :1]
        with mock.patch.object(MOD, "peft", return_value=(np.zeros((2, 1)), u.T)) as pack:
            self.assert_error("ERR_ALLOW_DRIFT", MOD.anchored, np.eye(2), np.eye(2), u, u, 1, 1.)
        pack.assert_called_once()

    def test_cosine_sweep_keeps_random_draws_paired(self):
        layers = [MOD.make_layer(0, 0, (64, 64), c) for c in MOD.COSINES]
        util0, _, geo0, gain0, random0 = layers[0]
        for c, (util, _, geo, gain, random_u) in zip(MOD.COSINES, layers, strict=True):
            with self.subTest(cosine=c):
                for actual, reference in zip((*util, geo[4], gain, random_u),
                                             (*util0, geo0[4], gain0, random0), strict=True):
                    np.testing.assert_array_equal(actual, reference)

    def test_unanchored_sum_truncates_at_full_scale(self):
        r = MOD.R
        eye = np.eye(2*r)
        # The largest r singular values all come from the second adapter.
        util = eye[:, :r], eye[:r]
        safe = 3.*eye[:, r:], eye[r:]
        args = (util, safe, None, None, None, None)
        expected = (MOD.ALPHA / r) * (safe[0] @ safe[1])
        for method, strength in (("UnanchoredSum-SVD", 1.), ("NaiveLinearAvg", .5)):
            with self.subTest(method=method):
                self.assertIn(method, MOD.METHODS)
                b, a = MOD.merged(method, *args)
                self.assertEqual(b.shape, (2*r, r))
                self.assertEqual(a.shape, (r, 2*r))
                np.testing.assert_allclose((MOD.ALPHA/r)*(b@a), strength*expected, atol=2e-12, rtol=0)

    def test_cpu_cache_rejects_mismatched_extension_before_import(self):
        root = Path("fake-wheel")
        suffix = ".test-current-abi.so"
        present = {root/"torch"/name for name in ("version.py", "__init__.py", "_C.wrong-abi.so")}
        with (mock.patch.object(MOD.importlib.metadata, "distribution") as distribution,
              mock.patch.object(MOD.sysconfig, "get_config_var", return_value=suffix),
              mock.patch.object(Path, "glob", return_value=[root]),
              mock.patch.object(Path, "is_file", autospec=True, side_effect=present.__contains__),
              mock.patch.object(MOD.sys, "path", sys.path.copy()),
              mock.patch.object(MOD.importlib, "import_module") as load):
            distribution.return_value.version = "2.15.0"
            self.assert_error("ERR_LOCAL_CPU_TORCH_REQUIRED", MOD.cpu_torch)
            self.assertNotIn(str(root), sys.path)
            load.assert_not_called()
            present.add(root/"torch"/("_C" + suffix))
            load.return_value.version.cuda = None
            load.return_value.cuda.is_initialized.return_value = False
            self.assertIs(MOD.cpu_torch(), load.return_value)
            self.assertEqual(sys.path[0], str(root))
            load.assert_called_once_with("torch")

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SurgeryPrimitiveTests)
    buf = io.StringIO()
    result = unittest.TextTestRunner(stream=buf, verbosity=1).run(suite)
    if not result.wasSuccessful():
        sys.stderr.write(buf.getvalue())
    print(f"{result.testsRun} tests; {len(result.failures)} failures; {len(result.errors)} errors")
    raise SystemExit(int(not result.wasSuccessful()))
