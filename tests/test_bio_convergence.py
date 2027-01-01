#!/usr/bin/env python3
"""Deterministic pure-CPU multi-seed test suite for SiliTrain bio-convergence & universal min-jerk operators.

Pure Python standard library (zero PyTorch/NumPy/GPU, zero bare asserts), bit-identical across
python3 -I -B, python3 -I -O -B, and python3 -I -B -W error.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import sys
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from silitrain._validation import SiliTrainError  # noqa: E402
from silitrain.bio_convergence import (  # noqa: E402
    AdamWJerkBrake,
    C2VentJerkAnthill,
    CataglyphisTorusRing,
    CoupledBioEnsemble,
    JSAFOpt,
    MycoDualCurrencyMoE,
    PlantTwoCountCa2Guard,
    WeaverBraidedSkip,
    apply_bent4_16,
    depth_jerk_energy,
    make_bent4_16_matrix,
    run_grand_convergence_s5_benchmark,
)


class TestBioConvergenceCPU(unittest.TestCase):
    """Deterministic multi-seed CPU verification for all bio-evolutionary and min-jerk operators."""

    def test_01_depth_jerk_and_c2_vent_quintic(self) -> None:
        # Exact quadratic trajectory across 12 depth steps has exact 0.0 depth jerk
        quad_states = [[0.5 * (t * t) - 1.2 * t + 3.0, -0.3 * (t * t) + 0.7 * t - 1.0] for t in range(12)]
        self.assertLess(depth_jerk_energy(quad_states), 1e-24)

        # Stride-2 alternating sawtooth (-1)^t has exact 64 / 20 = 3.2 variance-normalized jerk energy
        saw_states = [[1.0 if (t % 2 == 0) else -1.0] for t in range(10)]
        self.assertAlmostEqual(depth_jerk_energy(saw_states), 64.0 / 20.0, places=12)

        # C2VentJerkAnthill quintic boundary & smoothness check
        vent = C2VentJerkAnthill()
        self.assertEqual(vent.quintic_schedule(0.0), 0.0)
        self.assertEqual(vent.quintic_schedule(1.0), 1.0)
        self.assertAlmostEqual(vent.quintic_schedule(0.5), 0.5, places=12)
        traj = vent.smooth_trajectory([0.0, 1.0], [2.0, -1.0], n_steps=16)
        self.assertEqual(len(traj), 17)
        # Verify 6th-order discrete Euler-Lagrange operator vanishes identically on quintic trajectory
        for t in range(len(traj) - 6):
            for c in range(2):
                d6 = (
                    traj[t + 6][c]
                    - 6.0 * traj[t + 5][c]
                    + 15.0 * traj[t + 4][c]
                    - 20.0 * traj[t + 3][c]
                    + 15.0 * traj[t + 2][c]
                    - 6.0 * traj[t + 1][c]
                    + traj[t][c]
                )
                self.assertLess(abs(d6), 1e-12)

    def test_02_adamw_jerkbrake_suppresses_whipsaw(self) -> None:
        # Alternating critic-lag whip-saw forcing on a quadratic bowl
        dim = 8
        w_plain = [1.0] * dim
        w_brake = [1.0] * dim
        opt_plain = AdamWJerkBrake(dim, lr=0.18, jerk_gamma=0.0)
        opt_brake = AdamWJerkBrake(dim, lr=0.18, jerk_gamma=0.80)
        for st in range(40):
            whip = 2.5 if (st % 2 == 0) else -2.5
            g_plain = [w_plain[i] + whip for i in range(dim)]
            g_brake = [w_brake[i] + whip for i in range(dim)]
            opt_plain.step(w_plain, g_plain)
            opt_brake.step(w_brake, g_brake)
        self.assertLess(opt_brake.last_brake, 0.85)
        err_plain = sum(x * x for x in w_plain)
        err_brake = sum(x * x for x in w_brake)
        self.assertLess(err_brake, err_plain)

    def test_03_jsaf_and_coupled_bio_exact_od_equivariance(self) -> None:
        # Verify BOTH JSAFOpt and CoupledBioEnsemble are strictly O(d)-equivariant under bent_4
        dim = 16
        b16 = make_bent4_16_matrix()
        rng = random.Random(909)
        w0 = [rng.gauss(0.0, 0.7) for _ in range(dim)]
        grads = [[rng.gauss(0.0, 0.5) for _ in range(dim)] for _ in range(12)]

        for cls in (JSAFOpt, CoupledBioEnsemble):
            opt_a = cls(dim, lr=0.04)
            opt_b = cls(dim, lr=0.04)
            wa = list(w0)
            wb = apply_bent4_16(w0, b16)
            for g in grads:
                opt_a.step(wa, g)
                opt_b.step(wb, apply_bent4_16(g, b16))
            wb_back = apply_bent4_16(wb, b16, transpose=True)
            max_drift = max(abs(a - b) for a, b in zip(wa, wb_back))
            self.assertLess(max_drift, 1e-12, f"{cls.__name__} broke O(d) equivariance: {max_drift}")

        # Negative control: coordinate-wise AdamW breaks O(d) equivariance under bent_4
        ad_a = AdamWJerkBrake(dim, lr=0.04, jerk_gamma=0.0)
        ad_b = AdamWJerkBrake(dim, lr=0.04, jerk_gamma=0.0)
        wa = list(w0)
        wb = apply_bent4_16(w0, b16)
        for g in grads:
            ad_a.step(wa, g)
            ad_b.step(wb, apply_bent4_16(g, b16))
        wb_back = apply_bent4_16(wb, b16, transpose=True)
        adam_drift = max(abs(a - b) for a, b in zip(wa, wb_back))
        self.assertGreater(adam_drift, 1e-2)

    def test_04_plant_2count_ca2_guard_and_myco_moe(self) -> None:
        dim = 32
        rng = random.Random(2026)
        guard = PlantTwoCountCa2Guard(dim, rho_quiet=3.5)
        # Warmup on quiet gradients
        for _ in range(6):
            dec = guard.filter_gradient([rng.gauss(0.0, 0.1) for _ in range(dim)])
            self.assertFalse(dec.skip_step)

        # Single-step 20x impulsive spike MUST be blocked (skip_step=True, ca2_fired=False)
        spike_dir = [1.0 / math.sqrt(float(dim))] * dim
        dec_1 = guard.filter_gradient([15.0 * x for x in spike_dir])
        self.assertTrue(dec_1.skip_step)
        self.assertFalse(dec_1.ca2_fired)
        self.assertEqual(dec_1.filtered_grad, [0.0] * dim)

        # Immediate 2nd aligned pulse MUST confirm regime shift and fire Ca^2+ wave
        dec_2 = guard.filter_gradient([15.0 * x for x in spike_dir])
        self.assertFalse(dec_2.skip_step)
        self.assertTrue(dec_2.ca2_fired)

        # MycoDualCurrencyMoE improves routing entropy over raw Top-1 under skewed logits
        moe_raw = MycoDualCurrencyMoE(n_experts=8)
        moe_myco = MycoDualCurrencyMoE(n_experts=8)
        for _ in range(10):
            batch = [[1.5 if e == 0 else (0.9 if e == 1 else rng.gauss(0.0, 0.2)) for e in range(8)] for _ in range(32)]
            res_raw = moe_raw.route_batch(batch, dual_currency=False)
            res_myco = moe_myco.route_batch(batch, dual_currency=True)
        self.assertGreater(float(res_myco["normalized_entropy"]), float(res_raw["normalized_entropy"]) + 0.15)
        self.assertGreaterEqual(int(res_myco["active_experts"]), int(res_raw["active_experts"]))

    def test_05_weaver_skip_and_cataglyphis_ring(self) -> None:
        weaver = WeaverBraidedSkip(16, n_fibers=4, skip_weight=0.40)
        x = [float(i + 1) for i in range(16)]
        # 4 cyclic shifts of shift=1 restore original vector identically
        cur = list(x)
        for _ in range(4):
            cur = weaver.braid(cur, shift=1)
        self.assertEqual(cur, x)

        # Cataglyphis S^1/T^4 ring preserves unit-norm heading to < 1e-14 over 400 steps
        ring = CataglyphisTorusRing(compass_gain=0.35)
        t_len = 400
        om = [0.05] * t_len
        sp = [1.0] * t_len
        cues = [None if (t % 4 == 0) else (math.cos(0.05 * (t + 1)), math.sin(0.05 * (t + 1))) for t in range(t_len)]
        res = ring.integrate(om, sp, cues, declination_rad=0.0)
        self.assertLess(float(res["max_unit_norm_err"]), 1e-14)
        self.assertEqual(len(res["positions"]), t_len)

    def test_06_grand_convergence_s5_multiseed_benchmark(self) -> None:
        res = run_grand_convergence_s5_benchmark(primary_seeds=(0, 1, 2, 3, 4), blind_seeds=(10, 11, 12, 13, 14))
        for split_name in ("primary", "blind"):
            sp = res[split_name]
            self.assertEqual(sp["s5_wins_gmean"], 5, f"{split_name}: S5 must win 5/5 seeds")
            self.assertLess(sp["mean_gmean_s5_over_s0"], 0.45, f"{split_name}: GMean ratio too high")
            self.assertGreaterEqual(sp["mean_spike_rejection_rate"], 0.90)
            self.assertLess(sp["mean_t400_rmse_s5"], 0.25 * sp["mean_t400_rmse_s0"])
            self.assertLess(sp["mean_opt_loss_s5"], sp["mean_opt_loss_s0"])

    def test_07_fail_closed_negative_controls(self) -> None:
        with self.assertRaises(SiliTrainError):
            depth_jerk_energy([[1.0], [2.0], [3.0]])
        with self.assertRaises(SiliTrainError):
            depth_jerk_energy([[float("nan")], [0.0], [0.0], [0.0]])
        with self.assertRaises(SiliTrainError):
            PlantTwoCountCa2Guard(8)
        with self.assertRaises(SiliTrainError):
            WeaverBraidedSkip(15, n_fibers=4)
        with self.assertRaises(SiliTrainError):
            apply_bent4_16([1.0] * 12)


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBioConvergenceCPU)
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=0)
    result = runner.run(suite)
    bench = run_grand_convergence_s5_benchmark()
    payload = {
        "schema": "silitrain_bio_convergence_test.v1",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "overall_pass": result.wasSuccessful(),
        "benchmark": bench,
    }
    print(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
