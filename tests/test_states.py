"""Independent references and boundary probes for frozen states and valve steps."""

from fractions import Fraction as Q
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from exact_es_cert import prefix, valve
from silitrain.valves import ValveControllerState


class PrefixTests(unittest.TestCase):
    def test_projection(self):
        tokens = (1, -2, 3)
        weights = (1, 3, -2)
        captured = prefix.capture(tokens[:2], weights, "integer")
        self.assertEqual(captured.states, ((2, 6, -4), (-4, -12, 8)))
        self.assertEqual(prefix.evaluate(tokens, weights, (3, -1), "integer", captured),
                         (5190, -145160, 933134))
        with self.assertRaises(ValueError):
            prefix.capture((Q(1, 2),), weights, "integer")
        with self.assertRaises(TypeError):
            prefix.capture((0.125,), weights, "rational")

    def test_all_splits(self):
        # Independent expansion into first and third prefix power sums.
        tokens = (Q(-2, 5), 1, 2, -1, 0, Q(2, 7))
        a, b, c = weights = Q(1, 8), Q(2, 3), Q(-7, 11)
        for split in range(len(tokens) + 1):
            cache = prefix.capture(tokens[:split], weights, "rational")
            for q, o in ((1, -1), (2, 3), (Q(-1, 2), Q(1, 4))):
                linear = cubic = 0
                expected = []
                for token in tokens:
                    h = (1 + a) * token
                    linear += h
                    cubic += h**3
                    expected.append(h + c * o * (linear + (q * b * h)**2 * cubic))
                args = tokens, weights, (q, o), "rational"
                self.assertEqual(prefix.evaluate(*args), tuple(expected))
                self.assertEqual(prefix.evaluate(*args, cache=cache), tuple(expected))

    def test_reuse(self):
        weights = (1, 3, -2)
        with patch.object(prefix, "_project", wraps=prefix._project) as project:
            cache = prefix.capture((1, 2), weights, "integer")
            for s in (-1, 1):
                prefix.evaluate((1, 2, s), weights, (s, 2), "integer", cache)
        self.assertEqual([call.args[0] for call in project.call_args_list], [(1, 2), (-1,), (1,)])

    def test_stale_cache(self):
        cache = prefix.capture((1, 2), (1, 3, -2), "integer")
        for tokens, weights, precision in (
            ((1, 3), (1, 3, -2), "integer"),
            ((1,), (1, 3, -2), "integer"),
            ((1, 2), (1, 3, -1), "integer"),
            ((1, 2), (1, 3, -2), "rational"),
        ):
            with self.assertRaises(ValueError):
                prefix.evaluate(tokens, weights, (1, 2), precision, cache)
        cache = prefix.capture((0.0,), (1, 3, -2), "float64")
        with self.assertRaises(ValueError):
            prefix.evaluate((-0.0,), (1, 3, -2), (1, 2), "float64", cache)

    def test_float_paths(self):
        weights = Q(1, 8), Q(2, 3), Q(-7, 11)
        gains = Q(31, 16), Q(-33, 16)
        for precision, expected in (
            ("float32", (6.547614097595215, -114.21601867675781, 716.6175537109375)),
            ("float64", (6.547614723443985, -114.21602475643158, 716.6175252199172)),
        ):
            cache = prefix.capture((1,), weights, precision)
            outputs = prefix.evaluate((1, -2, 3), weights, gains, precision, cache)
            self.assertEqual(outputs, expected)
        # Rounding the squared score after adding one shifts this case by one ULP.
        self.assertEqual(prefix.evaluate((2,), (Q(1, 8), Q(1, 5), Q(-7, 11)), gains, "float32"),
                         (16.56775665283203,))
        result = prefix.report()
        for name in ("float32", "float64"):
            self.assertEqual(result[name], {"outputs": 44, "max_ulp": 0})
        for name in ("integer", "rational"):
            self.assertEqual(result[name], {"outputs": 44, "max_residual": 0})
        self.assertEqual(result["residual_stack"], 0)

    def test_distance(self):
        for precision, exponent in (("float32", 23), ("float64", 52)):
            self.assertEqual(prefix.ulps(1, 1 + 2**-exponent, precision), 1)
            self.assertEqual(prefix.ulps(-1, -1 - 2**-exponent, precision), 1)
            self.assertEqual(prefix.ulps(-0.0, 0, precision), 1)
            for x in (math.inf, -math.inf, math.nan):
                with self.assertRaises(ValueError):
                    prefix.ulps(x, 0, precision)


class ValveTests(unittest.TestCase):
    def test_threshold(self):
        for lam in (1, Q(2, 5), 9):
            for pairs in (1, 2, 4, 8):
                limit = Q(pairs, 4) / lam
                self.assertEqual(valve.eta_max(lam, 8, pairs), limit)
                self.assertEqual(valve.factor(lam, 8, pairs, limit), 1)
                self.assertEqual(valve.factor(lam, 8, pairs, limit / 2), 1 - Q(pairs, 8))
                self.assertGreater(valve.factor(lam, 8, pairs, limit + Q(1, 100)), 1)
        for params in ((0, 4, 2), (-1, 4, 2), (1, 4, 0), (1, 4, 5), (1, 4, True), (1, 4.0, 1)):
            with self.assertRaises(ValueError):
                valve.eta_max(*params)
        for x in (1.5, True, "2"):
            with self.assertRaises(TypeError):
                valve.eta_max(x, 4, 2)

    def test_native_orbits(self):
        records = valve.report()
        for topology, bound in (("pre_norm", Q(1, 4)), ("sandwich_norm", Q(4))):
            record = records[topology]
            self.assertEqual(record["eta_max"], bound)
            self.assertEqual(record["epsilon"], bound / 8)
            self.assertEqual(record["stationary_mse"], Q(1, 512) if topology == "pre_norm" else Q(1, 2))
            self.assertEqual(record["factors"], [Q(1, 2), 1, Q(41, 32)])
            self.assertEqual(record["fixed_sign_errors"],
                             [Q(1, 8) * Q(-5, 4)**i for i in range(5)])

    def test_projection(self):
        # Clipping a probe itself breaks the antithetic centering condition.
        floor = Q(1, 16)
        key = "block.layer_scalar"
        state = ValveControllerState({key: [Q(1, 8)]}, rms_floor=floor)
        state.set_perturbation({key: [Q(1, 4)]}, mode=-1)
        self.assertEqual(state.active_valves[key][0], floor)
        self.assertNotEqual((state.active_valves[key][0] + Q(3, 8)) / 2, Q(1, 8))
        for x in (-2, 0, floor, Q(1, 4), 5):
            projected = valve.project_scalar(x, floor)
            self.assertEqual(projected, max(floor, x))
            self.assertLessEqual(abs(projected - Q(1, 8)), abs(x - Q(1, 8)))
        valve.safe_commit(state, {key: [-2]}, curvature=4, pairs=1, eta=Q(1, 8))
        self.assertEqual(state.snapshot()[key][0], floor)
        with self.assertRaises(ValueError):
            valve.project_scalar(1, 0)

    def test_safe_commit(self):
        state = ValveControllerState({"gain": [1, 2]})
        delta = {"gain": [1, -1]}
        initial = state.snapshot()
        for step in (-1, 0, Q(1, 4), Q(5, 16), Q(1, 4) - Q(1, 2**80), Q(1, 2**1200)):
            with self.assertRaises(ValueError):
                valve.safe_commit(state, delta, curvature=4, pairs=1, eta=step)
            self.assertEqual(state.snapshot(), initial)
        # The exact boundary 1/3 rounds downward in binary64.
        with self.assertRaises(ValueError):
            valve.safe_commit(state, delta, curvature=3, pairs=1, eta=Q(1, 3))
        result = valve.safe_commit(state, delta, curvature=4, pairs=1, eta=Q(1, 8))
        self.assertEqual(result["valve_delta_rms"], Q(1, 8))
        self.assertEqual(state.snapshot(), {"gain": [Q(9, 8), Q(15, 8)]})

    def test_overflow(self):
        key = "block.layer_scalar"
        state = ValveControllerState({"gain": [1], key: [2]})
        state.set_perturbation({"gain": [1], key: [1]}, mode=1)
        before = state.snapshot()
        for grad in (-1e308, 1e200, math.nan):
            with self.assertRaises(OverflowError):
                valve.safe_commit(state, {"gain": [2], key: [grad]},
                                  curvature=Q(1, 4), pairs=1, eta=3)
            self.assertEqual(state.snapshot(), before)
            self.assertEqual(state.active_valves, {"gain": [2], key: [3]})


if __name__ == "__main__":
    unittest.main()
