"""Direct queries and finite distributions independent of the moment expansion."""

from fractions import Fraction as Q
from itertools import combinations, product
from math import comb, prod
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from exact_es_cert import Design, Landscape, estimate, fwht, polynomial, quadratic
from exact_es_cert.experiments import aliasing, diagonal, recovery
from silitrain.es_core import antithetic_es_gradient


def _pair(f, point, sigma, u):
    a = f(tuple(x + sigma * z for x, z in zip(point, u)))
    b = f(tuple(x - sigma * z for x, z in zip(point, u)))
    return tuple(Q((a - b) * z, 2 * sigma) for z in u)


def _compare(test, actual, weighted):
    # Deliberately compute the second moment before centering.
    d = len(actual.mean)
    mass = Q(0)
    mean = [Q(0)] * d
    second = [[Q(0)] * d for _ in range(d)]
    for w, draw in weighted:
        mass += w
        for i, a in enumerate(draw):
            mean[i] += w * a
            for j, b in enumerate(draw):
                second[i][j] += w * a * b
    test.assertEqual(mass, 1)
    test.assertEqual(actual.mean, tuple(mean))
    test.assertEqual(actual.second, tuple(map(tuple, second)))
    cov = tuple(tuple(x - mean[i] * mean[j] for j, x in enumerate(row))
                for i, row in enumerate(second))
    test.assertEqual(actual.covariance, cov)
    test.assertEqual(actual.variance, sum(row[i] for i, row in enumerate(cov)))


def _blocks(design, p, randomized, f, point, sigma):
    d, n = design.d, design.n
    signs = product((-1, 1), repeat=d) if randomized else [(1,) * d]
    weight = Q(1, comb(n, p) * (2**d if randomized else 1))
    for s in signs:
        values = []
        for r in range(n):
            u = tuple(x*y for x, y in zip(design.row(r), s))
            values.append(_pair(f, point, sigma, u))
        for sample in combinations(values, p):
            yield weight, tuple(sum(col) / p for col in zip(*sample))


class TransformTests(unittest.TestCase):
    def test_sylvester(self):
        dense = [(1,)]
        for n in (1, 2, 4, 8, 16, 32, 64):
            x = tuple(Q(i**2 - 7, i + 3) for i in range(n))
            self.assertEqual([Design(n).row(i) for i in range(n)], dense)
            self.assertEqual(fwht(x), tuple(sum(a*b for a, b in zip(r, x)) for r in dense))
            self.assertEqual(fwht(fwht(x)), tuple(n*a for a in x))
            dense = [row + tuple(s * v for v in row) for s in (1, -1) for row in dense]

    def test_paley(self):
        for d, n in ((3, 4), (5, 8), (10, 12), (12, 12), (13, 20), (24, 24), (25, 32)):
            design = Design(d, "paley")
            self.assertEqual(design.n, n)
            rows = [design.row(i) for i in range(n)]
            self.assertEqual(rows[0], (1,) * d)
            self.assertEqual(rows[1][:3], (1, -1, 1))
            for i, col in enumerate(zip(*rows)):
                self.assertEqual(design.transpose(col), tuple(n if j == i else 0 for j in range(d)))

    def test_recovery(self):
        self.assertEqual(len(recovery()), 12)
        f = Landscape(((2, -1), (-1, -3)), (Q(1, 9), 1))
        self.assertEqual(f((2, -1)), Q(67, 18))
        self.assertEqual(f.gradient((2, -1)), (Q(46, 9), 2))
        for sigma in (1, Q(1, 10**40), 10**40):
            for s in product((-1, 1), repeat=2):
                self.assertEqual(estimate(f, (2, -1), sigma, Design(2), [1, 0], s),
                                 (Q(46, 9), 2))
        # Cropping to five columns breaks orthogonality among the first five rows.
        f = Landscape(diagonal((1,) * 5), (0,) * 5)
        g = estimate(f, (1,) * 5, 1, Design(5), range(5), (1,) * 5)
        self.assertNotEqual(g, (1,) * 5)
        self.assertEqual(quadratic((1,) * 5, 5, "hd", Design(5)).variance, Q(12, 7))
        self.assertEqual(quadratic((1,) * 5, 8, "hd", Design(5)).variance, 0)

    def test_subset(self):
        design = Design(4)
        point = (1, -1, 2, 0)
        signs = (-1, 1, 1, -1)
        indices = (3, 1)
        f = Landscape(diagonal((2, 3, -1, 5)), (2, -3, 1, 4))
        dirs = [(-1, -1, -1, -1), (-1, -1, 1, 1)]
        def rewards(scale):
            return [f(tuple(x + scale*y for x, y in zip(point, u))) for u in dirs]
        sigma = Q(1, 8)
        native = antithetic_es_gradient(rewards(sigma), rewards(-sigma), dirs, sigma)
        self.assertEqual(estimate(f, point, sigma, design, indices, signs), tuple(native))
        self.assertEqual(aliasing()["blind"]["mse"], 2)

    def test_invalid(self):
        for n in (-1, True, 0, 2.0):
            with self.assertRaises(ValueError):
                Design(n)
        for bad in ([], [1]*3, [1]*5):
            with self.assertRaises(ValueError):
                fwht(bad)
        with self.assertRaises(ValueError):
            Design(3, "other")
        for i in (-1, 4, False, 1.0):
            with self.assertRaises(ValueError):
                Design(4).row(i)
        with self.assertRaises(ValueError):
            Design(2).transpose([1])
        for value in (True, 0.25, "1/4", None):
            with self.assertRaises(TypeError):
                fwht([value])
        for point, sigma, indices, signs in (
            ((), 1, [0], (1, 1)), ((1, 1), 0, [0], (1, 1)), ((1, 1), -1, [0], (1, 1)),
            ((1, 1), 1, [], (1, 1)), ((1, 1), 1, [0, 0], (1, 1)), ((1, 1), 1, [0], (1,)),
            ((1, 1), 1, [0], (1, 0)), ((1, 1), 1, [0], (2, 1)),
        ):
            with self.assertRaises(ValueError):
                estimate(sum, point, sigma, Design(2), indices, signs)


class MomentTests(unittest.TestCase):
    def test_quadratic(self):
        a = (Q(3, 5), -1, 2, 0)
        f = Landscape(diagonal((5, 7, 2, 1)), a)
        design = Design(4)
        for p in range(1, 5):
            for law, factor in (("gaussian", Q(5, p)), ("sign", Q(3, p)), ("hd", Q(4 - p, p))):
                m = quadratic(a, p, law, design)
                self.assertEqual(m, polynomial(f, (0,) * 4, 2, p, law, design))
                self.assertEqual(m.variance, factor * sum(x*x for x in a))
                if law == "hd":
                    _compare(self, m, _blocks(design, p, True, f, (0,)*4, 2))
        for law in ("gaussian", "sign", "hd"):
            m = quadratic((0, 0), 2, law, Design(2))
            self.assertEqual(m.second, ((0, 0), (0, 0)))
        self.assertEqual(quadratic((1,), 1, "hd", Design(1)).variance, 0)
        fixed = polynomial(f, (0,) * 4, 2, 2, "fixed", design)
        hd = quadratic(a, 2, "hd", design)
        self.assertEqual(fixed.variance, hd.variance)
        self.assertNotEqual(fixed.covariance, hd.covariance)

    def test_gaussian(self):
        # Nine rational nodes integrate every monomial through degree nine.
        weights = (Q(115, 288), Q(29, 120), Q(13, 240), Q(11, 2520), Q(1, 6720))
        for k, target in enumerate((1, 0, 1, 0, 3, 0, 15, 0, 105, 0)):
            self.assertEqual(sum(i**k * weights[abs(i)] for i in range(-4, 5)), target)
        x = (Q(2, 5), -2)
        sigma = Q(2, 3)
        f = Landscape(((1, 2), (2, -1)), (3, -5),
                      ((Q(1, 7), (1, -3), 4), (2, (2, 1), 3), (1, (1, 0), 1)))
        def law():
            for u in product(range(-4, 5), repeat=2):
                yield prod(weights[abs(i)] for i in u), _pair(f, x, sigma, u)
        m = polynomial(f, x, sigma, 1, "gaussian")
        _compare(self, m, law())
        self.assertNotEqual(m.mean, f.gradient(x))
        self.assertEqual(polynomial(f, x, sigma, 5, "gaussian").variance, m.variance / 5)
        sign = polynomial(f, x, sigma, 1, "sign")
        _compare(self, sign, ((Q(1, 4), _pair(f, x, sigma, u))
                              for u in product((-1, 1), repeat=2)))

    def test_blocks(self):
        for design, p in ((Design(3), 2), (Design(4), 4), (Design(5, "paley"), 2),
                          (Design(5, "paley"), 8)):
            d = design.d
            x = tuple(range(d))
            f = Landscape(diagonal(x), (2,) * d, ((Q(1, 2), (1,)*d, 3),))
            for law in ("fixed", "hd"):
                m = polynomial(f, x, Q(1, 3), p, law, design)
                _compare(self, m, _blocks(design, p, law == "hd", f, x, Q(1, 3)))

    def test_alias(self):
        from exact_es_cert.experiments import nonlinear
        stats = nonlinear()
        mixed = stats["mixed_cubic"]
        self.assertEqual(mixed[-2]["bias"], (0, 0, 0, 1))
        self.assertEqual(mixed[-2]["variance"], 0)
        self.assertEqual(mixed[-1]["bias"], (0,) * 4)
        self.assertEqual(mixed[-1]["variance"], 1)
        paley = stats["paley_cubic"]
        self.assertEqual(paley[-2]["bias"], tuple(Q(i, 3) for i in (0, 0, 0, 1, -1, -1, 1, 1, -1)))
        self.assertEqual(paley[-1]["variance"], Q(2, 3))
        self.assertEqual(paley[2]["variance"], Q(25, 33))
        self.assertEqual(paley[3]["variance"], Q(47, 33))
        axial = stats["axial_cubic"]
        self.assertEqual(axial[-1]["bias"], (1, 0, 0, 0))
        self.assertEqual(axial[-4]["bias"], (3, 0, 0, 0))

    def test_invalid(self):
        for h in ((), ((1,), (2,)), ((1, 2), (3, 1))):
            with self.assertRaises(ValueError):
                Landscape(h, (1, 1))
        with self.assertRaises(ValueError):
            Landscape(((1,),), (1,), ((1, (1, 2), 3),))
        f = Landscape(((1,),), (1,))
        for p, law, design in ((2, "hd", Design(1)), (1, "hd", Design(2)),
                               (1, "hd", None), (1, "unknown", Design(1)), (False, "sign", None), (0, "gaussian", None)):
            with self.assertRaises(ValueError):
                quadratic((1,), p, law, design)
            with self.assertRaises(ValueError):
                polynomial(f, (1,), 1, p, law, design)
        with self.assertRaises(ValueError):
            polynomial(f, (1,), -1, 1, "sign")
        with self.assertRaises(ValueError):
            f.gradient((1, 2))


if __name__ == "__main__":
    unittest.main()
