"""Finite witnesses for the covariance, recovery and aliasing claims."""

from dataclasses import asdict
from fractions import Fraction as Q
from itertools import product

from .hadamard import Design, estimate
from .moments import Landscape, polynomial, quadratic


def diagonal(entries):
    return tuple(tuple(a if i == j else 0 for j in range(len(entries)))
                 for i, a in enumerate(entries))


def _check(actual, expected):
    if actual != expected:
        raise ArithmeticError(f"{actual} != {expected}")


def recovery():
    results = []
    for d, family in ((1, "sylvester"), (4, "sylvester"), (8, "sylvester"),
                      (5, "sylvester"), (10, "paley"), (12, "paley")):
        design = Design(d, family)
        h = tuple(tuple(Q((i + 2) * (j + 2) % 7 - 3, 5) for i in range(d))
                  for j in range(d))
        g = tuple(Q(1 - j, 3) for j in range(d))
        f = Landscape(h, g)
        x = tuple(Q(j - 2, 7) for j in range(d))
        signs = tuple((-1)**(j // 2) for j in range(d))
        for point in ((0,) * d, x):
            actual = estimate(f, point, Q(2, 11), design, range(design.n), signs)
            residual = tuple(a - b for a, b in zip(actual, f.gradient(point)))
            _check(residual, (0,) * d)
            results.append(dict(family=family, d=d, p=design.n, point=point,
                                gradient=actual, max_residual=max(map(abs, residual))))
    return results


def spectra():
    results = []
    for design in (Design(8), Design(5), Design(10, "paley"), Design(12, "paley")):
        d, n = design.d, design.n
        point = (1,) * d
        for label, eigenvalues in (
            ("isotropic", point), ("spiked", (16,) + (1,) * (d - 1)),
            ("power", tuple(Q(1, i + 1) for i in range(d)))
        ):
            f = Landscape(diagonal(eigenvalues), (0,) * d)
            gradient = f.gradient(point)
            for p in (1, min(n // 2, d - 2), d - 1):
                traces = {}
                for law in ("gaussian", "sign", "hd"):
                    m = quadratic(gradient, p, law, design)
                    _check(m, polynomial(f, point, Q(1, 3), p, law, design))
                    traces[law] = m.variance
                vs_sign = traces["hd"] / traces["sign"]
                vs_normal = traces["hd"] / traces["gaussian"]
                _check(vs_sign, Q(n - p, n - 1))
                _check(vs_normal, Q((n - p) * (d - 1), (n - 1) * (d + 1)))
                results.append(dict(d=d, n=n, p=p, spectrum=label, traces=traces,
                                    hd_over_sign=vs_sign, hd_over_gaussian=vs_normal))
    return results


def aliasing():
    design = Design(4)
    signs = tuple(product((1, -1), repeat=4))
    rows = (0, 1)
    point = (1, 1, -1, 1)
    output = {}
    for label, gains in (("axis", (1, 0, 0, 0)), ("blind", (1, 0, -1, 0))):
        f = Landscape(diagonal(tuple(map(abs, gains))), (0,) * 4)
        draws = [estimate(f, point, 1, design, rows, s) for s in signs]
        mean = tuple(sum(col) / len(draws) for col in zip(*draws))
        _check(mean, gains)
        output[label] = dict(unsigned=draws[0], signed_mean=mean,
                             blind_draws=draws.count((0,) * 4), draws=len(signs),
                             mse=sum(sum((a - b)**2 for a, b in zip(draw, mean))
                                     for draw in draws) / len(draws))
    _check(output["axis"]["unsigned"], (1, 0, 1, 0))
    _check(output["blind"]["blind_draws"], 8)

    def cubic(x):
        return x[0] * x[1] * x[2]

    draws = [estimate(cubic, (0,) * 4, 1, design, range(4), s) for s in signs]
    plus = draws.count((0, 0, 0, 1))
    minus = draws.count((0, 0, 0, -1))
    _check((plus, minus), (8, 8))
    output["mixed_cubic"] = dict(unsigned=draws[0], positive=plus, negative=minus,
                                  mse=sum(v[-1]**2 for v in draws) / len(draws))
    return output


def nonlinear():
    """Use the polarization identity for xyz to test an interaction at zero."""
    zero = (0,) * 4
    mixed = tuple((Q(s*t, 24), (1, s, t, 0), 3) for s, t in product((-1, 1), repeat=2))
    cases = {
        "mixed_cubic": (Design(4), zero, mixed),
        "axial_cubic": (Design(4), zero, ((1, (1, 0, 0, 0), 3),)),
        "quartic": (Design(3), (1, 2, -1), ((Q(2, 5), (2, -1, 1), 4),)),
        "paley_cubic": (Design(9, "paley"), (0,) * 9,
                        tuple((c, v + (0,) * 5, k) for c, v, k in mixed)),
    }
    results = {}
    for name, (design, point, ridges) in cases.items():
        f = Landscape(diagonal((0,) * design.d), (0,) * design.d, ridges)
        stats = []
        for p in (design.n // 2, design.n):
            for law in ("gaussian", "sign", "fixed", "hd"):
                m = polynomial(f, point, 1, p, law, design)
                bias = tuple(a - b for a, b in zip(m.mean, f.gradient(point)))
                stats.append(dict(law=law, p=p, bias=bias, variance=m.variance,
                                  second=m.second, **asdict(m)))
        results[name] = stats
    return results


def report():
    a = (Q(3, 5), -1, 2, 0)
    matrices = {}
    for law in ("gaussian", "sign", "hd"):
        m = quadratic(a, 2, law, Design(4))
        matrices[law] = dict(second=m.second, **asdict(m))
    return dict(recovery=recovery(), spectra=spectra(), aliasing=aliasing(),
                quadratic_p2=matrices, nonlinear=nonlinear())
