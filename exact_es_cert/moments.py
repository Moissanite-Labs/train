"""Rational ES moments for quadratics and polynomials in linear forms."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from math import comb, prod

from .hadamard import Design, positive, rational


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


@dataclass(frozen=True)
class Landscape:
    """Half the symmetric quadratic form plus a linear term and optional ridges.

    Each ridge (c, v, k) contributes c * (v · x)**k.
    """

    h: tuple
    g: tuple
    ridges: tuple = ()

    def __post_init__(self):
        d = positive(len(self.g))
        h = tuple(tuple(map(rational, row)) for row in self.h)
        if len(h) != d or any(len(row) != d for row in h) or h != tuple(zip(*h)):
            raise ValueError("expected a symmetric d by d Hessian")
        terms = tuple((rational(c), tuple(map(rational, v)), positive(k))
                      for c, v, k in self.ridges)
        if any(len(v) != d for _, v, _ in terms):
            raise ValueError("ridge dimension mismatch")
        object.__setattr__(self, "h", h)
        object.__setattr__(self, "g", tuple(map(rational, self.g)))
        object.__setattr__(self, "ridges", terms)

    def __call__(self, point):
        x = tuple(map(rational, point))
        hx = tuple(_dot(row, x) for row in self.h)
        return (_dot(x, hx) / 2 + _dot(self.g, x)
                + sum(c * _dot(v, x)**k for c, v, k in self.ridges))

    def gradient(self, point):
        x = tuple(map(rational, point))
        out = [b + _dot(row, x) for row, b in zip(self.h, self.g)]
        for c, v, k in self.ridges:
            scale = c * k * _dot(v, x)**(k - 1)
            out = [a + scale * b for a, b in zip(out, v)]
        return tuple(out)

    def slope(self, point, sigma):
        """Monomials of (f(x+σu)-f(x-σu))/(2σ), keyed by repeated indices."""
        x = tuple(map(rational, point))
        sigma = rational(sigma)
        if sigma <= 0:
            raise ValueError("nonpositive scale")
        terms = defaultdict(Q, {(i,): a for i, a in enumerate(self.gradient(x))})
        for c, v, k in self.ridges:
            base = _dot(v, x)
            power = {(): Q(1)}
            for r in range(1, k + 1):
                nxt = defaultdict(Q)
                for key, value in power.items():
                    for i, a in enumerate(v):
                        if a:
                            nxt[tuple(sorted((*key, i)))] += value * a
                power = nxt
                if r >= 3 and r % 2:
                    factor = c * comb(k, r) * base**(k - r) * sigma**(r - 1)
                    for key, value in power.items():
                        terms[key] += factor * value
        return {key: a for key, a in terms.items() if a}


@dataclass(frozen=True)
class Moments:
    mean: tuple
    covariance: tuple

    @property
    def second(self):
        return _matrix(len(self.mean),
                       lambda i, j: self.covariance[i][j] + self.mean[i] * self.mean[j])

    @property
    def variance(self):
        return sum(row[i] for i, row in enumerate(self.covariance))


def _matrix(d, entry):
    return tuple(tuple(entry(i, j) for j in range(d)) for i in range(d))


def _sampling(p, design, d):
    positive(p)
    if not isinstance(design, Design) or design.d != d or p > design.n:
        raise ValueError("invalid sample without replacement")
    n = design.n
    return Q(n - p, p * (n - 1)) if n > 1 else Q(0)


def quadratic(gradient, p, law, design=None):
    """Closed form for iid probes or a uniformly subsampled HD with fresh D."""
    a = tuple(map(rational, gradient))
    d = positive(len(a))
    norm = _dot(a, a)
    if law == "hd":
        scale = _sampling(p, design, d)
    elif law in ("gaussian", "sign"):
        scale = Q(1, positive(p))
    else:
        raise ValueError("unknown law")

    def entry(i, j):
        diag = norm if i == j else 0
        correction = 2 * a[i]**2 if law != "gaussian" and i == j else 0
        return scale * (diag + a[i] * a[j] - correction)

    return Moments(a, _matrix(d, entry))


def _gaussian(indices):
    """Product of normal raw moments, with (-1)!! = 1."""
    counts = Counter(indices).values()
    if any(k % 2 for k in counts):
        return 0
    return prod(prod(range(1, k, 2)) for k in counts)


def _sign_features(slope, d):
    # Multilinear reduction modulo u_i² = 1. Characters are orthonormal.
    features = defaultdict(lambda: [Q(0)] * d)
    for key, a in slope.items():
        mask = 0
        for j in key:
            mask ^= 1 << j
        for i in range(d):
            features[mask ^ (1 << i)][i] += a
    return features


def polynomial(f, point, sigma, p, law, design=None):
    """Exact joint moments, including the dependence induced by a shared D.

    hd samples rows uniformly without replacement and averages over D.
    fixed samples the same way with D = I. sign and gaussian are iid.
    """
    d = len(f.g)
    slope = f.slope(point, sigma)
    positive(p)
    if law == "gaussian":
        mean = tuple(sum((a * _gaussian((*k, i)) for k, a in slope.items()), Q())
                     for i in range(d))

        def entry(i, j):
            raw = sum(a * b * _gaussian((*k, *h, i, j))
                      for k, a in slope.items() for h, b in slope.items())
            return (raw - mean[i] * mean[j]) / p

        return Moments(mean, _matrix(d, entry))

    features = _sign_features(slope, d)
    if law == "sign":
        scale = Q(1, p)
    elif law in ("hd", "fixed"):
        scale = _sampling(p, design, d)
    else:
        raise ValueError("unknown law")

    if law == "fixed":
        def contribution(u):
            s = sum((a * prod(u[i] for i in key) for key, a in slope.items()), Q())
            return tuple(x * s for x in u)

        rows = [contribution(design.row(i)) for i in range(design.n)]
        mean = tuple(sum(col) / design.n for col in zip(*rows))

        def scatter(i, j):
            return scale * (sum(r[i] * r[j] for r in rows) / design.n - mean[i] * mean[j])

        return Moments(mean, _matrix(d, scatter))

    def weight(mask):
        if law == "sign":
            return scale
        # Average product of the selected columns over *all* rows.
        cols = [j for j in range(d) if mask & (1 << j)]
        if design.family == "sylvester":
            xor = 0
            for j in cols:
                xor ^= j
            mu = int(xor == 0)
        else:
            mu = Q(sum(prod(row[j] for j in cols)
                       for row in map(design.row, range(design.n))), design.n)
        return scale + (1 - scale) * mu**2

    mean = tuple(features[0])
    components = [(weight(m), v) for m, v in features.items() if m]
    return Moments(mean, _matrix(d, lambda i, j: sum(
        (w * v[i] * v[j] for w, v in components), Q())))
