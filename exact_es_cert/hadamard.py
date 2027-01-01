"""Unnormalised Hadamard rows, exact paired queries and transpose synthesis."""

from dataclasses import dataclass, field
from fractions import Fraction as Q
from math import isqrt


def rational(value):
    if type(value) not in (int, Q):
        raise TypeError("use int or Fraction")
    return Q(value)


def positive(n):
    if type(n) is not int or n < 1:
        raise ValueError("expected a positive integer")
    return n


def fwht(values):
    """Return the natural-order Sylvester transform in O(n log n) additions."""
    a = [rational(x) for x in values]
    n = positive(len(a))
    if n & (n - 1):
        raise ValueError("length must be a power of two")
    width = 1
    while width < n:
        for start in range(0, n, 2 * width):
            for j in range(start, start + width):
                left, right = a[j], a[j + width]
                a[j] = left + right
                a[j + width] = left - right
        width *= 2
    return tuple(a)


def _paley_order(d):
    # Type I over a prime field. The dimension may be smaller than the order.
    q = max(3, d - 1)
    q += (3 - q) % 4
    while any(q % m == 0 for m in range(3, isqrt(q) + 1, 2)):
        q += 4
    return q + 1


@dataclass(frozen=True)
class Design:
    """The first d columns of an order-n matrix, before the diagonal signs."""

    d: int
    family: str = "sylvester"
    n: int = field(init=False)

    def __post_init__(self):
        positive(self.d)
        if self.family == "sylvester":
            n = 1 << (self.d - 1).bit_length()
        elif self.family == "paley":
            n = _paley_order(self.d)
        else:
            raise ValueError("unknown design")
        object.__setattr__(self, "n", n)

    def row(self, i):
        if type(i) is not int or not 0 <= i < self.n:
            raise ValueError("invalid row index")
        if self.family == "sylvester":
            return tuple(1 - 2 * ((i & j).bit_count() % 2) for j in range(self.d))
        q = self.n - 1
        # A border of ones and the interior character matrix minus I.
        return tuple(1 if i == 0 or j == 0 or pow(j - i, (q - 1) // 2, q) == 1
                     else -1 for j in range(self.d))

    def transpose(self, values):
        """Apply the cropped transpose. Paley matrices need not be symmetric."""
        if len(values) != self.n:
            raise ValueError("expected one weight per padded row")
        if self.family == "sylvester":
            return fwht(values)[:self.d]
        out = [Q(0)] * self.d
        for i, x in enumerate(values):
            for j, sign in enumerate(self.row(i)):
                out[j] += rational(x) * sign
        return tuple(out)


def estimate(f, theta, sigma, design, indices, signs):
    """Evaluate both sides explicitly. Use distinct rows and one shared D."""
    theta = tuple(map(rational, theta))
    sigma = rational(sigma)
    indices = tuple(indices)
    p = positive(len(indices))
    if len(theta) != design.d or sigma <= 0 or len(set(indices)) != p:
        raise ValueError("invalid point, probe scale or repeated row")
    signs = tuple(map(rational, signs))
    if len(signs) != design.d or any(abs(s) != 1 for s in signs):
        raise ValueError("expected d diagonal signs")
    weights = [Q(0)] * design.n
    for i in indices:
        step = tuple(sigma * s * h for s, h in zip(signs, design.row(i)))
        plus = f(tuple(x + t for x, t in zip(theta, step)))
        minus = f(tuple(x - t for x, t in zip(theta, step)))
        weights[i] = rational(plus) - rational(minus)
    projection = design.transpose(weights)
    return tuple(s * y / (2 * sigma * p) for s, y in zip(signs, projection))
