"""Frozen state and KV reuse for one causal, unnormalized polynomial attention head."""

from dataclasses import dataclass
from fractions import Fraction as Q
import math
import struct

from silitrain.es_core import verify_prefix_hoist_exact

from .hadamard import rational


Number = int | Q | float
State = tuple[Number, Number, Number]


def _f32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def _integer(x):
    if type(x) is not int:
        raise ValueError("integer arithmetic requires integer inputs")
    return x


_CAST = {"integer": _integer, "rational": rational, "float32": _f32, "float64": float}


def ulps(a: float, b: float, precision: str) -> int:
    """Distance in finite IEEE encodings, counting the two signed zeros separately."""
    fmt = {"float32": ">f", "float64": ">d"}[precision]
    sign = 1 << (8 * struct.calcsize(fmt) - 1)

    def rank(x):
        raw = struct.pack(fmt, x)
        if not math.isfinite(struct.unpack(fmt, raw)[0]):
            raise ValueError("nonfinite output")
        bits = int.from_bytes(raw, "big")
        return ~bits if bits & sign else bits - sign

    return abs(rank(a) - rank(b))


def _project(tokens, weights, cast):
    a, b, c = map(cast, weights)
    states = []
    for x in map(cast, tokens):
        h = cast(x + cast(a * x))
        states.append((h, cast(b * h), cast(c * h)))
    return tuple(states)


@dataclass(frozen=True)
class Prefix:
    tokens: tuple
    weights: tuple
    precision: str
    states: tuple[State, ...]


def capture(tokens, weights, precision: str) -> Prefix:
    tokens, weights = tuple(tokens), tuple(weights)
    states = _project(tokens, weights, _CAST[precision])
    return Prefix(tokens, weights, precision, states)


def _same(left, right, precision):
    cast = _CAST[precision]
    if precision.startswith("float"):
        return len(left) == len(right) and all(ulps(a, b, precision) == 0 for a, b in zip(left, right))
    return tuple(map(cast, left)) == right


def evaluate(tokens, weights, gains, precision: str, cache: Prefix | None = None):
    """Only the query and output gains may change downstream of the cache."""
    tokens, weights = tuple(tokens), tuple(weights)
    cast = _CAST[precision]
    if cache is None:
        states = _project(tokens, weights, cast)
    else:
        n = len(cache.tokens)
        if (
            precision != cache.precision
            or not _same(tokens[:n], cache.tokens, precision)
            or not _same(weights, cache.weights, precision)
        ):
            raise ValueError("stale prefix")
        states = cache.states + _project(tokens[n:], weights, cast)

    query, out = map(cast, gains)
    result = []
    for i, (h, _, _) in enumerate(states):
        q = cast(query * h)
        context = cast(0)
        for _, k, v in states[:i + 1]:
            score = cast(q * k)
            mass = cast(1 + cast(score * score))
            context = cast(context + cast(mass * v))
        result.append(cast(h + cast(out * context)))
    return tuple(result)


def report() -> dict:
    prefix = (1, -2, 3)
    results = {}
    for precision in _CAST:
        integer = precision == "integer"
        weights = (1, 3, -2) if integer else (Q(1, 8), Q(2, 3), Q(-7, 11))
        sigma = 1 if integer else Q(1, 16)
        cache = capture(prefix, weights, precision)
        worst = count = 0
        for s, t in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            gains = (2 + s * sigma, -2 + t * sigma)
            for tail in ((-1, 4), (2, 0, -3)):
                args = (prefix + tail, weights, gains, precision)
                full = evaluate(*args)
                reused = evaluate(*args, cache=cache)
                for a, b in zip(full, reused, strict=True):
                    distance = ulps(a, b, precision) if precision.startswith("float") else abs(a - b)
                    worst = max(worst, distance)
                    count += 1
        if worst:
            raise ArithmeticError(f"{precision} prefix drift")
        metric = "max_ulp" if precision.startswith("float") else "max_residual"
        results[precision] = {"outputs": count, metric: worst}
    stack = verify_prefix_hoist_exact(
        n_layers=5, n_prefix_layers=2, n_members=4, batch_size=2, dim=4,
    )
    results["residual_stack"] = Q(stack["max_abs_diff"])
    return results
