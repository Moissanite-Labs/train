"""Single-site C changes exercised by dense reference and rejection tests."""

_PATH = "csrc/orthogonal_es_avx512.c"


def _edit(test, old, new):
    return _PATH, old, new, f"tests.test_c_engine.EngineTests.test_{test}"


# Keep checked arithmetic itself, then ignore its status. The builtins specify
# the truncated output even on overflow, so this mutation never invokes signed UB.
MUTANTS = [
    _edit("overflow", f"if (__builtin_{op}_overflow(a, b, &y))\n        overflow();",
          f"(void)__builtin_{op}_overflow(a, b, &y);")
    for op in ("add", "sub", "mul")
] + [
    _edit("overflow", "!isfinite(denominator) || !isfinite(scale)", "!isfinite(scale)"),
    _edit("quadratic", "q->sign[i] * walsh(row, i)", "walsh(row, i)"),
    _edit("quadratic", "2 * (i128)q->linear[i]", "(i128)q->linear[i]"),
    _edit("quadratic", "twice_value(&q, r, -1)", "twice_value(&q, r, 1)"),
    _edit("quadratic", "v[r] = sub(pos, neg)", "v[r] = add(pos, neg)"),
    _edit("quadratic", "v[i] = add(a, b)", "v[i] = sub(a, b)"),
    _edit("quadratic", "v[i + h] = sub(a, b)", "v[i + h] = sub(b, a)"),
    _edit("quadratic", "(i128)4 * q.sigma * n", "(i128)2 * q.sigma * n"),
    _edit("quadratic", "(v[i] / divisor) * q.sign[i]", "(v[i] / divisor)"),
    _edit("fwht", "v[i] = a + b;", "v[i] = a - b;"),
    _edit("fwht", "v[i + h] = a - b;", "v[i + h] = b - a;"),
    _edit("step", "v[r] = pos - neg;", "v[r] = pos + neg;"),
    _edit("step", "2.0 * sigma * pairs", "1.0 * sigma * pairs"),
    _edit("step", "theta[i] += scale * (sign[i] * v[i]);", "theta[i] += scale * (sign[0] * v[i]);"),
    _edit("rollout", "walsh(row, i) > 0 ? d[i] : -d[i]", "walsh(row, i) > 0 ? -d[i] : d[i]"),
    _edit("rollout", "double b = theta[i] - delta;", "double b = theta[i] + delta;"),
    _edit("rollout", "return pos - neg;", "return neg - pos;"),
    _edit("invalid", "if (q.sigma <= 0)", "if (q.sigma == 0)"),
    _edit("invalid", "if (j < i && q.h[i][j] != q.h[j][i])",
          "if (j == i && q.h[i][j] != q.h[j][i])"),
    _edit("invalid", "if (used[r])", "if (used[r] > 1)"),
    _edit("invalid", "if (errno || *end || x < INT64_MIN", "if (*end || x < INT64_MIN"),
]


AVX_MUTANTS = [
    _edit("fwht", "h == 1 ? 0xaa", "h == 1 ? 0x55"),
    _edit("fwht", "h == 2 ? 0xcc", "h == 2 ? 0x33"),
    _edit("fwht", "_mm512_sub_pd(a, b)", "_mm512_sub_pd(b, a)"),
    _edit("step", "_mm512_add_pd(x, _mm512_mul_pd(alpha, g))",
          "_mm512_sub_pd(x, _mm512_mul_pd(alpha, g))"),
    _edit("step", "_mm512_loadu_pd(sign + i)", "_mm512_set1_pd(*sign)"),
    _edit("rollout", "walsh(row, i) > 0 ? mask : ~mask", "walsh(row, i) > 0 ? mask : 0u"),
]
