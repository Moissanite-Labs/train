"""Compare standalone binaries with dense rational arithmetic and no shared kernels."""

from __future__ import annotations

from fractions import Fraction as Q
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "csrc" / "orthogonal_es_avx512.c"
OPT = ("-O3",)
SAN = ("-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer",
       "-fno-sanitize-recover=all", "-no-pie")


def _compile(folder, name, flags):
    binary = Path(folder) / name
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", *flags,
                    SOURCE, "-lm", "-o", binary], check=True, timeout=60)
    return binary


def _run(cmd, operation, values=(), status=0):
    proc = subprocess.run(
        [*cmd, operation], input=" ".join(map(str, values)) + "\n",
        capture_output=True, text=True, timeout=15,
        env={**os.environ, "ASAN_OPTIONS": "halt_on_error=1:detect_leaks=1",
             "UBSAN_OPTIONS": "halt_on_error=1"},
    )
    if (proc.returncode != status or (status == 0 and proc.stderr)
            or (status != 0 and proc.stdout)
            or (status == 3 and "overflow" not in proc.stderr.lower())):
        raise AssertionError(
            f"{cmd} {operation} {values[:10]} expected status {status}, "
            f"got {proc.returncode}, stdout {proc.stdout[:200]!r}, stderr {proc.stderr[:500]!r}"
        )
    return proc.stdout.split()


def _row(n, k):
    # Build one row by Kronecker products, without using a transform.
    entries = [1]
    while len(entries) < n:
        entries = entries + ([-a for a in entries] if k % 2 else entries)
        k //= 2
    return entries


def _fwht_cases():
    for n in (1, 2, 4, 8, 16, 32, 64, 128):
        signal = [(i * 29 + i * i) % 103 - 57 for i in range(n)]
        dense = [sum(x * h for x, h in zip(signal, _row(n, k))) for k in range(n)]
        yield [n, *(x / 128 for x in signal)], [Q(x, 128) for x in dense]
    # Sparse signals permit an independent O(n) check even at benchmark sizes.
    for n in (4096, 65536):
        signal = [0] * n
        signal[53] = 7
        signal[n - 3] = -4
        yield [n, *signal], [7*x - 4*y for x, y in zip(_row(n, 53), _row(n, n - 3))]


def _signs(n):
    return [-1 if i * i % 13 in (0, 3, 4) else 1 for i in range(n)]


def _step_cases():
    # Small dyadic data keep all intermediates exactly representable in binary64.
    for n, pairs in ((1, 1), (4, 2), (8, 8), (16, 4), (32, 3), (64, 64), (128, 16),
                     (4096, 8), (65536, 8)):
        theta = [((i * 17) % 53) * 2 - 49 for i in range(n)]
        signs = _signs(n)
        observations = []
        total = [0] * n
        for j in range(pairs):
            row = (n - 1 - 13*j) % n
            pos, neg = (j * 5 + 1) % 17 - 9, (j * j + 3) % 19 - 7
            observations.extend((row, pos / 64, neg / 64))
            for i, h in enumerate(_row(n, row)):
                total[i] += (pos - neg) * h * signs[i]
        eta, sigma = Q(3, 16), Q(1, 8)
        scale = eta / (2 * sigma * pairs * 64)
        yield ([n, pairs, float(sigma), float(eta), *(x / 4096 for x in theta),
                *signs, *observations],
               [Q(x, 4096) + scale * y for x, y in zip(theta, total)])


def _rollout_cases():
    # The benchmark maximizes -||x||². Evaluate both rewards as integers
    # in units of 1/128² before applying the finite-difference normalization.
    units = 128
    eta, sigma = Q(1, 8192), Q(1, units)
    for n, pairs in ((4, 2), (8, 8), (32, 32), (64, 32), (4096, 32)):
        theta = [(17 * i) % 31 - 15 for i in range(n)]
        signs = _signs(n)
        rows = [(5 + 11 * j) % n for j in range(pairs)]
        total = [0] * n
        for row in rows:
            u = [a * b for a, b in zip(_row(n, row), signs)]
            plus = -sum((x + a)**2 for x, a in zip(theta, u))
            minus = -sum((x - a)**2 for x, a in zip(theta, u))
            total = [s + (plus - minus) * a for s, a in zip(total, u)]
        scale = eta / (2 * sigma * pairs * units**2)
        result = [Q(x, units) + scale * y for x, y in zip(theta, total)]
        if pairs == n and result != [Q(x, units) * (1 - 2 * eta) for x in theta]:
            raise AssertionError("full block failed to recover the analytic update")
        yield [n, pairs, float(sigma), float(eta), *(x / units for x in theta),
               *signs, *rows], result


def _quadratic_cases():
    # Check the C result against both dense paired differences and the analytic gradient.
    def example(theta, g, hessian, sigma):
        n = len(theta)
        signs = _signs(n)

        def product(x):
            return [sum(a * b for a, b in zip(row, x)) for row in hessian]

        def objective(x):
            return sum(Q(a * b, 2) + a * c for a, b, c in zip(x, product(x), g))

        total = [Q(0)] * n
        for k in range(n):
            u = [a * b for a, b in zip(_row(n, k), signs)]
            plus = objective([x + sigma * a for x, a in zip(theta, u)])
            minus = objective([x - sigma * a for x, a in zip(theta, u)])
            total = [s + (plus - minus) * a / (2 * sigma * n) for s, a in zip(total, u)]
        gradient = [a + b for a, b in zip(product(theta), g)]
        if total != gradient:
            raise AssertionError("dense quadratic reference failed")
        return [n, sigma, *theta, *g, *signs, *(v for row in hessian for v in row)], gradient

    for n in (1, 2, 4, 8, 16, 32):
        yield example([(5*i + 1) % 13 - 8 for i in range(n)],
                      [(i*i + 3) % 17 - 4 for i in range(n)],
                      [[(i*j + i + j) % 11 - 5 for j in range(n)] for i in range(n)], 3)
    yield example([3], [(1 << 63) - 1], [[1 << 55]], 1)
    yield example([-(1 << 63)], [1], [[0]], 1)
    yield example([1 << 31], [-3], [[-(1 << 51)]], 17)


_CASES = {"fwht": _fwht_cases, "step": _step_cases,
          "rollout": _rollout_cases, "quad": _quadratic_cases}


def _parity(binaries, operation):
    digest = hashlib.sha256()
    count = 0
    for values, expected in _CASES[operation]():
        if operation == "quad":
            reference = [str(x) for x in expected]
        else:
            if any(float(x) != x for x in expected):
                raise AssertionError("reference requires rounding")
            reference = [float(x).hex() for x in expected]
        for binary in binaries:
            for cmd in ((binary, "--scalar"), (binary,)):
                output = _run(cmd, operation, values)
                observed = output if operation == "quad" else [float.fromhex(x).hex() for x in output]
                if len(observed) != len(reference):
                    raise AssertionError(f"{cmd} {operation} returned {len(observed)} entries")
                for i, (a, b) in enumerate(zip(observed, reference)):
                    if a != b:
                        raise AssertionError(f"{cmd} {operation} n={len(expected)} [{i}] {a} != {b}")
        digest.update((" ".join(observed) + "\n").encode())
        count += len(reference)
    return {"coordinates": count, "sha256": digest.hexdigest()}


def _backend(binary):
    if _run((binary, "--scalar"), "backend") != ["scalar"]:
        raise AssertionError("scalar override was ignored")
    backend, = _run((binary,), "backend")
    if backend not in ("scalar", "avx512"):
        raise AssertionError(f"invalid backend {backend}")
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file() and "avx512f" in cpuinfo.read_text().split() and backend != "avx512":
        raise AssertionError("host advertises AVX-512F but vector dispatch is off")
    return backend


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        cls.evidence = {}
        cls.binaries = [_compile(work.name, "fast", OPT)]
        if os.environ.get("ES_MUTATION") != "1":
            cls.binaries.append(_compile(work.name, "sanitized", SAN))

    def test_dispatch(self):
        selected = {_backend(binary) for binary in self.binaries}
        self.assertEqual(len(selected), 1)
        self.evidence["backend"] = selected.pop()

    def test_fwht(self):
        self.evidence["fwht"] = _parity(self.binaries, "fwht")

    def test_step(self):
        self.evidence["step"] = _parity(self.binaries, "step")

    def test_rollout(self):
        self.evidence["rollout"] = _parity(self.binaries, "rollout")

    def test_quadratic(self):
        self.evidence["quad"] = _parity(self.binaries, "quad")

    def _rejections(self, cases, status):
        for binary in self.binaries:
            for op, values in cases:
                with self.subTest(operation=op, values=values):
                    _run((binary,), op, values.split(), status)

    def test_overflow(self):
        m = 1 << 62
        top = (1 << 63) - 1
        self._rejections([
            ("quad", f"1 1 {m} 0 1 {m}"),
            ("quad", f"1 {top} 0 {top} -1 0"),
            ("quad", f"2 {m} 0 0 {m} 0 1 1 0 0 0 0"),
            ("quad", f"2 {m} 0 0 0 {m} 1 1 0 0 0 0"),
            ("fwht", "2 1e308 1e308"),
            ("fwht", "2 1e308 -1e308"),
            ("step", "1 1 1 1e308 1e308 1 0 2 0"),
            ("step", "1 1 1e308 1 0 1 0 2 0"),
            ("step", "1 1 1 1 0 1 0 1e308 -1e308"),
            ("rollout", "1 1 1 1 1e200 1 0"),
        ], 3)

    def test_invalid(self):
        self._rejections([
            ("fwht", "0"), ("fwht", "3 1 2 3"), ("fwht", "2097152"),
            ("fwht", "2 0"), ("fwht", "1 nan"), ("fwht", "1 inf"),
            ("fwht", "1 0 0"), ("fwht", "1 1e-5000"), ("fwht", "1 0abc"),
            ("step", "1 1 0 1 1 1 0 1 1"), ("step", "1 1 -1 1 1 1 0 1 1"),
            ("step", "1 1 nan 1 1 1 0 1 1"), ("step", "1 1 1 inf 1 1 0 1 1"),
            ("step", "1 0 1 1 0 1"), ("step", "1 2 1 1 0 1 0 1 0 0 1 0"),
            ("step", "1 1 1 1 0 2 0 1 0"), ("step", "1 1 1 1 0 1 1 1 0"),
            ("step", "2 2 1 1 0 0 1 -1 0 0 0 0 1 1"),
            ("step", "1 1 1 1 nan 1 0 1 0"), ("step", "1 1 1 1 0 1 0 1 inf"),
            ("rollout", "2 2 1 1 0 0 1 -1 0 0"), ("rollout", "1 1 1 1 0 1 1"),
            ("quad", "1 0 0 1 1 1"), ("quad", "1 -1 0 1 1 1"),
            ("quad", "1 1 0 1 0 1"), ("quad", f"1 1 {1 << 63} 0 1 0"),
            ("quad", "2 1 0 0 0 0 1 -1 1 2 3 4"), ("quad", "256 1"),
        ], 2)


if __name__ == "__main__":
    unittest.main()
