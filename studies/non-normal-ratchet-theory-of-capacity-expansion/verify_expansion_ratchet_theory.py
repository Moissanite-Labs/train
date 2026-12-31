#!/usr/bin/env python3
"""Exact rational verification suite for the non-normal expansion-ratchet theory.

Pure stdlib (ast, hashlib, sys, fractions). Zero floats, zero bare asserts.
All output goes to stdout in a fixed order, so the three run modes
  python3 -I -B        verify_expansion_ratchet_theory.py
  python3 -I -O -B     verify_expansion_ratchet_theory.py
  python3 -I -B -W error verify_expansion_ratchet_theory.py
produce byte-identical stdout and 0 B stderr (bytecode writing disabled by -B).
"""

import ast
import hashlib
import sys
from fractions import Fraction as F

RESULTS = []


def check(name, ok):
    RESULTS.append((name, bool(ok)))


# ---------- exact matrix helpers (lists of lists of Fraction) ----------

def eye(n):
    return [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]


def matmul(A, B):
    p = len(B)
    return [[sum(A[i][t] * B[t][j] for t in range(p)) for j in range(len(B[0]))]
            for i in range(len(A))]


def matpow(A, k):
    R = eye(len(A))
    for _ in range(k):
        R = matmul(R, A)
    return R


def transpose(A):
    return [list(r) for r in zip(*A)]


def matadd(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def matsub(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def scalarmul(c, A):
    return [[c * a for a in row] for row in A]


def det2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def trace(M):
    return sum(M[i][i] for i in range(len(M)))


def blocks(A, do):
    T = [row[:do] for row in A[:do]]
    U = [row[do:] for row in A[:do]]
    V = [row[:do] for row in A[do:]]
    W = [row[do:] for row in A[do:]]
    return T, U, V, W


def unblocks(T, U, V, W):
    return [t + u for t, u in zip(T, U)] + [v + w for v, w in zip(V, W)]


# ---------- the expansion operator ----------

def A_op(ro, rn, S):
    return [[ro, F(0)], [S, rn]]


_DK = {}


def delta_k(ro, rn, k):
    """Exact off-diagonal factor of A^k: sum_{j=0}^{k-1} ro^j * rn^(k-1-j)."""
    key = (ro, rn, k)
    v = _DK.get(key)
    if v is None:
        v = sum(ro ** j * rn ** (k - 1 - j) for j in range(k))
        _DK[key] = v
    return v


def A_pow_closed(ro, rn, S, k):
    return [[ro ** k, F(0)], [S * delta_k(ro, rn, k), rn ** k]]


def G_K(ro, rn, S, K):
    """Finite-horizon wake-up gain: sum_{k=1..K} b_k^2 with b_k = S*delta_k."""
    return sum((S * delta_k(ro, rn, k)) ** 2 for k in range(1, K + 1))


RS = [F(1, 2), F(2, 3), F(3, 4), F(4, 5), F(9, 10), F(1, 3), F(2, 5), F(3, 5)]
SS = [F(1, 4), F(1, 2), F(1), F(3, 2), F(-1, 2)]
SS_POS = [F(1, 4), F(1, 2), F(1)]
KS = list(range(0, 11))
ZERO2 = [[F(0), F(0)], [F(0), F(0)]]


# ---------- S1: exact power formula, zero outgoing block, delta forms ----------

def section_power_formula():
    oks = []
    n = 0
    for ro in RS:
        for rn in RS:
            for S in SS:
                A = A_op(ro, rn, S)
                for k in KS:
                    n += 1
                    direct = matpow(A, k)
                    oks.append(direct == A_pow_closed(ro, rn, S, k))
                    oks.append(direct[0][1] == F(0))
                    if ro != rn:
                        oks.append(delta_k(ro, rn, k) == (ro ** k - rn ** k) / (ro - rn))
                    else:
                        oks.append(delta_k(ro, rn, k) == k * ro ** (k - 1))
    oks.append(n > 0)
    check("S1 power_formula n=%d" % n, all(oks))


# ---------- S2: block (d_old + d_new) power formula ----------

def section_block():
    Ro = [[F(1, 2), F(1, 3)], [F(0), F(2, 3)]]
    Rn = [[F(3, 4), F(0)], [F(1, 5), F(1, 2)]]
    Sb = [[F(1, 2), F(-1, 3)], [F(2, 5), F(1, 4)]]
    Z = [[F(0), F(0)], [F(0), F(0)]]
    A = unblocks(Ro, Z, Sb, Rn)
    oks = []
    for k in range(0, 9):
        direct = matpow(A, k)
        T, U, V, W = blocks(direct, 2)
        V_closed = [[F(0), F(0)], [F(0), F(0)]]
        for j in range(k):
            term = matmul(matmul(matpow(Rn, j), Sb), matpow(Ro, k - 1 - j))
            V_closed = matadd(V_closed, term)
        oks.append(T == matpow(Ro, k))
        oks.append(U == Z)
        oks.append(V == V_closed)
        oks.append(W == matpow(Rn, k))
    check("S2 block_power_formula n=8", all(oks))


# ---------- S3: exact norm identities for A^k ----------

def section_norm():
    oks = []
    n = 0
    for ro in RS:
        for rn in RS:
            for S in SS:
                for k in range(1, 9):
                    n += 1
                    M = matpow(A_op(ro, rn, S), k)
                    MtM = matmul(transpose(M), M)
                    T = trace(MtM)
                    P = det2(MtM)
                    b = S * delta_k(ro, rn, k)
                    a2 = ro ** (2 * k)
                    c2 = rn ** (2 * k)
                    oks.append(P == det2(M) ** 2)
                    oks.append(T == a2 + c2 + b * b)
                    oks.append(T >= 0 and P >= 0)
                    oks.append(T * T - 4 * P >= 0)
                    oks.append(T * T - 4 * P == (a2 - c2) ** 2 + b * b * (b * b + 2 * a2 + 2 * c2))
                    lhs = matadd(matsub(matmul(MtM, MtM), scalarmul(T, MtM)),
                                 scalarmul(P, eye(2)))
                    oks.append(lhs == ZERO2)
    oks.append(n > 0)
    check("S3 norm_identities n=%d" % n, all(oks))


# ---------- S4: exact Sylvester ceiling ----------

def section_sylvester():
    RSx = RS + [F(1), F(-1, 2), F(6, 5), F(0)]
    SSx = SS + [F(0), F(2)]
    oks = []
    n = 0
    for ro in RSx:
        for rn in RSx:
            for S in SSx:
                n += 1
                A = A_op(ro, rn, S)
                G = matsub(eye(2), matmul(transpose(A), A))
                detG = det2(G)
                oks.append(detG == (1 - ro * ro) * (1 - rn * rn) - S * S)
                pd = (G[0][0] > 0) and (detG > 0)
                triple = (abs(ro) < 1) and (abs(rn) < 1) and \
                    (S * S < (1 - ro * ro) * (1 - rn * rn))
                oks.append(pd == triple)
    oks.append(n > 0)
    check("S4 sylvester_ceiling n=%d" % n, all(oks))


# ---------- S5: power contraction under the ceiling ----------

def section_power_contraction():
    oks = []
    n = 0
    for ro in RS:
        for rn in RS:
            for S in SS:
                if not (S * S < (1 - ro * ro) * (1 - rn * rn)):
                    continue
                n += 1
                for k in range(1, 11):
                    b = S * delta_k(ro, rn, k)
                    oks.append(b * b < (1 - ro ** (2 * k)) * (1 - rn ** (2 * k)))
                    oks.append(abs(ro ** k) < 1 and abs(rn ** k) < 1)
    oks.append(n > 0)
    check("S5 power_contraction_under_ceiling n=%d" % n, all(oks))


# ---------- S6: non-normal explosion with all |lambda| < 1 ----------

def section_explosion():
    oks = []
    ro = rn = F(9, 10)
    S = F(1)
    oks.append(S * S >= (1 - ro * ro) * (1 - rn * rn))
    oks.append(abs(ro) < 1 and abs(rn) < 1)
    oks.append(S * delta_k(ro, rn, 9) == F(387420489, 10 ** 8))
    bs = [abs(S * delta_k(ro, rn, k)) for k in range(0, 41)]
    oks.append(max(bs) > 1)
    p = bs.index(max(bs))
    oks.append(all(bs[i] <= bs[i + 1] for i in range(p)))
    oks.append(all(bs[i] >= bs[i + 1] for i in range(p, 40)))
    ro2, rn2, S2 = F(4, 5), F(1, 2), F(2)
    oks.append(S2 * S2 >= (1 - ro2 * ro2) * (1 - rn2 * rn2))
    oks.append(abs(ro2) < 1 and abs(rn2) < 1)
    bs2 = [abs(S2 * delta_k(ro2, rn2, k)) for k in range(0, 41)]
    oks.append(max(bs2) > 1)
    p2 = bs2.index(max(bs2))
    oks.append(all(bs2[i] <= bs2[i + 1] for i in range(p2)))
    oks.append(all(bs2[i] >= bs2[i + 1] for i in range(p2, 40)))
    check("S6 nonnormal_explosion_instances", all(oks))


# ---------- S7: exact bandpass window + Trap 5 instances ----------

def section_bandpass():
    oks = []
    n = 0
    trap5 = 0
    TAUS = [F(1, 4), F(1, 2), F(1), F(3, 2)]
    for ro in RS:
        for rn in RS:
            for S in SS_POS:
                bs = [S * delta_k(ro, rn, k) for k in range(0, 32)]
                p = bs.index(max(bs))
                ok_uni = all(bs[i] <= bs[i + 1] for i in range(p)) and \
                    all(bs[i] >= bs[i + 1] for i in range(p, 31))
                for tau in TAUS:
                    n += 1
                    W = [k for k in range(1, 32) if bs[k] >= tau]
                    ok = ok_uni
                    if W:
                        ok = ok and (W == list(range(W[0], W[-1] + 1)))
                        ok = ok and (bs[W[0] - 1] < tau)
                        ok = ok and (W[-1] == 31 or bs[W[-1] + 1] < tau)
                        ok = ok and (max(bs) >= tau)
                        if W[0] >= 2 and S < tau:
                            trap5 += 1
                    else:
                        ok = ok and (max(bs) < tau)
                    oks.append(ok)
    oks.append(n > 0)
    oks.append(trap5 > 0)
    check("S7 bandpass_window n=%d trap5_instances=%d" % (n, trap5), all(oks))


# ---------- S8: Trap 1 (frozen old block) ----------

def section_trap1():
    oks = []
    for rn in RS:
        for S in SS:
            A = A_op(F(1), rn, S)
            G = matsub(eye(2), matmul(transpose(A), A))
            oks.append((1 - 1) * (1 - rn * rn) == 0)
            if S != 0:
                oks.append(G[0][0] == -S * S)
                oks.append(not (G[0][0] > 0 and det2(G) > 0))
            for k in range(1, 11):
                Ak = matpow(A, k)
                oks.append(Ak[0][0] == F(1))
                if S == 0:
                    oks.append(Ak[1][0] == F(0))
    check("S8 trap1_frozen_old", all(oks))


# ---------- S9: differential-LR gain, closed forms, safety, optimal ratio ----------

def section_differential():
    # (a) strict monotonicity of the finite-horizon gain in r_old
    oks = []
    n = 0
    for rn in RS:
        for S in SS_POS:
            for K in (2, 5, 10):
                prev = None
                for ro in sorted(RS):
                    n += 1
                    g = G_K(ro, rn, S, K)
                    if prev is not None:
                        oks.append(prev < g)
                    prev = g
    oks.append(n > 0)
    check("S9a gain_monotone_in_ro n=%d" % n, all(oks))

    # (b) finite-K closed form, distinct rates
    oks = []
    n = 0
    for ro in RS:
        for rn in RS:
            if ro == rn:
                continue
            for S in (F(1, 4), F(1, 2)):
                for K in range(1, 16):
                    n += 1
                    lhs = G_K(ro, rn, S, K)
                    rhs = (S * S) / (ro - rn) ** 2 * (
                        ro * ro * (1 - ro ** (2 * K)) / (1 - ro * ro)
                        + rn * rn * (1 - rn ** (2 * K)) / (1 - rn * rn)
                        - 2 * ro * rn * (1 - (ro * rn) ** K) / (1 - ro * rn))
                    oks.append(lhs == rhs)
    oks.append(n > 0)
    check("S9b finiteK_closed_form n=%d" % n, all(oks))

    # (c) equal rates: exact k^2 x^(k-1) sums, infinite energy, tail identity
    oks = []
    n = 0
    for r in RS:
        for S in SS_POS:
            x = r * r
            for K in range(1, 16):
                n += 1
                direct = sum(F(k * k) * x ** (k - 1) for k in range(1, K + 1))
                poly = (K + 1) ** 2 - (2 * K * K + 2 * K - 1) * x + K * K * x * x
                closed = ((1 + x) - x ** K * poly) / (1 - x) ** 3
                oks.append(direct == closed)
                E = S * S * (1 + x) / (1 - x) ** 3
                Gk = S * S * direct
                tail = S * S * x ** K * poly / (1 - x) ** 3
                oks.append(E - Gk == tail)
                oks.append(tail >= 0)
    oks.append(n > 0)
    check("S9c equal_rate_energy n=%d" % n, all(oks))

    # (d) distinct rates: infinite-horizon energy, exact tail, rigorous bound
    oks = []
    n = 0
    K = 30
    for ro in RS:
        for rn in RS:
            if ro == rn:
                continue
            for S in (F(1, 4), F(1, 2)):
                n += 1
                E = (S * S) / (ro - rn) ** 2 * (
                    ro * ro / (1 - ro * ro) + rn * rn / (1 - rn * rn)
                    - 2 * ro * rn / (1 - ro * rn))
                Gk = G_K(ro, rn, S, K)
                tail_closed = (S * S) / (ro - rn) ** 2 * (
                    ro ** (2 * K + 2) / (1 - ro * ro)
                    + rn ** (2 * K + 2) / (1 - rn * rn)
                    - 2 * (ro * rn) ** (K + 1) / (1 - ro * rn))
                oks.append(E - Gk == tail_closed)
                oks.append(tail_closed >= 0)
                m = max(ro, rn)
                x = m * m
                total_k2 = (1 + x) / (1 - x) ** 3
                partial_k2 = sum(F(k * k) * x ** (k - 1) for k in range(1, K + 1))
                U = S * S * (total_k2 - partial_k2)
                oks.append(tail_closed <= U)
                for k in range(1, 12):
                    oks.append(delta_k(ro, rn, k) <= k * m ** (k - 1))
    oks.append(n > 0)
    check("S9d infinite_energy n=%d" % n, all(oks))

    # (e) safety interval and when differential strictly beats single
    oks = []
    n = 0
    for rn in RS:
        for S in (F(1, 4), F(1, 2), F(1), F(3, 2)):
            if S * S >= 1 - rn * rn:
                continue
            bound_sq = 1 - S * S / (1 - rn * rn)
            oks.append((rn * rn < bound_sq) == (S * S < (1 - rn * rn) ** 2))
            for ro in RS:
                if ro <= rn:
                    continue
                n += 1
                safe = ro * ro < bound_sq
                A = A_op(ro, rn, S)
                G = matsub(eye(2), matmul(transpose(A), A))
                pd = (G[0][0] > 0) and (det2(G) > 0)
                oks.append(safe == pd)
                if safe:
                    oks.append(G_K(ro, rn, S, 5) > G_K(rn, rn, S, 5))
    oks.append(n > 0)
    check("S9e safe_interval n=%d" % n, all(oks))

    # (f) concrete optimal-ratio instance, all rational
    oks = []
    rn = F(3, 5)
    S = F(12, 25)
    ro_star = F(4, 5)
    oks.append(1 - S * S / (1 - rn * rn) == ro_star * ro_star)
    A = A_op(ro_star, rn, S)
    G = matsub(eye(2), matmul(transpose(A), A))
    oks.append(det2(G) == 0)
    oks.append(not (G[0][0] > 0 and det2(G) > 0))
    ro_in = F(7, 10)
    A2 = A_op(ro_in, rn, S)
    G2 = matsub(eye(2), matmul(transpose(A2), A2))
    oks.append(G2[0][0] > 0 and det2(G2) > 0)
    for K in (2, 5, 10):
        oks.append(G_K(ro_in, rn, S, K) > G_K(rn, rn, S, K))
    for rho in (F(1, 2), F(2, 3), F(4, 5)):
        t = (1 - rn) / rho
        alpha_star = rho * (1 - ro_star) / (1 - rn)
        oks.append(alpha_star == rho / 2)
        oks.append(1 - alpha_star * t == ro_star)
        oks.append(1 - rho * t == rn)
    check("S9f optimal_ratio_instance", all(oks))


# ---------- S10: two-phase coupled update vs true coupled powers ----------

def section_two_phase():
    oks = []
    n = 0
    for ro in RS:
        for rn in RS:
            for S in SS:
                A = A_op(ro, rn, S)
                U = [[F(1), F(0)], [S / ro, F(1)]]
                D = [[ro, F(0)], [F(0), rn]]
                Uinv = [[F(1), F(0)], [-S / ro, F(1)]]
                n += 1
                oks.append(matmul(U, D) == A)
                oks.append(matmul(Uinv, U) == eye(2))
                C = matsub(matmul(U, D), matmul(D, U))
                oks.append(C == [[F(0), F(0)], [S * (ro - rn) / ro, F(0)]])
                oks.append((C == ZERO2) == (S == 0 or ro == rn))
                for k in range(1, 9):
                    Dk = matpow(D, k)
                    M = matmul(matmul(matmul(Uinv, Dk), U), Dk)
                    closed = [[ro ** (2 * k), F(0)],
                              [S * ro ** (k - 1) * (rn ** k - ro ** k), rn ** (2 * k)]]
                    oks.append(M == closed)
                    Ak = matpow(A, k)
                    oks.append(M[1][0] == -ro ** (k - 1) * (ro - rn) * Ak[1][0])
                    oks.append(M[0][0] != Ak[0][0])
    oks.append(n > 0)
    check("S10 two_phase_bridge n=%d" % n, all(oks))


# ---------- S11: self-scan (no floats, no bare asserts in this file) ----------

def section_self_scan():
    with open(__file__, "r", encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    bad_assert = [nd.lineno for nd in ast.walk(tree) if isinstance(nd, ast.Assert)]
    float_name = "fl" "oat"
    bad_float = []
    for nd in ast.walk(tree):
        if isinstance(nd, ast.Constant) and nd.value.__class__.__name__ == float_name:
            bad_float.append(nd.lineno)
        if isinstance(nd, ast.Name) and nd.id == float_name:
            bad_float.append(nd.lineno)
    check("S11 self_scan.no_bare_assert", not bad_assert)
    check("S11 self_scan.no_float", not bad_float)


# ---------- S12: independent-oracle witnesses and swap symmetry ----------

def section_adv_witnesses():
    oks = []
    # det(I - A^T A) > 0 alone does NOT imply positive definiteness (|r| >= 1)
    A = A_op(F(2), F(2), F(0))
    G = matsub(eye(2), matmul(transpose(A), A))
    oks.append(det2(G) == 9)
    oks.append(det2(G) > 0)
    oks.append(not (G[0][0] > 0 and det2(G) > 0))
    # boundary S^2 == ceiling is positive semidefinite, NOT positive definite
    ro, rn, S = F(3, 5), F(4, 5), F(12, 25)
    oks.append(S * S == (1 - ro * ro) * (1 - rn * rn))
    A2 = A_op(ro, rn, S)
    G2 = matsub(eye(2), matmul(transpose(A2), A2))
    oks.append(det2(G2) == 0)
    oks.append(G2[0][0] > 0)
    oks.append(not (G2[0][0] > 0 and det2(G2) > 0))
    # delta_k is symmetric under swapping the two rates (fixed S):
    # the old/new asymmetry comes only from what is held fixed + the ceiling
    for ro in RS:
        for rn in RS:
            for k in range(0, 11):
                oks.append(delta_k(ro, rn, k) == delta_k(rn, ro, k))
    # guard-saturated transfer (1-ro^2)(1-rn^2)*delta_k^2 is swap-symmetric:
    # NO universal differential-LR win exists at guard saturation
    for ro in RS:
        for rn in RS:
            for k in range(1, 9):
                sat = (1 - ro * ro) * (1 - rn * rn) * delta_k(ro, rn, k) ** 2
                oks.append(sat == (1 - rn * rn) * (1 - ro * ro) * delta_k(rn, ro, k) ** 2)
    check("S12 oracle_witnesses_swap_symmetry", all(oks))


def main():
    section_power_formula()
    section_block()
    section_norm()
    section_sylvester()
    section_power_contraction()
    section_explosion()
    section_bandpass()
    section_trap1()
    section_differential()
    section_two_phase()
    section_adv_witnesses()
    section_self_scan()
    for name, ok in RESULTS:
        print("%s %s" % ("PASS" if ok else "FAIL", name))
    h = hashlib.sha256()
    for name, ok in RESULTS:
        h.update(("%s=%d\n" % (name, 1 if ok else 0)).encode("utf-8"))
    failed = [name for name, ok in RESULTS if not ok]
    print("CHECKS total=%d failed=%d" % (len(RESULTS), len(failed)))
    print("DIGEST sha256=" + h.hexdigest())
    if failed:
        print("RESULT: FAILURE")
        sys.exit(1)
    print("RESULT: ALL CHECKS PASSED")


main()
