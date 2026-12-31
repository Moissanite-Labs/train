#!/usr/bin/env python3
"""Independent exact oracle and falsifier for block-triangular non-normal
expansion-ratchet claims. Pure stdlib; exact int/Fraction arithmetic only.
Zero bare asserts. Zero float literals. A matched null accompanies every
claim. Deterministic output: byte-identical across isolated, optimized,
and warnings-as-errors interpreter modes. NO_FORCED_LINK: this oracle
proves exact linear-algebraic statements only; no nonlinear
training-dynamics claim is derived or implied herein.
"""
import re
import sys
from fractions import Fraction as F

RESULTS = []


def check(tag, name, ok, detail=""):
    RESULTS.append((tag, name, bool(ok), str(detail)))


def mat_mul(X, Y):
    rows = len(X)
    inner = len(Y)
    cols = len(Y[0])
    out = []
    for i in range(rows):
        row = []
        for j in range(cols):
            acc = F(0)
            for t in range(inner):
                acc += X[i][t] * Y[t][j]
            row.append(acc)
        out.append(tuple(row))
    return tuple(out)


def mat_pow(A, k):
    n = len(A)
    R = tuple(tuple(F(1) if i == j else F(0) for j in range(n)) for i in range(n))
    for _ in range(k):
        R = mat_mul(R, A)
    return R


def det2(M):
    return M[0][0] * M[1][1] - M[0][1] * M[1][0]


def pd2(M):
    # symmetric 2x2 positive definite via leading principal minors
    return M[0][0] > 0 and det2(M) > 0


def op_A(r1, r2, S):
    return ((r1, F(0)), (S, r2))


def gram(r1, r2, S):
    # I - A^T A for A = [[r1, 0], [S, r2]]
    A = op_A(r1, r2, S)
    At = ((A[0][0], A[1][0]), (A[0][1], A[1][1]))
    AtA = mat_mul(At, A)
    one = F(1)
    return ((one - AtA[0][0], -AtA[0][1]), (-AtA[1][0], one - AtA[1][1]))


def ceiling(r1, r2):
    return (F(1) - r1 * r1) * (F(1) - r2 * r2)


def offdiag_factor(r1, r2, k):
    # exact (2,1) entry of A^k with S factored out
    if r1 == r2:
        return F(k) * r1 ** (k - 1)
    return (r1 ** k - r2 ** k) / (r1 - r2)


def G_sat(r1, r2, k):
    # guard-saturated squared k-step incoming transfer (supremum over
    # admissible S of ||A^k e_1||^2 contribution of the shear term)
    f = offdiag_factor(r1, r2, k)
    return ceiling(r1, r2) * f * f


def col1_norm2(M):
    return M[0][0] * M[0][0] + M[1][0] * M[1][0]


R_ID = [F(1, 4), F(1, 2), F(3, 4), F(5, 4), F(2)]
S_ID = [F(0), F(1, 2), F(1), F(3, 2), F(2)]
R_VALID = [F(0), F(1, 4), F(1, 2), F(3, 4), F(9, 10), F(-1, 2), F(-9, 10)]
R_ANY = R_VALID + [F(5, 4), F(2), F(-5, 4)]
S_GRID = [F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(5, 4), F(3, 2), F(2),
          F(-1, 2), F(-3, 4), F(4, 5), F(7, 10), F(3, 5)]

NULLPAIRS = []


def nullpair(claim, null):
    NULLPAIRS.append((claim, null))


def main():
    # ---- C1: exact determinant identity (claim) ----
    # det(I - A^T A) = (1 - r1^2 - S^2)(1 - r2^2) - (S r2)^2
    #               = (1 - r1^2)(1 - r2^2) - S^2
    # Per-variable degree is 2 in each of r1, r2, S; a 5-point grid per
    # variable therefore PROVES the polynomial identity, not just samples it.
    bad = 0
    total = 0
    struct_bad = 0
    for r1 in R_ID:
        for r2 in R_ID:
            for S in S_ID:
                total += 1
                G = gram(r1, r2, S)
                if det2(G) != ceiling(r1, r2) - S * S:
                    bad += 1
                if G[0][0] != F(1) - r1 * r1 - S * S:
                    struct_bad += 1
                if G[0][1] != -S * r2 or G[1][0] != -S * r2:
                    struct_bad += 1
                if G[1][1] != F(1) - r2 * r2:
                    struct_bad += 1
    check("claim", "C1.det_identity_exact", bad == 0 and struct_bad == 0,
          "points=%d bad=%d struct_bad=%d (per-var degree 2 < grid 5: proven)"
          % (total, bad, struct_bad))
    nullpair("C1 det identity",
             "null: any deviation on the 125-point grid would falsify it")

    # ---- C2: Sylvester ceiling equivalence under |r_i| < 1 (claim) ----
    bad = 0
    total = 0
    for r1 in R_VALID:
        for r2 in R_VALID:
            for S in S_GRID:
                total += 1
                if pd2(gram(r1, r2, S)) != (S * S < ceiling(r1, r2)):
                    bad += 1
    check("claim", "C2.ceiling_iff_pd_under_unit_eigs", bad == 0,
          "points=%d bad=%d" % (total, bad))
    nullpair("C2 ceiling iff PD",
             "null: C2c too-strict and too-loose candidate ceilings")

    # ---- C2b: boundary exactness (claim) ----
    r1b, r2b = F(3, 5), F(4, 5)
    ceil_b = ceiling(r1b, r2b)  # 144/625 = (12/25)^2
    S_eq = F(12, 25)
    S_below = F(479, 1000)
    S_above = F(481, 1000)
    ok_eq = (S_eq * S_eq == ceil_b) and (det2(gram(r1b, r2b, S_eq)) == 0) \
        and (not pd2(gram(r1b, r2b, S_eq)))
    ok_below = (S_below * S_below < ceil_b) and pd2(gram(r1b, r2b, S_below))
    ok_above = (S_above * S_above > ceil_b) and (not pd2(gram(r1b, r2b, S_above)))
    check("claim", "C2b.boundary_semidefinite_not_pd",
          ok_eq and ok_below and ok_above,
          "ceiling=%s S_eq^2=%s det_at_eq=%s" % (ceil_b, S_eq * S_eq,
                                                 det2(gram(r1b, r2b, S_eq))))

    # ---- C2c: matched nulls: wrong candidate ceilings (nulls) ----
    # too-strict null: S^2 < 1 - r1^2 - r2^2 rejects a genuinely PD point
    rs = F(3, 5)
    strict_cand = F(1) - rs * rs - rs * rs
    s_strict = F(3, 5)
    ok_strict_null = (s_strict * s_strict > strict_cand) \
        and (s_strict * s_strict < ceiling(rs, rs)) \
        and pd2(gram(rs, rs, s_strict))
    check("null", "C2c.null_too_strict_ceiling_falsified", ok_strict_null,
          "cand=%s S^2=%s true_ceiling=%s pd=%s"
          % (strict_cand, s_strict * s_strict, ceiling(rs, rs),
             pd2(gram(rs, rs, s_strict))))
    # too-loose null: S^2 < 1 - r1^2 r2^2 admits a non-PD point
    rl = F(1, 2)
    loose_cand = F(1) - rl * rl * rl * rl
    s_loose = F(4, 5)
    ok_loose_null = (s_loose * s_loose < loose_cand) \
        and (s_loose * s_loose > ceiling(rl, rl)) \
        and (not pd2(gram(rl, rl, s_loose)))
    check("null", "C2c.null_too_loose_ceiling_falsified", ok_loose_null,
          "cand=%s S^2=%s true_ceiling=%s pd=%s det=%s"
          % (loose_cand, s_loose * s_loose, ceiling(rl, rl),
             pd2(gram(rl, rl, s_loose)), det2(gram(rl, rl, s_loose))))
    nullpair("C2 exact ceiling is tight",
             "nulls: too-strict candidate (rejects valid PD) and "
             "too-loose candidate (admits non-PD) both falsified")

    # ---- C3: det > 0 does NOT imply PD in general (falsification) ----
    witnesses = []
    for r1 in R_ANY:
        for r2 in R_ANY:
            for S in S_GRID:
                G = gram(r1, r2, S)
                if det2(G) > 0 and not pd2(G):
                    witnesses.append((r1, r2, S, det2(G)))
    check("falsification", "C3.det_pos_not_sufficient_counterexample",
          len(witnesses) >= 1,
          "count=%d first=%s" % (len(witnesses),
                                 witnesses[0] if witnesses else "none"))
    # matched repair: under |r_i| < 1 no such point exists on the grid
    bad_repair = 0
    for r1 in R_VALID:
        for r2 in R_VALID:
            for S in S_GRID:
                G = gram(r1, r2, S)
                if det2(G) > 0 and not pd2(G):
                    bad_repair += 1
    check("claim", "C3b.repair_under_unit_eigs", bad_repair == 0,
          "bad=%d (det>0 implies PD once |r1|,|r2|<1)" % bad_repair)
    nullpair("C3 det>0 sufficiency",
             "null: counterexample scan with |r_i| >= 1 admitted; "
             "repair scan under |r_i| < 1 clean")

    # ---- C4: exact closed form of A^k (claim) ----
    bad = 0
    total = 0
    R_POW = [F(1, 2), F(3, 4), F(-1, 2), F(0), F(9, 10)]
    S_POW = [F(1, 2), F(1), F(-3, 4)]
    for r1 in R_POW:
        for r2 in R_POW:
            for S in S_POW:
                for k in range(1, 9):
                    total += 1
                    Ak = mat_pow(op_A(r1, r2, S), k)
                    if Ak[0][0] != r1 ** k or Ak[1][1] != r2 ** k:
                        bad += 1
                    if Ak[0][1] != F(0):
                        bad += 1
                    if Ak[1][0] != S * offdiag_factor(r1, r2, k):
                        bad += 1
    check("claim", "C4.A_pow_closed_form", bad == 0,
          "points=%d bad=%d (off-diag S*(r1^k-r2^k)/(r1-r2), "
          "equal case k*S*r^(k-1))" % (total, bad))
    nullpair("C4 A^k closed form",
             "null: direct exact matrix power vs closed form, all entries")

    # ---- C5: r1 = r2 vs r1 != r2 win/lose map (falsification + map) ----
    bad = 0
    for r1 in R_VALID:
        for r2 in R_VALID:
            for k in range(1, 7):
                if G_sat(r1, r2, k) != G_sat(r2, r1, k):
                    bad += 1
    check("claim", "C5.G_symmetry", bad == 0,
          "bad=%d (G symmetric in r1,r2)" % bad)
    # k = 1: unequal wins iff |r2| < |r1|
    bad = 0
    total = 0
    for r1 in R_VALID:
        for r2 in R_VALID:
            total += 1
            d = G_sat(r1, r2, 1) - G_sat(r1, r1, 1)
            expected_sign = (r1 * r1 > r2 * r2) - (r1 * r1 < r2 * r2)
            got_sign = (d > 0) - (d < 0)
            if got_sign != expected_sign:
                bad += 1
    check("claim", "C5.k1_unequal_wins_iff_abs_r2_less", bad == 0,
          "points=%d bad=%d" % (total, bad))
    # k = 2: exact local phase boundary at r1^2 = 1/3
    boundary_rows = []
    bad = 0
    for r1 in [F(1, 4), F(1, 2), F(3, 4), F(9, 10)]:
        r2 = r1 - F(1, 100)
        d = G_sat(r1, r2, 2) - G_sat(r1, r1, 2)
        got = (d > 0) - (d < 0)
        expected = (r1 * r1 > F(1, 3)) - (r1 * r1 < F(1, 3))
        boundary_rows.append((str(r1), str(r1 * r1), got, expected))
        if got != expected:
            bad += 1
    check("claim", "C5.k2_phase_boundary_r1sq_third", bad == 0,
          "rows(r1, r1^2, sign_diff, predicted)=%s" % boundary_rows)
    # universality falsification: both directions occur on the grid
    unequal_wins = 0
    equal_wins = 0
    ties = 0
    map_rows = []
    for k in range(1, 7):
        for r1 in [F(1, 2), F(3, 4), F(9, 10)]:
            for r2 in [r1, r1 - F(1, 4), r1 / 2, F(0)]:
                if r2 < 0:
                    continue
                d = G_sat(r1, r2, k) - G_sat(r1, r1, k)
                if d > 0:
                    unequal_wins += 1
                elif d < 0:
                    equal_wins += 1
                else:
                    ties += 1
                map_rows.append((k, str(r1), str(r2),
                                 "unequal" if d > 0 else
                                 ("equal" if d < 0 else "tie")))
    check("falsification", "C5.no_universal_winner",
          unequal_wins >= 1 and equal_wins >= 1,
          "unequal_wins=%d equal_wins=%d ties=%d" % (unequal_wins,
                                                     equal_wins, ties))
    for row in map_rows:
        print("MAP k=%s r1=%s r2=%s winner=%s" % row)
    nullpair("C5 differential-LR universal-win claim",
             "null: equal-r control at identical r1; both win regions "
             "found, universal claim falsified")

    # ---- C6: non-normal transient growth vs spectral null ----
    # spectral null: all eigenvalues inside unit circle implies no growth
    r1z = r2z = F(1, 2)
    Sz = F(2)
    Az = op_A(r1z, r2z, Sz)
    growth = [col1_norm2(mat_pow(Az, k)) for k in range(0, 13)]
    maxg = max(growth)
    check("falsification", "C6.spectral_null_falsified", maxg > 1,
          "eigs={1/2,1/2} max_col1_norm2=%s at k=%d (S^2=%s > ceiling=%s)"
          % (maxg, growth.index(maxg), Sz * Sz, ceiling(r1z, r2z)))
    # guard positive: under the exact ceiling, no growth on the grid
    bad = 0
    total = 0
    for r1 in R_VALID:
        for r2 in R_VALID:
            for S in S_GRID:
                if S * S < ceiling(r1, r2):
                    A = op_A(r1, r2, S)
                    for k in range(1, 13):
                        total += 1
                        if col1_norm2(mat_pow(A, k)) >= 1:
                            bad += 1
    check("claim", "C6.guard_no_growth", bad == 0,
          "points=%d bad=%d" % (total, bad))
    # above-ceiling growth exists despite unit eigenvalues
    found = 0
    for r1 in R_VALID:
        for r2 in R_VALID:
            for S in S_GRID:
                if S * S > ceiling(r1, r2) and r1 * r1 < 1 and r2 * r2 < 1:
                    A = op_A(r1, r2, S)
                    for k in range(1, 13):
                        if col1_norm2(mat_pow(A, k)) > 1:
                            found += 1
                            break
    check("claim", "C6.above_ceiling_growth_exists", found >= 1,
          "grid_points_with_growth=%d" % found)
    nullpair("C6 non-normal explosion",
             "null: spectral-radius-only control (eigenvalues < 1) "
             "falsified; guard control clean")

    # ---- C7: exact peak-gain step k_* for equal r (claim) ----
    for r in [F(1, 2), F(3, 4), F(9, 10)]:
        ts = [F(k) * r ** (k - 1) for k in range(1, 65)]
        amax = max(ts)
        argmax = [k for k in range(1, 65) if ts[k - 1] == amax]
        uni = True
        m = argmax[0]
        for i in range(1, m):
            if ts[i] < ts[i - 1]:
                uni = False
        for i in range(m + 1, 64):
            if ts[i] > ts[i - 1]:
                uni = False
        check("claim", "C7.peak_step_r=%s" % r, uni and len(argmax) >= 1,
              "argmax_k=%s max_term=%s unimodal=%s" % (argmax, amax, uni))
    nullpair("C7 peak-gain step",
             "null: brute-force exact argmax over k in 1..64 vs unimodality")

    # ---- C8: hygiene self-scan (claim) ----
    with open(__file__, "r") as fh:
        src = fh.read()
    bare_asserts = re.findall(r"(?m)^\s*assert\b", src)
    float_lits = re.findall(r"\d+\.\d+", src)
    host = "/ho" + "me/"
    host_hits = src.count(host)
    check("claim", "C8.no_bare_asserts", len(bare_asserts) == 0,
          "count=%d" % len(bare_asserts))
    check("claim", "C8.no_float_literals", len(float_lits) == 0,
          "count=%d" % len(float_lits))
    check("claim", "C8.no_host_paths", host_hits == 0, "count=%d" % host_hits)
    nullpair("C8 hygiene",
             "null: regex self-scan of own source for asserts, floats, paths")

    # ---- report ----
    failed = 0
    for tag, name, ok, detail in RESULTS:
        if not ok:
            failed += 1
        print("%s [%s] %s %s" % ("PASS" if ok else "FAIL", tag, name, detail))
    for claim, null in NULLPAIRS:
        print("NULLPAIR claim=%s | null=%s" % (claim, null))
    print("SUMMARY total=%d failed=%d" % (len(RESULTS), failed))
    print("NO_FORCED_LINK: exact linear-algebraic statements only; no "
          "nonlinear training-dynamics claim derived or implied.")
    if failed == 0:
        print("ORACLE_VERDICT: PASS")
        return 0
    print("ORACLE_VERDICT: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
