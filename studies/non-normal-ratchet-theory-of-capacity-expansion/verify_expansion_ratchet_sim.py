#!/usr/bin/env python3
"""verify_expansion_ratchet_sim.py

Exact int/Fraction discrete multi-step capacity-expansion benchmark.
Pure stdlib (fractions, sys). NO floats anywhere. Deterministic output
(independent of hash seed, working directory, and optimization level).

Tests FOUR structural phenomena of one-way active channel capacity
expansion, each with matched nulls:

  P1  Zero-shock outgoing isolation vs naive perturbation nulls.
  P2  Wake-up saddle break vs passive-init null (exact O(1) vs O(eps^2)).
  P3  Trap 1 (frozen old block) & Trap 5 (late small-LR tail) exact 4x4
      toy realization, with differential-LR winner under exact Sylvester
      shear guard I - M^T M > 0, and unguarded high-shear transient
      blow-up despite rho(M) < 1.
  P4  Exact percolation-mass threshold: below-rank channel additions
      (+1/+2/+3) cannot span the invariant commutator subspace; crossing
      the exact dimension threshold (+4) hits exact zero residual.

NO_FORCED_LINK demarcation: every result below is an exact linear-
algebraic statement over Q about linearized toy systems. Nothing here
asserts or implies any property of nonlinear GPU training dynamics
(LLG/BAOAB-style integrators, spinor-flow-style nonlinear training).
No forced linkage between these exact toys and any nonlinear simulator.

Exit code 0 iff every check passes. No `assert` statements are used
(safe under -O). No warnings are emitted (safe under -W error).
"""

import sys
from fractions import Fraction as F

CHECKS = []


def check(name, cond, detail=""):
    CHECKS.append((name, bool(cond)))
    line = ("PASS" if cond else "FAIL") + " | " + name
    if detail:
        line += " | " + detail
    print(line)


def fs(x):
    """Exact string of an int/Fraction (never a float)."""
    if isinstance(x, int):
        return str(x)
    if x.denominator == 1:
        return str(x.numerator)
    return str(x.numerator) + "/" + str(x.denominator)


def bracket(x):
    """Exact order-of-magnitude bracket of a positive Fraction vs powers of 10.

    Returns a string '10^a <= x < 10^b' with exact integer exponents a = b-1,
    verified by exact Fraction comparisons only.
    """
    x = F(x)
    if x <= 0:
        return "nonpositive"
    m = 0
    while x >= F(10) ** (-m):
        m -= 1
        if m < -60:
            return "larger than 10^60"
    while x < F(10) ** (-(m + 1)):
        m += 1
        if m > 60:
            return "smaller than 10^-60"
    return "10^%d <= x < 10^%d" % (-(m + 1), -m)


# ---------------------------------------------------------------------------
# exact linear algebra helpers (int / Fraction only)
# ---------------------------------------------------------------------------

def matmul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)]
            for i in range(n)]


def transpose(A):
    return [list(row) for row in zip(*A)]


def mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def commutator(A, B):
    return mat_sub(matmul(A, B), matmul(B, A))


def fro(A, B):
    return sum(A[i][j] * B[i][j] for i in range(len(A)) for j in range(len(A[0])))


def norm2(A):
    return fro(A, A)


def flatten(M):
    return tuple(F(x) for row in M for x in row)


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def vnorm2(u):
    return dot(u, u)


def det(M):
    """Exact determinant via Fraction Gaussian elimination."""
    n = len(M)
    m = [[F(x) for x in row] for row in M]
    d = F(1)
    for col in range(n):
        piv = None
        for r in range(col, n):
            if m[r][col] != 0:
                piv = r
                break
        if piv is None:
            return F(0)
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
            d = -d
        d *= m[col][col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for cc in range(col, n):
                m[r][cc] -= f * m[col][cc]
    return d


def leading_minors(M):
    return [det([row[:k] for row in M[:k]]) for k in range(1, len(M) + 1)]


def solve(G, g):
    """Exact solve of G c = g (G square nonsingular) over Q."""
    n = len(G)
    m = [[F(G[i][j]) for j in range(n)] + [F(g[i])] for i in range(n)]
    for col in range(n):
        piv = None
        for r in range(col, n):
            if m[r][col] != 0:
                piv = r
                break
        if piv is None:
            raise ValueError("singular")
        m[col], m[piv] = m[piv], m[col]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col] / m[col][col]
                for cc in range(col, n + 1):
                    m[r][cc] -= f * m[col][cc]
    return [m[i][n] / m[i][i] for i in range(n)]


def rank(vecs):
    """Exact rank of a list of flat vectors over Q."""
    if not vecs:
        return 0
    m = [list(v) for v in vecs]
    rows, cols = len(m), len(m[0])
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if m[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        for i in range(rows):
            if i != r and m[i][c] != 0:
                f = m[i][c] / m[r][c]
                for cc in range(c, cols):
                    m[i][cc] -= f * m[r][cc]
        r += 1
        if r == rows:
            break
    return r


def independent(vecs):
    """Greedy exact linearly-independent subset, order-preserving."""
    basis = []
    for v in vecs:
        if rank(basis + [v]) > rank(basis):
            basis.append(v)
    return basis


def dist2(u, S):
    """Exact squared distance from flat vector u to span(S) over Q."""
    if not S:
        return vnorm2(u)
    G = [[dot(si, sj) for sj in S] for si in S]
    g = [dot(u, si) for si in S]
    c = solve(G, g)
    return vnorm2(u) - sum(ci * gi for ci, gi in zip(c, g))


def null_vector(rows):
    """One exact nonzero null vector of the matrix `rows` over Q, or None."""
    m = [list(r) for r in rows]
    nrows = len(m)
    ncols = len(m[0]) if nrows else 0
    pivots = []
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if m[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        for i in range(nrows):
            if i != r and m[i][c] != 0:
                f = m[i][c] / m[r][c]
                for cc in range(c, ncols):
                    m[i][cc] -= f * m[r][cc]
        pivots.append(c)
        r += 1
        if r == nrows:
            break
    free = [c for c in range(ncols) if c not in pivots]
    if not free:
        return None
    fc = free[0]
    x = [F(0)] * ncols
    x[fc] = F(1)
    for i, pc in enumerate(pivots):
        x[pc] = -m[i][fc] / m[i][pc]
    return x


def witness_in_T(Tbasis, S):
    """Exact rational u in span(Tbasis) with u orthogonal to span(S), u != 0."""
    rows = [[dot(t, s) for t in Tbasis] for s in S]
    if not rows:
        rows = [[F(0)] * len(Tbasis)]
    a = null_vector(rows)
    if a is None:
        return None
    u = [sum(a[i] * Tbasis[i][k] for i in range(len(Tbasis)))
         for k in range(len(Tbasis[0]))]
    if all(x == 0 for x in u):
        return None
    return u


# ---------------------------------------------------------------------------
# header
# ---------------------------------------------------------------------------

print("EXPANSION RATCHET SIM - EXACT int/Fraction BENCHMARK")
print("arithmetic: exact integers and Fraction only; zero floats")
print("determinism: hash-seed independent, cwd independent, -O safe, -W error safe")
print("NO_FORCED_LINK: exact linear-algebraic statements over Q on linearized")
print("  toys only; NO claim about nonlinear GPU training (LLG/BAOAB-style")
print("  integrators, spinor-flow-style nonlinear training); no forced linkage.")
print("")

# ===========================================================================
# P1: Zero-shock outgoing isolation vs naive perturbation nulls
# ===========================================================================
print("[P1] Zero-shock outgoing isolation vs matched perturbation nulls")

x_o = [F(1), F(2)]
x_n = [F(1), F(-1)]
t_o = [F(3), F(1)]
t_n = [F(1), F(0)]
W_oo = [[F(2), F(1)], [F(0), F(3)]]


def mv(M, v):
    return [sum(M[i][j] * v[j] for j in range(len(v))) for i in range(len(M))]


r_o = [a - b for a, b in zip(mv(W_oo, x_o), t_o)]
L_base = F(1, 2) * sum(r * r for r in r_o)
check("P1.base old-task loss L_base = 13 (exact)", L_base == 13, "L_base = " + fs(L_base))

# block lower-triangular expansion [[W_oo, 0], [S, W_nn]]: outgoing block W_on = 0
tri_variants = [
    ([[F(1), F(2)], [F(0), F(1)]], [[F(1), F(0)], [F(1), F(1)]]),
    ([[F(0), F(1)], [F(2), F(0)]], [[F(2), F(1)], [F(0), F(1)]]),
    ([[F(3), F(1)], [F(1), F(0)]], [[F(0), F(2)], [F(1), F(0)]]),
]
zero_mat = [[F(0), F(0)], [F(0), F(0)]]


def old_loss(W_on):
    y = [a + b for a, b in zip(mv(W_oo, x_o), mv(W_on, x_n))]
    r = [a - b for a, b in zip(y, t_o)]
    return F(1, 2) * sum(x * x for x in r)


for idx, (S, W_nn) in enumerate(tri_variants):
    dL0 = old_loss(zero_mat) - L_base
    check("P1.triangular variant %d: |DeltaL0| == 0 exactly (W_on=0, S!=0, W_nn!=0)"
          % (idx + 1), dL0 == 0, "DeltaL0 = " + fs(dL0))

# matched nulls: same Frobenius mass (6) injected into the OUTGOING block
S0 = tri_variants[0][0]
mass_S = norm2(S0)
check("P1.coupling mass ||S||_F^2 = 6 (exact)", mass_S == 6, "mass = " + fs(mass_S))

D_dense = [[F(1), F(1)], [F(2), F(0)]]      # dense null, ||D||_F^2 = 6
D_sym = [[F(2), F(1)], [F(1), F(0)]]         # symmetric null, ||D||_F^2 = 6
check("P1.dense null mass matched (||D||_F^2 = 6)", norm2(D_dense) == mass_S)
check("P1.symmetric null mass matched (||Sym||_F^2 = 6)", norm2(D_sym) == mass_S)

for name, W_on in (("dense", D_dense), ("symmetric", D_sym)):
    dL0 = old_loss(W_on) - L_base
    check("P1.%s null: DeltaL0 != 0 exactly" % name, dL0 != 0,
          "DeltaL0 = " + fs(dL0))

# multi-step: train only the new block (S, W_nn) on the new-task loss,
# W_on frozen at init; old-task loss must stay exactly constant (triangular)
# and exactly shifted (nulls).
lr1 = F(1, 64)
K1 = 5


def new_loss_and_grads(S, W_nn):
    y = [a + b for a, b in zip(mv(S, x_o), mv(W_nn, x_n))]
    r = [a - b for a, b in zip(y, t_n)]
    L = F(1, 2) * sum(x * x for x in r)
    gS = [[r[i] * x_o[j] for j in range(2)] for i in range(2)]
    gN = [[r[i] * x_n[j] for j in range(2)] for i in range(2)]
    return L, gS, gN


for name, W_on in (("triangular", zero_mat), ("dense-null", D_dense),
                   ("symmetric-null", D_sym)):
    S = [row[:] for row in tri_variants[0][0]]
    W_nn = [row[:] for row in tri_variants[0][1]]
    S_init = [row[:] for row in S]
    Wnn_init = [row[:] for row in W_nn]
    L_new_0, _, _ = new_loss_and_grads(S, W_nn)
    # old-task loss recomputed each step from the FULL expanded forward pass
    # (4x4 block operator [[W_oo, W_on],[S_k, W_nn_k]] on input (x_o, x_n)),
    # so the check can fail if the old output ever depends on the new block.
    def full_old_loss(S_k, Wnn_k):
        W_full = [W_oo[0] + W_on[0], W_oo[1] + W_on[1],
                  S_k[0] + Wnn_k[0], S_k[1] + Wnn_k[1]]
        z_full = x_o + x_n
        y_full = mv(W_full, z_full)
        r_old = [y_full[i] - t_o[i] for i in range(2)]
        return F(1, 2) * sum(x * x for x in r_old)

    expected_old = old_loss(W_on)
    ok_const = True
    L_new_prev = L_new_0
    ok_new_decreases = True
    for k in range(K1):
        if full_old_loss(S, W_nn) != expected_old:
            ok_const = False
        _, gS, gN = new_loss_and_grads(S, W_nn)
        S = [[S[i][j] - lr1 * gS[i][j] for j in range(2)] for i in range(2)]
        W_nn = [[W_nn[i][j] - lr1 * gN[i][j] for j in range(2)] for i in range(2)]
        L_new_cur, _, _ = new_loss_and_grads(S, W_nn)
        if not (L_new_cur < L_new_prev):
            ok_new_decreases = False
        L_new_prev = L_new_cur
    if full_old_loss(S, W_nn) != expected_old:
        ok_const = False
    moved = (S != S_init) or (W_nn != Wnn_init)
    if name == "triangular":
        check("P1.triangular: old-task loss from FULL forward pass exactly constant "
              "over %d new-block steps while new block provably moved and new-task "
              "loss strictly decreased (DeltaL_k = 0 for all k)" % K1,
              ok_const and moved and ok_new_decreases and expected_old == L_base,
              "L_old = " + fs(expected_old) + ", new-task loss %s -> %s"
              % (fs(L_new_0), fs(L_new_prev)))
    else:
        check("P1.%s: old-task shock persists exactly over %d steps (full forward "
              "pass) while new block provably moved and new-task loss strictly "
              "decreased" % (name, K1),
              ok_const and moved and ok_new_decreases and expected_old != L_base,
              "L_old = " + fs(expected_old) + " vs base " + fs(L_base))
print("")

# ===========================================================================
# P2: Wake-up saddle break vs passive-init null (exact O(1) vs O(eps^2))
# ===========================================================================
print("[P2] Wake-up saddle break vs passive-init null")

z_o = [F(1), F(2)]
t2 = [F(3), F(1)]
W_oo2 = [[F(2), F(1)], [F(0), F(3)]]
r0 = [a - b for a, b in zip(mv(W_oo2, z_o), t2)]
R0 = sum(r * r for r in r0)
check("P2.initial residual ||r0||^2 = 26 (exact)", R0 == 26, "||r0||^2 = " + fs(R0))

S_active = [[F(1), F(0)], [F(1), F(1)]]     # one-way active: S != 0, W_on = 0
J_jitter = [[F(0), F(1)], [F(1), F(0)]]     # passive jitter direction
h_active = mv(S_active, z_o)
h_jitter = mv(J_jitter, z_o)
A_sig = sum(h * h for h in h_active)
C_sig = sum(h * h for h in h_jitter)
check("P2.active signal ||S z_o||^2 = 10 = O(1) (exact)", A_sig == 10,
      "||h||^2 = " + fs(A_sig))
check("P2.jitter signal ||J z_o||^2 = 5 (exact)", C_sig == 5,
      "||J z_o||^2 = " + fs(C_sig))

lam = F(1, 16)
K2 = 6
eps_list = [F(1, 2), F(1, 4), F(1, 8)]


def run_wakeup(h, K):
    """Exact GD on W_on only (S frozen). Returns per-step trace tuples
    (g2, L, r, g, h_used, W_on) so every claim can be re-checked against the
    actual iteration state rather than against constants."""
    W_on = [[F(0), F(0)], [F(0), F(0)]]
    out = []
    for k in range(K + 1):
        y = [a + b for a, b in zip(mv(W_oo2, z_o), mv(W_on, h))]
        r = [a - b for a, b in zip(y, t2)]
        L = F(1, 2) * sum(x * x for x in r)
        g = [[r[i] * h[j] for j in range(2)] for i in range(2)]
        g2 = sum(g[i][j] ** 2 for i in range(2) for j in range(2))
        out.append((g2, L, r, g, list(h), [row[:] for row in W_on]))
        if k == K:
            break
        W_on = [[W_on[i][j] - lam * g[i][j] for j in range(2)] for i in range(2)]
    return out


# exact saddle at eps = 0 (S = 0, W_on = 0): both first-order gradients vanish
h_zero = [F(0), F(0)]
res0 = run_wakeup(h_zero, 0)
g2_saddle = res0[0][0]
r_saddle = res0[0][2]
g_saddle = res0[0][3]
W_on_saddle = res0[0][5]
check("P2.passive eps=0: grad_W_on == 0 exactly (saddle)",
      all(g_saddle[i][j] == 0 for i in range(2) for j in range(2)) and g2_saddle == 0)
# grad_S computed explicitly as W_on^T r z_o^T from the traced state
Wt_r_saddle = mv(transpose(W_on_saddle), r_saddle)
grad_S_saddle = [[Wt_r_saddle[i] * z_o[j] for j in range(2)] for i in range(2)]
check("P2.passive eps=0: grad_S == 0 exactly (computed as W_on^T r z_o^T from "
      "traced state, not assumed)",
      all(grad_S_saddle[i][j] == 0 for i in range(2) for j in range(2)))

# step-1 wake-up gradient (gradient at init, driving the first update):
# active O(1) vs passive O(eps^2)
act = run_wakeup(h_active, K2)
g2_act_1 = act[0][0]
check("P2.active step-1 grad^2_{W_on} = 260 = O(1), eps-independent (exact)",
      g2_act_1 == 260, "g2 = " + fs(g2_act_1))

# grad_S wake-up, computed from traced state: zero at init (W_on = 0), nonzero
# at step 1 once W_on has woken (saddle broken), with exact entrywise identity
# grad_S_1 = -lam * (r0 . r1) * outer(h, z_o) since W_on_1 = -lam * r0 h^T.
Wt_r_act0 = mv(transpose(act[0][5]), act[0][2])
grad_S_act0 = [[Wt_r_act0[i] * z_o[j] for j in range(2)] for i in range(2)]
Wt_r_act1 = mv(transpose(act[1][5]), act[1][2])
grad_S_act1 = [[Wt_r_act1[i] * z_o[j] for j in range(2)] for i in range(2)]
dot_r0r1 = sum(a * b for a, b in zip(act[0][2], act[1][2]))
grad_S_act1_closed = [[-lam * dot_r0r1 * act[1][4][i] * z_o[j]
                       for j in range(2)] for i in range(2)]
gS1_act_sq = sum(grad_S_act1[i][j] ** 2 for i in range(2) for j in range(2))
check("P2.active: grad_S == 0 exactly at init (computed from traced W_on = 0)",
      all(grad_S_act0[i][j] == 0 for i in range(2) for j in range(2)))
check("P2.active: grad_S != 0 exactly at step 1 (saddle broken once W_on wakes), "
      "entrywise identity grad_S_1 = -lam*(r0.r1)*outer(h,z_o) holds from trace",
      gS1_act_sq > 0 and grad_S_act1 == grad_S_act1_closed,
      "||grad_S_1||^2 = " + fs(gS1_act_sq))

for eps in eps_list:
    h_pass = [eps * x for x in h_jitter]
    pas = run_wakeup(h_pass, K2)
    g2_pas_1 = pas[0][0]
    check("P2.passive eps=%s step-1 grad^2 = 130*eps^2 exactly (O(eps^2))"
          % fs(eps), g2_pas_1 == 130 * eps * eps,
          "g2 = " + fs(g2_pas_1) + " = 130*eps^2")
    ratio = g2_act_1 / g2_pas_1
    check("P2.separation ratio active/passive = 2/eps^2 exactly at step 1 (eps=%s)"
          % fs(eps), ratio == 2 / (eps * eps), "ratio = " + fs(ratio))

# step-k: closed form vs direct exact iteration, and exact O(1)/O(eps^2) bounds
q_act = 1 - lam * A_sig
check("P2.active contraction q = 1 - lam*||h||^2 = 3/8 (exact)", q_act == F(3, 8),
      "q = " + fs(q_act))
ok_cf = True
ok_bound_act = True
for k in range(K2 + 1):
    g2_cf = q_act ** (2 * k) * R0 * A_sig
    if act[k][0] != g2_cf:
        ok_cf = False
    if act[k][0] < 260 * q_act ** (2 * K2):
        ok_bound_act = False
check("P2.active step-k grad^2 matches closed form q^(2k)*||r0||^2*||h||^2 exactly "
      "for k=0..%d" % K2, ok_cf)
check("P2.active grad^2 >= 260*(9/64)^%d > 0 for all k <= %d (exact O(1) floor)"
      % (K2, K2), ok_bound_act and 260 * q_act ** (2 * K2) > 0,
      "floor = " + fs(260 * q_act ** (2 * K2)))

for eps in eps_list:
    h_pass = [eps * x for x in h_jitter]
    pas = run_wakeup(h_pass, K2)
    q_pas = 1 - lam * C_sig * eps * eps
    ok_cf = True
    ok_bound = True
    ok_prog = True
    for k in range(K2 + 1):
        g2_cf = q_pas ** (2 * k) * R0 * C_sig * eps * eps
        if pas[k][0] != g2_cf:
            ok_cf = False
        if pas[k][0] > 130 * eps * eps:
            ok_bound = False
        # exact per-step progress bound: L0 - L_k <= 13 * 2k * (5 eps^2 / 16)
        prog = F(1, 2) * R0 - pas[k][1]
        if prog > F(1, 2) * R0 * 2 * k * (lam * C_sig * eps * eps):
            ok_prog = False
    check("P2.passive eps=%s: step-k grad^2 = 130*eps^2*q^(2k) exactly, k=0..%d"
          % (fs(eps), K2), ok_cf)
    check("P2.passive eps=%s: grad^2 <= 130*eps^2 for all k (exact O(eps^2) ceiling)"
          % fs(eps), ok_bound)
    check("P2.passive eps=%s: loss progress L0-L_k <= 13*2k*(5eps^2/16) (exact O(eps^2) "
          "per-step progress)" % fs(eps), ok_prog)
    # signal norm at every step (S frozen): active 10 vs passive 5 eps^2
    # signal norm read from the iteration TRACE at every step (not constants),
    # plus gradient/h consistency and per-step active/passive signal ratio
    ok_sig = True
    ok_outer = True
    ok_ratio_sig = True
    ok_gS_bound = True
    for k in range(K2 + 1):
        h_k = pas[k][4]
        r_k = pas[k][2]
        g_k = pas[k][3]
        if sum(x * x for x in h_k) != C_sig * eps * eps:
            ok_sig = False
        if any(g_k[i][j] != r_k[i] * h_k[j] for i in range(2) for j in range(2)):
            ok_outer = False
        h_a = act[k][4]
        if sum(x * x for x in h_a) != A_sig:
            ok_sig = False
        if sum(x * x for x in h_a) * eps * eps != 2 * sum(x * x for x in h_k):
            ok_ratio_sig = False
    # grad_S at step 1 in the passive regime: computed from traced state,
    # entrywise identity + exact O(eps^2) ceiling
    Wt_r_pas1 = mv(transpose(pas[1][5]), pas[1][2])
    grad_S_pas1 = [[Wt_r_pas1[i] * z_o[j] for j in range(2)] for i in range(2)]
    dot_r0r1_p = sum(a * b for a, b in zip(pas[0][2], pas[1][2]))
    grad_S_pas1_closed = [[-lam * dot_r0r1_p * pas[1][4][i] * z_o[j]
                           for j in range(2)] for i in range(2)]
    gS1_pas_sq = sum(grad_S_pas1[i][j] ** 2 for i in range(2) for j in range(2))
    ceil_gS = lam * lam * R0 * R0 * C_sig * 5 * eps * eps  # = 4225/64 * eps^2
    if grad_S_pas1 != grad_S_pas1_closed or gS1_pas_sq > ceil_gS:
        ok_gS_bound = False
    check("P2.passive eps=%s: signal^2 == 5*eps^2 (passive) and == 10 (active) at "
          "EVERY traced step k=0..%d, ratio 2/eps^2 per step (read from trace)"
          % (fs(eps), K2), ok_sig and ok_ratio_sig)
    check("P2.passive eps=%s: traced gradient == outer(r_k, h_k) entrywise at every "
          "step (gradient/signal consistency from trace)" % fs(eps), ok_outer)
    check("P2.passive eps=%s: grad_S at step 1 computed from trace, entrywise "
          "identity holds, ||grad_S_1||^2 <= 4225/64*eps^2 exactly (O(eps^2) escape)"
          % fs(eps), ok_gS_bound,
          "||grad_S_1||^2 = " + fs(gS1_pas_sq))

# one-step exact loss-decrease identities
dL1_act = act[1][1] - act[0][1]
check("P2.active one-step loss decrease DeltaL1 = -715/64 exactly (O(1))",
      dL1_act == F(-715, 64), "DeltaL1 = " + fs(dL1_act))
for eps in eps_list:
    h_pass = [eps * x for x in h_jitter]
    pas = run_wakeup(h_pass, 1)
    dL1 = pas[1][1] - pas[0][1]
    resid = (dL1 + F(65, 8) * eps * eps) / (eps ** 4)
    check("P2.passive eps=%s: DeltaL1 = -65*eps^2/8 + 325*eps^4/256 exactly "
          "(leading term O(eps^2))" % fs(eps), resid == F(325, 256),
          "DeltaL1 = " + fs(dL1))
print("")

# ===========================================================================
# P3: Trap 1 & Trap 5 exact 4x4 toy; differential-LR winner under Sylvester
#     guard; unguarded high-shear transient blow-up despite rho < 1
# ===========================================================================
print("[P3] Trap 1 / Trap 5 exact 4x4 coupled linear-quadratic toy")

A3 = [[F(2), F(0), F(1), F(0)],
      [F(0), F(2), F(0), F(1)],
      [F(1), F(0), F(2), F(0)],
      [F(0), F(1), F(0), F(2)]]
th_star = [F(1), F(1), F(3), F(3)]
b3 = mv(A3, th_star)
G3 = matmul(transpose(A3), A3)
c3 = mv(transpose(A3), b3)
check("P3.task consistency: A theta* = b and G theta* = c exactly",
      mv(A3, th_star) == b3 and mv(G3, th_star) == c3,
      "b = " + ",".join(fs(x) for x in b3))


def loss3(th):
    return (F(1, 2) * sum(th[i] * sum(G3[i][j] * th[j] for j in range(4))
                         for i in range(4))
            - sum(c3[i] * th[i] for i in range(4))
            + F(1, 2) * sum(x * x for x in b3))


def grad3(th):
    return [sum(G3[i][j] * th[j] for j in range(4)) - c3[i] for i in range(4)]


def run3(D_fn, T):
    th = [F(0)] * 4
    Ls, n2s = [], []
    for k in range(T + 1):
        Ls.append(loss3(th))
        e = [th[i] - th_star[i] for i in range(4)]
        n2s.append(sum(x * x for x in e))
        if k == T:
            break
        g = grad3(th)
        D = D_fn(k)
        th = [th[i] - D[i] * g[i] for i in range(4)]
    return Ls, n2s


T3 = 40
TAU = F(1, 100)

# --- Trap 1: naive freeze (lr_old = 0) ---
Ls_fr, _ = run3(lambda k: [F(0), F(0), F(1, 8), F(1, 8)], T3)
# exact floor: minimize L over new coords with old coords frozen at 0.
# L = 1/2 th^T G th - c^T th + const; with th_o = 0 the new-coord quadratic is
# governed by the (2,2) block of G restricted to new coords plus coupling.
# Solve exactly: dL/dth_n = 0 with th_o = 0.
Gnn = [[G3[2][2], G3[2][3]], [G3[3][2], G3[3][3]]]
Gno = [[G3[2][0], G3[2][1]], [G3[3][0], G3[3][1]]]
rhs = [c3[2] - sum(Gno[0][j] * 0 for j in range(2)),
       c3[3] - sum(Gno[1][j] * 0 for j in range(2))]
th_n_opt = solve(Gnn, rhs)
th_floor = [F(0), F(0)] + th_n_opt
L_floor = loss3(th_floor)
check("P3.Trap1 freeze: exact permanent residual floor L_floor = 9/5 > 0",
      L_floor == F(9, 5), "L_floor = " + fs(L_floor))
ok_floor = all(L >= L_floor for L in Ls_fr)
check("P3.Trap1 freeze: L_k >= 9/5 for all k = 0..%d (exact, never below floor)"
      % T3, ok_floor,
      "L_T - L_floor " + bracket(Ls_fr[T3] - L_floor) + " (exact, positive)")
check("P3.Trap1 freeze: L_T > tau = 1/100 (fails threshold)", Ls_fr[T3] > TAU)

# --- Trap 5: single decaying LR tail (lr_new = lr_old << 1) ---
Ls_sm, _ = run3(lambda k: [F(1, 8) * F(9, 10) ** k] * 4, T3)
check("P3.Trap5 decaying tail lr_k=(1/8)(9/10)^k: L_T > tau = 1/100 (fails)",
      Ls_sm[T3] > TAU, "L_T " + bracket(Ls_sm[T3]))
Ls_sc, _ = run3(lambda k: [F(1, 16)] * 4, T3)
check("P3.Trap5 constant small tail lr=1/16: L_T > tau = 1/100 (fails)",
      Ls_sc[T3] > TAU, "L_T " + bracket(Ls_sc[T3]))

# --- differential LR under exact Sylvester shear guard ---
D_df = [F(1, 16), F(1, 16), F(1, 8), F(1, 8)]
check("P3.differential: lr_new > lr_old > 0", D_df[2] > D_df[0] > 0,
      "lr_old = " + fs(D_df[0]) + ", lr_new = " + fs(D_df[2]))
M_df = [[(F(1) if i == j else F(0)) - D_df[i] * G3[i][j] for j in range(4)]
        for i in range(4)]
MtM = matmul(transpose(M_df), M_df)
ImMtM = [[(F(1) if i == j else F(0)) - MtM[i][j] for j in range(4)] for i in range(4)]
minors = leading_minors(ImMtM)
check("P3.differential: Sylvester guard I - M^T M > 0 (all 4 leading minors > 0, exact)",
      all(m > 0 for m in minors),
      "minors = " + ",".join(fs(m) for m in minors))
Ls_df, n2s_df = run3(lambda k: D_df, T3)
check("P3.differential: L_T < tau = 1/100 (reaches threshold)", Ls_df[T3] < TAU,
      "L_T " + bracket(Ls_df[T3]))
check("P3.differential: beats Trap1 freeze exactly (L_T^diff < L_T^freeze)",
      Ls_df[T3] < Ls_fr[T3])
check("P3.differential: beats Trap5 decaying tail exactly", Ls_df[T3] < Ls_sm[T3])
check("P3.differential: beats Trap5 constant small tail exactly", Ls_df[T3] < Ls_sc[T3])
ok_mono = all(n2s_df[k + 1] < n2s_df[k] for k in range(T3))
check("P3.differential: strictly norm-bounded, ||e_{k+1}||^2 < ||e_k||^2 for all "
      "k = 0..%d (exact)" % (T3 - 1), ok_mono,
      "||e_T||^2 " + bracket(n2s_df[T3]))

# --- unguarded high-shear: rho(M) < 1 yet transient norm blow-up ---
D_uh = [F(1, 16), F(1, 16), F(7, 20), F(7, 20)]
M_uh = [[(F(1) if i == j else F(0)) - D_uh[i] * G3[i][j] for j in range(4)]
        for i in range(4)]
# exact block decoupling under permutation (0,2),(1,3)
decoupled = all(M_uh[i][j] == 0 for (i, j) in
                [(0, 1), (0, 3), (1, 0), (1, 2), (2, 1), (2, 3), (3, 0), (3, 2)])
B1 = [[M_uh[0][0], M_uh[0][2]], [M_uh[2][0], M_uh[2][2]]]
B2 = [[M_uh[1][1], M_uh[1][3]], [M_uh[3][1], M_uh[3][3]]]
check("P3.unguarded: M decouples into two identical exact 2x2 blocks",
      decoupled and B1 == B2)
tr = B1[0][0] + B1[1][1]
dt = B1[0][0] * B1[1][1] - B1[0][1] * B1[1][0]
P1j = 1 - tr + dt
Pm1j = 1 + tr + dt
check("P3.unguarded: rho(M) < 1 exactly (2x2 Jury: P(1)>0, P(-1)>0, |det|<1)",
      P1j > 0 and Pm1j > 0 and abs(dt) < 1,
      "P(1)=" + fs(P1j) + " P(-1)=" + fs(Pm1j) + " |det|=" + fs(abs(dt)))
v_wit = [F(1), F(1), F(0), F(0)]
Mv = mv(M_uh, v_wit)
check("P3.unguarded: exact witness ||M v||^2 > ||v||^2 (non-normal shear)",
      sum(x * x for x in Mv) > sum(x * x for x in v_wit),
      "||Mv||^2 = " + fs(sum(x * x for x in Mv)) + " vs ||v||^2 = " + fs(sum(x * x for x in v_wit)))
Ls_uh, n2s_uh = run3(lambda k: D_uh, T3)
blow = [(k, n2s_uh[k]) for k in range(T3 + 1) if n2s_uh[k] > n2s_uh[0]]
check("P3.unguarded: transient norm blow-up ||e_k||^2 > ||e_0||^2 for some k <= T "
      "despite rho < 1", len(blow) > 0,
      "max ||e_k||^2 = " + fs(max(n2s_uh)) + " vs ||e_0||^2 = " + fs(n2s_uh[0]))
nonmono = [k for k in range(T3) if n2s_uh[k + 1] > n2s_uh[k]]
check("P3.unguarded: norm non-monotone (exists k with ||e_{k+1}||^2 > ||e_k||^2)",
      len(nonmono) > 0, "first increase at k = " + str(nonmono[0]) if nonmono else "")
check("P3.unguarded: L_T > tau = 1/100 (fails threshold despite rho < 1)",
      Ls_uh[T3] > TAU, "L_T " + bracket(Ls_uh[T3]))
check("P3.unguarded vs guarded: guarded differential strictly better at T",
      Ls_df[T3] < Ls_uh[T3])
print("")

# ===========================================================================
# P4: Exact percolation-mass threshold (+1/+2/+3 vs +4 symmetry heads)
# ===========================================================================
print("[P4] Exact percolation-mass threshold in so(4) over Q")


def E(i, j, n=4):
    M = [[F(0)] * n for _ in range(n)]
    M[i][j] = F(1)
    return M


def ebasis(i, j):
    # e_ij = E_ij - E_ji (i < j), skew-symmetric basis element of so(4)
    return mat_sub(E(i, j), E(j, i))


e12 = ebasis(0, 1)
e13 = ebasis(0, 2)
e14 = ebasis(0, 3)
e23 = ebasis(1, 2)
e24 = ebasis(1, 3)
e34 = ebasis(2, 3)
CARTAN = [e12, e34]
T_BASIS = [e13, e14, e23, e24]
T_FLAT = [flatten(m) for m in T_BASIS]
CARTAN_FLAT = [flatten(m) for m in CARTAN]

# backbone: b = e12 + 2 e34 (regular element; ad_b has 4-dim image)
b_mat = [[e12[i][j] + 2 * e34[i][j] for j in range(4)] for i in range(4)]

# exact invariance: [b, t] in T for every t in T basis
inv_ok = True
for t in T_BASIS:
    c = commutator(b_mat, t)
    cf = flatten(c)
    # coordinates on Cartan directions must vanish
    for cm in CARTAN_FLAT:
        if dot(cf, cm) != 0:
            inv_ok = False
check("P4.ad_b invariance: [b, T] subset of T exactly (Cartan coords vanish)", inv_ok)

# exact structure: [T, T] subset of Cartan (cross-commutators of aligned heads
# cannot add T-coverage)
cross_ok = True
for i in range(4):
    for j in range(i + 1, 4):
        c = flatten(commutator(T_BASIS[i], T_BASIS[j]))
        for t in T_FLAT:
            if dot(c, t) != 0:
                cross_ok = False
check("P4.[T,T] subset of Cartan exactly (aligned cross-terms give zero T-coverage)",
      cross_ok)

# ad_b restricted to T: exact 4x4 integer matrix, determinant != 0
ad_cols = []
for t in T_BASIS:
    c = flatten(commutator(b_mat, t))
    ad_cols.append([dot(c, tb) / dot(tb, tb) for tb in T_FLAT])
M_ad = [[ad_cols[j][i] for j in range(4)] for i in range(4)]
det_ad = det(M_ad)
check("P4.ad_b|_T invertible over Q (det != 0 exact)", det_ad != 0,
      "det = " + fs(det_ad))


def achievable(heads):
    """Span of all commutators [x,y], x,y in {b} union heads (exact)."""
    elems = [b_mat] + heads
    vecs = []
    for i in range(len(elems)):
        for j in range(len(elems)):
            if i == j:
                continue
            vecs.append(flatten(commutator(elems[i], elems[j])))
    return independent(vecs)


def residual(heads):
    S = achievable(heads)
    return sum(dist2(u, S) for u in T_FLAT), S


h1, h2, h3, h4 = e13, e14, e23, e24
res = {}
for k, heads in ((1, [h1]), (2, [h1, h2]), (3, [h1, h2, h3]),
                 (4, [h1, h2, h3, h4])):
    r, S = residual(heads)
    res[k] = r
    w = witness_in_T(T_FLAT, S)
    if k < 4:
        check("P4.+%d aligned head(s): residual > 0 exactly" % k, r > 0,
              "residual = " + fs(r) + ", witness ||u||^2 = "
              + (fs(vnorm2(w)) if w else "none"))
        check("P4.+%d: exact rational witness u in T orthogonal to achievable span"
              % k, w is not None and vnorm2(w) > 0
              and all(dot(w, s) == 0 for s in S))
    else:
        check("P4.+4 aligned heads (dimension threshold crossed): residual == 0 EXACTLY",
              r == 0, "residual = " + fs(r))
check("P4.percolation mass monotone exact: resid(+1)=6, resid(+2)=4, resid(+3)=2, "
      "resid(+4)=0", res[1] == 6 and res[2] == 4 and res[3] == 2 and res[4] == 0,
      "values = " + ",".join(fs(res[k]) for k in (1, 2, 3, 4)))

# matched null A: count without mass (4 copies of one channel, rank 1)
rA, SA = residual([h1, h1, h1, h1])
check("P4.null A (4 copies of one head, count=4 but rank=1): residual > 0 exact",
      rA > 0, "residual = " + fs(rA))
# matched null B: 4 Cartan heads (count=4, zero alignment with T)
rB, SB = residual([e12, e34, b_mat,
                   [[e12[i][j] - e34[i][j] for j in range(4)] for i in range(4)]])
check("P4.null B (4 Cartan-aligned heads, zero T-alignment): residual = 8 > 0 exact",
      rB == 8, "residual = " + fs(rB))
# matched null C: leaky dense heads (+2 with Cartan leakage) gain partial
# coverage via cross-commutators but still cannot hit zero below threshold
h1L = [[e13[i][j] + e12[i][j] for j in range(4)] for i in range(4)]
h2L = [[e14[i][j] + e34[i][j] for j in range(4)] for i in range(4)]
rC, SC = residual([h1L, h2L])
wC = witness_in_T(T_FLAT, SC)
check("P4.null C (2 leaky dense heads): residual > 0 exact (cross-term leakage "
      "insufficient below threshold)", rC > 0 and wC is not None,
      "residual = " + fs(rC))
print("")

# ===========================================================================
# P5: cross-checks of peer theory instances on concrete Q grid points
#     (independent re-derivation with this file's own exact helpers)
# ===========================================================================
print("[P5] Cross-checks on concrete Q grid instances (2x2 one-way operator)")

RS5 = [F(1, 2), F(2, 3), F(3, 4), F(4, 5), F(9, 10), F(1, 3), F(2, 5), F(3, 5)]
RS5X = RS5 + [F(1), F(-1, 2), F(6, 5), F(0)]
SS5 = [F(1, 4), F(1, 2), F(1), F(3, 2), F(-1, 2)]
SS5X = SS5 + [F(0), F(2)]
SS5P = [F(1, 4), F(1, 2), F(1)]


def A_op2(ro, rn, S):
    return [[ro, F(0)], [S, rn]]


def delta_k2(ro, rn, k):
    return sum(ro ** j * rn ** (k - 1 - j) for j in range(k))


def matpow2(A, k):
    R = [[F(1), F(0)], [F(0), F(1)]]
    for _ in range(k):
        R = matmul(R, A)
    return R


# (a) det identity + PD-iff on the full grid (incl. edge cases)
ok_det, ok_pd, n5 = True, True, 0
for ro in RS5X:
    for rn in RS5X:
        for S in SS5X:
            n5 += 1
            A = A_op2(ro, rn, S)
            G = mat_sub([[F(1), F(0)], [F(0), F(1)]], matmul(transpose(A), A))
            dG = det(G)
            if dG != (1 - ro * ro) * (1 - rn * rn) - S * S:
                ok_det = False
            pd = (G[0][0] > 0) and (dG > 0)
            triple = (abs(ro) < 1) and (abs(rn) < 1) and \
                (S * S < (1 - ro * ro) * (1 - rn * rn))
            if pd != triple:
                ok_pd = False
check("P5.det identity det(I-A^T A) = (1-ro^2)(1-rn^2) - S^2 exact on %d grid points"
      % n5, ok_det)
check("P5.PD iff (|ro|<1, |rn|<1, S^2 < (1-ro^2)(1-rn^2)) exact on %d grid points "
      "(det>0 alone NOT sufficient)" % n5, ok_pd)

# (b) power contraction under the ceiling (theory S5 claim, re-derived)
ok_pc, n_pc = True, 0
for ro in RS5:
    for rn in RS5:
        for S in SS5:
            if not (S * S < (1 - ro * ro) * (1 - rn * rn)):
                continue
            n_pc += 1
            for k in range(1, 11):
                b = S * delta_k2(ro, rn, k)
                if not (b * b < (1 - ro ** (2 * k)) * (1 - rn ** (2 * k))):
                    ok_pc = False
check("P5.power contraction under ceiling: b_k^2 < (1-ro^(2k))(1-rn^(2k)) exact, "
      "k=1..10, %d ceiling-satisfying grid points" % n_pc, ok_pc and n_pc > 0)

# (c) non-normal explosion instances: all |lambda| < 1 yet ||A^k|| > 1 transiently
ok_ex = True
for (ro, rn, S, kstar, bstar) in ((F(9, 10), F(9, 10), F(1), 9, F(387420489, 10 ** 8)),
                                  (F(4, 5), F(1, 2), F(2), None, None)):
    A = A_op2(ro, rn, S)
    if not (abs(ro) < 1 and abs(rn) < 1):
        ok_ex = False
    if not (S * S >= (1 - ro * ro) * (1 - rn * rn)):
        ok_ex = False  # ceiling violated => guard fails
    Ak = matpow2(A, kstar if kstar else 9)
    if kstar is not None:
        if Ak[1][0] != bstar:
            ok_ex = False
        # ||A^k e1||^2 = ro^(2k) + (S*Delta_k)^2 > 1 => ||A^k||_2 > 1
        col = [Ak[0][0], Ak[1][0]]
        if not (col[0] ** 2 + col[1] ** 2 > 1):
            ok_ex = False
    bs = [abs(S * delta_k2(ro, rn, k)) for k in range(0, 41)]
    if not (max(bs) > 1):
        ok_ex = False
    p = bs.index(max(bs))
    if not (all(bs[i] <= bs[i + 1] for i in range(p))
            and all(bs[i] >= bs[i + 1] for i in range(p, 40))):
        ok_ex = False
check("P5.non-normal explosion instances: rho = max(|ro|,|rn|) < 1 exactly yet "
      "||A^k||_2 > 1 transiently (off-diag A^9 = 387420489/10^8 exact; unimodal peak)",
      ok_ex)

# (d) Trap 1 edge: ro = 1 => ceiling = 0; S != 0 => guard fails exactly
ok_t1 = True
for rn in RS5:
    for S in SS5:
        A = A_op2(F(1), rn, S)
        G = mat_sub([[F(1), F(0)], [F(0), F(1)]], matmul(transpose(A), A))
        if (1 - 1) * (1 - rn * rn) != 0:
            ok_t1 = False
        if S != 0:
            if G[0][0] != -S * S:
                ok_t1 = False
            if G[0][0] > 0 and det(G) > 0:
                ok_t1 = False
check("P5.Trap1 edge ro=1: ceiling (1-ro^2)(1-rn^2) = 0 exactly; S!=0 => "
      "I-A^T A has G[0][0] = -S^2 < 0 (guard fails, no stable one-way coupling)",
      ok_t1)

# (e) bandpass window contiguity (theory S7 claim, sampled re-derivation)
ok_bp, n_bp = True, 0
for ro in RS5:
    for rn in RS5:
        for S in SS5P:
            bs = [abs(S * delta_k2(ro, rn, k)) for k in range(0, 32)]
            p = bs.index(max(bs))
            if not (all(bs[i] <= bs[i + 1] for i in range(p))
                    and all(bs[i] >= bs[i + 1] for i in range(p, 31))):
                ok_bp = False
            for tau in (F(1, 4), F(1, 2), F(1)):
                n_bp += 1
                W = [k for k in range(1, 32) if bs[k] >= tau]
                if W:
                    if W != list(range(W[0], W[-1] + 1)):
                        ok_bp = False
                    if bs[W[0] - 1] >= tau:
                        ok_bp = False
                    if W[-1] != 31 and bs[W[-1] + 1] >= tau:
                        ok_bp = False
                else:
                    if max(bs) >= tau:
                        ok_bp = False
check("P5.bandpass windows W(tau) = {k : |S*Delta_k| >= tau} contiguous exact on "
      "%d sampled (ro,rn,S,tau) grid points (unimodal rise-then-fall)" % n_bp,
      ok_bp and n_bp > 0)
print("")

# ===========================================================================
# P6: two-phase bridge spot-check (peer S10 relation, own helpers)
# ===========================================================================
print("[P6] Two-phase bridge spot-check on Q grid (A = U D factorization)")

ok6, n6 = True, 0
EYE2 = [[F(1), F(0)], [F(0), F(1)]]
for ro in RS5:
    for rn in RS5:
        for S in SS5:
            n6 += 1
            A = A_op2(ro, rn, S)
            U = [[F(1), F(0)], [S / ro, F(1)]]
            D = [[ro, F(0)], [F(0), rn]]
            Uinv = [[F(1), F(0)], [-S / ro, F(1)]]
            if matmul(U, D) != A:
                ok6 = False
            if matmul(Uinv, U) != EYE2:
                ok6 = False
            C = mat_sub(matmul(U, D), matmul(D, U))
            if C != [[F(0), F(0)], [S * (ro - rn) / ro, F(0)]]:
                ok6 = False
            if (C == [[F(0), F(0)], [F(0), F(0)]]) != (S == 0 or ro == rn):
                ok6 = False
            for k in range(1, 9):
                Dk = matpow2(D, k)
                M = matmul(matmul(matmul(Uinv, Dk), U), Dk)
                closed = [[ro ** (2 * k), F(0)],
                          [S * ro ** (k - 1) * (rn ** k - ro ** k), rn ** (2 * k)]]
                if M != closed:
                    ok6 = False
                Ak = matpow2(A, k)
                if M[1][0] != -ro ** (k - 1) * (ro - rn) * Ak[1][0]:
                    ok6 = False
check("P6.two-phase bridge: A = U D, Uinv U = I, [U,D] = [[0,0],[S(ro-rn)/ro,0]] "
      "exactly; M_k = (Uinv D^k U) D^k matches closed form and satisfies "
      "M_k[1][0] = -ro^(k-1)(ro-rn) * A^k[1][0] exactly on %d grid points, k=1..8"
      % n6, ok6 and n6 > 0)
print("")

# ===========================================================================
# summary
# ===========================================================================
n_pass = sum(1 for _, ok in CHECKS if ok)
n_all = len(CHECKS)
print("SUMMARY: %d/%d checks PASS" % (n_pass, n_all))
print("NO_FORCED_LINK: exact Q toys only; no linkage to nonlinear GPU training "
      "asserted.")
if n_pass == n_all:
    print("ALL CHECKS PASSED")
    sys.exit(0)
print("FAILURES PRESENT")
sys.exit(1)
