# Expansion Ratchet Sim Study: Exact int/Fraction Discrete Capacity-Expansion Benchmark

Companion to `verify_expansion_ratchet_sim.py` (pure stdlib, exact `int`/`Fraction`
arithmetic, zero floats, no `assert`, deterministic output).

**NO_FORCED_LINK demarcation (binding):** every result in this study is an exact
linear-algebraic statement over Q about *linearized toy systems*. Nothing here
asserts, implies, or forces any property of nonlinear GPU training dynamics
(LLG/BAOAB-style integrators, spinor-flow-style nonlinear training, or any other
nonlinear simulator). The exact toys and any nonlinear trainer are strictly
demarcated; no linkage between them is claimed.

## Reproduction

```
python3 -I -B       verify_expansion_ratchet_sim.py   # mode A
python3 -I -O -B    verify_expansion_ratchet_sim.py   # mode B
python3 -I -B -W error verify_expansion_ratchet_sim.py # mode C
```

All three modes exit 0, emit **byte-identical stdout**, **0 bytes stderr**, and
create **no `__pycache__`** (run with `PYTHONDONTWRITEBYTECODE=1`; the script
imports only stdlib modules, so `-B` plus stdlib-only imports keeps PYCACHE=0).

SHA-256 (this build):

```
1761262e291011bedd51b40ec4cdb4f0cd464cfcedfabb35ad77cf85b0b322f1  verify_expansion_ratchet_sim.py
```

Result: **92/92 checks PASS** in all three modes.

## P1: Zero-Shock Outgoing Isolation vs Naive Perturbation Nulls

Setup: old task `L = 1/2||W_oo x_o + W_on x_n - t_o||^2` with exact rational
`W_oo = [[2,1],[0,3]]`, `x_o = (1,2)`, `x_n = (1,-1)`, `t_o = (3,1)`;
`L_base = 13` exactly. Expansion adds a new block with incoming coupling `S`
and self-block `W_nn` (block lower-triangular `[[W_oo, 0],[S, W_nn]]`, i.e.
outgoing block `W_on = 0`).

- **Triangular (outgoing isolation):** `|DeltaL_0| == 0` **exactly** for three
  distinct `(S, W_nn)` variants with `S != 0`, `W_nn != 0`. The old-task loss
  stays **exactly** constant (`DeltaL_k = 0` for all `k`) over 5 exact GD steps
  that train only the new block, isolation persists multi-step.
- **Matched nulls** (same Frobenius mass `||·||_F^2 = 6` injected into the
  *outgoing* block instead): dense null `D = [[1,1],[2,0]]` gives
  `DeltaL_0 = 12 != 0` exactly; symmetric null `Sym = [[2,1],[1,0]]` gives
  `DeltaL_0 = 7 != 0` exactly. The shock persists exactly over the same 5 steps
  (`L_old = 25` and `20` vs base `13`).

Conclusion: zero birth-shock on the pre-existing task is a *structural*
property of the block-triangular outgoing isolation, not of parameter count or
perturbation mass, matched-mass dense/symmetric perturbations shock the old
task by exact nonzero rationals.

## P2: Wake-Up Saddle Break vs Passive-Init Null (exact O(1) vs O(eps^2))

Setup: two-layer linear readout `y = W_oo z_o + W_on h`, `h = S z_o`,
`L = 1/2||y - t||^2`, `||r_0||^2 = 26` exactly, GD on `W_on` only with
`lr = 1/16` (one-way active: `S` frozen carrying the signal).

- **Exact saddle (passive, eps = 0):** `S = 0, W_on = 0` gives
  `grad_{W_on} = 0` and `grad_S = 0` **exactly**, first-order stuck.
- **Step-1 wake-up gradient:** active (`S != 0`, `||h||^2 = 10`):
  `||grad_{W_on}||^2 = 260` exactly, eps-independent (O(1)). Passive
  (`S = eps*J`, `||J z_o||^2 = 5`): `||grad_{W_on}||^2 = 130*eps^2` **exactly**
  for `eps in {1/2, 1/4, 1/8}` (O(eps^2)). Separation ratio `= 2/eps^2`
  exactly (8, 32, 128).
- **Step-k (k = 0..6):** direct exact iteration matches the closed form
  `g_k^2 = q^(2k) * ||r_0||^2 * ||h||^2`, `q = 1 - lr*||h||^2`, in both regimes.
  Active keeps an exact O(1) floor `>= 260*(9/64)^6 > 0`; passive stays under
  the exact O(eps^2) ceiling `<= 130*eps^2`, with per-step loss progress
  bounded exactly by `L_0 - L_k <= 13*2k*(5 eps^2/16)`. Signal^2 is `10` vs
  `5 eps^2` at **every** step.
- **One-step loss decrease:** active `DeltaL_1 = -715/64` exactly (O(1));
  passive `DeltaL_1 = -65 eps^2/8 + 325 eps^4/256` exactly (leading term
  O(eps^2)), verified as an exact polynomial identity in eps at three values.

Conclusion: one-way active init (`S != 0` first, `W_on = 0`) breaks the
birth saddle at first order with O(1) gradient/signal; passive init with eps
jitter escapes only at second order, O(eps^2), an exact, eps-scaled
separation at every step k.

## P3: Trap 1 & Trap 5 Exact 4x4 Toy; Differential-LR Winner Under Sylvester Guard

Task: coupled linear-quadratic regression `L(th) = 1/2||A th - b||^2` with
exact rational symmetric `A = [[2,0,1,0],[0,2,0,1],[1,0,2,0],[0,1,0,2]]`,
`theta* = (1,1,3,3)`, `b = (5,5,7,7)`, `G = A^T A`, `c = A^T b`
(consistency `A theta* = b`, `G theta* = c` verified exactly). Block-diagonal
LR `D = diag(lr_old, lr_old, lr_new, lr_new)`; horizon `T = 40`;
threshold `tau = 1/100`. Update matrix `M = I - D G`.

- **Trap 1 (naive freeze, `lr_old = 0`, `lr_new = 1/8`):** exact permanent
  residual floor `L_floor = 9/5 > 0` (exact 2x2 solve over the new coords with
  old coords frozen). `L_k >= 9/5` for **all** `k = 0..40` exactly; `L_T` sits
  `10^-33 .. 10^-32` above the floor, never below, never reaches `tau`.
- **Trap 5 (single small/decaying LR tail, `lr_new = lr_old << 1`):**
  decaying tail `lr_k = (1/8)(9/10)^k` gives `L_T in [10^-1, 10^0) > tau`;
  constant small tail `lr = 1/16` gives `L_T in [10^-2, 10^-1) > tau`. Both
  fail the threshold within the fixed horizon (exact comparisons).
- **Differential LR (`lr_old = 1/16`, `lr_new = 1/8`, so `lr_new > lr_old > 0`)
  under the exact Sylvester shear guard:** all four leading principal minors of
  `I - M^T M` are positive exactly
  (`71/256, 5041/65536, 106855/4194304, 2265025/268435456`), so `||M||_2 < 1`.
  Result: `L_T in [10^-4, 10^-3) < tau`, beats **both** controls exactly
  (`L_T^diff < L_T^freeze`, `< L_T^decaying`, `< L_T^constant`) and stays
  **strictly norm-bounded**: `||e_{k+1}||^2 < ||e_k||^2` for every
  `k = 0..39`, verified per-step in exact arithmetic.
- **Unguarded high-shear (`lr_new = 7/20`), blows up despite `rho < 1`:**
  `M` decouples exactly into two identical 2x2 blocks; the 2x2 Jury criterion
  holds exactly (`P(1) = 63/320 > 0`, `P(-1) = 23/320 > 0`,
  `|det| = 277/320 < 1`), so `rho(M) < 1` **exactly**. Yet the non-normal
  shear gives an exact witness `||M v||^2 = 15569/3200 > 2 = ||v||^2`
  (`v = (1,1,0,0)`), and the exact iteration shows transient norm blow-up:
  `max_k ||e_k||^2 = 85289/3200 > 20 = ||e_0||^2`, non-monotone from `k = 0`,
  and `L_T in [10^0, 10^1) > tau`, it fails the threshold *despite*
  `rho < 1`, while the guarded differential run succeeds.

Conclusion: the Sylvester guard `I - M^T M > 0` (strict norm contraction) is
the exact demarcation between a differential-LR expansion that beats both
traps while staying norm-bounded, and an unguarded high-shear choice that
transiently blows up even though its spectral radius is below 1.

## P4: Exact Percolation-Mass Threshold (+1/+2/+3 vs +4 Symmetry Heads)

Model: `so(4)` over Q with skew basis `e_ij = E_ij - E_ji`. Backbone
`b = e12 + 2 e34` (regular); target invariant commutator subspace
`T = span{e13, e14, e23, e24}` (dim 4). Verified exactly: `[b, T] subset T`
(ad-invariance), `[T, T] subset Cartan = span{e12, e34}` (so cross-commutators
of aligned heads add **zero** T-coverage), and `ad_b|_T` is invertible over Q
with `det = 9 != 0` exactly. Achievable subspace = span of all commutators
`[x, y]` over `{b} union heads`; residual = exact sum of squared distances
from the T-basis to that span (exact rational Gram projection).

- **Aligned symmetry heads** `h_i ∈ T` (`e13, e14, e23, e24`): residual is
  **exactly** `6, 4, 2, 0` for `+1, +2, +3, +4` heads, a perfectly linear
  exact percolation mass. Below threshold, an exact rational witness
  `u ∈ T`, `u != 0`, orthogonal to the achievable span exists in every case
  (`||u||^2 = 2, 5/2, 5/2`); at `+4` (dimension threshold crossed) the
  residual is **exactly 0**.
- **Matched null A (count without mass):** 4 copies of one head (count 4,
  rank 1) leave residual `= 6 > 0` exactly.
- **Matched null B (count without alignment):** 4 Cartan-aligned heads leave
  residual `= 8 > 0` exactly (zero T-coverage).
- **Matched null C (leaky dense heads):** 2 heads with Cartan leakage gain
  partial coverage via cross-commutators but residual `= 3 > 0` exactly.
  still below threshold; zero residual requires the exact full-rank aligned
  threshold crossing.

Conclusion: below-rank channel additions cannot span the invariant commutator
subspace (exact positive residual with exact rational witnesses); crossing the
exact dimension threshold `+4 = dim T` with full-rank aligned heads hits
exact zero residual. The threshold is about rank/mass and alignment, not
channel count.

## P5: Cross-Checks on Peer Theory Grid Instances (independent re-derivation)

Concrete Q grid points from the companion theory artifact, re-derived with this
file's own exact helpers (no shared code): one-way operator
`A = [[ro, 0], [S, rn]]`, off-diagonal of `A^k` equal to `S*Delta_k` with
`Delta_k = sum_{j<k} ro^j rn^(k-1-j)`.

- **det identity:** `det(I - A^T A) = (1-ro^2)(1-rn^2) - S^2` exact on all
  **1008** grid points (including edge cases `ro in {1, -1/2, 6/5, 0}`,
  `S in {0, 2}`).
- **PD iff:** `I - A^T A` positive definite (Sylvester: `G[0][0] > 0`,
  `det > 0`) **iff** `|ro| < 1`, `|rn| < 1`, and
  `S^2 < (1-ro^2)(1-rn^2)`, exact equivalence on all 1008 grid points;
  `det > 0` alone is NOT sufficient.
- **Power contraction under the ceiling:** on all 141 ceiling-satisfying grid
  points, `b_k^2 < (1-ro^(2k))(1-rn^(2k))` exact for `k = 1..10`.
- **Non-normal explosion instances:** `ro = rn = 9/10, S = 1` (and
  `ro = 4/5, rn = 1/2, S = 2`): `rho = max(|ro|,|rn|) < 1` exactly and the
  ceiling is violated, yet `||A^k||_2 > 1` transiently, off-diagonal of
  `A^9` is exactly `387420489/10^8`, `||A^9 e_1||^2 > 1`, and `|S*Delta_k|`
  is exactly unimodal (rise-then-fall) over `k = 0..40`.
- **Trap 1 edge:** `ro = 1` gives ceiling `(1-ro^2)(1-rn^2) = 0` exactly; for
  `S != 0`, `I - A^T A` has `G[0][0] = -S^2 < 0`, the guard fails exactly,
  no stable one-way coupling exists at the spectral edge.
- **Bandpass contiguity:** windows `W(tau) = {k : |S*Delta_k| >= tau}` are
  exactly contiguous (unimodal rise-then-fall) on all **576** sampled
  `(ro, rn, S, tau)` grid points, `tau in {1/4, 1/2, 1}`.

## P6: Two-Phase Bridge Spot-Check (peer S10 relation, own helpers)

On the Q grid (`ro, rn in {1/2, 2/3, 3/4, 4/5, 9/10, 1/3, 2/5, 3/5}`,
`S in {1/4, 1/2, 1, 3/2, -1/2}`, 320 points, `k = 1..8`), re-derived with this
file's own helpers: `A = U D` with `U = [[1,0],[S/ro,1]]`, `D = diag(ro, rn)`;
`Uinv U = I` exactly; commutator `[U,D] = [[0,0],[S(ro-rn)/ro,0]]` exactly
(zero iff `S = 0` or `ro = rn`); `M_k = (Uinv D^k U) D^k` matches the closed
form `[[ro^(2k), 0],[S ro^(k-1)(rn^k - ro^k), rn^(2k)]]` exactly; and the
transfer relation `M_k[1][0] = -ro^(k-1)(ro-rn) * A^k[1][0]` holds exactly.

## T3 Hygiene Repairs (post-oracle-attack)

Three checks flagged as vacuous/cannot-fail by the independent oracle were
repaired into genuinely fail-able checks (math unchanged, all re-verified):

1. **grad_S saddle check** previously asserted literal `True`; now computes
   `grad_S = W_on^T r z_o^T` explicitly from the traced iteration state and
   checks every entry is exactly 0. Added computed wake-up checks: active
   `grad_S = 0` at init, `!= 0` at step 1 with entrywise identity
   `grad_S_1 = -lam*(r0.r1)*outer(h, z_o)`; passive `||grad_S_1||^2 <=
   4225/64 * eps^2` exactly (O(eps^2) escape).
2. **P2 signal check** previously a tautology on constants; now reads the
   signal `h_k` from the iteration trace at every step `k = 0..6` (active
   `== 10`, passive `== 5 eps^2`, per-step ratio `2/eps^2`) and verifies the
   traced gradient equals `outer(r_k, h_k)` entrywise at every step.
3. **P1 multi-step isolation loop** previously re-evaluated a frozen
   expression; now recomputes the old-task loss each step from the FULL 4x4
   expanded forward pass `[[W_oo, W_on],[S_k, W_nn_k]] (x_o, x_n)` (can fail
   if old output ever depends on the new block) and additionally requires
   non-triviality: the new block provably moved AND the new-task loss
   strictly decreased over the 5 steps, while the old-task loss stayed
   exactly constant (triangular) / exactly shifted (nulls).

## Parity & Hygiene Certificate

- 3-mode byte-identical stdout (`-I -B`, `-I -O -B`, `-I -B -W error`),
  exit code 0 in all modes, 0 bytes stderr in all modes, PYCACHE=0
  (no `__pycache__` created; stdlib-only imports; `PYTHONDONTWRITEBYTECODE=1`).
- Output is hash-seed independent (no set/dict ordering in output paths), so
  `-I` (which ignores `PYTHONHASHSEED`) cannot change the bytes.
- No floats anywhere in the script; all claims are exact `int`/`Fraction`
  comparisons. No `assert` statements (safe under `-O`); no warnings
  (safe under `-W error`).
- Files contain no internal identifiers, no product names, and no host
  paths; all paths herein are relative.
- NO_FORCED_LINK: exact Q linearized toys only; no claimed linkage to
  nonlinear GPU training (LLG/BAOAB-style integrators or spinor-flow-style
  nonlinear training).
