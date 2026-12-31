# Expansion Non-Normal Ratchet Theory: Exact Bare-Operator Bridge (Stage A to B)

## 0. Scope, vocabulary discipline, and NO_FORCED_LINK demarcation

Everything in this document is stated and proven in **exact rational arithmetic
(ℚ)** for explicit finite matrices. Every term, *expansion operator, shear,
damping, recalibration window, incoming-channel gain, percolation threshold* is
defined below as an exact matrix/number notion. No external machine-learning
vocabulary is used as a substitute for a definition or a proof (zero vocabulary
smuggling on the Stage A to B bridge).

**NO_FORCED_LINK.** These are exact results about linear operators over ℚ only.
Nothing here asserts anything about any nonlinear training system, simulator, or
hardware run; any bridge to such systems is a separate empirical claim and is
explicitly **not** made here.

Companion exact verification suite: `verify_expansion_ratchet_theory.py`
(pure stdlib `int`/`Fraction`, zero floats, zero bare `assert`s (self-scanned
via `ast`); deterministic stdout; the three run modes
`python3 -I -B`, `python3 -I -O -B`, `python3 -I -B -W error` produce
byte-identical stdout and 0 B stderr with bytecode writing disabled).
Suite result at time of writing: **18/18 check groups PASS**,
output digest `sha256=9d6378f434325e9790d3d8083d3c96ccfc743d808a3653a66776c88e44c14390`.

---

## 1. The expansion operator

Scalar (linearized 2×2) form, with `r_o` = old-block retention, `r_n` = new-block
retention, `S` = one-way incoming coupling (all in ℚ):

```
A(S, r_o, r_n) = [[ r_o, 0 ],
                  [ S,  r_n ]]
```

Block form (`d_o` old + `d_n` new channels), `R_o ∈ ℚ^{d_o×d_o}`,
`R_n ∈ ℚ^{d_n×d_n}`, `S_b ∈ ℚ^{d_n×d_o}`:

```
A = [[ R_o, 0   ],
     [ S_b, R_n ]]
```

The exactly-zero top-right block is the **zero output shock**: the new block has
no outgoing coupling at birth, and (Theorem 1) it stays exactly zero under all
powers.

## 2. Theorem 1: exact powers of the block-triangular shear

For all `k ≥ 0`:

```
A^k = [[ r_o^k,        0      ],
       [ S·Δ_k,        r_n^k  ]],
Δ_k = Σ_{j=0}^{k-1} r_o^j · r_n^(k-1-j)
    = (r_o^k - r_n^k)/(r_o - r_n)   (r_o ≠ r_n)
    = k·r^(k-1)                    (r_o = r_n = r).
```

*Proof.* Induction on `k`. Writing `A^k = [[a_k, 0],[b_k, c_k]]`, multiplication
by `A` gives `a_{k+1} = r_o a_k`, `c_{k+1} = r_n c_k`,
`b_{k+1} = r_o b_k + S r_n^k`, with `a_0 = c_0 = 1`, `b_0 = 0`. Hence
`a_k = r_o^k`, `c_k = r_n^k`, and `Δ_k := b_k/S` satisfies
`Δ_{k+1} = r_o Δ_k + r_n^k`, `Δ_0 = 0`. The geometric-sum form satisfies the same
recurrence and initial condition (telescoping), and the divided-difference form
is the closed form of that recurrence for `r_o ≠ r_n`; the equal-rate form is its
limit. ∎

Block form (same induction on blocks):

```
A^k = [[ R_o^k,                                   0     ],
       [ Σ_{j=0}^{k-1} R_n^j S_b R_o^(k-1-j),    R_n^k ]]
```

and the top-right block is exactly `0` for every `k`. **the zero output shock
persists under all powers**.

The **k-step incoming-channel gain** (old-to-new signal transfer) is
`b_k := S·Δ_k`. Note `b_0 = 0`, `b_1 = S` (O(1) at birth, the wake-up saddle is
broken at step 1, not at second order), `b_2 = S(r_o + r_n)`.

## 3. Theorem 2: exact spectral norm of `A^k`

Let `M = A^k`, `T_k = tr(MᵀM)`, `P_k = det(MᵀM)`. Then exactly:

```
T_k = r_o^(2k) + r_n^(2k) + b_k²,      P_k = r_o^(2k) · r_n^(2k) = det(M)²,
||A^k||₂² = ( T_k + √(T_k² - 4 P_k) ) / 2,
T_k² - 4 P_k = (r_o^(2k) - r_n^(2k))² + b_k²·(b_k² + 2 r_o^(2k) + 2 r_n^(2k)) ≥ 0.
```

The square root is generally irrational, so all exact claims about it are made
through the characteristic polynomial `x² - T_k x + P_k`, which `MᵀM` satisfies
exactly (Cayley-Hamilton, verified entrywise in the suite, section S3).

## 4. Theorem 3: exact Sylvester safety ceiling

```
G := I - AᵀA = [[ 1 - r_o² - S²,   -S r_n ],
                [ -S r_n,          1 - r_n² ]],
det G = (1 - r_o²)(1 - r_n²) - S²        (exact identity).
```

**Ceiling theorem.** `G ≻ 0` (positive definite) ⟺
`|r_o| < 1 ∧ |r_n| < 1 ∧ S² < (1 - r_o²)(1 - r_n²)`.
Moreover `G ≻ 0 ⟺ ||A||₂ < 1`.

*Proof.* For a 2×2 symmetric matrix, PD ⟺ top-left entry `> 0` and determinant
`> 0`. If `|r_o| ≥ 1` the top-left entry `1 - r_o² - S² ≤ 0`. If `|r_o| < 1` and
`|r_n| ≥ 1` then `det G ≤ -S² ≤ 0`. If both `|r_o|, |r_n| < 1` then
`(1-r_o²)(1-r_n²) ≤ 1-r_o²`, so `det G > 0` implies top-left `> 0`, and
`det G > 0 ⟺ S² < (1-r_o²)(1-r_n²)`. ∎

**Corollary (zero transient growth under the ceiling).** If the ceiling holds
then `||A^k||₂ ≤ ||A||₂^k < 1` for all `k`.

**Corollary (exact power contraction).** If `S² < (1-r_o²)(1-r_n²)` then for
every `k ≥ 1`, applying the ceiling theorem to the lower-triangular `A^k`:

```
b_k² < (1 - r_o^(2k))(1 - r_n^(2k))  , every power A^k is itself strictly
                                          2-norm contractive.
```

(Verified exactly on the suite grid, section S5.)

**Boundary.** `S² = (1-r_o²)(1-r_n²)` gives `det G = 0`: positive *semi*definite,
**not** PD, the ceiling is tight and the safe set is open.

**Warning (independent-oracle witness, recorded in suite S12).** `det G > 0`
alone does **not** imply PD: `r_o = r_n = 2, S = 0` gives `det G = 9 > 0` with
`G` negative definite. The `|r_o|, |r_n| < 1` hypotheses are essential.

## 5. Theorem 4: non-normal explosion with all `|λ| < 1`

`spec(A) = {r_o, r_n}` (triangular). If `|r_o|, |r_n| < 1` but
`S² ≥ (1-r_o²)(1-r_n²)`, then `||A||₂ ≥ 1` while **every** eigenvalue lies in the
open unit disk.

**Concrete exact instance.** `r_o = r_n = 9/10`, `S = 1`: ceiling
`(19/100)² = 361/10000 < 1 = S²`. Here `b_k = k·(9/10)^(k-1)` and

```
b_9 = 9⁹/10⁸ = 387420489/100000000 > 1  ⟹  ||A⁹||₂ ≥ |b_9| > 1
```

(standard entry bound `|M_ij| ≤ ||M||₂`), although both eigenvalues equal
`9/10 < 1`. A second exact instance with distinct rates (`r_o = 4/5`,
`r_n = 1/2`, `S = 2`) is verified in suite S6.

*Continuous relaxation (real-analysis remark, not an exact rational claim):* for
`r_o = r_n = r` the peak of `k r^(k-1)` sits at `k* = -1/ln r` with value
`1/(e r |ln r|)`, so `max_k |b_k| ~ |S|/(e(1-r)) → ∞` as `r → 1⁻` with `S` fixed:
transient growth is unbounded while all `|λ| < 1`. Integer peak steps are found
exactly by direct comparison (e.g. `r = 1/2 → {1,2}`, `r = 3/4 → {3,4}`,
`r = 9/10 → {9,10}`).

## 6. Theorem 5: exact bandpass recalibration window; Trap 1 and Trap 5

For `0 < r_o, r_n < 1` and `S > 0`, the gain sequence `b_k = S·Δ_k` is strictly
positive, `b_0 = 0`, `b_1 = S`, and **unimodal in k** (single peak, plateaus
allowed). *Proof sketch:* for `r_o ≠ r_n`, `b_k ∝ ±(r_o^k - r_n^k)` and the
derivative of `r_o^k - r_n^k` has exactly one zero in `k > 0` (the ratio
`(r_o/r_n)^k` is monotone); for `r_o = r_n = r`, `b_k = kSr^(k-1)` has the single
critical point `k* = -1/ln r > 0`. Hence for any threshold `τ > 0` the
**percolation window**

```
W(τ) = { k ≥ 1 : b_k ≥ τ } = [k_min, k_max] ∩ ℕ
```

is an exact **contiguous integer interval**, empty iff `τ > max_k b_k`
(verified on the suite grid, section S7: 768 window instances, all contiguous,
all boundary-consistent).

**Trap 5 (late-birth tax), exact.** If the recalibration window ends at
`K < k_min(τ)`, the new channel never crosses threshold:
`max_{k ≤ K} b_k < τ`, even though the shear `S = b_1` is O(1). The suite
enumerates 32 grid instances with `k_min ≥ 2` and `S < τ ≤ max_k b_k`. If birth
happens late under a decaying schedule, the effective shear `S_eff` shrinks; when
`S_eff · max_k Δ_k < τ` the window is empty at *every* `K` (permanent
under-percolation).

**Trap 1 (frozen old block), exact.** `r_o = 1` forces the ceiling
`(1-r_o²)(1-r_n²) = 0`, so **no nonzero shear is safe** (`G₀₀ = -S² < 0`).
With `S ≠ 0`: the old diagonal of `A^k` stays exactly `1` for all `k`
(eigenvalue exactly 1, permanent residual floor, no damping of old-block error).
With `S = 0` (decoupling): `b_k ≡ 0` for all `k`, the new channel never wakes.
Either branch stalls co-adaptation (suite S8).

## 7. Theorem 6: differential retention: exact gain monotonicity, safety interval, optimal ratio, **conditional, not universal**

Finite-horizon wake-up gain `G_K(r_o) := Σ_{k=1}^{K} b_k²`.

**(1) Strict monotonicity (fixed `S ≠ 0`, fixed `r_n`, `K ≥ 2`).** `G_K` is
strictly increasing in `r_o ∈ (0,1)`. *Proof:* `Δ_k = Σ_j r_o^j r_n^(k-1-j)` is
strictly increasing in `r_o` for `k ≥ 2` (the `j ≥ 1` terms) and constant for
`k = 1`; `b_2 = S(r_o + r_n)` is strictly increasing, so `G_K` strictly
increases. (Suite S9a.)

**(2) Exact closed forms.** For `r_o ≠ r_n`:

```
G_K = S²/(r_o-r_n)² · [ r_o²(1-r_o^(2K))/(1-r_o²)
                       + r_n²(1-r_n^(2K))/(1-r_n²)
                       - 2 r_o r_n (1-(r_o r_n)^K)/(1-r_o r_n) ],
E_∞ = lim_{K→∞} G_K = S²/(r_o-r_n)² · [ r_o²/(1-r_o²) + r_n²/(1-r_n²)
                       - 2 r_o r_n/(1-r_o r_n) ].
```

Equal rates `r_o = r_n = r`, `x = r²`:

```
G_K = S² · Σ_{k=1}^{K} k² x^(k-1),
Σ_{k=1}^{K} k² x^(k-1) = [ (1+x) - x^K((K+1)² - (2K²+2K-1)x + K²x²) ] / (1-x)³,
E_∞ = S²(1+r²)/(1-r²)³.
```

(All verified exactly against direct summation, suite S9b-S9d, including the
exact tail identities `E_∞ - G_K` and a rigorous geometric tail bound.)

**(3) Safety interval.** With `r_n`, `S` fixed (`S² < 1 - r_n²`), the ceiling is
`r_o² < 1 - S²/(1-r_n²) =: (r_o^safe)²`. By (1) the gain increases up to the
boundary; the boundary itself is semidefinite (Theorem 3), so the supremum is not
attained.

**(4) When differential strictly beats single-schedule, exact condition.**
Holding `S` and `r_n` fixed, the interval `r_o ∈ (r_n, r_o^safe)` is nonempty
⟺ `r_n² < 1 - S²/(1-r_n²)` ⟺ **`S² < (1-r_n²)²`**, exactly the condition that
the single-schedule configuration `r_o = r_n` is itself safe. On that interval
every `r_o` is safe (Theorem 3) and strictly increases `G_K` for all `K ≥ 2`
over the single schedule (suite S9e). If `S² ≥ (1-r_n²)²`, no `r_o > r_n` is
safe.

**(5) NO universal differential-LR win (falsification recorded, suite S12).**
`Δ_k` is symmetric under swapping `r_o <-> r_n`, so for fixed `S` the transfer
`b_k` is invariant under exchange of the two rates; and at **guard saturation**
`S² = (1-r_o²)(1-r_n²)` the saturated transfer
`b_k² = (1-r_o²)(1-r_n²)·Δ_k²` is swap-symmetric. Therefore any "differential
always wins" claim is **false**: the advantage exists only relative to a stated
comparison basis (what is held fixed: `S`, `r_n`, or the guard budget), and it
must be paid for with the tighter ceiling `(1-r_o²)(1-r_n²) < (1-r_n²)²`.

**(6) Optimal ratio, exact rational instance.** `r_n = 3/5`, `S = 12/25`:

```
(r_o^safe)² = 1 - (144/625)/(16/25) = 16/25   ⟹   r_o^safe = 4/5 exactly.
```

At `r_o = 4/5`: `det(I - AᵀA) = 0` (boundary, semidefinite). Any rational
`r_o ∈ (3/5, 4/5)`, e.g. `7/10`, is strictly safe (`det = 240/2500 > 0`) and
strictly beats the single schedule on `G_K` for `K = 2, 5, 10` (suite S9f).
Under the linear rate map `r_o = 1 - αt`, `r_n = 1 - ρt` (with `t = lr·K_old`
and `ρ = K_new/K_old` the stiffness-melt ratio), the learning-rate ratio is
`α = ρ(1-r_o)/(1-r_n)`, so in this instance

```
α* = ρ(1 - r_o^safe)/(1 - r_n) = ρ/2   exactly,
```

and `α* < ρ ⟺ r_o^safe > r_n ⟺ S² < (1-r_n²)²`.

## 8. Two-phase coupled update vs true coupled powers (Stage A to B bridge)

Shear-damping factorization (exact, `r_o ≠ 0`):

```
A = U·D,   U = [[1, 0], [S/r_o, 1]]  (unit lower shear),   D = diag(r_o, r_n).
```

**Commutator (exact):**

```
[U, D] = U D - D U = [[0, 0], [S(r_o - r_n)/r_o, 0]],
[U, D] = 0  ⟺  S = 0  ∨  r_o = r_n.
```

Anisotropic damping plus nonzero shear is *exactly* the non-commuting regime.

**Two-phase window update** `M_k := (U^{-1} D^k U)·D^k` (phase 1: `k` steps of
damping applied in the sheared frame; phase 2: `k` steps of bare damping) has the
exact closed form

```
M_k = [[ r_o^(2k),                              0       ],
       [ S·r_o^(k-1)·(r_n^k - r_o^k),           r_n^(2k) ]]
```

and its incoming transfer is exactly the true coupled transfer scaled by a known
factor:

```
M_k[1][0] = -r_o^(k-1)·(r_o - r_n) · (A^k)[1][0]     for all r_o, r_n, k ≥ 1
```

(both sides vanish when `r_o = r_n`). Since `|r_o^(k-1)(r_o - r_n)| < 1` for
`r_o, r_n ∈ (0,1)`, `k ≥ 1`, `r_o ≠ r_n`, the phase-separated update
**systematically under-delivers** the wake-up signal relative to true coupled
powers `A^k`; and `M_k ≠ A^k` whenever `r_o, r_n ∈ (0,1)`, `k ≥ 1` (diagonal
`r_o^(2k) ≠ r_o^k`). The discrepancy between decoupled-phase and coupled
multi-step updates is governed exactly by the commutator `[U, D] ∝ S(r_o - r_n)`.
(All verified exactly, suite S10.)

## 9. Verification map

| Suite section | Theorem / claim verified exactly |
|---|---|
| S1 | Thm 1 power formula, zero outgoing block, both `Δ_k` forms (3520 pts) |
| S2 | Thm 1 block form `d_o + d_n = 2 + 2`, zero output shock under powers |
| S3 | Thm 2 trace/det/discriminant identities, Cayley-Hamilton (2560 pts) |
| S4 | Thm 3 det identity + PD ⟺ triple condition, incl. `|r| ≥ 1` edges (1008 pts) |
| S5 | Cor. power contraction `b_k² < (1-r_o^(2k))(1-r_n^(2k))` (141 pts) |
| S6 | Thm 4 explosion instances (`9/10, 9/10, 1` and `4/5, 1/2, 2`), unimodality |
| S7 | Thm 5 bandpass contiguity + boundaries (768 windows), 32 Trap-5 instances |
| S8 | Trap 1: ceiling collapse at `r_o = 1`, permanent residual, decoupled null |
| S9a-f | Thm 6: monotonicity, finite/infinite closed forms, tails, safe interval, optimal instance `r_n=3/5, S=12/25 → r_o^safe=4/5, α*=ρ/2` |
| S10 | §8 factorization, commutator, `M_k` closed form, exact transfer relation |
| S12 | Oracle witnesses: `det>0` ⇏ PD; boundary semidefinite; `Δ_k` swap symmetry (no universal differential win) |
| S11 | Self-scan: zero bare `assert`s, zero floats in this file |

Reproducibility: pure stdlib; exact `int`/`Fraction` only; deterministic stdout;
`python3 -I -B`, `python3 -I -O -B`, `python3 -I -B -W error` → byte-identical
stdout, 0 B stderr, no bytecode cache. Suite output digest:
`sha256=9d6378f434325e9790d3d8083d3c96ccfc743d808a3653a66776c88e44c14390`.
