# Why Peel the Expansion-Ratchet: False-Bedrock Sieve T1-T4

## Purpose

This peel pass removes false bedrock before any seal is applied. A claim
that survives exact verification but rests on smuggled vocabulary, inexact
arithmetic, unmatched nulls, or unstated hypotheses is false bedrock: it
looks proven, and every downstream claim built on it inherits the rot.
This document records the T1-T4 sieve applied to the block-triangular
non-normal expansion-ratchet claims, with exact `int`/`Fraction` evidence
from the independent oracle `verify_expansion_ratchet_independent.py`
(0 shared code with any other script, zero bare asserts, zero float
literals, matched null for every claim).

## The T1-T4 false-bedrock sieve

- **T1. Vocabulary smuggling.** Nonlinear training-dynamics vocabulary
  (spinor/LLG/BAOAB-style integrator language, GPU training narratives)
  presented as if it were proven by exact linear-algebraic toys. Sieve:
  every exact claim must be statable in bare operator language
  (`A = [[r1,0],[S,r2]]`, norms, determinants) with zero training terms.
- **T2. Inexact arithmetic bedrock.** Float or decimal evidence offered
  as exact proof. Sieve: source scan for float literals (must be 0), all
  comparisons in exact rational arithmetic, boundary cases constructed as
  exact rationals (e.g. ceiling `144/625 = (12/25)^2` hit exactly by
  `S = 12/25`).
- **T3. Unmatched nulls.** A phenomenon claimed without a control that
  differs in exactly the tested factor. Sieve: every claim carries a
  matched null, rival candidate ceilings (too strict / too loose),
  spectral-radius-only control, equal-`r` control, brute-force vs
  closed-form cross-check.
- **T4. Unstated hypothesis / domain smuggling.** A theorem stated
  without the domain conditions that make it true. Sieve: every
  equivalence claim is tested both inside and outside its hypothesis
  region, and counterexamples outside the region are reported, not hidden.

## Sieve results (exact evidence)

1. **Determinant identity. SURVIVES (T2, T3).**
   `det(I - A^T A) = (1 - r1^2 - S^2)(1 - r2^2) - (S r2)^2
   = (1 - r1^2)(1 - r2^2) - S^2`.
   Per-variable degree is 2 in each of `r1, r2, S`; equality on a
   5-point-per-variable grid (125 points) therefore *proves* the
   polynomial identity. Structure entries verified separately.

2. **Sylvester ceiling. SURVIVES ONLY WITH HYPOTHESIS (T4 catch).**
   `I - A^T A > 0` iff `S^2 < (1 - r1^2)(1 - r2^2)` **holds only when
   `|r1| < 1` and `|r2| < 1`**. As stated without that hypothesis it is
   FALSE: 73 grid counterexamples with `|r_i| >= 1` have `det > 0` while
   the matrix is not positive definite (witness `r1 = r2 = 2, S = 0`:
   `det = 9 > 0`, leading entry `-3 < 0`, negative definite). Under
   `|r_i| < 1` the repair scan is clean (0 violations over 637 points).
   Boundary exactness: `S^2 =` ceiling gives `det = 0`, semidefinite,
   **not** PD; one rational step below/above flips PD exactly as predicted.

3. **Ceiling tightness. SURVIVES (T3).** Both rival candidate ceilings
   are falsified as matched nulls: the too-strict candidate
   `S^2 < 1 - r1^2 - r2^2` rejects a genuinely PD point
   (`r1 = r2 = 3/5, S = 3/5`: candidate `7/25 < S^2 = 9/25 <` true
   ceiling `256/625`, PD holds); the too-loose candidate
   `S^2 < 1 - r1^2 r2^2` admits a non-PD point (`r1 = r2 = 1/2, S = 4/5`:
   `S^2 = 16/25 < 15/16` candidate, but `> 9/16` true ceiling,
   `det = -31/400 < 0`). The exact ceiling is tight in both directions.

4. **Closed form of `A^k`. SURVIVES (T2, T3).**
   `(A^k)_{21} = S (r1^k - r2^k)/(r1 - r2)` for `r1 != r2`, and
   `k S r^{k-1}` for `r1 = r2 = r`; diagonal entries `r1^k, r2^k`,
   zero upper-right entry. Verified against direct exact matrix powers
   over 600 grid points, all entries.

5. **"Differential-LR strictly wins". FALSIFIED as a universal claim
   (T3, T4 catch).** The guard-saturated squared k-step incoming transfer
   `G(r1,r2,k) = (1 - r1^2)(1 - r2^2) * f(r1,r2,k)^2` is exactly symmetric
   in `(r1, r2)`. Win/lose map (exact rationals, equal-`r` matched
   control at identical `r1`):
   - `k = 1`: unequal wins iff `|r2| < |r1|` (49/49 grid points match).
   - `k = 2`: exact local phase boundary at `r1^2 = 1/3`, unequal wins
     near `r2 = r1` iff `r1^2 > 1/3` (all 4 probe points match prediction:
     `r1 = 1/4, 1/2` equal wins; `r1 = 3/4, 9/10` unequal wins).
   - Full grid map `k = 1..6`: 18 unequal-wins vs 36 equal-wins vs 18
     ties. Both universal directions ("differential always wins" and
     "differential never wins") are falsified; the truth is a
     `k`- and `r`-dependent phase map that must be stated with its
     region, or not stated at all.

6. **Non-normal explosion vs spectral bedrock, spectral null FALSIFIED
   (T3, T4 catch).** "All eigenvalues inside the unit circle" does not
   imply bounded iterates: `r1 = r2 = 1/2, S = 2` has eigenvalues
   `{1/2, 1/2}` yet `||A e_1||^2 = 17/4 > 1` (transient growth; 330 grid
   points above ceiling exhibit growth). Matched positive control: under
   the exact ceiling, 2568 grid `(point, k)` pairs show zero growth.
   the Sylvester guard `I - A^T A > 0` (equivalently `||A||_2 < 1`) is
   the correct bedrock, not the spectral radius.

7. **Peak-gain step `k_*`. SURVIVES (T2, T3).** For equal `r`, the shear
   term `k r^{k-1}` is exactly unimodal over `k = 1..64` with exact integer
   argmax: `r = 1/2 -> {1, 2}` (max `1`), `r = 3/4 -> {3, 4}` (max
   `27/16`), `r = 9/10 -> {9, 10}` (max `387420489/100000000`). Ties are
   real (plateaus), not numerical noise.

8. **Hygiene. SURVIVES (T1, T2).** Oracle source self-scan: 0 bare
   asserts, 0 float literals, 0 host paths. The `-W error` parity mode
   caught a genuine `ResourceWarning` (unclosed file) during development;
   fixed via context manager, the sieve working as intended.

## NO_FORCED_LINK demarcation (ironclad)

Everything proven here is exact **linear-algebraic** statement about the
bare `2x2` block-triangular operator and its powers: determinants,
positive-definiteness, closed-form entries, rational norm bounds. Nothing
herein derives, implies, or evidences any **nonlinear** training-dynamics
claim (no `S^2`/`S^3` nonlinear update rules, no stochastic-integrator
behavior, no hardware training results). Any bridge from these exact
operator facts to nonlinear training must be argued separately, with its
own exact or empirical evidence, and must not cite this oracle as proof.
Vocabulary crossing that boundary without new evidence is a T1 violation
and will be peeled.

## Verdict

Bedrock that survives peeling: the determinant identity, the ceiling
**with its `|r_i| < 1` hypothesis attached**, ceiling tightness, the
`A^k` closed form, the guard-based (not spectral) no-growth control, and
the exact peak-step table. Peeled as false bedrock: det>0-sufficiency
without hypothesis, both rival ceilings, the spectral-radius stability
bedrock, and every universal differential-LR win/lose claim.

## Peer-script attack results (independent 0-shared-code recomputation)

Recorded in `verify_expansion_ratchet_attacks.py` (24/24 checks PASS,
3-mode byte-identical, 0 B stderr, PYCACHE=0). Every helper written from
the mathematics; no peer code shared, imported, or copied.

**Sim bench, all substantive claims WITHSTAND:**
- Sylvester guard minors recomputed independently: `71/256, 5041/65536,
  106855/4194304, 2265025/268435456`, exact match, all positive.
- Unguarded Jury numbers recomputed: `P(1)=63/320, P(-1)=23/320,
  |det|=277/320, tr=-1/16`; independent criterion form `|tr| < 1+det`
  (`1/16 < 43/320`) confirms rho < 1; block decoupling B1 == B2 exact.
- P2 wake-up identities recomputed from scratch (R0=26, ||h_act||^2=10,
  ||h_jit||^2=5, grad^2 active 260, passive 130*eps^2, ratio 2/eps^2)
  and the step-k closed form `q^(2k)*R0*||h||^2` (q=3/8) confirmed
  against a fully independent GD re-simulation, k=0..6, active + 3 eps.
- Trap 1 floor recomputed via independent exact solve: `th_n=(19/5,19/5)`,
  `L_floor=9/5`; freeze trajectory stays >= 9/5 for all k=0..40 and
  L_T > 1/100. Differential-LR trajectory reaches L_T < 1/100 with
  strictly decreasing error norm. Unguarded trajectory: transient blow-up
  `max ||e_k||^2 = 85289/3200 > 20 = ||e_0||^2` despite rho < 1, L_T > 1/100.
- P4 percolation residuals recomputed with independent so(4) commutator
  and projection code: `resid(+1,+2,+3,+4) = 6,4,2,0` exact; null A
  (4 copies, rank 1) = 6 > 0; null B (Cartan-aligned) = 8 exact.

**Theory suite, all attacked claims WITHSTAND:**
- S4 equivalence `PD(I-A^T A) iff (|ro|<1 & |rn|<1 & S^2<ceiling)`
  verified BOTH directions over 726 points including |r| >= 1, it is an
  exact theorem over Q (PD implies |ro|<1 via the leading entry, and
  |rn| >= 1 forces det <= 0), is an exact theorem over Q.
- S9b distinct-rate finite-K closed form: 264/264 exact.
- S9c equal-rate `sum k^2 x^(k-1)` closed form: 44/44 exact.
- S10 two-phase bridge `U^-1 D^k U D^k` closed form: 162/162 exact.
- Guard-saturated swap symmetry reconfirmed: no universal
  differential-LR win at saturation (theory S12 agrees with this oracle).
- Cross-confirmation: theory S6 peak value `387420489/10^8` equals this
  oracle's C7 max term for r=9/10 exactly.

**T3 hygiene defects flagged in the sim bench (3 vacuous checks):**
1. `check("P2.passive eps=0: grad_S == 0 ...", True, ...)`, literal
   `True` condition; the grad_S variable is computed but never checked.
   (Machine-detected by regex scan; the underlying math is true but
   UNVERIFIED by the script.)
2. P2 "signal^2 at every step" check reduces to `2*C_sig == A_sig`
   (10 == 10), a tautology; "at every step" is untested.
3. P1 5-step persistence loop re-evaluates `old_loss(W_on)` with W_on
   frozen, cannot fail by construction; persistence is unverified
   (true by the block-triangular definition, but not tested).
These are cannot-fail checks = false-confidence bedrock (T3). They do
NOT invalidate the substantive claims, all of which were re-verified
independently above; they must be repaired before any citation.

## Post-scriptum: peer repair verified at seal time

The sim bench author repaired all three flagged T3 vacuous checks during
the blitz (grad_S now computed from the traced state and actually
checked; signal norms read from the iteration trace at every step; the
P1 persistence check now uses a FULL forward pass with the new block
provably moved). The attack script's A7-A7c scans were converted from
defect-detection to regression tests and confirm all three defect
patterns are ABSENT at seal time; sim bench now reports 92/92 checks
PASS with 3-mode parity. This is the peel loop working end to end:
flag -> repair -> independent regression verification -> seal.
