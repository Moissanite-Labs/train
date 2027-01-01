# EGHA independent audit

The [independent verifier](verify_egha_theory_independent.py) uses only exact integer
and rational arithmetic. It runs from its own source with no shared module, fixture,
or captured output. Its finite witnesses test the [proofs](EGHA_POST_TRANSFORMER_THEORY.md).
The universal statements depend on the hypotheses in those proofs.

## 1. What the separation buys

The decoder's interface matters. For four equally weighted words and three possible
messages, enumeration of 81 encoders and 64 deterministic decoders gives worst-case
success zero and maximum average success $3/4$. A deterministic encoder leaves a
class of at least two words. A private decoder can guarantee at most $1/2$ on
that class, attained by balancing classes and sampling uniformly within each.

A shared cyclic shift gives each word success $3/4$. A fourth message suffices
for deterministic success one. Any colliding pair also disagrees on a bit, so
asking for that bit defeats a guarantee of success above $1/2$ with that
deterministic encoder.

For one requested key and a shared seed, the verifier enumerates all two-center
codebooks on three bits. Six errors among 24 word-key pairs are unavoidable.
Permuting coordinates and adding a uniform pad gives exactly 12 errors among 48
seeds for each fixed pair. This is an encoder with access to the whole word.

Ordinary rank of a probability table resists a stronger attack. Private encoders
can give every input a different message distribution. The convex selection
argument still works because the lifted block equations imply equal vector
sums, and the row sums then force equal **positive** total weights. The disjoint
groups each receive at least the smallest diagonal entry of the original

table in that common mixture. The verifier checks an intersection with five distinct rank-two rows,
all 3375 three-by-three stochastic tables on a quarter grid, and the balanced
and randomly relabeled constructions through order eight. The grid restricts
attainment at rank one, where uniform thirds are unavailable.

The squared losses have a separate obstruction. Projecting onto the first $r$
normalized Walsh directions at order eight gives every row the same squared
one-hot loss and the same mean parity loss $1-r/8$. The discarded orthogonal
directions give the matching average lower bound. **Changing the readout breaks
the conclusion.** Eight distinct rational unit vectors in the plane have a

rank-two Gram matrix with a unique maximum at the correct index in every row.

The graph test walks a cycle across two protected pages and distinguishes all
256 words. It checks loan cleanup, repeated writes to one address, a three-write
veto and complete rollback including the high page bits. One frame holds 32
address bits and 128 prior bits. Retaining many frames costs proportionally more.
The 640-bit boundary passes all 640 singles and 204480 pairs on one codeword.

Linearity makes these syndromes independent of the payload. A double fault
causes erasure. Flipping bits 0, 1 and 10 in the zero word returns payload one.
The claim needs trusted addressing and decoding, clean stored inputs to the
reversible update and a separate repair policy. Neither a valid codeword nor
a successful undo authenticates the semantic intent of the write.

## 2. Noise, order and the stability frontier

For the shear of three the observation-space adjugate solve and direct averaging
over 16 sign and noise pairs give the following results. Every row sees the
same observation distribution. The path uses $x=e_1$ and $\eta=-e_2$
in every row.

| Filter | Expected squared error | Squared error on the path | Output signal/noise power | Joint guard at gain $5/2$ |
|---|---:|---:|---:|---|
| Identity | 13 | 1 | $11/4$ | Fail |
| Inverse | 22 | 10 | $1/11$ | Fail |
| Ridge at 2 | $10/9$ | $50/81$ | $29/7$ | Pass |

Reconstruction SNR improves by $117/10$ and output power SNR by $116/77$.
These are different observables. With $d=r^2+11r+1$ and $t=(2r+11)/d$,
the trace of the shifted inverse is $t$, and the trace of its square is
$t^2-2/d$. The risk $2t+r(r-2)(t^2-2/d)$ matches the samples at 65
rational settings. At coupling three the optimum at two fails the strict

guard. Ridge at three passes with risk $2071/1849$ and output power ratio
$1139/244$. At the original coupling the
degree-one Chebyshev residual gives an unsafe filter. Degree two gives
$216/329$ times the ridge filter and passes. The two-term inverse from
the characteristic polynomial also reproduces the exact solve.

Additional attempts to break the conclusion use independent examples.

- The shear of $3/2$ has squared singular values $4,1/4$. Absolute
  inverse power gain is four. Opposing singular directions give relative power
  gain sixteen. A weak norm cap of $1/4$ is met by scalar ridge at four.
  Keeping the other singular gain at its unconstrained optimum strictly
  reduces risk while meeting that same cap.

- With independent signs $a,b,c$, take $x=(a,b)$ and noise
  $c(1+a,1-a)$. Its support depends on the signal, yet cross-moments
  vanish. All eight atoms reproduce the predicted risk. Conversely, replacing
  the noise by $(a+b,a-b)$ preserves its white covariance and breaks the
  uncorrelated-noise derivation. The altered channel admits exact recovery.

- A four-dimensional product with two noncommuting block-triangular factors
  has strictly larger risk after reversing the factors or composing separate
  ridge fits. A singular channel retains a null-direction loss. An
  over-regularized identity channel loses to the raw observation despite
  a small filter norm.

- A rectangular channel with colored signal and noise gives the same
  filter in covariance and precision coordinates. Alternating two square-zero
  maps amplifies one axis by 256 in four pairs. Checking each eigenvalue
  in isolation misses this growth.

## 3. Birth and representation tests

Detaching the incoming teacher leaves the old update autonomous. Reinstating
its derivative moves the old coordinate by $1/8$ from $(0,1)$.
A reverse coefficient $3/4$ makes the characteristic polynomial negative
at one, which forces a real root above one. Even with detachment, joint
energy needs its own check. The proposed update has defect determinant

$17/64$. Two incoming coefficients of $1/2$ on the same old coordinate
pass individually and fail together. The scalar inequality agrees with a
principal-minor check on 729 triples in the closed unit box.

With constraint row $(1,2)$, displacement $(2,-1)$, load $(3,6)$ and
post-melt Hessian $\operatorname{diag}(2,1)$, the multiplier $13/5$
restores tangency without doing work. In the nonsymmetric block test,
swapping $DD^\top$ for $D^\top D$ in the second inverse would admit
an energy increase of $15/112$. The observed old-state match also requires

that the new path cannot change normalization, clipping, optimizer state,
control flow or the graph commit decision.

The cosine tail gives steps $1/8,0$ and residual amplitude $7/8$.
Two peak steps give $1/4$. The deficit ratios are $7/2$ in amplitude
and $49/4$ in energy for a homogeneous mode or differences at fixed old
trajectory. The active trajectory from $(1,1)$ ends at $(7/8,15/16)$
or $(9/16,9/16)$. At $(-14,1)$ the shared tail instead cancels the
new residual exactly while the split schedule leaves it nonzero. Absolute

progress under forcing has no unconditional ordering.

Three adjacent quarter turns generate 192 proper signed permutations.
Exact elimination gives algebra dimension 16. For each matrix unit,
averaging the 48 rotations mapping the chosen column to the chosen axis
with its sign as weight isolates that unit. The readout with fixed
independent columns has dimensions 0, 4, 8, 12 and 16. The omitted squared
mass of each rotation is $4-r$ at column rank $r$. Four identical

heads still give dimension four. Left actions or transposition can escape
the restricted right ideal. The threshold depends on the allowed operations
and rank, and supplies no training guarantee.

Two explicit row-gradient steps on each of the 192 targets give squared
residual $1/4$ for four refreshed rows, $49/16$ for four late rows and
$17/8$ for two refreshed rows. Only the first meets the proposed $1/4$
gate. This test checks the interaction between available directions and
the finite learning budget.

## 4. Prototype scope

**NO_FORCED_LINK.** The tied embedding counts once. Tensor shapes give
3,416,320 trainable scalars before birth and 3,417,344 after it. The stated
18-byte charge totals 61,512,192 bytes. Two graph images across four streams
use 10 MiB plus 40,960 bytes for the specified log depth. The six proposed
pools sum to 4,608 MiB against a strict 6,144 MiB limit. These are allocations

on paper. They establish no device peak, runtime, trained accuracy or benefit
for a language model. The proposed dyadic coefficient grid preserves the
observer guard for ridge parameters one, two and three at coupling $5/2$.
This static test leaves arithmetic error in a deployed recurrence unmeasured.

## 5. Review and reproducibility

The [T1 to T4 sieve](RECURSIVE_WHY_PEEL_EGHA.md) passes the following checks.

| Stage | What was checked |
|---|---|
| T1 | Separate a faulty transaction from insufficient storage or range, and both from a failed empirical prediction. |
| T2 | Change the readout, metric, precision or synthesis basis while accounting for what the observer can access. |
| T3 | Reverse a single assumption on matched data, including the rollback, noise, gradient and missing-column controls. |
| T4 | Pair the lower bounds with attaining constructions. Keep the strict gain boundary, bounded rollback depth and external empirical tests explicit. |

The experiment compares fixed-key summaries without ancillary state, exposes
the initial writes to both readers, and keeps the missing-head and late-rate
controls available even when they fail the proposed candidate's fit gate.
Unmeasured device and learned outcomes stay under **NO_FORCED_LINK**.

Each source ran alone in a fresh directory under `-I -B`, `-I -O -B`
and `-I -B -W error`. All six executions exited zero with **0 B stderr**
and **PYCACHE=0**. Each program's stdout was byte-identical across its three
modes. The two programs issue different reports.

| Source | Stdout bytes | SHA-256 of stdout including final newline |
|---|---:|---|
| [Primary](verify_egha_theory.py) | 301 | `84b51f17036e0aa635f961a22f5ff61aac8f244853827485cd1ccc77efca5f8e` |
| [Independent](verify_egha_theory_independent.py) | 889 | `4012de7b3716a762c043715338aff2fffd24da44cee21ddd7ec3c50b1f4e8a4d` |

Syntax checks found only standard-library imports, no bare assertions, no
floating literals and no identical function bodies across the two sources.
A separate instrumented run checked that each executed true division
returned a rational number. The [release manifest](SHA256SUMS.txt) covers
both sources, the theory, the sieve, this audit and the receipt. Its file
digests are separate from the stdout digests above.
