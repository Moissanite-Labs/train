# NanoGPT speedrun operator map

The NanoGPT speedrun is usually read as a wall-clock race, but each record is a stack of bare
operators: an orthogonalizing polynomial on a Gram spectrum, an affine residual mixer, a
positive-homogeneous activation, a lattice quantizer with a residual memory. This note strips the
labels off the current speedrun algorithm, matches the operators against the ones already
implemented in [`Moissanite-Labs/train`](https://github.com/Moissanite-Labs/train),
[`quant`](https://github.com/Moissanite-Labs/quant) and
[`interp`](https://github.com/Moissanite-Labs/interp), and states where the match is exact and where
it honestly stops.

No model weights are downloaded, read or modified. Every numerical claim below is either quoted
from a public source or checked on synthetic deterministic numbers by
[`verify_speedrun_operators.py`](verify_speedrun_operators.py).

## Sources and what each one contributes

| Source | Contribution |
|---|---|
| [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) (local checkout, commit `4ea6b93`) | The algorithm: `train_gpt.py`, `train_gpt_medium.py`, `track_1_short/`, and the record history in `README.md` |
| [Prime Intellect, *NanoGPT Speedrun Frontier*](https://www.primeintellect.ai/research/nanogpt-speedrun) | The same benchmark as an autonomous-research target: 153 runs across 18 frontier models, with the best agent closing 81.7% of the gap between a 3,290 baseline and a 2,600 human reference |
| [Epoch AI, *NanoGPT speedrun record training time*](https://epoch.ai/data/nanogpt-speedrun-record-time) | The 92-record seconds series: 2,700 s at the llm.c baseline to 39.9 s at the current record, a 67.7x reduction, with the current record the largest relative cut in the series (67.56 s to 39.9 s, -40.9%) |
| [Our value-brake study](https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25) | The late-layer Value/Gate decomposition, the affine-readout winner-interval theorem, and the RMSNorm logit metric |

The two public curves measure different things and should not be merged. Epoch's series is
wall-clock seconds to a fixed 3.28 validation loss, and it is not monotone: the 2025 timing-rule
change adds about four seconds, which is visible as a rise in the CSV. Prime Intellect's frontier is
the optimization track, where the record axis runs from a 3,290 baseline to a 2,600 human reference
and the published numbers match the optimization track's steps-to-target scale, so it isolates the
optimizer and architecture from the systems work. The same `modded-nanogpt` code underlies both.

The record history in `records/` is itself an ablation ledger. Read in order, it introduces Muon
and its distributed form, squared-ReLU with zero-initialized projections and QK-norm, value and
embedding skips with the logit softcap, U-net skips, value embeddings, window warmup, a
FlashAttention rewrite, an FP8 head, Polar Express, NorMuon, cautious weight decay, a batch-size
schedule, multi-token prediction, the bigram hash, MUDD connections, learnable XSA, the sign trick,
FP8 MLP paths, and finally sampled softmax, the hashed n-gram table, mixed-width depth reduction and
the ANVIL optimizer stack that is the current record. Each entry changes several things at once, so
the ledger is a source of hypotheses, not a clean per-operator attribution.

## Stage A: the speedrun as bare operators

Every label is removed. "Speedrun instance" is what the code does; "bare operator" is the
domain-free mathematics.

| Speedrun instance | Bare operator |
|---|---|
| Spectral optimizer cascade (`track_1_short/optim/anvil.py`, `perf/kernels/polar_express.py`) | Iterated polynomial map on a positive-semidefinite Gram operator: `A = X^T X` (or `X X^T`), `X <- a X + X (b A + c A^2)`, six times, after `X <- X / (1.05 ||X||_F + 1e-6)`. On singular values this is the homogeneous scalar flow `s <- s (a + b s^2 + c s^4)`. |
| Twin-rail momentum with Nesterov lookahead | Two-pole linear filter on the gradient (fast and slow exponential averages, blended after a fixed step), followed by a lookahead extrapolation. |
| Per-lane equalizer | Factored diagonal preconditioner: an exponential average of per-lane mean-square update, inverse-root gain, then a global rescale that restores the pre-equalization Frobenius norm. |
| Cautious weight decay | Sign-gated multiplicative shrinkage, applied only where the parameter and the slow-rail estimate agree in sign. |
| Mantissa tracking | Compensated low-precision write: a float32 value is split into a bfloat16 high half and a 16-bit low half, updated in float32, and rounded back with the residual retained. |
| MUDD connections, U-net skips, value residual | Data-dependent affine mixing over cached activations, `x <- sum_k mu_k(x) x_k`, with `mu` from a small GELU network and per-channel-group deltas: a low-rank control path across depth. |
| `x0` and n-gram injection | Fixed source vectors re-added at several depths, each with a learned per-token scalar gate. |
| Value embeddings, smear, paired heads, XSA | Value-plane injection into attention values with a learned gate; a causal one-step linear recurrence on the embedding; a head-axis permutation that doubles sequence length and halves the window; an oblique projection removing the value-direction component with a learned fraction. |
| Squared-ReLU MLP | Positive-homogeneous degree-2 activation `phi(z) = max(z, 0)^2`, with diagonal Jacobian `D = 2 diag(relu(pre))` positive semidefinite. |
| RMSNorm, QK-norm, half-truncate RoPE with YaRN | Scale-invariant normalization; per-head query/key normalization; rotation of a fixed sub-block with geometric frequencies interpolated by the window ratio. |
| Logit softcap | Bounded monotone readout, `23 * sigmoid((logits + 5) / 7.5)`. |
| Zero-initialized output projections; tied then untied head | The sublayer starts as an exact zero map; embedding and head share weights until a scheduled untie that transfers optimizer state. |
| Multi-token and prefix losses; sampled softmax; canonical mask | Auxiliary next-token targets; a candidate-set partition function annealed to the full vocabulary; a restriction of the validation support to tokenizer-reachable continuations. |
| Hashed n-gram table with the sign trick | Feature hashing `h(x) = (xor_i m_i x_i) mod V`, plus a signed sketch `s(x)` from an independent hash, so several n-grams share a row and separate by sign. |
| FP8 with delayed amax | Affine block quantization with a one-step-stale scale, static activation scales, per-tile amax, and full-precision boundary tensors. |
| Batch, sequence and window schedules; CUDA graphs | A non-stationary optimization schedule, and replay of a frozen dataflow graph to remove launch variance. |

## Stage B: where the operators meet our stack

### Spectral conditioning: the Gram family

The exact match is that both sides are functions of a positive-semidefinite Gram operator. The
cascade applies a polynomial `p(A)`; the Double-GS QR keep-subspace projector in `train` applies the
rank-`r` spectral projector `Q Q^T`, which is the indicator polynomial `1_{lambda > 0}` on the kept
eigenspace; the PC-WSC family in `quant` applies a Tikhonov-resolvent filter `(G + lambda I)^{-1}` to
a weight update, with the Woodbury identity turning the low-rank case into an `r x r` solve.

Two exact statements follow. First, all three commute with `A` and therefore act in the same
eigenbasis; they differ only in the scalar function they apply to the spectrum. Second, a degree-`d`
polynomial cannot equal a resolvent `1/(lambda + sigma)` at more than `d + 1` distinct spectral
points, because `(lambda + sigma) p(lambda) - 1` is a nonzero polynomial of degree `d + 1`. The
polynomial and the resolvent are therefore the same kind of operator but never the same operator on
a rich spectrum: the speedrun's filter is a minimax polynomial chosen to flatten the spectrum to
one, while PC-WSC's is a curvature-weighted inverse chosen to suppress high-loss directions.

The obstruction is the object being filtered. The cascade reads the gradient's own mini-batch Gram,
not an activation or Fisher Gram; it normalizes the update's spectrum and knows nothing about
curvature. PC-WSC reads `G = E[a a^T]` and is a Hessian surrogate. They coincide as algebra and
diverge as statistics.

There is one more exact match worth naming. The cascade is homogeneous of odd degree, so its null
space is invariant: a rank-deficient input stays rank-deficient (checked in the verifier). The
covariant nullspace guard in `quant`, `P_null(W) = I - Proj(W U)`, is the same statement in
projector form: the protected directions are untouched. Whitening cannot manufacture rank in
either system.

### Value-residual readouts: the brake theorem at the last layer

The affine residual injection is exactly the path of the winner-interval theorem. A skip or value
residual changes the final residual as `h(t) = h0 + t u`, and the RMSNorm readout is
`z_i(t) = (E_i . (Gamma h(t))) / rho(t)` with `rho(t)^2 = eps + ||h(t)||^2 / d`. For every pair,

```
z_i(t) - z_j(t) = (a_ij + b_ij t) / sqrt(q + 2 c t + k t^2),
```

so the comparison is an affine numerator over a positive quadratic denominator and each token's
winner set is an interval. The verifier checks the denominator identity exactly over the rationals,
finds three exact reversed-pair tie points in its panel, confirms that winner sets are contiguous on
a 201-point rational grid, and confirms that a winner shared by both endpoints persists.

The obstructions are precise. The speedrun applies a logit softcap after the readout; the softcap is
monotone, so it preserves pairwise winner sets but not the exact tie-point formula. MUDD gates make
the source coefficients and the per-token post-lambdas depend on the token and on the current state,
whereas the theorem freezes them per token; along a path that changes the gate, the readout is no
longer the theorem's affine family. And value embeddings enter `V`, not the residual, which is the
theorem's `(v0, v1)` interpolation and therefore the cleanest match of all.

### Activation geometry: squared-ReLU against the measured Gate/Value split

For a squared-ReLU MLP, `J = W_down D W_up` with `D` positive semidefinite. A negative quadratic form
`u^T J u` then requires the bilinear pairing of `W_down` and `W_up` to be non-normal: if the two
matrices were transposes, `J` would be positive semidefinite. SwiGLU has an indefinite `D`
(`diag(silu(gate))`), so negative feedback can come from the gate alone. Our three-model panel found
that the Value branch carries 94.6%, 85.9% and 79.5% of the negative Jacobian, with the gate switch
at 5-21%: the sign of `silu` is the only place a scalar damper can come from. Squared-ReLU removes
that source exactly. Whether it reduces the measured opposition is a separate empirical question and
is one of the experiments below.

The heavy-tail comparison is more honest than a slogan. Against the SiLU gate alone, squared-ReLU is
much heavier-tailed (Gaussian-input kurtosis 23.33 against 7.26), and at a matched 1% tail mass it
loses 36.7% of its energy to clipping against the gate's 17.7%. Against the full SwiGLU product it is
not: the correlated product has kurtosis 29.0 and loses 41.0%, while the independent product has
kurtosis 21.8. "Squared-ReLU has a heavier tail" is true of the gate and false of the product; the
verifier prints both conventions rather than picking the favorable one.

### Residual plumbing: hoisting, valves, loop mixing, contraction

Prefix hoisting and U-net skips are the same cache trick with different gradient semantics: both
replay a suffix over stored prefix activations. Hoisting is exact only when the suffix never writes
the prefix and every gate reads a hoisted input; the speedrun's MUDD gates read the live residual,
which is exactly the obstruction.

The valve adapters and the residual/post lambdas are both per-branch multiplicative gains. The
difference is that the valve is a controller with a floor, a calm KL hinge and a snapshot/rollback
contract, while the speedrun's lambdas are free scalars optimized by Adam.

LoopCD-Hidden and MUDD are both affine combinations of hidden states, `h_R + omega (h_R - h_b)` in
the first and a learned per-token mix over depth sources in the second. LoopCD extrapolates along a
loop index; MUDD mixes across depth. Our looped work is the other side of this coin: FERN's positive-
ray quotient map is certified contractive through a Faddeev-LeVerrier resolvent, and the depth-16
gradient floor is why short loops are the right regime. The speedrun mostly avoids iterating a
contractive map at all; it shortens the effective path with cached skips instead. The
Riccati-Cayley damper and the equalizer or cautious decay are all contractive maps, but the Riccati
step is a state-space Mobius transform that guards the orbit's exit cosine, while the others are
diagonal rescalings.

The representation side is a caution about rank. Our quotient-section reading of the muat operator
family splits a behavior into observation, representation and selection components; on real token
states the behavioral margin lived at rank 16-32 rather than rank 8 or below, and a family-only
control beat the best individual layer. The honest lesson is that moderate-rank subspaces, not tiny
ones, carried the structure. Whether squared-ReLU's positive-semidefinite Jacobian shifts that rank
profile is untested here.

### Lattices and precision: A16/PIWL, FP8 delayed amax, mantissa feedback

These are the same operator family: a lattice quantizer with a residual memory. A16 is the even-
parity coset of the integer lattice in 16 coordinates (the extended Hamming code), PIWL stores the
quantization residual and applies rail anti-windup, FP8 is a floating lattice with a per-tensor
scale and a delayed amax, and the mantissa split is a two-level bfloat16 decomposition with the low
half as the residual. The exact invariant, checked in the verifier, is that an error-feedback
residual stays inside half a quantization step; without feedback a stale scale accumulates error
linearly in the horizon (the measured 256-step error is 19.2x the 16-step error).

The obstruction is information-theoretic. Error feedback moves quantization noise out of the
committed weights but cannot recover what a fixed lattice discards; the residual bound is half a
step regardless of the tail. A heavy-tailed coordinate that saturates the rail is protected by the
anti-windup clamp, not made representable.

## Which speedrun tricks help or hurt downstream low-bit quantization

This is an operator-level reading, not a measured PTQ result. Each row states the mechanism and the
direction it predicts.

| Trick | Predicted effect on low-bit PTQ | Mechanism |
|---|---|---|
| Spectral cascade on projection banks | Rotation is blind on the whitened banks, but grouping and endpoint protection still help | A flattened spectrum leaves a rotation nothing to smear; the residual error is entry-wise, so scale granularity and protected tensors remain the levers |
| Adam-side embedding, head, value embeds, n-gram rows | Rotation and grouping help more than on the whitened banks | These tensors are never polar-orthogonalized; their spectra and row ranges stay heavy-tailed |
| Protected boundary tensors and full-precision masters | Helps | The head and embeddings dominate the logit metric, and they are the tensors least tolerant of scale error |
| Delayed-amax FP8 scale | Hurts slightly relative to an exact scale | The scale is one step stale; error feedback bounds the residual but does not remove the staleness |
| Squared-ReLU activation | Mixed | The gate is lighter-tailed than SiLU, but the squared positive branch is heavier than the gate; the full-product comparison depends on the convention |
| Value embeddings and the hashed n-gram table | Needs per-row or per-block scales | The tables are enormous and row-sparse, with extreme row outliers and only a small live set per step |
| Paired-head attention | Complicates per-head granularity | The head axis is permuted and sequence length doubled, so a per-head scale no longer corresponds to one attention head |
| MUDD dynamic gates | Produces per-token activation outliers | The gates are data-dependent multipliers over cached states |
| Logit softcap | Helps by bounding the loss gradient, hurts by saturating | The readout is monotone and bounded, but a saturated sigmoid has a vanishing derivative |
| Training in FP8 | Unresolved | Weights are trained under quantization noise, so PTQ error can be smaller or larger than for a bf16-trained twin; this needs a matched experiment, not a guess |

## T1-T4 ledger

T1 is capacity or implementation: the code or artifact exists and does what it says. T2 is a
coordinate or representation change: the same object re-expressed. T3 is inversion or negative
control: a test that could have failed. T4 is a deduction under stated hypotheses.

| Claim | T1 | T2 | T3 | T4 verdict |
|---|---|---|---|---|
| The cascade is a homogeneous odd polynomial flow on the Gram spectrum, rank-preserving, on the normalized domain | Code read line-exact | Scalar flow `s <- s(a + b s^2 + c s^4)` | Spectral spread 3.97 to 1.0005; null direction did not grow; orthogonal equivariance to 6e-16 | Certified as an operator description; optimality open |
| A frozen-gate affine value path has an affine numerator and a quadratic denominator, hence interval winners | Theorem statement | Pairwise difference re-expressed | Exact rational tie points and a 201-point grid | Proved under the theorem's assumptions |
| Squared-ReLU's Jacobian diagonal is positive semidefinite, so the gate-switch share is exactly zero | Jacobian algebra | Basis-independent quadratic form | Needs a matched {SwiGLU, squared-ReLU} panel | Deduction; measured reduction not tested |
| The SiLU gate is lighter-tailed than squared-ReLU, the full product is not | Quadrature checked against exact moments | Moment convention matters | Both conventions reported | Finite numerical statement, not a universal law |
| Error feedback bounds the residual by half a step; a stale scale accumulates without it | Invariant checked | Same invariant in bfloat16 and uniform grids | Horizon ratio 19.2x | Exact invariant plus a measured horizon effect |
| The operator matches to our stack are exact maps, not empirical transfers | Function names read | Same algebra in each coordinate system | Each experiment below has a kill gate | Conditional; no transfer claimed |

## Three Stage-1 experiments for `train`

### 1. Does a value-residual skip preserve exact prefix hoisting?

- **Hypothesis:** A skip whose source is a cached prefix state and whose gate reads only the
  pre-loop input is exactly hoistable, while a skip whose gate reads the live suffix residual is
  not. The first should stay at roundoff, the second should drift with the gate's Lipschitz
  constant.
- **Baseline:** `build_synthetic_residual_stack(8, 32, seed)` with `capture_prefix_cache`,
  `run_hoisted_suffix` and `verify_prefix_hoist_exact`; the existing contract reports `0.0` drift.
- **Intervention:** one skip at layer 6 reading layer 2's cached activation, with (a) a constant
  gate, (b) a gate linear in the injected input, (c) a gate linear in the current residual.
- **Matched budget:** 8 layers, width 32, 16 antithetic members, 3 fixed seeds, CPU only.
- **Readout:** maximum absolute hoisted-versus-full difference per variant.
- **Kill gate:** if (a) or (b) exceeds `1e-12` relative drift, the hoist contract is false for
  cached-source skips and there is no transfer. If (c) is exactly zero, the live-gate obstruction is
  false and hoisting is stronger than specified.

### 2. Riccati-Cayley against sign-gated decay at matched contraction

- **Hypothesis:** At matched empirical contraction ratio, the Riccati-Cayley step keeps a higher
  orbit exit cosine than coordinate-wise cautious decay, because it contracts along the step
  direction instead of shrinking each coordinate.
- **Baseline:** a six-pass orbit of a fixed 8x8 matrix scored by `evaluate_orbit_contraction`.
- **Intervention:** (a) `calibrate_riccati_cayley_step` applied per pass; (b) cautious sign-gated
  decay with its step tuned so the maximum `rho_hat` matches (a).
- **Matched budget:** 8x8, six passes, 3 fixed seeds, CPU only.
- **Readout:** minimum exit cosine, maximum step ratio, maximum `rho_hat`.
- **Kill gate:** if the exit-cosine difference at matched `rho_hat` is below `0.01`, the
  rotation-aware distinction is under the measurement floor and there is no transfer.

### 3. A16/PIWL error feedback against delayed-scale quantization

- **Hypothesis:** At 4 bits per coordinate, the A16 lattice with PIWL rails lowers reconstruction
  mean-square error on heavy-tailed weights by at least 1.5x against round-to-nearest and by at
  least 1.2x against one-step-delayed amax scaling, with the advantage growing in excess kurtosis.
- **Baseline:** round-to-nearest on 16-coordinate blocks, and delayed-amax scaling using the
  previous block's maximum.
- **Intervention:** `a16_nearest` plus `ft_piwl_step(..., rail_limit=...)` over a sequence of
  updates, with the syndrome checked after every commit.
- **Matched budget:** 65,536 deterministic coordinates, three tail families (Gaussian, Student-t 5,
  Student-t 3), 3 fixed seeds, CPU only.
- **Readout:** mean-square error, maximum rail residual, syndrome violations (must be zero).
- **Kill gate:** if the PIWL-to-delayed error ratio exceeds `0.8` at 4 bits on the heaviest family,
  error feedback is not the lever and there is no transfer. If any committed block fails the
  syndrome check or the rail residual exceeds half a lattice step, stop and fix the invariant
  first.

## Running the verifier

```
python3 -I -B verify_speedrun_operators.py
python3 -I -O -B verify_speedrun_operators.py
python3 -I -B -W error verify_speedrun_operators.py
```

The three invocations are byte-identical. The script uses only the standard library, has no
`assert` statements, and prints one `CHECK ... PASS` line per operator family followed by
`ALL_CHECKS_PASS=1`.

## References

- [Moissanite-Labs/train](https://github.com/Moissanite-Labs/train) -- ES training, prefix
  hoisting, valves, LoopCD and Riccati calibration.
- [Moissanite-Labs/quant](https://github.com/Moissanite-Labs/quant) -- A16 lattice theory,
  PC-WSC conditioning, and Woodbury-Tikhonov spectral filtering.
- [Moissanite-Labs/interp](https://github.com/Moissanite-Labs/interp) -- value-brake circuit
  analysis and the Gate/Value decomposition.
- [Value-brake paper](https://www.alphaxiv.org/abs/2612.value-brake-bit-allocation-qwen25) --
  winner intervals, the final-layer logit metric, and the bit-allocation convexity barrier.
- [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) -- the speedrun code and record
  history.
- [Prime Intellect, NanoGPT Speedrun Frontier](https://www.primeintellect.ai/research/nanogpt-speedrun)
  -- the autonomous-research leaderboard on the optimization track.
- [Epoch AI, NanoGPT speedrun record training time](https://epoch.ai/data/nanogpt-speedrun-record-time)
  -- the wall-clock record series and its public CSV.
