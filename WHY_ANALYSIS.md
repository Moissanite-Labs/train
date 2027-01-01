# Why orthogonal paired queries recover a quadratic gradient

At a point $x$, one pair returns a directional slope. A complete square
Hadamard block gives enough slopes to recover **every coordinate** of a
quadratic gradient exactly. Fewer rows leave a nullspace. A fresh diagonal
of random signs moves that nullspace and cancels systematic linear cross-talk
in expectation. A single draw can still miss the gradient.

[Exact results](results/certificates.json) include the mean, second moment
and covariance for selected quadratics and smooth polynomials, 36 spectrum
comparisons and 12 full-block recovery witnesses. All rational entries are
reduced fractions encoded as strings. The test suite evaluates actual pairs
independently of the moment expansion.

## Why does pairing help?

Use the reward-ascent convention in
[`antithetic_es_gradient`](silitrain/es_core.py). For $P$ probes and $s>0$,

$$
S(u)=\frac{f(x+su)-f(x-su)}{2s},\qquad
Y(u)=uS(u),\qquad \hat a=P^{-1}\sum_{r=1}^P Y(u_r).
$$

Reflection changes the sign of each odd power of $s$. Subtraction cancels
the **even** powers, including the constant and the quadratic curvature
term. The surviving odd powers double. For a sufficiently smooth objective
and fixed $u$, division by $2s$ leaves

$$
S(u)=a^\top u+\frac{s^2}{6}\nabla^3 f(x)[u,u,u]+O(s^4),
\qquad a=\nabla f(x).
$$

For $f(x)=x^\top Hx/2+g^\top x$ take $H$ symmetric, or replace it by its
symmetric part. Then $S(u)=a^\top u$ exactly at every scale, with
$a=Hx+g$. The target is $g$ at the origin. A rational scale as small as
$10^{-40}$ works in the exact oracle. Floating-point subtraction can lose
this signal.

## Why does one slope cost dimension in variance?

Zero backpropagation storage means no reverse-mode tape. Forward states,
scores and working vectors still consume memory. One slope reveals only
one projection. With isotropic probes, $E[uu^\top]=I$ makes $Y$ unbiased
on the quadratic. Its norm also includes $d-1$ components transverse to
the gradient.

Write $A=aa^\top$, $L=a^\top a$ and $B=\operatorname{diag}(a_i^2)$.
For a centered independent product law of unit variance and fourth moment
$m_4$, expanding $E[u_i u_j(a^\top u)^2]$ gives

$$
E[YY^\top]=LI+2A+(m_4-3)B.
$$

There are three pairings of four indices. When all four coincide their
combined contribution must be corrected from 3 to $m_4$. Subtract $A$ and
divide by $P$ for independent pairs. For every law the estimator's raw
second moment is its covariance plus its mean outer product.

| Probe law | Covariance of the quadratic estimate | Trace |
|---|---|---|
| Independent Gaussian | $(LI+A)/P$ | $(d+1)L/P$ |
| Independent signs | $(LI+A-2B)/P$ | $(d-1)L/P$ |
| Randomized block | $c(LI+A-2B)$ | $c(d-1)L$ |

Here $c=(n-P)/(P(n-1))$ for order $n>1$, and $c=0$ at $n=P=1$.
For square blocks $n=d$ the trace becomes $(d/P-1)L$. Thus fixed $P$
leaves a linear tax in $d$ even with pairing and orthogonality.

## Why does an orthogonal block remove interference?

Let $W$ consist of the first $d$ columns of an order-$n$ Hadamard matrix.
Let $D$ be one shared diagonal of independent fair signs, and let $U$
contain $P$ rows of $WD$. For a quadratic,

$$
\hat a=Xa,\quad X=U^\top U/P,\quad W^\top W=nI_d.
$$

All diagonal entries of $X$ equal one. Taking all $n$ rows zeros every
off-diagonal entry exactly because the columns are orthogonal. When $d=n$,
$P=d$ suffices. Cropping columns preserves this full-frame identity but
generally destroys row orthogonality. At $d=5,n=8,P=5$ and $a$ all ones
the randomized trace is still $12/7$. At $P=8$ it is zero.

For the table take a uniform subset **without replacement** independent
of $D$. Given $D$, the full population of $Y$ has mean $a$. A row is
included with probability $P/n$ and a distinct pair with probability
$P(P-1)/(n(n-1))$. Expanding the centered sample mean's outer product,
the sum over distinct rows equals minus the sum of the diagonal terms.
This gives $c$ times the population covariance with denominator $n$.
Averaging over $D$ turns each row into independent signs. With $D=I$ and
uniform row sampling the trace stays the same since $\|u\|^2=d$, but the
covariance matrix can change.

[`Design`](exact_es_cert/hadamard.py) implements two constructions.

* Sylvester rows have entries $(-1)^{\operatorname{popcount}(i\mathbin{\&}j)}$.
  Pairing indices differing in one active bit cancels each nonconstant
  character. Filling missing scores with zeros and applying the transpose
  by sum/difference butterflies takes $n\log_2 n$ additions. Multiply by
  $D$ again on output. The generic black-box queries still require $2P$
  evaluations and materializing the probes takes $O(Pd)$ work.
* Paley type I uses a prime $q=3\pmod 4$, $n=q+1$, a border of ones
  and interior $C-I$ with $C_{ij}=\chi(j-i)$, the quadratic character
  extended by zero. Each character row sums to zero and $C^\top=-C$.
  For distinct rows the inner product is $-1$ since the ratio
  $(t-i)/(t-j)$ runs over every field element except 1 as $t\ne j$
  varies. Hence $CC^\top=qI-J$ for the all-ones matrix $J$. The border
  completes the Gram identity. Synthesis uses the actual dense transpose.

The recovery witnesses use a dense symmetric rational Hessian at zero and
at a nonzero point for $(d,n)=(1,1),(4,4),(8,8),(5,8),(10,12),(12,12)$.
All maximum absolute residuals equal **zero**. The power-of-two and
order-12 cases exercise different transpose rules.

### Why don't the ratios depend on the spectrum?

For the same nonzero gradient, divide the block trace by each independent
trace. The factor $L$ cancels. With $d=8,P=4,x=\mathbf1,g=0$ the three
diagonal Hessians yield the following exact traces.

| Eigenvalues | Gaussian | Signs | Block | Block / signs | Block / Gaussian |
|---|---:|---:|---:|---:|---:|
| All ones | 18 | 14 | 8 | 4/7 | 4/9 |
| One 16 and seven ones | 2367/4 | 1841/4 | 263 | 4/7 | 4/9 |
| $1/j$ for $1\le j\le 8$ | 1077749/313600 | 1077749/403200 | 1077749/705600 | 4/7 | 4/9 |

At $(d,n,P)=(10,12,6)$ the respective ratios are $6/11$ and $54/121$.
These are synthetic spectra. The Hessian influences the absolute error
through $Hx+g$, and the full covariance retains directional information.
At zero gradient all traces vanish and their ratios are undefined.

## Why can a single basis fail?

Take rows 0 and 1 of the order-four Sylvester matrix. Columns 0 and 2
coincide on this subset. At $x=(1,1,-1,1)$ take $g=0$.

* $H=\operatorname{diag}(1,0,0,0)$ gives $a=e_0$, but unsigned synthesis
  returns $e_0+e_2$. With $D$ the spurious term is $D_{00}D_{22}e_2$.
  Its mean vanishes and its squared length is always 1.
* $H=\operatorname{diag}(1,0,1,0)$ gives $a=e_0-e_2$, invisible to both
  unsigned rows. Of all 16 diagonals, eight return zero and eight return
  $2a$. The mean is exact and the mean squared error is 2.

This holds more generally for fixed row sets. The sign product on each
off-diagonal entry has mean zero. The diagonal stays one. Therefore a
fresh $D$ restores the correct conditional mean even when the same rows
are reused. The uniform-subset covariance formula requires its own sampling
assumption.

## Why is a full block insufficient on a nonlinear objective?

For $f(x)=x_0 x_1 x_2$ at zero, $s=1$, the slope is $u_0u_1u_2$.
On the four unsigned rows the product of columns 0, 1 and 2 is column 3.
The full estimate is $e_3$ despite the zero gradient. After signing it
is equally likely to be $e_3$ or $-e_3$. The bias disappears but squared
error remains 1. For $f=x_0^3$, sign probes give mean $e_0$ and Gaussian
probes give $3e_0$. Randomization cannot remove this finite-scale bias.

[`polynomial`](exact_es_cert/moments.py) accepts a quadratic plus a sum
of rational ridges $b(v^\top x)^k$. The slope adds the odd terms
$b\binom{k}{r}(v^\top x)^{k-r}s^{r-1}(v^\top u)^r$. For Gaussian moments
expand $u_iS$ and $u_i u_j S^2$. Odd exponents integrate to zero and
even exponents $2t$ give $(2t-1)!!$ independently by coordinate.
The tests also integrate paired evaluations on a rational tensor grid
exact through degree nine per coordinate, sufficient for the quartic case.

For signs, reduce $u_i^2=1$ and collect $Y(u)=\sum_M b_M\prod_{j\in M}u_j$
with vector coefficients. Define
$\mu_M=n^{-1}\sum_r\prod_{j\in M} W_{rj}$. Orthogonality of the sign
products in $D$ kills every cross term between distinct subsets.
The expectation of the squared mean of a sampled column product is its
squared population mean plus $c$ times its population variance. Hence

$$
E\hat a=b_\varnothing,\qquad
\operatorname{Cov}(\hat a)=
\sum_{M\ne\varnothing} [c+(1-c)\mu_M^2] b_M b_M^\top.
$$

For independent signs the coefficient is simply $1/P$. For unsigned
sampling the implementation directly centers the finite population.
At $d=9,n=12$ a Paley mixed cubic produces character means of magnitude
$1/3$ and full signed variance $2/3$. The formula accounts for the
dependence of all rows on a shared diagonal. Polynomial expansion can
grow combinatorially and serves as a small exact oracle.

## Why can a prefix be reused exactly?

A deterministic composition $B_\delta(A(x))$ evaluates identically when
$A(x)$ is captured once, provided every ancestor of the cached value is
unchanged and the suffix reads an immutable snapshot. This includes token
positions, masks, rounding order and any stochastic state. The original
[`capture_prefix_cache`](silitrain/es_core.py) freezes early residual layers.
Its input digest alone cannot certify that those layers are still frozen.

[`prefix.py`](exact_es_cert/prefix.py) also tests a shared token prefix.
In a scalar causal attention head set $h_i=x_i+a x_i$, $k_i=b h_i$,
$v_i=c h_i$. Cache the triples for the common prefix. The perturbed
query and output gains $q,o$ act downstream. Each output is

$$
y_i=h_i+o\sum_{j\le i}\left(1+(q h_i k_j)^2\right)v_j
=h_i+oc\left(\sum_{j\le i}h_j+(q b h_i)^2\sum_{j\le i}h_j^3\right).
$$

Causality leaves the cached triples independent of the tail. Concatenating
them with freshly projected tail states restores the entire state sequence.
The right-hand expansion supplies an independent exact check at every split.
A changed prefix token, projection or precision invalidates reuse. The
example uses polynomial attention without softmax.

Two antithetic pairs and two tails give 44 token comparisons per arithmetic
mode. The maximum residual is zero for integers and rationals. The maximum
distance between the two evaluation paths is zero ULP in binary32 and
binary64 with the same primitive rounding order. The comparison distinguishes
signed zeros and rejects nonfinite results. These are path comparisons on
finite fixtures, with no bound on distance from the real-valued function.

## Why does a noisy valve have a sharp step limit?

[`ValveControllerState.step_commit`](silitrain/valves.py) adds a scaled
reward gradient and projects layer scalars onto a positive half-line.
It supplies no universal curvature bound. [The experiment](exact_es_cert/valve.py)
isolates the final feed-forward norm gain $\gamma$ using four unit input
coordinates, unit fixed gains, zero normalization offset and target gain
$\mathbf1$. The reward is minus half the squared output error.

| Block | Attention and feed-forward maps | Output | Curvature $\lambda$ |
|---|---|---|---:|
| Pre-norm | $0,2I$ | $\mathbf1+2\gamma$ | 4 |
| Sandwich-norm | $I,I$, residual scale $1/2$ | $\mathbf1+\gamma/2$ | 1/4 |

All normalized vectors here are nonzero. Both rewards reduce to
$-\lambda\|e\|^2/2$ with $e=\gamma-\mathbf1$. For $P$ distinct rows of
a **square** order-$d$ matrix and fresh shared signs at each step,
$E[X\mid e]=I$ and $X^2=(d/P)X$ by row orthogonality. With independent
centered noise of variance $\tau^2$ on each reward, the additive gradient
noise $\xi$ has conditional mean zero and expected squared norm
$d\tau^2/(2Ps^2)$. For $e^+=(I-\eta\lambda X)e+\eta\xi$ this gives

$$
E[\|e^+\|^2\mid e]=\rho\|e\|^2+
\eta^2d\tau^2/(2Ps^2),\qquad
\rho=1-2\eta\lambda+\eta^2\lambda^2d/P.
$$

Strict mean-square contraction of the homogeneous part holds exactly for
$0<\eta<\eta_{\max}=2P/(\lambda d)$. With nonzero reward noise the
stationary mean squared error is the additive term divided by $1-\rho$.
At equality, $\rho=1$ and the noise contribution accumulates.

| $d=4,P=2,s=1/16$ | $\eta_{\max}$ | Tested excess $\epsilon$ | Stationary error at half limit, $\tau=1/64$ |
|---|---:|---:|---:|
| Pre-norm | 1/4 | 1/32 | 1/512 |
| Sandwich-norm | 4 | 1/2 | 1/2 |

Enumeration of the 16 diagonals gives factors $1/2,1,41/32$ at half the
limit, the limit and the limit plus $\epsilon$. The noise test additionally
enumerates all 16 choices of four independent reward error signs. For a
concrete divergent path, fix the first two rows, $D=I$, no measurement
noise and $e_0=\mathbf1/8$. At the excess step $e_t=(-5/4)^t e_0$.
The original [orbit criterion](silitrain/calibration.py) rejects this path
and accepts the quarter-limit path. That empirical check is separate from
the expectation identity.

Projection on commit cannot increase distance to a feasible target.
Clamping a probe can break antithetic symmetry. The tests exercise both,
and check that `safe_commit` rejects overflow and a step rounded onto the
boundary before mutating live state. Other objectives, cropped rows and
changed noise dependence require their own stability analysis.

## Why can't a faster transform beat the information limit?

Restrict the oracle to affine objectives centered at the query point.
Each antithetic pair reveals one linear equation in the gradient. Follow
the transcript of zero responses. For any realized sequence of $P<d$
directions, a nonzero gradient orthogonal to their span produces the same
responses, even if the next direction depends on earlier responses.
This rules out uniform exact recovery from fewer pairs in this setting.

There is a matching variance obstruction for unbiased random linear
reconstruction $Xa$ with $E X=I$ and rank at most $P$. By the singular
value bound $|\operatorname{tr}X|\le\sqrt P\|X\|_F$ and Jensen's inequality,

$$
\frac1d E\|X-I\|_F^2
=\frac1d E\|X\|_F^2-1\ \ge\ d/P-1.
$$

The left side averages the squared errors over unit coordinate gradients.
The worst unit gradient must incur at least this much error. A square
randomized orthogonal block attains the bound for every unit gradient.
Extra structure such as a known low-dimensional subspace changes the
number of unknowns. Accelerating the transpose changes compute per update
while leaving the rank constraint intact.

For broader context, Nesterov and Spokoiny, *Random Gradient-Free
Minimization of Convex Functions*, analyze Gaussian smoothing and
dimension-dependent upper bounds. Duchi, Jordan, Wainwright and Wibisono,
*Optimal Rates for Zero-Order Convex Optimization: The Power of Two
Function Evaluations*, give minimax bounds for stochastic convex oracles.
In the Euclidean Lipschitz setting the two-evaluation complexity carries
dimension dependence through the square-root rate in $d/T$ over $T$
rounds, with the risk capped by the problem scale. Those results concern
optimization error under specific oracle assumptions. The rank argument
above directly answers the noiseless gradient reconstruction question.

## How to reproduce

From the repository root, use Python 3.11+ and a C11 compiler supporting
`__int128`, overflow builtins, address and undefined-behavior sanitizers.
The executable uses the system math library and a monotonic clock.

```sh
export CUDA_VISIBLE_DEVICES="" WEIGHTS=0
make cert
make mutations > /tmp/es-mutations.json
make bench-es
```

`make cert` runs [the suite](tests/replay.py) with `python3 -I -B`,
`python3 -I -O -B` and `python3 -I -B -W error`. It checks the recorded
witnesses, compares the three outputs byte for byte and checks the
manifest. On a scalar-only host the recorded dispatch field is adjusted
for comparison. The [mutation harness](tests/mutate.py) uses one source
edit per temporary copy, requires a green baseline and runs a designated
test in a new interpreter. A failed build, bad import, timeout or missing
test fails the run. [The recorded results](results/mutations.json) give
the changed source hash and killing test for each mutant. Six intrinsic
edits require active AVX-512F dispatch.

### Python interface

The following complete four-row request uses a nonzero point and a
nontrivial sign diagonal. The estimate equals $(5,2,0,0)$. Its first two
coordinates illustrate recovery of the Hessian contribution.

```python
from fractions import Fraction
from exact_es_cert import Design, Landscape, estimate, quadratic

w = Design(4)
f = Landscape(((2, -1, 0, 0), (-1, -3, 0, 0), (0, 0, 0, 0), (0, 0, 0, 0)),
              (0, 1, 0, 0))
a = estimate(f, (2, -1, 0, 0), Fraction(1, 8), w, range(w.n), (-1, 1, 1, -1))
print(a, quadratic(a, 2, "hd", w).covariance)
```

### Native interface

```sh
cc -std=c11 -O3 -Wall -Wextra -Werror csrc/orthogonal_es_avx512.c -lm -o /tmp/es
/tmp/es backend
printf '4 1 2 3 4\n' | /tmp/es --scalar fwht
printf '2 1 0 0 3 5 1 -1 2 0 0 4\n' | /tmp/es quad
/tmp/es bench
```

Each request is whitespace-delimited. Indices are zero-based, $n$ is a
power of two up to $2^{20}$ and $s>0$. Supply signs as $\pm1$ and distinct
row indices. The floating commands return hexadecimal binary64 values.

| Command | Input after $n$ | Computation |
|---|---|---|
| `fwht` | vector | Unnormalized in-place transform |
| `step` | $P,s,\eta$, parameter vector, signs, then $P$ triples of row, positive and negative reward | Add $\eta D W^\top(r^+-r^-)/(2sP)$ with zero fill |
| `rollout` | As for `step`, with only row indices after the signs | Evaluate both rewards for $-\|x\|^2$ and apply the step |
| `quad` | $s,x,g$, signs, symmetric $H$ by rows | Exact decimal gradient, signed 64-bit inputs, $n\le128$ |

The integer implementation computes both doubled objective values, transforms
their differences in checked 128-bit arithmetic, verifies divisibility by
$4sn$ and compares against $Hx+g$. It rejects an oversized intermediate
even when the final answer might fit. Invalid input exits 2, overflow exits
3 and a failed integer identity exits 4.

For binary64, runtime dispatch selects AVX-512F where available and
`--scalar` forces the portable path. The first three stages permute pairs
inside eight lanes. Subsequent stages combine vectors. The independent
[dense oracle](tests/test_c_engine.py) uses Kronecker rows and rational
arithmetic, checks exact representability of the fixtures and compares
every coordinate including signed zero. Both optimized and sanitized
builds passed 69,887 transform, 69,885 update, 4,204 rollout and 66
integer coordinates per path. Arbitrary non-dyadic updates can round.

## What does the benchmark measure?

[`bench`](csrc/orthogonal_es_avx512.c) maximizes $-\|x\|^2$ with
$P=32$, $s=1/128$ and $\eta=1/8192$. Both paths start from identical
parameters, seed 1234 and one warm-up update. Each timed update includes
direction generation, all 64 forward scores, accumulation and commit.
HD redraws a sign vector and selects distinct rows. The dense baseline
uses independent Gaussian entries generated by the polar method. Both
use the same random bit generator and objective loop. This comparison
includes the cost of Gaussian sampling. It cannot isolate the speedup of
vector instructions or predict training time on a different objective.

One run takes the median of nine timed batches, alternating which method
runs first. A batch contains $65536/d$ updates. Effective GFLOP/s counts
logical scoring and update operations, excluding random draws and direction
generation from the numerator while including them in elapsed time.
Both paths count $7dP+P+3$ operations for the two scores, differences
and scale. HD adds $d(\log_2 d+3)$ operations, dense adds $2d(P+1)$.
At full population $P=d$, the $O(d\log d)$ transform sits inside an
$O(d^2)$ scoring workload. For fixed $P$ the transform can dominate.

[Raw measurements](results/benchmark.csv) contain five successive pairs
of native and forced-scalar runs pinned to logical CPU 7 on a shared host.
Each checksum is the final squared norm. Both paths' respective checksums
matched across dispatch modes and a separate sanitized build. The table
uses medians of the five native measurements for each column. The speed
factor is the median of within-run time ratios. These are elapsed times
under contention and can vary substantially across runs.

| $d$ | HD µs | Gaussian µs | HD GFLOP/s | Gaussian GFLOP/s | Speed factor | Range |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 406.683 | 3265.412 | 2.407 | 0.364 | 7.928× | 6.84–8.22× |
| 8192 | 807.683 | 6211.747 | 2.434 | 0.383 | 7.468× | 5.77–9.65× |
| 16384 | 1369.541 | 14773.676 | 2.883 | 0.322 | 7.047× | 6.58–14.63× |
| 32768 | 3208.239 | 24752.384 | 2.472 | 0.384 | 6.410× | 5.64–9.23× |
| 65536 | 11065.367 | 83027.834 | 1.439 | 0.229 | 7.664× | 6.72–9.10× |

## What is new here?

**N0** covers central differences, moment pairings, finite-population
corrections, Sylvester and Paley matrices, orthogonal probing, the fast
Walsh–Hadamard transform and quadratic Lyapunov analysis.

**N1** describes the local implementation and evidence. These include the
exact polynomial and quadratic witnesses, the explicit refutation of
per-draw alias elimination, the tested prefix and valve examples, and the
checked integer and dispatched floating kernels with independent oracles.
This is a claim about this package. Priority in the wider literature,
general nonlinear stability and training quality remain unestablished.
