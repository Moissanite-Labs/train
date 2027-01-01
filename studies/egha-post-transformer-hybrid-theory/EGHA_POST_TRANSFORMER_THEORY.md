# Equilibrium-Graph Hybrid Architecture

## What the three guarantees buy

A stream processor has three distinct failure modes. Two histories can become indistinguishable. A measurement can retain the signal but make its inverse dangerously sensitive. A newly allocated output direction can be reachable but receive too few updates. Each has a different test.

| Contract | Exact test | Remedy within the model |
|---|---|---|
| Recover a symbolic answer after arbitrary delays | Count distinguishable transcripts or bound the rank of the score table | Spend explicit protected graph bits and stage reversible writes |
| Read a distorted analogue signal | Check both a reconstruction loss and the singular gain of the actual feedback map | Fit a regularized inverse to the ordered medium and certify its insertion |
| Grow at a late step | Check the projected old transaction, the joint defect, the remaining learning-rate product and the rank of the new synthesis map | Isolate old controls, refresh eligible rates, supply independent columns |

The logical graph is authoritative for exact queries. The observer estimates features for the continuous path. A learned proposal may be wrong even when storage and numerical guards pass. The theory conditions on an authorized event stream and explicitly distinguishes a frozen inference map from a training update. All device budgets, learned performance and transfers to real networks are **NO_FORCED_LINK**.

## 1. Theorem 1: retrieval capacity and reversible graph state

### Task and accounting

`W_mem` is a direct table. A 32-bit key selects one of at most $2^{32}$ slots. A 128-bit row gives a 32-bit successor in the low bits and 96 payload bits above it. Commands set one row, read a key, advance one hop, or resolve a speculative write. Reject invalid addresses. The command stream and acceptance decisions are given to both systems. A trusted integer path executes them.

Prediction of a command by a continuous core is a separate problem.

Use $k$ keys on a directed cycle, $1\le k\le 2^{32}$. A fixed-order prefix loads one independent label bit $x_j$ per edge. All other fields are fixed. A query **after** ingestion can ask for one bit, all labels in a full lap, or the sign $(-1)^{\sum_j q_j x_j}$ for a mask supplied one bit per hop. Allow arbitrary idle suffixes. There are $N=2^k$ distinguishable prefixes.

The full answer can also be scored as a one-hot vector $e_x$. Take the cut after all writes have committed. Count **all** accessible persistent information across it, including any cache, timing, log, random state correlated with the input, or side channel. No rereading the prefix. A query-independent summary uses at most $M$ messages, $M\ge1$, for example $M=2^b$ with $b$ live bits.

A shared seed independent of the prefix can be conditioned on.

### Sharp bounds

For full-answer zero-one loss, maximize error over prefixes **outside** the expectation over coins.

| Channel at the cut | Best possible worst-case error |
|---|---:|
| Deterministic encoder and decoder | $\mathbf{1}_{M<N}$ |
| Deterministic encoder, randomized decoder | $1-1/\lceil N/M\rceil$ |
| Shared coins, with arbitrary private coins allowed | $1-\min(1,M/N)$ |

**Proof.** A largest fiber has at least $\lceil N/M\rceil$ members. A deterministic answer misses some member of any colliding pair. The success probabilities of a decoder on one fiber sum to at most one. Balanced fibers and uniform guessing attain the second bound. For the last row, condition on shared coins. Write $p(z\mid x)$ for encoding probabilities and $d(x\mid z)$ for output probabilities. Then

$$
\sum_x\Pr(\hat x=x)=\sum_{x,z} p(z\mid x)d(x\mid z)\le\sum_{x,z} d(x\mid z)\le M.
$$

Average over seeds and use the worst prefix. A random cyclic shift of a fixed set of $\min(M,N)$ classes gives each prefix the same chance of inclusion. Encode the selected classes distinctly and map the rest to any occupied code. These are exact channel bounds.

In the binary streaming case $M=2^b\le N$, retaining $b$ labels and guessing the rest independently already attains both randomized bounds with $b$ stored bits.

Even for **one** requested edge, a deterministic undersized summary collides on two prefixes differing at some key. The common output law there has worst error at least $1/2$, attained by a fair guess on every query. The deterministic decoder's worst error is one. This pair argument requires the collision to be fixed before choosing the key. It does not give the same bound for a public random summary.

For shared coins the exact single-key minimax error at the cut is the covering distortion

$$
\delta_{k,M}=\min_{1\le |C|\le M,\ C\subseteq\{0,1\}^k}
\frac{1}{kN}\sum_x\min_{c\in C}d_H(x,c)
\ \ge\ \frac{(N-M)_+}{kN}.
$$

Freeze all independent random tapes, including one decoder tape per possible key. Each message defines a vector of replies. The mean over uniform $(x,j)$ is at least the nearest-vector distortion, and every uncovered vertex costs at least one bit. Conversely use a minimizing codebook and nearest-vector encoding.

Apply a uniform coordinate permutation and independent uniform XOR pad to the input, and undo both on the queried output. For each fixed input and key the transformed pair is uniform, attaining the bound $\delta_{k,M}$. This attainment allows unrestricted computation **before** the cut. For $k=3,M=2$, the centers $000,111$ cover within one flip so the value is $1/4$.

A two-state streaming encoder need not implement that nearest-vector rule.

### A sharp bound for probabilities even without quantization

Suppose $P_{ij}$ is the probability of returning full answer $j$ on
prefix $i$. Impose ordinary rank at most $r$ on this **probability**
matrix, $1\le r\le N$. The proof needs no identical-row assumption. Then

$$
\max_P\min_i P_{ii}=\frac1{\lceil N/r\rceil}.
$$

Consequently the deterministic-encoder bound above survives private
randomness at **both** ends without a shared seed. The channel factors
as the product of the encoder and decoder probability matrices and has
rank at most $M$. Failure symbols present no difficulty. A zero row
already has zero success, and otherwise normalizing the restricted rows
preserves rank and can only increase each diagonal probability.

Consider stochastic rows $p_i$. Let
$h=\lceil N/r\rceil$. The case $h=1$ is immediate. Put $d=(h-1)r$.
Use $d+1\le N$ rows and express their linear span in at most $r$
coordinates by an injective linear identification. For each row in
these coordinates make a set of $h$ points in $h-1$ blocks of length
$r$. The first $h-1$ choices place the row in one block and zeros in

the others. The last choice puts its negative in every block. The
average of the choices is zero.

**Selection lemma.** From $d+1$ finite sets in $\mathbb R^d$ each
containing zero in its convex hull, choose one point per set so their
convex hull contains zero. To prove this, among all selections minimize
the distance of the hull to zero and let $q$ be a closest point.
If $q\ne0$, each selected point $u$ satisfies
$q^\top u\ge\|q\|^2$, by considering the segment from $q$ to $u$.

Only points with equality can have positive weight in a convex
representation of $q$. They lie in an affine hyperplane, so at most
$d$ suffice. Indeed any larger representation admits a nonzero affine
dependence, and sliding its weights along the dependence until the first
zero preserves nonnegativity, their sum and the point. A set unused
in this representation has a point $v$ with $q^\top v\le0$, since

its hull contains zero. Replace its selection by $v$. The new hull
still contains $q$ and moving slightly toward $v$ strictly decreases
squared distance. This contradiction proves the lemma.

Apply the lemma to the lifted rows. In a convex combination giving
zero, collect original rows by the chosen block or the negative choice.
Each of the $h$ disjoint groups has the same weighted vector sum, by
the block equations and injectivity. Summing its original probability
coordinates shows the group weights are equal, hence each is $1/h$.
Rescale within each group to obtain the same probability vector $w$.

On the answer indices of each group, $w$ puts at least
$\min_i P_{ii}$ mass since it is a mixture of those very rows.
Disjointness gives $h\min_i P_{ii}\le1$. Partitioning the $N$ labels
into $r$ balanced classes and returning a uniform member of the input
class attains equality with rank $r$.

A **shared** random choice of rank-limited tables is different if the
rank restriction is imposed only per seed. For each seed
$\operatorname{tr}P\le r$. To see this, take an orthonormal basis
whose first vectors span the image. The trace is that of the restriction
to the image. Every eigenvalue has modulus at most one by testing the
largest coordinate of an eigenvector in the stochastic matrix. Thus the

sum of the eigenvalues on that image is at most its dimension. Averaging
bounds worst success by $r/N$, attained by the shifted subset above.
Averaging the matrices can increase rank.

### Raw bilinear scores

There is a distinct rank obstruction even with unlimited precision. Let raw scores for all prefixes and answers form $B=UV^\top$, of rank at most $r$, with $0\le r\le N$. This includes a bilinear readout through $r$ coordinates, including any bias in the rank budget. For full retrieval and for single **mask** queries respectively,

$$
\min_B\max_x\|e_x-B_{x,:}\|_2^2=1-r/N,
\qquad
\min_B\max_x\frac1N\sum_q(H_{xq}-B_{xq})^2=1-r/N,
\quad H_{xq}=(-1)^{x\cdot q}.
$$

Indeed $H H^\top=N I$ by pairing terms that differ at one disagreeing bit. In either task the target rows, scaled to unit norm, are an orthonormal basis. Their squared projections on the score row space sum to its dimension, by summing squared coordinates along each unit basis vector of that space. Thus the average normalized residual is at least $1-r/N$, even after averaging over random rank-limited maps.

For one-hot scores choose $B=H_R H_R^\top/N$, using any $r$ columns. This orthogonal projector has constant diagonal $r/N$. For Walsh scores keep any $r$ columns and zero the rest. Both constructions attain equality at every row over the rationals. Random cyclic selection of the retained columns also attains $1-r/N$ expected squared error at **every** mask and prefix, sharp by the average bound.

Each retained character can be accumulated by sign toggles during ingestion.

Rank alone neither limits the cardinality of an exact real register nor rules out accurate decisions after nonlinear decoding. For example, scores $2xj-j^2$ on integer class indices have rank at most two and a unique maximum at $j=x$. An equally provisioned exact table also solves the cycle. The separation concerns the specified bottleneck or raw score loss.

It attributes no inherent failure to probabilistic computation.

### Protected transaction and proof of zero drift

Pack four consecutive rows, least significant first, and 117 immutable application bits into a 629-bit page. Pad an incomplete page. The page service supports **every** payload, even though the cycle uses a subset. For a 640-bit word use check columns $2^0,\ldots,2^9$ at bits 0 through 9, increasing nonpowers of two from 3 through 639 at data bits 10 through 638, and zero at bit 639.

Set the checks to cancel the XOR syndrome of the data and set bit 639 for even total parity. Write $E$ for this systematic linear encoder.

At a known-length read, even parity with syndrome zero accepts, even parity with nonzero syndrome rejects, and odd parity corrects the position named by the syndrome, rejecting absent columns. Distinct columns separate all singles and force nonzero syndrome on every double.

This assumes at most two distinct substituted positions per transfer, reliable addressing, logic, local graph, log and commit, and a fresh canonical source or scrub before faults accumulate. Correct privately. A double withholds the answer and vetoes the transaction. Retry requires a good copy. Check a locally produced candidate for **zero** syndrome and even parity before publication.

A triple at bits 0, 1 and 10 of zero decodes to payload one. Valid but wrong commands evade the code.

The width is minimal for this unrestricted service. Correcting singles and rejecting doubles requires distance at least four. Distances one or two already confound clean or single inputs, and at distance three one single coincides with a double from another word. At length at most 639, pad to 639 then puncture one bit.

Radius-one balls of the remaining distance-three code must be disjoint, impossible since $639\cdot 2^{629}>2^{638}$. This argument includes nonlinear codes.

For a fixed address $a$ and replacement $y$, reserve a zero 160-bit slot, high 32 bits for the address and low 128 for the old row. On a validated local page perform these gates.

1. XOR the check and overall parity bits of $E(\text{current data})$ into the check locations. This clears them on a canonical page and is an involution on all words.
2. XOR $a$ into the high log field. Swap the addressed data row with the low log field, then XOR $y$ into that row.
3. Repeat the first involution using the resulting data. All other rows and application bits are unchanged.

These gates are permutations for fixed controls. Key zero with previous row zero also fits in 160 bits. Occupancy

comes from the independent stack depth, never from a nonzero sentinel. On the legal domain they produce a canonical page and precisely $(a,\text{old row})$. Reverse them on veto to restore the page and zero the log. At a later LIFO undo the log gives the address and the current row gives $y$ after all newer writes have been undone.

Hold these controls fixed through the inverse, returning or discarding them at the transaction boundary. Commit can retire an undo record once reversal is waived. Information erasure at retirement and channel correction are outside the reversible gate. Starting with a dirty low log field $v$ writes $v\mathbin{\mathrm{xor}}y$, which can pass every code check.

Read by XORing a function of the validated page and fixed address into a separate answer register. Copy a row into zero scratch by XOR, use it, and undo the copy before changing any controls. The cycle can advance by modular increment with a mask-controlled sign toggle. For general noninjective walks retain the previous cursor per hop if the walk itself must be reversed.

Changing a control from the overwritten data can fail even on one bit, as choosing identity at zero and toggle at one merges both inputs.

Induct on the executed primitives, comparing with an ideal table and its stack. Initially both represent identical data. Each successful transfer supplies the exact logical page. A write replaces precisely the same row and saves precisely its predecessor, a read changes no row, and reversing the newest write restores the preceding invariant even after repeated writes to one key.

Keep provisional pages and answers private until acceptance. A failed transfer makes no local change and any staged suffix is undone in reverse. Thus **every published graph answer has zero drift at every finite horizon $T$** under the fault contract. Erasures affect availability. Neither the continuous trajectory nor command correctness is recovered by this argument.

Each primitive takes constant work for fixed words in a random-access table. A full lap costs $k$ hops. The page store costs $80\lceil n/4\rceil$ bytes for $n$ allocated slots. Depth $D$ costs another $20D$ bytes plus stack control. For an unbounded counter, counting bit operations on it separately costs $O(\log(T+1))$ per primitive. One outstanding speculation suffices for arbitrary $T$ with immediate resolution.

Retaining $T$ writes instead uses linear log space and a $\lceil\log_2(T+1)\rceil$-bit depth counter, with constant word operations per push or pop on a sufficiently wide machine. Undoing $d$ rows costs $d$ pops.

Replaying every prior label of $T$ arbitrary one-bit overwrites without an external transcript requires at least $T$ bits across the final state and history, since reverse observations distinguish all $2^T$ streams.

## 2. Theorem 2: a local observer with an exact gain ceiling

### 2.1 Observation and optimality

Use column vectors. Let $F_\ell=I+\Delta_\ell$, with known coefficients,
and $M=F_L\cdots F_1$. At one location observe only
$y=Mx+\eta$. Additive error $e_\ell$ just after layer $\ell$ contributes
$F_L\cdots F_{\ell+1}e_\ell$ to $\eta$, by substitution. This accounts
for different downstream gains. A fixed local sampling matrix can be
absorbed on the left of $M$. The rectangular formulas below still apply.

Data-dependent quantization may produce signal-correlated noise. No
independence follows from this decomposition. The factors can be
non-normal and need never commute.

For $\lambda>0$ put $A=M^\top M+\lambda I$ and
$D_\lambda=A^{-1}M^\top$. The unique minimizer over $z$ of
$\|Mz-y\|^2+\lambda\|z\|^2$ is $D_\lambda y$.
Indeed $v^\top Av=\|Mv\|^2+\lambda\|v\|^2>0$ for $v\ne0$,
and moving by $v$ from the displayed solution increases the objective
by exactly this quadratic form. Zero regularization needs full column
rank for uniqueness. In general the limit is the minimum-norm

pseudoinverse, as the modes below show. A null direction cannot be
recovered from data on which it has no effect.

For a separate statistical statement, center the data and write
$C_{ab}=\mathbb E[ab^\top]$. Assume finite second moments and
$C_{yy}\succ0$. Among **linear** filters the unique least mean-square
solution is $D_*=C_{xy}C_{yy}^{-1}$. The excess risk of $D$ equals

$$
\operatorname{tr}((D-D_*)C_{yy}(D-D_*)^\top).
$$

Expand the squared error. The cross term vanishes because
$D_*C_{yy}=C_{xy}$. For $C_{xx}=sI$, $C_{\eta\eta}=s\tau I$,
$s,\tau>0$, $C_{x\eta}=0$, this gives $D_\tau$ by
$AM^\top=M^\top(MM^\top+\lambda I)$ at $\lambda=\tau$.
This is the white linear Wiener case. General uncorrelated positive
covariances give
$(M^\top C_{\eta\eta}^{-1}M+C_{xx}^{-1})^{-1}M^\top C_{\eta\eta}^{-1}$

by multiplying by $C_{yy}$. No Gaussian hypothesis or optimality over
nonlinear readers is used. In one dimension $M=1,\eta=2x$ with unit
signal variance makes the exact filter $1/3$, whereas a white rule
using just the variance ratio gives $1/5$.

### 2.2 Exact frontier

Let $M=U\Sigma V^\top$ have positive singular values $\sigma_i$,
$t_i=\sigma_i^2$, rank $p$, input dimension $n$. Norms are Euclidean
and induced Euclidean unless marked $F$ for Frobenius. In coordinates
$U^\top y,V^\top x$ the active filter coefficients, clean transmission,
and residual bias magnitude per unit signal are respectively

$$
d_i=\frac{\sigma_i}{t_i+\lambda},\qquad
h_i=\frac{t_i}{t_i+\lambda},\qquad
1-h_i=\frac{\lambda}{t_i+\lambda}.
$$

Unobserved input modes have $h=0$. Substitution proves the formulas
without diagonalizing any $F_\ell$. The exact absolute noise power gain
is $g^2=\|D_\lambda\|^2=\max_i t_i/(t_i+\lambda)^2$
(zero for the zero map). The bound $1/(4\lambda)$ is sharp over media
by $(t-\lambda)^2\ge0$, with equality at $t=\lambda$.
For full column rank the worst clean bias norm is

$\lambda/(t_{\min}+\lambda)$ and otherwise it is one. The white risk is

$$
R_\lambda/s=(n-p)+\sum_{i=1}^p
\frac{\lambda^2+\tau t_i}{(t_i+\lambda)^2},\qquad
R_\tau/s=(n-p)+\sum_i\frac{\tau}{t_i+\tau}.
$$

These are exact by summing squared biases and noise contributions. Each
active summand has derivative $2t_i(\lambda-\tau)/(t_i+\lambda)^3$.
Thus gain decreases with regularization, bias increases on active modes,
and risk is minimal at $\tau$ for $p>0$.

For square invertible $M$ at zero regularization the **absolute** gain
in power is $1/t_{\min}$. The following **relative** identity explains
the condition number precisely, for nonzero $x,\eta$.

$$
\sup\ \frac{\|M^{-1}\eta\|^2/\|x\|^2}{\|\eta\|^2/\|Mx\|^2}
= \frac{t_{\max}}{t_{\min}}=\kappa_2(M)^2.
$$

The two factors attain their separate maxima at a top right signal
vector and a bottom left noise vector. Scaling $M$ changes absolute
gain while leaving the ratio invariant. The upper triangular shear $I+bE_{12}$ in two
dimensions has determinant one, both eigenvalues one and $t_{\max}\ge1+b^2$
by testing the second coordinate, hence relative amplification at least
$(1+b^2)^2$. Eigenvalue checks miss this risk.

### 2.3 Couple the filter to the ratchet guard

Certify the operator actually traversed by perturbations. Consider a
measurement buffer and an observer state with joint homogeneous step

$$
J(D)=\begin{pmatrix}aI&0\\ cD&dI\end{pmatrix},
\quad |a|,|d|<1,\quad c\ne0.
$$

External innovations are added separately. Sylvester's test requires
all leading principal minors of $I-J^\top J$ positive. Completing the
square in the second block leaves $(1-d^2)I$ and
$(1-a^2)I-c^2 D^\top D/(1-d^2)$. Thus the exact **strict** ceiling is

$$
\|D\|<B=\frac{\sqrt{(1-a^2)(1-d^2)}}{|c|},\qquad
\lambda>\lambda_c=\max_{i\le p}(\sigma_i/B-t_i)
$$

for the ridge family with $p>0$ and $\lambda\ge0$ (use the limit at
zero). Equality gives a unit singular direction. This is a one-step
Euclidean criterion. A stable fixed matrix can fail it. A finite menu
of passing maps admits a common $q=\max\|J\|<1$. For infinite menus
require a uniform margin, e.g. check $q^2I-J^\top J\succ0$ with fixed
$q<1$. Iterating the triangle inequality bounds the state after $k$

steps by $q^k\|z_0\|+\sum_{j<k}q^{k-1-j}\|u_j\|$ for additive inputs
$u_j$, even for noncommuting choices. This controls products, including
switches. In contrast two square-zero maps $2E_{12},2E_{21}$ alternate
to yield gain four per pair on one axis.

If the actual input to the filter is $Hz$ from another live state,
replace $D$ by $DH$ there, or test the entire augmented Jacobian.
The observation model does not bound the internal activations of $M$,
the cost of computing $D$, nonlinear switching differences between
trajectories, or an omitted feedback edge. Two individually safe
paths from one lane can fail together. At $a=d=1/2$ two scalar

couplings of $3/5$ have combined squared norm $18/25>9/16$.
The full block version is given in §3.

For white risk the guarded optimum within the ridge family is $\tau$
if it passes. Otherwise the strict frontier has only an infimum at
$\lambda_c$ when $p>0$. With a closed design margin $0<B'<B$ use
$\max(\tau,\max_i(\sigma_i/B'-t_i))$. On a finite rational menu test
the actual minors and minimize risk among passes, rejecting if none
satisfy the quality requirement. A strict improvement over a fixed

reader $D_b$ means $G=R(D_b)/R(D)>1$ for positive risks, where

$$
R(D)/s=\|DM-I\|_F^2+\tau\|D\|_F^2.
$$

For nonzero signal power this test is necessary and sufficient for improved clean reconstruction
SNR $ns/R(D)$. It is additional to stability. Without signal, noise and
baseline assumptions there is no universal improvement. For example
noiseless $M=I$ already has zero error with the identity reader.

There is a sharper envelope over **all** linear filters for a closed
cap $B'$. In singular coordinates each diagonal entry has magnitude at
most $B'$. Dropping all off-diagonal entries retains feasibility and
removes nonnegative squared terms. Minimizing each remaining scalar
quadratic gives $d_i=\min(B',\sigma_i/(t_i+\tau))$, all unused entries
zero. Substitution in $\sum_i[(1-\sigma_i d_i)^2+\tau d_i^2]+n-p$

gives the minimum normalized risk. For a strict cap take the limit
from below if clipping hits the boundary. A single ridge parameter
need not realize this clipped optimum. At $M=\operatorname{diag}(3,1)$,
$\tau=2$ and $B'=3/10$, the optimum has diagonal $(3/11,3/10)$.
Matching its second entry needs $\lambda=7/3$, which shrinks the first
entry below $3/11$ and strictly increases risk.

### 2.4 Rational finite steps

For rational $M$ and positive rational $\lambda$, choose rational $0<l<u$ bracketing the spectrum
of $A$, e.g. $\lambda$ and $\lambda+\|M\|_F^2$ for $M\ne0$.
Define $T_0=1,T_1(z)=z,T_{j+1}=2zT_j-T_{j-1}$ and

$$
r_k(t)=\frac{T_k((u+l-2t)/(u-l))}{T_k((u+l)/(u-l))},\qquad
P_{k-1}(t)=\frac{1-r_k(t)}{t},\qquad
D^{[k]}=P_{k-1}(A)M^\top,\quad k\ge1.
$$

Since $r_k(0)=1$, division is polynomial over the rationals. Applied
to $y$ this uses the span of $b,Ab,\ldots,A^{k-1}b$ for $b=M^\top y$.
The recurrence gives $T_k(\cos\theta)=\cos(k\theta)$ and
$T_k((v+v^{-1})/2)=(v^k+v^{-k})/2$ by induction. Hence for
$z_0=(u+l)/(u-l)>1$ the residual bound is $\epsilon_k=1/T_k(z_0)$.
At the $k+1$ mapped cosine extrema the signs alternate. A strictly

smaller uniform residual with degree at most $k$ and value one at zero
would give a difference with $k$ intervening roots and an extra root
at zero, impossible. This minimax claim concerns the interval.

As $D^{[k]}=(I-r_k(A))D_\lambda$, the operator error is at most
$\epsilon_k g$ and $(1+\epsilon_k)g<B$ suffices for safety.
Rechecking exact minors and risk can certify more cases. For exact
termination let $\chi(t)=\det(tI-A)$ and replace $r_k$ by
$\chi(t)/\chi(0)$. Cayley-Hamilton gives zero matrix residual in at
most $n$ Krylov terms. This latter polynomial uses spectral information

through the coefficients. Fixed Chebyshev truncation need not terminate
exactly. A solve whose coefficients depend on the current right-hand
side cannot automatically be treated as a fixed linear map. Rounded
implementations need their own bounds.

### 2.5 Smallest non-normal witness

Two dimensions suffice and one real dimension is always normal. Take

$$
F_1=\begin{pmatrix}1&3\\0&1/2\end{pmatrix},\quad
F_2=\operatorname{diag}(1,2),\quad
M=F_2F_1=\begin{pmatrix}1&3\\0&1\end{pmatrix}.
$$

The reverse order has shear six. With $s=1,\tau=2$ and
$a=d=1/2,c=5/2$ the cap is $3/10$. For positive $\lambda$,

$$
D_\lambda=\frac{1}{1+11\lambda+\lambda^2}
\begin{pmatrix}1+\lambda&-3\\3\lambda&1+\lambda\end{pmatrix}.
$$

| Reader on the same $y$ | Clean risk | Output signal power / noise power | Guard |
|---|---:|---:|---|
| Identity | $13$ | $11/4$ | fail |
| Inverse | $22$ | $1/11$ | fail |
| $D_2$ | $10/9$ | $29/7$ | pass |
| $D_3$ | $2071/1849$ | $1139/244$ | pass |

Indeed $D_2=\left(\begin{smallmatrix}1&-1\\2&1\end{smallmatrix}\right)/9$
has $\|D_2\|_F^2=7/81<9/100$ and $\|D_2 M\|_F^2=58/81$.
Relative to identity, clean SNR improves by $117/10$ and the separate
output power ratio improves by $116/77$. Increasing only $c$ to three
sets the cap at $1/4$. The determinant of $I-16D^\top D$ is negative
for $D_2$ and positive with positive leading entry for $D_3$.

Thus on the menu $\{0,1,2,3\}$ the guard now forces a move off the
unconstrained optimum to three, still beating identity. With $[l,u]=[2,13]$
and $\lambda=2$ the first polynomial $2/15$ fails the original guard.
The second $(120-8t)/329$ passes. Here $A^2-15A+27I=0$ gives exact
inverse polynomial $(15-t)/27$. In fact the second approximation
is $(216/329)D_2$, so it is strictly less sensitive and has strictly

larger risk than $D_2$. For the separate output power column the
observable is $\mathbb E\|DMx\|^2/\mathbb E\|D\eta\|^2$.
One exact realization uses six independent fair signs, two for the
input and two more per noise coordinate whose sum gives that coordinate.
The two reader comparisons then use identical samples.

Even without a distribution, set $x=e_1,\eta=-e_2$. Identity has
squared clean error one, inverse ten, and $D_2y=(2,1)^\top/9$ gives
$50/81$. Keeping the signal and removing the noise makes the inverse
exact and the regularized answer biased. The gain is conditional.

## 3. Theorem 3: zero shock, two learning rates and symmetry mass

### 3.1 Which equilibrium is preserved?

Use column vectors. At birth the forward block has the form

$$
W_o^+=\begin{pmatrix}W_{oo}&0\\ B&W_{nn}\end{pmatrix}.
$$

The incoming map $B$ can be order one. Keep the new contribution to the
external readout behind a closed latch. Preserve old normalization, graph
inputs, decision thresholds, acceptance, clocks, optimizer state, random
streams and arithmetic. In particular an extra failed guard cannot veto an
old transition silently. Either prove the guard passes on the domain or run

the matched old transition independently on failure. Then birth changes the
output by exactly zero. If the old training rule also agrees with the
reference, projection $\pi$ onto old state and graph satisfies
$\pi H_+(z,u)=H(\pi z,u)$ for each transition. This follows by substituting
the upper row and matching every side effect. Induction gives identical

projected traces, including vetoes. The reference after birth uses the same
melt and old rate. Equality to a different training schedule or equality of
the external output after opening the latch does not follow.

One explicit realization uses deviation variables $x,y$ about a
joint equilibrium. Restrict $x$ to $Cx=0$ with independent constraint
rows. Let $H_o\succ0$, $K_{\rm old}=F_o^\top F_o$ and use old-coordinate
stiffness $K_{\rm new}=\rho K_{\rm old}$ with $\rho=7/20$. Newly added
coordinates have zero elastic stiffness. Put $H=H_o+\rho K_{\rm old}$.

Take the old loss $\tfrac12 x^\top Hx-f^\top x$ with constant normal load
$f\in\operatorname{im}C^\top$, and a new loss
$\tfrac12(y-Bx)^\top H_n(y-Bx)$ with $H_n\succ0$.
Update simultaneously at the pre-step values, **detaching** $x$ in the
new loss. The D'Alembert reaction that does zero work on feasible
displacements and keeps the step tangent is

$$
\lambda_{\rm eq}=(CC^\top)^{-1}C(f-Hx),\qquad
x^+=x+\eta_o(f-Hx-C^\top\lambda_{\rm eq}),\qquad
y^+=y-\eta_n H_n(y-Bx).
$$

Indeed $Cx^+=0$ by substitution, with unique multiplier for $\eta_o>0$.
For no constraints omit the reaction and take $f=0$. On the tangent space
write $H_T$ for the orthogonal compression of $H$ and restrict $B$ there.
Then the error map is

$$
L=\begin{pmatrix}A&0\\S&D\end{pmatrix},\qquad
A=I-\eta_o H_T,\quad D=I-\eta_n H_n,\quad S=\eta_n H_n B.
$$

This is a pair of local quadratic updates. Joint backpropagation through
the teacher would add $\eta_o B^\top H_n(y-Bx)$ before tangent projection.
Even scalar $x=0,y=1,B=1/2,H_n=1,\eta_o=1/4$ then moves the old coordinate
to $1/8$. Shared normalization also breaks projection, since appending zero
to a singleton 1 changes its mean to $1/2$. Keep old and new gradients separate

and apply the same update to the reference old block.

### 3.2 Exact stability window

For arbitrary real blocks, including nonsymmetric forward maps, the sharp
one-step Euclidean guard is

$$
I-D^\top D\succ0,\qquad
I-A^\top A-S^\top(I-DD^\top)^{-1}S\succ0. \tag{3.1}
$$

Expand $\|v\|^2+\|w\|^2-\|Av\|^2-\|Sv+Dw\|^2$. At fixed $v$ the minimizer
is $w=(I-D^\top D)^{-1}D^\top Sv$ when the first condition holds. The value
is the second quadratic form by multiplying out
$I+D(I-D^\top D)^{-1}D^\top=(I-DD^\top)^{-1}$. Taking $v=0$ proves the first
condition necessary. This proves equivalence to the Sylvester test on
$I-L^\top L$. The orientation matters. For $A=3/4$,

$D=\left(\begin{smallmatrix}0&3/4\\0&0\end{smallmatrix}\right)$,
$S=(1/2,0)^\top$, using $I-D^\top D$ in the second inverse would pass.
The output energy minus input energy on $(1,0,6/7)$ is $15/112$.

The second test is a strict Bessel bound on the incoming heads. For each
$v\ne0$ the sum of squared coordinates of
$(I-DD^\top)^{-1/2}Sv$ must be below $\|v\|^2-\|Av\|^2$.
For the old stiffness, a Bessel bound $\|F_o v\|^2\le c\|v\|^2$ gives
$\lambda_{\max}(H_T)\le\|H_o\|_2+\rho c$. Thus
$0<\eta_o<2/(\|H_o\|_2+\rho c)$ suffices for the old block alone.

The melt is a specified stiffness change in this surrogate. It cannot
by itself certify (3.1).

For curvatures $a,b>0$ and scalar teacher $\beta$, let
$r_o=1-a\eta_o$, $r_n=1-b\eta_n$, $s=b\eta_n\beta$. The exact test is

$$
|r_o|,|r_n|<1,\qquad
s^2<(1-r_o^2)(1-r_n^2).
$$

The right side minus $s^2$ is the full defect determinant. At equality
with strict diagonals the map has norm one. Above it a direction expands
even if both eigenvalues are stable. Set $\eta_n=\eta_{\rm peak}>0$ and
$\eta_o=\rho_{\rm lr}\eta_{\rm peak}$. For $|r_n|<1$ define
$z=s^2/(1-r_n^2)$. A strict choice requires $z<1$ and exactly

$$
1-\sqrt{1-z}<a\rho_{\rm lr}\eta_{\rm peak}<1+\sqrt{1-z}.
$$

Intersect this interval with $0<\rho_{\rm lr}<1$ for a slower old block.
An empty intersection rules out this prescription. A frozen old mode
fails even with zero shear. A finite menu passing (3.1) has common norm
bound $q<1$ by taking the maximum, so every length-$k$ product has norm
at most $q^k$, with additive disturbances of norm at most $e$ contributing

at most $e(1-q^k)/(1-q)$. An infinite menu needs a uniform margin for
this conclusion. An endpoint with both rates zero is an identity hold, outside the
strict test. One failed step alone does not imply divergence.

In the witness $a=13/20+(7/20)\cdot1=1$, $b=1$, $\beta=1/2$,
$\eta_{\rm peak}=1/2$ and $\rho_{\rm lr}=1/2$. Then
$(r_o,r_n,s)=(3/4,1/2,1/4)$ has determinant $17/64$. Increasing only
$s$ to $3/4$ gives squared output $9/8$ on the first unit vector.
Two new modes each with $r_n=1/2,s=1/2$ sharing this old direction pass
separately, yet their total $s^2$ is $1/2>21/64$.

### 3.3 Trap 5 as a finite training budget

For a scalar mode with $x_0=0$, or the difference of two new states
driven by the same old trajectory, let $0<h=b\eta_{\rm peak}<1$. Use
$k$ samples of the shared cosine
$c_j=(1+\cos(\pi(t_0+j)/T))/2$ with $0\le t_0\le t_0+k-1\le T$.
The new error multiplier at the shared rate is $p_c$ and at the refreshed
rate is $p_d$. Iterating the recurrence gives the exact deficit ratio

$$
p_c=\prod_{j=0}^{k-1}(1-h c_j),\qquad p_d=(1-h)^k,\qquad
\frac{p_c}{p_d}=
\prod_{j=0}^{k-1}\left(1+\frac{h(1-c_j)}{1-h}\right)
\ge \left(\frac{1-h c_0}{1-h}\right)^k.
$$

Square the ratio for squared error. The inequality uses decreasing cosine.
For fixed $k$ the ratio tends to $(1-h)^{-k}$ as $c_0\to0$. For
$0<\epsilon<1$, a window with
$(1-h)^k\le\epsilon<(1-h c_0)^k$ passes the relative error target under
the refreshed schedule and fails it under the shared one. This eliminates
dependence of the homogeneous deficit on birth time at **equal remaining

step count**. Too few remaining steps still fail. General cosine values
are exact symbolic reals here. Only rational witnesses enter the checks.

For nonzero old errors the forced term must also be evaluated. With
$P_i(l,u)=\prod_{j=l}^{u-1} r_{i,j}$ and empty product one, substitution
gives

$$
x_k=P_o(0,k)x_0,\qquad
y_k=P_n(0,k)y_0+
x_0\sum_{j=0}^{k-1}P_n(j+1,k)s_jP_o(0,j).
$$

For the witness and $x_0=y_0=1$, the refreshed map gives
$x_k=y_k=(3/4)^k$. Shared rates $\eta_j=c_j/2$ give $x_k=p_c$ and
$y_k=p_c(1+\sum_j\eta_j/[2(1-\eta_j)])$.
Thus even with active transfer the refreshed errors are strictly smaller
for $k>0$ and $\eta_0<1/4$. This comparison relies on the specified signs
and curvatures. For example $x_0=1,y_0=0$ gives a *larger* first new error

at higher rate. With the old state frozen at 1 the refreshed new state
from 1 instead tends to $1/2$.

For $T=3,t_0=2,k=2$, the exact shared rates are $1/8,0$.
The homogeneous errors from one are $7/8$ versus $1/4$, a ratio $7/2$.
From $(1,1)$ the final pairs are $(7/8,15/16)$ versus $(9/16,9/16)$,
a new-error ratio $5/3$. Holding the old rate fixed at $1/4$ in the
slow-new control gives $(9/16,15/16)$, isolating the new schedule.
For a shared positive rate $\eta\le1/2$ the determinant is

$\eta^2((2-\eta)^2-1/4)>0$. Raising the old rate from $1/8$ to $1/4$
only increases this determinant at the first step. The last step of the
same-old control updates only the old block and is weakly contractive.

### 3.4 A non-Abelian threshold with an explicit obstruction

Take $G$ to be the signed permutation matrices of determinant one in
$SO(4)$, acting on $V=\mathbb R^4$. There are $24\cdot8=192$.
A three-cycle and a diagonal flip of two signs whose pair it moves do
not commute. For the eight even sign diagonals $D_\epsilon$,

$$
E_{ii}=\frac18\sum_{\epsilon}\epsilon_i D_\epsilon .
$$

Each off-target diagonal sum cancels by flipping that sign and a third
sign. Right multiplication by signed permutations then gives every matrix
unit up to sign. Thus the group span is $M_4(\mathbb R)$, also over the
rationals with the corresponding field. Any invariant subspace containing
a nonzero vector contains all coordinate vectors by these units. This
proves irreducibility directly.

Charge each head one **fixed** synthesis column $u_i$ and a free row
$w_i^\top$. After subtracting any fixed skip, the trainable residual is
$R=\sum_{i=1}^m u_i w_i^\top$. Write $U=\operatorname{span}\{u_i\}$
and $d=\dim U$. The available maps are exactly
$\mathcal A_U=\{R:\operatorname{im}R\subseteq U\}$, by expressing each
column independently. This $4d$-dimensional right ideal is closed under

products and invariant under right multiplication by $G$. For $d<4$
it is a proper subalgebra. Even adjoining scalar identity yields dimension
$4d+1<16$ since $I\notin\mathcal A_U$. This last observation concerns
algebra generation only. A freely trainable identity could fit the
single target $I$ below and is excluded from its error bound.

Hence $m^*=4$ is necessary and sufficient **with a spanning design**,
for example the first four columns are the coordinate basis and excess
heads can be disabled. Repeating a column can fail at four. Permitting
arbitrary left group actions also changes the theorem. The orbit of one
coordinate contains all four directions up to sign, so sums of left
translates can escape the ideal. For an irreducible target with full

matrix span in dimension $n$ and at most $p$ fixed synthesis columns per
head, the same range argument gives $m\ge\lceil n/p\rceil$ with equality
attainable by covering a basis.

For any $Q\in G$, orthogonal projection $P_U$ gives the sharp bound

$$
\|Q-R\|_F^2=\|(I-P_U)Q\|_F^2+\|P_U Q-R\|_F^2
\ge 4-d.
$$

The first term is the trace of $I-P_U$, and $R=P_UQ$ attains equality.
For $m=d$ orthonormal columns, zero initialization, $x=0$ and row loss
$\frac12\|Q-R\|_F^2$, each row error relative to $u_i^\top Q$ obeys the
unit-curvature recurrence. Its initial squared norm is one. Consequently
the **exact** remaining error is $4-m+m p^2$, with $p=p_c$ or $p_d$.

At the two-step witness a gate $\|Q-R\|_F^2\le1/4$ admits four refreshed
heads at $1/4$, rejects four late shared heads at $49/16$ and rejects
two refreshed heads at $17/8$. Infinite training cannot remove a missing
direction. The threshold follows from the allowed synthesis maps and
their dimension. Noncommutativity alone supplies no such head count.

**NO_FORCED_LINK.** This finite subgroup and fixed-column readout do not
predict learned head ranks, task accuracies, or a universal threshold in
a continuous symmetry model. The quoted two-head and four-head outcomes
($1455/100$ percent and $100$ percent) are unverified motivations only.

## 4. A falsifiable hardware prototype

**NO_FORCED_LINK: proposed experiment only.** No device or learned
model was run. All dimensions, allocations, hyperparameters and acceptance
thresholds in this section are design choices. The finite proofs establish
neither a hardware fit nor a language-model advantage.

### 4.1 One event through the stack

1. Validate the opcode and integer operands against the authorized stream.
   Read the protected page into private storage, perform the command and
   stage its answer. An invalid operand, double fault, contradiction or
   failed publication check aborts the provisional transaction. Undo in
   reverse order and discard the proposed recurrent state. Advance the

   committed clock only on acceptance. Give exact queries their own
   integer result port, alongside a separate learned prediction.

2. Use a 4,096-symbol tied embedding $E$ of width 256. Feed the current
   token plus a bias-free projection of the 16 little-endian bytes of
   the **previous committed** row response, centered by $(b-128)/128$.
   Use a zero feature on no response. Withhold the target answer in
   teacher-forced prefixes until scored. For current single-key reads a

   separate post-command exact port can answer immediately. Step through
   a walk one edge at a time.

3. Use six causal blocks. Within each block, for input $v_t$ compute
   $h_t=h_{t-1}/2+\tanh(W_1 N_1(v_t))/2$,
   $w_t=v_t+W_2h_t$ and
   $v'_t=w_t+W_4\operatorname{SiLU}(W_3N_2(w_t))$.
   $N$ denotes RMS normalization with learned gain, no offset and
   denominator $\sqrt{\operatorname{mean}(v^2)+2^{-16}}$.
   Reset states at stream boundaries. The first two matrices are square,

   the last two expand to 512 then return. Use no biases. Apply one final
   normalization to get $v$. Use a causal scan with no quadratic cache.

4. Tap detached $v$ into 128 ordered pairs. First exercise a known
   transport $y_t=Mv_t+\eta_t$ pairwise as in §2.5. For the white
   calibration replace the tap by independent unit signs and generate
   each noise coordinate by adding two other independent signs. For a
   separate stress arm pass activations through the same two factors,
   rounding after each to the nearest multiple of $1/32$ with ties to

   even and clamping to $[-4,127/32]$. Measure the aggregate residual
   against the unrounded path. Fit second moments only on calibration
   data. Correlation and clipping can invalidate the white optimum.

5. The direct reconstruction probe is $Dy_t$. The recurrent observer
   uses zero initial buffers and the parallel updates
   $b^+=b/2+y_t,\ o^+=o/2+(5/2)Db$. This convention incurs one event of
   latency. The recurrent guard is exactly §2.3 on the buffer pair,
   treating the detached tap as an external input. Use the menu
   $\lambda\in\{0,1,2,3\}$ plus the two-step polynomial, retaining only

   candidates with a strict defect and improved calibration MSE.
   Select the lowest summed squared error over the common calibration
   examples, breaking ties by the listed order. Freeze the choice before
   testing. Use one shared pair filter for all 128 taps.
   For stored coefficients, round to a specified grid (first trial
   $2^{-16}$), recertify the actual dyadics and log any arithmetic

   residual separately. Fail closed to a zero observer if none passes.
   Direct probe SNR and downstream sequence quality are separate metrics.

6. Group $o^+$ into 64 four-vectors. Send
   $v+X_{\rm old}o^++gR o^+$ through $E^\top$ with the corresponding
   column convention $E\in\mathbb R^{256\times4096}$.
   Both banks are block diagonal with 64 blocks of size four. Head $i$
   supplies row $i$ in every new block, with fixed coordinate column
   $e_i$. Use a hard branch at $g=0$ that skips the new contribution

   entirely. The new bank takes old features and has no return edge to
   old activations. Prevent gradients through the old features from the
   new loss. Disallow any new control of graph writes. During closed
   calibration a new-only failure discards the expansion and continues
   the matched old trajectory. The old stream never waits for new votes.

For fixed exogenous events the inference dependencies run from the
integer stream to the six blocks to the observer and readout. A direct
boundedness check is available even without a joint strict contraction.
If the initial hidden coordinates have modulus at most one, the convex
recurrence preserves this bound. Finite weights, finite input tables
and the bounded normalized coordinates then bound each residual output

by induction over six blocks. Bounded additive error and a uniform
observer margin bound the buffers by §2.3. This does not give a global
contraction of a differentiable network or cover unbounded training
weights. Autoregressive feedback changes the event stream and can
change decisions. For rollback of external continuous state, keep a
pre-event snapshot or recompute from a checkpoint. The 160-bit word

covers only the graph write.

### 4.2 Capacity and memory ledger

| Trainable tensor family | Scalar count |
|---|---:|
| Tied embedding and row projection | $4096\cdot256+16\cdot256=1,052,672$ |
| Six blocks including gains | $6(2\cdot256^2+2\cdot256\cdot512+2\cdot256)=2,362,368$ |
| Final gain | $256$ |
| Old bank | $64\cdot4^2=1,024$ |
| New bank, four heads | $64\cdot4^2=1,024$ |

Total **3,416,320 before birth and 3,417,344 after**. Two heads add
512. Reserve all four slots for shape-matched controls. The graph,
known transports, latch and synthesis frame have no learned parameters.

Use microbatch four, unroll 512, accumulate eight microbatches and
truncate backpropagation at chunk boundaries. Detach carried states.
Use one resident model. Serialize all controls and evaluation copies,
offloading inactive checkpoints and golden traces to host storage. One MiB means $2^{20}$
bytes. Preallocate to the following ceilings and stop on any overrun.

| Device allocation | Planned MiB | Accounting rule |
|---|---:|---|
| Weights, optimizer and temporary copies | 128 | Two-byte weights, four-byte gradients, master weights and two moments cost 18 bytes/parameter or 61,512,192 bytes. Charge an old-bank anchor and copies to the balance. |
| Activations and backward | 2,048 | One $4\times512\times256$ FP32 tensor costs 2 MiB. Allow 128 such equivalents per block and 256 elsewhere. Count a double-width tensor twice. Checkpoint block inputs and recompute internals. |
| Logits and losses | 256 | Eight FP32 tensors of $4\times512\times4096$ entries at 32 MiB each. Use streamed cross-entropy. |
| Graph, staging, state snapshots and data | 128 | Four streams, 65,536 keys each. Two page images cost 10 MiB. Depth 512 per stream costs 40,960 log bytes. Store at most one pre-chunk neural snapshot plus a working copy and replay the accepted prefix on abort. |
| Operator workspace | 512 | Bound scan, reduction, temporary kernel buffers and optimizer scratch. |
| Runtime and fragmentation reserve | 1,536 | Include context and any allocations outside the tensor pool. |

Total planned **4,608 MiB** on an 8 GiB target. The strict kill limit
is **6,144 MiB**. Record synchronized allocated, reserved and whole-process
peak bytes across warm-up, birth, backward, optimizer step, rollback and
evaluation. Do not sum overlapping allocator counters. Fail the fit claim
if peak accounting is unavailable, an allocation fails, any pool overruns

or total usage reaches the limit. No throughput estimate follows from
this ledger.

### 4.3 Training and matched ablations

**Data.** Use independent train, calibration and test streams with seeds
$100s+1,100s+2,100s+3$ for $s=1,2,3$. Use separate streams for the two tasks.
In a symbolic stream initialize a cycle on $2^{12}$ keys with independent
binary labels. Serialize every initial write in key order for both
readers before scoring and charge that prefix to the token budget.

Initialize once per stream. Process the prefix without parameter updates, carrying its
state without a gradient across chunks. Count optimizer steps only
on batches with scored answers. Normalize each loss by its answer
count. Keep inactive stream checkpoints on the host.
Use a uniform draw from eight opcodes with three slots
for label replacement, two for key queries, one for a masked walk, one

for a speculative write with fair commit bit and one for an idle event.
Assign those slots in the stated order. Sample keys uniformly and
replacement bits independently and fairly. Expand a walk into 16
consecutive hops with independent mask bits and score its final parity. Serialize each
hop with the walk opcode, current key and mask bit. The successor
is the next key on the fixed cycle. Use opcode tokens

0 through 7, a separate typed 12-bit key field and payload bits on
the integer port. Include the command's proposed label and commit
bit as the low two bits of a speculative argument. No command
depends on the hidden target. For the learned predictor serialize each opcode,
key and argument as three vocabulary indices in that order, with dummy
zeros on absent fields and commands taking effect at the third token.

Use 512-token chunks in this serialized arm and pad before a command
that would straddle a chunk. Mask padding from state updates and loss. A query argument contains no target bit. A veto
returns only a rejection code and restores the pre-command snapshot.
During a walk, hold intermediate query results private. Score answer
tokens 0 or 1 after the command, outside the prefix presented to that

prediction. Keep exact-port scoring separate. Add held-out retention
runs with gaps of 0, 512 and 65,536 idle events and a full-cycle query.
Use a second stream of products of the signed permutations in §3,
starting at identity, sampling group elements uniformly by index
and left multiplying each new factor. Probe the running product on

a uniform signed basis vector every 16 factors without resetting it. Order matrices
lexicographically by their row-major entries, encode factors by indices
0 through 191 and probe directions by 192 through 199. Score eight
direction labels in the same 4,096-way vocabulary. Order inputs
as $+e_1,-e_1,\ldots,+e_4,-e_4$. Assign the labels
0 through 7 in probe order. Use the argmax over the entire vocabulary

with lowest index winning ties. Alternate tasks by optimizer step. Fix all generated
streams once for the comparisons.

**Base and growth.** Initialize dense weights with independent signed
$1/\sqrt{\text{fan-in}}$ entries, gains one and banks zero. Use bfloat16 for the dense weights with FP32
accumulation. Keep the small certified observer and calibration arithmetic
separate from these weights. Train the trunk and old bank on teacher-forced answer cross-entropy with AdamW,

moments $9/10,999/1000$, numerical offset $10^{-8}$, weight decay
$1/100$ on dense matrices only and gradient norm clip one. Use a
2,048-update cosine plan with peak $1/2048$ and no warm-up, sampling
$c_j=(1+\cos(\pi j/2048))/2$ at $j=0,\ldots,2047$. Save the
state after 1,792 updates. Use the same checkpoint and precomputed
draws in every birth arm.

* First run a separate two-step quadratic calibration at fixed trunk
  and closed latch. Center each old bank at its saved anchor. Use §3's
  rates, curvatures and detached gain per entry, with $x$ the old
  displacement and $y$ the new row minus a fixed target row of the
  unsigned three-cycle $(123)$ fixing axis four. The old elastic
  contribution is $7/20$ and the new one zero. Run the exact shared

  two-step cosine control, matched old-rate control, frozen old control,
  refreshed control, repeated-column control and $m=0,2,3,4$.
  Use repeated columns $(e_1,e_2,e_3,e_3)$ only for a projection
  diagnostic. Give the two duplicates half of the third target row
  each and update their independent row errors with unit curvature.
  This avoids assuming that a joint loss on duplicate columns has

  identity Hessian. Score full residual error per block including
  absent rows. Also run the nonzero $(1,1)$ displacement test on a scratch copy. Use no
  adaptive optimizer in this calibration.

* Restore the checkpoint for the sequence experiment. Run the same
  calibration for the relevant arm, preserving the old optimizer
  moments. Only after the closed-latch checks, evaluate the proposed
  readout with $g=1$ on a separate copy. For 256 further steps compare
  a shared continuation of the original cosine with refreshed new
  rate $1/2048$ and old rate $1/4096$, a frozen old branch and a control

  changing only the new rate. In the latter, keep the shared old
  cosine and use the refreshed new peak. In the frozen arm give new
  rows the same refreshed peak. Use the old-only logits for the old
  objective, including the old bank penalty
  $(7/40)\|X_{\rm old}-X_{\rm anchor}\|_F^2$.
  Optimize the new rows on the combined logits with all old operands

  detached, fresh moments and no decay. Keep clipping and optimizer
  state separate. This nonlinear experiment is **NO_FORCED_LINK**.
  The scalar quadratic rate window is no certificate for AdamW.

**Paired controls.** Also compare a trunk with zeroed graph features,
a same-capacity direct table with identical authorization and no fault
correction, an entropy-matched 4,096-bit
label array on the fixed cycle, and a deliberately undersized version
keeping only the first 2,048 fixed keys. Specify the latter's missing
answers as zeros. For the cut test clear all other state and supply

no prefix, timestamps, logs or hidden activations to either array. Score the learned
predictor and the exact service separately. Supply identical command tokens,
training tokens, integer permissions, fault positions, optimizer budgets
and random draws, varying only the tested mechanism. Compare direct
identity, inverse, reversed order, ridge, polynomial and zero readers on

the same measurements. Run unsafe filters only as isolated diagnostics.
Keep tensor shapes and dummy compute fixed for quality comparisons.
Separately report actual bytes, update counts and latency with dummy
work removed.

### 4.4 Predeclared rejection rules

* Require zero incorrect accepted integer answers, zero missed double
  rejections, zero dirty scratch or undo mismatches and zero differences
  from a golden old trace at closed birth. Exercise both commit and veto,
  including the last staged write, and all single and double positions.
  Report erasures separately. A single violation stops the relevant arm.

* Recheck all strict minors on the stored linear maps. Reject nonfinite
  values, nonpositive required minors, a failed replay or observed
  saturation in the nominally unclipped branch. Require the exact
  two-step calibration gate of §3 on each block of the proposed
  full-rank refreshed arm only. Continue shared-tail and missing-head
  controls in isolated diagnostic copies even when they miss this gate.

  For the empirical medium require
  lower held-out summed squared error than identity on the same taps for
  every seed. Reject a zero denominator as evidence for a strict gain.

* Score at least 4,096 held-out answers per task per seed. Promote a
  learned expansion only if its number correct on group probes strictly
  exceeds both the matched shared-tail and two-head arms for each seed,
  while its symbolic learned count never drops below the matched old
  reference. Require all resource and safety gates as well. Publish all

  seed counts, closed/open results, erasures, bytes and timings including
  failed controls. These proposed decisions carry no statistical
  significance claim or measured result.

## 5. Reproduction and limits

The companion [exact checks](verify_egha_theory.py) use only integers and
rational arithmetic. They exercise finite witnesses, including a 64-outcome
white ensemble, and negative controls. The proofs carry the quantifiers
over horizons and dimensions. The [why-peel audit](RECURSIVE_WHY_PEEL_EGHA.md)
lists assumptions that can reverse each conclusion. No empirical head

accuracy, throughput, memory peak or learned-model result is inferred
from these calculations. **NO_FORCED_LINK**.

The [independent audit](EGHA_POST_TRANSFORMER_AUDIT.md) uses a
[second implementation](verify_egha_theory_independent.py).
The [receipt](EGHA_THEORY_RECEIPT.md) records the reproducibility checks.
The manifest covers both implementations, both reviews, this paper
and the receipt. It excludes itself.
