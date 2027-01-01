# Adversarial audit of the rotation and equilibrium adapter

**Scope.** The three results in [the theory](ENUMINOUS_MODEL_FINETUNE_THEORY.md) survive with their stated restrictions. The exact claims concern a skew chart, a specified update map and a finite audit. Generalization, device precision, memory peaks and energy require measurements. Only the exact CPU toy trainer was run. No device training, proof build or source experiment replay was used for this review.

[Independent verifier](verify_enuminous_finetune_independent.py) | [Source descriptions](ENUMINOUS_OPERATOR_EXCAVATION.md) | [Reference implementation](enuminous_finetune_spec.py)

## 1. Attribution review

I read each cited span against the local source and checked the quoted fragments in context. The ledger covers 50 ranges in 23 files. The verifier binds the path, range and selected line bytes to one digest per tree. Numbering starts at one and includes both endpoints. Each path in a table is relative to the heading above it. Source identity and correct interpretation are separate checks.

### Portal | `refs/portal_enuminous/clones/` | 28 ranges

| Source | What survives inspection |
|---|---|
| `RSI/rsi/core.py:121-145,148-169` | Both denominators count all cases. Five coordinates give 108 policies. A mutation changes one coordinate. |
| `RSI/rsi/experiment.py:60-98,131-160,168-175,190-199` | Strict development ascent against an incumbent. The alternative starts empty and matches proposal count. Held-out rules compare to the initial policy. The source disclaims weight updates and independent replication. |
| `Rotation/rotation/lab.py:59-75,78-100,124-143` | Active trigonometric rotation, a sampling guard and a scalar collision. The positive sine example turns opposite to the displayed Cayley example. Both preserve length. |
| `EFMW/coordination/Core.lean:5-17,19-35` | Quarter turn, affine residual, wrong center, correction and equal observations. The name of the affine function imposes no bound on its multiplier. |
| `EFMW/coordination/COORD-001.md:15-23,9` and `Emergentology/Emergentology/Core.lean:11-23` | Candidate bridges and persistence from an assumed fixed point. Attraction requires an extra argument. |
| `EFMW/scripts/check_review.py:13-45` and `EFMW/coverage.json:7-13,39-56` | Snapshot and coverage checks can disappear under optimization. The four counts sum to 102. The metric statement has flat scope. |
| `Monolithic-102-Zoo-Lean4-review-tag/analysis/CatalogueAnalysis.lean:22-76,79-85,446-453,473-495` | Indefinite flat metric, equivalent residuals, squared phase modulus and directional growth. Neither a positive metric nor a maximum rate follows. |
| `EFMW-FULL/src/EFMW/simulator.py:7-22` | With common degradation and external drive, including the same noise, subtracting feedback gives a multiplier between 37/100 and 47/100. Changing the drive adds a forcing term. |
| `EFMW-FULL/src/EFMW/monitors.py:4-26` and `EFMW-FULL/src/EFMW/metrics.py:2-4` | Both smoothing loops start at index one from zero. Different weights prevent an equal-decay comparison. The threshold uses strict exceedance and the missing lead is a sentinel. |
| `Monolithic-Zoo-Lean4/Core.lean:11-30,94-118` | Four supplied flags, an existential veto and an odd linear numerator. The flags do not establish provenance by themselves. |
| `EFMW_Post156_Zoo_Audit/research_engine/kernels.py:103-140,148-181` | Penalty is ablated minus full. Placebo, disjoint IDs, conflicting duplicates, identical copies and vetoes have distinct branches. Reindexing valid groups differs from shuffling targets. |

### Pilot | `refs/enuminous_model_pilot/` | 16 ranges

| Source | What survives inspection |
|---|---|
| `blueprint_a2/pilot_a2_stage1_v1_1.py:170-185,199-216,455-498,234-235` | One zero factor kills one initial gradient. The other depends on the sample. Two equal proposal budgets precede the temperature refits. |
| `blueprint_e/lora_e.py:15-30,60-101` | Frozen base plus scaled update. Orthogonalization uses flattened specialist deltas and a Gram tolerance. This gives no activation isometry. |
| `blueprint_c/pilot_c_stage1_v1_1.py:190-231` and `blueprint_c/stage1_runtime_v1_1.py:202-229` | One pair rotation, unit signs and six butterfly stages preserve squared norm after division by eight under exact assumptions. Joint rotation cancels in a linear inner product. The gated nonlinearity probe checks failure of commutation. |
| `extra_refs/fieldcore/src/modal_field_core.py:389-410,422-438` | Deviation is the square root of a clamped quadratic. The reference can move and the exploration map can change. The rollout gives no uniform contraction bound. |
| `pilot_stage1_v1_1.py:141-163,235-258,261-292` | Trailing similarity, paired controls, a finite prefix probe and common bootstrap draws. Study gains use the worse comparator. One prefix probe cannot prove causality for all inputs. |
| `zoo_replay_v1_1.py:46-78,79-105` | Synthetic alias, duplicate and negative fixtures are separated from measured replay and resource checks. |
| `operators.txt:1` | A summary. The damped scalar iteration has derivative one at zero with zero previous state, even after three steps. For equal decay, an initial unsigned bound on the signed magnitude propagates by the triangle inequality. |

### Prior mathematics | `refs/depth_deconv_fmm/` | 6 ranges

`HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md:15-39,41-60,77-85` uses all incoming edges, both discounted Stein equations with a common uniform cap and an adjacent-pair counterexample. The two-dimensional shear can be transposed without changing its Euclidean norm. `HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md:132-160,164-175,213-217` distinguishes conditional risk from worst gain and tests the implemented output including cross terms. The local upstream manifest passed all six entries. These statements concern the specified maps. They give no training result.

The chart, adjoint, ridge certificate and within-stratum label contrast belong to Stage B. None of the quoted operations supplies those theorems by attribution.

## 2. Cayley law and implementation risks

**Pole and chart.** For rational $A^T=-A$ and $c\in\mathbb Q$,
$$
v^T(I+cA)v=\|v\|^2,\qquad
\|(I+cA)v\|^2=\|v\|^2+c^2\|Av\|^2.
$$
The first identity follows because the scalar $v^TAv$ equals its negative. No nonzero real vector can be in the kernel. In particular $-1$ cannot be an eigenvalue of $A$. Elimination gives a rational inverse $S_c$ and the second identity bounds its norm by one. The numerator and denominator of $R=(I-A)S_1$ are commuting transposes with equal determinant. Hence $R^TR=I$ and $\det R=1$. The excluded eigenvalue on the **output** side follows separately from $I+R=2S_1$.

**Wake-up.** $R(0)=I$ and $R(tH)=I-2tH+t^2H^2(I+R(tH))$. A linear readout sees zero shock at birth. A nonzero tangent can still disappear under the readout or in the batch. On $e_1$ with the quarter turn $J$, adjoints $e_2$ and $e_1$ give derivatives $-2$ and zero respectively. With $V^TV=I$, a perturbation $D$ of $U$ is invisible exactly when $D=VK$ for symmetric $K$. Indeed $DV^T=VD^T$ gives $D=V(D^TV)$, then symmetry. Starting both factors at zero loses even the first variation. The equilibrium has the same birth tangent but can shrink lengths away from birth.

**Woodbury check.** Write $X=[U,V]$ and $Y=[V,-U]$. A null vector $w$ of $B=I_{2r}+cY^TX$ obeys $(I+cA)Xw=0$, so $Xw=0$ and $w=0$. Multiplication gives $S_c=I-cXB^{-1}Y^T$. No rank assumption on $X$ is necessary. Form the four $r$ by $r$ products and factor the small system once per parameter value and scale. Setup costs $O(dr^2+r^3)$ field operations, a subsequent vector costs $O(dr+r^2)$, and working storage is $O(dr+r^2)$ excluding batches. Transposed solves reuse the factors. Materializing the large inverse or an explicit Jacobian would invalidate this budget. The dense determinant oracle in the independent script is intentionally confined to small cases.

**Numerical trap.** For a single column $U=t e_1,V=e_1,c=1$, $A=0$ while
$$
B=\begin{pmatrix}1+t&1\\-t^2&1-t\end{pmatrix},\qquad
B^{-1}=\begin{pmatrix}1-t&-1\\t^2&1+t\end{pmatrix}.
$$
Both spectral norms are at least $t^2$, so conditioning can deteriorate as $t^4$ even for an identity action. The exact test includes $t=256$. Check the original equation residual after applying the small solve. If $b-(I+cA)\widehat p=u$, the forward error is at most $\|u\|$ in exact arithmetic. A numerical residual also needs an allowance for its own evaluation error.

The trained factors have an additional safeguard. The data gradient has Frobenius norm at most 16. Each exact step halves the old parameter and adds a term of norm at most $1/32$, so the ball of radius $1/16$ is invariant. This places squared norm below the deployment stop of $1/250$. Since $XX^T=YY^T=UU^T+VV^T$, both squared operator norms are at most $257/256$. Substitution into $B$ and $B^{-1}=I-cY^TS_c X$ bounds the condition number by $(1+|c|257/256)^2$. The large parallel example is outside this invariant ball.

**Composition.** The ordered difference formula follows by swapping one factor at a time. The inverse identity gives $\|R-I\|=2\|A\|/\sqrt{1+\|A\|^2}$ by maximizing on a unit vector, and the cap of two follows by triangle inequality. Alternating $E_{12}$ and $E_{21}$ yields rank-one products of norm one. Adding one third of each base attains error $(4/3)^L-1$ at every depth. Two quarter turns on identity bases attain rotation error two. The verifier also inserts the stated $R$ between mutually inverse shears with entries $n,-n$. The upper right entry becomes $4(1+n^2)/5$. Rotation can destroy cancellation. The separate $NR$ example has characteristic polynomial negative at $-1$ and positive at $-3$, proving a real unstable mode. A norm guarantee on one factor cannot replace the full product test.

## 3. Stability and the training objective

**Metric and threshold.** With a fixed affine update, both errors and successive residuals propagate by the same matrix. Without a fixed center the tracking error also sees the center displacement. Even $F_k(x)=2^k e_1$ has Lipschitz constant zero and growing tracking error. A common metric and uniform factor are sufficient for switching. Two nilpotent matrices $2E_{12},2E_{21}$ have individual strict certificates, yet their product gives gain four on $e_1$.

For $N$ in the theory the Euclidean link threshold is $3/4$, since the determinant of the unit defect is $9/16-S^2$. A link of four gives squared gain $65/4$ on $e_2$, yet $N^k e_2=2^{-k}(8k,1)^T$. In $P=\operatorname{diag}(1,64)$ the determinant of $tP-N^TPN$ is $64t^2-48t+4$. The larger root $(3+\sqrt 5)/8$ is the minimum feasible squared factor. The leading minor is positive there. Exact rational tests reject $13/20$ and accept $2/3$, so $3/4$ has slack. The same $P$ gives squared gain $1033/100$ on $e_1$ under $R/2$. In the identity metric $R/2$ gives exact squared residual $(13/20)4^{-k}$ from $e_1$ with zero forcing, while the rank-one update gives squared state $(9/4)^k$. The step $2/3$ for $H=\operatorname{diag}(1,3)$ preserves the second mode in magnitude. Strictness at the boundary matters.

**Independent curvature bound.** Use the trainer's unit norm bounds on features, targets and readout, a frozen orthonormal $V$, a fixed sample and $\|D\|_F=1$. Write $H=DV^T-VD^T$. Then $\|H\|_F\le2$. For a unit maximizing vector $u$ with $Hu\ne0$, the vector $v=Hu/\|Hu\|$ is unit and orthogonal to $u$. Skew symmetry gives $|u^THv|=\|Hu\|$. Extend $u,v$ to an orthonormal basis to get $\|H\|_F^2\ge2\|H\|_2^2$. The zero case is immediate. This improves the constants without changing the step.

From $z=(I+2S_3)h/3$ obtain $\|z'\|^2\le8$ and $\|z''\|\le24$ using $z'=-2S_3HS_3h$ and $z''=12S_3HS_3HS_3h$. Since $\|Wz-y\|\le2$, the squared error has second derivative in $[-96,112]$. Adding $128\|U\|_F^2$ gives
$$
160I\preceq\nabla^2 J\preceq368I,\qquad
\sup_U\|I-\nabla^2J/512\|\le11/16.
$$
Integration along segments proves the global update bound. This implies the more conservative $7/8$ bound. Neither constant is claimed optimal. For $U=t e_2,V=h=e_1,W=I,y=e_2$ direct solution gives unregularized loss $(2+4t+10t^2)/(1+9t^2)$. Its slope and curvature at zero are $4,-16$. Removing the ridge can therefore make the update locally expansive. The independent test differentiates $(I+3tJ)z=(I+tJ)h$ twice and compares both derivatives of the loss to the scalar quotient at 17 rational points.

**Inverse risk.** With centered uncorrelated noise and unit signal variance, gain $g$ has risk $(g/2-1)^2+g^2v$. At $v=1/12$, gains one and two tie. The strict inequality and the gain cap are separate. An orthogonal output change cannot reduce the norm of an inverse.

## 4. Scope of the shortcut gate

The balanced two-row example is a separate fixed-center map. Its readout exceeds the training norm budget. The checker recomputes each state residual and the full Gram defect, then enumerates all label permutations including identity. Each mutation below preserves both observed row losses at one, beating the frozen loss of nine.

| Change | Gram defect | Mean squared residual | Permutation gap |
|---|---:|---:|---:|
| None | 0 | 0 | 4 |
| Add $a e_3 e_1^T$ to the map | $a^4+2a^2$ | 0 | 4 |
| Add $a x_1e_3$ to the state alone | 0 | $a^2/4$ | 4 |
| Replace columns by $[e_3,e_2,-e_1]$ | 0 | 0 | 0 |

The first mutation adds two off-diagonal Gram entries $a$ and one diagonal change $a^2$. The second leaves a residual of $-a x_1e_3/2$. Arbitrarily small nonzero rational $a$ defeats any positive tolerance on its corresponding check. The last row lies inside the Cayley chart and defeats a non-strict contrast test. Every extra condition is necessary for this witness family.

For balanced signs $G=2\operatorname{mean}(sy)$. At loss one this equals $\operatorname{mean}(s^2)$, so the strict gap alone excludes exactly the all-zero prediction on that tie. The gap generally measures twice the pooled within-stratum covariance. Two constant strata with score-label pairs $(2,1)$ and $(-2,-1)$ have matched gap zero but pooled unmatched gap four. Two equally sized balanced strata with scores $2y$ and $-y$ give gaps four and minus two, yet the aggregate passes at one. Vetoes operate at the declared study level. Finally the orthogonal proxy in the theory passes on $(y,y,0)$ and changes from loss one to nine when the second coordinate flips. Even exact checks cannot distinguish worlds that agree on the observed rows.

**Trainer feedback cross-check.** The second construction uses the actual equation $(2I-M)z=h$. With $b=509/33920$ the readout numerator $(-64,-1027,0)$ annihilates $(1027,-64,0)$ and gives $16288$ on $(259,-32,0)$. After normalization the two scores at positive sign are zero and $2b$. At both signs the loss is $b^2=259081/1150566400$. An added map entry in position $(3,1)$ makes the third coordinate of the solution equal its first coordinate, leaving the readout unchanged. A state-only shift by one in magnitude leaves squared residual $1/4$. The independent verifier solves each of these systems by column replacement. Only the two legitimate parameter choices are claimed to lie in the bounded chart. No optimization trajectory is inferred.

## 5. Execution plan and independent checks

The two-step CPU example reverses the signed target of the curvature example. For $U=t e_2$ its data loss is $(2-4t+10t^2)/(1+9t^2)$. Starting at zero the first step gives $1/128$. The scalar derivative gives the same second-step data loss as the full adjoint implementation, exactly $54710295313039582778/28040436232635053569$. This verifies an update on one toy dataset. Only a held-out evaluation can address the proposed task.

| Item | Independent calculation |
|---|---:|
| Frozen scalars including a single tied embedding | $8(4·512^2+2·2048·512+2·512)+257·512=25,305,600$ |
| Chart parameters and effective directions | $512·8=4,096$ and $4,096-36=4,060$ |
| Additive control parameters | $2·512·4=4,096$ |
| Small solve dimension | $2·8=16$ |
| Frozen storage with staging copy | $6·25,305,600=151,833,600$ bytes |
| Other allocations | $4,416·2^{20}$ bytes |
| Total plan | $4,782,345,216$ bytes |
| Headroom under $13/2$ GiB | $2,196,976,640$ bytes |

The device budget assumes frozen extraction with one window at a time, host feature storage and serial arms. The training cache alone uses $256·256·512·4=2^{27}$ host bytes. Count the diagnostic Gram product separately from the thin action. Dense exact definiteness checks in the tiny reference trainer would cost cubic work if carried into the device path. Scaling the readout by its Frobenius norm when needed bounds its spectral norm directly. Equal parameter counts do not equalize hypotheses or optimization geometry.

The power hook integrates adjacent milliwatt readings times elapsed nanoseconds, divided by $2·10^{12}$ for trapezoidal joules. Time gaps above 250 milliseconds break the log. Sampling can miss spikes, so measured allocator peaks and hard stops remain necessary. The device run, checkpoint licensing, provenance and energy measurements remain prospective. Close decisions at a margin of $1/10^8$ require accumulating from stored scores without first rounding two near-unit losses to binary32. Even exact sums on stored values leave forward numerical error.

The independent checker imports only standard library modules. It uses a determinant expansion with column replacement as the dense oracle, triangular elimination with back substitution on the reduced problem, differentiated implicit equations for curvature and direct permutation enumeration for small groups. It imports neither companion script and executes no reference-tree code. Wrong inverse and rotation signs, a pole outside the skew class, a linearized rotation, a singular metric, excessive rates, metric swaps, displaced states, inflated maps and a zero gap are all tested. Failure checks remain active under optimization.

Each available reference tree is checked against its own citation digest. A missing tree produces an explicit skip while the algebra still runs. In isolated copies, editing one cited line per tree caused a rejection in each case with optimization enabled. The copy with no source trees ran all numerical checks and reported three skips.

## 6. Reproducibility record

Each executable was run from the project directory with `-I -B`, `-I -O -B` and `-I -B -W error`. For each file the three complete stdout streams agreed byte for byte. Each invocation returned zero with 0 B stderr. PYCACHE=0 throughout. Syntax inspection found zero bare assertions and zero floating or complex literals in the three programs.

| File | What the runs exercised |
|---|---|
| `verify_enuminous_finetune.py` | Primary theorem checks, the reference trainer, controls and mock telemetry |
| `verify_enuminous_finetune_independent.py` | Independent arithmetic, negative cases, matched label enumeration and all 50 source ranges |
| `enuminous_finetune_spec.py` | Two rational toy steps, exact audit outputs and the allocation plan |

Parity is per executable. The independent verifier also passed all three modes as a lone file without references. Its stdout was 555 bytes with all trees present and 529 bytes with all absent. To check the frozen deliverables after assembly, run `sha256sum -c SHA256SUMS.txt` in the project directory. The external source slices have separate fingerprints in the independent verifier.
