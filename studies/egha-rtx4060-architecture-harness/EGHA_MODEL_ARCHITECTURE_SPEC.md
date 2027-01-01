# Equilibrium, graph and observer model

**NO_FORCED_LINK.** The proofs concern exact operators and an explicit storage contract. The CPU tests check rational instances, fault handling, and allocation arithmetic. No accelerator run, measured memory fit, learned recall, language perplexity, power or throughput result enters these claims.

The [module](egha_hybrid_model.py) realizes a streaming architecture and a synthetic training experiment. The two output ports have different authority. A validated integer read supplies facts. The classifier scores a transformation of a previously committed fact in a noisy temporal context. A classifier error cannot change a binding or authorize a command.

## 1. Event and layer stack

Use column notation. The numerical implementation batches transposed rows. One owner serializes each table. An authorized event supplies a token and at most one row command. The clock, addresses, acceptance decision and opcode are exogenous.

1. Stage the requested read or reversible write in the private graph. Keep a read answer private. The transition takes the **previous** committed reply, the saved continuous state and the token. Its arguments must be immutable during the transition. On an exception or late veto, pop a staged write and discard the proposed prediction, state and reply.

Only acceptance retires the log, publishes both outputs and advances the clock. A double-bit transfer veto occurs before any transition. No crash consistency or concurrent access is assumed.

2. Embed the byte token with a $256\times256$ table. For a previous class $j<16$, tile its 16-way one-hot vector 16 times to form $f_t$. Use zero for no reply or an out-of-alphabet payload. Full rows stay available on the exact port. This wire adds **0 B of core parameters**. Reset the stream to zero, then form $s_t=(s_{t-1}+E[token_t]+f_t)/2$. Only $s_t$ persists as neural state across events.

The batch runner materializes bounded chunks of these same response features.

3. Pass $s_t$ through 12 separate width-256 blocks. Each has bias $b$ and two $256\times8$ factors $U,V$. Form $v=\operatorname{clip}(input+b,-4,4)$ and $x_0=v$. Every block uses its own rotation $Q$. Hold $v$ fixed for $K$ ticks. Train at $K=1$ and evaluate at $K=1,2,3$. Only the last block has a new lane after expansion, initially $n_0=0$.

$$

 x_{i+1}=(Qx_i+v)/2,\qquad

 n_{i+1}=n_i/2+\operatorname{diag}(\theta)\operatorname{stopgrad}(x_i).

$$

   Feed $x_K$ to the next block. Both updates read the pre-tick state. Four disjoint 64-coordinate slices define four heads per bank. The new lane never feeds a subsequent old block. The old-from-new block of the tick is structurally absent, $W_o[old,new]=0$. Incoming coefficients start at $1/8$. Require $\|\theta\|_\infty\le3/8$.

4. Apply the ordered medium and recovery of Section 3 to consecutive pairs of the last $x_K$. Write $z=(x_K+Dy)/2$. The old logits are $\ell_o=C_o(g\odot z)$, with gain $g$ initially one and a bias-free $16\times256$ readout $C_o$. Add a private bank with zero readout $C_n$ and gain $\theta$ in the final tick. Its proposal is $\operatorname{stopgrad}(\ell_o)+C_n n_K$. A closed public latch returns $\ell_o$ directly.

Open only after the checked birth update. The logits have no path to the integer port.

5. A streaming call uses one token and the saved carry, with no sampled corruption by default. The benchmark supplies paired synthetic noise. The exact reference accepts arbitrary even widths and explicit rotations, gains, biases, drives and noise. Its reduced tests exercise all 12 blocks. Equality between exact rational arithmetic and floating tensor operations is outside the claim.

### Rotation and settling

Put $A=[U,V]$, $B=[V,-U]^T$, $S=AB=UV^T-VU^T$. The SpinorFlow component acts in the vector representation by the Cayley rotation

$$

 Q=(I+S)^{-1}(I-S)=I-2A(I+BA)^{-1}B .

$$

Indeed $\|(I+S)z\|^2=\|z\|^2+\|Sz\|^2$. The small system is nonsingular since a vector in its kernel maps under $A$ to the kernel of $I+S$, hence must itself vanish. Multiplying $(I+S)A=A(I+BA)$ proves the identity. Transposition and commuting polynomials in $S$ give $Q^TQ=I$. The determinants of $I+S$ and $I-S$ agree. Only the rotation has determinant one. The damping explicitly contracts the state.

This construction needs no exponential or full spinor algebra.

Solve once per block per forward pass for $Z=(I+BA)^{-1}B$ at dimension $2r=16$. Forming and solving costs $O(dr^2+r^3)$ with $O(dr+r^2)$ factors. Each subsequent vector costs $O(dr)$ per tick. No dense $d\times d$ rotation is needed. A fixed drive has the unique limit $x_*=(2I-Q)^{-1}v$ with error $2^{-K}\|x_0-x_*\|$.

### Joint Sylvester and two-sided Stein guard

For fixed controls the norm pair of tick differences is dominated componentwise by the nonnegative triangle with diagonal $1/2$ and lower entry $3/8$. Triangle inequality on block operators bounds its Euclidean norm by $7/8$. Testing the diagonal retentions alone can miss shear. The executable certificate includes an additional solve allowance. For approximate $\widehat Z$ let $R=(I+BA)\widehat Z-B$.

In exact arithmetic

$$

 \|\widehat Q-Q\|_2

 =2\|(I+AB)^{-1}AR\|_2\le2\|A\|_F\|R\|_F.

$$

The enclosing model rejects a computed bound above $1/32$ or a nonfinite result. With that **actual** error bound the conservative state majorant and the two leading minors of $(15/16)^2I-T^TT$ are

$$

 T=\begin{pmatrix}33/64&0\\3/8&1/2\end{pmatrix},

 \qquad 1935/4096,\qquad 274671/1048576.

$$

Both are positive. A tensor residual measured in finite precision is telemetry. Forming the small system, the residual and the applied products entails additional rounding. A rigorous device certificate would have to enclose all those errors. A bare block returns solve telemetry for its caller. The model checks the maximum before releasing logits.

For either $M=T$ or $M=T^T$, solve $P_M=I+qM^TP_M M$. The implementation solves four simultaneous equations and checks both residuals and positive definiteness at $q=1/2$. In fact for **every** $0<q<1$,

$$

 I\preceq P_M=\sum_{j\ge0}q^j(M^j)^TM^j

 \preceq I/(1-q(15/16)^2),\qquad (1-q)P_M\preceq I .

$$

The same bound applies to the actual frozen operator and adjoint by the common norm ceiling. Every length-$K$ homogeneous product, even under permitted changes of factors, has norm at most $(15/16)^K$. For additive disturbances bounded by $e$, add at most $16e(1-(15/16)^K)$. This argument supplies the all-depth conclusion independently of any finite discount grid.

There is a second issue when **the drive changes**. In the ideal rotation stack, input separation $a$ bounds the drive separation by clipping. Induction on $i$ gives $\|\Delta x_i\|\le a$ since $(a+a)/2=a$. This composes over all 12 old blocks. The last new lane has separation at most $(3/4)(1-2^{-K})a$.

For the inflated rotation bound the old drive gain is at most $32/31$ per block by the same geometric sum, still independent of $K$ at fixed layer count. The carry halves its previous perturbation for identical events. The observer and readouts are external to the settling feedback. No arbitrary coupled depth, unconstrained classifier, changing commands or optimizer is certified.

As a negative example, a simultaneous chain with diagonal $1/2$ and lower neighbor $2/3$ passes each adjacent test but sends $(1,1,0)$ to squared norm $74/36>2$.

## 2. Theorem E1. Differential rates at birth

**Energy definition.** For an update $-\eta_j d_j$, budget the sum $\sum_j\eta_j^2\|d_j\|^2$. This is the discrete integral of squared update speed over unit-duration constant steps. Net displacement also contains cross terms. Learning progress and realized loss reduction are separate quantities.

Let $j=0,\ldots,N-1$, birth $t=t_{\rm exp}$ just before update $t$, $u_j=p c_j$ for rational $p>0$ and nonnegative rational samples $c_j\le1$. Use $v_j=0$ before $t$ and $v_j=R u_j$ thereafter. Prescribe rational squared norms $G_{oj},G_{nj}$ of the actual directions. In the experiment normalize each bank slice jointly over its gain and readout columns to unit norm. Reject zero or nonfinite gradient norms. Define

$$

 A_0=\sum_{j=0}^{N-1} c_j^2 G_{oj},\qquad

 A_t=\sum_{j=t}^{N-1} c_j^2 G_{nj}.

$$

**Claim.** For positive masses write $A_0/A_t=m/n$ in lowest terms. The unique positive rational rate multiplier exists exactly when both integers are squares and all the rate guards below pass. It is

$$

 \frac{\eta_{\rm new}}{\eta_{\rm old}}=R=

 \frac{\operatorname{isqrt}(m)}{\operatorname{isqrt}(n)} .

$$

The ratio refers to active steps. A joint zero sample is an identity hold. A positive old budget with zero tail is impossible. With both masses zero there is no unique choice. The scheduler rejects degeneracies.

**Proof.** The budgets are $p^2A_0$ and $p^2 R^2 A_t$. Division forces $R^2=m/n$. Squaring a reduced rational squares its numerator and denominator without cancellation. Testing both squares is therefore necessary and sufficient for rational equality. Substitution proves sufficiency for the energy equation. The remaining independent constraint is stability.

For a frame obeying $\|Fz\|^2\le c\|z\|^2$, take $\rho=\min(1,7/(20c))$ for $c>0$. This caps added old stiffness at $7/20$. Our identity frame has $c=1$. The **quadratic calibration** uses intrinsic old curvature $13/20$, elastic stiffness one before birth and $7/20$ after. New elastic stiffness is zero. Pre-birth require $0\le(33/20)u<2$.

In the melted scalar pair take $a=13/20+\rho=1$, unit new curvature and a detached teacher of slope $\beta=1/2$. For two trajectories with the same external target, the error step is

$$

 L=\begin{pmatrix}1-au&0\\ \beta v&1-v\end{pmatrix}.

$$

Put $C=au(2-au)$. The last diagonal of $I-L^TL$ is $v(2-v)$ and its determinant is $Cv(2-v)-\beta^2v^2$. Positivity of both, or elementary elimination, gives the necessary and sufficient strict window for active pairs

$$

 0<au<2,\qquad 0<v<\frac{2C}{C+\beta^2},\qquad

 R<\frac{2a(2-au)}{au(2-au)+\beta^2}.

$$

Apply at every active step. Equality is contact. Disjoint coordinate pairs form a direct sum, so no coupling is omitted. With shared inputs one must instead use the full defect including all incoming links. A failed ceiling cannot be repaired by clipping while retaining the same rate ratio and budget. This completes the feasibility proof.

### Two exact schedules

For unit directions, linear left samples $c_j=(N-j)/N$ give, with $k=N-t$,

$$

 R^2=\frac{N(N+1)(2N+1)}{k(k+1)(2k+1)} .

$$

This follows from summing integer squares, or differencing $n(n+1)(2n+1)/6$. At $N=13,t=7$ the result is $9$. Replacing the sum by the continuous squared-linear area gives $2197/216$, a different answer.

For the half cosine, use actual samples $(1+\cos\phi)/2$ with phases $0,\pi/3,2\pi/3$ held for $a_0,a_1,a_2$ updates. The samples are $1,3/4,1/4$. For birth in the last phase, $R^2=(16a_0+9a_1+a_2)/(N-t)$. For earlier cuts retain the corresponding suffix counts in the denominator with the same weights. The registered peak is $p=1/512$.

| Plan | $N,t$ | $A_0$ | $A_t$ | $R$ | Each matched budget |
|---|---|---|---|---|---|
| Linear | 13, 7 | 63/13 | 7/13 | 3 | 63/3407872 |
| Cosine with holds 144, 80, 48 | 272, 224 | 192 | 3 | 8 | 3/4096 |

In the cosine tail $u=1/2048$ and $v=1/256$. The determinant is $1043969/274877906944$. The shared rate leaves only $1/64$ of the lifetime budget. For the homogeneous unit-curvature new error, $(1-1/256)^{48}<(1-1/2048)^{48}$. This gives a precise Trap 5 correction in this surrogate. The forced response to a moving teacher need not improve monotonically.

**Limit of the request for a rational formula.** Even linear $N=2,t=1$ requires $R^2=5$. Uniform half-cosine samples for $N=3,t=2$ require $R^2=26$. General cosine samples may themselves be irrational. There is no universal rational multiplier for an arbitrary decay and cut. Conversely linear $N=24,t=23$ has a rational root 70 but fails the joint ceiling. The exact scheduler rejects all three cases.

For a different convention $\sum\eta_j G_j$ the ratio would be $\sum c_j G_{oj}/\sum_{j\ge t} c_j G_{nj}$, namely $13/3$ and $18$ on these grids. That convention does not balance squared steps.

### Zero public shock and a first-step gradient

At expansion preserve the old state, arithmetic, controls, clock, normalization and optimizer slots. The tick upper row and closed readout are literally identical. Induction on ticks, blocks and accepted events, with identical discards on veto, gives identical old logits and graph state. Thus $|\Delta L_0|=0$ for the **public** loss on any common target.

Exact tests subtract rational squared losses, including a nonzero private readout behind a closed latch. Logit identity also implies cross-entropy identity without evaluating a transcendental in the verifier.

A closed main output gives zero task derivative with respect to every new parameter. Put $g_*$ equal to the saved old gain at birth. Use a separate private cross-entropy on the proposal and the **summed** auxiliary

$$

 \tfrac12\|\theta-\tfrac14\mathbf1-\operatorname{stopgrad}(g-g_*)/2\|^2 .

$$

At $C_n=0$ the private classification derivative into $\theta$ also vanishes. The auxiliary derivative is exactly $1/8-1/4=-1/8$ on every coordinate. Its centered difference is exact at any nonzero rational displacement. Removing the detach would leak $1/16$ per old coordinate. An incoming coefficient alone cannot solve this wake-up problem. The private objective is outside the zero-shock comparison.

Each old bank uses the old-only mean cross-entropy plus $\rho\|g-g_*\|^2/2$, with initial anchor and stiffness one until the common reanchor at birth. Update each 64-coordinate gain slice and matching 16 by 64 readout slice together by its normalized direction. Old and new directions are computed from the same pre-update state without shared clipping.

At unit norms, total possible change of any new gain is at most $48/256=3/16$. Hence $|\theta|\le5/16<3/8$ in exact arithmetic. Check the actual cap after updates as well. AdamW is confined to embeddings, biases and rotation factors. The scalar Hessian and strict training contraction proof apply to the quadratic calibration only.

The normalized classification optimizer inherits the rate budget under its stated assumptions. It receives no Hessian or convergence guarantee.

## 3. Exact graph and conditional recovery

### Protected rows and rollback

Allocate $1\le L\le2^{32}$ slots and a bounded stack. The address is the key. A row is an allocated 32-bit successor below a 96-bit value. Zero is a legitimate row. Allocate four little-endian rows per page plus 117 invariant application bits, padding the last page. This uses the direct-table transaction of the graph theory and the kernel's physical code.

The kernel's separate append-only stamped shell and mixed-radix event summary have different semantics. This design retains rows across the entire context without a 65,536-event reset.

* In every 640-bit transfer give bits 0 through 9 columns $2^j$, bits 10 through 638 the increasing nonpowers in $1,\ldots,639$, and bit 639 column zero. Cancel the data syndrome using the low checks and choose even total parity. The ten masks compute the XOR of columns with set bits.

* At known length, even and zero accepts. Odd and present corrects privately, including the overall parity position. Even with nonzero syndrome or an unavailable column vetoes. Distinct columns make all 640 single flips identifiable and all $\binom{640}{2}=204480$ double flips detectable. The syndrome of an error is independent of payload. A triple at 0, 1, 10 of the zero word decodes as payload one.

Correct coding cannot authenticate an unintended but valid command.

* XOR a checked row into clean scratch, XOR it into a separate answer, then repeat the scratch copy before changing any control. This involution works for any initial answer. One read, label lookup or relation hop takes $O(1)$ fixed-word operations. A walk of length $h$ takes $h$ hops.

* For a write, require a zero slot. With frozen controls remove canonical checks, XOR the key into the high 32 log bits, swap the row with the low 128 log bits, and XOR in the requested row. Re-encode and check the candidate before publication. Occupancy comes from a separate four-byte stack depth. The retained **160-bit** record is exactly $2^{128}key+old$. Zero on key zero can produce a wholly zero live record.

* On a veto reverse the newest write. Its current replacement supplies the XOR control, then the swap and key XOR clear the slot. Re-encode the prior payload. Repeated writes to a key are safe in LIFO order. One pop is constant work and retiring $D$ entries costs $O(D)$. Correction and irrevocable retirement need not be invertible. The graph log carries no neural or random state.

**Invariant.** Initially the logical table is zero. A checked transfer yields the exact current page or an erasure under at most two distinct bit substitutions per private copy. A write changes only the selected row and saves precisely its predecessor. The last inverse restores both page and vacant slot. A read changes neither.

Induction on these primitives and publication decisions proves zero wrong accepted answers at every finite horizon, even with idle gaps and repeated overwrites. It assumes reliable addressing, authorization, local canonical storage, scratch, stack, logic and commit. Rejection withholds the result. A retry needs a fresh clean source. There is no claim of availability under persistent double faults.

### Medium-noise head

The exact graph component is copied separately. On a centered residual pair use

$$

 M=\begin{pmatrix}1&3\\0&1\end{pmatrix},\quad

 y=Mx+\epsilon,\quad

 D=(M^TM+2I)^{-1}M^T=\frac19\begin{pmatrix}1&-1\\2&1\end{pmatrix}.

$$

The medium is the first shear with second diagonal $1/2$ followed by scaling the second channel by two. Reversing that order doubles the shear. At conditional covariance $I$ for the residual, $2I$ for the conditionally centered noise and zero cross moment, expanding the risk gives $\|JM-I\|_F^2+2\|J\|_F^2$. The normal equation $D(MM^T+2I)=M^T$ makes the excess risk $\operatorname{tr}((J-D)(MM^T+2I)(J-D)^T)$.

Direct recovery risks for identity, $D$ and conditional mean alone are $13,10/9,2$. The verifier enumerates all 64 sign assignments with two independent signs summed per noise coordinate. Also $\|D\|^2\le7/81<9/100$ and $\|DM\|^2\le58/81<1$. This is a hard gain check for the recovery tap. The downstream fusion and classifier have their own maps. Actual learned features need not have identity covariance.

The registered experiment separately tests direct held-out recovery against the paired unfiltered observation.

## 4. Theorem E2. Memory and recall separation

Fix batch four, a resident context of $L$ events per stream, $8192\le L\le262144$ integral, one addressable binding per event, and an 8 GiB envelope $2^{33}$ bytes. Use one resident model, bounded training chunks, and fixed-width state. The following is a payload bound under declared pools. Actual allocator behavior is measured separately.

### Core and side storage

| Trainable family | Count |
|---|---:|
| Embedding | $256^2=65536$ |
| Twelve pairs of factors and biases | $12(2\cdot256\cdot8+256)=52224$ |
| Gain and readout per bank | $256+16\cdot256=4352$ |
| Before and after birth | $122112,\ 126464$ |

There is no attention KV cache. Four FP32 carries occupy $4\cdot256\cdot4=4096$ bytes. A current response, clock and candidate carry use bounded staging. For at most 262144 events, 19 bits suffice for the clock including zero. Over an arbitrary horizon $T$ the Python clock uses $O(\log(T+1))$ host control bits. Its unbounded increment cost is separate from a fixed-word graph lookup.

Per-token workspace and unrolled activations are recycled. The graph consumes

$$

 G(L)=4\left(80\lceil L/4\rceil+20\cdot512+4\right)\ {\rm bytes}.

$$

This is actual packed storage for pages, undo capacity and stack headers. The reference keeps it on the host. The design conservatively charges an equal amount on the device even if no mirror is allocated. Fixed control tables, temporary pages and transfer buffers go in staging. The Python object overhead and test reference traces are host costs.

No graph parameter, optimizer moment or growing KV state is hidden in the core. Its weights and persistent neural state stay $O(1)$ in $L$. The protected table grows as $\Theta(L)$.

| Device pool | MiB | Planning calculation |
|---|---:|---|
| Parameters, gradients, optimizer and copies | 128 | Charging all four FP32 arrays to all parameters gives $16\cdot126464=2023424$ bytes, even though the banks omit Adam moments. The balance covers anchor, counters and copies. |
| Activations and backward | 2048 | A $4\times32\times256$ FP32 tensor is 131072 bytes. Budget 1024 such equivalents per block plus 4096 elsewhere. Bound the training unroll to 32. |
| Logits and losses | 256 | Each full logit tensor has $4\cdot32\cdot16\cdot4=8192$ bytes. This also covers loss buffers. |
| Staging and carry | 128 | Includes candidate and committed states, data, control, masks and small solves in flight. |
| Operator workspace | 512 | Temporary library and optimizer buffers. |
| Runtime and fragmentation | 1536 | Context and reserve outside named tensor allocations. |

Thus $H(L)=4608\cdot2^{20}+G(L)$ is the **planned** charge. Pools are allowances. Hardware admission and measured memory use remain separate checks. Since it is monotone, its maximum is $4852850704$ bytes, leaving $2126471152$ bytes below $13/2$ GiB. The hardware run additionally imposes a stricter 6144 MiB kill gate. Unavailable peak accounting rules out a fit claim.

### Dense witness

Specify a full-cache causal decoder with the same token table, width, layer count, batch and class count. Give it four square attention projections and two feed-forward matrices with expansion four in each layer, no biases or trainable normalization. Store parameters and every full-width key and value in two bytes per scalar. Count no optimizer, scratch, logits or allocation overhead.

This deliberately favors the dense comparator.

$$

 P_d=256^2+12\cdot12\cdot256^2+16\cdot256=9506816,\quad

 V(L)=2\cdot4\cdot12\cdot256\cdot2L=49152L,\quad

 M_d(L)=19013632+49152L .

$$

The first factor two in $V$ counts both K and V. These tensors alone occupy the displayed payload. Division gives $\lfloor(2^{33}-19013632)/49152\rfloor=174375$ with 40960 bytes left. The next position exceeds the envelope by 8192 bytes. Cache alone first exceeds it at 174763. The table is in exact bytes, each entry divided by $2^{30}$ gives its rational GiB value.

| $L$ | Protected $G(L)$ | Hybrid plan $H(L)$ | Dense KV $V(L)$ | Dense floor $M_d(L)$ |
|---:|---:|---:|---:|---:|
| 8192 | 696336 | 4832534544 | 402653184 | 421666816 |
| 16384 | 1351696 | 4833189904 | 805306368 | 824320000 |
| 32768 | 2662416 | 4834500624 | 1610612736 | 1629626368 |
| 65536 | 5283856 | 4837122064 | 3221225472 | 3240239104 |
| 131072 | 10526736 | 4842364944 | 6442450944 | 6461464576 |
| 262144 | 21012496 | 4852850704 | 12884901888 | 12903915520 |

### Retrieval bound and its limits

The graph invariant gives exact accepted retrieval error zero for every $L$ in the interval and arbitrary delays. The dense payload crossing is an impossibility of that *resident configuration*. It alone implies no numerical error rate. Here is a separate sharp recall witness for an eviction policy.

Load $L$ independent label bits on a fixed cycle. Allow no reread and count all correlated information at the cut. With at most $b<L$ bits, a deterministic summary maps two prefixes differing at some key to the same message. A deterministic reply misses on one, so worst one-key error is exactly one. A randomized reply to that deterministic collision has worst error at least $1/2$, attained by fair guessing.

For full-lap recall a fiber has size at least $2^{L-b}$. Success probabilities on its members sum to at most one, so worst error is at least $1-2^{b-L}$. Retain $b$ fixed labels and guess the rest independently to attain the bound.

For example, retain only the last 174375 positions with no dependence on earlier labels in any remaining entry. At 262144 positions the omitted prefix has 87769 bits. Uniform random key and fair independent labels give minimum mean error $87769/(2\cdot262144)$ for this suffix policy, since each erased label is independent and each retained label can be copied.

A contextual cache may encode older facts in later states. Such a system needs its own information bound. Smaller KV width, fewer streams, quantization, offload, paging with eviction and recomputation change the contract. There is no wall theorem for every dense architecture.

## 5. Reproduction and preregistered experiment

The exact path uses Python 3.10 or newer and only its standard library. The primary script loads the adjacent module by file path under isolated execution. It checks source fingerprints if the supplied files are present. Both scripts also work in a detached directory with the module and no reference tree.

```sh
ACCELERATOR_VISIBLE_DEVICES="" python3 -I -B egha_hybrid_model.py --mode cpu-verify
ACCELERATOR_VISIBLE_DEVICES="" python3 -I -B verify_egha_model_arch.py
ACCELERATOR_VISIBLE_DEVICES="" python3 -I -B verify_egha_model_arch_independent.py
sha256sum -c SHA256SUMS.txt
```

**Future hardware run only.** After device work is authorized, use a Linux environment with the host resource guard, accelerator-enabled tensor library, a compatible driver and the device-management-binding binding. Use fresh output names. The command searches ancestor scripts directories for host_resource_guard.py. A relocated kit accepts an explicit --guard path.

```sh
ACCELERATOR_VISIBLE_DEVICES=0 python3 -I -B egha_hybrid_model.py --mode gpu-train --output checkpoints > training.jsonl
```

The launcher requires explicit device selection and re-executes under the heavy host pool with GPU idle admission and a 3600-second timeout. It checks the child environment and live lock, executes the CPU gate before importing device libraries, requires a single visible device, compute capability 8.9, exact target GPU name and 7680 through 8192 MiB device-library total. The lower end allows reserved bytes.

Deterministic algorithms are requested, reduced-precision matmul disabled and the dense arithmetic is FP32. A missing dependency, unsupported algorithm or absent guard aborts. A fresh output directory receives separate state dictionaries and trunk optimizer state. For a saved state use the HybridModel.from_state constructor on its state entry before moving it to the target device.

This creates the appropriate bank layout. The graph is external.

### Curriculum and matched controls

* Use seeds 1, 2 and 3. Each batch has four independent, freshly initialized 8192-slot cycle tables. Draw 16 distinct keys per stream from the lower 4096 for training and the upper 4096 for testing. Draw independent 4-bit labels, commit the cycle, force a write and rollback, compare bytes, and check all successor and label responses against the authorized data.

Inject a rotating single-bit substitution on the first reply. All singles and doubles are covered in preflight.

* For each hop feed the operator token, then a fixed query token with the previous response wire. The target is the label XOR the operator, never serialized as the answer for its own prediction. The operator is uniform in 1 through 2 for steps 0 through 143 and 1 through 4 thereafter. Test always uses all four. Each 32-token chunk resets the carry.

Score its 16 odd-index logits per stream, giving a mean cross-entropy over 64 answers.

* Generation seed is $10000s+1000h+j$, with seed index $s$, held-out indicator $h$ and update or test index $j$. Add 500000 on the separate tensor generator for the noise signs. Add 1000000 on the label permutation generator. The scrambled arm permutes all 64 training labels preserving counts and keeps the inputs, noise, architecture, budget and unpermuted test set matched.

* For each seed, replay four arms serially from the same initialization. The old-only arm saves its old logits to the host. Shared and balanced arms require exact tensor equality to that old trace at every training step. Both grow at step 224. Shared keeps the old rate on new parameters. Balanced and scrambled use E1. No old moment is reset. The scrambled arm follows its own labels.

Hold the public latch shut during the first private update. Check exact replay of old, public and carry tensors on the birth probe before stepping. Require the incoming derivative and nonzero private readout gradient.

* Trunk AdamW uses the old rate, default moments $9/10,999/1000$, offset $10^{-8}$, weight decay $1/100$ and trunk-only gradient norm clip one. Banks use the separate normalized steps of E1. No gradient accumulation. Train for 272 updates per arm and score 64 held-out batches, 4096 answers per seed, arm and $K$.

Report correct counts, mean negative log likelihood, direct paired reconstruction sums, solve residual indicator and synchronized elapsed time. Timing includes generation, host graph and telemetry, so this is an end-to-end synthetic workload.

### Kill and promotion rules

1. Terminate on any preflight failure, incorrect accepted row, missed fault decision, dirty restoration, failed replay, absent wake-up, nonfinite loss, invalid gradients, failed solve or incoming envelope, device error, time limit or allocation failure. Reject any per-head measured sum of squared parameter increments differing by more than one percent from the registered budget.

The old-only new budget is zero and shared new budget is $1/64$ of the matched budget.

2. Synchronize at startup, birth, selected backwards, every update, evaluation checkpoints and completion. Log allocator high-water marks separately from sampled process and whole-device usage. Abort on missing telemetry, competing compute PID, temperature at least 85 C, less than 1 GiB free, or any monitored usage reaching 6144 MiB. Samples can miss peaks. Do not add overlapping counters. Power is device-wide mW.

Integrate trapezoids using monotone nanoseconds, accumulating twice picojoules as integers. Sensor lag, idle draw, host time and other activity preclude a per-kernel energy claim.

3. Promote only if the balanced arm beats **each** of old-only, shared and scrambled on both correct count and negative log likelihood, and the recovery head strictly beats identity on paired squared error, for every seed and every tested depth. No averaging away a failing depth. A complete rejected experiment exits 3. Promotion requires the completion record and exit zero. Preserve raw logs and rejected controls.

A crash or incomplete log supplies no comparison.

The experiment tests a small relational classification problem. Scaling the context ledger does not train a language model at that length. **NO_FORCED_LINK** applies to real-device capacity, extraction quality, sustained energy, throughput and perplexity.

[Operational sieve](RECURSIVE_WHY_PEEL_EGHA_ARCH.md) | [Primary checks](verify_egha_model_arch.py) | [Independent audit](EGHA_ARCH_ADVERSARIAL_AUDIT.md) | [Receipt](EGHA_ARCH_RECEIPT.md)
