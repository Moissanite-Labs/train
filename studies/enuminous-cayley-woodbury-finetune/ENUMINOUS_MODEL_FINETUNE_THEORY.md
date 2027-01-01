# Rotation, equilibrium and a falsifiable conservation gate

[Source boundaries](ENUMINOUS_OPERATOR_EXCAVATION.md) | [Exact trainer and deployment plan](enuminous_finetune_spec.py) | [Finite checks](verify_enuminous_finetune.py)

These are deterministic theorems in finite dimension. Rational data give rational matrix identities and certificates. We use the real completion for limits, derivatives and norm statements, and complexification for eigenvalues. No distributional, learning or hardware hypothesis is needed for the implications. Three qualifications matter. A nonzero parameter derivative can be annihilated by a loss. A spectral test alone misses transient growth. A finite audit can separate specified violations while an unobserved shortcut survives.

## Theorem 1. Birth, tangent and depth

For a rational skew matrix $A$ write $S_c=(I+cA)^{-1}$ and
$R=(I-A)S_1=2S_1-I$. Then $R^TR=I$, $\det R=1$, and $R(0)=I$.
For a direction $H^T=-H$,
$$
 DR_A[H]=-2 S_1 H S_1,\qquad DR_0[H]=-2H .
$$
Thus every nonzero skew direction wakes at first order as a matrix. Every fixed readout $W$ has exactly zero birth shock $W(R(0)-I)x=0$. For an input $x$ and incoming adjoint $g$ at the rotated vector, a particular loss derivative is $-2g^THx$ at birth. Some skew direction gives nonzero derivative iff $gx^T-xg^T\ne0$.

**Proof.** For real $v\ne0$, $v^T(I+cA)v=v^Tv>0$. The inverse exists for every real $c$ and is rational for rational $c$ by elimination. Moreover $\|(I+cA)v\|^2=\|v\|^2+c^2\|Av\|^2$, so $\|S_c\|_2\le1$. Transposition interchanges $I+A$ and $I-A$, which commute, proving both claims about $R$. In particular $\|Rx\|^2=\|x\|^2$ and inner products are unchanged. $R+I=2S_1$ excludes rotations with eigenvalue $-1$ from this chart. Differentiating the inverse identity proves the derivative. Pairing $gx^T$ with each $E_{ij}-E_{ji}$ proves the last equivalence. For a batch replace $gx^T$ by its weighted sum. A radial loss, zero input or cancellation can give zero. An unconditional nonzero scalar gradient for every task is impossible.

### Woodbury implementation and exact wake criterion

Take $A=UV^T-VU^T$ with $U,V$ of shape $d$ by $r$. Train $U$ from zero and hold $V^TV=I_r$ fixed. For a loss whose incoming matrix adjoint at identity is $C$, the gradient in $U$ is
$$
 -2(C-C^T)V .
$$
This follows by moving the variation through each product under the Frobenius inner product. It is nonzero exactly when the displayed projection survives. With $d=2$, $V=e_1$, $U=t e_2$, $x=e_1$, $g=e_2$ the derivative is $-2$. At $t=1/2$,
$$
 A=\begin{pmatrix}0&-1/2\\1/2&0\end{pmatrix},\qquad
 R=\tfrac15\begin{pmatrix}3&4\\-4&3\end{pmatrix}.
$$
With both factors zero the bilinear chart is dead at first order. In ordinary LoRA training with update $BA$, $B=0$ with the other factor nonzero can also wake. For fixed $V$ the null directions in $U$ are exactly $VK$ with $K=K^T$ by multiplying the zero variation by $V$. There are $dr-r(r+1)/2$ effective linear coordinates.

Write $X=[U,V]$, $Y=[V,-U]$. Then $A=XY^T$ and
$$
 S_c b=b-cX(I_{2r}+cY^TX)^{-1}Y^Tb .
$$
If the small matrix kills $w$, multiplication by $X$ gives $(I+cA)Xw=0$, hence $Xw=0$ and then $w=0$. Direct multiplication verifies the formula, even with dependent columns. Factor once for $O(dr^2+r^3)$ arithmetic and $O(dr+r^2)$ storage, then $O(dr+r^2)$ per vector. Both $R-I$ and the equilibrium change below have rank at most $2r$. No width-sized inverse, exponential or singular value decomposition is required in the thin regime. These counts exclude rational bit growth.

### Ordered composition with non-normal bases and a LoRA comparison

Use column order $P(T)=T_L\cdots T_1$, $C_i=W_i R_i$, $B_i=W_i+D_i$ with $D_i=B'_i A'_i$ arbitrary low rank. Put $w_i=\|W_i\|_2$, $d_i=\|D_i\|_2$, $a_i=\|A_i\|_2$ for the skew generator. With empty products equal to identity,
$$
 P(T)-P(W)=\sum_i T_L\cdots T_{i+1}(T_i-W_i)W_{i-1}\cdots W_1 .
$$
This telescopes by switching one ordered factor at a time. Consequently
$$
 \begin{aligned}
 \|P(C)\|&\le\prod_i w_i,\qquad
 \|P(C)-P(W)\|\le\left(\prod_i w_i\right)
       \min\left(2,\sum_i 2a_i/\sqrt{1+a_i^2}\right),\\
 \|P(B)-P(W)\|&\le\prod_i(w_i+d_i)-\prod_i w_i,\\
 \|P(B)-P(C)\|&\le\sum_i\|B_L\cdots B_{i+1}\|
     \|D_i-W_i(R_i-I)\|\ \|C_{i-1}\cdots C_1\|.
 \end{aligned}
$$
Here and below unmarked matrix norms are spectral. Orthogonal right factors preserve each $w_i$. Maximizing $2\|Av\|/\|(I+A)v\|$ gives exactly $2a/\sqrt{1+a^2}$ by the squared norm identity. Apply submultiplicativity and scalar telescoping for the other bounds. The bounds require no commutations and admit zero $w_i$.

For sharpness alternate $W_1=E_{12}, W_2=E_{21},\ldots$ on two dimensions, each non-normal of norm one and square zero. $P(W)$ has norm one at every positive depth. Rank-one $D_i=\delta W_i$ for rational $\delta>0$ gives **exact** error $(1+\delta)^L-1$. Every rotation stack has gain at most one here, with error at most two. Two quarter turns on identity bases attain error two. This is a worst-case comparison. Small additive changes can outperform large rotations on particular data. With $N$ from Theorem 2, $\operatorname{tr}(NR)=-13/5$ and $\det(NR)=1/4$. Its characteristic polynomial is negative at $-1$ and positive far to the left, so rotating this stable shear can even destabilize repeated use. One must guard the actual composite.

## Theorem 2. Sharp stability tests and a guarded training objective

### Fixed map, metric and spectral radius

Let $F(x)=Tx+b$, $P=P^T\succ0$, $0\le q<1$. The exact test in this metric is
$$
 T^TPT\preceq q^2 P .
$$
Some strict factor exists in this metric iff $P-T^TPT\succ0$. Subtract two updates, square in $P$, and maximize on the compact unit sphere. For $e_t=x_t-x_*$ and $r_t=F(x_t)-x_t$, both vectors obey $v_{t+1}=Tv_t$. Thus
$$
 \|v_t\|_P^2-\|v_{t+1}\|_P^2=v_t^T(P-T^TPT)v_t,\quad
 \|v_t\|_P^2\le q^{2t}\|v_0\|_P^2,\quad
 \|e_t\|_P\le\|r_t\|_P/(1-q).
$$
The last bound follows from $e_t=Te_t-r_t$. The fixed point is $(I-T)^{-1}b$.

A strict metric exists iff $\rho(T)<1$. Necessity follows on an eigenvector. For sufficiency the finite Jordan expansion bounds powers by a summable geometric tail times a polynomial, including eventually zero nilpotent blocks. Hence $P=\sum_{k\ge0}(T^k)^TT^k\succeq I$ solves $P-T^TPT=I$. A homogeneous solution vanishes by iterating to infinity. The unique solution of this linear system is rational whenever $T$ is rational. Positive definiteness can be tested by positive elimination pivots. For a closed semidefinite test a zero pivot requires a zero remaining row by the two-coordinate minors. At $\rho=1$ strict contraction is impossible, while growth may be bounded or polynomial. For $\rho>1$ some real initial differences grow without bound.

For $T=\left(\begin{smallmatrix}r&S\\0&s\end{smallmatrix}\right)$ the exact Euclidean test is
$$
 |r|<1,\quad |s|<1,\quad S^2<(1-r^2)(1-s^2).
$$
The leading minor and determinant of $I-T^TT$ give the result. At equality with strict diagonals the norm is one. Above it there is a growing direction for one step, even if powers eventually decay. This distinction is essential to the Sylvester barrier.

### Exact step sizes

For either an affine inner relaxation $x^+=x-\eta(Hx-c)$ or affine outer gradient field $g(\theta)=H\theta-c$ with $\eta>0$, set $T=I-\eta H$. A strict metric exists exactly when every eigenvalue $\lambda$ of $H$ has positive real part and
$$
 0<\eta<\min_\lambda 2\operatorname{Re}\lambda/|\lambda|^2 .
$$
Indeed $|1-\eta\lambda|^2=1-2\eta\operatorname{Re}\lambda+\eta^2|\lambda|^2$. For fixed $P$, exact contraction instead requires
$$
 H^TP+PH-\eta H^TPH\succ0.
$$
This follows by expansion and division by $\eta$. If the symmetric part $H^TP+PH$ is positive definite then $H$ is invertible and the sharp upper endpoint is the minimum of $v^T(H^TP+PH)v/\|Hv\|_P^2$ over nonzero $v$. Otherwise no positive step works in $P$. With symmetric positive $H$ and $P=I$ the endpoint is $2/\lambda_{\max}$. For $H=\operatorname{diag}(1,3)$ the steps $1/2,2/3,1$ yield maximal moduli $1/2,1,2$. The second coordinate alternates at contact and doubles in magnitude beyond it.

For any field $g$ the sharp global factor squared on a self-mapped domain is the supremum over distinct points of
$$
 1-2\eta\langle u,v\rangle_P/\|u\|_P^2+\eta^2\|v\|_P^2/\|u\|_P^2,\qquad
 u=x-y,\quad v=g(x)-g(y).
$$
This is the squared secant ratio. Strict contraction requires this supremum below one. For differentiable $F$ on all of Euclidean space the equivalent test is $\sup_x\|DF(x)\|_P<1$ by integration along segments and directional limits. For Hessians between $mI$ and $LI$ with $m>0$, integrating gives factor at most $\max(|1-\eta m|,|1-\eta L|)$, sharp over that class by diagonal quadratics. Individual Jacobian spectral radii or a list of sampled secants cannot replace a uniform test. Arbitrary exogenous $g_k$ can even give pure translations.

### Rational separating examples

* At $r=s=1/2$ the exact link contact is $|S|=3/4$. For $N=\left(\begin{smallmatrix}1/2&4\\0&1/2\end{smallmatrix}\right)$, $e_2$ has squared gain $65/4$ despite spectral radius $1/2$. For $P=\operatorname{diag}(1,64)$, $\det(tP-N^TPN)=64t^2-48t+4$. The least squared factor is $(3+\sqrt5)/8$ by the larger root and the first minor $t-1/4$. A convenient rational certificate is $t=3/4$. It does not carry to $R/2$ whose squared gain on $e_1$ in that metric is $1033/100$.
* Begin with $I/2$. Adding $e_1(1,4)$ gives a rank-one adaptation with eigenvalue $3/2$ on $e_1$. In contrast, $R/2$ has Stein defect $3I/4$ in the identity metric and exact squared residual ratio $1/4$ for every nonzero residual. Even alternating $N$ and $N^T$ can diverge because $N^TN$ has largest eigenvalue at least $65/4$. A common metric and common factor control arbitrary switching of differences. With changing centers $c_t$ the tracking inequality is $\|x_{t+1}-c_{t+1}\|_P\le q\|x_t-c_t\|_P+\|c_{t+1}-c_t\|_P$. A changing residual likewise adds $F_{t+1}(x_{t+1})-F_t(x_{t+1})$.
* For coupled depth $T_L=rI+bJ_L$ with lower shift $J_L$, the depth-independent unit ceiling holds iff $|r|+|b|\le1$. Sufficiency follows by the triangle inequality. At dwell $L-1$ the binomial column on $e_1$ has absolute sum $(|r|+|b|)^{L-1}$, so squared norm is at least its square divided by $L$. At $r=1/2,b=2/3$ every adjacent pair passes but $(1,1,0)$ reaches squared norm $74/36>2$. More generally for each frozen family test both $P_a=I+aT^TP_aT$ and $Q_a=I+aTQ_aT^T$ at **every** rational $0<a<1$. Uniform power boundedness is equivalent to positive solutions with $(1-a)P_a,(1-a)Q_a\preceq C I$ for a common finite $C$. Bounded powers give these by summation. Conversely the weighted inner products of $T^j x$ and $(T^T)^{n-j}y$ for unit $x,y$ give $(n+1)a^{n/2}|y^TT^nx|\le C/(1-a)$ by Cauchy-Schwarz and the partial sums of the two forms. Take $a=n/(n+1)$ for $n\ge1$ to get a uniform bound since $(1+1/n)^n\le3$ by binomial expansion. These are frozen powers, distinct from the serial product of Theorem 1.

### A global certificate for the actual reference trainer

Freeze a finite nonempty sample of features $h$ and targets $y$ with Euclidean norms at most one, a readout $\|W\|\le1$ and $V^TV=I$. For each example solve
$$
 F_h(z)=(h+Rz)/2,\qquad z=(2I-R)^{-1}h=(I+A)S_3h=(I+2S_3)h/3.
$$
The preceding $R/2$ certificate works for all $U$. At birth $z=h$ and the first variation is $-2Hh$. The state satisfies $\|z\|\le\|h\|$ by the fixed-point equation. The equilibrium map may shrink lengths. The orthogonality audit applies to $R$ itself.

Minimize the following objective over the chart with the fixed-point equation enforced by the solve. Keep held-out labels outside optimization.
$$
 J(U)=\operatorname{mean}\|Wz-y\|^2+128\|U\|_F^2 .
$$
Put $p=S_3 h$, $l=S_3^T W^T(Wz-y)$. For variation $D$ in $U$, set $H=DV^T-VD^T$. Then $z'=-2S_3Hp$ and the data term varies by $-4l^THp$. Its gradient is the mean of $-4(l(p^TV)-p(l^TV))$. Add $256U$. This adjoint needs only thin solves and products.

For $\|D\|_F=1$, $\|H\|\le2$, $\|z'\|\le4$ and $z''=12 S_3 H S_3 H S_3 h$ has norm at most $48$. Since $\|Wz-y\|\le2$, the per-example second derivative $2\|Wz'\|^2+2(Wz-y)^TWz''$ lies in $[-192,224]$. Averaging and adding the ridge gives $64 I\preceq\nabla^2 J\preceq480 I$ globally. Consequently the full-batch update of step $1/512$ contracts parameter differences and successive step residuals by at most $7/8$, squared factor $49/64$. The objective decreases strictly at each nonstationary step by at least $(\eta-240\eta^2)\|\nabla J\|_F^2$ by integrating the upper curvature bound. These constants are conservative. The previous secant test gives the exact criterion. This regularizer ensures contraction but may leave a very small task effect. For varying batches the shared bound controls differences under the same schedule, with no general monotone full-loss claim.

**Conditioning of the reduced solve.** The data gradient has Frobenius norm at most $2\cdot2\cdot4=16$ by the directional bounds. From zero, $\|U^+\|_F\le\|U\|_F/2+1/32$ keeps $\|U\|_F\le1/16$ by induction. Thus $\|X\|^2,\|Y\|^2\le257/256$. The small inverse is $I-cY^TS_cX$ by multiplication. Its norm and that of the small matrix are each at most $1+|c|257/256$. Without factor control, even $U=t e_1,V=e_1$ gives $A=0$ while $I+Y^TX$ and its inverse have entries of magnitude $t^2$. Exact invertibility alone gives no numerical guarantee.

### Conditional deconvolution at the interface

On a fixed accepted stratum take centered signal $s$, observation $o$, target $Ds$ and decoder $K$. Let $V_o=E[oo^T]$, $C_o=E[Ds\,o^T]$. Assume finite second moments and define $\mathcal R(K)=E\|Ko-Ds\|^2$. A solution $K_*V_o=C_o$ exists since null directions of $V_o$ vanish almost surely in the observation and hence under $C_o$. Expand the square and cancel the cross terms to obtain
$$
 \mathcal R(K)-\mathcal R(K_*)=\operatorname{tr}((K-K_*)V_o(K-K_*)^T).
$$
Test strict improvement against every declared comparator and $K^TK\preceq\Gamma^2 I$ for a unit disturbance ball. An output rotation applied also to the target preserves this risk and cap. With the equilibrium and a readout use the **actual** composed decoder $W(I+2S_3)K/3$ and the intended target in the risk test. Bounds on the factors suffice for a gain cap only. For $o=s/2+n$ with centered, uncorrelated variables, unit-variance $s$ and noise variance $v$, raw risk is $1/4+v$, inverse risk $4v$ and zero-decoder risk $1$. Inversion wins against both iff $v<1/12$, and violates a unit gain cap even then. Neither orthogonality nor convergence repairs a bad inverse.

## Theorem 3. What the matched gate separates

Freeze nonempty evaluation strata, provenance, a square candidate $M$, its declared feedback $F_i$ on each input, an independently recomputed readout $s_i=Wz_i$ and targets $y_i$ of the same dimension as $s_i$. The evaluator owns the map specification, inputs, targets, weights and row assignments. Compute
$$
 L=\operatorname{mean}_i\|s_i-y_i\|^2,\quad
 D=\|M^TM-I\|_F^2,\quad E=\operatorname{mean}_i\|F_i(z_i)-z_i\|^2,\quad
 G=E_\pi L(s,\pi y)-L.
$$
Here $\pi$ is uniform on the product of all within-stratum label permutations, identity included. For a fixed strict loss ceiling $B$, accept only if $L<B$, $D=E=0$ and $G>0$, with provenance admissible. Evaluate each independent study separately with veto on any failure. For the trainer $M=R$ and $F_i(z)=(h_i+Mz)/2$. The following separation works for general specified feedback, including a simpler fixed-center witness.

**Claim and proof.** Exactly the following are excluded by the three additional algebraic tests.

1. A length defect in any direction of the square adapter. By polarization all lengths are preserved iff $M^TM=I$. A nonzero defect is seen even if the training subspace hides it.
2. Any reported state violating its stipulated fixed-point equation. Each summand is nonnegative. Zero forces all to vanish. A strict contraction additionally gives uniqueness, without certifying the target.
3. Nonpositive within-stratum alignment. For stratum $b$ write $\bar s_b,\bar y_b$ for means there. Each permuted target has mean $\bar y_b$ and total target energy is conserved. Expanding the squares gives
$$
 G=2\operatorname{mean}_i (s_i-\bar s_{b(i)})^T(y_i-\bar y_{b(i)}).
$$
In particular, memorizing a group mean fails. This is invariant to simultaneous row reindexing with stratum membership carried along, and to renaming strata. Reassigning labels alone can change the observed loss and gap, which is the point of the null. Singleton or homogeneous strata supply zero contrast. A positive study mean can hide a negative stratum. No random sampling or exchangeability is needed for this identity. A statistical test would require additional assumptions.

**Sharp rational collision.** One balanced stratum has $y=\pm1$, $x=y e_1$ in three dimensions. Use $W=(-2,-4,0)$ and $F_x(z)=(z+Mx)/2$. Unless specified, supply $z=Mx$. Put $M_0=R\oplus[1]$ using Theorem 1 and $Q=[e_3,e_2,-e_1]$. At frozen identity the score is $-2y$ and $B=L_{\rm frozen}=9$. No trainer norm budget is assumed in this standalone example.

| Candidate | Score | $L$ | $D$ | $E$ | $G$ | Decision |
|---|---|---:|---:|---:|---:|---|
| $M_0$ | $2y$ | 1 | 0 | 0 | 4 | accept |
| $M_0+e_3e_1^T$ | $2y$ | 1 | 3 | 0 | 4 | defect |
| $M_0$ with $z=M_0 x+x_1e_3$ | $2y$ | 1 | 0 | $1/4$ | 4 | residual |
| $Q$ | 0 | 1 | 0 | 0 | 0 | null |

The inflated first column has squared norm two and inner product one with the third, giving $1+2=3$. The displaced third coordinate leaves residual $-x_1e_3/2$. For $2y$ the two permutations have losses one and nine. Thus the entire vector of row losses ties. Dropping any one check admits its matched mutation, including changing $G>0$ to $G\ge0$. Replacing the added unit coefficient by any nonzero rational $a$ gives defects $a^4+2a^2$ or residual energy $a^2/4$, so positive tolerances can miss real violations. This proves strict separation for the declared class, including improvement over the same frozen baseline. It does not rule out deliberately encoding all audit terms into a single number.

**The same collision inside the trainer.** Take $h=\sigma e_1$, $\sigma=\pm1$ balanced, $V=e_1$, $U=t e_2$ in three dimensions, $W=(-64,-1027,0)/2048$, $y=b\sigma$ with $b=509/33920$. These respect the unit bounds. Now $F_h(z)=(h+Mz)/2$ and $M=R(A)$. Solving gives
$$
 z=\sigma(1+3t^2,-2t,0)^T/(1+9t^2).
$$
The choices $t=1/16$ and $t=1/32$ both respect the proved factor bound. Their states for positive sign are $(259,-32,0)^T/265$ and $(1027,-64,0)^T/1033$, with scores $2b$ and zero. At birth the score is $-\sigma/32$ and the derivative along $t$ is $-4 W_2(W_1-b)\ne0$ for the squared loss. Thus both candidates beat the frozen loss $(b+1/32)^2$ with loss $b^2$. Their gaps are $4b^2$ and zero. For the first candidate, changing $M$ to $M+e_3e_1^T$ changes the fixed point to $z+z_1e_3$ by substitution, preserving the score while giving defect three. Keeping $M$ and changing only the state to $z+\sigma e_3$ gives residual energy $1/4$. All four outcomes reproduce the independent vetoes with the actual feedback. These are candidate parameters, with no claim that training selects either.

**Limit.** With $x=(y,y,0)$, the orthogonal columns $[e_3,(3,-4,0)^T/5,(4,3,0)^T/5]$ and the same fixed-center rule give score $2y$ and pass all three checks. At $x=(y,-y,0)$ the score becomes $-2y$. A spurious but aligned feature can pass. Two worlds agreeing on all supplied observations necessarily force the same deterministic decision. The gate certifies conservation, consistency and a finite contrast only. The deployment plan also requires disjoint studies, matched training with scrambled labels and frozen comparators. No certificate here implies downstream competence.
