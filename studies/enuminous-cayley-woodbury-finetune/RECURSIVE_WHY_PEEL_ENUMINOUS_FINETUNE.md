# Why the adapter needs three different checks

The [source audit](ENUMINOUS_OPERATOR_EXCAVATION.md) separates recorded operators from new definitions. The [proofs](ENUMINOUS_MODEL_FINETUNE_THEORY.md) give the quantified results. The [primary checks](verify_enuminous_finetune.py) and [independent checks](verify_enuminous_finetune_independent.py) test finite consequences. Each question below first locates the mechanism, then changes its representation, tries to break it and states exactly where the inference stops.

## 1. Why can an unchanged initial output have a usable gradient?

**T1. Prototype or structure.** A zero residual in the forward pass says nothing by itself about the derivative. The pilot starts one factor at zero. That removes the gradient through the other factor at birth. Initializing both factors to zero would erase both paths.

**T2. Change the representation.** Differentiate $R(I+A)=I-A$ at zero. For a skew perturbation $H$ the response is $-2H$. Pulling back to a fixed frame gives $-2(C-C^T)V$ for incoming matrix adjoint $C$. The equilibrium solve has the same first variation. A readout that rotates in tandem can cancel the entire observable change.

**T3. Try to falsify.** Keep $x=e_1$ and vary $U$ along $e_2$ with $V=e_1$. Switching the incoming vector from $e_2$ to $e_1$ changes the slope from $-2$ to zero. Switching $R$ to $R^T$ preserves the Gram matrix yet reverses the sign of the live slope. The ordered equation catches the reversal.

**T4. Stop at the actual derivative.** **T4_CERTIFIED_BEDROCK** covers zero shock and the exact tangent test. **FALSE_BEDROCK_SUSPECT** applies to any guarantee of a nonzero task gradient without the sample, readout and trainable subspace. The trainer kills an inert candidate. A deliberately scrambled arm may legitimately have zero gradient.

## 2. Why can an isometry destabilize a depth stack?

**T1. Prototype or structure.** Right multiplication by an orthogonal matrix preserves a single layer's gain. The maximizing direction presented to its neighbor can change. Feedback uses the resulting product repeatedly.

**T2. Change the representation.** For a serial stack switch one factor at a time and retain the two ordered products on its sides. For a coupled state use the full triangular step. The two discounted Stein forms sum energy along forward and transpose paths. A uniform bound requires the same constant at every discount and every depth.

**T3. Try to falsify.** Alternating the two square-zero matrix units gives product norm one. Adding one third of each base attains error $(4/3)^L-1$. Conversely, rotating the shear $N$ in Theorem 2 gives $\det(I+NR)<0$, so an initially stable spectrum can become unstable. The coupled shift with retention $1/2$ and link $2/3$ passes every neighboring two-block test and fails at three blocks. At that depth the unit discounted cap passes at $2/3$ and fails at $1/3$.

**T4. Stop at the composed map.** **T4_CERTIFIED_BEDROCK** covers the ordered bounds, the exact two-block determinant and the uniform test with all its quantifiers. An isolated gain check or discount is **FALSE_BEDROCK_SUSPECT**. In the proposed head the recurring part is exactly $R/2$. There is no global stability claim for the frozen nonlinear decoder.

## 3. Why does a shrinking residual sometimes accompany a bad update?

**T1. Prototype or structure.** The raw fixed-center map can stabilize at the wrong center. Finite search can improve a development score without shrinking any parameter distance. A moving center adds a fresh error at each step.

**T2. Change the representation.** In a fixed affine map, state differences, fixed-point errors and successive residuals all propagate through $T$. Test $P-T^TPT$ in the declared metric. For an outer gradient update use its secants. For the exact objective, implicit differentiation of $(2I-R)z=h$ and the adjoint of the small solve give the same gradient. Ridge curvature offsets the negative curvature of the unregularized score.

**T3. Try to falsify.** At outer curvatures one and three, steps $1/2,2/3,1$ give contraction, contact and growth. The shear expands $e_2$ by squared factor $65/4$ in Euclidean coordinates yet contracts in $\operatorname{diag}(1,64)$. That metric fails for the guarded rotation. Switching metrics hides the failure. Removing the ridge permits curvature $-16$ at birth on a signed example. The source's damped scalar iteration also has derivative one at zero even after three steps.

**T4. Stop at the frozen objective.** **T4_CERTIFIED_BEDROCK** covers the common inner squared factor $1/4$ and the full-batch outer squared factor at most $49/64$ under the specified unit bounds. The [independent audit](ENUMINOUS_FINETUNE_ADVERSARIAL_AUDIT.md) tightens the outer factor. **FALSE_BEDROCK_SUSPECT** applies to inferring accuracy from convergence or applying the same guarantee to an arbitrary optimizer, changing labels or a drifting batch.

## 4. Why can a lower conditional risk still fail the safety test?

**T1. Prototype or structure.** Center the same observations and targets with the same accepted side information. Changing the information set changes the competitor. Restoring amplitude also restores noise.

**T2. Change the representation.** Completing the risk square around the normal-equation solution isolates the cost of each decoder. A separate Gram inequality bounds amplification of every unit disturbance after the actual downstream map.

**T3. Try to falsify.** For $o=s/2+n$ with unit signal variance and centered uncorrelated noise, change the noise variance from $1/24$ to $1/12$ to $1/2$. The inverse goes from winning to tying the raw observer to losing against both raw and zero. Its gain remains two. A rotation after inversion leaves that gain unchanged.

**T4. Stop at the supplied moments and cap.** **T4_CERTIFIED_BEDROCK** covers the strict risk crossover and the gain veto. Treating a rotation as a denoiser is **FALSE_BEDROCK_SUSPECT**. The default training protocol omits inversion.

## 5. Why can every observed row loss match a shortcut?

**T1. Prototype or structure.** A squared error forgets the side of the target. A readout can also ignore an entire coordinate. A scalar score cannot reconstruct either missing distinction from the loss vector alone.

**T2. Change the representation.** Check the full Gram defect, the evaluator's fixed-point residual and twice the within-group score-target covariance. The last quantity equals the mean loss under all matched label permutations minus observed loss. Simultaneous row reindexing keeps the decision. Shuffling labels alone can reverse it.

**T3. Try to falsify.** Keep loss one on each signed row. Add an invisible third coordinate to the map, displace only the reported state, or rotate to a null score. Each mutation violates exactly one extra gate. The same construction works under the trainer feedback with target magnitude $509/33920$ and two bounded parameter choices. A separate proxy swap passes all tests on the original rows and fails after the correlation reverses. A duplicate origin, a bridge of shared keys or an exact comparator tie also vetoes review.

**T4. Stop at the observed equivalence classes.** **T4_CERTIFIED_BEDROCK** covers strict separation of the three declared failures. A positive pooled gap can hide a negative stratum. **FALSE_BEDROCK_SUSPECT** applies to universal shortcut detection or independence inferred from distinct names. New environments and verifiable provenance are needed.

## 6. Why is a device budget still an open question?

**T1. Prototype or structure.** The reference program uses rational matrices and small batches. The later device implementation will use bounded precision and stream frozen features. Field-operation counts omit denominator growth, memory fragmentation and runtime workspaces.

**T2. Change the representation.** Two thin factors reduce a width-512 solve to order 16. The chart has 4,096 trainable scalars and 4,060 effective directions. The exact update bounds the factor norm by $1/16$. The [execution plan](enuminous_finetune_spec.py) totals 4,782,345,216 bytes, leaving 2,196,976,640 bytes below the strict cap. Power samples converted by trapezoids estimate energy only over covered intervals.

**T3. Try to falsify.** Parallel factors can give $A=0$ with arbitrarily poor reduced conditioning outside the trained ball. The mock meter integrates three samples to $37/2$ joules and rejects an excessive gap. A reading exactly at the memory limit fails. A positive device tolerance can miss a nonzero rational defect. Exact summation of stored scores cannot undo earlier rounding.

**T4. Stop before measurement.** **OPEN_BOUNDARY** and **NO_FORCED_LINK** apply to peak memory, runtime, power, effective precision, held-out improvement and transfer. Neither a GPU run nor a proof build was performed. The arithmetic fixtures test a future decision procedure. They do not authorize promotion.
