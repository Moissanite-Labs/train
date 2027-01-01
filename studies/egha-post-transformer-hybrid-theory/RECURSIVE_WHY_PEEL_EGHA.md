# Recursive why-peel for EGHA

This sieve separates a failed implementation, an inadequate resource
budget and an overbroad claim. The [theory](EGHA_POST_TRANSFORMER_THEORY.md)
gives the proofs. The [finite checks](verify_egha_theory.py) exercise
the boundaries and the controls. A passing witness can refute a universal
negative but cannot certify a hardware or learning claim.

## T1: Prototype, vocabulary and failure diagnosis

| Suspected explanation | Strip the label and ask why | Discriminating outcome |
|---|---|---|
| A probabilistic machine forgets deterministic facts | How many different answers must cross the cut, and how is the output scored? | There are $2^k$ possible full words. A full-size deterministic lookup succeeds. Even a randomized channel has a counting limit. A rank-two raw score can still select every class by argmax. |
| Reversible means safe | Which value makes the inverse unique, and which bits are trusted? | A dirty low log bit changes replacement 7 to 6 while passing the code. The inverse restores that dirty bit. Zero the log, hold the controls and check the intermediate row. |
| A local observer can invert anything | Which directions survive the transport? | A null column makes two signals indistinguishable. A nonsingular shear still amplifies inverse noise. An order reversal changes the fitted channel. |
| The guard improves SNR | What loss does the guard inspect? | The guard inspects singular gain. The zero filter has zero gain and discards every signal. Require a separate risk comparison. |
| More capacity is born without shock | Can a gradient, mean, veto or optimizer state change the old step? | The undetached example moves the old coordinate from zero to $1/8$. A closed output latch alone cannot prevent this. |
| Late cosine alone explains poor accuracy | Is there enough reachable range before considering step count? | Two independent columns lose at least two units of squared error for a rotation. Four columns can reach the target and still miss the deadline. |

**Diagnosis.** A disagreement with the ideal graph on a legal event or
with a stated rational recurrence is a bug. Exhausted transcript bits,
a null direction and a missing output axis are capacity failures. Poor
task accuracy with all these checks passing is an empirical failure of
the proposed model or training procedure. These diagnoses call for
different interventions.

## T2: Change basis, precision and representation

1. **Response type.** Ordinary rank of the probability table bounds
   worst success by $1/\lceil N/r\rceil$. Rank of the unnormalized
   score table bounds squared loss against an orthogonal target. Apply
   argmax to $2ij-j^2$ to falsify a direct inference from score rank to
   classification error. Giving the encoder and decoder a common seed
   changes which probability matrix has bounded rank.

2. **Memory representation.** A cycle label needs one logical bit.
   A general row has 128 bits. The code protects four rows and 117
   application bits. The 160-bit log is neither a second codeword nor
   a complete neural checkpoint. A known cycle with a 4,096-bit label
   array is an entropy-matched control, with less storage than the page
   interface. Vary the query from a full lap to one key and the minimax

   problem changes to Hamming distortion under shared randomness.

3. **Norm and coordinates.** Diagonalize the full product by singular
   coordinates and transform measurements and targets with it.
   Replacing a shear by its eigenvalues loses its direction. Scaling
   $\operatorname{diag}(3,1)$ by seven divides absolute inverse power
   by 49 and leaves worst relative power nine. A nonorthogonal basis
   change also requires transporting the metric.

4. **Stored arithmetic.** The exact equilibrium and error ratios use
   integers and fractions. General cosine values appear symbolically in
   the proof. On the rational tail use $\cos(2\pi/3)=-1/2$ and
   $\cos(\pi)=-1$. Recheck actual stored coefficients after rounding.
   At the strict cap, rounding a passing gain upward to equality loses
   strictness. Test $299/1000$ and $3/10$ at the same observer coupling.

5. **Head coordinates.** Replacing a basis by repeated columns changes
   attainable rank even at fixed head count. Allowing arbitrary left
   action or transpose changes the legal algebra. The right ideal
   describes the fixed synthesis interface, while the irreducibility
   result describes the underlying group action.

## T3: Invert the argument and run matched controls

| Hold fixed | Change one factor | Expected observation |
|---|---|---|
| Full word, $N=4,M=3$ | Give both ends shared coins | Private optimal worst success $1/2$ becomes $3/4$. A deterministic decoder with a deterministic encoder misses some word. |
| Three-bit label task, two messages | Score one key under public coins | The pair of opposite centers and a uniform pad achieves error $1/4$. The deterministic-encoder collision bound of $1/2$ no longer applies. |
| Same page and syndrome logic | Single, double or triple fault | Correct all 640 singles, reject all 204,480 pairs. The triple at 0, 1, 10 of zero aliases payload one. Candidate publication rejects even correctable damage. |
| Key and replacement | Change the clean undo slot to a dirty slot | A reversible circuit can implement the wrong update. Test the actual staged row and the full inverse including the log. |
| Same white ensemble and shear | Identity, inverse, ridge at two | Clean errors $13,22,10/9$. Removing the noise reverses the path comparison against exact inversion. |
| Same measurement and moments | Increase coupling from $5/2$ to three | The ridge optimum at two fails. Three passes with error $2071/1849$. |
| Same ridge target and interval | One or two Chebyshev residual steps | One fails the original joint guard. Two pass. An approximate solve needs its own certificate. |
| Same old tangent and normal force | Remove the reaction | The old update leaves the constraint. With reaction three, $(1,-1)$ becomes $(3/4,-3/4)$. |
| Same old rate and initial pair | Refresh only the new rate | The second coordinate changes from $15/16$ to $9/16$ in two steps. Starting instead at $(1,0)$ reverses the first-step absolute comparison. |
| Scalar rates and individually safe incoming gains | Stack both incoming gains on the same old coordinate | The total squared shear $1/2$ exceeds $21/64$. The pairwise tests miss a direction. |
| All 192 rotations and the same deadline | Two refreshed, four shared, four refreshed | Residual energies $17/8,49/16,1/4$. Only the last meets the proposed threshold. |

**Composition test.** A dirty but valid page can feed a stable observer
an incorrect input. A safe direct filter can feed an unsafe augmented
update if an upstream factor is omitted. An expanded system can pass
every norm test and still change a veto through its new output.
For each event compare the integer transcript first, the actual joint
defect second and the old projection including abort decisions third.

Only compare learned outputs after these controls have been separated.
An open latch can change later generated tokens, so trace equivalence
uses common supplied events.

## T4: Tight obstruction and limits of each conclusion

**Information.** Balanced classes attain the private full-word bound.
The convex selection proof forces the same diagonal obstruction without
requiring identical rows. Randomly shifted covered labels attain the
shared bound. The Walsh projections attain the raw-score limits.
The 640-bit lower bound uses all $2^{629}$ payloads and a reliable
decoder. Reducing the service can reduce the width. Perfect reverse

history of unrestricted overwrites needs growing storage. Arbitrary
horizon operation with bounded space uses bounded outstanding depth.

**Observer.** The risk minimum follows from a nonnegative excess
quadratic. The worst singular direction attains the amplification cap.
The equality case has a unit direction and is excluded by strictness.
The ridge-family infimum need not be attained. Clipping singular
coefficients gives the closed-cap optimum over all linear filters.
For correlated noise, rederive the cross-moments. Without the actual

closed-loop matrix a guard on the isolated reader is insufficient.
An infinite sequence of strict contractions needs a uniform margin for
the stated geometric estimate.

**Birth.** Eliminating the new variable gives both necessity and
sufficiency for one-step contraction. Using the transposed defect on
the wrong side admits an expanding input with excess $15/112$.
Zero shock is a projected-transaction statement. Holding both rates at
zero preserves the state and supplies no strict contraction. The
homogeneous deficit ratio cancels only a common forcing or zero old

error. The projection floor $4-d$ is attained by $P_U Q$. Thus the
deadline and the missing-rank obstruction are independently testable.

**FALSE_BEDROCK_SUSPECT · NO_FORCED_LINK.** Learned routing accuracy,
a natural medium's noise covariance, actual memory pressure, device
latency, a two-head versus four-head accuracy jump and optimization
outside the detached surrogate remain unmeasured. The next admissible
claims require the held-out, resource and safety gates of §4. No device
experiment was performed in this proof pass.
