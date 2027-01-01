# Why each guarantee has a separate test

The [architecture](EGHA_MODEL_ARCHITECTURE_SPEC.md) gives the operators and proofs. Run the [primary verifier](verify_egha_model_arch.py) beside the module and the [independent verifier](verify_egha_model_arch_independent.py) separately. The stages below specify the object at T1, its computable representation at T2, a matched falsification at T3 and the decision at T4.

## Why can a late head match the budget and still be unsafe?

**T1.** Compare the sum of squared parameter increments over one entire plan for each existing head against the tail for a new head. The birth update belongs to the tail. Never substitute the final distance from initialization or loss improvement.

**T2.** Normalize each head direction jointly over its gain and synthesis columns. Sum the squared samples and reduce the full-to-tail fraction. Test both integer square roots by squaring back. For every active pair compute the two strict minors after recalibrating the elastic stiffness. A schedule ending at zero has a hold.

**T3.** At the linear cut 7 of 13, continuous integration predicts squared ratio 2197/216 instead of 9. On the held cosine, the shared tail leaves 1/64. Clip the new rate to the old peak, perturb the root by 1/1024, or use first moments. Each breaks parity. Linear 24 cut at 23 has root 70 yet fails the joint determinant. Fix the curvature and move only the shear to cross the guard.

Fix the shear and withhold the melt to cross it again.

**T4.** Admit positive matched mass with a rational root and strict joint margin. Reject empty, irrational or unsafe plans. The linear and held-cosine witnesses give 3 and 8. Require the separate floating experiment to report per-head energies and reject deviations over one percent. A training advantage requires held-out evidence.

## Why does zero shock need a separate wake-up loss?

**T1.** Protect the committed graph, old trajectory and public logits at a closed latch. The private objective has a different job. It must move an incoming parameter on the very first backward pass.

**T2.** Project the tick onto the old coordinates. The upper row has no new-state term. Induct on the projected event state with separate clocks, copies and gradients as appropriate. Take centered differences of the quadratic private loss. The main derivative is zero and the incoming derivative is -1/8 per coordinate. The trigger is a detached teacher at the saved anchor.

**T3.** Inject a reverse coupling of $2^{-40}$ with a zero initial new state. It escapes a single tick but changes the second old output by $2^{-43}$. Open a nonzero private readout to change the public loss. Initialize at the teacher to lose wake-up. Allow teacher gradients to leak 1/16 into an old coordinate. A late veto after writing must still restore the byte image and continuous snapshot.

**T4.** Require exact projected trace equality and zero public loss difference in the rational controls. Gate numerical birth on unchanged old tensors and check the first gradient separately. Keep old clipping, optimizer moments and random draws isolated. No equality to an open proposal or to an unmatched old schedule follows.

## Why can a stable rotation still need a depth guard?

**T1.** The rotation, the damped coupled state and the changing event drive are three operators. Only the first preserves lengths. A new lane can amplify a disturbance from the old lane.

**T2.** Test the Woodbury result against the dense skew equation and its Gram identity. Bound the joint tick by the triangular norm majorant with both the solve allowance and incoming link. Compute the leading minors at gain 15/16 and solve both discounted Stein equations. The uniform power estimate comes from the common contraction margin. Separately propagate changes of drive through the clamped serial blocks.

**T3.** Increase only the link to one. The retentions are unchanged but the joint defect fails. A neighbor-only chain test also misses the three-coordinate gain $74/36>2$. Transposing a single Stein form cannot substitute for solving the adjoint equation. Regress both residuals at multiple discounts and all three settling counts.

**T4.** Check the measured residual and actual incoming envelope on every numerical forward. Refuse a solve indicator above 1/32. The exact bound assumes accurate arithmetic in the residual and remaining products. Rounded trajectories, arbitrary feedback or a modified coupling require a fresh certificate.

## Why can exact graph storage survive repeated overwrites?

**T1.** Supply a trusted address, an authorized value, a fixed-length transfer and a clean undo slot. Keep authoritative replies separate from speculative predictions.

**T2.** Decode the 640-bit page into a private buffer. Read by XOR and uncompute. Retain exactly the preceding row and address in a 160-bit stack entry. Use depth for occupancy. Reverse writes last in, first out. A late veto discards the proposed carry as well.

**T3.** Exercise every single substitution and every distinct pair. Three flips at 0, 1 and 10 silently change zero to a valid payload one. Test a wholly zero live record, a dirty slot, repeated keys, a full stack, a partial page, a bad successor and rejection during rollback. Compare page, log, prior reply, clock and state before and after a failed transition.

**T4.** Publish no result after a veto. Within the fault assumptions every accepted answer matches the authorized table. Otherwise stop or restore from a trusted copy. Valid encoding alone supplies no authority. Reversing a write requires its retained entry.

## Why is recovery quality independent of exact recall?

**T1.** The row answers an exact question. A centered residual pair traverses an ordered shear with additive noise. The target of the recovery experiment is the clean residual itself.

**T2.** Solve the ridge normal equation and enumerate the same 64 signal and noise sign outcomes for all readers. Check both risk and gain. The expected squared errors for raw, recovered and conditional-mean readers are 13, 10/9 and 2.

**T3.** Reverse the factors to double the shear, or set noise to zero to make exact inversion unbiased while the ridge reader retains bias. Replacing a corrupted label by a different valid codeword also defeats any inference from parity to semantic correctness.

**T4.** The risk optimum is conditional on the moments. On actual taps require lower paired recovery error at every tested depth and seed. Treat task accuracy as an additional test.

## Why can the core stay fixed while total memory grows?

**T1.** Count all resident positions, both K and V, all streams, full-width cache entries and the packed graph even when its bytes stay on the host. Keep rolling carries separate from training activations.

**T2.** Round graph pages up per stream and charge stack and control. Hold chunk length fixed. The independent sweep covers every integer length 8192 through 262144. Check the last fitting dense floor and its successor, then repeat without charging weights. For recall, count messages at a cut and construct two prefixes that collide after suffix-only retention.

**T3.** Drop V and a false fit appears at 262144. Round pages down and a single appended row goes uncharged. A shorter retained prefix can give identical stored data for two different query answers. Full-context cache values may encode earlier facts, so the suffix-only collision argument cannot be transferred to such states automatically.

**T4.** The protected plan peaks at 4852850704 bytes. The specified dense weight-plus-cache floor first exceeds 8 GiB at 174376. Only the core parameters and persistent neural state stay fixed. Check measured device usage independently. Refuse a hardware claim if telemetry or peak accounting is missing.

## Why are the controls needed before promotion?

**T1.** A runnable harness is a proposal for an experiment. A quick arithmetic check says nothing about throughput or training success.

**T2.** Use the same draws and initial parameters for old-only, shared-rate, balanced and scrambled-label runs. Freeze train and test key ranges, preserve the training label histogram in the null, and score the unmodified held-out labels at every depth. Keep power integration and elapsed time in the raw log.

**T3.** Reject changed null inputs, scrambled evaluation labels, a higher-memory device variant, an unexpected process, temperature or memory breach, missing completion row or failed replay. Do not select only a winning seed or depth.

**T4.** Promote only on all preregistered comparisons and safety gates. Treat a completed rejection separately from an incomplete run. The exact release ends at conditional mathematics and CPU parity. **NO_FORCED_LINK** to measured VRAM, energy, throughput, perplexity or learned generalization.
