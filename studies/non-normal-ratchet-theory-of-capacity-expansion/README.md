# Non-Normal Ratchet Theory of One-Way Active Channel Capacity Expansion

Exact rational-arithmetic proofs that adding new channels with one-way coupling (old feeds new, new sends nothing back) creates a block-triangular non-normal operator whose stability is governed by a determinant identity, not by its eigenvalues. Four pure-stdlib Python scripts verify every claim in exact integer and fraction arithmetic.

## The core identity

When a new channel block is added with weight structure `W_o[old,new] = 0` and `W_o[new,old] = S` (one-way active: the new block receives from the old but does not send back), the linearised update operator takes the block-triangular form:

```
A = [[ r_old,  0    ],
     [ S,      r_new ]]
```
The exactly-zero top-right block means the new channels cannot shock the old task at birth. Paired with anisotropic elastic melting (differential retention rates `r_old != r_new`, corresponding to differential learning rates), this is the block-triangular non-normal ratchet. The bandpass dwell operator determinant:

```
det(I - A^T A) = (1 - r_old^2)(1 - r_new^2) - S^2
```

gives the exact safety ceiling. When this exceeds zero and both retention rates are below 1, the operator is strictly contractive. When it falls below zero, transient growth occurs even though every eigenvalue lies inside the unit disk.

## What the proofs show

**Naive-freeze degradation.** Setting the old-block learning rate to zero forces `r_old = 1`, which collapses the ceiling to zero. No nonzero coupling is safe. The old-block error never decays; the loss floor is exact and permanent.

**Late-cosine birth tax.** The incoming signal gain `b_k = S * Delta_k` is a single-peaked sequence in `k`. If a decaying schedule (for example cosine annealing) closes the recalibration window before the gain crosses threshold, the new channel never activates, even though the initial coupling `S = b_1` is order 1.

The obstruction is visible directly in the operator spectrum: the peak gain step `k_*` and the window boundaries are exact rational numbers.

**Differential learning rates help conditionally.** Raising the new-block rate above the old-block rate increases total signal transfer, but only inside the safety ceiling. The gain is symmetric under swapping the two rates, so there is no universal win; the advantage depends on what is held fixed and must be paid for with a tighter ceiling.

**Unguarded high shear blows up.** An update matrix with spectral radius below 1 can still exhibit transient norm growth when the non-normal coupling is too strong. The Sylvester guard (positive definiteness of `I - A^T A`) is the correct stability criterion, not the spectral radius. A concrete 4x4 toy shows exact transient blow-up `max_k ||e_k||^2 = 85289/3200 > 20 = ||e_0||^2` despite `rho(M) < 1`.

## Verification

Four scripts, all pure stdlib, all exact `int`/`Fraction` arithmetic, zero floats, zero bare `assert` statements:

| Script | Checks | Role |
|--------|--------|------|
| `verify_expansion_ratchet_theory.py` | 18/18 | Theorem proofs: power formulas, determinant identity, Sylvester ceiling, bandpass windows, differential-gain closed forms |
| `verify_expansion_ratchet_sim.py` | 92/92 | Discrete simulation: zero-shock isolation, wake-up saddle break (exact O(1) vs O(eps^2)), trap toys, percolation-mass threshold |
| `verify_expansion_ratchet_independent.py` | 21/21 | Independent oracle: zero shared code, matched null for every claim, falsification witnesses |
| `verify_expansion_ratchet_attacks.py` | 26/26 | Adversarial recomputation: attacks every substantive claim from scratch with zero shared code |

All four scripts produce byte-identical stdout across three interpreter modes (`python3 -I -B`, `python3 -I -O -B`, `python3 -I -B -W error`), exit 0, emit 0 bytes on stderr, and create no `__pycache__`.

## Boundaries (NO_FORCED_LINK)

These are exact results about linear operators over the rational numbers. Nothing here asserts, implies, or evidences any property of nonlinear GPU training dynamics. Any bridge from these operator facts to a nonlinear trainer is a separate empirical claim and is explicitly not made in this directory.

## Files

- `EXPANSION_NON_NORMAL_RATCHET_THEORY.md`: full theorem statements and proofs
- `EXPANSION_RATCHET_SIM_STUDY.md`: simulation benchmark details and results
- `RECURSIVE_WHY_PEEL_EXPANSION_RATCHET.md`: false-bedrock sieve (T1-T4) that validated every claim, including falsified rival ceilings and the repaired vacuous-check findings
- `SHA256SUMS.txt`: integrity hashes for all files in this directory
