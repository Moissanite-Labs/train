# Equilibrium-Graph Hybrid Architecture

Exact finite proofs and rational-arithmetic verifiers for a stream processor combining a protected logical graph, a regularised analogue observer, and a detached growth mechanism. Three theorems cover retrieval capacity, observer gain ceilings, and zero-shock capacity birth. Two independent verifiers exercise every finite witness. No device run, no trained model, no measured throughput.

## Files

| File | Purpose |
|---|---|
| `EGHA_POST_TRANSFORMER_THEORY.md` | Full proofs of the three theorems and the prototype design |
| `RECURSIVE_WHY_PEEL_EGHA.md` | Adversarial sieve separating implementation bugs, capacity limits, and empirical failures |
| `EGHA_POST_TRANSFORMER_AUDIT.md` | Independent audit with negative controls and limit statements |
| `EGHA_THEORY_RECEIPT.md` | Reproducibility record with stdout digests |
| `verify_egha_theory.py` | Primary exact-arithmetic verifier |
| `verify_egha_theory_independent.py` | Independent second implementation |
| `SHA256SUMS.txt` | Release manifest |

## Verification

Both verifiers use only integer and rational arithmetic from the standard library. Each exits zero with empty stderr and writes no bytecode cache. Stdout is byte-identical across `-I -B`, `-I -O -B`, and `-I -B -W error`.

```bash
python3 -I -B verify_egha_theory.py
python3 -I -B verify_egha_theory_independent.py
```

## NO_FORCED_LINK

The theorems are exact algebraic and combinatorial statements proved over finite witnesses and rational arithmetic. They establish retrieval bounds, observer gain ceilings, stability windows, and representation thresholds.

No GPU perplexity, wall-clock throughput, device memory peak, or trained-model accuracy has been measured. The 4,608 MiB allocation is a paper plan against a 6,144 MiB limit. Learned routing accuracy, natural-medium noise covariance, and optimisation outside the detached surrogate remain unmeasured. Nothing here implies a hardware fit or a language-model advantage.
