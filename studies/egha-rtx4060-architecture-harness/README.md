# Equilibrium graph hybrid architecture harness

A streaming architecture pairing an exact protected graph with a bounded neural state. The graph answers authorised queries with zero accepted error under a stated fault contract. The neural component scores a transformation of a previously committed fact. A classifier error cannot change a binding or authorise a command.

**NO_FORCED_LINK.** The proofs concern exact operators and an explicit storage contract. CPU tests check rational instances, fault handling and allocation arithmetic. No accelerator run, measured memory fit, learned recall, language perplexity, power or throughput result enters these claims.

## Contents

- [Specification](EGHA_MODEL_ARCHITECTURE_SPEC.md): operators, proofs, memory bounds and the preregistered experiment

- [Operational sieve](RECURSIVE_WHY_PEEL_EGHA_ARCH.md): why each guarantee needs a separate test

- [Independent audit](EGHA_ARCH_ADVERSARIAL_AUDIT.md): adversarial review of shapes, gradients and isolation

- [Receipt](EGHA_ARCH_RECEIPT.md): verification outcomes and stdout fingerprints

- [Module](egha_hybrid_model.py): reference implementation, standard library only

- [Primary verifier](verify_egha_model_arch.py): deterministic architecture regressions

- [Independent verifier](verify_egha_model_arch_independent.py): rational and bit-level checks

## Verification

All three entries passed under `-I -B`, `-I -O -B` and `-I -B -W error`. Per entry, stdout was byte-identical across all flag combinations, exit status was zero, stderr was 0 B and no bytecode cache was written.

The checks also pass in a detached directory without the reference tree.

```sh
python3 -I -B egha_hybrid_model.py --mode cpu-verify
python3 -I -B verify_egha_model_arch.py
python3 -I -B verify_egha_model_arch_independent.py
sha256sum -c SHA256SUMS.txt
```

CPU verification is exact and complete. A GPU training pass on the target consumer card is queued behind host resource guards and preregistered kill rules. Device training, measured peak memory, learned quality, energy and throughput remain unmeasured.
