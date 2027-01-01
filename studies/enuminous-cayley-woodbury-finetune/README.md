# Rotation and equilibrium fine-tuning

This study proves deterministic theorems about a rotation adapter for neural network fine-tuning, then tests finite consequences with exact rational arithmetic on CPU. The adapter uses a Cayley chart to parameterise orthogonal matrices and a Woodbury factorisation for low-rank training.

Three results matter: every nonzero skew direction wakes at first order, a spectral stability barrier separates strict from contact equilibria, and a finite audit separates specified shortcut violations.

**NO_FORCED_LINK** applies throughout. The mathematical constructions are new and are not attributed to any source author. No claim is made about generalisation, performance, energy use, or transfer to real workloads.

## Contents

| File | Purpose |
|------|---------|
| [ENUMINOUS_OPERATOR_EXCAVATION.md](ENUMINOUS_OPERATOR_EXCAVATION.md) | Source operator readings with evidence limits |
| [ENUMINOUS_MODEL_FINETUNE_THEORY.md](ENUMINOUS_MODEL_FINETUNE_THEORY.md) | Theorems: Cayley tangent, stability barriers, shortcut separation |
| [RECURSIVE_WHY_PEEL_ENUMINOUS_FINETUNE.md](RECURSIVE_WHY_PEEL_ENUMINOUS_FINETUNE.md) | Why three independent checks are needed |
| [ENUMINOUS_FINETUNE_ADVERSARIAL_AUDIT.md](ENUMINOUS_FINETUNE_ADVERSARIAL_AUDIT.md) | Adversarial review of scope and limitations |
| [ENUMINOUS_FINETUNE_RECEIPT.md](ENUMINOUS_FINETUNE_RECEIPT.md) | Verification receipt with stdout hashes |
| [enuminous_finetune_spec.py](enuminous_finetune_spec.py) | Reference implementation and deployment plan |
| [verify_enuminous_finetune.py](verify_enuminous_finetune.py) | Primary finite checks |
| [verify_enuminous_finetune_independent.py](verify_enuminous_finetune_independent.py) | Independent verifier with separate source pins |
| [SHA256SUMS.txt](SHA256SUMS.txt) | Checksums for all deliverables |

## Verification

All three Python scripts pass standalone under Python 3.10 or newer. Each was run in three modes: `-I -B`, `-I -O -B`, and `-I -B -W error`. All exits were zero, stdout matched byte for byte across modes, stderr was 0 B, and no bytecode cache was written.

Only rational CPU fixtures ran. No GPU training, proof build, checkpoint, or measured performance claim is made. A GPU benchmark is queued but has not been executed. The deployment plan allocates 4,782,345,216 bytes below a strict 13/2 GiB cap; real memory, energy, and held-out gains remain open.

## Usage

Run any script directly:

```sh
python3 -I -B enuminous_finetune_spec.py
python3 -I -B verify_enuminous_finetune.py
python3 -I -B verify_enuminous_finetune_independent.py
```

The independent verifier skips source fingerprint checks when the `refs/` directory is absent. All mathematical assertions run unconditionally.
