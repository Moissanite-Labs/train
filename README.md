# SiliTrain

This library implements evolution strategies (ES), frozen-prefix reuse,
valve updates and calibration for quantized and recurrent neural networks.
The core runs on Python 3.11+ with the standard library.

## Exact paired-query experiments

[Derivations, limits and reproduction instructions](WHY_ANALYSIS.md) cover
rational moment matrices, prefix and valve certificates and a standalone
C11 implementation. Run `make cert` for the full CPU suite, `make mutations`
for fault injection and `make bench-es` for local timing. The native tests
require a compiler with 128-bit integers and sanitizer support.

---

## Architecture Overview

```text
+-------------------------------------------------------------------------+
|                           silitrain Pipeline                            |
+-------------------------------------------------------------------------+
| 1. Prefix-Hoist Cache (es_core.py)                                      |
|    Capture frozen early layers once -> replay suffix layers across 2*P  |
|    antithetic ES members at 0.0 exact drift:                            |
|      - Pre-norm   (L0..9 / 28L)      1.564x suffix speedup              |
|      - Recurrent  (L0..5 / 24L)      1.345x loop-core hoist speedup     |
|      - Sandwich   (L0..9 / 35L)      1.266x suffix speedup              |
+------------------------------------+------------------------------------+
                                     |
                                     v
| 2. Zero-Backprop Estimators & Adapters (es_core.py, valves.py)          |
|    - Plastic-Ratio Phi_d QMC + D4 24-cell spherical design + Rademacher |
|    - LOO-ROLL single-eval variance-reduced ES gradient estimator        |
|    - +0 B in-loop FT-PIWL A_16 lattice updates w/ rail anti-windup      |
|    - Pre-Norm vs Sandwich-Norm functor adapters: H1 KV-hub (46 linears),|
|      H2 calm-valve (valve_sigma=0.0005, 84 tensors), native L10..26     |
|      continuous valves (87,040 params), & [6..17] 168-controller        |
|      full-orbit Loop-ES (0 modified bulk experts)                       |
+------------------------------------+------------------------------------+
                                     |
                                     v
| 3. Disjoint Calibration & Stability Gates (calibration.py)              |
|    - DisjointSplitRegistry (fail-closed zero cal/val/test/ood overlap)  |
|    - LoopCD-Hidden h' = h_R + omega(h_R - h_b) (1.000x FLOPs + outlier  |
|      channel guard)                                                     |
|    - Double-GS QR keep-subspace projector (<= 1e-7 leak) + FP-Solve     |
|    - Riccati-Cayley contractive orbit damper (rho < 0.6180)             |
|    - Pareto norm-gated adaptive halting calibrator & OOD clamp rollback |
+------------------------------------+------------------------------------+
                                     |
                                     v
| 4. Deterministic Evaluation Contracts (eval_harness.py)                 |
|    - Explicit BOS guard (prevents missing-BOS perplexity collapse)      |
|    - Exact token-weighted cross-entropy NLL & PPL                       |
|    - AST + Fraction-exact Countdown and GSM8K splits & verifiers        |
|    - Seeded paired bootstrap CIs & exact paired sign-flip tests         |
+-------------------------------------------------------------------------+
```

---

## Core Modules

| Module | Key Components | Verification Scope |
|---|---|---|
| [`silitrain/es_core.py`](silitrain/es_core.py) | `rademacher_antithetic_pairs`, `gaussian_antithetic_pairs`, `plastic_phid_qmc_pairs`, `d4_24cell_pairs`, `loo_roll_gradient`, `PrefixHoistCache`, `verify_prefix_hoist_exact`, `ft_piwl_step`, `run_seeded_es_optimization` | Pure-CPU exact `0.0` hoist drift, `A_16` SECDED parity, deterministic snapshot rollback |
| [`silitrain/valves.py`](silitrain/valves.py) | `AdapterSubspaceSpec`, `pre_norm_block_step`, `sandwich_norm_block_step`, `ValveControllerState` | Exact `46`/`47`/`51`/`168` subspace tensor accounting, `layer_scalar` floor & calm KL hinge |
| [`silitrain/calibration.py`](silitrain/calibration.py) | `DisjointSplitRegistry`, `evaluate_ood_clamp`, `loopcd_hidden_extrapolate`, `double_gs_qr_basis`, `project_keep_subspace_dgs`, `solve_fpsolve_exact_nullspace`, `calibrate_riccati_cayley_step`, `calibrate_adaptive_halting` | Fail-closed leakage rejection, `<= 1e-12` double-GS leak, `rho < 0.6180` contraction |
| [`silitrain/eval_harness.py`](silitrain/eval_harness.py) | `validate_bos_guard`, `encode_with_explicit_bos`, `enforce_batch_bos`, `compute_token_weighted_nll`, `build_disjoint_countdown_splits`, `verify_countdown_completion`, `verify_gsm8k_completion`, `paired_bootstrap_ci`, `exact_paired_sign_flip_p` | Fail-closed BOS trap, exact `Fraction` arithmetic & token weighting |
| [`silitrain/cli.py`](silitrain/cli.py) | `silitrain selftest`, `silitrain check-splits`, `silitrain calibrate-halt` | Reproducible CLI entrypoint verified across 3 isolated Python modes |

---

## Quick Start & Verification

```bash
# Optional editable install (zero runtime dependencies)
python3 -m pip install --no-build-isolation --no-deps -e .

# Run CLI selftest
silitrain selftest --json

# Run full 3-mode isolated CPU parity suite (-I -B, -I -O -B, -I -B -W error)
make test-3mode
make clean
```

### Disjoint calibration and LoopCD extrapolation

```python
from silitrain import (
    assert_disjoint_splits,
    calibrate_riccati_cayley_step,
    loopcd_hidden_extrapolate,
    project_keep_subspace_dgs,
)

# 1. Fail-closed split disjointness
assert_disjoint_splits({
    "cal": [{"nums": [2, 3, 5, 7]}],
    "test": [{"nums": [4, 6, 8, 9]}],
})

# 2. LoopCD-Hidden pre-coda extrapolation with outlier-channel guard
extrap = loopcd_hidden_extrapolate(
    h_base=[1.0, 1.0, 1.0, 1.0, 1.0, 100.0],
    h_recurrent=[2.0, 2.0, 2.0, 2.0, 2.0, 100.0],
    omega=0.3,
    outlier_rms_thresh=2.0,
)

# 3. Double-GS QR keep-subspace projection + Riccati-Cayley damping
step = calibrate_riccati_cayley_step(
    h_prev=[1.0, 0.5, 0.2, 0.1],
    f_raw=[1.5, 0.8, 0.3, 0.15],
    prev_delta=[0.8, 0.4, 0.2, 0.1],
    q_keep=[[1.0, 0.0, 0.0, 0.0]],
)
```

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
