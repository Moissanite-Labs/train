# Weight-Space Surgery, Spectral Whitening, and Compositional Holonomy Certificates

Linear parameter edits, spectral whitening, and multi-layer affine intertwiners obey exact algebraic laws at a fixed layer interface, yet each breaks silently under routine operational stresses unless the composition order and calibration domain are constrained together. Removing benign covariance drift before applying a sparse gate mask leaves residual leakage because diagonal element masks do not commute with dense projection; fitting an inverse square root to undersampled calibration frames amplifies nuisance variance above the signal margin; and applying any positive-definite whitener to an indefinite metric hits a structural determinant obstruction. This package pairs **`579` standalone Pure-`Init` Lean `4.36.0` theorems** (`0` Mathlib, `0` `Classical.choice`, `0` `sorryAx`, `6/6` `leanchecker --fresh` exit `0`) with exact-rational ($\mathbb{Q}$) and floating-point Python verifiers across four complementary layers.

---

## Package Inventory

| Component | Path | Formal Lean `4.36.0` Theorems | Executable Verification |
|---|---|---|---|
| **Representation Collapse & ZCA Whitening** | [`pr_collapse_whitening/`](pr_collapse_whitening/) | `264` (`PRCollapseWhiteningCert.lean`, `{[], propext, Quot.sound}`) | Exact-$\mathbb{Q}$ oracle + `64`-D synthetic retrieval (`8` seeds, `6` R5 controls, `14` unit tests) |
| **Sparse Orthogonal Gate & Transported Whitener** | [`orth_gate_white/`](orth_gate_white/) | `148` (`OrthGateWhiteCert.lean`, `{[], propext, Quot.sound}`) | Exact-$\mathbb{Q}$ oracle + paired `128`-D / `64`-D gate braid (`5` seeds, `12` R5 controls) |
| **Affine Intertwiner Holonomy & 4-Bit Witness** | [`weight_space_holonomy/`](weight_space_holonomy/) | `167` (`WeightSpaceHolonomy.lean`, literal `[]` empty axioms, `13/13` AST locks) | Isolated `lake build` + `VerifyAxioms` + `leanchecker --fresh` |
| **Constrained LoRA Surgery & Covariance-Centered Braid** | [`lora_surgery_and_braid/`](lora_surgery_and_braid/) | — | Exact-$\mathbb{Q}$ oracles + `40,320` paired `128/256`-D LoRA probes + spherical `MC=16,384` braid (`27` unit tests, `23` negative controls) |

---

## 1. Representation Collapse, Shrinkage Boundaries, and Krein Obstructions (`264` Theorems)

Because participation ratio (`PR`) collapses toward `1..k` when dominant spike modes absorb spectral energy, unwhitened cosine matching inverts positive margins into negative margins even when the underlying concept vectors remain linearly separable ([`PRCollapseWhiteningCert.lean`](pr_collapse_whitening/PRCollapseWhiteningCert.lean)).

- **Exact Bounds & Thresholds (`PRCollapseWhiteningCert` + Exact $\mathbb{Q}$):** Proves `1 <= PR <= d`, equality at `d` iff the positive spectrum is isotropic, spiked collapse rates, and exact `W_white` restoration (`PR = d`) under uniform scaling and permutation invariance. Exact rational witnesses establish `PR = 67,081/8,059 ≈ 8.3237 > 6` at `(d=64, k=5, alpha=40)` versus `654,481/112,559 ≈ 5.8146 < 6` at `alpha=150`, and `3.020366` at `(64, 3, 6000)`. In Lean (`(x8, cpos8, cneg8)`), whitening restores cosine margin `+581,769/609,725 -> -327/3,536 -> +581,769/609,725`; the Python exact-$\mathbb{Q}$ oracle separately verifies `+3/25 -> -1/2 -> +3/25` (`cos^2` margin `54/85 -> -9,699/1,053,026 -> 54/85`).
- **Indefinite-Form Wall:** For signature `(p, q)` Krein metrics (`J_2`), `krein2_det_obstruction` proves `det(W^T J_2 W) = -(det W)^2` and rules out any positive-definite whitener (`krein2_no_spd_whitening`, `kreinPQ_no_spd_whitening`), while `krein2_congruence_preserves_null` (checked across `20` rational congruences) shows invertible transforms always transport a nonzero null vector.
- **Constructed `64`-D Stress Test (`8` Seeds, `160` Patches, `32` Concepts):** Spiked embeddings collapse (`PR 2.761-3.255`, `Margin@10 -0.194..-0.156`, `AUROC 0.358-0.394`, co-activation `53.9%-75.9%`). Full ZCA calibration (`N_cal = 512`) restores `PR 52.572-53.772`, `Margin@10 +0.112..+0.124`, `AUROC 0.981-0.990`, and `0%` co-activation. However, when `N_cal < d` (`24, 32, 48`, ranks `12, 13, 16`), tiny-ridge whitening (`1e-9`) blows up inverse-root gain to `31,622.8` and drops `AUROC` to `0.472-0.545`, whereas fixed trace shrinkage (`0.15`) caps gain below `0.60` and recovers `Margin@10 +0.084..+0.099` and `AUROC 0.950-0.980`.

## 2. Sparse Orthogonal Gate Surgery and Whitener Transport (`148` Theorems)

Restricting an orthogonal null-space edit `P_null Delta` to a sparse mask after projection generally re-introduces leakage onto protected `ALLOW` readouts, because a diagonal mask commutes with `P_allow` only when block-invariant across its support ([`OrthGateWhiteCert.lean`](orth_gate_white/OrthGateWhiteCert.lean)).

- **Commutation Repair & Rectangular Split:** Proves `leakage_zero_iff_diagMask_commutes`, repaired left/right orders (`repaired_diagMask_left_zero_leak`, `repaired_hadamard_left_zero_leak`, `element_mask_left_row_repair`, `element_mask_right_col_repair`), general rectangular Pythagorean splits (`projector_energy_split`), strict `< 0.05%` element-mask budgets (`1/2,001` accepted, `1/2,000` rejected; `8/16,384` accepted, `9/16,384` rejected), and non-eigenvector `W_white` transport (`white4_stale_raw_projector_leak_nonzero`, `white4_repaired_projector_leak_zero`).
- **Paired `128`-D / `64`-D Linear Interventions (`5` Seeds):** See [`orth_gate_white/REPORT.md`](orth_gate_white/REPORT.md). With `< 0.05%` active sites (`8/16,384 = 0.0488%`), masking before null projection suppresses `80.00796%` of localized cue response at exact `0` rational `ALLOW` drift (vs `14.40753` drift for masking after projection, and `0.07696%` / `0.60488%` for uniform / column-matched random masks), whereas Sylvester `H_128` delocalization disperses the top-8 energy from `93.97841%` down to `0.43790%` and collapses sparse suppression to `0.39961%`. In the `64`-D whitened frame, transporting the projector to `W U` holds squared drift at `0` on `5/5` seeds (vs `1.71473..4.23809` stale drift) while lifting baseline retrieval `PR 48,622,729/15,925,309 -> 64` and `Margin@10 -0.45543 -> +0.11866`.

## 3. Weight-Space Holonomy and 4-Bit Quantized Commutation (`167` Empty-Axiom Theorems)

When edits compose across arbitrary affine layers, parameter equivalence reduces to intertwiner commutation at each boundary ([`WeightSpaceHolonomy.lean`](weight_space_holonomy/WeightSpaceHolonomy.lean)):

- **`167/167 []` Pure-`Init` Theorems (`13/13` AST Signature Locks):** Formalizes `Ix`-indexed `RatQ`/`ZPair` matrices (`mIdL`, `mIdR`), arbitrary-depth `Chain` affine intertwiners (`affine_eval`, `affine_comp`, `affine_chain`, `edit_iff`), orthogonal LoRA subspace compilation (`lora_span`, `lora_left_inverse`, `projector_compile`, variable-rank/width `multitask`), quantized commutation (`residual_iff`, `integer_scale`), a root-free isometric Frobenius parallelogram bound (`frobenius_bound`), scale-invariant `bottleneck` holonomy, and the concrete signed 4-bit (`[-8, 7]`) `witness4` certifying `14` matrices, `U^T V = 0`, `dequant(delta) U = 0`, `frobSq(dequant(delta) V) = 25/4`, edited quantized commutation, `hub * dec = I_2`, `enc * v = 0`, and `normSq(roundErr) = 10 > 0`.

## 4. Constrained LoRA Surgery and Covariance-Centered Forecast Braid

See [`lora_surgery_and_braid/README.md`](lora_surgery_and_braid/README.md) for the full synthetic LoRA (`OrthNull-SVD`, `TwoSided-SVD`) and spherical covariance-centered attention (`FULL_BRAID`) benchmarks:

- **`OrthNull-SVD` & `TwoSided-SVD` (`40,320` Paired Probes):** `OrthNull-SVD` preserves `100.00%` of protected utility probes (`< 5e-15` Frobenius drift) with `56.52%` pooled risk suppression under `1 - cos^2(theta)` input-overlap loss; `TwoSided-SVD` preserves `100.00%` of utility probes (`4.99e-15` readout drift) and recovers `100%` suppression at `cos = 1` when output readouts are orthogonal (`76.52%` pooled suppression). An exact `Fraction` oracle certifies zero drift, `16/25` and `9/25` null energies, core singular values `32/5` and `12/5`, and `144/25` squared tail.
- **Covariance-Centered Spherical Attention (`FULL_BRAID`, `MC = 16,384`):** Eliminates uncentered shift sensitivity (`133,722,607/694,575` rational counterexample -> `0` shift/constant drift), cuts one-step forecast RMSE `23.6x` vs random initialization (`0.001752` vs `0.041334`; `49.8x` vs persistence `0.087276`), and brings MC variance ratio from `69.260` to `1.00151` at exact `0` read-null mean/variance drift, while keeping an honest `spread` Pareto trade-off against `P23_eq33_hbri` (`mean_ratio 1.00030`) explicitly surfaced in JSON.

---

## Honest Operating Boundaries and Downstream Compilation

- Every formal theorem here holds exactly at a fixed linear layer, matrix algebra, or affine intertwiner chain; multi-layer nonlinear Transformer gating, normalization, and changed token trajectories can amplify off-subspace drift downstream.
- Empirical suites in this directory are constructed synthetic stress tests (`64`-D concept retrieval, `128`-D linearized gates, `128/256`-D module-local LoRA probes, `16x32` spherical attention) rather than end-to-end LLM perplexity or clinical histology evaluations.
- Unconstrained `W_white` fails below full calibration rank (`N_cal < d`) without shrinkage, cannot exist for indefinite Krein signatures, and sparse `B2` gating collapses under dense Walsh/Hadamard delocalization (`93.98% -> 0.44%` top-8 energy).
- Joint low-bit quantization, activation-side `Had.16.3`, and real-model proof-carrying compilation sit downstream in [`Moissanite-Labs/pc-wsc`](https://github.com/Moissanite-Labs/pc-wsc).

---

## Reproduction

```bash
# 1. Pure-Init Lean 4.36.0 static + live kernel replay (579/579 theorems, 0 .lake/ left behind)
python3 -I -B studies/weight-space-surgery-certs/verify_lean_certs.py --run-lean

# 2. Pure-stdlib 3x -I parity checks (Python 3.12+)
python3 -I -B studies/weight-space-surgery-certs/pr_collapse_whitening/verify_w8_pr_wwhite.py --check
python3 -I -B studies/weight-space-surgery-certs/pr_collapse_whitening/test_w8_pr_wwhite.py
python3 -I -B studies/weight-space-surgery-certs/orth_gate_white/verify_b2_orthgate.py --check

# 3. LoRA surgery & spherical braid (requires numpy + CPU torch)
python3 -I -B studies/weight-space-surgery-certs/lora_surgery_and_braid/w2_lora_surgery.py --check >/dev/null
python3 -I -B studies/weight-space-surgery-certs/lora_surgery_and_braid/test_w2_lora_surgery.py
python3 -I -B studies/weight-space-surgery-certs/lora_surgery_and_braid/w3_micro_braid.py --check >/dev/null
python3 -I -B studies/weight-space-surgery-certs/lora_surgery_and_braid/test_w3_micro_braid.py
```
