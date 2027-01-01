# Constrained LoRA Factor Surgery (`OrthNull-SVD` / `TwoSided-SVD`) and Covariance-Centered Spherical Braid (`FULL_BRAID`)

At a fixed frozen input, comparing two low-rank adapters cancels the base weight and reduces benign preservation to an exact linear subspace constraint, whereas downstream residual nonlinearity and finite-budget rank caps remain hard empirical limits. This subpackage pairs two standalone synthetic CPU verifiers: **`W2`** ([`w2_lora_surgery.py`](w2_lora_surgery.py)) for anchored factor-space surgery and **`W3`** ([`w3_micro_braid.py`](w3_micro_braid.py)) for variance-centered spherical attention forecasting.

## 1. Constrained LoRA Surgery (`w2_lora_surgery.py`)

Write $D_u = s B_u A_u$, $D_s = s B_s A_s$, $s = \alpha/r$, and $Q = I - U U^\top$ for orthonormal protected directions $U$. Setting $C = D_u U$ of rank $t \le r$ with column basis $H$ ($J = H H^\top$) and $N = (D_u + D_s) Q$, the constrained Frobenius minimizer of $\mathrm{rank}(Y) \le r$ subject to $Y U = C$ is:

$$Y = C U^\top + J N + \bigl[(I - J) N\bigr]_{r - t}.$$

Because the retained right singular vectors of $(I - J)N$ lie strictly inside $Q$'s complement, truncation does not leak back onto $U$ (`t = r` still retains `JN` without spending extra rank). When `U` overlaps the risk directions (`cos > 0`) yet a smaller benign output readout frame `V` separates them, `TwoSided-SVD` applies the transposed solver to $T = D_u + D_s - V V^\top D_s (U U^\top)$, preserving $V^\top (Y - D_u) U = 0$.

- **Exact `Fraction` Oracle:** Certifies squared `ALLOW` drift `0`, null energies `16/25` and `9/25`, projected QR core singular values `32/5` and `12/5`, and rank-one squared tail `144/25`, bridged directly against float64 `compact` / `right_null`, plus `11/11` negative controls (including finite `1e200` scaling, inverted projector, NaN/Inf, key mismatches, and postcondition factor-corruption rejection).
- **Pooled `40,320`-Probe Synthetic Suite (`42` Modules x `5` Cosines x `12` Seeds x `16` Probes, `r=32`, `alpha=64`):**

| Method | Mean `ALLOW` drift (Fro) | `ALLOW` retained | Risk suppressed (`T2/T3`) | Mean risk margin (nats) |
|---|---:|---:|---:|---:|
| `NaiveLinearAvg` | `3.2032` | `26.96%` | `92.18%` | `0.3872` |
| `UnanchoredSum-SVD` | `4.0965` | `39.73%` | `100.00%` | `1.7944` |
| `NaiveTIES` | `4.4583` | `22.26%` | `100.00%` | `1.2447` |
| `NaiveDARE` | `3.2721` | `26.55%` | `91.35%` | `0.3800` |
| `MatchedRandomNull` | `3.9843` | `40.20%` | `100.00%` | `1.6982` |
| `OrthNull-SVD` | `< 5e-15` (`0.0`) | `100.00%` | `56.52%` | `0.2934` |
| `TwoSided-SVD` | `1.2766` | `100.00%` | `76.52%` | `0.9261` |

`TwoSided-SVD` keeps `max_readout_drift_fro = 4.99e-15`, recovers `100%` suppression at `cos = 1` when output readouts are orthogonal (where `OrthNull-SVD` drops to `0%`), and replays through two CPU `torch.nn.functional.linear` layers at `0.0` drift. These are module-local synthetic probes with known subspace frames, not full-model evaluations.

## 2. Covariance-Centered Spherical Braid (`w3_micro_braid.py`)

Evaluating softmax Jacobian variance propagation on a cell-centred `16 x 32` sphere (`MC = 16,384`, `8` ablation arms) isolates four coupled interventions: weight-space persistence, centered score-covariance propagation (removing uncentered shift sensitivity), spherical latitude-band quadrature `(3/4, 3/2, 3/4)`, and rank-null variance filtering (`FULL_BRAID`).

- **Exact `Fraction` Oracle & Autograd Parity:** Certifies exact `0` shift/constant variance vs uncentered rational witness `133,722,607/694,575`, `(2, 1)` variance-null involution with `0` drift, dense `torch.autograd.grad` parity within `1e-13`, and `12/12` negative controls across `7` error codes.
- **Ablation Summary (`8` Arms):** `FULL_BRAID` cuts one-step forecast RMSE `23.6x` vs uninitialized (`0.001752` vs `0.041334`; `49.8x` vs persistence `0.087276`), narrows MC variance ratio from `69.260` to `1.00151`, and holds read-null mean and variance drift at `0.0`. Its conditional spread (`max_rel_err = 0.01362`, `mean_ratio = 1.00151`) trails unwhitened `P23_eq33_hbri` (`mean_ratio = 1.00030`) at the `1e-12` Pareto gate (`axis_pass.spread = false`), and calibrated total-field coverage (`68.85% / 95.55%`) relies on a separate ID-calibrated residual floor rather than conditional attention spread alone (`17.51% / 34.08%`).

## Reproduction

```bash
python3 -I -B w2_lora_surgery.py --check >/dev/null
python3 -I -B test_w2_lora_surgery.py
python3 -I -B w3_micro_braid.py --check >/dev/null
python3 -I -B test_w3_micro_braid.py
```
