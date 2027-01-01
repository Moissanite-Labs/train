# Sparse Orthogonal Gate Surgery and Whitener Transport (`OrthGateWhiteCert`)

Mask first, then project in the frame whose readouts must be protected. Reversing that order leaks onto protected `ALLOW` directions because sparse diagonal masks generally fail to commute with dense `P_allow`, whereas masking first and transporting the null projector by `W_white` when whitening rotates the basis holds exact rational `ALLOW` drift at zero. Across five synthetic `128 x 128` gates under a `< 0.05%` active-site cap, the repaired eight-site mask suppresses **80.00796%** of requested cue response when cues are localized and **0.39961%** after Walsh-Hadamard delocalization, compared to **85.20710%** in both regimes for dense `OrthNull`. These are linear interventions at fixed inputs, not end-to-end measurements on a trained model.

## Paired Gate Experiment (`5` Seeds)

Seeds: `113, 239, 401, 557, 809`. Each pair uses six orthonormal singular directions of strengths `(26, 23, 19, 16, 13, 10)` and `5/13` overlap with unit `ALLOW` readouts; the delocalized control conjugates both frames by normalized Sylvester `H_128` and rotates `ALLOW` with the left frame. The strict `< 0.05%` site budget selects two sites at `64 x 64` and eight sites at `128 x 128` by largest magnitude (ties broken row-major): `1/2,000` is rejected and `1/2,001` is accepted (`8/16,384` accepted, `9/16,384` rejected).

| Intervention | Localized suppression (%) | Delocalized suppression (%) | Localized / delocalized ALLOW drift |
|---|---:|---:|---:|
| NoEdit | 0 | 0 | 0 / 0 |
| Raw deleting weights | 93.96637 | 0.46524 | 16.92909 / 0.70892 |
| Unanchored SVD, rank 3 | 63.55140 | 63.55140 | 15.22028 / 15.22028 |
| OrthNull SVD, rank 3 | 54.15031 | 54.15031 | 0 / 0 |
| Unanchored SVD, rank 6 | 100 | 100 | 17.58748 / 17.58748 |
| OrthNull SVD, rank 6 | 85.20710 | 85.20710 | 0 / 0 |
| Mask after OrthNull | 80.00258 | 0.39051 | 14.40753 / 0.56795 |
| Selected mask, then OrthNull | 80.00796 | 0.39961 | 0 / 0 |

Top eight sites hold **93.97841%** of squared edit energy when localized and **0.43790%** when delocalized: spectral delocalization preserves the dense intervention while spreading energy beyond any sparse budget. For a uniform eight-site mask, linearity gives exact expected suppression `(8/16384) * (14400/169) = 225/5408` percent (`0.04161%`). Pooling `32` uniform draws and `32` column-count-matched random-row draws across `5` seeds (`160` draws per regime) gives:

| Projected null control | Localized mean +/- sample SD (%) | Delocalized mean +/- sample SD (%) |
|---|---:|---:|
| Uniform sites | 0.07696 +/- 0.94132 | 0.04149 +/- 0.02007 |
| Column-matched random rows | 0.60488 +/- 2.76143 | 0.06062 +/- 0.02951 |

## Rank Recovery and Materialized Representation

Six sites first restore full cue-response rank `6` on every localized seed (`79.46100%` worst-cue suppression at `8` sites), whereas after delocalization the eight-site ranks drop to `4, 5, 5, 3, 4` (`0.25847%` worst-cue suppression) and full rank is not reached under the sparse budget (first full-rank prefixes `20, 11, 10, 16, 20`). Packed storage (`float32` scalars + `uint16` flat indices, excluding container overhead) drops from `6,144 B` (`1,536` scalars) for factored dense rank-6 to `192 B` (`44` scalars + `8` indices) for sparse base plus shared-basis correction; materializing the repaired localized edit touches `768` entries vs `16,384` for dense `OrthNull`.

## Transported Whitener Frame (`64`-D Concept Bank)

In the `64`-D Walsh-rotated concept bank (`1/26` edit scale), ZCA whitening `W` takes unedited participation ratio from `48,622,729/15,925,309` to `64`, mean `Margin@10` from `-0.45543` to `+0.11866`, and unlabelled cosine `>= 0.30` co-activation from `34.17163%` to `0%`. Applying the raw-frame repair `(I - Proj(U)) S` directly in the whitened frame leaks `1.71473` to `4.23809` squared `ALLOW` drift across seeds, whereas the transported edit `(I - Proj(W U)) W S` gives exact `0` squared `||(W U)^T Z||_F^2` on all `5/5` seeds and scores `+0.11612` (`-0.00254` within-frame delta from whitened `NoEdit`). The independent exact-$\mathbb{Q}$ oracle additionally separates rank from PR (a singular PR-`3` bank fails whitening while a full-rank `12`-D bank whitens from `3` to `12`, giving `1845/4096` stale leak vs `0` transported leak and `755561/296208` live edit energy), matching the Lean proofs in [`OrthGateWhiteCert.lean`](OrthGateWhiteCert.lean) (`148/148` Pure-`Init` theorems, `leanchecker --fresh` exit `0`).

## Reproduction

```bash
python3 -I -B verify_b2_orthgate.py --check
```

`b2_results.json` SHA-256: `15c572d5b12f6fa532bf58f52143f624076b048a2f3b42b8e176cb62513b2296`.
