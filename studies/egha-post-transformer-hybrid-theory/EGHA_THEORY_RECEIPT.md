# EGHA theory receipt

- The [proofs and prototype](EGHA_POST_TRANSFORMER_THEORY.md) cover finite retrieval, guarded inversion and detached growth.

- The [sieve](RECURSIVE_WHY_PEEL_EGHA.md) and [independent audit](EGHA_POST_TRANSFORMER_AUDIT.md) record limits and negative controls.

- The primary and independent verifiers ran separately under `-I -B`, `-I -O -B` and `-I -B -W error`.

- All six runs exited zero. Each source produced byte-identical stdout across modes, 0 B stderr and PYCACHE=0.

- Primary stdout was 301 B with SHA-256 `84b51f17036e0aa635f961a22f5ff61aac8f244853827485cd1ccc77efca5f8e`.

- Independent stdout was 889 B with SHA-256 `4012de7b3716a762c043715338aff2fffd24da44cee21ddd7ec3c50b1f4e8a4d`.

- Syntax checks found no bare assertions or floating literals. Instrumented division results were rational.

- The boundary corrected 640 singles and rejected 204,480 doubles. Retaining rollback history costs 20 bytes per write.

- The shear witness gave reconstruction SNR gain $117/10$. The two-step homogeneous deficit ratio was $7/2$.

- Four independent synthesis columns passed the residual gate. Missing columns and a late shared schedule failed it.

- **NO_FORCED_LINK** applies to all learned and device results. The 4,608 MiB allocation is a plan. No GPU run occurred.

- [SHA256SUMS.txt](SHA256SUMS.txt) covers the six release files including this receipt and excludes itself.
