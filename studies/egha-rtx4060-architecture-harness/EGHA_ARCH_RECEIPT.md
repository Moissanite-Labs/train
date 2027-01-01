# Hybrid architecture verification receipt

- [Specification](EGHA_MODEL_ARCHITECTURE_SPEC.md), [module](egha_hybrid_model.py), [T1 through T4](RECURSIVE_WHY_PEEL_EGHA_ARCH.md) and [independent audit](EGHA_ARCH_ADVERSARIAL_AUDIT.md).

- E1 gives rate ratios 3 and 8 on the specified grids, zero closed public shock and first incoming auxiliary gradient -1/8. Irrational and unsafe plans are rejected.

- E2 gives a peak plan of 4852850704 B and the first dense floor over 8 GiB at 174376 positions. Accepted row drift is zero under the stated fault contract.

- All 640 singles corrected and 204480 doubles rejected. Ordered rollback and both Stein guards passed.

- Three entries passed -I -B, -I -O -B and -I -B -W error in place and without refs. Per entry, stdout was byte-identical, exit 0, stderr 0 B and PYCACHE=0.

- Each also passed with site packages disabled. SHA-256 below covers stdout including its final newline.

- [Primary](verify_egha_model_arch.py) 399 B  701828158fac0e6144a9e814b8db96afb1e406e525d6f0d6fe56801e3290a8f8

- [Independent](verify_egha_model_arch_independent.py) 573 B  6473da88b7d32aaf918b408e0339ff082060fbabb120904f91344c6662751e5d

- [CPU mode](egha_hybrid_model.py) 205 B  b82b0aef0f18d0b390ae96465e9ad37510e81cefa214e31db9ec7e36f8dcb773

- [Manifest](SHA256SUMS.txt) covers these seven release files and excludes itself. Check with sha256sum -c SHA256SUMS.txt.

- **NO_FORCED_LINK**. Static tensor review only. Device training, measured peak memory, learned quality, energy and throughput remain unmeasured.
