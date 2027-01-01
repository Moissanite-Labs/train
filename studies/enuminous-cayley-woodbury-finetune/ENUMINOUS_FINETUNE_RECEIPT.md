# Rotation and equilibrium fine-tuning receipt

* [Excavation](ENUMINOUS_OPERATOR_EXCAVATION.md) covers 50 pinned ranges in 23 files, including the locally relinked depth package.
* [Theory](ENUMINOUS_MODEL_FINETUNE_THEORY.md) proves the Cayley tangent criterion, stability barriers and finite shortcut separation.
* [Sieve](RECURSIVE_WHY_PEEL_ENUMINOUS_FINETUNE.md) and [independent audit](ENUMINOUS_FINETUNE_ADVERSARIAL_AUDIT.md) record limitations and mutations.
* Run each file below as a script with Python 3.10 or newer, keeping the primary verifier beside the trainer.
* Per file, stdout matched byte for byte in modes `-I -B`, `-I -O -B` and `-I -B -W error`. All exits zero, stderr 0 B, PYCACHE=0.
* [enuminous_finetune_spec.py](enuminous_finetune_spec.py) stdout 289 B, SHA-256 `08404a81f8fe347942e0225bb19bf74437b50092807c9fd8301e10e290152721`.
* [verify_enuminous_finetune.py](verify_enuminous_finetune.py) stdout 715 B, SHA-256 `8f071a08c8801bbe34ca75ff64403542d1b8c75e5a58728b8e97e5442958c2b6`.
* [verify_enuminous_finetune_independent.py](verify_enuminous_finetune_independent.py) stdout 555 B, SHA-256 `187f0582772630c9ea0e053443c3c41bc4ba047ef744501f0b4aa07cc29726fa`.
* Only rational CPU fixtures ran. No GPU training, proof build, checkpoint or measured performance claim.
* The plan allocates 4,782,345,216 bytes below a strict 13/2 GiB cap. Real memory, energy and held-out gains remain open.
* The manifest covers these eight deliverables including this receipt. The independent verifier pins the source slices separately.
