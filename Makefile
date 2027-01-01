PYTHON ?= python3

.PHONY: help test test-3mode selftest clean

help:
	@echo "SiliTrain targets:"
	@echo "  make test       Run pure-CPU unit test suite (0 PyTorch, 0 GPU)"
	@echo "  make test-3mode Run 3x -I isolated parity across tests and CLI selftest"
	@echo "  make selftest   Run silitrain CLI selftest in isolated CPU mode"
	@echo "  make clean      Remove build artifacts and Python bytecode caches"

test:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_silitrain_cpu.py
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_bio_convergence.py

selftest:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B silitrain/cli.py selftest --json

test-3mode:
	@set -eu; \
	out_b="$$(mktemp)"; out_ob="$$(mktemp)"; out_we="$$(mktemp)"; \
	trap 'rm -f "$${out_b:?}" "$${out_ob:?}" "$${out_we:?}"' EXIT; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_silitrain_cpu.py > "$$out_b"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B tests/test_silitrain_cpu.py > "$$out_ob"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error tests/test_silitrain_cpu.py > "$$out_we"; \
	cmp -s "$$out_b" "$$out_ob"; \
	cmp -s "$$out_b" "$$out_we"; \
	cat "$$out_b"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B tests/test_bio_convergence.py > "$$out_b"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B tests/test_bio_convergence.py > "$$out_ob"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error tests/test_bio_convergence.py > "$$out_we"; \
	cmp -s "$$out_b" "$$out_ob"; \
	cmp -s "$$out_b" "$$out_we"; \
	cat "$$out_b"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B silitrain/cli.py selftest --json > "$$out_b"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -O -B silitrain/cli.py selftest --json > "$$out_ob"; \
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -W error silitrain/cli.py selftest --json > "$$out_we"; \
	cmp -s "$$out_b" "$$out_ob"; \
	cmp -s "$$out_b" "$$out_we"; \
	echo "R4_3X_ISOLATED_PARITY_PASS=1"

clean:
	CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -I -B -c 'import pathlib, shutil; r = pathlib.Path("."); [shutil.rmtree(p, ignore_errors=True) for p in list(r.glob("*.egg-info")) + [r / "build", r / "dist", r / ".pytest_cache"] if p.exists()]; [shutil.rmtree(p, ignore_errors=True) for p in r.rglob("__pycache__") if ".git" not in p.parts]; [p.unlink(missing_ok=True) for ext in ("*.pyc", "*.pyo") for p in r.rglob(ext) if ".git" not in p.parts]'
