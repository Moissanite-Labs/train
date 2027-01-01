"""Compile and execute each single change in its own temporary source tree."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run_case(name):
    """Exit 10 only on an observed failure inside the requested test."""
    suite = unittest.defaultTestLoader.loadTestsFromName(name)
    result = unittest.TestResult()
    suite.run(result)
    if result.testsRun != 1 or result.skipped or result.unexpectedSuccesses:
        return 2
    if result.wasSuccessful():
        return 0
    failures = result.failures + result.errors
    if not failures or any(not case.id().startswith(name) for case, _ in failures):
        return 2
    for _, tb in failures:
        if any(word in tb for word in ("CalledProcessError", "TimeoutExpired", "ImportError")):
            print(tb, file=sys.stderr)
            return 2
    return 10


def check(root, name):
    proc = subprocess.run([sys.executable, "-I", "-B", "-W", "error",
                           "tests/mutate.py", "--case", name], cwd=root,
                          env={**os.environ, "ES_MUTATION": "1", "CUDA_VISIBLE_DEVICES": "",
                               "WEIGHTS": "0"}, timeout=90)
    if proc.returncode not in (0, 10):
        raise RuntimeError(f"test harness failed for {name}")
    return proc.returncode == 10


def mutate(change):
    relative, before, after, test = change
    source = (ROOT / relative).read_text()
    if source.count(before) != 1 or before == after:
        raise ValueError(f"ambiguous or unchanged mutation {change}")
    modified = source.replace(before, after)
    if relative.endswith(".py"):
        compile(modified, relative, "exec")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for folder in ("exact_es_cert", "tests", "csrc", "silitrain"):
            shutil.copytree(ROOT / folder, root / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (root / relative).write_text(modified)
        killed = check(root, test)
    if not killed:
        print(f"survived {change}", file=sys.stderr)
    return {"path": relative, "sha256": sha256(modified.encode()).hexdigest(),
            "test": test, "killed": killed}


def main():
    from tests.mutants_c import MUTANTS as c, AVX_MUTANTS
    from tests.mutants_es import MUTANTS as es
    from tests.mutants_states import MUTANTS as states
    from tests.test_c_engine import _backend, _compile, OPT

    with tempfile.TemporaryDirectory() as tmp:
        avx = _backend(_compile(tmp, "dispatch", OPT)) == "avx512"
    changes = es + states + c + (AVX_MUTANTS if avx else [])
    with ThreadPoolExecutor(max_workers=3) as pool:
        baseline = list(pool.map(lambda name: check(ROOT, name),
                                 sorted({edit[3] for edit in changes})))
        if any(baseline):
            raise RuntimeError("unmodified tests failed")
        results = list(pool.map(mutate, changes))
    total = len({result["sha256"] for result in results})
    killed = sum(result["killed"] for result in results)
    if total != len(changes) or total < 80 or killed != total:
        raise RuntimeError(f"{killed} killed out of {total} distinct mutants")
    print(json.dumps(dict(killed=killed, total=total, outcomes=results), indent=2, sort_keys=True))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--case"]:
        # An unexpected exception in the harness must not count as a kill.
        try:
            status = run_case(sys.argv[2])
        except Exception as exc:
            print(exc, file=sys.stderr)
            status = 2
        raise SystemExit(status)
    main()
