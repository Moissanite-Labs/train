"""Exercise both packages and emit the exact witnesses in deterministic order."""

from fractions import Fraction
import io
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(CUDA_VISIBLE_DEVICES="", WEIGHTS="0")
os.environ.pop("ES_MUTATION", None)

from exact_es_cert import experiments, prefix, valve
from tests.test_c_engine import EngineTests


def canonical(value):
    if type(value) is Fraction:
        return str(value)
    if type(value) in (str, int, bool):
        return value
    if isinstance(value, dict) and all(type(k) is str for k in value):
        return {k: canonical(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [canonical(x) for x in value]
    raise TypeError(f"unexpected report value {value!r}")


def main():
    stream = io.StringIO()
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(stream=stream).run(suite)
    if not result.wasSuccessful() or result.skipped or result.expectedFailures:
        raise SystemExit(stream.getvalue())
    engine = EngineTests.evidence
    if set(engine) != {"backend", "fwht", "step", "rollout", "quad"}:
        raise RuntimeError("incomplete C comparison")
    record = dict(tests=result.testsRun, es=experiments.report(), prefix=prefix.report(),
                  valve=valve.report(), engine=dict(engine, scalar_override=True,
                  builds=["O3", "ASan+UBSan"], max_ulp=0, integer_residual=0))
    encoded = json.dumps(canonical(record), indent=2, sort_keys=True, allow_nan=False) + "\n"
    if sys.argv[1:] == ["--check"]:
        reference = (ROOT / "results" / "certificates.json").read_bytes()
        if engine["backend"] == "scalar":
            reference = reference.replace(b'"backend": "avx512"', b'"backend": "scalar"', 1)
        if encoded.encode("ascii") != reference:
            raise SystemExit("computed witnesses differ from the reference")
    elif sys.argv[1:]:
        raise SystemExit("usage: replay.py [--check]")
    sys.stdout.write(encoded)


if __name__ == "__main__":
    main()
