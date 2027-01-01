"""Single-site mutations of cache, arithmetic, stability and control logic."""


def _edits(module, case, checks):
    source = f"exact_es_cert/{module}.py"
    for method, before, after in checks:
        yield source, before, after, f"tests.test_states.{case}.test_{method}"


MUTANTS = [
    *_edits("prefix", "PrefixTests", [
        ("projection", "x + cast(a * x)", "x - cast(a * x)"),
        ("projection", "cast(b * h)", "cast(b * x)"),
        ("projection", "cast(c * h)", "cast(b * h)"),
        ("reuse", "cache.states + _project(tokens[n:], weights, cast)", "_project(tokens, weights, cast)"),
        ("all_splits", "cache.states +", "cache.states[::-1] +"),
        ("all_splits", "tokens[n:]", "tokens[n + 1:]"),
        ("all_splits", "states[:i + 1]", "states[:i]"),
        ("all_splits", "states[:i + 1]", "states"),
        ("all_splits", "query * h", "query + h"),
        ("all_splits", "q * k", "q * v"),
        ("all_splits", "score * score", "score"),
        ("all_splits", "context + cast(mass * v)", "context - cast(mass * v)"),
        ("all_splits", "out * context", "query * context"),
        ("stale_cache", "precision != cache.precision", "False"),
        ("stale_cache", "not _same(tokens[:n], cache.tokens, precision)", "False"),
        ("stale_cache", "not _same(weights, cache.weights, precision)", "False"),
        ("stale_cache", "ulps(a, b, precision) == 0", "a == b"),
        ("float_paths", '"float32": _f32', '"float32": float'),
        ("float_paths", "cast(score * score)", "score * score"),
        ("distance", "return ~bits", "return -bits"),
        ("distance", "not math.isfinite", "math.isnan"),
    ]),
    *_edits("valve", "ValveTests", [
        ("threshold", "lam <= 0", "lam < 0"),
        ("threshold", "or not 1 <= pairs <= dim", "or not 0 <= pairs <= dim"),
        ("threshold", "type(pairs) is not int", "not isinstance(pairs, int)"),
        ("threshold", "2 * pairs /", "pairs /"),
        ("threshold", "lam * dim", "lam * pairs"),
        ("threshold", "1 - 2 * curvature", "1 + 2 * curvature"),
        ("threshold", "1 - step / limit", "1 + step / limit"),
        ("projection", "rms_floor=state.rms_floor", "rms_floor=0.05"),
        ("projection", "return max(_exact", "return min(_exact"),
        ("projection", "_exact(floor) <= 0", "_exact(floor) < 0"),
        ("safe_commit", "sum(map(len, before.values()))", "len(before)"),
        ("safe_commit", "0 < Q(step) < limit", "0 < Q(step) <= limit"),
        ("safe_commit", "0 < Q(step) < limit", "0 <= Q(step) < limit"),
        ("safe_commit", "0 < _exact(eta) < limit", "0 < _exact(eta) <= limit"),
        ("safe_commit", "eta_valve=step", "eta_valve=-step"),
        ("safe_commit", "state.restore(trial.snapshot())", "state.restore(before)"),
        ("overflow", "math.isfinite(v + step * g)", "math.isfinite(v + g)"),
        ("overflow", 'math.isfinite(result["valve_delta_rms"])', 'math.isnan(result["valve_delta_rms"]) is False'),
        ("native_orbits", "layer_scalar=0.5", "layer_scalar=1.0"),
        ("native_orbits", "tuple(2 * x", "tuple(3 * x"),
        ("native_orbits", "(-1) ** i * s", "(-1) ** i"),
        ("native_orbits", "e + mode * v", "e - mode * v"),
        ("native_orbits", "a - b for a, b", "a + b for a, b"),
        ("native_orbits", "4 * sigma", "2 * sigma"),
        ("native_orbits", "e + eta * g", "e - eta * g"),
        ("native_orbits", "gain**2", "gain"),
    ]),
]
