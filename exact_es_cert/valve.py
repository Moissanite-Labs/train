"""Mean-square stability of reward ascent on isotropic quadratic valve slices."""

from fractions import Fraction as Q
from itertools import product
import math

from silitrain.calibration import evaluate_orbit_contraction
from silitrain.es_core import antithetic_es_gradient
from silitrain.valves import ValveControllerState, pre_norm_block_step, sandwich_norm_block_step


def _exact(x):
    if type(x) not in (int, Q):
        raise TypeError("supply an integer or Fraction")
    return Q(x)


def eta_max(curvature, dim: int, pairs: int) -> Q:
    """Strict upper boundary for a fresh signed orthogonal block at each step."""
    lam = _exact(curvature)
    if type(dim) is not int or type(pairs) is not int or not 1 <= pairs <= dim or lam <= 0:
        raise ValueError("expected positive curvature and 1 <= pairs <= dim")
    return 2 * pairs / (lam * dim)


def factor(curvature, dim: int, pairs: int, eta) -> Q:
    """Conditional multiplier of squared distance, using E[X²] = (dim/pairs) I."""
    limit = eta_max(curvature, dim, pairs)
    step = _exact(eta)
    return 1 - 2 * curvature * step * (1 - step / limit)


def safe_commit(state: ValveControllerState, grads, *, curvature, pairs: int, eta):
    """Guard one native commit under the isotropic slice assumptions."""
    before = state.snapshot()
    limit = eta_max(curvature, sum(map(len, before.values())), pairs)
    if not 0 < _exact(eta) < limit:
        raise ValueError("step outside strict contraction interval")
    step = float(eta)
    if not 0 < Q(step) < limit:
        raise ValueError("rounded step outside strict contraction interval")
    # Projection can conceal a negative infinity. Check before the scalar clamp
    # and commit on a copy so a failed step leaves even active probes intact.
    values = {key: tuple(map(float, grads[key])) for key in before}
    for key, base in before.items():
        for v, g in zip(base, values[key], strict=True):
            if not math.isfinite(v + step * g):
                raise OverflowError("nonfinite valve proposal")
    trial = ValveControllerState(before, rms_floor=state.rms_floor)
    result = trial.step_commit(values, eta_valve=step)
    if not math.isfinite(result["valve_delta_rms"]):
        raise OverflowError("nonfinite valve step")
    state.restore(trial.snapshot())
    return result


def project_scalar(candidate, floor=Q(1, 20)) -> Q:
    """Commit projection for a layer scalar with a feasible target."""
    if _exact(floor) <= 0:
        raise ValueError("nonpositive scalar floor")
    return max(_exact(candidate), _exact(floor))


_SIGMA = Q(1, 16)
_NOISE = Q(1, 64)
_ONES = (1,) * 4
_I = tuple(tuple(int(i == j) for i in range(4)) for j in range(4))
_GAINS = {"pre_norm": Q(2), "sandwich_norm": Q(1, 2)}


def _output(topology, gamma):
    if topology == "pre_norm":
        zero = ((0,) * 4,) * 4
        twice = tuple(tuple(2 * x for x in row) for row in _I)
        return pre_norm_block_step(_ONES, _ONES, zero, gamma, twice, eps=0)
    return sandwich_norm_block_step(
        _ONES, _ONES, _I, _ONES, _ONES, _I, gamma, layer_scalar=0.5, eps=0,
    )


def _rows(signs):
    return signs, tuple((-1) ** i * s for i, s in enumerate(signs))


def _step(topology, error, signs, eta):
    """Cross-check both native reward probes and the resulting gain update."""
    gain = _GAINS[topology]
    sigma = _SIGMA
    rows = _rows(signs)
    state = ValveControllerState({"gain": [1 + e for e in error]})
    rewards = {}
    for mode in (1, -1):
        rewards[mode] = []
        for row in rows:
            delta = [sigma * z for z in row]
            state.set_perturbation({"gain": delta}, mode=mode)
            y = _output(topology, state.active_valves["gain"])
            reward = -sum((yi - float(1 + gain)) ** 2 for yi in y) / 2
            residual = [gain * (e + mode * v) for e, v in zip(error, delta, strict=True)]
            exact = -sum(r * r for r in residual) / 2
            if reward != exact:
                raise ArithmeticError("native probe drift")
            rewards[mode].append(exact)

    diffs = [a - b for a, b in zip(rewards[1], rewards[-1], strict=True)]
    gradient = tuple(sum(v * d for v, d in zip(col, diffs)) / (4 * sigma) for col in zip(*rows))
    native = antithetic_es_gradient(rewards[1], rewards[-1], rows, sigma)
    if tuple(native) != gradient:
        raise ArithmeticError("native ES drift")
    # Exercise the upstream commit even at and above the stability boundary.
    state.step_commit({"gain": native}, eta_valve=eta)
    updated = tuple(e + eta * g for e, g in zip(error, gradient, strict=True))
    if state.snapshot()["gain"] != [1 + e for e in updated]:
        raise ArithmeticError("native commit drift")
    return updated


def _energy(x):
    return sum(e * e for e in x)


def _noise_floor(topology, error, eta, rho):
    """Two pairs, four independent symmetric reward errors per block."""
    energies = []
    for signs in product((-1, 1), repeat=4):
        updated = _step(topology, error, signs, eta)
        rows = _rows(signs)
        for a, b, c, d in product((-_NOISE, _NOISE), repeat=4):
            # Additional gradient from errors on +row0, -row0, +row1, -row1.
            noise = [(x * (a - b) + y * (c - d)) / (4 * _SIGMA) for x, y in zip(*rows)]
            energies.append(_energy(e + eta * z for e, z in zip(updated, noise, strict=True)))
    # E||noise||² = dim * variance(reward error) / (2 * pairs * sigma²).
    injection = eta**2 * 4 * _NOISE**2 / (2 * 2 * _SIGMA**2)
    if sum(energies) / len(energies) != rho * _energy(error) + injection:
        raise ArithmeticError("incorrect reward noise drift")
    return injection / (1 - rho)


def _orbit(topology, eta):
    error = (Q(1, 8),) * 4
    states = []
    for _ in range(5):
        states.append([1 + e for e in error])
        error = _step(topology, error, _ONES, eta)
    return states, evaluate_orbit_contraction(states)["contractive"]


def report() -> dict:
    results = {}
    error = tuple(Q(i, 8) for i in (1, -2, 3, 4))
    for topology, gain in _GAINS.items():
        lam = gain**2
        limit = eta_max(lam, 4, 2)
        epsilon = limit / 8
        factors = []
        for eta in (limit / 2, limit, limit + epsilon):
            energies = [_energy(_step(topology, error, d, eta)) for d in product((-1, 1), repeat=4)]
            observed = sum(energies) / (len(energies) * _energy(error))
            if observed != factor(lam, 4, 2, eta):
                raise ArithmeticError("incorrect Lyapunov factor")
            factors.append(observed)
        _, accepted = _orbit(topology, limit / 4)
        diverging, misclassified = _orbit(topology, limit + epsilon)
        if not accepted or misclassified:
            raise ArithmeticError("unexpected orbit classification")
        results[topology] = {
            "curvature": lam, "eta_max": limit, "epsilon": epsilon,
            "stationary_mse": _noise_floor(topology, error, limit / 2, factors[0]),
            "factors": factors, "fixed_sign_errors": [state[0] - 1 for state in diverging],
        }
    return results
