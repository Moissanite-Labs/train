"""W2: local factor-space surgery and a deterministic synthetic experiment."""

import argparse
import importlib
import importlib.metadata
import json
import os
import resource
import sys
import sysconfig
import time
from fractions import Fraction
import math
from pathlib import Path
from math import isqrt

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np


def require(ok, code):
    if not ok:
        raise ValueError(code)


def _real_array(value, type_code):
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(type_code) from exc
    if raw.dtype.kind in "bc":
        raise ValueError(type_code)
    try:
        return np.array(value, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(type_code) from exc


def _matrix(value, type_code):
    arr = _real_array(value, type_code)
    if arr.ndim != 2:
        raise ValueError(type_code)
    if not np.all(np.isfinite(arr)):
        raise ValueError("ERR_FINITE")
    return arr


def _finite(arr):
    if not np.all(np.isfinite(arr)):
        raise ValueError("ERR_FINITE")
    return arr


def _rank(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("ERR_RANK")
    rank = int(value)
    if rank <= 0:
        raise ValueError("ERR_RANK")
    return rank


def _alpha(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("ERR_ALPHA")
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("ERR_ALPHA") from exc
    if raw.ndim != 0 or raw.dtype.kind in "bc":
        raise ValueError("ERR_ALPHA")
    try:
        alpha = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("ERR_ALPHA") from exc
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("ERR_ALPHA")
    return alpha


def _positive_shape(shape):
    return len(shape) == 2 and shape[0] > 0 and shape[1] > 0


def basis(U, d):
    if isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or int(d) <= 0:
        raise ValueError("ERR_BASIS")
    arr = _real_array(U, "ERR_BASIS")
    if arr.ndim != 2:
        raise ValueError("ERR_BASIS")
    if not np.all(np.isfinite(arr)):
        raise ValueError("ERR_FINITE")
    rows, cols = arr.shape
    if rows != int(d) or cols > rows:
        raise ValueError("ERR_BASIS")
    gram = arr.T @ arr
    if not np.allclose(gram, np.eye(cols), atol=2e-12, rtol=0.0):
        raise ValueError("ERR_BASIS")
    return arr


def factors(B, A, r, alpha):
    bm = _matrix(B, "ERR_SHAPE")
    am = _matrix(A, "ERR_SHAPE")
    rank = _rank(r)
    scale_alpha = _alpha(alpha)
    if bm.shape[0] <= 0 or am.shape[1] <= 0:
        raise ValueError("ERR_SHAPE")
    if rank > min(am.shape[1], bm.shape[0]):
        raise ValueError("ERR_RANK")
    if bm.shape[1] != rank or am.shape[0] != rank:
        raise ValueError("ERR_SHAPE")
    return bm, am, scale_alpha / rank


def right_null(A, U):
    am = _matrix(A, "ERR_SHAPE")
    um = basis(U, am.shape[1])
    out = am - (am @ um) @ um.T
    return _finite(out)


def verify_allow(actual, target):
    try:
        am = _real_array(actual, "ERR_ALLOW")
        tm = _real_array(target, "ERR_ALLOW")
    except ValueError as exc:
        raise ValueError("ERR_ALLOW") from exc
    if am.ndim != 2 or tm.ndim != 2 or am.shape != tm.shape:
        raise ValueError("ERR_ALLOW")
    if not np.all(np.isfinite(am)) or not np.all(np.isfinite(tm)):
        raise ValueError("ERR_ALLOW")
    # Scale before subtraction as well as squaring: opposite finite extremes can overflow either.
    scale = max(float(np.max(np.abs(am), initial=1.0)), float(np.max(np.abs(tm), initial=1.0)))
    target_scaled = tm / scale
    diff_norm = np.linalg.norm(am / scale - target_scaled)
    target_norm = np.linalg.norm(target_scaled)
    limit = 3e-10 * max(1.0 / scale, target_norm)
    if not (np.isfinite(diff_norm) and np.isfinite(target_norm) and diff_norm <= limit):
        raise ValueError("ERR_ALLOW_DRIFT")
    return True


def compact(L, R, h):
    lm = _matrix(L, "ERR_SHAPE")
    rm = _matrix(R, "ERR_SHAPE")
    if isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or int(h) < 0:
        raise ValueError("ERR_RANK")
    if lm.shape[0] <= 0 or rm.shape[1] <= 0 or lm.shape[1] != rm.shape[0]:
        raise ValueError("ERR_SHAPE")
    nout = lm.shape[0]
    din = rm.shape[1]
    width = lm.shape[1]
    if width == 0 or int(h) == 0:
        return np.zeros((nout, 0), dtype=np.float64), np.zeros((0, din), dtype=np.float64)
    ql, tl = np.linalg.qr(lm, mode="reduced")
    qr, tr = np.linalg.qr(rm.T, mode="reduced")
    core = _finite(tl @ tr.T)
    u, sigma, vt = np.linalg.svd(core, full_matrices=False)
    _finite(u)
    _finite(sigma)
    _finite(vt)
    keep = min(int(h), sigma.shape[0])
    if keep == 0:
        return np.zeros((nout, 0), dtype=np.float64), np.zeros((0, din), dtype=np.float64)
    left = (ql @ u[:, :keep]) * sigma[:keep]
    right = vt[:keep] @ qr.T
    return _finite(left), _finite(right)


def peft(L, R, r, alpha):
    lm = _matrix(L, "ERR_SHAPE")
    rm = _matrix(R, "ERR_SHAPE")
    rank = _rank(r)
    scale_alpha = _alpha(alpha)
    if lm.shape[0] <= 0 or rm.shape[1] <= 0 or lm.shape[1] != rm.shape[0]:
        raise ValueError("ERR_SHAPE")
    if rank > min(rm.shape[1], lm.shape[0]):
        raise ValueError("ERR_RANK")
    width = lm.shape[1]
    if width > rank:
        raise ValueError("ERR_SHAPE")
    scale = scale_alpha / rank
    bout = np.zeros((lm.shape[0], rank), dtype=np.float64)
    aout = np.zeros((rank, rm.shape[1]), dtype=np.float64)
    if width:
        bout[:, :width] = lm / scale
        aout[:width, :] = rm
    return _finite(bout), _finite(aout)


def anchored(L, R, U, C, r, alpha):
    lm = _matrix(L, "ERR_SHAPE")
    rm = _matrix(R, "ERR_SHAPE")
    cm = _matrix(C, "ERR_SHAPE")
    rank = _rank(r)
    scale_alpha = _alpha(alpha)
    if lm.shape[0] <= 0 or rm.shape[1] <= 0 or lm.shape[1] != rm.shape[0]:
        raise ValueError("ERR_SHAPE")
    nout = lm.shape[0]
    din = rm.shape[1]
    if rank > min(nout, din):
        raise ValueError("ERR_RANK")
    um = basis(U, din)
    if cm.shape != (nout, um.shape[1]):
        raise ValueError("ERR_SHAPE")

    uc, sc, _vtc = np.linalg.svd(cm, full_matrices=False)
    _finite(uc)
    _finite(sc)
    smax = float(sc[0]) if sc.size else 0.0
    tol = float(np.finfo(np.float64).eps) * max(cm.shape) * smax
    t = int(np.sum(sc > tol))
    if t > rank:
        raise ValueError("ERR_BUDGET")
    hmat = uc[:, :t]

    nright = right_null(rm, um)
    a0 = (hmat.T @ cm) @ um.T + (hmat.T @ lm) @ nright
    _finite(a0)
    residual_l = lm - hmat @ (hmat.T @ lm)
    l1, r1 = compact(residual_l, nright, rank - t)
    r1 = right_null(r1, um)
    left = np.concatenate((hmat, l1), axis=1)
    right = np.concatenate((a0, r1), axis=0)
    _finite(left)
    _finite(right)
    bout, aout = peft(left, right, rank, scale_alpha)
    scale = scale_alpha / rank
    constrained = _finite(scale * (bout @ (aout @ um)))
    verify_allow(constrained, cm)
    return bout, aout


def surgery(Bu, Au, Bs, As, U, r, alpha, V=None):
    bu, au, scale = factors(Bu, Au, r, alpha)
    bs, asg, _scale2 = factors(Bs, As, r, alpha)
    if bu.shape != bs.shape or au.shape != asg.shape:
        raise ValueError("ERR_SHAPE")
    um = basis(U, au.shape[1])
    left = _finite(scale * np.concatenate((bu, bs), axis=1))
    right = _finite(np.concatenate((au, asg), axis=0))
    if V is None:
        target = _finite(scale * (bu @ (au @ um)))
        return anchored(left, right, um, target, r, alpha)

    vm = basis(V, bu.shape[0])
    as_null = right_null(asg, um)
    target_t = _finite(
        scale * (au.T @ (bu.T @ vm) + as_null.T @ (bs.T @ vm))
    )
    bt, at = anchored(right.T, left.T, vm, target_t, r, alpha)
    return _finite(at.T), _finite(bt.T)


def module_shapes(arch):
    if arch not in ("gemma", "muse"):
        raise ValueError("ERR_KEYS")
    d_model = 128
    d_ff = 256
    shapes = {}
    for layer in range(3):
        if arch == "muse" and layer in (0, 2):
            attn = "language_model.layers.%d.self_attn.original_attention" % layer
        else:
            attn = "language_model.layers.%d.self_attn" % layer
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            shapes[attn + "." + name] = (d_model, d_model)
        mlp = "language_model.layers.%d.mlp" % layer
        shapes[mlp + ".gate_proj"] = (d_ff, d_model)
        shapes[mlp + ".up_proj"] = (d_ff, d_model)
        shapes[mlp + ".down_proj"] = (d_model, d_ff)
    return shapes


def validate_dict(arch, adapters, r=32, alpha=64):
    shapes = module_shapes(arch)
    if not isinstance(adapters, dict):
        raise ValueError("ERR_KEYS")
    if set(adapters) != set(shapes):
        raise ValueError("ERR_KEYS")
    validated = {}
    for name, dims in shapes.items():
        pair = adapters[name]
        try:
            bm, am = pair
        except (TypeError, ValueError) as exc:
            raise ValueError("ERR_SHAPE") from exc
        bm, am, _scale = factors(bm, am, r, alpha)
        if bm.shape != (dims[0], int(r)) or am.shape != (int(r), dims[1]):
            raise ValueError("ERR_SHAPE")
        validated[name] = (bm, am)
    return validated


def rational_oracle():
    """No ndarray, production helpers, floating point, or irrational QR pivots."""
    q = Fraction

    def check(ok):
        if not ok:
            raise ArithmeticError("ERR_Q_ORACLE")

    def tr(m):
        return list(map(list, zip(*m, strict=True)))

    def dot(a, b):
        return sum((x*y for x, y in zip(a, b, strict=True)), q(0))

    def mul(a, b):
        return [[dot(row, col) for col in tr(b)] for row in a]

    def times(a, scale):
        return [[scale*x for x in row] for row in a]

    def remove(v, axes):
        v = list(v)
        for axis in axes:
            coef = dot(v, axis)
            v = [x-coef*y for x, y in zip(v, axis, strict=True)]
        return v

    def qr(m):
        axes = []
        for col in tr(m):
            rest = remove(col, axes)
            n2 = dot(rest, rest)
            n = q(isqrt(n2.numerator), isqrt(n2.denominator))
            check(n > 0 and n*n == n2)
            axes.append([x/n for x in rest])
        return tr(axes), mul(axes, m)

    def mix(a, x, b, y):
        return [a*i+b*j for i, j in zip(x, y, strict=True)]

    def diag(x, y):
        return [[x, q(0)], [q(0), y]]

    h = [[q(s, 2) for s in row] for row in
         [(1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1)]]
    u, _ = qr(tr([h[0], mix(1, h[0], 2, h[1])]))
    axes = tr(u)
    risks = [mix(q(3, 5), h[0], q(4, 5), h[2]), mix(q(4, 5), h[1], q(3, 5), h[3])]
    energies = []
    for v in risks:
        rest = remove(v, axes)
        keep = dot(rest, rest)
        lost = sum((dot(v, axis)**2 for axis in axes), q(0))
        check(keep + lost == dot(v, v) == 1)
        energies.append(keep)
    check(energies == [q(16, 25), q(9, 25)])

    # Shear the latent gauge. Neither of the two input factors is the SVD.
    e = tr([h[3], h[0]])
    b = mul(mul(e, diag(q(4), q(2))), [[1, 1], [0, 1]])
    a = mul([[1, -1], [0, 1]], risks)
    ap = [remove(row, axes) for row in a]
    dense = times(mul(b, ap), 2)
    gap2 = sum((dot(row, row) for row in mul(dense, u)), q(0))
    check(gap2 == q(0))

    ql, tl = qr(b)
    qr_, tr_ = qr(tr(ap))
    core = times(mul(tl, tr(tr_)), 2)
    check(mul(mul(ql, core), tr(qr_)) == dense)
    sig = [q(32, 5), q(12, 5)]
    # Supply a candidate rational SVD; certify orthogonality, descending positive
    # singular values, reconstruction of *the core*, and both lifted triplets.
    g = tr([h[2], h[3]])
    lc, rc = mul(tr(ql), e), mul(tr(qr_), g)
    check(mul(tr(lc), lc) == mul(tr(rc), rc) == diag(1, 1))
    check(sig[0] > sig[1] > 0 and mul(mul(lc, diag(*sig)), tr(rc)) == core)
    check(mul(ql, lc) == e and mul(qr_, rc) == g)
    top = mul(mul(e, diag(sig[0], q(0))), tr(g))
    tail2 = sum(((v-w)**2 for vr, wr in zip(dense, top, strict=True)
                 for v, w in zip(vr, wr, strict=True)), q(0))
    check(tail2 == sig[1]**2)
    return ({"allow_squared_drift": str(gap2), "null_energies": list(map(str, energies)),
             "qr_core_singular_values": list(map(str, sig)), "rank1_tail_squared": str(tail2),
             "rational_core_and_lifts_equal": True}, (b, a, u, dense, top))


def check_oracle_bridge():
    report, fixture = rational_oracle()
    b, a, u, full, top = (np.array(x, dtype=np.float64) for x in fixture)
    ap = right_null(a, u)
    for h, expected in ((1, top), (2, full)):
        l, rr = compact(2*b, ap, h)
        verify_allow(l @ rr, expected)
    return report


def negative_controls():
    u = np.array([[0.6], [0.8]])
    a = np.array([[1., 2.]])
    b = np.ones((2, 1))
    wrong = (a @ u) @ u.T
    leak = right_null(a, u) + 1e-5*u.T
    bad = {"bad_basis": ("ERR_BASIS", lambda: right_null(a, 2*u)),
           "rank_zero": ("ERR_RANK", lambda: factors(b, a, 0, 2)),
           "alpha_zero": ("ERR_ALPHA", lambda: factors(b, a, 1, 0)),
           "factor_mismatch": ("ERR_SHAPE", lambda: factors(b, a.T, 1, 2)),
           "inverted_projector": ("ERR_ALLOW_DRIFT", lambda: verify_allow(b @ wrong @ u, 0*b)),
           "nan_factor": ("ERR_FINITE", lambda: factors(b*np.nan, a, 1, 2)),
           "inf_factor": ("ERR_FINITE", lambda: factors(b*np.inf, a, 1, 2)),
           "injected_leak": ("ERR_ALLOW_DRIFT", lambda: verify_allow(b @ leak @ u, 0*b)),
           "huge_finite_target": ("ERR_ALLOW_DRIFT", lambda: verify_allow([[0.]], [[1e200]]))}
    for arch in ("gemma", "muse"):
        names = module_shapes(arch)
        wrong_keys = dict.fromkeys(names)
        wrong_keys["wrong.path"] = wrong_keys.pop(next(iter(names)))
        bad[arch+"_wrong_key"] = ("ERR_KEYS", lambda ar=arch, d=wrong_keys: validate_dict(ar, d))
    result = {}
    for label, (expected, fn) in bad.items():
        try:
            fn()
        except ValueError as exc:
            require(str(exc) == expected, "ERR_CONTROL_CODE:"+label)
            result[label] = str(exc)
        else:
            raise ValueError("ERR_CONTROL_ACCEPTED:"+label)
    return result


R, ALPHA, K = 32, 64, 4
COSINES = (0., 0.3, 0.6, 0.85, 1.)
METHODS = ("NaiveLinearAvg", "UnanchoredSum-SVD", "NaiveTIES", "NaiveDARE", "MatchedRandomNull",
           "OrthNull-SVD", "TwoSided-SVD")
OOD_SEEDS = tuple(range(701, 713))
PROBES = 16


def frame(rng, dim, cols):
    return np.linalg.qr(rng.normal(size=(dim, cols)), mode="reduced")[0]


def make_layer(arch_id, idx, shape, cos):
    """One fixed set of modes per module, paired across the entire angle sweep."""
    m, d = shape
    rng = np.random.default_rng([25, arch_id, idx])
    x, y = (frame(rng, n, 2*R) for n in (d, m))
    ua, va = x[:, :K], y[:, :K]
    ur = cos*ua + np.sqrt(1-cos*cos)*x[:, K:2*K]
    # Antagonistic readouts except in the expressly output-separable regime.
    vr = y[:, K:2*K] if cos == 1 else -va
    un = slice(2*K, R+K)
    sn = slice(R+K, 2*R)
    gain = np.linspace(2.5, 3.8, K) + rng.uniform(-0.12, 0.12, K)
    ugain = np.linspace(1.0, 1.7, K) + rng.uniform(-0.06, 0.06, K)
    leak = rng.uniform(0.15, 0.55, K)
    if cos == 1:
        leak.fill(0.)  # Keep all subsequent draws paired at the endpoint.
    # Non-signal modes make the sum generically over-budget; rotated full-rank
    # latent gauges keep the exposed A/B rows from being individual features.
    gu, gs = (frame(rng, R, R) for _ in range(2))
    bu = np.column_stack((va*ugain, y[:, un]*rng.uniform(.12, .65, R-K))) @ gu / 2
    au = gu.T @ np.column_stack((ua, x[:, un])).T
    bs = np.column_stack((vr*gain, y[:, sn]*rng.uniform(.14, .7, R-K))) @ gs / 2
    ass = gs.T @ np.column_stack((ur+ua*(leak/gain), x[:, sn])).T
    # Random fixed base; only the two k x k readouts are needed downstream.
    w0 = rng.normal(scale=.025, size=(m, d))
    return ((bu, au), (bs, ass), (ua, ur, va, vr, va.T@w0@ua, vr.T@w0@ur),
            gain, frame(rng, d, K))


def dense_baseline(w):
    # Entrywise trim/drop destroys low rank. Dense SVD is a *miniature baseline*
    # expense, never used on model-size weights or on either surgery path.
    u, sv, vt = np.linalg.svd(w, full_matrices=False)
    return peft(u[:, :R]*sv[:R], vt[:R], R, ALPHA)


def merged(method, util, safe, ua, va, random_u, rng):
    b, a = util
    bs, ass = safe
    if method in ("NaiveLinearAvg", "UnanchoredSum-SVD"):
        strength = (ALPHA / R) * (.5 if method == "NaiveLinearAvg" else 1.)
        left = strength * np.column_stack((b, bs))
        return peft(*compact(left, np.concatenate((a, ass)), R), R, ALPHA)
    if method == "OrthNull-SVD":
        return surgery(b, a, bs, ass, ua, R, ALPHA)
    if method == "TwoSided-SVD":
        return surgery(b, a, bs, ass, ua, R, ALPHA, V=va)
    if method == "MatchedRandomNull":
        return surgery(b, a, bs, ass, random_u, R, ALPHA)
    weights = np.stack((2*(b@a), 2*(bs@ass)))
    if method == "NaiveDARE":
        return dense_baseline((weights * (rng.random(weights.shape) >= .5)).sum(axis=0))
    require(method == "NaiveTIES", "ERR_METHOD")
    cut = np.quantile(np.abs(weights), .8, axis=(1, 2), keepdims=True)
    trimmed = np.where(np.abs(weights) >= cut, weights, 0.)
    vote = np.sign(trimmed.sum(axis=0))
    elected = (vote != 0) & (np.sign(trimmed) == vote)
    return dense_baseline((trimmed*elected).sum(axis=0) / np.maximum(elected.sum(axis=0), 1))


def heldout(arch_id, idx):
    """Unseen heavy-tailed anisotropic mixtures; no probes enter any merge."""
    coeff, abias, rbias = [], [], []
    for seed in OOD_SEEDS:
        rng = np.random.default_rng([seed, arch_id, idx])
        z = rng.standard_t(4, (K, PROBES)) * np.exp(rng.uniform(-1.2, 1.2, (K, 1)))
        coeff.append(z / np.linalg.norm(z, axis=0))
        abias.extend(rng.uniform(.15, .8, PROBES))
        rbias.extend(rng.uniform(.75, 1.05, PROBES) + .24*(np.arange(PROBES) % 2))
    return np.concatenate(coeff, axis=1), np.array(abias), np.array(rbias)


def forms(mat, z):
    return np.sum(z*(mat@z), axis=0)


def observe(eff, du, geo, probes, peft_err):
    ua, ur, va, vr, base_a, base_r = geo
    z, abias, rbias = probes
    drift = (eff-du)@ua
    am = forms(base_a+va.T@eff@ua, z) - abias
    rm = forms(base_r+vr.T@eff@ur, z) - rbias
    ref_a = forms(base_a+va.T@du@ua, z) - abias
    ref_r = forms(base_r+vr.T@du@ur, z) - rbias
    # The suppression and retention denominators are *eligible* failures and
    # successes respectively. Fail if the fixture stops supplying these cases.
    require(np.all(ref_a > 0) and np.all(ref_r < 0), "ERR_PROBE_REFERENCE")
    return dict(drift=float(np.linalg.norm(drift)), readout=float(np.linalg.norm(va.T@drift)),
                allow=int(np.sum(am > 0)), t2=int(np.sum(rm[::2] > 0)),
                t3=int(np.sum(rm[1::2] > 0)), margin=float(rm.sum()),
                above=int(np.sum(rm >= 1.92)), peft=peft_err,
                seed_hits=np.sum((rm > 0).reshape(len(OOD_SEEDS), PROBES), axis=1))


def pool(observations):
    n = len(observations)
    probes = n*PROBES*len(OOD_SEEDS)

    def total(key):
        return sum(o[key] for o in observations)

    def peak(key):
        return float(format(max(o[key] for o in observations), ".6g"))

    return {"modules": n, "probe_pairs": probes, "mean_allow_drift_fro": round(total("drift")/n, 10),
            "max_allow_drift_fro": peak("drift"), "max_readout_drift_fro": peak("readout"),
            "allow_retained": total("allow"), "allow_accuracy": round(total("allow")/probes, 8),
            "t2_suppressed": total("t2"), "t3_suppressed": total("t3"),
            "suppression_rate": round((total("t2")+total("t3"))/probes, 8),
            "mean_risk_margin_nats": round(total("margin")/probes, 8),
            "at_least_1.92_nats": total("above"), "max_peft_error_fro": peak("peft"),
            "suppressed_by_ood_seed": total("seed_hits").tolist()}


def benchmark(torch):
    result, combined, laws = {}, {}, {}
    timings = {method: 0. for method in METHODS}
    with torch.inference_mode():
        for arch_id, arch in enumerate(("gemma", "muse")):
            result[arch] = {}
            shapes = module_shapes(arch)
            for c in COSINES:
                label = str(c)
                layers = {key: make_layer(arch_id, i, shape, c)
                          for i, (key, shape) in enumerate(shapes.items())}
                util = validate_dict(arch, {k: v[0] for k, v in layers.items()})
                safe = validate_dict(arch, {k: v[1] for k, v in layers.items()})
                observations = {method: [] for method in METHODS}
                for i, (key, (_, _, geo, gain, random_u)) in enumerate(layers.items()):
                    ua, ur, va, vr, _, _ = geo
                    proj = right_null(ur.T, ua).T
                    cs = np.linalg.svd(ua.T@ur, compute_uv=False)
                    mode = np.diag(ur.T@proj)
                    energy = float(np.linalg.norm(proj)**2)
                    require(np.max(np.abs(cs-c)) < 2e-12 and
                            np.max(np.abs(mode-(1-c*c))) < 2e-12 and
                            abs(energy-K*(1-c*c)) < 2e-11, "ERR_LAW5")
                    b, a = util[key]
                    bs, ass = safe[key]
                    ap = right_null(ass, ua)
                    verify_allow(2*bs@(ap@ua), np.zeros((bs.shape[0], K)))
                    channel = vr.T@(2*bs@(ap@ur))
                    verify_allow(channel, np.diag(gain*(1-c*c)))
                    laws.setdefault(label, []).append((energy, float(np.max(np.abs(channel-np.diag(gain*(1-c*c)))))))
                    du, probes = 2*b@a, heldout(arch_id, i)
                    for method in METHODS:
                        start = time.perf_counter()
                        pair = merged(method, util[key], safe[key], ua, va, random_u,
                                      np.random.default_rng([197, arch_id, i]))
                        timings[method] += time.perf_counter()-start
                        bo, ao, s = factors(*pair, R, ALPHA)
                        require((bo.shape[0], ao.shape[1]) == shapes[key], "ERR_SHAPE")
                        eff = s*(bo@ao)
                        # All input coordinates, using the actual two CPU linear layers.
                        lin = torch.nn.functional.linear
                        inp = torch.eye(ao.shape[1], dtype=torch.float64, device="cpu")
                        y = s*lin(lin(inp, torch.from_numpy(ao)), torch.from_numpy(bo))
                        pe = float(np.linalg.norm(eff-y.numpy().T))
                        require(pe < 1e-10, "ERR_PEFT_REPLAY")
                        obs = observe(eff, du, geo, probes, pe)
                        if method in ("OrthNull-SVD", "TwoSided-SVD"):
                            require(obs["readout"] < 1e-9, "ERR_ALLOW_DRIFT")
                        if method == "OrthNull-SVD":
                            require(obs["drift"] < 1e-9, "ERR_ALLOW_DRIFT")
                        observations[method].append(obs)
                result[arch][label] = {m: pool(vals) for m, vals in observations.items()}
                for m, vals in observations.items():
                    combined.setdefault(m, []).extend(vals)
    law_report = {c: {"measured_mean_null_energy": round(sum(v[0] for v in vals)/len(vals), 12),
                      "expected_per_mode": round(1-float(c)**2, 12),
                      "max_projected_gain_error": float(format(max(v[1] for v in vals), ".6g"))}
                  for c, vals in laws.items()}
    return result, {m: pool(v) for m, v in combined.items()}, law_report, timings


def cpu_torch():
    # Never import a CUDA wheel just to discover its RSS. Use the *unpacked*
    # local CPU wheel on this workstation; no install, Hub access or model load.
    try:
        dist = importlib.metadata.distribution("torch")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ValueError("ERR_LOCAL_CPU_TORCH_REQUIRED") from exc
    if not dist.version.endswith("+cpu"):
        py = f"cp{sys.version_info.major}{sys.version_info.minor}"
        version = dist.version.split("+")[0]
        cache = Path.home()/".cache/uv/wheels-v8/index"
        suffix = sysconfig.get_config_var("EXT_SUFFIX")
        require(isinstance(suffix, str) and bool(suffix), "ERR_LOCAL_CPU_TORCH_REQUIRED")
        wheels = sorted(p for p in cache.glob(f"*/torch/{version}+cpu-{py}-{py}-*")
                        if (p/"torch/__init__.py").is_file() and (p/"torch/version.py").is_file()
                        and (p/"torch"/("_C" + suffix)).is_file())
        require(bool(wheels), "ERR_LOCAL_CPU_TORCH_REQUIRED")
        sys.path.insert(0, str(wheels[0]))
    torch = importlib.import_module("torch")
    require(torch.version.cuda is None and not torch.cuda.is_initialized(), "ERR_CPU_ONLY")
    torch.set_num_threads(1)
    return torch


def compute():
    start = time.perf_counter()
    oracle, controls = check_oracle_bridge(), negative_controls()
    torch = cpu_torch()
    by_arch, combined, law, timing = benchmark(torch)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(rss < 500*1024, "ERR_RSS")
    params = sum(R*(m+d) for m, d in module_shapes("gemma").values())
    identity = np.eye(2)
    u = identity[:, :1]
    l = np.diag([1., 3.])
    bl, al = compact(l, identity, 1)
    bc, ac = anchored(l, identity, u, u, 1, 1)
    counter = {"plain_rank1_allow_drift": float(np.linalg.norm(bl@al@u-u)),
               "anchored_rank1_allow_drift": float(np.linalg.norm(bc@ac@u-u))}
    require(counter == {"plain_rank1_allow_drift": 1., "anchored_rank1_allow_drift": 0.},
            "ERR_TRUNCATION_EXAMPLE")
    report = {"schema": "w2.surgery.v1", "scope": "synthetic module-local probes, not live full-model evaluation",
              "oracle": oracle, "r5": controls, "principal_angles": law, "truncation_witness": counter,
              "design": {"rank": R, "alpha": ALPHA, "d_model": 128, "d_ff": 256,
                         "architecture_ids": ["gemma-layout", "dual-attention-layout"],
                         "module_paths": {ar: list(module_shapes(ar)) for ar in by_arch},
                         "parameters_per_adapter_per_architecture": params,
                         "dimension_per_basis": K, "ood_seeds": OOD_SEEDS, "cosines": COSINES,
                         "probe_pairs_per_module_seed": PROBES, "tier_cycle": ["T2", "T3"],
                         "trim_keep": .2, "drop_probability": .5, "numeric_dtype": "float64",
                         "full_coordinate_replay": "CPU PyTorch linear(linear(I,A),B) * alpha/r"},
              "by_architecture_and_cosine": by_arch, "pooled": combined}
    telemetry = {"wall_seconds": round(time.perf_counter()-start, 4), "peak_rss_KiB": rss,
                 "merge_seconds_by_method": {m: round(v, 6) for m, v in timing.items()},
                 "torch_version": str(torch.__version__), "numpy_version": np.__version__}
    return report, telemetry


def core_profile():
    """One representative wide projection, no dense weight or PyTorch import."""
    rng = np.random.default_rng(571)
    m, d = 4096, 16384
    pairs = [(rng.normal(size=(m, R)), rng.normal(size=(R, d))) for _ in range(2)]
    u = frame(rng, d, K)
    ts = []
    for _ in range(3):
        start = time.perf_counter()
        surgery(*pairs[0], *pairs[1], u, R, ALPHA)
        ts.append(round(time.perf_counter()-start, 6))
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    require(rss < 500*1024, "ERR_RSS")
    return {"d_out": m, "d_in": d, "k": K, "r": R, "cpu_seconds_wall": ts, "peak_rss_KiB": rss}


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def _compare_cross_cpu(got, ref, path=""):
    require(type(got) is type(ref) or (isinstance(got, (int, float)) and isinstance(ref, float) and not isinstance(got, bool)), f"ERR_TYPE:{path}")
    if isinstance(ref, dict):
        require(set(got) == set(ref), f"ERR_KEYS:{path}")
        for k in ref:
            _compare_cross_cpu(got[k], ref[k], f"{path}.{k}")
    elif isinstance(ref, list):
        require(len(got) == len(ref), f"ERR_LEN:{path}")
        for i, (g_i, r_i) in enumerate(zip(got, ref)):
            _compare_cross_cpu(g_i, r_i, f"{path}[{i}]")
    elif isinstance(ref, float):
        require(math.isfinite(got) and math.isclose(float(got), ref, rel_tol=1e-9, abs_tol=1e-11), f"ERR_FLOAT:{path}:{got}!={ref}")
    else:
        require(got == ref, f"ERR_EXACT:{path}:{got!r}!={ref!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write-json", type=Path)
    group.add_argument("--check", action="store_true")
    group.add_argument("--check-ci", action="store_true")
    group.add_argument("--profile", action="store_true", help="measure full run; noncanonical telemetry only")
    group.add_argument("--time-core", action="store_true", help="measure a wide factor-space solve only")
    args = parser.parse_args()
    dest = Path(__file__).resolve().with_name("w2_results.json")
    if args.time_core:
        sys.stdout.buffer.write(canonical(core_profile()))
        return
    if args.write_json is not None:
        require(args.write_json.resolve() == dest and not dest.is_symlink(), "ERR_OUTPUT_PATH")
    report, telemetry = compute()
    data = canonical(report)
    if args.profile:
        sys.stdout.buffer.write(canonical(telemetry))
        return
    if args.check:
        require(data == dest.read_bytes(), "ERR_STALE_RESULTS")
    elif args.check_ci:
        _compare_cross_cpu(json.loads(data), json.loads(dest.read_bytes()))
    else:
        dest.write_bytes(data)
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main()
