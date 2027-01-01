"""W3: one-step conditional field forecasting on a cell-centred unit sphere.

The uncertainty experiment conditions on the observed grid and skip path. Three
independent noisy coarse reads (location Q, location K, field V) drive attention.
The fixed shadow is exact for the Jacobian, not for finite-noise softmax moments.
"""
import argparse
import importlib.metadata
import json
import math
import os
import resource
import sys
import sysconfig
from fractions import Fraction
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode = True


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--check-ci", action="store_true")
    group.add_argument("--write-json", type=Path)
    return parser.parse_args()


if __name__ == "__main__":
    # Handle help and usage errors before resolving or importing numerical dependencies.
    cli_args = parse_args()


def select_cpu_wheel():
    """Select the Linux CPU wheel before importing torch; hiding CUDA devices is not enough."""
    message = ("E_CPU_WHEEL: for <500 MiB RSS, use a CPU PyTorch environment "
               "(python -m pip install torch --index-url https://download.pytorch.org/whl/cpu "
               "in a fresh venv), or set UV_CACHE_DIR to a cache with the matching CPU wheel")
    try:
        dist = importlib.metadata.distribution("torch")
    except importlib.metadata.PackageNotFoundError:
        raise ValueError(message) from None
    if not dist.locate_file("torch/lib/libtorch_cuda.so").exists():
        return
    cache = Path(os.environ.get("UV_CACHE_DIR", Path.home() / ".cache" / "uv"))
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    version = dist.version.split("+")[0]
    for info in sorted((cache / "archive-v0").glob(f"*/torch-{version}+cpu.dist-info")):
        package = info.parent / "torch"
        if ((package / "__init__.py").is_file() and (package / ("_C" + suffix)).is_file()
                and not (package / "lib/libtorch_cuda.so").exists()):
            sys.path.insert(0, str(info.parent))
            return
    raise ValueError(message)


select_cpu_wheel()
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.set_default_dtype(torch.float64)
H, W, TILE, C = 16, 32, 4, 4
TRAIN, TEST = (101, 103, 107, 109, 113, 127), (211, 223, 227)
CAL = (131, 137, 139)
MC = 16384
ROOT = Path(__file__).resolve().parent
CENTRE = (2., -3., 4., 1.)


def require(ok, code):
    if not ok:
        raise ValueError(code)


def validate(means, variances):
    for x in (*means, *variances):
        require(bool(torch.isfinite(x).all()), "E_NONFINITE")
    for x in variances:
        require(bool((x >= 0).all()), "E_NEG_VAR")


def rational_row_certificate(a, v, k, q, uq, uk, uv, c):
    """Independent rational softmax differential, explicitly dense on tiny rows.

    For every normalized rational row, each score-derivative column sums to
    a_m*(1-sum(a)) = 0. Thus every shared-Q or independent-K sensitivity to a
    constant value shift vanishes *before* squaring. We check the coefficient
    itself as well as evaluations, not just a small difference of two floats.
    """
    R = Fraction
    if not all(isinstance(x, R) for x in (*a, *v, *k, q, uq, *uk, *uv, c)):
        raise ValueError("Q_DOMAIN")
    if any(len(xs) != len(a) for xs in (v, k, uk, uv)) or not a:
        raise ValueError("Q_DIMENSION")
    D = [[aj * (int(j == m) - am) for m, am in enumerate(a)] for j, aj in enumerate(a)]
    cols = list(zip(*D))
    if sum(a) != 1 or any(sum(col) != 0 for col in cols):
        raise ValueError("Q_PARTITION")

    def fixed(values, var_v):
        mean = sum(x * p for x, p in zip(values, a))
        kbar = sum(x * p for x, p in zip(k, a))
        g = [p * (x - mean) for p, x in zip(a, values)]
        via_dense = [sum(x * d for x, d in zip(values, col)) for col in cols]
        if via_dense != g:
            raise ValueError("Q_JACOBIAN")
        vpart = sum(p*p*u for p, u in zip(a, var_v))
        kpart = sum((z*q)**2*u for z, u in zip(g, uk))
        qpart = sum(z*(key-kbar) for z, key in zip(g, k))**2*uq
        dense = vpart + sum(z*key for z, key in zip(via_dense, k))**2*uq + kpart
        if dense != vpart + qpart + kpart:
            raise ValueError("Q_SHARED_QUERY")
        return dense

    delta = fixed([x+c for x in v], uv) - fixed(v, uv)
    zero = fixed([c]*len(a), [R(0)]*len(a))
    us = [key**2*uq + q*q*u for key, u in zip(k, uk)]
    bad = sum(c*c*sum(d*d*u for d, u in zip(row, us)) for row in D)
    if delta or zero:
        raise ValueError("Q_SHIFT")
    return delta, zero, bad


def exact_oracle():
    R = Fraction
    delta, zero, bad = rational_row_certificate(
        [R(1, 7), R(3, 14), R(9, 14)], [R(-5, 4), R(8, 9), R(6)],
        [R(3, 5), R(-4), R(2, 9)], R(2, 3), R(7, 18), [R(2), R(3, 5), R(1, 9)],
        [R(0), R(1, 30), R(3, 7)], R(71, 3))
    # A rational non-coordinate read. Null direction (1,-2); adding its
    # rank-one covariance tests arbitrary correlated noise confined to the kernel.
    read, n = (R(2), R(1)), (R(19, 5), R(-38, 5))
    dot = sum(x*y for x, y in zip(read, n))
    variance_delta = sum(x*y*s*t*R(10007, 3) for x, s in zip(read, n)
                         for y, t in zip(read, n))
    # For the deployed Omega, certify the coefficients of *every* nuisance
    # coordinate and covariance entry, rather than drawing a particular spike.
    omega = [[R(int(i == j)) for j in range(8)] for i in range(4)]
    b = [row[4:] for row in omega]
    if any(x for row in b for x in row) or any(x*y for row in b for x in row for y in row):
        raise ValueError("Q_NULL_COEFFICIENT")
    # Real equiangular three-band sine edges at -90,-30,30,90 degrees.
    # H/2 * successive differences telescope for any partition ending at +/-1.
    edges = [R(-1), -R(1, 2), R(1, 2), R(1)]
    bands = [R(3, 2)*(hi-lo) for lo, hi in zip(edges, edges[1:])]
    norm = sum(bands) / len(bands)
    row = tuple(R(i, 7) for i in range(10))
    half = lambda seq: seq[len(seq)//2:] + seq[:len(seq)//2]
    involution = half(half(row)) == row
    if (delta, zero, dot, variance_delta, norm, involution) != (0, 0, 0, 0, 1, True) or bad <= 0:
        raise ValueError("Q_ORACLE")
    return dict(shift_delta=str(delta), constant_fixed=str(zero), constant_eq33=str(bad),
                null_mean_delta=str(dot), null_variance_delta=str(variance_delta),
                quadrature_mean=str(norm), antipodal_involution=involution)


def weatherbench_lat_weights(h):
    edge = torch.linspace(-math.pi/2, math.pi/2, h+1)
    return h/2 * torch.diff(edge.sin())


def sphere_pad_v2(x, antipode=True):
    h, w = x.shape[-2:]
    require(w % 2 == 0 and h >= 2, "E_GRID")
    lon = (torch.arange(w) + (w//2 if antipode else 0)) % w
    y = torch.cat((x[..., :1, :].index_select(-1, lon), x,
                   x[..., h-1:h, :].index_select(-1, lon)), -2)
    return torch.cat((y[..., w-1:w], y, y[..., :1]), -1)


def attention(q, k, v, uq, uk, uv, fixed, bias=None):
    """One diagonal marginal per output, no key-by-key covariance per query."""
    validate((q, k, v) if bias is None else (q, k, v, bias), (uq, uk, uv))
    d = q.shape[1]
    logits = (q @ k.T) / math.sqrt(d)
    a = (logits if bias is None else logits + bias).softmax(-1)
    rel = v - v[:1]
    mu = a @ rel
    y = mu + v[:1]
    ukey = q.square() @ uk.T / d
    if fixed:
        dv = rel[None, :, :] - mu[:, None, :]
        dk = k[None, :, :] - (a @ k)[:, None, :]
        g = a[:, :, None] * dv
        jq = g.transpose(1, 2).bmm(dk) / math.sqrt(d)
        u = (g.square() * ukey[:, :, None]).sum(1) + (jq.square()*uq[:, None, :]).sum(2)
    else:
        us = ukey + uq @ k.square().T / d
        avc = a.square() * ((a.square()*us).sum(1, keepdim=True) + (1-2*a)*us)
        u = avc @ v.square()
    return y, u + a.square() @ uv


def geometry():
    lat = -math.pi/2 + (torch.arange(H)+0.5)*math.pi/H
    lon = (torch.arange(W)+0.5)*2*math.pi/W
    p, l = torch.meshgrid(lat, lon, indexing="ij")
    xyz = torch.stack((p.cos()*l.cos(), p.cos()*l.sin(), p.sin()))
    return p, xyz


def forcing_np(p, l, time):
    phase = l - 0.27*time
    return np.stack((np.cos(p)*np.cos(phase), np.sin(p), np.cos(p),
                     np.cos(p)**2 * np.sin(2*phase)))


def trajectories(seeds, ood):
    """Independent NumPy finite-volume teacher; no model convs/attention calls."""
    d = np.pi/H
    p, l = np.meshgrid(-np.pi/2 + (np.arange(H)+0.5)*d, (np.arange(W)+0.5)*d, indexing="ij")
    xyz = np.stack((np.cos(p)*np.cos(l), np.cos(p)*np.sin(l), np.sin(p)))
    def coarse(x):
        return x.reshape(-1, H//TILE, TILE, W//TILE, TILE).mean((2, 4)).reshape(len(x), -1)
    loc = coarse(xyz).T
    mass = coarse(np.cos(p)[None])[0]
    heat = np.exp(loc @ loc.T)*mass
    heat /= heat.sum(1, keepdims=True)
    modes = np.concatenate((xyz, (xyz[0]*xyz[1])[None], (xyz[2]**2-1/3)[None],
                            (np.cos(p)**3 * np.cos(3*l))[None]))
    result = []
    for order, seed in enumerate(seeds):
        rng = np.random.default_rng(seed)
        offset = (6 + 4*order) if ood else rng.uniform(-0.4, 0.4)
        cur = (np.array(CENTRE)[:, None, None] + offset +
               np.einsum("cm,mhw->chw", rng.normal(size=(C, len(modes))), modes))
        for time in range(3):
            solar = forcing_np(p, l, time + seed % 19)
            north = np.concatenate((cur[:, 1:], np.roll(cur[:, H-1:H], W//2, axis=2)), axis=1)
            south = np.concatenate((np.roll(cur[:, :1], W//2, axis=2), cur[:, :H-1]), axis=1)
            east, west = np.roll(cur, -1, axis=2), np.roll(cur, 1, axis=2)
            lap = ((east+west-2*cur)/np.cos(p)**2 +
                   (np.cos(p+d/2)*(north-cur) + np.cos(p-d/2)*(south-cur))/np.cos(p))
            low = (coarse(cur) @ heat.T).reshape(C, H//TILE, W//TILE)
            low = low.repeat(TILE, 1).repeat(TILE, 2)
            dipole = np.einsum("chw,mhw,hw->cm", cur, xyz, np.cos(p))
            dipole = np.einsum("cm,mhw->chw", dipole*3/np.cos(p).sum(), xyz)
            anomaly = cur - (cur*np.cos(p)).sum((1, 2), keepdims=True)/np.cos(p).sum()
            nxt = cur + (0.14*(east-west)/2 - 0.09*np.cos(p)*(north-south)/2 +
                         0.002*lap + 0.035*solar + 0.075*(low-cur) + 0.023*(dipole-anomaly))
            noisy = cur + rng.normal(0, 0.002, cur.shape)
            null = rng.normal(0, 0.06, (C, H//TILE, W//TILE))
            result.append(tuple(torch.from_numpy(x.copy()) for x in (noisy, nxt, solar, null)))
            cur = nxt
    return result


class Micro(nn.Module):
    def __init__(self, ws, hbri):
        super().__init__()
        gen = torch.Generator().manual_seed(4051)
        p, xyz = geometry()
        mass = weatherbench_lat_weights(H)
        self.register_buffer("mass", mass[:, None])
        self.register_buffer("p", p)
        self.register_buffer("xyz", xyz)
        self.register_buffer("centre", torch.tensor(CENTRE)[:, None, None])
        self.register_buffer("pos", F.avg_pool2d(xyz, TILE).flatten(1).T.contiguous())
        self.register_buffer("bias", F.avg_pool2d(mass[:, None].expand(H, W)[None], TILE).flatten().log())
        # Omega_read = diag(I4,0); its image is its observable row space.
        self.register_buffer("projector", torch.diag(torch.tensor([1.]*4 + [float(not hbri)]*4)))
        bank = torch.zeros(4, 3, 3)
        bank[0, 1] = torch.tensor([-0.5, 0., 0.5])
        bank[1, :, 1] = bank[0, 1].clone()
        bank[2, 1] = torch.tensor([1., -2., 1.])
        bank[3, :, 1] = bank[2, 1].clone()
        harmonics = 3*xyz*mass[:, None]/(H*W)
        if not ws:
            bank = torch.randn(bank.shape, generator=gen)/3
            harmonics = torch.randn(harmonics.shape, generator=gen)/(H*W)**0.5
        self.stem = nn.Parameter(bank[:, None], requires_grad=False)
        self.analysis = nn.Parameter(harmonics[:, None], requires_grad=False)
        # Disjoint support across rows preserves within-stream diagonal noise.
        def read_map(dim, gain):
            w = torch.zeros(dim, 8)
            idx = torch.arange(dim)
            w[idx, idx] = gain if ws else torch.randn(dim, generator=gen)
            w[idx, 4+idx] = 0.25 if ws else torch.randn(dim, generator=gen)*0.35
            return nn.Parameter(w, requires_grad=False)
        self.qmap = read_map(3, 3**0.25)
        self.kmap = read_map(3, 3**0.25)
        self.vmap = read_map(4, 1.)
        self.head = nn.Parameter(torch.zeros(C, 6) if ws else torch.randn(C, 6, generator=gen)*0.05)
        self.register_buffer("diff_std", torch.ones(C))
        self.ws = ws

    def streams(self, cur, null, strength):
        loc = torch.cat((self.pos, torch.zeros(len(self.pos), 1)), 1)
        field = F.avg_pool2d(cur, TILE).flatten(1).T
        nuisance = null.flatten(1).T * strength

        def read(base, w, variance):
            x = torch.cat((base, nuisance), 1)
            u = torch.cat((torch.full_like(base, variance),
                           torch.full_like(nuisance, (0.015*strength)**2)), 1)
            weight = w @ self.projector
            return x @ weight.T, u @ weight.square().T
        q, uq = read(loc, self.qmap, 0.0001)
        k, uk = read(loc, self.kmap, 0.0001)
        v, uv = read(field, self.vmap, 0.000004)
        return q, k, v, uq, uk, uv

    def features(self, row, fixed, strength):
        cur, _, solar, null = row
        validate((cur, solar, null), ())
        require(math.isfinite(strength), "E_NONFINITE")
        streams = self.streams(cur, null, strength)
        y, u = attention(*streams, fixed, self.bias)
        phys = cur - self.centre
        anomaly = phys - (phys*self.mass).mean((1, 2), keepdim=True)
        padded = sphere_pad_v2(anomaly[:, None]) if self.ws else F.pad(anomaly[:, None], (1,)*4)
        dx, dy, dxx, dyy = F.conv2d(padded, self.stem).unbind(1)
        p, half = self.p, math.pi/(2*H)
        lap = dxx/p.cos().square() + math.cos(half)*dyy - 2*math.sin(half)*p.tan()*dy
        coeff = F.conv2d(anomaly[:, None], self.analysis)[:, :, 0, 0]
        dipole = torch.einsum("cm,mhw->chw", coeff, self.xyz)
        up = y.T.reshape(C, H//TILE, W//TILE).repeat_interleave(TILE, 1).repeat_interleave(TILE, 2)
        return torch.stack((dx, dy*p.cos(), lap, solar, dipole-anomaly, up-cur), -1), u, streams

    def forward(self, row, fixed, strength):
        feat, u, streams = self.features(row, fixed, strength)
        forecast = row[0] + (feat*self.head[:, None, None]).sum(-1)*self.diff_std[:, None, None]
        gain = self.diff_std*self.head[:, -1]
        spread = (u*gain.square()).T.reshape(C, H//TILE, W//TILE)
        return forecast, spread.repeat_interleave(TILE, 1).repeat_interleave(TILE, 2), streams

    def fit(self, rows):
        target = torch.stack([row[1]-row[0] for row in rows])
        validate((target,), ())
        self.diff_std.copy_(target.std((0, 2, 3), unbiased=False))
        design = torch.stack([self.features(row, True, 1)[0] for row in rows])
        for c in range(C):
            x = design[:, c].reshape(-1, self.head.shape[1])
            y = target[:, c].flatten()/self.diff_std[c]
            # Common ridge about the initialization, per training grid point.
            gram = x.T @ x / len(x)
            self.head[c].copy_(torch.linalg.solve(gram + 1e-6*torch.eye(len(gram)),
                               x.T @ y / len(x) + 1e-6*self.head[c]))


def shift_errors(streams, fixed, bias):
    q, k, v, uq, uk, uv = streams
    base = attention(*streams, fixed, bias)[1]
    return [float((attention(q, k, v+c, uq, uk, uv, fixed, bias)[1]-base).abs().max())
            for c in (10., 50.)]


def topology_gate(padder):
    x = torch.arange(24).reshape(4, 6)
    padded = padder(x)
    for i in range(6):
        for j in range(8):
            source = x[min(3, max(0, i-1)), (j-1 + 3*int(i in (0, 5))) % 6]
            require(bool(padded[i, j] == source), "E_TOPOLOGY")


def quadrature_gate(w):
    require(abs(float(w.mean())-1) < 1e-14 and bool((w > 0).all()), "E_QUADRATURE")


def persistence_gate(model, row):
    err = float((model(row, True, 1)[0]-row[0]).abs().max())
    require(err == 0, "E_PERSIST")
    return err


def null_drifts(model, row, fixed):
    y, u, _ = model(row, fixed, 1)
    z, t, _ = model(row, fixed, 100)
    return float((y-z).abs().max()), float((u-t).abs().max())


@torch.no_grad()
def negative_controls():
    """Apply counterfactual mutations to the live operators; match exact codes."""
    out = {}

    def reject(code, fn):
        try:
            fn()
        except ValueError as exc:
            if str(exc) != code:
                raise
            out.setdefault(code, 0)
            out[code] += 1
        else:
            raise ValueError("E_ESCAPED_MUTANT:" + code)

    row = trajectories(TEST[:1], True)[0]
    model = Micro(True, True)
    streams = model.streams(row[0], row[3], 100)
    def shift_gate(kernel_fixed):
        require(max(shift_errors(streams, kernel_fixed, model.bias)) < 1e-12, "E_SHIFT")
    shift_gate(True)
    reject("E_SHIFT", lambda: shift_gate(False))
    topology_gate(sphere_pad_v2)
    reject("E_TOPOLOGY", lambda: topology_gate(lambda x: sphere_pad_v2(x, False)))
    persistence_gate(model, row)
    model.head[:, -1].fill_(1.)
    reject("E_PERSIST", lambda: persistence_gate(model, row))
    require(null_drifts(model, row, True) == (0., 0.), "E_READ_NULL")
    model.projector[4, 4] = 1.
    dm, dv = null_drifts(model, row, True)
    for drift in (dm, dv):
        reject("E_READ_NULL", lambda: require(drift == 0., "E_READ_NULL"))
    w = weatherbench_lat_weights(H)
    quadrature_gate(w)
    reject("E_QUADRATURE", lambda: quadrature_gate(2*w))
    for index, value, code in ((3, -1., "E_NEG_VAR"), (4, -1., "E_NEG_VAR"),
                               (5, -1., "E_NEG_VAR"), (0, math.nan, "E_NONFINITE"),
                               (5, math.inf, "E_NONFINITE")):
        data = list(streams)
        data[index] = data[index].clone()
        data[index][0, 0] = value
        reject(code, lambda: attention(*data, True))
    invalid_solar = row[2].clone()
    invalid_solar[0, 0, 0] = math.nan
    reject("E_NONFINITE", lambda: model((row[0], row[1], invalid_solar, row[3]), True, 1))
    return out


def monte_carlo(model, row, token, seed):
    """Sample noisy *pre-projection* reads; independently run nonlinear NumPy softmax.

    Return forecast errors relative to the model's nominal mean at the probe.
    Samples include the fitted output gain, but no noise on the conditioned skip.
    """
    rng = np.random.default_rng(seed)
    cur, _, _, null = row
    iy, ix = divmod(token, W//TILE)
    r, c = iy*TILE+1, ix*TILE+1
    loc = np.column_stack((model.pos.numpy(), np.zeros(len(model.pos))))
    field = cur.numpy().reshape(C, H//TILE, TILE, W//TILE, TILE).mean((2, 4)).reshape(C, -1).T
    nuisance = null.numpy().reshape(C, -1).T*100
    zloc, zfield = (np.column_stack((x, nuisance)) for x in (loc, field))
    proj = model.projector.numpy()
    qmap, kmap, vmap = (proj.T @ w.numpy().T for w in (model.qmap, model.kmap, model.vmap))
    loc_sigma = np.array([0.01]*4 + [1.5]*4)
    field_sigma = np.array([0.002]*4 + [1.5]*4)
    feat, _, _ = model.features(row, True, 100)
    head = model.head.numpy()*model.diff_std.numpy()[:, None]
    local = cur[:, r, c].numpy() + (feat[:, r, c, :5].numpy()*head[:, :5]).sum(1)
    center = model(row, True, 100)[0][:, r, c].numpy()
    samples = np.empty((MC, C), dtype=np.float64)
    for start in range(0, MC, 256):
        b = min(256, MC-start)
        q = (zloc[token] + rng.standard_normal((b, 8))*loc_sigma) @ qmap
        k = (zloc + rng.standard_normal((b, *zloc.shape))*loc_sigma) @ kmap
        v = (zfield + rng.standard_normal((b, *zfield.shape))*field_sigma) @ vmap
        s = np.einsum("br,bjr->bj", q, k)/math.sqrt(q.shape[-1]) + model.bias.numpy()
        a = np.exp(s-s.max(1, keepdims=True))
        attn = np.einsum("bj,bjd->bd", a/a.sum(1, keepdims=True), v)
        samples[start:start+b] = local + (attn-cur[:, r, c].numpy())*head[:, -1] - center
    return samples


def calibration(probes):
    ratios, one, two, nll, regret = [], [], [], [], []
    for errors, u in probes:
        ref = errors.var(axis=0, ddof=1)
        require(np.all(ref > 0) and np.all(u > 0), "E_DEGENERATE_PROBE")
        ratios.extend(u/ref)
        z = errors/np.sqrt(u)
        one.append((np.abs(z) <= 1).mean())
        two.append((np.abs(z) <= 2).mean())
        score = 0.5*(np.log(2*np.pi*u) + (z*z).mean(0))
        nll.append(score.mean())
        # Oracle Gaussian has the same nominal mean and empirical optimal variance.
        regret.append((score - 0.5*(np.log(2*np.pi*(errors**2).mean(0))+1)).mean())
    return dict(mean_ratio=float(np.mean(ratios)),
                max_rel_err=float(np.max(np.abs(np.array(ratios)-1))),
                coverage_1sigma=float(np.mean(one)), coverage_2sigma=float(np.mean(two)),
                nll=float(np.mean(nll)), nll_excess=float(np.mean(regret)))


def unresolved_variance(model, fixed, calibration_rows):
    """Held-out ID moment matching for a constant additional field-error variance.

    Keep this separate from the conditional propagation benchmark. Use only
    low-nuisance calibration trajectories, never OOD targets or MC probes.
    """
    residual = []
    for row in calibration_rows:
        mean, var, _ = model(row, fixed, 1)
        residual.append((((row[1]-mean).square()-var)*model.mass).mean((1, 2)))
    return torch.stack(residual).mean(0).clamp_min(0)


def evaluate(model, fixed, rows, mc_rows, floor):
    sq, clean_sq, persistence_sq, shift, null = [], [], [], [0., 0.], [0., 0.]
    probes, field_coverage1, field_coverage2, field_nll = [], [], [], []
    total_scores = []
    for i, row in enumerate(rows):
        pred, var, streams = model(row, fixed, 100)
        normal, normal_var, _ = model(row, fixed, 1)
        validate((pred,), (var,))
        require(bool((var > 0).all()), "E_DEGENERATE_SPREAD")
        residual = pred-row[1]
        z = residual / var.sqrt()
        field_coverage1.append(float(((z.abs() <= 1)*model.mass).mean()))
        field_coverage2.append(float(((z.abs() <= 2)*model.mass).mean()))
        field_nll.append(float((0.5*(math.log(2*math.pi)+var.log()+z.square())*model.mass).mean()))
        total = var + floor[:, None, None]
        ztotal = residual / total.sqrt()
        total_scores.append([float((x*model.mass).mean()) for x in
                             (ztotal.abs() <= 1, ztotal.abs() <= 2,
                              0.5*(math.log(2*math.pi)+total.log()+ztotal.square()))])
        sq.append(float(((pred-row[1]).square()*model.mass).mean()))
        clean_sq.append(float(((normal-row[1]).square()*model.mass).mean()))
        persistence_sq.append(float(((row[0]-row[1]).square()*model.mass).mean()))
        shift = list(map(max, shift, shift_errors(streams, fixed, model.bias)))
        null = list(map(max, null, [float((pred-normal).abs().max()), float((var-normal_var).abs().max())]))
        if i in mc_rows:
            token, errors = mc_rows[i]
            iy, ix = divmod(token, W//TILE)
            probes.append((errors, var[:, iy*TILE+1, ix*TILE+1].numpy()))
    return dict(rmse=math.sqrt(sum(sq)/len(sq)), low_nuisance_rmse=math.sqrt(sum(clean_sq)/len(sq)),
                persistence_rmse=math.sqrt(sum(persistence_sq)/len(sq)), shift_10=shift[0],
                shift_50=shift[1], null_mean_drift=null[0], null_variance_drift=null[1],
                field_coverage_1sigma=float(np.mean(field_coverage1)),
                field_coverage_2sigma=float(np.mean(field_coverage2)), field_nll=float(np.mean(field_nll)),
                total_field=dict(zip(("coverage_1sigma", "coverage_2sigma", "nll"),
                                     np.mean(total_scores, axis=0).tolist()),
                                 added_variance=floor.tolist()),
                **calibration(probes))


def interference(arms):
    """Strict measured Pareto test, not a tolerance fitted to Monte Carlo noise."""
    def losses(m):
        return {"forecast": {"rmse": m["rmse"]},
                "shift": {k: m[k] for k in ("shift_10", "shift_50")},
                "spread": {"abs_ratio_error": abs(m["mean_ratio"]-1),
                           "max_rel_err": m["max_rel_err"],
                           "coverage1_gap": abs(m["coverage_1sigma"]-math.erf(1/math.sqrt(2))),
                           "coverage2_gap": abs(m["coverage_2sigma"]-math.erf(math.sqrt(2))),
                           "nll": m["nll"], "nll_excess": m["nll_excess"]},
                "read_null": {k: m[k] for k in ("null_mean_drift", "null_variance_drift")}}
    full = losses(arms["FULL_BRAID"])
    comparisons = {}
    for arm, m in arms.items():
        if arm != "FULL_BRAID":
            alternative = losses(m)
            comparisons[arm] = {axis: [k for k, value in metrics.items()
                                       if value > alternative[axis][k]+1e-12]
                                for axis, metrics in full.items()}
    axes = {axis: not any(other[axis] for other in comparisons.values()) for axis in full}
    return dict(matches_or_beats_all=all(axes.values()), axis_pass=axes,
                absolute_roundoff_tolerance=1e-12, worse_metrics_by_comparator=comparisons)


@torch.no_grad()
def experiment():
    torch.manual_seed(20261205)
    require(torch.version.cuda is None and torch.get_num_threads() == 1, "E_CPU")
    require(len(set(TRAIN+TEST+CAL)) == len(TRAIN+TEST+CAL), "E_SPLIT")
    oracle, mutants = exact_oracle(), negative_controls()
    train, test = trajectories(TRAIN, False), trajectories(TEST, True)
    calibration_rows = trajectories(CAL, False)
    arms, models = {}, {}
    names = {(False, False): ("B0_random_eq33", "A2_fixed_eq33"),
             (True, False): ("A1_ws_nanocast", "P12_ws_eq33"),
             (False, True): ("A3_hbri_obs", "P23_eq33_hbri"),
             (True, True): ("P13_ws_hbri", "FULL_BRAID")}
    for (ws, hbri), (buggy, fixed) in names.items():
        model = Micro(ws, hbri)
        init = float((model(train[0], True, 1)[0] - train[0][0]).abs().max())
        if ws:
            require(init == 0., "E_PERSIST")
        model.fit(train)
        count = sum(p.numel() for p in model.parameters())
        require(count < 250000, "E_PARAMS")
        models[buggy+"|"+fixed] = dict(parameters=count, fitted=model.head.numel(),
                                       init_persistence_max_abs=init, diff_std=model.diff_std.tolist(),
                                       fitted_head=model.head.tolist())
        probes = {}
        for j in range(len(TEST)):
            i, token = j*3+2, (3+11*j) % len(model.pos)
            probes[i] = (token, monte_carlo(model, test[i], token, TEST[j]+14001))
        for name, fix in ((buggy, False), (fixed, True)):
            floor = unresolved_variance(model, fix, calibration_rows)
            arms[name] = evaluate(model, fix, test, probes, floor)
    full = arms["FULL_BRAID"]
    require(max(full["shift_10"], full["shift_50"]) < 1e-12, "E_SHIFT")
    require(full["null_mean_drift"] == full["null_variance_drift"] == 0., "E_READ_NULL")
    require(full["max_rel_err"] < 0.08 and abs(full["mean_ratio"]-1) < 0.04, "E_MC")
    require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 500*1024, "E_RSS")
    return dict(protocol=dict(grid=[H, W], coarse_grid=[H//TILE, W//TILE], dtype="float64",
                              training_seeds=list(TRAIN), ood_seeds=list(TEST), steps_per_seed=3,
                              calibration_seeds=list(CAL), total_field="supplemental ID-calibrated floor + conditional variance",
                              field_offsets=[6, 10, 14], input_noise_sd=0.002, nuisance_multiplier=100,
                              nuisance_variance_multiplier=10000, ridge=1e-6,
                              mc_samples_per_probe=MC, mc_token_indices=[3, 14, 25], mc_step=3,
                              mc_channels=C, mc_common_random_numbers=True,
                              shift_units="attention variance before fitted residual gain",
                              spread_units="conditional forecast at third step; independent coarse Q/K/V reads",
                              forecast_metric="one-step, teacher-forced, whole sphere; band area weighted",
                              spread_reference="nonlinear MC, not total field-error uncertainty",
                              nll_units="nats per scalar in field units; excess relative to same-mean Gaussian oracle",
                              torch=str(torch.__version__), numpy=np.__version__),
                oracle=oracle, negative_controls=mutants, models=models, arms=arms,
                pareto_interference=interference(arms))


def compare_cross_cpu(got, ref, path=""):
    require(type(got) is type(ref) or (isinstance(got, (int, float)) and isinstance(ref, float) and not isinstance(got, bool)), f"E_TYPE:{path}")
    if isinstance(ref, dict):
        require(set(got) == set(ref), f"E_KEYS:{path}")
        for k in ref:
            if path == ".protocol" and k in ("torch", "numpy"):
                require(isinstance(got[k], str) and bool(got[k]), f"E_VER:{path}.{k}")
                continue
            compare_cross_cpu(got[k], ref[k], f"{path}.{k}")
    elif isinstance(ref, list):
        require(len(got) == len(ref), f"E_LEN:{path}")
        for i, (g_i, r_i) in enumerate(zip(got, ref)):
            compare_cross_cpu(g_i, r_i, f"{path}[{i}]")
    elif isinstance(ref, float):
        require(math.isfinite(got) and math.isclose(float(got), ref, rel_tol=1e-7, abs_tol=1e-9), f"E_FLOAT:{path}:{got}!={ref}")
    else:
        require(got == ref, f"E_EXACT:{path}:{got!r}!={ref!r}")


def main(args):
    dest = ROOT / "w3_results.json"
    if args.write_json:
        require(args.write_json.resolve() == dest and not dest.is_symlink(), "E_OUTPUT_PATH")
    result = experiment()
    data = (json.dumps(result, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")
    if args.check:
        require(dest.read_bytes() == data, "E_CANONICAL_MISMATCH")
    elif args.check_ci:
        compare_cross_cpu(json.loads(data), json.loads(dest.read_bytes()))
    else:
        dest.write_bytes(data)
    sys.stdout.buffer.write(data)


if __name__ == "__main__":
    main(cli_args)
