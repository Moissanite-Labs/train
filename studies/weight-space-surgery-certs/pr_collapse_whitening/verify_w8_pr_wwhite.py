"""W8 synthetic oracle. Run with python3 -I -B verify_w8_pr_wwhite.py --check."""

import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import random


F = Fraction
D, K, BLOCK = 64, 32, 8
SEEDS = tuple(range(101, 109))
SIZES = (24, 32, 48, 64, 128, 512)
OUT = Path(__file__).with_name("w8_results.json")
_sumprod = getattr(math, "sumprod", lambda u, v: sum(a * b for a, b in zip(u, v, strict=True)))


def pr(spectrum):
    s = tuple(map(F, spectrum))
    if not s or min(s) < 0 or not any(s):
        raise ValueError("a nonzero PSD spectrum is required")
    return sum(s) ** 2 / sum(x * x for x in s)


def spike(d, k, alpha):
    a = F(alpha)
    if not (0 < k <= d and a >= 1):
        raise ValueError("invalid spike")
    m = d - k
    return (k*a+m)**2 / (k*a*a+m), k + 2*m/a + m*m/(k*a*a)


def dot(u, v):
    return sum(a*b for a, b in zip(u, v, strict=True))


def cosine2(x, c):
    return F(dot(x, c)**2, dot(x, x)*dot(c, c))


def exact_cos(x, c):
    squares = [F(dot(v, v)) for v in (x, c)]
    lengths = [math.isqrt(z.numerator) for z in squares]
    if any(z != n*n for z, n in zip(squares, lengths)):
        raise ValueError("non-integral norm")
    return F(dot(x, c), math.prod(lengths))


def scale_head(x, s):
    return (s*x[0], *x[1:])


def krein():
    rng = random.Random(5102)
    records = []
    while len(records) < 20:
        a, b, c, d = (F(rng.randint(-9, 9), rng.randint(1, 9)) for _ in range(4))
        det = a*d-b*c
        if not det:
            continue
        h, j, k = a*a-c*c, a*b-c*d, b*b-d*d
        u, v = (d-b)/det, (a-c)/det
        delta, null = h*k-j*j, h*u*u+2*j*u*v+k*v*v
        records.append(dict(W=list(map(str, (a, b, c, d))), det_W=str(det),
                            det_form=str(delta), preimage=list(map(str, (u, v))),
                            quadratic=str(null), passed=delta == -det**2 < 0 and
                            delta != 1 and (u != 0 or v != 0) and null == 0))
    q, negative = F(1)**2-F(1)**2, F(0)**2-F(1)**2
    return dict(null_vector=[1, 1], null_form=str(q), negative_direction=[0, 1],
                negative_form=str(negative), congruences=records,
                passed=q == 0 and negative == -1 and all(r["passed"] for r in records))


def exact():
    spectra = {"isotropic": [7]*8, "geometric": [F(1, 2**i) for i in range(8)],
               "single_spike": [400]+[1]*7, "k_spike": [50]*3+[1]*61,
               "rank_one": [1]+[0]*7}
    bounds, witnesses = {}, {}
    for name, s in spectra.items():
        p = pr(s)
        # d*sum(x^2)-sum(x)^2 = sum_{i<j}(x_i-x_j)^2.
        slack = len(s)*sum(x*x for x in s)-sum(s)**2
        lower = sum(s)**2-sum(x*x for x in s)
        bounds[name] = dict(pr=str(p), upper_slack=str(slack), lower_slack=str(lower),
                            passed=1 <= p <= len(s) and
                            (p == len(s)) == (len(set(s)) == 1) and
                            lower == 2*sum(x*y for i, x in enumerate(s) for y in s[:i]) and
                            slack == sum((x-y)**2 for i, x in enumerate(s) for y in s[:i]))
    for name, k, a, expect_lt_6 in (
        ("transverse-interp", 3, 6000, True),
        ("HistoConceptBench_3", 3, 50, True),
        ("HistoConceptBench_5_alpha40_boundary", 5, 40, False),
        ("HistoConceptBench_5_alpha150", 5, 150, True),
    ):
        p, bound = spike(64, k, a)
        witnesses[name] = dict(d=64, k=k, alpha=a, pr=str(p), upper=str(bound),
                               formula_ok=p == pr([a]*k+[1]*(64-k)) and p <= bound,
                               below_six=p < 6, expected_below_six=expect_lt_6,
                               threshold_check_ok=(p < 6) if expect_lt_6 else (p > 6))
    x, pos, neg = (1, 1)+(0,)*6, (F(1, 4), 1)+(0,)*6, (F(1, 2), 0, 1)+(0,)*5
    integer = ((1, 4, 24, 4, 4, 0, 0, 0), (0, 1)+(0,)*6, (1,)+(0,)*7)
    stages, s, t, spectrum = {}, (x, pos, neg), integer, (1,)*8
    for name, scale in (("iso", 1), ("spike", 20), ("white", F(1, 20))):
        s = tuple(scale_head(v, scale) for v in s)
        t = tuple(scale_head(v, scale) for v in t)
        spectrum = scale_head(spectrum, scale**2)
        cp, cn = (cosine2(s[0], v) for v in s[1:])
        ip, inn = (exact_cos(t[0], v) for v in t[1:])
        stages[name] = dict(pr=str(pr(spectrum)), cos2=list(map(str, (cp, cn))),
                            comparison_without_x_norm=[str(z*dot(s[0], s[0])) for z in (cp, cn)],
                            cos2_margin=str(cp-cn), integer_cos=list(map(str, (ip, inn))),
                            integer_margin=str(ip-inn))
    drift = F(stages["white"]["cos2_margin"])-F(stages["iso"]["cos2_margin"])
    margin_ok = (stages["white"] == stages["iso"] and drift == 0 and
                 stages["iso"]["pr"] == "8" and stages["spike"]["pr"] == "165649/160007" and
                 F(stages["spike"]["pr"]) < 2 and
                 stages["iso"]["comparison_without_x_norm"] == ["25/17", "1/5"] and
                 stages["spike"]["comparison_without_x_norm"] == ["10201/26", "40000/101"] and
                 all(F(stages["iso"][key]) > 0 > F(stages["spike"][key])
                     for key in ("cos2_margin", "integer_margin")))
    return dict(bounds=bounds, witnesses=witnesses, obstruction=stages, integer_witness=integer,
                cos2_margin_drift=str(drift), margin_ok=margin_ok, krein=krein())


def jacobi(matrix, max_sweeps=6, threshold=1e-10):
    """Cyclic symmetric rotations. Eigenvectors are columns; never use a partial fit."""
    n = len(matrix)
    if not n or any(len(row) != n for row in matrix):
        raise ValueError("expected a nonempty square matrix")
    a = [list(map(float, row)) for row in matrix]
    if any(not math.isfinite(x) or x != a[j][i]
           for i, row in enumerate(a) for j, x in enumerate(row)):
        raise ValueError("expected finite symmetric matrix")
    v = [[float(i == j) for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        changed = False
        for p in range(n):
            for q in range(p+1, n):
                z = a[p][q]
                if abs(z) <= threshold:
                    continue
                changed = True
                tau = (a[q][q]-a[p][p])/(2*z)
                t = math.copysign(1, tau)/(abs(tau)+math.hypot(1, tau))
                c = 1/math.hypot(1, t)
                s = t*c
                a[p][p] -= t*z
                a[q][q] += t*z
                a[p][q] = a[q][p] = 0.
                for i in range(n):
                    if i != p and i != q:
                        u, w = a[i][p], a[i][q]
                        a[i][p] = a[p][i] = c*u-s*w
                        a[i][q] = a[q][i] = s*u+c*w
                    u, w = v[i][p], v[i][q]
                    v[i][p], v[i][q] = c*u-s*w, s*u+c*w
        if not changed:
            break
    if any(abs(a[i][j]) > threshold for i in range(n) for j in range(i)):
        raise ArithmeticError("Jacobi did not converge")
    return [a[i][i] for i in range(n)], v


def inverse_root(eig, ridge, shrinkage, mean):
    vals, vec = eig
    if min(vals) < -1e-10 or not (ridge >= 0 and 0 <= shrinkage <= 1):
        raise ValueError("ZCA requires PSD input and nonnegative regularization")
    adjusted = [(1-shrinkage)*max(0., x)+shrinkage*mean+ridge for x in vals]
    if min(adjusted) <= 0:
        raise ValueError("singular ZCA without regularization")
    weighted = [[x/math.sqrt(z) for x, z in zip(row, adjusted)] for row in vec]
    return [[_sumprod(row, col) for col in vec] for row in weighted]


def compute_zca_whitener(matrix, reg=1e-6, shrinkage=0.):
    eig = jacobi(matrix)
    return inverse_root(eig, reg, shrinkage, sum(eig[0])/len(matrix))


def unit(v):
    norm = math.sqrt(_sumprod(v, v))
    return [x/norm for x in v]


def frame(rng, n):
    basis = []
    for _ in range(n):
        v = [rng.gauss(0, 1) for _ in range(n)]
        for b in basis:
            p = _sumprod(b, v)
            v = [x-p*y for x, y in zip(v, b)]
        basis.append(unit(v))
    return basis


def calibration(seed, scales):
    """Antithetic, stratified tight frames; each pair is two unlabeled vectors.

    Two thirds sample the core, the rest cycle through seven nuisance blocks.
    Inverse-frequency amplitudes give the latent reference identity covariance.
    """
    rng = random.Random(seed)
    frames = [[] for _ in range(D//BLOCK)]
    sums = [[[0.]*BLOCK for _ in range(BLOCK)] for _ in frames]
    for pair in range(256):
        b = 0 if pair % 3 != 2 else 1+(pair//3)%7
        if not frames[b]:
            frames[b] = frame(rng, BLOCK)
        amp = math.sqrt(BLOCK*(1.5 if b == 0 else 21.))
        v = [x*amp*scales[b*BLOCK+i] for i, x in enumerate(frames[b].pop())]
        # The pair (+v,-v) has mean zero and contributes 2 vv^T.
        for i in range(BLOCK):
            for j in range(i+1):
                sums[b][i][j] += 2*v[i]*v[j]
        n = 2*(pair+1)
        if n in SIZES:
            yield n, [[[a[max(i,j)][min(i,j)]/n for j in range(BLOCK)]
                       for i in range(BLOCK)] for a in sums]


def dataset(seed):
    """Matched latent patches; the bank shares signal but reverses background variation."""
    rng = random.Random(seed)
    bank, latent, patches, labels = [], [], [], []
    for _ in range(K):
        bg = [rng.uniform(-math.sqrt(3), math.sqrt(3)) for _ in range(3)]
        signal = [x*math.sqrt(5) for x in unit([rng.gauss(0, 1) for _ in range(5)])]
        latent.append((bg, signal))
        bank.append([.025*u+.16*(j == 2) for j, u in enumerate(bg)]
                    + signal + [.08*rng.gauss(0, 1) for _ in range(56)])
    # Randomized DCT columns balance nuisance variance at finite N without using labels.
    frequencies = rng.sample(range(1, 160), 56)
    order = rng.sample(range(160), 160)
    for i, row in enumerate(order):
        label = i % K
        bg, signal = latent[label]
        phase = math.pi*(row+.5)/160
        patches.append([2*(j == 2)-u for j, u in enumerate(bg)] + signal
                       + [math.sqrt(2)*math.cos(phase*k) for k in frequencies])
        labels.append(label)
    return patches, bank, labels


def scores(patches, bank):
    bank = [unit(v) for v in bank]
    return [[_sumprod(x, c) for c in bank] for x in map(unit, patches)]


def metrics(table, labels):
    """Pooled true-vs-wrong AUROC with half credit for ties."""
    positives, negatives, margin, active = [], [], 0., 0
    for row, label in zip(table, labels, strict=True):
        pos = row[label]
        neg = sorted(row[:label]+row[label+1:])
        positives.append(pos)
        negatives.extend(neg)
        margin += pos-sum(neg[-10:])/10
        active += sum(x > .5 for x in neg)
    negatives.sort()
    lo = hi = wins2 = 0
    for p in sorted(positives):
        while lo < len(negatives) and negatives[lo] < p:
            lo += 1
        hi = max(lo, hi)
        while hi < len(negatives) and negatives[hi] == p:
            hi += 1
        wins2 += lo+hi
    return dict(margin10=margin/len(labels), auroc=wins2/(2*len(labels)*len(negatives)),
                coactivation=active/len(negatives))


def block_apply(blocks, v):
    out = []
    for b, block in enumerate(blocks):
        chunk = v[b*BLOCK:(b+1)*BLOCK]
        out.extend(_sumprod(row, chunk) for row in block)
    return out


def frob_pr(matrix):
    return sum(row[i] for i, row in enumerate(matrix))**2 / sum(
        _sumprod(row, row) for row in matrix)


def empirical_pr(rows):
    columns = []
    for col in zip(*rows):
        mean = sum(col)/len(col)
        columns.append([x-mean for x in col])
    # The common 1/(N-1) covariance divisor cancels from PR.
    return frob_pr([[_sumprod(u, v) for v in columns] for u in columns])


def reference_pr(blocks, scales):
    # Held-out population PR, not the PR of the covariance used to fit W.
    trace = norm2 = 0.
    for b, block in enumerate(blocks):
        a = [[x*scales[b*BLOCK+j] for j, x in enumerate(row)] for row in block]
        cov = [[_sumprod(row, col) for col in a] for row in a]
        trace += sum(row[i] for i, row in enumerate(cov))
        norm2 += sum(_sumprod(row, row) for row in cov)
    return trace**2/norm2


def rank(bank, label, average):
    val = bank[label]
    higher = sum(x > val for x in bank)
    return 1+higher+((bank.count(val)-1)/2 if average else bank[:label].count(val))


def benchmark(seed):
    patches, bank, labels = dataset(seed)
    scales = [20.]*3+[1.]*61
    base = metrics(scores(patches, bank), labels)
    base.update(pr=empirical_pr(patches), population_pr=float(pr([1]*D)))
    xp, cb = ([[x*y for x, y in zip(row, scales)] for row in vs] for vs in (patches, bank))
    raw = metrics(scores(xp, cb), labels)
    raw.update(pr=empirical_pr(xp), population_pr=float(pr([400]*3+[1]*61)))
    sweep = {}
    for n, matrices in calibration(seed+1000, scales):
        eig = [jacobi(m) for m in matrices]
        spectrum = [x for vals, _ in eig for x in vals]
        mean = sum(spectrum)/D
        fits = {}
        methods = [("tiny", 1e-9, 0.), ("shrink", 0., .15)]
        if n == 512:
            methods.append(("zca", 1e-6, 0.))
        for name, reg, shrink in methods:
            blocks = [inverse_root(e, reg, shrink, mean) for e in eig]
            transformed = [block_apply(blocks, v) for v in xp]
            table = scores(transformed, [block_apply(blocks, v) for v in cb])
            m = metrics(table, labels)
            floor = (1-shrink)*max(0., min(spectrum))+shrink*mean+reg
            m.update(pr=empirical_pr(transformed), population_pr=reference_pr(blocks, scales),
                     calibration_rank=sum(x > 1e-8 for x in spectrum), max_gain=1/math.sqrt(floor))
            fits[name] = m
            if name == "zca":
                perm = list(range(K))
                random.Random(seed+2000).shuffle(perm)
                shuffled = metrics(table, [perm[i] for i in labels])
        sweep[str(n)] = fits
    white = sweep["512"]["zca"]

    # A seeded dense Householder reflection composed with an axis sign flip (det +1).
    rng = random.Random(seed+3000)
    h = unit([rng.gauss(0, 1) for _ in range(D)])
    q = [[((i == j)-2*h[i]*h[j])*(-1 if j == 0 else 1) for j in range(D)] for i in range(D)]
    orth_err = max(abs(_sumprod(u,v)-(i == j)) for i,u in enumerate(zip(*q))
                   for j,v in enumerate(zip(*q)))
    xr, cr = ([[_sumprod(row, v) for row in q] for v in vs] for vs in (xp, cb))
    rotated = metrics(scores(xr, cr), labels)
    rotated["pr"] = empirical_pr(xr)
    xs, cs = ([[17*x for x in v] for v in vs] for vs in (xp, cb))
    scaled = metrics(scores(xs, cs), labels)
    scaled["pr"] = empirical_pr(xs)
    tiny, shrink = (sweep["32"][key] for key in ("tiny", "shrink"))
    controls = [
        (orth_err < 1e-12 and abs(rotated["pr"]-raw["pr"]) < 1e-9
         and rotated["margin10"] < 0 and abs(rotated["margin10"]-raw["margin10"]) < 1e-12),
        tiny["margin10"] < shrink["margin10"] and tiny["auroc"] < shrink["auroc"] and
        tiny["max_gain"] > 100*shrink["max_gain"] and tiny["calibration_rank"] < D,
        shuffled["margin10"] <= 0 and abs(shuffled["auroc"]-.5) < .08,
        abs(scaled["pr"]-raw["pr"]) < 1e-12 and scaled["margin10"] < 0 and
        abs(scaled["margin10"]-raw["margin10"]) < 1e-12]
    gates = dict(raw=raw["pr"] < 6 and raw["margin10"] < 0 and raw["coactivation"] > .4,
                 null=base["pr"] > 25 and base["margin10"] > 0,
                 white=white["pr"] > 50 and white["margin10"] > 0 and white["auroc"] > .9,
                 small_n=all(sweep[str(n)]["tiny"]["max_gain"] > 100*sweep[str(n)]["shrink"]["max_gain"]
                             and sweep[str(n)]["tiny"]["margin10"] < 0 and
                             abs(sweep[str(n)]["tiny"]["auroc"]-.5) < .12 and
                             sweep[str(n)]["shrink"]["margin10"] > 0 and
                             sweep[str(n)]["shrink"]["auroc"] > .9 for n in SIZES[:3]))
    return dict(seed=seed, raw=raw, isotropic=base, white=white, sweep=sweep, gates=gates,
                rotated=rotated, orthogonality_error=orth_err, scaled=scaled,
                shuffled=shuffled, control_pass=controls)


def run():
    proof = exact()
    rows = [benchmark(s) for s in SEEDS]
    try:
        compute_zca_whitener([[(-1 if i == 1 else 1)*int(i == j)
                               for j in range(D)] for i in range(D)])
    except ValueError:
        rejected = True
    else:
        rejected = False
    ties = [1, 1, 0, 1]
    ranks = {m: [rank(ties, 0, avg), rank(ties[::-1], 3, avg)]
             for m, avg in (("average", True), ("stable", False))}
    ctrl = {name: all(r["control_pass"][i] for r in rows) for i, name in enumerate((
        "R5_CTRL_1_RANDOM_ORTHOGONAL_ROTATION", "R5_CTRL_2_SMALL_NCAL_NOISE_AMPLIFICATION",
        "R5_CTRL_3_SHUFFLED_CONCEPT_LABELS", "R5_CTRL_5_UNIFORM_SCALING_INVARIANCE"))}
    ctrl["R5_CTRL_4_INDEFINITE_KREIN_FAIL_CLOSED"] = rejected and proof["krein"]["passed"]
    ctrl["R5_CTRL_6_TIE_RANK_PERMUTATION_BIAS"] = (ranks["average"][0] == ranks["average"][1]
                                                   and ranks["stable"][0] != ranks["stable"][1])
    gates = {"exact_bounds": all(r["passed"] for r in proof["bounds"].values()),
             "exact_margins": proof["margin_ok"], "exact_krein": proof["krein"]["passed"]}
    for name, w in proof["witnesses"].items():
        gates[name+"_formula"] = w["formula_ok"]
        gates[name+"_threshold"] = w["threshold_check_ok"]
    for key in rows[0]["gates"]:
        gates[key] = all(r["gates"][key] for r in rows)
    return dict(config=dict(d=D, concepts=K, n_eval=160, seeds=SEEDS, n_cal=SIZES,
                            zca_reg=1e-6, tiny_reg=1e-9, shrinkage=.15,
                            pr="centered evaluation covariance, trace^2 / Frobenius norm^2",
                            population_pr="analytic W Sigma W^T, distinct from empirical PR",
                            auroc="pooled one-vs-rest, half credit for ties",
                            coactivation="fraction of non-target cosine scores > 0.5",
                            calibration="stratified antithetic 8D block frames, nested prefixes"),
                exact=proof, seeds=rows, gates=gates, r5=ctrl, tie_ranks=ranks,
                passed=all(gates.values()) and all(ctrl.values()))


def rounded(value):
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [rounded(v) for v in value]
    return format(value, ".12g") if isinstance(value, float) else value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check", action="store_true")
    group.add_argument("--write-json", action="store_true")
    args = parser.parse_args()
    result = run()
    payload = (json.dumps(rounded(result), sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")
    if args.check:
        if not OUT.is_file() or OUT.read_bytes() != payload:
            raise ValueError("ERR_STALE_W8_RESULTS")
    else:
        OUT.write_bytes(payload)
    failures = [k for section in ("gates", "r5") for k,v in result[section].items() if not v]
    print("W8: 8 seeds; 6 controls; failed gates: "+(", ".join(sorted(failures)) or "none"))
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
