"""Independent small rational experiments. No training or project imports."""

from fractions import Fraction as Q
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path


class Rejection(ValueError):
    """A particular certificate did not verify."""


def require(ok, why):
    if not ok:
        raise Rejection(why)


def reject(reason, experiment):
    try:
        experiment()
    except Rejection as exc:
        if exc.args == (reason,):
            return
        raise
    raise RuntimeError("mutation survived: " + reason)


# Tuples of rows. All divisions with nonconstant operands enter Q explicitly.
def tr(rows):
    return tuple(zip(*rows, strict=True))


def basis(n, k):
    return tuple(int(i == k) for i in range(n))


def eye(n):
    return tuple(basis(n, k) for k in range(n))


def pair(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def act(a, x):
    return tuple(pair(row, x) for row in a)


def times(a, b):
    return tr(tuple(act(a, x) for x in tr(b)))


def scale(t, a):
    return tuple(tuple(t * x for x in row) for row in a)


def add(a, b, weight=1):
    return tuple(tuple(x + weight * y for x, y in zip(u, v, strict=True))
                 for u, v in zip(a, b, strict=True))


def square(a):
    return sum(pair(row, row) for row in a)


def det(a):
    # Laplace expansion gives an oracle independent of the small linear solve.
    if not a:
        return 1
    return sum((-1)**j * entry * det(tuple(r[:j] + r[j+1:] for r in a[1:]))
               for j, entry in enumerate(a[0]) if entry)


def cramer(a, x):
    denom = det(a)
    require(denom != 0, "pole")
    cols = tr(a)
    return tuple(Q(det(cols[:k] + (x,) + cols[k+1:]), denom)
                 for k in range(len(x)))


def certify(a, rotation):
    i = eye(len(a))
    require(add(a, tr(a)) == scale(0, i), "skew")
    require(times(tr(rotation), rotation) == i, "isometry")
    require(times(rotation, add(i, a)) == add(i, a, -1), "Cayley sign")


def reduced_action(left, right, x, sign=1):
    """Solve (I + left right) y = x using only a small augmented system."""
    k = len(right)
    system = add(eye(k), times(right, left), sign)
    aug = [list(row) + [b] for row, b in zip(system, act(right, x), strict=True)]
    for j in range(k):
        p = next((t for t in range(j, k) if aug[t][j]), None)
        require(p is not None, "small pole")
        aug[j], aug[p] = aug[p], aug[j]
        for t in range(j+1, k):
            m = Q(aug[t][j], aug[j][j])
            for s in range(j, k+1):
                aug[t][s] -= m * aug[j][s]
    w = [0] * k
    for j in reversed(range(k)):
        w[j] = Q(aug[j][-1] - pair(aug[j][j+1:k], w[j+1:]), aug[j][j])
    return tuple(a-b for a, b in zip(x, act(left, w), strict=True))


HALF = Q(1, 2)
J = ((0, -1), (1, 0))
ROT = scale(Q(1, 5), ((3, 4), (-4, 3)))


def factor_case(u, v, sign=1):
    # Input u and v are lists of columns. Form a dense oracle separately.
    n = len(u[0])
    i = eye(n)
    uv = times(tr(u), v)
    a = add(uv, tr(uv), -1)
    left, right = tr(u + v), v + scale(-1, u)
    require(times(left, right) == a, "factor order")
    plus = add(i, a)
    require(det(plus) == det(add(eye(len(right)), times(right, left))) > 0,
            "determinant reduction")
    cols = []
    for x in i:
        y = reduced_action(left, right, x, sign)
        require(y == cramer(plus, x), "inverse action")
        cols.append(tuple(2*b-c for b, c in zip(y, x, strict=True)))
    result = tr(cols)
    certify(a, result)
    require(det(result) == 1 and det(add(i, result)) > 0, "chart")
    return result


def rotations():
    a = scale(HALF, J)
    e, f = eye(2)
    u, v = ((0, HALF),), (e,)
    require(factor_case(u, v) == ROT, "plane witness")
    require(factor_case(((0, 0),), v) == eye(2), "zero shock")
    require(factor_case(v, v) == eye(2), "parallel factors")
    p = ((2, -3, 4, 0, Q(2, 7)), (5, 1, 0, 1, -1))
    q = (basis(5, 0), basis(5, 1))
    factor_case(p, q)
    factor_case((p[0], p[0]), (q[1], q[1]))
    for k in range(-4, 5):
        t = Q(k, 3)
        r = factor_case(((0, t),), v)
        # Exact first-order expansion with remainder, including t = 0.
        leading = add(eye(2), J, -2*t)
        remainder = times(times(J, J), add(eye(2), r))
        require(r == add(leading, remainder, t*t), "first variation")
    velocity = act(scale(-2, J), e)
    require(pair(f, velocity) == -2 and pair(e, velocity) == 0, "loss direction")
    reject("inverse action", lambda: factor_case(u, v, -1))
    reject("Cayley sign", lambda: certify(a, tr(ROT)))
    reject("skew", lambda: certify(scale(-1, eye(2)), eye(2)))
    reject("pole", lambda: cramer(((0, 0), (0, 1)), e))
    reject("isometry", lambda: certify(a, add(eye(2), a, -2)))
    for n in (1, 3, 8):
        # An intervening isometry can break cancellation of two shears.
        shear = ((1, n), (0, 1))
        inverse = ((1, -n), (0, 1))
        require(times(shear, inverse) == eye(2), "cancellation")
        inserted = times(times(shear, ROT), inverse)
        require(inserted[0][1] == Q(4*(n*n+1), 5), "interleaved rotation")
    orth, free = eye(2), eye(2)
    for depth in range(1, 9):
        orth = times(ROT, orth)
        free = times(((2, 4), (0, 1)), free)
        require(times(tr(orth), orth) == eye(2), "rotation stack")
        require(free == ((2**depth, 4*(2**depth-1)), (0, 1)), "rank one stack")
    # A zero generator need not yield a well-conditioned small matrix.
    a = 256
    core = ((1+a, 1), (-a*a, 1-a))
    inverse = ((1-a, -1), (a*a, 1+a))
    require(times(core, inverse) == eye(2) and factor_case(((a, 0),), v) == eye(2),
            "large parallel columns")
    print("PASS Cayley: 15 factor cases, Cramer vs reduced solve, tangent, depth")


def links():
    unit = eye(2)
    lower = ((0, 0), (1, 0))
    base = perturbed = rotated = unit
    for n in range(1, 11):
        block = tr(lower) if n % 2 else lower
        base = times(block, base)
        perturbed = times(scale(Q(4, 3), block), perturbed)
        rotated = times(times(block, ROT), rotated)
        require(square(base) == 1 and square(add(perturbed, base, -1))
                == (Q(4, 3)**n - 1)**2, "sharp rank one error")
        require(square(rotated) <= 1 and square(add(rotated, base, -1)) <= 4,
                "rank one rotation bound")
    for s, side in ((Q(2, 3), 1), (Q(3, 4), 0), (Q(4, 5), -1)):
        link = ((HALF, s), (0, HALF))
        margin = det(slack(link, unit, 1))
        require((margin > 0) - (margin < 0) == side, "coupled boundary")
    chain = ((HALF, 0, 0), (Q(2, 3), HALF, 0), (0, Q(2, 3), HALF))
    require(energy(eye(3), act(chain, (1, 1, 0))) == Q(74, 36) > 2, "full chain")
    bad = times(((HALF, 4), (0, HALF)), ROT)
    require(det(add(unit, bad)) < 0 < det(add(scale(3, unit), bad)),
            "unstable composite")
    for noise in (Q(1, 13), Q(1, 12), Q(1, 11)):
        def risk(gain):
            return (HALF*gain-1)**2 + noise*gain**2
        require((risk(2) < min(risk(0), risk(1))) == (noise < Q(1, 12)),
                "risk contact")
    print("PASS composition: 10 depths, link contact, shear instability, noise threshold")


def energy(p, x):
    return pair(x, act(p, x))


def slack(m, p, t):
    return add(scale(t, p), times(times(tr(m), p), m), -1)


def stein(m, p, t):
    # In dimension two, nonnegative diagonal entries AND determinant for PSD.
    require(p == tr(p) and p[0][0] > 0 and det(p) > 0, "metric")
    require(0 <= t < 1, "strict rate")
    s = slack(m, p, t)
    require(s[0][0] >= 0 and s[1][1] >= 0 and det(s) >= 0, "Stein")
    return s


def dynamics():
    i = eye(2)
    e, f = i
    n = ((HALF, 4), (0, HALF))
    p = ((1, 0), (0, 64))
    t = Q(3, 4)
    require(stein(n, p, t) == ((HALF, -2), (-2, 16)), "slack entries")
    require(energy(i, act(n, f)) == Q(65, 4), "transient")
    for u in (0, Q(13, 20), Q(2, 3), t, 1):
        require(det(slack(n, p, u)) == 64*u*u - 48*u + 4, "rate polynomial")
    stein(n, p, Q(2, 3))
    reject("Stein", lambda: stein(n, p, Q(13, 20)))
    reject("Stein", lambda: stein(n, i, t))
    reject("metric", lambda: stein(n, scale(0, i), t))
    # Both maps are nilpotent; alternating them multiplies e by four per pair.
    upper = ((0, 2), (0, 0))
    stein(upper, ((1, 0), (0, 8)), HALF)
    stein(tr(upper), ((8, 0), (0, 1)), HALF)
    require(act(times(upper, tr(upper)), e) == (4, 0), "switching")
    naive = add(scale(HALF, i), ((1, 4), (0, 0)))
    good = scale(HALF, ROT)
    require(stein(good, i, Q(1, 4)) == scale(0, i), "tight rate")
    require(energy(p, act(good, e)) == Q(1033, 100), "metric change")
    reject("Stein", lambda: stein(good, p, t))
    reject("Stein", lambda: stein(naive, i, t))
    x = y = e
    z = f
    for k in range(13):
        require(energy(i, x) == Q(9, 4)**k, "rank one divergence")
        require(energy(i, y) == Q(1, 4)**k, "contracting error")
        residual = act(add(i, good, -1), y)
        require(energy(i, residual) == Q(13, 20) * Q(1, 4)**k, "residual decay")
        require(z == (8*k*HALF**k, HALF**k), "Jordan powers")
        require(energy(p, z) <= 64*t**k, "weighted decay")
        x, y, z = act(naive, x), act(good, y), act(n, z)
    h = ((1, 0), (0, 3))
    for eta, factor in ((HALF, -HALF), (Q(2, 3), -1), (1, -2)):
        step = add(i, h, -eta)
        require(act(step, f) == (0, factor), "outer mode")
        if abs(factor) < 1:
            stein(step, i, factor**2)
        else:
            reject("strict rate", lambda: stein(step, i, factor**2))
    # F_k(x) = 2^k e, so after one step x equals the previous center.
    x = e
    for k in range(1, 7):
        center = (2**k, 0)
        delta = tuple(u-v for u, v in zip(center, x, strict=True))
        require(energy(i, delta) == 4**(k-1), "forcing")
        x = center
    print("PASS stability: 13 iterates, slack bracket, switched maps, outer endpoint")


ROT3 = ((Q(3, 5), Q(4, 5), 0), (Q(-4, 5), Q(3, 5), 0), (0, 0, 1))
BALANCED = (((1, 0, 0), 1), ((-1, 0, 0), -1))


def measurements(m, data, shift=0):
    scores, labels = [], []
    error = 0
    for x, target in data:
        current = act(m, x)
        z = current[:2] + (current[2]+shift*x[0],)
        image = tuple(HALF*(u+v) for u, v in zip(z, current, strict=True))
        error += sum((u-v)**2 for u, v in zip(z, image, strict=True))
        scores.append(pair((-2, -4, 0), z))
        labels.append(target)

    def loss(ys):
        return Q(sum((s-y)**2 for s, y in zip(scores, ys, strict=True)), len(data))

    observed = loss(labels)
    orbit = tuple(map(loss, permutations(labels)))
    gap = Q(sum(orbit), len(orbit)) - observed
    # Preserve multiplicity, even with repeated labels.
    covariance = Q(pair(scores, labels), len(data)) - Q(sum(scores)*sum(labels), len(data)**2)
    require(gap == 2 * covariance, "permutation identity")
    defect = square(add(times(tr(m), m), eye(len(m)), -1))
    return observed, defect, Q(error, len(data)), gap


def gate(values, baseline=9):
    loss, defect, error, gap = values
    require(loss < baseline, "loss")
    require(defect == 0, "defect")
    require(error == 0, "residual")
    require(gap > 0, "null")


def shortcuts():
    inflation = add(ROT3, ((0, 0, 0), (0, 0, 0), (1, 0, 0)))
    null = ((0, 0, -1), (0, 1, 0), (1, 0, 0))
    require(det(null) == 1 and det(add(eye(3), null)) > 0, "null chart")
    frozen = measurements(eye(3), BALANCED)
    require(frozen == (9, 0, 0, -4), "frozen loss")
    reject("loss", lambda: gate(frozen))
    for m, shift, expected, failure in (
            (ROT3, 0, (1, 0, 0, 4), None),
            (inflation, 0, (1, 3, 0, 4), "defect"),
            (ROT3, 1, (1, 0, Q(1, 4), 4), "residual"),
            (null, 0, (1, 0, 0, 0), "null")):
        actual = measurements(m, BALANCED, shift)
        require(actual == expected, "separation row")
        require(measurements(m, BALANCED[::-1], shift) == expected, "paired shuffle")
        if failure:
            reject(failure, lambda: gate(actual))
        else:
            gate(actual)
    # Unbalanced to expose accidental omission of the mean-product term.
    uneven = BALANCED + BALANCED[:1]
    for order in permutations(uneven):
        require(measurements(ROT3, order) == (1, 0, 0, Q(32, 9)), "uneven gap")
    flipped = tuple((x, -y) for x, y in BALANCED)
    require(measurements(ROT3, flipped) == (9, 0, 0, -4), "labels only")
    proxy = scale(Q(1, 5), ((0, 3, 4), (0, -4, 3), (5, 0, 0)))
    require(det(proxy) == 1 and det(add(eye(3), proxy)) > 0, "proxy chart")
    aligned = tuple(((y, y, 0), y) for y in (-1, 1))
    shifted = tuple(((y, -y, 0), y) for y in (-1, 1))
    source = measurements(proxy, aligned)
    require(source == (1, 0, 0, 4), "proxy accepted")
    gate(source, measurements(eye(3), aligned)[0])
    require(measurements(proxy, shifted) == (9, 0, 0, -4), "proxy reversal")
    for a in (Q(1, 256), -2, Q(3, 5)):
        fault = add(ROT3, ((0, 0, 0), (0, 0, 0), (a, 0, 0)))
        require(measurements(fault, BALANCED) == (1, a**4+2*a**2, 0, 4),
                "defect scale")
        require(measurements(ROT3, BALANCED, a) == (1, 0, Q(a*a, 4), 4),
                "residual scale")
    # Constant scores inside each group can win against an unmatched shuffle.
    def gap_for_blocks(blocks):
        scores = tuple(s for rows in blocks for s, _ in rows)
        labels = tuple(tuple(y for _, y in rows) for rows in blocks)
        def cost(groups):
            ys = tuple(y for group in groups for y in group)
            return Q(sum((s-y)**2 for s, y in zip(scores, ys, strict=True)), len(ys))
        losses = tuple(cost(p) for p in product(*map(permutations, labels)))
        return Q(sum(losses), len(losses)) - cost(labels)

    pos, neg = ((2, 1),)*2, ((-2, -1),)*2
    require(gap_for_blocks((pos, neg)) == 0 and gap_for_blocks((pos+neg,)) == 4,
            "stratum leakage")
    first = ((2, 1), (-2, -1))
    second = ((-1, 1), (1, -1))
    require(gap_for_blocks((first, second)) == 1 and gap_for_blocks((second,)) == -2,
            "aggregate masking")
    print("PASS gate: four equal-loss rows, stratified null, proxy reversal")


def equilibrium():
    """Differentiate the small implicit solve and compare with a scalar quotient."""
    i = eye(2)
    h, target = i
    for k in range(-8, 9):
        s = Q(k, 7)
        a = scale(s, J)
        b = add(i, a, 3)
        # (I+3sJ)z=(I+sJ)h. Differentiate both sides twice.
        z = cramer(b, act(add(i, a), h))
        dz = cramer(b, act(J, tuple(u-3*v for u, v in zip(h, z, strict=True))))
        ddz = cramer(b, act(scale(-6, J), dz))
        left = tr(((0, 3*s), h))
        right = (h, (0, -3*s))
        require(reduced_action(left, right, h) == cramer(b, h), "primal solve")
        require(reduced_action(tr(right), tr(left), target) == cramer(tr(b), target),
                "adjoint solve")
        r = factor_case(((0, s),), (h,))
        require(act(add(scale(2, i), r, -1), z) == h, "fixed point")
        require(energy(i, z) <= 1, "equilibrium norm")
        err = tuple(x-y for x, y in zip(z, target, strict=True))
        denom = 1 + 9*s*s
        require(pair(err, err) == (2+4*s+10*s*s)/denom, "objective")
        slope = 2*pair(err, dz)
        bend = 2*(pair(dz, dz) + pair(err, ddz))
        require(slope == (4-16*s-36*s*s)/denom**2, "slope")
        require(bend == (-16-216*s+432*s*s+648*s**3)/denom**3, "curvature")
        require(160 <= 256 + bend <= 368, "ridge")
        if k == 0:
            require(bend == -16 and slope == 4 and z == h, "unregularized")
    require(max(abs(1-Q(lam, 512)) for lam in (160, 368)) == Q(11, 16),
            "refined outer rate")
    print("PASS equilibrium: 17 rational jets, curvature and ridge")


def bounded_collision():
    # Compare the actual feedback law directly, using Cramer on 2I-M.
    b = Q(509, 33920)
    read = scale(Q(1, 2048), ((-64, -1027, 0),))[0]
    ident = eye(3)
    require(pair(read, read) < 1 and b*b < (b-read[0])**2, "bounded baseline")
    for choice in ("honest", "null", "inflate", "shift"):
        t = Q(1, 32 if choice == "null" else 16)
        a = scale(t, ((0, -1, 0), (1, 0, 0), (0, 0, 0)))
        m = tr(tuple(cramer(add(ident, a), col) for col in tr(add(ident, a, -1))))
        certify(a, m)
        if choice == "inflate":
            m = add(m, ((0, 0, 0), (0, 0, 0), (1, 0, 0)))
        lhs = add(scale(2, ident), m, -1)
        defect = square(add(times(tr(m), m), ident, -1))
        require(defect == (3 if choice == "inflate" else 0), "bounded defect")
        for sign in (-1, 1):
            h = (sign, 0, 0)
            z = cramer(lhs, h)
            if choice == "shift":
                z = z[:2] + (sign,)
            residue = sum((x-y)**2 for x, y in zip(h, act(lhs, z), strict=True))
            require(residue == int(choice == "shift"), "bounded residual numerator")
            score = pair(read, z)
            gap = HALF*((score+sign*b)**2 - (score-sign*b)**2)
            require((score-sign*b)**2 == b*b and
                    gap == (0 if choice == "null" else 4*b*b), "bounded collision")


def blueprint():
    # In the signed two-row demo the gradient lies along e2. Eliminate the
    # implicit state and use the scalar derivative, with the target reversed.
    position = Q(0)
    value = Q(2)
    for _ in range(2):
        slope = (36*position**2 - 16*position - 4)/(1+9*position**2)**2
        position = position*HALF - slope/512
        denom = 1+9*position**2
        task = (2-4*position+10*position**2)/denom
        current = task + 128*position**2
        require(task < current < value and 4*position/denom > 0, "toy fit")
        value = current
    z = cramer(add(eye(2), J, 3*position), (1, position))
    require(z[0]**2+(z[1]+1)**2 == task, "toy readout")

    # Count projections directly, including only one tied embedding.
    rows = 512
    per_layer = 4*rows**2 + 2*2048*rows + 2*rows
    frozen = 8*per_layer + rows*(256+1)
    require(frozen == 25_305_600 and 8*rows == 2*4*rows == 4096, "parameter count")
    require(8*rows - sum(range(1, 9)) == 4060, "chart dimension")
    planned = (2+4)*frozen + (64+512+256+512+2048+1024)*2**20
    require(planned == 4_782_345_216 and 13*2**29 - planned == 2_196_976_640,
            "memory envelope")
    print("PASS plan: signed toy loss", task, "planned bytes", planned)


# Path, inclusive ranges and bytes form the witness. A directory is optional,
# but all referenced files within a supplied directory must verify together.
SOURCES = (
    ("portal_enuminous",
     "bb0815f5e5686c4ec758fa7932d4f2c04451cecb9184250aa23722a5ef871457",
     """clones/RSI/rsi/core.py 121-145 148-169
clones/RSI/rsi/experiment.py 60-98 131-160 168-175 190-199
clones/Rotation/rotation/lab.py 59-75 78-100 124-143
clones/EFMW/coordination/Core.lean 5-17 19-35
clones/EFMW/coordination/COORD-001.md 15-23 9
clones/Emergentology/Emergentology/Core.lean 11-23
clones/EFMW/scripts/check_review.py 13-45
clones/EFMW/coverage.json 7-13 39-56
clones/Monolithic-102-Zoo-Lean4-review-tag/analysis/CatalogueAnalysis.lean 22-76 79-85 446-453 473-495
clones/EFMW-FULL/src/EFMW/simulator.py 7-22
clones/EFMW-FULL/src/EFMW/monitors.py 4-26
clones/EFMW-FULL/src/EFMW/metrics.py 2-4
clones/Monolithic-Zoo-Lean4/Core.lean 11-30 94-118
clones/EFMW_Post156_Zoo_Audit/research_engine/kernels.py 103-140 148-181"""),
    ("enuminous_model_pilot",
     "df50a809f29452d051470bf028d302b4c86203897ec0577ccbdbf8ec484aa0d0",
     """blueprint_a2/pilot_a2_stage1_v1_1.py 170-185 199-216 455-498 234-235
blueprint_e/lora_e.py 15-30 60-101
blueprint_c/pilot_c_stage1_v1_1.py 190-231
blueprint_c/stage1_runtime_v1_1.py 202-229
extra_refs/fieldcore/src/modal_field_core.py 389-410 422-438
pilot_stage1_v1_1.py 141-163 235-258 261-292
zoo_replay_v1_1.py 46-78 79-105
operators.txt 1"""),
    ("depth_deconv_fmm",
     "c8dd29f9a1d1c52a1a8365b15adfdc8b9c2c29ced9210909ce1b5f22a9657527",
     "HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md 15-39 41-60 77-85 132-160 164-175 213-217"),
)


def source_check(root):
    for name, fingerprint, ledger in SOURCES:
        folder = root / "refs" / name
        if not folder.exists():
            print("SKIP", name, "absent")
            continue
        content = sha256()
        count = 0
        for line in ledger.splitlines():
            path, *ranges = line.split()
            file = folder / path
            require(file.is_file(), "missing source: " + path)
            raw = file.read_bytes().splitlines(keepends=True)
            for span in ranges:
                first, _, last = span.partition("-")
                lo, hi = int(first), int(last or first)
                require(1 <= lo <= hi <= len(raw), "truncated: " + path)
                content.update(f"{path}:{span}\n".encode())
                content.update(b"".join(raw[lo-1:hi]))
                count += 1
        require(content.hexdigest() == fingerprint, "source drift: " + name)
        print("PASS", name, count, "cited ranges")


if __name__ == "__main__":
    rotations()
    links()
    dynamics()
    equilibrium()
    shortcuts()
    bounded_collision()
    blueprint()
    source_check(Path(__file__).resolve().parent)
