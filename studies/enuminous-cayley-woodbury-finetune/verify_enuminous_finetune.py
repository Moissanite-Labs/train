"""Deterministic exact regression suite. Run beside enuminous_finetune_spec.py."""

from fractions import Fraction as Q
from importlib.util import module_from_spec, spec_from_file_location
from itertools import permutations, product as grid
from pathlib import Path
from types import SimpleNamespace


path = Path(__file__).resolve().with_name("enuminous_finetune_spec.py")
loader = spec_from_file_location("reference", path)
f = module_from_spec(loader)
loader.loader.exec_module(f)

mat, mul, tr = f.matrix, f.product, f.transpose
add, sub, scale = f.add, f.sub, f.times
eye, sq, gram = f.eye, f.norm2, f.gram
I = eye(2)
A = mat(((0, Q(-1, 2)), (Q(1, 2), 0)))
R = scale(Q(1, 5), mat(((3, 4), (-4, 3))))
N = mat(((Q(1, 2), 4), (0, Q(1, 2))))
P = mat(((1, 0), (0, 64)))
E1, E2 = mat(((1,), (0,))), mat(((0,), (1,)))


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def rejects(label, thunk):
    try:
        thunk()
    except ValueError as exc:
        check(str(exc) == label, "wrong rejection for " + label)
    else:
        raise RuntimeError("mutation accepted for " + label)


def basis(rows, cols, i, j):
    return mat([int(k == i and m == j) for m in range(cols)] for k in range(rows))


def sandwich(t, p):
    return mul(tr(t), mul(p, t))


def determinant2(t):
    return t[0][0] * t[1][1] - t[1][0] * t[0][1]


def rotations():
    check(f.cayley(A) == R and f.cayley(scale(0, A)) == I, "sign or shock")
    check(gram(R) == I and determinant2(R) == 1, "rotation")
    check(gram(tr(mul(N, R))) == gram(tr(N)), "right rotation changes row Gram")
    check(mul(R, add(I, A)) == sub(I, A), "ordered Cayley identity")
    check(gram(tr(R)) == I and tr(R) != R, "opposite sign mutant")
    check(mul(tr(R), add(I, A)) != sub(I, A), "orthogonality alone")
    check(sq(sub(mul(R, E1), E1)) == Q(4, 5), "one-step displacement")
    rejects("skew matrix required", lambda: f.cayley(scale(-1, I)))
    rejects("singular system", lambda: f.solve(add(I, scale(-1, I)), I))
    rejects("integer or Fraction required", lambda: mat(((True,),)))
    check(f.solve(mat(((0, 1), (1, 0))), E1) == E2, "pivot swap")
    # At t=0, R'(I+tH)+RH=-H. Check a live and a radial adjoint.
    h = f.skew(E2, E1)
    dr = scale(-2, h)
    check(add(dr, h) == scale(-1, h), "tangent")
    check(mul(tr(E2), mul(dr, E1))[0][0] == -2, "wake")
    check(mul(tr(E1), mul(dr, E1))[0][0] == 0, "radial loss")
    check(f.skew(E2, scale(0, E1)) == scale(0, I), "two-zero chart tangent")

    # Include rank deficiency and test rectangular right sides and adjoints.
    fixtures = [(scale(Q(1, 2), E2), E1), (scale(32, E1), E1),
                (scale(0, I), I), (mat(((1, 1), (2, 2), (3, 3))),
                                   mat(((1, 1), (0, 0), (0, 0))))]
    for k in range(-4, 5):
        v = mat(((1, 0), (0, 1), (0, 0), (0, 0), (0, 0)))
        u = mat((Q(k * (i - 2), 7), Q(k + i, 5)) for i in range(5))
        fixtures.append((u, v))
    for u, v in fixtures:
        chart = f.ThinChart(u, v)
        a, i = f.skew(u, v), eye(len(u))
        b = mat((k, -1, Q(k, 2)) for k in range(len(u)))
        for c in (-3, 0, 1, 3):
            left = add(i, scale(c, a))
            check(chart.resolvent(b, c) == f.solve(left, b), "thin inverse")
            check(chart.resolvent(b, c, True) == f.solve(tr(left), b), "thin adjoint")
        r = chart.rotate(i)
        check(r == f.cayley(a) and gram(r) == i and sq(chart.rotate(b)) == sq(b), "isometry")
        z = chart.equilibrium(b)
        check(mul(sub(scale(2, i), r), z) == b and sq(z) <= sq(b), "equilibrium")
    print("PASS T1 Cayley, wake and dead directions, 13 thin charts, 104 inverse actions")


def depth():
    e = basis(2, 2, 0, 1)
    delta = Q(1, 3)
    plain = adapted = rotated = I
    expansion = correction = scale(0, I)
    for level in range(1, 13):
        w = e if level % 2 else tr(e)
        check(mul(w, w) == scale(0, I) and gram(w) != gram(tr(w)), "non-normal")
        b, c = scale(1 + delta, w), mul(w, R)
        expansion = add(mul(b, expansion), mul(sub(b, w), plain))
        correction = add(mul(c, correction), mul(sub(c, w), plain))
        plain, adapted, rotated = mul(w, plain), mul(b, adapted), mul(c, rotated)
        check(expansion == sub(adapted, plain) and correction == sub(rotated, plain),
              "ordered expansion")
        # Each product has rank at most one, so squared Frobenius equals squared gain.
        check(sq(plain) == 1 and sq(expansion) == ((1 + delta)**level - 1)**2, "sharp")
        check(sq(rotated) <= 1 and sq(correction) <= min(4, level**2 * Q(4, 5)), "cap")
    j = f.cayley(scale(2, A))
    check(mul(j, j) == scale(-1, I), "two-quarter-turn contact")
    nr = mul(N, R)
    check(nr[0][0] + nr[1][1] == Q(-13, 5) and determinant2(nr) == Q(1, 4)
          and determinant2(add(I, nr)) < 0, "rotation of a shear can destabilize")
    print("PASS T1 ordered depth 1..12, sharp rank-one growth, rotated shear failure")


def stein(t, discount=1):
    """Solve vec(P - a T^T P T) = vec(I) with row-major indexing."""
    n = len(t)
    pairs = list(grid(range(n), repeat=2))
    op = mat([int((i, j) == (k, m)) - discount * t[k][i] * t[m][j] for k, m in pairs]
             for i, j in pairs)
    x = f.solve(op, mat((int(i == j),) for i, j in pairs))
    p = mat([x[i*n + j][0] for j in range(n)] for i in range(n))
    check(sub(p, scale(discount, sandwich(t, p))) == eye(n), "Stein equation")
    return p


def dynamics():
    for s in (Q(-4), Q(-3, 4), Q(-1, 2), Q(3, 4), Q(4)):
        t = add(scale(Q(1, 2), I), scale(s, basis(2, 2, 0, 1)))
        d = sub(I, gram(t))
        check(determinant2(d) == Q(9, 16) - s*s, "Sylvester determinant")
        check(f.positive(d) == (abs(s) < Q(3, 4)), "open threshold")
        check(f.positive(d, False) == (abs(s) <= Q(3, 4)), "contact")
    check(not f.positive(mat(((0, 1), (1, 1))), False), "zero pivot with off-diagonal")
    check(f.positive(mat(((0, 0), (0, 1))), False), "zero row")
    check(sq(mul(N, E2)) == Q(65, 4) and f.positive(stein(N)), "stable transient")
    check(f.stein_guard(N, P, Q(3, 4)) and not f.stein_guard(N, P, Q(1, 2)), "metric")
    for t in (0, Q(1, 4), Q(1, 2), Q(3, 4)):
        check(determinant2(sub(scale(t, P), sandwich(N, P))) == 64*t*t - 48*t + 4,
              "metric sharp polynomial")
    check(not f.positive(sub(I, gram(N))) and gram(N)[1][1] == Q(65, 4), "switching")
    good = scale(Q(1, 2), R)
    bad = add(scale(Q(1, 2), I), mul(E1, mat(((1, 4),))))
    check(stein(good) == scale(Q(4, 3), I), "exact Stein metric")
    check(f.stein_guard(good, I, Q(1, 4)) and not f.stein_guard(good, I, Q(1, 5)), "factor")
    check(sandwich(good, P)[0][0] == Q(1033, 100) and not f.stein_guard(good, P, Q(3, 4)),
          "wrong metric")
    rejects("invalid contraction certificate", lambda: f.stein_guard(good, I, 1))
    rejects("invalid contraction certificate", lambda: f.stein_guard(good, scale(0, I), 0))
    x, y = E2, E1
    fixed = f.solve(sub(I, good), E1)
    for k in range(9):
        new = add(mul(good, x), E1)
        residual = sub(new, x)
        check(sq(sub(new, fixed)) * 4 == sq(sub(x, fixed)), "error ratio")
        check(sq(sub(add(mul(good, new), E1), new)) * 4 == sq(residual), "residual ratio")
        check(sq(sub(x, fixed)) <= 4 * sq(residual), "error certificate")
        check(y == scale(Q(3, 2)**k, E1), "unstable rank one")
        x, y = new, mul(bad, y)
    h = mat(((1, 0), (0, 3)))
    for step, gain in ((Q(1, 2), Q(1, 2)), (Q(2, 3), 1), (1, 2)):
        t = sub(I, scale(step, h))
        check(sq(mul(t, E2)) == gain**2 and f.positive(sub(I, gram(t))) == (gain < 1),
              "outer boundary")
    # For changes of center even a zero homogeneous map need not settle.
    check(sq(sub(E2, E1)) > 0 and sq(mul(scale(0, I), E1)) == 0, "drift")
    shift = mat(((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    depth3 = add(scale(Q(1, 2), eye(3)), scale(Q(2, 3), shift))
    check(sq(mul(depth3, mat(((1,), (1,), (0,))))) == Q(74, 36), "adjacent trap")
    for a in (Q(1, 3), Q(2, 3)):
        for t in (depth3, tr(depth3)):
            p = stein(t, a)
            check(f.positive(p) and f.positive(sub(eye(3), scale(1-a, p)), False) == (a == Q(2, 3)),
                  "both discounted caps")
    print("PASS T2 strict/contact/unstable, Stein and switching, both discounted depth forms")


def risk():
    for v in (Q(1, 24), Q(1, 12), Q(1, 3), Q(1, 2)):
        # Independent symmetric signs and a three-point noise law.
        law = ((-1, v/2), (0, 1-v), (1, v/2))
        risks = {}
        best = Q(1, 2) / (Q(1, 4) + v)
        for k in (0, 1, 2, best):
            risks[k] = sum(prob * (k * (Q(s, 2) + n) - s)**2 / 2
                           for s in (-1, 1) for n, prob in law)
        check(risks[0] == 1 and risks[1] == Q(1, 4) + v and risks[2] == 4*v, "risk law")
        check((risks[2] < min(risks[0], risks[1])) == (v < Q(1, 12)), "crossover")
        for k, loss in risks.items():
            check(loss - risks[best] == (k - best)**2 * (v + Q(1, 4)), "completed square")
    check(not f.positive(sub(I, gram(scale(2, R))), False), "rotated inverse fails gain")
    print("PASS T2 deconvolution by finite laws, risk contact 1/12 and independent gain cap")


def trainer():
    # Independent forward differentiation of (2I-R) z=h, all coordinates.
    h = mat(((1, 0, 0), (0, Q(3, 5), Q(4, 5)), (0, 0, 1)))
    y = mat(((0, -1), (1, 0), (0, 1)))
    w = mat(((Q(3, 5), Q(4, 5), 0), (0, 0, 1)))
    v = mat(((1, 0), (0, 1), (0, 0)))
    batch = f.FrozenBatch(h, y, w, v)
    for u in (scale(0, v), scale(Q(1, 7), mat(((1, 2), (0, 1), (-1, 0))))):
        loss, grad = batch.objective(u)
        sk = f.skew(u, v)
        i = eye(3)
        s = f.solve(add(i, sk), i)
        r = mul(sub(i, sk), s)
        lhs = sub(scale(2, i), r)
        z = f.solve(lhs, tr(h))
        err = sub(mul(w, z), tr(y))
        check(loss == sq(err) / 3 + 128 * sq(u), "dense loss")
        for a, b in grid(range(3), range(2)):
            direction = f.skew(basis(3, 2, a, b), v)
            dr = scale(-2, mul(s, mul(direction, s)))
            dz = f.solve(lhs, mul(dr, z))
            cross = mul(err, tr(mul(w, dz)))
            slope = Q(2, 3) * (cross[0][0] + cross[1][1]) + 256 * u[a][b]
            check(grad[a][b] == slope, "implicit gradient")
    check(max(abs(1-f.STEP*m) for m in (64, 480)) == Q(7, 8), "guarded step")
    check(2 * 4**2 + 2 * 2 * 48 + 256 == 480 and 256 - 2 * 2 * 48 == 64, "curvature")
    check(batch.train(2)[1][-1] < batch.objective(scale(0, v))[0], "descent")
    rejects("readout gain", lambda: f.FrozenBatch(h, y, scale(2, w), v))
    rejects("frame is not orthonormal", lambda: f.FrozenBatch(h, y, w, scale(2, v)))
    rejects("unit row budget", lambda: f.FrozenBatch(scale(2, h), y, w, v))
    rejects("no birth gradient", lambda: f.FrozenBatch(I, I, I, E1).train())
    one = f.FrozenBatch(((1, 0),), ((0, -1),), I, E1)
    loss, grad = one.objective(scale(0, E1))
    check(loss == 2 and grad == scale(-4, E2) and one.train(1)[0] == scale(Q(1, 128), E2),
          "exact birth step")
    _, history, result = f.demo()
    check(history[0] > history[1] > history[2] and result[1:3] == (0, 0), "demo")
    print("PASS T2 trainer, 12 implicit gradient coordinates, exact first step and residual decay")


def conservation():
    h, y = mat(((1, 0, 0), (-1, 0, 0))), mat(((1,), (-1,)))
    w, keys = mat(((-2, -4, 0),)), (0, 0)
    good = mat((R[0] + (0,), R[1] + (0,), (0, 0, 1)))
    cheat = add(good, basis(3, 3, 2, 0))
    null = mat(((0, 0, -1), (0, 1, 0), (1, 0, 0)))
    z = tr(mul(good, tr(h)))
    extra = tr(mul(cheat, tr(h)))
    cases = (
        (good, z, (1, 0, 0, 4, True)),
        (cheat, extra, (1, 3, 0, 4, False)),
        (good, extra, (1, 0, Q(1, 4), 4, False)),
        (null, tr(mul(null, tr(h))), (1, 0, 0, 0, False)),
    )
    check(f.loss_gap(tr(mul(w, tr(h))), y, keys)[0] == 9, "baseline")
    for m, states, wanted in cases:
        actual = f.audit(m, h, states, w, y, keys, 9, feedback="center")
        check(actual == wanted, "gate mutation")
        check(f.audit(m, h[::-1], states[::-1], w, y[::-1], keys, 9, feedback="center")
              == actual, "row permutation")
        scores = tr(mul(w, tr(states)))
        check(all(sq((row,)) == 1 for row in sub(scores, y)), "pointwise loss tie")
        check(sum(sq(sub(scores, t)) for t in permutations(y)) / 4 - 1 == actual[3], "null")
    for a in (Q(-1, 1000), Q(1, 7)):
        changed = add(good, scale(a, basis(3, 3, 2, 0)))
        state = tr(mul(changed, tr(h)))
        check(f.audit(changed, h, state, w, y, keys, 9, feedback="center")
              == (1, a**4 + 2*a*a, 0, 4, False), "tiny inflation")
        check(f.audit(good, h, state, w, y, keys, 9, feedback="center")
              == (1, 0, a*a/4, 4, False), "tiny residual")
    check(not f.audit(good, h, z, w, y, keys, 1, feedback="center")[-1], "ceiling tie")
    check(f.loss_gap(tr(mul(w, tr(z))), y[::-1], keys) == (9, -4), "label reassignment")
    check(f.loss_gap(y, y, (1, 2)) == (0, 0), "singleton strata")
    scores = mat(((1, 2), (-1, 0), (2, 2), (0, 1), (1, -1)))
    targets = mat(((1, 0), (0, 1), (1, 0), (0, 1), (1, 0)))
    loss, gap = f.loss_gap(scores, targets, (0, 0, 0, 1, 1))
    total = sum(sq(sub(scores, left + right)) for left in permutations(targets[:3])
                for right in permutations(targets[3:]))
    check(total / 60 == loss + gap, "product permutation with ties")
    proxy = scale(Q(1, 5), mat(((0, 3, 4), (0, -4, 3), (5, 0, 0))))
    for sign, ok in ((1, True), (-1, False)):
        x = mat(((1, sign, 0), (-1, -sign, 0)))
        states = tr(mul(proxy, tr(x)))
        check(f.audit(proxy, x, states, w, y, keys, 9, feedback="center")[-1] == ok,
              "proxy limit")
    print("PASS T3 equal losses, 3 independent vetoes, 12 matched permutations, proxy limit")


def training_collision():
    frame = mat(((1,), (0,), (0,)))
    h = mat(((1, 0, 0), (-1, 0, 0)))
    w = scale(Q(1, 2048), mat(((-64, -1027, 0),)))
    b = Q(509, 33920)
    y = mat(((b,), (-b,)))
    bound = (b + Q(1, 32))**2
    batch = f.FrozenBatch(h, y, w, frame)
    birth, grad = batch.objective(scale(0, frame))
    check(birth == bound and grad[1][0] == -4*w[0][1]*(w[0][0]-b) != 0, "live bounded task")
    e = basis(3, 1, 1, 0)
    charts = [f.ThinChart(scale(Q(1, k), e), frame) for k in (16, 32)]
    m, null = (chart.rotate(eye(3)) for chart in charts)
    z, blank = (chart.equilibrium(tr(h)) for chart in charts)
    extra = add(m, basis(3, 3, 2, 0))
    shifted = add(z, mat(((0, 0), (0, 0), (1, -1))))
    inflated = add(z, mul(basis(3, 3, 2, 0), z))
    check(mul(w, z) == scale(2, tr(y)) and sq(mul(w, blank)) == 0, "bounded score tie")
    for op, state, d, r, g, ok in (
            (m, z, 0, 0, 4*b*b, True), (null, blank, 0, 0, 0, False),
            (extra, inflated, 3, 0, 4*b*b, False), (m, shifted, 0, Q(1, 4), 4*b*b, False)):
        check(f.audit(op, h, tr(state), w, y, (0, 0), bound) == (b*b, d, r, g, ok),
              "matched gate on the actual feedback")
    print("PASS T3 trainer collision, bounded states at 1/16 and 1/32, three vetoes")


def controls():
    # Synthetic arithmetic only. These fixtures cannot establish independence.
    h = mat(((1, 0), (1, 0), (-1, 0), (-1, 0)))
    y = mat(((0, -1), (0, -1), (0, 1), (0, 1)))
    trial = f.MatchedTrial(f.FrozenBatch(h, y, I, I), (0,)*4)
    check(trial.null_u == scale(0, I) and trial.history[0] == trial.null_history[0],
          "scramble cancels initial alignment")
    check(len(trial.history) == len(trial.null_history) == 3, "matched schedule")
    check(trial.history[-1] < trial.null_history[-1], "toy null")
    rejects("inert scramble", lambda: f.scrambled_targets(y, range(4)))
    results = [trial.evaluate(scale(k, h[1:3]), y[1:3], (0, 0))
               for k in (Q(1, 2), Q(2, 3), Q(3, 4))]
    ids = tuple((f"root{i}", f"artifact{i}", f"study{i}") for i in range(3))
    check(f.study_gate(results, ids), "positive synthetic controls")
    check(not f.study_gate(results, (ids[0], (ids[1][0], ids[0][1], ids[2][2]), ids[2])),
          "alias bridge")
    check(not f.study_gate(results[:2], ids[:2]), "missing study")
    result, losses = results[0]
    check(not f.study_gate(results, ("abc", "def", "ghi")), "character triples")
    for j in (1, 2):
        fake = list(result)
        fake[j] = False
        rejects("integer or Fraction required",
                lambda: f.study_gate([(fake, losses)] + results[1:], ids))
    tied = (result, (result[0] + f.MARGIN,) + losses[1:])
    check(not f.study_gate([tied] + results[1:], ids), "comparator boundary")
    print("PASS controls, scrambled fit, equal-count additive fit, provenance and margin vetoes")


def deployment():
    check(f.FROZEN == 25_305_600 and f.TRAINABLE == 4096 == 2 * 512 * 4, "parameter count")
    check(sum(f.BUDGET.values()) == 4_782_345_216 < f.LIMIT == 13*2**29, "allocation plan")
    f.check_peak(f.LIMIT-1, 0)
    for peaks in ((f.LIMIT, 1), (1, f.LIMIT), (-1, 0)):
        rejects("memory limit", lambda: f.check_peak(*peaks))
    rows = []
    meter = f.EnergyLog(rows.append)
    power = iter((80_000, 100_000, 90_000, 90_000))
    device = SimpleNamespace(nvmlDeviceGetPowerUsage=lambda _: next(power),
                             nvmlDeviceGetMemoryInfo=lambda _: SimpleNamespace(used=2**30))
    rejects("missing energy interval", meter.joules)
    for now in (0, 100_000_000, 200_000_000):
        meter.poll(device, None, lambda: now, 512 * f.MIB)
    check(len(rows) == 3 and meter.joules() == Q(37, 2), "mock power trapezoids")
    rejects("sampling gap", lambda: meter.poll(device, None, lambda: 450_000_001, 0))
    print("PASS plan only, 25305600 frozen + 4096 trainable, 4782345216 B, mock NVML")


if __name__ == "__main__":
    rotations()
    depth()
    dynamics()
    risk()
    trainer()
    conservation()
    training_collision()
    controls()
    deployment()
