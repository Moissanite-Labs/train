"""Independent finite checks for the EGHA proofs. Run directly without data files."""

from fractions import Fraction as Q
from itertools import combinations, permutations, product
from math import comb, prod


def require(ok, what):
    if not ok:
        raise ArithmeticError(what)


# Row tuples. Small determinants and adjugates serve as a slow oracle.
def grid(m, n, entry):
    return tuple(tuple(Q(entry(i, j)) for j in range(n)) for i in range(m))


def eye(n, weight=1):
    return grid(n, n, lambda i, j: weight if i == j else 0)


def tr(a):
    return tuple(zip(*a, strict=True))


def dot(x, y):
    return sum((u * v for u, v in zip(x, y, strict=True)), Q(0))


def act(a, x):
    return tuple(dot(row, x) for row in a)


def times(a, b):
    cols = tr(b)
    return tuple(act(cols, row) for row in a)


def shift(a, b, k=1):
    require((len(a), len(a[0])) == (len(b), len(b[0])), "sum shape")
    return grid(len(a), len(a[0]), lambda i, j: a[i][j] + k * b[i][j])


def scale(a, k):
    return grid(len(a), len(a[0]), lambda i, j: k * a[i][j])


def energy(a):
    return sum(dot(row, row) for row in a)


def sub(a, rows, cols):
    return tuple(tuple(a[i][j] for j in cols) for i in rows)


def det(a):
    if not a:
        return Q(1)
    return sum((-1)**j * x * det(tuple(row[:j] + row[j+1:] for row in a[1:]))
               for j, x in enumerate(a[0]) if x)


def inv(a):
    d = det(a)
    require(d != 0, "singular oracle input")
    n = len(a)
    omit = [tuple(j for j in range(n) if j != i) for i in range(n)]
    return grid(n, n, lambda i, j: (-1)**(i+j) * det(sub(a, omit[j], omit[i])) / Q(d))


def positive(a, strict=True):
    require(a == tr(a), "symmetric test")
    for k in range(1, len(a) + 1):
        for ix in combinations(range(len(a)), k):
            d = det(sub(a, ix, ix))
            if d < 0 or (strict and d == 0):
                return False
    return True


def slack(a, cap=1):
    return shift(eye(len(a[0]), cap), times(tr(a), a), -1)


def observer(m, ridge):
    # Solve in observation coordinates, including for a rectangular channel.
    return times(tr(m), inv(shift(times(m, tr(m)), eye(len(m), ridge))))


def risk(m, f, variance):
    return energy(shift(times(f, m), eye(len(f)), -1)) + variance * energy(f)


def sample_loss(atoms, m, f):
    total = Q(0)
    for x, z in atoms:
        y = tuple(u + v for u, v in zip(act(m, x), z, strict=True))
        err = tuple(u - v for u, v in zip(act(f, y), x, strict=True))
        total += dot(err, err)
    return total / len(atoms)


def shear_law():
    # Finite, dependent, uncorrelated noise. Eight equally weighted atoms.
    a = ((1, Q(3, 2)), (0, 2))
    b = ((1, 0), (0, Q(1, 2)))
    m = times(b, a)
    require(m != times(a, b) and times(m, tr(m)) != times(tr(m), m), "order or normality")
    atoms = [((i, j), (k * (1+i), k * (1-i))) for i, j, k in product((-1, 1), repeat=3)]
    joint = tuple(x + z for x, z in atoms)
    require(all(sum(v) == 0 for v in tr(joint)), "centering")
    require(times(tr(joint), joint) == grid(4, 4, lambda i, j:
            (8 if i < 2 else 16) if i == j else 0), "uncorrelated second moments")
    require(all((x[0] == 1) == (z[1] == 0) for x, z in atoms), "dependence witness")
    best = observer(m, 2)
    require(tuple(sample_loss(atoms, m, f) for f in (eye(2), inv(m), best))
            == (Q(25, 4), Q(17, 2), Q(11, 9)), "raw, inverse, regularized risks")
    for r in (Q(0), Q(1, 4), Q(1), Q(2), Q(4), Q(9)):
        f = observer(m, r)
        modal = sum((r*r + 2*t) / (t+r)**2 for t in (Q(4), Q(1, 4)))
        require(sample_loss(atoms, m, f) == risk(m, f, 2) == modal, "frontier from eight samples")
        gap = shift(f, best, -1)
        require(modal - risk(m, best, 2) == energy(times(gap, m)) + 2 * energy(gap), "excess risk")
        sharp = max(t / (t+r)**2 for t in (Q(4), Q(1, 4)))
        require(positive(slack(f, sharp), False) and det(slack(f, sharp)) == 0, "sharp cap")
        if r:
            require(4*r*sharp <= 1 and ((4*r*sharp == 1) == (r in (4, Q(1, 4)))),
                    "universal bound and equality")
    require(sample_loss(atoms, m, observer(times(a, b), 2)) > risk(m, best, 2), "reversed order")
    partial = ((1, 0), (0, 0))
    require(sample_loss(atoms, partial, observer(partial, 2)) == Q(5, 3), "null mode risk")
    require(sample_loss(atoms, partial, best) > Q(5, 3), "medium mismatch")
    # Impose a weak gain cap of 1/4. Minimal feasible scalar ridge is 4.
    # Shrink only the leading output singular direction of the unconstrained fit.
    projector = scale(((1, 2), (2, 4)), Q(1, 5))
    clipped = times(shift(eye(2), projector, -Q(1, 4)), best)
    boundary = observer(m, 4)
    for f in (clipped, boundary):
        defect = slack(f, Q(1, 16))
        require(positive(defect, False) and det(defect) == 0, "weak cap contact")
    require(sample_loss(atoms, m, clipped) < sample_loss(atoms, m, boundary),
            "scalar ridge is not the best general capped fit")
    print("Dependent 8-atom shear    risks raw=25/4 inverse=17/2 ridge=11/9")


def probability_tables():
    # Every 3x3 stochastic table on the quarter grid. Scale by four for determinants.
    choices = [(i, j, 4-i-j) for i in range(5) for j in range(5-i)]
    optimum = [0]*4
    for a in product(choices, repeat=3):
        rank = 1 if len(set(a)) == 1 else (3 if det(a) else 2)
        optimum[rank] = max(optimum[rank], min(a[i][i] for i in range(3)))
    require(optimum[1:] == [1, 2, 4], "quarter-grid stochastic rank optima")
    for n in range(2, 9):
        for r in range(1, n+1):
            counts = [sum(j % r == i % r for j in range(n)) for i in range(n)]
            a = grid(n, n, lambda i, j: Q(int(i % r == j % r), counts[i]))
            require(dimension(a) == r and all(sum(row) == 1 for row in a), "balanced rows")
            diag = tuple(a[i][i] for i in range(n))
            require(min(diag) == Q(1, (n+r-1)//r), "fixed table")
            require(all(sum(diag[(j+k) % n] for k in range(n)) == r for j in range(n)),
                    "public simultaneous relabeling")
    # Rank two, no repeated row. A common point belongs to three disjoint hulls.
    table = grid(5, 5, lambda i, j: Q(10-(0, 1, 2, 9, 10)[i], 30) if j < 3
                 else Q((0, 1, 2, 9, 10)[i], 20))
    require(dimension(table) == 2 and len(set(table)) == 5, "distinct stochastic rows")
    for i, j, weight in ((0, 4, Q(1, 5)), (1, 3, Q(1, 8)), (2, 2, Q(1))):
        require(tuple((1-weight)*x + weight*y for x, y in zip(table[i], table[j])) == table[2],
                "intersection of row hulls")
    print("Stochastic rank          3375 tables, distinct-row hulls, balanced and shifted fits")


def retrieval():
    # All deterministic codecs for four words and three messages.
    words = range(4)
    encoders = list(product(range(3), repeat=4))
    decoders = list(product(words, repeat=3))
    private, deterministic, uniform = set(), set(), set()
    for enc in encoders:
        collisions = [i ^ j for i, j in combinations(words, 2) if enc[i] == enc[j]]
        require(any(v & bit for v in collisions for bit in (1, 2)), "bit-query collision")
        classes = [tuple(i for i in words if enc[i] == a) for a in range(3)]
        # Worst success cannot beat uniform posteriors in the largest class.
        private.add(min(Q(1, len(classes[enc[i]])) for i in words))
        for dec in decoders:
            hits = [dec[enc[i]] == i for i in words]
            deterministic.add(min(hits))
            uniform.add(Q(sum(hits), 4))
    require((max(deterministic), max(private), max(uniform)) == (0, Q(1, 2), Q(3, 4)),
            "capacity converse or attainment")
    for i in words:
        out = [(((i+s) % 4) % 3 - s) % 4 for s in words]
        require(out.count(i) == 3, "shared shift minimax")
    require(all((i ^ 3) ^ 3 == i for i in words), "matched two-bit codec")

    # One-key distortion. Search all pairs, then verify the public symmetrization.
    cover = min(sum(min((a ^ i).bit_count(), (b ^ i).bit_count()) for i in range(8))
                for a, b in combinations(range(8), 2))
    require(Q(cover, 24) == Q(1, 4), "one-key converse")
    for i, j in product(range(8), range(3)):
        mistakes = 0
        for perm, pad in product(permutations(range(3)), range(8)):
            word = sum(((i >> u) & 1) << perm[u] for u in range(3)) ^ pad
            center = 7 if word.bit_count() >= 2 else 0
            mistakes += ((center ^ pad) >> perm[j] ^ (i >> j)) & 1
        require(mistakes == 12, "fixed word and key")

    n = 8
    w = grid(n, n, lambda i, j: (-1)**((i & j).bit_count()))
    require(times(w, tr(w)) == eye(n, n), "parity basis")
    for r in range(n+1):
        p = grid(n, n, lambda i, j: dot(w[i][:r], w[j][:r]) / n)
        require(times(p, p) == p and sum(p[i][i] for i in range(n)) == r, "rank projector")
        for target, weight in ((eye(n), 1), (w, n)):
            err = shift(target, times(p, target), -1)
            require(all(dot(row, row) == weight * Q(n-r, n) for row in err), "equal row loss")
        require(all(sum(int((j-s) % n >= r) * w[i][j]**2 for s in range(n)) == n-r
                    for i, j in product(range(n), repeat=2)), "random Walsh columns")
    points = tuple((Q(1-i*i, 1+i*i), Q(2*i, 1+i*i)) for i in range(n))
    for j, row in enumerate(times(points, tr(points))):
        require(row[j] == max(row) == 1 and row.count(1) == 1, "rank-two argmax control")
    print("Retrieval N=4 M=3        success deterministic=0 private=1/2 shared=3/4")
    print("Rank tests N=8           all nine ranks, exact argmax at rank two")


# Syndrome as ten dot products over bits, with an eleventh for parity.
COLUMNS = (*[1 << j for j in range(10)], *[u for u in range(1, 640) if u & (u-1)], 0)
MASKS = tuple(sum(1 << pos for pos, c in enumerate(COLUMNS) if c >> j & 1)
              for j in range(10))
LOCATE = {c: 1 << i for i, c in enumerate(COLUMNS)}
LANE = (1 << 128) - 1


def syndrome(z):
    return sum(((mask & z).bit_count() & 1) << j for j, mask in enumerate(MASKS))


def pack(data):
    require(0 <= data < 1 << 629, "page range")
    z = data << 10
    z |= syndrome(z)
    return z | ((z.bit_count() & 1) << 639)


def receive(z):
    if not 0 <= z < 1 << 640:
        return None
    s = syndrome(z)
    if z.bit_count() & 1:
        if s not in LOCATE:
            return None
        z ^= LOCATE[s]
    elif s:
        return None
    raw = (z >> 10) & ((1 << 629) - 1)
    require(pack(raw) == z, "unrepaired read")
    return raw


def graph():
    require(len(COLUMNS) == len(LOCATE) == 640, "SEC-DED layout")
    sample = (1 << 629) - 1
    word = pack(sample)
    for i in range(640):
        require(receive(word ^ (1 << i)) == sample, "single fault")
    for i, j in combinations(range(640), 2):
        require(receive(word ^ (1 << i) ^ (1 << j)) is None, "double fault")
    require(receive(3 | (1 << 10)) == 1 and receive(1 << 640) is None, "fault limits")
    require(639 * (1 << 629) > 1 << 638, "punctured packing obstruction")
    require(receive(word ^ 1) == sample and syndrome(word ^ 1) != 0, "dirty publication")
    prior, intended, loan = 19, 42, 17
    row, log = loan ^ intended, prior
    require(receive(pack(row)) != intended and (log, row ^ intended) == (prior, loan),
            "reversible but semantically wrong dirty-log gate")

    # Two pages. The high 117 bits are carried unchanged through every swap.
    cycle = tuple(i*3 % 8 for i in range(8))
    edges = {x: cycle[(j+1) % 8] for j, x in enumerate(cycle)}
    pages = [pack(((1 << (116-p)) << 512) |
                  sum(edges[4*p+k] << (128*k) for k in range(4))) for p in range(2)]
    original = tuple(pages)

    def read(addr):
        data = receive(pages[addr // 4])
        require(data is not None, "erased page")
        return data >> (128*(addr % 4)) & LANE

    def exchange(addr, incoming):
        require(0 <= addr < 8 and 0 <= incoming <= LANE, "swap range")
        previous = read(addr)
        page, slot = divmod(addr, 4)
        # Recompute the protected difference only. Stored input here is clean.
        pages[page] ^= pack((previous ^ incoming) << (128*slot))
        return (addr << 128) | previous

    def walk():
        addr = result = loan = 0
        for i in range(8):
            loan ^= read(addr)
            result |= ((loan >> 32) & 1) << i
            destination = loan & ((1 << 32)-1)
            loan ^= read(addr)
            require(loan == 0, "unclean scratch")
            addr = destination
        require(addr == 0, "cycle return")
        return result

    answers = set()
    for target in range(256):
        trail = []
        for j, addr in enumerate(cycle):
            edge = edges[addr] | ((target >> j & 1) << 32)
            trail.append((exchange(addr, edge), edge))
        require(walk() == target, "full traversal")
        answers.add(walk())
        before = tuple(pages)
        # Veto with repeated writes, including an address on the second page.
        for addr in (7, 1, 7):
            edge = edges[addr] | ((1 << 96)-1) << 32
            trail.append((exchange(addr, edge), edge))
        while trail:
            undo, edge = trail.pop()
            require(0 <= undo < 1 << 160, "log width")
            returned = exchange(undo >> 128, undo & LANE)
            require(returned & LANE == edge, "rollback did not recover operand")
            if len(trail) == 8:
                require(tuple(pages) == before, "veto")
        require(tuple(pages) == original, "page rollback")
    require(len(answers) == 256, "reachable graph states")
    print("Graph                    256 cycles, 640 singles, 204480 pairs, triple aliases")


def stack(cross, old, new):
    m, n = len(cross), len(cross[0])
    return grid(n+m, n+m, lambda i, j:
                (old if i < n else new) if i == j else
                cross[i-n][j] if i >= n and j < n else 0)


def passes(f, coupling):
    joint = stack(scale(f, coupling), Q(1, 2), Q(1, 2))
    full = positive(slack(joint))
    require(full == positive(slack(f, (Q(3, 4) / coupling)**2)), "guard equivalence")
    return full


def power(a, k):
    p = eye(len(a))
    for _ in range(k):
        p = times(p, a)
    return p


def cheb(a, k):
    # Even terms of the binomial expansion of (a + sqrt(a^2 - I))^k.
    b = shift(power(a, 2), eye(len(a)), -1)
    acc = eye(len(a), 0)
    for j in range(k//2 + 1):
        acc = shift(acc, times(power(a, k-2*j), power(b, j)), comb(k, 2*j))
    return acc


def medium():
    left = ((1, 0), (0, 2))
    right = ((1, 3), (0, Q(1, 2)))
    m = times(left, right)
    require(m == ((1, 3), (0, 1)) and m != times(right, left), "chronological shear")
    require(times(m, tr(m)) != times(tr(m), m), "non-normal")
    signs = list(product((-1, 1), repeat=2))
    atoms = list(product(signs, ((2, 0), (-2, 0), (0, 2), (0, -2))))
    same = [((1, 0), (0, -1))]
    ridge = observer(m, 2)
    require(scale(ridge, 9) == ((1, -1), (2, 1)), "observation-space solve")
    coeff = Q(5, 2)
    for filt, mse, point, sn, safe in (
            (eye(2), 13, 1, Q(11, 4), False),
            (inv(m), 22, 10, Q(1, 11), False),
            (ridge, Q(10, 9), Q(50, 81), Q(29, 7), True)):
        require(sample_loss(atoms, m, filt) == mse, "clean risk")
        require(sample_loss(same, m, filt) == point, "same observation")
        require(energy(times(filt, m)) == sn * 2 * energy(filt), "output SNR")
        require(passes(filt, coeff) == safe, "joint contraction")
    require(Q(13) / risk(m, ridge, 2) == Q(117, 10), "reconstruction gain")
    require(Q(29, 7) / Q(11, 4) == Q(116, 77), "output gain")
    require(not passes(ridge, 3) and passes(observer(m, 3), 3), "tightened budget")
    require([r for r in range(4) if passes(observer(m, r), 3)] == [3], "active menu")
    tight = observer(m, 3)
    require(energy(times(tight, m)) / (2*energy(tight)) == Q(1139, 244), "tight cap SNR")
    require(sample_loss(atoms, m, observer(m, 3)) == Q(2071, 1849), "active cap price")
    require(not passes(eye(2, Q(3, 10)), coeff), "strict guard at equality")

    # d is the product of the two shifted squared singular values.
    # Differentiate the logarithmic derivative algebraically to get their inverse squares.
    prev = None
    for i in range(65):
        r = Q(i, 8)
        d = r*r + 11*r + 1
        t = (2*r+11) / d
        frontier = 2*t + r*(r-2)*(t*t - 2/d)
        f = observer(m, r)
        require(sample_loss(atoms, m, f) == frontier, "rational ridge frontier")
        if i:
            require((frontier < prev) if r <= 2 else (frontier > prev), "valley")
            require(positive(slack(f, 1/(4*r)), False), "operator ceiling")
        prev = frontier

    h = shift(times(tr(m), m), eye(2, 2))
    require(positive(shift(h, eye(2, 2), -1)) and positive(shift(eye(2, 13), h, -1)),
            "spectral interval")
    require(times(h, ridge) == tr(m), "normal equations")
    # H^2 - 15H + 27I = 0 gives an exact polynomial Krylov inverse.
    exact = times(scale(shift(eye(2, 15), h, -1), Q(1, 27)), tr(m))
    require(exact == ridge, "two Krylov powers")
    for k in range(1, 7):
        u = scale(shift(eye(2, 15), h, -2), Q(1, 11))
        factor = 1 / cheb(((Q(15, 11),),), k)[0][0]
        residual = scale(cheb(u, k), factor)
        f = shift(ridge, times(residual, ridge), -1)
        require(positive(slack(residual, factor**2), False), "Chebyshev residual")
        require(shift(tr(m), times(h, f), -1) == times(residual, tr(m)), "actual residual")
        require(passes(f, coeff) == (k >= 2), "guard approximate filter directly")
        if k == 1:
            require(f == scale(tr(m), Q(2, 15)), "linear residual")
        if k == 2:
            require(f == scale(ridge, Q(216, 329)), "quadratic residual")

    # Preserve marginal noise covariance and violate only the moment assumption.
    leak = ((1, 1), (1, -1))
    correlated = [(x, act(leak, x)) for x in signs]
    require(times(leak, tr(leak)) == eye(2, 2), "white marginal")
    require(sample_loss(correlated, m, inv(shift(m, leak))) == 0
            < sample_loss(correlated, m, ridge), "signal-dependent noise")
    noiseless = [((1, 0), (0, 0))]
    require(sample_loss(noiseless, m, inv(m)) == 0 < sample_loss(noiseless, m, ridge),
            "clean inverse control")
    require(risk(eye(2), observer(eye(2), 9), Q(1, 100)) > risk(eye(2), eye(2), Q(1, 100)),
            "no automatic reconstruction benefit from guard")
    # Relative amplification uses opposite singular directions. Absolute gain differs.
    s = ((1, Q(3, 2)), (0, 1))
    x, z = (1, 2), (-1, 2)
    y, error = act(s, x), act(inv(s), z)
    require(dot(error, error) / dot(z, z) == dot(y, y) / dot(x, x) == 4, "relative factor 16")
    require(all(positive(slack(v, 4), False) for v in (s, inv(s))), "sharp directions")
    print("Shear MSE                raw=13 inverse=22 ridge=10/9 active=2071/1849")
    print("SNR gains                reconstruction=117/10 output=116/77 Chebyshev k=1 fail k=2 pass")


def block_medium():
    # Two diagonal blocks of size two. A layer swap changes the channel
    # even though the products are similar.
    first = ((1, 2, 3, 0), (0, 1, 0, 1), (0, 0, 2, 1), (0, 0, 0, 2))
    last = ((2, 1, 0, 1), (1, 1, 0, 0), (0, 0, 1, 0), (0, 0, 1, 1))
    m = times(last, first)
    reversed_m = times(first, last)
    require(m != reversed_m and tr(m) != m and times(tr(m), m) != times(m, tr(m)),
            "noncommuting block triangular channel")
    q = Q(5, 3)
    f = observer(m, q)
    require(times(shift(times(tr(m), m), eye(4, q)), f) == tr(m), "four-mode ridge")
    require(positive(slack(f, 1/(4*q)), False), "four-mode ceiling")
    for bad in (observer(reversed_m, q), times(observer(first, q), observer(last, q)),
                inv(m), eye(4)):
        delta = shift(bad, f, -1)
        extra = energy(times(delta, m)) + q*energy(delta)
        require(risk(m, bad, q) - risk(m, f, q) == extra > 0, "four-mode excess risk")
    print("Block medium             2x2 blocks, reversed and layerwise fits lose")


def covariance_and_switching():
    m = ((1, 2, 0), (0, 1, 1))
    cx = ((2, 1, 0), (1, 2, 0), (0, 0, 3))
    noise = ((3, -1), (-1, 1))
    require(positive(cx) and positive(noise), "colored covariances")
    cross = times(cx, tr(m))
    cy = shift(times(m, cross), noise)
    d = times(cross, inv(cy))
    w = times(tr(m), inv(noise))
    require(times(shift(times(w, m), inv(cx)), d) == w, "precision-weighted fit")
    require(observer(m, 2) != d, "white mismatch")
    u, v = ((0, 2), (0, 0)), ((0, 0), (2, 0))
    require(power(u, 2) == power(v, 2) == eye(2, 0), "nilpotent controls")
    require(act(power(times(u, v), 4), (1, 0)) == (256, 0), "switched product")
    require(passes(((Q(3, 5),),), 1) and not passes(((Q(3, 5),), (Q(3, 5),)), 1),
            "parallel observer channels")


def reaction():
    constraint = (1, 2)
    x = (2, -1)
    force = (3, 6)
    h = shift(((Q(33, 20), 0), (0, Q(13, 20))), eye(2, Q(7, 20)))
    raw = tuple(f-g for f, g in zip(force, act(h, x)))
    multiplier = dot(constraint, raw) / dot(constraint, constraint)
    normal = tuple(t*multiplier for t in constraint)
    require(multiplier == Q(13, 5) and dot(normal, x) == 0, "zero reaction work")
    tangent = tuple(u + (r-s)/4 for u, r, s in zip(x, raw, normal))
    require(dot(constraint, tangent) == 0 != dot(constraint, raw), "constraint preserved")
    require(tangent == tuple(t*Q(11, 20) for t in x), "tangent curvature")
    # Swapping the order in the resolvent accepts an unsafe nonsymmetric block.
    d = ((0, Q(3, 4)), (0, 0))
    s = (Q(1, 2), 0)
    j = ((Q(3, 4), 0, 0), (s[0], *d[0]), (s[1], *d[1]))
    bad = (1, 0, Q(6, 7))
    require(dot(bad, act(slack(j), bad)) == -Q(15, 112), "directional excess")
    require(dot(s, act(inv(slack(d)), s)) < Q(7, 16)
            < dot(s, act(inv(slack(tr(d))), s)), "transpose order")


def birth():
    peak = Q(1, 2)
    rho = Q(7, 20)
    old_curvature = Q(13, 20) + rho
    require(old_curvature == 1, "melted curvature")
    # cos((t+1)pi/3) = cos(t pi/3) - cos((t-1)pi/3).
    cosines = [Q(1), Q(1, 2)]
    for _ in range(2):
        cosines.append(cosines[-1] - cosines[-2])
    tail = tuple(peak * (1+c)/2 for c in cosines[2:])
    require(tail == (Q(1, 8), 0), "cosine endpoint")
    shared = tuple(zip(tail, tail))
    split = ((peak/2, peak),) * 2

    def update(o, n):
        return stack(((n/2,),), 1-old_curvature*o, 1-n)

    def rollout(pair, schedule):
        x, y = pair
        for o, n in schedule:
            # Both gradients see the same pre-step state.
            old_grad, new_grad = old_curvature*x, y - Q(1, 2)*x
            direct = (x-o*old_grad, y-n*new_grad)
            require(direct == act(update(o, n), (x, y)), "detached gradient")
            x, y = direct
        return x, y

    for schedule, expected in ((shared, (Q(7, 8), Q(15, 16))),
                               (split, (Q(9, 16), Q(9, 16)))):
        require(rollout((1, 1), schedule) == expected, "active trajectory")
        for old in (-14, 0, 1):
            a, b = rollout((old, 1), schedule)
            c, d = rollout((old, 0), schedule)
            require(a == c == old * prod(1-o for o, _ in schedule), "old projection")
            require(b-d == prod(1-n for _, n in schedule), "homogeneous deficit")
    ratio = rollout((0, 1), shared)[1] / rollout((0, 1), split)[1]
    require(ratio == Q(7, 2) and ratio**2 == Q(49, 4), "late-birth tax")
    fixed_old = tuple((peak/2, n) for n in tail)
    require(rollout((1, 1), fixed_old) == (Q(9, 16), Q(15, 16)), "only new rate changes")
    require(rollout((1, 1), shared)[1] / rollout((1, 1), split)[1] == Q(5, 3), "forced ratio")
    require(positive(slack(update(*fixed_old[1])), False)
            and not positive(slack(update(*fixed_old[1]))), "one hold is weak")
    require(update(*shared[1]) == eye(2), "both rates zero")
    require(rollout((1, 1), ((Q(0), peak),)*8)[1] == Q(1, 2) + Q(1, 512), "frozen old")
    require(rollout((-14, 1), shared)[1] == 0 != rollout((-14, 1), split)[1],
            "absolute comparison can reverse")
    require(rollout((1, 1), ((peak/2, Q(0)),))[1] == 1, "zero new rate")

    f = update(*split[0])
    require(det(slack(f)) == Q(17, 64) and positive(slack(f)), "joint birth defect")
    for t in range(1, 13):
        transfer = sum(Q(3, 4)**j * Q(1, 2)**(t-1-j) / 4 for j in range(t))
        require(power(f, t)[1][0] == transfer == Q(3, 4)**t - Q(1, 2)**t, "Duhamel transfer")
    for ao, an, s in product(range(-4, 5), repeat=3):
        a, b, u = Q(ao, 4), Q(an, 4), Q(s, 4)
        j = stack(((u,),), a, b)
        require(positive(slack(j)) == (u*u < (1-a*a)*(1-b*b)), "scalar guard")
    require(positive(slack(stack(((peak,),), Q(3, 4), peak)))
            and not positive(slack(stack(((peak,), (peak,)), Q(3, 4), peak))),
            "simultaneous channels")
    # Restore the missing derivative of (y - x/2)^2/2, keeping rates unchanged.
    full = shift(f, ((-Q(1, 16), Q(1, 8)), (0, 0)))
    require(act(full, (0, 1))[0] == Q(1, 8) and act(f, (0, 1))[0] == 0, "gradient leak")
    feedback = shift(f, ((0, Q(3, 4)), (0, 0)))
    require(det(shift(eye(2), feedback, -1)) < 0, "feedback root above one")
    # Same diagonal blocks with a stronger detached teacher. Eigenvalues miss transient gain.
    transient = stack(((Q(3, 4),),), Q(3, 4), peak)
    require(not positive(slack(transient)) and energy((act(transient, (1, 0)),)) == Q(9, 8),
            "non-normal overshoot")
    print("Birth                    amplitude ratio=7/2 energy ratio=49/4 joint determinant=17/64")


def dimension(vectors):
    # Incremental elimination on row vectors.
    rows = {}
    for v in vectors:
        row = list(map(Q, v))
        for j in range(len(row)):
            if not row[j]:
                continue
            if j not in rows:
                p = row[j]
                rows[j] = tuple(z/p for z in row)
                break
            row = [a-row[j]*b for a, b in zip(row, rows[j], strict=True)]
    return len(rows)


def representation():
    # Generate the subgroup from adjacent quarter turns on signed coordinate indices.
    gens = ((2, -1, 3, 4), (1, 3, -2, 4), (1, 2, 4, -3))

    def after(g, h):
        return tuple(g[t-1] if t > 0 else -g[-t-1] for t in h)

    members, queue = set(), [(1, 2, 3, 4)]
    while queue:
        g = queue.pop()
        if g not in members:
            members.add(g)
            queue.extend(after(h, g) for h in gens)
    require(len(members) == 192 and after(*gens[:2]) != after(*gens[1::-1]), "nonabelian")
    group = [grid(4, 4, lambda i, j: int(g[j] == i+1) - int(g[j] == -i-1))
             for g in sorted(members)]
    require(all(det(a) == 1 and times(a, tr(a)) == eye(4) for a in group), "proper rotations")
    require(dimension(sum(a, ()) for a in group) == 16, "full algebra")
    units = eye(4)
    for i, j in product(range(4), repeat=2):
        # Average the rotations with a fixed unsigned j -> i, weighting by sign.
        cells = [a for a in group if a[i][j]]
        require(len(cells) == 48, "column orbit")
        avg = grid(4, 4, lambda u, v: sum(a[i][j]*a[u][v] for a in cells) / len(cells))
        require(avg == times(tr((units[i],)), (units[j],)), "isolate a matrix unit")

    def readout_dim(cols):
        return dimension(tuple(a*b for a in col for b in row) for col in cols for row in units)

    for k in range(5):
        require(readout_dim(units[:k]) == 4*k, "column threshold")
        p = grid(4, 4, lambda i, j: i == j and i < k)
        for a in group:
            approximation = times(p, a)
            require(energy(shift(a, approximation, -1)) == 4-k, "best missing mass")
            require(times(approximation, a) == times(p, times(approximation, a)), "right closure")
    require(readout_dim((units[0],)*4) == 4, "duplicate heads")
    require(readout_dim(((1, 2, 0, 0), (0, 1, 3, 0), (0, 0, 1, 4), units[3])) == 16,
            "nonorthogonal heads")
    e = times(tr((units[0],)), (units[1],))
    p = times(tr((units[0],)), (units[0],))
    require(times(p, e) == e and times(p, tr(e)) != tr(e), "transpose escapes")
    require(any(times(p, times(g, e)) != times(g, e) for g in group), "left action escapes")
    for heads, rates, target in ((4, (Q(1, 2),)*2, Q(1, 4)),
                                 (4, (Q(1, 8), Q(0)), Q(49, 16)),
                                 (2, (Q(1, 2),)*2, Q(17, 8))):
        basis = tr(units[:heads])
        for rotation in group:
            rows = grid(heads, 4, lambda i, j: 0)
            for rate in rates:
                grad = times(tr(basis), shift(times(basis, rows), rotation, -1))
                rows = shift(rows, grad, -rate)
            loss = energy(shift(times(basis, rows), rotation, -1))
            require(loss == target and (loss <= Q(1, 4)) == (heads == 4 and rates[0] == Q(1, 2)),
                    "two-step rotation fit")
    print("Representation           order=192 algebra=16 head dimensions=0,4,8,12,16")


def ledger():
    # Count the entries from tensor shapes, with the embedding counted once.
    width = 256
    shapes = [(4096, width), (16, width), (width,), (64, 4, 4)]
    shapes += [(width, width), (width, width), (width,), (512, width),
               (width, 512), (width,)] * 6
    before = sum(map(prod, shapes))
    after = before + 64*4*4
    require((before, after) == (3416320, 3417344), "tied tensor counts")
    mib = 1 << 20
    require((2 + 4*4)*after == 61512192 < 128*mib, "static parameter charge")
    require((6*128 + 256)*4*512*width*4 == 2048*mib, "activation plan")
    require(8*4*512*4096*4 == 256*mib, "logit plan")
    require(2*4*(65536//4)*80 == 10*mib and 4*512*20 == 40960, "graph replicas")
    require(128 + 2048 + 256 + 128 + 512 + 1536 == 4608 < 6*1024, "ledger arithmetic")
    # Rounding a fixed rational design to the proposed first coefficient grid.
    m = ((1, 3), (0, 1))
    for r in range(4):
        f = observer(m, r)
        stored = grid(2, 2, lambda i, j: Q(round(f[i][j]*(1 << 16)), 1 << 16))
        require(passes(stored, Q(5, 2)) == (r >= 1), "stored coefficient guard")
        if r >= 1:
            require(risk(m, stored, 2) < 13, "stored white-risk gate")
    print("Design arithmetic        3417344 scalars, 4608 MiB planned, no device measurement")


if __name__ == "__main__":
    probability_tables()
    retrieval()
    graph()
    medium()
    shear_law()
    block_medium()
    covariance_and_switching()
    reaction()
    birth()
    representation()
    ledger()
    print("PASS independent exact witnesses | NO_FORCED_LINK")
