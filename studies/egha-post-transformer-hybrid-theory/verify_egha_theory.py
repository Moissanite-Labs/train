"""Exact finite witnesses for EGHA and the proposed resource ledger."""

from fractions import Fraction as F
from itertools import product


def check(condition, label):
    if not condition:
        raise ArithmeticError(label)


# Dense rational operators, with vectors stored as single columns.
def mat(*rows):
    check(rows and rows[0] and all(len(r) == len(rows[0]) for r in rows), "shape")
    return tuple(tuple(map(F, r)) for r in rows)


def eye(n):
    return mat(*[tuple(int(i == j) for j in range(n)) for i in range(n)])


def tr(a):
    return tuple(zip(*a))


def mul(a, b):
    check(len(a[0]) == len(b), "product dimensions")
    cols = tr(b)
    return tuple(tuple(sum(v * w for v, w in zip(row, col)) for col in cols)
                 for row in a)


def scale(k, a):
    return tuple(tuple(k * x for x in row) for row in a)


def plus(a, b, k=1):
    check((len(a), len(a[0])) == (len(b), len(b[0])), "sum dimensions")
    return tuple(tuple(x + k * y for x, y in zip(ra, rb)) for ra, rb in zip(a, b))


def energy(a):
    return sum(x * x for row in a for x in row)


def inv(a):
    n = len(a)
    check(n == len(a[0]), "square inverse")
    aug = [list(r + s) for r, s in zip(a, eye(n))]
    for j in range(n):
        pivot = next((i for i in range(j, n) if aug[i][j]), None)
        check(pivot is not None, "singular inverse")
        aug[j], aug[pivot] = aug[pivot], aug[j]
        aug[j] = [v / aug[j][j] for v in aug[j]]
        for i in range(n):
            if i != j:
                aug[i] = [v - aug[i][j] * w for v, w in zip(aug[i], aug[j])]
    return mat(*[r[n:] for r in aug])


def det_small(a):
    if len(a) == 1:
        return a[0][0]
    return sum((-1) ** j * v * det_small(tuple(row[:j] + row[j + 1:] for row in a[1:]))
               for j, v in enumerate(a[0]))


def defect_minors(joint):
    n = len(joint[0])
    g = plus(eye(n), mul(tr(joint), joint), -1)
    return tuple(det_small(tuple(row[:k] for row in g[:k])) for k in range(1, n + 1))


def medium_guard(d, c):
    n, m = len(d), len(d[0])
    top = scale(F(1, 2), eye(m))
    bottom = scale(F(1, 2), eye(n))
    joint = tuple(row + (F(0),) * n for row in top) + tuple(
        u + v for u, v in zip(scale(c, d), bottom))
    direct = min(defect_minors(joint)) > 0
    reduced = min(defect_minors(scale(F(4, 3) * c, d))) > 0
    check(direct == reduced, "joint vs eliminated guard")
    return direct


def ridge(m, lam):
    a = plus(mul(tr(m), m), eye(len(m[0])), lam)
    return mul(inv(a), tr(m))


def risk(m, d, tau):
    return energy(plus(mul(d, m), eye(len(m[0])), -1)) + tau * energy(d)


def cheb_filter(a, mt, lo, hi, steps):
    """Compute (I - r_k(A))/A times M^T by recurrence without solving."""
    check(0 < lo < hi and steps > 0, "Chebyshev domain")
    slope = F(2, hi - lo)
    center = F(hi + lo, hi - lo)
    z = plus(scale(center, eye(len(a))), a, -slope)
    prev, cur = scale(0, mt), scale(slope, mt)
    d0, d1 = F(1), center
    # cur = ((T_k(center) I - T_k(z)) / A) M^T
    for _ in range(1, steps):
        nxt = plus(scale(2, plus(mul(z, cur), mt, slope * d1)), prev, -1)
        prev, cur = cur, nxt
        d0, d1 = d1, 2 * center * d1 - d0
    return scale(F(1, d1), cur), F(1, d1)


def finite_risk(m, d):
    # Independent signs for x and sums of two such signs per noise component.
    clean = signal = noise = 0
    for v in product((-1, 1), repeat=6):
        x = mat((v[0],), (v[1],))
        eta = mat((v[2] + v[3],), (v[4] + v[5],))
        raw = mul(m, x)
        clean += energy(plus(mul(d, plus(raw, eta)), x, -1))
        signal += energy(mul(d, raw))
        noise += energy(mul(d, eta))
    return clean / 64, signal / noise


def check_medium():
    f1 = mat((1, 3), (0, F(1, 2)))
    f2 = mat((1, 0), (0, 2))
    i = eye(2)
    m = mul(f2, f1)
    check(m == mat((1, 3), (0, 1)) and mul(f1, f2)[0][1] == 6, "order")
    check(mul(m, tr(m)) != mul(tr(m), m), "non-normal")
    d0, d1, d2, d3 = readers = [ridge(m, j) for j in range(4)]
    check(mul(m, d0) == i == mul(d0, m), "inverse")
    check(d2 == scale(F(1, 9), mat((1, -1), (2, 1))), "Wiener coefficients")
    c = F(5, 2)
    check([medium_guard(d, c) for d in readers] == [False, True, True, True],
          "original cap")
    check([medium_guard(d, 3) for d in readers] == [False, False, False, True],
          "active cap")
    for d in (d1, d2, d3):
        grid = 1 << 16
        stored = mat(*[tuple(F(round(grid * x), grid) for x in row) for row in d])
        check(medium_guard(stored, c) and risk(m, stored, 2) < 13, "dyadic guard")
    check(not medium_guard(i, c) and not medium_guard(scale(F(3, 10), i), c),
          "identity and equality fail")
    check(medium_guard(scale(F(299, 1000), i), c), "just inside")
    check(medium_guard(mat((F(3, 5),)), 1) and
          not medium_guard(mat((F(3, 5),), (F(3, 5),)), 1), "fan-out")
    check(det_small(plus(i, mul(tr(d2), d2), -16)) < 0, "active exclusion")

    for d, expected, ratio in [(i, 13, F(11, 4)), (d0, 22, F(1, 11)),
                               (d2, F(10, 9), F(29, 7)), (d3, F(2071, 1849), F(1139, 244))]:
        check(finite_risk(m, d) == (expected, ratio), "exact finite white ensemble")
        check(risk(m, d, 2) == expected, "bias plus variance")
    check(risk(m, i, 2) / risk(m, d2, 2) == F(117, 10), "clean SNR gain")
    check(F(29, 7) / F(11, 4) == F(116, 77), "signal/noise ratio gain")
    check(risk(m, ridge(mul(f1, f2), 2), 2) > risk(m, d2, 2), "wrong order")
    for lam in (F(0), F(1, 4), F(1), F(2), F(3), F(17)):
        d = ridge(m, lam)
        delta = plus(d, d2, -1)
        check(risk(m, d, 2) == F(10, 9) + energy(mul(delta, m)) + 2 * energy(delta),
              "orthogonality of optimal residual")
    x, eta = mat((1,), (0,)), mat((0,), (-1,))
    y = plus(mul(m, x), eta)
    check([energy(plus(mul(d, y), x, -1)) for d in (i, d0, d2)]
          == [1, 10, F(50, 81)], "same observation")
    check(mul(d0, mul(m, x)) == x != mul(d2, mul(m, x)), "noiseless reversal")
    check(risk(i, i, 0) == 0 < risk(i, ridge(i, 2), 0), "no universal gain")
    check(F(1, 3) * 3 == 1 != F(1, 5) * 3, "correlated noise")
    null = mat((1, 0), (0, 0))
    check(mul(ridge(null, 1), mul(null, eta)) == scale(0, eta), "lost direction")
    check(ridge(mat((2,)), 4) == mat((F(1, 4),)), "sharp absolute ridge bound")
    diag = mat((3, 0), (0, 1))
    clipped = mat((F(3, 11), 0), (0, F(3, 10)))
    check(risk(diag, clipped, 2) < risk(diag, ridge(diag, F(7, 3)), 2),
          "clipping beats single lambda under closed cap")
    for k in (1, 7):
        h = scale(k, diag)
        check(energy(mul(inv(h), eta)) == F(1, k * k), "absolute power")
        check(energy(mul(inv(h), eta)) * energy(mul(h, x)) == 9, "relative power")
    nil = mat((0, 2), (0, 0))
    check(energy(mul(nil, nil)) == 0 and mul(mul(nil, tr(nil)), x) == scale(4, x),
          "safe spectra can switch badly")

    a = plus(mul(tr(m), m), i, 2)
    krylov = scale(F(1, 27), mul(plus(scale(15, i), a, -1), tr(m)))
    check(krylov == d2 and mul(a, krylov) == tr(m), "exact polynomial solve")
    for k in range(1, 10):
        dk, eps = cheb_filter(a, tr(m), 2, 13, k)
        check(energy(plus(dk, d2, -1)) <= eps ** 2 * energy(d2), "residual bound")
        if k == 1:
            check(dk == scale(F(2, 15), tr(m)) and not medium_guard(dk, c),
                  "first approximation unsafe")
        if k == 2:
            ref = scale(F(1, 329), mul(plus(scale(120, i), a, -8), tr(m)))
            check(dk == scale(F(216, 329), d2), "Chebyshev scale")
            check(dk == ref and medium_guard(dk, c), "second approximation safe")
            check(risk(m, d2, 2) < risk(m, dk, 2) < 13, "finite approximation risk")
    print("T2 PASS | clean risks 13, 22, 10/9 | SNR gain 117/10 | guarded Krylov")


# The cut, the page code and the reversible gates
_GRAPH_COLS = (tuple(1 << j for j in range(10))
               + tuple(j for j in range(3, 640) if j & (j - 1)) + (0,))
_GRAPH_POS = {v: j for j, v in enumerate(_GRAPH_COLS)}
_GRAPH_ROW = (1 << 128) - 1
_GRAPH_DATA = (1 << 629) - 1


def graph_syndrome(word):
    value = 0
    while word:
        low = word & -word
        value ^= _GRAPH_COLS[low.bit_length() - 1]
        word ^= low
    return value


def graph_checks(word):
    """Toggle the check locations by the checks computed from data only."""
    body = ((word >> 10) & _GRAPH_DATA) << 10
    syn = graph_syndrome(body)
    return word ^ syn ^ (((body ^ syn).bit_count() & 1) << 639)


def graph_encode(data):
    check(0 <= data <= _GRAPH_DATA, "page width")
    return graph_checks(data << 10)


def graph_read(word, correct=True):
    if not 0 <= word < (1 << 640):
        return None
    syn = graph_syndrome(word)
    if word.bit_count() & 1:
        if not correct or syn not in _GRAPH_POS:
            return None
        word ^= 1 << _GRAPH_POS[syn]
    elif syn:
        return None
    return (word >> 10) & _GRAPH_DATA


def graph_gate(page, log, key, row, undo=False):
    check(0 <= key < (1 << 32) and 0 <= row <= _GRAPH_ROW, "graph operand")
    check(0 <= log < (1 << 160), "undo width")
    shift = 10 + 128 * (key % 4)
    wire = graph_checks(page)
    log ^= key << 128
    if undo:
        wire ^= row << shift
    swap = ((wire >> shift) ^ log) & _GRAPH_ROW
    wire ^= swap << shift
    log ^= swap
    if not undo:
        wire ^= row << shift
    return graph_checks(wire), log


def probability_rank(rows):
    reduced = {}
    for row in rows:
        v = list(map(F, row))
        for i in sorted(reduced):
            if v[i]:
                v = [a - v[i] * b for a, b in zip(v, reduced[i])]
        pivot = next((i for i, a in enumerate(v) if a), None)
        if pivot is not None:
            reduced[pivot] = [a / v[pivot] for a in v]
    return len(reduced)


def check_probabilities():
    # Balanced rank-r tables attain the bound with ordinary stochastic rows.
    n = 8
    for r in range(1, n + 1):
        p = []
        for i in range(n):
            row = [int((i-j) % r == 0) for j in range(n)]
            p.append([F(a, sum(row)) for a in row])
        check(probability_rank(p) == r, "balanced rank")
        check(min(p[i][i] for i in range(n)) == F(1, (n+r-1)//r), "worst diagonal")
        check(sum(p[i][i] for i in range(n)) == r, "public shuffle average")

    # Check every three-answer probability table with denominator six.
    simplex = [(u, v, 6-u-v) for u in range(7) for v in range(7-u)]
    best = [0] * 4
    for p in product(simplex, repeat=3):
        (a, b, _), (c, d, _), (e, f, _) = p
        area = (c-a)*(f-b) - (d-b)*(e-a)
        r = 3 if area else (1 if p[0] == p[1] == p[2] else 2)
        diagonal = [p[i][i] for i in range(3)]
        check(sum(diagonal) <= 6*r, "stochastic trace")
        best[r] = max(best[r], min(diagonal))
    check(best[1:] == [2, 3, 6], "sharp stochastic rank grid")
    # Seven distinct rows span three dimensions. Three disjoint pairs
    # give a common mixture at the central row.
    center = [F(1, 7)] * 7
    rows = [center]
    for u, v in ((1, 0), (0, 1), (1, 1)):
        for sign in (-1, 1):
            rows.append([t + F(sign * z, 21)
                         for t, z in zip(center, (u, v, -u-v, 0, 0, 0, 0))])
    check(len(set(map(tuple, rows))) == 7 and probability_rank(rows) == 3,
          "no identical rows needed")
    for j in (1, 3, 5):
        check([a+b for a, b in zip(rows[j], rows[j+1])] == [2*t for t in center],
              "disjoint mixtures")


def graph_capacity():
    n = 4
    for m in range(1, n + 1):
        best = [F(0)] * 3
        for code in range(m ** n):
            labels = [(code // m ** i) % m for i in range(n)]
            counts = [labels.count(j) for j in range(m)]
            scores = [int(max(counts) == 1), F(1, max(counts)),
                      F(m - counts.count(0), n)]
            best = [max(x, y) for x, y in zip(best, scores)]
            if m < n:
                check(any(labels[i] == labels[j] and ((i ^ j) >> bit) & 1
                          for i in range(n) for j in range(i)
                          for bit in range(2)), "colliding edge")
        check(best == [int(m == n), F(1, (n + m - 1) // m), F(m, n)],
              "exhaustive summary capacities")
        for i in range(n):
            check(sum((i - seed) % n < m for seed in range(n)) == m,
                  "public coin coverage")

    n = 8
    distortion = min(sum(min((x ^ u).bit_count(), (x ^ v).bit_count())
                         for x in range(n))
                     for u in range(n) for v in range(u + 1))
    check(F(distortion, 3 * n) == F(1, 4), "single-key covering optimum")
    for x in range(n):
        for j in range(3):
            misses = 0
            for pad in range(n):
                nearest = 7 if (x ^ pad).bit_count() >= 2 else 0
                misses += ((nearest ^ pad ^ x) >> j) & 1
            check(F(misses, n) == F(1, 4), "padded majority worst key")

    h = [[(-1) ** (i & j).bit_count() for j in range(n)] for i in range(n)]
    for r in range(n + 1):
        for i in range(n):
            proj = [F(sum(h[i][u] * h[j][u] for u in range(r)), n)
                    for j in range(n)]
            check(sum((int(i == j) - proj[j]) ** 2 for j in range(n))
                  == F(n - r, n), "one-hot projector")
            check(F(sum(y ** 2 for y in h[i][r:]), n) == F(n - r, n),
                  "Walsh error")
            for j in range(n):
                missed = sum(h[i][j] ** 2 for s in range(n) if (j - s) % n >= r)
                check(missed == n - r, "Walsh per-cell expected error")
                check((2 * i * j - j * j == i * i) == (i == j),
                      "rank two unique argmax")


def graph_faults():
    check(len(_GRAPH_COLS) == len(_GRAPH_POS) == 640, "distinct columns")
    check(639 * (1 << 629) > (1 << 638), "punctured sphere bound")
    base = graph_encode(1)
    check(base == (1 << 639) + (1 << 10) + 3, "page bit order")
    check(graph_read(base, False) == 1, "canonical publication")
    pairs = 0
    for bit in range(640):
        bad = base ^ (1 << bit)
        check(graph_read(bad) == 1 and graph_read(bad, False) is None,
              "repair input only")
        for other in range(bit):
            check(graph_read(bad ^ (1 << other)) is None, "double reject")
            pairs += 1
    check(pairs == 204480, "pair count")
    check(graph_read((1 << 10) + 3) == 1, "triple aliases one")
    check(graph_read(1 << 640) is None and graph_read(-1) is None, "word range")
    check(graph_read((1 << 9) | (1 << 8) | 1) is None, "unused syndrome")


def graph_trace():
    # Carry arbitrary high application data through both pages.
    data = [(1 << 628) + 37, _GRAPH_DATA]
    pages = [graph_encode(v) for v in data]
    direct = [(p >> (128 * j)) & _GRAPH_ROW for p in data for j in range(4)]
    stack = []
    for tick in range(257):
        key = tick % 8
        page, shift = key // 4, 128 * (key % 4)
        row = ((key + 1) % 8) | ((tick * 97) << 32)
        prev = pages[page]
        updated, log = graph_gate(prev, 0, key, row)
        check(log == (key << 128) + direct[key], "exact prior row")
        clean = graph_read(updated, False)
        check(clean is not None and (clean >> shift) & _GRAPH_ROW == row,
              "staged row")
        if tick % 5 == 0:
            check(graph_read(updated ^ 3) is None, "late veto")
            check(graph_gate(updated, log, key, row, True) == (prev, 0),
                  "veto inverse")
        else:
            pages[page] = updated
            stack.append(log)
            direct[key] = row
        for j in range(8):
            wire = pages[j // 4] ^ (1 << ((tick + j) % 640))
            decoded = graph_read(wire)
            check(decoded is not None, "single repair")
            check((decoded >> (128 * (j % 4))) & _GRAPH_ROW == direct[j],
                  "direct table equivalence")

    for mask in range(256):
        cursor = scratch = answer = 0
        for j in range(8):
            page = graph_read(pages[cursor // 4])
            row = (page >> (128 * (cursor % 4))) & _GRAPH_ROW
            scratch ^= row
            answer ^= (scratch >> 32) & (mask >> j) & 1
            nxt = scratch & ((1 << 32) - 1)
            scratch ^= row
            cursor = nxt
        expected = sum((v >> 32) & (mask >> j) & 1 for j, v in enumerate(direct))
        check((cursor, scratch, answer) == (0, 0, expected % 2), "clean walk")

    check(graph_gate(0, 0, 0, 0) == (0, 0), "depth needed for all-zero frame")
    while stack:
        log = stack.pop()
        key = log >> 128
        page, shift = key // 4, 128 * (key % 4)
        current = (graph_read(pages[page]) >> shift) & _GRAPH_ROW
        pages[page], blank = graph_gate(pages[page], log, key, current, True)
        check(blank == 0, "LIFO log release")
    check(pages == [graph_encode(v) for v in data], "all writes reversed")
    key = (1 << 32) - 1
    dirty, log = graph_gate(0, 1, key, 7)
    check(graph_read(dirty, False) == 6 << 384, "dirty log passes ECC")
    check(graph_gate(dirty, log, key, 7, True) == (0, 1), "dirty permutation")
    check(len({b ^ b for b in (0, 1)}) == 1, "overwritten control merges")


def check_graph():
    graph_capacity()
    graph_faults()
    graph_trace()
    print("T1 PASS | capacities, probability and score rank, 640 singles, 204480 pairs, veto and LIFO")


def check_birth():
    """Detached training, joint defect, budget and finite group witnesses."""
    from itertools import permutations

    melt, peak, ratio = F(7, 20), F(1, 2), F(1, 2)
    old_rate, teacher = ratio * peak, F(1, 2)
    a, b = F(13, 20) + melt, F(1)
    ro, rn, shear = 1 - a * old_rate, 1 - b * peak, b * peak * teacher

    def determinant(r, d, s):
        return (1 - r*r - s*s) * (1 - d*d) - (s*d)**2

    def step(x, y, eta_o, eta_n):
        return x - eta_o*a*x, y - eta_n*b*(y - teacher*x)

    check((a, ro, rn, shear) == (1, F(3, 4), F(1, 2), F(1, 4)), "birth map")
    check(determinant(ro, rn, shear) == F(17, 64), "joint contraction")
    check(ro**2 + F(3, 4)**2 == F(9, 8), "overshear")
    check(determinant(1, rn, shear) < 0 == determinant(1, rn, 0), "frozen old")
    check(determinant(F(3, 5), F(3, 5), F(16, 25)) == 0, "unit boundary")
    check(determinant(ro, rn, F(1, 2)) == F(5, 64), "individual heads")
    check((1-ro**2)*(1-rn**2) < 2*F(1, 2)**2, "stacked shear")
    check(1-ro**2-F(1, 2)**2 > 0, "wrong defect appears safe")
    excess = ro**2 + (F(1, 2) + F(3, 4)*F(6, 7))**2 - 1 - F(6, 7)**2
    check(excess == F(15, 112), "nonsymmetric defect orientation")

    # Constraint C = [1, 1], normal load (3, 3), old tangent (1, -1).
    old = (F(1), F(-1))
    force = tuple(3 - a*v for v in old)
    reaction = sum(force) / 2
    moved = tuple(v + old_rate*(f-reaction) for v, f in zip(old, force))
    check(reaction == 3 and moved == (ro, -ro), "balanced reaction")
    check(sum(v + old_rate*f for v, f in zip(old, force)) != 0, "no reaction")
    for x, y in product(range(-2, 3), repeat=2):
        ox, ny = step(x, y, old_rate, peak)
        check(ox == ro*x and ny == rn*y+shear*x, "old projection and teacher")
        check(ox + 0*ny == ro*x, "closed readout")
        if x or y:
            check(ox**2+ny**2 < x*x+y*y, "energy decrease")
    clean, new = step(0, 1, old_rate, peak)
    check(clean == 0 and clean + old_rate*teacher == F(1, 8), "gradient leak")
    check(clean + new != clean, "open readout leak")
    check(F(sum((1, 0)), len((1, 0))) != F(sum((1,)), 1), "shared mean leak")

    # The two cosine values are cos(2*pi/3) and cos(pi).
    shared = tuple(peak*(1+c)/2 for c in (F(-1, 2), F(-1)))
    fast, slow = (peak, peak), (old_rate, old_rate)
    check(shared == (F(1, 8), 0), "late cosine")
    for u in (shared[0], old_rate):
        check(determinant(1-u, 1-shared[0], teacher*shared[0]) > 0, "tail guard")
        check(determinant(1-u, 1, 0) == 0, "zero-rate endpoint")
    for numerator in range(1, 129):
        eta = F(numerator, 64)
        z = shear**2/(1-rn**2)
        check((determinant(1-a*eta, rn, shear) > 0) == ((1-a*eta)**2 < 1-z),
              "rate interval")

    def run(x, y, old_rates, new_rates):
        for u, v in zip(old_rates, new_rates):
            x, y = step(x, y, u, v)
        return x, y

    pc = run(0, 1, shared, shared)[1]
    pd = run(0, 1, slow, fast)[1]
    check((pc, pd, pc/pd) == (F(7, 8), F(1, 4), F(7, 2)), "homogeneous tax")
    tail = run(1, 1, shared, shared)
    fresh = run(1, 1, slow, fast)
    check(tail == (F(7, 8), F(15, 16)), "forced shared")
    check(fresh == (F(9, 16),)*2 and tail[1]/fresh[1] == F(5, 3), "forced birth")
    check(run(1, 1, slow, shared) == (fresh[0], tail[1]), "same old rate")
    check(step(1, 0, old_rate, peak)[1] > step(1, 0, shared[0], shared[0])[1],
          "no unconditional improvement")
    check(run(1, 1, (0,)*8, (peak,)*8) == (1, F(257, 512)), "frozen control")
    for rates in ((F(1, 8),)*12, (F(1, 9), F(1, 30), F(1, 32), F(0))):
        p, lift = F(1), F(1)
        for v in rates:
            p *= 1-v
            lift += v/(2*(1-v))
        k = len(rates)
        check(run(1, 1, rates, rates) == (p, p*lift), "forced closed form")
        check(p >= (1-rates[0])**k > ro**k, "late window bound")
        check(run(1, 1, (old_rate,)*k, (peak,)*k) == (ro**k,)*2, "refresh")

    axes = range(4)
    identity = tuple(axes)
    signs = tuple(product((-1, 1), repeat=4))
    even = tuple(s for s in signs if s[0]*s[1]*s[2]*s[3] == 1)
    group = []
    units = set()
    for p in permutations(axes):
        parity = (-1)**sum(p[i] > p[j] for i in axes for j in range(i+1, 4))
        for s in signs:
            if parity*s[0]*s[1]*s[2]*s[3] != 1:
                continue
            q = tuple(tuple(s[i]*int(p[i] == j) for j in axes) for i in axes)
            group.append(q)
            # Average epsilon_i D_epsilon Q, clearing the denominator.
            for i in axes:
                entries = tuple(sum(t[i]*t[k] for t in even) for k in axes)
                check(entries == tuple(8*int(i == k) for k in axes), "projection")
                units.add((i, p[i]))
    check(len(set(group)) == 192 and len(even) == 8 and len(units) == 16,
          "signed permutation span")
    flip, cycle = (-1, -1, 1, 1), (1, 2, 0, 3)
    check(tuple(flip[i] for i in cycle) != flip, "noncommutation")
    check({i for i, j in units if j == 0} == set(axes), "left orbit escapes")

    def fitted_error(q, heads, rates):
        rows = [[F(0)]*4 for _ in axes]
        for eta in rates:
            for i in heads:
                for j in axes:
                    rows[i][j] += eta*(q[i][j] - rows[i][j])
        return sum((q[i][j] - rows[i][j])**2 for i in axes for j in axes)

    for q in group:
        for m in range(5):
            for schedule, multiplier in ((fast, pd), (shared, pc)):
                err = fitted_error(q, identity[:m], schedule)
                check(err == 4-m+m*multiplier**2, "attainable error and deficit")
                check((err <= F(1, 4)) == (m == 4 and schedule == fast), "mass gate")
        check(fitted_error(q, (0, 1, 2), (F(1),)) == 1, "attainable floor")
    repeated = (0, 1, 2, 2)
    check(4-len(set(repeated)) == 1, "four columns can still miss an axis")
    check(all(fitted_error(q, set(repeated), (F(1),)) == 1 for q in group),
          "repeated-head projection floor")
    # For the duplicate-column diagnostic, split target row 2 evenly.
    for q in group:
        active = [[F(0)]*4 for _ in repeated]
        for rate in fast:
            for j, i in enumerate(repeated):
                for column in axes:
                    target = F(q[i][column], repeated.count(i))
                    active[j][column] += rate * (target - active[j][column])
        residual = sum((q[i][column] - sum(active[j][column] for j, h in
                        enumerate(repeated) if h == i))**2 for i in axes for column in axes)
        check(residual == 1 + 3 * pd**2, "split duplicate control")
    print("T3 PASS | det=17/64  tail/refresh=7/2  forced=5/3  group=192  heads=4")


def check_budget():
    width, vocab, hidden, layers = 256, 4096, 512, 6
    bank = 64 * 4 * 4
    block = 2 * width * (width + hidden + 1)
    old = width * (vocab + 16 + 1) + layers * block + bank
    total = old + bank
    check((old, total) == (3416320, 3417344), "parameter ledger")
    mib = 1 << 20
    train_bytes = (2 + 4 + 4 + 2 * 4) * total
    check(train_bytes == 61512192 and train_bytes + 4 * bank < 128 * mib, "weights")
    batch_tokens = 4 * 512
    check(batch_tokens * width * 4 * (128 * layers + 256) == 2048 * mib,
          "activation allowance")
    check(batch_tokens * vocab * 4 * 8 == 256 * mib, "logit allowance")
    pages = 2 * 4 * (65536 // 4) * 80
    logs = 4 * 512 * 20
    check(pages == 10 * mib and logs == 40960 and pages + logs < 128 * mib,
          "table and undo bytes")
    plan = 128 + 2048 + 256 + 128 + 512 + 1536
    check(plan == 4608 < 6 * 1024 <= plan + 1536, "strict budget")
    print("Plan    parameters=3417344  device allowance=4608 MiB  NO_FORCED_LINK")


if __name__ == "__main__":
    check_probabilities()
    check_graph()
    check_medium()
    check_birth()
    check_budget()
