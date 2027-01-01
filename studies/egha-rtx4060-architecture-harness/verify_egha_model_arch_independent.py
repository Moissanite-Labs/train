"""Independent rational and bit-level checks. Run directly with isolated Python."""
from fractions import Fraction as Q
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path


def check(ok, label):
    if not ok:
        raise ArithmeticError(label)


def references():
    """Only prose is eligible for provenance checks. No executable dependencies."""
    base = Path(__file__).resolve().parent / "refs"
    pins = {
        "egha_theory/EGHA_POST_TRANSFORMER_THEORY.md":
            "0a4491b52167d5b7d9ca9467885458974c16f314209cc30e2a75b9676a39dfc6",
        "stein_depth_deconv/HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md":
            "b8952305bd1d7ed3d1554b85cc9e9581c9bc488c2d9f5a714238d58f26448993",
        "gpu_kernel_blueprint/HYBRID_INFERENCE_KERNEL_SPEC.md":
            "78b9987b38db5c4a059466e8a79e4e6029ed034d830b4e3bce4c19e6cd01e591",
    }
    for name, digest in pins.items():
        candidate = base / name
        if candidate.is_file():
            check(sha256(candidate.read_bytes()).hexdigest() == digest, name)


# Build basis codewords and locate errors by re-encoding the received data.
# Positions 10..638 enumerate increasing nonpowers. Each basis has even weight.
DATA = (1 << 629) - 1
ROW = (1 << 128) - 1
LABELS = [k for k in range(3, 640) if k.bit_count() > 1]
BASIS = [(1 << j) + k + ((1 - k.bit_count() % 2) << 639)
         for j, k in enumerate(LABELS, 10)]


@lru_cache(maxsize=512)
def protect(message):
    check(0 <= message <= DATA, "payload width")
    word = 0
    while message:
        last = message & -message
        word ^= BASIS[last.bit_length() - 1]
        message -= last
    return word


def error_table():
    table = {}
    for j in range(640):
        delta = (2**j // 1024) & DATA
        residual = 2**j ^ protect(delta)
        check(residual and residual not in table, "ambiguous single")
        table[residual] = delta
    return table


REPAIR = error_table()


def recover(word):
    if not 0 <= word < 1 << 640:
        return None
    raw = (word // 1024) & DATA
    residual = word ^ protect(raw)
    if not residual:
        return raw
    if residual not in REPAIR:
        return None
    return raw ^ REPAIR[residual]


def boundary():
    check(len(BASIS) == 629, "parity coordinates")
    check(LABELS[:4] == [3, 5, 6, 7] and LABELS[-1] == 639, "data order")
    check(protect(1) == (1 << 639) + 1027, "orientation")
    payload = DATA // 3 + 1
    word = protect(payload)
    check(recover(word) == payload, "undamaged")
    flips = [1 << i for i in range(640)]
    for bit in flips:
        check(recover(word ^ bit) == payload, "wrong repair")
    # Linearity makes the all-zero page sufficient for every double.
    pairs = 0
    for a, b in combinations(flips, 2):
        check(recover(a ^ b) is None, "double released")
        pairs += 1
    check(pairs == 204480, "pair count")
    check(recover(1027) == 1 and recover(1 << 640) is None, "limits of correction")
    check(recover(1 | 128 | 512) is None, "absent syndrome")
    print("SEC-DED PASS 640 singles, 204480 doubles, triple miscorrection witnessed")


def exchange(pages, key, value, register=0, inverse=False, noise=0):
    """Fixed-control transfer on a tuple of private pages and one 160-bit register."""
    p, i = divmod(key, 4)
    check(0 <= p < len(pages) and 0 <= key < 2**32, "address")
    check(0 <= value <= ROW and 0 <= register < 2**160, "transfer width")
    data = recover(pages[p] ^ noise)
    if data is None:
        return pages, register, False
    start = 128 * i
    here = (data >> start) & ROW
    take = here ^ (value if inverse else 0)
    place = (register & ROW) ^ (0 if inverse else value)
    updated = protect(data ^ ((here ^ place) << start))
    saved = (((register >> 128) ^ key) << 128) | take
    return pages[:p] + (updated,) + pages[p + 1:], saved, True


def lookup(pages, key):
    p, i = divmod(key, 4)
    data = recover(pages[p])
    check(data is not None, "release veto")
    return (data >> (128 * i)) & ROW


def rollback():
    # Include a legitimate all-zero log, aliases, full-width writes and metadata.
    meta = (2**116 + 17) << 512
    initial = (protect(meta), protect(DATA))
    commands = ((0, 1), (0, ROW), (3, 0), (4, 7), (7, 1 << 127))
    count = 0
    for stream in product(commands, repeat=4):
        history = [initial]
        rows = [0] * 4 + [ROW] * 4
        stack = []
        for k, y in stream:
            before = history[-1]
            check(exchange(before, k, y, noise=3) == (before, 0, False), "veto leaked")
            after, record, ok = exchange(before, k, y, noise=1 << (k * 83))
            check(ok and record == (k << 128) + rows[k], "wrong witness")
            rows[k] = y
            check([lookup(after, j) for j in range(8)] == rows, "row drift")
            check(recover(after[0]) >> 512 == meta >> 512, "metadata clobbered")
            history.append(after)
            stack.append(record)
        while stack:
            record = stack.pop()
            address = record >> 128
            current = history.pop()
            prior, reg, ok = exchange(current, address, lookup(current, address),
                                      record, inverse=True)
            check(ok and prior == history[-1] and reg == 0, "undo changed image")
        count += 1
    dirty, _, ok = exchange(initial, 0, 1, register=1)
    check(ok and lookup(dirty, 0) == 0, "dirty scratch escaped negative control")
    first, older, _ = exchange(initial, 0, 1)
    second, newer, _ = exchange(first, 0, 2)
    wrong, _, _ = exchange(second, 0, 2, older, inverse=True)
    wrong, _, _ = exchange(wrong, 0, 0, newer, inverse=True)
    check(older == 0 and wrong != initial, "FIFO must fail")
    check(count == 625, "rollback coverage")
    print("Graph PASS 625 histories, 2500 reversals, clean scratch and veto")


def square_multiplier(full, suffix):
    """Find an exact root by integer bisection after clearing denominators."""
    if full <= 0 or suffix <= 0:
        return None
    ratio = Q(full, suffix)
    target = ratio.numerator * ratio.denominator
    lo, hi = 0, target + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid * mid <= target:
            lo = mid
        else:
            hi = mid
    return Q(lo, ratio.denominator) if lo * lo == target else None


def energy(values):
    return sum((x * x for x in values), Q(0))


def minors(u, v, beta=Q(1, 2)):
    """Compute both leading minors from columns of the actual two-state update."""
    curvature = Q(13, 20) + Q(7, 20)
    col = ((1 - curvature * u, beta * v), (0, 1 - v))
    a = 1 - energy(col[0])
    b = -sum(x * y for x, y in zip(*col))
    d = 1 - energy(col[1])
    return a, a * d - b * b


def e1():
    # The three phase cosines come from x_0=1, x_1=1/2, x_{i+2}=x_{i+1}-x_i.
    cos = [Q(1), Q(1, 2)]
    cos.append(cos[-1] - cos[-2])
    hold = [(x + 1) / 2 for x, length in zip(cos, (144, 80, 48))
            for _ in range(length)]
    line = [1 - Q(i, 13) for i in range(13)]
    for values, cut, total, tail, rate in (
        (line, 7, Q(63, 13), Q(7, 13), 3),
        (hold, 224, Q(192), Q(3), 8),
    ):
        check((energy(values), energy(values[cut:])) == (total, tail), "moments")
        check(square_multiplier(total, tail) == rate, "exact ratio")
        old = [x / 512 for x in values]
        new = [x * rate for x in old[cut:]]
        check(energy(old) == energy(new), "unit-gradient exposure")
        check(energy(old) != energy(new[1:]), "shifted birth")
        check(energy(old) != energy(x * rate for x in new), "squared multiplier")
        first_ratio = sum(old) / sum(old[cut:])
        check(first_ratio == (Q(13, 3) if rate == 3 else 18) and first_ratio != rate,
              "mass confused with energy")
        check(Q(1, 8) + sum(new) <= Q(5, 16) < Q(3, 8), "per-coordinate cap")
        check(energy(old) != energy(min(x, Q(1, 512)) for x in new), "peak clip")
        check(all(abs(1 - Q(33, 20)*u) < 1 for u in old[:cut]), "old-only step")
        for u, v in zip(old[cut:], new):
            check(min(minors(u, v)) > 0, "Sylvester")
            loss = 1 - (1 - u)**2
            cap = 2 * loss / (loss + Q(1, 4))
            check(v < cap and minors(u, cap)[1] == 0, "strict contact")
            check(minors(u, cap + Q(1, 2**20))[1] < 0, "over ceiling")
        print(f"E1 PASS n={len(old)} birth={cut} ratio={rate} energy={energy(new)}")
    # Compare the exact antiderivative of (1-t/13)^2 to the sampled measure.
    def primitive(t):
        return t - Q(t*t, 13) + Q(t**3, 507)

    continuous = primitive(13) / (primitive(13) - primitive(7))
    check(continuous == Q(13, 6)**3 and continuous != 9, "integral substitution")
    check(square_multiplier(30, 5) is None, "irrational ratio")
    check(square_multiplier(26, 1) is None, "uniform cosine mutation")
    # Last-step birth with a rational energy root but no admissible rate.
    ratio = square_multiplier(energy(range(1, 25)), 1)
    late = Q(1, 24*512)
    check(ratio == 70 and 0 < ratio*late < 2 and minors(late, ratio*late)[1] < 0,
          "energy alone is insufficient")
    for bessel in (Q(1, 8), Q(1), Q(4), Q(17, 3)):
        rho = min(Q(1), Q(7, 20) / bessel)
        check(rho*bessel == min(bessel, Q(7, 20)), "elastic stiffness")
    check(1 - Q(4, 5)**2 > 0 > 1 - Q(13, 20)**2 - Q(4, 5)**2,
          "unmelted quadratic with identical shear")
    check(square_multiplier(1, 0) is None and minors(0, 0) == (0, 0), "zero tail")
    check(minors(Q(1, 2048), Q(1, 128))[1] < 0, "stable diagonals, unsafe shear")
    # A positive single-head margin can disappear for repeated shared input.
    u, v = Q(1, 4), Q(1, 2)
    check(minors(u, v)[1] == Q(17, 64), "melt calibration")
    first, det = minors(u, v, 1)
    check(first > 0 and det > 0 and det - v*v < 0, "joint head budget")


def slope(f, x):
    # Exact coefficient extraction for polynomials of degree at most two.
    h = Q(1, 16)
    return (f(x + h) - f(x - h)) / (2 * h)


def birth():
    initial, anchor = Q(1, 8), Q(3, 8)

    def auxiliary(w, teacher):
        return (w - Q(1, 4) - (teacher - anchor) / 2)**2 / 2

    gradient = slope(lambda w: auxiliary(w, anchor), initial)
    check(gradient == -Q(1, 8), "incoming direction")
    check(slope(lambda x: auxiliary(initial, x), anchor) == Q(1, 16), "teacher leak")
    check(slope(lambda w: auxiliary(initial, anchor), initial) == 0, "detached learner")
    check(slope(lambda w: auxiliary(w, anchor), Q(1, 4)) == 0, "already at target")
    for eta in (Q(9, 3328), Q(1, 256)):
        updated = initial - eta * gradient
        check(updated != initial and auxiliary(updated, anchor) < auxiliary(initial, anchor),
              "first incoming descent")

    # Independent state traces use a rational linear block and a closed public output.
    def trace(weight, outgoing, latch):
        old, new = Q(1), Q(0)
        outputs = []
        for drive in (1, 0, -1, 0, 1, -1):
            old, new = (Q(3, 4)*old + outgoing*new + drive,
                        weight*old + Q(1, 2)*new)
            outputs.append(old + latch*new)
        return outputs

    reference = []
    value = Q(1)
    for event in (1, 0, -1, 0, 1, -1):
        value = value - value / 4 + event
        reference.append(value)
    check(trace(initial, 0, 0) == reference, "nonzero shock")
    check(trace(initial, 1, 0)[1] != reference[1], "outgoing edge invisible")
    check(trace(initial, 0, 1)[0] != reference[0], "latch bypass")
    task = lambda w: energy(trace(w, 0, 0))
    check(task(initial) - energy(reference) == 0, "public loss jump")
    check(slope(task, initial) == 0, "closed loss differentiated")
    check(slope(lambda w: task(w) + auxiliary(w, anchor), initial) == gradient,
          "incoming path missing")
    print("Birth PASS public shock=0 main derivative=0 auxiliary derivative=-1/8")


# Columns are L, packed graph bytes, all hybrid pools, dense K/V, dense with weights.
TABLE = (
    (8192,    696336, 4832534544,   402653184,   421666816),
    (16384,  1351696, 4833189904,   805306368,   824320000),
    (32768,  2662416, 4834500624,  1610612736,  1629626368),
    (65536,  5283856, 4837122064,  3221225472,  3240239104),
    (131072,10526736, 4842364944,  6442450944,  6461464576),
    (262144,21012496, 4852850704, 12884901888, 12903915520),
)


def e2():
    mib = 1 << 20
    budget, device = 6656*mib, 8192*mib
    # Tally parameters by tensor dimension, including every preallocated head.
    block = (256*8, 8*256, 256)
    readout = (256, 16*256)
    base = (256*256,) + block*12 + readout
    grown = base + readout
    check((sum(base), sum(grown)) == (122112, 126464), "tied counts")
    components = (4*sum(grown),) * 4
    check(sum(components) == 2023424 < 128*mib, "FP32 weights, grads, Adam")
    other = (128 + 2048 + 256 + 128 + 512 + 1536) * mib
    check(other == 4831838208, "pool accounting")
    # Count dense projection matrices and the FFN pair, with untied output.
    size = 256
    per_layer = 4*size*size + 2*size*(4*size)
    dense = 2*(size*256 + per_layer*12 + size*16)
    per_token = 4*12*2*size*2
    check((dense, per_token) == (19013632, 49152), "dense payload")
    seen = []
    for length in range(8192, 262145):
        full, extra = divmod(length, 4)
        pages = full + int(extra != 0)
        graph = (640*pages + 160*512 + 32) * 4 // 8
        kv = length*per_token
        total = other + graph
        check(total <= budget, "budget failure")
        check((kv > device) == (length >= 174763), "cache crossing")
        check((kv+dense > device) == (length >= 174376), "dense crossing")
        check((kv+dense > budget) == (length >= 141608), "target crossing")
        if length.bit_count() == 1:
            seen.append((length, graph, total, kv, kv+dense))
    check(tuple(seen) == TABLE, "table discrepancy")
    check(total + 2048*mib > budget, "undercharged activation mutation")
    check(kv // 2 < device < kv, "missing value cache mutation")
    check((8193 // 4) * 4 < 8193, "partial page mutation")
    print(f"E2 PASS 253953 lengths, 6 table rows, max={total}, headroom={budget-total}")


def recall():
    # Enumerate all 2-bit transcripts and all two-message deterministic codes.
    # For private decoder coins the average success on a size-m fiber is <=1/m.
    words = range(4)
    codes = list(product(range(2), repeat=4))
    best_success = max(Q(1, max(c.count(0), c.count(1))) for c in codes)
    check(best_success == Q(1, 2), "largest fiber")
    for c in codes:
        i, j = next((x, y) for x, y in combinations(words, 2) if c[x] == c[y])
        key = ((i ^ j) & -(i ^ j)).bit_length() - 1
        check((i >> key) % 2 != (j >> key) % 2, "colliding edge")
    # Check deterministic single-key and full-lap retrieval on the full 4-row cycle.
    for labels in range(16):
        pages = (protect(0),)
        for i in range(4):
            y = (i+1) % 4 + (((labels >> i) & 1) << 32)
            pages, _, ok = exchange(pages, i, y)
            check(ok, "load failed")
        cursor, result = 0, 0
        for i in range(4):
            row = lookup(pages, cursor)
            cursor = row & (2**32 - 1)
            result |= (row >> 32) << i
        check((cursor, result) == (0, labels), "lap drift")
    print("Recall PASS exhaustive collision and cycle controls")


def dynamics():
    # Sum the two Stein series using powers of a triangular 2 by 2 majorant.
    # Its lower entry in power j is h*(a**j-d**j).
    a, d, shear, radius = Q(33, 64), Q(1, 2), Q(3, 8), Q(15, 16)
    h = shear / (a - d)
    minor = radius**2 - a*a - shear**2
    det = minor * (radius**2 - d*d) - (shear*d)**2
    check((minor, det) == (Q(1935, 4096), Q(274671, 1048576)), "depth defect")
    for q in (Q(1, 4), Q(1, 2), Q(63, 64)):
        aa, dd, ad = [1 / (1 - q*z) for z in (a*a, d*d, a*d)]
        zz = h*h*(aa - 2*ad + dd)
        for x, y, z in ((aa+zz, h*(ad-dd), dd), (aa, h*(aa-ad), dd+zz)):
            check(x > 0 and x*z > y*y, "Stein metric")
            c = 1 / (1-q)
            check(c > x and (c-x)*(c-z) > y*y, "discount cap")
    check(radius**2 - a*a - 1 < 0, "unstable shear with stable spectrum")

    # A planar Cayley rotation by a rational tangent half-angle, then ridge readout.
    def event(gain, ticks):
        x, y = Q(2), Q(-1)
        m, n = Q(0), Q(0)
        for _ in range(ticks):
            m, n = m/2 + gain*x, n/2 - gain*y
            x, y = (3*x-4*y+10)/10, (4*x+3*y-5)/10
        s, t = x+3*y+Q(1, 7), y-Q(1, 5)
        u, v = (s-t)/9, (2*s+t)/9
        check((3*u+3*v, 3*u+12*v) == (s, 3*s+t), "ridge normal equations")
        return ((x+u)/2, (y+v)/2), (m, n)

    for ticks in range(1, 7):
        public, private = event(Q(1, 8), ticks)
        check(public == event(Q(0), ticks)[0] and energy(private) > 0, "projection")
        check(energy(public) != energy([x+y for x, y in zip(public, private)]),
              "leaking readout")
    print("Depth PASS closed-form Stein sums, joint defect, projected ticks and ridge")


if __name__ == "__main__":
    references()
    e1()
    birth()
    dynamics()
    boundary()
    rollback()
    e2()
    recall()
    print("Independent checks PASS | GPU training and task quality NO_FORCED_LINK")
