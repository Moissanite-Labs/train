"""Deterministic architecture regressions. No external data or tensor packages needed."""
import ast
from fractions import Fraction as Q
import hashlib
import importlib.util
from itertools import product
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.joinpath("egha_hybrid_model.py")


def check(ok, hint):
    if not ok:
        raise ArithmeticError(hint)


def rejects(operation, *args, **kwargs):
    try:
        operation(*args, **kwargs)
    except (ValueError, RuntimeError):
        return
    raise ArithmeticError("mutation escaped rejection")


def load_reference():
    for path in (Path(__file__), SOURCE):
        tree = ast.parse(path.read_bytes())
        for entry in ast.walk(tree):
            check(not isinstance(entry, ast.Assert), "optimizer-sensitive check")
        for entry in tree.body:
            if path == SOURCE and isinstance(entry, ast.FunctionDef) and entry.name == "torch_types":
                break
            for node in ast.walk(entry):
                check(not isinstance(node, ast.Div), "true division in exact section")
                if isinstance(node, ast.Constant):
                    check(type(node.value) in (int, str, bytes, type(None), bool), "literal")
                if isinstance(node, ast.Name):
                    check(node.id not in ("float", "complex"), "unsafe numeric conversion")
    spec = importlib.util.spec_from_file_location("architecture", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


m = load_reference()


def optional_sources():
    # Detached releases do not need the reference links.
    for name, expected in (
        ("egha_theory/EGHA_POST_TRANSFORMER_THEORY.md",
         "0a4491b52167d5b7d9ca9467885458974c16f314209cc30e2a75b9676a39dfc6"),
        ("stein_depth_deconv/HYBRID_INFERENCE_DEPTH_DECONV_THEOREMS.md",
         "b8952305bd1d7ed3d1554b85cc9e9581c9bc488c2d9f5a714238d58f26448993"),
        ("gpu_kernel_blueprint/HYBRID_INFERENCE_KERNEL_SPEC.md",
         "78b9987b38db5c4a059466e8a79e4e6029ed034d830b4e3bce4c19e6cd01e591"),
    ):
        path = ROOT.joinpath("refs", name)
        if path.is_file():
            check(hashlib.sha256(path.read_bytes()).hexdigest() == expected, "reference changed")


def energy():
    scheduler = m.DifferentialLRBirthScheduler
    for schedule, samples, start, ratio in (
        (scheduler.linear(), [Q(13-i, 13) for i in range(13)], 7, 3),
        (scheduler.cosine(), [1]*144 + [Q(3, 4)]*80 + [Q(1, 4)]*48, 224, 8),
    ):
        check((schedule.steps, schedule.birth) == (len(samples), start), "discrete grid")
        before = after = shared = 0
        for j, c in enumerate(samples):
            u, v = schedule.rates(j)
            check(u == Q(c, 512) and v == (u*ratio if j >= start else 0), "phase")
            # Realize both disjoint normalized gradients, including a changing sign.
            before += (Q(3, 5)*u)**2 + ((-1)**j*Q(4, 5)*u)**2
            after += (Q(5, 13)*v)**2 + (Q(12, 13)*v)**2
            shared += schedule.rates(j, False)[1]**2
            if j >= start:
                a, d, s = 1-u, 1-v, Q(v, 2)
                p, z, cross = 1-a*a-s*s, 1-d*d, -s*d
                check(p > 0 and p*z-cross**2 == m.joint_margin(u, v) > 0, "joint minor")
                c0 = u*(2-u)
                bound = Q(2*c0, c0+Q(1, 4))
                check(v < bound and m.joint_margin(u, bound) == 0 and
                      m.joint_margin(u, bound+Q(1, 2**30)) < 0, "strict ceiling")
        check(before == after == ratio**2*shared == schedule.budget, "energy integrals")
        for bad in (1, ratio**2, ratio + Q(1, 1024), ratio - Q(1, 1024),
                    Q(sum(samples), sum(samples[start:]))):
            check(bad**2 * shared != before, "bad ratio")
        check(sum(min(m.PEAK, v)**2 for v in schedule.new) < before,
              "clipped overclaim")
    # A non-unit profile that still has a rational solution, plus an endpoint hold.
    w = scheduler((1, 1, 0), 1, old_power=(3, 1, 0), new_power=(1, 0))
    check(w.ratio == 2 and w.rates(2) == (0, 0), "weighted parity")
    check(Q(13**3, 6**3) != 9 and Q(91, 169) == Q(7, 13), "continuous substitution")
    for args in (((1, 0), 1), ((1, Q(3, 4), Q(1, 4)), 2), ((1, Q(1, 2)), 1),
                 ((1, Q(1, 2)), -1), ((1, -1), 1)):
        rejects(scheduler, *args)
    rejects(scheduler.linear, 24, 23)  # R=70 passes both diagonal tests and fails the joint one.
    rejects(scheduler.cosine, 16, 1)
    check(m.joint_margin(Q(1, 2048), Q(1, 128)) < 0, "late shear")
    check(m.melt(1) == Q(7, 20) and m.melt(4) == Q(7, 80) and
          m.melt(Q(1, 8)) == 1, "Bessel rescaling")
    rejects(m.melt, 0)
    # The melt can make the difference even when the isolated rate is legal.
    check(m.joint_margin(1, 1) > 0 and m.joint_margin(1, 1, rho=1, beta=1) < 0,
          "driven instability")
    check(m.joint_margin(1, 1, rho=m.RHO, beta=Q(4, 5)) > 0 >
          m.joint_margin(1, 1, rho=1, beta=Q(4, 5)), "matched melt")
    print("E1 PASS  linear 3  held cosine 8  normalized sums and joint ceilings")


def capacity():
    expected = (
        (8192, 696336, 4832534544, 421666816),
        (16384, 1351696, 4833189904, 824320000),
        (32768, 2662416, 4834500624, 1629626368),
        (65536, 5283856, 4837122064, 3240239104),
        (131072, 10526736, 4842364944, 6461464576),
        (262144, 21012496, 4852850704, 12903915520),
    )
    for length, packed, plan, floor in expected:
        result = m.memory_ledger(length)
        check(result == dict(old=122112, live=126464, graph=packed, plan=plan, kv=49152*length,
                             dense_floor=floor), "capacity row")
        check(plan < 13*2**29 and floor == 19013632+length*49152, "envelope")
    for length in (8193, 8194, 8195, 8196, 174375, 174376, 174762, 174763, 262143):
        result = m.memory_ledger(length)
        check(result["graph"] == 4*(80*(1+(length-1)//4)+10244), "partial last page")
        check((result["kv"] > 2**33) == (length >= 174763), "cache wall")
        check((result["dense_floor"] > 2**33) == (length >= 174376), "weight wall")
    check(24576*262144 + 19013632 < 2**33, "dropped V false admission")
    for length in (8191, 262145):
        rejects(m.memory_ledger, length)
    # Undersized deterministic cut. Two prefixes with different erased first bits.
    for suffix in product(range(2), repeat=4):
        prefixes = ((0,)+suffix, (1,)+suffix)
        check(prefixes[0][1:] == prefixes[1][1:] and prefixes[0][0] != prefixes[1][0],
              "indistinguishable suffix")
        check(all(max(abs(bits[0]-answer) for bits in prefixes) == 1 for answer in (0, 1)),
              "deterministic minimax error")
    print("E2 PASS  max plan 4852850704 B  dense crossing 174376  cache crossing 174763")


def graph():
    g = m.ReversibleGraphCartridge(5, 3)
    app = (1 << 116) + 7
    g.pages[:80] = m.ecc_encode(app << 512).to_bytes(80, "little")
    snapshot = lambda: (bytes(g.pages), bytes(g.undo), g.depth)
    orig = snapshot()
    g.write(0, 0)
    check(g.depth == 1 and not any(g.undo), "all-zero record")
    g.rollback()
    check(snapshot() == orig, "zero record reversal")
    trace = []
    for key, value, nxt in ((4, 2**96-1, 3), (0, 9, 4), (4, 3, 1)):
        trace.append(snapshot())
        previous = g.read(key)
        g.write(key, value, nxt, fault=1 << 13)
        word = int.from_bytes(g.undo[20*(g.depth-1):20*g.depth], "little")
        check(word == (key << 128) | previous, "address or prior row")
        check(g.lookup(key) == value and g.hop(key) == nxt, "typed relation")
        check(g.read(key, answer=g.read(key, answer=37)) == 37, "answer inversion")
        check(m.ecc_decode(int.from_bytes(g.pages[:80], "little"))[0] >> 512 == app,
              "protected application bits")
    full = snapshot()
    rejects(g.write, 2, 1)
    rejects(g.rollback, fault=5)
    rejects(g.read, -1)
    check(snapshot() == full, "non-atomic failed operation")
    for old in reversed(trace):
        g.rollback()
        check(snapshot() == old, "repeated-key undo")
    rejects(g.rollback)
    rejects(g.write, 4, 0, 5)
    rejects(g.write, 1, 2**96)
    rejects(g.write, 1, 9, fault=3)
    check(snapshot() == orig, "vetoed write")
    g.undo[0] = 1
    rejects(g.write, 1, 1)
    rejects(m.ecc_decode, 1 << 640)
    rejects(m.ecc_decode, (1 << 9) | (1 << 8) | (1 << 639))
    print("GRAPH PASS  160-bit LIFO  640 singles  204480 pairs  triple limit")


def stack():
    # Check Woodbury against a dense inverse at rank two with overlapping columns.
    u, v = ((1, 0), (0, 1), (0, 0), (1, 1)), ((0, 1), (2, 0), (1, 0), (0, -1))
    a = m.multiply(u, m.transpose(v))
    skew = m.add(a, m.transpose(a), -1)
    eye = m.identity(4)
    rotor = m.exact_cayley(u, v)
    check(m.multiply(m.add(eye, skew), rotor) == m.add(eye, skew, -1) and
          m.gram(rotor) == eye and rotor != eye, "orientation or normalization")
    for q in (Q(1, 3), Q(1, 2), Q(99, 100)):
        report = m.depth_guard(discount=q)
        check(report["forward"] != report["backward"] and report["minor"] == Q(1935, 4096)
              and report["determinant"] == Q(274671, 1048576), "defect")
    rejects(m.depth_guard, 1)
    rejects(m.depth_guard, discount=1)
    rejects(m.exact_block, (1, 1), m.identity(2), 1, (1, 0))
    # Exact coupled event replay, with graph response delayed until the next event.
    def run(theta, opened, ticks):
        def transition(s, token, previous):
            if token == -1:
                raise RuntimeError("failed proposal")
            inputs = (s, (token, 1, -1, 0), m.row_feature(previous)[:4],
                      ((rotor, (0,)*4),)*12, ticks, (2, 0, -2, 0), (1,)*4, eye)
            state, y, h = m.exact_event(*inputs, theta, eye, opened)
            if theta is not None:
                check(m.dot(h, h) > 0, "dormant")
            return state, y
        stream = m.HybridStream(m.ReversibleGraphCartridge(5), transition, (0,)*4)
        def image():
            return (stream.state, stream.prior, stream.clock, bytes(stream.table.pages),
                    bytes(stream.table.undo), stream.table.depth)
        trace = [stream.advance(1, 0, replacement=(3, 4)), stream.advance(0, 0, fault=1)]
        prior = image()
        rejects(stream.advance, 0, 0, replacement=(0, 1), veto=True)
        rejects(stream.advance, -1, 0, replacement=(0, 1))
        rejects(stream.advance, 1, 0, fault=3)
        check(image() == prior, "veto leaked a graph, clock or neural transition")
        trace.append(stream.advance(2))
        check(trace[1][0] == 3 << 32 | 4 and stream.clock == 3, "exact port")
        return trace, image()
    for k in (1, 2, 3):
        base = run(None, False, k)
        closed = run((Q(1, 8),)*4, False, k)
        opened = run((Q(1, 8),)*4, True, k)
        check(base == closed and opened[0] != base[0] and opened[1] == base[1], "projection")
        loss = lambda result: sum((z-2)**2 for _, vector in result[0] for z in vector)
        check(abs(loss(closed)-loss(base)) == 0 and loss(opened) != loss(base), "zero shock")
    # At tick two a reverse edge returns a live one-way input to the protected lane.
    eps = Q(1, 2**40)
    def old_after_two(leak):
        x, h = 1, 0
        for _ in range(2):
            x, h = Q(x+1, 2)+leak*h, Q(h, 2)+Q(x, 8)
        return x
    check(old_after_two(eps)-old_after_two(0) == Q(eps, 8), "outgoing leak")
    aux = lambda t, x: Q((t-Q(1, 4)-Q(x, 2))**2, 2)
    diff = lambda f, x: Q(f(x+eps)-f(x-eps), 2*eps)
    check(diff(lambda t: aux(t, 0), Q(1, 8)) == -Q(1, 8) and
          diff(lambda t: aux(t, 0), Q(1, 4)) == 0, "wake and dead control")
    check(diff(lambda x: aux(Q(1, 8), x), 0) == Q(1, 16), "teacher leak")
    print("STACK PASS  Woodbury  both Stein forms  K=1,2,3  shock=0  incoming=-1/8")


def observer_and_controls():
    h, d = m.MEDIUM, m.READER
    check(m.multiply(m.add(m.gram(h), m.identity(2), 2), d) == m.transpose(h), "ridge")
    errors = [0, 0, 0]
    for a, b, c, e, f, g in product((-1, 1), repeat=6):
        raw = (a+3*b+c+e, b+f+g)
        for j, (x, y) in enumerate((raw, m.apply(d, raw), (0, 0))):
            errors[j] += (x-a)**2 + (y-b)**2
    check([Q(z, 64) for z in errors] == [13, Q(10, 9), 2], "paired observer risks")
    for step in (0, 144, 224, 271):
        clean = m.episode(1, step)
        null = m.episode(1, step, scramble=True)
        check(clean[:2] == null[:2] and clean[2] != null[2], "matched null")
        check(sorted(sum(clean[2], [])) == sorted(sum(null[2], [])), "label counts")
        check(clean != m.episode(1, step, held_out=True), "test isolation")
    rejects(m.episode, 1, 1, True, True)
    sku = "NVIDIA GeForce RTX 4060"
    check(m.supported_device(sku, 8 << 30) and not m.supported_device(sku+" Ti", 8 << 30)
          and not m.supported_device(sku, 16 << 30), "target SKU")
    check("torch" not in sys.modules and "pynvml" not in sys.modules, "device import")
    print("OBSERVER PASS  paired risks 13,10/9,2  matched nulls and optional imports")


if __name__ == "__main__":
    optional_sources()
    check(m.cpu_verify()["status"] == "PASS", "entry gate")
    energy()
    capacity()
    graph()
    stack()
    observer_and_controls()
    print("PASS  exact architecture  NO_FORCED_LINK")
