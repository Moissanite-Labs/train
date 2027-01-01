"""Equilibrium and graph reference. Device libraries load only on explicit request."""

import argparse
from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import isqrt
import os
from pathlib import Path
import random
import sys
import time


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def rational(x):
    require(type(x) in (int, Q), "expected exact coefficient")
    return Q(x)


WIDTH, RANK, LAYERS, BATCH, CLASSES, HEADS = 256, 8, 12, 4, 16, 4
MIB = 1 << 20


def melt(frame_bound):
    """Limit the elastic stiffness contribution to at most 7/20."""
    c = rational(frame_bound)
    require(c > 0, "positive Bessel bound")
    return min(Q(1), Q(7, 20*c))


RHO = melt(1)
INCOMING_CAP = Q(3, 8)
PEAK = Q(1, 512)



class GraphFault(ValueError):
    """A failed graph transaction releases no answer or state change."""


def _unsigned(x, bits):
    if type(x) is not int or not 0 <= x < 1 << bits:
        raise GraphFault("noncanonical unsigned field")
    return x


# Check bits, systematic data, then overall parity. All wire bytes are little endian.
_ECC_COLUMNS = (tuple(1 << j for j in range(10)) +
                tuple(j for j in range(1, 640) if j & (j - 1)) + (0,))
_ECC_INDEX = tuple(_ECC_COLUMNS.index(j) for j in range(640))
_ECC_MASKS = tuple(sum(1 << i for i, c in enumerate(_ECC_COLUMNS) if c >> j & 1)
                   for j in range(10))
_ROW_MASK = (1 << 128) - 1
_PAGE_MASK = (1 << 629) - 1


def _syndrome(word):
    return sum(((word & mask).bit_count() & 1) << j for j, mask in enumerate(_ECC_MASKS))


def ecc_encode(payload):
    word = _unsigned(payload, 629) << 10
    word |= _syndrome(word)
    return word | ((word.bit_count() & 1) << 639)


def ecc_decode(word):
    syndrome = _syndrome(_unsigned(word, 640))
    odd = word.bit_count() & 1
    if syndrome >= 640 or (syndrome and not odd):
        raise GraphFault("SEC-DED veto")
    if odd:
        word ^= 1 << _ECC_INDEX[syndrome]
    return (word >> 10) & _PAGE_MASK, odd


class ReversibleGraphCartridge:
    """Single-owner direct table. Addresses and the local log are trusted.

    Four rows per protected page. A successor occupies bits 0..31, followed
    by 96 value bits. The remaining 117 page bits are preserved. The fault
    argument injects transfer substitutions into a private copy only.
    """

    def __init__(self, slots, depth=512):
        self.slots = _unsigned(slots, 33)
        if not 1 <= slots <= 1 << 32:
            raise GraphFault("bad table size")
        self.capacity = _unsigned(depth, 32)
        self.pages = bytearray(80 * ((slots + 3) // 4))
        self.undo = bytearray(20 * depth)
        self._top = bytes(4)

    @property
    def depth(self):
        return int.from_bytes(self._top, "little")

    def _address(self, key):
        if _unsigned(key, 32) >= self.slots:
            raise GraphFault("unallocated address")

    def _load(self, key, fault):
        self._address(key)
        start = (key // 4) * 80
        wire = int.from_bytes(self.pages[start:start + 80], "little")
        data, _ = ecc_decode(wire ^ _unsigned(fault, 640))
        return start, (key % 4) * 128, data

    def read(self, key, *, fault=0, answer=0):
        """XOR a row into the answer register and uncompute the scratch."""
        _, shift, data = self._load(key, fault)
        scratch = 0
        scratch ^= (data >> shift) & _ROW_MASK
        result = _unsigned(answer, 128) ^ scratch
        scratch ^= (data >> shift) & _ROW_MASK
        if scratch:
            raise GraphFault("dirty scratch")
        return result

    def lookup(self, key, *, fault=0):
        return self.read(key, fault=fault) >> 32

    def hop(self, key, *, fault=0):
        return self.read(key, fault=fault) & ((1 << 32) - 1)

    def _stage(self, key, row, record, reverse, fault):
        # Clearing the canonical checks leaves just the decoded payload.
        start, shift, data = self._load(key, fault)
        if reverse:
            row = (data >> shift) & _ROW_MASK
            data ^= row << shift
        else:
            record ^= key << 128
        # Swap the addressed row with the low 128 bits of the record.
        exchange = ((data >> shift) ^ record) & _ROW_MASK
        record ^= exchange
        data ^= exchange << shift
        if reverse:
            record ^= key << 128
        else:
            data ^= row << shift
        word = ecc_encode(data)
        if ecc_decode(word) != (data, 0):
            raise GraphFault("noncanonical candidate")
        return start, word.to_bytes(80, "little"), record.to_bytes(20, "little")

    def write(self, key, value, successor=0, *, fault=0):
        self._address(successor)
        row = (_unsigned(value, 96) << 32) | successor
        n = self.depth
        if n >= self.capacity or any(self.undo[20*n:20*n+20]):
            raise GraphFault("undo slot full or dirty")
        start, page, record = self._stage(key, row, 0, False, fault)
        top = (n + 1).to_bytes(4, "little")
        self.undo[20*n:20*n+20] = record
        self.pages[start:start + 80] = page
        self._top = top

    def rollback(self, *, fault=0):
        n = self.depth - 1
        if n < 0:
            raise GraphFault("undo underflow")
        record = int.from_bytes(self.undo[20*n:20*n+20], "little")
        start, page, cleared = self._stage(record >> 128, 0, record, True, fault)
        if any(cleared):
            raise GraphFault("dirty inverse")
        top = n.to_bytes(4, "little")
        self.pages[start:start + 80] = page
        self.undo[20*n:20*n+20] = cleared
        self._top = top

    def commit(self):
        """Irreversibly retire all outstanding undo entries in O(depth)."""
        size = self.depth * 20
        self.undo[:size] = bytes(size)
        self._top = bytes(4)



def memory_ledger(length):
    require(type(length) is int and 8192 <= length <= 262144, "context domain")
    graph = BATCH * (80 * ((length + 3) // 4) + 20 * 512 + 4)
    d = WIDTH
    bank = (CLASSES + 1) * d
    old = 256*d + LAYERS*(2*d*RANK + d) + bank
    dense = 256*d + LAYERS*12*d*d + CLASSES*d
    cache = 2*BATCH*LAYERS*d*2*length
    pools = (128, 2048, 256, 128, 512, 1536)
    require(16*(old+bank) <= pools[0]*MIB, "optimizer pool")
    return dict(old=old, live=old+bank, graph=graph,
                plan=sum(pools)*MIB + graph, kv=cache, dense_floor=cache + 2*dense)


def joint_margin(old, new, rho=RHO, beta=Q(1, 2)):
    """Melted scalar quadratic. A zero endpoint is a separate hold."""
    a = Q(13, 20) + rational(rho)
    x, y = a*rational(old), rational(new)
    require(0 < x < 2 and 0 < y < 2, "diagonal rate ceiling")
    return x*(2-x)*y*(2-y) - (rational(beta)*y)**2


class DifferentialLRBirthScheduler:
    """Squared update budget at prescribed gradient powers. Reject infeasible plans."""

    def __init__(self, samples, birth, peak=PEAK, *, old_power=None, new_power=None):
        self.birth = birth
        weights = tuple(map(rational, samples))
        n = len(weights)
        require(type(birth) is int and 0 <= birth < n and rational(peak) > 0, "birth grid")
        require(all(0 <= c <= 1 for c in weights), "invalid schedule")
        self.old = tuple(peak*c for c in weights)
        self.steps = n
        go = (1,)*n if old_power is None else tuple(map(rational, old_power))
        gn = (1,)*(n-birth) if new_power is None else tuple(map(rational, new_power))
        require(len(go) == n and len(gn) == n-birth and min(go+gn) >= 0, "bad powers")
        self.budget = sum(g*u*u for g, u in zip(go, self.old))
        tail = sum(g*u*u for g, u in zip(gn, self.old[birth:]))
        require(self.budget > 0 and tail > 0, "empty budget")
        r2 = Q(self.budget, tail)
        self.ratio = Q(isqrt(r2.numerator), isqrt(r2.denominator))
        require(self.ratio**2 == r2, "no positive rational rate ratio")
        self.new = (Q(0),)*birth + tuple(u*self.ratio for u in self.old[birth:])
        for u in self.old[:birth]:
            require(0 <= (Q(13, 20)+1)*u < 2, "premelt rate")
        margins = [joint_margin(u, v) for u, v in zip(self.old[birth:], self.new[birth:])
                   if u or v]
        self.margin = min(margins)
        require(self.margin > 0, "nonpositive joint defect")

    @classmethod
    def linear(cls, steps=13, birth=7, peak=PEAK):
        require(type(steps) is int and steps > 0, "linear grid")
        return cls((Q(i, steps) for i in range(steps, 0, -1)), birth, peak)

    @classmethod
    def cosine(cls, repeats=16, peak=PEAK):
        # Sample the actual half cosine at phases 0, pi/3, 2pi/3 with unequal dwells.
        require(type(repeats) is int and repeats > 0, "cosine grid")
        c = (Q(1),)*(9*repeats) + (Q(3, 4),)*(5*repeats) + (Q(1, 4),)*(3*repeats)
        return cls(c, 14*repeats, peak)

    def rates(self, step, balanced=True):
        require(type(step) is int and 0 <= step < self.steps, "step range")
        u = self.old[step]
        return u, self.new[step] if balanced or step < self.birth else u

    def expand(self, model, step, probe):
        require(step == self.birth and model.new is None, "birth order")
        model.expand_and_check(probe)


# Rational matrix operations. Column action throughout the reference.
def transpose(m):
    return tuple(zip(*m, strict=True))


def identity(n):
    return tuple(tuple(Q(i == j) for j in range(n)) for i in range(n))


def dot(x, y):
    return sum((a*b for a, b in zip(x, y, strict=True)), Q(0))


def apply(m, x):
    return tuple(dot(row, x) for row in m)


def multiply(m, n):
    return transpose(tuple(apply(m, col) for col in transpose(n)))


def add(a, b, scale=1):
    return tuple(tuple(x+scale*y for x, y in zip(s, t, strict=True))
                 for s, t in zip(a, b, strict=True))


def solve(a, b):
    rows = [list(map(rational, x+y)) for x, y in zip(a, b, strict=True)]
    n = len(a)
    for j in range(n):
        i = next((k for k in range(j, n) if rows[k][j]), None)
        require(i is not None, "singular system")
        rows[i], rows[j] = rows[j], rows[i]
        p = rows[j][j]
        rows[j] = [Q(x, p) for x in rows[j]]
        for k in range(n):
            if k != j:
                c = rows[k][j]
                rows[k] = [x-c*y for x, y in zip(rows[k], rows[j], strict=True)]
    out = tuple(tuple(row[n:]) for row in rows)
    require(multiply(a, out) == b, "solve residual")
    return out


def exact_cayley(u, v):
    left = tuple(a+b for a, b in zip(u, v, strict=True))
    right = transpose(tuple(b+tuple(-x for x in a) for a, b in zip(u, v, strict=True)))
    small = add(identity(len(right)), multiply(right, left))
    return add(identity(len(u)), multiply(left, solve(small, right)), -2)


def gram(x):
    return multiply(transpose(x), x)


def positive2(x):
    return x[0][1] == x[1][0] and x[0][0] > 0 and (
        x[0][0]*x[1][1] > x[0][1]**2)


def stein(m, q):
    # P - q M^T P M = I
    pairs = tuple(product(range(2), repeat=2))
    coeff = tuple(tuple(int((i, j) == (k, l)) - q*m[k][i]*m[l][j]
                        for k, l in pairs) for i, j in pairs)
    flat = solve(coeff, tuple((int(i == j),) for i, j in pairs))
    p = tuple(tuple(flat[2*i+j][0] for j in range(2)) for i in range(2))
    require(p == add(identity(2), multiply(transpose(m), multiply(p, m)), q), "Stein")
    return p


def depth_guard(link=INCOMING_CAP, discount=Q(1, 2)):
    """Norm majorant includes an allowance for solve error on the old block."""
    link, discount = rational(link), rational(discount)
    require(0 <= link and 0 < discount < 1, "guard input")
    t = ((Q(33, 64), Q(0)), (link, Q(1, 2)))
    defect = add(tuple(tuple(Q(15, 16)**2*x for x in row) for row in identity(2)),
                 gram(t), -1)
    require(positive2(defect), "Sylvester guard")
    p, s = (stein(m, discount) for m in (t, transpose(t)))
    for w in (p, s):
        require(positive2(w) and positive2(add(identity(2), w, discount-1)),
                "two-sided Stein cap")
    return dict(minor=defect[0][0], determinant=defect[0][0]*defect[1][1]-defect[0][1]**2,
                forward=p, backward=s)


MEDIUM = ((1, 3), (0, 1))
READER = ((Q(1, 9), Q(-1, 9)), (Q(2, 9), Q(1, 9)))


def exact_block(v, q, ticks, incoming=None, bias=None):
    """Arbitrary even width. Public and private lanes never share a normalization."""
    require(type(ticks) is int and ticks >= 1, "positive settling count")
    require(gram(q) == identity(len(v)), "nonorthogonal adapter")
    bias = (0,)*len(v) if bias is None else bias
    drive = tuple(min(Q(4), max(Q(-4), rational(a)+rational(b)))
                  for a, b in zip(v, bias, strict=True))
    x = drive
    h = (Q(0),)*len(v)
    if incoming is not None:
        require(max(map(abs, incoming)) <= INCOMING_CAP, "incoming cap")
    for _ in range(ticks):
        if incoming is not None:
            h = tuple(Q(z, 2)+rational(c)*a for z, c, a in zip(h, incoming, x, strict=True))
        x = tuple(Q(a+b, 2) for a, b in zip(apply(q, x), drive, strict=True))
    return x, h


def exact_event(previous, embedding, feature, adapters, ticks, noise, gain, output,
                incoming=None, new_output=None, opened=False):
    """One accepted event. The feature comes from an earlier committed read."""
    state = tuple(Q(rational(p)+rational(e)+rational(f), 2)
                  for p, e, f in zip(previous, embedding, feature, strict=True))
    x = state
    for i, (matrix, bias) in enumerate(adapters):
        x, h = exact_block(x, matrix, ticks, incoming if i == len(adapters)-1 else None, bias)
    require(len(x) % 2 == 0 and len(noise) == len(x), "medium pairs")
    rec = []
    for i in range(0, len(x), 2):
        y = apply(MEDIUM, x[i:i+2])
        rec.extend(apply(READER, tuple(y[j]+rational(noise[i+j]) for j in range(2))))
    vec = tuple(Q(a+b, 2)*rational(c) for a, b, c in zip(x, rec, gain, strict=True))
    logits = apply(output, vec)
    if opened:
        require(incoming is not None and new_output is not None, "missing head")
        logits = tuple(a+b for a, b in zip(logits, apply(new_output, h), strict=True))
    return state, logits, h


def row_feature(row):
    # A fixed routing wire for this 16-value curriculum. No learned graph projection.
    if row is None:
        return (0,)*WIDTH
    label = _unsigned(row, 128) >> 32
    require(label < CLASSES, "class outside label task")
    return tuple(int(j % CLASSES == label) for j in range(WIDTH))


class HybridStream:
    """One serial owner. transition(state, token, prior_row) must be side-effect free."""

    def __init__(self, table, transition, initial=None):
        require(table.depth == 0, "unresolved transaction")
        self.table, self.transition = table, transition
        self.state, self.prior = initial, None
        self.clock = 0

    def advance(self, token, key=None, *, replacement=None, fault=0, veto=False):
        # The command is fixed by the caller, independently of the predicted logits.
        require(self.table.depth == 0, "concurrent graph transaction")
        reply = None
        if replacement is not None:
            value, successor = replacement
            self.table.write(key, value, successor, fault=fault)
        elif key is not None:
            reply = self.table.read(key, fault=fault)
        else:
            require(type(fault) is int and fault == 0, "fault without a transfer")
        try:
            following, prediction = self.transition(self.state, token, self.prior)
            if veto:
                raise GraphFault("late veto")
        except BaseException:
            if replacement is not None:
                self.table.rollback()
            raise
        self.table.commit()
        self.state, self.prior = following, reply
        self.clock += 1
        return reply, prediction


def episode(seed, step, held_out=False, scramble=False):
    """Generate four authorized episodes, including commit, veto and a relational hop."""
    require(type(step) is int and 0 <= step < 1000 and not (scramble and held_out),
            "episode controls")
    code = 10000*seed + 1000*int(held_out) + step
    rng = random.Random(code)
    tokens, features, targets = [], [], []
    tables = [ReversibleGraphCartridge(8192) for _ in range(BATCH)]
    # Disjoint key regions prevent reusing training bindings in a test episode.
    base = 4096*int(held_out)
    for table in tables:
        keys = rng.sample(range(base, base+4096), 16)
        labels = [rng.randrange(CLASSES) for _ in keys]
        for i, key in enumerate(keys):
            table.write(key, labels[i], keys[(i+1) % len(keys)])
        table.commit()
        before = bytes(table.pages)
        table.write(keys[0], labels[0] ^ 1, keys[1])
        table.rollback()
        require(before == table.pages and table.depth == 0 and not any(table.undo),
                "episode rollback failed")
        ids, rows, answers = [], [], []
        cursor = keys[-1]
        for i, key in enumerate(keys):
            # The first token carries the operation, the second receives the prior reply.
            op = 1 + rng.randrange(2 if step < 144 and not held_out else 4)
            require(table.hop(cursor) == key, "wrong relationship")
            cursor = key
            row = table.read(key, fault=1 << ((step+i) % 640) if i == 0 else 0)
            require(row == (labels[i] << 32) | keys[(i+1) % 16], "factual drift")
            ids.extend((op, 16))
            rows.extend((row_feature(None), row_feature(row)))
            answers.append(labels[i] ^ op)
        tokens.append(ids)
        features.append(rows)
        targets.append(answers)
    if scramble:
        flat = [x for group in targets for x in group]
        random.Random(1000000+code).shuffle(flat)
        targets = [flat[i:i+16] for i in range(0, len(flat), 16)]
    return tokens, features, targets


def expect_veto(call, *args, **kwargs):
    try:
        call(*args, **kwargs)
    except ValueError:
        return
    raise ArithmeticError("expected rejection")


def cpu_verify():
    """Self-contained release gate. No device packages or reference tree required."""
    for plan, ratio, budget in (
        (DifferentialLRBirthScheduler.linear(), 3, Q(63, 3407872)),
        (DifferentialLRBirthScheduler.cosine(), 8, Q(3, 4096)),
    ):
        require(plan.ratio == ratio and plan.margin > 0, "rate witness")
        require(sum(u*u for u in plan.old) == sum(v*v for v in plan.new) == budget,
                "budget mismatch")
        require(sum(u*u for u in plan.old[plan.birth:])*ratio**2 == budget, "late tax")
    expect_veto(DifferentialLRBirthScheduler.linear, 2, 1)
    expect_veto(DifferentialLRBirthScheduler.linear, 24, 23)
    require(memory_ledger(174375)["dense_floor"] <= 2**33 <
            memory_ledger(174376)["dense_floor"], "cache cutoff")
    require(memory_ledger(262144)["plan"] == 4852850704 < 6656*MIB, "hybrid ledger")
    table = ReversibleGraphCartridge(262144)
    table.write(262143, 1, 0)
    table.commit()
    table.write(262143, 0, 1)
    table.rollback()
    reply = table.read(262143, fault=1 << 639)
    require(reply == 1 << 32 and not any(table.undo), "last slot")
    expect_veto(table.read, 262143, fault=3)
    word = ecc_encode((1 << 628) + (1 << 127) + 3)
    for i in range(640):
        require(ecc_decode(word ^ (1 << i)) == (ecc_decode(word)[0], 1), "single bit")
    for i, j in combinations(range(640), 2):
        expect_veto(ecc_decode, word ^ (1 << i) ^ (1 << j))
    require(ecc_decode(3 | (1 << 10)) == (1, 1), "fault limit")
    q = exact_cayley(((1,), (0,)), ((0,), (Q(1, 2),)))
    require(q == ((Q(3, 5), Q(-4, 5)), (Q(4, 5), Q(3, 5))), "Cayley sign")
    depth_guard()
    expect_veto(depth_guard, 1)
    for ticks in (1, 2, 3):
        args = ((0, 0), (1, -1), row_feature(reply)[:2],
                ((q, (0, 0)),)*LAYERS, ticks, (1, -1), (1, 1), identity(2))
        base = exact_event(*args)
        closed = exact_event(*args, (Q(1, 8),)*2, identity(2))
        opened = exact_event(*args, (Q(1, 8),)*2, identity(2), True)
        require(base[:2] == closed[:2] and closed[1] != opened[1], "birth latch")
        loss = lambda z: sum((x-1)**2 for x in z[1])
        require(abs(loss(closed)-loss(base)) == 0 and dot(closed[2], closed[2]) > 0,
                "zero shock or dead lane")
    h = Q(1, 1024)
    aux = lambda w: Q((w-Q(1, 4))**2, 2)
    derivative = Q(aux(Q(1, 8)+h)-aux(Q(1, 8)-h), 2*h)
    require(derivative == Q(-1, 8), "incoming gradient")
    episode(1, 0)
    return {"energy": ["63/3407872", "3/4096"], "ratios": [3, 8], "shock": 0,
            "auxiliary_gradient": str(derivative), "singles": 640, "doubles": 204480,
            "dense_first_over": 174376, "status": "PASS", "scope": "NO_FORCED_LINK"}


def supported_device(name, total_bytes):
    return (name == "NVIDIA GeForce RTX 4060" and type(total_bytes) is int
            and 7680*MIB <= total_bytes <= 8192*MIB)


def require_host_guard():
    """GPU entry only. Require the heavy pool and a live exclusive parent lock."""
    import fcntl

    env = os.environ
    path = env.get("ALETHEIA_RESOURCE_GUARD_LOCK")
    if (env.get("ALETHEIA_RESOURCE_GUARD_ACTIVE") != "1" or
            env.get("ALETHEIA_POOL_NAME") != "heavy" or not path or
            env.get("CUDA_VISIBLE_DEVICES") != "0"):
        raise RuntimeError("use host_resource_guard.py with GPU idle check and device 0")
    with open(path, "rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise RuntimeError("host guard lock released")


class DeviceMeter:
    """Synchronized checkpoints. NVML observations can miss intersample peaks."""

    def __init__(self, torch):
        self.cuda = torch.cuda
        self.previous_mw = None
        self.twice_pj = 0
        self.process_peak = 0
        self.device_peak = 0

    def _process_bytes(self, handle):
        return next((p.usedGpuMemory for p in
                     self.nv.nvmlDeviceGetComputeRunningProcesses(handle)
                     if p.pid == os.getpid()), None)

    def __enter__(self):
        require_host_guard()
        import pynvml as nv

        self.nv = nv
        nv.nvmlInit()
        try:
            if self.cuda.device_count() != 1:
                raise RuntimeError("require one visible CUDA device")
            self.cuda.synchronize(0)
            # Identify the physical board via this process, even if CUDA reordered it.
            handles = [nv.nvmlDeviceGetHandleByIndex(i)
                       for i in range(nv.nvmlDeviceGetCount())]
            matches = [h for h in handles if self._process_bytes(h)]
            if len(matches) != 1:
                raise RuntimeError("unavailable or ambiguous NVML process accounting")
            self.handle = matches[0]
            total = nv.nvmlDeviceGetMemoryInfo(self.handle).total
            require(supported_device(self.cuda.get_device_name(0), total), "unexpected SKU or VRAM")
            self.sample("start", -1)
            return self
        except BaseException:
            nv.nvmlShutdown()
            raise

    def sample(self, phase, step=-1):
        nv, h = self.nv, self.handle
        self.cuda.synchronize(0)
        process = self._process_bytes(h)
        mem = nv.nvmlDeviceGetMemoryInfo(h)
        device = mem.used
        if mem.free < (1024 << 20) or any(
                proc.pid != os.getpid() for proc in nv.nvmlDeviceGetComputeRunningProcesses(h)):
            raise RuntimeError("free memory or exclusive GPU gate failed")
        temp = nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)
        mw = nv.nvmlDeviceGetPowerUsage(h)
        now = time.monotonic_ns()
        if any(type(x) is not int or x <= 0 for x in (process, device, temp, mw)):
            raise RuntimeError("missing or invalid NVML telemetry")
        if self.previous_mw is None:
            self.start_ns = now
        else:
            self.twice_pj += (mw + self.previous_mw) * (now - self.previous_ns)
        self.previous_ns, self.previous_mw = now, mw
        self.process_peak = max(self.process_peak, process)
        self.device_peak = max(self.device_peak, device)
        allocated = self.cuda.max_memory_allocated(0)
        reserved = self.cuda.max_memory_reserved(0)
        print(json.dumps(dict(phase=phase, step=step, elapsed_ns=now - self.start_ns,
                              power_mW=mw, estimated_pJ=self.twice_pj // 2,
                              temperature_C=temp, allocated_peak_B=allocated,
                              reserved_peak_B=reserved, process_sample_peak_B=self.process_peak,
                              device_sample_peak_B=self.device_peak), sort_keys=True), flush=True)
        if temp >= 85 or max(allocated, reserved, process, device) >= (6144 << 20):
            raise RuntimeError("temperature or memory gate failed")

    def __exit__(self, exc_type, exc, traceback):
        try:
            if exc_type is None:
                self.sample("finish")
        finally:
            self.nv.nvmlShutdown()


# Only the explicitly requested numerical experiment below uses floating tensors.
def torch_types():
    """Lazy construction also supports importing the module on a stdlib-only host."""
    if "CayleyEquilibriumBlock" in globals():
        return globals()["CayleyEquilibriumBlock"], globals()["HybridModel"]
    try:
        import torch
        from torch import nn
        from torch.nn import functional as F
    except ImportError as exc:
        raise RuntimeError("the numerical experiment requires PyTorch") from exc

    class CayleyEquilibriumBlock(nn.Module):
        def __init__(self, width=WIDTH, rank=RANK):
            super().__init__()
            self.u = nn.Parameter(torch.randn(width, rank) * (1 / 64))
            self.v = nn.Parameter(torch.randn(width, rank) * (1 / 64))
            self.bias = nn.Parameter(torch.zeros(width))
            self.certificate = depth_guard()

        def factors(self):
            left = torch.cat((self.u, self.v), dim=1)
            right = torch.cat((self.v, -self.u), dim=1).T
            small = right @ left
            small = small + torch.eye(small.size(0), device=left.device, dtype=left.dtype)
            solved = torch.linalg.solve(small, right)
            with torch.no_grad():
                residual = torch.linalg.vector_norm(small @ solved - right)
                error = 2 * torch.linalg.vector_norm(left) * residual
            return left, solved, error

        def forward(self, v, ticks=1, incoming=None):
            require(type(ticks) is int and ticks > 0, "positive settling count")
            left, solved, error = self.factors()
            drive = (v + self.bias).clamp(-4, 4)
            x = drive
            h = torch.zeros_like(v) if incoming is not None else None
            for _ in range(ticks):
                if h is not None:
                    h = h / 2 + incoming * x.detach()
                rotated = x - 2 * ((x @ solved.T) @ left.T)
                x = (rotated + drive) / 2
            return x, h, error

    class Bank(nn.Module):
        def __init__(self, born=False):
            super().__init__()
            self.gain = nn.Parameter(torch.full((WIDTH,), 1 / 8 if born else 1.0))
            self.weight = nn.Parameter(torch.zeros(CLASSES, WIDTH))
            if not born:
                nn.init.xavier_uniform_(self.weight)

    class HybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(256, WIDTH)
            self.blocks = nn.ModuleList(CayleyEquilibriumBlock() for _ in range(LAYERS))
            self.old = Bank()
            self.new = None
            self.register_buffer("anchor", self.old.gain.detach().clone())

        @classmethod
        def from_state(cls, state):
            model = cls()
            if "new.gain" in state:
                model.new = Bank(True)
            model.load_state_dict(state, strict=True)
            return model

        def stream(self, table, ticks=1, opened=False):
            @torch.no_grad()
            def transition(state, token, prior):
                device = self.old.gain.device
                ids = torch.tensor([[_unsigned(token, 8)]], device=device)
                if prior is not None and prior >> 32 >= CLASSES:
                    prior = None  # Exact reply remains available even outside the feature alphabet.
                features = self.old.gain.new_tensor([[row_feature(prior)]])
                out = self(ids, features, torch.zeros_like(features), ticks, opened, state)
                require(bool(torch.isfinite(out["public"]).all()), "nonfinite prediction")
                return out["state"], out["public"][0, 0]
            return HybridStream(table, transition)

        @torch.no_grad()
        def expand_and_check(self, probe):
            require(self.new is None, "already live")
            previous = self(*probe)
            self.anchor = self.old.gain.detach().clone()
            self.new = Bank(True).to(self.old.gain)
            current = self(*probe)
            for field in ("old", "public", "state"):
                require(torch.equal(previous[field], current[field]), "closed birth shock")
            require(torch.count_nonzero(current["latent"]).item() > 0, "dead incoming path")

        def forward(self, tokens, features, noise, ticks=1, opened=False, state=None):
            # features[b,t] contains only the previously authorized reply or zero.
            seq = self.embed(tokens) + features
            if state is None:
                state = torch.zeros_like(seq[:, 0])
            carry = []
            for vec in seq.unbind(1):
                state = (state + vec) / 2
                carry.append(state)
            x = torch.stack(carry, dim=1)
            errors = []
            for index, block in enumerate(self.blocks):
                theta = self.new.gain if self.new is not None and index == LAYERS-1 else None
                x, h, err = block(x, ticks, theta)
                errors.append(err)
            error = torch.stack(errors).amax()
            require(bool(error <= 1 / 32), "Cayley solve residual")
            if self.new is not None:
                require(bool(self.new.gain.detach().abs().amax() <= float(INCOMING_CAP)),
                        "incoming envelope")
            # Ordered shear and fixed ridge readout, external to the settling loop.
            a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
            raw = torch.stack((a + 3*b, b), dim=-1).flatten(-2) + noise
            p, r = raw.unflatten(-1, (-1, 2)).unbind(-1)
            rec = torch.stack((p-r, 2*p+r), dim=-1).flatten(-2) / 9
            old = F.linear(((x + rec) / 2) * self.old.gain, self.old.weight)
            proposed = None if h is None else old.detach() + F.linear(h, self.new.weight)
            require(not opened or proposed is not None, "cannot open a missing bank")
            return dict(old=old, proposed=proposed, public=proposed if opened else old,
                        state=state, latent=h, solve_error=error,
                        raw_sse=(raw-x).detach().square().sum(),
                        rec_sse=(rec-x).detach().square().sum())

    globals().update(CayleyEquilibriumBlock=CayleyEquilibriumBlock, HybridModel=HybridModel)
    return CayleyEquilibriumBlock, HybridModel


def __getattr__(name):
    if name in ("CayleyEquilibriumBlock", "HybridModel"):
        torch_types()
        return globals()[name]
    raise AttributeError(name)


def emit(**fields):
    print(json.dumps(fields, sort_keys=True, allow_nan=False), flush=True)


def tensor_episode(torch, seed, step, held_out=False, scramble=False):
    tokens, features, answers = episode(seed, step, held_out, scramble)
    gen = torch.Generator(device="cpu").manual_seed(500000 + 10000*seed +
                                                     1000*int(held_out) + step)
    signs = torch.randint(2, (2, BATCH, 32, WIDTH), generator=gen)
    noise = (2*signs.sum(0)-2).to(device="cuda", dtype=torch.float32)
    return ((torch.tensor(tokens, device="cuda"),
             torch.tensor(features, device="cuda", dtype=torch.float32), noise),
            torch.tensor(answers, device="cuda"))


def scores(tensor):
    return tensor[:, 1::2, :].reshape(-1, CLASSES)


def head_step(torch, bank, rate):
    """One joint unit direction per disjoint head, including its synthesis columns."""
    with torch.no_grad():
        g, w = bank.gain, bank.weight
        require(g.grad is not None and w.grad is not None, "missing head gradient")
        before_g, before_w = g.clone(), w.clone()

        def powers(x, y):
            return (x.view(HEADS, -1).square().sum(1) +
                    y.view(CLASSES, HEADS, -1).square().sum((0, 2)))

        norms = powers(g.grad, w.grad).sqrt()
        require(bool((torch.isfinite(norms) & (norms > 0)).all()), "invalid gradient norm")
        scale = -float(rate) / norms
        g.view(HEADS, -1).add_(g.grad.view(HEADS, -1)*scale[:, None])
        w.view(CLASSES, HEADS, -1).add_(w.grad.view(CLASSES, HEADS, -1)*scale[None, :, None])
        return powers(g-before_g, w-before_w)


def evaluate(torch, model, seed, arm, meter):
    with torch.no_grad():
        model.eval()
        results = {}
        for ticks in (1, 2, 3):
            meter.sample("eval_start", ticks)
            start = time.monotonic_ns()
            correct = count = 0
            totals = torch.zeros(4, dtype=torch.float64, device="cuda")
            for step in range(64):
                probe, target = tensor_episode(torch, seed, step, held_out=True)
                out = model(*probe, ticks=ticks, opened=model.new is not None)
                logits = scores(out["public"])
                y = target.flatten()
                correct += int((logits.argmax(-1) == y).sum().item())
                count += y.numel()
                nll = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
                totals[:3] += torch.stack((nll, out["rec_sse"], out["raw_sse"]))
                totals[3] = torch.maximum(totals[3], out["solve_error"])
                if (step+1) % 16 == 0:
                    meter.sample("eval_batch", step)
            elapsed = time.monotonic_ns() - start
            require(count == 4096 and bool(torch.isfinite(totals).all()), "incomplete evaluation")
            nll, rec, raw, err = totals.tolist()
            results[ticks] = (correct, nll, rec, raw)
            emit(phase="held_out", seed=seed, arm=arm, K=ticks, correct=correct,
                 count=count, mean_nll=nll/count, recon_sse=rec, identity_sse=raw,
                 solve_bound=err, elapsed_ns=elapsed, answers_per_second=count*10**9/elapsed)
        return results


def one_arm(torch, model_type, meter, seed, arm, reference, output):
    torch.manual_seed(seed)
    plan = DifferentialLRBirthScheduler.cosine()
    model = model_type().cuda()
    require(sum(p.numel() for p in model.parameters()) == memory_ledger(8192)["old"],
            "base tensor count")
    trunk = list(model.embed.parameters()) + list(model.blocks.parameters())
    optimizer = torch.optim.AdamW(trunk, lr=float(PEAK), weight_decay=1/100, foreach=False)
    old_energy, new_energy = (torch.zeros(HEADS, device="cuda", dtype=torch.float64)
                              for _ in range(2))
    meter.sample("arm_start")
    start_ns, start_pj = time.monotonic_ns(), meter.twice_pj
    emit(phase="train", arm=arm, seed=seed)
    for step in range(plan.steps):
        probe, answers = tensor_episode(torch, seed, step, scramble=arm == "scrambled")
        if step == plan.birth:
            if arm != "old":
                plan.expand(model, step, probe)
                require(sum(p.numel() for p in model.parameters()) == memory_ledger(8192)["live"],
                        "expanded tensor count")
            else:
                model.anchor = model.old.gain.detach().clone()
            meter.sample("birth", step)
        u, v = plan.rates(step, balanced=arm != "shared")
        optimizer.param_groups[0]["lr"] = float(u)
        model.zero_grad(set_to_none=True)
        out = model(*probe, opened=model.new is not None and step > plan.birth)
        # Check the entire old logit trace against the serial old-only replay.
        if arm == "old":
            reference.append(out["old"].detach().cpu())
        elif arm != "scrambled":
            require(torch.equal(out["old"].detach().cpu(), reference[step]), "old trace drift")
        y = answers.flatten()
        ce = torch.nn.functional.cross_entropy
        loss = ce(scores(out["old"]), y)
        stiffness = RHO if step >= plan.birth else Q(1)
        loss = loss + float(stiffness/2)*(model.old.gain-model.anchor).square().sum()
        loss.backward()
        private = None
        if model.new is not None:
            teacher = (model.old.gain.detach() - model.anchor) / 2
            aux = (model.new.gain - 1/4 - teacher).square().sum() / 2
            private = ce(scores(out["proposed"]), y) + aux
            private.backward()
            if step == plan.birth:
                require(torch.equal(model.new.gain.grad, torch.full_like(model.new.gain, -1/8)),
                        "missing first incoming gradient")
                require(torch.count_nonzero(model.new.weight.grad).item() > 0, "dead synthesis")
        require(bool(torch.isfinite(loss)) and (private is None or bool(torch.isfinite(private))),
                "nonfinite objective")
        torch.nn.utils.clip_grad_norm_(trunk, 1, error_if_nonfinite=True)
        if step in (0, plan.birth):
            meter.sample("backward", step)
        optimizer.step()
        old_energy += head_step(torch, model.old, u)
        if model.new is not None:
            new_energy += head_step(torch, model.new, v)
            require(bool(model.new.gain.detach().abs().amax() <= float(INCOMING_CAP)),
                    "post-update incoming cap")
        meter.sample("update", step)
        if step % 16 == 0 or step in (plan.birth, plan.steps-1):
            emit(phase="loss", step=step, arm=arm, seed=seed, old=float(loss.detach()),
                 private=None if private is None else float(private.detach()),
                 u=str(u), v=str(v) if model.new is not None else "0",
                 solve_bound=out["solve_error"].item())
    for energy, expected in ((old_energy, plan.budget),
                             (new_energy, {"old": Q(0), "shared": plan.budget/64}.get(
                                 arm, plan.budget))):
        require(bool(torch.isclose(energy, torch.full_like(energy, float(expected)),
                                   rtol=1/100, atol=0).all()), "realized energy gate")
    meter.sample("train_end")
    emit(phase="train_summary", seed=seed, arm=arm, updates=plan.steps,
         elapsed_ns=time.monotonic_ns()-start_ns, energy_pJ=(meter.twice_pj-start_pj)//2,
         old_updates_squared=old_energy.tolist(), new_updates_squared=new_energy.tolist())
    result = evaluate(torch, model, seed, arm, meter)
    if output is not None:
        with (output / f"seed{seed}-{arm}.pt").open("xb") as f:
            torch.save(dict(seed=seed, arm=arm, steps=plan.steps, state=model.state_dict(),
                            optimizer=optimizer.state_dict()), f)
    return result


def gpu_train(output):
    require_host_guard()
    emit(phase="cpu_preflight", **cpu_verify())
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    _, model_type = torch_types()
    torch = sys.modules["torch"]
    require(torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (8, 9), "unexpected training device")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with DeviceMeter(torch) as meter:
        if output is not None:
            output.mkdir(parents=True, exist_ok=False)
        emit(phase="environment", torch_version=torch.__version__, cuda_version=torch.version.cuda,
             device=torch.cuda.get_device_name(0), guard=str(depth_guard()),
             plan=memory_ledger(262144))
        promote = True
        for seed in (1, 2, 3):
            reference, results = [], {}
            for arm in ("old", "shared", "balanced", "scrambled"):
                results[arm] = one_arm(torch, model_type, meter, seed, arm, reference, output)
            for k in (1, 2, 3):
                correct, nll, rec, raw = results["balanced"][k]
                quality = (rec < raw and all(correct > results[a][k][0] and
                                             nll < results[a][k][1]
                                             for a in ("old", "shared", "scrambled")))
                emit(phase="quality_gate", seed=seed, K=k, passed=quality)
                promote = promote and quality
    emit(phase="complete", promote=promote, scope="synthetic_only")
    return 0 if promote else 3


def guarded_launch(args):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "0",
            "GPU training disabled unless visibility is explicitly 0")
    if args.guarded:
        return gpu_train(args.output)
    script = Path(__file__).resolve()
    guard = args.guard or next((p / "scripts" / "host_resource_guard.py" for p in script.parents
                                if (p / "scripts" / "host_resource_guard.py").is_file()), None)
    require(guard is not None and guard.is_file(), "missing host_resource_guard.py, use --guard")
    child = [sys.executable, "-I", "-B", str(script), "--mode", "gpu-train", "--guarded"]
    if args.output is not None:
        child.extend(("--output", str(args.output)))
    os.execv(sys.executable, [sys.executable, "-I", "-B", str(guard), "--pool", "heavy",
                             "--require-gpu-idle", "--timeout-seconds", "3600", "--exec",
                             "--", *child])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("cpu-verify", "gpu-train"), default="cpu-verify")
    parser.add_argument("--guard", type=Path)
    parser.add_argument("--output", type=Path, help="new checkpoint directory")
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.mode == "cpu-verify":
        emit(**cpu_verify())
        return 0
    return guarded_launch(args)


if __name__ == "__main__":
    sys.exit(main())
