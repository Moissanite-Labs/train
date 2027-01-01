"""CPU reference trainer and preregistration for a later RTX 4060 8 GB run.

Scope
-----
This module uses small rational batches of frozen features. Running it trains
only the toy adapter. The device plan below is prospective. No device imports,
downloads, checkpoint discovery or telemetry happen on import or in the demo.

Post-blitz recipe
-----------------
1. Require one idle 8 GB device and a separately prepared, licensed, frozen
   checkpoint with known training provenance. Record device ID, software,
   checkpoint, split and protocol digests before opening evaluation labels.
   No checkpoint or corpora ship here. Reject a mismatch or overlap. Target
   a bias-free, causal, eight-block byte decoder, width 512, eight heads of
   64, fixed sinusoidal positions, context 256. Each pre-normalized block
   has four square attention maps, two feed-forward maps (512 to 2048 to
   512, GELU), and two gain-only RMS norms. One final gain-only norm and a
   tied 256 by 512 embedding complete the 25,305,600 frozen scalars. Disable
   dropout, caches and backbone gradients. No deconvolution by default.

2. Pin 256 disjoint training windows and 64 windows in each of three fresh
   held-out studies with separate roots, artifacts and study lineages.
   Windows are 257 consecutive bytes. Feed the first 256, predict the last
   256 shifted by one. Require no repeated windows, shared documents, lookahead
   or unresolved premises. Merge shared provenance transitively and kill if
   fewer than three independent studies remain. Test prefix invariance by
   changing suffixes. Lock row order and all arm definitions before fitting.
   Extract final hidden rows once in evaluation mode, microbatch one window,
   bfloat16 frozen weights, full precision norms, host cache of binary32
   features. Divide each feature by max(1, its Euclidean norm) and the tied
   readout by max(1, its Frobenius norm). All arms use these same scaled
   inputs and readout. The dense readout Gram precheck in FrozenBatch is
   toy-only. Device scaling uses the Frobenius upper bound directly.
   Targets are one-hot bytes. This defines a new squared
   score objective. Birth parity is with the identically scaled frozen arm.

3. Insert one adapter before the readout. V is the first eight coordinate
   columns, U starts at zero, 4096 trainable scalars, skew rank at most 16.
   The equilibrium z=(h+Rz)/2 has the closed form used below. Cache the
   16-square factorization for the entire step. Use binary32 solves and
   accumulation with reduced precision math disabled, no inverse in width
   512. Stream 256 microbatches, accumulate the mean over 65536 tokens,
   then add 256 U once and update by plain gradient descent at 1/512.
   Run 16 full steps. No clipping, momentum, early selection or validation
   search. The gradient formula in objective() also specifies the backward
   pass. Recompute residuals via the separate c=1 solve. At each step audit
   all 512 basis columns of R, solve residuals and the fixed-point equation.
   A dense diagnostic Gram product can be done on the host. It is outside
   the thin forward cost.

4. Lock four arms. The frozen arm uses z=h. Train the above candidate, a
   scrambled-label replica, and an equal-count additive control z=h+B A h
   with both factors trainable, rank four, B=0 and A the first four coordinate
   rows initially. Give the additive arm the same objective with ridge 128
   times the sum of squared factor displacements from initialization. Same
   order, examples, update count, readout and step size for all fits. Use
   scrambled_targets with seed 17 within byte position across train windows.
   Freeze all endpoints, then open each study once. Use true labels on all
   arms. Separately compute the exact all-permutation contrast of Theorem 3
   within position and study. This is distinct from the single training
   scramble. Freeze the stored binary32 score rows. On the host use exact
   dyadic integers for their products and sums, Fraction for averages and
   paired differences. Exact comparisons concern these stored scores only.
   Report per-study unregularized losses, gains, accuracy, gap,
   matched token counts, run times, peak bytes and joules per token.

5. Kill on nonfinite values, missing records, leakage, provenance or schedule
   drift, any nonzero birth mismatch (use an explicit identity fast path for
   evaluation only, preserve the analytic gradient), zero initial candidate
   gradient, candidate U squared norm above 1/250, any candidate solve
   residual squared above 1/10^8 per unit input,
   squared Frobenius defect above 1/10^6, maximum squared fixed-point residual
   above 1/10^8, or candidate objective increase above 1/10^6 per step.
   Require each study to have positive alignment gap above 1/10^8 and
   candidate mean squared loss lower than EACH comparator by more than
   1/10^8. Otherwise kill. A pass opens review only. Numerical tolerances
   do not certify exact identities or establish a population effect.

6. Run arms serially. The budget below is an allocation plan, never a measured
   bound. Include extraction, fitting and evaluation. Peak device usage and
   allocator peak reserved must each stay strictly below 13/2 GiB. Reset
   allocator peaks at phase boundaries. Synchronize at boundaries. In a
   sampling thread call EnergyLog.poll with an initialized NVML binding,
   verified device handle, monotonic_ns and a durable row writer every
   100 ms plus boundaries. Missing power data, gaps over 250 ms or resource
   breaches stop the run. Log sampled total board power, no idle subtraction.
   Sum trapezoids per phase. Samples can miss short power or memory spikes.
   Record allocator peaks as well. Kill on out-of-memory or failed logging.
"""

from fractions import Fraction as Q
from random import Random


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rational(x):
    require(type(x) in (int, Q), "integer or Fraction required")
    return Q(x)


def matrix(rows):
    a = tuple(tuple(rational(x) for x in row) for row in rows)
    require(a and a[0] and all(len(row) == len(a[0]) for row in a), "empty or ragged")
    return a


def eye(n):
    return matrix([int(i == j) for j in range(n)] for i in range(n))


def transpose(a):
    return tuple(zip(*a, strict=True))


def times(c, a):
    c = rational(c)
    return tuple(tuple(c * x for x in row) for row in a)


def add(a, b):
    return tuple(tuple(x + y for x, y in zip(r, s, strict=True))
                 for r, s in zip(a, b, strict=True))


def sub(a, b):
    return add(a, times(-1, b))


def product(a, b):
    cols = transpose(b)
    return tuple(tuple(sum(x * y for x, y in zip(row, col, strict=True))
                       for col in cols) for row in a)


def norm2(a):
    return sum(x * x for row in a for x in row)


def gram(a):
    return product(transpose(a), a)


def solve(a, b):
    """Gauss-Jordan on exact matrices with multiple right sides."""
    a, b = matrix(a), matrix(b)
    n = len(a)
    require(len(a[0]) == n and len(b) == n, "solve dimensions")
    aug = [list(x + y) for x, y in zip(a, b, strict=True)]
    for j in range(n):
        pivot = next((i for i in range(j, n) if aug[i][j]), None)
        require(pivot is not None, "singular system")
        aug[j], aug[pivot] = aug[pivot], aug[j]
        p = aug[j][j]
        aug[j] = [x / p for x in aug[j]]
        for i, row in enumerate(aug):
            if i != j and row[j]:
                aug[i] = [x - row[j] * y for x, y in zip(row, aug[j], strict=True)]
    return tuple(tuple(row[n:]) for row in aug)


def positive(a, strict=True):
    """Symmetric elimination, including zero rows at semidefinite contact."""
    a = matrix(a)
    require(a == transpose(a), "expected symmetric matrix")
    while a:
        p = a[0][0]
        if p < 0 or (p == 0 and (strict or any(a[0]))):
            return False
        a = tuple(tuple(row[j] - (row[0] * a[0][j] / p if p else 0)
                        for j in range(1, len(a))) for row in a[1:])
    return True


def stein_guard(t, p, factor_squared):
    t, p, q2 = matrix(t), matrix(p), rational(factor_squared)
    require(0 <= q2 < 1 and positive(p), "invalid contraction certificate")
    return positive(sub(times(q2, p), product(transpose(t), product(p, t))), False)


def cayley(a):
    """Dense algebraic oracle for small test cases."""
    a = matrix(a)
    require(transpose(a) == times(-1, a), "skew matrix required")
    i = eye(len(a))
    return sub(times(2, solve(add(i, a), i)), i)


def skew(u, v):
    a = product(u, transpose(v))
    return sub(a, transpose(a))


class ThinChart:
    """Cache the small solves. Inputs to the methods are column batches."""

    def __init__(self, u, v):
        u, v = matrix(u), matrix(v)
        require(len(u) == len(v) and len(u[0]) == len(v[0]), "factor dimensions")
        self.x = transpose(transpose(u) + transpose(v))
        self.yt = transpose(v) + transpose(times(-1, u))
        self.small = product(self.yt, self.x)
        self.cache = {}

    def resolvent(self, b, c=1, adjoint=False):
        b, c = matrix(b), rational(c)
        if c not in self.cache:
            i = eye(len(self.small))
            self.cache[c] = solve(add(i, times(c, self.small)), i)
        x, m, yt = self.x, self.cache[c], self.yt
        if adjoint:
            x, m, yt = transpose(yt), transpose(m), transpose(x)
        return sub(b, times(c, product(x, product(m, product(yt, b)))))

    def rotate(self, b):
        b = matrix(b)
        return sub(times(2, self.resolvent(b)), b)

    def equilibrium(self, h):
        h = matrix(h)
        return times(Q(1, 3), add(h, times(2, self.resolvent(h, 3))))


STEP = Q(1, 512)


class FrozenBatch:
    """Rows are examples at the public boundary. W maps column features to scores."""

    def __init__(self, features, targets, readout, frame):
        h, y = matrix(features), matrix(targets)
        self.w, self.v = matrix(readout), matrix(frame)
        self.n, self.d = len(h), len(h[0])
        require(len(y) == self.n and len(y[0]) == len(self.w), "target dimensions")
        require(len(self.w[0]) == self.d == len(self.v), "feature dimensions")
        require(all(norm2((row,)) <= 1 for row in h + y), "unit row budget")
        require(gram(self.v) == eye(len(self.v[0])), "frame is not orthonormal")
        require(positive(sub(eye(self.d), gram(self.w)), False), "readout gain")
        self.h, self.y = transpose(h), transpose(y)

    def objective(self, u):
        u = matrix(u)
        chart = ThinChart(u, self.v)
        p = chart.resolvent(self.h, 3)
        z = times(Q(1, 3), add(self.h, times(2, p)))
        err = sub(product(self.w, z), self.y)
        loss = norm2(err) / self.n + 128 * norm2(u)
        left = chart.resolvent(product(transpose(self.w), err), 3, adjoint=True)
        first = product(left, product(transpose(p), self.v))
        second = product(p, product(transpose(left), self.v))
        grad = add(times(Q(-4, self.n), sub(first, second)), times(256, u))
        return loss, grad

    def train(self, steps=2, *, require_wake=True):
        """Exact denominators grow quickly. Use a few toy steps for regression."""
        require(type(steps) is int and steps > 0, "positive step count")
        u = times(0, self.v)
        loss, g = self.objective(u)
        if require_wake:
            require(norm2(g) > 0, "no birth gradient")
        history = [loss]
        for _ in range(steps):
            proposal = sub(u, times(STEP, g))
            new_loss, new_g = self.objective(proposal)
            require(new_loss <= loss - (STEP - 240 * STEP**2) * norm2(g), "descent")
            require(64 * norm2(new_g) <= 49 * norm2(g), "step residual")
            u, loss, g = proposal, new_loss, new_g
            require(norm2(u) <= Q(1, 256), "factor drift")
            history.append(loss)
        return u, tuple(history)


def groups_for(strata, n):
    keys = tuple(strata)
    require(len(keys) == n, "strata length")
    groups = {}
    for j, key in enumerate(keys):
        require(type(key) in (str, int) and key != "", "invalid stratum")
        groups.setdefault(key, []).append(j)
    return tuple(groups.values())


def scrambled_targets(targets, strata, seed=17):
    """Pin input order, seed and realized permutation before training."""
    targets = matrix(targets)
    out = list(targets)
    rng = Random(seed)
    for group in groups_for(strata, len(targets)):
        order = group.copy()
        rng.shuffle(order)
        for i, j in zip(group, order, strict=True):
            out[i] = targets[j]
    require(tuple(out) != targets, "inert scramble")
    return tuple(out)


def loss_gap(scores, targets, strata):
    """Return observed mean squared loss and exact permutation mean minus it."""
    scores, targets = matrix(scores), matrix(targets)
    n = len(scores)
    loss = norm2(sub(scores, targets)) / n
    cross = Q(0)
    for group in groups_for(strata, n):
        for j in range(len(scores[0])):
            s = [scores[i][j] for i in group]
            y = [targets[i][j] for i in group]
            cross += sum(a * b for a, b in zip(s, y, strict=True)) - sum(s) * sum(y) / len(group)
    return loss, 2 * cross / n


def audit(adapter, features, states, readout, targets, strata, ceiling, *, feedback="rotation"):
    """Exact algebraic gate. Provenance and study eligibility are external."""
    m, h, z = matrix(adapter), transpose(matrix(features)), transpose(matrix(states))
    require(len(m) == len(m[0]) == len(h), "adapter dimensions")
    require(feedback in ("rotation", "center"), "unregistered feedback")
    if feedback == "rotation":
        rhs = add(h, product(m, z))
    else:
        rhs = add(z, product(m, h))
    residual = norm2(sub(times(Q(1, 2), rhs), z)) / len(z[0])
    defect = norm2(sub(gram(m), eye(len(m))))
    scores = transpose(product(matrix(readout), z))
    loss, gap = loss_gap(scores, targets, strata)
    ok = loss < rational(ceiling) and defect == 0 and residual == 0 and gap > 0
    return loss, defect, residual, gap, ok


class MatchedTrial:
    """Fit once on training rows only. Evaluate with fresh rows and true labels."""

    def __init__(self, train, strata, steps=2):
        self.w, self.v = train.w, train.v
        self.u, self.history = train.train(steps)
        null_y = scrambled_targets(transpose(train.y), strata)
        null = FrozenBatch(transpose(train.h), null_y, self.w, self.v)
        self.null_u, self.null_history = null.train(steps, require_wake=False)

        # Equal count for even chart width. Each factor has d*r/2 scalars.
        r = len(self.v[0])
        require(r % 2 == 0, "even frame width required")
        start = transpose(eye(train.d))[:r // 2]
        a, b = start, times(0, transpose(start))
        for _ in range(steps):
            hidden = product(a, train.h)
            z = add(train.h, product(b, hidden))
            err = sub(product(self.w, z), train.y)
            dz = times(Q(2, train.n), product(transpose(self.w), err))
            da = add(product(product(transpose(b), dz), transpose(train.h)),
                     times(256, sub(a, start)))
            db = add(product(dz, transpose(hidden)), times(256, b))
            a, b = sub(a, times(STEP, da)), sub(b, times(STEP, db))
        self.a, self.b = a, b

    def evaluate(self, features, targets, strata):
        test = FrozenBatch(features, targets, self.w, self.v)
        h, y, keys = test.h, transpose(test.y), tuple(strata)
        chart = ThinChart(self.u, self.v)
        null = ThinChart(self.null_u, self.v)
        states = (h, null.equilibrium(h), add(h, product(self.b, product(self.a, h))))
        losses = tuple(loss_gap(transpose(product(self.w, z)), y, keys)[0] for z in states)
        result = audit(chart.rotate(eye(test.d)), transpose(h), transpose(chart.equilibrium(h)),
                       self.w, y, keys, min(losses))
        return result, losses  # Frozen, scrambled training, additive


MARGIN = Q(1, 10**8)


def study_gate(results, origins):
    """Exact controls gate, conditional on verified external provenance.

    Each origin is a triple of nonempty root, artifact and study identifiers.
    With exactly three studies any shared key, including an alias bridge,
    suffices to kill. IDs alone cannot demonstrate independence.
    """
    if len(results) != 3 or len(origins) != 3:
        return False
    if any(type(row) not in (tuple, list) or len(row) != 3 or
           any(type(k) is not str or not k.strip() for k in row) for row in origins):
        return False
    if any(len(set(col)) < 3 for col in transpose(origins)):
        return False
    for (loss, defect, residual, gap, ok), controls in results:
        if ok is not True or len(controls) != 3 or rational(defect) != 0 or rational(residual) != 0:
            return False
        if rational(loss) < 0 or rational(gap) <= MARGIN:
            return False
        if min(map(rational, controls)) <= loss + MARGIN:
            return False
    return True


WIDTH = 512
RANK = 8
FROZEN = 8 * (12 * WIDTH**2 + 2 * WIDTH) + WIDTH + 256 * WIDTH
TRAINABLE = WIDTH * RANK
MIB = 2**20
LIMIT = 13 * 2**29
# Byte envelopes. One attention score array is 8*256*256*4 = 2 MiB.
# One feed-forward array is 256*2048*4 = 2 MiB. Release each block in turn.
# Cache frozen features on the host, 256*256*512*4 training bytes.
BUDGET = {
    "frozen bfloat16 and one binary32 staging copy": 6 * FROZEN,
    "adapter, frame, gradients, small solves and diagnostics": 64 * MIB,
    "live layer activations and logits": 512 * MIB,
    "device input and transfer buffers": 256 * MIB,
    "kernel workspace": 512 * MIB,
    "context and libraries": 2048 * MIB,
    "allocator slack": 1024 * MIB,
}


def check_peak(device_bytes, reserved_bytes):
    for size in (device_bytes, reserved_bytes):
        require(type(size) is int and 0 <= size < LIMIT, "memory limit")


class EnergyLog:
    """Inject an initialized NVML binding. No hardware calls in the CPU tests."""

    def __init__(self, emit):
        self.emit = emit
        self.last = None
        self.area_twice = 0

    def poll(self, nvml, handle, clock_ns, peak_reserved):
        mw = nvml.nvmlDeviceGetPowerUsage(handle)
        used = nvml.nvmlDeviceGetMemoryInfo(handle).used
        t = clock_ns()
        require(type(mw) is int and mw > 0 and type(t) is int and t >= 0, "invalid sample")
        check_peak(used, peak_reserved)
        if self.last is not None:
            old_t, old_mw = self.last
            require(0 < t - old_t <= 250_000_000, "sampling gap")
            self.area_twice += (t - old_t) * (mw + old_mw)
        self.emit((t, mw, used, peak_reserved))
        self.last = (t, mw)

    def joules(self):
        require(self.area_twice > 0, "missing energy interval")
        return Q(self.area_twice, 2 * 10**12)


def demo():
    # A signed target in the second coordinate. The identity misses the task.
    h = matrix(((1, 0), (-1, 0)))
    y = matrix(((0, -1), (0, 1)))
    batch = FrozenBatch(h, y, eye(2), ((1,), (0,)))
    u, history = batch.train()
    chart = ThinChart(u, batch.v)
    m, z = chart.rotate(eye(2)), transpose(chart.equilibrium(transpose(h)))
    result = audit(m, h, z, eye(2), y, (0, 0), history[0])
    require(result[-1], "toy conservation gate")
    return u, history, result


if __name__ == "__main__":
    params, losses, report = demo()
    print("exact toy steps", len(losses) - 1, "initial", losses[0], "final", losses[-1])
    print("task", report[0], "defect", report[1], "residual", report[2], "gap", report[3])
    print("plan only, frozen", FROZEN, "trainable", TRAINABLE, "budget bytes", sum(BUDGET.values()))
