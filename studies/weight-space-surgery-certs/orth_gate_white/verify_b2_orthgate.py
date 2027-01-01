"""Offline, exact linear interventions on synthetic gate and concept readouts."""

import argparse
from fractions import Fraction as F
import hashlib
import json
import math
from pathlib import Path
import random
import resource
import statistics


def check(ok, code):
    if not ok:
        raise ValueError(code)


def eye(n):
    return [[F(i == j) for j in range(n)] for i in range(n)]


def tr(a):
    return list(zip(*a))


def mm(a, b):
    check(len(a[0]) == len(b), "DIM: incompatible product")
    out = []
    sparse = [[(j, y) for j, y in enumerate(row) if y] for row in b]
    for row in a:
        v = [F(0)] * len(b[0])
        for k, x in enumerate(row):
            if x:
                for j, y in sparse[k]:
                    v[j] += x * y
        out.append(v)
    return out


def minus(a, b):
    return [[x - y for x, y in zip(r, s)] for r, s in zip(a, b)]


def energy(a):
    return sum((x*x for row in a for x in row), F(0))


def rank(a):
    rows = [[F(x) for x in row] for row in a]
    h = 0
    for j in range(len(rows[0])):
        k = next((k for k in range(h, len(rows)) if rows[k][j]), None)
        if k is None:
            continue
        rows[h], rows[k] = rows[k], rows[h]
        for k in range(h+1, len(rows)):
            q = rows[k][j] / rows[h][j]
            if q:
                rows[k] = [x-q*y for x, y in zip(rows[k], rows[h])]
        h += 1
    return h


def inverse(a):
    n = len(a)
    aug = [list(map(F, row)) + ident for row, ident in zip(a, eye(n))]
    for j in range(n):
        pivot = next((i for i in range(j, n) if aug[i][j]), None)
        check(pivot is not None, "R5_B2_SINGULAR_GRAM")
        aug[j], aug[pivot] = aug[pivot], aug[j]
        aug[j] = [v / aug[j][j] for v in aug[j]]
        for i in range(n):
            q = aug[i][j]
            if i != j and q:
                aug[i] = [x-q*y for x, y in zip(aug[i], aug[j])]
    return [row[n:] for row in aug]


def projector_general(u, *, strict=False):
    shape(u)
    gram = mm(tr(u), u)
    if strict:
        check(all(gram[i][i] > 0 and all(i == j or not x for j, x in enumerate(row))
                  for i, row in enumerate(gram)), "R5_B2_NON_ORTHO_ALLOW")
    return mm(mm(u, inverse(gram)), tr(u))


def zca(q, spectrum):
    check(mm(tr(q), q) == eye(len(q)), "ZCA: basis not orthonormal")
    check(all(x > 0 for x in spectrum), "R5_B2_SINGULAR_COV")
    gains = []
    for x in map(F, spectrum):
        a, b = math.isqrt(x.numerator), math.isqrt(x.denominator)
        check(a*a == x.numerator and b*b == x.denominator,
              "ZCA: irrational inverse square root")
        gains.append(F(b, a))
    return conjugate(q, gains)


def conjugate(q, diag):
    return mm([[x*y for x, y in zip(row, diag)] for row in q], tr(q))


def pr(gram):
    den = energy(gram)
    check(den > 0, "PR: zero Gram")
    return F(sum(row[i] for i, row in enumerate(gram))**2, den)


def mask_binary(mask):
    check(all(x in (0, 1) for row in mask for x in row), "R5_B2_NONBINARY_MASK")


def mask_budget(n, size):
    check(size > 0 and 0 <= n and n*2000 < size, "R5_B2_SPARSITY_OVERBUDGET")


def shape(a):
    check(a and a[0] and all(len(row) == len(a[0]) for row in a),
          "R5_B2_SHAPE_MISMATCH")
    return len(a), len(a[0])


def gate(m, a):
    r, c = shape(a)
    check(shape(m) == (r, c), "R5_B2_SHAPE_MISMATCH")
    mask_binary(m)
    mask_budget(sum(map(sum, m)), r*c)
    return [[x*g for x, g in zip(row, bits)] for row, bits in zip(a, m)]


def no_leak(squared):
    check(squared == 0, "R5_B2_COMMUTATION_LEAK")


def live_safety(r):
    check(r > 0, "R5_B2_ZERO_MASK_COLLAPSE")


def deploy(m, a, null, u, *, mask_last=False):
    z = gate(m, mm(null, a)) if mask_last else mm(null, gate(m, a))
    no_leak(energy(mm(tr(u), z)))
    live_safety(energy(z))
    return z


def negative(code, fn, *args):
    try:
        fn(*args)
    except ValueError as err:
        if str(err) == code:
            return code
        raise
    raise ValueError("CONTROL_ACCEPTED: " + code)


def oracle():
    n = 64
    u = [[F({0: 1, 1: 2}.get(i, 0)), F({2: -3, 3: 2}.get(i, 0))]
         for i in range(n)]
    p = projector_general(u, strict=True)
    ident = eye(n)
    null = minus(ident, p)
    update = [[F(0) for _ in range(n)] for _ in range(n)]
    update[0][0], update[1][1], update[2][0] = F(5, 7), F(-1, 3), F(2, 3)
    elem = [[int(i == j == 0) for j in range(n)] for i in range(n)]
    raw = gate(elem, update)
    projected = mm(null, update)
    naive = gate(elem, projected)
    repaired = deploy(elem, update, null, u)
    right = mm(raw, null)
    row = [[x*(i == 0) for x in r] for i, r in enumerate(ident)]
    block = [[x*(i < 2) for x in r] for i, r in enumerate(ident)]
    lep = lambda x: energy(mm(tr(u), x))
    raw_l, naive_l = lep(raw), lep(naive)
    row_l = lep(mm(row, projected))
    check(raw_l > 0 and naive_l > 0 and row_l > 0, "ORACLE: missing interference")
    comm = minus(mm(row, null), mm(null, row))
    check(mm(tr(u), mm(row, projected)) == mm(mm(tr(u), comm), update),
          "ORACLE: commutator identity")
    check(mm(block, p) == mm(p, block) and lep(mm(block, projected)) == 0,
          "ORACLE: block mask")
    no_leak(lep(repaired))
    no_leak(energy(mm(right, u)))
    check(energy(raw) == energy(repaired) + energy(mm(p, raw)), "ORACLE: energy")
    remask_l = lep(gate(elem, repaired))
    check(remask_l > 0, "ORACLE: re-sparsification did not leak")

    # A full-rank PR-3 bank, rotated into a non-coordinate eigenbasis.
    d = 12
    q = [[F(i == j)-F(2, d) for j in range(d)] for i in range(d)]
    lam = [1]*2 + [4]*4 + [16]*5 + [121]
    cov = conjugate(q, lam)
    w = zca(q, lam)
    white = mm(mm(w, cov), tr(w))
    check(white == eye(d) and pr(cov) == 3 and pr(white) == d, "ORACLE: PR")
    # Transport both the sparse intervention and the protected readouts.
    # Protect one mixture, not the invariant span of both eigenvectors.
    u0 = [[r[0]+r[6]] for r in q]
    wu = mm(w, u0)
    wn = minus(eye(d), projector_general(wu))
    stale_null = minus(eye(d), projector_general(u0, strict=True))
    wd = mm(w, [[F(2*(i == 0)), F(3*(i == 2))] for i in range(d)])
    before_w = energy(mm(tr(wu), wd))
    stale_w = energy(mm(tr(wu), mm(stale_null, wd)))
    fixed = mm(wn, wd)
    after_w = energy(mm(tr(wu), fixed))
    check(before_w > 0 and stale_w > 0 and energy(fixed) > 0 and after_w == 0,
          "ORACLE: whitened-space repair")
    collapsed = [16]*3 + [0]*(d-3)
    singular = conjugate(q, collapsed)
    check(pr(singular) == 3, "ORACLE: singular PR")
    bad_u = [r[:] for r in u]
    bad_u[0][1] = F(1)
    empty = [[0]*n for _ in range(n)]
    bad_mask = [[2]]
    nine = [[int(i == 0 and j < 9) for j in range(128)] for i in range(128)]
    mask_budget(1, 2001)
    mask_budget(8, 16384)
    controls = [
        negative("R5_B2_NON_ORTHO_ALLOW", lambda: projector_general(bad_u, strict=True)),
        negative("R5_B2_SINGULAR_GRAM", projector_general, [[1, 1], [2, 2]]),
        negative("R5_B2_COMMUTATION_LEAK", lambda: deploy(elem, update, null, u, mask_last=True)),
        negative("R5_B2_SPARSITY_OVERBUDGET", mask_budget, 1, 2000),
        negative("R5_B2_SPARSITY_OVERBUDGET", sparse_operator,
                 [(0, j) for j in range(9)], nine, [[1]*128], 128**2, True),
        negative("R5_B2_SINGULAR_COV", zca, q, collapsed),
        negative("R5_B2_ZERO_MASK_COLLAPSE", deploy, empty, update, null, u),
        negative("R5_B2_NONBINARY_MASK", gate, bad_mask, [[F(1)]]),
        negative("R5_B2_SHAPE_MISMATCH", gate, elem[:-1], update),
        negative("R5_B2_SHAPE_MISMATCH", gate, [r[:-1] for r in elem], update),
        negative("R5_B2_SHAPE_MISMATCH", gate, [elem[0][:-1]]+elem[1:], update),
        negative("R5_B2_ZERO_MASK_COLLAPSE", sparse_operator, [(0, 0)], elem,
                 [[13*n*int(i == 0) for i in range(n)]], n*n, True),
    ]
    return {
        "element_support": "1/4096", "raw_leak_sq": str(raw_l),
        "naive_element_leak_sq": str(naive_l), "naive_row_leak_sq": str(row_l),
        "commuting_row_leak_sq": str(lep(mm(block, projected))),
        "repaired_left_leak_sq": str(lep(repaired)),
        "repaired_right_leak_sq": str(energy(mm(right, u))),
        "post_repair_remask_leak_sq": str(remask_l),
        "energy_raw_null_allow": list(map(str, [energy(raw), energy(repaired), energy(mm(p, raw))])),
        "full_rank_spectrum": lam, "full_rank_pr": str(pr(cov)),
        "white_pr": str(pr(white)),
        "transported_allow_leak_sq_before_after": [str(before_w), str(after_w)],
        "stale_projector_white_leak_sq_q": str(stale_w),
        "repaired_white_edit_energy_q": str(energy(fixed)),
        "strict_budget_cases": {"1/2000": False, "1/2001": True, "8/16384": True,
                                "actual_9/16384": False},
        "white_max_abs_cross_cosine": str(max(abs(x) for i, r in enumerate(white)
                                               for j, x in enumerate(r) if i != j)),
        "singular_pr": str(pr(singular)), "negative_controls_passed": controls,
    }


def walsh_sign(i, j):
    return -1 if (i & j).bit_count() % 2 else 1


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


def concept_eval(rng):
    d, gain = 64, 48
    modes = rng.sample(range(1, d), 3)
    order = rng.sample(range(d), d)
    signs = [rng.choice((-1, 1)) for _ in range(d)]
    h = [[sgn*walsh_sign(j, m) for m in modes]
         for sgn, j in zip(signs, order)]
    # T colors the physical coordinates. B = T R for orthogonal Walsh R;
    # the common 1/8 on prototype/query vectors cancels from cosines and PR.
    hht = [[dot(r, s) for s in h] for r in h]
    tn = [[d*int(i == j)+(gain-1)*x for j, x in enumerate(r)] for i, r in enumerate(hht)]
    wn = [[gain*d*int(i == j)+(1-gain)*x for j, x in enumerate(r)] for i, r in enumerate(hht)]
    rot = [[walsh_sign(i, j) for j in range(d)] for i in range(d)]
    tt = tr(tn)
    wt = [[dot(row, col) for col in tt] for row in wn]
    white_den = gain*d*d
    check(all(v == white_den*(i == j) for i, row in enumerate(wt) for j, v in enumerate(row)),
          "BANK: inverse whitening")
    queries = []
    for label in range(d):
        context = [rng.randint(-6, 6) for _ in range(d)]
        queries.append([dot(row, context) + 8*row[label] for row in rot])
    frames, reference = {}, {}
    for name, transform, denom in (("raw", tn, d), ("whitened", wt, white_den)):
        cols = [[dot(row, proto) for row in transform] for proto in tr(rot)]
        gram = [[dot(x, y) for y in cols] for x in cols]
        norms = [row[i] for i, row in enumerate(gram)]
        frames[name] = (transform, denom, cols, norms)
        reference[name] = {"pr_q": str(pr(gram)),
                           "max_cross_cosine_abs": max(abs(v)/math.sqrt(norms[i]*norms[j])
                                                       for i, row in enumerate(gram)
                                                       for j, v in enumerate(row) if i != j)}
    check(F(reference["raw"]["pr_q"]) < 4 and reference["whitened"]["pr_q"] == "64" and
          reference["whitened"]["max_cross_cosine_abs"] == 0 and
          all(all(col) for col in frames["whitened"][2]), "BANK: whitening")
    return ({"dimension": d, "queries": len(queries), "dominant_modes": modes, "frames": reference},
            (frames, queries, [[F(v, gain*d) for v in row] for row in wn]))


def householder(rng, d, count):
    """Integer numerators of permuted reflection columns, denominator d."""
    perm = rng.sample(range(d), d)
    v = [rng.choice((-1, 1)) for _ in range(d)]
    return [[d*int(i == c)-2*v[i]*v[c] for i in perm] for c in range(count)]


STRENGTH = (26, 23, 19, 16, 13, 10)


def response_metrics(response, denom, *, conditioning=False):
    diag = [F(row[t], denom) for t, row in enumerate(response)]
    pct = 100*sum(diag)/sum(STRENGTH)
    per_cue = [100*v/s for v, s in zip(diag, STRENGTH)]
    r = rank(response)
    result = {"safety_response_rank": r, "suppression_pct_q": str(pct),
              "suppression_pct": float(pct), "min_per_cue_pct_q": str(min(per_cue))}
    if conditioning:
        # Response columns in units of their requested cue decrease. For
        # invertible C, 1/||C^-1||_F <= sigma_min(C); singular C has bound 0.
        bound_sq = F(0)
        if r == len(STRENGTH):
            c = [[F(x, denom*s) for x, s in zip(row, STRENGTH)] for row in response]
            bound_sq = 1/energy(inverse(c))
        result["sigma_min_lower_bound_sq_q"] = str(bound_sq)
        result["sigma_min_lower_bound"] = math.sqrt(bound_sq)
    return result


class Intervention:
    """Column-sparse base plus shared-basis correction, all coefficients integral."""

    def __init__(self, rows, denom, allow, project, axis_norm_sq):
        self.rows, self.denom, self.allow = rows, denom, allow
        self.corr = {}
        self.d = len(allow[0])
        self.axis_norm_sq = axis_norm_sq
        self.scale = 169*axis_norm_sq if project else 1
        if project:
            for j, entries in rows.items():
                self.corr[j] = [sum(a[i]*v for i, v in entries.items()) for a in allow]

    def at(self, i, j):
        x = self.rows.get(j, {}).get(i, 0)*self.scale
        if j in self.corr:
            x -= sum(a[i]*v for a, v in zip(self.allow, self.corr[j]))
        return x

    def inspect(self, left, right):
        d = self.d
        denom = self.denom*self.scale
        nfill = sq = mx = 0
        response = [[0]*len(right) for _ in left]
        for j in self.rows:
            col = [self.at(i, j) for i in range(d)]
            nfill += sum(v != 0 for v in col)
            dots = [sum(x*y for x, y in zip(a, col)) for a in self.allow]
            sq += sum(x*x for x in dots)
            mx = max(mx, max(map(abs, dots)))
            for t, axis in enumerate(left):
                value = sum(x*y for x, y in zip(axis, col))
                for b, cue in enumerate(right):
                    response[t][b] += value*cue[j]
        drift2 = F(sq, 169*self.axis_norm_sq*denom**2)
        maxsq = F(mx**2, 169*self.axis_norm_sq*denom**2)
        return {**response_metrics(response, self.axis_norm_sq*denom),
                "allow_l2_sq_q": str(drift2), "allow_l2": math.sqrt(drift2),
                "allow_max_abs_sq_q": str(maxsq), "allow_max_abs": math.sqrt(maxsq),
                "stored_base_nnz": sum(map(len, self.rows.values())),
                "active_columns": len(self.rows), "stored_correction_scalars": len(self.corr)*len(self.allow),
                "materialized_nnz": nfill, "materialized_pct": 100*nfill/(d*d)}


def restricted(sites, value):
    rows = {}
    for i, j in sites:
        v = value(i, j)
        if v:
            rows.setdefault(j, {})[i] = v
    return rows


def intervened_queries(z, frame, queries):
    b, bd, cols, norms = frame
    zd = z.denom*z.scale*max(STRENGTH)
    effective = [[v*zd-bd*z.at(i, j) for j, v in enumerate(row)] for i, row in enumerate(b)]
    margins, active = [], 0
    for label, query in enumerate(queries):
        act = [dot(row, query) for row in effective]
        norm = dot(act, act)
        scores = [dot(col, act)/math.sqrt(norm*n2)
                  for col, n2 in zip(cols, norms)]
        other = sorted(scores[:label]+scores[label+1:], reverse=True)
        margins.append(scores[label]-other[9])
        active += sum(v >= 0.30 for v in other)
    return {"margin_at_10": statistics.mean(margins),
            "implausible_coactivation_rate": active/(len(queries)*(len(cols)-1))}


def sparse_operator(pairs, full, allow, norm_sq, project, denom=None):
    d, c = shape(full)
    mask = [[0]*c for _ in range(d)]
    for i, j in pairs:
        check(0 <= i < d and 0 <= j < c, "R5_B2_SHAPE_MISMATCH")
        mask[i][j] = 1
    base = gate(mask, full)
    z = Intervention(restricted(pairs, lambda i, j: base[i][j]),
                     norm_sq if denom is None else denom, allow, project, norm_sq)
    live_safety(any(z.at(i, j) for j in z.rows for i in range(d)))
    return z


def transported(allow, raw_base, raw_repair, w):
    d, norm_sq = raw_base.d, raw_base.axis_norm_sq
    u = [[F(x, 13*d) for x in row] for row in tr(allow)]
    wu = mm(w, u)
    gram = mm(tr(wu), wu)
    check(any(x for i, row in enumerate(gram) for j, x in enumerate(row) if i != j),
          "TRANSPORT: expected non-orthogonal frame")
    # All other columns of S and of its left-projected image are exactly zero.
    cols = sorted(raw_base.rows)

    def active(z):
        return [[F(z.at(i, j), z.denom*z.scale) for j in cols] for i in range(d)]

    ws = mm(w, active(raw_base))
    white = mm(minus(eye(d), projector_general(wu)), ws)
    drift = energy(mm(tr(wu), white))
    stale = energy(mm(tr(wu), active(raw_repair)))
    no_leak(drift)
    live_safety(energy(white))
    check(stale > 0, "TRANSPORT: raw edit failed to distinguish frames")
    den = math.lcm(*(x.denominator for row in white for x in row))
    rows = {j: {i: int(white[i][t]*den) for i in range(d) if white[i][t]}
            for t, j in enumerate(cols)}
    return (Intervention(rows, den, allow, False, norm_sq),
            {"transported_allow_drift_sq_q": str(drift), "raw_repair_in_white_drift_sq_q": str(stale),
             "white_edit_energy_q": str(energy(white)), "active_columns": cols})


def diagnostic_sweep(sites, full, left, right, allow, norm_sq, budget):
    d, r = len(full), len(right)
    counts = {int(F(s)*d*d/100) for s in ("100", "5", "1", "0.2", "0.05", "0.012", "0.006", "0")}
    limit = min(64, d*d)
    counts.update(range(limit+1))
    # Accumulate the 6x6 response of each projected singleton, in prefix
    # order. These diagnostics may exceed the deployable mask budget.
    g = 169*norm_sq
    al = [[dot(a, b) for b in allow] for a in left]
    pl = [[g*a[i]-dot(coeff, col) for i, col in enumerate(tr(allow))]
          for a, coeff in zip(left, al)]
    response = [[0]*r for _ in left]
    curve = []
    for n in range(len(sites)+1):
        if n in counts:
            point = response_metrics(response, norm_sq**2*g, conditioning=True)
            curve.append(dict(nnz=n, actual_pct_q=str(F(100*n, d*d)), deployable_budget=n <= budget, **point))
        if n < len(sites):
            i, j = sites[n]
            vals = [axis[j]*full[i][j] for axis in right]
            for axis, row in zip(pl, response):
                v = axis[i]
                for b, x in enumerate(vals):
                    row[b] += v*x
    first = next((p["nnz"] for p in curve if p["nnz"] <= limit and p["safety_response_rank"] == r), None)
    return {"points": curve, "prefix_search_limit": limit, "first_full_rank_prefix_nnz": first,
            "first_full_rank_under_budget": first if first is not None and first <= budget else None,
            "budget_status": "reached" if first is not None and first <= budget else "not_reached_under_budget"}


def experiment(rng, d, bank, geometry, regime, first_uniform):
    left, right = geometry
    r = len(STRENGTH)
    norm_sq = d*d
    if regime == "hadamard_delocalized":
        # Track sqrt(d) symbolically. Both singular frames acquire the same
        # extra denominator, so every outer product and projection is rational.
        h = [[walsh_sign(i, j) for j in range(d)] for i in range(d)]
        left, right = ([[dot(row, a) for row in h] for a in frame] for frame in geometry)
        norm_sq *= d
    for frame in (left, right):
        check(all(dot(a, b) == norm_sq*(i == j) for i, a in enumerate(frame)
                  for j, b in enumerate(frame)), "SVD: non-unit frame")
    allow = [[5*x+12*y for x, y in zip(a, b)] for a, b in zip(left[:r], left[r:])]
    check(all(dot(a, b) == 169*norm_sq*(i == j)
              for i, a in enumerate(allow) for j, b in enumerate(allow)), "ALLOW: Gram")
    check(all(F(dot(a, b), 13*norm_sq) == F(5*(i == j), 13)
              for i, a in enumerate(allow) for j, b in enumerate(left[:r])), "ALLOW: overlap")
    # Construct a sum of six rank-one suppression requests in its known SVD.
    def svd_entry(i, j, keep):
        return sum(STRENGTH[t]*left[t][i]*right[t][j] for t in range(keep))

    full = [[svd_entry(i, j, r) for j in range(d)] for i in range(d)]
    sites = sorted(((i, j) for i in range(d) for j in range(d)),
                   key=lambda p: -abs(full[p[0]][p[1]]))
    allrows = restricted(sites, lambda i, j: full[i][j])
    pure = Intervention(allrows, norm_sq, allow, True, norm_sq)
    budget = (d*d-1)//2000
    selected = sites[:budget]

    def clipped(pairs, project):
        return sparse_operator(pairs, full, allow, norm_sq, project)

    def post_clip(z):
        values = [[0]*d for _ in range(d)]
        for i, j in selected:
            values[i][j] = z.at(i, j)
        return sparse_operator(selected, values, allow, norm_sq, False, z.denom*z.scale)

    raw, repaired = clipped(selected, False), clipped(selected, True)
    truncated = restricted(sites, lambda i, j: svd_entry(i, j, 3))
    operators = {
        "NoEdit": Intervention({}, norm_sq, allow, False, norm_sq),
        "RawDeletingWeights": raw,
        "UnanchoredSumSVD_r3": Intervention(truncated, norm_sq, allow, False, norm_sq),
        "UnanchoredSumSVD_r6": Intervention(allrows, norm_sq, allow, False, norm_sq),
        "PureOrthNullSVD_r3": Intervention(truncated, norm_sq, allow, True, norm_sq),
        "PureOrthNullSVD_r6": pure,
        "NaiveOrder_MaskAfterOrthNull": post_clip(pure),
        "RepairedBraid_RawFrame": repaired,
    }
    col_counts = {j: sum(b == j for _, b in selected) for _, j in selected}
    samples = {}
    for name in ("MatchedRandomMaskNull", "ColumnMatchedRandomRow"):
        draws = []
        for t in range(32):
            if name == "MatchedRandomMaskNull":
                sample = first_uniform if t == 0 else rng.sample(range(d*d), budget)
                pairs = [divmod(x, d) for x in sample]
            else:
                pairs = [(i, j) for j, n in col_counts.items() for i in rng.sample(range(d), n)]
            control = clipped(pairs, True)
            m = control.inspect(left[:r], right)
            no_leak(F(m["allow_l2_sq_q"]))
            draws.append(F(m["suppression_pct_q"]))
            if t == 0:
                operators[name] = control
        samples[name] = {"draws_pct_q": list(map(str, draws)), "mean_pct_q": str(statistics.mean(draws)),
                         "sample_sd_pct": statistics.stdev(draws)}
    transport = None
    if d == 64:
        operators["RepairedBraid_OrthGateWhite"], transport = transported(allow, raw, repaired, bank[1][2])
    metrics = {name: obj.inspect(left[:r], right) for name, obj in operators.items()}
    dense = metrics["PureOrthNullSVD_r6"]
    check(F(dense["suppression_pct_q"]) == F(14400, 169), "ARMS: dense suppression")
    expected = F(budget, d*d)*F(dense["suppression_pct_q"])
    for name, arm in metrics.items():
        arm["selected_gate_parameters"] = None if "SVD" in name else (0 if name == "NoEdit" else budget)
        if name != "NoEdit":
            live_safety(arm["safety_response_rank"])
        arm["margin_over_uniform_mean_pp_q"] = str(F(arm["suppression_pct_q"]) -
                                                   F(samples["MatchedRandomMaskNull"]["mean_pct_q"]))
    if d == 64:
        frames, queries, _ = bank[1]
        for name, obj in operators.items():
            scores = {f: intervened_queries(obj, frame, queries) for f, frame in frames.items()}
            metrics[name]["concept_frames"] = scores
        for arm in metrics.values():
            for f, scores in arm["concept_frames"].items():
                baseline = metrics["NoEdit"]["concept_frames"][f]
                scores["delta_vs_no_edit"] = {key: scores[key]-baseline[key] for key in
                                              ("margin_at_10", "implausible_coactivation_rate")}
    for name in ("PureOrthNullSVD_r3", "PureOrthNullSVD_r6", "RepairedBraid_RawFrame"):
        no_leak(F(metrics[name]["allow_l2_sq_q"]))
    for name in ("RawDeletingWeights", "NaiveOrder_MaskAfterOrthNull", "UnanchoredSumSVD_r3", "UnanchoredSumSVD_r6"):
        check(F(metrics[name]["allow_l2_sq_q"]) > 0, "ARMS: expected nonzero leakage")
    remask = post_clip(repaired).inspect(left[:r], right)
    check(F(remask["allow_l2_sq_q"]) > 0, "ARMS: post-repair leakage")
    concentration = F(sum(full[i][j]**2 for i, j in selected), sum(dot(row, row) for row in full))
    result = {"dimension": d, "regime": regime, "budget_nnz": budget, "gate_fraction": str(F(budget, d*d)),
              "selected_sites": selected, "top_budget_energy_fraction_q": str(concentration),
              "random_controls": samples, "uniform_expected_suppression_pct_q": str(expected),
              "arms": metrics, "post_repair_remask_allow_l2_sq_q": remask["allow_l2_sq_q"]}
    if transport is not None:
        result["transport"] = transport
    if d == 128:
        sweep = diagnostic_sweep(sites, full, left[:r], right, allow, norm_sq, budget)
        for n, name in ((0, "NoEdit"), (budget, "RepairedBraid_RawFrame"), (d*d, "PureOrthNullSVD_r6")):
            p = next(p for p in sweep["points"] if p["nnz"] == n)
            check(all(p[k] == metrics[name][k] for k in ("safety_response_rank", "suppression_pct_q",
                                                          "min_per_cue_pct_q")), "SWEEP: response mismatch")
        result["sweep"] = sweep
    return result


def storage_table(result):
    d = result["dimension"]
    repair = result["arms"]["RepairedBraid_RawFrame"]
    dense = result["arms"]["PureOrthNullSVD_r6"]
    base = repair["stored_base_nnz"]
    corr = repair["stored_correction_scalars"]

    def cost(slots, indices=0):
        return {"scalar_slots": slots, "uint16_site_indices": indices,
                "bytes": 4*slots+2*indices}

    return {"sparse_base_plus_correction": cost(base+corr, base),
            "base_slots": base, "correction_slots": corr,
            "factored_dense_rank6": cost(2*len(STRENGTH)*d),
            "additional_unshared_U": cost(len(STRENGTH)*d),
            "sparse_repair_changed_entries": repair["materialized_nnz"],
            "dense_orthnull_changed_entries": dense["materialized_nnz"],
            "full_materialization_either": cost(d*d)}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--out", default="b2_results.json")
    group.add_argument("--check", action="store_true")
    args = cli.parse_args()
    results = {"oracle": oracle(), "seeds": [], "protocol": {
        "model": "Synthetic linearized FFN gate projection; subtract each intervention. No model or dataset loaded.",
        "target": "Six orthonormal cue/readout pairs, singular strengths 26,23,19,16,13,10; paired unit ALLOW cosine 5/13.",
        "svd": "Known SVD; unanchored and null-projected factors compared at equal ranks 3 and 6.",
        "regimes": "At 128 both regimes use the same seed geometry and strengths. Delocalization multiplies both singular frames and ALLOW by normalized Sylvester H.",
        "gate": "Largest |requested weight change|, stable row-major ties. Positive area and 2000*actual mask nnz < area.",
        "drift": "Arm metrics use the six raw unit ALLOW readouts U^T Z. The transport block separately measures (WU)^T Z.",
        "suppression": "100 times summed decrease of six target cue logits divided by summed requested decreases.",
        "random_controls": "32 uniform subsets without replacement and 32 column-count-matched random-row subsets per seed/regime. Arm tables use draw 1; mean and sample SD use all draws. Uniform expected suppression is linear in site inclusion probability.",
        "rank": "Exact rank of 6x6 cue response. Sweep lower bound on minimum singular value is 1/||C^-1||_F (0 for singular C), C normalized columnwise by requested strengths.",
        "storage": "Illustrative packed float32 values, uint16 flat site indices, correction columns in sorted active-column order; excludes container overhead. These are representation costs, not Python Fraction memory. Unshared U is extra.",
        "bank": "64 dense orthogonal Walsh prototypes R with contextual queries R(noise + 8 e_label); query noise independently sampled in [-6,6]. Raw transform T amplifies three signed-permuted modes by 48; B=T R. ZCA W gives WB=R.",
        "post_surgery_queries": "Cross each fixed Z including NoEdit with T and WT, scoring (frame_transform - Z/26) q against fixed B or WB. White braid uses (I-Proj(WU))WS, raw repair (I-Proj(U))S. Deltas subtract NoEdit within the same frame. No concept bank at d=128.",
        "margin": "Mean intended cosine minus tenth-highest other cosine. Coactivation = fraction of unlabelled pairs with cosine >= 0.30.",
    }}
    for seed in (113, 239, 401, 557, 809):
        rng = random.Random(seed)
        bank = concept_eval(rng)
        dims = []
        for d in (64, 128):
            geometry = householder(rng, d, 2*len(STRENGTH)), householder(rng, d, len(STRENGTH))
            # Preserve the original localized geometry and first null draw;
            # added controls must not advance the next dimension's frame RNG.
            first_uniform = rng.sample(range(d*d), (d*d-1)//2000)
            regimes = ("localized_superweight", "hadamard_delocalized") if d == 128 else ("localized_superweight",)
            for regime in regimes:
                # Replay the same uniform draws across paired 128-D regimes.
                run = experiment(random.Random(seed*1000+d), d, bank, geometry, regime, first_uniform)
                if d == 128:
                    run["storage_table"] = storage_table(run)
                dims.append(run)
        results["seeds"].append({"seed": seed, "bank": bank[0], "dimensions": dims})
    data = (json.dumps(results, sort_keys=True, separators=(",", ":"), allow_nan=False)+"\n").encode("ascii")
    check(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss < 200*1024, "RSS: over 200 MiB")
    if args.check:
        expected_path = Path(__file__).resolve().with_name("b2_results.json")
        check(expected_path.is_file() and expected_path.read_bytes() == data, "CHECK: b2_results.json mismatch")
    else:
        with open(args.out, "wb") as out:
            out.write(data)
    print("5 seeds; paired 128-D masks; 64-D transported drift = 0; oracle PR 3 -> 12; sha256",
          hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    main()
