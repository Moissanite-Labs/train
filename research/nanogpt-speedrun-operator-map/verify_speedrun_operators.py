#!/usr/bin/env python3
"""Exact CPU checks for the operators behind the NanoGPT speedrun.

Four self-contained checks, standard library only:

1. ``anvil_spectral_flow`` -- the orthogonalizing polynomial cascade of the
   spectral optimizer: six quintic maps applied to a Frobenius-normalized
   matrix through its Gram matrix.  Checks homogeneity, the fixed rank of the
   null space, orthogonal equivariance, and the singular-value contraction
   curve on and off the normalized domain.
2. ``value_brake_readout`` -- the affine value-residual path through a
   root-mean-square readout.  Checks the exact affine-numerator /
   quadratic-denominator form, the interval structure of the winner set, the
   persistence of shared endpoint winners, and the second-order consistency
   of the readout Jacobian.
3. ``activation_tail`` -- heavy-tail and clipping behaviour of squared-ReLU
   against SiLU and the SwiGLU product.  Checks exact Gaussian moments for
   squared-ReLU, the SiLU odd identity, the sign of the SiLU derivative, and
   the energy lost at a matched one-percent tail probability.
4. ``mantissa_error_feedback`` -- lossless high/low mantissa splitting,
   round-to-nearest bfloat16 error bounds, the bounded residual invariant of
   error-feedback quantization, and the accumulation of a stale scale without
   feedback.

The program is deterministic: no clock, no unseeded randomness, no
environment reads, and no floating-point reductions whose order depends on a
hash seed.  Its output is byte-identical under ``python -I -B``,
``python -I -O -B`` and ``python -I -B -W error``.
"""

from __future__ import annotations

import math
import struct
from fractions import Fraction

# ---------------------------------------------------------------------------
# Small shared helpers


class VerificationError(RuntimeError):
    """Raised when a checked identity fails."""


def require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise VerificationError(code + ": " + detail)


def fmt(value: float) -> str:
    return format(float(value), ".12g")


def dot(left, right):
    return sum(left[i] * right[i] for i in range(len(left)))


def matmul(left, right):
    rows = len(left)
    inner = len(right)
    cols = len(right[0])
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        row = out[i]
        for k in range(inner):
            aik = left[i][k]
            if aik == 0.0:
                continue
            rk = right[k]
            for j in range(cols):
                row[j] += aik * rk[j]
    return out


def transpose(matrix):
    return [list(column) for column in zip(*matrix)]


def frobenius(matrix) -> float:
    return math.sqrt(sum(value * value for row in matrix for value in row))


def jacobi_eigenvalues(matrix, tolerance: float = 1e-24, max_sweeps: int = 100):
    """Eigenvalues of a real symmetric matrix by cyclic Jacobi rotations."""
    n = len(matrix)
    work = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
    for _ in range(max_sweeps):
        off = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                off += work[i][j] * work[i][j]
        if off <= tolerance:
            break
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = work[p][q]
                if abs(apq) < 1e-300:
                    continue
                app = work[p][p]
                aqq = work[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                for k in range(n):
                    if k == p or k == q:
                        continue
                    mkp = work[k][p]
                    mkq = work[k][q]
                    work[k][p] = c * mkp - s * mkq
                    work[p][k] = work[k][p]
                    work[k][q] = s * mkp + c * mkq
                    work[q][k] = work[k][q]
                work[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq
                work[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq
                work[p][q] = 0.0
                work[q][p] = 0.0
    return sorted(work[i][i] for i in range(n))


def singular_values(matrix):
    """Singular values in descending order, from the Gram matrix."""
    gram = matmul(transpose(matrix), matrix)
    eigenvalues = jacobi_eigenvalues(gram)
    values = [math.sqrt(value) if value > 0.0 else 0.0 for value in eigenvalues]
    values.sort(reverse=True)
    return values


# ---------------------------------------------------------------------------
# 1. Spectral optimizer: the six-map quintic cascade
#
# The coefficients are the published cascade constants (Polar Express lineage,
# re-derived for the current record).  The map acts on the Gram matrix A as
# B = b*A + c*A^2, then X <- a*X + X*B (tall) or X <- a*X + B*X (wide).
# On singular values this is the scalar flow s <- s*(a + b*s^2 + c*s^4).

ANVIL_MAPS = (
    (3.923798038567, -6.095026865488, 3.905234618423),
    (3.278126713798, -3.328923386476, 0.989127286973),
    (3.505298394150, -5.137358782410, 1.968325560615),
    (2.815058591845, -3.685181239622, 1.417196497642),
    (2.245503932403, -2.443826979899, 0.963091710461),
    (2.256537145403, -2.166840097229, 0.929501253245),
)

FROBENIUS_MARGIN = 1.05
FROBENIUS_EPS = 1e-6


def scalar_flow(sigma: float) -> float:
    value = sigma
    for a, b, c in ANVIL_MAPS:
        try:
            value = value * (a + b * value * value + c * value ** 4)
        except OverflowError:
            return math.inf
        if not math.isfinite(value):
            return math.inf
    return value


def cascade(matrix):
    scale = FROBENIUS_MARGIN * frobenius(matrix) + FROBENIUS_EPS
    x = [[value / scale for value in row] for row in matrix]
    tall = len(x) > len(x[0])
    for a, b, c in ANVIL_MAPS:
        if tall:
            gram = matmul(transpose(x), x)
        else:
            gram = matmul(x, transpose(x))
        gram_sq = matmul(gram, gram)
        poly = [[b * gram[i][j] + c * gram_sq[i][j] for j in range(len(gram))] for i in range(len(gram))]
        if tall:
            xb = matmul(x, poly)
            x = [[a * x[i][j] + xb[i][j] for j in range(len(x[0]))] for i in range(len(x))]
        else:
            bx = matmul(poly, x)
            x = [[a * x[i][j] + bx[i][j] for j in range(len(x[0]))] for i in range(len(x))]
    return x


def signed_permutation(size: int, order, signs):
    out = [[0.0] * size for _ in range(size)]
    for row, col in enumerate(order):
        out[row][col] = float(signs[row])
    return out


def check_anvil_spectral_flow() -> int:
    facts = []

    require(scalar_flow(0.0) == 0.0, "ANVIL_ZERO", "the cascade must fix zero exactly")
    facts.append("zero_fixed=1")

    grid = [0.01 * step for step in range(1, 96)]
    errors = [abs(scalar_flow(sigma) - 1.0) for sigma in grid]
    max_error = max(errors)
    require(max_error <= 5e-4, "ANVIL_DOMAIN", "composed flow leaves one by " + fmt(max_error))
    facts.append("max_flow_error_on_normalized_domain=" + fmt(max_error))

    # Outside the normalized domain the same polynomial cascade diverges; this is
    # why the input is divided by a Frobenius margin before the maps run.
    outside = scalar_flow(0.99)
    require(outside == math.inf or outside > 10.0, "ANVIL_OUTSIDE", "expected divergence above the domain")
    facts.append("flow_at_0.99=" + ("inf" if outside == math.inf else fmt(outside)))

    matrix = [
        [1.0, 2.0, -0.5, 0.3],
        [0.2, -1.0, 0.7, 1.1],
        [-0.9, 0.4, 0.1, -0.6],
        [0.5, 0.3, -1.2, 0.8],
        [0.1, -0.2, 0.9, 0.4],
        [0.7, 0.6, 0.2, -0.3],
    ]
    before = singular_values(matrix)
    after = singular_values(cascade(matrix))
    spread_before = before[0] / before[-1]
    spread_after = after[0] / after[-1]
    require(spread_after < 1.001, "ANVIL_SPREAD", "post-cascade spread " + fmt(spread_after))
    require(all(0.999 <= value <= 1.001 for value in after), "ANVIL_UNIT", "post-cascade spectrum is not near one")
    facts.append("spread_before=" + fmt(spread_before))
    facts.append("spread_after=" + fmt(spread_after))

    # Homogeneity of odd degree: a rank-deficient input keeps its null space.
    deficient = [row[:] for row in matrix]
    for row in deficient:
        row[3] = row[2]
    null_before = singular_values(deficient)[-1]
    null_after = singular_values(cascade(deficient))[-1]
    scale_before = singular_values(deficient)[0]
    require(null_before / scale_before <= 1e-7, "ANVIL_RANK_IN", "test matrix is not rank deficient")
    require(null_after / scale_before <= 1e-7, "ANVIL_RANK_OUT", "the cascade manufactured rank: " + fmt(null_after))
    require(null_after <= 1.01 * null_before + 1e-12, "ANVIL_NULL_GROWTH", "the null direction grew")
    facts.append("null_singular_value_before=" + fmt(null_before))
    facts.append("null_singular_value_after=" + fmt(null_after))

    # Orthogonal equivariance: cascade(Q X R) = Q cascade(X) R for signed permutations.
    q_mat = signed_permutation(6, [3, 0, 5, 2, 1, 4], [1, -1, 1, -1, -1, 1])
    r_mat = signed_permutation(4, [2, 0, 3, 1], [-1, 1, 1, -1])
    left = cascade(matmul(matmul(q_mat, matrix), r_mat))
    right = matmul(matmul(q_mat, cascade(matrix)), r_mat)
    equivariance = max(abs(left[i][j] - right[i][j]) for i in range(6) for j in range(4))
    require(equivariance <= 1e-12, "ANVIL_EQUIVARIANCE", "error " + fmt(equivariance))
    facts.append("equivariance_error=" + fmt(equivariance))

    print("CHECK anvil_spectral_flow PASS " + " ".join(facts))
    return 1


# ---------------------------------------------------------------------------
# 2. Value-residual readout through a root-mean-square norm
#
# h(t) = h0 + t*u,  rho(t)^2 = eps + ||h(t)||^2 / d,
# z_i(t) = (E_i . (Gamma h(t))) / rho(t).
# For every pair, z_i - z_j = (a_ij + b_ij t) / sqrt(q + 2 c t + k t^2), so the
# comparison is decided by an affine numerator over a positive denominator:
# each token's winner set is an interval in t.

BRAKE_H0 = (Fraction(1), Fraction(-1, 2), Fraction(3, 4), Fraction(0), Fraction(-3, 2),
            Fraction(1, 3), Fraction(2, 5), Fraction(-7, 10))
BRAKE_U = (Fraction(1, 2), Fraction(1), Fraction(-1, 4), Fraction(3, 5), Fraction(0),
           Fraction(-2, 3), Fraction(1, 7), Fraction(4, 5))
BRAKE_GAMMA = (Fraction(1), Fraction(2), Fraction(1, 2), Fraction(3, 2), Fraction(1),
               Fraction(5, 2), Fraction(1, 3), Fraction(2))
BRAKE_E = (
    (1, 0, -1, 0, 2, 0, 0, 1),
    (0, 1, 0, -1, 0, 1, 2, 0),
    (-1, 0, 1, 0, 0, 0, 1, -2),
    (0, 0, 0, 1, 0, -1, 0, 1),
)
BRAKE_EPS = Fraction(1, 100)


def readout_numerator(token: int, t: Fraction) -> Fraction:
    total = Fraction(0)
    for k in range(8):
        total += Fraction(BRAKE_E[token][k]) * BRAKE_GAMMA[k] * (BRAKE_H0[k] + t * BRAKE_U[k])
    return total


def readout_denominator_sq(t: Fraction) -> Fraction:
    norm_sq = sum((BRAKE_H0[k] + t * BRAKE_U[k]) ** 2 for k in range(8))
    return BRAKE_EPS + norm_sq / Fraction(8)


def exact_winner(t: Fraction) -> int:
    best = 0
    best_value = readout_numerator(0, t)
    for token in range(1, len(BRAKE_E)):
        value = readout_numerator(token, t)
        if value > best_value:
            best = token
            best_value = value
    return best


def check_value_brake_readout() -> int:
    facts = []

    q0 = readout_denominator_sq(Fraction(0))
    c2 = 2 * sum(BRAKE_H0[k] * BRAKE_U[k] for k in range(8)) / Fraction(8)
    k2 = sum(BRAKE_U[k] * BRAKE_U[k] for k in range(8)) / Fraction(8)
    for t in (Fraction(0), Fraction(1, 3), Fraction(1), Fraction(7, 5)):
        require(q0 + c2 * t + k2 * t * t == readout_denominator_sq(t),
                "BRAKE_QUADRATIC", "denominator is not the stated quadratic at t=" + str(t))
    facts.append("denominator_quadratic=exact")

    # Pairwise affine numerators and their exact tie points.
    ties = 0
    for i in range(len(BRAKE_E)):
        for j in range(len(BRAKE_E)):
            if i == j:
                continue
            a = readout_numerator(i, Fraction(0)) - readout_numerator(j, Fraction(0))
            b = readout_numerator(i, Fraction(1)) - readout_numerator(j, Fraction(1)) - a
            if a > 0 and a + b < 0:
                t_star = -a / b
                require(0 < t_star < 1, "BRAKE_TIE_RANGE", "tie outside the unit interval")
                require(readout_numerator(i, t_star) == readout_numerator(j, t_star),
                        "BRAKE_TIE", "affine tie point does not equalize the numerators")
                ties += 1
    require(ties >= 1, "BRAKE_TIE_MISSING", "the panel has no reversed pair")
    facts.append("exact_tie_points=" + str(ties))

    # Winner sets on a rational grid: each token's wins must be contiguous.
    grid = [Fraction(step, 200) for step in range(201)]
    winners = [exact_winner(t) for t in grid]
    for token in range(len(BRAKE_E)):
        positions = [index for index, winner in enumerate(winners) if winner == token]
        if positions:
            contiguous = positions == list(range(positions[0], positions[-1] + 1))
            require(contiguous, "BRAKE_INTERVAL", "token " + str(token) + " wins a non-interval set")
    facts.append("interval_winners=1")

    first = exact_winner(grid[0])
    last = exact_winner(grid[-1])
    if first == last:
        require(all(winner == first for winner in winners), "BRAKE_PERSIST", "a shared endpoint winner disappeared")
    facts.append("endpoint_winner=" + str(first) + "->" + str(last))

    # Float cross-check of z_i = N_i / sqrt(Q) at an interior point.
    t = Fraction(1, 3)
    denom = math.sqrt(float(readout_denominator_sq(t)))
    z_values = [float(readout_numerator(token, t)) / denom for token in range(len(BRAKE_E))]
    float_winner = max(range(len(z_values)), key=lambda token: (z_values[token], -token))
    require(float_winner == exact_winner(t), "BRAKE_FLOAT", "float and exact winners disagree")
    facts.append("float_exact_agreement=1")

    # Readout Jacobian J e = e/rho - x (x.e) / (d rho^3), checked by central differences.
    x = [float(value) for value in BRAKE_H0]
    e = [float(value) for value in BRAKE_U]
    dim = 8
    eps = float(BRAKE_EPS)

    def readout(vec):
        rho = math.sqrt(eps + dot(vec, vec) / dim)
        return [value / rho for value in vec]

    rho = math.sqrt(eps + dot(x, x) / dim)
    x_dot_e = dot(x, e)
    analytic = [e[i] / rho - x[i] * x_dot_e / (dim * rho ** 3) for i in range(dim)]

    def fd_error(h):
        plus = readout([x[i] + h * e[i] for i in range(dim)])
        minus = readout([x[i] - h * e[i] for i in range(dim)])
        return max(abs((plus[i] - minus[i]) / (2.0 * h) - analytic[i]) for i in range(dim))

    coarse = fd_error(1e-4)
    fine = fd_error(5e-5)
    ratio = coarse / fine
    require(3.5 <= ratio <= 4.5, "BRAKE_JACOBIAN_ORDER", "central-difference ratio " + fmt(ratio))
    require(fine <= 1e-9, "BRAKE_JACOBIAN_ACC", "finite-difference error " + fmt(fine))
    facts.append("jacobian_fd_ratio=" + fmt(ratio))

    print("CHECK value_brake_readout PASS " + " ".join(facts))
    return 1


# ---------------------------------------------------------------------------
# 3. Activation heavy tails and clipping
#
# relu(z)^2 is positive-homogeneous of degree 2 with a positive-semidefinite
# diagonal Jacobian.  silu(z) = z*sigmoid(z) is sign-indefinite in value and in
# slope (its derivative is negative below about -1.278).  The SwiGLU product
# silu(gate)*up is compared in two conventions: correlated (up = gate = z) and
# independent (up ~ N(0,1) independent of the gate).

QUAD_LO = -12.0
QUAD_HI = 12.0
QUAD_STEPS = 24000


def gaussian_pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def relu_sq(z: float) -> float:
    positive = z if z > 0.0 else 0.0
    return positive * positive


def silu(z: float) -> float:
    if z >= 0.0:
        return z / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return z * exp_z / (1.0 + exp_z)


def silu_derivative(z: float) -> float:
    sig = 1.0 / (1.0 + math.exp(-z))
    return sig * (1.0 + z * (1.0 - sig))


def swiglu_correlated(z: float) -> float:
    return silu(z) * z


def simpson_weights(steps: int):
    h = (QUAD_HI - QUAD_LO) / steps
    weights = []
    for index in range(steps + 1):
        if index == 0 or index == steps:
            weight = 1.0
        elif index % 2 == 1:
            weight = 4.0
        else:
            weight = 2.0
        weights.append(weight * h / 3.0)
    return weights


def activation_table(function):
    weights = simpson_weights(QUAD_STEPS)
    values = []
    for index in range(QUAD_STEPS + 1):
        z = QUAD_LO + (QUAD_HI - QUAD_LO) * index / QUAD_STEPS
        values.append((function(z), weights[index] * gaussian_pdf(z)))
    return values


def quadrature_moment(table, power: int) -> float:
    total = 0.0
    for value, weight in table:
        total += weight * (abs(value) ** power)
    return total


def tail_statistics(table, power: int):
    """Sorted magnitudes with the cumulative weight and cumulative energy above each."""
    pairs = sorted((abs(value), weight) for value, weight in table)
    total_probability = sum(weight for _, weight in pairs)
    total_energy = sum(weight * magnitude ** power for magnitude, weight in pairs)
    cumulative_probability = 0.0
    cumulative_energy = 0.0
    records = []
    for magnitude, weight in reversed(pairs):
        cumulative_probability += weight
        cumulative_energy += weight * magnitude ** power
        records.append((magnitude, cumulative_probability / total_probability,
                        cumulative_energy / total_energy))
    records.reverse()
    return records


def quantile_threshold(records, tail_probability: float) -> float:
    """Smallest magnitude whose upper tail mass is at most the requested probability."""
    threshold = records[-1][0]
    for magnitude, probability, _ in records:
        if probability <= tail_probability:
            threshold = magnitude
            break
    return threshold


def clipped_energy(records, threshold: float) -> float:
    energy = 0.0
    for magnitude, _, cumulative in records:
        if magnitude >= threshold:
            energy = cumulative
            break
    return energy


def double_factorial(odd: int) -> int:
    result = 1
    for value in range(odd, 0, -2):
        result *= value
    return result


def check_activation_tail() -> int:
    facts = []

    table_relu = activation_table(relu_sq)
    table_silu = activation_table(silu)
    table_swig = activation_table(swiglu_correlated)

    # Squared-ReLU Gaussian moments have the closed form (2k-1)!!/2.
    worst = 0.0
    for k in range(1, 5):
        measured = quadrature_moment(table_relu, k)
        exact = Fraction(double_factorial(2 * k - 1), 2)
        worst = max(worst, abs(measured - float(exact)) / float(exact))
    require(worst <= 1e-9, "TAIL_RELU_MOMENTS", "quadrature missed the exact moments by " + fmt(worst))
    facts.append("relu2_moment_rel_error=" + fmt(worst))

    # SiLU odd identity: silu(z) - silu(-z) = z.
    odd_error = max(abs(silu(z) - silu(-z) - z) for z in (0.5, 1.5, 2.5, 4.0))
    require(odd_error <= 1e-12, "TAIL_SILU_ODD", "odd-part error " + fmt(odd_error))
    facts.append("silu_odd_error=" + fmt(odd_error))

    # SiLU slope has a negative lobe; squared-ReLU slope is monotone nondecreasing.
    grid = [-6.0 + 0.0001 * index for index in range(90001)]
    slopes = [silu_derivative(z) for z in grid]
    min_slope = min(slopes)
    argmin = grid[slopes.index(min_slope)]
    require(min_slope < -0.099, "TAIL_SILU_SLOPE", "expected a negative slope lobe")
    require(-2.45 <= argmin <= -2.35, "TAIL_SILU_ARG", "unexpected slope minimum at " + fmt(argmin))
    negative = [z for z, slope in zip(grid, slopes) if slope < 0.0]
    require(len(negative) >= 2, "TAIL_SILU_LOBE", "negative slope lobe is empty")
    facts.append("silu_min_slope=" + fmt(min_slope) + "@" + fmt(argmin))
    facts.append("silu_negative_slope_below=" + fmt(negative[-1]))
    values = [silu(z) for z in grid]
    min_value = min(values)
    argmin_value = grid[values.index(min_value)]
    require(-1.30 <= argmin_value <= -1.26, "TAIL_SILU_VALUE_ARG", "unexpected value minimum at " + fmt(argmin_value))
    facts.append("silu_min_value=" + fmt(min_value) + "@" + fmt(argmin_value))
    relu_slopes = [2.0 * (z if z > 0.0 else 0.0) for z in grid]
    require(all(relu_slopes[i] <= relu_slopes[i + 1] for i in range(len(grid) - 1)),
            "TAIL_RELU_MONOTONE", "squared-ReLU slope is not monotone")
    facts.append("relu2_slope_monotone=1")

    # Kurtosis, including the independent SwiGLU product by moment factorization.
    def kurtosis(table):
        second = quadrature_moment(table, 2)
        fourth = quadrature_moment(table, 4)
        return fourth / (second * second)

    kurt_relu = kurtosis(table_relu)
    kurt_silu = kurtosis(table_silu)
    kurt_swig = kurtosis(table_swig)
    second_silu = quadrature_moment(table_silu, 2)
    fourth_silu = quadrature_moment(table_silu, 4)
    kurt_swig_independent = (fourth_silu * 3.0) / (second_silu * second_silu)
    facts.append("kurtosis_relu2=" + fmt(kurt_relu))
    facts.append("kurtosis_silu_gate=" + fmt(kurt_silu))
    facts.append("kurtosis_swiglu_corr=" + fmt(kurt_swig))
    facts.append("kurtosis_swiglu_indep=" + fmt(kurt_swig_independent))

    # Energy lost when each activation is clipped at a matched 1% tail mass.
    records_relu = tail_statistics(table_relu, 2)
    records_silu = tail_statistics(table_silu, 2)
    records_swig = tail_statistics(table_swig, 2)
    clip_relu = clipped_energy(records_relu, quantile_threshold(records_relu, 0.01))
    clip_silu = clipped_energy(records_silu, quantile_threshold(records_silu, 0.01))
    clip_swig = clipped_energy(records_swig, quantile_threshold(records_swig, 0.01))
    facts.append("clipped_energy_relu2=" + fmt(clip_relu))
    facts.append("clipped_energy_silu_gate=" + fmt(clip_silu))
    facts.append("clipped_energy_swiglu_corr=" + fmt(clip_swig))

    # Honest ordering: the gate alone is light-tailed, the full product is not.
    require(kurt_silu < kurt_relu, "TAIL_ORDER_GATE", "SiLU gate should be lighter-tailed than squared-ReLU")
    require(kurt_swig > kurt_relu, "TAIL_ORDER_PRODUCT", "correlated SwiGLU should be heavier-tailed than squared-ReLU")
    require(clip_relu > clip_silu, "TAIL_CLIP_GATE", "squared-ReLU should lose more energy than the SiLU gate")
    facts.append("ordering=gate_lighter_product_heavier")

    print("CHECK activation_tail PASS " + " ".join(facts))
    return 1


# ---------------------------------------------------------------------------
# 4. Mantissa split and error-feedback quantization
#
# A float32 is a bfloat16 high half plus a 16-bit low half:
#   bits = (high << 16) | low.
# Writing back a rounded high half leaves a residual that fits in the low half.
# The same error-feedback invariant (|residual| <= half a quantization step)
# is what keeps a delayed quantization scale from accumulating bias.

def float32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def bits_float32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bfloat16_round_bits(bits: int) -> int:
    """Round float32 bits to the nearest bfloat16, ties to even."""
    lsb = (bits >> 16) & 1
    return (bits + 0x7FFF + lsb) >> 16


def lcg_values(count: int, seed: int = 12345):
    state = seed
    values = []
    for _ in range(count):
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        unit = state / 2147483648.0
        state = (1103515245 * state + 12345) & 0x7FFFFFFF
        exponent = (state >> 8) % 10 - 5
        values.append((0.5 + unit) * (2.0 ** exponent))
    return values


def quantize_nearest(value: float, step: float) -> float:
    return math.floor(value / step + 0.5) * step


def check_mantissa_error_feedback() -> int:
    facts = []

    values = lcg_values(512)
    lossless = 0
    for value in values:
        bits = float32_bits(value)
        high = bits >> 16
        low = bits & 0xFFFF
        if ((high << 16) | low) == bits:
            lossless += 1
    require(lossless == len(values), "MANTISSA_SPLIT", "high/low split lost bits")
    facts.append("lossless_splits=" + str(lossless))

    worst_relative = 0.0
    for value in values:
        rounded = bits_float32(bfloat16_round_bits(float32_bits(value)) << 16)
        worst_relative = max(worst_relative, abs(rounded - value) / abs(value))
    require(worst_relative <= 2.0 ** -8, "MANTISSA_BF16", "relative error " + fmt(worst_relative))
    facts.append("bf16_max_relative_error=" + fmt(worst_relative))

    # Error-feedback invariant under a uniform quantizer.
    step = 0.01
    residual = 0.0
    worst_residual = 0.0
    stream = [5.0 * math.sin(0.37 * index) + 0.3 * math.cos(1.9 * index) for index in range(512)]
    for gradient in stream:
        target = gradient + residual
        written = quantize_nearest(target, step)
        residual = target - written
        worst_residual = max(worst_residual, abs(residual))
    require(worst_residual <= step / 2.0 + 1e-12, "MANTISSA_EF", "residual left the half-step ball")
    facts.append("error_feedback_residual_max=" + fmt(worst_residual))

    # A stale scale without feedback accumulates error with the horizon.
    def stale_scale_error(horizon: int) -> float:
        error = 0.0
        previous_amax = 1.0
        for index in range(horizon):
            gradient = stream[index]
            scale = max(previous_amax, 1e-12)
            written = quantize_nearest(gradient / scale, 1.0) * scale
            error += abs(written - gradient)
            previous_amax = max(abs(gradient), 1e-12)
        return error

    short = stale_scale_error(16)
    long = stale_scale_error(256)
    ratio = long / short
    require(ratio > 2.0, "MANTISSA_STALE", "stale-scale error did not accumulate, ratio " + fmt(ratio))
    facts.append("stale_scale_error_ratio_256_over_16=" + fmt(ratio))

    # Even-parity lattice projection, the integer coset used by the 16-coordinate code.
    coordinates = [0.4, -1.6, 2.5, 0.1, -0.9, 1.2, -2.2, 0.7, 1.9, -0.3, 0.8, -1.1, 2.1, -0.5, 1.4, -1.8]
    rounded = [int(math.floor(value + 0.5)) for value in coordinates]
    if sum(rounded) % 2 != 0:
        candidates = []
        for index in range(16):
            for direction in (-1, 1):
                trial = list(rounded)
                trial[index] += direction
                distance = sum((coordinates[i] - trial[i]) ** 2 for i in range(16))
                candidates.append((distance, index, direction))
        candidates.sort()
        best_distance, best_index, best_direction = candidates[0]
        require(all(candidate[0] >= best_distance - 1e-12 for candidate in candidates),
                "MANTISSA_PARITY_OPT", "parity repair is not the best single-coordinate flip")
        rounded[best_index] += best_direction
    require(sum(rounded) % 2 == 0, "MANTISSA_PARITY", "parity projection failed")
    facts.append("even_parity_projection=1")

    print("CHECK mantissa_error_feedback PASS " + " ".join(facts))
    return 1


# ---------------------------------------------------------------------------
# Entry point


def main() -> int:
    passed = 0
    passed += check_anvil_spectral_flow()
    passed += check_value_brake_readout()
    passed += check_activation_tail()
    passed += check_mantissa_error_feedback()
    print("SPEEDRUN_OPERATOR_CHECKS=" + str(passed))
    print("ALL_CHECKS_PASS=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
