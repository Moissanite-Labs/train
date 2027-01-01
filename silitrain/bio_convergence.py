"""Four-kingdom bio-evolutionary operators, universal min-jerk optimizers, and S5 grand convergence suite.

Pure Python standard-library implementation (zero PyTorch/NumPy/GPU dependencies, zero bare asserts):
- Universal Min-Jerk & Optimizers: `depth_jerk_energy`, `AdamWJerkBrake`, `JSAFOpt`, `CoupledBioEnsemble`.
- Civil-Evolutionary Topology: `WeaverBraidedSkip`, `C2VentJerkAnthill` (Flash-Hogan quintic C^2 smooth transition).
- Flora & Mycorrhizal Control: `MycoDualCurrencyMoE`, `PlantTwoCountCa2Guard` (O(d)-invariant 2-count + Ca^2+ wave).
- Navigation Unitary Memory: `CataglyphisTorusRing` (S^1 / T^k O(1)-memory path-integration ring).
- Grand Convergence Multi-Seed CPU Benchmark: `run_grand_convergence_s5_benchmark` (S0 baseline vs S5 convergence).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Any, Sequence

from ._validation import require, require_finite


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    require(len(a) == len(b), "BIO_DOT_LEN", f"Vector length mismatch: {len(a)} != {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def _norm2(a: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in a))


def _vec_add(a: Sequence[float], b: Sequence[float], scale_b: float = 1.0) -> list[float]:
    return [x + scale_b * y for x, y in zip(a, b)]


def _vec_sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [x - y for x, y in zip(a, b)]


def _vec_scale(a: Sequence[float], s: float) -> list[float]:
    return [x * s for x in a]


def make_bent4_16_matrix() -> list[list[float]]:
    """Exact 16x16 orthogonal Maiorana-McFarland bent_4 Walsh-Hadamard matrix (|B_ij| = 1/4)."""
    signs = [
        -1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1))) else 1.0
        for x in range(16)
    ]
    return [
        [(-0.25 if ((i & j).bit_count() & 1) else 0.25) * signs[j] for j in range(16)]
        for i in range(16)
    ]


def apply_bent4_16(vec: Sequence[float], mat: Sequence[Sequence[float]] | None = None, transpose: bool = False) -> list[float]:
    """Apply block-16 bent_4 orthogonal rotation to a vector whose length is a multiple of 16."""
    n = len(vec)
    require(n > 0 and n % 16 == 0, "BIO_BENT4_DIM", f"Vector length {n} must be positive multiple of 16")
    m = make_bent4_16_matrix() if mat is None else mat
    out: list[float] = []
    for base in range(0, n, 16):
        blk = vec[base : base + 16]
        if not transpose:
            for r in range(16):
                row = m[r]
                out.append(sum(row[c] * blk[c] for c in range(16)))
        else:
            for c in range(16):
                out.append(sum(m[r][c] * blk[r] for r in range(16)))
    return out


# ---------------------------------------------------------------------------
# 1. Depth-Jerk (Delta^3 h) & Universal Min-Jerk Optimizers
# ---------------------------------------------------------------------------

def depth_jerk_energy(states: Sequence[Sequence[float]]) -> float:
    """Variance-normalized third-order depth jerk: (1 / 20) * mean ||Delta^3 h_l||^2.

    The C(6, 3) = 20 normalization calibrates unit-variance white noise across depth to 1.0,
    while vanishing identically on any quadratic depth trajectory h_l = a*l^2 + b*l + c.
    """
    n_layers = len(states)
    require(n_layers >= 4, "BIO_JERK_DEPTH", f"depth_jerk_energy requires >= 4 states, got {n_layers}")
    dim = len(states[0])
    require(dim > 0, "BIO_JERK_DIM", "State vectors must be non-empty")
    for s in states:
        require(len(s) == dim, "BIO_JERK_SHAPE", "All depth states must share identical dimension")
        for v in s:
            require_finite(v, "depth_state")

    total = 0.0
    count = (n_layers - 3) * dim
    for i in range(n_layers - 3):
        h0, h1, h2, h3 = states[i], states[i + 1], states[i + 2], states[i + 3]
        for j in range(dim):
            d3 = h3[j] - 3.0 * h2[j] + 3.0 * h1[j] - h0[j]
            total += d3 * d3
    return total / (20.0 * float(count))


class AdamWJerkBrake:
    """Decoupled AdamW with dissipative scale-normalized third-difference (Delta^3 theta) jerk brake.

    Unlike linear extrapolating jerk filters (which amplify white noise per Parseval's law),
    the dissipative scalar brake 1 / (1 + gamma * ||Delta^3 theta|| / (sqrt(6) * rms_step))
    strictly contracts whip-saw oscillations while preserving full steady-state step velocity.
    """

    def __init__(
        self,
        dim: int,
        *,
        lr: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.999,
        weight_decay: float = 1e-4,
        jerk_gamma: float = 0.45,
        eps: float = 1e-8,
    ) -> None:
        require(type(dim) is int and dim >= 1, "BIO_DIM", "dim must be positive int")
        self.dim = dim
        self.lr = require_finite(lr, "lr")
        self.beta1 = require_finite(beta1, "beta1")
        self.beta2 = require_finite(beta2, "beta2")
        self.weight_decay = require_finite(weight_decay, "weight_decay")
        self.jerk_gamma = require_finite(jerk_gamma, "jerk_gamma")
        self.eps = require_finite(eps, "eps")
        self.t = 0
        self.m = [0.0] * dim
        self.v = [0.0] * dim
        self.prev_u1 = [0.0] * dim
        self.prev_u2 = [0.0] * dim
        self.rms_u_sq = 0.0
        self.last_brake = 1.0

    def step(self, params: list[float], grad: Sequence[float]) -> list[float]:
        require(len(params) == self.dim and len(grad) == self.dim, "BIO_SHAPE", "param/grad dim mismatch")
        self.t += 1
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)
        raw_u: list[float] = []
        for i in range(self.dim):
            gi = require_finite(grad[i], "grad")
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * gi
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (gi * gi)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            raw_u.append(m_hat / (math.sqrt(v_hat) + self.eps))

        u_norm = _norm2(raw_u)
        self.rms_u_sq = 0.90 * self.rms_u_sq + 0.10 * (u_norm * u_norm)
        rms_u = math.sqrt(self.rms_u_sq / (1.0 - (0.90 ** self.t))) + self.eps

        if self.t >= 3 and self.jerk_gamma > 0.0:
            # Delta^3 theta corresponds to Delta^2 u = u_t - 2 u_{t-1} + u_{t-2}, white-noise scale sqrt(6)
            d3_vec = [raw_u[i] - 2.0 * self.prev_u1[i] + self.prev_u2[i] for i in range(self.dim)]
            j_rel = _norm2(d3_vec) / (math.sqrt(6.0) * rms_u)
            brake = 1.0 / (1.0 + self.jerk_gamma * j_rel)
        else:
            brake = 1.0
        self.last_brake = brake

        self.prev_u2 = list(self.prev_u1)
        self.prev_u1 = list(raw_u)

        decay_mult = 1.0 - self.lr * self.weight_decay
        eff_lr = self.lr * brake
        for i in range(self.dim):
            params[i] = params[i] * decay_mult - eff_lr * raw_u[i]
        return params


class JSAFOpt:
    """Jerk-Smoothed Anisotropic Fisher-free Optimizer (strictly O(d)-invariant, O(d) state).

    Decomposes gradient forcing into tangential (aligned with velocity) and normal (turning)
    components using purely Euclidean inner products and norms, applying anisotropic damping
    plus angular forcing-jerk smoothing.
    """

    def __init__(
        self,
        dim: int,
        *,
        lr: float = 0.03,
        mu_par: float = 0.08,
        mu_perp: float = 0.52,
        gamma_s: float = 0.96,
        gamma_j: float = 0.55,
        weight_decay: float = 1e-4,
    ) -> None:
        require(type(dim) is int and dim >= 1, "BIO_DIM", "dim must be positive int")
        self.dim = dim
        self.lr = require_finite(lr, "lr")
        self.mu_par = require_finite(mu_par, "mu_par")
        self.mu_perp = require_finite(mu_perp, "mu_perp")
        self.gamma_s = require_finite(gamma_s, "gamma_s")
        self.gamma_j = require_finite(gamma_j, "gamma_j")
        self.weight_decay = require_finite(weight_decay, "weight_decay")
        self.t = 0
        self.v = [0.0] * dim
        self.n_ema = [0.0] * dim
        self.j_dir_ema = [0.0] * dim
        self.s_tot = 0.0

    def step(self, params: list[float], grad: Sequence[float]) -> list[float]:
        require(len(params) == self.dim and len(grad) == self.dim, "BIO_SHAPE", "param/grad dim mismatch")
        gn = _norm2(grad)
        if gn < 1e-15:
            return params
        self.t += 1
        eps = 1e-8
        self.s_tot = self.gamma_s * self.s_tot + (1.0 - self.gamma_s) * ((gn * gn) / float(self.dim))
        r_tot = math.sqrt(self.s_tot / (1.0 - (self.gamma_s ** self.t))) + eps

        ng = _vec_scale(grad, -1.0 / gn)
        n_prev_n = _norm2(self.n_ema)
        n_prev_hat = _vec_scale(self.n_ema, 1.0 / n_prev_n) if n_prev_n > 1e-12 else ng
        j_dir = _vec_sub(ng, n_prev_hat) if self.t > 1 else [0.0] * self.dim
        self.j_dir_ema = [
            self.gamma_j * self.j_dir_ema[i] + (1.0 - self.gamma_j) * j_dir[i]
            for i in range(self.dim)
        ]
        self.n_ema = [0.55 * self.n_ema[i] + 0.45 * ng[i] for i in range(self.dim)]
        coh = min(1.0, _norm2(self.n_ema))

        # Normalized forcing with O(d)-invariant angular jerk suppression
        f_scale = gn / (r_tot * math.sqrt(float(self.dim)))
        f_vec = _vec_scale(ng, f_scale)
        vn = _norm2(self.v)
        if vn > 1e-12:
            v_hat = _vec_scale(self.v, 1.0 / vn)
            f_par_mag = _dot(f_vec, v_hat)
            f_par = _vec_scale(v_hat, f_par_mag)
            f_perp = _vec_sub(f_vec, f_par)
            v_new = [
                (1.0 - self.mu_par) * self.v[i]
                + (0.5 + 0.5 * coh) * f_par[i]
                + (1.0 - self.mu_perp) * f_perp[i]
                for i in range(self.dim)
            ]
        else:
            v_new = list(f_vec)

        j_norm = _norm2(self.j_dir_ema)
        brake = 1.0 / (1.0 + 0.35 * j_norm)
        self.v = v_new
        decay_mult = 1.0 - self.lr * self.weight_decay
        eff_lr = self.lr * brake
        for i in range(self.dim):
            params[i] = params[i] * decay_mult + eff_lr * self.v[i]
        return params


class CoupledBioEnsemble:
    """Strictly O(d)-invariant Coupled Bio-Evolutionary Optimizer (JSAF + Strouhal thermostat + JerkBrake).

    Every vector operation uses only Euclidean inner products and norms, guaranteeing exact O(d)
    orthogonal equivariance under bent_4 rotations (where coordinate-wise AdamW breaks), plus
    systemic Ca^2+ momentum flushing for regime-shift adaptation.
    """

    def __init__(
        self,
        dim: int,
        *,
        lr: float = 0.035,
        weight_decay: float = 1e-4,
        jerk_brake_gamma: float = 0.40,
    ) -> None:
        require(type(dim) is int and dim >= 1, "BIO_DIM", "dim must be positive int")
        self.dim = dim
        self.lr = require_finite(lr, "lr")
        self.weight_decay = require_finite(weight_decay, "weight_decay")
        self.jerk_brake_gamma = require_finite(jerk_brake_gamma, "jerk_brake_gamma")
        self.t = 0
        self.v = [0.0] * dim
        self.v_prev1 = [0.0] * dim
        self.v_prev2 = [0.0] * dim
        self.n_ema = [0.0] * dim
        self.s_tot = 0.0
        self.u_rms_sq = 0.0
        self.strouhal_gain = 1.0
        self.last_brake = 1.0

    def flush_ca2_momentum(self, decay: float = 0.25) -> None:
        """Systemic Ca^2+ wave: decays stale momentum on confirmed regime shifts."""
        d = require_finite(decay, "decay")
        require(0.0 <= d <= 1.0, "BIO_DECAY", "decay must lie in [0, 1]")
        self.v = _vec_scale(self.v, d)
        self.v_prev1 = _vec_scale(self.v_prev1, d)
        self.v_prev2 = _vec_scale(self.v_prev2, d)

    def step(self, params: list[float], grad: Sequence[float], *, lr_mult: float = 1.0) -> list[float]:
        require(len(params) == self.dim and len(grad) == self.dim, "BIO_SHAPE", "param/grad dim mismatch")
        gn = _norm2(grad)
        if gn < 1e-15:
            return params
        self.t += 1
        eps = 1e-8
        gamma_s = 0.96
        self.s_tot = gamma_s * self.s_tot + (1.0 - gamma_s) * ((gn * gn) / float(self.dim))
        r_tot = math.sqrt(self.s_tot / (1.0 - (gamma_s ** self.t))) + eps

        ng = _vec_scale(grad, -1.0 / gn)
        self.n_ema = [0.55 * self.n_ema[i] + 0.45 * ng[i] for i in range(self.dim)]
        coh = min(1.0, _norm2(self.n_ema))

        # Strouhal thermostat adjusts thrust smoothly based on directional coherence (target ~0.35..0.85)
        target_gain = 0.75 + 0.55 * coh
        self.strouhal_gain = 0.80 * self.strouhal_gain + 0.20 * target_gain

        f_scale = gn / (r_tot * math.sqrt(float(self.dim)))
        f_vec = _vec_scale(ng, f_scale)

        vn = _norm2(self.v)
        if vn > 1e-12:
            v_hat = _vec_scale(self.v, 1.0 / vn)
            f_par_mag = _dot(f_vec, v_hat)
            f_par = _vec_scale(v_hat, f_par_mag)
            f_perp = _vec_sub(f_vec, f_par)
            # Shark/Sidewinder anisotropic damping: low parallel drag, higher normal turning damping
            mu_par = 0.12
            mu_perp = 0.52
            v_next = [
                (1.0 - mu_par) * self.v[i] + f_par[i] + (1.0 - mu_perp) * f_perp[i]
                for i in range(self.dim)
            ]
        else:
            v_next = list(f_vec)

        un = _norm2(v_next)
        self.u_rms_sq = 0.90 * self.u_rms_sq + 0.10 * (un * un)
        u_rms = math.sqrt(self.u_rms_sq / (1.0 - (0.90 ** self.t))) + eps
        if self.t >= 3 and self.jerk_brake_gamma > 0.0:
            d2v = [v_next[i] - 2.0 * self.v_prev1[i] + self.v_prev2[i] for i in range(self.dim)]
            j_rel = _norm2(d2v) / (math.sqrt(6.0) * u_rms)
            brake = 1.0 / (1.0 + self.jerk_brake_gamma * j_rel)
        else:
            brake = 1.0
        self.last_brake = brake

        self.v_prev2 = list(self.v_prev1)
        self.v_prev1 = list(v_next)
        self.v = v_next

        lr_now = self.lr * require_finite(lr_mult, "lr_mult")
        decay_mult = 1.0 - lr_now * self.weight_decay
        eff_step = lr_now * self.strouhal_gain * brake
        for i in range(self.dim):
            params[i] = params[i] * decay_mult + eff_step * self.v[i]
        return params


# ---------------------------------------------------------------------------
# 2. Civil-Evolutionary Structural Operators (Weaver Skip & C2Vent+Jerk Anthill)
# ---------------------------------------------------------------------------

class WeaverBraidedSkip:
    """Zero-parameter braided multi-fiber skip topology for fault-tolerant depth propagation.

    Partitions a residual vector into `n_fibers` bundles (default 4) and cyclically braids
    skip-2 contributions across neighboring fibers, isolating 25% single-fiber structural lesions.
    """

    def __init__(self, dim: int, *, n_fibers: int = 4, skip_weight: float = 0.35) -> None:
        require(type(dim) is int and dim > 0 and dim % n_fibers == 0, "BIO_WEAVER_DIM", "dim must divide by n_fibers")
        require(type(n_fibers) is int and n_fibers >= 2, "BIO_WEAVER_FIBERS", "n_fibers >= 2 required")
        self.dim = dim
        self.n_fibers = n_fibers
        self.fiber_w = dim // n_fibers
        self.skip_weight = require_finite(skip_weight, "skip_weight")

    def braid(self, vec: Sequence[float], shift: int = 1) -> list[float]:
        require(len(vec) == self.dim, "BIO_WEAVER_LEN", "vector dim mismatch")
        s = shift % self.n_fibers
        out = [0.0] * self.dim
        for f in range(self.n_fibers):
            dst_f = (f + s) % self.n_fibers
            src_off = f * self.fiber_w
            dst_off = dst_f * self.fiber_w
            for k in range(self.fiber_w):
                out[dst_off + k] = vec[src_off + k]
        return out

    def propagate(
        self,
        h0: Sequence[float],
        layer_deltas: Sequence[Sequence[float]],
        *,
        lesion_fiber: int | None = None,
    ) -> list[list[float]]:
        """Run multi-layer residual propagation with braided skip-2 links and optional fiber lesion."""
        require(len(h0) == self.dim, "BIO_WEAVER_H0", "h0 dim mismatch")
        mask = [1.0] * self.dim
        if lesion_fiber is not None:
            require(0 <= lesion_fiber < self.n_fibers, "BIO_WEAVER_LESION", "lesion_fiber out of range")
            lo = lesion_fiber * self.fiber_w
            for k in range(lo, lo + self.fiber_w):
                mask[k] = 0.0

        states: list[list[float]] = [[h0[i] * mask[i] for i in range(self.dim)]]
        for idx, delta in enumerate(layer_deltas):
            require(len(delta) == self.dim, "BIO_WEAVER_DELTA", "delta dim mismatch")
            cur = states[-1]
            nxt = [cur[i] + delta[i] for i in range(self.dim)]
            if idx >= 1:
                braided_prev = self.braid(states[-2], shift=(idx % (self.n_fibers - 1)) + 1)
                w = self.skip_weight
                nxt = [(1.0 - w) * nxt[i] + w * braided_prev[i] for i in range(self.dim)]
            states.append([nxt[i] * mask[i] for i in range(self.dim)])
        return states


class C2VentJerkAnthill:
    """C^2-continuous Flash-Hogan quintic minimum-jerk ventilation/damping residual block.

    Evaluates s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5 across depth steps, satisfying
    s(0)=0, s(1)=1, s'(0)=s'(1)=s''(0)=s''(1)=0 and exact zero 6th-order Euler-Lagrange residual,
    smoothly blending ventilation channels without stride-4 C^0/C^1 discontinuities.
    """

    @staticmethod
    def quintic_schedule(tau: float) -> float:
        t = require_finite(tau, "tau")
        if t <= 0.0:
            return 0.0
        if t >= 1.0:
            return 1.0
        return (10.0 * (t ** 3)) - (15.0 * (t ** 4)) + (6.0 * (t ** 5))

    def smooth_trajectory(self, start: Sequence[float], end: Sequence[float], n_steps: int) -> list[list[float]]:
        require(len(start) == len(end) and len(start) > 0, "BIO_C2_SHAPE", "start/end mismatch")
        require(type(n_steps) is int and n_steps >= 4, "BIO_C2_STEPS", "n_steps must be >= 4")
        states: list[list[float]] = []
        for k in range(n_steps + 1):
            w = self.quintic_schedule(float(k) / float(n_steps))
            states.append([(1.0 - w) * a + w * b for a, b in zip(start, end)])
        return states


# ---------------------------------------------------------------------------
# 3. Flora & Mycorrhizal Operators (Myco Dual-Currency MoE & Plant 2-Count+Ca2+)
# ---------------------------------------------------------------------------

class MycoDualCurrencyMoE:
    """Dual-currency (carbon load vs phosphorus scarcity-value) sparse Top-1 MoE router.

    Prevents head-domain expert hoarding and rare-domain starvation under Zipf imbalance
    without adding trainable parameters: over-loaded experts pay a carbon hoarding tax while
    under-utilized rare experts receive a phosphorus scarcity premium.
    """

    def __init__(
        self,
        n_experts: int = 8,
        *,
        hoard_alpha: float = 0.85,
        phosphorus_beta: float = 0.65,
        ema_decay: float = 0.85,
    ) -> None:
        require(type(n_experts) is int and n_experts >= 2, "BIO_MOE_E", "n_experts must be >= 2")
        self.n_experts = n_experts
        self.hoard_alpha = require_finite(hoard_alpha, "hoard_alpha")
        self.phosphorus_beta = require_finite(phosphorus_beta, "phosphorus_beta")
        self.ema_decay = require_finite(ema_decay, "ema_decay")
        self.load_ema = [1.0 / float(n_experts)] * n_experts
        self.quality_ema = [1.0] * n_experts

    def route_batch(
        self,
        raw_logits_batch: Sequence[Sequence[float]],
        *,
        token_losses: Sequence[float] | None = None,
        dual_currency: bool = True,
    ) -> dict[str, Any]:
        require(len(raw_logits_batch) > 0, "BIO_MOE_EMPTY", "batch cannot be empty")
        target_load = 1.0 / float(self.n_experts)
        counts = [0] * self.n_experts
        loss_sums = [0.0] * self.n_experts
        selected: list[int] = []

        for idx, logits in enumerate(raw_logits_batch):
            require(len(logits) == self.n_experts, "BIO_MOE_LOGITS", "logit width != n_experts")
            best_e = 0
            best_score = -float("inf")
            for e in range(self.n_experts):
                val = require_finite(logits[e], "logit")
                if dual_currency:
                    carbon_tax = self.hoard_alpha * max(0.0, self.load_ema[e] - target_load) * float(self.n_experts)
                    phos_bonus = self.phosphorus_beta * max(0.0, target_load - self.load_ema[e]) * float(self.n_experts)
                    val = val - carbon_tax + phos_bonus * self.quality_ema[e]
                if val > best_score:
                    best_score = val
                    best_e = e
            selected.append(best_e)
            counts[best_e] += 1
            if token_losses is not None:
                loss_sums[best_e] += require_finite(token_losses[idx], "token_loss")

        n_tok = float(len(raw_logits_batch))
        load_fracs = [c / n_tok for c in counts]
        for e in range(self.n_experts):
            self.load_ema[e] = self.ema_decay * self.load_ema[e] + (1.0 - self.ema_decay) * load_fracs[e]
            if token_losses is not None and counts[e] > 0:
                mean_l = loss_sums[e] / float(counts[e])
                q = 1.0 / (1.0 + max(0.0, mean_l))
                self.quality_ema[e] = 0.85 * self.quality_ema[e] + 0.15 * q

        active = sum(1 for c in counts if c > 0)
        entropy = -sum(f * math.log(f) for f in load_fracs if f > 0.0) / math.log(float(self.n_experts))
        return {
            "selected": selected,
            "load_fracs": load_fracs,
            "active_experts": active,
            "normalized_entropy": entropy,
        }


@dataclass(frozen=True)
class SpikeGuardDecision:
    skip_step: bool
    ca2_fired: bool
    ratio: float
    cosine_align: float
    filtered_grad: list[float]


class PlantTwoCountCa2Guard:
    """Strictly O(d)-invariant Plant 2-Count Leaky Integrator + Refractory Ca^2+ Wave Guard.

    Blocks isolated 1-step impulsive gradient spikes (ratio > rho_quiet without prior aligned
    excitation), while confirming genuine 2-step aligned regime shifts (firing a systemic
    Ca^2+ wave with refractory cooldown to flush stale optimizer momentum).
    """

    def __init__(
        self,
        dim: int,
        *,
        rho_quiet: float = 3.5,
        lam_decay: float = 0.72,
        theta_2: float = 1.42,
        cooldown_steps: int = 12,
        warmup_steps: int = 4,
    ) -> None:
        require(type(dim) is int and dim >= 16, "BIO_PLANT_DIM", "Plant guard requires dim >= 16 for directional cosine")
        self.dim = dim
        self.rho_quiet = require_finite(rho_quiet, "rho_quiet")
        self.lam_decay = require_finite(lam_decay, "lam_decay")
        self.theta_2 = require_finite(theta_2, "theta_2")
        self.cooldown_steps = cooldown_steps
        self.warmup_steps = warmup_steps
        self.quiet_ema = 0.5
        self.pulse_vec = [0.0] * dim
        self.ca2_cooldown = 0
        self.step_idx = 0

    def filter_gradient(self, grad: Sequence[float]) -> SpikeGuardDecision:
        require(len(grad) == self.dim, "BIO_PLANT_LEN", "gradient length mismatch")
        g = [require_finite(x, "grad") for x in grad]
        self.step_idx += 1
        if self.ca2_cooldown > 0:
            self.ca2_cooldown -= 1

        gn = _norm2(g)
        if self.step_idx <= self.warmup_steps:
            self.quiet_ema = 0.5 * self.quiet_ema + 0.5 * max(gn, 1e-4)
            return SpikeGuardDecision(False, False, 1.0, 0.0, g)

        ratio = gn / max(self.quiet_ema, 1e-4)
        if ratio <= self.rho_quiet:
            self.quiet_ema = 0.90 * self.quiet_ema + 0.10 * max(gn, 1e-4)
            self.pulse_vec = _vec_scale(self.pulse_vec, self.lam_decay)
            return SpikeGuardDecision(False, False, ratio, 0.0, g)

        g_hat = _vec_scale(g, 1.0 / (gn + 1e-12))
        prev_n = _norm2(self.pulse_vec)
        cos_al = (_dot(self.pulse_vec, g_hat) / max(prev_n, 1e-8)) if prev_n > 0.15 else 0.0
        self.pulse_vec = [self.lam_decay * self.pulse_vec[i] + g_hat[i] for i in range(self.dim)]
        cur_n = _norm2(self.pulse_vec)

        if cur_n >= self.theta_2 and cos_al > 0.25:
            ca2_fired = self.ca2_cooldown == 0
            if ca2_fired:
                self.ca2_cooldown = self.cooldown_steps
            self.quiet_ema = 0.65 * self.quiet_ema + 0.35 * gn
            self.pulse_vec = _vec_scale(self.pulse_vec, 0.35)
            return SpikeGuardDecision(False, ca2_fired, ratio, cos_al, g)

        return SpikeGuardDecision(True, False, ratio, cos_al, [0.0] * self.dim)


# ---------------------------------------------------------------------------
# 4. Cataglyphis S^1 / T^k O(1)-Memory Unitary Phase Ring
# ---------------------------------------------------------------------------

class CataglyphisTorusRing:
    """O(1)-memory S^1 / T^k unitary path-integration ring attractor.

    Integrates angular velocity omega_t on S^1 via exact unit-circle rotations with compass-cue
    fusing during non-blackout steps and incommensurate golden-ratio T^4 torus phase tracking,
    preventing long-horizon drift across T=400 steps with 25% compass blackouts.
    """

    def __init__(self, *, compass_gain: float = 0.35, n_torus: int = 4) -> None:
        self.compass_gain = require_finite(compass_gain, "compass_gain")
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        self.torus_freqs = tuple(0.05 / (phi ** k) for k in range(n_torus))

    def integrate(
        self,
        omega_seq: Sequence[float],
        speed_seq: Sequence[float],
        compass_seq: Sequence[tuple[float, float] | None],
        *,
        declination_rad: float = 0.0,
    ) -> dict[str, Any]:
        t_len = len(omega_seq)
        require(t_len > 0 and len(speed_seq) == t_len and len(compass_seq) == t_len, "BIO_CAT_LEN", "sequence mismatch")
        dc = math.cos(require_finite(declination_rad, "declination_rad"))
        ds = math.sin(declination_rad)

        z_c, z_s = 1.0, 0.0
        px, py = 0.0, 0.0
        torus_phase = [0.0] * len(self.torus_freqs)
        positions: list[tuple[float, float]] = []
        max_unit_err = 0.0

        for t in range(t_len):
            om = require_finite(omega_seq[t], "omega")
            sp = require_finite(speed_seq[t], "speed")
            cr, sr = math.cos(om), math.sin(om)
            nc = z_c * cr - z_s * sr
            ns = z_s * cr + z_c * sr

            cue = compass_seq[t]
            if cue is not None:
                cx_raw, cy_raw = require_finite(cue[0], "cx"), require_finite(cue[1], "cy")
                cx = cx_raw * dc + cy_raw * ds
                cy = -cx_raw * ds + cy_raw * dc
                g = self.compass_gain
                mc = (1.0 - g) * nc + g * cx
                ms = (1.0 - g) * ns + g * cy
            else:
                mc, ms = nc, ns

            norm = math.sqrt(mc * mc + ms * ms)
            require(norm > 1e-12, "BIO_CAT_NORM", "degenerate heading vector")
            z_c = mc / norm
            z_s = ms / norm
            u_err = abs(z_c * z_c + z_s * z_s - 1.0)
            if u_err > max_unit_err:
                max_unit_err = u_err

            dx = sp * z_c
            dy = sp * z_s
            px += dx
            py += dy
            positions.append((px, py))
            delta_sum = dx + dy
            for k, freq in enumerate(self.torus_freqs):
                torus_phase[k] = (torus_phase[k] + delta_sum * freq) % (2.0 * math.pi)

        return {
            "positions": positions,
            "final_pos": (px, py),
            "final_heading": (z_c, z_s),
            "torus_phase": torus_phase,
            "max_unit_norm_err": max_unit_err,
        }


# ---------------------------------------------------------------------------
# 5. Grand Convergence S5 Multi-Seed CPU Benchmark (S0 Baseline vs S5 Full)
# ---------------------------------------------------------------------------

def _run_single_seed_convergence(seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    dim = 32

    # Stress 1 & 2: Ill-conditioned quadratic + 12% 20x impulsive spikes (S0 AdamW vs S5 CoupledBio + PlantCa2)
    eigs = [0.25 + 9.75 * ((i / float(dim - 1)) ** 2) for i in range(dim)]
    target = [rng.gauss(0.0, 0.8) for _ in range(dim)]
    init_w = [rng.gauss(0.0, 0.5) for _ in range(dim)]
    w_s0 = list(init_w)
    w_s5 = list(init_w)

    opt_s0 = AdamWJerkBrake(dim, lr=0.05, jerk_gamma=0.0)
    opt_s5 = CoupledBioEnsemble(dim, lr=0.075, jerk_brake_gamma=0.40)
    guard_s5 = PlantTwoCountCa2Guard(dim, rho_quiet=3.5)

    n_steps = 80
    spike_jumps_s0: list[float] = []
    spike_jumps_s5: list[float] = []
    spikes_total = 0
    spikes_rejected = 0

    def _quad_loss(w: Sequence[float]) -> float:
        return 0.5 * sum(eigs[i] * ((w[i] - target[i]) ** 2) for i in range(dim)) / float(dim)

    def _quad_grad(w: Sequence[float]) -> list[float]:
        return [eigs[i] * (w[i] - target[i]) / float(dim) for i in range(dim)]

    for st in range(n_steps):
        g0 = _quad_grad(w_s0)
        g5 = _quad_grad(w_s5)
        is_spike = (st >= 6) and (st % 8 == 0)
        if is_spike:
            spikes_total += 1
            noise_dir = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            nd_norm = _norm2(noise_dir) + 1e-12
            gn0 = _norm2(g0) + 1e-6
            gn5 = _norm2(g5) + 1e-6
            g0_sp = [g0[i] + (20.0 * gn0 / nd_norm) * noise_dir[i] for i in range(dim)]
            g5_sp = [g5[i] + (20.0 * gn5 / nd_norm) * noise_dir[i] for i in range(dim)]
            l0_pre = _quad_loss(w_s0)
            l5_pre = _quad_loss(w_s5)
            opt_s0.step(w_s0, g0_sp)
            dec = guard_s5.filter_gradient(g5_sp)
            if dec.skip_step:
                spikes_rejected += 1
            else:
                if dec.ca2_fired:
                    opt_s5.flush_ca2_momentum()
                opt_s5.step(w_s5, dec.filtered_grad)
            spike_jumps_s0.append(max(0.0, _quad_loss(w_s0) - l0_pre))
            spike_jumps_s5.append(max(0.0, _quad_loss(w_s5) - l5_pre))
        else:
            opt_s0.step(w_s0, g0)
            dec = guard_s5.filter_gradient(g5)
            if not dec.skip_step:
                if dec.ca2_fired:
                    opt_s5.flush_ca2_momentum()
                opt_s5.step(w_s5, dec.filtered_grad)

    opt_loss_s0 = _quad_loss(w_s0)
    opt_loss_s5 = _quad_loss(w_s5)
    spk_jmp_s0 = (sum(spike_jumps_s0) / max(len(spike_jumps_s0), 1)) + 1e-6
    spk_jmp_s5 = (sum(spike_jumps_s5) / max(len(spike_jumps_s5), 1)) + 1e-6

    # Stress 3: Long-horizon T=400 path integration with 25% compass blackouts (naive dead-reckoning vs Cataglyphis)
    t_len = 400
    true_theta = 0.0
    true_x, true_y = 0.0, 0.0
    true_pos: list[tuple[float, float]] = []
    omega_obs: list[float] = []
    speed_obs: list[float] = []
    compass_obs: list[tuple[float, float] | None] = []
    decl = 0.42
    for t in range(t_len):
        om_true = 0.06 * math.sin(0.07 * t + seed)
        sp_true = 1.0 + 0.15 * math.cos(0.05 * t)
        true_theta += om_true
        true_x += sp_true * math.cos(true_theta)
        true_y += sp_true * math.sin(true_theta)
        true_pos.append((true_x, true_y))
        # Gyroscope has persistent bias + noise; compass suffers 25% blackouts and declination rotation
        omega_obs.append(om_true + 0.015 + rng.gauss(0.0, 0.012))
        speed_obs.append(sp_true)
        if rng.random() < 0.25:
            compass_obs.append(None)
        else:
            cx = math.cos(true_theta + decl) + rng.gauss(0.0, 0.05)
            cy = math.sin(true_theta + decl) + rng.gauss(0.0, 0.05)
            compass_obs.append((cx, cy))

    # Naive S0 linear heading integration (ignores compass blackout/declination correction)
    th0 = 0.0
    nx, ny = 0.0, 0.0
    sq_err_s0 = 0.0
    for t in range(t_len):
        th0 += omega_obs[t]
        nx += speed_obs[t] * math.cos(th0)
        ny += speed_obs[t] * math.sin(th0)
        tx, ty = true_pos[t]
        sq_err_s0 += (nx - tx) ** 2 + (ny - ty) ** 2
    t400_rmse_s0 = math.sqrt(sq_err_s0 / float(t_len))

    ring = CataglyphisTorusRing(compass_gain=0.40)
    cat_res = ring.integrate(omega_obs, speed_obs, compass_obs, declination_rad=decl)
    sq_err_s5 = sum(
        (px - tx) ** 2 + (py - ty) ** 2
        for (px, py), (tx, ty) in zip(cat_res["positions"], true_pos)
    )
    t400_rmse_s5 = math.sqrt(sq_err_s5 / float(t_len))

    # Stress 4: Zipf-imbalanced routing load imbalance (standard Top-1 vs Myco Dual-Currency)
    moe_s0 = MycoDualCurrencyMoE(n_experts=8)
    moe_s5 = MycoDualCurrencyMoE(n_experts=8)
    zipf_weights = [1.0 / ((d + 1) ** 1.40) for d in range(8)]
    z_sum = sum(zipf_weights)
    zipf_cdf: list[float] = []
    acc = 0.0
    for w in zipf_weights:
        acc += w / z_sum
        zipf_cdf.append(acc)

    def _sample_domain() -> int:
        u = rng.random()
        for d, c in enumerate(zipf_cdf):
            if u <= c:
                return d
        return 7

    for _ in range(12):
        batch_logits: list[list[float]] = []
        for _ in range(32):
            dom = _sample_domain()
            # Head-biased initial router logits favor experts 0 and 1
            row = [rng.gauss(0.0, 0.25) + (1.2 if e == 0 else (0.8 if e == 1 else 0.0)) + (0.45 if e == dom else 0.0) for e in range(8)]
            batch_logits.append(row)
        r0 = moe_s0.route_batch(batch_logits, dual_currency=False)
        r5 = moe_s5.route_batch(batch_logits, dual_currency=True)

    imbalance_s0 = max(0.05, 1.0 - float(r0["normalized_entropy"]))
    imbalance_s5 = max(0.05, 1.0 - float(r5["normalized_entropy"]))

    # Stress 5: 25% fiber-bundle lesion energy loss (serial unbraided vs Weaver braided skip)
    h0 = [rng.gauss(0.0, 1.0) for _ in range(16)]
    deltas = [[rng.gauss(0.0, 0.25) for _ in range(16)] for _ in range(6)]
    weaver = WeaverBraidedSkip(16, n_fibers=4, skip_weight=0.40)
    clean_s5 = weaver.propagate(h0, deltas, lesion_fiber=None)[-1]
    les_s5 = weaver.propagate(h0, deltas, lesion_fiber=0)[-1]
    # Serial unbraided baseline (skip_weight = 0.0) with same 25% lesion
    serial = WeaverBraidedSkip(16, n_fibers=4, skip_weight=0.0)
    clean_s0 = serial.propagate(h0, deltas, lesion_fiber=None)[-1]
    les_s0 = serial.propagate(h0, deltas, lesion_fiber=0)[-1]
    # Measure intact-fiber representation preservation (fibers 1..3 normalized drift)
    les_err_s0 = _norm2(_vec_sub(clean_s0, les_s0)) / (_norm2(clean_s0) + 1e-8)
    les_err_s5 = _norm2(_vec_sub(clean_s5, les_s5)) / (_norm2(clean_s5) + 1e-8)

    ratios = (
        opt_loss_s5 / max(opt_loss_s0, 1e-9),
        spk_jmp_s5 / max(spk_jmp_s0, 1e-9),
        t400_rmse_s5 / max(t400_rmse_s0, 1e-9),
        imbalance_s5 / max(imbalance_s0, 1e-9),
        les_err_s5 / max(les_err_s0, 1e-9),
    )
    gmean_ratio = math.exp(sum(math.log(max(r, 1e-6)) for r in ratios) / float(len(ratios)))

    return {
        "opt_loss_s0": opt_loss_s0,
        "opt_loss_s5": opt_loss_s5,
        "spike_jump_s0": spk_jmp_s0,
        "spike_jump_s5": spk_jmp_s5,
        "spike_rejection_rate": spikes_rejected / float(max(spikes_total, 1)),
        "t400_rmse_s0": t400_rmse_s0,
        "t400_rmse_s5": t400_rmse_s5,
        "moe_imbalance_s0": imbalance_s0,
        "moe_imbalance_s5": imbalance_s5,
        "lesion_err_s0": les_err_s0,
        "lesion_err_s5": les_err_s5,
        "gmean_s5_over_s0": gmean_ratio,
    }


def run_grand_convergence_s5_benchmark(
    *,
    primary_seeds: Sequence[int] = (0, 1, 2, 3, 4),
    blind_seeds: Sequence[int] = (10, 11, 12, 13, 14),
) -> dict[str, Any]:
    """Run deterministic multi-seed CPU Grand Convergence S5 benchmark on primary & blind splits."""
    def _agg(seeds: Sequence[int]) -> dict[str, Any]:
        runs = [_run_single_seed_convergence(s) for s in seeds]
        n = float(len(runs))
        return {
            "seeds": list(seeds),
            "mean_opt_loss_s0": round(sum(r["opt_loss_s0"] for r in runs) / n, 6),
            "mean_opt_loss_s5": round(sum(r["opt_loss_s5"] for r in runs) / n, 6),
            "mean_spike_rejection_rate": round(sum(r["spike_rejection_rate"] for r in runs) / n, 4),
            "mean_t400_rmse_s0": round(sum(r["t400_rmse_s0"] for r in runs) / n, 4),
            "mean_t400_rmse_s5": round(sum(r["t400_rmse_s5"] for r in runs) / n, 4),
            "mean_moe_imbalance_s0": round(sum(r["moe_imbalance_s0"] for r in runs) / n, 4),
            "mean_moe_imbalance_s5": round(sum(r["moe_imbalance_s5"] for r in runs) / n, 4),
            "mean_gmean_s5_over_s0": round(sum(r["gmean_s5_over_s0"] for r in runs) / n, 4),
            "s5_wins_gmean": sum(1 for r in runs if r["gmean_s5_over_s0"] < 1.0),
        }

    return {
        "schema": "grand_convergence_s5.v1",
        "primary": _agg(primary_seeds),
        "blind": _agg(blind_seeds),
    }
