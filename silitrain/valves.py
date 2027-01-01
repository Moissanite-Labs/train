"""Pre-Norm vs Sandwich-Norm functor adapters, calm FP32 valves, and 168-tensor Loop-ES subspace specs."""

from __future__ import annotations

import dataclasses
import math
import random
from typing import Any, Literal, Sequence

from ._validation import VALVE_RMS_FLOOR, require, require_finite, require_positive, validate_seed

NormTopology = Literal["pre_norm", "sandwich_norm"]

GEMMA4_VALVE_ATTRS: tuple[str, ...] = (
    "layer_scalar",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "post_per_layer_input_norm.weight",
)


@dataclasses.dataclass(frozen=True)
class AdapterSubspaceSpec:
    """Deterministic adapter + native-valve subspace contract across transformer architectures."""

    name: str
    family: str
    norm_topology: NormTopology
    active_layers: tuple[int, ...]
    target_projs_by_layer: dict[int, tuple[str, ...]]
    expected_n_linears: int
    expected_lora_subspace_d: int
    use_valves: bool
    valve_sigma: float
    valve_layers: tuple[int, ...]
    expected_valve_tensors: int
    expected_valve_params: int
    hoist_prefix_layers: int
    bulk_experts_touched: int = 0


def build_gemma4_h1_kv_hub_spec(lora_rank: int = 4) -> AdapterSubspaceSpec:
    """Build a sandwich-norm H1 shared-KV hub subspace spec (46 linears, 0 valves)."""
    require(lora_rank >= 1, "BAD_RANK", "lora_rank must be >= 1")
    layers = tuple(range(10, 28))
    by_layer: dict[int, tuple[str, ...]] = {
        li: (("q_proj", "k_proj", "v_proj", "o_proj") if li < 15 else ("q_proj", "o_proj"))
        for li in layers
    }
    lora_d = _compute_gemma4_lora_dim(by_layer, lora_rank)
    n_lin = sum(len(v) for v in by_layer.values())
    return AdapterSubspaceSpec(
        name="H1_KVHub_Anchor",
        family="gemma-4-e2b",
        norm_topology="sandwich_norm",
        active_layers=layers,
        target_projs_by_layer=by_layer,
        expected_n_linears=n_lin,
        expected_lora_subspace_d=lora_d,
        use_valves=False,
        valve_sigma=0.0,
        valve_layers=(),
        expected_valve_tensors=0,
        expected_valve_params=0,
        hoist_prefix_layers=10,
        bulk_experts_touched=0,
    )


def build_gemma4_h2_calm_valves_spec(
    *,
    valve_sigma: float = 0.0005,
    lora_rank: int = 4,
) -> AdapterSubspaceSpec:
    """Build a sandwich-norm H2 KV-hub + sanctuary calm-valve spec (47 linears, 84 valve tensors)."""
    sig_v = require_positive(valve_sigma, "valve_sigma")
    require(lora_rank >= 1, "BAD_RANK", "lora_rank must be >= 1")
    kv_hub = list(range(10, 15))
    sanc = list(range(25, 34))
    active = tuple(kv_hub + sanc)
    by_layer: dict[int, tuple[str, ...]] = {li: ("q_proj", "k_proj", "v_proj", "o_proj") for li in kv_hub}
    for li in sanc:
        by_layer[li] = ("q_proj", "o_proj", "per_layer_projection")
    lora_d = _compute_gemma4_lora_dim(by_layer, lora_rank)
    n_lin = sum(len(v) for v in by_layer.values())
    n_valve_tensors = len(active) * len(GEMMA4_VALVE_ATTRS)
    n_valve_params = len(active) * (1 + 5 * 1536)
    return AdapterSubspaceSpec(
        name="H2_KVHub_Sanctuary_CalmValves",
        family="gemma-4-e2b",
        norm_topology="sandwich_norm",
        active_layers=active,
        target_projs_by_layer=by_layer,
        expected_n_linears=n_lin,
        expected_lora_subspace_d=lora_d,
        use_valves=True,
        valve_sigma=sig_v,
        valve_layers=active,
        expected_valve_tensors=n_valve_tensors,
        expected_valve_params=n_valve_params,
        hoist_prefix_layers=10,
        bulk_experts_touched=0,
    )


def _compute_gemma4_lora_dim(by_layer: dict[int, tuple[str, ...]], lora_rank: int) -> int:
    full_attn_layers = {4, 9, 14, 19, 24, 29, 34}
    d_model = 1536
    ple_dim = 256
    lora_d = 0
    for li, projs in by_layer.items():
        q_dim = 4096 if li in full_attn_layers else 2048
        kv_dim = 512 if li in full_attn_layers else 256
        for pr in projs:
            if pr == "q_proj":
                m, k = q_dim, d_model
            elif pr in ("k_proj", "v_proj"):
                m, k = kv_dim, d_model
            elif pr == "o_proj":
                m, k = d_model, q_dim
            elif pr == "per_layer_projection":
                m, k = d_model, ple_dim
            else:
                raise ValueError(f"Unsupported Gemma-4 projection: {pr}")
            lora_d += int(lora_rank) * (m + k)
    return lora_d


def build_qwen25_native_valve_spec(
    *,
    layer_start: int = 10,
    layer_end: int = 26,
    lora_rank: int = 4,
    valve_sigma: float = 0.002,
) -> AdapterSubspaceSpec:
    """Build a pre-norm L10..26 q/o/down_proj + 87,040 native continuous valve spec."""
    require(0 <= layer_start <= layer_end < 28, "QWEN_LAYER_RANGE", "Invalid Qwen2.5 layer range")
    require(lora_rank >= 1, "BAD_RANK", "lora_rank must be >= 1")
    sig_v = require_positive(valve_sigma, "valve_sigma")
    layers = tuple(range(layer_start, layer_end + 1))
    by_layer = {li: ("q_proj", "o_proj", "down_proj") for li in layers}
    hidden = 1536
    ffn_inter = 8960
    # q_proj [1536, 1536] + o_proj [1536, 1536] + down_proj [1536, 8960]
    per_layer_lora = lora_rank * ((1536 + 1536) + (1536 + 1536) + (1536 + ffn_inter))
    # Native continuous BF16 valves per layer: 2 RMSNorm (2*1536) + q/k/v bias (1536+256+256) = 5120
    per_layer_valves = 2 * hidden + 1536 + 256 + 256
    return AdapterSubspaceSpec(
        name="Qwen25_L10_26_NativeValves",
        family="qwen2.5-1.5b",
        norm_topology="pre_norm",
        active_layers=layers,
        target_projs_by_layer=by_layer,
        expected_n_linears=len(layers) * 3,
        expected_lora_subspace_d=len(layers) * per_layer_lora,
        use_valves=True,
        valve_sigma=sig_v,
        valve_layers=layers,
        expected_valve_tensors=len(layers) * 5,
        expected_valve_params=len(layers) * per_layer_valves,
        hoist_prefix_layers=layer_start,
        bulk_experts_touched=0,
    )


def build_inkling2_loop_es_spec(
    *,
    loop_start: int = 6,
    loop_end: int = 18,
    gate_rank: int = 64,
    hidden_size: int = 2304,
    n_q_heads: int = 24,
    head_dim: int = 128,
    n_experts: int = 128,
) -> dict[str, Any]:
    """Enumerate exact 168 (12 x 14) BF16 loop-core controllers & projections on [6..17] (0 bulk experts)."""
    require(0 <= loop_start < loop_end, "LOOP_RANGE", "loop_start must be < loop_end")
    require(gate_rank >= 1 and hidden_size >= 1 and n_experts >= 1, "LOOP_DIMS", "Invalid loop dimensions")
    keys: list[str] = []
    ctrl_params = 0
    wo_params = 0
    gate_params = 0
    for lid in range(loop_start, loop_end):
        for gname in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            for sub in ("down_proj.weight", "forget_gate_proj.weight", "message_gate_proj.weight"):
                keys.append(f"model.language_model.layers.{lid}.{gname}.{sub}")
                ctrl_params += gate_rank * (2 * hidden_size) if sub == "down_proj.weight" else hidden_size * gate_rank
        keys.append(f"model.language_model.layers.{lid}.self_attn.o_proj.linear.weight")
        wo_params += hidden_size * (n_q_heads * head_dim)
        keys.append(f"model.language_model.layers.{lid}.mlp.gate.weight")
        gate_params += n_experts * hidden_size
    tot_params = ctrl_params + wo_params + gate_params
    return {
        "name": "Inkling2_LoopES_168",
        "family": "inkling-2-mini",
        "loop_layers": list(range(loop_start, loop_end)),
        "n_tensors": len(keys),
        "bulk_experts_touched": 0,
        "ctrl_params": ctrl_params,
        "wo_params": wo_params,
        "gate_params": gate_params,
        "total_params": tot_params,
        "bf16_bytes": tot_params * 2,
        "keys": keys,
    }


def gauge_lora_multiplier(
    mean_scale_g: float,
    *,
    scale_ref: float = 0.0035,
    mult_min: float = 1.0,
    mult_max: float = 10.0,
) -> float:
    """Compute lattice-step gauge-covariant LoRA multiplier g_n = clamp(mean_scale_g / ref, min, max)."""
    sc = require_positive(mean_scale_g, "mean_scale_g")
    ref = require_positive(scale_ref, "scale_ref")
    raw = sc / ref
    return max(float(mult_min), min(float(mult_max), raw))


def rmsnorm(x: Sequence[float], gamma: Sequence[float], eps: float = 1e-6) -> list[float]:
    """Compute exact RMSNorm output (x / sqrt(mean(x^2) + eps)) * gamma."""
    d = len(x)
    require(d >= 1 and len(gamma) == d, "RMS_LEN", "x and gamma must have equal non-zero length")
    mean_sq = sum(float(v) * float(v) for v in x) / float(d)
    inv_r = 1.0 / math.sqrt(mean_sq + float(eps))
    return [float(x[i]) * inv_r * float(gamma[i]) for i in range(d)]


def _matvec(mat: Sequence[Sequence[float]], x: Sequence[float]) -> list[float]:
    return [sum(float(row[j]) * float(x[j]) for j in range(len(x))) for row in mat]


def pre_norm_block_step(
    x: Sequence[float],
    gamma_in: Sequence[float],
    w_attn: Sequence[Sequence[float]],
    gamma_post: Sequence[float],
    w_ffn: Sequence[Sequence[float]],
    eps: float = 1e-6,
) -> list[float]:
    """Single Pre-Norm transformer block forward pass."""
    d = len(x)
    xn = rmsnorm(x, gamma_in, eps=eps)
    a_out = _matvec(w_attn, xn)
    h1 = [float(x[i]) + a_out[i] for i in range(d)]
    hn = rmsnorm(h1, gamma_post, eps=eps)
    f_out = _matvec(w_ffn, hn)
    return [h1[i] + f_out[i] for i in range(d)]


def sandwich_norm_block_step(
    x: Sequence[float],
    gamma_pre_attn: Sequence[float],
    w_attn: Sequence[Sequence[float]],
    gamma_post_attn: Sequence[float],
    gamma_pre_ffn: Sequence[Sequence[float]],
    w_ffn: Sequence[Sequence[float]],
    gamma_post_ffn: Sequence[float],
    layer_scalar: float = 1.0,
    eps: float = 1e-6,
) -> list[float]:
    """Single Sandwich-Norm transformer block forward pass with residual layer_scalar."""
    d = len(x)
    sc = require_finite(layer_scalar, "layer_scalar")
    xn = rmsnorm(x, gamma_pre_attn, eps=eps)
    a_out = rmsnorm(_matvec(w_attn, xn), gamma_post_attn, eps=eps)
    h1 = [float(x[i]) + a_out[i] for i in range(d)]
    hn = rmsnorm(h1, gamma_pre_ffn, eps=eps)
    f_out = rmsnorm(_matvec(w_ffn, hn), gamma_post_ffn, eps=eps)
    return [(h1[i] + f_out[i]) * sc for i in range(d)]


def compare_norm_topologies(*, dim: int = 8, n_layers: int = 8, seed: int = 182401) -> dict[str, float]:
    """Compare hidden-norm amplification across identical weights in Pre-Norm vs Sandwich-Norm."""
    rng = random.Random(validate_seed(seed))
    x0 = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    ones = [1.0] * dim
    h_pre = list(x0)
    h_sand = list(x0)
    for _ in range(n_layers):
        w_a = [[rng.gauss(0.0, 0.8) for _ in range(dim)] for _ in range(dim)]
        w_f = [[rng.gauss(0.0, 0.8) for _ in range(dim)] for _ in range(dim)]
        h_pre = pre_norm_block_step(h_pre, ones, w_a, ones, w_f)
        h_sand = sandwich_norm_block_step(h_sand, ones, w_a, ones, ones, w_f, ones, layer_scalar=0.5)
    norm_x0 = math.sqrt(sum(v * v for v in x0))
    norm_pre = math.sqrt(sum(v * v for v in h_pre))
    norm_sand = math.sqrt(sum(v * v for v in h_sand))
    return {
        "input_norm": norm_x0,
        "pre_norm_output_norm": norm_pre,
        "sandwich_norm_output_norm": norm_sand,
        "sandwich_damping_ratio": norm_sand / max(norm_pre, 1e-12),
    }


def calm_valve_kl_penalty(
    kl_mean: float,
    *,
    kl_cap: float = 0.55,
    hinge_start: float = 0.20,
    hinge_lambda: float = 2.0,
) -> float:
    """Compute smooth quadratic KL penalty for calm-valve ES perturbations."""
    kl = require_finite(kl_mean, "kl_mean")
    if kl > kl_cap:
        return 1e6 + max(0.0, kl - kl_cap) * 100.0
    excess = max(0.0, kl - hinge_start)
    return hinge_lambda * excess * excess


class ValveControllerState:
    """Pure-Python native continuous valve state with calm perturbation, snapshot, and rollback."""

    def __init__(self, initial_valves: dict[str, Sequence[float]], *, rms_floor: float = VALVE_RMS_FLOOR) -> None:
        require(len(initial_valves) >= 1, "VALVE_EMPTY", "initial_valves must be non-empty")
        self.rms_floor = require_positive(rms_floor, "rms_floor")
        self.base_valves: dict[str, list[float]] = {}
        self.active_valves: dict[str, list[float]] = {}
        self.rms_scales: dict[str, float] = {}
        self.is_scalar: dict[str, bool] = {}

        for name, vec in initial_valves.items():
            vals = [require_finite(v, f"valve[{name}]") for v in vec]
            require(len(vals) >= 1, "VALVE_VEC_EMPTY", f"Empty valve tensor: {name}")
            self.base_valves[name] = list(vals)
            self.active_valves[name] = list(vals)
            rms = math.sqrt(sum(v * v for v in vals) / float(len(vals)))
            self.rms_scales[name] = max(rms, self.rms_floor)
            self.is_scalar[name] = name.endswith("layer_scalar")

    @property
    def names(self) -> list[str]:
        return list(self.base_valves.keys())

    def set_perturbation(self, deltas: dict[str, Sequence[float]] | None, mode: int = 0) -> None:
        """Apply antithetic perturbation mode in {0, +1, -1} with positivity clamp on layer_scalar."""
        require(int(mode) in (0, 1, -1), "VALVE_MODE", f"Unsupported mode={mode}; expected 0, 1, or -1")
        if int(mode) == 0 or deltas is None:
            for name in self.names:
                self.active_valves[name] = list(self.base_valves[name])
            return
        sign = 1.0 if int(mode) == 1 else -1.0
        for name in self.names:
            base = self.base_valves[name]
            dv = deltas[name]
            require(len(dv) == len(base), "VALVE_DELTA_LEN", f"Valve delta shape mismatch for {name}")
            cand = [base[i] + sign * float(dv[i]) for i in range(len(base))]
            if self.is_scalar[name]:
                cand = [max(self.rms_floor, v) for v in cand]
            self.active_valves[name] = cand

    def snapshot(self) -> dict[str, list[float]]:
        return {name: list(vals) for name, vals in self.base_valves.items()}

    def restore(self, snap: dict[str, Sequence[float]]) -> None:
        for name in self.names:
            vals = [require_finite(v, f"snap[{name}]") for v in snap[name]]
            require(len(vals) == len(self.base_valves[name]), "VALVE_SNAP_LEN", f"Snapshot shape mismatch for {name}")
            self.base_valves[name] = list(vals)
            self.active_valves[name] = list(vals)

    def step_commit(self, grads: dict[str, Sequence[float]], eta_valve: float) -> dict[str, float]:
        eta = require_finite(eta_valve, "eta_valve")
        sum_dv_sq = 0.0
        sum_n = 0
        for name in self.names:
            g = grads[name]
            base = self.base_valves[name]
            require(len(g) == len(base), "VALVE_GRAD_LEN", f"Grad shape mismatch for {name}")
            nxt = [base[i] + eta * float(g[i]) for i in range(len(base))]
            if self.is_scalar[name]:
                nxt = [max(self.rms_floor, v) for v in nxt]
            for i in range(len(base)):
                diff = nxt[i] - base[i]
                sum_dv_sq += diff * diff
            sum_n += len(base)
            self.base_valves[name] = nxt
            self.active_valves[name] = list(nxt)
        return {"valve_delta_rms": math.sqrt(sum_dv_sq / float(max(1, sum_n)))}
