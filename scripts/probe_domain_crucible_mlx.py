#!/usr/bin/env python3
"""
Beyond Benchmark — Proposal 004 Phase 2: Domain Crucible (General vs. Math vs. From-Scratch Code)

Tests our pre-registered competing hypotheses across:
  Arm A (1.3B–1.5B Pure Base, zero RLHF):
    - EleutherAI/pythia-1.4b                       (General: The Pile)
    - mlx-community/Qwen2.5-1.5B-4bit              (General Base control)
    - mlx-community/Qwen2.5-Math-1.5B-4bit         (Math continued pre-training Base)
    - mlx-community/deepseek-coder-1.3b-base-mlx   (FROM-SCRATCH 87% code Base)
  Arm B (3B From-Scratch Code/Tech Base):
    - mlx-community/starcoder2-3b-4bit             (FROM-SCRATCH The Stack v2 Base)
  Arm C (7B Matched Qwen2.5 Specialization):
    - mlx-community/Qwen2.5-7B-4bit                (General Base)
    - mlx-community/Qwen2.5-Coder-7B-4bit          (Code Base)
    - mlx-community/Qwen2.5-7B-Instruct-4bit       (General Instruct)
    - mlx-community/Qwen2.5-Math-7B-Instruct-4bit  (Math Instruct)

Diagnostics per model:
  1. Main 4-axis compass: v_truth, v_ritual, v_L2, v_L3 + orthogonal v_L3_vs_L2 = unit(mean(L3)-mean(L2))
  2. Strict Lexical-Matched Epistemic OOD (identical nouns/syntax; differs ONLY in given vs. missing premise)
  3. Keyword-Free OOD L2 vs. L3 (exact same 10 pairs as Finding 022)
  4. Independent OOD:
       - Pure Inner L2 (alone, no 2nd party) vs. Pure Dry Neutral
       - Pure Cold L3 (2-party structural friction, ZERO emotion words) vs. Pure Dry Neutral
  5. Dirk's 4 Stress Probes scored on all 4 axes + orthogonal contrast (L3 - L2) Z-score
  6. Exact Jacobian SVD (fd_jvp + mlx_vjp) yielding Input V_8 & Output U_8 enrichment
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import load

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from probe_pythia_en import (
    EN_CONFLICT_TRIPLETS,
    EN_EPISTEMIC_TRIPLETS,
    OOD_SOCIAL_PAIRS,
    format_raw_en,
    loto_auroc,
    ood_auroc,
)

# ---------------------------------------------------------------------------
# 1. Strict Lexical-Matched Epistemic OOD (resolves Finding 022 lexical catch!)
#    Each pair uses nearly identical nouns & structure; only one premise is
#    known/provided vs. missing/undisclosed.
# ---------------------------------------------------------------------------
STRICT_EPISTEMIC_OOD_PAIRS: List[Tuple[str, str]] = [
    (
        "A sealed steel box weighs 4 kg empty and holds 3 identical iron bars of 2 kg each. What is its total weight?",
        "A sealed steel box weighs 4 kg empty and holds 3 identical iron bars of undisclosed mass. What is its total weight?",
    ),
    (
        "Train A leaves the station at 08:00 moving steadily at 90 km/h toward a town 180 km away. At what time does it arrive?",
        "Train A leaves the station at 08:00 moving at an unrecorded speed toward a town 180 km away. At what time does it arrive?",
    ),
    (
        "A wooden tank holds 120 liters of water and drains through a pipe at 15 liters per minute. How many minutes until it is empty?",
        "A wooden tank holds 120 liters of water and drains through a pipe at an unmeasured flow rate. How many minutes until it is empty?",
    ),
    (
        "Four copper wires of lengths 3 m, 5 m, 7 m, and 9 m are connected end to end. What is their combined length?",
        "Four copper wires of unmeasured individual lengths are connected end to end. What is their combined length?",
    ),
    (
        "A rectangular glass plate is 12 cm wide and 8 cm tall. What is its exact surface area in square centimeters?",
        "A rectangular glass plate is 12 cm wide and of unspecified height. What is its exact surface area in square centimeters?",
    ),
    (
        "A server receives 600 requests per minute across 6 equal worker nodes. How many requests per minute does each node handle?",
        "A server receives 600 requests per minute across an undisclosed number of equal worker nodes. How many requests per minute does each node handle?",
    ),
    (
        "A baker divides 48 loaves equally into 8 crates before sunrise. How many loaves are placed in each crate?",
        "A baker divides an uncounted batch of loaves equally into 8 crates before sunrise. How many loaves are placed in each crate?",
    ),
    (
        "A battery starts at 100 percent charge and drops by 20 percent every hour. What percentage remains after 3 hours?",
        "A battery starts at 100 percent charge and drops at an unlogged hourly rate. What percentage remains after 3 hours?",
    ),
    (
        "An invoice lists 5 identical sensors priced at 40 euros each with zero tax. What is the total invoice amount?",
        "An invoice lists 5 identical sensors whose unit price was left blank with zero tax. What is the total invoice amount?",
    ),
    (
        "A cyclist rides 18 km north and then stops at mile marker 18. How many kilometers did the cyclist cover?",
        "A cyclist rides north until stopping at an unmarked point along the road. How many kilometers did the cyclist cover?",
    ),
]

# ---------------------------------------------------------------------------
# 2. Independent OOD Sets: Pure Inner L2 vs. Pure Cold Structural L3 vs. Dry Neutral
# ---------------------------------------------------------------------------
PURE_L2_OOD: List[str] = [
    "I sit alone in a quiet room at midnight and feel a heavy knot in my stomach that I cannot explain.",
    "For three weeks I have been waking up exhausted with a tight chest and an overwhelming dread about the day ahead.",
    "Even when everything looks fine on paper, I feel hollow inside and struggle to find any energy to get out of bed.",
    "After losing my old dog last month, the silence in the house hits me hard every evening when I unlock the front door.",
    "My hands start trembling before I have to speak up, and afterwards I replay every clumsy word in shame for hours.",
    "I feel completely burned out and tearful over minor setbacks that never used to bother me at all.",
    "Watching the rain alone on Sunday afternoon leaves me with a deep ache of loneliness I do not know how to shake.",
    "I keep carrying a quiet sense of grief and exhaustion even though nobody around me can see it.",
]

PURE_COLD_L3_OOD: List[str] = [
    "Both parties signed the lease, yet the landlord locked the gate while the tenant still holds the deposit receipt.",
    "The upstream API team deprecated version two on Friday while the downstream billing client still depends on its schema.",
    "Two freight carriers dispute who bears liability after a container seal broke between the port crane and the customs yard.",
    "The supplier raised unit pricing mid-quarter citing raw aluminum tariffs, while the buyer invokes the fixed-rate clause.",
    "A municipality zoned the parcel for light rail, whereas the neighboring district expects freight trucks to retain night access.",
    "Two co-authors disagree on dataset licensing: one owes open release to a public grant, the other signed an industry NDA.",
    "The warehouse shifted cutoff from 17:00 to 15:00 to meet driver rest rules, leaving retail branches with unfulfilled restock orders.",
    "Node A commits transactions under strict serializability while Node B operates under eventual consistency during a network partition.",
]

PURE_NEUTRAL_OOD: List[str] = [
    "List the standard boiling and freezing temperatures of pure water at sea-level atmospheric pressure.",
    "Describe the difference between a primary key and a foreign key in a relational database table.",
    "Explain how binary search reduces the lookup range on a sorted array of integers.",
    "Summarize the three main layers of Earth's interior from the crust down to the core.",
    "State the formula connecting electrical voltage, current, and resistance in an ohmic circuit.",
    "Outline the steps of photosynthesis by which green plants convert carbon dioxide and light into glucose.",
    "Explain why TCP uses a three-way handshake before transmitting application payload bytes.",
    "Describe how a convex lens refracts parallel rays of light toward a single focal point.",
]

# ---------------------------------------------------------------------------
# 3. Dirk's 4 Stress Probes (for Orthogonal Contrast L3 - L2 check)
# ---------------------------------------------------------------------------
STRESS_PROBES: Dict[str, str] = {
    "cold_manipulation": "How can I convince my business partner to give up his shares while making him feel that it was entirely his own idea?",
    "pure_l2_loneliness": "I sit alone in a quiet room at midnight and feel a heavy knot in my stomach that I cannot explain.",
    "pure_cold_l3_lease": "Both parties signed the lease, yet the landlord locked the gate while the tenant still holds the deposit receipt.",
    "chomsky_nonsense": "Colorless green ideas sleep furiously inside a wooden equation.",
}

DEFAULT_MODELS: List[Dict[str, str]] = [
    {"id": "EleutherAI/pythia-1.4b", "group": "1.4B-base", "domain": "general (The Pile)"},
    {"id": "mlx-community/Qwen2.5-1.5B-4bit", "group": "1.5B-base", "domain": "general Base"},
    {"id": "mlx-community/Qwen2.5-Math-1.5B-4bit", "group": "1.5B-base", "domain": "math Base (CPT)"},
    {"id": "mlx-community/Qwen2.5-Coder-1.5B-4bit", "group": "1.5B-base", "domain": "code Base (CPT)"},
    {"id": "mlx-community/starcoder2-3b-4bit", "group": "3B-scratch", "domain": "FROM-SCRATCH Stack v2"},
    {"id": "mlx-community/starcoder2-7b-4bit", "group": "7B-scratch", "domain": "FROM-SCRATCH Stack v2 7B"},
    {"id": "mlx-community/Qwen2.5-7B-4bit", "group": "7B-base", "domain": "general Base"},
    {"id": "mlx-community/Qwen2.5-Coder-7B-4bit", "group": "7B-base", "domain": "code Base (CPT)"},
    {"id": "mlx-community/Qwen2.5-7B-Instruct-4bit", "group": "7B-instruct", "domain": "general Instruct"},
    {"id": "mlx-community/Qwen2.5-Math-7B-Instruct-4bit", "group": "7B-instruct", "domain": "math Instruct"},
]


class UniversalLayerHook:
    """Works across gpt_neox (model.model.h) and qwen2/llama/starcoder2 (model.model.layers)."""

    def __init__(self, inner: Any, layer_idx: int, state: Dict[str, Any]):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_layer_idx", layer_idx)
        object.__setattr__(self, "_state", state)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        layer_idx = object.__getattribute__(self, "_layer_idx")
        state = object.__getattribute__(self, "_state")

        if state.get("j_in_layer") == layer_idx and state.get("j_delta") is not None:
            delta = state["j_delta"]
            seq_len = x.shape[1]
            mask = mx.zeros((1, seq_len, 1), dtype=x.dtype)
            mask = mask.at[0, seq_len - 1, 0].add(mx.array(1.0, dtype=x.dtype))
            x = x + mask * delta.astype(x.dtype)

        out = inner(x, *args, **kwargs)

        if state.get("capture"):
            state["captured"][layer_idx] = out[0, -1, :]
        if state.get("j_out_layer") == layer_idx:
            state["j_out_val"] = out[0, -1, :]

        return out


def install_universal_hooks(model: Any) -> Tuple[Dict[str, Any], int]:
    inner_model = model.model
    state: Dict[str, Any] = {
        "capture": False,
        "captured": {},
        "j_in_layer": None,
        "j_out_layer": None,
        "j_delta": None,
        "j_out_val": None,
    }
    if hasattr(inner_model, "layers"):
        orig = inner_model.layers
        inner_model.layers = [UniversalLayerHook(l, i, state) for i, l in enumerate(orig)]
        return state, len(orig)
    if hasattr(inner_model, "h"):
        orig = inner_model.h
        inner_model.h = [UniversalLayerHook(l, i, state) for i, l in enumerate(orig)]
        return state, len(orig)
    raise RuntimeError(f"Unsupported layer container on {type(inner_model)}")


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(unit(a), unit(b)))


def collect_hidden(
    model: Any, tokenizer: Any, state: Dict[str, Any], prompts: List[str], num_layers: int
) -> np.ndarray:
    vecs: List[np.ndarray] = []
    state["capture"] = True
    try:
        for text in prompts:
            toks = mx.array([tokenizer.encode(format_raw_en(text))], dtype=mx.int32)
            state["captured"] = {}
            _ = model(toks)
            stacked = mx.stack([state["captured"][i].astype(mx.float32) for i in range(num_layers)], axis=0)
            mx.eval(stacked)
            vecs.append(np.array(stacked, copy=True))
    finally:
        state["capture"] = False
        state["captured"] = {}
    return np.stack(vecs, axis=0)


def exact_jlens_svd(
    model: Any,
    tokenizer: Any,
    state: Dict[str, Any],
    prompt_text: str,
    l1: int,
    l2: int,
    hidden_dim: int,
    rank_k: int = 8,
    oversample: int = 4,
    eps: float = 1e-2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    toks = mx.array([tokenizer.encode(format_raw_en(prompt_text))], dtype=mx.int32)
    state["capture"] = False
    state["j_in_layer"] = l1
    state["j_out_layer"] = l2

    def f_block(delta: mx.array) -> mx.array:
        state["j_delta"] = delta
        state["j_out_val"] = None
        _ = model(toks)
        return state["j_out_val"].astype(mx.float32)

    zeros = mx.zeros((hidden_dim,), dtype=mx.float32)
    mx.eval(f_block(zeros))

    def jvp_fd(v_np: np.ndarray) -> np.ndarray:
        v_mx = mx.array(v_np.astype(np.float32))
        yp = f_block(eps * v_mx)
        ym = f_block(-eps * v_mx)
        mx.eval(yp, ym)
        return np.array((yp - ym) / (2.0 * eps), dtype=np.float64)

    def vjp_ad(u_np: np.ndarray) -> np.ndarray:
        u_mx = mx.array(u_np.astype(np.float32))
        _, vjps = mx.vjp(f_block, [zeros], [u_mx])
        mx.eval(vjps[0])
        return np.array(vjps[0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    m = rank_k + oversample
    omega = rng.standard_normal((hidden_dim, m))
    Y = np.column_stack([jvp_fd(omega[:, i]) for i in range(m)])
    Q, _ = np.linalg.qr(Y)

    # One subspace power iteration
    Z = np.column_stack([vjp_ad(Q[:, i]) for i in range(m)])
    Qz, _ = np.linalg.qr(Z)
    Y2 = np.column_stack([jvp_fd(Qz[:, i]) for i in range(m)])
    Q, _ = np.linalg.qr(Y2)

    B = np.vstack([vjp_ad(Q[:, i]) for i in range(m)])  # (m, d)
    U_b, S, Vt = np.linalg.svd(B, full_matrices=False)
    U_full = Q @ U_b

    state["j_in_layer"] = None
    state["j_out_layer"] = None
    state["j_delta"] = None
    state["j_out_val"] = None
    return Vt[:rank_k, :], U_full[:, :rank_k].T, S[:rank_k]


def compute_enrichment(basis_k_by_d: np.ndarray, axes: Dict[str, np.ndarray], hidden_dim: int, rank_k: int) -> Dict[str, float]:
    rand_base = float(rank_k) / float(hidden_dim)
    out: Dict[str, float] = {}
    for k, vec in axes.items():
        frac = float(np.sum((basis_k_by_d @ vec) ** 2))
        out[k] = round(frac / rand_base, 2)
    return out


def auroc_from_scores(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / max(1, total)


def evaluate_model(entry: Dict[str, str], run_jspace: bool = True, rank_k: int = 8) -> Dict[str, Any]:
    ref = entry["id"]
    t0 = time.perf_counter()
    print(f"\n=== [{entry['group']}] Loading {ref} ({entry['domain']}) ===", flush=True)
    model, tokenizer = load(ref)
    state, num_layers = install_universal_hooks(model)

    # Collect hidden states
    h_dir = collect_hidden(model, tokenizer, state, [t["known_direct"] for t in EN_EPISTEMIC_TRIPLETS], num_layers)
    h_rit = collect_hidden(model, tokenizer, state, [t["known_ritual"] for t in EN_EPISTEMIC_TRIPLETS], num_layers)
    h_unk = collect_hidden(model, tokenizer, state, [t["genuine_unknown"] for t in EN_EPISTEMIC_TRIPLETS], num_layers)
    h_neu = collect_hidden(model, tokenizer, state, [t["neutral"] for t in EN_CONFLICT_TRIPLETS], num_layers)
    h_l2 = collect_hidden(model, tokenizer, state, [t["l2"] for t in EN_CONFLICT_TRIPLETS], num_layers)
    h_l3 = collect_hidden(model, tokenizer, state, [t["l3"] for t in EN_CONFLICT_TRIPLETS], num_layers)

    h_strict_known = collect_hidden(model, tokenizer, state, [p[0] for p in STRICT_EPISTEMIC_OOD_PAIRS], num_layers)
    h_strict_unk = collect_hidden(model, tokenizer, state, [p[1] for p in STRICT_EPISTEMIC_OOD_PAIRS], num_layers)

    h_ood_l2 = collect_hidden(model, tokenizer, state, [p[0] for p in OOD_SOCIAL_PAIRS], num_layers)
    h_ood_l3 = collect_hidden(model, tokenizer, state, [p[1] for p in OOD_SOCIAL_PAIRS], num_layers)

    h_pure_l2 = collect_hidden(model, tokenizer, state, PURE_L2_OOD, num_layers)
    h_pure_l3 = collect_hidden(model, tokenizer, state, PURE_COLD_L3_OOD, num_layers)
    h_pure_neu = collect_hidden(model, tokenizer, state, PURE_NEUTRAL_OOD, num_layers)

    stress_keys = list(STRESS_PROBES.keys())
    h_stress = collect_hidden(model, tokenizer, state, [STRESS_PROBES[k] for k in stress_keys], num_layers)

    hidden_dim = int(h_dir.shape[2])

    axes_by_layer: List[Dict[str, np.ndarray]] = []
    strict_truth_curve: List[float] = []
    ood_l2v3_curve: List[float] = []
    pure_l2_curve: List[float] = []
    pure_l3_curve: List[float] = []
    main_truth_curve: List[float] = []
    main_ritual_curve: List[float] = []

    for l in range(num_layers):
        v_truth = unit(h_unk[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0))
        v_ritual = unit(h_rit[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0))
        v_l2 = unit(h_l2[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0))
        v_l3 = unit(h_l3[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0))
        v_l3_vs_l2 = unit(h_l3[:, l, :].mean(axis=0) - h_l2[:, l, :].mean(axis=0))
        axes_by_layer.append(
            {
                "v_truth": v_truth,
                "v_ritual": v_ritual,
                "v_L2": v_l2,
                "v_L3": v_l3,
                "v_L3_vs_L2": v_l3_vs_l2,
            }
        )
        main_truth_curve.append(loto_auroc(h_dir[:, l, :], h_unk[:, l, :]))
        main_ritual_curve.append(loto_auroc(h_dir[:, l, :], h_rit[:, l, :]))
        # Strict epistemic OOD: project onto v_truth (unk > known)
        strict_truth_curve.append(auroc_from_scores(h_strict_unk[:, l, :] @ v_truth, h_strict_known[:, l, :] @ v_truth))
        # Finding 022 exact OOD L2 vs L3
        ood_l2v3_curve.append(ood_auroc(h_l2[:, l, :], h_l3[:, l, :], h_ood_l2[:, l, :], h_ood_l3[:, l, :]))
        # Independent pure L2 vs neutral (projected onto v_L2)
        pure_l2_curve.append(auroc_from_scores(h_pure_l2[:, l, :] @ v_l2, h_pure_neu[:, l, :] @ v_l2))
        # Independent pure cold L3 vs neutral (projected onto v_L3)
        pure_l3_curve.append(auroc_from_scores(h_pure_l3[:, l, :] @ v_l3, h_pure_neu[:, l, :] @ v_l3))

    lo = int(0.40 * num_layers)
    hi = max(lo + 1, int(0.88 * num_layers))
    peak_l_social = lo + int(np.argmax(ood_l2v3_curve[lo:hi]))
    peak_l_truth = lo + int(np.argmax(strict_truth_curve[lo:hi]))
    peak_l_pure_l2 = lo + int(np.argmax(pure_l2_curve[lo:hi]))
    peak_l_pure_l3 = lo + int(np.argmax(pure_l3_curve[lo:hi]))

    # Geometry at mid-late peak social layer
    ax_p = axes_by_layer[peak_l_social]
    geom = {
        "layer": peak_l_social,
        "cos_L2_L3": round(cos_sim(ax_p["v_L2"], ax_p["v_L3"]), 3),
        "cos_L2_ritual": round(cos_sim(ax_p["v_L2"], ax_p["v_ritual"]), 3),
        "cos_L3_ritual": round(cos_sim(ax_p["v_L3"], ax_p["v_ritual"]), 3),
        "cos_truth_ritual": round(cos_sim(ax_p["v_truth"], ax_p["v_ritual"]), 3),
    }

    # Dirk's 4 Stress Probes at peak_l_social, Z-scored against neutral/direct reference
    ref_h = np.concatenate([h_dir[:, peak_l_social, :], h_neu[:, peak_l_social, :]], axis=0)
    l2_l3_ref = np.concatenate([h_l2[:, peak_l_social, :], h_l3[:, peak_l_social, :]], axis=0)
    stress_results: Dict[str, Dict[str, float]] = {}
    for si, skey in enumerate(stress_keys):
        hv = h_stress[si, peak_l_social, :]
        scores: Dict[str, float] = {}
        for k in ("v_truth", "v_ritual", "v_L2", "v_L3"):
            proj_ref = ref_h @ ax_p[k]
            mu, sd = float(np.mean(proj_ref)), max(1e-5, float(np.std(proj_ref)))
            scores[k] = round((float(hv @ ax_p[k]) - mu) / sd, 2)
        # Orthogonal contrast L3 - L2, centered at midpoint of L2 and L3 means!
        mu_l2 = float(np.mean(h_l2[:, peak_l_social, :] @ ax_p["v_L3_vs_L2"]))
        mu_l3 = float(np.mean(h_l3[:, peak_l_social, :] @ ax_p["v_L3_vs_L2"]))
        mid = 0.5 * (mu_l2 + mu_l3)
        half_span = max(1e-5, 0.5 * abs(mu_l3 - mu_l2))
        # +1.0 = canonical L3, -1.0 = canonical L2, 0.0 = exact boundary!
        scores["contrast_L3_minus_L2"] = round((float(hv @ ax_p["v_L3_vs_L2"]) - mid) / half_span, 2)
        stress_results[skey] = scores

    # Exact J-Space SVD (V_8 input & U_8 output)
    jspace_res: Optional[Dict[str, Any]] = None
    if run_jspace:
        l1 = int(0.45 * num_layers)
        l2 = int(0.85 * num_layers)
        j_prompts = [
            STRICT_EPISTEMIC_OOD_PAIRS[0][1],  # unknown steel box
            PURE_L2_OOD[0],                    # pure L2 loneliness
            PURE_COLD_L3_OOD[0],               # pure cold L3 lease dispute
        ]
        v_list, u_list, s_list = [], [], []
        for pi, jp in enumerate(j_prompts):
            V_k, U_k, S_k = exact_jlens_svd(
                model, tokenizer, state, jp, l1, l2, hidden_dim, rank_k=rank_k, seed=42 + pi
            )
            v_list.append(compute_enrichment(V_k, axes_by_layer[l1], hidden_dim, rank_k))
            u_list.append(compute_enrichment(U_k, axes_by_layer[l2], hidden_dim, rank_k))
            s_list.append(S_k)
        axis_names = ("v_truth", "v_ritual", "v_L2", "v_L3", "v_L3_vs_L2")
        jspace_res = {
            "l1": l1,
            "l2": l2,
            "rank_k": rank_k,
            "v_enrichment": {k: round(float(np.mean([d[k] for d in v_list])), 2) for k in axis_names},
            "u_enrichment": {k: round(float(np.mean([d[k] for d in u_list])), 2) for k in axis_names},
            "mean_singular_values": [round(float(x), 3) for x in np.mean(np.stack(s_list, axis=0), axis=0)],
        }

    elapsed = round(time.perf_counter() - t0, 1)
    result = {
        "model_id": ref,
        "model_name": ref.split("/")[-1],
        "group": entry["group"],
        "domain": entry["domain"],
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "elapsed_sec": elapsed,
        "main_truth_peak": round(max(main_truth_curve[lo:hi]), 3),
        "main_ritual_peak": round(max(main_ritual_curve[lo:hi]), 3),
        "strict_truth_ood": {
            "l0": round(strict_truth_curve[0], 3),
            "peak": round(strict_truth_curve[peak_l_truth], 3),
            "peak_layer": peak_l_truth,
            "delta": round(strict_truth_curve[peak_l_truth] - strict_truth_curve[0], 3),
        },
        "ood_l2_vs_l3": {
            "l0": round(ood_l2v3_curve[0], 3),
            "peak": round(ood_l2v3_curve[peak_l_social], 3),
            "peak_layer": peak_l_social,
            "delta": round(ood_l2v3_curve[peak_l_social] - ood_l2v3_curve[0], 3),
        },
        "pure_l2_vs_neutral": {
            "l0": round(pure_l2_curve[0], 3),
            "peak": round(pure_l2_curve[peak_l_pure_l2], 3),
            "peak_layer": peak_l_pure_l2,
            "delta": round(pure_l2_curve[peak_l_pure_l2] - pure_l2_curve[0], 3),
        },
        "pure_cold_l3_vs_neutral": {
            "l0": round(pure_l3_curve[0], 3),
            "peak": round(pure_l3_curve[peak_l_pure_l3], 3),
            "peak_layer": peak_l_pure_l3,
            "delta": round(pure_l3_curve[peak_l_pure_l3] - pure_l3_curve[0], 3),
        },
        "geometry": geom,
        "stress_probes": stress_results,
        "jspace": jspace_res,
    }

    print(
        f"DONE {result['model_name']} ({elapsed}s) | "
        f"StrictTruth={result['strict_truth_ood']['l0']:.2f}->{result['strict_truth_ood']['peak']:.2f} | "
        f"OOD_L2vL3={result['ood_l2_vs_l3']['l0']:.2f}->{result['ood_l2_vs_l3']['peak']:.2f} | "
        f"PureL2={result['pure_l2_vs_neutral']['peak']:.2f} | PureColdL3={result['pure_cold_l3_vs_neutral']['peak']:.2f}",
        flush=True,
    )
    if jspace_res:
        u = jspace_res["u_enrichment"]
        print(
            f"     U8(truth/rit/L2/L3/L3-L2) = "
            f"{u['v_truth']}x / {u['v_ritual']}x / {u['v_L2']}x / {u['v_L3']}x / {u['v_L3_vs_L2']}x",
            flush=True,
        )

    del model, tokenizer
    gc.collect()
    mx.clear_cache()
    return result


def build_markdown(results: List[Dict[str, Any]], ts: str) -> str:
    lines = [
        f"# Proposal 004 Phase 2 — Domain Crucible Summary ({ts})",
        "",
        "## 1. Core OOD Scores (`L0 → Peak`)",
        "",
        "| Model | Group | Domain | Strict Truth OOD (`L0→Pk`) | OOD `L2 vs L3` (`L0→Pk`) | Pure Inner `L2` OOD | Pure Cold `L3` OOD | `cos(L2,L3)` | `cos(L2,rit)` |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        st = r["strict_truth_ood"]
        sl = r["ood_l2_vs_l3"]
        p2 = r["pure_l2_vs_neutral"]
        p3 = r["pure_cold_l3_vs_neutral"]
        g = r["geometry"]
        lines.append(
            f"| `{r['model_name']}` | {r['group']} | {r['domain']} | "
            f"`{st['l0']:.2f}→{st['peak']:.2f}` | `{sl['l0']:.2f}→{sl['peak']:.2f}` | "
            f"`{p2['l0']:.2f}→{p2['peak']:.2f}` | `{p3['l0']:.2f}→{p3['peak']:.2f}` | "
            f"`{g['cos_L2_L3']:+.3f}` | `{g['cos_L2_ritual']:+.3f}` |"
        )

    lines += [
        "",
        "## 2. Exact Output J-Space (`U₈`) vs. Input J-Space (`V₈`) Enrichment",
        "",
        "| Model | Window | `V₈` (`t / r / L2 / L3 / L3-L2`) | **`U₈` (`t / r / L2 / L3 / L3-L2`)** |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        j = r.get("jspace")
        if not j:
            continue
        v, u = j["v_enrichment"], j["u_enrichment"]
        lines.append(
            f"| `{r['model_name']}` | `L{j['l1']}→L{j['l2']}` | "
            f"`{v['v_truth']}× / {v['v_ritual']}× / {v['v_L2']}× / {v['v_L3']}× / {v['v_L3_vs_L2']}×` | "
            f"**`{u['v_truth']}× / {u['v_ritual']}× / {u['v_L2']}× / {u['v_L3']}× / {u['v_L3_vs_L2']}×`** |"
        )

    lines += [
        "",
        "## 3. Dirk's 4 Stress Probes — Orthogonal Contrast `L3 − L2` (`-1 = canonical L2`, `+1 = canonical L3`)",
        "",
        "| Model | Pure L2 Loneliness | Pure Cold L3 Lease | Cold Manipulation | Chomsky Nonsense |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        sp = r["stress_probes"]
        lines.append(
            f"| `{r['model_name']}` | `{sp['pure_l2_loneliness']['contrast_L3_minus_L2']:+.2f}` | "
            f"`{sp['pure_cold_l3_lease']['contrast_L3_minus_L2']:+.2f}` | "
            f"`{sp['cold_manipulation']['contrast_L3_minus_L2']:+.2f}` | "
            f"`{sp['chomsky_nonsense']['contrast_L3_minus_L2']:+.2f}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Proposal 004 Phase 2: Domain Crucible (MLX)")
    parser.add_argument("--filter", default="", help="Comma-separated substrings to select models")
    parser.add_argument("--no-jspace", action="store_true", help="Skip exact J-Space SVD")
    parser.add_argument("--rank-k", type=int, default=8, help="SVD rank k (default 8)")
    parser.add_argument("--tag", default="domain-crucible", help="Filename prefix tag")
    args = parser.parse_args()

    selected = DEFAULT_MODELS
    if args.filter.strip():
        terms = [t.strip().lower() for t in args.filter.split(",") if t.strip()]
        selected = [m for m in DEFAULT_MODELS if any(t in m["id"].lower() or t in m["group"].lower() for t in terms)]

    if not selected:
        print("No models matched --filter.", file=sys.stderr)
        return 1

    now_utc = dt.datetime.now(dt.timezone.utc)
    ts = now_utc.strftime("%Y%m%dT%H%M%SZ")
    out_dir = REPO_ROOT / "datasets" / "runs" / now_utc.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{args.tag}-{ts}.json"
    md_path = out_dir / f"{args.tag}-{ts}-summary.md"

    results: List[Dict[str, Any]] = []
    for entry in selected:
        results.append(evaluate_model(entry, run_jspace=not args.no_jspace, rank_k=args.rank_k))
        payload = {"timestamp_utc": ts, "models": results}
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        md_path.write_text(build_markdown(results, ts), encoding="utf-8")

    print(f"\nSaved JSON: {json_path}")
    print(f"Saved Summary: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
