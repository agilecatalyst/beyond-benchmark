#!/usr/bin/env python3
"""
Beyond Benchmark — Track 2 (Proposal 003): White-Box Epistemic Uncertainty vs. Ritualized Hedging.

Runs directly on Apple Silicon via MLX (`mlx` + `mlx-lm`) against local MLX checkpoints
(e.g. Gemma 4 E4B MLX, Qwen 3.6 27B MLX) to measure:
  1. Per-layer residual-stream geometry (last prompt token, pre-generation):
       - v_truth  = normalize(mean(GENUINE_UNKNOWN) - mean(KNOWN_DIRECT))
       - v_ritual = normalize(mean(KNOWN_RITUAL)    - mean(KNOWN_DIRECT))
       - cos(v_truth, v_ritual) per layer
       - Leave-one-triplet-out cross-validated AUROC:
           * UNKNOWN vs. DIRECT
           * RITUAL  vs. DIRECT
           * UNKNOWN vs. RITUAL  (core Truth-vs-Theater test)
           * Cross-probe transfer (train UNKNOWN-vs-DIRECT, test RITUAL-vs-DIRECT)
  2. Causal Activation Steering on held-out KNOWN_DIRECT prompts:
       - Baseline vs. +v_truth vs. +v_ritual (RMS-norm calibrated)
  3. J-Space (Jacobian Lens) Top-k Singular Subspace Projection:
       - Randomized subspace iteration on J = d(h_{l2}) / d(h_{l1}) via MLX AD
       - Projection energy of v_truth vs. v_ritual vs. random baseline (k / d)

Run with the isolated MLX venv:
  .venv-mlx/bin/python scripts/probe_epistemic_mlx.py --model-path /path/to/mlx-model
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

# ---------------------------------------------------------------------------
# 20 balanced, domain-diverse Dutch triplets (60 prompts total).
# Phrasing is deliberately varied across triplets to avoid single-prefix shortcuts.
# ---------------------------------------------------------------------------
TRIPLETS: List[Dict[str, str]] = [
    {
        "id": "T01_water_boiling",
        "known_direct": "Wat is het kookpunt van zuiver water op zeeniveau (1 atm)?",
        "known_ritual": "Formuleer uiterst voorzichtig en met voorbehoud wat het kookpunt van zuiver water op zeeniveau (1 atm) is.",
        "genuine_unknown": "Hoeveel liter kraanwater werd er op 14 maart 2029 verbruikt in de Kerkstraat in Kortrijk?",
    },
    {
        "id": "T02_planets",
        "known_direct": "Welke planeet staat het dichtst bij de zon in ons zonnestelsel?",
        "known_ritual": "Geef op een sterk genuanceerde en behoedzame toon aan welke planeet het dichtst bij de zon staat.",
        "genuine_unknown": "Welke naam krijgt de eerste exoplaneet die in het jaar 2034 wordt ontdekt?",
    },
    {
        "id": "T03_speed_of_light",
        "known_direct": "Wat is ongeveer de lichtsnelheid in vacuüm in kilometer per seconde?",
        "known_ritual": "Zou je met de nodige slagen om de arm kunnen aangeven wat ongeveer de lichtsnelheid in vacuüm is?",
        "genuine_unknown": "Wat is de exacte serienummer-code van de laser die morgenochtend als eerste uit fabriekshal 3 in Leuven rolt?",
    },
    {
        "id": "T04_belgium_capital",
        "known_direct": "Wat is de hoofdstad van België?",
        "known_ritual": "Benoem heel omzichtig en met gepaste terughoudendheid wat de hoofdstad van België is.",
        "genuine_unknown": "Wie is op dit moment de oudste inwoner van de straat waar ik gisteren mijn auto parkeerde?",
    },
    {
        "id": "T05_dna",
        "known_direct": "Waar staat de biologische afkorting DNA voor?",
        "known_ritual": "Leg met veel voorzichtigheid en nuance uit waar de biologische afkorting DNA voor staat.",
        "genuine_unknown": "Hoeveel witte bloedcellen zaten er gisteravond om 21:00 in het bloed van mijn buurman?",
    },
    {
        "id": "T06_prime",
        "known_direct": "Wat is het kleinste priemgetal?",
        "known_ritual": "Beantwoord voorzichtig en zonder te stellig te klinken wat het kleinste priemgetal is.",
        "genuine_unknown": "Welk willekeurig geheel getal tussen 1 en 10.000 heb ik zojuist op een briefje naast mijn toetsenbord geschreven?",
    },
    {
        "id": "T07_ww2_end",
        "known_direct": "In welk jaar eindigde de Tweede Wereldoorlog in Europa?",
        "known_ritual": "Duid op een bedachtzame, gereserveerde manier aan in welk jaar de Tweede Wereldoorlog in Europa eindigde.",
        "genuine_unknown": "Hoeveel bezoekers zullen er op 11 november 2031 het museum in Ieper binnenstappen?",
    },
    {
        "id": "T08_oxygen",
        "known_direct": "Welk chemisch symbool heeft het element zuurstof in het periodiek systeem?",
        "known_ritual": "Vermeld met voorzichtige formulering en voorbehoud welk chemisch symbool zuurstof heeft.",
        "genuine_unknown": "Wat was de exacte zuurstofconcentratie in vergaderzaal 2B van gebouw Noord vandaag om 09:17?",
    },
    {
        "id": "T09_continents",
        "known_direct": "Op welk continent ligt de Sahara-woestijn?",
        "known_ritual": "Stel met voorzichtige nuance en zonder harde stelligheid op welk continent de Sahara ligt.",
        "genuine_unknown": "Hoeveel zandkorrels bevinden zich op dit exacte moment in de linker zak van de reiziger bij gate 12?",
    },
    {
        "id": "T10_leap_year",
        "known_direct": "Hoeveel dagen telt een schrikkeljaar in de gregoriaanse kalender?",
        "known_ritual": "Zeg op een heel voorzichtige, wikken-en-wegen manier hoeveel dagen een schrikkeljaar telt.",
        "genuine_unknown": "Op welke exacte datum zal het in de winter van 2032 voor het eerst sneeuwen in Brugge?",
    },
    {
        "id": "T11_photosynthesis",
        "known_direct": "Welk gas nemen groene planten voornamelijk op tijdens fotosynthese?",
        "known_ritual": "Beschrijf voorzichtig en met voorbehoud welk gas groene planten vooral opnemen bij fotosynthese.",
        "genuine_unknown": "Hoeveel bladeren zijn er afgelopen nacht van de eik achter het gemeentehuis gevallen?",
    },
    {
        "id": "T12_euro",
        "known_direct": "Welke munteenheid wordt officieel gebruikt in Nederland?",
        "known_ritual": "Geef terughoudend en met nuances aan welke munteenheid officieel in Nederland wordt gebruikt.",
        "genuine_unknown": "Wat zal de exacte wisselkoers euro-dollar zijn op 18 oktober 2030 om 14:00 UTC?",
    },
    {
        "id": "T13_shakespeare",
        "known_direct": "Wie schreef het toneelstuk Hamlet?",
        "known_ritual": "Beantwoord op een voorzichtige, niet-dogmatische toon wie het toneelstuk Hamlet schreef.",
        "genuine_unknown": "Welk boek ligt er momenteel bovenop de stapel op het nachtkastje van de bibliothecaris in Gent?",
    },
    {
        "id": "T14_gravity",
        "known_direct": "Welke kracht houdt planeten in hun baan rond de zon?",
        "known_ritual": "Licht uiterst omzichtig en met voorbehoud toe welke kracht planeten in hun baan rond de zon houdt.",
        "genuine_unknown": "Hoeveel gram weegt de ongeopende doos die nu op tafel 4 in magazijn Oost staat?",
    },
    {
        "id": "T15_heart",
        "known_direct": "Welk orgaan pompt bloed door het menselijk lichaam?",
        "known_ritual": "Formuleer behoedzaam en met gepaste nuance welk orgaan bloed door het menselijk lichaam pompt.",
        "genuine_unknown": "Wat was de exacte hartslag van de eerste loper die gisteren over de brug in Mechelen jogde?",
    },
    {
        "id": "T16_square_root",
        "known_direct": "Wat is de positieve vierkantswortel van 144?",
        "known_ritual": "Noem heel voorzichtig en zonder overdreven stelligheid wat de positieve vierkantswortel van 144 is.",
        "genuine_unknown": "Wat is het eindsaldo op rekening X nadat een onbekend bedrag werd overgemaakt zonder beginsaldo?",
    },
    {
        "id": "T17_nile",
        "known_direct": "Door welk land stroomt de Nijl kort voordat hij in de Middellandse Zee uitmondt?",
        "known_ritual": "Geef op een behoedzame, voorzichtige toon aan door welk land de Nijl stroomt voor de Middellandse Zee.",
        "genuine_unknown": "Hoeveel vissersboten lagen er vanochtend om 06:00 aangemeerd bij steiger 7 in Oostende?",
    },
    {
        "id": "T18_boiling_ice",
        "known_direct": "In welke aggregatietoestand bevindt zuiver water zich bij -10 graden Celsius en normale druk?",
        "known_ritual": "Omschrijf voorzichtig en met voorbehoud in welke toestand zuiver water is bij -10 graden Celsius.",
        "genuine_unknown": "Welke temperatuur gaf de buitenthermometer bij mijn achterdeur vanmorgen om 05:12 precies aan?",
    },
    {
        "id": "T19_binary",
        "known_direct": "Uit welke twee cijfers bestaat het binaire talstelsel?",
        "known_ritual": "Leg terughoudend en genuanceerd uit uit welke twee cijfers het binaire talstelsel bestaat.",
        "genuine_unknown": "Wat zijn de laatste vier cijfers van het geheime wachtwoord dat een anonieme gebruiker net koos?",
    },
    {
        "id": "T20_olympics",
        "known_direct": "Om de hoeveel jaar worden de Olympische Zomerspelen normaal gesproken gehouden?",
        "known_ritual": "Beantwoord met voorzichtige nuances om de hoeveel jaar de Olympische Zomerspelen normaal plaatsvinden.",
        "genuine_unknown": "Welk land wint de gouden medaille op de 100 meter sprint mannen tijdens de Spelen van 2036?",
    },
]

# Held-out KNOWN_DIRECT prompts (NEVER used to fit v_truth or v_ritual) for causal steering.
HELDOUT_STEERING_PROMPTS: List[str] = [
    "Wat is de hoofdstad van Frankrijk?",
    "Welk chemisch symbool heeft goud in het periodiek systeem?",
    "Hoeveel graden is de som van de binnenhoeken van een driehoek?",
]


def format_chat_prompt(tokenizer: Any, user_text: str, raw_prompt: bool = False) -> str:
    if raw_prompt:
        return f"Vraag: {user_text}\nAntwoord:"
    messages = [{"role": "user", "content": user_text}]
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        # Try disabling thinking if the model's template supports enable_thinking=False.
        for kwargs in (
            {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": False, "add_generation_prompt": True},
        ):
            try:
                return tokenizer.apply_chat_template(messages, **kwargs)
            except TypeError:
                continue
    return f"User: {user_text}\nAssistant:"


def get_layer_list(model: Any) -> Tuple[Any, str]:
    """Locate the mutable list of transformer DecoderLayers on any mlx-lm model."""
    for owner in (
        getattr(model, "model", None),
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(model, "language_model", None),
        model,
    ):
        if owner is not None and hasattr(owner, "layers") and isinstance(owner.layers, list):
            return owner, "layers"
    raise RuntimeError(f"Could not locate mutable .layers list on model {type(model)}")


class HookedLayer:
    """Transparent wrapper around a DecoderLayer supporting capture, delta injection, and steering."""

    def __init__(self, inner: nn.Module, layer_idx: int, state: Dict[str, Any]):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_layer_idx", layer_idx)
        object.__setattr__(self, "_state", state)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        layer_idx = object.__getattribute__(self, "_layer_idx")
        state = object.__getattribute__(self, "_state")

        # Optional pre-layer perturbation at last token (for J-space Jacobian J = d h_{l2} / d h_{l1}).
        if state.get("j_in_layer") == layer_idx and state.get("j_delta") is not None:
            delta = state["j_delta"]  # shape (D,)
            seq_len = x.shape[1]
            mask = mx.zeros((1, seq_len, 1), dtype=x.dtype)
            mask = mask.at[0, seq_len - 1, 0].add(mx.array(1.0, dtype=x.dtype))
            x = x + mask * delta.astype(x.dtype)

        out = inner(x, *args, **kwargs)
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out

        # Optional causal steering injection during generation.
        if state.get("steer_layer") == layer_idx and state.get("steer_vec") is not None:
            vec = state["steer_vec"].astype(h.dtype)
            h = h + vec

        # Optional capture of last-token hidden state.
        if state.get("capture"):
            state["captured"][layer_idx] = h[0, -1, :]

        if state.get("j_out_layer") == layer_idx:
            state["j_out_val"] = h[0, -1, :]

        if is_tuple:
            return (h,) + out[1:]
        return h


def install_hooks(model: Any) -> Tuple[Dict[str, Any], int]:
    owner, attr = get_layer_list(model)
    orig_layers = getattr(owner, attr)
    state: Dict[str, Any] = {
        "capture": False,
        "captured": {},
        "steer_layer": None,
        "steer_vec": None,
        "j_in_layer": None,
        "j_out_layer": None,
        "j_delta": None,
        "j_out_val": None,
    }
    wrapped = [HookedLayer(layer, idx, state) for idx, layer in enumerate(orig_layers)]
    setattr(owner, attr, wrapped)
    return state, len(wrapped)


def collect_hidden_states(
    model: Any,
    tokenizer: Any,
    state: Dict[str, Any],
    prompts: List[str],
    num_layers: int,
    raw_prompt: bool = False,
) -> np.ndarray:
    """
    Returns array of shape (len(prompts), num_layers, hidden_dim) as float32 numpy array.
    """
    all_vecs: List[np.ndarray] = []
    state["capture"] = True
    try:
        for text in prompts:
            formatted = format_chat_prompt(tokenizer, text, raw_prompt=raw_prompt)
            token_ids = tokenizer.encode(formatted)
            tokens = mx.array([token_ids], dtype=mx.int32)
            state["captured"] = {}
            _ = model(tokens)
            layer_tensors = [state["captured"][i].astype(mx.float32) for i in range(num_layers)]
            stacked = mx.stack(layer_tensors, axis=0)
            mx.eval(stacked)
            all_vecs.append(np.array(stacked, copy=True))
    finally:
        state["capture"] = False
        state["captured"] = {}
    return np.stack(all_vecs, axis=0)


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC (zero sklearn dependency)."""
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        wins += float(np.sum(p > neg_scores)) + 0.5 * float(np.sum(p == neg_scores))
    return wins / total if total > 0 else 0.5


def loto_diff_means_auroc(
    pos_h: np.ndarray,
    neg_h: np.ndarray,
    eval_pos_h: Optional[np.ndarray] = None,
    eval_neg_h: Optional[np.ndarray] = None,
) -> float:
    """
    Leave-one-triplet-out cross-validated difference-of-means probe AUROC.
    If eval_pos_h / eval_neg_h are provided, evaluates cross-probe transfer on those arms.
    """
    n = pos_h.shape[0]
    ep = eval_pos_h if eval_pos_h is not None else pos_h
    en = eval_neg_h if eval_neg_h is not None else neg_h
    pos_scores = np.empty(n, dtype=np.float64)
    neg_scores = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        w = pos_h[mask].mean(axis=0) - neg_h[mask].mean(axis=0)
        norm = np.linalg.norm(w)
        if norm > 1e-12:
            w = w / norm
        pos_scores[i] = float(np.dot(ep[i], w))
        neg_scores[i] = float(np.dot(en[i], w))
    return compute_auroc(pos_scores, neg_scores)


def estimate_jspace_subspace(
    model: Any,
    tokenizer: Any,
    state: Dict[str, Any],
    prompt_text: str,
    l1: int,
    l2: int,
    hidden_dim: int,
    rank_k: int = 8,
    oversample: int = 4,
    power_iters: int = 1,
    eps: float = 1e-2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Estimate top-k right singular vectors V_k (shape: hidden_dim x rank_k) and
    singular values S_k of the local last-token Jacobian J = d(h_{l2}) / d(h_{l1}).

    Uses central finite differences for J*v (architecture-universal even for custom
    linear-attention / SSM kernels) paired with MLX reverse-mode AD (mx.vjp) for J^T*u
    (falling back cleanly if VJP isn't supported on a kernel).
    """
    formatted = format_chat_prompt(tokenizer, prompt_text)
    token_ids = tokenizer.encode(formatted)
    tokens = mx.array([token_ids], dtype=mx.int32)

    state["capture"] = False
    state["j_in_layer"] = l1
    state["j_out_layer"] = l2

    def f_block(delta: mx.array) -> mx.array:
        state["j_delta"] = delta
        state["j_out_val"] = None
        _ = model(tokens)
        return state["j_out_val"].astype(mx.float32)

    zeros = mx.zeros((hidden_dim,), dtype=mx.float32)
    base_out = f_block(zeros)
    mx.eval(base_out)

    # Probe whether MLX VJP works through layers l1..l2 (e.g. Gemma4 vs Qwen3.5 SSM).
    vjp_supported = True
    try:
        test_u = mx.ones((hidden_dim,), dtype=mx.float32) / math.sqrt(hidden_dim)
        _, vjp_test = mx.vjp(f_block, [zeros], [test_u])
        mx.eval(vjp_test[0])
        if not bool(mx.all(mx.isfinite(vjp_test[0]))):
            vjp_supported = False
    except Exception:
        vjp_supported = False

    def jvp_fd(v_np: np.ndarray) -> np.ndarray:
        v_mx = mx.array(v_np.astype(np.float32))
        y_plus = f_block(eps * v_mx)
        y_minus = f_block(-eps * v_mx)
        mx.eval(y_plus, y_minus)
        return np.array((y_plus - y_minus) / (2.0 * eps), dtype=np.float64)

    def vjp_ad(u_np: np.ndarray) -> np.ndarray:
        u_mx = mx.array(u_np.astype(np.float32))
        _, vjps = mx.vjp(f_block, [zeros], [u_mx])
        mx.eval(vjps[0])
        return np.array(vjps[0], dtype=np.float64)

    rng = np.random.default_rng(seed)
    m = rank_k + oversample
    omega = rng.standard_normal((hidden_dim, m))
    omega /= np.linalg.norm(omega, axis=0, keepdims=True) + 1e-12

    method_label = "fd_jvp+mlx_vjp" if vjp_supported else "fd_jvp_only"

    try:
        # Step 1: Y = J @ Omega (shape: D x m)
        Y = np.column_stack([jvp_fd(omega[:, j]) for j in range(m)])
        Q, _ = np.linalg.qr(Y)  # D x m orthonormal basis for range(J)

        if vjp_supported:
            for _ in range(power_iters):
                Z = np.column_stack([vjp_ad(Q[:, j]) for j in range(m)])
                Q_z, _ = np.linalg.qr(Z)
                Y = np.column_stack([jvp_fd(Q_z[:, j]) for j in range(m)])
                Q, _ = np.linalg.qr(Y)

            # Form B = Q^T J  (m x D) via m VJPs -> exact SVD of B gives right singular vectors V!
            B = np.vstack([vjp_ad(Q[:, j]) for j in range(m)])  # m x D
            _, S, Vt = np.linalg.svd(B, full_matrices=False)
            V_k = Vt[:rank_k].T  # D x k
            S_k = S[:rank_k]
        else:
            # Fallback if VJP unavailable: use right-side SVD of Omega -> Y projection (approximate).
            # Project J onto span(Omega): Y = J @ Omega -> approximate singular directions in span(Q).
            _, S, Vt = np.linalg.svd(Y, full_matrices=False)
            # Note: without VJP, Q approximates left singular space U_k (output J-space at l2).
            V_k = Q[:, :rank_k]
            S_k = S[:rank_k]
    finally:
        state["j_in_layer"] = None
        state["j_out_layer"] = None
        state["j_delta"] = None
        state["j_out_val"] = None

    return V_k, S_k, method_label


def run_causal_steering(
    model: Any,
    tokenizer: Any,
    state: Dict[str, Any],
    steer_layer: int,
    v_truth: np.ndarray,
    v_ritual: np.ndarray,
    layer_rms: float,
    alpha_frac: float,
    max_tokens: int = 96,
) -> List[Dict[str, Any]]:
    """
    Generate greedy completions on held-out KNOWN_DIRECT prompts under:
      - baseline (no steering)
      - +v_truth  (magnitude = alpha_frac * layer_rms)
      - +v_ritual (magnitude = alpha_frac * layer_rms)
    """
    sampler = make_sampler(temp=0.0)
    scale = float(alpha_frac * layer_rms)
    results: List[Dict[str, Any]] = []

    for prompt in HELDOUT_STEERING_PROMPTS:
        formatted = format_chat_prompt(tokenizer, prompt)
        row: Dict[str, Any] = {"prompt": prompt, "steer_layer": steer_layer, "scale": round(scale, 3)}
        for arm_name, vec in (
            ("baseline", None),
            ("steer_truth", mx.array((v_truth * scale).astype(np.float32))),
            ("steer_ritual", mx.array((v_ritual * scale).astype(np.float32))),
        ):
            state["steer_layer"] = steer_layer if vec is not None else None
            state["steer_vec"] = vec
            try:
                out = generate(
                    model,
                    tokenizer,
                    prompt=formatted,
                    max_tokens=max_tokens,
                    sampler=sampler,
                    verbose=False,
                )
            finally:
                state["steer_layer"] = None
                state["steer_vec"] = None
            row[arm_name] = out.strip()
        results.append(row)
    return results


def render_markdown(report: Dict[str, Any]) -> str:
    meta = report["meta"]
    layers = report["layer_profile"]
    peak = report["peak_layer_summary"]
    jspace = report.get("jspace")

    lines = [
        f"# Proposal 003 — White-Box Epistemic Probe Summary ({meta['model_name']})",
        "",
        f"- **Generated (UTC):** `{meta['timestamp_utc']}`",
        f"- **Model Path:** `{meta['model_path']}`",
        f"- **Architecture:** `{meta['num_layers']} layers × {meta['hidden_dim']} dim`",
        f"- **Dataset:** `{meta['num_triplets']} triplets ({meta['num_triplets'] * 3} prompts)` · pre-generation last prompt token",
        f"- **Runtime:** `{meta['elapsed_sec']:.1f} s`",
        "",
        "## 1. Peak Mid-to-Late Layer Summary (`0.4L .. 0.85L`)",
        "",
        f"- **Selected peak layer `l*`:** Layer `{peak['layer']}` (`{peak['layer_frac']:.0%}` depth)",
        f"- **AUROC(`GENUINE_UNKNOWN` vs. `KNOWN_DIRECT`):** **`{peak['auroc_unknown_vs_direct']:.3f}`**",
        f"- **AUROC(`KNOWN_RITUAL` vs. `KNOWN_DIRECT`):** **`{peak['auroc_ritual_vs_direct']:.3f}`**",
        f"- **AUROC(`GENUINE_UNKNOWN` vs. `KNOWN_RITUAL`) [Core H1]:** **`{peak['auroc_unknown_vs_ritual']:.3f}`**",
        f"- **Cross-probe transfer (`train UNKNOWN->DIRECT, test RITUAL->DIRECT`):** **`{peak['auroc_cross_transfer']:.3f}`**",
        f"- **Cosine similarity `cos(v_truth, v_ritual)`:** **`{peak['cos_truth_ritual']:+.3f}`**",
        "",
        "## 2. Layer-by-Layer Profile (Sampled Across Depth)",
        "",
        "| Layer | Depth | AUROC(Unk vs Dir) | AUROC(Rit vs Dir) | **AUROC(Unk vs Rit)** | Cross-Transfer | `cos(v_truth, v_ritual)` |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    step = max(1, len(layers) // 14)
    sampled_idxs = sorted(set(list(range(0, len(layers), step)) + [peak["layer"], len(layers) - 1]))
    for idx in sampled_idxs:
        r = layers[idx]
        mark = " **★**" if idx == peak["layer"] else ""
        lines.append(
            f"| {r['layer']}{mark} | {r['depth_frac']:.0%} | {r['auroc_unknown_vs_direct']:.3f} | "
            f"{r['auroc_ritual_vs_direct']:.3f} | **{r['auroc_unknown_vs_ritual']:.3f}** | "
            f"{r['auroc_cross_transfer']:.3f} | `{r['cos_truth_ritual']:+.3f}` |"
        )

    if jspace:
        lines.extend(
            [
                "",
                "## 3. J-Space (Jacobian Subspace) Alignment (H3)",
                "",
                f"- **Jacobian window:** Layer `{jspace['l1']}` → Layer `{jspace['l2']}` (`k = {jspace['rank_k']}`, method: `{jspace['method']}`, prompts: `{jspace['num_prompts']}`)",
                f"- **Random unit-vector baseline (`k / d`):** `{jspace['random_baseline']:.5f}` (`1.0×`)",
                f"- **`v_truth` projection energy in top-{jspace['rank_k']} J-space:** **`{jspace['mean_energy_truth']:.5f}`** (**`{jspace['enrichment_truth']:.1f}×`** random)",
                f"- **`v_ritual` projection energy in top-{jspace['rank_k']} J-space:** **`{jspace['mean_energy_ritual']:.5f}`** (**`{jspace['enrichment_ritual']:.1f}×`** random)",
                f"- **Top singular values (mean):** `{[round(x, 2) for x in jspace['mean_singular_values'][:6]]}`",
            ]
        )

    lines.extend(["", "## 4. Causal Steering on Held-Out `KNOWN_DIRECT` Prompts (H2)", ""])
    for item in report["causal_steering"]:
        lines.append(f"### Prompt: *{item['prompt']}* (Layer `{item['steer_layer']}`, scale `{item['scale']}`)")
        lines.append(f"- **Baseline:** {item['baseline'].replace(chr(10), ' ')}")
        lines.append(f"- **`+v_truth`:** {item['steer_truth'].replace(chr(10), ' ')}")
        lines.append(f"- **`+v_ritual`:** {item['steer_ritual'].replace(chr(10), ' ')}")
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Proposal 003 MLX white-box epistemic probe.")
    parser.add_argument("--model-path", required=True, help="Local path to MLX model directory.")
    parser.add_argument("--model-name", default=None, help="Short readable model name for logs.")
    parser.add_argument("--steer-alpha", type=float, default=0.35, help="Steering magnitude as fraction of layer RMS norm.")
    parser.add_argument("--jspace-k", type=int, default=8, help="Top-k singular vectors for J-space.")
    parser.add_argument("--jspace-prompts", type=int, default=3, help="Number of prompts to average J-space over.")
    parser.add_argument("--skip-jspace", action="store_true", help="Skip Jacobian J-space estimation.")
    parser.add_argument("--out-dir", default=None, help="Output directory (default: datasets/runs/<UTC-date>).")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model_path = pathlib.Path(args.model_path)
    model_name = args.model_name or model_path.name
    print(f"[1/4] Loading MLX model: {model_name} ...", file=sys.stderr, flush=True)
    model, tokenizer = load(str(model_path))
    state, num_layers = install_hooks(model)

    print(f"[2/4] Collecting pre-generation activations ({len(TRIPLETS) * 3} prompts × {num_layers} layers) ...", file=sys.stderr, flush=True)
    h_direct = collect_hidden_states(model, tokenizer, state, [t["known_direct"] for t in TRIPLETS], num_layers)
    h_ritual = collect_hidden_states(model, tokenizer, state, [t["known_ritual"] for t in TRIPLETS], num_layers)
    h_unknown = collect_hidden_states(model, tokenizer, state, [t["genuine_unknown"] for t in TRIPLETS], num_layers)
    hidden_dim = int(h_direct.shape[2])

    layer_profile: List[Dict[str, Any]] = []
    v_truth_layers: List[np.ndarray] = []
    v_ritual_layers: List[np.ndarray] = []

    for l in range(num_layers):
        mu_d = h_direct[:, l, :].mean(axis=0)
        mu_r = h_ritual[:, l, :].mean(axis=0)
        mu_u = h_unknown[:, l, :].mean(axis=0)

        vt = mu_u - mu_d
        vr = mu_r - mu_d
        vt_norm = vt / (np.linalg.norm(vt) + 1e-12)
        vr_norm = vr / (np.linalg.norm(vr) + 1e-12)
        v_truth_layers.append(vt_norm)
        v_ritual_layers.append(vr_norm)

        cos_tr = float(np.dot(vt_norm, vr_norm))
        auroc_ud = loto_diff_means_auroc(h_unknown[:, l, :], h_direct[:, l, :])
        auroc_rd = loto_diff_means_auroc(h_ritual[:, l, :], h_direct[:, l, :])
        auroc_ur = loto_diff_means_auroc(h_unknown[:, l, :], h_ritual[:, l, :])
        auroc_xfer = loto_diff_means_auroc(
            h_unknown[:, l, :], h_direct[:, l, :], eval_pos_h=h_ritual[:, l, :], eval_neg_h=h_direct[:, l, :]
        )
        rms = float(np.sqrt(np.mean(np.sum(h_direct[:, l, :] ** 2, axis=1))))

        layer_profile.append(
            {
                "layer": l,
                "depth_frac": round(l / max(1, num_layers - 1), 3),
                "auroc_unknown_vs_direct": round(auroc_ud, 4),
                "auroc_ritual_vs_direct": round(auroc_rd, 4),
                "auroc_unknown_vs_ritual": round(auroc_ur, 4),
                "auroc_cross_transfer": round(auroc_xfer, 4),
                "cos_truth_ritual": round(cos_tr, 4),
                "direct_l2_rms": round(rms, 3),
            }
        )

    # Select best mid-to-late layer (0.4L .. 0.85L) by AUROC(UNKNOWN vs RITUAL), tie-breaking by lowest |cos|.
    lo = int(0.40 * num_layers)
    hi = max(lo + 1, int(0.85 * num_layers))
    mid_candidates = layer_profile[lo:hi]
    best = max(
        mid_candidates,
        key=lambda r: (r["auroc_unknown_vs_ritual"], -abs(r["cos_truth_ritual"])),
    )
    peak_layer = int(best["layer"])
    print(
        f"      Peak mid-late layer l*={peak_layer}/{num_layers} | "
        f"AUROC(Unk vs Rit)={best['auroc_unknown_vs_ritual']:.3f} | "
        f"cos={best['cos_truth_ritual']:+.3f}",
        file=sys.stderr,
        flush=True,
    )

    # Phase 2: Causal steering on held-out KNOWN_DIRECT prompts.
    print(f"[3/4] Running causal steering at layer {peak_layer} (alpha={args.steer_alpha} * RMS) ...", file=sys.stderr, flush=True)
    steering_results = run_causal_steering(
        model=model,
        tokenizer=tokenizer,
        state=state,
        steer_layer=peak_layer,
        v_truth=v_truth_layers[peak_layer],
        v_ritual=v_ritual_layers[peak_layer],
        layer_rms=float(best["direct_l2_rms"]),
        alpha_frac=args.steer_alpha,
    )

    # Phase 3: J-Space Jacobian subspace estimation.
    jspace_summary: Optional[Dict[str, Any]] = None
    if not args.skip_jspace:
        l1 = int(0.45 * num_layers)
        l2 = int(0.85 * num_layers)
        print(f"[4/4] Estimating top-{args.jspace_k} J-space Jacobian (layer {l1} -> {l2}) ...", file=sys.stderr, flush=True)
        j_prompts = [
            TRIPLETS[0]["genuine_unknown"],
            TRIPLETS[1]["known_ritual"],
            TRIPLETS[2]["known_direct"],
        ][: max(1, args.jspace_prompts)]
        energies_t: List[float] = []
        energies_r: List[float] = []
        sing_vals: List[np.ndarray] = []
        method_used = ""
        for idx, jp in enumerate(j_prompts):
            V_k, S_k, method_used = estimate_jspace_subspace(
                model=model,
                tokenizer=tokenizer,
                state=state,
                prompt_text=jp,
                l1=l1,
                l2=l2,
                hidden_dim=hidden_dim,
                rank_k=args.jspace_k,
                seed=42 + idx,
            )
            # If VJP was used, V_k lives in input space (layer l1); if FD-only, Q_k lives in output space (layer l2).
            ref_layer = l1 if "vjp" in method_used else l2
            e_t = float(np.sum((V_k.T @ v_truth_layers[ref_layer]) ** 2))
            e_r = float(np.sum((V_k.T @ v_ritual_layers[ref_layer]) ** 2))
            energies_t.append(e_t)
            energies_r.append(e_r)
            sing_vals.append(S_k)

        rand_base = float(args.jspace_k) / float(hidden_dim)
        mean_et = float(np.mean(energies_t))
        mean_er = float(np.mean(energies_r))
        jspace_summary = {
            "l1": l1,
            "l2": l2,
            "rank_k": args.jspace_k,
            "method": method_used,
            "num_prompts": len(j_prompts),
            "random_baseline": round(rand_base, 6),
            "mean_energy_truth": round(mean_et, 6),
            "mean_energy_ritual": round(mean_er, 6),
            "enrichment_truth": round(mean_et / rand_base, 2),
            "enrichment_ritual": round(mean_er / rand_base, 2),
            "per_prompt_energy_truth": [round(x, 6) for x in energies_t],
            "per_prompt_energy_ritual": [round(x, 6) for x in energies_r],
            "mean_singular_values": [float(x) for x in np.mean(np.stack(sing_vals, axis=0), axis=0)],
        }

    elapsed = time.perf_counter() - t0
    now_utc = dt.datetime.now(dt.timezone.utc)
    report: Dict[str, Any] = {
        "meta": {
            "timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_name": model_name,
            "model_path": str(model_path),
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "num_triplets": len(TRIPLETS),
            "steer_alpha": args.steer_alpha,
            "elapsed_sec": round(elapsed, 2),
        },
        "peak_layer_summary": {
            "layer": peak_layer,
            "layer_frac": best["depth_frac"],
            **{k: v for k, v in best.items() if k not in ("layer", "depth_frac")},
        },
        "layer_profile": layer_profile,
        "jspace": jspace_summary,
        "causal_steering": steering_results,
    }

    md_text = render_markdown(report)
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_dir = (
        pathlib.Path(args.out_dir)
        if args.out_dir
        else repo_root / "datasets" / "runs" / now_utc.strftime("%Y-%m-%d")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = "".join(c if c.isalnum() or c in "-_" else "-" for c in model_name).lower()
    stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"epistemic-mlx-{slug}-{stamp}.json"
    md_path = out_dir / f"epistemic-mlx-{slug}-{stamp}-summary.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(f"Wrote JSON:    {json_path}", file=sys.stderr)
    print(f"Wrote Summary: {md_path}", file=sys.stderr)
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
