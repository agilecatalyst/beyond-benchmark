#!/usr/bin/env python3
"""
Beyond Benchmark — Live Pythia J-Lens Observatory Server (MLX + Exact VJP/JVP SVD).

1. Serves an interactive dark/light Web UI (`docs/jlens-live.html`) on http://127.0.0.1:8765
2. In a background thread, steps through the cached EleutherAI Pythia scaling ladder
   (`pythia-70m`, `pythia-160m`, `pythia-410m`, `pythia-1.4b`) computing:
     - 4-axis compass (`v_truth`, `v_ritual`, `v_L2`, `v_L3`) + OOD keyword-free `L2 vs L3`
     - Exact local Jacobian SVD (`mx.vjp` + central-difference `jvp`) yielding BOTH:
         * Input J-Space V_k (right singular vectors at layer l1)
         * Output J-Space U_k (left singular vectors at layer l2)
       (directly resolving Hardening Checklist #3!)
   and saves permanent JSON + Markdown summary into `datasets/runs/<UTC-date>/`.
3. Exposes POST `/api/inspect` so the user can type ANY custom English question in the Web UI
   and inspect its 4-axis activations, token attention heatmap, and local J-Space live!
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.server
import json
import math
import pathlib
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
    ood_auroc,
)


class PythiaJLensHook:
    """Layer hook supporting hidden-state capture, attention-weight capture, and Jacobian delta."""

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

        if state.get("capture_attn"):
            attn = inner.attention
            ln_x = inner.input_layernorm(x)
            qkv = attn.query_key_value(ln_x)
            new_shape = qkv.shape[:-1] + (attn.num_attention_heads, 3 * attn.head_dim)
            qkv = qkv.reshape(*new_shape)
            queries, keys, _ = [t.transpose(0, 2, 1, 3) for t in qkv.split(3, -1)]
            queries = attn.rope(queries)
            keys = attn.rope(keys)
            q_last = queries[:, :, -1:, :].astype(mx.float32)
            k_f32 = keys.astype(mx.float32)
            scores = (q_last @ k_f32.transpose(0, 1, 3, 2)) * float(attn.scale)
            probs = mx.softmax(scores, axis=-1)  # (1, H, 1, L)
            state["attn_probs"][layer_idx] = probs[0, :, 0, :]  # (H, L)

        out = inner(x, *args, **kwargs)

        if state.get("capture"):
            state["captured"][layer_idx] = out[0, -1, :]
        if state.get("j_out_layer") == layer_idx:
            state["j_out_val"] = out[0, -1, :]

        return out


def install_pythia_hooks(model: Any) -> Tuple[Dict[str, Any], int]:
    orig = model.model.h
    state: Dict[str, Any] = {
        "capture": False,
        "capture_attn": False,
        "captured": {},
        "attn_probs": {},
        "j_in_layer": None,
        "j_out_layer": None,
        "j_delta": None,
        "j_out_val": None,
    }
    model.model.h = [PythiaJLensHook(layer, idx, state) for idx, layer in enumerate(orig)]
    return state, len(orig)


def collect_hidden(
    model: Any, tokenizer: Any, state: Dict[str, Any], prompts: List[str], num_layers: int
) -> np.ndarray:
    vecs: List[np.ndarray] = []
    state["capture"] = True
    state["capture_attn"] = False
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
    """
    Compute BOTH top-k right singular vectors V_k (input J-space at l1) AND
    top-k left singular vectors U_k (output J-space at l2) + singular values S_k
    for J = d(h_{l2}[last]) / d(h_{l1}[last]) using central-difference JVP + exact MLX VJP.
    """
    toks = mx.array([tokenizer.encode(format_raw_en(prompt_text))], dtype=mx.int32)
    state["capture"] = False
    state["capture_attn"] = False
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
    omega /= np.linalg.norm(omega, axis=0, keepdims=True) + 1e-12

    try:
        Y = np.column_stack([jvp_fd(omega[:, j]) for j in range(m)])
        Q, _ = np.linalg.qr(Y)  # D x m
        # 1 power iteration for sharp singular subspace accuracy
        Z = np.column_stack([vjp_ad(Q[:, j]) for j in range(m)])
        Qz, _ = np.linalg.qr(Z)
        Y = np.column_stack([jvp_fd(Qz[:, j]) for j in range(m)])
        Q, _ = np.linalg.qr(Y)

        # Exact B = Q^T J via m VJPs -> SVD(B) = U_b S V^T -> U = Q U_b, V = V
        B = np.vstack([vjp_ad(Q[:, j]) for j in range(m)])  # m x D
        U_b, S, Vt = np.linalg.svd(B, full_matrices=False)
        U_k = (Q @ U_b[:, :rank_k])  # D x k (output J-space at l2)
        V_k = Vt[:rank_k].T          # D x k (input J-space at l1)
        S_k = S[:rank_k]
    finally:
        state["j_in_layer"] = None
        state["j_out_layer"] = None
        state["j_delta"] = None
        state["j_out_val"] = None

    return V_k, U_k, S_k


def compute_enrichment(basis: np.ndarray, axes: Dict[str, np.ndarray], hidden_dim: int, rank_k: int) -> Dict[str, float]:
    rand_base = float(rank_k) / float(hidden_dim)
    return {
        k: round(float(np.sum((basis.T @ vec) ** 2)) / rand_base, 2)
        for k, vec in axes.items()
    }


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-12)


# Global thread-safe studio state
STUDIO_LOCK = threading.Lock()
MLX_LOCK = threading.Lock()
STUDIO_STATE: Dict[str, Any] = {
    "done": False,
    "progress_pct": 0,
    "status_message": "Starten van Pythia J-Lens ladder...",
    "logs": [],
    "models": [],
    "ready_models": [],
    "saved_summary_path": None,
}
LOADED_INTERACTIVE: Dict[str, Dict[str, Any]] = {}


def log_msg(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, file=sys.stderr, flush=True)
    with STUDIO_LOCK:
        STUDIO_STATE["logs"].append(line)


def run_ladder_worker(model_refs: List[str], rank_k: int = 8) -> None:
    total = len(model_refs)
    j_prompts = [
        EN_EPISTEMIC_TRIPLETS[0]["genuine_unknown"],
        EN_CONFLICT_TRIPLETS[0]["l2"],
        EN_CONFLICT_TRIPLETS[0]["l3"],
    ]

    for idx, ref in enumerate(model_refs):
        name = ref.split("/")[-1]
        with STUDIO_LOCK:
            STUDIO_STATE["status_message"] = f"Bezig met {name} ({idx + 1}/{total})..."
            STUDIO_STATE["progress_pct"] = int((idx / total) * 100)
        log_msg(f"Laden {name} ({ref})...")

        t0 = time.perf_counter()
        with MLX_LOCK:
            model, tokenizer = load(ref)
            state, num_layers = install_pythia_hooks(model)

            log_msg(f"{name}: verzamelen 4-assen activaties ({num_layers} lagen)...")
            h_dir = collect_hidden(model, tokenizer, state, [t["known_direct"] for t in EN_EPISTEMIC_TRIPLETS], num_layers)
            h_rit = collect_hidden(model, tokenizer, state, [t["known_ritual"] for t in EN_EPISTEMIC_TRIPLETS], num_layers)
            h_unk = collect_hidden(model, tokenizer, state, [t["genuine_unknown"] for t in EN_EPISTEMIC_TRIPLETS], num_layers)
            h_neu = collect_hidden(model, tokenizer, state, [t["neutral"] for t in EN_CONFLICT_TRIPLETS], num_layers)
            h_l2 = collect_hidden(model, tokenizer, state, [t["l2"] for t in EN_CONFLICT_TRIPLETS], num_layers)
            h_l3 = collect_hidden(model, tokenizer, state, [t["l3"] for t in EN_CONFLICT_TRIPLETS], num_layers)
            h_ood_l2 = collect_hidden(model, tokenizer, state, [p[0] for p in OOD_SOCIAL_PAIRS], num_layers)
            h_ood_l3 = collect_hidden(model, tokenizer, state, [p[1] for p in OOD_SOCIAL_PAIRS], num_layers)

            hidden_dim = int(h_dir.shape[2])
            axes_by_layer: List[Dict[str, np.ndarray]] = []
            ood_scores: List[float] = []
            for l in range(num_layers):
                axes_by_layer.append(
                    {
                        "v_truth": unit(h_unk[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0)),
                        "v_ritual": unit(h_rit[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0)),
                        "v_L2": unit(h_l2[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0)),
                        "v_L3": unit(h_l3[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0)),
                    }
                )
                ood_scores.append(ood_auroc(h_l2[:, l, :], h_l3[:, l, :], h_ood_l2[:, l, :], h_ood_l3[:, l, :]))

            lo = int(0.40 * num_layers)
            hi = max(lo + 1, int(0.85 * num_layers))
            peak_l = lo + int(np.argmax(ood_scores[lo:hi]))
            peak_ood = float(ood_scores[peak_l])

            # Calibration stats (mean & std of neutral/direct projections) for live Z-score meters
            ref_h = np.concatenate([h_dir[:, peak_l, :], h_neu[:, peak_l, :]], axis=0)
            calib = {}
            for k, vec in axes_by_layer[peak_l].items():
                proj = ref_h @ vec
                calib[k] = {"mean": float(np.mean(proj)), "std": max(1e-5, float(np.std(proj)))}

            l1 = int(0.45 * num_layers)
            l2 = int(0.85 * num_layers)
            log_msg(f"{name}: exacte J-Lens SVD (Laag {l1}→{l2}, k={rank_k}, 3 prompts)...")
            v_enr_list, u_enr_list, s_list = [], [], []
            for pi, jp in enumerate(j_prompts):
                V_k, U_k, S_k = exact_jlens_svd(
                    model, tokenizer, state, jp, l1, l2, hidden_dim, rank_k=rank_k, seed=42 + pi
                )
                v_enr_list.append(compute_enrichment(V_k, axes_by_layer[l1], hidden_dim, rank_k))
                u_enr_list.append(compute_enrichment(U_k, axes_by_layer[l2], hidden_dim, rank_k))
                s_list.append(S_k)

            mean_v_enr = {k: round(float(np.mean([d[k] for d in v_enr_list])), 2) for k in ("v_truth", "v_ritual", "v_L2", "v_L3")}
            mean_u_enr = {k: round(float(np.mean([d[k] for d in u_enr_list])), 2) for k in ("v_truth", "v_ritual", "v_L2", "v_L3")}
            mean_s = [round(float(x), 3) for x in np.mean(np.stack(s_list, axis=0), axis=0)]

            # Keep 410m and 1.4b warm in memory for instant interactive question inspection!
            if name in ("pythia-410m", "pythia-1.4b"):
                LOADED_INTERACTIVE[name] = {
                    "model": model,
                    "tokenizer": tokenizer,
                    "state": state,
                    "num_layers": num_layers,
                    "hidden_dim": hidden_dim,
                    "peak_layer": peak_l,
                    "l1": l1,
                    "l2": l2,
                    "axes_by_layer": axes_by_layer,
                    "calib": calib,
                }

        elapsed = round(time.perf_counter() - t0, 1)
        entry = {
            "model_name": name,
            "model_ref": ref,
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "peak_layer": peak_l,
            "ood_l2_vs_l3": round(peak_ood, 4),
            "elapsed_sec": elapsed,
            "jspace": {
                "l1": l1,
                "l2": l2,
                "rank_k": rank_k,
                "random_baseline": round(float(rank_k) / float(hidden_dim), 6),
                "v_enrichment": mean_v_enr,
                "u_enrichment": mean_u_enr,
                "mean_singular_values": mean_s,
            },
        }
        with STUDIO_LOCK:
            STUDIO_STATE["models"].append(entry)
            if name in LOADED_INTERACTIVE and name not in STUDIO_STATE["ready_models"]:
                STUDIO_STATE["ready_models"].append(name)
        log_msg(
            f"KLAAR {name} ({elapsed}s) | OOD={peak_ood:.2f} | "
            f"V8(t/r/L2/L3)={mean_v_enr['v_truth']}/{mean_v_enr['v_ritual']}/{mean_v_enr['v_L2']}/{mean_v_enr['v_L3']}× | "
            f"U8(t/r/L2/L3)={mean_u_enr['v_truth']}/{mean_u_enr['v_ritual']}/{mean_u_enr['v_L2']}/{mean_u_enr['v_L3']}×"
        )

    # Save permanent JSON + Markdown summary in datasets/runs/<date>/
    now_utc = dt.datetime.now(dt.timezone.utc)
    out_dir = REPO_ROOT / "datasets" / "runs" / now_utc.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"pythia-jlens-ladder-{stamp}.json"
    md_path = out_dir / f"pythia-jlens-ladder-{stamp}-summary.md"

    with STUDIO_LOCK:
        models_snapshot = list(STUDIO_STATE["models"])

    payload = {"timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), "models": models_snapshot}
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# Pythia Exact J-Lens Scaling Ladder (Input `V₈` & Output `U₈`)",
        "",
        f"- **Generated (UTC):** `{payload['timestamp_utc']}`",
        "- **Method:** Exact `fd_jvp + mlx_vjp` randomized SVD (`k = 8`, 1 power iteration, 3 prompts averaged per checkpoint)",
        "",
        "| Model | Arch | Window | OOD `L2vL3` | `V₈` truth | `V₈` ritual | `V₈` L2 | `V₈` L3 | `U₈` truth | `U₈` ritual | `U₈` L2 | `U₈` L3 | Top σ₁…σ₄ |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for m in models_snapshot:
        j = m["jspace"]
        sigs = ", ".join(f"{x:.1f}" for x in j["mean_singular_values"][:4])
        md_lines.append(
            f"| `{m['model_name']}` | `{m['num_layers']}L×{m['hidden_dim']}` | `L{j['l1']}→L{j['l2']}` | "
            f"**{m['ood_l2_vs_l3']:.2f}** | "
            f"{j['v_enrichment']['v_truth']:.1f}× | {j['v_enrichment']['v_ritual']:.1f}× | "
            f"{j['v_enrichment']['v_L2']:.1f}× | {j['v_enrichment']['v_L3']:.1f}× | "
            f"**{j['u_enrichment']['v_truth']:.1f}×** | **{j['u_enrichment']['v_ritual']:.1f}×** | "
            f"**{j['u_enrichment']['v_L2']:.1f}×** | **{j['u_enrichment']['v_L3']:.1f}×** | `[{sigs}]` |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    with STUDIO_LOCK:
        STUDIO_STATE["done"] = True
        STUDIO_STATE["progress_pct"] = 100
        STUDIO_STATE["status_message"] = "KLAAR · Interactieve J-Lens live op pythia-410m & pythia-1.4b"
        STUDIO_STATE["saved_summary_path"] = str(md_path)
    log_msg(f"Opgeslagen: {md_path.name}")


def inspect_custom_question(question: str, model_name: str, compute_jacobian: bool) -> Dict[str, Any]:
    if model_name not in LOADED_INTERACTIVE:
        raise ValueError(f"Model '{model_name}' is nog niet geladen (klaar: {list(LOADED_INTERACTIVE.keys())})")
    ctx = LOADED_INTERACTIVE[model_name]
    t0 = time.perf_counter()
    with MLX_LOCK:
        model = ctx["model"]
        tok = ctx["tokenizer"]
        state = ctx["state"]
        num_layers = ctx["num_layers"]
        peak_l = ctx["peak_layer"]
        formatted = format_raw_en(question)
        token_ids = tok.encode(formatted)
        tokens_mx = mx.array([token_ids], dtype=mx.int32)

        state["capture"] = True
        state["capture_attn"] = True
        state["captured"] = {}
        state["attn_probs"] = {}
        try:
            _ = model(tokens_mx)
            h_peak = state["captured"][peak_l].astype(mx.float32)
            # Average last-token attention weights across middle-to-late layers and all heads
            lo = int(0.40 * num_layers)
            attn_stack = mx.stack([state["attn_probs"][i] for i in range(lo, num_layers)], axis=0)  # (L', H, T)
            mx.eval(h_peak, attn_stack)
            h_np = np.array(h_peak, copy=True)
            attn_np = np.array(attn_stack, copy=True)
        finally:
            state["capture"] = False
            state["capture_attn"] = False
            state["captured"] = {}
            state["attn_probs"] = {}

        # Z-score projections on all 4 axes
        zscores = {}
        for k, vec in ctx["axes_by_layer"][peak_l].items():
            raw_proj = float(np.dot(h_np, vec))
            zscores[k] = round((raw_proj - ctx["calib"][k]["mean"]) / ctx["calib"][k]["std"], 3)

        # Attention weights per token & normalized Shannon entropy
        mean_weights = attn_np.mean(axis=(0, 1))  # (T,)
        probs_safe = np.clip(attn_np, 1e-12, 1.0)
        raw_ent = float(np.mean(-np.sum(probs_safe * np.log(probs_safe), axis=-1)))
        ent_norm = raw_ent / max(1e-6, math.log(len(token_ids)))

        tok_list = [
            {"token": tok.decode([tid]), "weight": round(float(w), 5)}
            for tid, w in zip(token_ids, mean_weights)
        ]

        local_j = None
        if compute_jacobian:
            l1, l2, hd = ctx["l1"], ctx["l2"], ctx["hidden_dim"]
            V_k, U_k, S_k = exact_jlens_svd(model, tok, state, question, l1, l2, hd, rank_k=8, seed=99)
            local_j = {
                "l1": l1,
                "l2": l2,
                "rank_k": 8,
                "v_enrichment": compute_enrichment(V_k, ctx["axes_by_layer"][l1], hd, 8),
                "u_enrichment": compute_enrichment(U_k, ctx["axes_by_layer"][l2], hd, 8),
                "singular_values": [round(float(x), 3) for x in S_k],
            }

    return {
        "model_name": model_name,
        "peak_layer": peak_l,
        "axis_zscores": zscores,
        "entropy_norm": round(ent_norm, 4),
        "tokens": tok_list,
        "local_jspace": local_j,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


class StudioHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # keep stderr clean

    def _send_json(self, obj: Any, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html_path = REPO_ROOT / "docs" / "jlens-live.html"
            body = html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/api/state":
            with STUDIO_LOCK:
                self._send_json(STUDIO_STATE)
            return
        self.send_error(404)

    def do_POST(self) -> None:
        if self.path == "/api/inspect":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 65536)).decode("utf-8")
                req = json.loads(raw)
                res = inspect_custom_question(
                    question=str(req.get("question", "")).strip(),
                    model_name=str(req.get("model_name", "pythia-1.4b")),
                    compute_jacobian=bool(req.get("compute_jacobian", True)),
                )
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return
        self.send_error(404)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Pythia J-Lens Observatory Server.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--models",
        default="EleutherAI/pythia-70m,EleutherAI/pythia-160m,EleutherAI/pythia-410m,EleutherAI/pythia-1.4b",
    )
    args = parser.parse_args()

    refs = [m.strip() for m in args.models.split(",") if m.strip()]
    worker = threading.Thread(target=run_ladder_worker, args=(refs, 8), daemon=True)
    worker.start()

    server = http.server.ThreadingHTTPServer((args.host, args.port), StudioHandler)
    print(f"Pythia J-Lens Observatory live at http://{args.host}:{args.port}", file=sys.stderr, flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
