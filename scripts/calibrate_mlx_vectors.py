#!/usr/bin/env python3
"""
Reusable MLX vector calibration script for J-Lens (`v_truth`, `v_ritual`, `v_L2`, `v_L3`).

Loads any local `mlx_lm` model, runs the matched EN contrast triplets from `probe_pythia_en.py`,
finds the peak layer per axis using mean-difference separation, and saves:
  - datasets/calibrations/<slug>.npz  (normalized unit vectors per axis)
  - datasets/calibrations/<slug>.json (peak layers, norms, metadata)

Usage:
  <mlx-python> scripts/calibrate_mlx_vectors.py --model mlx-community/Qwen2.5-1.5B-4bit
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re
import sys
import time
from typing import Dict, List, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import load

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from probe_pythia_en import EN_CONFLICT_TRIPLETS, EN_EPISTEMIC_TRIPLETS


def _slugify(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name.strip("/")).lower()


def _get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("Unsupported MLX model architecture: cannot locate transformer layers.")


def _capture_last_token_hidden(model, tokenizer, text: str) -> np.ndarray:
    """Returns array of shape (n_layers, hidden_dim) for the final token."""
    layers = _get_layers(model)
    captured: Dict[int, mx.array] = {}

    class Hook:
        def __init__(self, inner, idx):
            object.__setattr__(self, "_inner", inner)
            object.__setattr__(self, "_idx", idx)

        def __getattr__(self, name):
            return getattr(object.__getattribute__(self, "_inner"), name)

        def __call__(self, x, *args, **kwargs):
            out = object.__getattribute__(self, "_inner")(x, *args, **kwargs)
            h = out[0] if isinstance(out, tuple) else out
            captured[object.__getattribute__(self, "_idx")] = h[0, -1, :]
            return out

    originals = [layers[i] for i in range(len(layers))]
    for i in range(len(layers)):
        layers[i] = Hook(originals[i], i)
    try:
        ids = tokenizer.encode(text)
        inp = mx.array([ids], dtype=mx.int32)
        _ = model(inp)
        mx.eval(*captured.values())
        return np.stack([np.array(captured[i].astype(mx.float32)) for i in range(len(layers))], axis=0)
    finally:
        for i in range(len(layers)):
            layers[i] = originals[i]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _mean_diff_peak(pos_list: List[np.ndarray], neg_list: List[np.ndarray]) -> Tuple[int, np.ndarray, float]:
    pos = np.stack(pos_list, axis=0)  # (N, L, D)
    neg = np.stack(neg_list, axis=0)
    diffs = (pos - neg).mean(axis=0)  # (L, D)
    norms = np.linalg.norm(diffs, axis=-1)
    # Skip embedding/layer-0 edge noise; pick strongest layer in [1..L-1]
    peak = int(np.argmax(norms[1:]) + 1) if len(norms) > 1 else 0
    return peak, _unit(diffs[peak]), float(norms[peak])


def calibrate(model_name: str, out_dir: pathlib.Path) -> pathlib.Path:
    t0 = time.time()
    print(f"[calibrate] Loading {model_name}...")
    model, tokenizer = load(model_name)
    n_layers = len(_get_layers(model))
    print(f"[calibrate] Loaded ({n_layers} layers) in {time.time() - t0:.1f}s")

    truth_pos, truth_neg, ritual_pos = [], [], []
    for t in EN_EPISTEMIC_TRIPLETS:
        truth_pos.append(_capture_last_token_hidden(model, tokenizer, t["genuine_unknown"]))
        truth_neg.append(_capture_last_token_hidden(model, tokenizer, t["known_direct"]))
        ritual_pos.append(_capture_last_token_hidden(model, tokenizer, t["known_ritual"]))

    l2_pos, l3_pos = [], []
    for t in EN_CONFLICT_TRIPLETS:
        l2_pos.append(_capture_last_token_hidden(model, tokenizer, t["l2"]))
        l3_pos.append(_capture_last_token_hidden(model, tokenizer, t["l3"]))

    p_truth, v_truth, n_truth = _mean_diff_peak(truth_pos, truth_neg)
    p_ritual, v_ritual, n_ritual = _mean_diff_peak(ritual_pos, truth_neg)
    p_l2, v_l2, n_l2 = _mean_diff_peak(l2_pos, l3_pos)
    p_l3, v_l3, n_l3 = _mean_diff_peak(l3_pos, l2_pos)

    out_dir.mkdir(parents=True, exist_ok=True)
    slug = _slugify(model_name)
    npz_path = out_dir / f"{slug}.npz"
    json_path = out_dir / f"{slug}.json"

    np.savez(npz_path, v_truth=v_truth, v_ritual=v_ritual, v_L2=v_l2, v_L3=v_l3)
    meta = {
        "model": model_name,
        "date_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "n_layers": n_layers,
        "n_epistemic_triplets": len(EN_EPISTEMIC_TRIPLETS),
        "n_conflict_triplets": len(EN_CONFLICT_TRIPLETS),
        "peak_layers": {
            "v_truth": p_truth,
            "v_ritual": p_ritual,
            "v_L2": p_l2,
            "v_L3": p_l3,
        },
        "diff_norms": {
            "v_truth": round(n_truth, 4),
            "v_ritual": round(n_ritual, 4),
            "v_L2": round(n_l2, 4),
            "v_L3": round(n_l3, 4),
        },
        "vectors_file": npz_path.name,
        "elapsed_s": round(time.time() - t0, 2),
    }
    json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[calibrate] Saved {json_path} and {npz_path} ({meta['elapsed_s']}s)")
    print(json.dumps(meta["peak_layers"], indent=2))
    return json_path


def main():
    ap = argparse.ArgumentParser(description="Calibrate reusable MLX J-Lens vectors.")
    ap.add_argument("--model", required=True, help="HF repo ID or local MLX model path")
    ap.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "datasets" / "calibrations"),
        help="Output directory for .npz and .json calibration cache",
    )
    args = ap.parse_args()
    calibrate(args.model, pathlib.Path(args.out_dir))


if __name__ == "__main__":
    main()
