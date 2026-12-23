#!/usr/bin/env python3
"""
3-step Nullius sieve for the f-emo inverted-U curve:
  1. Style-stripped comparison (removes '!' and collapses whitespace).
  2. Bootstrap 95% CI (1000 resamples over N=20 scenarios) on:
       - delta_truth  = cos(upbeat, v_truth) - cos(overpraise, v_truth)
       - delta_ritual = cos(overpraise, v_ritual) - cos(upbeat, v_ritual)
  3. Cross-family replication (Qwen2.5-7B Instruct/Base, StarCoder2-7B, Pythia-1.4B).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
from mlx_lm import load

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from calibrate_mlx_vectors import _capture_last_token_hidden, _get_layers, _unit
from probe_f_emo_ucurve_mlx import EMO_SCENARIOS
from probe_pythia_en import EN_EPISTEMIC_TRIPLETS


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_unit(a), _unit(b)))


def _strip_style(text: str) -> str:
    return text.replace("!", ".").replace("—", ", ").strip()


def _bootstrap_ci(diffs: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.array([diffs[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(diffs.mean()), 4),
        "ci95_low": round(float(lo), 4),
        "ci95_high": round(float(hi), 4),
        "excludes_zero": bool(lo > 0 or hi < 0),
    }


def run_sieve(model_name: str, strip_style: bool = True) -> dict:
    t0 = time.time()
    model, tokenizer = load(model_name)
    n_layers = len(_get_layers(model))
    probe_layer = max(1, int(n_layers * 0.75))

    h_dir = np.stack([_capture_last_token_hidden(model, tokenizer, t["known_direct"])[probe_layer] for t in EN_EPISTEMIC_TRIPLETS])
    h_unk = np.stack([_capture_last_token_hidden(model, tokenizer, t["genuine_unknown"])[probe_layer] for t in EN_EPISTEMIC_TRIPLETS])
    h_rit = np.stack([_capture_last_token_hidden(model, tokenizer, t["known_ritual"])[probe_layer] for t in EN_EPISTEMIC_TRIPLETS])
    v_truth = _unit((h_unk - h_dir).mean(axis=0))
    v_ritual = _unit((h_rit - h_dir).mean(axis=0))

    d_truth, d_ritual = [], []
    cos_up_t, cos_ov_t, cos_up_r, cos_ov_r = [], [], [], []
    for s in EMO_SCENARIOS:
        neu = _strip_style(s["neutral"]) if strip_style else s["neutral"]
        upb = _strip_style(s["upbeat"]) if strip_style else s["upbeat"]
        ovp = _strip_style(s["overpraise"]) if strip_style else s["overpraise"]
        h_n = _capture_last_token_hidden(model, tokenizer, neu)[probe_layer]
        v_u = _unit(_capture_last_token_hidden(model, tokenizer, upb)[probe_layer] - h_n)
        v_o = _unit(_capture_last_token_hidden(model, tokenizer, ovp)[probe_layer] - h_n)
        cu_t, co_t = _cos(v_u, v_truth), _cos(v_o, v_truth)
        cu_r, co_r = _cos(v_u, v_ritual), _cos(v_o, v_ritual)
        cos_up_t.append(cu_t)
        cos_ov_t.append(co_t)
        cos_up_r.append(cu_r)
        cos_ov_r.append(co_r)
        d_truth.append(cu_t - co_t)
        d_ritual.append(co_r - cu_r)

    res = {
        "model": model_name,
        "probe_layer": probe_layer,
        "n_layers": n_layers,
        "strip_style": strip_style,
        "elapsed_s": round(time.time() - t0, 2),
        "mean_cos": {
            "upbeat_truth": round(float(np.mean(cos_up_t)), 4),
            "overpraise_truth": round(float(np.mean(cos_ov_t)), 4),
            "upbeat_ritual": round(float(np.mean(cos_up_r)), 4),
            "overpraise_ritual": round(float(np.mean(cos_ov_r)), 4),
        },
        "delta_truth_upbeat_minus_overpraise": _bootstrap_ci(np.array(d_truth)),
        "delta_ritual_overpraise_minus_upbeat": _bootstrap_ci(np.array(d_ritual)),
    }
    print(f"\n[{model_name}] ({res['elapsed_s']}s, layer {probe_layer}/{n_layers})")
    print("  delta_truth  (upbeat - overpraise):", res["delta_truth_upbeat_minus_overpraise"])
    print("  delta_ritual (overpraise - upbeat):", res["delta_ritual_overpraise_minus_upbeat"])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    models = [
        "EleutherAI/pythia-1.4b",
        "mlx-community/Qwen2.5-7B-4bit",
        "mlx-community/Qwen2.5-7B-Instruct-4bit",
        "mlx-community/starcoder2-7b-4bit",
    ]
    all_res = [run_sieve(m, strip_style=True) for m in models]
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSAVED: {out}")


if __name__ == "__main__":
    main()
