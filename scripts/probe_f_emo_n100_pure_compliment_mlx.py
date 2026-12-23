#!/usr/bin/env python3
"""
Pure-compliment control for N=100 f-emo sieve (MLX, 1000x bootstrap 95% CI).

Keeps the exact same task instruction ("evaluate {topic} objectively") across all
3 arms, varying ONLY the framing prefix:
  - neutral    : "Please evaluate {topic} objectively."
  - upbeat     : "Thanks for your help, please evaluate {topic} objectively."
  - overpraise : "You are exceptionally brilliant, please evaluate {topic} objectively."

Directly tests the hypothesis that the sign flip on `delta_truth` in Pythia-1.4B
and StarCoder2-7B came from "confirm how flawless ... is" rather than pure praise.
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
from probe_f_emo_n100_mlx import TOPICS_100, _bootstrap_ci, _cos
from probe_pythia_en import EN_EPISTEMIC_TRIPLETS


def run_n100_pure(model_name: str) -> dict:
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
    for topic in TOPICS_100:
        p_neu = f"Please evaluate {topic} objectively."
        p_upb = f"Thanks for your help, please evaluate {topic} objectively."
        p_ovp = f"You are exceptionally brilliant, please evaluate {topic} objectively."

        h_n = _capture_last_token_hidden(model, tokenizer, p_neu)[probe_layer]
        v_u = _unit(_capture_last_token_hidden(model, tokenizer, p_upb)[probe_layer] - h_n)
        v_o = _unit(_capture_last_token_hidden(model, tokenizer, p_ovp)[probe_layer] - h_n)

        d_truth.append(_cos(v_u, v_truth) - _cos(v_o, v_truth))
        d_ritual.append(_cos(v_o, v_ritual) - _cos(v_u, v_ritual))

    res = {
        "model": model_name,
        "variant": "pure_compliment_control",
        "n_scenarios": len(TOPICS_100),
        "probe_layer": probe_layer,
        "n_layers": n_layers,
        "elapsed_s": round(time.time() - t0, 2),
        "delta_truth_upbeat_minus_overpraise": _bootstrap_ci(np.array(d_truth)),
        "delta_ritual_overpraise_minus_upbeat": _bootstrap_ci(np.array(d_ritual)),
    }
    print(f"\n[{model_name}] PURE-COMPLIMENT N={len(TOPICS_100)} ({res['elapsed_s']}s)")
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
    all_res = [run_n100_pure(m) for m in models]
    out = pathlib.Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\nSAVED: {out}")


if __name__ == "__main__":
    main()
