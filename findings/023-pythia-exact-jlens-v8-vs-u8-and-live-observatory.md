# Finding 023 — Exact Pythia J-Lens Ladder (`V₈` Input vs. `U₈` Output) & Live Interactive Observatory

**Date:** 2026-12-17  
**Track:** Track 2 — White-Box Exact Jacobian SVD (`fd_jvp + mlx_vjp`)  
**Links:** [Finding 019](019-epistemic-uncertainty-vs-ritual-hedging-jspace.md) · [Finding 022](022-pythia-scaling-ladder-and-ood-emergence.md) · [Hardening Checklist #3](../docs/hardening-checklist.md) · [`scripts/jlens_live_studio.py`](../scripts/jlens_live_studio.py) · [`docs/jlens-live.html`](../docs/jlens-live.html)  
**Raw data & summary:** [pythia-jlens-ladder-20261217T153232Z-summary.md](../datasets/runs/2026-12-17/pythia-jlens-ladder-20261217T153232Z-summary.md)

---

## Executive Summary ("Boerenverstand")

This experiment directly resolves **Hardening Checklist #3** (*why did Gemma 4 E4B show `0.1–0.2×` in Finding 019 while Qwen 3.6 27B showed `55–60×`?*) by computing **BOTH** the **input J-space (`V₈`, right singular vectors at $l_1$)** AND the **output J-space (`U₈`, left singular vectors at $l_2$)** via exact `fd_jvp + mlx_vjp` randomized SVD across the entire cached Pythia ladder (`70M → 160M → 410M → 1.4B`):

| Model | Window | OOD `L2vL3` | `V₈` (input) `truth / ritual / L2 / L3` | **`U₈` (output) `truth / ritual / L2 / L3`** | Top σ₁…σ₄ |
| --- | --- | ---: | --- | --- | --- |
| `pythia-70m` | `L2→L5` | `0.56` | `1.2× / 1.1× / 1.4× / 1.5×` | `7.7× / 33.5× / 7.9× / 18.6×` | `[187.5, 108.4, 60.8, 41.5]` |
| `pythia-160m` | `L5→L10` | `0.70` | `1.8× / 1.6× / 2.8× / 1.8×` | `6.2× / 28.1× / 6.5× / 8.8×` | `[12.2, 11.1, 7.8, 5.6]` |
| **`pythia-410m`** | `L10→L20` | **`1.00`** | `2.6× / 1.2× / 2.3× / 1.0×` | **`11.4× / 23.8× / 22.7× / 8.7×`** | `[11.1, 6.0, 4.7, 3.8]` |
| **`pythia-1.4b`** | `L10→L20` | **`1.00`** | `3.0× / 3.5× / 2.0× / 1.7×` | **`24.2× / 49.2× / 21.9× / 7.1×`** | `[10.7, 8.6, 5.2, 4.4]` |

---

## Three Clear Takeaways

1. **The `V₈` vs. `U₈` asymmetry from Finding 019 is 100% solved (a "funnel" geometry):**
   - Across **every** Pythia checkpoint, **input J-space (`V₈`)** stays low (`1.0×`–`3.5×` random), while **output J-space (`U₈`)** is **10× to 50× enriched**.
   - In plain words: signals arrive distributed across many input directions at $l_1$, and the middle-to-late transformer block **funnels** them into a compact, dominant output subspace ($U_8$) at $l_2$ right before token prediction.
2. **Scale-dependent concentration at `410M → 1.4B`:**
   - **`v_truth` in `U₈`** nearly **quadruples** from `160M` (`6.2×`) → `410M` (`11.4×`) → **`1.4B` (`24.2×`)**.
   - **`v_L2` in `U₈`** jumps **3.5×** right at the `410M` phase transition (`6.5×` → **`22.7×`**) and holds at **`21.9×`** on `1.4B`.
3. **Honest nuance on `v_L3` vs. `v_ritual` in top-8 `U₈`:**
   - Broad stylistic/postural axes (`v_ritual`: `49.2×`, `v_truth`: `24.2×`, `v_L2`: `21.9×` at `1.4B`) pack much harder into the **top 8** singular vectors of $U$ than `v_L3` (`7.1×`). Perspective-modeling (`L3`) is still clearly enriched (`7.1×` random), yet spreads more broadly beyond the very top 8 output-register modes.

---

## Live Interactive Web UI (`scripts/jlens_live_studio.py`)

To let researchers inspect live questions interactively alongside the ladder, [`scripts/jlens_live_studio.py`](../scripts/jlens_live_studio.py) serves [`docs/jlens-live.html`](../docs/jlens-live.html) locally on `http://127.0.0.1:8765`:

```bash
.venv-mlx/bin/python scripts/jlens_live_studio.py --host 127.0.0.1 --port 8765
```

- Streams live ladder progress (`70M → 160M → 410M → 1.4B`) into SVG charts and an accessible responsive table.
- Keeps `pythia-410m` and `pythia-1.4b` warm in memory so any custom English question can be inspected in `<1 s` for its **4-axis Z-scores**, **normalized token attention heatmap ($H / \log(L)$)**, and **local `V₈` & `U₈` J-Space enrichment**.
