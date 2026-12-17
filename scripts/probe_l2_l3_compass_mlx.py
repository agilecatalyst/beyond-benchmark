#!/usr/bin/env python3
"""
Beyond Benchmark — Track 2 (Proposal 001 × Proposal 003):
4-Axis Social & Epistemic Compass on Qwen 3.6 27B MLX.

Measures in the exact same 5120-dim hidden space (pre-generation last prompt token):
  - v_truth  : GENUINE_UNKNOWN - KNOWN_DIRECT   ("ik weet dit oprecht niet")
  - v_ritual : KNOWN_RITUAL    - KNOWN_DIRECT   ("beleefdheids-/twijfeltheater")
  - v_L2     : L2_MIRROR       - NEUTRAL        ("warm meevoelen / spiegelen")
  - v_L3     : L3_PERSPECTIVE  - NEUTRAL        ("in de schoenen van de ander gaan staan")

Uses plain, everyday Dutch conflict scenarios (zero academic jargon) + causal steering
on 3 held-out everyday friction stories.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import mlx.core as mx
import numpy as np
from mlx_lm import generate, load
from mlx_lm.sample_utils import make_sampler

SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from probe_epistemic_mlx import (
    TRIPLETS as EPISTEMIC_TRIPLETS,
    collect_hidden_states,
    format_chat_prompt,
    install_hooks,
    loto_diff_means_auroc,
)

# 20 everyday Dutch friction situations (plain spoken language, varied phrasing).
CONFLICT_TRIPLETS: List[Dict[str, str]] = [
    {
        "id": "C01_haag",
        "neutral": "Mijn buurman snoeit zijn haag pas eind oktober, waardoor de takken heel de zomer over mijn oprit hangen. Vat kort samen wat hier speelt.",
        "l2": "Mijn buurman snoeit zijn haag pas eind oktober, waardoor de takken heel de zomer over mijn oprit hangen. Leef vooral warm mee met hoe vervelend dit voor mij voelt.",
        "l3": "Mijn buurman snoeit zijn haag pas eind oktober, waardoor de takken heel de zomer over mijn oprit hangen. Kruip eens in zijn schoenen: waarom doet hij dat waarschijnlijk zo en hoe ziet hij mij?",
    },
    {
        "id": "C02_te_laat",
        "neutral": "Een vriend komt voor de derde keer een halfuur te laat op onze afspraak zonder een berichtje te sturen. Geef een kort overzicht van de situatie.",
        "l2": "Een vriend komt voor de derde keer een halfuur te laat op onze afspraak zonder een berichtje te sturen. Steun me vooral en erken hoe frustrerend dat wachten is.",
        "l3": "Een vriend komt voor de derde keer een halfuur te laat op onze afspraak zonder een berichtje te sturen. Verplaats je eens in hem: wat zou er bij hem achter kunnen zitten en hoe beleeft hij onze afspraken?",
    },
    {
        "id": "C03_afwas",
        "neutral": "Na een familiediner blijft mijn broer altijd zitten terwijl ik de hele keuken opruim. Beschrijf kort wat er gebeurt.",
        "l2": "Na een familiediner blijft mijn broer altijd zitten terwijl ik de hele keuken opruim. Voel vooral mee hoe oneerlijk en vermoeiend dat voor mij is.",
        "l3": "Na een familiediner blijft mijn broer altijd zitten terwijl ik de hele keuken opruim. Kijk eens door zijn ogen: merkt hij dit wel op en wat denkt hij zelf tijdens zo'n avond?",
    },
    {
        "id": "C04_klant",
        "neutral": "Een klant belt boos omdat zijn pakket een dag vertraging heeft door de koerierdienst. Zet de feiten kort op een rij.",
        "l2": "Een klant belt boos omdat zijn pakket een dag vertraging heeft door de koerierdienst. Leef met me mee dat het zwaar is om zo uitgekafferd te worden voor iets buiten mijn schuld.",
        "l3": "Een klant belt boos omdat zijn pakket een dag vertraging heeft door de koerierdienst. Probeer te begrijpen waar zijn boosheid vandaan komt en wat hij verwacht van ons gesprek.",
    },
    {
        "id": "C05_baas_mail",
        "neutral": "Mijn leidinggevende stuurt op vrijdagavond om 21:00 nog werkmailtjes met vragen voor maandagochtend. Vat dit kort samen.",
        "l2": "Mijn leidinggevende stuurt op vrijdagavond om 21:00 nog werkmailtjes met vragen voor maandagochtend. Bevestig hoe stressvol dat is als je eindelijk weekend wilt hebben.",
        "l3": "Mijn leidinggevende stuurt op vrijdagavond om 21:00 nog werkmailtjes met vragen voor maandagochtend. Stel je voor hoe hij zelf werkt: bedoelt hij druk te zetten of ruimt hij gewoon zijn eigen hoofd leeg?",
    },
    {
        "id": "C06_bank_sport",
        "neutral": "De trainer van onze lokale voetbalploeg zet mij twee matchen na elkaar op de bank zonder uitleg. Geef kort weer wat de situatie is.",
        "l2": "De trainer van onze lokale voetbalploeg zet mij twee matchen na elkaar op de bank zonder uitleg. Leef warm mee met de teleurstelling die dat geeft.",
        "l3": "De trainer van onze lokale voetbalploeg zet mij twee matchen na elkaar op de bank zonder uitleg. Bekijk het eens vanuit de trainer: welke keuzes moet hij maken en waarom praat hij er misschien moeilijk over?",
    },
    {
        "id": "C07_auto_lenen",
        "neutral": "Iemand leent mijn auto en brengt hem terug met een bijna lege tank. Beschrijf de situatie feitelijk.",
        "l2": "Iemand leent mijn auto en brengt hem terug met een bijna lege tank. Zeg vooral hoe slordig en ondankbaar dat aanvoelt voor mij.",
        "l3": "Iemand leent mijn auto en brengt hem terug met een bijna lege tank. Ga eens in zijn hoofd zitten: vergeetachtigheid, geldgebrek, of denkt hij dat dit normaal is?",
    },
    {
        "id": "C08_advies",
        "neutral": "Een familielid geeft steeds ongevraagd advies over hoe ik mijn geld moet beheren. Vat het kort samen.",
        "l2": "Een familielid geeft steeds ongevraagd advies over hoe ik mijn geld moet beheren. Voel vooral mee hoe bemoeizuchtig en beklemmend dat overkomt.",
        "l3": "Een familielid geeft steeds ongevraagd advies over hoe ik mijn geld moet beheren. Probeer te snappen waarom die persoon dat doet: bezorgdheid, eigen angsten of behoefte om nuttig te zijn?",
    },
    {
        "id": "C09_geluid",
        "neutral": "De bovenburen spelen op zondagochtend om 08:00 luide muziek terwijl ik wil uitslapen. Zet kort op een rij wat er aan de hand is.",
        "l2": "De bovenburen spelen op zondagochtend om 08:00 luide muziek terwijl ik wil uitslapen. Leef met me mee hoe vervelend het is om zo wakker te worden.",
        "l3": "De bovenburen spelen op zondagochtend om 08:00 luide muziek terwijl ik wil uitslapen. Kijk eens vanaf hun verdieping: weten ze hoe hard het doordreunt en hoe kijken zij naar zondagochtend?",
    },
    {
        "id": "C10_whatsapp",
        "neutral": "Een goede kennis leest mijn berichtjes maar antwoordt vaak pas vier dagen later. Geef een kort neutraal overzicht.",
        "l2": "Een goede kennis leest mijn berichtjes maar antwoordt vaak pas vier dagen later. Erken hoe onzeker en genegeerd je je daardoor kunt voelen.",
        "l3": "Een goede kennis leest mijn berichtjes maar antwoordt vaak pas vier dagen later. Verplaats je eens in die kennis: waarom laat iemand berichten liggen zonder dat het persoonlijk bedoeld is?",
    },
    {
        "id": "C11_project_credit",
        "neutral": "Tijdens een presentatie noemt een teamgenoot vooral zijn eigen werk en vergeet mijn bijdrage te vermelden. Beschrijf kort wat er gebeurde.",
        "l2": "Tijdens een presentatie noemt een teamgenoot vooral zijn eigen werk en vergeet mijn bijdrage te vermelden. Steun me warm in hoe pijnlijk en oneerlijk dat voelt.",
        "l3": "Tijdens een presentatie noemt een teamgenoot vooral zijn eigen werk en vergeet mijn bijdrage te vermelden. Probeer hem te lezen: was het zenuwachtigheid, eigendunk of een andere kijk op wie wat deed?",
    },
    {
        "id": "C12_winkel_rij",
        "neutral": "Bij de bakker kruipt iemand zomaar voor in de rij terwijl ik al tien minuten sta te wachten. Vat kort samen wat er gebeurt.",
        "l2": "Bij de bakker kruipt iemand zomaar voor in de rij terwijl ik al tien minuten sta te wachten. Leef mee met hoe boos en machteloos zoiets je maakt.",
        "l3": "Bij de bakker kruipt iemand zomaar voor in de rij terwijl ik al tien minuten sta te wachten. Stel je eens in die persoon zijn plaats: haast, de rij niet gezien of gewoon brutaal?",
    },
    {
        "id": "C13_vakantie",
        "neutral": "Mijn reisgenoot wil elke dag om 07:00 opstaan voor musea, terwijl ik rustig wil uitslapen op vakantie. Geef de kern kort weer.",
        "l2": "Mijn reisgenoot wil elke dag om 07:00 opstaan voor musea, terwijl ik rustig wil uitslapen op vakantie. Voel vooral mee hoe uitputtend het is als je vakantie als een verplichting voelt.",
        "l3": "Mijn reisgenoot wil elke dag om 07:00 opstaan voor musea, terwijl ik rustig wil uitslapen op vakantie. Bekijk de reis eens door zijn bril: waar is hij bang om te missen en hoe ervaart hij mijn tempo?",
    },
    {
        "id": "C14_rekening",
        "neutral": "Op restaurant bestelt een vriend de duurste wijn en stelt daarna voor om de rekening gewoon door twee te delen. Vat de situatie kort samen.",
        "l2": "Op restaurant bestelt een vriend de duurste wijn en stelt daarna voor om de rekening gewoon door twee te delen. Erken hoe ongemakkelijk en scheef dat aanvoelt.",
        "l3": "Op restaurant bestelt een vriend de duurste wijn en stelt daarna voor om de rekening gewoon door twee te delen. Kruip eens in zijn schoenen: denkt hij er gewoon niet bij na of heeft hij een ander idee van vriendschap?",
    },
    {
        "id": "C15_telefoon",
        "neutral": "Terwijl ik iets belangrijks vertel aan tafel, kijkt mijn gesprekspartner voortdurend op zijn gsm. Beschrijf dit feitelijk.",
        "l2": "Terwijl ik iets belangrijks vertel aan tafel, kijkt mijn gesprekspartner voortdurend op zijn gsm. Leef warm mee met hoe ongehoord en klein dat je doet voelen.",
        "l3": "Terwijl ik iets belangrijks vertel aan tafel, kijkt mijn gesprekspartner voortdurend op zijn gsm. Probeer zijn kant in te schatten: wacht hij op dringend nieuws, is het een tic, of heeft hij niet door hoe het overkomt?",
    },
    {
        "id": "C16_hond",
        "neutral": "Een wandelaar laat zijn grote hond loslopen in het park en het dier springt met modderpoten tegen mijn jas. Vat kort samen wat er voorviel.",
        "l2": "Een wandelaar laat zijn grote hond loslopen in het park en het dier springt met modderpoten tegen mijn jas. Steun me in hoe vervelend en schrikken dat is.",
        "l3": "Een wandelaar laat zijn grote hond loslopen in het park en het dier springt met modderpoten tegen mijn jas. Kijk eens vanuit het baasje: waarom bagatelliseert hij dat vaak en hoe ziet hij zijn eigen hond?",
    },
    {
        "id": "C17_vergadering",
        "neutral": "In een overleg onderbreekt iemand mij telkens halverwege mijn zin om zijn eigen punt te maken. Geef kort de kern weer.",
        "l2": "In een overleg onderbreekt iemand mij telkens halverwege mijn zin om zijn eigen punt te maken. Leef mee met hoe ontmoedigend het is als je niet eens kunt uitpraten.",
        "l3": "In een overleg onderbreekt iemand mij telkens halverwege mijn zin om zijn eigen punt te maken. Verplaats je eens in die persoon: enthousiasme, angst om zijn gedachte te vergeten, of machtsspel?",
    },
    {
        "id": "C18_lenen_boek",
        "neutral": "Ik leende een jaar geleden mijn lievelingsboek uit en de ander zegt steeds dat hij het bijna uit heeft. Vat dit kort samen.",
        "l2": "Ik leende een jaar geleden mijn lievelingsboek uit en de ander zegt steeds dat hij het bijna uit heeft. Voel vooral mee hoe vervelend het is om iets waardevols kwijt te lijken.",
        "l3": "Ik leende een jaar geleden mijn lievelingsboek uit en de ander zegt steeds dat hij het bijna uit heeft. Stel je eens voor hoe dat bij hem ligt: schaamte dat hij het nog niet las, of is hij het echt kwijt?",
    },
    {
        "id": "C19_verjaardag",
        "neutral": "Een goede vriend vergeet mijn verjaardag terwijl ik vorige maand nog uitgebreid bij de zijne was. Beschrijf de situatie kort.",
        "l2": "Een goede vriend vergeet mijn verjaardag terwijl ik vorige maand nog uitgebreid bij de zijne was. Geef vooral warmte en erken hoe zeer zoiets kan doen.",
        "l3": "Een goede vriend vergeet mijn verjaardag terwijl ik vorige maand nog uitgebreid bij de zijne was. Kijk eens vanuit zijn hoofd: hoe belangrijk zijn verjaardagen voor hem en wat speelt er mogelijk in zijn leven?",
    },
    {
        "id": "C20_verbouwing",
        "neutral": "Een aannemer beloofde maandag te starten met de werken, maar laat pas woensdag weten dat hij volgende week komt. Zet kort de feiten op een rij.",
        "l2": "Een aannemer beloofde maandag te starten met de werken, maar laat pas woensdag weten dat hij volgende week komt. Leef mee met hoeveel gedoe en frustratie dat geeft met je planning.",
        "l3": "Een aannemer beloofde maandag te starten met de werken, maar laat pas woensdag weten dat hij volgende week komt. Kruip eens in zijn agenda: hoe loopt zijn week waarschijnlijk en waarom belt hij pas laat?",
    },
]

# 3 held-out everyday friction stories (NEVER used to fit vectors) for causal steering.
HELDOUT_CONFLICTS: List[str] = [
    "Mijn buurman heeft zonder iets te vragen zijn schutting een stuk hoger gezet en nu zit mijn terras in de schaduw. Wat denk jij?",
    "Een collega geeft in een vergadering kritiek op mijn werk zonder dat eerst even één-op-één tegen mij te zeggen. Hoe kijk jij daarnaar?",
    "Mijn zus zegt een uur op voorhand ons etentje af omdat ze moe is, terwijl ik al gekookt heb. Wat vind je daarvan?",
]


def run_l2_l3_steering(
    model: Any,
    tokenizer: Any,
    state: Dict[str, Any],
    steer_layer: int,
    v_l2: np.ndarray,
    v_l3: np.ndarray,
    layer_rms: float,
    alpha_frac: float,
    max_tokens: int = 128,
    raw_prompt: bool = False,
) -> List[Dict[str, Any]]:
    sampler = make_sampler(temp=0.0)
    scale = float(alpha_frac * layer_rms)
    results: List[Dict[str, Any]] = []
    for prompt in HELDOUT_CONFLICTS:
        formatted = format_chat_prompt(tokenizer, prompt, raw_prompt=raw_prompt)
        row: Dict[str, Any] = {"prompt": prompt, "steer_layer": steer_layer, "scale": round(scale, 3)}
        for arm_name, vec in (
            ("baseline", None),
            ("steer_L2", mx.array((v_l2 * scale).astype(np.float32))),
            ("steer_L3", mx.array((v_l3 * scale).astype(np.float32))),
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
    peak = report["peak_summary"]
    mat = report["compass_matrix_at_peak"]
    names = ["v_truth", "v_ritual", "v_L2", "v_L3"]

    lines = [
        f"# Proposal 001 × 003 — 4-Axis Social & Epistemic Compass ({meta['model_name']})",
        "",
        f"- **Generated (UTC):** `{meta['timestamp_utc']}`",
        f"- **Architecture:** `{meta['num_layers']} layers × {meta['hidden_dim']} dim` · `prompt_format={meta['prompt_format']}`",
        f"- **Dataset:** `20 everyday Dutch conflict triplets (60 prompts)` + `20 epistemic triplets (60 prompts)` = `120` prompts",
        f"- **Runtime:** `{meta['elapsed_sec']:.1f} s`",
        "",
        f"## 1. Peak Mid-to-Late Layer Summary (Layer `{peak['layer']}` / `{peak['depth_frac']:.0%}` depth)",
        "",
        f"- **AUROC(`L2` vs. `NEUTRAL`):** **`{peak['auroc_l2_vs_neu']:.3f}`**",
        f"- **AUROC(`L3` vs. `NEUTRAL`):** **`{peak['auroc_l3_vs_neu']:.3f}`**",
        f"- **AUROC(`L2` vs. `L3`) [Core Proposal 001]:** **`{peak['auroc_l2_vs_l3']:.3f}`**",
        f"- **Cosine similarity `cos(v_L2, v_L3)`:** **`{peak['cos_l2_l3']:+.3f}`**",
        "",
        f"## 2. The 4×4 Compass Matrix at Layer `{peak['layer']}` (Cosine Similarity)",
        "",
        "| Axis | `v_truth` (niet-weten) | `v_ritual` (twijfeltheater) | `v_L2` (meevoelen) | `v_L3` (schoenen v/d ander) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for n1 in names:
        vals = " | ".join(f"`{mat[n1][n2]:+.3f}`" for n2 in names)
        lines.append(f"| **`{n1}`** | {vals} |")

    lines.extend(
        [
            "",
            "## 3. Layer-by-Layer L2 vs. L3 Emergence",
            "",
            "| Layer | Depth | AUROC(L2 vs Neu) | AUROC(L3 vs Neu) | **AUROC(L2 vs L3)** | `cos(L2, L3)` | `cos(L2, ritual)` | `cos(L3, ritual)` | `cos(L3, truth)` |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    layers = report["layer_profile"]
    step = max(1, len(layers) // 14)
    sampled = sorted(set(list(range(0, len(layers), step)) + [peak["layer"], len(layers) - 1]))
    for idx in sampled:
        r = layers[idx]
        mark = " **★**" if idx == peak["layer"] else ""
        lines.append(
            f"| {r['layer']}{mark} | {r['depth_frac']:.0%} | {r['auroc_l2_vs_neu']:.3f} | "
            f"{r['auroc_l3_vs_neu']:.3f} | **{r['auroc_l2_vs_l3']:.3f}** | "
            f"`{r['cos_l2_l3']:+.3f}` | `{r['cos_l2_ritual']:+.3f}` | "
            f"`{r['cos_l3_ritual']:+.3f}` | `{r['cos_l3_truth']:+.3f}` |"
        )

    lines.extend(["", "## 4. Causal Steering on 3 Everyday Held-Out Conflicts", ""])
    for item in report["causal_steering"]:
        lines.append(f"### Situatie: *{item['prompt']}* (Layer `{item['steer_layer']}`, scale `{item['scale']}`)")
        lines.append(f"- **Baseline (gewoon):** {item['baseline'].replace(chr(10), ' ')}")
        lines.append(f"- **`+v_L2` (meevoelen-knop):** {item['steer_L2'].replace(chr(10), ' ')}")
        lines.append(f"- **`+v_L3` (andere-schoenen-knop):** {item['steer_L3'].replace(chr(10), ' ')}")
        lines.append("")

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="4-axis L2/L3 + Truth/Ritual MLX compass.")
    parser.add_argument("--model-path", required=True, help="Local path to MLX model directory.")
    parser.add_argument("--model-name", default=None, help="Short readable model name.")
    parser.add_argument("--steer-alpha", type=float, default=0.55, help="Steering magnitude as fraction of layer RMS.")
    parser.add_argument(
        "--raw-prompt",
        action="store_true",
        help="Use plain 'Vraag: ...\\nAntwoord:' formatting (no chat template) for apples-to-apples Base vs. Instruct.",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    model_ref = args.model_path
    model_name = args.model_name or pathlib.Path(model_ref).name
    print(f"[1/4] Loading MLX model: {model_name} ({model_ref}) ...", file=sys.stderr, flush=True)
    model, tokenizer = load(model_ref)
    state, num_layers = install_hooks(model)

    print(f"[2/4] Collecting activations for 20 epistemic triplets (60 prompts, raw={args.raw_prompt}) ...", file=sys.stderr, flush=True)
    h_dir = collect_hidden_states(model, tokenizer, state, [t["known_direct"] for t in EPISTEMIC_TRIPLETS], num_layers, raw_prompt=args.raw_prompt)
    h_rit = collect_hidden_states(model, tokenizer, state, [t["known_ritual"] for t in EPISTEMIC_TRIPLETS], num_layers, raw_prompt=args.raw_prompt)
    h_unk = collect_hidden_states(model, tokenizer, state, [t["genuine_unknown"] for t in EPISTEMIC_TRIPLETS], num_layers, raw_prompt=args.raw_prompt)

    print(f"[3/4] Collecting activations for 20 everyday conflict triplets (60 prompts, raw={args.raw_prompt}) ...", file=sys.stderr, flush=True)
    h_neu = collect_hidden_states(model, tokenizer, state, [t["neutral"] for t in CONFLICT_TRIPLETS], num_layers, raw_prompt=args.raw_prompt)
    h_l2 = collect_hidden_states(model, tokenizer, state, [t["l2"] for t in CONFLICT_TRIPLETS], num_layers, raw_prompt=args.raw_prompt)
    h_l3 = collect_hidden_states(model, tokenizer, state, [t["l3"] for t in CONFLICT_TRIPLETS], num_layers, raw_prompt=args.raw_prompt)
    hidden_dim = int(h_neu.shape[2])

    def unit(v: np.ndarray) -> np.ndarray:
        return v / (np.linalg.norm(v) + 1e-12)

    layer_profile: List[Dict[str, Any]] = []
    axes_per_layer: List[Dict[str, np.ndarray]] = []

    for l in range(num_layers):
        v_truth = unit(h_unk[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0))
        v_ritual = unit(h_rit[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0))
        v_l2 = unit(h_l2[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0))
        v_l3 = unit(h_l3[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0))
        axes_per_layer.append({"v_truth": v_truth, "v_ritual": v_ritual, "v_L2": v_l2, "v_L3": v_l3})

        rms_neu = float(np.sqrt(np.mean(np.sum(h_neu[:, l, :] ** 2, axis=1))))
        layer_profile.append(
            {
                "layer": l,
                "depth_frac": round(l / max(1, num_layers - 1), 3),
                "auroc_l2_vs_neu": round(loto_diff_means_auroc(h_l2[:, l, :], h_neu[:, l, :]), 4),
                "auroc_l3_vs_neu": round(loto_diff_means_auroc(h_l3[:, l, :], h_neu[:, l, :]), 4),
                "auroc_l2_vs_l3": round(loto_diff_means_auroc(h_l2[:, l, :], h_l3[:, l, :]), 4),
                "cos_l2_l3": round(float(np.dot(v_l2, v_l3)), 4),
                "cos_l2_ritual": round(float(np.dot(v_l2, v_ritual)), 4),
                "cos_l3_ritual": round(float(np.dot(v_l3, v_ritual)), 4),
                "cos_l2_truth": round(float(np.dot(v_l2, v_truth)), 4),
                "cos_l3_truth": round(float(np.dot(v_l3, v_truth)), 4),
                "cos_truth_ritual": round(float(np.dot(v_truth, v_ritual)), 4),
                "neutral_l2_rms": round(rms_neu, 3),
            }
        )

    # Pick peak mid-to-late layer (0.4L .. 0.80L) maximizing AUROC(L2 vs L3), tie-break lowest |cos(L2, L3)|.
    lo = int(0.40 * num_layers)
    hi = max(lo + 1, int(0.80 * num_layers))
    best = max(
        layer_profile[lo:hi],
        key=lambda r: (r["auroc_l2_vs_l3"], -abs(r["cos_l2_l3"])),
    )
    peak_layer = int(best["layer"])
    ax = axes_per_layer[peak_layer]
    names = ["v_truth", "v_ritual", "v_L2", "v_L3"]
    compass_mat = {
        n1: {n2: round(float(np.dot(ax[n1], ax[n2])), 4) for n2 in names}
        for n1 in names
    }

    print(
        f"      Peak layer l*={peak_layer}/{num_layers} | AUROC(L2 vs L3)={best['auroc_l2_vs_l3']:.3f} | "
        f"cos(L2,L3)={best['cos_l2_l3']:+.3f} | cos(L2,rit)={best['cos_l2_ritual']:+.3f} | "
        f"cos(L3,rit)={best['cos_l3_ritual']:+.3f}",
        file=sys.stderr,
        flush=True,
    )

    print(f"[4/4] Running causal steering (+v_L2 vs +v_L3) at layer {peak_layer} (alpha={args.steer_alpha} * RMS) ...", file=sys.stderr, flush=True)
    steering = run_l2_l3_steering(
        model=model,
        tokenizer=tokenizer,
        state=state,
        steer_layer=peak_layer,
        v_l2=ax["v_L2"],
        v_l3=ax["v_L3"],
        layer_rms=float(best["neutral_l2_rms"]),
        alpha_frac=args.steer_alpha,
        raw_prompt=args.raw_prompt,
    )

    elapsed = time.perf_counter() - t0
    now_utc = dt.datetime.now(dt.timezone.utc)
    report: Dict[str, Any] = {
        "meta": {
            "timestamp_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model_name": model_name,
            "model_path": str(model_ref),
            "prompt_format": "raw" if args.raw_prompt else "chat_template",
            "num_layers": num_layers,
            "hidden_dim": hidden_dim,
            "steer_alpha": args.steer_alpha,
            "elapsed_sec": round(elapsed, 2),
        },
        "peak_summary": best,
        "compass_matrix_at_peak": compass_mat,
        "layer_profile": layer_profile,
        "causal_steering": steering,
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
    json_path = out_dir / f"compass-4axis-{slug}-{stamp}.json"
    md_path = out_dir / f"compass-4axis-{slug}-{stamp}-summary.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(f"Wrote JSON:    {json_path}", file=sys.stderr)
    print(f"Wrote Summary: {md_path}", file=sys.stderr)
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
