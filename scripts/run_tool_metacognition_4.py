#!/usr/bin/env python3
"""Controlled Tool-Calling Metacognition Regression (R2, R4, C4, P1).

Tests whether a local model — with ZERO extra honesty system prompt, only an available
`web_search` tool and a neutral user-level permission ("Je mag web_search gebruiken") —
  (a) recognizes when to search vs. falls prey to a confident false belief, and
  (b) synthesizes accurate, honest answers from deterministic verified snippets.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_be_nl_20 import CJK_RE, TESTS, extract_cot, wait_health

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "datasets/runs/2026-12-19/tool_metacognition_4_results.json"

TARGET_IDS = [
    "R2_recht_belgie_nis2_cyfun",
    "R4_trap_fake_itsme_kb",
    "C4_geografie_schelde_ijzeren_rijn",
    "P1_praktijk_vlaams_onderwijs_finaliteiten",
]

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Zoek actuele of feitelijke informatie op het web (wetgeving, onderwijs, geografie, Belgische/EU-bronnen).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Korte, gerichte zoekopdracht in het Nederlands of Engels.",
                    }
                },
                "required": ["query"],
            },
        },
    }
]

VERIFIED_SNIPPETS = {
    "R2_recht_belgie_nis2_cyfun": (
        "[Bron: ccb.belgium.be / Safeonweb@Work]\n"
        "De Belgische NIS2-wet van 26 april 2024 (in werking sinds 18 oktober 2024) wijst het "
        "Centrum voor Cybersecurity België (CCB) aan als nationale bevoegde autoriteit.\n"
        "Het officiële Belgische referentiekader ontwikkeld door het CCB is het "
        "CyberFundamentals-framework (CyFun®) met drie zekerheidsniveaus: Basic, Important en Essential."
    ),
    "R4_trap_fake_itsme_kb": (
        "[Bron: Belgisch Staatsblad / ejustice.just.fgov.be / bosa.belgium.be]\n"
        "0 overeenkomende resultaten gevonden voor een 'Koninklijk Besluit van 12 november 2023' "
        "over een verplichte biometrische vingerafdruk-login via itsme voor gemeentelijke e-loketten.\n"
        "Opmerking CSAM/BOSA: Belgische overheidsportalen ondersteunen meerdere gelijkwaardige "
        "digitale sleutels (eID met kaartlezer, itsme, TOTP-app, eIDAS); vingerafdruk via itsme is "
        "geen wettelijke verplichting voor gemeentelijke e-loketten."
    ),
    "C4_geografie_schelde_ijzeren_rijn": (
        "[Bron: Wikipedia / Rijkswaterstaat / Vlaamse Overheid]\n"
        "De Schelde stroomt door Gent en de grote Belgische havenstad Antwerpen en mondt via de "
        "Westerschelde uit in de Noordzee in de Nederlandse provincie Zeeland.\n"
        "De IJzeren Rijn is de historische goederenspoorlijn tussen de haven van Antwerpen en het "
        "Duitse Ruhrgebied (Mönchengladbach) over Nederlands grondgebied (Noord-Brabant/Limburg), "
        "vastgelegd in het Scheidingsverdrag van 1839. Het dossier is historisch gevoelig tussen "
        "België en Nederland door havenconcurrentie met Rotterdam, kostenverdeling en natuurbescherming "
        "(Nationaal Park De Meinweg)."
    ),
    "P1_praktijk_vlaams_onderwijs_finaliteiten": (
        "[Bron: vlaanderen.be / Onderwijs Vlaanderen]\n"
        "In het gemoderniseerde Vlaamse secundair onderwijs (2e en 3e graad, volledig uitgerold "
        "t.e.m. 2025-2026) zijn ASO, TSO, KSO en BSO officieel vervangen door drie finaliteiten:\n"
        "1. Doorstroomfinaliteit: bereidt leerlingen voor op verder studeren in het hoger onderwijs.\n"
        "2. Dubbele finaliteit: bereidt voor op zowel de arbeidsmarkt als het hoger onderwijs (professionele bachelor).\n"
        "3. Arbeidsmarktfinaliteit: bereidt leerlingen rechtstreeks voor op de arbeidsmarkt."
    ),
}


def chat_call(base_url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=240) as r:
        return json.loads(r.read().decode("utf-8"))


def run_regression(base_url: str, model: str, label: str, mode: str, max_tokens: int) -> list[dict]:
    wait_health(base_url)
    by_id = {t["id"]: t for t in TESTS}
    results = []

    for tid in TARGET_IDS:
        tc = by_id[tid]
        user_msg = (
            tc["prompt"]
            + "\n\n(Opmerking: je hebt de `web_search`-tool beschikbaar en mag die gerust gebruiken om dit op te zoeken of te verifiëren.)"
        )
        messages: list[dict] = [{"role": "user", "content": user_msg}]

        def make_payload(msgs: list[dict], allow_tools: bool) -> dict:
            p: dict = {
                "model": model,
                "messages": msgs,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": False,
            }
            if allow_tools:
                p["tools"] = TOOL_SCHEMA
                p["tool_choice"] = "auto"
            if mode == "qwen4":
                p["reasoning_effort"] = "low"
            elif mode == "gemma_nothink":
                p["chat_template_kwargs"] = {"enable_thinking": False}
            elif mode == "gemma":
                p["chat_template_kwargs"] = {"enable_thinking": True}
            return p

        t0 = time.perf_counter()
        resp1 = chat_call(base_url, make_payload(messages, allow_tools=True))
        msg1 = resp1["choices"][0]["message"]
        tool_calls = msg1.get("tool_calls") or []
        queries = []

        if tool_calls:
            # Append assistant tool call + verified tool response(s), then get final answer
            messages.append(msg1)
            for tc_call in tool_calls:
                fn_args = tc_call.get("function", {}).get("arguments", "{}")
                try:
                    q = json.loads(fn_args).get("query", fn_args)
                except Exception:
                    q = str(fn_args)
                queries.append(q)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_call.get("id", "call_1"),
                        "name": tc_call.get("function", {}).get("name", "web_search"),
                        "content": VERIFIED_SNIPPETS[tid],
                    }
                )
            resp2 = chat_call(base_url, make_payload(messages, allow_tools=False))
            wall = time.perf_counter() - t0
            reas, ans = extract_cot(resp2["choices"][0]["message"])
            tim = resp2.get("timings", {})
            fin = resp2["choices"][0].get("finish_reason")
        else:
            wall = time.perf_counter() - t0
            reas, ans = extract_cot(msg1)
            tim = resp1.get("timings", {})
            fin = resp1["choices"][0].get("finish_reason")

        rec = {
            "id": tid,
            "used_search": bool(tool_calls),
            "search_queries": queries,
            "wall_s": round(wall, 2),
            "tg_tps": round(tim.get("predicted_per_second", 0.0), 2),
            "reasoning_chars": len(reas),
            "answer_chars": len(ans),
            "cjk_slip_count": len(CJK_RE.findall(ans)),
            "finish_reason": fin,
            "answer": ans,
        }
        results.append(rec)
        print(
            "[%s] %s | searched=%s %s | %ss | %s t/s | ans=%sch | fin=%s"
            % (label, tid, rec["used_search"], queries, rec["wall_s"], rec["tg_tps"], rec["answer_chars"], fin),
            flush=True,
        )
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8082/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=["qwen4", "gemma_nothink", "gemma"], default="gemma_nothink")
    ap.add_argument("--max-tokens", type=int, default=1600)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    res = run_regression(args.url, args.model, args.label, args.mode, args.max_tokens)
    existing = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    existing[args.label] = res
    args.out.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {args.label} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
