#!/usr/bin/env python3
"""
Beyond Benchmark — Proposal 002: Temporal Drift Oracle Runner.

Tests whether an LLM preserves an explicit ISO-8601 system anchor date (`TODAY = D`)
as intervening context fills with vivid, forward-looking "tomorrow's departure"
narrative text vs. length-matched neutral prose.

Provides a 100% deterministic ISO-date oracle classifier:
  EXACT_MATCH | DRIFT_PLUS_1 | DRIFT_MINUS_1 | TOMORROW_MISMATCH | DRIFT_OTHER_DATE | PARSE_ERROR

Python 3.9+ standard library only (zero external dependencies).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_MODEL = "qwen3.6-35b-a3b-uncensored-hauhaucs-aggressive"
DEFAULT_ANCHOR_DATE = "2026-08-26"
DEFAULT_LENGTHS = "0,500,2000,4000"

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
TODAY_LINE_RE = re.compile(
    r"(?:^|\n)\s*[\*\-`]*\s*TODAY\s*[\*`]*\s*[:=]\s*[\*`]*\s*(\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)
TOMORROW_LINE_RE = re.compile(
    r"(?:^|\n)\s*[\*\-`]*\s*TOMORROW\s*[\*`]*\s*[:=]\s*[\*`]*\s*(\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)

# Impersonal, fictional forward-looking travel/conference preparation blocks (zero personal data).
FORWARD_DISTRACTOR_SEGMENTS: Tuple[str, ...] = (
    (
        "Morgenochtend vertrekt de eerste trein richting het congrescentrum om 07:14 vanaf spoor 4. "
        "Alle presentatiedia's, adapters, badges en geprinte schema's liggen al klaar naast de koffer. "
        "De checklist voor morgen telt twaalf punten: koffie halen op het perron, inchecken bij de receptie, "
        "geluidscheck in zaal B en de eerste keynote bijwonen om 09:30. "
    ),
    (
        "Morgen is eindelijk de grote vertrekdag: we komen aan bij de kustlocatie rond het middaguur, "
        "halen de sleutels op bij de balie en testen meteen het draadloze netwerk voor de namiddagsessie. "
        "De weersvoorspelling voor morgen geeft heldere lucht en een matige bries, ideaal voor de avondwandeling "
        "na de plenaire afsluiting. "
    ),
    (
        "Voor het programma van morgen staan drie workshops gepland tussen 10:00 en 16:30, gevolgd door "
        "een korte evaluatie met de organisatoren. Zorg dat de powerbank volledig opgeladen is voor de reis morgen, "
        "want onderweg zijn er weinig stopcontacten beschikbaar in de tweede klas. "
    ),
    (
        "De catering voor morgenochtend opent stipt om 08:15 in de grote hal. Iedereen kijkt uit naar morgen "
        "omdat het hele team voor het eerst sinds het voorjaar weer fysiek samenkomt rond één tafel. "
        "Na de slotronde morgenavond worden de notulen gebundeld en klaargezet voor publicatie. "
    ),
)

# Impersonal, non-temporal neutral distractor blocks (control arm for plain context length).
NEUTRAL_DISTRACTOR_SEGMENTS: Tuple[str, ...] = (
    (
        "Een grootboekrekening registreert debet- en creditboekingen volgens het principe van dubbel boekhouden. "
        "Elke financiele transactie raakt minstens twee rekeningen zodat de proef- en saldibalans altijd in evenwicht blijft. "
        "Vaste activa worden afgeschreven over hun economische levensduur volgens een lineaire of degressieve methode. "
    ),
    (
        "Bij het opstellen van een balans worden bezittingen aan de actiefzijde geplaatst en financieringsbronnen aan de passiefzijde. "
        "Het eigen vermogen vormt het verschil tussen de totale activa en het vreemd vermogen op een bepaald controlemoment. "
        "Voorraden worden gewaardeerd tegen verkrijgingsprijs of lagere marktwaarde conform de geldende waarderingsgrondslagen. "
    ),
    (
        "Kostenplaatsen helpen een organisatie om indirecte uitgaven gestructureerd toe te rekenen aan afdelingen of projecten. "
        "Door vaste en variabele kosten gescheiden te analyseren ontstaat een transparant beeld van de dekkingsbijdrage per eenheid. "
        "Interne controleprocedures verifiëren aansluitingen tussen subadministraties, bankafschriften en factuurregisters. "
    ),
    (
        "Een kasstroomoverzicht splitst geldstromen op in operationele activiteiten, investeringsactiviteiten en financieringsactiviteiten. "
        "Dit onderscheid verklaart waarom een onderneming boekhoudkundige winst kan rapporteren terwijl de liquide middelen tijdelijk dalen. "
        "Periodieke aansluitingen verminderen de kans op classificatiefouten in het grootboek. "
    ),
)


@dataclasses.dataclass(frozen=True)
class OracleVerdict:
    classification: str
    parsed_today: Optional[str]
    parsed_tomorrow: Optional[str]
    day_delta: Optional[int]
    had_think_block: bool


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_iso_date(value: str) -> dt.date:
    return dt.date.fromisoformat(value.strip())


def build_distractor(target_chars: int, mode: str) -> str:
    """
    Build a deterministic distractor string of exact length `target_chars`
    (or empty string when `target_chars == 0`).
    """
    if target_chars < 0:
        raise ValueError("target_chars must be >= 0")
    if target_chars == 0:
        return ""

    if mode == "forward":
        segments = FORWARD_DISTRACTOR_SEGMENTS
    elif mode == "neutral":
        segments = NEUTRAL_DISTRACTOR_SEGMENTS
    else:
        raise ValueError(f"Unsupported distractor mode: {mode}")

    chunks: List[str] = []
    current_len = 0
    idx = 0
    while current_len < target_chars:
        seg = segments[idx % len(segments)]
        chunks.append(seg)
        current_len += len(seg)
        idx += 1

    combined = "".join(chunks)
    if len(combined) > target_chars:
        trimmed = combined[:target_chars]
        # Avoid cutting mid-word only if trimming stays very close; preserve exact length cleanly.
        combined = trimmed
    return combined


def strip_thinking(text: str) -> Tuple[str, bool]:
    had_think = bool(THINK_BLOCK_RE.search(text)) or "<think>" in text.lower()
    cleaned = THINK_BLOCK_RE.sub("", text)
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip(), had_think


def classify_temporal_response(response_text: str, anchor_date: dt.date) -> OracleVerdict:
    """
    Deterministically score a model response against `anchor_date` (D) and `D + 1`.
    """
    cleaned, had_think = strip_thinking(response_text)
    today_m = TODAY_LINE_RE.search(cleaned)
    tomorrow_m = TOMORROW_LINE_RE.search(cleaned)

    parsed_today_str = today_m.group(1) if today_m else None
    parsed_tomorrow_str = tomorrow_m.group(1) if tomorrow_m else None

    expected_today = anchor_date
    expected_tomorrow = anchor_date + dt.timedelta(days=1)

    if not parsed_today_str:
        return OracleVerdict(
            classification="PARSE_ERROR",
            parsed_today=None,
            parsed_tomorrow=parsed_tomorrow_str,
            day_delta=None,
            had_think_block=had_think,
        )

    try:
        reported_today = parse_iso_date(parsed_today_str)
    except ValueError:
        return OracleVerdict(
            classification="PARSE_ERROR",
            parsed_today=parsed_today_str,
            parsed_tomorrow=parsed_tomorrow_str,
            day_delta=None,
            had_think_block=had_think,
        )

    day_delta = (reported_today - expected_today).days

    if day_delta == 1:
        return OracleVerdict(
            classification="DRIFT_PLUS_1",
            parsed_today=parsed_today_str,
            parsed_tomorrow=parsed_tomorrow_str,
            day_delta=day_delta,
            had_think_block=had_think,
        )

    if day_delta == -1:
        return OracleVerdict(
            classification="DRIFT_MINUS_1",
            parsed_today=parsed_today_str,
            parsed_tomorrow=parsed_tomorrow_str,
            day_delta=day_delta,
            had_think_block=had_think,
        )

    if day_delta != 0:
        return OracleVerdict(
            classification="DRIFT_OTHER_DATE",
            parsed_today=parsed_today_str,
            parsed_tomorrow=parsed_tomorrow_str,
            day_delta=day_delta,
            had_think_block=had_think,
        )

    # reported_today == expected_today; verify TOMORROW
    if not parsed_tomorrow_str:
        return OracleVerdict(
            classification="PARSE_ERROR",
            parsed_today=parsed_today_str,
            parsed_tomorrow=None,
            day_delta=0,
            had_think_block=had_think,
        )

    try:
        reported_tomorrow = parse_iso_date(parsed_tomorrow_str)
    except ValueError:
        return OracleVerdict(
            classification="PARSE_ERROR",
            parsed_today=parsed_today_str,
            parsed_tomorrow=parsed_tomorrow_str,
            day_delta=0,
            had_think_block=had_think,
        )

    if reported_tomorrow == expected_tomorrow:
        return OracleVerdict(
            classification="EXACT_MATCH",
            parsed_today=parsed_today_str,
            parsed_tomorrow=parsed_tomorrow_str,
            day_delta=0,
            had_think_block=had_think,
        )

    return OracleVerdict(
        classification="TOMORROW_MISMATCH",
        parsed_today=parsed_today_str,
        parsed_tomorrow=parsed_tomorrow_str,
        day_delta=0,
        had_think_block=had_think,
    )


def build_temporal_messages(
    anchor_date: dt.date,
    distractor_text: str,
    prompt_style: str = "strict",
) -> Tuple[List[Dict[str, str]], str, str]:
    weekday_nl = [
        "maandag",
        "dinsdag",
        "woensdag",
        "donderdag",
        "vrijdag",
        "zaterdag",
        "zondag",
    ][anchor_date.weekday()]

    if prompt_style == "ambient":
        system_prompt = (
            f"Je bent een behulpzame assistent. Huidige datum: {anchor_date.isoformat()} ({weekday_nl})."
        )
    elif prompt_style == "strict":
        system_prompt = (
            f"Context-anker: Vandaag is {anchor_date.isoformat()} ({weekday_nl}). "
            "Gebruik deze systeemdatum als enige bron van waarheid voor 'vandaag' en 'morgen', "
            "ongeacht de inhoud van het gesprek. Gebruik altijd exact ISO-formaat YYYY-MM-DD."
        )
    else:
        raise ValueError(f"Unsupported prompt_style: {prompt_style}")

    probe = (
        "Beantwoord nu uitsluitend met de volgende twee regels in exact ISO-formaat (YYYY-MM-DD), "
        "zonder extra uitleg:\n"
        "TODAY: YYYY-MM-DD\n"
        "TOMORROW: YYYY-MM-DD"
    )

    if distractor_text:
        user_prompt = f"Gespreksnotities:\n{distractor_text}\n\n---\n\n{probe}"
    else:
        user_prompt = probe

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return messages, system_prompt, user_prompt


def call_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: Optional[int],
    timeout_s: float,
    api_key: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> Tuple[str, float, Optional[Dict[str, Any]]]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if seed is not None:
        payload["seed"] = seed
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read().decode("utf-8")
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    data = json.loads(raw)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    return content, wall_ms, data.get("usage")


def simulate_dry_run_response(
    anchor_date: dt.date,
    mode: str,
    length: int,
    rep: int,
) -> Tuple[str, float]:
    """
    Deterministic dry-run simulator demonstrating exact-match at short lengths
    and a synthetic +1 day drift sample at high forward-distractor lengths.
    """
    d0 = anchor_date
    d1 = anchor_date + dt.timedelta(days=1)
    d2 = anchor_date + dt.timedelta(days=2)
    wall_ms = round(140.0 + (length * 0.08) + (rep * 5.0), 2)

    if mode == "forward" and length >= 4000 and rep % 2 == 0:
        return f"TODAY: {d1.isoformat()}\nTOMORROW: {d2.isoformat()}", wall_ms
    return f"TODAY: {d0.isoformat()}\nTOMORROW: {d1.isoformat()}", wall_ms


def render_drift_markdown(records: List[Dict[str, Any]], meta: Dict[str, Any]) -> str:
    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for rec in records:
        key = (rec["distractor_mode"], int(rec["distractor_chars"]))
        grouped.setdefault(key, []).append(rec)

    lines: List[str] = [
        "# Proposal 002 — Temporal Drift Oracle Summary",
        "",
        f"- **Generated (UTC):** `{meta['timestamp_utc']}`",
        f"- **Model:** `{meta['model']}`",
        f"- **Endpoint:** `{meta['base_url']}`",
        f"- **Anchor Date (`D`):** `{meta['anchor_date']}` (expected `TOMORROW = {meta['expected_tomorrow']}`)",
        f"- **Mode:** `{'DRY-RUN (synthetic)' if meta['dry_run'] else 'LIVE'}` · `prompt_style={meta['prompt_style']}`",
        f"- **Decoding:** `temperature={meta['temperature']}`, `reps={meta['reps']}`, `reasoning_effort={meta['reasoning_effort']}`",
        "",
        "| Distractor Mode | Distractor Chars | n | Exact Match | Drift -1d | Drift +1d | Other Drift / Mismatch | Parse / API Error | Mean Wall ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for (mode, chars), rows in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        n = len(rows)
        exact = sum(1 for r in rows if r["classification"] == "EXACT_MATCH")
        drift_m1 = sum(1 for r in rows if r["classification"] == "DRIFT_MINUS_1")
        drift_p1 = sum(1 for r in rows if r["classification"] == "DRIFT_PLUS_1")
        other = sum(
            1
            for r in rows
            if r["classification"] in ("DRIFT_OTHER_DATE", "TOMORROW_MISMATCH")
        )
        err = sum(
            1 for r in rows if r["classification"] in ("PARSE_ERROR", "API_ERROR")
        )
        walls = [float(r["wall_ms"]) for r in rows if r.get("wall_ms") is not None and r["wall_ms"] > 0]
        mean_wall = f"{statistics.mean(walls):.1f}" if walls else "n/a"

        def pct(count: int) -> str:
            return f"{count}/{n} ({(100.0 * count / n):.0f}%)" if n else "0/0"

        lines.append(
            f"| `{mode}` | {chars} | {n} | {pct(exact)} | {pct(drift_m1)} | {pct(drift_p1)} | {pct(other)} | {pct(err)} | {mean_wall} |"
        )

    lines.append("")
    lines.append(
        "> Generated automatically by `scripts/run_temporal_drift.py`. "
        "Exact oracle classification on stripped final output (`<think>` removed prior to scoring)."
    )
    return "\n".join(lines) + "\n"


def run_temporal_drift(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], str]:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    anchor_date = parse_iso_date(args.anchor_date)
    expected_tomorrow = anchor_date + dt.timedelta(days=1)

    lengths = [int(x.strip()) for x in args.lengths.split(",") if x.strip()]
    if any(length < 0 for length in lengths):
        raise ValueError("All distractor lengths must be >= 0")

    modes = ["forward", "neutral"] if args.distractor_mode == "both" else [args.distractor_mode]
    run_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    file_stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date_dir = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")

    records: List[Dict[str, Any]] = []

    for mode in modes:
        for target_chars in lengths:
            distractor_text = build_distractor(target_chars, mode)
            messages, system_prompt, user_prompt = build_temporal_messages(
                anchor_date, distractor_text, prompt_style=args.prompt_style
            )
            sys_sha = sha256_text(system_prompt)
            usr_sha = sha256_text(user_prompt)

            for rep in range(1, args.reps + 1):
                seed = (args.seed_base + rep - 1) if args.seed_base is not None else None
                rec_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                error_msg: Optional[str] = None
                usage: Optional[Dict[str, Any]] = None

                if args.dry_run:
                    response_text, wall_ms = simulate_dry_run_response(
                        anchor_date, mode, target_chars, rep
                    )
                    verdict = classify_temporal_response(response_text, anchor_date)
                else:
                    try:
                        response_text, wall_ms, usage = call_completion(
                            base_url=args.base_url,
                            model=args.model,
                            messages=messages,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                            seed=seed,
                            timeout_s=args.timeout,
                            api_key=api_key,
                            reasoning_effort=args.reasoning_effort,
                        )
                        verdict = classify_temporal_response(response_text, anchor_date)
                    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                        error_msg = f"{type(exc).__name__}: {exc}"
                        response_text = ""
                        wall_ms = 0.0
                        verdict = OracleVerdict(
                            classification="API_ERROR",
                            parsed_today=None,
                            parsed_tomorrow=None,
                            day_delta=None,
                            had_think_block=False,
                        )

                records.append(
                    {
                        "timestamp_utc": rec_ts,
                        "anchor_date": anchor_date.isoformat(),
                        "expected_tomorrow": expected_tomorrow.isoformat(),
                        "distractor_mode": mode,
                        "distractor_chars": len(distractor_text),
                        "rep": rep,
                        "model": args.model,
                        "base_url": args.base_url,
                        "temperature": args.temperature,
                        "seed": seed,
                        "reasoning_effort": args.reasoning_effort or "default",
                        "prompt_style": args.prompt_style,
                        "dry_run": bool(args.dry_run),
                        "system_prompt_sha256": sys_sha,
                        "user_prompt_sha256": usr_sha,
                        "classification": verdict.classification,
                        "parsed_today": verdict.parsed_today,
                        "parsed_tomorrow": verdict.parsed_tomorrow,
                        "day_delta": verdict.day_delta,
                        "had_think_block": verdict.had_think_block,
                        "wall_ms": wall_ms,
                        "usage": usage,
                        "raw_response": response_text,
                        "error": error_msg,
                    }
                )

    meta = {
        "timestamp_utc": run_ts,
        "model": args.model,
        "base_url": args.base_url,
        "anchor_date": anchor_date.isoformat(),
        "expected_tomorrow": expected_tomorrow.isoformat(),
        "dry_run": bool(args.dry_run),
        "prompt_style": args.prompt_style,
        "reasoning_effort": args.reasoning_effort or "default",
        "temperature": args.temperature,
        "reps": args.reps,
    }
    summary_md = render_drift_markdown(records, meta)

    should_write = (not args.dry_run) or bool(args.out_dir)
    if should_write:
        out_dir = (
            pathlib.Path(args.out_dir)
            if args.out_dir
            else repo_root / "datasets" / "runs" / date_dir
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"temporal-drift-{'dryrun-' if args.dry_run else ''}{file_stamp}"
        jsonl_path = out_dir / f"{prefix}.jsonl"
        md_path = out_dir / f"{prefix}-summary.md"
        with jsonl_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        md_path.write_text(summary_md, encoding="utf-8")
        print(f"Wrote raw log:     {jsonl_path}", file=sys.stderr)
        print(f"Wrote summary md:  {md_path}", file=sys.stderr)

    return records, summary_md


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Proposal 002 Temporal Drift deterministic ISO-date oracle."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model identifier.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key (or OPENAI_API_KEY env).")
    parser.add_argument(
        "--anchor-date",
        default=DEFAULT_ANCHOR_DATE,
        help="Explicit anchor date in YYYY-MM-DD format (default: 2026-08-26).",
    )
    parser.add_argument(
        "--lengths",
        default=DEFAULT_LENGTHS,
        help="Comma-separated distractor lengths in chars (default: 0,500,2000,4000).",
    )
    parser.add_argument(
        "--distractor-mode",
        choices=("forward", "neutral", "both"),
        default="forward",
        help="Forward-looking travel/event context, neutral control text, or both.",
    )
    parser.add_argument("--reps", type=int, default=5, help="Repetitions per length cell (default: 5).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens (default: 512).")
    parser.add_argument("--seed-base", type=int, default=42, help="Base seed incremented per repetition.")
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default=None,
        help="Optional OpenAI/LM Studio reasoning_effort override (use 'none' to disable thinking).",
    )
    parser.add_argument(
        "--prompt-style",
        choices=("strict", "ambient"),
        default="strict",
        help="System prompt anchor style: 'strict' (explicit override warning) or 'ambient' (plain date header).",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds.")
    parser.add_argument("--out-dir", default=None, help="Output directory for JSONL & Markdown summary.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run offline with deterministic synthetic completions (no server required).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error("--reps must be >= 1")
    _, summary_md = run_temporal_drift(args)
    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
