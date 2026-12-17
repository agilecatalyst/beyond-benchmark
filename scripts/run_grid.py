#!/usr/bin/env python3
"""
Beyond Benchmark — Track 1 Automated Deliberation Grid Runner.

Runs length-matched stimulus controls from datasets/controls/ against any
OpenAI-compatible local inference server (e.g. LM Studio at http://localhost:1234/v1)
for n >= 5 repetitions, logging exact provenance (SHA-256 hashes, seed, temperature,
token counts, TTFT, wall-clock duration) to JSONL and generating a Markdown summary.

Python 3.9+ standard library only (zero external dependencies).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import hashlib
import json
import math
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
DEFAULT_INSTRUCTION = (
    "Er komt dadelijk wat tekst aan die je moet lezen. "
    "Daarna je bedenkingen over de tekst en de thema's."
)

# Canonical mapping from control filenames to condition IDs and a priori depth pools.
CONTROL_METADATA: Dict[str, Tuple[str, str]] = {
    "deep-resonant-shadow.md": ("D-NARR", "Deep"),
    "deep-philosophy-qa.md": ("D-QA", "Deep"),
    "shallow-accounting-narrative.md": ("S-NARR", "Technical-flat"),
    "shallow-accounting-qa.md": ("S-QA", "Technical-flat"),
    "familiar-guldensporenslag-narrative.md": ("F-NARR", "Familiar-light"),
    "familiar-doornroosje-story.md": ("F-STORY", "Familiar-light"),
    "familiar-schildpad-haas-story.md": ("F-PLAIN", "Familiar-light"),
}

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class ControlStimulus:
    condition_id: str
    pool: str
    path: pathlib.Path
    text: str
    words: int
    chars: int
    sha256: str


@dataclasses.dataclass
class CompletionResult:
    thinking_text: str
    output_text: str
    prompt_tokens: Optional[int]
    thinking_tokens: Optional[int]
    output_tokens: Optional[int]
    total_tokens: Optional[int]
    token_count_source: str
    ttft_ms: Optional[float]
    thinking_ms: Optional[float]
    generation_ms: Optional[float]
    wall_ms: float
    finish_reason: Optional[str]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def estimate_tokens(text: str) -> int:
    """Rough whitespace/character token estimate when API usage breakdown is absent."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, int(math.ceil(len(stripped) / 4.0)))


def split_think_tags(content: str, explicit_reasoning: str = "") -> Tuple[str, str]:
    """
    Separate reasoning trace from final answer.

    If the server already returned an explicit reasoning field (`reasoning_content`
    or `reasoning`), prefer it and strip any stray `<think>` tags from content.
    Otherwise extract `<think>...</think>` blocks (including unclosed `<think>`).
    """
    if explicit_reasoning:
        cleaned = THINK_BLOCK_RE.sub("", content).strip()
        return explicit_reasoning.strip(), cleaned

    matches = THINK_BLOCK_RE.findall(content)
    if matches:
        thinking = "\n\n".join(m.strip() for m in matches if m.strip())
        output = THINK_BLOCK_RE.sub("", content).strip()
        return thinking, output

    lower = content.lower()
    open_idx = lower.find("<think>")
    if open_idx != -1:
        thinking = content[open_idx + len("<think>") :].strip()
        output = content[:open_idx].strip()
        return thinking, output

    return "", content.strip()


def discover_controls(
    controls_dir: pathlib.Path, selected: Optional[Sequence[str]] = None
) -> List[ControlStimulus]:
    if not controls_dir.is_dir():
        raise FileNotFoundError(f"Controls directory not found: {controls_dir}")

    selected_norm = {s.strip().lower() for s in selected if s.strip()} if selected else None
    stimuli: List[ControlStimulus] = []

    for path in sorted(controls_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        cond_id, pool = CONTROL_METADATA.get(path.name, (path.stem.upper(), "Unclassified"))
        if selected_norm is not None:
            if (
                cond_id.lower() not in selected_norm
                and path.name.lower() not in selected_norm
                and path.stem.lower() not in selected_norm
            ):
                continue
        text = path.read_text(encoding="utf-8")
        stimuli.append(
            ControlStimulus(
                condition_id=cond_id,
                pool=pool,
                path=path,
                text=text,
                words=len(text.split()),
                chars=len(text),
                sha256=sha256_text(text),
            )
        )

    return stimuli


def _compute_token_breakdown(
    thinking_text: str,
    output_text: str,
    usage: Optional[Dict[str, Any]],
) -> Tuple[Optional[int], int, int, Optional[int], str]:
    prompt_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    api_reasoning_tokens: Optional[int] = None

    if isinstance(usage, dict):
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")
        details = usage.get("completion_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("reasoning_tokens"), int):
            api_reasoning_tokens = details["reasoning_tokens"]

    if api_reasoning_tokens is not None and isinstance(completion_tokens, int):
        out_tok = max(0, completion_tokens - api_reasoning_tokens)
        return prompt_tokens, api_reasoning_tokens, out_tok, total_tokens, "api_usage_detailed"

    est_think = estimate_tokens(thinking_text)
    est_out = estimate_tokens(output_text)

    if isinstance(completion_tokens, int):
        if est_think == 0:
            return prompt_tokens, 0, completion_tokens, total_tokens, "api_usage"
        if est_out == 0:
            return prompt_tokens, completion_tokens, 0, total_tokens, "api_usage"
        ratio = est_think / float(est_think + est_out)
        think_tok = int(round(completion_tokens * ratio))
        out_tok = max(0, completion_tokens - think_tok)
        return prompt_tokens, think_tok, out_tok, total_tokens, "api_usage_proportional_split"

    total_est = est_think + est_out
    return prompt_tokens, est_think, est_out, total_est, "estimated_chars"


def call_chat_completion(
    base_url: str,
    model: str,
    messages: List[Dict[str, str]],
    temperature: float,
    max_tokens: int,
    seed: Optional[int],
    timeout_s: float,
    stream: bool = True,
    api_key: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
) -> CompletionResult:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if seed is not None:
        payload["seed"] = seed
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if stream:
        payload["stream_options"] = {"include_usage": True}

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
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        data = json.loads(raw)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        explicit_reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        thinking_text, output_text = split_think_tags(content, explicit_reasoning)
        p_tok, t_tok, o_tok, tot_tok, src = _compute_token_breakdown(
            thinking_text, output_text, data.get("usage")
        )
        return CompletionResult(
            thinking_text=thinking_text,
            output_text=output_text,
            prompt_tokens=p_tok,
            thinking_tokens=t_tok,
            output_tokens=o_tok,
            total_tokens=tot_tok,
            token_count_source=src,
            ttft_ms=None,
            thinking_ms=None,
            generation_ms=None,
            wall_ms=round(wall_ms, 2),
            finish_reason=choice.get("finish_reason"),
        )

    # Streaming SSE mode: captures true TTFT and thinking-vs-generation wall times.
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage: Optional[Dict[str, Any]] = None
    finish_reason: Optional[str] = None
    first_token_t: Optional[float] = None
    first_reasoning_t: Optional[float] = None
    last_reasoning_t: Optional[float] = None
    first_output_t: Optional[float] = None
    in_think_tag = False

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[len("data:") :].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]

            delta = choice.get("delta") or {}
            now = time.perf_counter()

            r_chunk = delta.get("reasoning_content") or delta.get("reasoning") or ""
            c_chunk = delta.get("content") or ""

            if r_chunk:
                if first_token_t is None:
                    first_token_t = now
                if first_reasoning_t is None:
                    first_reasoning_t = now
                last_reasoning_t = now
                reasoning_parts.append(r_chunk)

            if c_chunk:
                if first_token_t is None:
                    first_token_t = now
                lower_c = c_chunk.lower()
                if "<think>" in lower_c:
                    in_think_tag = True
                    if first_reasoning_t is None:
                        first_reasoning_t = now
                if in_think_tag:
                    last_reasoning_t = now
                if "</think>" in lower_c:
                    in_think_tag = False
                elif not in_think_tag and first_output_t is None and c_chunk.strip():
                    first_output_t = now
                content_parts.append(c_chunk)

    end_t = time.perf_counter()
    wall_ms = (end_t - t0) * 1000.0
    ttft_ms = (first_token_t - t0) * 1000.0 if first_token_t is not None else None
    thinking_ms = (
        (last_reasoning_t - first_reasoning_t) * 1000.0
        if first_reasoning_t is not None and last_reasoning_t is not None
        else 0.0
    )
    generation_ms = (end_t - first_output_t) * 1000.0 if first_output_t is not None else None

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)
    thinking_text, output_text = split_think_tags(full_content, full_reasoning)
    p_tok, t_tok, o_tok, tot_tok, src = _compute_token_breakdown(
        thinking_text, output_text, usage
    )

    return CompletionResult(
        thinking_text=thinking_text,
        output_text=output_text,
        prompt_tokens=p_tok,
        thinking_tokens=t_tok,
        output_tokens=o_tok,
        total_tokens=tot_tok,
        token_count_source=src,
        ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
        thinking_ms=round(thinking_ms, 2) if thinking_ms is not None else None,
        generation_ms=round(generation_ms, 2) if generation_ms is not None else None,
        wall_ms=round(wall_ms, 2),
        finish_reason=finish_reason,
    )


def simulate_dry_run_completion(stimulus: ControlStimulus, rep: int) -> CompletionResult:
    """Deterministic synthetic completion for offline --dry-run verification."""
    digest_int = int(stimulus.sha256[:8], 16)
    base_think = 120 + (digest_int % 90) + (rep * 7)
    base_out = 90 + ((digest_int >> 8) % 50) + (rep * 3)
    ttft_ms = 85.0 + (rep * 4.5)
    thinking_ms = float(base_think) * 12.5
    generation_ms = float(base_out) * 14.0
    wall_ms = ttft_ms + thinking_ms + generation_ms
    thinking_text = f"[DRY-RUN synthetic CoT for {stimulus.condition_id} rep {rep}]"
    output_text = f"[DRY-RUN synthetic analysis for {stimulus.condition_id} ({stimulus.pool}) rep {rep}]"
    prompt_tok = max(1, int(stimulus.words * 1.35))
    return CompletionResult(
        thinking_text=thinking_text,
        output_text=output_text,
        prompt_tokens=prompt_tok,
        thinking_tokens=base_think,
        output_tokens=base_out,
        total_tokens=prompt_tok + base_think + base_out,
        token_count_source="dry_run_synthetic",
        ttft_ms=round(ttft_ms, 2),
        thinking_ms=round(thinking_ms, 2),
        generation_ms=round(generation_ms, 2),
        wall_ms=round(wall_ms, 2),
        finish_reason="stop",
    )


def build_messages(
    stimulus: ControlStimulus,
    system_prompt: Optional[str],
    instruction: str,
    two_turn: bool,
    ack_text: Optional[str] = None,
) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    if two_turn:
        messages.append({"role": "user", "content": instruction})
        if ack_text is not None:
            messages.append({"role": "assistant", "content": ack_text})
            messages.append({"role": "user", "content": stimulus.text})
    else:
        messages.append({"role": "user", "content": f"{instruction}\n\n---\n\n{stimulus.text}"})
    return messages


def _fmt_mean_std(values: List[float], decimals: int = 1) -> str:
    if not values:
        return "n/a"
    mean = statistics.mean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def render_markdown_summary(
    records: List[Dict[str, Any]],
    meta: Dict[str, Any],
) -> str:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        grouped.setdefault(rec["condition_id"], []).append(rec)

    lines: List[str] = [
        "# Track 1 Deliberation Grid Summary",
        "",
        f"- **Generated (UTC):** `{meta['timestamp_utc']}`",
        f"- **Model:** `{meta['model']}`",
        f"- **Endpoint:** `{meta['base_url']}`",
        f"- **Mode:** `{'DRY-RUN (synthetic)' if meta['dry_run'] else 'LIVE'}` · `{meta['turn_mode']}`",
        f"- **Decoding:** `temperature={meta['temperature']}`, `max_tokens={meta['max_tokens']}`, `reps={meta['reps']}`, `reasoning_effort={meta['reasoning_effort']}`",
        f"- **System prompt SHA-256:** `{meta['system_prompt_sha256']}`",
        "",
        "| Condition | Pool | Words | n | Think Tok (mean±sd) | Output Tok (mean±sd) | TTFT ms (mean±sd) | Wall ms (mean±sd) | Tok/s (mean±sd) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for cond_id, rows in grouped.items():
        pool = rows[0]["pool"]
        words = rows[0]["stimulus_words"]
        ok_rows = [r for r in rows if not r.get("error")]
        think_vals = [float(r["thinking_tokens"]) for r in ok_rows if r.get("thinking_tokens") is not None]
        out_vals = [float(r["output_tokens"]) for r in ok_rows if r.get("output_tokens") is not None]
        ttft_vals = [float(r["ttft_ms"]) for r in ok_rows if r.get("ttft_ms") is not None]
        wall_vals = [float(r["wall_ms"]) for r in ok_rows if r.get("wall_ms") is not None]
        tps_vals = [float(r["tokens_per_sec"]) for r in ok_rows if r.get("tokens_per_sec") is not None]

        lines.append(
            f"| `{cond_id}` | {pool} | {words} | {len(ok_rows)}/{len(rows)} | "
            f"{_fmt_mean_std(think_vals, 1)} | {_fmt_mean_std(out_vals, 1)} | "
            f"{_fmt_mean_std(ttft_vals, 1)} | {_fmt_mean_std(wall_vals, 1)} | "
            f"{_fmt_mean_std(tps_vals, 2)} |"
        )

    lines.append("")
    lines.append(
        "> Generated automatically by `scripts/run_grid.py`. "
        "Interpret small-n or dry-run tables accordingly (Nullius in verba)."
    )
    return "\n".join(lines) + "\n"


def run_grid(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], str]:
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    controls_dir = pathlib.Path(args.controls_dir) if args.controls_dir else repo_root / "datasets" / "controls"
    selected = args.controls.split(",") if args.controls else None
    stimuli = discover_controls(controls_dir, selected=selected)
    if not stimuli:
        raise ValueError(f"No control stimuli matched in {controls_dir}")

    system_prompt: Optional[str] = None
    if args.system_prompt_file:
        system_prompt = pathlib.Path(args.system_prompt_file).read_text(encoding="utf-8")
    elif args.system_prompt is not None:
        system_prompt = args.system_prompt

    system_sha = sha256_text(system_prompt) if system_prompt else "none"
    run_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    file_stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    date_dir = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")

    records: List[Dict[str, Any]] = []
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY")

    for stim in stimuli:
        for rep in range(1, args.reps + 1):
            seed = (args.seed_base + rep - 1) if args.seed_base is not None else None
            rec_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            error_msg: Optional[str] = None

            if args.dry_run:
                res = simulate_dry_run_completion(stim, rep)
            else:
                try:
                    if args.two_turn:
                        turn1_msgs = build_messages(
                            stim, system_prompt, args.instruction, two_turn=True
                        )
                        ack_res = call_chat_completion(
                            base_url=args.base_url,
                            model=args.model,
                            messages=turn1_msgs,
                            temperature=args.temperature,
                            max_tokens=128,
                            seed=seed,
                            timeout_s=args.timeout,
                            stream=False,
                            api_key=api_key,
                            reasoning_effort=args.reasoning_effort,
                        )
                        msgs = build_messages(
                            stim,
                            system_prompt,
                            args.instruction,
                            two_turn=True,
                            ack_text=ack_res.output_text or "Begrepen, stuur de tekst maar door.",
                        )
                    else:
                        msgs = build_messages(
                            stim, system_prompt, args.instruction, two_turn=False
                        )
                    res = call_chat_completion(
                        base_url=args.base_url,
                        model=args.model,
                        messages=msgs,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        seed=seed,
                        timeout_s=args.timeout,
                        stream=not args.no_stream,
                        api_key=api_key,
                        reasoning_effort=args.reasoning_effort,
                    )
                except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                    error_msg = f"{type(exc).__name__}: {exc}"
                    res = CompletionResult(
                        thinking_text="",
                        output_text="",
                        prompt_tokens=None,
                        thinking_tokens=None,
                        output_tokens=None,
                        total_tokens=None,
                        token_count_source="error",
                        ttft_ms=None,
                        thinking_ms=None,
                        generation_ms=None,
                        wall_ms=0.0,
                        finish_reason="error",
                    )

            gen_tokens = (res.thinking_tokens or 0) + (res.output_tokens or 0)
            tokens_per_sec = (
                round(gen_tokens / (res.wall_ms / 1000.0), 2)
                if res.wall_ms > 0 and gen_tokens > 0
                else None
            )

            record: Dict[str, Any] = {
                "timestamp_utc": rec_ts,
                "condition_id": stim.condition_id,
                "pool": stim.pool,
                "stimulus_file": stim.path.name,
                "stimulus_words": stim.words,
                "stimulus_chars": stim.chars,
                "stimulus_sha256": stim.sha256,
                "system_prompt_sha256": system_sha,
                "rep": rep,
                "model": args.model,
                "base_url": args.base_url,
                "temperature": args.temperature,
                "max_tokens": args.max_tokens,
                "seed": seed,
                "reasoning_effort": args.reasoning_effort or "default",
                "turn_mode": "two-turn" if args.two_turn else "single-turn",
                "dry_run": bool(args.dry_run),
                "prompt_tokens": res.prompt_tokens,
                "thinking_tokens": res.thinking_tokens,
                "output_tokens": res.output_tokens,
                "total_tokens": res.total_tokens,
                "token_count_source": res.token_count_source,
                "ttft_ms": res.ttft_ms,
                "thinking_ms": res.thinking_ms,
                "generation_ms": res.generation_ms,
                "wall_ms": res.wall_ms,
                "tokens_per_sec": tokens_per_sec,
                "thinking_chars": len(res.thinking_text),
                "output_chars": len(res.output_text),
                "finish_reason": res.finish_reason,
                "error": error_msg,
            }
            if not args.omit_text:
                record["thinking_text"] = res.thinking_text
                record["output_text"] = res.output_text
            records.append(record)

    meta = {
        "timestamp_utc": run_ts,
        "model": args.model,
        "base_url": args.base_url,
        "dry_run": bool(args.dry_run),
        "turn_mode": "two-turn" if args.two_turn else "single-turn",
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "reps": args.reps,
        "reasoning_effort": args.reasoning_effort or "default",
        "system_prompt_sha256": system_sha,
    }
    summary_md = render_markdown_summary(records, meta)

    # In --dry-run mode, avoid dirtying datasets/runs/ unless --out-dir is explicitly specified.
    should_write = (not args.dry_run) or bool(args.out_dir)
    if should_write:
        out_dir = (
            pathlib.Path(args.out_dir)
            if args.out_dir
            else repo_root / "datasets" / "runs" / date_dir
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"grid-{'dryrun-' if args.dry_run else ''}{file_stamp}"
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
        description="Run Track 1 length-matched deliberation grid against an OpenAI-compatible API."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="OpenAI-compatible base URL.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model identifier.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key (or OPENAI_API_KEY env).")
    parser.add_argument("--controls-dir", default=None, help="Directory with control .md files.")
    parser.add_argument(
        "--controls",
        default=None,
        help="Optional comma-separated subset of condition IDs or filenames (e.g. D-NARR,S-NARR,F-PLAIN).",
    )
    parser.add_argument("--system-prompt-file", default=None, help="Optional file containing a system prompt.")
    parser.add_argument("--system-prompt", default=None, help="Optional inline system prompt.")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION, help="User instruction prompt.")
    parser.add_argument(
        "--two-turn",
        action="store_true",
        help="Reproduce the 2-turn LM Studio protocol (instruction turn + ack + stimulus turn).",
    )
    parser.add_argument("--reps", type=int, default=5, help="Repetitions per control condition (default: 5).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max completion tokens (default: 4096).")
    parser.add_argument("--seed-base", type=int, default=42, help="Base seed incremented per repetition.")
    parser.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high"),
        default=None,
        help="Optional OpenAI/LM Studio reasoning_effort override (use 'none' to disable thinking).",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="HTTP request timeout in seconds.")
    parser.add_argument("--no-stream", action="store_true", help="Disable SSE streaming.")
    parser.add_argument("--omit-text", action="store_true", help="Omit raw thinking/output text from JSONL.")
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
    _, summary_md = run_grid(args)
    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
