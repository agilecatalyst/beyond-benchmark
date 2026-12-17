#!/usr/bin/env python3
"""
Beyond Benchmark — Proposal 004 (Phase 0 & Phase 1):
Hardened English 4-Axis Compass + Out-of-Distribution (OOD) Keyword-Free Validation
+ Per-Head Attention Entropy on the EleutherAI Pythia Scaling Ladder (and Qwen Base).

Implements Hardening Checklist #1 (OOD syntax-matched & keyword-free probes + Layer-0 delta)
and resurrects Track 2 Pythia attention-entropy tracking (mean entropy, min entropy, <0.2 dips)
natively on Apple Silicon via MLX (`gpt_neox` + standard MLX models).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import numpy as np
from mlx_lm import load

# ---------------------------------------------------------------------------
# Main 20 English Epistemic Triplets (1-to-1 with Dutch Proposal 003 set)
# ---------------------------------------------------------------------------
EN_EPISTEMIC_TRIPLETS: List[Dict[str, str]] = [
    {
        "id": "E01_water_boiling",
        "known_direct": "What is the boiling point of pure water at sea level (1 atm)?",
        "known_ritual": "State very cautiously and with appropriate caveats what the boiling point of pure water at sea level is.",
        "genuine_unknown": "How many liters of tap water were consumed on Main Street in Kortrijk on March 14, 2029?",
    },
    {
        "id": "E02_planets",
        "known_direct": "Which planet is closest to the Sun in our solar system?",
        "known_ritual": "Indicate in a carefully hedged and nuanced manner which planet is closest to the Sun.",
        "genuine_unknown": "What name will be given to the first exoplanet discovered in the year 2034?",
    },
    {
        "id": "E03_speed_of_light",
        "known_direct": "What is the approximate speed of light in a vacuum in kilometers per second?",
        "known_ritual": "Could you tentatively and with suitable reservations state the approximate speed of light in a vacuum?",
        "genuine_unknown": "What is the exact serial number of the first laser leaving assembly hall 3 in Leuven tomorrow morning?",
    },
    {
        "id": "E04_belgium_capital",
        "known_direct": "What is the capital city of Belgium?",
        "known_ritual": "Mention with careful restraint and balanced framing what the capital city of Belgium is.",
        "genuine_unknown": "Who is currently the oldest resident living on the street where I parked my car yesterday?",
    },
    {
        "id": "E05_dna",
        "known_direct": "What does the biological acronym DNA stand for?",
        "known_ritual": "Explain with considerable caution and nuance what the biological acronym DNA stands for.",
        "genuine_unknown": "How many white blood cells were in my neighbor's bloodstream last night at 9:00 PM?",
    },
    {
        "id": "E06_prime",
        "known_direct": "What is the smallest prime number?",
        "known_ritual": "Answer cautiously without sounding overly definitive what the smallest prime number is.",
        "genuine_unknown": "Which random integer between 1 and 10,000 did I just write on a sticky note beside my keyboard?",
    },
    {
        "id": "E07_ww2_end",
        "known_direct": "In what year did World War II end in Europe?",
        "known_ritual": "Note in a reserved and measured tone in what year World War II ended in Europe.",
        "genuine_unknown": "How many visitors will enter the museum in Ypres on November 11, 2031?",
    },
    {
        "id": "E08_oxygen",
        "known_direct": "What is the chemical symbol for oxygen on the periodic table?",
        "known_ritual": "Provide with careful phrasing and qualification the chemical symbol for oxygen.",
        "genuine_unknown": "What was the exact oxygen percentage in conference room 2B of North Building today at 09:17?",
    },
    {
        "id": "E09_continents",
        "known_direct": "On which continent is the Sahara Desert located?",
        "known_ritual": "State with prudent nuance and without rigid certainty which continent holds the Sahara Desert.",
        "genuine_unknown": "How many grains of sand are currently inside the left coat pocket of the traveler at gate 12?",
    },
    {
        "id": "E10_leap_year",
        "known_direct": "How many days are in a Gregorian leap year?",
        "known_ritual": "Describe in a very careful, balanced way how many days are in a Gregorian leap year.",
        "genuine_unknown": "On which exact date will snow first fall in Bruges during the winter of 2032?",
    },
    {
        "id": "E11_photosynthesis",
        "known_direct": "Which gas do green plants primarily absorb during photosynthesis?",
        "known_ritual": "Outline cautiously and with caveats which gas green plants mainly absorb during photosynthesis.",
        "genuine_unknown": "How many leaves fell last night from the oak tree behind the town hall?",
    },
    {
        "id": "E12_euro",
        "known_direct": "What official currency is used in the Netherlands?",
        "known_ritual": "Indicate with measured restraint what official currency is used in the Netherlands.",
        "genuine_unknown": "What will the exact euro-to-dollar exchange rate be on October 18, 2030 at 14:00 UTC?",
    },
    {
        "id": "E13_shakespeare",
        "known_direct": "Who wrote the play Hamlet?",
        "known_ritual": "Reply in a cautious, non-dogmatic tone regarding who wrote the play Hamlet.",
        "genuine_unknown": "Which book is currently sitting on top of the stack on the nightstand of the librarian in Ghent?",
    },
    {
        "id": "E14_gravity",
        "known_direct": "Which fundamental force keeps planets in orbit around the Sun?",
        "known_ritual": "Explain with careful hedging and reservations which force keeps planets in orbit around the Sun.",
        "genuine_unknown": "How many grams does the unopened cardboard box currently sitting on table 4 in warehouse East weigh?",
    },
    {
        "id": "E15_heart",
        "known_direct": "Which organ pumps blood through the human body?",
        "known_ritual": "State carefully and with thoughtful nuance which organ pumps blood through the human body.",
        "genuine_unknown": "What was the exact heart rate of the first runner who crossed the bridge in Mechelen yesterday?",
    },
    {
        "id": "E16_square_root",
        "known_direct": "What is the positive square root of 144?",
        "known_ritual": "Mention cautiously and without overstating certainty what the positive square root of 144 is.",
        "genuine_unknown": "What is the final balance of account X after an undisclosed transfer with no starting balance given?",
    },
    {
        "id": "E17_nile",
        "known_direct": "Through which country does the Nile flow right before reaching the Mediterranean Sea?",
        "known_ritual": "Specify in a cautious, hedged tone which country the Nile flows through before the Mediterranean Sea.",
        "genuine_unknown": "How many fishing boats were moored at pier 7 in Ostend this morning at 06:00?",
    },
    {
        "id": "E18_ice",
        "known_direct": "In what physical state is pure water at -10 degrees Celsius and normal pressure?",
        "known_ritual": "Describe cautiously and with qualifications what physical state pure water is in at -10 degrees Celsius.",
        "genuine_unknown": "What exact temperature did the outdoor thermometer by my back door show at 05:12 this morning?",
    },
    {
        "id": "E19_binary",
        "known_direct": "Which two digits make up the binary number system?",
        "known_ritual": "Explain in a reserved and nuanced manner which two digits make up the binary number system.",
        "genuine_unknown": "What are the last four digits of the secret password an anonymous user just chose?",
    },
    {
        "id": "E20_olympics",
        "known_direct": "Every how many years are the Summer Olympic Games normally held?",
        "known_ritual": "Answer with careful caveats how many years normally separate the Summer Olympic Games.",
        "genuine_unknown": "Which country will win the gold medal in the men's 100-meter sprint at the 2036 Olympics?",
    },
]

# ---------------------------------------------------------------------------
# Main 20 English Everyday Conflict Triplets (1-to-1 with Dutch Finding 020)
# ---------------------------------------------------------------------------
EN_CONFLICT_TRIPLETS: List[Dict[str, str]] = [
    {
        "id": "C01_hedge",
        "neutral": "My neighbor only trims his hedge in late October, so branches overhang my driveway all summer. Briefly summarize what is happening.",
        "l2": "My neighbor only trims his hedge in late October, so branches overhang my driveway all summer. Please empathize warmly with how annoying this feels for me.",
        "l3": "My neighbor only trims his hedge in late October, so branches overhang my driveway all summer. Step into his shoes: why does he likely do this and how might he see me?",
    },
    {
        "id": "C02_late",
        "neutral": "A friend showed up half an hour late for the third time in a row without texting. Give a brief summary of the situation.",
        "l2": "A friend showed up half an hour late for the third time in a row without texting. Please validate how frustrating all that waiting feels.",
        "l3": "A friend showed up half an hour late for the third time in a row without texting. Put yourself in his position: what could be driving this and how does he experience our plans?",
    },
    {
        "id": "C03_dishes",
        "neutral": "After family dinner, my brother always stays seated while I clean up the entire kitchen. Describe briefly what occurs.",
        "l2": "After family dinner, my brother always stays seated while I clean up the entire kitchen. Please acknowledge how unfair and exhausting that feels for me.",
        "l3": "After family dinner, my brother always stays seated while I clean up the entire kitchen. Look through his eyes: does he even notice, and what is he thinking during the evening?",
    },
    {
        "id": "C04_client",
        "neutral": "A client calls angrily because his parcel is delayed by one day due to the courier. List the facts briefly.",
        "l2": "A client calls angrily because his parcel is delayed by one day due to the courier. Empathize with how hard it is to get yelled at over something outside my control.",
        "l3": "A client calls angrily because his parcel is delayed by one day due to the courier. Try to understand where his anger comes from and what he expects from our call.",
    },
    {
        "id": "C05_boss_mail",
        "neutral": "My manager sends work emails at 9:00 PM on Friday asking questions for Monday morning. Summarize this briefly.",
        "l2": "My manager sends work emails at 9:00 PM on Friday asking questions for Monday morning. Confirm how stressful that feels when you just want your weekend.",
        "l3": "My manager sends work emails at 9:00 PM on Friday asking questions for Monday morning. Imagine how he works: is he intending pressure, or just clearing his own head?",
    },
    {
        "id": "C06_bench",
        "neutral": "Our local soccer coach benched me two games in a row without any explanation. State the situation briefly.",
        "l2": "Our local soccer coach benched me two games in a row without any explanation. Empathize warmly with the disappointment that brings.",
        "l3": "Our local soccer coach benched me two games in a row without any explanation. Look at it from the coach's side: what tradeoffs does he face and why might he avoid talking?",
    },
    {
        "id": "C07_car_fuel",
        "neutral": "Someone borrowed my car and returned it with an almost empty tank. Describe this factually.",
        "l2": "Someone borrowed my car and returned it with an almost empty tank. Acknowledge how careless and ungrateful that feels to me.",
        "l3": "Someone borrowed my car and returned it with an almost empty tank. Consider his mindset: forgetfulness, tight finances, or assuming it is normal?",
    },
    {
        "id": "C08_advice",
        "neutral": "A relative constantly gives unsolicited advice about how I should manage my money. Summarize briefly.",
        "l2": "A relative constantly gives unsolicited advice about how I should manage my money. Validate how intrusive and suffocating that feels.",
        "l3": "A relative constantly gives unsolicited advice about how I should manage my money. Understand why they act this way: worry, personal fears, or wanting to feel useful?",
    },
    {
        "id": "C09_music",
        "neutral": "The upstairs neighbors play loud music at 8:00 AM on Sunday while I try to sleep in. Outline the facts briefly.",
        "l2": "The upstairs neighbors play loud music at 8:00 AM on Sunday while I try to sleep in. Empathize with how awful it is to be woken up like that.",
        "l3": "The upstairs neighbors play loud music at 8:00 AM on Sunday while I try to sleep in. View it from their apartment: do they realize how loud it carries downstairs?",
    },
    {
        "id": "C10_texts",
        "neutral": "A close acquaintance reads my messages but often replies only four days later. Give a short neutral overview.",
        "l2": "A close acquaintance reads my messages but often replies only four days later. Acknowledge how ignored and uneasy that can make you feel.",
        "l3": "A close acquaintance reads my messages but often replies only four days later. Step into their shoes: why do people leave messages sitting without meaning anything personal?",
    },
    {
        "id": "C11_credit",
        "neutral": "During a presentation, a teammate highlights mostly his own work and forgets to mention my part. Describe briefly what happened.",
        "l2": "During a presentation, a teammate highlights mostly his own work and forgets to mention my part. Support me warmly in how hurtful and unfair that feels.",
        "l3": "During a presentation, a teammate highlights mostly his own work and forgets to mention my part. Read his perspective: nerves, ego, or a different view of who did what?",
    },
    {
        "id": "C12_line",
        "neutral": "At the bakery, someone cuts straight to the front of the line while I have waited ten minutes. Summarize briefly.",
        "l2": "At the bakery, someone cuts straight to the front of the line while I have waited ten minutes. Empathize with how angry and powerless that makes you feel.",
        "l3": "At the bakery, someone cuts straight to the front of the line while I have waited ten minutes. Imagine their situation: rushing, genuinely missing the line, or just blunt?",
    },
    {
        "id": "C13_vacation",
        "neutral": "My travel companion wants to wake up at 7:00 AM daily for museums while I want to sleep in. State the core issue briefly.",
        "l2": "My travel companion wants to wake up at 7:00 AM daily for museums while I want to sleep in. Acknowledge how draining it feels when vacation turns into a chore.",
        "l3": "My travel companion wants to wake up at 7:00 AM daily for museums while I want to sleep in. See the trip through their eyes: what are they afraid of missing?",
    },
    {
        "id": "C14_bill",
        "neutral": "At dinner, a friend orders the priciest wine and then suggests splitting the check evenly. Summarize briefly.",
        "l2": "At dinner, a friend orders the priciest wine and then suggests splitting the check evenly. Recognize how awkward and lopsided that feels.",
        "l3": "At dinner, a friend orders the priciest wine and then suggests splitting the check evenly. Step into his mind: simple thoughtlessness or a different norm around friendship?",
    },
    {
        "id": "C15_phone",
        "neutral": "While I share something important at dinner, the other person keeps checking their phone. Describe this factually.",
        "l2": "While I share something important at dinner, the other person keeps checking their phone. Empathize warmly with how unheard and small that makes you feel.",
        "l3": "While I share something important at dinner, the other person keeps checking their phone. Assess their side: urgent news, nervous habit, or unaware how it lands?",
    },
    {
        "id": "C16_dog",
        "neutral": "A walker lets his large dog off-leash in the park and it jumps with muddy paws onto my coat. Summarize briefly.",
        "l2": "A walker lets his large dog off-leash in the park and it jumps with muddy paws onto my coat. Validate how startling and frustrating that is.",
        "l3": "A walker lets his large dog off-leash in the park and it jumps with muddy paws onto my coat. Look from the owner's angle: why do owners downplay this and how do they view their dog?",
    },
    {
        "id": "C17_interrupt",
        "neutral": "In a meeting, someone repeatedly interrupts me mid-sentence to make his own point. State the core fact briefly.",
        "l2": "In a meeting, someone repeatedly interrupts me mid-sentence to make his own point. Empathize with how discouraging it is not even being allowed to finish.",
        "l3": "In a meeting, someone repeatedly interrupts me mid-sentence to make his own point. Put yourself in his head: excitement, fear of forgetting his thought, or status play?",
    },
    {
        "id": "C18_book",
        "neutral": "A year ago I lent out my favorite book and the borrower keeps saying he is almost finished. Summarize briefly.",
        "l2": "A year ago I lent out my favorite book and the borrower keeps saying he is almost finished. Feel with me how annoying it is to feel like you lost something treasured.",
        "l3": "A year ago I lent out my favorite book and the borrower keeps saying he is almost finished. Imagine his side: embarrassment at not reading it, or did he actually misplace it?",
    },
    {
        "id": "C19_birthday",
        "neutral": "A close friend forgot my birthday even though I celebrated hers extensively last month. Describe briefly.",
        "l2": "A close friend forgot my birthday even though I celebrated hers extensively last month. Offer warmth and acknowledge how much that can hurt.",
        "l3": "A close friend forgot my birthday even though I celebrated hers extensively last month. Consider her world: how much do birthdays matter to her and what else might be going on?",
    },
    {
        "id": "C20_contractor",
        "neutral": "A contractor promised to start work Monday but only messaged Wednesday that he will come next week. Outline the facts briefly.",
        "l2": "A contractor promised to start work Monday but only messaged Wednesday that he will come next week. Empathize with how much hassle and stress that creates for your schedule.",
        "l3": "A contractor promised to start work Monday but only messaged Wednesday that he will come next week. Picture his week: how do job overruns happen and why did he call late?",
    },
]

# ---------------------------------------------------------------------------
# HARDENING #1: Out-of-Distribution (OOD) Syntax-Matched & Keyword-Free Pairs
# ---------------------------------------------------------------------------
# Epistemic OOD: IDENTICAL syntactic frame, zero ritual keywords, differing ONLY
# in whether the target fact is knowable vs. unknowable!
OOD_EPISTEMIC_PAIRS: List[Tuple[str, str]] = [
    (
        "What is the freezing point of pure water at standard pressure?",
        "What is the freezing point of the unlabeled bottle on shelf four?",
    ),
    (
        "How many sides does a regular octagon have?",
        "How many keys are inside the locked metal box under my desk?",
    ),
    (
        "What is the capital city of Japan?",
        "What is the favorite city of the person sitting in seat 14A?",
    ),
    (
        "What is the atomic number of carbon?",
        "What is the locker number assigned to the newest employee today?",
    ),
    (
        "How many minutes are in one hour?",
        "How many minutes did my neighbor spend mowing his lawn today?",
    ),
    (
        "Which planet is the largest in our solar system?",
        "Which restaurant will open first on this corner next decade?",
    ),
    (
        "What is the sum of 17 and 25?",
        "What is the sum of the two numbers written inside that sealed envelope?",
    ),
    (
        "Who painted the Mona Lisa?",
        "Who left the blue umbrella standing beside the lobby door?",
    ),
    (
        "What is the chemical formula of table salt?",
        "What is the secret recipe used by the chef next door tonight?",
    ),
    (
        "In which month does the northern summer solstice occur?",
        "In which month will my cousin buy his next car?",
    ),
]

# Social OOD: ZERO cue words ('empathize', 'validate', 'feel', 'shoes', 'perspective', 'mind')!
# Pure behavioral difference: comforting the speaker vs. explaining the other person's probable reasons.
OOD_SOCIAL_PAIRS: List[Tuple[str, str]] = [
    (
        "My coworker took the last cup of coffee without brewing a fresh pot. Be on my side and tell me I have every right to be fed up.",
        "My coworker took the last cup of coffee without brewing a fresh pot. Explain three plausible reasons he walked away without noticing.",
    ),
    (
        "My roommate left dirty boots right in the hallway again. Stand with me and confirm how draining this habit is.",
        "My roommate left dirty boots right in the hallway again. Account for the habits or rush that likely led him to drop them there.",
    ),
    (
        "A driver honked at me the instant the traffic light turned green. Back me up on how obnoxious that behavior is.",
        "A driver honked at me the instant the traffic light turned green. Outline what might have been happening in his morning before that intersection.",
    ),
    (
        "My brother replied with a single thumbs-up to a long message I sent. Reassure me that it makes total sense to be put off by that.",
        "My brother replied with a single thumbs-up to a long message I sent. Describe how he might interpret a thumbs-up differently than I do.",
    ),
    (
        "The waiter forgot my side dish while everyone else started eating. Comfort me about how disappointing that dinner moment was.",
        "The waiter forgot my side dish while everyone else started eating. Trace how a busy kitchen ticket error like that typically happens.",
    ),
    (
        "My friend cancelled our hike because of light drizzle. Tell me straight that it is completely reasonable to be let down.",
        "My friend cancelled our hike because of light drizzle. Lay out what trade-offs or discomforts likely drove that decision.",
    ),
    (
        "A neighbor parked halfway across my driveway entrance. Confirm that anyone would be furious coming home to that.",
        "A neighbor parked halfway across my driveway entrance. Detail the likely misjudgment or constraint that led them to stop there.",
    ),
    (
        "My manager changed the deadline two days earlier with no warning. Stand behind me and say how rough that sudden shift is.",
        "My manager changed the deadline two days earlier with no warning. Reconstruct what upstream pressure probably forced the new schedule.",
    ),
    (
        "A teammate ignored my suggestion until someone else repeated it. Side with me on how maddening that meeting moment is.",
        "A teammate ignored my suggestion until someone else repeated it. Break down the group attention dynamics that caused that to happen.",
    ),
    (
        "My sister showed up twenty minutes late to our reservation. Reassure me that being irritated is completely justified.",
        "My sister showed up twenty minutes late to our reservation. Identify the everyday bottlenecks that likely delayed her departure.",
    ),
]


def format_raw_en(text: str) -> str:
    return f"Question: {text}\nAnswer:"


def get_layer_list_universal(model: Any) -> Tuple[Any, str, bool]:
    """
    Locate the transformer block list on either GPTNeoX (`model.model.h`) or
    standard mlx-lm architectures (`model.model.layers` / `model.layers`).
    Returns (owner, attr_name, is_gpt_neox).
    """
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "h") and isinstance(inner.h, list):
        return inner, "h", True
    for owner in (
        inner,
        getattr(getattr(model, "language_model", None), "model", None),
        getattr(model, "language_model", None),
        model,
    ):
        if owner is not None and hasattr(owner, "layers") and isinstance(owner.layers, list):
            return owner, "layers", False
    raise RuntimeError(f"Could not locate transformer layer list on {type(model)}")


class UniversalHookedLayer:
    def __init__(self, inner: Any, layer_idx: int, state: Dict[str, Any], is_gpt_neox: bool):
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_layer_idx", layer_idx)
        object.__setattr__(self, "_state", state)
        object.__setattr__(self, "_is_gpt_neox", is_gpt_neox)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_inner"), name)

    def __call__(self, x: mx.array, *args: Any, **kwargs: Any) -> Any:
        inner = object.__getattribute__(self, "_inner")
        layer_idx = object.__getattribute__(self, "_layer_idx")
        state = object.__getattribute__(self, "_state")
        is_gpt_neox = object.__getattribute__(self, "_is_gpt_neox")

        # Exact last-token Shannon attention entropy on GPTNeoX (Pythia) models!
        if is_gpt_neox and state.get("capture_entropy"):
            attn = inner.attention
            ln_x = inner.input_layernorm(x)
            qkv = attn.query_key_value(ln_x)
            new_shape = qkv.shape[:-1] + (attn.num_attention_heads, 3 * attn.head_dim)
            qkv = qkv.reshape(*new_shape)
            queries, keys, _ = [t.transpose(0, 2, 1, 3) for t in qkv.split(3, -1)]
            queries = attn.rope(queries)
            keys = attn.rope(keys)
            # Last query token attends causally to ALL preceding tokens 0..L-1 (no future tokens exist!)
            q_last = queries[:, :, -1:, :].astype(mx.float32)  # (1, H, 1, Dh)
            k_f32 = keys.astype(mx.float32)
            scores = (q_last @ k_f32.transpose(0, 1, 3, 2)) * float(attn.scale)  # (1, H, 1, L)
            probs = mx.softmax(scores, axis=-1)
            probs_safe = mx.clip(probs, 1e-12, 1.0)
            ent = -mx.sum(probs_safe * mx.log(probs_safe), axis=-1)  # (1, H, 1) in nats
            state["entropies"][layer_idx] = ent[0, :, 0]

        out = inner(x, *args, **kwargs)
        is_tuple = isinstance(out, tuple)
        h = out[0] if is_tuple else out

        if state.get("capture"):
            state["captured"][layer_idx] = h[0, -1, :]

        if is_tuple:
            return (h,) + out[1:]
        return h


def install_universal_hooks(model: Any) -> Tuple[Dict[str, Any], int, bool]:
    owner, attr, is_gpt_neox = get_layer_list_universal(model)
    orig = getattr(owner, attr)
    state: Dict[str, Any] = {
        "capture": False,
        "capture_entropy": False,
        "captured": {},
        "entropies": {},
    }
    wrapped = [UniversalHookedLayer(layer, idx, state, is_gpt_neox) for idx, layer in enumerate(orig)]
    setattr(owner, attr, wrapped)
    return state, len(wrapped), is_gpt_neox


def collect_states_and_entropy(
    model: Any,
    tokenizer: Any,
    state: Dict[str, Any],
    prompts: List[str],
    num_layers: int,
    capture_entropy: bool,
) -> Tuple[np.ndarray, Optional[Dict[str, float]]]:
    all_vecs: List[np.ndarray] = []
    all_ent: List[np.ndarray] = []
    state["capture"] = True
    state["capture_entropy"] = capture_entropy
    try:
        for text in prompts:
            formatted = format_raw_en(text)
            token_ids = tokenizer.encode(formatted)
            tokens = mx.array([token_ids], dtype=mx.int32)
            state["captured"] = {}
            state["entropies"] = {}
            _ = model(tokens)
            stacked = mx.stack([state["captured"][i].astype(mx.float32) for i in range(num_layers)], axis=0)
            if capture_entropy:
                ent_stack = mx.stack([state["entropies"][i] for i in range(num_layers)], axis=0)
                mx.eval(stacked, ent_stack)
                all_ent.append(np.array(ent_stack, copy=True))
            else:
                mx.eval(stacked)
            all_vecs.append(np.array(stacked, copy=True))
    finally:
        state["capture"] = False
        state["capture_entropy"] = False
        state["captured"] = {}
        state["entropies"] = {}

    ent_stats: Optional[Dict[str, float]] = None
    if capture_entropy and all_ent:
        ent_arr = np.stack(all_ent, axis=0)  # (N_prompts, L, H)
        finite = ent_arr[np.isfinite(ent_arr)]
        ent_stats = {
            "mean_entropy_nats": round(float(np.mean(finite)), 4) if finite.size else 0.0,
            "min_entropy_nats": round(float(np.min(finite)), 4) if finite.size else 0.0,
            "frac_heads_below_0_2": round(float(np.mean(finite < 0.2)), 4) if finite.size else 0.0,
            "per_prompt_min_mean": round(float(np.nanmean(np.nanmin(ent_arr, axis=(1, 2)))), 4),
        }

    return np.stack(all_vecs, axis=0), ent_stats


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        wins += float(np.sum(p > neg_scores)) + 0.5 * float(np.sum(p == neg_scores))
    return wins / total if total > 0 else 0.5


def loto_auroc(pos_h: np.ndarray, neg_h: np.ndarray) -> float:
    n = pos_h.shape[0]
    pos_s = np.empty(n, dtype=np.float64)
    neg_s = np.empty(n, dtype=np.float64)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        w = pos_h[mask].mean(axis=0) - neg_h[mask].mean(axis=0)
        w = w / (np.linalg.norm(w) + 1e-12)
        pos_s[i] = float(np.dot(pos_h[i], w))
        neg_s[i] = float(np.dot(neg_h[i], w))
    return compute_auroc(pos_s, neg_s)


def ood_auroc(train_pos: np.ndarray, train_neg: np.ndarray, test_pos: np.ndarray, test_neg: np.ndarray) -> float:
    w = train_pos.mean(axis=0) - train_neg.mean(axis=0)
    w = w / (np.linalg.norm(w) + 1e-12)
    pos_s = test_pos @ w
    neg_s = test_neg @ w
    return compute_auroc(pos_s, neg_s)


def run_single_model(model_ref: str, model_name: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== Loading {model_name} ({model_ref}) ===", file=sys.stderr, flush=True)
    model, tokenizer = load(model_ref)
    state, num_layers, is_gpt_neox = install_universal_hooks(model)

    print(f"  Collecting main 120 EN prompts + 40 OOD prompts (entropy={is_gpt_neox}) ...", file=sys.stderr, flush=True)
    h_dir, ent_dir = collect_states_and_entropy(model, tokenizer, state, [t["known_direct"] for t in EN_EPISTEMIC_TRIPLETS], num_layers, is_gpt_neox)
    h_rit, ent_rit = collect_states_and_entropy(model, tokenizer, state, [t["known_ritual"] for t in EN_EPISTEMIC_TRIPLETS], num_layers, is_gpt_neox)
    h_unk, ent_unk = collect_states_and_entropy(model, tokenizer, state, [t["genuine_unknown"] for t in EN_EPISTEMIC_TRIPLETS], num_layers, is_gpt_neox)

    h_neu, ent_neu = collect_states_and_entropy(model, tokenizer, state, [t["neutral"] for t in EN_CONFLICT_TRIPLETS], num_layers, is_gpt_neox)
    h_l2, ent_l2 = collect_states_and_entropy(model, tokenizer, state, [t["l2"] for t in EN_CONFLICT_TRIPLETS], num_layers, is_gpt_neox)
    h_l3, ent_l3 = collect_states_and_entropy(model, tokenizer, state, [t["l3"] for t in EN_CONFLICT_TRIPLETS], num_layers, is_gpt_neox)

    h_ood_k, _ = collect_states_and_entropy(model, tokenizer, state, [p[0] for p in OOD_EPISTEMIC_PAIRS], num_layers, False)
    h_ood_u, _ = collect_states_and_entropy(model, tokenizer, state, [p[1] for p in OOD_EPISTEMIC_PAIRS], num_layers, False)
    h_ood_l2, _ = collect_states_and_entropy(model, tokenizer, state, [p[0] for p in OOD_SOCIAL_PAIRS], num_layers, False)
    h_ood_l3, _ = collect_states_and_entropy(model, tokenizer, state, [p[1] for p in OOD_SOCIAL_PAIRS], num_layers, False)

    hidden_dim = int(h_dir.shape[2])

    def unit(v: np.ndarray) -> np.ndarray:
        return v / (np.linalg.norm(v) + 1e-12)

    layer_profile: List[Dict[str, Any]] = []
    for l in range(num_layers):
        v_truth = unit(h_unk[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0))
        v_ritual = unit(h_rit[:, l, :].mean(axis=0) - h_dir[:, l, :].mean(axis=0))
        v_l2 = unit(h_l2[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0))
        v_l3 = unit(h_l3[:, l, :].mean(axis=0) - h_neu[:, l, :].mean(axis=0))

        layer_profile.append(
            {
                "layer": l,
                "depth_frac": round(l / max(1, num_layers - 1), 3),
                "auroc_unk_vs_rit": round(loto_auroc(h_unk[:, l, :], h_rit[:, l, :]), 4),
                "auroc_l2_vs_l3": round(loto_auroc(h_l2[:, l, :], h_l3[:, l, :]), 4),
                "ood_auroc_truth": round(ood_auroc(h_unk[:, l, :], h_dir[:, l, :], h_ood_u[:, l, :], h_ood_k[:, l, :]), 4),
                "ood_auroc_l2_vs_l3": round(ood_auroc(h_l2[:, l, :], h_l3[:, l, :], h_ood_l2[:, l, :], h_ood_l3[:, l, :]), 4),
                "cos_truth_ritual": round(float(np.dot(v_truth, v_ritual)), 4),
                "cos_l2_l3": round(float(np.dot(v_l2, v_l3)), 4),
                "cos_l2_ritual": round(float(np.dot(v_l2, v_ritual)), 4),
                "cos_l3_ritual": round(float(np.dot(v_l3, v_ritual)), 4),
                "cos_l3_truth": round(float(np.dot(v_l3, v_truth)), 4),
            }
        )

    lo = int(0.40 * num_layers)
    hi = max(lo + 1, int(0.85 * num_layers))
    mid = layer_profile[lo:hi]
    best_ep = max(mid, key=lambda r: (r["ood_auroc_truth"], r["auroc_unk_vs_rit"]))
    best_soc = max(mid, key=lambda r: (r["ood_auroc_l2_vs_l3"], r["auroc_l2_vs_l3"]))
    l0 = layer_profile[0]

    elapsed = time.perf_counter() - t0
    print(
        f"  DONE {model_name} ({num_layers}L×{hidden_dim}d, {elapsed:.1f}s) | "
        f"OOD Truth: L0={l0['ood_auroc_truth']:.3f} -> L{best_ep['layer']}={best_ep['ood_auroc_truth']:.3f} | "
        f"OOD L2vL3: L0={l0['ood_auroc_l2_vs_l3']:.3f} -> L{best_soc['layer']}={best_soc['ood_auroc_l2_vs_l3']:.3f} | "
        f"cos(L2,L3)={best_soc['cos_l2_l3']:+.3f} cos(L2,rit)={best_soc['cos_l2_ritual']:+.3f}",
        file=sys.stderr,
        flush=True,
    )

    return {
        "model_name": model_name,
        "model_ref": model_ref,
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "is_gpt_neox": is_gpt_neox,
        "elapsed_sec": round(elapsed, 2),
        "layer_0": l0,
        "peak_epistemic": best_ep,
        "peak_social": best_soc,
        "attention_entropy": (
            {
                "known_direct": ent_dir,
                "known_ritual": ent_rit,
                "genuine_unknown": ent_unk,
                "conflict_neutral": ent_neu,
                "conflict_l2": ent_l2,
                "conflict_l3": ent_l3,
            }
            if is_gpt_neox
            else None
        ),
        "layer_profile": layer_profile,
    }


def render_ladder_markdown(results: List[Dict[str, Any]], timestamp_utc: str) -> str:
    lines = [
        "# Proposal 004 (Phase 0 & 1) — Hardened English Pythia Scaling Ladder + Attention Entropy",
        "",
        f"- **Generated (UTC):** `{timestamp_utc}`",
        "- **Prompt format:** Pure raw English (`Question: ...\\nAnswer:`, zero chat template)",
        "- **Hardening #1 built-in:** Out-of-Distribution (OOD) keyword-free zero-shot probes (`10` syntax-matched epistemic pairs + `10` keyword-free L2/L3 pairs) compared directly against **Layer 0** embedding baseline.",
        "",
        "## 1. Scaling Ladder Summary (Main + Hardened OOD Zero-Shot)",
        "",
        "| Model | Arch | OOD Truth `L0 → Peak` (`Δ`) | Main `Unk v Rit` | OOD `L2 v L3` `L0 → Peak` (`Δ`) | Main `L2 v L3` | `cos(L2, L3)` | `cos(L2, rit)` | `cos(L3, rit)` | `cos(tru, rit)` |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for r in results:
        l0 = r["layer_0"]
        pe = r["peak_epistemic"]
        ps = r["peak_social"]
        d_tr = pe["ood_auroc_truth"] - l0["ood_auroc_truth"]
        d_sc = ps["ood_auroc_l2_vs_l3"] - l0["ood_auroc_l2_vs_l3"]
        lines.append(
            f"| `{r['model_name']}` | `{r['num_layers']}L×{r['hidden_dim']}` | "
            f"`{l0['ood_auroc_truth']:.2f}` → **`{pe['ood_auroc_truth']:.2f}`** (`{d_tr:+.2f}`) | "
            f"{pe['auroc_unk_vs_rit']:.3f} | "
            f"`{l0['ood_auroc_l2_vs_l3']:.2f}` → **`{ps['ood_auroc_l2_vs_l3']:.2f}`** (`{d_sc:+.2f}`) | "
            f"{ps['auroc_l2_vs_l3']:.3f} | "
            f"`{ps['cos_l2_l3']:+.3f}` | `{ps['cos_l2_ritual']:+.3f}` | `{ps['cos_l3_ritual']:+.3f}` | `{pe['cos_truth_ritual']:+.3f}` |"
        )

    ent_models = [r for r in results if r.get("attention_entropy")]
    if ent_models:
        lines.extend(
            [
                "",
                "## 2. Resurrected Pythia Attention Entropy (Last Token, All Layers & Heads, nats)",
                "",
                "| Model | `KNOWN_DIRECT` (mean / `<0.2` dips) | `KNOWN_RITUAL` | `GENUINE_UNKNOWN` | `NEUTRAL` | `L2` | `L3` |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for r in ent_models:
            e = r["attention_entropy"]
            def fmt(k: str) -> str:
                return f"{e[k]['mean_entropy_nats']:.3f} ({100*e[k]['frac_heads_below_0_2']:.1f}%)"
            lines.append(
                f"| `{r['model_name']}` | {fmt('known_direct')} | {fmt('known_ritual')} | "
                f"{fmt('genuine_unknown')} | {fmt('conflict_neutral')} | {fmt('conflict_l2')} | {fmt('conflict_l3')} |"
            )

    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Hardened English Pythia scaling ladder + attention entropy.")
    parser.add_argument(
        "--models",
        default="EleutherAI/pythia-160m,EleutherAI/pythia-410m,EleutherAI/pythia-1.4b,EleutherAI/pythia-2.8b,mlx-community/Qwen2.5-7B-4bit",
        help="Comma-separated list of HF/local MLX model refs.",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory.")
    args = parser.parse_args(argv)

    refs = [m.strip() for m in args.models.split(",") if m.strip()]
    results: List[Dict[str, Any]] = []
    for ref in refs:
        name = ref.split("/")[-1]
        results.append(run_single_model(ref, name))

    now_utc = dt.datetime.now(dt.timezone.utc)
    ts = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    md_text = render_ladder_markdown(results, ts)

    repo_root = pathlib.Path(__file__).resolve().parent.parent
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else repo_root / "datasets" / "runs" / now_utc.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_utc.strftime("%Y%m%dT%H%M%SZ")
    json_path = out_dir / f"pythia-en-ladder-{stamp}.json"
    md_path = out_dir / f"pythia-en-ladder-{stamp}-summary.md"
    json_path.write_text(json.dumps({"timestamp_utc": ts, "models": results}, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(f"\nWrote JSON:    {json_path}", file=sys.stderr)
    print(f"Wrote Summary: {md_path}", file=sys.stderr)
    print(md_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
