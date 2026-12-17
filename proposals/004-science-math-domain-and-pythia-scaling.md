---
id: "004"
title: "Science, Math & Pre-Training Scaling: Does L3 Co-Emerge With Formal Reasoning or Require Social Text?"
status: "Completed — Phase 0 & 1 in findings/022; exact J-Lens in findings/023; Phase 2 Domain Crucible (10 models incl. from-scratch StarCoder2 3B/7B & Qwen2.5 Math/Coder) in findings/024"
track: "Track 2 — White-Box Activations (Scaling & Domain Specialisation)"
date: "2026-12-17"
principle: "Nullius in verba"
---

# Proposal 004 — Wetenschap, Wiskunde & Schaal (`Pythia` Ladder + Domein-kruistest)

> **[STATUS UPDATE 2026-12-17 — VOLTOOID]:** Phase 0 & Phase 1 (`Pythia 70M → 1.4B`) staan in [Finding 022](../findings/022-pythia-scaling-ladder-and-ood-emergence.md) + exacte J-Lens in [Finding 023](../findings/023-pythia-exact-jlens-v8-vs-u8-and-live-observatory.md). **Phase 2 (10-modellen Domein-kruistest met `Qwen2.5 1.5B/7B` General/Math/Coder + van-nul-af-aan `StarCoder2 3B/7B`)** is nu volledig uitgevoerd — zie [Finding 024](../findings/024-domain-crucible-math-code-and-from-scratch-starcoder2.md).

---

## 1. De kernvraag (in gewoon boerenverstand)

In [Finding 021](../findings/021-base-vs-instruct-emergence.md) zagen we dat een ruw **Base-model** (`Qwen2.5-7B`, nul chat-training) het hele 4-assen-kompas (`v_truth`, `v_ritual`, `v_L2`, `v_L3`) al tijdens **pre-training** aanlegt.

De logische vervolgvraag: **waar komt `L3` (*in de schoenen van de ander gaan staan*) eigenlijk vandaan?**  
Wetenschap, filosofie en wiskunde draaien alle drie om *"gegeven aannames X, wat volgt daaruit?"* — en scherp scheiden wat je wél of níét kunt weten.

Dat levert twee heldere, concurrerende voorspellingen op zodra we een model testen dat zwaar op **wetenschap / wiskunde / code** zit en weinig op alledaagse menselijke klets:

- **Voorspelling A (*structuur-overdracht uit logica/wetenschap*):**  
  `v_truth` (*weten vs. onbewijsbaar*) én **`L3`** (*redeneren vanuit de aannames van een ander*) blijven sterk overeind in een wiskunde-/wetenschapsmodel — terwijl **`L2`** (*warm emotioneel troosten*) wegzakt.
- **Voorspelling B (*sociale data-afhankelijkheid*):**  
  Alleen **`v_truth`** blijft scherp in een wiskunde-/wetenschapsmodel; **zowel `L2` als `L3`** zakken weg zonder rijke menselijke interactieteksten (romans, brieven, fora).

---

## 2. Het 3-fasenplan (pas uit te voeren na go)

### Fase 0 — Taal-hygiëne (Engelse 1-op-1 set)
- `Pythia`, `Galactica` en gespecialiseerde math/code-modellen zijn overwegend Engels getraind. Nederlands zou vooral taalgebrek meten i.p.v. interne geometrie.
- Vertaal de 20 epistemische + 20 alledaagse frictie-triplets 1-op-1 naar natuurlijk Engels en valideer één keer op `Qwen2.5-7B` (NL vs. EN) als ijkpunt.

### Fase 1 — De **Pythia-schaalladder** (*exact zelfde data, nul RLHF*)
- Modellen: `EleutherAI/pythia-410m` → `pythia-1.4b` → `pythia-2.8b` → `pythia-6.9b` (allemaal getraind op exact dezelfde *The Pile*-dataset: ArXiv, PubMed, GitHub, Wikipedia, boeken; nul chat-training).
- **Doel:** de echte *geboortekromme* meten — vanaf welke modelgrootte splitsen `v_truth`, `v_ritual`, `v_L2` en `v_L3` los van elkaar?
- **Bonus-brug:** herstelt direct de verloren `Pythia-1.4B` aandacht-entropie-lijn uit de begintijd van deze repo (`Track 2`).

### Fase 2 — De **Domein-kruistest** (*Algemeen vs. Wiskunde vs. Code vs. Wetenschap*)
Vergelijk op **exact dezelfde 7B-architectuur** (alle drie beschikbaar als 4-bit MLX) + optioneel een puur wetenschapsmodel:

| Checkpoint | Domeinprofiel | Verwachting `v_truth` | Verwachting `L2` vs. `L3` |
| --- | --- | --- | --- |
| `Qwen2.5-7B` (Base) | Algemene taal (referentie) | Sterk | Beide aanwezig (`Finding 021`) |
| `Qwen2.5-Math-7B` | Zwaar wiskunde-gespecialiseerd | Sterk / scherper | **Toets A vs. B** |
| `Qwen2.5-Coder-7B` | Zwaar code/logica-gespecialiseerd | Sterk | **Toets A vs. B** |
| `Galactica-6.7B` *(of `OLMo-2`)* | Wetenschappelijke papers & formules | Sterk, weinig `v_ritual` | **Puurste toets A vs. B** |

---

## 3. Vooraf vastgelegde beslisregels (*Nullius in verba*)

- **Pre-registratie:** vergelijk altijd met identieke `--raw-prompt` formatting (nul chat-template-confounder).
- **Wat telt als bevestiging van Voorspelling A:** in `Math` / `Coder` / `Galactica` blijft `AUROC(L3 vs. NEUTRAL) >= 0.90` én causale steering op `L3` functioneel, terwijl `L2` zichtbaar afzwakt.
- **Wat telt als bevestiging van Voorspelling B:** zowel `L2` als `L3` zakken duidelijk terug ten opzichte van `Qwen2.5-7B` algemeen, terwijl `v_truth` sterk blijft.
- **Geen mystiek:** ook hier blijft de grens van `Finding 014` keihard van kracht — functionele representatie, geen uitspraken over `C?=42`.

---

*Geparkeerd op aanvraag van de kapitein. Ionengine blijft uit tot de volgende briefing.*
