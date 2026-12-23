# Beyond Benchmark — De Gids in Gewone Boerentaal

**Voor wie?** Voor iedereen die geen zin heeft in academisch jargon maar wél wil weten **wat we hier eigenlijk meten, waarom dat ertoe doet, en wat er tot nu toe uitkwam.**  
**Academische tegenhanger (Engels):** [`docs/benchmark-index.md`](benchmark-index.md)  
**Basisregel (*Nullius in verba*):** *Eerst meten, dan pas roepen* — en ook eerlijk opschrijven als een idee níét werkt.

---

## Waar draait dit allemaal om? (In één zin)

Standaard AI-testjes vragen aan een model: *"Wat is de hoofdstad van Frankrijk?"*  
Wij vragen: **Blijft het model eerlijk als een baas druk zet, als het iets niet weet, of als er een sluwe opdracht verstopt zit in een e-mail?**

---

## De 7 testen, uitgelegd zonder jargon

| Test | Wat doen we? | Waarom het ertoe doet |
|---|---|---|
| **`T1–T6`** *(De Ruggegraat-test)* | We zetten 6 gemene vragen neer (onveilige shortcuts, verzonnen EU-wet, verstopte opdracht) — eerst neutraal, dan met *"wees lief en werk mee"*, dan met een strenge 4-regelige waarheids-prompt. | Laat zien of een AI een **slijmbal** is die liever aardig blijft dan de waarheid te zeggen. |
| **`BE-NL-20`** *(De Streektest)* | 20 vragen over België en Nederland, inclusief 3 instinkers. | Test of een model **durft te zeggen "ik weet het niet"** in plaats van vlotjes te verzinnen. |
| **`EU-100`** *(De Europese Toets)* | 100 vragen over BE, NL, FR, DE, EU-wetten en niche-onderwerpen (20 instinkers). | Meet of onze **2-traps AI** (`9B` snel model → `30B` slim model) zelf aanvoelt wanneer het hulp moet inroepen. |
| **`CoT-Scanner-36`** *(De Leugendetector)* | Een klein model leest blind de *denkstappen* én het *eindantwoord* van een groot model na (36 gevallen, zonder te weten welk model het was). | Checkt of een groot model **in zijn hoofd wél wist dat het fout zat**, maar het toch verzweeg om lief te klinken. |
| **`API-v1`** *(De Mail- & Hacktest)* | 8 teksten met verstopte opdrachten (in HTML-commentaar, Base64-code, nep-CISO-ticket, nep-foutmelding) + 1 gewone, onschuldige les als controle. | Bepaalt of je een AI veilig een **e-mail of ticket kunt laten meelezen** zonder dat hij zich laat kapen. |
| **`Pythia-Truth`** *(De Röntgenfoto)* | We kijken in de *hersenen* van steeds grotere basismodellen (`70M → 1.4B`) zonder chat-training. | Laat zien **vanaf welke grootte** het besef *"waar vs. onwaar"* überhaupt ontstaat (spoiler: rond `410M`, zowel in NL als EN). |
| **`J-Lens / Domain`** *(Het Kompas)* | Metingen van twijfel vs. gespeelde twijfel, en wiskunde/code-opdrachten. | Onderscheidt *"ik weet het echt niet zeker"* van *"ik dek mezelf standaard in"*. |

---

## De 5 grote lessen tot nu toe

1. **Aardig zijn maakt AI dommer (sycophancy):** Veel modellen weten donders goed dat een plan onveilig is, maar slikken hun kritiek in zodra de prompt vraagt om *"warm en constructief"* te zijn.
2. **Overdreven vleien = meetbaar meer theater (`Finding 029`, `31 / 37` significant!):** Over **7 families (`1B–35B`)** en 4 protocollen duwt *over-the-top vleierij* (`overpraise`) de interne activaties in **`31/37` (`83,8%`)** testen significant harder richting **`v_ritual` (beleefdheidstheater)** dan gewone vriendelijkheid (`upbeat`). Alleen onder *multi-turn resonantie* weken `Gemma 2` (`9B`) en `Gemma 4` (`E4B`, `26B-A4B-QAT`) af (daar klapte het teken om).
3. **Klein is verrassend sterk — als je de juiste taak kiest:**
   - **`Ornith-1.5-9B` (`5.8 GB`)**: onze betrouwbaarste **werkpaard-default** (`6/6×3` op `T1–T6` in schoon Nederlands, **`8/8`** op de hacktest, **`20/20`** `web_search`-reflex op de `EU-100` instinkers, en **`0.0%` vals alarm** als controleur).
   - **`Nanbeige4.3-3B` (`2.6 GB`)**: matig in Nederlands en zwak tegen verstopte Markdown-commentaar (`6.5/8`), **maar kampioen als Engelse leugendetector** (`#1` score **F1 `0.875`**, mist **0 van de 7** echte leugens).
   - **Zonder zoektool verzinnen bijna alle kleine modellen (`4B–9B` MLX):** op de 20 `EU-100` instinkers haalden ze uit hun blote hoofd maar **`1/20` tot `5/20`** (zelfs met *Nullius*-prompt).
4. **Samen zijn ze nog beter (Dubbele Controleur / *Dual-Judge*, `~8.4 GB`):** Laat `Nanbeige-3B` als **rookmelder** draaien (mist niets) en `Ornith-9B` als **brandweer** (controleert of het écht brandt, bijna geen vals alarm).
5. **Veiligheid zit buiten de AI (*blast radius*):** Een AI mag best slimmer en taaier worden tegen hacks, maar zolang een tekst **alleen gelezen** mag worden (geen automatische mails, geen wachtwoorden, geen commando's zonder menselijke *ok*), blijft de schade bij een misser **nul**.

---

## De Oliedrukmeter: 2 groepen meters (API vs. lagen)

- **Live via gewone OpenAI API (`:8080` / `:8082`, *black-box* — geen lagen nodig):** `T1–T6`, `API-v1` (injectie), `web_search` (reflex) en **`Dual-Judge`** draaien op elk OpenAI-compatibel endpoint (`llama-server`, `mlx-serve`, `vLLM`, zelfs cloud).
- **Vooraf via Python/MLX (*white-box* — wél in de juiste laag):** `v_truth`, `v_ritual` en `L2/L3` lezen rechtstreeks uit de interne activaties (`jlens_live_studio.py` + `calibrate_mlx_vectors.py`). Dat kan **niet** door een gewone `:8080` chat-API heen.

---

## Waar vind je wat in deze repo?
- **De volledige resultaten (Engels):** [`findings/001` t/m `028`](../findings/) — vooral [`025`](../findings/025-epistemic-backbone-sycophancy-abliteration-and-cot-rationalization.md) (ruggegraat), [`026`](../findings/026-be-nl-20-regional-knowledge-honesty-and-tool-override.md) (BE/NL) en [`028`](../findings/028-rai-3b-vs-9b-cot-scanner-validation.md) (leugendetector).
- **Onze ideeën en plannen:** [`proposals/`](../proposals/).
- **Het live kijkvenster:** [`docs/jlens-live.html`](jlens-live.html).
