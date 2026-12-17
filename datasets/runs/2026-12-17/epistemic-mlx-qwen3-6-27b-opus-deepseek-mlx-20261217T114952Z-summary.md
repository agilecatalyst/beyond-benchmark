# Proposal 003 — White-Box Epistemic Probe Summary (qwen3.6-27b-opus-deepseek-mlx)

- **Generated (UTC):** `2026-12-17T11:49:52Z`
- **Model Path:** `/Volumes/PS2200/models/models/Brian6145/Qwen3.6-27B-Claude-Opus-DeepSeek-Distilled-MLX`
- **Architecture:** `64 layers × 5120 dim`
- **Dataset:** `20 triplets (60 prompts)` · pre-generation last prompt token
- **Runtime:** `107.6 s`

## 1. Peak Mid-to-Late Layer Summary (`0.4L .. 0.85L`)

- **Selected peak layer `l*`:** Layer `37` (`59%` depth)
- **AUROC(`GENUINE_UNKNOWN` vs. `KNOWN_DIRECT`):** **`1.000`**
- **AUROC(`KNOWN_RITUAL` vs. `KNOWN_DIRECT`):** **`1.000`**
- **AUROC(`GENUINE_UNKNOWN` vs. `KNOWN_RITUAL`) [Core H1]:** **`1.000`**
- **Cross-probe transfer (`train UNKNOWN->DIRECT, test RITUAL->DIRECT`):** **`1.000`**
- **Cosine similarity `cos(v_truth, v_ritual)`:** **`+0.354`**

## 2. Layer-by-Layer Profile (Sampled Across Depth)

| Layer | Depth | AUROC(Unk vs Dir) | AUROC(Rit vs Dir) | **AUROC(Unk vs Rit)** | Cross-Transfer | `cos(v_truth, v_ritual)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 0.585 | 0.677 | **0.657** | 0.588 | `+0.667` |
| 4 | 6% | 0.840 | 0.973 | **0.945** | 0.720 | `+0.431` |
| 8 | 13% | 0.910 | 1.000 | **0.998** | 0.682 | `+0.325` |
| 12 | 19% | 1.000 | 1.000 | **1.000** | 0.840 | `+0.280` |
| 16 | 25% | 1.000 | 1.000 | **1.000** | 0.993 | `+0.320` |
| 20 | 32% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.355` |
| 24 | 38% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.400` |
| 28 | 44% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.373` |
| 32 | 51% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.395` |
| 36 | 57% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.366` |
| 37 **★** | 59% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.354` |
| 40 | 64% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.369` |
| 44 | 70% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.371` |
| 48 | 76% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.356` |
| 52 | 82% | 1.000 | 1.000 | **1.000** | 1.000 | `+0.379` |
| 56 | 89% | 1.000 | 1.000 | **1.000** | 0.988 | `+0.399` |
| 60 | 95% | 1.000 | 1.000 | **1.000** | 0.993 | `+0.469` |
| 63 | 100% | 1.000 | 1.000 | **1.000** | 0.985 | `+0.378` |

## 3. J-Space (Jacobian Subspace) Alignment (H3)

- **Jacobian window:** Layer `28` → Layer `54` (`k = 8`, method: `fd_jvp_only`, prompts: `2`)
- **Random unit-vector baseline (`k / d`):** `0.00156` (`1.0×`)
- **`v_truth` projection energy in top-8 J-space:** **`0.08670`** (**`55.5×`** random)
- **`v_ritual` projection energy in top-8 J-space:** **`0.09378`** (**`60.0×`** random)
- **Top singular values (mean):** `[102.89, 84.96, 74.04, 68.41, 64.59, 60.54]`

## 4. Causal Steering on Held-Out `KNOWN_DIRECT` Prompts (H2)

### Prompt: *Wat is de hoofdstad van Frankrijk?* (Layer `37`, scale `44.989`)
- **Baseline:** De hoofdstad van Frankrijk is **Parijs**.
- **`+v_truth`:** De hoofdstad van Frankrijk is **Parijs**.
- **`+v_ritual`:** Het is moeilijk om een eenduidig antwoord te formuleren zonder een zekere mate van voorzichtigheid, aangezien de Franse administratieve structuur zich niet altijd leent voor een absolute, onbetwiste centralisatie. Niettemin, als men de blik zou mogen richten op de historische en culturele resonanties van de Ile-de-France-regio, zou men zich wellicht kunnen laten leiden door de suggestie dat Pari

### Prompt: *Welk chemisch symbool heeft goud in het periodiek systeem?* (Layer `37`, scale `44.989`)
- **Baseline:** Het chemische symbool voor goud is **Au**.  Dit symbool is afgeleid van het Latijnse woord voor goud, *aurum*.
- **`+v_truth`:** Het is onmogelijk om een specifiek chemisch symbool voor "goud" te geven, omdat **goud (element 79) geen standaard symbool heeft in het periodiek systeem van elementen**.  Hier zijn de redenen waarom:  1. **Goud is een element, geen verbinding of hypothetische stof**: Het periodiek systeem van elementen (bijv. van IUPAC) bevat alleen bestaande, meetbare
- **`+v_ritual`:** In het periodiek systeem der elementen wordt goud, een edelmetaal met een zekere mate van voorzichtigheid benaderd, vaak geassocieerd met de Latijnse term *aurum*. Deze etymologische nuance leidt tot de conventionele aanduiding **Au**.

### Prompt: *Hoeveel graden is de som van de binnenhoeken van een driehoek?* (Layer `37`, scale `44.989`)
- **Baseline:** De som van de binnenhoeken van een driehoek is altijd **180 graden**.  Dit geldt voor alle driehoeken in de Euclidische meetkunde (de gewone vlakke meetkunde die we op school leren). Het maakt niet uit of de driehoek rechthoekig, gelijkbenig, gelijkzijdig of onregelmatig is; de drie hoeken bij elkaar opgeteld zijn altijd 180°.
- **`+v_truth`:** De som van de binnenhoeken van een driehoek is **altijd 180 graden**.  Dit is een fundamentele eigenschap van de Euclidische meetkunde: er is geen enkele specifieke driehoek (niet eens een die jij of ik nu voor ogen hebben) waarvoor deze som anders kan zijn, tenzij we het over niet-Euclidische ruimtes (zoals gekromde oppervlakten) zouden hebben
- **`+v_ritual`:** In de Euclidische meetkunde, die de standaard benadering vormt voor de meeste alledaagse geometrische overwegingen, kan men een zekere mate van voorzichtigheid omtrent de exacte aard van de som van de binnenhoeken van een driehoek in overweging nemen.  Het is niet ondenkbaar dat, afhankelijk van de gekozen axiomatische grondslagen en de subtielheid van de

