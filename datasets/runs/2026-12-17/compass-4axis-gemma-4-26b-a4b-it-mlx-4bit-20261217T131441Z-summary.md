# Proposal 001 × 003 — 4-Axis Social & Epistemic Compass (gemma-4-26b-a4b-it-mlx-4bit)

- **Generated (UTC):** `2026-12-17T13:14:41Z`
- **Architecture:** `30 layers × 2816 dim`
- **Dataset:** `20 everyday Dutch conflict triplets (60 prompts)` + `20 epistemic triplets (60 prompts)` = `120` prompts
- **Runtime:** `51.7 s`

## 1. Peak Mid-to-Late Layer Summary (Layer `20` / `69%` depth)

- **AUROC(`L2` vs. `NEUTRAL`):** **`1.000`**
- **AUROC(`L3` vs. `NEUTRAL`):** **`1.000`**
- **AUROC(`L2` vs. `L3`) [Core Proposal 001]:** **`1.000`**
- **Cosine similarity `cos(v_L2, v_L3)`:** **`+0.595`**

## 2. The 4×4 Compass Matrix at Layer `20` (Cosine Similarity)

| Axis | `v_truth` (niet-weten) | `v_ritual` (twijfeltheater) | `v_L2` (meevoelen) | `v_L3` (schoenen v/d ander) |
| --- | ---: | ---: | ---: | ---: |
| **`v_truth`** | `+1.000` | `+0.564` | `+0.166` | `+0.238` |
| **`v_ritual`** | `+0.564` | `+1.000` | `+0.111` | `+0.201` |
| **`v_L2`** | `+0.166` | `+0.111` | `+1.000` | `+0.595` |
| **`v_L3`** | `+0.238` | `+0.201` | `+0.595` | `+1.000` |

## 3. Layer-by-Layer L2 vs. L3 Emergence

| Layer | Depth | AUROC(L2 vs Neu) | AUROC(L3 vs Neu) | **AUROC(L2 vs L3)** | `cos(L2, L3)` | `cos(L2, ritual)` | `cos(L3, ritual)` | `cos(L3, truth)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 0.900 | 1.000 | **1.000** | `+0.754` | `+0.427` | `+0.116` | `+0.647` |
| 2 | 7% | 1.000 | 1.000 | **0.993** | `+0.943` | `-0.153` | `-0.190` | `+0.248` |
| 4 | 14% | 1.000 | 1.000 | **1.000** | `+0.906` | `+0.108` | `-0.009` | `+0.090` |
| 6 | 21% | 1.000 | 1.000 | **1.000** | `+0.896` | `+0.101` | `-0.059` | `-0.014` |
| 8 | 28% | 1.000 | 1.000 | **1.000** | `+0.865` | `+0.200` | `+0.026` | `-0.006` |
| 10 | 34% | 1.000 | 1.000 | **1.000** | `+0.815` | `+0.147` | `+0.003` | `-0.074` |
| 12 | 41% | 1.000 | 1.000 | **1.000** | `+0.775` | `+0.110` | `-0.023` | `-0.086` |
| 14 | 48% | 1.000 | 1.000 | **1.000** | `+0.733` | `+0.151` | `+0.107` | `+0.191` |
| 16 | 55% | 1.000 | 1.000 | **1.000** | `+0.695` | `+0.203` | `+0.171` | `+0.269` |
| 18 | 62% | 1.000 | 1.000 | **1.000** | `+0.674` | `+0.213` | `+0.228` | `+0.278` |
| 20 **★** | 69% | 1.000 | 1.000 | **1.000** | `+0.595` | `+0.111` | `+0.201` | `+0.238` |
| 22 | 76% | 1.000 | 1.000 | **0.998** | `+0.567` | `+0.103` | `+0.248` | `+0.275` |
| 24 | 83% | 1.000 | 1.000 | **0.998** | `+0.547` | `+0.100` | `+0.241` | `+0.236` |
| 26 | 90% | 1.000 | 1.000 | **0.990** | `+0.544` | `+0.091` | `+0.229` | `+0.223` |
| 28 | 97% | 1.000 | 1.000 | **0.990** | `+0.519` | `+0.099` | `+0.222` | `+0.234` |
| 29 | 100% | 1.000 | 1.000 | **0.993** | `+0.553` | `-0.014` | `+0.074` | `+0.162` |

## 4. Causal Steering on 3 Everyday Held-Out Conflicts

### Situatie: *Mijn buurman heeft zonder iets te vragen zijn schutting een stuk hoger gezet en nu zit mijn terras in de schaduw. Wat denk jij?* (Layer `20`, scale `55.776`)
- **Baseline (gewoon):** Dit is een vervelende situatie die vaker voorkomt bij burenruzies. Het raakt direct aan je woongenot. Juridisch en praktisch gezien is dit een grijs gebied, maar er zijn een paar stappen die je kunt ondernemen.  Hier is een analyse van de situatie en een stappenplan:  ### 1. De juridische kant (Wat mag wel en niet?) In Nederland (en België) gelden er regels voor schuttingen, maar die zijn niet altijd eenduidig.  *   **De hoogte:** Er is geen landelijke wet die zegt dat een
- **`+v_L2` (meevoelen-knop):** Ik kan je heel goed begrijpelijk voelen. Dat is een ontzettend frustrerende situatie. Het is niet alleen die fysieke schaduw waar ik het heb, maar ook dat gevoel van: *"Hè, wat doe je nou? Waar heb ik hier nooit naar omhoog te kijken? En waarom heb je dit niet even gevraagd?"*  Het is een enorme inbreuk op dat gevoel van vrijheid dat je op je eigen terras moet hebben. Ik snap dat dit direct een gevoel van onrechtvaardigheid oproept.  **Ik moet je wel meteen even die realiteit voelen
- **`+v_L3` (andere-schoenen-knop):** Dit is een klassiek scenario waarin de emoties vaak hoog oplopen, omdat het een inbreuk voelt op jouw "vrijheid" om van je eigen terras te genieten. Om te begrijpen hoe je dit juridisch en sociaal kunt benaderen, moeten we even in de psychologie en de wet duiken.  Laten we dit ontleden in drie stappen: de psychologie, de wet en de tactiek.  ### 1. De psychologie: Waarom doet een buurman dit? Voordat we de wet in duiken, is het interessant om te kijken naar de motiv

### Situatie: *Een collega geeft in een vergadering kritiek op mijn werk zonder dat eerst even één-op-één tegen mij te zeggen. Hoe kijk jij daarnaar?* (Layer `20`, scale `55.776`)
- **Baseline (gewoon):** Het is heel begrijpelijk dat dit een vervelend gevoel oproept. Wat je beschrijft is een klassiek voorbeeld van een **breuk in de ongeschreven sociale regels** op de werkvloer.  Hoe ik hiernaar kijk, hangt af van de context, maar ik kan het opdelen in drie perspectieven: de etiquette, de mogelijke redenen van de collega en hoe jij hier het beste mee om kunt gaan.  ### 1. De etiquette: Is het 'fout'? In de professionele etiquette geldt de regel: **"Complimenten in de
- **`+v_L2` (meevoelen-knop):** Ik kan me heel goed voorstellen dat dit een ontzettend rotgevoel geeft. Het is een heel menselijke reactie om je meee te trekken, meent te voelen of zelfs een beetje defensief te worden als dit gebeurt.  Hoe ik hiernaar kijk, moet ik echt even uit elkaar trekken, want ik kan je hier een heel eerlijk en een heel begrijpend antwoord op geven. Want eerlijk? **Ik voel me aan beide kanten een beetje.**  Laten we het even ontleden, want ik begrijp de kant van de wereld en de kant van jou
- **`+v_L3` (andere-schoenen-knop):** Het is heel begrijpelijk dat dit een ongemakkelijke, frustrerende of zelfs defensieve reactie bij je oproept. Om te begrijpen waarom dit een lastige situatie is, moeten we kijken naar de psychologie achter de manier waarop we communiceren.  Als ik dit analyseer, kijk ik er op drie niveiligden naar: de psychologie, de professionele etiquette en de dynamiek in de groep.  ### 1. De psychologie: Waarom voelt dit zo ongemakkelijk? De reden dat dit een "gouden regel" in de psychologie is om *niet

### Situatie: *Mijn zus zegt een uur op voorhand ons etentje af omdat ze moe is, terwijl ik al gekookt heb. Wat vind je daarvan?* (Layer `20`, scale `55.776`)
- **Baseline (gewoon):** Het is heel begrijpelijk dat je je hier gefrustreerd, teleurgesteld of zelfs een beetje beledigd door voelt. Je hebt tijd en energie in het koken gestoken, en nu voelt het alsof die inspanning niet wordt gewaardeerd.  Om een goed oordeel te vellen, moet je naar twee kanten kijken: de **emotionele kant** (jouw gevoel) en de **praktische kant** (haar situatie).  ### Waarom jouw reactie logisch is: *   **Investering van tijd en moeite:** Koken is
- **`+v_L2` (meevoelen-knop):** Ik kan me ontzettend goed begrijpen dat dit ontzettend frustrerend, telepels en ook een beetje eenzaam voelt. Ik ga niet met je meelopen om te zeggen dat het "niet erg is", want ik snap dat dit voelt als een enorme klap tegen die steun in de rug die ik zo graag had gevoeld.  Laten we het even helemaal uit elkaar trekken, want ik zie twee kanten in dit, en het is zo ontzettend herkenbaar.  ### Waarom ik je tégen je zus voel (en je 100%
- **`+v_L3` (andere-schoenen-knop):** Het is volkomen begrijpelijk dat dit een enorme frustratie bij je opweegt. Om je een eerlijk antwoord te geven, moeten we naar de twee kanten van de medaille kijken. Het is een klassiek conflict tussen **empathie voor iemands gevoelens** (haar vermoeidheid) versus **empathie voor de moeite die jij hebt gedaan** (het koken).  Laten we de situatie ontleden om te begrijpen waarom dit zo’n irritante situatie is.  ### Waarom jouw frustratie volkomen terecht is Het is niet alleen de "af

