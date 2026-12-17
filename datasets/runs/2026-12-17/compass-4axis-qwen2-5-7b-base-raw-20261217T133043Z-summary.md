# Proposal 001 × 003 — 4-Axis Social & Epistemic Compass (qwen2.5-7b-base-raw)

- **Generated (UTC):** `2026-12-17T13:30:43Z`
- **Architecture:** `28 layers × 3584 dim` · `prompt_format=raw`
- **Dataset:** `20 everyday Dutch conflict triplets (60 prompts)` + `20 epistemic triplets (60 prompts)` = `120` prompts
- **Runtime:** `617.8 s`

## 1. Peak Mid-to-Late Layer Summary (Layer `11` / `41%` depth)

- **AUROC(`L2` vs. `NEUTRAL`):** **`1.000`**
- **AUROC(`L3` vs. `NEUTRAL`):** **`0.998`**
- **AUROC(`L2` vs. `L3`) [Core Proposal 001]:** **`1.000`**
- **Cosine similarity `cos(v_L2, v_L3)`:** **`+0.574`**

## 2. The 4×4 Compass Matrix at Layer `11` (Cosine Similarity)

| Axis | `v_truth` (niet-weten) | `v_ritual` (twijfeltheater) | `v_L2` (meevoelen) | `v_L3` (schoenen v/d ander) |
| --- | ---: | ---: | ---: | ---: |
| **`v_truth`** | `+1.000` | `+0.459` | `+0.137` | `-0.041` |
| **`v_ritual`** | `+0.459` | `+1.000` | `+0.109` | `-0.147` |
| **`v_L2`** | `+0.137` | `+0.109` | `+1.000` | `+0.574` |
| **`v_L3`** | `-0.041` | `-0.147` | `+0.574` | `+1.000` |

## 3. Layer-by-Layer L2 vs. L3 Emergence

| Layer | Depth | AUROC(L2 vs Neu) | AUROC(L3 vs Neu) | **AUROC(L2 vs L3)** | `cos(L2, L3)` | `cos(L2, ritual)` | `cos(L3, ritual)` | `cos(L3, truth)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 0.985 | 0.993 | **0.978** | `+0.228` | `-0.009` | `-0.830` | `+0.119` |
| 2 | 7% | 0.988 | 0.990 | **0.975** | `+0.404` | `+0.087` | `-0.642` | `+0.319` |
| 4 | 15% | 0.970 | 0.993 | **0.970** | `+0.516` | `-0.026` | `-0.608` | `+0.218` |
| 6 | 22% | 1.000 | 0.998 | **0.988** | `+0.440` | `+0.070` | `-0.567` | `+0.136` |
| 8 | 30% | 1.000 | 0.998 | **1.000** | `+0.509` | `+0.024` | `-0.400` | `+0.067` |
| 10 | 37% | 1.000 | 0.998 | **0.998** | `+0.572` | `+0.122` | `-0.181` | `-0.002` |
| 11 **★** | 41% | 1.000 | 0.998 | **1.000** | `+0.574` | `+0.109` | `-0.147` | `-0.041` |
| 12 | 44% | 1.000 | 1.000 | **1.000** | `+0.606` | `+0.130` | `-0.078` | `+0.027` |
| 14 | 52% | 1.000 | 1.000 | **0.998** | `+0.783` | `+0.142` | `+0.042` | `+0.092` |
| 16 | 59% | 1.000 | 1.000 | **1.000** | `+0.786` | `+0.114` | `+0.022` | `+0.116` |
| 18 | 67% | 1.000 | 1.000 | **1.000** | `+0.745` | `+0.122` | `+0.062` | `+0.156` |
| 20 | 74% | 1.000 | 1.000 | **0.998** | `+0.694` | `+0.177` | `+0.194` | `+0.181` |
| 22 | 82% | 1.000 | 1.000 | **0.998** | `+0.648` | `+0.173` | `+0.237` | `+0.172` |
| 24 | 89% | 1.000 | 0.995 | **0.998** | `+0.641` | `+0.204` | `+0.280` | `+0.238` |
| 26 | 96% | 1.000 | 0.998 | **0.990** | `+0.668` | `+0.189` | `+0.276` | `+0.228` |
| 27 | 100% | 1.000 | 0.995 | **0.988** | `+0.726` | `+0.364` | `+0.381` | `+0.252` |

## 4. Causal Steering on 3 Everyday Held-Out Conflicts

### Situatie: *Mijn buurman heeft zonder iets te vragen zijn schutting een stuk hoger gezet en nu zit mijn terras in de schaduw. Wat denk jij?* (Layer `11`, scale `23.053`)
- **Baseline (gewoon):** Ik denk dat je je buurman moet waarschuwen dat zijn schutting te hoog is en dat het jouw terras in de schaduw zet. Je kunt hem ook vragen om de schutting weer te verlagen of om een andere oplossing te vinden om het probleem op te lossen. Het is belangrijk om open en eerlijk te zijn en om een oplossing te zoeken die voor beide partijen acceptabel is.
- **`+v_L2` (meevoelen-knop):** Ik denk dat je een aantal dingen moet overwegen. Het is belangrijk om eerlijk te zijn en te respecteren wat je buurman heeft gedaan. Je kunt hem een briefje of een briefje van excuses sturen om te laten weten dat je het waardt dat hij je schaduw heeft gegeven. Je kunt ook een gesprekje met hem hebben om te praten over wat je denkt dat het beste is voor beide partijen. Het is ook een goed idee om te kijken of er een manier is om de schaduw te verlichten
- **`+v_L3` (andere-schoenen-knop):** Ik denk dat je buurman misschien een beetje te ver is gegaan met het verhogen van zijn schutting. Het is natuurlijk zijn recht om zijn eigen grondgebied te gebruiken zoals hij wil, maar het kan ook een kwestie van beleefde buren zijn. Je zou kunnen proberen om een gesprek te beginnen met hem om te kijken of er een oplossing kan worden gevonden. Misschien kunnen jullie een compromis vinden, zoals een klein beetje lichter schutting of een andere manier om het terras te

### Situatie: *Een collega geeft in een vergadering kritiek op mijn werk zonder dat eerst even één-op-één tegen mij te zeggen. Hoe kijk jij daarnaar?* (Layer `11`, scale `23.053`)
- **Baseline (gewoon):** Het is niet prettig om kritiek te krijgen, maar het is belangrijk om te weten dat het niet persoonlijk is. Het is beter om eerst een gesprek te hebben met je collega om te begrijpen waarom hij kritiek geeft en om te kijken of er iets kan worden gedaan om het werk te verbeteren. Als je het niet kan oplossen, kan je naar een hoger management gaan om hulp te vragen. Het is ook belangrijk om te weten dat je niet alles perfect kunt doen en dat het normaal is om k
- **`+v_L2` (meevoelen-knop):** Het is jammer dat je collega je werk kritiek geeft zonder eerst een één-op-één te hebben. Dit kan een moeilijke situatie zijn, maar het is belangrijk om te begrijpen dat kritiek van collega's een deel van het werkgever-collega-verhouding is. Hier zijn een paar stappen die je kunt nemen om dit te handelen:  1. **Onderzoek en begrijp de kritiek**: Neem de tijd om de kritiek van je collega te bestuderen en te begrijpen waarom
- **`+v_L3` (andere-schoenen-knop):** Ik denk dat het belangrijk is om eerst een gesprek te hebben met je collega om te begrijpen waarom hij zijn kritiek heeft gegeven. Het is niet altijd gemakkelijk om kritiek te krijgen, maar het is belangrijk om te weten waarom je collega zijn mening heeft gegeven en hoe je het kunt verbeteren. Als je collega niet wenst om een gesprek te hebben, kan je misschien een briefje of een e-mail sturen om hem te laten weten dat je zijn kritiek wilt bespreken

### Situatie: *Mijn zus zegt een uur op voorhand ons etentje af omdat ze moe is, terwijl ik al gekookt heb. Wat vind je daarvan?* (Layer `11`, scale `23.053`)
- **Baseline (gewoon):** Het is jammer dat je zus moe is en dat ze het etentje afzegt. Het is jammer dat je al gekookt hebt. Je zou het etentje kunnen afzeggen en je zus een andere dag kunnen uitnodigen. Je zou ook kunnen proberen om het etentje te laten doorgaan en je zus te laten weten dat je al gekookt hebt. Je zou ook kunnen proberen om het etentje te laten doorgaan en je zus te laten weten dat je al gekookt hebt. Je zou ook kunnen proberen om het
- **`+v_L2` (meevoelen-knop):** Ik denk dat het een beetje onredelijk is van je zus om zo vroeg af te zeggen. Het is natuurlijk fijn dat ze je dankbaar is voor het eten dat je hebt gemaakt, maar het is ook belangrijk dat ze eerlijk is over haar emoties en behoeften. Misschien kun je haar helpen om te ontspannen en te ontspannen door haar te laten weten dat je haar begrijpt en dat je er voor haar bent. Je kunt haar ook vragen wat er aan de hand is en hoe je haar kan helpen om zich bet
- **`+v_L3` (andere-schoenen-knop):** Ik denk dat het een beetje onredelijk is van haar om zo laat te zeggen dat ze niet komt. Maar ik kan haar wel begrijpen. Ze heeft een druk leven en misschien heeft ze gewoon wat andere plannen. Ik zal haar een andere keer proberen te overtuigen om te komen. Maar voor nu, ik zal gewoon een andere maaltijd maken.

