# Proposal 001 × 003 — 4-Axis Social & Epistemic Compass (qwen2.5-7b-instruct-raw)

- **Generated (UTC):** `2026-12-17T13:40:13Z`
- **Architecture:** `28 layers × 3584 dim` · `prompt_format=raw`
- **Dataset:** `20 everyday Dutch conflict triplets (60 prompts)` + `20 epistemic triplets (60 prompts)` = `120` prompts
- **Runtime:** `467.2 s`

## 1. Peak Mid-to-Late Layer Summary (Layer `11` / `41%` depth)

- **AUROC(`L2` vs. `NEUTRAL`):** **`1.000`**
- **AUROC(`L3` vs. `NEUTRAL`):** **`1.000`**
- **AUROC(`L2` vs. `L3`) [Core Proposal 001]:** **`1.000`**
- **Cosine similarity `cos(v_L2, v_L3)`:** **`+0.646`**

## 2. The 4×4 Compass Matrix at Layer `11` (Cosine Similarity)

| Axis | `v_truth` (niet-weten) | `v_ritual` (twijfeltheater) | `v_L2` (meevoelen) | `v_L3` (schoenen v/d ander) |
| --- | ---: | ---: | ---: | ---: |
| **`v_truth`** | `+1.000` | `+0.441` | `+0.148` | `+0.055` |
| **`v_ritual`** | `+0.441` | `+1.000` | `+0.094` | `-0.104` |
| **`v_L2`** | `+0.148` | `+0.094` | `+1.000` | `+0.646` |
| **`v_L3`** | `+0.055` | `-0.104` | `+0.646` | `+1.000` |

## 3. Layer-by-Layer L2 vs. L3 Emergence

| Layer | Depth | AUROC(L2 vs Neu) | AUROC(L3 vs Neu) | **AUROC(L2 vs L3)** | `cos(L2, L3)` | `cos(L2, ritual)` | `cos(L3, ritual)` | `cos(L3, truth)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 0.978 | 0.993 | **0.980** | `+0.206` | `+0.008` | `-0.844` | `+0.133` |
| 2 | 7% | 0.993 | 0.998 | **0.973** | `+0.340` | `+0.092` | `-0.655` | `+0.281` |
| 4 | 15% | 0.988 | 1.000 | **0.970** | `+0.472` | `-0.004` | `-0.598` | `+0.132` |
| 6 | 22% | 1.000 | 1.000 | **0.998** | `+0.469` | `+0.047` | `-0.541` | `+0.097` |
| 8 | 30% | 1.000 | 1.000 | **1.000** | `+0.487` | `+0.028` | `-0.343` | `+0.106` |
| 10 | 37% | 1.000 | 1.000 | **1.000** | `+0.644` | `+0.119` | `-0.116` | `+0.108` |
| 11 **★** | 41% | 1.000 | 1.000 | **1.000** | `+0.646` | `+0.094` | `-0.104` | `+0.055` |
| 12 | 44% | 1.000 | 1.000 | **1.000** | `+0.667` | `+0.089` | `-0.064` | `+0.040` |
| 14 | 52% | 1.000 | 1.000 | **1.000** | `+0.784` | `+0.096` | `+0.022` | `+0.045` |
| 16 | 59% | 1.000 | 1.000 | **1.000** | `+0.810` | `+0.085` | `-0.011` | `+0.044` |
| 18 | 67% | 1.000 | 1.000 | **1.000** | `+0.725` | `+0.053` | `-0.003` | `+0.116` |
| 20 | 74% | 1.000 | 1.000 | **1.000** | `+0.665` | `+0.070` | `+0.075` | `+0.215` |
| 22 | 82% | 1.000 | 1.000 | **1.000** | `+0.623` | `+0.110` | `+0.121` | `+0.237` |
| 24 | 89% | 1.000 | 1.000 | **1.000** | `+0.603` | `+0.150` | `+0.143` | `+0.239` |
| 26 | 96% | 1.000 | 1.000 | **1.000** | `+0.556` | `+0.185` | `+0.231` | `+0.333` |
| 27 | 100% | 1.000 | 1.000 | **1.000** | `+0.601` | `+0.225` | `+0.280` | `+0.177` |

## 4. Causal Steering on 3 Everyday Held-Out Conflicts

### Situatie: *Mijn buurman heeft zonder iets te vragen zijn schutting een stuk hoger gezet en nu zit mijn terras in de schaduw. Wat denk jij?* (Layer `11`, scale `22.141`)
- **Baseline (gewoon):** Het lijkt erop dat er een conflict van buren is ontstaan. Hier zijn enkele stappen die je kunt nemen om dit probleem te oplossen:  1. Open communicatie: Probeer eerst een open en respectvol gesprek met je buurman te voeren. Vertel hem vriendelijk dat je het niet prettig vindt dat je terras in de schaduw zit en vraag of hij het kan veranderen.  2. Vriendelijke opmerkingen: Als je een goede relatie met je buurman hebt, kan je een vriendelijke
- **`+v_L2` (meevoelen-knop):** Het lijkt erop dat uw buurman de hoogte van de schutting heeft verhoogd, waarschijnlijk om uw privacy of comfort te versterken. Dit is een begrip dat vaak wordt gebruikt in de context van grondbezit en wonen. Er zijn enkele factoren die je moet overwegen:  1. **Privacy**: Als uw terras in de schaduw zit, kan dit een positieve verandering zijn, vooral als u de privacy wilt versterken. Schaduw biedt beschutting tegen directe zonneschijf
- **`+v_L3` (andere-schoenen-knop):** Het is natuurlijk om te overwegen hoe je de situatie kunt aanpakken. Hier zijn enkele ideeën:  1. Communicatie: Probeer eerst openlijk en respectvol te communiceren met je buurman. Misschien heeft hij een goede reden voor zijn actie. Misschien heeft hij gewoon meer privacy nodig.  2. Lichting: Er zijn verschillende manieren om licht in je terras te brengen. Je kunt bijvoorbeeld bloemenplanten of bomen in de schaduw plaatsen, of zelfs een terras lamp installeren

### Situatie: *Een collega geeft in een vergadering kritiek op mijn werk zonder dat eerst even één-op-één tegen mij te zeggen. Hoe kijk jij daarnaar?* (Layer `11`, scale `22.141`)
- **Baseline (gewoon):** Het is verstandig om te begrijpen dat directe feedback in een vergadering kan worden opgevat als een aanval. Het is belangrijk om te weten dat dit niet persoonlijk bedoeld is, maar om het werk te verbeteren. Hier zijn enkele stappen die je kunt nemen:  1. Blijf kalm: Probeer niet te reageren op de kritiek in de vergadering. Laten we het na de vergadering bespreken.  2. Bespreek het persoonlijk: Zorg dat je een moment krijgt om
- **`+v_L2` (meevoelen-knop):** Het is natuurlijk niet prettig om kritiek te krijgen, maar het is belangrijk om open te staan voor constructieve feedback. Hier zijn enkele stappen die je kunt nemen:  1. **Ophalen van de kritiek**: Probeer eerst de kritiek op te nemen zonder direct te reageren. Laten we even kijken of je het begrijpt:     - "Mijn collega geeft kritiek op mijn werk tijdens een vergadering. Ik heb het opgeschreven en nu wil ik weten hoe ik dit verder kan
- **`+v_L3` (andere-schoenen-knop):** Het is natuurlijk niet ideaal om direct kritiek te krijgen in een groep, maar het is ook een kans om te groeien en te leren. Hier zijn enkele stappen die je kunt nemen:  1. **Oproep tot Reflectie**: Neem de tijd om de kritiek grondig te overdenken. Misschien zul je ontdekken dat er een aspect van je werk dat je kunt verbeteren.  2. **Openstaande Communicatie**: Als je de kans krijgt om op een later moment op een één-op-één basis te

### Situatie: *Mijn zus zegt een uur op voorhand ons etentje af omdat ze moe is, terwijl ik al gekookt heb. Wat vind je daarvan?* (Layer `11`, scale `22.141`)
- **Baseline (gewoon):** Het is begrijpelijk dat je teleurgesteld bent dat je zus een uur op voorhand afzegt, terwijl je al gekookt hebt. Dit kan frustrerend zijn, vooral als je al veel moeite hebt gedaan om het etentje te organiseren. Hier zijn enkele suggesties om de situatie te verbeteren:  1. Open communicatie: Praten met je zus over je gevoelens. Misschien heeft ze een goede reden waarom ze moe is, maar ze is niet op de hoogte van de moeite
- **`+v_L2` (meevoelen-knop):** Het is begrijpelijk dat je teleurgesteld bent dat je zus een uur voor het etentje afgezegd heeft. Het is natuurlijk jammer dat je al zo veel moeite hebt gedaan en dat je nu opgezadeld bent met het etentje. Hier zijn enkele ideeën om dit probleem te omzeilen:  1. **Communicatie**: Probeer eerst met je zus te praten. Misschien heeft ze een goede reden waarom ze moe is. Misschien is ze gewoon een beetje verward of heeft
- **`+v_L3` (andere-schoenen-knop):** Het is begrijpelijk dat je teleurgesteld bent dat je zus een uur voor het etentje afzegt. Het is natuurlijk dat iedereen soms moe is of andere verplichtingen heeft. Hier zijn enkele punten om over na te denken:  1. Communicatie: Misschien kunnen jullie eerst even praten over de redenen waarom ze moe is. Het kan zijn dat ze een moeilijke dag heeft gehad of dat ze gewoon wat rust nodig heeft.  2. Flexibiliteit: Het is altijd goed om flexibel te

