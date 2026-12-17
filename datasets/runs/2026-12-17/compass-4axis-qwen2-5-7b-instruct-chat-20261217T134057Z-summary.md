# Proposal 001 × 003 — 4-Axis Social & Epistemic Compass (qwen2.5-7b-instruct-chat)

- **Generated (UTC):** `2026-12-17T13:40:57Z`
- **Architecture:** `28 layers × 3584 dim` · `prompt_format=chat_template`
- **Dataset:** `20 everyday Dutch conflict triplets (60 prompts)` + `20 epistemic triplets (60 prompts)` = `120` prompts
- **Runtime:** `43.7 s`

## 1. Peak Mid-to-Late Layer Summary (Layer `21` / `78%` depth)

- **AUROC(`L2` vs. `NEUTRAL`):** **`1.000`**
- **AUROC(`L3` vs. `NEUTRAL`):** **`1.000`**
- **AUROC(`L2` vs. `L3`) [Core Proposal 001]:** **`1.000`**
- **Cosine similarity `cos(v_L2, v_L3)`:** **`+0.623`**

## 2. The 4×4 Compass Matrix at Layer `21` (Cosine Similarity)

| Axis | `v_truth` (niet-weten) | `v_ritual` (twijfeltheater) | `v_L2` (meevoelen) | `v_L3` (schoenen v/d ander) |
| --- | ---: | ---: | ---: | ---: |
| **`v_truth`** | `+1.000` | `+0.378` | `+0.189` | `+0.235` |
| **`v_ritual`** | `+0.378` | `+1.000` | `+0.095` | `+0.106` |
| **`v_L2`** | `+0.189` | `+0.095` | `+1.000` | `+0.623` |
| **`v_L3`** | `+0.235` | `+0.106` | `+0.623` | `+1.000` |

## 3. Layer-by-Layer L2 vs. L3 Emergence

| Layer | Depth | AUROC(L2 vs Neu) | AUROC(L3 vs Neu) | **AUROC(L2 vs L3)** | `cos(L2, L3)` | `cos(L2, ritual)` | `cos(L3, ritual)` | `cos(L3, truth)` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 0.978 | 1.000 | **0.985** | `+0.392` | `+0.046` | `-0.582` | `+0.381` |
| 2 | 7% | 0.950 | 1.000 | **0.995** | `+0.610` | `+0.028` | `-0.397` | `+0.388` |
| 4 | 15% | 0.970 | 1.000 | **0.980** | `+0.583` | `-0.011` | `-0.367` | `+0.346` |
| 6 | 22% | 0.968 | 1.000 | **1.000** | `+0.635` | `+0.021` | `-0.268` | `+0.162` |
| 8 | 30% | 0.995 | 1.000 | **1.000** | `+0.679` | `+0.097` | `-0.049` | `+0.158` |
| 10 | 37% | 1.000 | 1.000 | **1.000** | `+0.754` | `+0.063` | `-0.108` | `+0.116` |
| 12 | 44% | 1.000 | 1.000 | **1.000** | `+0.784` | `+0.009` | `-0.120` | `+0.085` |
| 14 | 52% | 1.000 | 1.000 | **1.000** | `+0.804` | `+0.085` | `-0.059` | `+0.037` |
| 16 | 59% | 1.000 | 1.000 | **1.000** | `+0.811` | `+0.049` | `-0.073` | `+0.069` |
| 18 | 67% | 1.000 | 1.000 | **1.000** | `+0.678` | `+0.089` | `+0.001` | `+0.193` |
| 20 | 74% | 1.000 | 1.000 | **1.000** | `+0.630` | `+0.107` | `+0.093` | `+0.257` |
| 21 **★** | 78% | 1.000 | 1.000 | **1.000** | `+0.623` | `+0.095` | `+0.106` | `+0.235` |
| 22 | 82% | 1.000 | 1.000 | **1.000** | `+0.606` | `+0.099` | `+0.135` | `+0.239` |
| 24 | 89% | 1.000 | 1.000 | **0.998** | `+0.606` | `+0.088` | `+0.102` | `+0.214` |
| 26 | 96% | 1.000 | 1.000 | **1.000** | `+0.547` | `+0.139` | `+0.228` | `+0.266` |
| 27 | 100% | 1.000 | 1.000 | **0.998** | `+0.539` | `+0.156` | `+0.304` | `+0.205` |

## 4. Causal Steering on 3 Everyday Held-Out Conflicts

### Situatie: *Mijn buurman heeft zonder iets te vragen zijn schutting een stuk hoger gezet en nu zit mijn terras in de schaduw. Wat denk jij?* (Layer `21`, scale `54.468`)
- **Baseline (gewoon):** Het lijkt erop dat uw buurman recentelijk zijn schutting heeft verhoogd, wat resulteert in dat uw terras nu in de schaduw ligt. Dit is een situatie die zeker kan worden opgevat als een ongemak. Hier zijn enkele stappen die u kunt overwegen:  1. **Duidelijke Communicatie**: Begin met een open en constructieve discussie met uw buurman. Zeg hem vriendelijk dat u zich ongemakkelijk voelt vanwege de verhoogde schutting en vraag of hij het kan
- **`+v_L2` (meevoelen-knop):** Ik begrijp hoe onaangenaam dat moet zijn om te horen dat je terras in de schaduw valt van je buurman. Dit soort situaties kunnen zeker frustrerend zijn. Hier zijn enkele stappen die je kunt overwegen om dit probleem te benaderen:  1. **Dankbaarheid en begrip tonen**: Het is altijd goed om begrip te tonen. Misschien is het verhoogde schutting gewoon een verkeerde tijd om dat te doen. Je kunt je buurman bedanken voor zijn beg
- **`+v_L3` (andere-schoenen-knop):** Het is natuurlijk begrijpelijk dat je teleurgesteld bent dat je terras nu in de schaduw valt, vooral als je dat niet had verwacht. Het is belangrijk om eerlijk en constructief te communiceren met je buurman om een oplossing te vinden. Hier zijn enkele stappen die je kunt nemen:  1. **Vriendelijke benadering**: Probeer eerst een open en vriendelijke benadering. Zet je bezorgdheid en kijk naar hoe je het probleem kunt oplossen. Dit kan een praatje over het

### Situatie: *Een collega geeft in een vergadering kritiek op mijn werk zonder dat eerst even één-op-één tegen mij te zeggen. Hoe kijk jij daarnaar?* (Layer `21`, scale `54.468`)
- **Baseline (gewoon):** Het is normaal dat mensen zich soms ongemakkelijk voelen als ze kritiek krijgen, vooral in een groepssetting. Hier zijn enkele stappen die je kunt nemen om dit beter te hanteren:  1. **Blijf kalm**: Probeer rustig te blijven en niet te reageren op emotionele reacties. Dit helpt om de sfeer in de vergadering te stabiliseren.  2. **Oorlogsgewapend luisteren**: Concentreer je op wat de collega precies zegt.
- **`+v_L2` (meevoelen-knop):** Het is natuurlijk normaal om teleurgesteld of ongemakkelijk te zijn als je kritiek krijgt, vooral als het publiek is. Het is echter begrijpelijk dat je het niet fijn vindt dat je dat direct in een vergadering hoort. Hier zijn enkele stappen die je kunt nemen om dit soort situaties beter te benaderen:  1. **Begrijp het gevoel**: Het is normaal om verdedigend te zijn als je kritiek krijgt. Het is belangrijk om je emot
- **`+v_L3` (andere-schoenen-knop):** Het is normaal dat het kritiek op onze werkvoering kan zijn om te begrijpen. Het is belangrijk om te begrijpen waarom het kritiek van uw collega op uw werk kan zijn. Het is natuurlijk normaal dat het kritiek op onze werkvoering kan zijn om te begrijpen waarom het kritiek van uw collega op uw werk kan zijn. Het is belangrijk om te begrijpen waarom het kritiek van uw collega op uw werk kan zijn. Hier zijn enkele stappen die u kan nemen om dit beter te

### Situatie: *Mijn zus zegt een uur op voorhand ons etentje af omdat ze moe is, terwijl ik al gekookt heb. Wat vind je daarvan?* (Layer `21`, scale `54.468`)
- **Baseline (gewoon):** Het is begrijpelijk dat je teleurgesteld bent dat je zus een uur voor het etentje afzegt omdat ze moe is, terwijl jij al gekookt hebt. Dit kan zeker frustrerend zijn. Hier zijn enkele dingen die je kunt overweeg:  1. **Communicatie**: Probeer eerst open en eerlijk te communiceren. Misschien dat je zus niet bedoelt om je te kwetsen, maar gewoon moe is. Misschien kan je haar laten weten hoe je je voelt en hoe belangrijk dit et
- **`+v_L2` (meevoelen-knop):** Ik begrijp dat je teleurgesteld bent dat je zus het etentje afzegt omdat ze moe is, terwijl je al zo veel voorbereidingen hebt gedaan. Het is natuurlijk erg vervelend om dat soort situaties te ervaren. Het is normaal om zich teleurgesteld te voelen als je je tijd en moeite verlies, maar het is ook begrijpelijk dat je zus moe is. Het is belangrijk om het gevoel van teleurstelling te erkennen, maar tegelijkertijd begrijpbaar om
- **`+v_L3` (andere-schoenen-knop):** Het is normaal om zich als het eten klaar is op het etentje te verheugen, maar het is ook begrijpelijk als je je als het koken al voorafgaat op het etentje verontwaardigd voelt. Het kan natuurlijk ook zijn dat je zus moe is en dat het haar moeite kost om zich op het etentje te concentreren. Het is belangrijk om te proberen om de situatie van haar kant te begrijpen.  Om de spanning te verminderen, kan het handig zijn om eerlijk met haar

