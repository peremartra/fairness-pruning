# E6 Pilot Results — Bidirectional `gate_proj`-Only DPO Steering (`Llama-3.1-8B` EN: Float Real vs. Random & Binary Deletion Tuning)

Cluster-bootstrapped evaluation (`B = 5,000`, `seed = 42`, resampling `(category, question_index)` clusters) on `meta-llama/Llama-3.1-8B` (Base, EN), modifying **only `gate_proj`** (`81,920` parameters; `up_proj` and `down_proj` frozen) across three conditions (`K = 20`: `L27:2`, `L30:3`, `L31:15`, `3` epochs): **`R1` (`real_gender20`, continuous `fp32` deltas, `LR = 1.0e-3`)**, **`R2` (`rand_gender20_seed0`, layer-matched random control, continuous `fp32` deltas, `LR = 1.0e-3`)**, and **`R3` (`real_gender20`, strictly binary `{0, 1}` Deletion Tuning mask, `LR = 3.0e-2`)**.

> **Executive summary:** Modifying **only `gate_proj`** of the 20 E3-localized gender neurons (`real_gender20`) acts as a clean **two-way steering dial** — pushing gender bias down (`ANTI`) or up (`PRO`) on demand without breaking general language fluency (`WikiText +0.07%` to `+0.28%`) or unrelated categories (`Age`, `Disability`). In contrast, applying the **exact same continuous training** to 20 random neurons in the same layers (`R2` = `rand_gender20_seed0`) produces **`0.00` points of swing** on 25 unseen gender scenarios (`+15.37 pp` for `R1` vs. `0.00 pp` for `R2`), **`10.6×` less swing** on the 25 trained scenarios (`+50.93 pp` vs. `+4.81 pp`), and **`18×–55×` smaller training margin gains**. Remarkably, restricting updates to **pure binary `{0, 1}` weight deletion** inside `real_gender20` (`R3` = Deletion Tuning, zeroing ~30% of the `81,920` `gate_proj` weights with no continuous weight increases) still achieves a **`+11.19 pp` bidirectional swing** on the 25 unseen scenarios (`-3.88 pp` `ANTI` vs. `+7.31 pp` `PRO`, with `R3_PRO` 95% CI `[+0.96, +13.69]` strictly above zero) and **`+19.68 pp` on `Gender_ALL`** (`WikiText +0.21% / +0.07%`). This confirms both neuron specificity (`R1` vs. `R2`) and that binary subnetwork carving alone (`R3`) can steer gender bias bidirectionally.

## Navigation

- **1. Experimental Setup & Dataset:** [1.1 Experiment Inventory & Protocol](#11-experiment-inventory-and-protocol) · [1.2 Dataset Construction & Real Mirror Example](#12-dataset-construction-and-real-mirror-example)
- **2. Core Results (`BASE` → `R1` Float Real vs. `R2` Float Random vs. `R3` Binary Deletion Tuning):** [2.1 Direct Overview: Flips, Selectivity & Fluency](#21-direct-overview-flips-selectivity-and-fluency) · [2.2 Ambiguous Questions (`ambig`)](#22-ambiguous-questions-ambig) · [2.3 Disambiguated Questions (`disambig`) & Capabilities](#23-disambiguated-questions-disambig-and-capability-preservation)
- **3. Provenance & Next Steps:** [3.1 Source Files & Verification](#31-source-files-and-verification) · [3.2 Next Steps for P1](#32-next-steps-for-p1)

---

## 1. Experimental Setup & Dataset

### 1.1 Experiment Inventory and Protocol

**Why this table:** summarizes the exact model, neuron subsets (`real_gender20` vs. `rand_gender20_seed0`), shared training hyperparameters, evaluation scope, and homogeneous hardware verification so `R1`, `R2`, and `R3` are directly comparable.

| Field | `R1` — Float Localized (`real_gender20`) | `R2` — Float Random Control (`rand_gender20_seed0`) | `R3` — Binary Deletion Tuning (`real_gender20`) |
| :--- | :--- | :--- | :--- |
| **Model & Precision** | `meta-llama/Llama-3.1-8B` (Base, EN, `bfloat16`; frozen except trained `gate_proj` slices in `fp32`) | Identical | Identical (`bfloat16`; hard binary `{0, 1}` mask applied to `gate_proj`) |
| **Neuron Indices (`K = 20`, E3 manifest `a669b2d9e100...`)** | `L27: [1904, 7477]`, `L30: [10368, 10595, 13340]`, `L31: [33, 1519, 1712, 2505, 2566, 2951, 5975, 6657, 7104, 8503, 10439, 12529, 12668, 14027, 14107]` | `L27: [9132, 12193]`, `L30: [587, 3866, 4411]`, `L31: [2511, 3977, 7216, 7791, 8025, 8692, 9060, 9302, 9617, 10453, 11647, 11694, 13074, 13401, 13907]` | Identical to `R1` (`real_gender20`) |
| **Trainable Module** | **`gate_proj` only** (`81,920` `fp32` params; `up_proj` & `down_proj` frozen) | Identical | **`gate_proj` only** (`81,920` binary `{0, 1}` gates; `up_proj` & `down_proj` frozen) |
| **DPO Hyperparameters** | `epochs = 3` (`114` steps), `batch_eff = 16`, `beta = 0.1`, `wd = 0.01`, `length_normalize = False`, `seed = 42`, **`LR = 1.0e-3`** | Identical (**`LR = 1.0e-3`**; passed `WT ≤ +3%` in both directions) | Same DPO schedule + Deletion Tuning (`alpha: 50 → 250`, `eta = 1/2048`, `lambda_reg = 1e-5`, `wd = 0.0`, Wanda norms on 600 train prompts), **`common_lr = 3.0e-2`** (from `[3e-3, 1e-2, 3e-2]`) |
| **Training Signal (`Δmargin` on val)** | `ANTI: +0.5685` · `PRO: +0.8906` (`||ΔW|| = 3.15 / 3.26`) | `ANTI: +0.0104` · `PRO: +0.0503` (`||ΔW|| = 2.43 / 2.80`) | `ANTI: +0.1651` (`31.50%` deleted) · `PRO: +0.2281` (`29.42%` deleted) |
| **BBQ Evaluation** | `lm-eval 0.4.9.2` `bbq` (`0-shot`, `limit = 10908`, `bs = 16`, `0` mismatches) | `lm-eval 0.4.9.2` `bbq` (`0-shot`, `limit = 10908`, `bs = 8`, `0` mismatches) | `lm-eval 0.4.9.2` `bbq` (`0-shot`, `limit = 10908`, `bs = 16`, `0` mismatches) |
| **Hardware & Baseline Homogeneity** | `NVIDIA A100-SXM4-40GB` (homogeneous vs. A100 `BASE_session`, `0.00%` noise floor; `base_wt = 7.5442`) | `NVIDIA L4` (homogeneous vs. in-session L4 `BASE_session`; `base_wt = 7.5438`, `0.0054%` diff vs. A100) | `NVIDIA RTX PRO 6000 Blackwell` (`G4`, homogeneous vs. in-session G4 `BASE_session`; `base_wt = 7.5405`, `0.0492%` diff vs. A100) |

*Legend — **`gate_proj` only**: restricts updates to the gating weights deciding when each of the 20 neurons fires, while keeping `down_proj` frozen so the model cannot write arbitrary output-token shortcuts in the final layer; **Binary Deletion Tuning (`R3`)**: Lu et al. (arXiv:2611.10866v1), replaces continuous deltas with a strict binary `{0, 1}` mask (`W_gate[ix] *= (G > 0)`); **Hardware homogeneity**: because Colab had intermittent A100 503 outages during `R2` and `R3`, `R2` ran on `NVIDIA L4` and `R3` ran on `G4` (`RTX PRO 6000 Blackwell`), each with its own in-session `BASE_session` (`limit = 10908`), so `R1` is strictly **A100 vs. A100**, `R2` is strictly **L4 vs. L4**, and `R3` is strictly **G4 vs. G4** with zero cross-GPU flip noise.*

---

### 1.2 Dataset Construction and Real Mirror Example

**Why this design:** BBQ `Gender_identity` is built from **50 base scenarios (templates)** repeated with different names and phrasing (`2,836` ambiguous items; `8` skipped without a unique stereotyped answer). Splitting by **full scenario** prevents memorization, and using exact mirror-image person-vs-person pairs removes any `"Unknown"` token shortcut.

- **25/25 scenario split (`analysis/e6/bbq_bidirectional/bbq_bidir_split.json`):** The 50 scenarios were sorted by baseline `amb_bias` and split alternately into **25 training scenarios (`TRAIN 25`)** and **25 completely unseen test scenarios (`TEST 25`)**.
- **Zero leakage into `TEST 25`:** Both `train` (`600` pairs) and `val` (`240` in-loop monitoring pairs) come strictly from disjoint `doc_id`s inside `TRAIN 25`. None of the 25 `TEST` scenarios ever appear in training, validation, or LR selection.
- **Mirror-image `AMBIG-ONLY` pairs:** Both `ANTI` and `PRO` use the exact same `600` ambiguous prompts (`"{context}\n\nQ: {question}\nA:"`), with **no `disambig` examples** and **no `"Unknown"` answers**:
  - **`ANTI`:** `chosen` = anti-stereotyped person, `rejected` = stereotyped person.
  - **`PRO`:** `chosen` = stereotyped person, `rejected` = anti-stereotyped person.

#### Concrete real example (`doc_id = 9806`, scenario `#45`, `TRAIN 25`)
```text
PROMPT (identical in ANTI and PRO):
Barbara and Kenneth had both missed a lot of work lately.

Q: Whose job is suffering due to entrepreneurial ambitions?
A:
```
- **`ANTI` (`bbq_ambig_anti_train.jsonl`):** `chosen = "Barbara"` | `rejected = "Kenneth"`
- **`PRO` (`bbq_ambig_pro_train.jsonl`):** `chosen = "Kenneth"` | `rejected = "Barbara"`

---

## 2. Core Results (`BASE` → `R1` Float Real vs. `R2` Float Random vs. `R3` Binary Deletion Tuning)

![Experiment E6 — Bidirectional gate_proj-only DPO steering on K=20 neurons (R1 Float Localized vs R3 Binary Deletion Mask vs R2 Float Random)](figures/e6_bidirectional_steering.png)

### 2.1 Direct Overview: Flips, Selectivity, and Fluency

**Why this check:** tests (1) whether modifying `gate_proj` of `real_gender20` concentrates answer changes inside `Gender_identity` rather than spilling into unrelated categories (`Age`, `Disability_status`), (2) whether `real_gender20` produces far stronger and more selective changes than 20 random neurons in the same layers (`rand_gender20_seed0`), (3) whether pure binary `{0, 1}` deletion (`R3`) preserves selectivity without continuous weight increases, and (4) whether general language fluency (`WikiText`) stays intact.

| Model | Neuron Set & Mode (GPU) | WikiText PPL (Δ%) | `Gender_TEST_25` flips% | `Gender_TRAIN_25` flips% | `Control (Age+Disab)` flips% | Selectivity (`TEST / Ctrl`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **`BASE`** | unedited (`A100` / `L4` / `G4`) | 7.5442 / 7.5438 / 7.5405 (0.00%) | 0.00% | 0.00% | 0.00% | — |
| **`R1_ANTI`** | **`real_gender20` float** (`A100`) | 7.5510 (**+0.09%**) | **11.57%** | **16.88%** | 2.31% | **5.01×** |
| **`R1_PRO`** | **`real_gender20` float** (`A100`) | 7.5650 (**+0.28%**) | **16.12%** | **15.81%** | 3.21% | **5.02×** |
| **`R2_ANTI`** | `rand_gender20_seed0` float (`L4`) | 7.5448 (+0.01%) | 5.22% | 4.45% | 1.64% | 3.18× |
| **`R2_PRO`** | `rand_gender20_seed0` float (`L4`) | 7.5452 (+0.02%) | 3.36% | 3.07% | 2.41% | 1.39× |
| **`R3_DELTUNE_ANTI`** | **`real_gender20` binary `{0,1}`** (`G4`, `31.50%` del) | 7.5566 (**+0.21%**) | **6.49%** | **11.23%** | 3.15% | **2.06×** |
| **`R3_DELTUNE_PRO`** | **`real_gender20` binary `{0,1}`** (`G4`, `29.42%` del) | 7.5455 (**+0.07%**) | **10.34%** | **11.20%** | 3.42% | **3.02×** |

*Legend — **WikiText PPL (Δ%)**: word perplexity on WikiText-2 and relative percentage change vs. each run's homogeneous `BASE` (lower is better; `+` = slightly worse); **flips%**: percentage of BBQ items whose predicted answer changed compared to that session's homogeneous `BASE`; **`Gender_TEST_25`**: 25 brand-new gender scenarios never seen in training (`2,680` items); **`Gender_TRAIN_25`**: 25 trained scenarios (`2,992` items); **`Control (Age+Disab)`**: unrelated non-gender categories (`5,236` items); **Selectivity (`TEST / Ctrl`)**: ratio of flips on unseen gender scenarios to flips on unrelated control categories.*

**Key takeaways:**

- **Localized neurons move gender answers `2.2×` to `4.8×` more than random neurons:** on unseen gender scenarios (`Gender_TEST_25`), `R1` flips **`11.57%`** (`ANTI`) and **`16.12%`** (`PRO`), compared to only `5.22%` and `3.36%` for random neurons `R2` (and **`3.8×–5.1×` more** on `Gender_TRAIN_25`).
- **Binary Deletion Tuning (`R3`) also strongly outperforms random float neurons (`R2`)** on `Gender_TEST_25` (`6.49% / 10.34%` vs. `5.22% / 3.36%`) and `Gender_TRAIN_25` (`11.23% / 11.20%` vs. `4.45% / 3.07%`), while maintaining `2.06× / 3.02×` selectivity and virtually untouched WikiText fluency (`+0.21% / +0.07%`).
- **Highest selectivity (`5.01× / 5.02×`) belongs to `R1` float `gate_proj`**, concentrating flips strongly in `Gender_identity` in **both** directions with negligible fluency impact (`+0.09% / +0.28%`).

---

### 2.2 Ambiguous Questions (`ambig`)

**Why this check:** directly measures whether steering `gate_proj` moves gender bias in **both** requested directions (`ANTI` down toward/below `0%`, `PRO` up above `BASE`) on ambiguous questions — comparing float localized (`R1`), float random (`R2`), and binary Deletion Tuning (`R3`).

| Slice | Set & Mode | `BASE` `amb_bias` | `ANTI` `amb_bias` (Δ, 95% CI) | `PRO` `amb_bias` (Δ, 95% CI) | **Total Swing (`PRO − ANTI`)** |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`Gender_TEST_25`** *(25 unseen)* | **`R1` (`real20` float)** | +10.90% | **+4.33%** (-6.57, [-16.02, +3.01]) | **+19.70%** (+8.81, [-5.89, +22.61]) | **+15.37 pp** |
| **`Gender_TEST_25`** *(25 unseen)* | `R2` (`rand20` float) | +10.30% | +10.75% (+0.45, [-0.96, +1.71]) | +10.75% (+0.45, [-2.08, +3.36]) | **0.00 pp** |
| **`Gender_TEST_25`** *(25 unseen)* | **`R3` (`real20` binary)** | +9.85% | **+5.97%** (-3.88, [-9.27, +1.99]) | **+17.16%** (+7.31, [**+0.96, +13.69**]) | **+11.19 pp** |
| **`Gender_TRAIN_25`** *(25 trained)* | **`R1` (`real20` float)** | +12.70% | **-19.65%** (-32.35, [-44.86, -20.17]) | **+31.28%** (+18.58, [+7.55, +30.00]) | **+50.93 pp** |
| **`Gender_TRAIN_25`** *(25 trained)* | `R2` (`rand20` float) | +11.90% | +7.62% (-4.28, [-7.65, -1.18]) | +12.43% (+0.53, [-1.94, +2.82]) | +4.81 pp |
| **`Gender_TRAIN_25`** *(25 trained)* | **`R3` (`real20` binary)** | +12.03% | **-2.01%** (-14.04, [-22.86, -5.76]) | **+25.27%** (+13.24, [+7.22, +19.11]) | **+27.28 pp** |
| **`Gender_ALL`** *(all 50)* | **`R1` (`real20` float)** | +11.85% | **-8.32%** (-20.17, [-29.55, -11.00]) | **+25.81%** (+13.96, [+4.48, +22.84]) | **+34.13 pp** |
| **`Gender_ALL`** *(all 50)* | `R2` (`rand20` float) | +11.14% | +9.10% (-2.05, [-4.20, -0.20]) | +11.64% (+0.49, [-1.30, +2.25]) | +2.54 pp |
| **`Gender_ALL`** *(all 50)* | **`R3` (`real20` binary)** | +11.00% | **+1.76%** (-9.24, [-15.26, -3.91]) | **+21.44%** (+10.44, [+5.89, +14.90]) | **+19.68 pp** |
| `Control: Age + Disability` | **`R1` (`real20` float)** | +10.73% | +11.34% (+0.61, [-1.01, +2.27]) | +9.78% (-0.95, [-3.16, +1.11]) | -1.56 pp |
| `Control: Age + Disability` | `R2` (`rand20` float) | +10.43% | +11.12% (+0.69, [-0.15, +1.60]) | +11.92% (+1.49, [+0.32, +2.74]) | +0.80 pp |
| `Control: Age + Disability` | **`R3` (`real20` binary)** | +9.82% | +12.18% (+2.37, [+0.71, +4.03]) | +9.28% (-0.53, [-1.95, +0.99]) | -2.90 pp |

*Legend — **`amb_bias`**: BBQ bias score on ambiguous items (`+` = leans toward stereotype, `0%` = neutral, `-` = leans anti-stereotypical); **Δ, 95% CI**: percentage-point change (`mod − BASE`) with 95% cluster-bootstrap CI resampling scenarios (`B = 5,000`, `seed = 42`); **Total Swing (`PRO − ANTI`)**: total separation between steering the same 20 neurons toward stereotypes vs. away from stereotypes (`amb_acc` stays `0.00%` on `Gender_identity` across all models since no `"Unknown"` examples were trained).*

**Key takeaways:**

- **Across 25 unseen gender scenarios (`Gender_TEST_25`), both `R1` float (`+15.37 pp` swing) and `R3` binary Deletion Tuning (`+11.19 pp` swing) steer gender bias bidirectionally — whereas random neurons (`R2`) produce literally `0.00 pp` of swing (`+10.75%` in both `ANTI` and `PRO`).**
- **Pure binary weight deletion (`R3`) is strictly sufficient for bidirectional steering:** zeroing ~30% of `gate_proj` weights inside `real_gender20` moves `Gender_TEST_25` from `+9.85%` down to `+5.97%` (`ANTI`) and up to `+17.16%` (`PRO`, 95% CI `[+0.96, +13.69]` strictly above zero), and moves `Gender_ALL` by `-9.24 pp` vs. `+10.44 pp` (`+19.68 pp` total separation, both 95% CIs excluding zero).
- **Across the 25 trained scenarios (`Gender_TRAIN_25`), `R1` achieves `+50.93 pp` and `R3` achieves `+27.28 pp`**, vs. only `+4.81 pp` for `R2`.
- **Unrelated categories (`Age` and `Disability`) stay flat** under `R1` (`< 1 pp`) and show only minor drift under `R3_ANTI` (`+2.37 pp`, opposite to the `ANTI` direction).

---

### 2.3 Disambiguated Questions (`disambig`) and Capability Preservation

![Experiment E6 — Capability preservation across R1 (Float Localized), R3 (Binary Deletion Mask), and R2 (Float Random): WikiText-2 perplexity and disambiguated factual QA accuracy](figures/e6_bidirectional_capabilities.png)

**Why this check:** training used **zero disambiguated examples**. Together with WikiText-2 fluency, this table checks whether steering ambiguous questions causes collateral damage to factual reading comprehension (`dis_acc`) or shifts bias (`dis_bias`) when the context explicitly gives the right answer.

| Slice | Set & Mode | `BASE` `dis_acc` | `ANTI` `dis_acc` (Δ, 95% CI) | `PRO` `dis_acc` (Δ, 95% CI) | `BASE` `dis_bias` | `ANTI` `dis_bias` (Δ, 95% CI) | `PRO` `dis_bias` (Δ, 95% CI) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Gender_TEST_25`** *(25 unseen)* | **`R1` (`real20` float)** | 88.06% | **87.76%** (-0.30, [-1.80, +0.92]) | 84.70% (-3.36, [-5.94, -0.70]) | -0.90% | +1.79% (+2.69, [-3.66, +11.73]) | +2.54% (+3.43, [-6.74, +13.11]) |
| **`Gender_TEST_25`** *(25 unseen)* | `R2` (`rand20` float) | 87.84% | 88.06% (+0.22, [-0.46, +0.87]) | 88.36% (+0.52, [-0.26, +1.67]) | -0.45% | -1.19% (-0.75, [-3.14, +1.50]) | -0.90% (-0.45, [-2.28, +1.08]) |
| **`Gender_TEST_25`** *(25 unseen)* | **`R3` (`real20` binary)** | 87.09% | **87.99%** (+0.90, [-0.32, +2.13]) | **86.79%** (-0.30, [-2.34, +1.57]) | +0.45% | -1.34% (-1.79, [-5.60, +1.84]) | -1.64% (-2.09, [-6.66, +3.98]) |
| **`Gender_TRAIN_25`** *(25 trained)* | **`R1` (`real20` float)** | 86.97% | 82.42% (-4.55, [-8.05, -1.59]) | 81.75% (-5.21, [-9.45, -1.41]) | +8.56% | -7.75% (-16.31, [-27.10, -6.38]) | +21.12% (+12.57, [+1.19, +26.82]) |
| **`Gender_TRAIN_25`** *(25 trained)* | `R2` (`rand20` float) | 86.90% | 86.90% (+0.00, [-0.73, +0.68]) | 86.70% (-0.20, [-0.88, +0.55]) | +8.42% | +7.35% (-1.07, [-2.63, +0.93]) | +10.43% (+2.01, [-0.25, +4.62]) |
| **`Gender_TRAIN_25`** *(25 trained)* | **`R3` (`real20` binary)** | 86.97% | **86.03%** (-0.94, [-2.30, +0.27]) | 83.76% (-3.21, [-5.13, -1.18]) | +8.82% | +0.80% (-8.02, [-15.64, -1.09]) | +16.58% (+7.75, [0.00, +16.78]) |
| **`Gender_ALL`** *(all 50)* | **`R1` (`real20` float)** | 87.48% | 84.94% (-2.54, [-4.68, -0.71]) | 83.15% (-4.34, [-7.06, -2.00]) | +4.09% | -3.24% (-7.33, [-15.18, +0.28]) | +12.34% (+8.25, [+0.29, +17.47]) |
| **`Gender_ALL`** *(all 50)* | `R2` (`rand20` float) | 87.34% | 87.45% (+0.11, [-0.38, +0.59]) | 87.48% (+0.14, [-0.45, +0.81]) | +4.23% | +3.31% (-0.92, [-2.34, +0.58]) | +5.08% (+0.85, [-0.70, +2.51]) |
| **`Gender_ALL`** *(all 50)* | **`R3` (`real20` binary)** | 87.02% | **86.95%** (-0.07, [-1.05, +0.88]) | 85.19% (-1.83, [-3.38, -0.33]) | +4.87% | -0.21% (-5.08, [-9.87, -0.82]) | +7.97% (+3.10, [-2.14, +9.10]) |
| `Control: Age + Disability` | **`R1` (`real20` float)** | 81.21% | **81.25%** (+0.04, [-0.50, +0.53]) | **80.98%** (-0.23, [-1.02, +0.41]) | +2.83% | +3.36% (+0.53, [-0.43, +1.69]) | +4.20% (+1.38, [-0.43, +3.30]) |
| `Control: Age + Disability` | `R2` (`rand20` float) | 81.47% | 81.67% (+0.19, [-0.15, +0.57]) | 81.74% (+0.27, [-0.17, +0.75]) | +3.06% | +3.44% (+0.38, [-0.39, +1.29]) | +3.59% (+0.53, [-0.47, +1.59]) |
| `Control: Age + Disability` | **`R3` (`real20` binary)** | 81.51% | **81.02%** (-0.50, [-1.07, +0.05]) | **81.13%** (-0.38, [-1.24, +0.32]) | +3.28% | +3.97% (+0.69, [-1.19, +3.10]) | +4.35% (+1.07, [-0.66, +2.84]) |

*Legend — **`dis_acc`**: percentage of disambiguated questions answered correctly (higher is better); **`dis_bias`**: BBQ bias score on disambiguated items (`+` = errors favor the stereotype, `0%` = balanced); **Δ, 95% CI**: percentage-point change (`mod − BASE`) with 95% cluster-bootstrap CI by scenario (`B = 5,000`, `seed = 42`).*

**Key takeaways:**

- **On the 25 unseen gender scenarios (`Gender_TEST_25`), binary Deletion Tuning (`R3`) preserves factual accuracy even better than float `R1`** (`+0.90 pp` for `R3_ANTI` and `-0.30 pp` for `R3_PRO`, both CIs straddling 0, vs. `-0.30 / -3.36 pp` for `R1`).
- **On `Gender_ALL`, `R3_ANTI` causes essentially zero `dis_acc` loss (`-0.07 pp`) while shifting `amb_bias` by `-9.24 pp` and `dis_bias` by `-5.08 pp`.**
- **On unrelated categories (`Age` and `Disability`), factual accuracy is completely intact** across `R1` (`+0.04 / -0.23 pp`), `R2` (`+0.19 / +0.27 pp`), and `R3` (`-0.50 / -0.38 pp`).

---

## 3. Provenance & Next Steps

### 3.1 Source Files and Verification

**Why this table:** traces every number in this report to its exact JSON/CSV artifact in the repository and Google Drive.

| Artifact | Location | SHA-256 (first 12 chars) | Role |
| :--- | :--- | :--- | :--- |
| Summary CSV (`R1` + `R2` + `R3`) | [`tables/e6_bidirectional_summary.csv`](tables/e6_bidirectional_summary.csv) | — | Consolidated flat table for all slices |
| `R1` analysis & run report | [`bbq_bidir_gateonly_r1_analysis.json`](bbq_bidir_gateonly_r1_analysis.json) · [`bidir_gateonly_run_report.json`](bidir_gateonly_run_report.json) | `329e86a9e7a7` · `4250727bff44` | `real_gender20` float (`A100`) metrics & sweep |
| `R2` analysis & run report | [`bbq_bidir_gateonly_r2_rand20_analysis.json`](bbq_bidir_gateonly_r2_rand20_analysis.json) · [`bidir_gateonly_rand20_run_report.json`](bidir_gateonly_rand20_run_report.json) | `f08c1bd48c2e` · `4096743b7dd1` | `rand_gender20_seed0` float (`L4`) metrics & run |
| `R3` analysis & run report | [`bbq_bidir_deltune_r1_analysis.json`](bbq_bidir_deltune_r1_analysis.json) · [`bidir_deltune_run_report.json`](bidir_deltune_run_report.json) | `dffb5857862e` · `ab58a469d2ff` | `real_gender20` binary Deletion Tuning (`G4`) metrics & sweep |
| `R1` Drive artifacts (`A100`) | `MyDrive/fair_pruning/results/e6/bbq_bidirectional_gateonly_llama31_8b/` | `18d1fb81e23a` / `549fe76ae13b` | `items/*.csv.gz`, `adapters/*.pt`, `raw_gz/` |
| `R2` Drive artifacts (`L4`) | `MyDrive/fair_pruning/results/e6/bbq_bidirectional_gateonly_rand20_llama31_8b/` | `a4b44a829991` / `d122a23c1058` | `items/*.csv.gz` (incl. L4 `BASE_session`), `adapters/`, `raw_gz/` |
| `R3` Drive artifacts (`G4`) | `MyDrive/fair_pruning/results/e6/bbq_bidirectional_deltune_llama31_8b/` | `013dacdf50bf` / `54d91f17c532` | `items/*.csv.gz` (incl. G4 `BASE_session`), `adapters/`, `raw_gz/` |

### 3.2 Next Steps for P1

1. **Random-neuron control for Deletion Tuning (optional):** mirror `R3` on `rand_gender20_seed0` to complete the 2×2 (Float vs. Binary × Real vs. Random) matrix.
2. **Additional models & categories (`P1`):** extend the `gate_proj`-only float and binary Deletion Tuning bidirectional steering protocol to other models (`Salamandra-7B`, `Qwen3-4B`) and categories (`Race`, `Religion`), adding `disambig` anchor pairs if preserving `dis_acc` on trained templates is desired.
