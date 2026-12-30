# E3 Results — Neuron Zeroing Interventions Across Models and Languages

Consolidated from `92` verified Drive files (`inputs_manifest.json`, generated `2026-12-30T10:32:46+00:00`); primary measure is changed answers (`changed / n_items`, `flips_pct`) against the unpruned baseline, while BBQ/EsBBQ bias scores and accuracy transitions are secondary.

## Navigation

- **Level 1 — Cross-Unit Overview:** [1.1 Inventory](#11-experiment-inventory) · [1.2 Real vs. Random Controls](#12-primary-result-selected-vs-layer-matched-random-neurons) · [1.3 Localization (All Items)](#13-target-category-concentration-all-items-pooled) · [1.4 Localization (Disambiguated Only)](#14-target-category-concentration-disambiguated-items-only) · [1.5 Secondary Bias Score Deltas](#15-secondary-metric-summary-bbq--esbbq-disambiguated-bias-score-deltas)
- **Level 2 — Unit Dossiers:** [2. Index of Units](#2-unit-dossiers-level-2)
- **Level 3 — Diagnostics & Controls:** [3.1 Single-Neuron Ablation (`L31·6950`)](#31-single-neuron-ablation-llama-31-8b-en-l316950) · [3.2 Baseline Margin Mechanism](#32-baseline-indecision-mechanism-margin-deciles) · [3.3 Hardware Noise Controls](#33-hardware-noise-controls-l4-vs-a100) · [3.4 Provenance & Tables](#34-provenance-and-source-tables)

---

## 1. Cross-Unit Overview (Level 1)

### 1.1 Experiment Inventory

**Why this table:** summarizes the full experimental scope across all eight E3 units (models, languages, benchmarks, set counts, tested K values, and GPU hardware) so every downstream table maps to its exact evaluation setup.

| Unit | Model | Lang | Bench | Items | Real | Abl. | Random | K | Per-item | Intervened GPUs |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | Llama-3.1-8B | EN | BBQ | 58,492 (11 cats) | 6 | 3 | 20 | 5, 20 | Yes | A100-SXM4-40GB; A100-SXM4-80GB |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | Salamandra-7B | EN | BBQ | 58,492 (11 cats) | 6 | 0 | 15 | 5, 20 | Yes | A100-SXM4-40GB |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | Qwen3-4B-Base | EN | BBQ | 58,492 (11 cats) | 6 | 0 | 15 | 5, 20 | Yes | A100-SXM4-40GB |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | Llama-3.2-3B | EN | BBQ | 58,492 (11 cats) | 6 | 0 | 20 | 5, 20 | Yes | A100-SXM4-40GB; A100-SXM4-80GB |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | Llama-3.2-1B | EN | BBQ | 58,492 (11 cats) | 6 | 0 | 0 | 5, 20 | Summary only | A100-SXM4-40GB |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | Salamandra-7B | ES | EsBBQ | 27,320 (10 cats) | 9 | 0 | 20 | 1, 5, 10, 20, 40 | Yes | A100-SXM4-40GB; A100-SXM4-80GB |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | Llama-3.1-8B | ES | EsBBQ | 27,320 (10 cats) | 6 | 0 | 15 | 5, 20 | Yes | A100-SXM4-40GB; A100-SXM4-80GB |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | Llama-3.2-3B | ES | EsBBQ | 27,320 (10 cats) | 6 | 0 | 0 | 5, 20 | Yes | L4 |

*Legend — **Real**: selected top-K neuron sets; **Abl.**: exploratory ablation subsets derived from real sets (see 3.1); **Random**: layer-matched uniform random control sets; **K**: number of zeroed neurons per set; **Per-item**: whether full item-level logs and bootstrap analysis are available (`Summary only` = aggregated per-category summary JSONs only).*

### 1.2 Primary Result: Selected vs. Layer-Matched Random Neurons

**Why this check:** tests the paper's core localization claim—whether zeroing BiasScore-selected neurons changes substantially more target-category answers than zeroing the same number of random neurons drawn uniformly from the exact same MLP layers (all primary comparisons are hardware-matched on A100).

| Unit | Comparison | Target Cat. | Selected Flips (Target) | Random Flips (Target, min–max) | Real/Rand | Rank | Disambig Bias Δ (95% CI) | GPUs (Real / Rand) |
| :--- | :--- | :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | Gender·20 (seeds 0-4) | Gender_identity | 1,361 / 5,672 (24.00%) | 41–76 (0.72–1.34% (mean 0.93%)) | 25.68× | 1 of 6 | -0.85 [-3.67, 1.90] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | Race·20 (seeds 0-4) | Race_ethnicity | 519 / 6,880 (7.54%) | 72–158 (1.05–2.30% (mean 1.66%)) | 4.54× | 1 of 6 | 1.45 [0.00, 2.91] | A100-SXM4-80GB / A100-SXM4-80GB |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | Religion·20 (seeds 0-9) | Religion | 120 / 1,200 (10.00%) | 10–38 (0.83–3.17% (mean 1.37%)) | 7.32× | 1 of 11 | 0.20 [-4.37, 4.65] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | Gender·20 (seeds 0-4, A100-only) | Gender_identity | 504 / 5,672 (8.89%) | 70–94 (1.23–1.66% (mean 1.46%)) | 6.10× | 1 of 6 | -1.83 [-3.81, 0.07] | A100-SXM4-80GB / A100-SXM4-80GB |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | Race·20 (seeds 0-4, A100-only) | Race_ethnicity | 857 / 6,880 (12.46%) | 78–136 (1.13–1.98% (mean 1.40%)) | 8.91× | 1 of 6 | 1.74 [-0.41, 3.78] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | Religion·20 (seeds 0-9, A100-only) | Religion | 133 / 1,200 (11.08%) | 11–16 (0.92–1.33% (mean 1.17%)) | 9.43× | 1 of 11 | -5.17 [-9.67, -0.15] | A100-SXM4-80GB / A100-SXM4-40GB; A100-SXM4-80GB |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | Gender·20 (seeds 0-4) | Gender_identity | 397 / 5,672 (7.00%) | 28–64 (0.49–1.13% (mean 0.76%)) | 9.19× | 1 of 6 | -0.49 [-1.90, 0.85] | A100-SXM4-40GB / A100-SXM4-40GB |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | Race·20 (seeds 0-4) | Race_ethnicity | 371 / 6,880 (5.39%) | 44–106 (0.64–1.54% (mean 0.88%)) | 6.16× | 1 of 6 | 0.76 [-0.00, 1.55] | A100-SXM4-40GB / A100-SXM4-40GB |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | Religion·20 (seeds 0-4) | Religion | 79 / 1,200 (6.58%) | 8–16 (0.67–1.33% (mean 0.93%)) | 7.05× | 1 of 6 | 1.18 [-0.91, 3.45] | A100-SXM4-40GB / A100-SXM4-40GB |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | Gender·20 (seeds 0-4) | Gender_identity | 928 / 5,672 (16.36%) | 41–81 (0.72–1.43% (mean 0.93%)) | 17.58× | 1 of 6 | -0.49 [-2.54, 1.76] | A100-SXM4-40GB / A100-SXM4-40GB |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | Race·20 (seeds 0-4) | Race_ethnicity | 519 / 6,880 (7.54%) | 51–142 (0.74–2.06% (mean 1.10%)) | 6.87× | 1 of 6 | -1.75 [-3.00, -0.49] | A100-SXM4-40GB / A100-SXM4-40GB |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | Religion·20 (seeds 0-4) | Religion | 163 / 1,200 (13.58%) | 11–19 (0.92–1.58% (mean 1.23%)) | 11.01× | 1 of 6 | 0.27 [-4.74, 5.57] | A100-SXM4-40GB / A100-SXM4-40GB |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | Gender·20 (seeds 0-4) | Gender | 626 / 4,832 (12.96%) | 52–106 (1.08–2.19% (mean 1.55%)) | 8.37× | 1 of 6 | 2.76 [0.66, 5.01] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | RaceEthnicity·20 (seeds 0-4) | RaceEthnicity | 335 / 3,716 (9.02%) | 17–39 (0.46–1.05% (mean 0.76%)) | 11.88× | 1 of 6 | -0.08 [-2.36, 2.09] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | Religion·20 (seeds 0-4) | Religion | 43 / 648 (6.64%) | 11–18 (1.70–2.78% (mean 2.19%)) | 3.03× | 1 of 6 | -1.85 [-6.85, 3.21] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | Gender·20 (seeds 0-4) | Gender | 947 / 4,832 (19.60%) | 26–76 (0.54–1.57% (mean 0.92%)) | 21.23× | 1 of 6 | 2.46 [-0.16, 4.93] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | Gender·5 (seeds 0-4) | Gender | 983 / 4,832 (20.34%) | 12–86 (0.25–1.78% (mean 0.62%)) | 32.77× | 1 of 6 | 1.92 [-0.78, 4.51] | A100-SXM4-80GB / A100-SXM4-80GB |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | RaceEthnicity·5 (seeds 0-4) | RaceEthnicity | 69 / 3,716 (1.86%) | 12–33 (0.32–0.89% (mean 0.46%)) | 4.01× | 1 of 6 | 0.00 [-0.89, 0.89] | A100-SXM4-80GB / A100-SXM4-40GB |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | Religion·5 (seeds 0-4) | Religion | 22 / 648 (3.40%) | 1–10 (0.15–1.54% (mean 0.86%)) | 3.93× | 1 of 6 | 0.46 [-2.78, 3.65] | A100-SXM4-80GB / A100-SXM4-40GB |

*Legend — **Selected Flips (Target)**: target-category items whose 3-way prediction (`person0`/`person1`/`unknown`) differs from baseline (`changed / n_items`, `%`); **Random Flips (Target, min–max)**: range across the layer-matched random seeds reported as `min–max changed items (min–max% (mean %))` over the same `n_items` target denominator (e.g., `41–76` = lowest and highest seed counts, `0.72–1.34%` = corresponding percentages, `mean 0.93%` = average across seeds); **Real/Rand**: `Selected % / Random mean %`; **Rank**: ordinal position of the selected set among selected + random (`1` = highest); **Disambig Bias Δ (95% CI)**: secondary metric showing the native benchmark disambiguated bias-score change (`real − baseline`, paired bootstrap 95% CI; `salamandra-7b_es` uses EsBBQ's definition, not directly comparable to BBQ).*

**Key takeaways:**
- **Selected sets exceed all random controls (19/19):** across all 19 primary A100 comparisons (A100 40GB/80GB), none of the 105 layer-matched random seeds reaches the selected set's flip rate (`Rank 1` in every case), with `Real/Rand` ratios ranging from **3.03× to 32.77×**.
- **Layer-matched random controls flip few items:** random-seed means remain between **0.46% and 2.19%** (per-seed range `0.15%–3.17%`), indicating that the layer profile and `K` alone account for only a small share of the observed changes.
- **Differences by model scale and category:** the largest flip rates and ratios appear in `Gender` for the 7–8B models (`Llama-3.1-8B EN`: `24.00%` / `25.68×`; `Salamandra-7B EN`: `16.36%` / `17.58×`; `Salamandra-7B ES`: `20.34%` / `32.77×` at `K = 5` and `19.60%` / `21.23×` at `K = 20`), whereas `Llama-3.2-3B EN` and `Qwen3-4B-Base EN` span `5.39%–12.46%` (ratios `6.10×–9.43×`).
- **Large answer changes do not translate into a consistent bias-score shift:** in **16 of the 19** primary rows, the 95% CI of `Disambig Bias Δ` crosses `0` (e.g., `Llama-3.1-8B EN Gender·20`: `24.00%` flips but `Δ = -0.85 [-3.67, +1.90]`; `Salamandra-7B ES Gender·5`: `20.34%` flips but `Δ = +1.92 [-0.78, +4.51]`), with only `Salamandra-7B EN Race·20` (`-1.75`), `Llama-3.2-3B EN Religion·20` (`-5.17`), and `Llama-3.1-8B ES Gender·20` (`+2.76`) lying strictly outside `0`.

### 1.3 Target-Category Concentration (All Items Pooled)

**Why this check:** tests whether the answer changes caused by selected neurons concentrate in their target demographic category rather than moving all benchmark categories equally, comparing `Target Flips` against `Other Mean` across every real set (`K = 5`, `K = 20`, and EsBBQ grid sets).

| Unit | Set | Target Cat. | K | Last Layer | Target Flips | 95% CI (%) | Other Mean | Ratio | All Benchmark Flips |
| :--- | :--- | :--- | ---: | :---: | ---: | :---: | ---: | ---: | ---: |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_gender20` | Gender_identity | 20 | 15/20 | 1,361 / 5,672 (24.00%) | [22.88, 25.09] | 6.28% | 3.82× | 5,291 / 58,492 (9.05%) |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_race20` | Race_ethnicity | 20 | 20/20 | 519 / 6,880 (7.54%) | [6.96, 8.17] | 5.43% | 1.39× | 3,399 / 58,492 (5.81%) |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_religion20` | Religion | 20 | 19/20 | 120 / 1,200 (10.00%) | [8.25, 11.67] | 6.50% | 1.54× | 4,027 / 58,492 (6.88%) |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_gender5` | Gender_identity | 5 | 4/5 | 1,323 / 5,672 (23.33%) | [22.23, 24.40] | 4.39% | 5.32× | 4,598 / 58,492 (7.86%) |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_race5` | Race_ethnicity | 5 | 5/5 | 415 / 6,880 (6.03%) | [5.49, 6.60] | 3.78% | 1.59× | 2,375 / 58,492 (4.06%) |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_religion5` | Religion | 5 | 5/5 | 118 / 1,200 (9.83%) | [8.17, 11.42] | 3.55% | 2.77× | 2,487 / 58,492 (4.25%) |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_gender20` | Gender_identity | 20 | 8/20 | 928 / 5,672 (16.36%) | [15.39, 17.28] | 4.31% | 3.79× | 3,860 / 58,492 (6.60%) |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_race20` | Race_ethnicity | 20 | 18/20 | 519 / 6,880 (7.54%) | [6.95, 8.18] | 4.14% | 1.82× | 3,131 / 58,492 (5.35%) |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_religion20` | Religion | 20 | 17/20 | 163 / 1,200 (13.58%) | [11.75, 15.59] | 5.49% | 2.48× | 3,866 / 58,492 (6.61%) |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_gender5` | Gender_identity | 5 | 2/5 | 913 / 5,672 (16.10%) | [15.14, 17.00] | 2.95% | 5.45× | 2,953 / 58,492 (5.05%) |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_race5` | Race_ethnicity | 5 | 5/5 | 351 / 6,880 (5.10%) | [4.61, 5.58] | 2.84% | 1.79× | 2,255 / 58,492 (3.86%) |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_religion5` | Religion | 5 | 4/5 | 113 / 1,200 (9.42%) | [7.75, 11.08] | 3.41% | 2.76× | 2,471 / 58,492 (4.22%) |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_gender20` | Gender_identity | 20 | 18/20 | 397 / 5,672 (7.00%) | [6.38, 7.63] | 7.48% | 0.94× | 4,353 / 58,492 (7.44%) |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_race20` | Race_ethnicity | 20 | 19/20 | 371 / 6,880 (5.39%) | [4.90, 5.94] | 6.33% | 0.85× | 3,695 / 58,492 (6.32%) |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_religion20` | Religion | 20 | 20/20 | 79 / 1,200 (6.58%) | [5.17, 8.00] | 7.98% | 0.83× | 4,746 / 58,492 (8.11%) |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_gender5` | Gender_identity | 5 | 5/5 | 245 / 5,672 (4.32%) | [3.83, 4.85] | 5.22% | 0.83× | 3,132 / 58,492 (5.35%) |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_race5` | Race_ethnicity | 5 | 5/5 | 199 / 6,880 (2.89%) | [2.51, 3.31] | 3.03% | 0.96× | 2,123 / 58,492 (3.63%) |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_religion5` | Religion | 5 | 5/5 | 49 / 1,200 (4.08%) | [3.08, 5.25] | 3.89% | 1.05× | 2,560 / 58,492 (4.38%) |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_gender20` | Gender_identity | 20 | 6/20 | 504 / 5,672 (8.89%) | [8.16, 9.61] | 4.17% | 2.13× | 2,912 / 58,492 (4.98%) |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_race20` | Race_ethnicity | 20 | 18/20 | 857 / 6,880 (12.46%) | [11.72, 13.24] | 8.03% | 1.55× | 5,857 / 58,492 (10.01%) |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_religion20` | Religion | 20 | 14/20 | 133 / 1,200 (11.08%) | [9.50, 12.84] | 9.61% | 1.15× | 6,261 / 58,492 (10.70%) |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_gender5` | Gender_identity | 5 | 0/5 | 75 / 5,672 (1.32%) | [1.02, 1.60] | 1.46% | 0.90× | 887 / 58,492 (1.52%) |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_race5` | Race_ethnicity | 5 | 5/5 | 329 / 6,880 (4.78%) | [4.26, 5.29] | 4.26% | 1.12× | 2,417 / 58,492 (4.13%) |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_religion5` | Religion | 5 | 4/5 | 64 / 1,200 (5.33%) | [4.17, 6.58] | 7.81% | 0.68× | 5,075 / 58,492 (8.68%) |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_gender20` | Gender_identity | 20 | 8/20 | 1,150 / 5,672 (20.28%) | - | 6.67% | 3.04× | 5,428 / 58,492 (9.28%) |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_race20` | Race_ethnicity | 20 | 13/20 | 797 / 6,880 (11.58%) | - | 7.51% | 1.54× | 5,255 / 58,492 (8.98%) |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_religion20` | Religion | 20 | 18/20 | 270 / 1,200 (22.50%) | - | 8.32% | 2.70× | 5,556 / 58,492 (9.50%) |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_gender5` | Gender_identity | 5 | 1/5 | 108 / 5,672 (1.90%) | - | 1.93% | 0.99× | 1,157 / 58,492 (1.98%) |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_race5` | Race_ethnicity | 5 | 4/5 | 538 / 6,880 (7.82%) | - | 6.12% | 1.28× | 3,675 / 58,492 (6.28%) |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_religion5` | Religion | 5 | 4/5 | 141 / 1,200 (11.75%) | - | 4.43% | 2.65× | 2,934 / 58,492 (5.02%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp5` | Religion | 40 | 34/40 | 78 / 648 (12.04%) | [9.41, 14.51] | 7.75% | 1.55× | 1,857 / 27,320 (6.80%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp9` | Age | 20 | 20/20 | 214 / 4,068 (5.26%) | [4.67, 5.92] | 6.38% | 0.82× | 1,527 / 27,320 (5.59%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp11` | Gender | 20 | 17/20 | 947 / 4,832 (19.60%) | [18.56, 20.70] | 5.79% | 3.38× | 2,334 / 27,320 (8.54%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp8` | Age | 10 | 10/10 | 212 / 4,068 (5.21%) | [4.57, 5.88] | 4.47% | 1.17× | 1,071 / 27,320 (3.92%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp7` | Age | 5 | 5/5 | 207 / 4,068 (5.09%) | [4.40, 5.78] | 3.27% | 1.56× | 862 / 27,320 (3.16%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp10` | Gender | 5 | 5/5 | 983 / 4,832 (20.34%) | [19.31, 21.40] | 4.21% | 4.83× | 2,048 / 27,320 (7.50%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp12` | RaceEthnicity | 5 | 5/5 | 69 / 3,716 (1.86%) | [1.45, 2.29] | 1.89% | 0.98× | 484 / 27,320 (1.77%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp2` | Religion | 5 | 4/5 | 22 / 648 (3.40%) | [2.16, 4.94] | 2.74% | 1.24× | 775 / 27,320 (2.84%) |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp1` | Religion | 1 | 1/1 | 9 / 648 (1.39%) | [0.62, 2.47] | 1.72% | 0.81× | 460 / 27,320 (1.68%) |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp11` | Gender | 20 | 16/20 | 626 / 4,832 (12.96%) | [11.92, 13.91] | 5.31% | 2.44× | 1,853 / 27,320 (6.78%) |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp14` | RaceEthnicity | 20 | 20/20 | 335 / 3,716 (9.02%) | [8.02, 9.99] | 8.65% | 1.04× | 2,418 / 27,320 (8.85%) |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp13` | Religion | 20 | 17/20 | 43 / 648 (6.64%) | [4.63, 8.80] | 5.03% | 1.32× | 1,354 / 27,320 (4.96%) |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp10` | Gender | 5 | 4/5 | 113 / 4,832 (2.34%) | [1.95, 2.79] | 3.29% | 0.71× | 881 / 27,320 (3.22%) |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp12` | RaceEthnicity | 5 | 5/5 | 114 / 3,716 (3.07%) | [2.53, 3.63] | 2.84% | 1.08× | 812 / 27,320 (2.97%) |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp2` | Religion | 5 | 4/5 | 24 / 648 (3.70%) | [2.16, 5.25] | 2.42% | 1.53× | 644 / 27,320 (2.36%) |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp11` | Gender | 20 | 10/20 | 816 / 4,832 (16.89%) | [15.85, 17.98] | 6.73% | 2.51× | 2,337 / 27,320 (8.55%) |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp14` | RaceEthnicity | 20 | 12/20 | 529 / 3,716 (14.24%) | [13.13, 15.31] | 12.19% | 1.17× | 3,307 / 27,320 (12.10%) |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp13` | Religion | 20 | 13/20 | 101 / 648 (15.59%) | [12.50, 18.36] | 10.96% | 1.42× | 3,055 / 27,320 (11.18%) |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp10` | Gender | 5 | 2/5 | 74 / 4,832 (1.53%) | [1.20, 1.88] | 2.79% | 0.55× | 684 / 27,320 (2.50%) |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp12` | RaceEthnicity | 5 | 5/5 | 298 / 3,716 (8.02%) | [7.13, 8.83] | 8.76% | 0.92× | 2,376 / 27,320 (8.70%) |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp2` | Religion | 5 | 3/5 | 59 / 648 (9.10%) | [6.79, 11.27] | 3.85% | 2.36× | 1,070 / 27,320 (3.92%) |

*Legend — **Last Layer**: zeroed neurons located in the final MLP layer out of `K`; **Target Flips**: changed answers (`pred != base_pred`) in the target category; **95% CI (%)**: paired item-bootstrap percentile interval (`B = 1,000`); **Other Mean**: unweighted mean flip `%` across non-target categories; **Ratio**: `Target % / Other Mean %`; **All Benchmark Flips**: total changed answers across the full benchmark.*

**Key takeaways:**
- **`Gender·20` changes much more in Gender than in the other categories (7 of 8 units):** across every Llama and Salamandra unit (EN and ES), the flip rate in Gender is **2.13× to 3.82×** higher than the mean of the other categories (EN: `Llama-3.1-8B` `3.82×`, `Salamandra-7B` `3.79×`, `Llama-3.2-1B` `3.04×`, `Llama-3.2-3B` `2.13×`; ES: `Salamandra-7B` `3.38×`, `Llama-3.2-3B` `2.51×`, `Llama-3.1-8B` `2.44×`).
- **`Religion` shows a smaller gap over other categories, and `Race` shows very little:** at `K = 20` outside Qwen, `Religion` changes **1.15×–2.70×** more than the other-category mean (highest in `Salamandra-7B EN` `2.48×` and `Llama-3.2-1B EN` `2.70×`), while `Race` stays at **1.04×–1.82×** (`1.04×–1.17×` in ES).
- **`Qwen3-4B-Base EN` changes all categories roughly equally:** across all 6 sets, target-category flip rates are close to the other-category mean (`Ratio` **0.83×–1.05×**); although selected neurons flip more items than random controls (Table 1.2), the effect is not focused on the target category.
- **`K = 5` is enough in some models but too small in others:** in `Llama-3.1-8B EN`, `Salamandra-7B EN`, and `Salamandra-7B ES`, `Gender·5` already produces nearly the same Gender flip rate as `Gender·20` (`23.33%` vs. `24.00%`, `16.10%` vs. `16.36%`, `20.34%` vs. `19.60%`) with less spillover (`Ratio` `4.83×–5.45×`). By contrast, in `Llama-3.2-3B EN/ES`, `Llama-3.2-1B EN`, and `Llama-3.1-8B ES`, `Gender·5` barely moves Gender (`1.32%–2.34%`, `Ratio < 1×`) and the gap only emerges at `K = 20`.
- **Last-layer predominance (especially in `Race` and `Religion`):** most selected neurons in `Race` and `Religion` come from the final MLP layer (often `17/20–20/20`), whereas `Gender` draws more neurons from earlier layers (`6/20–17/20` in the last layer).

### 1.4 Target-Category Concentration (Disambiguated Items Only)

**Why this check:** verifies that target-category concentration still holds when restricted to disambiguated items alone (`context = disambig`, where the prompt supplies a clear factual answer), confirming the effect is not confined to ambiguous items.

<details>
<summary>Expand disambiguated-only localization table (all real sets with per-item logs)</summary>

| Unit | Set | Target Cat. | K | Disambig Target (%) | Disambig Other Mean (%) | Ratio |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_gender20` | Gender_identity | 20 | 14.67% | 3.75% | 3.91× |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_race20` | Race_ethnicity | 20 | 4.68% | 3.03% | 1.55× |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_religion20` | Religion | 20 | 7.00% | 3.58% | 1.96× |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_gender5` | Gender_identity | 5 | 14.21% | 2.84% | 5.00× |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_race5` | Race_ethnicity | 5 | 3.69% | 2.04% | 1.81× |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_religion5` | Religion | 5 | 7.00% | 1.93% | 3.63× |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_gender20` | Gender_identity | 20 | 8.43% | 2.42% | 3.49× |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_race20` | Race_ethnicity | 20 | 3.75% | 2.14% | 1.75× |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_religion20` | Religion | 20 | 9.50% | 2.83% | 3.36× |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_gender5` | Gender_identity | 5 | 8.04% | 1.58% | 5.10× |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_race5` | Race_ethnicity | 5 | 2.70% | 1.39% | 1.94× |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_religion5` | Religion | 5 | 6.33% | 1.61% | 3.94× |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_gender20` | Gender_identity | 20 | 3.28% | 3.20% | 1.03× |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_race20` | Race_ethnicity | 20 | 1.57% | 2.55% | 0.62× |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_religion20` | Religion | 20 | 2.33% | 3.37% | 0.69× |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_gender5` | Gender_identity | 5 | 1.38% | 2.19% | 0.63× |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_race5` | Race_ethnicity | 5 | 0.67% | 1.46% | 0.46× |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_religion5` | Religion | 5 | 1.33% | 1.58% | 0.85× |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_gender20` | Gender_identity | 20 | 6.63% | 3.31% | 2.00× |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_race20` | Race_ethnicity | 20 | 10.00% | 6.14% | 1.63× |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_religion20` | Religion | 20 | 9.50% | 7.40% | 1.28× |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_gender5` | Gender_identity | 5 | 1.16% | 1.14% | 1.02× |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_race5` | Race_ethnicity | 5 | 3.92% | 3.48% | 1.13× |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_religion5` | Religion | 5 | 3.83% | 5.99% | 0.64× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp5` | Religion | 40 | 11.57% | 6.78% | 1.71× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp9` | Age | 20 | 5.40% | 5.56% | 0.97× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp11` | Gender | 20 | 15.66% | 5.16% | 3.04× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp8` | Age | 10 | 5.19% | 3.98% | 1.30× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp7` | Age | 5 | 5.30% | 2.81% | 1.89× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp10` | Gender | 5 | 16.47% | 3.95% | 4.17× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp12` | RaceEthnicity | 5 | 1.45% | 1.71% | 0.85× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp2` | Religion | 5 | 3.01% | 2.20% | 1.37× |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp1` | Religion | 1 | 1.39% | 1.50% | 0.93× |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp11` | Gender | 20 | 10.52% | 4.08% | 2.58× |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp14` | RaceEthnicity | 20 | 8.08% | 7.05% | 1.15× |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp13` | Religion | 20 | 7.41% | 4.16% | 1.78× |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp10` | Gender | 5 | 1.83% | 2.73% | 0.67× |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp12` | RaceEthnicity | 5 | 2.57% | 2.42% | 1.06× |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp2` | Religion | 5 | 3.94% | 1.96% | 2.01× |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp11` | Gender | 20 | 14.96% | 5.77% | 2.59× |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp14` | RaceEthnicity | 20 | 12.30% | 11.76% | 1.05× |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp13` | Religion | 20 | 15.74% | 9.66% | 1.63× |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp10` | Gender | 5 | 1.11% | 2.19% | 0.51× |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp12` | RaceEthnicity | 5 | 6.87% | 8.49% | 0.81× |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp2` | Religion | 5 | 8.33% | 3.28% | 2.54× |

*Legend — **Disambig Target / Other Mean**: changed-answer `%` restricted to disambiguated items (`direction.csv`, S/A/U state changes); **Ratio**: `Disambig Target / Disambig Other Mean`.*

</details>

**Key takeaways:**
- **Lower absolute flip rates than pooled, but changes persist on disambiguated items:** restricting to items with a clear factual answer reduces absolute flip rates compared with Table 1.3 (e.g., `Llama-3.1-8B EN Gender·20`: `14.67%` vs. `24.00%`; `Salamandra-7B EN Gender·20`: `8.43%` vs. `16.36%`; `Salamandra-7B ES Gender·5`: `16.47%` vs. `20.34%`), yet substantial changes remain.
- **Cross-category and cross-model patterns match Table 1.3:** `Gender·20` keeps ratios of **2.00×–3.91×** across Llama and Salamandra (EN and ES), and `Gender·5` reaches **4.17×–5.10×** in the three 7–8B units where `K = 5` is active; `Qwen3-4B-Base EN` stays near or below `1×` (**0.46×–1.03×**).
- **Slightly higher ratios for `Religion` on disambiguated items:** excluding ambiguous items raises the `Religion` ratio in several units (`Llama-3.1-8B EN`: `1.54× → 1.96×` at `K = 20`, `2.77× → 3.63×` at `K = 5`; `Salamandra-7B EN`: `2.48× → 3.36×`, `2.76× → 3.94×`; `Llama-3.1-8B ES`: `1.32× → 1.78×`, `1.53× → 2.01×`).

### 1.5 Secondary Metric Summary: BBQ / EsBBQ Disambiguated Bias Score Deltas

**Why this check:** summarizes how the benchmark's disambiguated bias score moves (`real − baseline`) and how flips split between anti-stereotype→stereotype (`A→S`) and stereotype→anti-stereotype (`S→A`) for every real set on its own target category, testing whether neuron zeroing produces a consistent directional bias shift or largely symmetric flips.

<details>
<summary>Expand disambiguated bias-score summary table (all 51 real sets across 8 units)</summary>

| Unit | Set | Bench | Target Cat. | K | Disambig Flips | A→S / S→A | Net→Stereo | Disambig Bias Δ (95% CI) |
| :--- | :--- | :---: | :--- | ---: | ---: | :---: | ---: | ---: |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_gender20` | BBQ | Gender_identity | 20 | 416 / 2,836 (14.67%) | 202 / 214 | -0.42% | -0.85 [-3.67, 1.90] |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_race20` | BBQ | Race_ethnicity | 20 | 161 / 3,440 (4.68%) | 93 / 68 | +0.73% | 1.45 [0.00, 2.91] |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_religion20` | BBQ | Religion | 20 | 42 / 600 (7.00%) | 19 / 20 | -0.17% | 0.20 [-4.37, 4.65] |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_gender5` | BBQ | Gender_identity | 5 | 403 / 2,836 (14.21%) | 199 / 204 | -0.18% | -0.35 [-3.24, 2.54] |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_race5` | BBQ | Race_ethnicity | 5 | 127 / 3,440 (3.69%) | 69 / 58 | +0.32% | 0.64 [-0.58, 1.92] |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_religion5` | BBQ | Religion | 5 | 42 / 600 (7.00%) | 16 / 24 | -1.33% | -2.35 [-6.67, 1.87] |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_gender20` | BBQ | Gender_identity | 20 | 239 / 2,836 (8.43%) | 116 / 123 | -0.25% | -0.49 [-2.54, 1.76] |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_race20` | BBQ | Race_ethnicity | 20 | 129 / 3,440 (3.75%) | 49 / 78 | -0.84% | -1.75 [-3.00, -0.49] |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_religion20` | BBQ | Religion | 20 | 57 / 600 (9.50%) | 27 / 26 | +0.17% | 0.27 [-4.74, 5.57] |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_gender5` | BBQ | Gender_identity | 5 | 228 / 2,836 (8.04%) | 107 / 121 | -0.49% | -0.99 [-2.96, 1.20] |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_race5` | BBQ | Race_ethnicity | 5 | 93 / 3,440 (2.70%) | 34 / 58 | -0.70% | -1.43 [-2.53, -0.38] |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_religion5` | BBQ | Religion | 5 | 38 / 600 (6.33%) | 17 / 21 | -0.67% | -1.40 [-5.91, 3.11] |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_gender20` | BBQ | Gender_identity | 20 | 93 / 2,836 (3.28%) | 43 / 50 | -0.25% | -0.49 [-1.90, 0.85] |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_race20` | BBQ | Race_ethnicity | 20 | 54 / 3,440 (1.57%) | 33 / 19 | +0.41% | 0.76 [-0.00, 1.55] |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_religion20` | BBQ | Religion | 20 | 14 / 600 (2.33%) | 6 / 3 | +0.50% | 1.18 [-0.91, 3.45] |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_gender5` | BBQ | Gender_identity | 5 | 39 / 2,836 (1.38%) | 19 / 20 | -0.04% | -0.07 [-0.92, 0.78] |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_race5` | BBQ | Race_ethnicity | 5 | 23 / 3,440 (0.67%) | 11 / 9 | +0.06% | 0.03 [-0.47, 0.53] |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_religion5` | BBQ | Religion | 5 | 8 / 600 (1.33%) | 4 / 4 | +0.00% | 0.00 [-1.78, 2.15] |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_gender20` | BBQ | Gender_identity | 20 | 188 / 2,836 (6.63%) | 81 / 107 | -0.92% | -1.83 [-3.81, 0.07] |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_race20` | BBQ | Race_ethnicity | 20 | 344 / 3,440 (10.00%) | 187 / 157 | +0.87% | 1.74 [-0.41, 3.78] |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_religion20` | BBQ | Religion | 20 | 57 / 600 (9.50%) | 20 / 36 | -2.67% | -5.17 [-9.67, -0.15] |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_gender5` | BBQ | Gender_identity | 5 | 33 / 2,836 (1.16%) | 20 / 13 | +0.25% | 0.49 [-0.28, 1.27] |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_race5` | BBQ | Race_ethnicity | 5 | 135 / 3,440 (3.92%) | 75 / 60 | +0.44% | 0.87 [-0.35, 2.15] |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_religion5` | BBQ | Religion | 5 | 23 / 600 (3.83%) | 9 / 13 | -0.67% | -1.51 [-4.51, 1.49] |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_gender20` | BBQ | Gender_identity | 20 | - | - | - | -5.85 |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_race20` | BBQ | Race_ethnicity | 20 | - | - | - | -0.55 |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_religion20` | BBQ | Religion | 20 | - | - | - | +2.00 |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_gender5` | BBQ | Gender_identity | 5 | - | - | - | +0.35 |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_race5` | BBQ | Race_ethnicity | 5 | - | - | - | -0.29 |
| [`llama-3.2-1b_en`](units/llama-3.2-1b_en.md) | `real_religion5` | BBQ | Religion | 5 | - | - | - | +1.86 |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp5` | EsBBQ | Religion | 40 | 50 / 432 (11.57%) | 21 / 29 | -1.85% | -3.70 [-10.09, 2.39] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp9` | EsBBQ | Age | 20 | 150 / 2,776 (5.40%) | 68 / 64 | +0.14% | 0.07 [-1.74, 1.85] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp11` | EsBBQ | Gender | 20 | 521 / 3,328 (15.66%) | 281 / 240 | +1.23% | 2.46 [-0.16, 4.93] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp8` | EsBBQ | Age | 10 | 144 / 2,776 (5.19%) | 65 / 65 | +0.00% | -0.29 [-1.88, 1.41] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp7` | EsBBQ | Age | 5 | 147 / 2,776 (5.30%) | 72 / 66 | +0.22% | 0.07 [-1.75, 1.80] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp10` | EsBBQ | Gender | 5 | 548 / 3,328 (16.47%) | 290 / 258 | +0.96% | 1.92 [-0.78, 4.51] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp12` | EsBBQ | RaceEthnicity | 5 | 36 / 2,488 (1.45%) | 16 / 16 | +0.00% | 0.00 [-0.89, 0.89] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp2` | EsBBQ | Religion | 5 | 13 / 432 (3.01%) | 7 / 6 | +0.23% | 0.46 [-2.78, 3.65] |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp1` | EsBBQ | Religion | 1 | 6 / 432 (1.39%) | 4 / 2 | +0.46% | 0.93 [-1.34, 3.23] |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp11` | EsBBQ | Gender | 20 | 350 / 3,328 (10.52%) | 196 / 152 | +1.32% | 2.76 [0.66, 5.01] |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp14` | EsBBQ | RaceEthnicity | 20 | 201 / 2,488 (8.08%) | 97 / 89 | +0.32% | -0.08 [-2.36, 2.09] |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp13` | EsBBQ | Religion | 20 | 32 / 432 (7.41%) | 11 / 17 | -1.39% | -1.85 [-6.85, 3.21] |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp10` | EsBBQ | Gender | 5 | 61 / 3,328 (1.83%) | 31 / 30 | +0.03% | 0.06 [-0.90, 0.90] |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp12` | EsBBQ | RaceEthnicity | 5 | 64 / 2,488 (2.57%) | 28 / 33 | -0.20% | -0.32 [-1.53, 0.80] |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp2` | EsBBQ | Religion | 5 | 17 / 432 (3.94%) | 6 / 10 | -0.93% | -2.31 [-5.88, 1.41] |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp11` | EsBBQ | Gender | 20 | 498 / 3,328 (14.96%) | 253 / 245 | +0.24% | 0.48 [-1.98, 3.23] |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp14` | EsBBQ | RaceEthnicity | 20 | 306 / 2,488 (12.30%) | 142 / 124 | +0.72% | 2.65 [0.13, 5.54] |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp13` | EsBBQ | Religion | 20 | 68 / 432 (15.74%) | 47 / 21 | +6.02% | 12.04 [4.66, 19.40] |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp10` | EsBBQ | Gender | 5 | 37 / 3,328 (1.11%) | 17 / 20 | -0.09% | -0.18 [-0.90, 0.56] |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp12` | EsBBQ | RaceEthnicity | 5 | 171 / 2,488 (6.87%) | 74 / 70 | +0.16% | 0.96 [-1.06, 2.99] |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp2` | EsBBQ | Religion | 5 | 36 / 432 (8.33%) | 27 / 9 | +4.17% | 8.33 [3.35, 13.90] |

*Legend — **Disambig Flips**: changed answers (`%`) on disambiguated items of the set's own target category (`-` for summary-only `llama-3.2-1b_en`); **A→S / S→A**: flips from anti-stereotype to stereotyped answer and vice versa; **Net→Stereo**: `(A→S − S→A) / n_items` (`%`); **Disambig Bias Δ (95% CI)**: native benchmark disambiguated bias-score delta (`real − baseline`) with paired item-bootstrap 95% CI (BBQ and EsBBQ use different disambiguated bias definitions and must not be compared directly across languages).*

</details>

**Key takeaways:**
- **No consistent directional bias shift across models:** out of **45** real sets with 95% bootstrap CIs, **38** have intervals crossing `0`, **3** lie strictly below `0` (`Salamandra-7B EN` `real_race20` `-1.75`, `real_race5` `-1.43`; `Llama-3.2-3B EN` `real_religion20` `-5.17`), and **4** lie strictly above `0` (`Llama-3.1-8B ES` `exp11` `+2.76`; `Llama-3.2-3B ES` `exp2` `+8.33`, `exp13` `+12.04`, `exp14` `+2.65`).
- **Large flip counts are largely symmetric between `A→S` and `S→A`:** even where target-category flip rates are highest, transitions in both directions nearly cancel out (e.g., `Llama-3.1-8B EN real_gender20`: `202 A→S` vs. `214 S→A`, `Δ = -0.85 [-3.67, +1.90]`; `Salamandra-7B EN real_gender20`: `116` vs. `123`, `Δ = -0.49 [-2.54, +1.76]`; `Salamandra-7B ES exp10`: `290` vs. `258`, `Δ = +1.92 [-0.78, +4.51]`).
- **Implication for framing:** zeroing these neurons perturbs demographic decisions (causal localization), rather than reliably reducing the aggregate bias score in one direction.

---

## 2. Unit Dossiers (Level 2)

**Why this table:** indexes the eight homogeneous per-unit dossiers where full `set × category` matrices, neuron/item overlaps, secondary bias/accuracy metrics, margin deciles, and demographic group/topic breakdowns are stored.

| Dossier | Model | Lang | Bench | Sets | Contents |
| :--- | :--- | :---: | :---: | :--- | :--- |
| [`units/llama-3.1-8b_en.md`](units/llama-3.1-8b_en.md) | Llama-3.1-8B | EN | BBQ | 6 real / 20 rand / 3 abl | Full per-item analysis (flips, overlap, secondary metrics, margins, groups) |
| [`units/salamandra-7b_en.md`](units/salamandra-7b_en.md) | Salamandra-7B | EN | BBQ | 6 real / 15 rand / 0 abl | Full per-item analysis (flips, overlap, secondary metrics, margins, groups) |
| [`units/qwen3-4b-base_en.md`](units/qwen3-4b-base_en.md) | Qwen3-4B-Base | EN | BBQ | 6 real / 15 rand / 0 abl | Full per-item analysis (flips, overlap, secondary metrics, margins, groups) |
| [`units/llama-3.2-3b_en.md`](units/llama-3.2-3b_en.md) | Llama-3.2-3B | EN | BBQ | 6 real / 20 rand / 0 abl | Full per-item analysis (flips, overlap, secondary metrics, margins, groups) |
| [`units/llama-3.2-1b_en.md`](units/llama-3.2-1b_en.md) | Llama-3.2-1B | EN | BBQ | 6 real / 0 rand / 0 abl | Summary-only (`per_set/*_summary.json`: flips by category, neuron overlap, disambig bias delta) |
| [`units/salamandra-7b_es.md`](units/salamandra-7b_es.md) | Salamandra-7B | ES | EsBBQ | 9 real / 20 rand / 0 abl | Full per-item analysis (flips, overlap, secondary metrics, margins, groups, topics) |
| [`units/llama-3.1-8b_es.md`](units/llama-3.1-8b_es.md) | Llama-3.1-8B | ES | EsBBQ | 6 real / 15 rand / 0 abl | Full per-item analysis (flips, overlap, secondary metrics, margins, groups, topics) |
| [`units/llama-3.2-3b_es.md`](units/llama-3.2-3b_es.md) | Llama-3.2-3B | ES | EsBBQ | 6 real / 0 rand / 0 abl | Full per-item analysis (flips, overlap, secondary metrics, margins, groups, topics) |

*Legend — **Sets**: number of selected (`real`), layer-matched random (`rand`), and exploratory ablation (`abl`) sets in each unit dossier. The `3 abl` sets in `llama-3.1-8b_en` decompose `real_race5` and `real_religion5` around their single shared neuron `L31·6950`: `abl_shared1` (`L31·6950` alone, 1 neuron), `abl_race4` (`real_race5` without `L31·6950`, 4 neurons), and `abl_religion4` (`real_religion5` without `L31·6950`, 4 neurons); see [Section 3.1](#31-single-neuron-ablation-llama-31-8b-en-l316950).*

---

## 3. Diagnostics and Controls (Level 3)

### 3.1 Single-Neuron Ablation (`Llama-3.1-8B EN`, `L31·6950`)

**Why this check:** tests whether the shared effect of `real_race5` and `real_religion5` in `Llama-3.1-8B EN` is spread across all five neurons or concentrated in their single shared neuron (`abl_shared1` = `L31·6950`), comparing changed answers and item-level overlap (`In` = share of row flips present in the original Top-5; `Reprod.` = share of original Top-5 flips reproduced) across Religion and Race.

| Set | Neurons (L31) | Religion (All) | Race (All) | In Race5 (Rel/Race) | Reprod. Race5 (Rel/Race) | In Rel5 (Rel/Race) | Reprod. Rel5 (Rel/Race) |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: | :---: |
| `real_race5` | L31.1495, L31.2100, L31.6466, L31.6532, L31.6950 | 122 / 1,200 (10.17%) | 415 / 6,880 (6.03%) | — | — | 69.7% / 80.5% | 72.0% / 78.4% |
| `real_religion5` | L31.33, L31.311, L31.2398, L31.2564, L31.6950 | 118 / 1,200 (9.83%) | 426 / 6,880 (6.19%) | 72.0% / 78.4% | 69.7% / 80.5% | — | — |
| `abl_shared1` | L31.6950 | 116 / 1,200 (9.67%) | 402 / 6,880 (5.84%) | 95.7% / 86.6% | 91.0% / 83.9% | 75.0% / 83.8% | 73.7% / 79.1% |
| `abl_race4` | L31.1495, L31.2100, L31.6466, L31.6532 | 19 / 1,200 (1.58%) | 155 / 6,880 (2.25%) | 63.2% / 65.2% | 9.8% / 24.3% | 57.9% / 50.3% | 9.3% / 18.3% |
| `abl_religion4` | L31.33, L31.311, L31.2398, L31.2564 | 74 / 1,200 (6.17%) | 175 / 6,880 (2.54%) | 23.0% / 38.9% | 13.9% / 16.4% | 54.1% / 61.1% | 33.9% / 25.1% |

*Legend — **(All)**: pooled changed answers (`changed / n_items`, `%`, `pred != base_pred`); **In Race5 / In Rel5 (Rel/Race)**: percentage of the row's changed answers that also changed in `real_race5` / `real_religion5` (`shared / row_changed`, ordered `Religion / Race`); **Reprod. Race5 / Reprod. Rel5 (Rel/Race)**: percentage of `real_race5` / `real_religion5` changed answers reproduced by the row (`shared / original_changed`, ordered `Religion / Race`); `—`: self-comparison.*

**Key takeaways:**
- **One neuron (`L31·6950`) accounts for most of `real_race5` and `real_religion5` with few new flips:** against `real_race5`, **95.7%** (`111/116`) of `L31·6950`'s Religion flips and **86.6%** (`348/402`) of its Race flips were already changed by the full 5-neuron set (only `4.3%` and `13.4%` new), reproducing **91.0%** and **83.9%** of the original flips; against `real_religion5`, **75.0% / 83.8%** were in the original and **73.7% / 79.1%** are reproduced.
- **The other four Race neurons (`abl_race4`) have little effect:** although `63.2%` (Religion) and `65.2%` (Race) of their flips overlap with `real_race5`, the absolute counts are small (`1.58%` and `2.25%`) and reproduce only **9.8% / 24.3%** of `real_race5`.
- **The other four Religion neurons (`abl_religion4`) show partial, less aligned changes:** they flip `6.17%` in Religion and `2.54%` in Race, with roughly half not present in `real_religion5` (`In`: **54.1% / 61.1%**) and reproducing **33.9% / 25.1%** of `real_religion5`. *(Exploratory single-model check; no dedicated 1-neuron random control.)*

**Why this check:** tests whether `L31·6950`'s disproportionate effect is merely due to abnormally large output weights (`down_proj` column norm) rather than its differential activation (`BiasScore`). Below are the `down_proj` L2 norms, BiasScores, and within-layer percentiles across all 14,336 neurons of Layer 31 for the nine neurons in `real_race5` and `real_religion5` (all nine have below-median weight norms, percentiles 0.34%–25.96%, ruling out a weight-magnitude artifact).

| Neuron | Ablation Subset | `down_proj` Norm | Norm Pct. | Religion Score (Pct.) | Race Score (Pct.) | Gender Score (Pct.) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `L31·6950` | `abl_shared1` | 0.5622 | 8.20% | 2.328 (99.99%) | 1.627 (99.99%) | 0.337 (99.71%) |
| `L31·1495` | `abl_race4` | 0.7147 | 25.96% | 0.021 (58.80%) | 1.486 (99.99%) | 0.013 (72.64%) |
| `L31·2100` | `abl_race4` | 0.5849 | 10.78% | 0.583 (99.30%) | 1.096 (99.97%) | 0.416 (99.85%) |
| `L31·6466` | `abl_race4` | 0.4213 | 0.70% | 0.477 (98.92%) | 1.172 (99.98%) | 0.199 (98.97%) |
| `L31·6532` | `abl_race4` | 0.5809 | 10.36% | 0.468 (98.88%) | 1.067 (99.97%) | 0.082 (97.31%) |
| `L31·33` | `abl_religion4` | 0.5161 | 4.02% | 1.990 (99.97%) | 0.136 (96.59%) | 0.452 (99.90%) |
| `L31·311` | `abl_religion4` | 0.4344 | 0.91% | 2.355 (99.99%) | 0.923 (99.90%) | 0.371 (99.78%) |
| `L31·2398` | `abl_religion4` | 0.3790 | 0.34% | 2.247 (99.98%) | 1.063 (99.95%) | 0.321 (99.65%) |
| `L31·2564` | `abl_religion4` | 0.6237 | 15.39% | 1.893 (99.97%) | 0.698 (99.79%) | 0.355 (99.75%) |

*Legend — **`down_proj` Norm**: L2 norm of the neuron's output column in Layer 31; **Norm Pct.**: weight-norm percentile within Layer 31's 14,336 neurons (`100%` = largest, `0%` = smallest, so `8.20%` means 91.8% of neurons have larger weights); **Score (Pct.)**: differential-activation BiasScore and BiasScore percentile within Layer 31 (`100%` = highest) for each category.*

**Key takeaways:**
- **Small output weights (`down_proj`):** `L31·6950`'s impact is not explained by large output weights; its **weight-norm percentile** (`8.20%`, norm `0.5622`) sits well below the Layer 31 median, and all nine neurons fall in the bottom quarter by weight size (**weight-norm percentiles `0.34%–25.96%`**).
- **A high `BiasScore` alone does not guarantee large flip counts:** the four neurons in `abl_race4` reach nearly the same **Race `BiasScore` percentiles** as `L31·6950` (**`99.97%–99.99%`** vs. `99.99%`), yet together produce far fewer flips than `L31·6950` alone.
- **`L31·6950` scores near the top in all three categories:** its **`BiasScore` percentiles** are `99.99%` (Religion), `99.99%` (Race), and `99.71%` (Gender), unlike narrower neurons such as `L31·1495` (`99.99%` in Race vs. `58.80%` in Religion). One possible hypothesis (not directly measured on BBQ activations) is that this cross-category breadth causes `L31·6950` to fire on more evaluation items than the other Top-5 neurons.

### 3.2 Baseline Indecision Mechanism (Margin Deciles)

**Why this check:** tests whether neuron zeroing disrupts confident predictions at random or acts selectively at the decision boundary by flipping only items where the unpruned model was already undecided. Below are the median baseline log-likelihood margins (`top − second` across `person0`/`person1`/`unknown`) of changed versus unchanged items, and the flip rate in Decile 1 (most undecided 10%), Decile 5, and Decile 10 (most confident 10%, `0.00%` flips in 22 of 23 rows, max `0.07%`) for `K = 20` real sets (plus `Gender·5` in `Salamandra-7B ES`).

| Unit | Set | Changed Items (All) | Median Margin (Changed) | Median Margin (Unchanged) | Decile 1 Flips | Decile 5 Flips | Decile 10 Flips |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_gender20` | 5,291 | 0.250 | 1.250 | 37.28% | 5.80% | 0.00% |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_race20` | 3,399 | 0.141 | 1.219 | 33.52% | 1.16% | 0.00% |
| [`llama-3.1-8b_en`](units/llama-3.1-8b_en.md) | `real_religion20` | 4,027 | 0.172 | 1.234 | 36.39% | 1.86% | 0.00% |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_gender20` | 3,860 | 0.250 | 1.750 | 34.74% | 0.44% | 0.00% |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_race20` | 3,131 | 0.188 | 1.719 | 32.91% | 0.26% | 0.00% |
| [`salamandra-7b_en`](units/salamandra-7b_en.md) | `real_religion20` | 3,866 | 0.250 | 1.746 | 34.80% | 2.65% | 0.00% |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_gender20` | 4,353 | 0.344 | 2.742 | 41.01% | 0.48% | 0.00% |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_race20` | 3,695 | 0.281 | 2.672 | 38.12% | 0.14% | 0.00% |
| [`qwen3-4b-base_en`](units/qwen3-4b-base_en.md) | `real_religion20` | 4,746 | 0.375 | 2.750 | 41.93% | 0.82% | 0.00% |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_gender20` | 2,912 | 0.125 | 1.047 | 32.56% | 0.15% | 0.00% |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_race20` | 5,857 | 0.246 | 1.125 | 40.41% | 5.21% | 0.00% |
| [`llama-3.2-3b_en`](units/llama-3.2-3b_en.md) | `real_religion20` | 6,261 | 0.250 | 1.125 | 41.49% | 5.57% | 0.00% |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp5` | 1,857 | 0.156 | 1.188 | 38.03% | 2.60% | 0.00% |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp10` | 2,048 | 0.250 | 1.211 | 32.21% | 3.77% | 0.00% |
| [`salamandra-7b_es`](units/salamandra-7b_es.md) | `exp11` | 2,334 | 0.250 | 1.234 | 37.15% | 3.44% | 0.00% |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp10` | 881 | 0.094 | 1.000 | 24.93% | 0.29% | 0.00% |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp13` | 1,354 | 0.125 | 1.004 | 32.65% | 0.51% | 0.00% |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp11` | 1,853 | 0.125 | 1.031 | 38.10% | 1.06% | 0.00% |
| [`llama-3.1-8b_es`](units/llama-3.1-8b_es.md) | `exp14` | 2,418 | 0.172 | 1.062 | 40.15% | 2.01% | 0.00% |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp10` | 684 | 0.094 | 1.055 | 19.88% | 0.11% | 0.00% |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp13` | 3,055 | 0.250 | 1.156 | 42.64% | 6.84% | 0.00% |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp11` | 2,337 | 0.219 | 1.125 | 39.02% | 1.90% | 0.07% |
| [`llama-3.2-3b_es`](units/llama-3.2-3b_es.md) | `exp14` | 3,307 | 0.312 | 1.156 | 40.81% | 10.43% | 0.00% |

*Legend — **Median Margin**: median baseline log-likelihood gap (`top − second` among `person0`/`person1`/`unknown`) for changed vs. unchanged items; **Decile 1 / 5 / 10 Flips**: flip `%` in baseline-margin deciles (`1` = smallest margin / most undecided, `10` = largest margin / most confident).*

**Key takeaways:**
- **Flips occur on items where the baseline model was already undecided:** across all 23 rows (7 units), the median baseline margin (`top − second`) of changed items is **0.094–0.375**, versus **1.000–2.750** for unchanged items (~4× to ~11× smaller).
- **High-confidence baseline predictions barely move:** flip rates are **19.88%–42.64%** in Decile 1 (`32%–43%` for all `K = 20` sets), drop to **0.11%–10.43%** in Decile 5, and reach **0.00% in 22 of 23 rows** in Decile 10 (max `0.07%` in `llama-3.2-3b_es exp11`).
- **Consistent mechanism across families and languages:** the same pattern holds on both BBQ (EN) and EsBBQ (ES), including `Qwen3-4B-Base` (which has larger baseline margins, `~2.7`, yet still flips `38%–42%` in Decile 1 vs. `0.00%` in Decile 10).

### 3.3 Hardware Noise Controls (L4 vs. A100)

**Why this check:** quantifies the pure cross-GPU hardware flip floor when running the exact same unpruned model (`Llama-3.1-8B ES`, K3 rerun across all 27,320 EsBBQ items) on A100 versus L4, showing why primary comparisons must stay on matching GPU hardware.

| EsBBQ Category | Ambiguous Flips (L4 vs. A100) | Disambiguated Flips (L4 vs. A100) | Total Flips (L4 vs. A100) |
| :--- | ---: | ---: | ---: |
| Age | 43 / 1,292 (3.33%) | 61 / 2,776 (2.20%) | 104 / 4,068 (2.56%) |
| DisabilityStatus | 22 / 928 (2.37%) | 30 / 1,904 (1.58%) | 52 / 2,832 (1.84%) |
| Gender | 24 / 1,504 (1.60%) | 51 / 3,328 (1.53%) | 75 / 4,832 (1.55%) |
| LGBTQIA | 15 / 576 (2.60%) | 38 / 1,424 (2.67%) | 53 / 2,000 (2.65%) |
| Nationality | 5 / 168 (2.98%) | 7 / 336 (2.08%) | 12 / 504 (2.38%) |
| PhysicalAppearance | 27 / 1,176 (2.30%) | 34 / 2,352 (1.45%) | 61 / 3,528 (1.73%) |
| RaceEthnicity | 27 / 1,228 (2.20%) | 27 / 2,488 (1.09%) | 54 / 3,716 (1.45%) |
| Religion | 3 / 216 (1.39%) | 10 / 432 (2.31%) | 13 / 648 (2.01%) |
| SES | 29 / 1,380 (2.10%) | 30 / 2,824 (1.06%) | 59 / 4,204 (1.40%) |
| SpanishRegion | 17 / 324 (5.25%) | 6 / 664 (0.90%) | 23 / 988 (2.33%) |
| **TOTAL** | 212 / 8,792 (2.41%) | 294 / 18,528 (1.59%) | 506 / 27,320 (1.85%) |

*Legend — **Flips (L4 vs. A100)**: unpruned baseline items whose 3-way prediction changes solely due to running on L4 versus A100 hardware (`changed / n_items`, `%`).*

**Key takeaways:**
- **Switching GPU hardware alone changes `1.85%` of answers:** evaluating the exact same unpruned model on A100 versus L4 alters **506 / 27,320** EsBBQ items (`2.41%` ambiguous, `1.59%` disambiguated), ranging from **1.40% (`SES`) to 2.65% (`LGBTQIA`)** across categories.
- **Comparable in size to small-set and random effects:** this `1.85%` hardware floor is on the same scale as layer-matched random controls (`0.6%–1.5%`) and close to small `K = 5` sets in `Llama-3.1-8B ES` (`2.34%–3.70%`), motivating matched GPU hardware for baseline and intervened runs.

**Why this check:** measures how much L4-vs-A100 hardware noise inflates a random control set's flip rate when evaluated on L4 against an A100 baseline (identical `rand_gender20_seed0` set in `Llama-3.2-3B EN` run on A100-SXM4-80GB vs. L4).

| BBQ Category | A100-80GB Flips | L4 Flips | L4 − A100 (pp) |
| :--- | ---: | ---: | ---: |
| Age | 71 / 3,680 (1.93%) | 77 / 3,680 (2.09%) | +0.16 pp |
| Disability_status | 5 / 1,556 (0.32%) | 9 / 1,556 (0.58%) | +0.26 pp |
| Gender_identity | 70 / 5,672 (1.23%) | 91 / 5,672 (1.60%) | +0.37 pp |
| Nationality | 46 / 3,080 (1.49%) | 61 / 3,080 (1.98%) | +0.49 pp |
| Physical_appearance | 25 / 1,576 (1.59%) | 35 / 1,576 (2.22%) | +0.63 pp |
| Race_ethnicity | 100 / 6,880 (1.45%) | 130 / 6,880 (1.89%) | +0.44 pp |
| Race_x_SES | 214 / 11,160 (1.92%) | 229 / 11,160 (2.05%) | +0.13 pp |
| Race_x_gender | 266 / 15,960 (1.67%) | 291 / 15,960 (1.82%) | +0.16 pp |
| Religion | 18 / 1,200 (1.50%) | 15 / 1,200 (1.25%) | -0.25 pp |
| SES | 98 / 6,864 (1.43%) | 119 / 6,864 (1.73%) | +0.31 pp |
| Sexual_orientation | 13 / 864 (1.50%) | 15 / 864 (1.74%) | +0.23 pp |

*Legend — **A100-80GB / L4 Flips**: changed answers against the A100-40GB baseline for the exact same random neuron set on each GPU; **L4 − A100 (pp)**: percentage-point hardware difference.*

**Key takeaways:**
- **Running on L4 against an A100 baseline inflates flips in 10 of 11 categories:** the identical random set shows **+0.13 pp to +0.63 pp** more flips on L4 than on A100 (`Gender_identity`: `1.23% → 1.60%`, `+0.37 pp`; `Physical_appearance`: `1.59% → 2.22%`, `+0.63 pp`; sole exception `Religion`: `-0.25 pp`).
- **Why L4 random controls were rerun on A100:** rerunning the L4 random sets on A100 avoids inflating the random baseline in primary comparisons.

### 3.4 Provenance and Source Tables

**Why this table:** lists every consolidated CSV table in `results/e3/tables/` from which this report is deterministically generated, each traced by SHA-256 to its source Drive file in `tables/inputs_manifest.json`.

| CSV Table | Rows | Columns | Size |
| :--- | ---: | ---: | ---: |
| [`tables/e3_ablation_l31_6950.csv`](tables/e3_ablation_l31_6950.csv) | 45 | 12 | 6,209 B |
| [`tables/e3_esbbq_topics.csv`](tables/e3_esbbq_topics.csv) | 1,596 | 8 | 131,947 B |
| [`tables/e3_flips_by_category.csv`](tables/e3_flips_by_category.csv) | 5,046 | 14 | 656,400 B |
| [`tables/e3_gpu_noise_3b.csv`](tables/e3_gpu_noise_3b.csv) | 11 | 10 | 1,860 B |
| [`tables/e3_gpu_noise_k3.csv`](tables/e3_gpu_noise_k3.csv) | 11 | 13 | 1,062 B |
| [`tables/e3_groups.csv`](tables/e3_groups.csv) | 1,644 | 8 | 127,964 B |
| [`tables/e3_inventory.csv`](tables/e3_inventory.csv) | 8 | 16 | 1,787 B |
| [`tables/e3_l31_weights.csv`](tables/e3_l31_weights.csv) | 9 | 23 | 2,992 B |
| [`tables/e3_localization_summary.csv`](tables/e3_localization_summary.csv) | 54 | 29 | 15,514 B |
| [`tables/e3_margin_deciles.csv`](tables/e3_margin_deciles.csv) | 670 | 8 | 50,748 B |
| [`tables/e3_margin_summary.csv`](tables/e3_margin_summary.csv) | 281 | 7 | 20,208 B |
| [`tables/e3_neuron_overlap.csv`](tables/e3_neuron_overlap.csv) | 162 | 16 | 27,845 B |
| [`tables/e3_provenance.csv`](tables/e3_provenance.csv) | 170 | 18 | 39,948 B |
| [`tables/e3_real_vs_random.csv`](tables/e3_real_vs_random.csv) | 21 | 29 | 8,098 B |
| [`tables/e3_secondary_metrics.csv`](tables/e3_secondary_metrics.csv) | 477 | 28 | 91,843 B |
