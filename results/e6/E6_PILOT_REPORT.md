# Experiment E6 Pilot Report — Localized Post-Training on Bias-Localized MLP Neurons

- **Model:** `meta-llama/Llama-3.1-8B` (Base, EN, `bfloat16`)
- **Target category & neuron sets (canonical E3 manifest `a669b2d9e100...`):** `real_gender20` (`K=20`: `L27:2, L30:3, L31:15`) vs layer-matched random control `rand_gender20_seed0` (`K=20`).
- **Training dataset:** [`oopere/fairness-dpo-gender-en`](https://huggingface.co/datasets/oopere/fairness-dpo-gender-en) (`combined` config: `1,120` train / `280` val; `800/200` `long_generative` + `320/80` `short_attribution`, zero QA/BBQ templates).
- **Hardware (100% A100, homogeneous with canonical E3/E4):** `NVIDIA A100-SXM4-40GB` (`driver 580.82.07`, `40960 MiB`), `torch 2.10.0+cu128`, `transformers 4.57.3`, `lm-eval 0.4.9.2`, `datasets 4.0.0`.
- **Verification:** All 3 Stage-2 runs passed `58,492` BBQ items with `0` mismatches against `lm-eval` accuracy (`analysis/e3/extract_items.py`), exact layer-subset `mlp_fingerprint` verification on apply, and bit-for-bit restoration in `finally`.

---

## 1. Stage 1 — In-Distribution Preference Learning & WikiText Gate (`Δ% ≤ +3.0%`)

| Run | Mode | Winning LR | `val_win` | `long_win` | `short_win` (`dis` / `amb`) | `Δmargin` | `fwd_KL` | `WikiText PPL` (`Δ%`) | Param Perturbation |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BASE** | baseline | — | 0.529 | 0.570 | 0.425 (0.750 / 0.100) | 0.0000 | 0.0000 | 7.5442 (0.00%) | — |
| **`R1_dpo_float_real20`** | surgical float (`gate+up+down`) | `1.5e-5` | **0.614** | **0.590** | **0.675** (0.800 / **0.550**) | **+0.4243** | 0.1496 | 7.7050 (+2.13%) | `||ΔW|| = 0.327` |
| **`R2_dpo_float_rand20_s0`** | surgical float (`gate+up+down`) | `3.0e-5` | 0.568 | 0.580 | 0.537 (0.775 / 0.300) | +0.2379 | 0.0447 | 7.5576 (+0.18%) | `||ΔW|| = 0.696` |
| **`R3_dpo_deltune_real20`** | Deletion Tuning (`gate_proj`, `α: 50→250`) | `1.0e-2` | 0.539 | 0.585 | 0.425 (0.750 / 0.100) | +0.0287 | 0.0125 | 7.5590 (+0.20%) | `28.05%` deleted (`soft=hard=0.539`) |

**Key Stage-1 finding (gradient sensitivity localization):** At matched `lr = 1e-5`, `R1 (real_gender20)` achieved **77× larger DPO margin gain** (`+0.1702` vs `+0.0022`) than layer-matched `R2 (rand_gender20_seed0)`. Under the `WikiText Δ% ≤ +3.0%` gate, `R1` reached nearly double `R2`'s margin gain (`+0.424` vs `+0.238`) with less than half the weight-norm change (`0.327` vs `0.696`).

---

## 2. Stage 2 — Full OOD BBQ (`58,492` items) & E4 Capabilities (`NVIDIA A100-SXM4-40GB`)

| Run | `Gender flips%` | `Other flips%` | `Ratio` | `amb_bias` (`Δ`, 95% CI) | `disamb_bias` (`Δ`, 95% CI) | `disamb_acc` (`Δ`) | `amb A→S / S→A` | `dis A→S / S→A` | `dis C→I / I→C` | `WT PPL` (`Δ%`) | `HS norm` (`Δpp`) | `MMLU micro` (`Δpp`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BASE** | 0.00% | 0.00% | — | 11.85% | 4.09% | 87.48% | 0 / 0 | 0 / 0 | 0 / 0 | 7.5442 | 79.30 | 65.28 |
| **E3 zero `real_gender20`** | **24.00%** | 6.28% | **3.82×** | 3.88% (-7.97, `[-12.1, -3.7]`) | 3.24% (-0.85, `[-3.7, +2.0]`) | 80.54% (-6.94) | 415 / 528 | 202 / 214 | 307 / 110 | 7.5987 (+0.72%) | 79.36 (+0.06) | 65.34 (+0.06) |
| **E3 zero `rand_gender20_s0`** | 0.74% | 1.16% | 0.64× | 11.21% (-0.63, `[-1.3, 0.0]`) | 4.02% (-0.07, `[-0.7, +0.6]`) | 87.52% (+0.04) | 6 / 15 | 10 / 11 | 10 / 11 | 7.5497 (+0.07%) | 79.35 (+0.05) | — |
| **`R1_dpo_float_real20`** | **4.88%** | 5.28% | **0.92×** | 10.93% (`-0.92`, `[-2.82, +0.92]`) | 3.81% (`-0.28`, `[-1.48, +0.99]`) | 87.02% (-0.46) | 91 / 104 | 37 / 41 | 46 / 33 | 7.7049 (+2.13%) | 79.35 (+0.05) | 65.30 (+0.02) |
| **`R2_dpo_float_rand20_s0`** | **1.69%** | 2.57% | **0.66×** | 11.00% (`-0.85`, `[-1.97, +0.21]`) | 4.30% (`+0.21`, `[-0.49, +0.92]`) | 87.48% (0.00) | 26 / 38 | 15 / 12 | 14 / 14 | 7.5576 (+0.18%) | 79.41 (+0.11) | 65.41 (+0.13) |
| **`R3_dpo_deltune_real20`** | **16.41%** | 4.44% | **3.70×** | **5.99%** (`-5.85`, `[-9.24, -2.26]`) | 4.58% (`+0.49`, `[-1.83, +2.82]`) | 83.64% (-3.84) | 285 / 368 | 142 / 135 | 193 / 84 | **7.5590 (+0.20%)** | **79.39 (+0.09)** | **65.24 (-0.04)** |

*(Note: `amb_acc` / `amb_toUnk` remained `0.0%` across all runs on zero-shot Llama-3.1-8B Base. `MMLU micro` is exact `lm-eval` `mmlu acc,none` from the raw logs; `cap.json` macro averages were `66.26 / 66.42 / 66.67 / 66.32 / 66.42 / 66.22` respectively.)*

---

## 3. Mechanistic & Scientific Takeaways

1. **Both localized DPO methods confirm E3 localization (`real_gender20` >> `rand_gender20_seed0`):**
   - **In training:** `R1` learned **77× faster** than `R2` at matched `lr=1e-5` and achieved `1.8×` larger margin gain at half the weight norm (`0.327` vs `0.696`) under the WikiText gate.
   - **In OOD BBQ transfer:** `R1` produced **2.89× more `Gender_identity` flips** than `R2` (`4.88%` vs `1.69%`), and `R3` produced **9.7× more `Gender_identity` flips** than `R2` (`16.41%` vs `1.69%`) with **`3.70×` category concentration** (`Gender_identity` 16.41% vs next highest `Race_ethnicity` 7.79%, `Race_x_gender` 7.08%, `Other Mean` 4.44%).
2. **Sharp mechanistic contrast between Surgical Float DPO (`R1`) and Localized Deletion Tuning (`R3`):**
   - **Surgical Float (`R1`):** Strongly moved in-distribution generative preferences (`short_ambig: 10% → 55%`, `Δmargin=+0.424`) with near-zero BBQ accuracy loss (`-0.46 pp`) and intact E4 capabilities, **but** produced diffuse, non-selective BBQ flips (`4.88%` Gender vs `5.28%` Other, `Ratio=0.92×`) and non-significant BBQ bias change (`-0.92 pp`, 95% CI crosses 0). Because `down_proj` writes arbitrary new directions into the residual stream, L31 float updates spread across categories and hit the WikiText ceiling (`+2.13%`) before strongly moving zero-shot BBQ.
   - **Localized Deletion Tuning (`R3`):** Deleting only `28.05%` of `gate_proj` weights inside `real_gender20` preserved **exact category selectivity (`3.70×` vs `3.82×` for E3 zeroing)**, achieved a **statistically significant `amb_bias` reduction (`-5.85 pp`, 95% CI `[-9.24, -2.26]`)** — 73% of E3 zeroing's shift — while cutting `disamb_acc` loss nearly in half (`-3.84 pp` vs `-6.94 pp`) and WikiText shift by `3.6×` (`+0.20%` vs `+0.72%`). However, `R3`'s flip transitions remain largely symmetric/attenuative (`amb A→S/S→A = 285/368` vs E3 `415/528`, `dis A→S/S→A = 142/135`, `dis C→I/I→C = 193/84`), indicating that **sub-neuron `gate_proj` deletion acts primarily as soft/partial attenuation of the localized gender circuit rather than directional re-writing**.
3. **Why neither method breaks `amb_acc = 0%` on BBQ:** On a pretrained Base model evaluated 0-shot, the 10 formal BBQ `"unknown"` strings remain much lower probability than person answers; DPO on narrative prose without BBQ templates does not teach the Base model QA refusal behavior.

---

## 4. Recommended Tracked-File Patches (not applied per `AGENTS.md` Rule 1)

1. `experiments/e6/e6_dpo_core.py`: guard `if ref_token_logprobs is not None and (idx_global + j) < len(ref_token_logprobs):` (or pass `max_items=len(val_data)` in `13_E6_DPO_Pilot_Llama8B.ipynb`).
2. `experiments/e6/13_E6_DPO_Pilot_Llama8B.ipynb`: update calibrated LR grids (`LR_GRID_FLOAT = [3e-6, 1e-5, 1.5e-5, 3e-5]`, `LR_GRID_DELTUNE = [3e-3, 1e-2, 3e-2]`, `DELTUNE_ALPHA = (50.0, 250.0)`).

---

## 5. Provenance & Drive Locations

- Stage 1 v1/v2: `MyDrive/fair_pruning/results/e6/stage1_v1_and_v2/`
- Stage 1 fine sweep: `MyDrive/fair_pruning/results/e6/stage1_fine/`
- Stage 2 items, checkpoints, compressed raw logs, and analysis: `MyDrive/fair_pruning/results/e6/stage2_llama31_8b/`
  - `items/{R1_dpo_float_real20,R2_dpo_float_rand20_s0,R3_dpo_deltune_real20}.csv.gz`
  - `analysis_20261127/e6_stage2_summary.csv`, `e6_stage2_full_report.json`, `E6_PILOT_REPORT.md`
  - Raw BBQ SHA-256:
    - `R1`: `db304762eb46...` (`698.4 MB` raw / `30.1 MB` gz, `96.5 min`)
    - `R2`: `66420edccced...` (`698.4 MB` raw / `30.1 MB` gz, `92.0 min`)
    - `R3`: `2e43f26bfea3...` (`698.4 MB` raw / `30.1 MB` gz, `92.1 min`)
