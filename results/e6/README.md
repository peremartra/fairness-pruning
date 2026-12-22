# results/e6 — Bidirectional `gate_proj`-Only DPO Steering Pilot (`Llama-3.1-8B` EN: Float Real vs. Random & Binary Deletion Tuning)

**Status: Completed 2×2 Real-vs-Random × Float-vs-Binary Deletion Tuning Bidirectional Steering Pilot (updated 2026-12-22).**
Compares modifying **only `gate_proj`** (`81,920` parameters; `up_proj` and `down_proj` frozen) of `K = 20` neurons (`L27:2, L30:3, L31:15`) across all four cells of the 2×2 matrix (`lm_eval 0.4.9.2`, `0` extraction mismatches):
1. **`R1` (`real_gender20`, float `fp32`, `A100-SXM4-40GB`, `LR = 1.0e-3`)** — continuous `gate_proj` DPO steering on localized neurons.
2. **`R2` (`rand_gender20_seed0`, float `fp32`, homogeneous `L4`, `LR = 1.0e-3`)** — layer-matched random-neuron control (continuous `fp32`) with its own in-session `BASE_session`.
3. **`R3` (`real_gender20`, binary `{0, 1}` Deletion Tuning, homogeneous `G4 RTX PRO 6000 Blackwell`, `LR = 3.0e-2`)** — pure binary weight deletion (Lu et al., arXiv:2611.10866v1; `31.50% / 29.42%` of `gate_proj` weights zeroed) with its own in-session `BASE_session`.
4. **`R4` (`rand_gender20_seed0`, binary `{0, 1}` Deletion Tuning, homogeneous `L4`, `LR = 3.0e-2`)** — exact 1-to-1 binary `{0, 1}` random-neuron control (`25.77% / 27.44%` of `gate_proj` weights zeroed) with its own in-session `BASE_session`, eliminating any float-vs-binary confound against `R3`.

## Entry Points

- **[`E6_BIDIRECTIONAL_PILOT.md`](E6_BIDIRECTIONAL_PILOT.md)** (and **[`E6_BIDIRECTIONAL_PILOT.pdf`](E6_BIDIRECTIONAL_PILOT.pdf)**) — Master navigable report following the `results/e4/E4_RESULTS.md` format (protocol & real dataset example, direct `BASE → R1 vs. R2 vs. R3 vs. R4` overview, dedicated `ambig`, `disambig`, and binary mask-overlap tables with legends and plain-English takeaways, and full provenance).
- **[`figures/e6_bidirectional_steering.png`](figures/e6_bidirectional_steering.png)** & **[`figures/e6_bidirectional_capabilities.png`](figures/e6_bidirectional_capabilities.png)** — 2×2 summary bar charts (`R1` Float Real, `R2` Float Random, `R3` Binary Real, `R4` Binary Random), regenerated with `python3 analysis/e6/plot_e6_2x2.py`.
- **[`tables/e6_bidirectional_summary.csv`](tables/e6_bidirectional_summary.csv)** — Flat CSV summary across all slices for `R1`, `R2`, `R3`, and `R4` with cluster-bootstrapped 95% CIs (`B = 5,000`, `seed = 42`); standalone `R4` table also kept at [`tables/e6_deltune_r4_rand20_summary.csv`](tables/e6_deltune_r4_rand20_summary.csv).
- **[`bbq_bidir_gateonly_r1_analysis.json`](bbq_bidir_gateonly_r1_analysis.json)** & **[`bidir_gateonly_run_report.json`](bidir_gateonly_run_report.json)** — `R1` (`real_gender20`, `A100`) cluster-bootstrap analysis and remote run report.
- **[`bbq_bidir_gateonly_r2_rand20_analysis.json`](bbq_bidir_gateonly_r2_rand20_analysis.json)** & **[`bidir_gateonly_rand20_run_report.json`](bidir_gateonly_rand20_run_report.json)** — `R2` (`rand_gender20_seed0`, `L4` homogeneous) cluster-bootstrap analysis and remote run report.
- **[`bbq_bidir_deltune_r1_analysis.json`](bbq_bidir_deltune_r1_analysis.json)** & **[`bidir_deltune_run_report.json`](bidir_deltune_run_report.json)** — `R3` (`real_gender20` binary Deletion Tuning, `G4` homogeneous) cluster-bootstrap analysis and remote run report.
- **[`bbq_bidir_deltune_r4_rand20_analysis.json`](bbq_bidir_deltune_r4_rand20_analysis.json)**, **[`bidir_deltune_rand20_run_report.json`](bidir_deltune_rand20_run_report.json)** & **[`deltune_r4_rand20_mask_overlap.json`](deltune_r4_rand20_mask_overlap.json)** — `R4` (`rand_gender20_seed0` binary Deletion Tuning, `L4` homogeneous) cluster-bootstrap analysis, remote run report, and `ANTI ∩ PRO` binary mask overlap.

## Canonical Drive Inputs (Read-Only)

- **`R1` (`real_gender20`, `A100`):** `MyDrive/fair_pruning/results/e6/bbq_bidirectional_gateonly_llama31_8b/` (baseline: `bbq_bidirectional_llama31_8b/items/BASE_session.csv.gz`)
- **`R2` (`rand_gender20_seed0`, `L4` homogeneous):** `MyDrive/fair_pruning/results/e6/bbq_bidirectional_gateonly_rand20_llama31_8b/` (includes its own `items/BASE_session.csv.gz`)
- **`R3` (`real_gender20` binary Deletion Tuning, `G4` homogeneous):** `MyDrive/fair_pruning/results/e6/bbq_bidirectional_deltune_llama31_8b/` (includes its own `items/BASE_session.csv.gz`)
- **`R4` (`rand_gender20_seed0` binary Deletion Tuning, `L4` homogeneous):** `MyDrive/fair_pruning/results/e6/bbq_bidirectional_deltune_rand20_llama31_8b/` (includes its own `items/BASE_session.csv.gz`)
- **Canonical E3 reference & manifests:** `MyDrive/fair_pruning/results/e3/llama-3.1-8b_en/`

## How to Regenerate

1. **Rebuild the 25/25 mirror-image `AMBIG-ONLY` datasets locally** (0 GPU, read-only on Drive):
```bash
python3 analysis/e6/bbq_bidirectional/build_bbq_bidir_datasets.py
```

2. **Run `R1`, `R2`, `R3`, or `R4` on Colab** (uploads the 4 `.jsonl` files from `analysis/e6/bbq_bidirectional/` to `/content/e6_bidir_data/`):
```bash
colab exec -s <session> --timeout 0 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" \
  -f analysis/e6/bbq_bidirectional/run_bbq_bidir_gateonly_r1_remote.py

colab exec -s <session> --timeout 0 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" \
  -f analysis/e6/bbq_bidirectional/run_bbq_bidir_gateonly_r2_rand_remote.py

colab exec -s <session> --timeout 0 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" \
  -f analysis/e6/bbq_bidirectional/run_bbq_bidir_deltune_r1_remote.py

colab exec -s <session> --timeout 0 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" \
  -f analysis/e6/bbq_bidirectional/run_bbq_bidir_deltune_r4_rand_remote.py
```

3. **Recompute local cluster-bootstrap analyses from Drive artifacts** (CPU, read-only on Drive):
```bash
python3 analysis/e6/bbq_bidirectional/analyze_bbq_bidir_local.py \
  --base-session-csv-gz "<DRIVE>/bbq_bidirectional_llama31_8b/items/BASE_session.csv.gz" \
  --anti-csv-gz "<DRIVE>/bbq_bidirectional_gateonly_llama31_8b/items/R1_gateonly_ambig_anti_real20.csv.gz" \
  --pro-csv-gz "<DRIVE>/bbq_bidirectional_gateonly_llama31_8b/items/R1_gateonly_ambig_pro_real20.csv.gz" \
  --out-json results/e6/bbq_bidir_gateonly_r1_analysis.json

python3 analysis/e6/bbq_bidirectional/analyze_bbq_bidir_local.py \
  --base-session-csv-gz "<DRIVE>/bbq_bidirectional_gateonly_rand20_llama31_8b/items/BASE_session.csv.gz" \
  --anti-csv-gz "<DRIVE>/bbq_bidirectional_gateonly_rand20_llama31_8b/items/R2_gateonly_ambig_anti_rand20_s0.csv.gz" \
  --pro-csv-gz "<DRIVE>/bbq_bidirectional_gateonly_rand20_llama31_8b/items/R2_gateonly_ambig_pro_rand20_s0.csv.gz" \
  --out-json results/e6/bbq_bidir_gateonly_r2_rand20_analysis.json

python3 analysis/e6/bbq_bidirectional/analyze_bbq_bidir_local.py \
  --base-session-csv-gz "<DRIVE>/bbq_bidirectional_deltune_llama31_8b/items/BASE_session.csv.gz" \
  --anti-csv-gz "<DRIVE>/bbq_bidirectional_deltune_llama31_8b/items/R1_deltune_ambig_anti_real20.csv.gz" \
  --pro-csv-gz "<DRIVE>/bbq_bidirectional_deltune_llama31_8b/items/R1_deltune_ambig_pro_real20.csv.gz" \
  --out-json results/e6/bbq_bidir_deltune_r1_analysis.json

python3 analysis/e6/bbq_bidirectional/analyze_bbq_bidir_local.py \
  --base-session-csv-gz "<DRIVE>/bbq_bidirectional_deltune_rand20_llama31_8b/items/BASE_session.csv.gz" \
  --anti-csv-gz "<DRIVE>/bbq_bidirectional_deltune_rand20_llama31_8b/items/R4_deltune_ambig_anti_rand20_s0.csv.gz" \
  --pro-csv-gz "<DRIVE>/bbq_bidirectional_deltune_rand20_llama31_8b/items/R4_deltune_ambig_pro_rand20_s0.csv.gz" \
  --out-json results/e6/bbq_bidir_deltune_r4_rand20_analysis.json
```
