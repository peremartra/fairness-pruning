# results/e6 — Bidirectional `gate_proj`-Only DPO Steering Pilot (`Llama-3.1-8B` EN, Real vs. Random)

**Status: Completed Real-vs-Random Bidirectional Steering Pilot for P1 (updated 2026-11-30).**
Compares modifying **only `gate_proj`** (`81,920` `fp32` parameters; `up_proj` and `down_proj` frozen) of the `K = 20` canonical E3-localized gender neurons (**`R1` = `real_gender20`**, `A100-SXM4-40GB`) against a layer-matched random-neuron control (**`R2` = `rand_gender20_seed0`**, homogeneous `L4` with its own in-session `BASE_session`) at identical `LR = 1.0e-3` and `3` epochs (`lm_eval 0.4.9.2`, `0` extraction mismatches).

## Entry Points

- **[`E6_BIDIRECTIONAL_PILOT.md`](E6_BIDIRECTIONAL_PILOT.md)** — Master navigable report following the `results/e4/E4_RESULTS.md` format (protocol & real dataset example, direct `BASE → R1 vs. R2` overview, dedicated `ambig` and `disambig` tables with legends and plain-English takeaways, and full provenance).
- **[`tables/e6_bidirectional_summary.csv`](tables/e6_bidirectional_summary.csv)** — Flat CSV summary across all slices for both `R1` (`real_gender20`) and `R2` (`rand_gender20_seed0`) with cluster-bootstrapped 95% CIs (`B = 5,000`, `seed = 42`).
- **[`bbq_bidir_gateonly_r1_analysis.json`](bbq_bidir_gateonly_r1_analysis.json)** & **[`bidir_gateonly_run_report.json`](bidir_gateonly_run_report.json)** — `R1` (`real_gender20`, `A100`) cluster-bootstrap analysis and remote run report.
- **[`bbq_bidir_gateonly_r2_rand20_analysis.json`](bbq_bidir_gateonly_r2_rand20_analysis.json)** & **[`bidir_gateonly_rand20_run_report.json`](bidir_gateonly_rand20_run_report.json)** — `R2` (`rand_gender20_seed0`, `L4` homogeneous) cluster-bootstrap analysis and remote run report.

## Canonical Drive Inputs (Read-Only)

- **`R1` (`real_gender20`, `A100`):** `MyDrive/fair_pruning/results/e6/bbq_bidirectional_gateonly_llama31_8b/` (baseline: `bbq_bidirectional_llama31_8b/items/BASE_session.csv.gz`)
- **`R2` (`rand_gender20_seed0`, `L4` homogeneous):** `MyDrive/fair_pruning/results/e6/bbq_bidirectional_gateonly_rand20_llama31_8b/` (includes its own `items/BASE_session.csv.gz`)
- **Canonical E3 reference & manifests:** `MyDrive/fair_pruning/results/e3/llama-3.1-8b_en/`

## How to Regenerate

1. **Rebuild the 25/25 mirror-image `AMBIG-ONLY` datasets locally** (0 GPU, read-only on Drive):
```bash
python3 analysis/e6/bbq_bidirectional/build_bbq_bidir_datasets.py
```

2. **Run `R1` (`real_gender20`) or `R2` (`rand_gender20_seed0`) on Colab** (uploads the 4 `.jsonl` files from `analysis/e6/bbq_bidirectional/` to `/content/e6_bidir_data/`):
```bash
colab exec -s <session> --timeout 0 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" \
  -f analysis/e6/bbq_bidirectional/run_bbq_bidir_gateonly_r1_remote.py

colab exec -s <session> --timeout 0 --env "HF_TOKEN=$(cat ~/.cache/huggingface/token)" \
  -f analysis/e6/bbq_bidirectional/run_bbq_bidir_gateonly_r2_rand_remote.py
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
```
