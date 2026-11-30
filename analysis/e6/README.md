# analysis/e6 — Bidirectional `gate_proj`-Only DPO Steering (`Llama-3.1-8B` EN)

Code and datasets for the E6 bidirectional steering pilot comparing canonical E3-localized neurons (`real_gender20`) against layer-matched random neurons (`rand_gender20_seed0`) under `gate_proj`-only surgical DPO (`81,920` `fp32` parameters; `up_proj` and `down_proj` frozen).

## Files

- **[`e6_dpo_core.py`](e6_dpo_core.py)** — Core PyTorch implementation (`SurgicalFloatMLPWrapper`, `DeletionTuningGateWrapper`, reference log-prob precomputation, localized DPO training loop, `mlp_fingerprint` verification, and bit-for-bit restoration).
- **[`test_e6_dpo_core.py`](test_e6_dpo_core.py)** — Unit tests for `e6_dpo_core.py`.
- **[`bbq_bidirectional/`](bbq_bidirectional/)**:
  - `build_bbq_bidir_datasets.py` — Builds the strictly disjoint 25/25 `AMBIG-ONLY` mirror-image datasets (`bbq_ambig_{anti,pro}_{train,val}.jsonl` + `bbq_bidir_split.json`).
  - `run_bbq_bidir_gateonly_r1_remote.py` — Colab A100 runner for **`R1` (`real_gender20`)**, `gate_proj`-only (`epochs=3`, `common_lr=1.0e-3`).
  - `run_bbq_bidir_gateonly_r2_rand_remote.py` — Colab runner for **`R2` (`rand_gender20_seed0`)**, exact 1-to-1 `gate_proj`-only random control (`epochs=3`, `LR=1.0e-3`, homogeneous in-session `BASE_session` on non-A100 GPUs).
  - `run_bbq_bidir_deltune_r1_remote.py` — Colab A100 runner for **Deletion Tuning** (`gate_proj` binary `{0, 1}` mask, approved in `R4`, ready for P1).
  - `run_bbq_bidir_r1_remote.py` — Earlier 1-epoch `gate+up+down` runner (produced canonical A100 `BASE_session.csv.gz` with `0.00%` noise floor).
  - `analyze_bbq_bidir_local.py` — Local CPU cluster-bootstrap analyzer (`B=5,000`, `seed=42`, clustered by `(category, question_index)`).

See [`results/e6/E6_BIDIRECTIONAL_PILOT.md`](../../results/e6/E6_BIDIRECTIONAL_PILOT.md) and [`results/e6/README.md`](../../results/e6/README.md) for full results and regeneration commands.
