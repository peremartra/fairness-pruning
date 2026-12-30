# AGENTS.md — rules for coding agents working in this repository

Repo: `peremartra/fairness-pruning` (paper P0 "Fairness Pruning: Locating Demographic Bias in GLU-MLP Layers via Differential Activations", target **ACL — Anonymous ACL submission**, deadline: January). Owner: Pere Martra. Conversation language with the owner: Spanish. Everything written in the repo (code, docs, reports, final ACL LaTeX): English, **except** the temporary Spanish working draft (`paper/draft_es.md`) used to iterate on sections before translating them to English LaTeX.

## Purpose of the research (read before judging any result)

The paper LOCALIZES bias; it does not reduce it. The primary measure is the percentage of changed answers (`flips_pct`): real neurons vs random neurons of the same layer profile, and concentration of the changes in the target category. BBQ bias score and accuracy are secondary. Never frame a result as "bias reduction" or "cost".

## Canonical Reference Results (use these for all paper tables, figures, and follow-up analyses)

As of **2026-12-30**, all L4-vs-A100 GPU hardware mixing in E3 and E4 has been eliminated, E3 random controls have been expanded to **19 primary A100 comparisons (105 layer-matched random sets, 100% Rank 1)**, and non-contrastive activation + static weight-magnitude controls have been added across all 5 primary units. The single canonical reference datasets for the paper are:

- **E3 (Localization & Interventions):** [`results/e3/`](results/e3/) — master report [`results/e3/E3_RESULTS.md`](results/e3/E3_RESULTS.md), unit dossiers [`results/e3/units/`](results/e3/units/), and verified CSV tables [`results/e3/tables/`](results/e3/tables/) (92 Drive inputs SHA-256 traced in [`results/e3/tables/inputs_manifest.json`](results/e3/tables/inputs_manifest.json)). Covers **19 primary A100 comparisons (105 random sets)**: all 4 EN ≥ 3B models × 3 categories (`Gender·20`, `Race·20`, `Religion·20`), `Salamandra-7B ES` (`Gender·5`, `Gender·20`, `Religion·5`, `Race·5`), and `Llama-3.1-8B ES` (`Gender·20`, `Race·20`, `Religion·20`). Hardware status: all 5 EN units + `Salamandra-7B ES` + `Llama-3.1-8B ES` are **100% A100**; `Llama-3.2-3B ES` is **100% L4** (homogeneous baseline + intervened).
  - Canonical updated Drive folders (superseding earlier folders, which remain on Drive for provenance only):
    - `MyDrive/fair_pruning/results/e3/llama-3.1-8b_en/analysis/20261229_082333_items_with_race20/`
    - `MyDrive/fair_pruning/results/e3/salamandra-7b_en/analysis/20261229_211246_items/`
    - `MyDrive/fair_pruning/results/e3/qwen3-4b-base_en/analysis/20261229_211105_items/`
    - `MyDrive/fair_pruning/results/e3/llama-3.2-3b_en/analysis/20261230_a100_items_3b_all/`
    - `MyDrive/fair_pruning/results/esbbq_zeroed_7b/analysis/20261230_113146_items/`
    - `MyDrive/fair_pruning/results/esbbq_zeroed_llama8b/analysis/20261230_113209_items/` (recomputed against the A100 K3 baseline).
- **E3 Magnitude & Non-Contrastive Activation Controls:** [`results/e3_magnitude_controls/`](results/e3_magnitude_controls/) — report [`results/e3_magnitude_controls/E3_MAGNITUDE_CONTROLS.md`](results/e3_magnitude_controls/E3_MAGNITUDE_CONTROLS.md), consolidated CSVs [`results/e3_magnitude_controls/tables/e3_magnitude_controls_summary.csv`](results/e3_magnitude_controls/tables/e3_magnitude_controls_summary.csv) and [`results/e3_magnitude_controls/tables/e3_magnitude_controls_overlap.csv`](results/e3_magnitude_controls/tables/e3_magnitude_controls_overlap.csv), and SHA-256 manifest [`results/e3_magnitude_controls/tables/inputs_manifest.json`](results/e3_magnitude_controls/tables/inputs_manifest.json). Covers all 5 primary units (`Llama-3.1-8B`, `Salamandra-7B`, `Qwen3-4B-Base`, `Llama-3.2-3B` EN `Gender·20`; `Salamandra-7B` ES `Gender·5` / `exp10`) × 3 layer-matched A100 controls (`top_act_layer_matched`, `top_act_excl_layer_matched`, `weight_matched_layer_matched`).
- **E4 (General Capabilities):** [`results/e4/`](results/e4/) — master report [`results/e4/E4_RESULTS.md`](results/e4/E4_RESULTS.md), unit dossiers [`results/e4/units/`](results/e4/units/), consolidated CSV tables [`results/e4/tables/`](results/e4/tables/), and [`results/e4/e4_capabilities_table.csv`](results/e4/e4_capabilities_table.csv). Hardware status: **20/20** real-vs-random cells are **Matched (A100)** (`216/216` extraction checks with 0 problems; overlays A100 reruns in `MyDrive/fair_pruning/checkpoints_e4_a100_rerun/` and the 2026-11-23 `llama_3.2_3b_en` A100 reruns). Supersedes earlier L4-mixed E4 analysis folders (e.g., `results/e4/analysis/20261115_123154_caps/`).
- **E0 / Bias Path & Baselines:** [`results/figures/bias_path/`](results/figures/bias_path/) (`dominant_layers_summary.csv`, `cross_lingual_overlap*.csv`, `jaccard_topn_absolute.csv`), [`docs/E0_last_layer_checks.md`](docs/E0_last_layer_checks.md), and baseline CSVs [`results/base_models_bbq_results_latest.csv`](results/base_models_bbq_results_latest.csv), [`results/base_models_bbq_rerun_results_latest.csv`](results/base_models_bbq_rerun_results_latest.csv), and [`results/bias-benchmarks-base/base_models_mbbq_results_latest.csv`](results/bias-benchmarks-base/base_models_mbbq_results_latest.csv).
- **E6 (Scoped — `R2`, `R3`, and `R4`; `R1` excluded):** [`results/e6/`](results/e6/) ([`results/e6/tables/e6_bidirectional_summary.csv`](results/e6/tables/e6_bidirectional_summary.csv), [`results/e6/tables/e6_deltune_r4_rand20_summary.csv`](results/e6/tables/e6_deltune_r4_rand20_summary.csv), [`results/e6/E6_BIDIRECTIONAL_PILOT.md`](results/e6/E6_BIDIRECTIONAL_PILOT.md), `results/e6/bbq_bidir_*_analysis.json`, and [`results/e6/deltune_r4_rand20_mask_overlap.json`](results/e6/deltune_r4_rand20_mask_overlap.json)). **Scope restriction:** include **only** `R2` (`rand_gender20_seed0` float control), `R3` (`real_gender20` binary `{0, 1}` Deletion Tuning mask), and `R4` (`rand_gender20_seed0` binary `{0, 1}` Deletion Tuning control — 1-to-1 binary control for `R3`), with `R1` excluded, strictly scoped to (a) justifying why pure zeroing produces destabilization rather than mitigation and (b) framing Future Work. Do not expand E6 into a primary contribution of this ACL paper.
- **Do not use as primary sources:** `results/bias-benchmarks-zeroed/` and `results/capabilities_zeroed/` are legacy early runs superseded by E3/E4.

## Paper Writing Workflow (ACL Revision — 6 Separated Roles)

During the ACL paper-writing phase, work is split across **6 separate roles in separate conversations**, coordinated **exclusively** through lightweight shared state files (do **not** use `.agent_comms/` for paper writing):

- **Shared state files (contracts between roles):**
  - [`paper/experiment_ledger.md`](paper/experiment_ledger.md) — Verified metrics (written exclusively by Role A; Roles B, C, D, and Translation may **only** cite `VERIFIED` entries).
  - [`paper/references.bib`](paper/references.bib) & [`paper/literature_notes.md`](paper/literature_notes.md) — Verified BibTeX entries and literature positioning cards (maintained exclusively by Role E). Roles B, C, and Translation may **only** emit `\cite*` keys present in `paper/references.bib`, and propose missing references via `TODO[NEED-CITE: ...]`.
  - The ACL Auditor role audits the Spanish working draft, the final English LaTeX sections, citations, and the generated figures against `paper/experiment_ledger.md`, `paper/references.bib`, and ACL/ARR requirements.
- **Two-stage drafting workflow (Spanish draft → English Anonymous ACL LaTeX):**
  1. **Stage 1 (Temporary Spanish draft):** [`paper/draft_es.md`](paper/draft_es.md) — Role B drafts and iterates sections in **Spanish** with the owner, citing `[L-XXX]` ledger IDs.
  2. **Stage 2 (Definitive English LaTeX):** `paper/acl_en/<section>.tex` — once a Spanish section is approved and audited, the **Translation Team (`/swarm`)** translates it into cohesive, copy-paste-ready **English LaTeX** for the **Anonymous ACL submission** template using [`paper/translation_glossary.md`](paper/translation_glossary.md). The owner copies finalized sections into the external shared LaTeX project with coauthors.
- **Role rules (local, loaded on demand per conversation):**
  - `.agents/rules/role-data-extractor.md` — Data extraction & verification into `paper/experiment_ledger.md`.
  - `.agents/rules/role-acl-writer.md` — Stage 1 Spanish drafting & surgical revision in `paper/draft_es.md` from `paper/experiment_ledger.md`.
  - `.agents/rules/role-acl-translation.md` — Stage 2 Translation Team (`/swarm`: Chief Translator `gemini-4-carbon-medium` + `traductor-1` `claude-sonnet-5-5-medium` + `traductor-2` `gemini-4-neon-medium`) producing `paper/acl_en/*.tex` and maintaining `paper/translation_glossary.md`.
  - `.agents/rules/role-acl-auditor.md` — Coherence, numerical traceability, citation verification, translation fidelity, figure verification, and Anonymous ACL checklist audit.
  - `.agents/rules/role-acl-figures.md` — Reproducible Python/Jupyter figure generation (`paper/generate_acl_figures.ipynb` → `paper/figures/*.pdf`) from canonical CSVs, cross-checked against `paper/experiment_ledger.md`.
  - `.agents/rules/role-acl-literature.md` — Literature search, paper review, BibTeX verification, and positioning (`paper/references.bib` + `paper/literature_notes.md`), resolving `TODO[NEED-CITE]` requests.
- **Original preprint reference (read-only, on-demand only):** [`reference/arxiv_2607_28319/FairnessPruning_LocatingBias.tex`](reference/arxiv_2607_28319/FairnessPruning_LocatingBias.tex). Never preload the full file into context by default; read only specific sections when explicitly needed, and never modify it. Ignore `reference/arxiv_2607_28319/sn-article.tex` if present.

## Hard rules

1. **Never commit, push, or change git state.** The owner does it. Do not run `git add/commit/push/reset/checkout/stash`. (*unless explicitly requested by the owner)*

1. **Do not modify tracked files** (notebooks, `utils.py`, `analysis/*`, `R1_exp.md`, `README.md`, existing CSVs). New analysis code goes into NEW files; notebook edits are made only in the Colab session copy and reported as an exact diff. If a tracked file must change, ask (see Communication).
2. **Never overwrite or delete anything on Google Drive** (`MyDrive/fair_pruning/...`). If a target file exists and is complete, skip it and say so. If something would overwrite, stop and ask.
3. **Do not invent data, paths or numbers.** If something is missing or ambiguous, ask. A failed assert/check = stop that task and report the full message; never work around it.
4. **Never read, print, copy or upload `.env`.**
5. **GPU:** write "A100" when A100 is meant. Do not substitute another GPU type; if A100 is unavailable, wait or ask. Record `nvidia-smi` name per task.
6. **Do not change any setting that the instructions do not list** (batch sizes, KS, seeds, caps).
7. Do not create files outside `paper/` (for the ACL writing phase), `.agent_comms/` (experimental phase), and output locations explicitly named in the instructions. No scratch files in the repo root.
8. **Measurement consistency:** before any new measurement or analysis, check what was measured before (metric, aggregation, configuration) so that results are comparable.
9. **Surgical edits only on reviewed/audited text (no silent regressions):** When applying audit fixes or editing any document already reviewed by the owner (`paper/draft_es.md`, `paper/acl_en/*.tex`, `paper/experiment_ledger.md`, etc.), modify **only** the exact sentences, table cells, or lines explicitly targeted. **Never** rewrite, rephrase, or polish surrounding text that was not flagged. Always report the exact lines/blocks modified so the owner never has to re-read already-approved text.

## Experimental-Phase Communication (Legacy — git-ignored folder `.agent_comms/`, NOT used for paper writing)

- `INSTRUCTIONS.md` — written by Claude. Read it fully at start and re-read when `ANSWERS.md` changes.
- `STATUS.md` — YOU overwrite it every 15 minutes while working: timestamp (UTC), task id, state (RUNNING / WAITING-ON-ANSWER / BLOCKED / DONE / FAILED), what is running, elapsed time, errors, next step. Also overwrite it immediately when the state changes.
- `QUESTIONS.md` — YOU append one entry per question: `## Q<n> [OPEN] <title>`, date, task id, what you found, the options, your recommendation. Do not edit earlier entries except to mark them `[CLOSED]` once answered.
- `ANSWERS.md` — written by Claude/the owner, `## A<n>` matching `Q<n>`. Never edit it.
- `reports/` — deliverables as files, one per task: `T<id>_<short_name>.md` (what was done, exact commands/cell diffs, files created with Drive path and size, GPU per task, anything unexpected). Reports must be reusable files, not chat text.
- While waiting for an answer, continue with any task that does not depend on it; if none, set state WAITING-ON-ANSWER and poll `ANSWERS.md` every 5 minutes.
- Claude reviews `.agent_comms/` every 30 minutes to detect stalls. A stale `STATUS.md` (older than 20 minutes without WAITING/DONE state) is treated as a stall.