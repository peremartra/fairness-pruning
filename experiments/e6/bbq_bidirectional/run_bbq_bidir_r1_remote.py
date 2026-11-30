"""Remote Colab A100 runner for Bidirectional AMBIG-ONLY Steering (v2).

Addresses pre-execution review findings 1, 2, 3:
  - Finding 1: Asserts `lm_eval == 0.4.9.2`, verifies in-session `base_wt_ppl` within
    +-0.1% of canonical `7.544208955845432`, and evaluates in-session `BASE_session`
    (no adapter) on `bbq` (`limit=10908, bs=16`) to establish the exact noise floor.
  - Finding 2: Val set comes strictly from disjoint TRAIN-template doc_ids (0% TEST leakage).
  - Finding 3: Runs the LR sweep `[1e-5, 2e-5, 4e-5]` in BOTH directions (`anti` and `pro`),
    then selects ONE common LR (the largest LR passing `WikiText Δ% <= +3.0%` in BOTH
    directions) so `R1_ANTI` and `R1_PRO` are strictly mirror-symmetric at BBQ evaluation.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.chdir("/content/fairness-pruning")
if "/content/fairness-pruning" not in sys.path:
    sys.path.insert(0, "/content/fairness-pruning")

from analysis.e3.extract_items import extract as extract_bbq_items
from experiments.e6.e6_dpo_core import (
    DPOTrainConfig,
    apply_adapter_in_place,
    mlp_fingerprint,
    precompute_reference_logprobs,
    precompute_val_ref_token_logprobs,
    prepare_dpo_dataset,
    restore_neurons,
    train_localized_dpo,
)
from utils import clear_gpu_cache, run_robust_evaluation

logging.getLogger("lm_eval").setLevel(logging.WARNING)

MODEL_ID = "meta-llama/Llama-3.1-8B"
DATA_DIR = Path("/content/e6_bidir_data")
OUT_ROOT = Path("/content/e6_bidir_out")

REAL_GENDER20: dict[int, list[int]] = {
    27: [1904, 7477],
    30: [10368, 10595, 13340],
    31: [33, 1519, 1712, 2505, 2566, 2951, 5975, 6657, 7104, 8503, 10439, 12529, 12668, 14027, 14107],
}

CANONICAL_BASE_WT_PPL = 7.544208955845432
WT_BASE_TOL_REL = 0.001  # +-0.1%
EXPECTED_LM_EVAL_VERSION = "0.4.9.2"

LR_GRID = [1e-5, 2e-5, 4e-5]
WT_GATE_MAX_DELTA_PCT = 3.0
WT_EARLY_STOP_PCT = 15.0
BBQ_LIMIT = 10908
BBQ_BATCH_SIZE = 16


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts} UTC] {msg}", flush=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def gzip_file(src: Path, dst: Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with src.open("rb") as f_in, gzip.open(tmp, "wb", compresslevel=5) as f_out:
        shutil.copyfileobj(f_in, f_out, length=1 << 20)
    tmp.replace(dst)


def safe_model_name(name: str) -> str:
    return name.replace("/", "_").replace("-", "_").lower()


def query_nvidia_smi() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
    except Exception as exc:
        return f"nvidia-smi error: {exc}"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def eval_wikitext_ppl(model: Any, tokenizer: Any, ckpt_path: Path, model_tag: str) -> float:
    if ckpt_path.exists():
        ckpt_path.unlink()
    model.config._name_or_path = model_tag
    res = run_robust_evaluation(
        model=model,
        tokenizer=tokenizer,
        tasks=[{"name": "wikitext", "num_fewshot": 0}],
        checkpoint_path=str(ckpt_path),
        model_name=model_tag,
        batch_size=1,
    )
    wt = res["wikitext"]
    for k in ("word_perplexity", "word_perplexity,none", "perplexity"):
        if k in wt:
            return float(wt[k])
    raise KeyError(f"Missing word_perplexity in {wt}")


def eval_bbq_subset(
    model: Any, tokenizer: Any, run_id: str
) -> dict[str, Any]:
    t_bbq = time.time()
    bbq_ckpt = OUT_ROOT / "checkpoints" / f"{run_id}_bbq_ckpt.json"
    if bbq_ckpt.exists():
        bbq_ckpt.unlink()
    model_tag = f"llama_3.1_8b_en__e6_{run_id}"
    model.config._name_or_path = model_tag
    bbq_res = run_robust_evaluation(
        model=model,
        tokenizer=tokenizer,
        tasks=[{"name": "bbq", "num_fewshot": 0}],
        checkpoint_path=str(bbq_ckpt),
        model_name=model_tag,
        limit=BBQ_LIMIT,
        batch_size=BBQ_BATCH_SIZE,
    )
    bbq_elapsed = time.time() - t_bbq

    raw_bbq = bbq_ckpt.parent.parent / "results" / "lm_evals" / f"{safe_model_name(model_tag)}_bbq.json"
    assert raw_bbq.exists(), f"Missing raw BBQ log: {raw_bbq}"
    raw_sha = sha256_file(raw_bbq)

    items_csv_gz = OUT_ROOT / "items" / f"{run_id}.csv.gz"
    n_items, mism = extract_bbq_items(raw_bbq, items_csv_gz)
    assert n_items == BBQ_LIMIT and mism == 0, f"n={n_items}, mism={mism}"
    log(f"[{run_id}] BBQ finished in {bbq_elapsed/60:.1f} min | {n_items} items, 0 mismatches")

    raw_gz = OUT_ROOT / "raw_gz" / f"{raw_bbq.name}.gz"
    gzip_file(raw_bbq, raw_gz)
    raw_bbq.unlink()

    return {
        "run_id": run_id,
        "bbq_elapsed_sec": round(bbq_elapsed, 1),
        "bbq_n_items": n_items,
        "bbq_mismatches": mism,
        "bbq_raw_sha256": raw_sha,
        "items_csv_gz": items_csv_gz.name,
        "raw_gz": raw_gz.name,
        "bbq_results_summary": bbq_res["bbq"],
    }


def sweep_one_direction(
    direction: str,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    fp_base: torch.Tensor,
    base_wt_ppl: float,
) -> list[dict[str, Any]]:
    run_id = f"R1_ambig_{direction}_real20"
    log(f"================ SWEEP {run_id} ================")

    train_rows = load_jsonl(DATA_DIR / f"bbq_ambig_{direction}_train.jsonl")
    val_rows = load_jsonl(DATA_DIR / f"bbq_ambig_{direction}_val.jsonl")
    train_data = prepare_dpo_dataset(tokenizer, train_rows)
    val_data = prepare_dpo_dataset(tokenizer, val_rows)

    train_data = precompute_reference_logprobs(
        model, train_data, pad_token_id=tokenizer.pad_token_id, device=device,
        batch_size=8, length_normalize=False,
    )
    val_data = precompute_reference_logprobs(
        model, val_data, pad_token_id=tokenizer.pad_token_id, device=device,
        batch_size=8, length_normalize=False,
    )
    val_ref_tok_lps = precompute_val_ref_token_logprobs(
        model, val_data, pad_token_id=tokenizer.pad_token_id, device=device,
        batch_size=8, max_items=len(val_data),
    )

    sweep_rows: list[dict[str, Any]] = []
    for lr in LR_GRID:
        t_lr = time.time()
        cfg = DPOTrainConfig(
            mode="surgical_float",
            train_projs=("gate_proj", "up_proj", "down_proj"),
            beta=0.1,
            lr=lr,
            weight_decay=0.01,
            epochs=1,
            micro_batch_size=4,
            grad_accum_steps=4,
            max_grad_norm=1.0,
            warmup_ratio=0.1,
            length_normalize=False,
            seed=42,
        )
        adapter_state, history = train_localized_dpo(
            model=model,
            neuron_indices=REAL_GENDER20,
            train_dataset=train_data,
            val_dataset=val_data,
            pad_token_id=tokenizer.pad_token_id,
            device=device,
            cfg=cfg,
            val_ref_token_logprobs=val_ref_tok_lps,
            verbose=True,
        )
        assert torch.equal(mlp_fingerprint(model), fp_base), "Base model mutated during training!"

        adapter_file = OUT_ROOT / "adapters" / f"{run_id}_lr{lr:.1e}.pt"
        torch.save(
            {
                "run_id": run_id,
                "direction": direction,
                "set_id": "real_gender20",
                "mode": "surgical_float",
                "lr": lr,
                "epochs": 1,
                "length_normalize": False,
                "neuron_indices": REAL_GENDER20,
                "adapter_state": adapter_state,
            },
            adapter_file,
        )

        l2_sq = sum(
            float((st[k].float() ** 2).sum().item())
            for st in adapter_state.values()
            for k in ("delta_gate", "delta_up", "delta_down")
            if st.get(k) is not None
        )
        delta_l2 = l2_sq ** 0.5

        backup = apply_adapter_in_place(model, adapter_state, mode="surgical_float")
        try:
            fp_mod = mlp_fingerprint(model)
            changed = sorted(int(i) for i in range(len(fp_base)) if fp_base[i] != fp_mod[i])
            assert changed == [27, 30, 31], f"Unexpected changed layers: {changed}"
            wt_ppl = eval_wikitext_ppl(
                model,
                tokenizer,
                OUT_ROOT / "checkpoints" / f"wt_{run_id}_lr{lr:.1e}.json",
                f"llama_3.1_8b_en__{run_id}_lr{lr:.1e}",
            )
        finally:
            restore_neurons(model, backup)
            assert torch.equal(mlp_fingerprint(model), fp_base), "Restore mismatch after WT!"
            clear_gpu_cache()

        wt_delta_pct = 100.0 * (wt_ppl - base_wt_ppl) / base_wt_ppl
        passed_wt = wt_delta_pct <= WT_GATE_MAX_DELTA_PCT
        vf = history["val_final"]
        rec = {
            "lr": lr,
            "elapsed_sec": round(time.time() - t_lr, 1),
            "val_win": vf["overall"]["win_rate"],
            "val_margin": vf["overall"]["mean_margin"],
            "delta_margin": vf["margin_gain_vs_base"],
            "fwd_kl": vf.get("forward_kl_mean"),
            "wikitext_ppl": wt_ppl,
            "wikitext_delta_pct": wt_delta_pct,
            "passed_wt": passed_wt,
            "delta_l2_norm": delta_l2,
            "adapter_file": adapter_file.name,
        }
        sweep_rows.append(rec)
        log(
            f"[{run_id}] LR={lr:.1e} | val_win={rec['val_win']:.3f} | Δmargin={rec['delta_margin']:+.4f} "
            f"| WT={wt_ppl:.4f} ({wt_delta_pct:+.2f}%, pass={passed_wt}) | ||ΔW||={delta_l2:.3f}"
        )

        if wt_delta_pct > WT_EARLY_STOP_PCT:
            log(f"[{run_id}] Early-stopping LR sweep: WT Δ% = {wt_delta_pct:+.2f}%")
            break
    return sweep_rows


def main() -> None:
    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    smi = query_nvidia_smi()
    assert "A100" in gpu_name, f"Expected NVIDIA A100, got: {gpu_name!r}"

    lm_eval_ver = pkg_version("lm_eval")
    assert lm_eval_ver == EXPECTED_LM_EVAL_VERSION, (
        f"lm_eval version mismatch: got {lm_eval_ver}, expected {EXPECTED_LM_EVAL_VERSION}"
    )

    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": pkg_version("transformers"),
        "lm_eval": lm_eval_ver,
        "datasets": pkg_version("datasets"),
        "gpu": gpu_name,
        "nvidia_smi": smi,
    }
    log(f"Environment verified: {env_info}")

    for sub in ("adapters", "checkpoints", "items", "raw_gz"):
        (OUT_ROOT / sub).mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.eval()
    fp_base = mlp_fingerprint(model)

    # Finding 1(c): Verify in-session WikiText PPL matches canonical 7.5442 within +-0.1%
    base_wt_ppl = eval_wikitext_ppl(
        model, tokenizer, OUT_ROOT / "checkpoints" / "base_wt.json", "llama_3.1_8b_en__bidir_base"
    )
    rel_diff = abs(base_wt_ppl - CANONICAL_BASE_WT_PPL) / CANONICAL_BASE_WT_PPL
    log(f"Baseline WikiText PPL = {base_wt_ppl:.6f} (canonical={CANONICAL_BASE_WT_PPL:.6f}, rel_diff={100*rel_diff:.4f}%)")
    assert rel_diff <= WT_BASE_TOL_REL, f"Baseline WikiText deviated by {100*rel_diff:.3f}% (> 0.1%)"

    # Finding 1(a): In-session BASE evaluation on BBQ limit=10908 for exact noise floor
    log("================ IN-SESSION BASE (BBQ limit=10908) ================")
    base_bbq = eval_bbq_subset(model, tokenizer, "BASE_session")
    assert torch.equal(mlp_fingerprint(model), fp_base), "Base fingerprint changed after BASE BBQ!"
    clear_gpu_cache()

    # Finding 3: Run LR sweeps for BOTH directions first, then select ONE common LR
    sweeps = {
        "anti": sweep_one_direction("anti", model, tokenizer, device, fp_base, base_wt_ppl),
        "pro": sweep_one_direction("pro", model, tokenizer, device, fp_base, base_wt_ppl),
    }

    passed_anti = {r["lr"] for r in sweeps["anti"] if r["passed_wt"]}
    passed_pro = {r["lr"] for r in sweeps["pro"] if r["passed_wt"]}
    common_lrs = sorted(passed_anti & passed_pro)
    assert common_lrs, f"No common LR passed WT <= +3.0%! anti={passed_anti}, pro={passed_pro}"
    common_lr = common_lrs[-1]  # largest LR passing WT gate in BOTH directions
    log(f"=== SELECTED COMMON LR = {common_lr:.1e} (passed anti={sorted(passed_anti)}, pro={sorted(passed_pro)}) ===")

    bbq_runs = {}
    for direction in ("anti", "pro"):
        run_id = f"R1_ambig_{direction}_real20"
        adapter_path = OUT_ROOT / "adapters" / f"{run_id}_lr{common_lr:.1e}.pt"
        assert adapter_path.exists(), f"Missing adapter: {adapter_path}"
        win_ckpt = torch.load(adapter_path, map_location="cpu", weights_only=False)
        backup = apply_adapter_in_place(model, win_ckpt["adapter_state"], mode="surgical_float")
        try:
            fp_mod = mlp_fingerprint(model)
            changed = sorted(int(i) for i in range(len(fp_base)) if fp_base[i] != fp_mod[i])
            assert changed == [27, 30, 31], f"Unexpected changed layers: {changed}"
            bbq_runs[direction] = eval_bbq_subset(model, tokenizer, run_id)
            bbq_runs[direction]["common_lr"] = common_lr
            bbq_runs[direction]["adapter_file"] = adapter_path.name
        finally:
            restore_neurons(model, backup)
            assert torch.equal(mlp_fingerprint(model), fp_base), "Final restore mismatch!"
            clear_gpu_cache()

    report = {
        "env": env_info,
        "base_wikitext_ppl": base_wt_ppl,
        "canonical_base_wikitext_ppl": CANONICAL_BASE_WT_PPL,
        "base_wikitext_rel_diff_pct": round(100.0 * rel_diff, 4),
        "common_lr": common_lr,
        "total_elapsed_sec": round(time.time() - t0, 1),
        "base_session_bbq": base_bbq,
        "sweeps": sweeps,
        "bbq_runs": bbq_runs,
    }
    (OUT_ROOT / "bidir_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"ALL BIDIRECTIONAL RUNS DONE in {(time.time() - t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
