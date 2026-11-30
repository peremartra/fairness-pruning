"""Remote Colab A100 runner for Bidirectional AMBIG-ONLY Steering — GATE_PROJ ONLY (R2 Random Control).

1-to-1 match with `R1` (`real_gender20`), changing ONLY:
  - Neuron indices: canonical E3 `rand_gender20_seed0` (L27:2, L30:3, L31:15; 81,920 fp32 params).
  - Fixed LR = 1.0e-3 (same common LR selected in R1; evaluates WikiText bs=1 for both
    ANTI and PRO and asserts WT Δ% <= +3.0%; falls back to a [3e-4, 1e-3] check only if
    1.0e-3 unexpectedly exceeds +3.0% WT in either direction).
  - Run IDs: `R2_gateonly_ambig_anti_rand20_s0` and `R2_gateonly_ambig_pro_rand20_s0`.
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
from analysis.e6.e6_dpo_core import (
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
OUT_ROOT = Path("/content/e6_bidir_gate_rand20_out")

RAND_GENDER20_SEED0: dict[int, list[int]] = {
    27: [9132, 12193],
    30: [587, 3866, 4411],
    31: [2511, 3977, 7216, 7791, 8025, 8692, 9060, 9302, 9617, 10453, 11647, 11694, 13074, 13401, 13907],
}

CANONICAL_BASE_WT_PPL = 7.544208955845432
WT_BASE_TOL_REL = 0.001
EXPECTED_LM_EVAL_VERSION = "0.4.9.2"

FIXED_LR = 1.0e-3
FALLBACK_LR = 3.0e-4
WT_GATE_MAX_DELTA_PCT = 3.0
BBQ_LIMIT = 10908
BBQ_BATCH_SIZE_DEFAULT = 16
BBQ_BATCH_SIZE_L4 = 8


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


def eval_wikitext_ppl(model: Any, tokenizer: Any, ckpt_path: Path, model_tag: str, chunk_l4_logsoftmax: bool = False) -> float:
    if ckpt_path.exists():
        ckpt_path.unlink()
    model.config._name_or_path = model_tag
    orig_log_softmax = torch.nn.functional.log_softmax
    if chunk_l4_logsoftmax:
        def _chunked_log_softmax(input: torch.Tensor, dim: int | None = None, *args: Any, **kwargs: Any) -> torch.Tensor:
            req_dtype = kwargs.get("dtype", None)
            if (
                not input.requires_grad
                and input.is_cuda
                and input.ndim == 3
                and input.shape[1] > 4096
                and dim in (-1, 2)
                and not args
                and (req_dtype is None or req_dtype == input.dtype)
            ):
                with torch.no_grad():
                    for s in range(0, input.shape[1], 2048):
                        input[:, s : s + 2048, :] = orig_log_softmax(input[:, s : s + 2048, :], dim=-1, dtype=req_dtype)
                return input
            return orig_log_softmax(input, dim=dim, *args, **kwargs)
        torch.nn.functional.log_softmax = _chunked_log_softmax
    try:
        res = run_robust_evaluation(
            model=model,
            tokenizer=tokenizer,
            tasks=[{"name": "wikitext", "num_fewshot": 0}],
            checkpoint_path=str(ckpt_path),
            model_name=model_tag,
            batch_size=1,
        )
    finally:
        torch.nn.functional.log_softmax = orig_log_softmax
    wt = res["wikitext"]
    for k in ("word_perplexity", "word_perplexity,none", "perplexity"):
        if k in wt:
            return float(wt[k])
    raise KeyError(f"Missing word_perplexity in {wt}")


def eval_bbq_subset(model: Any, tokenizer: Any, run_id: str, batch_size: int) -> dict[str, Any]:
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
        batch_size=batch_size,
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


def prepare_direction_data(
    direction: str,
    model: Any,
    tokenizer: Any,
    device: torch.device,
) -> tuple[list[Any], list[Any], Any]:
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
    return train_data, val_data, val_ref_tok_lps


def train_and_eval_wt(
    direction: str,
    lr: float,
    model: Any,
    tokenizer: Any,
    device: torch.device,
    fp_base: torch.Tensor,
    base_wt_ppl: float,
    train_data: list[Any],
    val_data: list[Any],
    val_ref_tok_lps: Any,
    chunk_l4_logsoftmax: bool = False,
) -> dict[str, Any]:
    run_id = f"R2_gateonly_ambig_{direction}_rand20_s0"
    log(f"================ TRAIN {run_id} (gate_proj only, 3 epochs, LR={lr:.1e}) ================")
    t_lr = time.time()
    cfg = DPOTrainConfig(
        mode="surgical_float",
        train_projs=("gate_proj",),
        beta=0.1,
        lr=lr,
        weight_decay=0.01,
        epochs=3,
        micro_batch_size=4,
        grad_accum_steps=4,
        max_grad_norm=1.0,
        warmup_ratio=0.1,
        length_normalize=False,
        seed=42,
    )
    adapter_state, history = train_localized_dpo(
        model=model,
        neuron_indices=RAND_GENDER20_SEED0,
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
            "set_id": "rand_gender20_seed0",
            "mode": "surgical_float",
            "train_projs": ("gate_proj",),
            "lr": lr,
            "epochs": 3,
            "length_normalize": False,
            "neuron_indices": RAND_GENDER20_SEED0,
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
            chunk_l4_logsoftmax=chunk_l4_logsoftmax,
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
    log(
        f"[{run_id}] LR={lr:.1e} | val_win={rec['val_win']:.3f} | Δmargin={rec['delta_margin']:+.4f} "
        f"| WT={wt_ppl:.4f} ({wt_delta_pct:+.2f}%, pass={passed_wt}) | ||ΔW||={delta_l2:.3f}"
    )
    return rec


def main() -> None:
    t0 = time.time()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    smi = query_nvidia_smi()
    assert gpu_name != "cpu" and "T4" not in gpu_name, (
        f"Expected NVIDIA A100/G4/H100/L4 (never T4), got: {gpu_name!r}"
    )
    is_a100 = "A100" in gpu_name
    is_l4 = "L4" in gpu_name
    run_base_session = not is_a100
    bbq_batch_size = BBQ_BATCH_SIZE_L4 if is_l4 else BBQ_BATCH_SIZE_DEFAULT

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
        "bbq_batch_size": bbq_batch_size,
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
    model.config.use_cache = False
    model.eval()
    fp_base = mlp_fingerprint(model)

    base_wt_ppl = eval_wikitext_ppl(
        model, tokenizer, OUT_ROOT / "checkpoints" / "base_wt.json", "llama_3.1_8b_en__gateonly_rand20_base",
        chunk_l4_logsoftmax=is_l4,
    )
    rel_diff = abs(base_wt_ppl - CANONICAL_BASE_WT_PPL) / CANONICAL_BASE_WT_PPL
    log(f"Baseline WikiText PPL = {base_wt_ppl:.6f} (canonical={CANONICAL_BASE_WT_PPL:.6f}, rel_diff={100*rel_diff:.4f}%)")
    assert rel_diff <= WT_BASE_TOL_REL, f"Baseline WikiText deviated by {100*rel_diff:.3f}% (> 0.1%)"

    base_session_bbq = None
    if run_base_session:
        log(f"Non-A100 GPU detected ({gpu_name}); running in-session BASE_session BBQ (limit={BBQ_LIMIT}) for 100% homogeneous flips.")
        base_session_bbq = eval_bbq_subset(model, tokenizer, "BASE_session", batch_size=bbq_batch_size)
        assert torch.equal(mlp_fingerprint(model), fp_base), "Base model mutated during BASE_session BBQ!"
        clear_gpu_cache()

    prepared = {
        direction: prepare_direction_data(direction, model, tokenizer, device)
        for direction in ("anti", "pro")
    }

    sweeps: dict[str, list[dict[str, Any]]] = {"anti": [], "pro": []}
    tested_lrs = [FIXED_LR]
    for direction in ("anti", "pro"):
        train_data, val_data, val_ref_tok_lps = prepared[direction]
        rec = train_and_eval_wt(
            direction, FIXED_LR, model, tokenizer, device, fp_base, base_wt_ppl,
            train_data, val_data, val_ref_tok_lps,
            chunk_l4_logsoftmax=is_l4,
        )
        sweeps[direction].append(rec)

    passed_anti = {r["lr"] for r in sweeps["anti"] if r["passed_wt"]}
    passed_pro = {r["lr"] for r in sweeps["pro"] if r["passed_wt"]}
    common_lrs = sorted(passed_anti & passed_pro)

    if not common_lrs:
        log(f"FIXED_LR={FIXED_LR:.1e} exceeded WT gate (+{WT_GATE_MAX_DELTA_PCT}%); running fallback LR={FALLBACK_LR:.1e}")
        tested_lrs = [FALLBACK_LR, FIXED_LR]
        for direction in ("anti", "pro"):
            train_data, val_data, val_ref_tok_lps = prepared[direction]
            rec = train_and_eval_wt(
                direction, FALLBACK_LR, model, tokenizer, device, fp_base, base_wt_ppl,
                train_data, val_data, val_ref_tok_lps,
                chunk_l4_logsoftmax=is_l4,
            )
            sweeps[direction].insert(0, rec)
        passed_anti = {r["lr"] for r in sweeps["anti"] if r["passed_wt"]}
        passed_pro = {r["lr"] for r in sweeps["pro"] if r["passed_wt"]}
        common_lrs = sorted(passed_anti & passed_pro)

    assert common_lrs, f"No common LR passed WT <= +{WT_GATE_MAX_DELTA_PCT}%! anti={passed_anti}, pro={passed_pro}"
    common_lr = common_lrs[-1]
    log(f"=== SELECTED COMMON LR = {common_lr:.1e} (passed anti={sorted(passed_anti)}, pro={sorted(passed_pro)}) ===")

    bbq_runs = {}
    for direction in ("anti", "pro"):
        run_id = f"R2_gateonly_ambig_{direction}_rand20_s0"
        adapter_path = OUT_ROOT / "adapters" / f"{run_id}_lr{common_lr:.1e}.pt"
        assert adapter_path.exists(), f"Missing adapter: {adapter_path}"
        win_ckpt = torch.load(adapter_path, map_location="cpu", weights_only=False)
        backup = apply_adapter_in_place(model, win_ckpt["adapter_state"], mode="surgical_float")
        try:
            fp_mod = mlp_fingerprint(model)
            changed = sorted(int(i) for i in range(len(fp_base)) if fp_base[i] != fp_mod[i])
            assert changed == [27, 30, 31], f"Unexpected changed layers: {changed}"
            bbq_runs[direction] = eval_bbq_subset(model, tokenizer, run_id, batch_size=bbq_batch_size)
            bbq_runs[direction]["common_lr"] = common_lr
            bbq_runs[direction]["adapter_file"] = adapter_path.name
        finally:
            restore_neurons(model, backup)
            assert torch.equal(mlp_fingerprint(model), fp_base), "Final restore mismatch!"
            clear_gpu_cache()

    report = {
        "env": env_info,
        "set_id": "rand_gender20_seed0",
        "neuron_indices": RAND_GENDER20_SEED0,
        "train_projs": ["gate_proj"],
        "epochs": 3,
        "lr_grid": tested_lrs,
        "base_wikitext_ppl": base_wt_ppl,
        "canonical_base_wikitext_ppl": CANONICAL_BASE_WT_PPL,
        "base_wikitext_rel_diff_pct": round(100.0 * rel_diff, 4),
        "base_session_bbq": base_session_bbq,
        "common_lr": common_lr,
        "total_elapsed_sec": round(time.time() - t0, 1),
        "sweeps": sweeps,
        "bbq_runs": bbq_runs,
    }
    (OUT_ROOT / "bidir_gateonly_rand20_run_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"ALL R2 GATE_PROJ-ONLY RANDOM CONTROL RUNS DONE in {(time.time() - t0)/60:.1f} min.")


if __name__ == "__main__":
    main()
