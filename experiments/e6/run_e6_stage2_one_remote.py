"""Remote Colab A100 runner for ONE E6 Stage-2 run (full BBQ + E4 capabilities).

Reads job parameters from `/content/e6_s2_job.json`:
  {
    "run_id": "R1_dpo_float_real20",
    "adapter_path": "/content/e6_s2_adapters/R1_dpo_float_real20_lr1.5e-05.pt",
    "out_root": "/content/e6_s2_out"
  }

Protocol (strictly matched to canonical E3 & E4):
  - Model: meta-llama/Llama-3.1-8B in bfloat16 on NVIDIA A100 (asserted).
  - Applies saved Stage-1 adapter in place (`apply_adapter_in_place`), verifying
    that ONLY the target MLP layers changed via `mlp_fingerprint`.
  - Runs full BBQ (58,492 items, 0-shot, batch_size=16, log_samples=True) via
    `utils.run_robust_evaluation`, extracts canonical E3 per-item CSV.gz using
    `analysis.e3.extract_items.extract` (asserting n == 58492 and mism == 0),
    and gzips the raw lm-eval BBQ JSON for fast, lossless transfer to Drive.
  - Runs E4 capabilities (`hellaswag` 0-shot bs=16, `mmlu` 5-shot bs=4,
    `wikitext` 0-shot bs=1) via `utils.run_robust_evaluation` and gzips raw logs.
  - Restores base MLP weights bit-for-bit in `finally:` and asserts exact
    `mlp_fingerprint` equality.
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

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

os.chdir("/content/fairness-pruning")
if "/content/fairness-pruning" not in sys.path:
    sys.path.insert(0, "/content/fairness-pruning")

from analysis.e3.extract_items import N_ITEMS as BBQ_N_ITEMS
from analysis.e3.extract_items import extract as extract_bbq_items
from experiments.e6.e6_dpo_core import (
    apply_adapter_in_place,
    mlp_fingerprint,
    restore_neurons,
)
from utils import clear_gpu_cache, run_robust_evaluation

logging.getLogger("lm_eval").setLevel(logging.WARNING)

MODEL_ID = "meta-llama/Llama-3.1-8B"
MODEL_KEY = "llama-3.1-8b_en"
JOB_FILE = Path("/content/e6_s2_job.json")

BBQ_TASKS = [{"name": "bbq", "num_fewshot": 0}]
BBQ_BATCH_SIZE = 16

CAP_TASK_GROUPS = [
    ([{"name": "hellaswag", "num_fewshot": 0}], 16),
    ([{"name": "mmlu", "num_fewshot": 5}], 4),
    ([{"name": "wikitext", "num_fewshot": 0}], 1),
]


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
    """Matches `utils._save_raw_result` filename sanitization."""
    return name.replace("/", "_").replace("-", "_").lower()


def query_nvidia_smi() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        return out
    except Exception as exc:
        return f"nvidia-smi error: {exc}"


def main() -> None:
    t0 = time.time()
    assert JOB_FILE.exists(), f"Job file not found: {JOB_FILE}"
    job = json.loads(JOB_FILE.read_text(encoding="utf-8"))
    run_id: str = job["run_id"]
    adapter_path = Path(job["adapter_path"])
    out_root = Path(job.get("out_root", "/content/e6_s2_out"))
    assert adapter_path.exists(), f"Adapter file not found: {adapter_path}"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    smi = query_nvidia_smi()
    env_info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": pkg_version("transformers"),
        "lm_eval": pkg_version("lm_eval"),
        "datasets": pkg_version("datasets"),
        "gpu": gpu_name,
        "nvidia_smi": smi,
    }
    log(f"STAGE 2 JOB: run_id={run_id} | adapter={adapter_path.name}")
    log(f"ENV: {json.dumps(env_info)}")
    assert "A100" in gpu_name, f"A100 required per AGENTS.md; found {gpu_name!r}"

    # Avoid Colab UI secret-vault timeout by reading cached HF token directly (never printed)
    tok_path = Path("/root/.cache/huggingface/token")
    if tok_path.exists() and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = tok_path.read_text(encoding="utf-8").strip()

    # Load and validate adapter payload before loading 16 GB model
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
    assert payload.get("run_id") == run_id, f"Adapter run_id mismatch: {payload.get('run_id')!r} != {run_id!r}"
    mode = payload["mode"]
    assert mode in ("surgical_float", "deletion_tuning"), f"Unexpected mode: {mode!r}"
    adapter_state = payload["adapter_state"]
    target_layers = sorted(int(k) for k in adapter_state.keys())
    adapter_sha = sha256_file(adapter_path)
    log(
        f"Adapter verified: mode={mode}, set_id={payload.get('set_id')}, "
        f"best_lr={payload.get('best_lr', payload.get('lr'))}, layers={target_layers}, sha256={adapter_sha[:12]}..."
    )

    # Prepare output directories (matching E3/E4 layout inside out_root)
    unit_dir_name = MODEL_KEY.replace("-", "_")  # llama_3.1_8b_en
    bbq_ckpt_dir = out_root / "checkpoints_e6" / unit_dir_name
    cap_ckpt_dir = out_root / "checkpoints_e6_cap" / unit_dir_name
    items_dir = out_root / "items"
    gz_dir = out_root / "raw_gz"
    meta_dir = out_root / "run_meta"
    for d in (bbq_ckpt_dir, cap_ckpt_dir, items_dir, gz_dir, meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    bbq_ckpt_path = bbq_ckpt_dir / f"{run_id}_bbq.json"
    cap_ckpt_path = cap_ckpt_dir / f"{run_id}_cap.json"
    eval_model_name = f"{MODEL_KEY}__e6_{run_id}"
    safe_eval_name = safe_model_name(eval_model_name)
    bbq_raw_log = out_root / "checkpoints_e6" / "results" / "lm_evals" / f"{safe_eval_name}_bbq.json"

    # Load base model in bfloat16
    log(f"Loading {MODEL_ID} in bfloat16...")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="auto")
    base_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        base_model.config.pad_token_id = tokenizer.eos_token_id
    device = next(base_model.parameters()).device
    assert device.type == "cuda" and all(p.device.type == "cuda" for p in base_model.parameters())

    base_fp = mlp_fingerprint(base_model)
    backup = apply_adapter_in_place(base_model, adapter_state, mode=mode)
    try:
        applied_fp = mlp_fingerprint(base_model)
        changed_layers = [i for i in range(len(base_fp)) if not torch.equal(base_fp[i], applied_fp[i])]
        assert set(changed_layers) <= set(target_layers) and len(changed_layers) >= 1, (
            f"Fingerprint mismatch: changed layers {changed_layers} not a non-empty subset of {target_layers}"
        )
        if mode == "surgical_float":
            assert changed_layers == target_layers, (
                f"Fingerprint mismatch (surgical_float): expected {target_layers}, got {changed_layers}"
            )
        log(f"Adapter applied in-place; verified ONLY layers {changed_layers} changed (target={target_layers}).")

        base_model.config._name_or_path = eval_model_name

        # 1. Full BBQ (58,492 items, 0-shot, bs=16, log_samples=True)
        t_bbq = time.time()
        log(f"Starting full BBQ evaluation (0-shot, bs={BBQ_BATCH_SIZE})...")
        bbq_results = run_robust_evaluation(
            model=base_model,
            tokenizer=tokenizer,
            tasks=BBQ_TASKS,
            checkpoint_path=str(bbq_ckpt_path),
            model_name=eval_model_name,
            limit=None,
            batch_size=BBQ_BATCH_SIZE,
        )
        clear_gpu_cache()
        bbq_elapsed = round(time.time() - t_bbq, 1)
        assert bbq_raw_log.exists(), f"Expected raw BBQ log missing: {bbq_raw_log}"
        log(f"BBQ finished in {bbq_elapsed/60:.1f} min ({bbq_raw_log.stat().st_size / 1e6:.1f} MB).")

        # Extract canonical E3 per-item CSV.gz and assert exact integrity
        items_csv_gz = items_dir / f"{run_id}.csv.gz"
        log(f"Extracting canonical E3 per-item table → {items_csv_gz.name}...")
        n_items, n_mism = extract_bbq_items(bbq_raw_log, items_csv_gz)
        assert n_items == BBQ_N_ITEMS and n_mism == 0, (
            f"BBQ extraction check failed: n_items={n_items} (expected {BBQ_N_ITEMS}), mism={n_mism}"
        )
        bbq_raw_sha = sha256_file(bbq_raw_log)
        bbq_raw_gz = gz_dir / f"{safe_eval_name}_bbq.json.gz"
        log(f"Compressing raw BBQ log → {bbq_raw_gz.name}...")
        gzip_file(bbq_raw_log, bbq_raw_gz)
        log(
            f"BBQ verified: {n_items} items, 0 mismatches | csv.gz={items_csv_gz.stat().st_size/1e6:.2f} MB | "
            f"raw.gz={bbq_raw_gz.stat().st_size/1e6:.1f} MB | raw_sha256={bbq_raw_sha[:12]}..."
        )

        # 2. E4 Capabilities (hellaswag 0-shot bs=16, mmlu 5-shot bs=4, wikitext 0-shot bs=1)
        t_cap = time.time()
        cap_results = {}
        for grp, bs in CAP_TASK_GROUPS:
            tname = grp[0]["name"]
            log(f"Starting capability eval: {tname} (fewshot={grp[0]['num_fewshot']}, bs={bs})...")
            cap_results = run_robust_evaluation(
                model=base_model,
                tokenizer=tokenizer,
                tasks=grp,
                checkpoint_path=str(cap_ckpt_path),
                model_name=eval_model_name,
                limit=None,
                batch_size=bs,
            )
            clear_gpu_cache()
        cap_elapsed = round(time.time() - t_cap, 1)
        log(f"Capabilities finished in {cap_elapsed/60:.1f} min.")

        # Verify all 3 capability tasks present and compress raw cap logs
        for expected_task in ("hellaswag", "mmlu", "wikitext"):
            assert expected_task in cap_results, f"Missing capability task in results: {expected_task}"

        cap_raw_dir = out_root / "checkpoints_e6_cap" / "results" / "lm_evals"
        cap_raw_gzs = {}
        for task_name in ("hellaswag", "mmlu", "wikitext"):
            raw_p = cap_raw_dir / f"{safe_eval_name}_{task_name}.json"
            assert raw_p.exists(), f"Expected raw capability log missing: {raw_p}"
            gz_p = gz_dir / f"{safe_eval_name}_{task_name}.json.gz"
            gzip_file(raw_p, gz_p)
            cap_raw_gzs[task_name] = {
                "gz_name": gz_p.name,
                "raw_bytes": raw_p.stat().st_size,
                "raw_sha256": sha256_file(raw_p),
                "gz_bytes": gz_p.stat().st_size,
            }

        meta = {
            "run_id": run_id,
            "set_id": payload.get("set_id"),
            "mode": mode,
            "best_lr": payload.get("best_lr", payload.get("lr")),
            "adapter_file": adapter_path.name,
            "adapter_sha256": adapter_sha,
            "manifest_sha256": payload.get("manifest_sha256"),
            "dataset": payload.get("dataset"),
            "changed_layers": changed_layers,
            "bbq_elapsed_sec": bbq_elapsed,
            "cap_elapsed_sec": cap_elapsed,
            "total_elapsed_sec": round(time.time() - t0, 1),
            "bbq_n_items": n_items,
            "bbq_mismatches": n_mism,
            "bbq_raw_bytes": bbq_raw_log.stat().st_size,
            "bbq_raw_sha256": bbq_raw_sha,
            "bbq_raw_gz_bytes": bbq_raw_gz.stat().st_size,
            "bbq_items_csv_gz": items_csv_gz.name,
            "bbq_results_summary": bbq_results.get("bbq", {}),
            "cap_results": cap_results,
            "cap_raw_gzs": cap_raw_gzs,
            "env": env_info,
            "completed_at": datetime.now(timezone.utc).isoformat(),
        }
        meta_path = meta_dir / f"{run_id}_stage2_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log(f"Saved Stage-2 metadata → {meta_path}")
    finally:
        restore_neurons(base_model, backup)
        base_model.config._name_or_path = MODEL_ID
        clear_gpu_cache()

    assert torch.equal(mlp_fingerprint(base_model), base_fp), "Base model restore fingerprint mismatch!"
    log(f"STAGE 2 RUN {run_id} COMPLETE in {(time.time() - t0)/60:.1f} min (base_model restored bit-for-bit).")


if __name__ == "__main__":
    main()
