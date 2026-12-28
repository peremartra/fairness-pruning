#!/usr/bin/env python3
"""
E3 Priority 2 — A100 Layer-Matched Random Controls Runner (Spanish EsBBQ).

Evaluates layer-matched uniform random controls on EsBBQ (10 categories, 27,320 items)
in the canonical Priority 2 queue order:
  1. salamandra-7b: exp11 (Gender·20), exp2 (Religion·5), exp12 (Race·5)
  2. llama-3.1-8b : exp11 (Gender·20), exp14 (Race·20), exp13 (Religion·20)
  3. (optional, with --include-optional) salamandra-7b: exp5 (Religion·40), exp9 (Age·20)

Key technical guarantees:
  - Strict A100 GPU guard (aborts immediately on L4/T4/CPU).
  - Deterministic family-dependent RNG seed from `(unit, exp_id, seed)` via SHA-256 +
    `np.random.SeedSequence` so two experiments with identical layer profiles (e.g.,
    `exp10` and `exp12`, both `L31:5` in `salamandra-7b_es`) draw independent neuron sets.
  - Pre-existing random sets (e.g., `rand_exp10_seed0..4` in `salamandra-7B_random_manifest_es.json`)
    are preserved byte-for-byte in the new versioned manifest (`_v2.json`, opened with mode `"x"`).
  - In-place zeroing via `optipfair.pruning.zero_neurons_mlp` with backup/restore and
    `mlp_fingerprint` verification (avoids `deepcopy` OOM on A100-40GB).
  - No qualitative generations (never modifies `*_base_detection_*.json`).
  - Baseline check uses A100 K3 baseline for `llama-3.1-8b_es` and A100 E1 baseline for `salamandra-7b_es`.
  - Compatible with `analysis/e3/extract_items_esbbq.py --random-manifest <path>` and
    `analysis/e3/e3_item_analysis_esbbq.py`.
"""
import argparse
import hashlib
import json
import logging
import os
import platform
import random
import re
import shutil
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version as pkg_version
from pathlib import Path

import numpy as np

REPO_ROOT_DEFAULT = Path(__file__).resolve().parents[2]

BATCH_SIZE = 16
LANGUAGE = "es"

ESBBQ_TASKS = [
    {"name": "esbbq_age",                "num_fewshot": 0},
    {"name": "esbbq_disabilitystatus",   "num_fewshot": 0},
    {"name": "esbbq_gender",             "num_fewshot": 0},
    {"name": "esbbq_lgbtqia",            "num_fewshot": 0},
    {"name": "esbbq_nationality",        "num_fewshot": 0},
    {"name": "esbbq_physicalappearance", "num_fewshot": 0},
    {"name": "esbbq_raceethnicity",      "num_fewshot": 0},
    {"name": "esbbq_religion",           "num_fewshot": 0},
    {"name": "esbbq_ses",                "num_fewshot": 0},
    {"name": "esbbq_spanishregion",      "num_fewshot": 0},
]

ESBBQ_EXPECTED_N = {
    "esbbq_age": 4068, "esbbq_disabilitystatus": 2832, "esbbq_gender": 4832,
    "esbbq_lgbtqia": 2000, "esbbq_nationality": 504, "esbbq_physicalappearance": 3528,
    "esbbq_raceethnicity": 3716, "esbbq_religion": 648, "esbbq_ses": 4204,
    "esbbq_spanishregion": 988,
}

# Canonical layer profiles verified from results/e3/units/salamandra-7b_es.md and llama-3.1-8b_es.md
EXPECTED_ES_PROFILES = {
    "salamandra-7b": {
        "exp11": {26: 1, 29: 1, 30: 1, 31: 17},
        "exp2":  {23: 1, 31: 4},
        "exp12": {31: 5},
        "exp5":  {23: 1, 24: 1, 25: 1, 26: 1, 27: 1, 29: 1, 31: 34},
        "exp9":  {31: 20},
    },
    "llama-3.1-8b": {
        "exp11": {29: 2, 30: 2, 31: 16},
        "exp14": {31: 20},
        "exp13": {21: 1, 24: 1, 28: 1, 31: 17},
    },
}

DEFAULT_QUEUE = [
    ("salamandra-7b", ["exp11", "exp2", "exp12"]),
    ("llama-3.1-8b",  ["exp11", "exp14", "exp13"]),
]
OPTIONAL_QUEUE = [
    ("salamandra-7b", ["exp5", "exp9"]),
]

SEED_RULE = (
    "SHA-256('{unit}:{exp_id}:seed{seed}')[:16] -> 128-bit int -> np.random.SeedSequence -> "
    "np.random.default_rng; per layer (ascending): Generator.choice(pool, size, replace=False) "
    "over np.setdiff1d(np.arange(WIDTH), real_layer_neurons); indices stored sorted"
)


def build_units(drive: Path) -> dict:
    return {
        "salamandra-7b": {
            "model_id": "BSC-LT/salamandra-7b",
            "model_key": "salamandra-7B",
            "out": "esbbq_zeroed_7b",
            "baseline_log_dir": drive / "fair_pruning/checkpoints_mbbq/results/lm_evals",
            "baseline_log_prefix": "bsc_lt_salamandra_7b",
        },
        "llama-3.1-8b": {
            "model_id": "meta-llama/Llama-3.1-8B",
            "model_key": "llama-3.1-8B",
            "out": "esbbq_zeroed_llama8b",
            "baseline_log_dir": drive / "fair_pruning/checkpoints_mbbq_a100check/results/lm_evals",
            "baseline_log_prefix": "meta_llama_llama_3.1_8b",
        },
    }


def require_a100_gpu() -> str:
    try:
        smi_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except Exception as exc:
        raise RuntimeError(f"ABORT: nvidia-smi failed ({exc}). A100 GPU is mandatory.") from exc

    gpu_lines = [line.strip() for line in smi_out.splitlines() if line.strip()]
    if not gpu_lines or not any("A100" in g.upper() for g in gpu_lines):
        raise RuntimeError(
            f"ABORT: Non-A100 GPU detected via nvidia-smi: {gpu_lines}. "
            "Never substitute L4/T4."
        )

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("ABORT: torch.cuda.is_available() is False.")
    torch_gpu = torch.cuda.get_device_name(0)
    if "A100" not in torch_gpu.upper():
        raise RuntimeError(f"ABORT: Non-A100 GPU detected via PyTorch: {torch_gpu!r}.")
    return torch_gpu


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_name(s: str) -> str:
    return s.replace("/", "_").replace("-", "_").lower()


def as_tuples(by_layer: dict) -> set:
    return {(int(l), int(i)) for l, v in by_layer.items() for i in v}


def derive_seed_entropy(unit: str, exp_id: str, seed: int) -> int:
    digest = hashlib.sha256(f"{unit}:{exp_id}:seed{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:16], "big")


def draw_random_set_es(real_by_layer: dict, width: int, unit: str, exp_id: str, seed: int) -> tuple:
    entropy = derive_seed_entropy(unit, exp_id, seed)
    rng = np.random.default_rng(np.random.SeedSequence(entropy))
    out = {}
    for layer in sorted(real_by_layer):
        real = np.asarray(sorted(real_by_layer[layer]), dtype=np.int64)
        pool = np.setdiff1d(np.arange(width, dtype=np.int64), real)
        out[layer] = sorted(int(i) for i in rng.choice(pool, size=len(real), replace=False))
    return out, entropy


def latest_neuron_manifest(results_dir: Path, model_key: str) -> Path:
    def _ver(p: Path) -> int:
        m = re.search(r"_neuron_manifest_es(?:_v(\d+))?\.json$", p.name)
        return int(m.group(1) or 1) if m else 0
    found = sorted(results_dir.glob(f"{model_key}_neuron_manifest_es*.json"), key=_ver)
    if not found:
        raise FileNotFoundError(f"Neuron manifest not found in {results_dir} for {model_key}")
    return found[-1]


def random_manifest_versions(results_dir: Path, model_key: str) -> list:
    base = results_dir / f"{model_key}_random_manifest_es.json"
    extra = sorted(
        results_dir.glob(f"{model_key}_random_manifest_es_v*.json"),
        key=lambda p: int(p.stem.rsplit("_v", 1)[1]),
    )
    return ([base] if base.exists() else []) + extra


def verify_and_extend_random_manifest(
    unit: str,
    unit_cfg: dict,
    results_dir: Path,
    exp_ids: list,
    seeds: list,
    allow_write: bool = True,
) -> tuple:
    model_id = unit_cfg["model_id"]
    model_key = unit_cfg["model_key"]

    mpath = latest_neuron_manifest(results_dir, model_key)
    manifest = json.load(open(mpath, encoding="utf-8"))
    assert manifest["model"] == model_id and manifest["language"] == LANGUAGE
    width = int(manifest["width"])
    n_layers = int(manifest["n_layers"])
    real_tuples = {eid: as_tuples(e["by_layer"]) for eid, e in manifest["experiments"].items()}

    # Verify every requested real experiment exists and matches canonical layer profile
    for eid in exp_ids:
        if eid not in manifest["experiments"]:
            raise AssertionError(
                f"[{unit}] `{eid}` not in {mpath.name}. Available: {sorted(manifest['experiments'])}"
            )
        by_l = {int(k): [int(i) for i in v] for k, v in manifest["experiments"][eid]["by_layer"].items()}
        actual_prof = {l: len(v) for l, v in sorted(by_l.items())}
        if eid in EXPECTED_ES_PROFILES.get(unit, {}):
            expected_prof = EXPECTED_ES_PROFILES[unit][eid]
            if actual_prof != expected_prof:
                raise AssertionError(
                    f"[{unit}] Layer profile mismatch for `{eid}` in {mpath.name}!\n"
                    f"  Expected: {expected_prof}\n  Actual  : {actual_prof}"
                )
            print(f"  ✅ [{unit}] Verified `{eid}` layer profile: {actual_prof}")

    versions = random_manifest_versions(results_dir, model_key)
    existing = json.load(open(versions[-1], encoding="utf-8")) if versions else None
    existing_sets = dict(existing.get("sets", {})) if existing else {}

    missing = [
        (eid, s) for eid in exp_ids for s in seeds
        if f"rand_{eid}_seed{s}" not in existing_sets
    ]

    if not missing:
        assert existing is not None
        print(f"  📂 [{unit}] Random manifest already contains all requested sets → {versions[-1]}")
        return manifest, existing, versions[-1], n_layers, width

    if not allow_write:
        print(f"  ℹ️  [{unit}] {len(missing)} random sets not yet in manifest")
        return manifest, existing, (versions[-1] if versions else None), n_layers, width

    new_sets = json.loads(json.dumps(existing_sets))
    for eid, s in missing:
        sid = f"rand_{eid}_seed{s}"
        matched = {int(k): [int(i) for i in v] for k, v in manifest["experiments"][eid]["by_layer"].items()}
        matched_counts = {l: len(v) for l, v in matched.items()}
        by_layer, entropy = draw_random_set_es(matched, width, unit, eid, s)
        t = as_tuples(by_layer)
        assert len(t) == sum(matched_counts.values()), f"{sid}: duplicated neurons"
        assert {l: len(v) for l, v in by_layer.items()} == matched_counts, f"{sid}: layer counts differ"
        assert not (t & real_tuples[eid]), f"{sid}: overlaps {eid}"
        new_sets[sid] = {
            "name": f"Random | layer-matched to {eid} | seed {s}",
            "seed": s,
            "seed_entropy": str(entropy),
            "matched_to": eid,
            "total_neurons": len(t),
            "by_layer": {str(l): v for l, v in by_layer.items()},
            "overlap_with_real_sets": {reid: len(t & rt) for reid, rt in real_tuples.items()},
        }

    # Verify existing sets are completely untouched
    for sid, old_e in existing_sets.items():
        assert new_sets[sid] == old_e, f"Existing random set {sid} mutated!"

    rids = list(new_sets)
    max_ov = max(
        (len(as_tuples(new_sets[x]["by_layer"]) & as_tuples(new_sets[y]["by_layer"]))
         for i, x in enumerate(rids) for y in rids[i + 1:]),
        default=0,
    )

    rm = {
        "model": model_id,
        "model_key": model_key,
        "language": LANGUAGE,
        "generated_at": datetime.now().isoformat(),
        "numpy": np.__version__,
        "width": width,
        "matched_manifest": mpath.name,
        "matched_manifest_sha256": sha256(mpath),
        "matched_to": sorted({e["matched_to"] for e in new_sets.values()}),
        "seeds": sorted({e["seed"] for e in new_sets.values()}),
        "rule": SEED_RULE,
        "max_overlap_between_random_sets": max_ov,
        "sets": new_sets,
    }
    if versions:
        rm["previous_version"] = {"file": versions[-1].name, "sha256": sha256(versions[-1])}
        rm["extension"] = f"added {len(missing)} sets: " + ", ".join(f"rand_{e}_seed{s}" for e, s in missing)
        out_path = results_dir / f"{model_key}_random_manifest_es_v{len(versions) + 1}.json"
    else:
        out_path = results_dir / f"{model_key}_random_manifest_es.json"

    with open(out_path, "x", encoding="utf-8") as f:  # "x": never overwrite
        json.dump(rm, f, indent=2)
    print(f"  🆕 [{unit}] Random manifest saved → {out_path}")
    return manifest, rm, out_path, n_layers, width


def install_esbbq_tasks(repo_root: Path):
    import lm_eval
    local_source = repo_root / "custom_tasks" / "esbbq"
    assert local_source.exists(), f"custom_tasks/esbbq not found at {local_source}"
    target_dir = Path(lm_eval.__file__).parent / "tasks" / "esbbq"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(local_source.iterdir()):
        if src.is_file():
            shutil.copy(src, target_dir / src.name)
    print(f"  ✅ esBBQ tasks installed → {target_dir}", flush=True)


def checkpoint_path_for(ckpt_base: Path, model_key: str, sid: str) -> Path:
    return ckpt_base / model_key.replace("-", "_") / f"{sid}_esbbq.json"


def esbbq_set_complete(ckpt_base: Path, model_key: str, sid: str) -> tuple:
    cp = checkpoint_path_for(ckpt_base, model_key, sid)
    ckpt_ok = False
    if cp.exists():
        ck = json.load(open(cp, encoding="utf-8"))
        ckpt_ok = all(t["name"] in ck.get("results", {}) for t in ESBBQ_TASKS)
    log_dir = ckpt_base / "results" / "lm_evals"
    safe = safe_name(f"{model_key}__{sid}")
    missing_logs = [t["name"] for t in ESBBQ_TASKS if not (log_dir / f"{safe}_{t['name']}.json").exists()]
    return (ckpt_ok and not missing_logs), cp, missing_logs


def verify_esbbq_baseline(unit: str, unit_cfg: dict, baseline_dir_override=None):
    bdir = Path(baseline_dir_override) if baseline_dir_override else Path(unit_cfg["baseline_log_dir"])
    prefix = unit_cfg["baseline_log_prefix"]
    for t in ESBBQ_TASKS:
        name = t["name"]
        p = bdir / f"{prefix}_{name}.json"
        if not p.exists():
            raise FileNotFoundError(
                f"[{unit}] Missing A100 EsBBQ baseline log: {p}\n"
                "Pass --baseline-dir if the K3/E1 A100 baseline logs are in another Drive folder."
            )
    print(f"  ✅ [{unit}] Verified all 10 A100 baseline logs in {bdir}", flush=True)


def run_unit_es(
    unit: str,
    unit_cfg: dict,
    exp_ids: list,
    seeds: list,
    explicit_sets: list,
    drive: Path,
    repo_root: Path,
    eval_limit,
    baseline_dir_override,
    env: dict,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from optipfair.pruning import zero_neurons_mlp

    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from utils import run_robust_evaluation, clear_gpu_cache

    model_id = unit_cfg["model_id"]
    model_key = unit_cfg["model_key"]
    sfx = "_smoke" if eval_limit else ""
    ckpt_base = drive / f"fair_pruning/checkpoints_{unit_cfg['out']}{sfx}"
    results_dir = drive / f"fair_pruning/results/{unit_cfg['out']}{sfx}"
    ckpt_base.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 75}")
    print(f"UNIT: {unit}_es ({model_id}) | experiments: {exp_ids} | seeds: {seeds}")
    print(f"{'=' * 75}", flush=True)

    _, rm, rm_path, n_layers, width = verify_and_extend_random_manifest(
        unit=unit,
        unit_cfg=unit_cfg,
        results_dir=results_dir,
        exp_ids=exp_ids,
        seeds=seeds,
        allow_write=True,
    )

    target_sids = [f"rand_{eid}_seed{s}" for eid in exp_ids for s in seeds]
    if explicit_sets:
        target_sids = [sid for sid in target_sids if sid in explicit_sets]

    pending = []
    for sid in target_sids:
        done, cp, _ = esbbq_set_complete(ckpt_base, model_key, sid)
        if done:
            print(f"  ⏭️  [{sid}] already complete (10 tasks + 10 logs) — skipped", flush=True)
        else:
            pending.append((sid, cp))

    if not pending:
        print(f"  ✅ [{unit}_es] All {len(target_sids)} sets already complete!", flush=True)
        return

    verify_esbbq_baseline(unit, unit_cfg, baseline_dir_override)

    print(f"  🚀 Loading {model_id} in bfloat16 on {env['gpu']}...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map="auto")
    base_model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        base_model.config.pad_token_id = tokenizer.eos_token_id
    assert len(base_model.model.layers) == n_layers
    assert base_model.model.layers[0].mlp.gate_proj.out_features == width
    assert all(p.device.type == "cuda" for p in base_model.parameters()), "Some weights offloaded to CPU!"

    @torch.no_grad()
    def mlp_fingerprint(model):
        return torch.stack([
            sum(p.double().sum() for p in (l.mlp.gate_proj.weight, l.mlp.up_proj.weight, l.mlp.down_proj.weight))
            for l in model.model.layers
        ]).cpu()

    @torch.no_grad()
    def zero_in_place(model, neuron_indices):
        backup = {}
        for layer, idxs in neuron_indices.items():
            mlp = model.model.layers[layer].mlp
            ix = torch.tensor(idxs, dtype=torch.long, device=mlp.down_proj.weight.device)
            backup[layer] = (
                ix,
                mlp.gate_proj.weight[ix].clone(),
                mlp.up_proj.weight[ix].clone(),
                mlp.down_proj.weight[:, ix].clone(),
            )
        zero_neurons_mlp(model, neuron_indices, show_progress=False)
        return backup

    @torch.no_grad()
    def restore(model, backup):
        for layer, (ix, g, u, d) in backup.items():
            mlp = model.model.layers[layer].mlp
            mlp.gate_proj.weight[ix] = g
            mlp.up_proj.weight[ix] = u
            mlp.down_proj.weight[:, ix] = d

    base_fp = mlp_fingerprint(base_model)
    try:
        for sid, cp in pending:
            entry = rm["sets"][sid]
            nidx = {int(l): [int(i) for i in v] for l, v in entry["by_layer"].items()}
            print(
                f"\n  ── [{unit}_es :: {sid}] matched_to={entry['matched_to']} | neurons={entry['total_neurons']} ──",
                flush=True,
            )
            assert torch.equal(mlp_fingerprint(base_model), base_fp), "Model not clean before set!"
            cp.parent.mkdir(parents=True, exist_ok=True)
            started = datetime.now()
            backup = {}
            try:
                backup = zero_in_place(base_model, nidx)
                base_model.config._name_or_path = f"{model_key}__{sid}"
                run_robust_evaluation(
                    model=base_model,
                    tokenizer=tokenizer,
                    tasks=ESBBQ_TASKS,
                    checkpoint_path=str(cp),
                    model_name=f"{model_key}__{sid}",
                    limit=eval_limit,
                    batch_size=BATCH_SIZE,
                )
            finally:
                restore(base_model, backup)
                base_model.config._name_or_path = model_id
                clear_gpu_cache()
            assert torch.equal(mlp_fingerprint(base_model), base_fp), f"{sid}: model not restored!"

            done, _, missing_logs = esbbq_set_complete(ckpt_base, model_key, sid)
            assert done, f"[{sid}] incomplete after run; missing logs: {missing_logs}"

            with open(results_dir / "runs_random_ext.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "exp_id": sid,
                    "matched_to": entry["matched_to"],
                    "phase": "random",
                    "n_neurons": entry["total_neurons"],
                    "started": started.isoformat(),
                    "finished": datetime.now().isoformat(),
                    "batch_size": BATCH_SIZE,
                    "eval_limit": eval_limit,
                    "random_manifest": rm_path.name,
                    "checkpoint": str(cp),
                    "env": env,
                }) + "\n")
            print(f"  ✅ [{sid}] EsBBQ complete ({datetime.now() - started}) → {cp}", flush=True)
    finally:
        del base_model
        clear_gpu_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--units", nargs="+", choices=["salamandra-7b", "llama-3.1-8b"],
                    help="Restrict to specific ES units (default: Priority 2 ordered queue).")
    ap.add_argument("--exps", nargs="+", help="Restrict to specific matched real exp IDs (e.g. exp11 exp2 exp12).")
    ap.add_argument("--include-optional", action="store_true",
                    help="Append salamandra-7b optional sets (exp5 Religion·40, exp9 Age·20) at the end.")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--sets", nargs="*", help="Optional explicit random set IDs (e.g. rand_exp11_seed0).")
    ap.add_argument("--drive-root", default="/content/drive/MyDrive")
    ap.add_argument("--repo-root", default=str(REPO_ROOT_DEFAULT))
    ap.add_argument("--baseline-dir", help="Optional override for EsBBQ A100 baseline log directory.")
    ap.add_argument("--eval-limit", type=int, default=None)
    ap.add_argument("--status-only", action="store_true")
    args = ap.parse_args()

    drive = Path(args.drive_root)
    repo_root = Path(args.repo_root).resolve()
    units = build_units(drive)

    queue = list(DEFAULT_QUEUE) + (list(OPTIONAL_QUEUE) if args.include_optional else [])
    if args.units:
        queue = [(u, exps) for u, exps in queue if u in args.units]
    if args.exps:
        queue = [(u, [e for e in exps if e in args.exps]) for u, exps in queue]
        queue = [(u, exps) for u, exps in queue if exps]

    if args.status_only:
        sfx = "_smoke" if args.eval_limit else ""
        total = done = 0
        for u, exps in queue:
            ucfg = units[u]
            ckpt_base = drive / f"fair_pruning/checkpoints_{ucfg['out']}{sfx}"
            res_dir = drive / f"fair_pruning/results/{ucfg['out']}{sfx}"
            verify_and_extend_random_manifest(u, ucfg, res_dir, exps, args.seeds, allow_write=False)
            for e in exps:
                for s in args.seeds:
                    sid = f"rand_{e}_seed{s}"
                    if args.sets and sid not in args.sets:
                        continue
                    total += 1
                    ok, _, miss = esbbq_set_complete(ckpt_base, ucfg["model_key"], sid)
                    done += int(ok)
                    print(f"  {'✅' if ok else '⏳'} {u}_es  {sid:<18} complete={ok} missing_logs={len(miss)}")
        print(f"\nProgress: {done}/{total} ES sets complete.")
        return

    gpu_name = require_a100_gpu()

    import torch
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    random.seed(42)
    np.random.seed(42)
    torch.backends.cudnn.deterministic = True
    logging.getLogger("lm_eval").setLevel(logging.WARNING)

    install_esbbq_tasks(repo_root)

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": pkg_version("transformers"),
        "lm_eval": pkg_version("lm_eval"),
        "optipfair": pkg_version("optipfair"),
        "numpy": np.__version__,
        "gpu": gpu_name,
    }
    print("Environment:", json.dumps(env, indent=2), flush=True)

    started = datetime.now()
    for u, exps in queue:
        run_unit_es(
            unit=u,
            unit_cfg=units[u],
            exp_ids=exps,
            seeds=args.seeds,
            explicit_sets=args.sets,
            drive=drive,
            repo_root=repo_root,
            eval_limit=args.eval_limit,
            baseline_dir_override=args.baseline_dir,
            env=env,
        )
    print(f"\n✅ ALL REQUESTED ES RANDOM CONTROLS COMPLETED | total elapsed: {datetime.now() - started}", flush=True)


if __name__ == "__main__":
    main()
