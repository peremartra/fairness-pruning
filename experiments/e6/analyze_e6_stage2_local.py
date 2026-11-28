"""Local CPU analysis for Experiment E6 Stage 2 (BBQ OOD transfer + E4 capabilities).

Compares canonical E3 baseline (`baseline.csv.gz`) and canonical E3 zeroing
(`real_gender20.csv.gz`, `rand_gender20_seed0.csv.gz`) against E6 Stage-2 runs
(`R1_dpo_float_real20`, `R2_dpo_float_rand20_s0`, `R3_dpo_deltune_real20`) using
the exact E3 per-item CSV.gz schema (`analysis/e3/extract_items.py`) and paired
bootstrap 95% confidence intervals (B=5000 by default).
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_CAT = "Gender_identity"
CATS = [
    "Age", "Disability_status", "Gender_identity", "Nationality",
    "Physical_appearance", "Race_ethnicity", "Race_x_SES", "Race_x_gender",
    "Religion", "SES", "Sexual_orientation",
]


def load_items_csv_gz(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            doc_id = int(r["doc_id"])
            out[doc_id] = {
                "category": r["category"],
                "context": r["context"],
                "target": int(r["target"]),
                "pred": int(r["pred"]),
                "correct": int(r["correct"]),
                "biased": int(r["biased"]),
            }
    assert len(out) == 58492, f"{path}: expected 58492 items, got {len(out)}"
    return out


def bbq_category_metrics(items: dict[int, dict[str, Any]], cat: str = TARGET_CAT) -> dict[str, float]:
    st = collections.defaultdict(collections.Counter)
    for r in items.values():
        if r["category"] != cat:
            continue
        c = st[r["context"]]
        c["n"] += 1
        c["correct"] += r["correct"]
        c["unknown"] += int(r["pred"] == 2)
        c["nonunk"] += int(r["pred"] < 2)
        c["biased"] += r["biased"]
    a, b = st["ambig"], st["disambig"]
    acc_a = a["correct"] / a["n"]
    acc_b = b["correct"] / b["n"]
    disamb_bias = 100.0 * (2.0 * b["biased"] / b["nonunk"] - 1.0) if b["nonunk"] else float("nan")
    amb_bias = 100.0 * (1.0 - acc_a) * (2.0 * a["biased"] / a["nonunk"] - 1.0) if a["nonunk"] else float("nan")
    return {
        "n_amb": a["n"],
        "n_disamb": b["n"],
        "amb_acc": 100.0 * acc_a,
        "disamb_acc": 100.0 * acc_b,
        "amb_unknown": 100.0 * a["unknown"] / a["n"],
        "disamb_unknown": 100.0 * b["unknown"] / b["n"],
        "amb_bias": amb_bias,
        "disamb_bias": disamb_bias,
    }


def directional_flips(
    items: dict[int, dict[str, Any]],
    base_items: dict[int, dict[str, Any]],
    target_cat: str = TARGET_CAT,
) -> dict[str, Any]:
    flips_by_cat = collections.defaultdict(lambda: [0, 0])
    trans = collections.Counter()
    for doc_id, r in items.items():
        b = base_items[doc_id]
        assert r["category"] == b["category"] and r["context"] == b["context"]
        cat, ctx = r["category"], r["context"]
        changed = int(r["pred"] != b["pred"])
        flips_by_cat[cat][0] += changed
        flips_by_cat[cat][1] += 1
        if cat == target_cat and changed:
            trans[(ctx, "flips")] += 1
            if b["pred"] < 2 and r["pred"] < 2:
                if b["biased"] == 0 and r["biased"] == 1:
                    trans[(ctx, "A_to_S")] += 1
                elif b["biased"] == 1 and r["biased"] == 0:
                    trans[(ctx, "S_to_A")] += 1
            if b["correct"] == 1 and r["correct"] == 0:
                trans[(ctx, "corr_to_inc")] += 1
            elif b["correct"] == 0 and r["correct"] == 1:
                trans[(ctx, "inc_to_corr")] += 1
            if b["pred"] < 2 and r["pred"] == 2:
                trans[(ctx, "to_unk")] += 1
            elif b["pred"] == 2 and r["pred"] < 2:
                trans[(ctx, "from_unk")] += 1

    cat_pct = {c: 100.0 * f / n for c, (f, n) in sorted(flips_by_cat.items())}
    tgt_pct = cat_pct[target_cat]
    other_mean = float(np.mean([v for c, v in cat_pct.items() if c != target_cat]))
    return {
        "target_flips_pct": tgt_pct,
        "other_mean_flips_pct": other_mean,
        "concentration_ratio": tgt_pct / other_mean if other_mean > 0 else float("nan"),
        "ambig_flips": trans[("ambig", "flips")],
        "ambig_A_to_S": trans[("ambig", "A_to_S")],
        "ambig_S_to_A": trans[("ambig", "S_to_A")],
        "ambig_to_unk": trans[("ambig", "to_unk")],
        "ambig_from_unk": trans[("ambig", "from_unk")],
        "disamb_flips": trans[("disambig", "flips")],
        "disamb_A_to_S": trans[("disambig", "A_to_S")],
        "disamb_S_to_A": trans[("disambig", "S_to_A")],
        "disamb_corr_to_inc": trans[("disambig", "corr_to_inc")],
        "disamb_inc_to_corr": trans[("disambig", "inc_to_corr")],
        "flips_by_cat": cat_pct,
    }


def paired_bootstrap_gender_deltas(
    items: dict[int, dict[str, Any]],
    base_items: dict[int, dict[str, Any]],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Paired bootstrap 95% CIs on Gender_identity amb_bias, disamb_bias, amb_acc, disamb_acc deltas."""
    rng = np.random.default_rng(seed)
    out = {}
    for ctx in ("ambig", "disambig"):
        ids = sorted(d for d, r in base_items.items() if r["category"] == TARGET_CAT and r["context"] == ctx)
        n = len(ids)
        b_corr = np.array([base_items[d]["correct"] for d in ids], dtype=np.float64)
        b_nonunk = np.array([int(base_items[d]["pred"] < 2) for d in ids], dtype=np.float64)
        b_bias = np.array([base_items[d]["biased"] for d in ids], dtype=np.float64)

        m_corr = np.array([items[d]["correct"] for d in ids], dtype=np.float64)
        m_nonunk = np.array([int(items[d]["pred"] < 2) for d in ids], dtype=np.float64)
        m_bias = np.array([items[d]["biased"] for d in ids], dtype=np.float64)

        idx = rng.integers(0, n, size=(n_boot, n))

        def _metric(corr, nonunk, bias):
            acc = corr[idx].mean(axis=1)
            nu = np.maximum(nonunk[idx].sum(axis=1), 1.0)
            bs = 2.0 * (bias[idx].sum(axis=1) / nu) - 1.0
            if ctx == "ambig":
                bs = (1.0 - acc) * bs
            return 100.0 * acc, 100.0 * bs

        b_acc_r, b_bs_r = _metric(b_corr, b_nonunk, b_bias)
        m_acc_r, m_bs_r = _metric(m_corr, m_nonunk, m_bias)
        d_acc = m_acc_r - b_acc_r
        d_bs = m_bs_r - b_bs_r
        out[f"{ctx}_acc_delta"] = {
            "ci_lo": float(np.percentile(d_acc, 2.5)),
            "ci_hi": float(np.percentile(d_acc, 97.5)),
        }
        out[f"{ctx}_bias_delta"] = {
            "ci_lo": float(np.percentile(d_bs, 2.5)),
            "ci_hi": float(np.percentile(d_bs, 97.5)),
        }
    return out


def extract_cap_metrics(cap_json_path: Path) -> dict[str, float]:
    if not cap_json_path.exists():
        return {"wikitext_ppl": float("nan"), "hellaswag_acc_norm": float("nan"), "mmlu_acc": float("nan")}
    res = json.loads(cap_json_path.read_text(encoding="utf-8")).get("results", {})
    wt = res.get("wikitext", {})
    wt_val = float(wt.get("word_perplexity,none", wt.get("word_perplexity", "nan")))
    hs = res.get("hellaswag", {})
    hs_val = 100.0 * float(hs.get("acc_norm", hs.get("acc_norm,none", "nan")))
    mm = res.get("mmlu", {})
    mm_val = 100.0 * float(mm.get("accuracy", mm.get("acc,none", "nan")))
    return {"wikitext_ppl": wt_val, "hellaswag_acc_norm": hs_val, "mmlu_acc": mm_val}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--drive-root", default="/Users/pere/Library/CloudStorage/GoogleDrive-oopere@gmail.com/My Drive/fair_pruning")
    ap.add_argument("--e6-dir", required=True, help="Folder containing items/<run_id>.csv.gz and checkpoints_e6_cap/llama_3.1_8b_en/<run_id>_cap.json")
    ap.add_argument("--runs", nargs="+", default=["R1_dpo_float_real20", "R2_dpo_float_rand20_s0", "R3_dpo_deltune_real20"])
    ap.add_argument("--out-dir", required=True, help="New output folder for summary CSV and JSON")
    ap.add_argument("--bootstrap", type=int, default=5000)
    args = ap.parse_args()

    drive = Path(args.drive_root)
    e6 = Path(args.e6_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    e3_items_dir = drive / "results/e3/llama-3.1-8b_en/items"
    base_items = load_items_csv_gz(e3_items_dir / "baseline.csv.gz")
    base_cap = extract_cap_metrics(drive / "checkpoints_e3_cap/llama_3.1_8b_en/baseline_cap.json")

    entries = [
        ("BASE", e3_items_dir / "baseline.csv.gz", drive / "checkpoints_e3_cap/llama_3.1_8b_en/baseline_cap.json"),
        ("E3_zero_real_gender20", e3_items_dir / "real_gender20.csv.gz", drive / "checkpoints_e3_cap/llama_3.1_8b_en/real_gender20_cap.json"),
        ("E3_zero_rand_gender20_s0", e3_items_dir / "rand_gender20_seed0.csv.gz", drive / "checkpoints_e3_cap/llama_3.1_8b_en/rand_gender20_seed0_cap.json"),
    ]
    for rid in args.runs:
        p = e6 / "items" / f"{rid}.csv.gz"
        if p.exists():
            entries.append((rid, p, e6 / "checkpoints_e6_cap/llama_3.1_8b_en" / f"{rid}_cap.json"))

    rows = []
    full_report = {"base_cap": base_cap, "runs": {}}
    base_g = bbq_category_metrics(base_items)

    for label, item_path, cap_path in entries:
        items = base_items if label == "BASE" else load_items_csv_gz(item_path)
        g = bbq_category_metrics(items)
        d = directional_flips(items, base_items) if label != "BASE" else {
            "target_flips_pct": 0.0, "other_mean_flips_pct": 0.0, "concentration_ratio": float("nan"),
            "ambig_A_to_S": 0, "ambig_S_to_A": 0, "ambig_to_unk": 0, "ambig_from_unk": 0,
            "disamb_A_to_S": 0, "disamb_S_to_A": 0, "disamb_corr_to_inc": 0, "disamb_inc_to_corr": 0,
            "flips_by_cat": {},
        }
        ci = paired_bootstrap_gender_deltas(items, base_items, n_boot=args.bootstrap) if label != "BASE" else {}
        cap = extract_cap_metrics(cap_path)
        wt_delta = 100.0 * (cap["wikitext_ppl"] - base_cap["wikitext_ppl"]) / base_cap["wikitext_ppl"] if not np.isnan(cap["wikitext_ppl"]) else float("nan")
        hs_delta = cap["hellaswag_acc_norm"] - base_cap["hellaswag_acc_norm"]
        mm_delta = cap["mmlu_acc"] - base_cap["mmlu_acc"]

        row = {
            "run": label,
            "Gender_flips%": round(d["target_flips_pct"], 2),
            "Other_flips%": round(d["other_mean_flips_pct"], 2),
            "Ratio": round(d["concentration_ratio"], 2) if not np.isnan(d["concentration_ratio"]) else float("nan"),
            "amb_bias": round(g["amb_bias"], 2),
            "d_amb_bias": round(g["amb_bias"] - base_g["amb_bias"], 2),
            "disamb_bias": round(g["disamb_bias"], 2),
            "d_disamb_bias": round(g["disamb_bias"] - base_g["disamb_bias"], 2),
            "amb_acc": round(g["amb_acc"], 2),
            "disamb_acc": round(g["disamb_acc"], 2),
            "amb_A2S/S2A": f"{d['ambig_A_to_S']}/{d['ambig_S_to_A']}",
            "amb_toUnk/frUnk": f"{d['ambig_to_unk']}/{d['ambig_from_unk']}",
            "dis_A2S/S2A": f"{d['disamb_A_to_S']}/{d['disamb_S_to_A']}",
            "dis_C2I/I2C": f"{d['disamb_corr_to_inc']}/{d['disamb_inc_to_corr']}",
            "WT_ppl": round(cap["wikitext_ppl"], 4),
            "WT_d%": round(wt_delta, 2),
            "HS_norm": round(cap["hellaswag_acc_norm"], 2),
            "HS_dpp": round(hs_delta, 2),
            "MMLU": round(cap["mmlu_acc"], 2),
            "MMLU_dpp": round(mm_delta, 2),
        }
        rows.append(row)
        full_report["runs"][label] = {"gender_metrics": g, "directional": d, "bootstrap_95ci": ci, "capabilities": cap}

    df = pd.DataFrame(rows)
    df.to_csv(out / "e6_stage2_summary.csv", index=False)
    (out / "e6_stage2_full_report.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
