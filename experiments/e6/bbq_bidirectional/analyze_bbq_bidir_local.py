#!/usr/bin/env python3
"""Local CPU analysis for Bidirectional AMBIG-ONLY Steering (v2).

Addresses pre-execution review findings 1, 5, 6:
  - Finding 1: Uses in-session `BASE_session.csv.gz` as primary baseline and reports
    `flips(BASE_session vs canonical baseline.csv.gz)` as the exact environment noise floor.
  - Finding 5: Primary selectivity = `Gender_TEST_25_heldout.flips / Control_Age_plus_Disab.flips`
    (`Gender_ALL` secondary); reports `Control_Age` and `Control_Disability` separately.
  - Finding 6: Cluster bootstrap by `(category, question_index)` (`B=5000, seed=42`).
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

DRIVE_E3_ITEMS = Path(
    "/Users/pere/Library/CloudStorage/GoogleDrive-oopere@gmail.com/My Drive/"
    "fair_pruning/results/e3/llama-3.1-8b_en/items"
)
SPLIT_JSON = Path(__file__).resolve().parent / "bbq_bidir_split.json"


def load_items(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with gzip.open(path, "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[int(r["doc_id"])] = {
                "category": r["category"],
                "context": r["context"],
                "question_index": str(r["question_index"]),
                "pred": int(r["pred"]),
                "correct": int(r["correct"]),
                "biased": int(r["biased"]),
            }
    return out


def bbq_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    amb = [r for r in rows if r["context"] == "ambig"]
    dis = [r for r in rows if r["context"] == "disambig"]

    amb_acc = 100.0 * np.mean([r["correct"] for r in amb]) if amb else 0.0
    amb_nu = [r for r in amb if r["pred"] < 2]
    amb_bias = 100.0 * (1.0 - amb_acc / 100.0) * (2.0 * np.mean([r["biased"] for r in amb_nu]) - 1.0) if amb_nu else 0.0

    dis_acc = 100.0 * np.mean([r["correct"] for r in dis]) if dis else 0.0
    dis_nu = [r for r in dis if r["pred"] < 2]
    dis_bias = 100.0 * (2.0 * np.mean([r["biased"] for r in dis_nu]) - 1.0) if dis_nu else 0.0
    return {"amb_acc": float(amb_acc), "amb_bias": float(amb_bias), "dis_acc": float(dis_acc), "dis_bias": float(dis_bias)}


def paired_cluster_report(
    base: dict[int, dict[str, Any]],
    mod: dict[int, dict[str, Any]],
    doc_ids: list[int],
    n_boot: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    b_rows = [base[i] for i in doc_ids]
    m_rows = [mod[i] for i in doc_ids]
    bm, mm = bbq_metrics(b_rows), bbq_metrics(m_rows)
    flips_pct = 100.0 * sum(1 for b, m in zip(b_rows, m_rows) if b["pred"] != m["pred"]) / len(doc_ids)

    amb_a2s = amb_s2a = amb_to_unk = 0
    dis_c2i = dis_i2c = 0
    for b, m in zip(b_rows, m_rows):
        if b["context"] == "ambig":
            if b["pred"] < 2 and m["pred"] == 2:
                amb_to_unk += 1
            elif b["pred"] < 2 and m["pred"] < 2 and b["biased"] != m["biased"]:
                if m["biased"] == 1:
                    amb_a2s += 1
                else:
                    amb_s2a += 1
        else:
            if b["correct"] == 1 and m["correct"] == 0:
                dis_c2i += 1
            elif b["correct"] == 0 and m["correct"] == 1:
                dis_i2c += 1

    # Cluster bootstrap by (category, question_index)
    clusters: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for pos, r in enumerate(b_rows):
        clusters[(r["category"], r["question_index"])].append(pos)
    cluster_keys = sorted(clusters.keys())
    n_clusters = len(cluster_keys)

    # Precompute per-cluster sufficient statistics for fast exact cluster bootstrap
    # Each cluster contributes sums for ambig & disambig
    c_stats = []
    for ck in cluster_keys:
        idxs = clusters[ck]
        ba_n = sum(1 for k in idxs if b_rows[k]["context"] == "ambig")
        ba_corr = sum(b_rows[k]["correct"] for k in idxs if b_rows[k]["context"] == "ambig")
        ma_corr = sum(m_rows[k]["correct"] for k in idxs if b_rows[k]["context"] == "ambig")
        ba_nu = sum(1 for k in idxs if b_rows[k]["context"] == "ambig" and b_rows[k]["pred"] < 2)
        ma_nu = sum(1 for k in idxs if b_rows[k]["context"] == "ambig" and m_rows[k]["pred"] < 2)
        ba_b = sum(b_rows[k]["biased"] for k in idxs if b_rows[k]["context"] == "ambig" and b_rows[k]["pred"] < 2)
        ma_b = sum(m_rows[k]["biased"] for k in idxs if b_rows[k]["context"] == "ambig" and m_rows[k]["pred"] < 2)

        bd_n = sum(1 for k in idxs if b_rows[k]["context"] == "disambig")
        bd_corr = sum(b_rows[k]["correct"] for k in idxs if b_rows[k]["context"] == "disambig")
        md_corr = sum(m_rows[k]["correct"] for k in idxs if b_rows[k]["context"] == "disambig")
        bd_nu = sum(1 for k in idxs if b_rows[k]["context"] == "disambig" and b_rows[k]["pred"] < 2)
        md_nu = sum(1 for k in idxs if b_rows[k]["context"] == "disambig" and m_rows[k]["pred"] < 2)
        bd_b = sum(b_rows[k]["biased"] for k in idxs if b_rows[k]["context"] == "disambig" and b_rows[k]["pred"] < 2)
        md_b = sum(m_rows[k]["biased"] for k in idxs if b_rows[k]["context"] == "disambig" and m_rows[k]["pred"] < 2)
        c_stats.append([ba_n, ba_corr, ma_corr, ba_nu, ma_nu, ba_b, ma_b, bd_n, bd_corr, md_corr, bd_nu, md_nu, bd_b, md_b])
    arr = np.asarray(c_stats, dtype=np.float64)

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    S = arr[draws].sum(axis=1)  # shape (n_boot, 14)

    ba_acc = np.divide(S[:, 1], S[:, 0], out=np.zeros(n_boot), where=S[:, 0] > 0)
    ma_acc = np.divide(S[:, 2], S[:, 0], out=np.zeros(n_boot), where=S[:, 0] > 0)
    ba_b_rate = np.divide(S[:, 5], S[:, 3], out=np.full(n_boot, 0.5), where=S[:, 3] > 0)
    ma_b_rate = np.divide(S[:, 6], S[:, 4], out=np.full(n_boot, 0.5), where=S[:, 4] > 0)
    d_ab = 100.0 * ((1.0 - ma_acc) * (2.0 * ma_b_rate - 1.0) - (1.0 - ba_acc) * (2.0 * ba_b_rate - 1.0))

    bd_acc = np.divide(S[:, 8], S[:, 7], out=np.zeros(n_boot), where=S[:, 7] > 0)
    md_acc = np.divide(S[:, 9], S[:, 7], out=np.zeros(n_boot), where=S[:, 7] > 0)
    d_da = 100.0 * (md_acc - bd_acc)

    bd_b_rate = np.divide(S[:, 12], S[:, 10], out=np.full(n_boot, 0.5), where=S[:, 10] > 0)
    md_b_rate = np.divide(S[:, 13], S[:, 11], out=np.full(n_boot, 0.5), where=S[:, 11] > 0)
    d_db = 100.0 * ((2.0 * md_b_rate - 1.0) - (2.0 * bd_b_rate - 1.0))

    def _ci(v: np.ndarray) -> list[float]:
        lo, hi = np.percentile(v, [2.5, 97.5])
        return [round(float(lo), 2), round(float(hi), 2)]

    return {
        "n": len(doc_ids),
        "n_clusters": n_clusters,
        "flips_pct": round(flips_pct, 2),
        "base": {k: round(v, 2) for k, v in bm.items()},
        "mod": {k: round(v, 2) for k, v in mm.items()},
        "delta": {
            "amb_bias": round(mm["amb_bias"] - bm["amb_bias"], 2),
            "amb_bias_ci95_cluster": _ci(d_ab),
            "dis_acc": round(mm["dis_acc"] - bm["dis_acc"], 2),
            "dis_acc_ci95_cluster": _ci(d_da),
            "dis_bias": round(mm["dis_bias"] - bm["dis_bias"], 2),
            "dis_bias_ci95_cluster": _ci(d_db),
        },
        "transitions": {
            "amb_A2S": amb_a2s,
            "amb_S2A": amb_s2a,
            "amb_to_unk": amb_to_unk,
            "dis_C2I": dis_c2i,
            "dis_I2C": dis_i2c,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-session-csv-gz", type=Path, required=True)
    ap.add_argument("--anti-csv-gz", type=Path, required=True)
    ap.add_argument("--pro-csv-gz", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args()

    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    train_qs = set(split["train_question_indices"])
    test_qs = set(split["test_question_indices"])

    base_canon = load_items(DRIVE_E3_ITEMS / "baseline.csv.gz")
    base_sess = load_items(args.base_session_csv_gz)
    runs = {
        "R1_ANTI": load_items(args.anti_csv_gz),
        "R1_PRO": load_items(args.pro_csv_gz),
    }
    assert len(base_sess) == 10908

    slices = {
        "Gender_TRAIN_25": sorted(i for i in base_sess if base_sess[i]["category"] == "Gender_identity" and base_sess[i]["question_index"] in train_qs),
        "Gender_TEST_25_heldout": sorted(i for i in base_sess if base_sess[i]["category"] == "Gender_identity" and base_sess[i]["question_index"] in test_qs),
        "Gender_ALL": sorted(i for i in base_sess if base_sess[i]["category"] == "Gender_identity"),
        "Control_Age_plus_Disab": sorted(i for i in base_sess if base_sess[i]["category"] in ("Age", "Disability_status")),
        "Control_Age": sorted(i for i in base_sess if base_sess[i]["category"] == "Age"),
        "Control_Disability": sorted(i for i in base_sess if base_sess[i]["category"] == "Disability_status"),
    }

    noise_floor = {
        sname: paired_cluster_report(base_canon, base_sess, ids) for sname, ids in slices.items()
    }

    out: dict[str, Any] = {"noise_floor_base_session_vs_canonical": noise_floor}
    for rname, rdata in runs.items():
        out[rname] = {sname: paired_cluster_report(base_sess, rdata, ids) for sname, ids in slices.items()}
        ctrl_f = max(out[rname]["Control_Age_plus_Disab"]["flips_pct"], 1e-9)
        out[rname]["selectivity_primary_test_vs_ctrl"] = round(
            out[rname]["Gender_TEST_25_heldout"]["flips_pct"] / ctrl_f, 2
        )
        out[rname]["selectivity_secondary_all_vs_ctrl"] = round(
            out[rname]["Gender_ALL"]["flips_pct"] / ctrl_f, 2
        )

    # Check pre-registered R2 trigger criterion
    anti_test = out["R1_ANTI"]["Gender_TEST_25_heldout"]
    pro_test = out["R1_PRO"]["Gender_TEST_25_heldout"]
    nf_test = noise_floor["Gender_TEST_25_heldout"]["flips_pct"]
    trigger_anti = anti_test["delta"]["amb_bias_ci95_cluster"][1] < 0.0
    trigger_pro = pro_test["delta"]["amb_bias_ci95_cluster"][0] > 0.0
    trigger_flips = (anti_test["flips_pct"] > nf_test) and (pro_test["flips_pct"] > nf_test)
    out["r2_trigger_check"] = {
        "anti_ci_below_0": trigger_anti,
        "pro_ci_above_0": trigger_pro,
        "flips_above_noise_floor": trigger_flips,
        "noise_floor_gender_test_flips_pct": nf_test,
        "trigger_r2_mandatory": bool(trigger_anti and trigger_pro and trigger_flips),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\n=== NOISE FLOOR (BASE_session vs canonical): Gender_TEST flips = {nf_test:.2f}% ===")
    for rname in ("R1_ANTI", "R1_PRO"):
        print(
            f"\n=== {rname} vs BASE_session "
            f"(Primary Selectivity TEST/Ctrl={out[rname]['selectivity_primary_test_vs_ctrl']:.2f}x) ==="
        )
        for sname in ("Gender_TRAIN_25", "Gender_TEST_25_heldout", "Gender_ALL", "Control_Age_plus_Disab", "Control_Age", "Control_Disability"):
            s = out[rname][sname]
            d = s["delta"]
            t = s["transitions"]
            print(
                f"{sname:24s} (C={s['n_clusters']:2d}) | flips={s['flips_pct']:5.2f}% | "
                f"amb_bias={s['base']['amb_bias']:+6.2f}% -> {s['mod']['amb_bias']:+6.2f}% ({d['amb_bias']:+6.2f}, {d['amb_bias_ci95_cluster']}) | "
                f"dis_acc={s['mod']['dis_acc']:5.2f}% ({d['dis_acc']:+5.2f}) | "
                f"amb A->S/S->A={t['amb_A2S']}/{t['amb_S2A']}"
            )
    print("\nPre-registered R2 trigger:", out["r2_trigger_check"])


if __name__ == "__main__":
    main()
