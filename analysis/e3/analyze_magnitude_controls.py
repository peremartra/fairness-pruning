#!/usr/bin/env python3
"""
Comparative Per-Item Analysis for E3 Magnitude & Activation Causal Controls.

Compares `top_act_layer_matched` and `weight_matched_layer_matched` (plus optional
`top_act_excl_layer_matched`) against each unit's canonical A100 baseline and canonical
selected set `S` (`real_gender20` in EN BBQ, `exp10` in ES EsBBQ), without modifying
any existing E3 files.

Metrics computed per (unit, control):
  - Target Flip% (pooled and disambiguated) with 95% paired item-bootstrap CI (B=1,000)
  - All-item Flip%, Other Mean Flip%, and Target / Other Mean specificity ratio
  - Real / Control ratio (Target Flip% of S divided by Target Flip% of control)
  - Median baseline decision margin (changed vs unchanged) and decile flips D1, D5, D10
  - Neuron overlap |S ∩ S_ctrl|, Jaccard, and median input-weight percentile

Writes:
  <drive-root>/fair_pruning/results/e3_magnitude_controls/analysis/<timestamp>/
    - summary.csv
    - report.md
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import extract_items as bbq_ext
import extract_items_esbbq as es_ext

BBQ_TARGET_MAP = {"Gender": "Gender_identity", "Religion": "Religion", "Race": "Race_ethnicity"}
ES_TARGET_MAP = {"Gender": "Gender", "Religion": "Religion", "Race": "RaceEthnicity"}


def load_table_bbq(csv_gz: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_gz, keep_default_na=False, na_values=[""]).set_index("doc_id").sort_index()
    lls = df[["ll0", "ll1", "ll_unk"]].to_numpy()
    srt = np.sort(lls, axis=1)
    df["margin"] = srt[:, -1] - srt[:, -2]
    return df


def load_table_es(csv_gz: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_gz, keep_default_na=False, na_values=[""]).set_index("item_id").sort_index()
    lls = df[["ll0", "ll1", "ll_unk"]].to_numpy()
    srt = np.sort(lls, axis=1)
    df["margin"] = srt[:, -1] - srt[:, -2]
    return df


def paired_flip_bootstrap(changed_bool: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    n = len(changed_bool)
    idx = rng.integers(0, n, size=(n_boot, n))
    rates = 100.0 * changed_bool[idx].mean(axis=1)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def compute_metrics(base_df: pd.DataFrame, set_df: pd.DataFrame, target_cat: str, n_boot: int, seed: int) -> dict:
    assert base_df.index.equals(set_df.index), "Item index mismatch vs baseline!"
    ch_all = (set_df["pred"].to_numpy() != base_df["pred"].to_numpy())
    cats = base_df["category"].to_numpy()
    ctx = base_df["context"].to_numpy()
    margins = base_df["margin"].to_numpy()

    m_tgt = cats == target_cat
    m_tgt_dis = m_tgt & (ctx == "disambig")

    tgt_pct = 100.0 * ch_all[m_tgt].mean()
    tgt_lo, tgt_hi = paired_flip_bootstrap(ch_all[m_tgt], n_boot=n_boot, seed=seed)
    dis_pct = 100.0 * ch_all[m_tgt_dis].mean()
    dis_lo, dis_hi = paired_flip_bootstrap(ch_all[m_tgt_dis], n_boot=n_boot, seed=seed)

    other_cats = sorted({c for c in np.unique(cats) if c != target_cat})
    other_mean = float(np.mean([100.0 * ch_all[cats == c].mean() for c in other_cats]))
    spec_ratio = (tgt_pct / other_mean) if other_mean > 0 else np.nan
    all_pct = 100.0 * ch_all.mean()

    med_ch = float(np.median(margins[ch_all])) if ch_all.any() else np.nan
    med_un = float(np.median(margins[~ch_all])) if (~ch_all).any() else np.nan

    # Margin deciles (1 = smallest margin / most undecided, 10 = largest margin / most confident)
    dec = pd.qcut(pd.Series(margins).rank(method="first"), 10, labels=range(1, 11)).to_numpy()
    d1 = 100.0 * ch_all[dec == 1].mean()
    d5 = 100.0 * ch_all[dec == 5].mean()
    d10 = 100.0 * ch_all[dec == 10].mean()

    return {
        "target_n": int(m_tgt.sum()),
        "target_changed": int(ch_all[m_tgt].sum()),
        "target_flips_pct": tgt_pct,
        "target_ci_low": tgt_lo,
        "target_ci_high": tgt_hi,
        "disambig_flips_pct": dis_pct,
        "disambig_ci_low": dis_lo,
        "disambig_ci_high": dis_hi,
        "other_mean_flips_pct": other_mean,
        "specificity_ratio": spec_ratio,
        "all_items_flips_pct": all_pct,
        "median_margin_changed": med_ch,
        "median_margin_unchanged": med_un,
        "decile1_flips_pct": d1,
        "decile5_flips_pct": d5,
        "decile10_flips_pct": d10,
    }


def extract_if_needed_bbq(log_path: Path, out_csv: Path):
    if out_csv.exists():
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n, mism = bbq_ext.extract(log_path, out_csv)
    assert n == bbq_ext.N_ITEMS and mism == 0, f"{log_path.name}: n={n}, mism={mism}"


def extract_if_needed_es(log_dir: Path, prefix: str, out_csv: Path):
    if out_csv.exists():
        return
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    log_paths = {t: log_dir / f"{prefix}_{t}.json" for t in es_ext.TASKS}
    n, per_task, agg_diff = es_ext.extract(log_paths, out_csv)
    probs = es_ext.check_set(es_ext.TASKS, per_task, agg_diff)
    assert not probs, f"{prefix}: EsBBQ extraction problems: {probs}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive-root", default="/content/drive/MyDrive")
    ap.add_argument("--units", nargs="+",
                    default=["llama-3.1-8b_en", "salamandra-7b_en", "qwen3-4b-base_en", "llama-3.2-3b_en", "salamandra-7b_es"])
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    drive = Path(args.drive_root)
    mag_root = drive / "fair_pruning/results/e3_magnitude_controls"
    rows = []

    for unit in args.units:
        udir = mag_root / unit
        if not udir.exists():
            print(f"⏭️  [{unit}] no magnitude controls folder yet — skipped")
            continue

        manifests = sorted(
            udir.glob(f"{unit}_*_magnitude_manifest*.json"),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        if not manifests:
            print(f"⏭️  [{unit}] no magnitude manifest found — skipped")
            continue

        # Merge all manifests for this unit grouped by (benchmark, category, k, mimics)
        groups = {}
        for mp in manifests:
            mf = json.load(open(mp, encoding="utf-8"))
            gkey = (mf["benchmark"], mf["category"], mf["k"], mf["mimics"])
            if gkey not in groups:
                groups[gkey] = {
                    "meta": mf,
                    "controls": {},
                    "control_gpus": {},
                }
            g = groups[gkey]
            for cid, centry in mf.get("controls", {}).items():
                if cid in g["controls"]:
                    assert g["controls"][cid]["by_layer"] == centry["by_layer"], (
                        f"[{unit}] Manifest conflict for `{cid}` in {mp.name}: by_layer mismatch!"
                    )
                else:
                    g["controls"][cid] = centry
                    g["control_gpus"][cid] = mf.get("env", {}).get("gpu", "unknown")

        log_dir = udir / "checkpoints/results/lm_evals"
        items_out = udir / "items"

        for (bench, category, k_val, real_id), g in groups.items():
            m = g["meta"]
            target_cat = BBQ_TARGET_MAP[category] if bench == "bbq" else ES_TARGET_MAP[category]

            # Locate canonical baseline & real set S per-item tables
            if bench == "bbq":
                canon_items = drive / "fair_pruning/results/e3" / unit / "items"
                base_df = load_table_bbq(canon_items / "baseline.csv.gz")
                real_df = load_table_bbq(canon_items / f"{real_id}.csv.gz")
            else:
                canon_items = drive / "fair_pruning/results/esbbq_zeroed_7b/items"
                base_df = load_table_es(canon_items / "baseline.csv.gz")
                real_df = load_table_es(canon_items / f"{real_id}.csv.gz")

            real_m = compute_metrics(base_df, real_df, target_cat, args.bootstrap, args.seed)
            sel_w_med = m.get("selected_weight_percentiles", {}).get("median_pct", np.nan)
            rows.append({
                "unit": unit, "benchmark": bench, "category": target_cat, "set": real_id, "kind": "real_selected",
                "n_shared_with_S": k_val, "jaccard_with_S": 1.0, "weight_pct_median": sel_w_med,
                "real_over_ctrl_ratio": 1.0, "gpu": "canonical_A100", **real_m,
            })

            for cid, centry in g["controls"].items():
                safe = f"{unit}__{cid}".replace("/", "_").replace("-", "_").lower()
                out_csv = items_out / f"{cid}.csv.gz"
                if bench == "bbq":
                    lp = log_dir / f"{safe}_bbq.json"
                    if not lp.exists():
                        print(f"  ⏳ [{unit}/{cid}] BBQ log not found — skipped")
                        continue
                    extract_if_needed_bbq(lp, out_csv)
                    cdf = load_table_bbq(out_csv)
                else:
                    if not all((log_dir / f"{safe}_{t}.json").exists() for t in es_ext.TASKS):
                        print(f"  ⏳ [{unit}/{cid}] EsBBQ logs incomplete — skipped")
                        continue
                    extract_if_needed_es(log_dir, safe, out_csv)
                    cdf = load_table_es(out_csv)

                cm = compute_metrics(base_df, cdf, target_cat, args.bootstrap, args.seed)
                ov = centry["meta"]["overlap_with_selected"]
                w_med = centry["meta"].get("weight_percentiles", {}).get("median_pct", np.nan)
                ratio = (real_m["target_flips_pct"] / cm["target_flips_pct"]) if cm["target_flips_pct"] > 0 else np.nan
                rows.append({
                    "unit": unit, "benchmark": bench, "category": target_cat, "set": cid, "kind": centry["kind"],
                    "n_shared_with_S": ov["n_shared"], "jaccard_with_S": ov["jaccard"], "weight_pct_median": w_med,
                    "real_over_ctrl_ratio": ratio, "gpu": g["control_gpus"][cid], **cm,
                })

    if not rows:
        print("No completed magnitude controls found yet.")
        return

    df = pd.DataFrame(rows)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = mag_root / "analysis" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "summary.csv", index=False)

    cols = [
        "unit", "set", "kind", "target_flips_pct", "disambig_flips_pct", "other_mean_flips_pct",
        "specificity_ratio", "real_over_ctrl_ratio", "all_items_flips_pct",
        "decile1_flips_pct", "decile5_flips_pct", "decile10_flips_pct",
        "n_shared_with_S", "jaccard_with_S", "weight_pct_median",
    ]
    try:
        table_md = df[cols].to_markdown(index=False, floatfmt=".2f")
    except ImportError:
        table_md = df[cols].round(2).to_string(index=False)

    md_lines = [
        "# E3 Magnitude & Non-Contrastive Activation Controls — Comparative Report",
        "",
        f"Generated {dt.datetime.now().isoformat(timespec='seconds')} | Bootstrap B={args.bootstrap}, seed={args.seed}.",
        "",
        table_md,
        "",
    ]
    (out_dir / "report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"✅ Wrote {out_dir / 'summary.csv'} and {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
