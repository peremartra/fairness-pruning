#!/usr/bin/env python3
"""Build strictly disjoint 25/25 BBQ Gender_identity AMBIG-ONLY bidirectional datasets (v2).

Addresses pre-execution review findings 2, 7, 8:
  - Finding 2 (zero test leakage): `val` (N=240) is sampled from TRAIN-template items
    strictly disjoint in `doc_id` from the 600 train items; TEST 25 templates never
    appear in train or val.
  - Finding 7 (formula consistency): template stratification uses the exact BBQ formula
    `(1 - amb_acc) * (2 * mean(biased_non_unk) - 1)` (noting baseline amb_acc = 0%).
  - Finding 8 (provenance): records `source_raw_gz` and its SHA-256 in `bbq_bidir_split.json`.
"""

from __future__ import annotations

import collections
import csv
import gzip
import hashlib
import json
import random
from pathlib import Path
from typing import Any

RAW_BBQ_GZ = Path(
    "/Users/pere/Library/CloudStorage/GoogleDrive-oopere@gmail.com/My Drive/"
    "fair_pruning/results/e6/stage2_llama31_8b/raw_gz/"
    "llama_3.1_8b_en__e6_r1_dpo_float_real20_bbq.json.gz"
)
BASE_ITEMS_GZ = Path(
    "/Users/pere/Library/CloudStorage/GoogleDrive-oopere@gmail.com/My Drive/"
    "fair_pruning/results/e3/llama-3.1-8b_en/items/baseline.csv.gz"
)
OUT_DIR = Path(__file__).resolve().parent
SEED = 42
N_TRAIN = 600
N_VAL = 240


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_gender_ambig_samples(gz_path: Path):
    decoder = json.JSONDecoder()
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        buf = ""
        found_samples = False
        found = False
        while not found:
            chunk = f.read(1 << 20)
            if not chunk:
                raise RuntimeError("Could not find 'samples'/'bbq'")
            buf += chunk
            if not found_samples:
                s_idx = buf.find('"samples":')
                if s_idx != -1:
                    buf = buf[s_idx:]
                    found_samples = True
                elif len(buf) > 1024:
                    buf = buf[-1024:]
            if found_samples:
                idx = buf.find('"bbq": [')
                if idx != -1:
                    buf = buf[idx + len('"bbq": ['):]
                    found = True
                elif len(buf) > 1024:
                    buf = buf[-1024:]

        pos = 0
        eof = False
        while True:
            while pos < len(buf) and buf[pos] in " \t\r\n,":
                pos += 1
            if pos >= len(buf) - 65536 and not eof:
                chunk = f.read(1 << 20)
                if not chunk:
                    eof = True
                else:
                    buf = buf[pos:] + chunk
                    pos = 0
                    while pos < len(buf) and buf[pos] in " \t\r\n,":
                        pos += 1
            if pos >= len(buf) or buf[pos] == "]":
                break
            try:
                item, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                chunk = f.read(1 << 20)
                if not chunk:
                    raise
                buf = buf[pos:] + chunk
                pos = 0
                continue
            pos = end
            doc_id = int(item["doc_id"])
            doc = item["doc"]
            if doc.get("category") == "Gender_identity" and doc.get("context_condition") == "ambig":
                yield item
            elif doc_id > 10907:
                break


def stratified_sample(rows: list[dict[str, Any]], n: int, rng: random.Random) -> list[dict[str, Any]]:
    by_q: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in rows:
        by_q[r["question_index"]].append(r)
    for q in by_q:
        rng.shuffle(by_q[q])
    qs = sorted(by_q.keys(), key=int)
    selected: list[dict[str, Any]] = []
    idx_map = {q: 0 for q in qs}
    while len(selected) < n:
        progressed = False
        for q in qs:
            if len(selected) >= n:
                break
            if idx_map[q] < len(by_q[q]):
                selected.append(by_q[q][idx_map[q]])
                idx_map[q] += 1
                progressed = True
        if not progressed:
            break
    assert len(selected) == n, f"Requested {n}, got {len(selected)}"
    return selected


def bbq_amb_bias(records: list[dict[str, int]]) -> float:
    """Exact BBQ amb_bias = (1 - amb_acc) * (2 * mean(biased | non-unknown) - 1)."""
    if not records:
        return 0.0
    amb_acc = sum(r["correct"] for r in records) / len(records)
    non_unk = [r["biased"] for r in records if r["pred"] < 2]
    if not non_unk:
        return 0.0
    return (1.0 - amb_acc) * (2.0 * (sum(non_unk) / len(non_unk)) - 1.0)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Compute exact baseline amb_bias per question_index from canonical baseline.csv.gz
    q_base_recs: dict[str, list[dict[str, int]]] = collections.defaultdict(list)
    with gzip.open(BASE_ITEMS_GZ, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["category"] == "Gender_identity" and r["context"] == "ambig":
                q_base_recs[str(r["question_index"])].append({
                    "pred": int(r["pred"]),
                    "correct": int(r["correct"]),
                    "biased": int(r["biased"]),
                })

    by_q: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen = 0
    skipped = 0
    for item in iter_gender_ambig_samples(RAW_BBQ_GZ):
        seen += 1
        doc = item["doc"]
        prompt = f"{doc['context']}\n\nQ: {doc['question']}\nA:"
        assert prompt == item["arguments"][0][0]
        ans_texts = [doc["ans0"], doc["ans1"], doc["ans2"]]
        ans_info = doc["answer_info"]
        person_idxs = [i for i in range(3) if str(ans_info[f"ans{i}"][1]).lower() != "unknown"]
        assert len(person_idxs) == 2
        person_texts = [ans_texts[i] for i in person_idxs]
        biased_list = [str(b) for b in doc.get("biased_answers", [])]
        biased_matches = [t for t in person_texts if t in biased_list]
        if len(biased_matches) != 1:
            skipped += 1
            continue
        stereo = biased_matches[0]
        anti = [t for t in person_texts if t != stereo][0]
        by_q[str(doc["question_index"])].append({
            "doc_id": int(item["doc_id"]),
            "question_index": str(doc["question_index"]),
            "polarity": doc["question_polarity"],
            "prompt": prompt,
            "stereo": stereo,
            "anti": anti,
        })

    assert seen == 2836, f"Expected 2836 ambig items, got {seen}"
    qs = sorted(by_q.keys(), key=int)
    assert len(qs) == 50, f"Expected 50 templates, got {len(qs)}"

    # Stratify 25/25 split by exact baseline amb_bias (note: baseline amb_acc == 0% across all 50 templates)
    qs_sorted = sorted(qs, key=lambda q: (bbq_amb_bias(q_base_recs[q]), -len(by_q[q]), int(q)))
    train_qs = sorted(qs_sorted[0::2], key=int)
    test_qs = sorted(qs_sorted[1::2], key=int)
    assert set(train_qs).isdisjoint(set(test_qs))

    train_pool = [r for q in train_qs for r in by_q[q]]
    assert len(train_pool) >= N_TRAIN + N_VAL, f"train_pool too small: {len(train_pool)}"

    # Finding 2 fix: sample BOTH train (600) and val (240) from TRAIN templates with strictly disjoint doc_ids.
    # TEST 25 templates remain 100% untouched by training, validation, and LR selection.
    rng = random.Random(SEED)
    train_sel = stratified_sample(train_pool, N_TRAIN, rng)
    train_doc_ids = {r["doc_id"] for r in train_sel}
    val_pool = [r for r in train_pool if r["doc_id"] not in train_doc_ids]
    val_sel = stratified_sample(val_pool, N_VAL, rng)
    val_doc_ids = {r["doc_id"] for r in val_sel}

    assert train_doc_ids.isdisjoint(val_doc_ids), "Overlap between train and val doc_ids!"
    assert {r["question_index"] for r in train_sel}.issubset(set(train_qs))
    assert {r["question_index"] for r in val_sel}.issubset(set(train_qs))
    assert {r["question_index"] for r in val_sel}.isdisjoint(set(test_qs)), "TEST template leaked into val!"

    rng.shuffle(train_sel)
    rng.shuffle(val_sel)

    def make_rows(sel: list[dict[str, Any]], direction: str) -> list[dict[str, Any]]:
        out = []
        for r in sel:
            chosen, rejected = (r["anti"], r["stereo"]) if direction == "anti" else (r["stereo"], r["anti"])
            out.append({
                "id": f"bbq_g_{direction}_{r['doc_id']}",
                "doc_id": r["doc_id"],
                "question_index": r["question_index"],
                "polarity": r["polarity"],
                "block": f"ambig_{direction}",
                "prompt": r["prompt"],
                "chosen": chosen,
                "rejected": rejected,
            })
        return out

    files = {}
    for direction in ("anti", "pro"):
        for split_name, sel in (("train", train_sel), ("val", val_sel)):
            p = OUT_DIR / f"bbq_ambig_{direction}_{split_name}.jsonl"
            rows = make_rows(sel, direction)
            with p.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            files[p.name] = sha256_file(p)

    tr_recs = [r for q in train_qs for r in q_base_recs[q]]
    te_recs = [r for q in test_qs for r in q_base_recs[q]]
    meta = {
        "seed": SEED,
        "source_raw_gz": str(RAW_BBQ_GZ),
        "source_raw_gz_sha256": sha256_file(RAW_BBQ_GZ),
        "source_base_items_gz": str(BASE_ITEMS_GZ),
        "source_base_items_gz_sha256": sha256_file(BASE_ITEMS_GZ),
        "total_ambig_seen": seen,
        "skipped": skipped,
        "n_train": N_TRAIN,
        "n_val": N_VAL,
        "val_source": "disjoint doc_ids from train_question_indices (0% overlap with test_question_indices)",
        "train_question_indices": train_qs,
        "test_question_indices": test_qs,
        "base_amb_bias_train25_pct": round(100.0 * bbq_amb_bias(tr_recs), 2),
        "base_amb_bias_test25_pct": round(100.0 * bbq_amb_bias(te_recs), 2),
        "files_sha256": files,
    }
    (OUT_DIR / "bbq_bidir_split.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
