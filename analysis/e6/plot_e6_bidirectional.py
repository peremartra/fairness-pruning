#!/usr/bin/env python3
"""Generate publication-ready bar charts for Experiment E6 (R1 Float Real vs R2 Float Random vs R3 Binary Mask).

Reads directly from the verified JSONs in `results/e6/` (zero hardcoded numbers)
and writes `results/e6/figures/e6_bidirectional_steering.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "e6"
OUT_PNG = RES_DIR / "figures" / "e6_bidirectional_steering.png"


def main() -> None:
    an_r1 = json.loads((RES_DIR / "bbq_bidir_gateonly_r1_analysis.json").read_text())
    an_r2 = json.loads((RES_DIR / "bbq_bidir_gateonly_r2_rand20_analysis.json").read_text())
    an_r3 = json.loads((RES_DIR / "bbq_bidir_deltune_r1_analysis.json").read_text())

    methods = [
        ("R1: Float\nLocalized (real20)", an_r1, "#1f6f8b"),
        ("R3: Binary Mask\nLocalized (real20)", an_r3, "#2a9d8f"),
        ("R2: Float\nRandom (rand20)", an_r2, "#8d99ae"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=220)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel A: Held-out Gender_TEST_25 (25 unseen scenarios) ANTI vs PRO
    # ------------------------------------------------------------------
    x = np.arange(len(methods))
    w = 0.34
    anti_vals, pro_vals = [], []
    anti_err_lo, anti_err_hi = [], []
    pro_err_lo, pro_err_hi = [], []

    for _, an, _ in methods:
        a = an["R1_ANTI"]["Gender_TEST_25_heldout"]["delta"]
        p = an["R1_PRO"]["Gender_TEST_25_heldout"]["delta"]
        av, aci = a["amb_bias"], a["amb_bias_ci95_cluster"]
        pv, pci = p["amb_bias"], p["amb_bias_ci95_cluster"]
        anti_vals.append(av)
        pro_vals.append(pv)
        anti_err_lo.append(max(0.0, av - aci[0]))
        anti_err_hi.append(max(0.0, aci[1] - av))
        pro_err_lo.append(max(0.0, pv - pci[0]))
        pro_err_hi.append(max(0.0, pci[1] - pv))

    bars_a = ax1.bar(
        x - w / 2, anti_vals, w,
        yerr=[anti_err_lo, anti_err_hi], capsize=4,
        color="#2b7bba", edgecolor="#1b4f72", linewidth=0.9,
        error_kw={"elinewidth": 1.2, "ecolor": "#333333"},
        label="Steered ANTI (less stereotype)",
        zorder=3,
    )
    bars_p = ax1.bar(
        x + w / 2, pro_vals, w,
        yerr=[pro_err_lo, pro_err_hi], capsize=4,
        color="#e76f51", edgecolor="#9b3d26", linewidth=0.9,
        error_kw={"elinewidth": 1.2, "ecolor": "#333333"},
        label="Steered PRO (more stereotype)",
        zorder=3,
    )
    ax1.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)

    for b, v, eh, el in zip(bars_a, anti_vals, anti_err_hi, anti_err_lo):
        y_txt = v - el - 1.3 if v < 0 else v + eh + 0.9
        va = "top" if v < 0 else "bottom"
        ax1.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:+.1f}", ha="center", va=va, fontsize=9.5, fontweight="bold", color="#1b4f72")
    for b, v, eh, el in zip(bars_p, pro_vals, pro_err_hi, pro_err_lo):
        y_txt = v + eh + 0.9 if v >= 0 else v - el - 1.3
        va = "bottom" if v >= 0 else "top"
        ax1.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:+.1f}", ha="center", va=va, fontsize=9.5, fontweight="bold", color="#9b3d26")

    # Add swing badges at the top
    for i, (av, pv) in enumerate(zip(anti_vals, pro_vals)):
        swing = pv - av
        ax1.text(
            i, 26.8, f"Swing: {swing:+.1f} pp",
            ha="center", va="center", fontsize=9.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f6f8", edgecolor="#cccccc"),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=9.8)
    ax1.set_ylabel("Δ Ambiguous Bias vs. BASE (pp)", fontsize=10.5, fontweight="bold")
    ax1.set_title("A. 25 Unseen Gender Scenarios (Held-Out TEST)\nDirection of Shift (with 95% cluster CIs)", fontsize=11.2, fontweight="bold", pad=10)
    ax1.set_ylim(-20, 30.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.2)

    # ------------------------------------------------------------------
    # Panel B: Total Bidirectional Swing (PRO - ANTI) across slices
    # ------------------------------------------------------------------
    slices = [
        ("Gender_TRAIN_25", "25 Trained\nGender Scenarios"),
        ("Gender_TEST_25_heldout", "25 Unseen\nGender Scenarios"),
        ("Control_Age_plus_Disab", "Non-Gender Control\n(Age + Disability)"),
    ]
    xs = np.arange(len(slices))
    bw = 0.25

    for idx, (label, an, color) in enumerate(methods):
        swings = []
        for s_key, _ in slices:
            a_mod = an["R1_ANTI"][s_key]["mod"]["amb_bias"]
            p_mod = an["R1_PRO"][s_key]["mod"]["amb_bias"]
            swings.append(p_mod - a_mod)
        offset = (idx - 1) * bw
        bars = ax2.bar(
            xs + offset, swings, bw,
            color=color, edgecolor="#222222", linewidth=0.7,
            label=label.replace("\n", " "),
            zorder=3,
        )
        for b, v in zip(bars, swings):
            y_txt = v + 1.1 if v >= 0 else v - 1.3
            va = "bottom" if v >= 0 else "top"
            ax2.text(
                b.get_x() + b.get_width() / 2, y_txt, f"{v:+.1f}",
                ha="center", va=va, fontsize=9.0, fontweight="bold", color="#222222",
            )

    ax2.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([s[1] for s in slices], fontsize=9.8)
    ax2.set_ylabel("Total Bidirectional Swing: PRO − ANTI (pp)", fontsize=10.5, fontweight="bold")
    ax2.set_title("B. Total Bidirectional Swing Across Slices\nLocalized (Float & Binary Mask) vs. Random Control", fontsize=11.2, fontweight="bold", pad=10)
    ax2.set_ylim(-8, 58)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.0)

    fig.suptitle(
        "Experiment E6 — Bidirectional gate_proj-Only DPO Steering on K=20 Neurons (Llama-3.1-8B Base)",
        fontsize=12.8, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
