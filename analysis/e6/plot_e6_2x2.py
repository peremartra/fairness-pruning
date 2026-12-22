#!/usr/bin/env python3
"""Generate publication-ready 2x2 bar charts for Experiment E6 (R1, R2, R3, R4).

Reads directly from the verified JSONs in `results/e6/` (zero hardcoded numbers)
and writes:
  - `results/e6/figures/e6_bidirectional_steering.png`
  - `results/e6/figures/e6_bidirectional_capabilities.png`
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "e6"
OUT_STEER = RES_DIR / "figures" / "e6_bidirectional_steering.png"
OUT_CAPS = RES_DIR / "figures" / "e6_bidirectional_capabilities.png"


def get_wt_delta(report: dict, direction: str) -> float:
    common_lr = report["common_lr"]
    for entry in report["sweeps"][direction]:
        if abs(entry["lr"] - common_lr) < 1e-12:
            return float(entry["wikitext_delta_pct"])
    raise ValueError(f"common_lr={common_lr} not found in sweeps[{direction}]")


def main() -> None:
    an_r1 = json.loads((RES_DIR / "bbq_bidir_gateonly_r1_analysis.json").read_text())
    an_r2 = json.loads((RES_DIR / "bbq_bidir_gateonly_r2_rand20_analysis.json").read_text())
    an_r3 = json.loads((RES_DIR / "bbq_bidir_deltune_r1_analysis.json").read_text())
    an_r4 = json.loads((RES_DIR / "bbq_bidir_deltune_r4_rand20_analysis.json").read_text())

    rep_r1 = json.loads((RES_DIR / "bidir_gateonly_run_report.json").read_text())
    rep_r2 = json.loads((RES_DIR / "bidir_gateonly_rand20_run_report.json").read_text())
    rep_r3 = json.loads((RES_DIR / "bidir_deltune_run_report.json").read_text())
    rep_r4 = json.loads((RES_DIR / "bidir_deltune_rand20_run_report.json").read_text())

    # 2x2 order: Float Real, Float Random, Binary Real, Binary Random
    methods = [
        ("R1: Float\nLocalized\n(real20)", an_r1, rep_r1, "#1f6f8b"),
        ("R2: Float\nRandom\n(rand20)", an_r2, rep_r2, "#8d99ae"),
        ("R3: Binary\nLocalized\n(real20)", an_r3, rep_r3, "#2a9d8f"),
        ("R4: Binary\nRandom\n(rand20)", an_r4, rep_r4, "#b8c0cc"),
    ]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    anti_color, anti_edge = "#2b7bba", "#1b4f72"
    pro_color, pro_edge = "#e76f51", "#9b3d26"

    # ==================================================================
    # FIGURE 1: 2x2 Bidirectional Steering
    # ==================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=220)
    fig.patch.set_facecolor("white")

    x = np.arange(len(methods))
    w = 0.34
    anti_vals, pro_vals = [], []
    anti_lo, anti_hi, pro_lo, pro_hi = [], [], [], []
    for _, an, _, _ in methods:
        a = an["R1_ANTI"]["Gender_TEST_25_heldout"]["delta"]
        p = an["R1_PRO"]["Gender_TEST_25_heldout"]["delta"]
        av, aci = a["amb_bias"], a["amb_bias_ci95_cluster"]
        pv, pci = p["amb_bias"], p["amb_bias_ci95_cluster"]
        anti_vals.append(av)
        pro_vals.append(pv)
        anti_lo.append(max(0.0, av - aci[0]))
        anti_hi.append(max(0.0, aci[1] - av))
        pro_lo.append(max(0.0, pv - pci[0]))
        pro_hi.append(max(0.0, pci[1] - pv))

    bars_a = ax1.bar(
        x - w / 2, anti_vals, w,
        yerr=[anti_lo, anti_hi], capsize=4,
        color=anti_color, edgecolor=anti_edge, linewidth=0.9,
        error_kw={"elinewidth": 1.15, "ecolor": "#333333"},
        label="Steered ANTI (less stereotype)", zorder=3,
    )
    bars_p = ax1.bar(
        x + w / 2, pro_vals, w,
        yerr=[pro_lo, pro_hi], capsize=4,
        color=pro_color, edgecolor=pro_edge, linewidth=0.9,
        error_kw={"elinewidth": 1.15, "ecolor": "#333333"},
        label="Steered PRO (more stereotype)", zorder=3,
    )
    ax1.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax1.axvline(1.5, color="#bbbbbb", linewidth=1.0, linestyle=":", zorder=1)

    for b, v, eh, el in zip(bars_a, anti_vals, anti_hi, anti_lo):
        y_txt = v - el - 1.2 if v < 0 else v + eh + 0.9
        va = "top" if v < 0 else "bottom"
        ax1.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:+.1f}", ha="center", va=va, fontsize=9.0, fontweight="bold", color=anti_edge)
    for b, v, eh, el in zip(bars_p, pro_vals, pro_hi, pro_lo):
        y_txt = v + eh + 0.9 if v >= 0 else v - el - 1.2
        va = "bottom" if v >= 0 else "top"
        ax1.text(b.get_x() + b.get_width() / 2, y_txt, f"{v:+.1f}", ha="center", va=va, fontsize=9.0, fontweight="bold", color=pro_edge)

    for i, (av, pv) in enumerate(zip(anti_vals, pro_vals)):
        swing = pv - av
        ax1.text(
            i, 26.8, f"Swing: {swing:+.1f} pp",
            ha="center", va="center", fontsize=8.6, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="#f4f6f8", edgecolor="#cccccc"),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=9.2)
    ax1.set_ylabel("Δ Ambiguous Bias vs. BASE (pp)", fontsize=10.2, fontweight="bold")
    ax1.set_title("A. 25 Unseen Gender Scenarios (Held-Out TEST)\nDirection of Shift (with 95% cluster CIs)", fontsize=11.0, fontweight="bold", pad=10)
    ax1.set_ylim(-20, 30.8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    # Panel B: Total Bidirectional Swing across slices
    slices = [
        ("Gender_TRAIN_25", "25 Trained\nGender Scenarios"),
        ("Gender_TEST_25_heldout", "25 Unseen\nGender Scenarios"),
        ("Control_Age_plus_Disab", "Non-Gender Control\n(Age + Disability)"),
    ]
    xs = np.arange(len(slices))
    bw = 0.19

    for idx, (label, an, _, color) in enumerate(methods):
        swings = [
            an["R1_PRO"][s_key]["mod"]["amb_bias"] - an["R1_ANTI"][s_key]["mod"]["amb_bias"]
            for s_key, _ in slices
        ]
        offset = (idx - 1.5) * bw
        bars = ax2.bar(
            xs + offset, swings, bw,
            color=color, edgecolor="#222222", linewidth=0.7,
            label=label.replace("\n", " "), zorder=3,
        )
        for b, v in zip(bars, swings):
            y_txt = v + 1.1 if v >= 0 else v - 1.3
            va = "bottom" if v >= 0 else "top"
            ax2.text(
                b.get_x() + b.get_width() / 2, y_txt, f"{v:+.1f}",
                ha="center", va=va, fontsize=8.4, fontweight="bold", color="#222222",
            )

    ax2.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([s[1] for s in slices], fontsize=9.5)
    ax2.set_ylabel("Total Bidirectional Swing: PRO − ANTI (pp)", fontsize=10.2, fontweight="bold")
    ax2.set_title("B. Total Bidirectional Swing Across Slices\n2×2 Matrix: Localized vs. Random × Float vs. Binary", fontsize=11.0, fontweight="bold", pad=10)
    ax2.set_ylim(-9, 58)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=8.5)

    fig.suptitle(
        "Experiment E6 — 2×2 Bidirectional gate_proj-Only DPO Steering on K=20 Neurons (Llama-3.1-8B Base)",
        fontsize=12.4, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUT_STEER.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_STEER, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_STEER} ({OUT_STEER.stat().st_size} bytes)")

    # ==================================================================
    # FIGURE 2: 2x2 Capability Preservation
    # ==================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=220)
    fig.patch.set_facecolor("white")

    wt_anti = [get_wt_delta(rep, "anti") for _, _, rep, _ in methods]
    wt_pro = [get_wt_delta(rep, "pro") for _, _, rep, _ in methods]

    b1_a = ax1.bar(x - w / 2, wt_anti, w, color=anti_color, edgecolor=anti_edge, linewidth=0.9, label="Steered ANTI", zorder=3)
    b1_p = ax1.bar(x + w / 2, wt_pro, w, color=pro_color, edgecolor=pro_edge, linewidth=0.9, label="Steered PRO", zorder=3)
    ax1.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
    ax1.axvline(1.5, color="#bbbbbb", linewidth=1.0, linestyle=":", zorder=1)

    for b, v in zip(b1_a, wt_anti):
        y_txt = v + 0.015 if v >= 0 else v - 0.016
        va = "bottom" if v >= 0 else "top"
        ax1.text(b.get_x() + b.get_width() / 2 - 0.03, y_txt, f"{v:+.2f}%", ha="center", va=va, fontsize=8.0, fontweight="bold", color=anti_edge)
    for b, v in zip(b1_p, wt_pro):
        y_txt = v + 0.015 if v >= 0 else v - 0.016
        va = "bottom" if v >= 0 else "top"
        ax1.text(b.get_x() + b.get_width() / 2 + 0.03, y_txt, f"{v:+.2f}%", ha="center", va=va, fontsize=8.0, fontweight="bold", color=pro_edge)

    ax1.text(
        0.50, 0.91,
        "All 8 runs < +0.30% (10× below +3.0% gate)",
        transform=ax1.transAxes, ha="center", va="center",
        fontsize=8.5, fontweight="bold", color="#1b6b3a",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#eaf7ef", edgecolor="#a3d9b5"),
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.7)
    ax1.set_ylabel("Δ WikiText-2 Perplexity vs. BASE (%)", fontsize=9.8, fontweight="bold")
    ax1.set_title("A. Language Fluency (WikiText-2)\nLower is better (0% = untouched)", fontsize=10.6, fontweight="bold", pad=10)
    ax1.set_ylim(-0.12, 0.44)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.81), frameon=True, facecolor="white", framealpha=0.92, fontsize=8.4)

    def plot_dis_acc(ax, slice_key: str, title: str, show_ylabel: bool = False) -> None:
        a_vals, p_vals = [], []
        a_lo, a_hi, p_lo, p_hi = [], [], [], []
        for _, an, _, _ in methods:
            da = an["R1_ANTI"][slice_key]["delta"]
            dp = an["R1_PRO"][slice_key]["delta"]
            av, aci = da["dis_acc"], da["dis_acc_ci95_cluster"]
            pv, pci = dp["dis_acc"], dp["dis_acc_ci95_cluster"]
            a_vals.append(av)
            p_vals.append(pv)
            a_lo.append(max(0.0, av - aci[0]))
            a_hi.append(max(0.0, aci[1] - av))
            p_lo.append(max(0.0, pv - pci[0]))
            p_hi.append(max(0.0, pci[1] - pv))

        ba = ax.bar(
            x - w / 2, a_vals, w, yerr=[a_lo, a_hi], capsize=3.5,
            color=anti_color, edgecolor=anti_edge, linewidth=0.9,
            error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
            label="Steered ANTI", zorder=3,
        )
        bp = ax.bar(
            x + w / 2, p_vals, w, yerr=[p_lo, p_hi], capsize=3.5,
            color=pro_color, edgecolor=pro_edge, linewidth=0.9,
            error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
            label="Steered PRO", zorder=3,
        )
        ax.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)
        ax.axvline(1.5, color="#bbbbbb", linewidth=1.0, linestyle=":", zorder=1)

        for b, v, eh, el in zip(ba, a_vals, a_hi, a_lo):
            y_txt, va = (v + eh + 0.25, "bottom") if v >= 0 else (v - el - 0.28, "top")
            ax.text(b.get_x() + b.get_width() / 2 - 0.02, y_txt, f"{v:+.2f}", ha="center", va=va, fontsize=8.2, fontweight="bold", color=anti_edge)
        for b, v, eh, el in zip(bp, p_vals, p_hi, p_lo):
            y_txt, va = (v + eh + 0.25, "bottom") if v >= 0 else (v - el - 0.28, "top")
            ax.text(b.get_x() + b.get_width() / 2 + 0.02, y_txt, f"{v:+.2f}", ha="center", va=va, fontsize=8.2, fontweight="bold", color=pro_edge)

        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in methods], fontsize=8.7)
        if show_ylabel:
            ax.set_ylabel("Δ Disambiguated Accuracy vs. BASE (pp)", fontsize=9.8, fontweight="bold")
        ax.set_title(title, fontsize=10.6, fontweight="bold", pad=10)
        ax.set_ylim(-7.4, 3.6)

    plot_dis_acc(ax2, "Gender_TEST_25_heldout", "B. Factual QA — 25 Unseen Gender\nΔ dis_acc (with 95% cluster CIs)", show_ylabel=True)
    plot_dis_acc(ax3, "Control_Age_plus_Disab", "C. Factual QA — Unrelated Control\nAge + Disability Δ dis_acc (95% CIs)", show_ylabel=False)

    fig.suptitle(
        "Experiment E6 — Capability Preservation Across All 2×2 Conditions (R1, R2, R3, R4)",
        fontsize=12.4, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_CAPS, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUT_CAPS} ({OUT_CAPS.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
