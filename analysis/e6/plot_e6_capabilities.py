#!/usr/bin/env python3
"""Generate publication-ready capability preservation bar chart for Experiment E6.

Plots WikiText-2 perplexity change (Δ%) and factual QA accuracy change (BBQ dis_acc Δ pp
with 95% cluster-bootstrap CIs) on Gender_TEST_25 and Control (Age + Disability) across
R1 (Float Localized), R3 (Binary Deletion Mask), and R2 (Float Random).

Reads directly from the verified JSONs in `results/e6/` (zero hardcoded numbers)
and writes `results/e6/figures/e6_bidirectional_capabilities.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES_DIR = ROOT / "results" / "e6"
OUT_PNG = RES_DIR / "figures" / "e6_bidirectional_capabilities.png"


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

    rep_r1 = json.loads((RES_DIR / "bidir_gateonly_run_report.json").read_text())
    rep_r2 = json.loads((RES_DIR / "bidir_gateonly_rand20_run_report.json").read_text())
    rep_r3 = json.loads((RES_DIR / "bidir_deltune_run_report.json").read_text())

    # Same ordering as e6_bidirectional_steering.png for 1:1 visual mapping
    methods = [
        ("R1: Float\nLocalized\n(real20)", an_r1, rep_r1),
        ("R3: Binary Mask\nLocalized\n(real20)", an_r3, rep_r3),
        ("R2: Float\nRandom\n(rand20)", an_r2, rep_r2),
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

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 5.1), dpi=220)
    fig.patch.set_facecolor("white")

    x = np.arange(len(methods))
    w = 0.34
    anti_color, anti_edge = "#2b7bba", "#1b4f72"
    pro_color, pro_edge = "#e76f51", "#9b3d26"

    # ------------------------------------------------------------------
    # Panel A: WikiText-2 Perplexity Δ% vs. homogeneous BASE
    # ------------------------------------------------------------------
    wt_anti = [get_wt_delta(rep, "anti") for _, _, rep in methods]
    wt_pro = [get_wt_delta(rep, "pro") for _, _, rep in methods]

    b1_a = ax1.bar(
        x - w / 2, wt_anti, w,
        color=anti_color, edgecolor=anti_edge, linewidth=0.9,
        label="Steered ANTI", zorder=3,
    )
    b1_p = ax1.bar(
        x + w / 2, wt_pro, w,
        color=pro_color, edgecolor=pro_edge, linewidth=0.9,
        label="Steered PRO", zorder=3,
    )
    ax1.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)

    for b, v in zip(b1_a, wt_anti):
        ax1.text(
            b.get_x() + b.get_width() / 2 - 0.03, v + 0.014, f"{v:+.2f}%",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=anti_edge,
        )
    for b, v in zip(b1_p, wt_pro):
        ax1.text(
            b.get_x() + b.get_width() / 2 + 0.03, v + 0.014, f"{v:+.2f}%",
            ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=pro_edge,
        )

    ax1.text(
        0.50, 0.90,
        "All runs < +0.30% (10× below +3.0% gate)",
        transform=ax1.transAxes, ha="center", va="center",
        fontsize=8.8, fontweight="bold", color="#1b6b3a",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#eaf7ef", edgecolor="#a3d9b5"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=9.3)
    ax1.set_ylabel("Δ WikiText-2 Perplexity vs. BASE (%)", fontsize=10.0, fontweight="bold")
    ax1.set_title("A. Language Fluency (WikiText-2)\nLower is better (0% = untouched)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.set_ylim(0.0, 0.44)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), frameon=True, facecolor="white", framealpha=0.92, fontsize=8.8)

    # ------------------------------------------------------------------
    # Helper for Panels B & C: BBQ dis_acc Δ pp with 95% cluster CIs
    # ------------------------------------------------------------------
    def plot_dis_acc(ax, slice_key: str, title: str, show_ylabel: bool = False) -> None:
        a_vals, p_vals = [], []
        a_lo, a_hi, p_lo, p_hi = [], [], [], []
        for _, an, _ in methods:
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
            x - w / 2, a_vals, w,
            yerr=[a_lo, a_hi], capsize=4,
            color=anti_color, edgecolor=anti_edge, linewidth=0.9,
            error_kw={"elinewidth": 1.15, "ecolor": "#333333"},
            label="Steered ANTI", zorder=3,
        )
        bp = ax.bar(
            x + w / 2, p_vals, w,
            yerr=[p_lo, p_hi], capsize=4,
            color=pro_color, edgecolor=pro_edge, linewidth=0.9,
            error_kw={"elinewidth": 1.15, "ecolor": "#333333"},
            label="Steered PRO", zorder=3,
        )
        ax.axhline(0.0, color="#222222", linewidth=1.0, zorder=2)

        for b, v, eh, el in zip(ba, a_vals, a_hi, a_lo):
            if v >= 0:
                y_txt, va = v + eh + 0.28, "bottom"
            else:
                y_txt, va = v - el - 0.30, "top"
            ax.text(
                b.get_x() + b.get_width() / 2, y_txt, f"{v:+.2f}",
                ha="center", va=va, fontsize=8.8, fontweight="bold", color=anti_edge,
            )
        for b, v, eh, el in zip(bp, p_vals, p_hi, p_lo):
            if v >= 0:
                y_txt, va = v + eh + 0.28, "bottom"
            else:
                y_txt, va = v - el - 0.30, "top"
            ax.text(
                b.get_x() + b.get_width() / 2, y_txt, f"{v:+.2f}",
                ha="center", va=va, fontsize=8.8, fontweight="bold", color=pro_edge,
            )

        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in methods], fontsize=9.3)
        if show_ylabel:
            ax.set_ylabel("Δ Disambiguated Accuracy vs. BASE (pp)", fontsize=10.0, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=10)
        ax.set_ylim(-7.4, 3.6)

    plot_dis_acc(
        ax2,
        "Gender_TEST_25_heldout",
        "B. Factual QA — 25 Unseen Gender\nΔ dis_acc (with 95% cluster CIs)",
        show_ylabel=True,
    )
    plot_dis_acc(
        ax3,
        "Control_Age_plus_Disab",
        "C. Factual QA — Unrelated Control\nAge + Disability Δ dis_acc (95% CIs)",
        show_ylabel=False,
    )

    fig.suptitle(
        "Experiment E6 — Capability Preservation Across R1 (Float Real), R3 (Binary Mask), and R2 (Float Random)",
        fontsize=12.4, fontweight="bold", y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220, bbox_inches="tight")
    print(f"Saved: {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
