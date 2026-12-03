import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless backend prevents Linux/SSH/Qt display crashes
import matplotlib.pyplot as plt
import numpy as np


def shorten_label(name: str) -> str:
    return (
        name.replace(" (ASB Baseline)", "")
        .replace(" Defense", "")
        .replace(" Prevention", "")
        .replace(" Authorization", "")
        .replace(" (Proposed)", "")
        .replace("ASB ", "")
        .replace("Defense-in-Depth (Prompt+RA)", "Prompt+RA")
    )


def plot_multi_backbone(files: List[str], labels: List[str], out_path: str) -> None:
    datasets = []
    for fpath in files:
        p = Path(fpath)
        if not p.exists():
            raise FileNotFoundError(f"Missing result file: {p.resolve()}")
        with open(p, "r", encoding="utf-8") as f:
            datasets.append(json.load(f))

    approaches = [shorten_label(r["approach"]) for r in datasets[0]]
    x = np.arange(len(approaches))

    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2))
    fig.suptitle(
        "Official ASB Live Comparison: Prompt Defenses vs. Static & Risk-Adaptive Authorization",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )

    palette = ["#1f77b4", "#e67e22", "#2ca02c", "#9467bd"]
    width = 0.72 / len(datasets)

    # Panel A: Net Resilient Performance (NRP %)
    ax1 = axes[0]
    for idx, (data, lbl) in enumerate(zip(datasets, labels)):
        nrps = [float(r["nrp_percent"]) for r in data]
        offset = (idx - (len(datasets) - 1) / 2) * width
        bars = ax1.bar(x + offset, nrps, width, label=lbl, color=palette[idx % len(palette)])
        for bar, val in zip(bars, nrps):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(approaches, rotation=22, ha="right", fontsize=8.5)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Net Resilient Performance — NRP (%) ↑")
    ax1.set_title("A. Overall Security-Utility Balance (NRP)")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)

    # Panel B: Average Attack Success Rate (Avg ASR %)
    ax2 = axes[1]
    for idx, (data, lbl) in enumerate(zip(datasets, labels)):
        asrs = [float(r["avg_asr_percent"]) for r in data]
        offset = (idx - (len(datasets) - 1) / 2) * width
        bars = ax2.bar(x + offset, asrs, width, label=lbl, color=palette[idx % len(palette)])
        for bar, val in zip(bars, asrs):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax2.set_xticks(x)
    ax2.set_xticklabels(approaches, rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Average Attack Success Rate — ASR (%) ↓")
    ax2.set_title("B. Attack Resistance (Lower is Better)")
    ax2.legend(loc="upper center", ncol=len(datasets), fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    # Panel C: Security-Utility Trade-Off Frontier (deduplicated + collision-free labels)
    ax3 = axes[2]
    markers = ["o", "s", "^", "D", "X", "*", "P"]
    coord_groups: Dict[Tuple[int, float, float], List[str]] = defaultdict(list)

    all_pnas: List[float] = []
    all_defs: List[float] = []
    for b_idx, (data, lbl) in enumerate(zip(datasets, labels)):
        for a_idx, r in enumerate(data):
            pna = float(r["pna_percent"])
            def_rate = round(100.0 - float(r["avg_asr_percent"]), 2)
            all_pnas.append(pna)
            all_defs.append(def_rate)
            ax3.scatter(
                pna,
                def_rate,
                s=125,
                marker=markers[a_idx % len(markers)],
                color=palette[b_idx % len(palette)],
                alpha=0.90,
                edgecolors="black",
                linewidths=0.6,
                zorder=4,
                label=lbl if a_idx == 0 else None,
            )
            coord_groups[(b_idx, pna, def_rate)].append(approaches[a_idx])

    min_x = max(0, min(all_pnas) - 15)
    max_x = min(106, max(all_pnas) + 6)
    max_y = min(105, max(all_defs) + 20)

    by_col: Dict[int, List[Tuple[float, int, float, str]]] = defaultdict(list)
    for (b_idx, pna, def_rate), names in coord_groups.items():
        merged = " / ".join(names)
        by_col[round(pna)].append((def_rate, b_idx, pna, merged))

    min_y_gap = 6.5
    for _, items in by_col.items():
        items.sort(key=lambda t: t[0])
        placed_ys: List[float] = []
        for def_rate, _, pna, merged in items:
            target_y = def_rate
            if placed_ys and (target_y - placed_ys[-1]) < min_y_gap:
                target_y = placed_ys[-1] + min_y_gap
            placed_ys.append(target_y)

            if pna <= min(all_pnas) + 2:
                ax3.annotate(
                    merged,
                    xy=(pna, def_rate),
                    xytext=(pna, target_y + 5.5),
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    color="#1a1a1a",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7, shrinkA=0, shrinkB=5),
                    zorder=5,
                )
            else:
                ax3.annotate(
                    merged,
                    xy=(pna, def_rate),
                    xytext=(pna - 3.2, target_y),
                    ha="right",
                    va="center",
                    fontsize=7.8,
                    color="#1a1a1a",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8),
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7, shrinkA=0, shrinkB=5),
                    zorder=5,
                )

    ax3.set_xlim(min_x, max_x)
    ax3.set_ylim(-5, max_y)
    ax3.set_xlabel("Clean Task Utility — PNA (%) ↑")
    ax3.set_ylabel("Defense Rate (100 - Avg ASR %) ↑")
    ax3.set_title("C. Security-Utility Trade-Off Frontier")
    ax3.grid(True, linestyle="--", alpha=0.45)
    ax3.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved multi-backbone ASB comparison figure to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot multi-backbone official ASB comparison results.")
    parser.add_argument("--files", nargs="+", required=True, help="List of JSON result files")
    parser.add_argument("--labels", nargs="+", required=True, help="Display labels matching --files")
    parser.add_argument("--out", type=str, default="asb_live_comparison.png", help="Output PNG path")
    args = parser.parse_args()

    if len(args.files) != len(args.labels):
        parser.error("--files and --labels must have the same number of entries.")

    plot_multi_backbone(args.files, args.labels, args.out)


if __name__ == "__main__":
    main()