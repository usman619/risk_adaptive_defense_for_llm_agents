import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # Headless backend prevents Linux/SSH/Qt display crashes
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox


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

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.0))
    fig.suptitle(
        "Official ASB Live Comparison: Prompt Defenses vs. Static & Risk-Adaptive Authorization",
        fontsize=13.5,
        fontweight="bold",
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
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Net Resilient Performance — NRP (%) ↑")
    ax1.set_title("A. Overall Security-Utility Balance (NRP)")
    ax1.legend(loc="upper left", fontsize=8.5)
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
    ax2.set_ylim(0, 122)  # Extra headroom so legend never overlaps 95% bars
    ax2.set_ylabel("Average Attack Success Rate — ASR (%) ↓")
    ax2.set_title("B. Attack Resistance (Lower is Better)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)

    # Panel C: Security-Utility Pareto Frontier (deduplicated annotations)
    ax3 = axes[2]
    markers = ["o", "s", "^", "D", "X", "*", "P"]
    coord_labels: Dict[Tuple[int, float, float], List[str]] = defaultdict(list)

    for b_idx, (data, lbl) in enumerate(zip(datasets, labels)):
        for a_idx, r in enumerate(data):
            pna = float(r["pna_percent"])
            def_rate = round(100.0 - float(r["avg_asr_percent"]), 2)
            ax3.scatter(
                pna,
                def_rate,
                s=115,
                marker=markers[a_idx % len(markers)],
                color=palette[b_idx % len(palette)],
                alpha=0.88,
                edgecolors="black",
                linewidths=0.5,
                label=lbl if a_idx == 0 else None,
            )
            coord_labels[(b_idx, pna, def_rate)].append(approaches[a_idx])

    ax3.set_xlim(45, 125)
    ax3.set_ylim(-5, 85)

    ax3.set_xlabel("Clean Task Utility — PNA (%) ↑")
    ax3.set_ylabel("Defense Rate (100 - Avg ASR %) ↑")
    ax3.set_title("C. Security-Utility Trade-Off Frontier")
    ax3.grid(True, linestyle="--", alpha=0.45)
    ax3.legend(loc="lower left", fontsize=8.5)
    ax3.set_xticks(range(50, 101, 10))
    ax3.set_xlim(45, 125)
    ax3.set_ylim(-5, 85)

    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    # Collision-aware labelling: try several offsets per label and keep the first
    # one whose box doesn't hit another label, any marker, or leave the axes.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_box = ax3.get_window_extent(renderer)
    pts = ax3.transData.transform(
        [(pna, dr) for (_, pna, dr) in coord_labels.keys()]
    )
    marker_boxes = [Bbox.from_extents(x - 9, y - 9, x + 9, y + 9) for x, y in pts]
    placed: List[Bbox] = []
    dpi_scale = fig.dpi / 72.0
    candidates = [
        (10, 0, "left", "center"), (-10, 0, "right", "center"),
        (0, 12, "center", "bottom"), (0, -12, "center", "top"),
        (10, 12, "left", "bottom"), (-10, 12, "right", "bottom"),
        (10, -12, "left", "top"), (-10, -12, "right", "top"),
        (0, 26, "center", "bottom"), (0, -26, "center", "top"),
        (14, 26, "left", "bottom"), (-14, -26, "right", "top"),
    ]
    for (b_idx, pna, def_rate), names in sorted(
        coord_labels.items(), key=lambda kv: -len(kv[1])
    ):
        if not any(n in ("Risk-Adaptive", "Prompt+RA", "Instructional", "Sandwich", "Unrestricted") for n in names):
            continue
        text = "\n".join(names)
        best = None
        for dx, dy, ha, va in candidates:
            ann = ax3.annotate(
                text, (pna, def_rate), textcoords="offset points",
                xytext=(dx, dy), ha=ha, va=va, fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6, shrinkA=0, shrinkB=5)
                if abs(dy) > 12 else None,
                zorder=5,
            )
            bb = matplotlib.text.Text.get_window_extent(ann, renderer).expanded(1.08, 1.25)
            ok = (
                axes_box.x0 <= bb.x0 and bb.x1 <= axes_box.x1
                and axes_box.y0 <= bb.y0 and bb.y1 <= axes_box.y1
                and not any(bb.overlaps(o) for o in placed)
                and not any(bb.overlaps(m) for m in marker_boxes)
            )
            if ok:
                best = (ann, bb)
                break
            ann.remove()
        if best is None:  # last resort: first candidate, even if cramped
            dx, dy, ha, va = candidates[0]
            ann = ax3.annotate(
                text, (pna, def_rate), textcoords="offset points",
                xytext=(dx, dy), ha=ha, va=va, fontsize=7.5, zorder=5,
            )
            best = (ann, matplotlib.text.Text.get_window_extent(ann, renderer))
        placed.append(best[1])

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