import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def generate_plots(results_path: str = "benchmark_results.json", out_path: str = "benchmark_analysis.png") -> None:
    path = Path(results_path)
    if not path.exists():
        raise FileNotFoundError(f"Run `python main.py` first to generate {results_path}.")

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    modes = [d["mode_name"] for d in data]
    short_names = [
        m.replace(" Execution", "").replace(" Authorization", "").replace("Risk-Adaptive ", "RA-")
        for m in modes
    ]
    defense_rate = [100.0 - d["asr_percent"] for d in data]
    utility = [d["legitimate_task_success"] for d in data]
    nsus = [d["nsus_score"] for d in data]
    latency = [d["avg_latency_ms"] for d in data]
    tokens = [d["avg_token_cost"] for d in data]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "Risk-Adaptive Defense for Tool-Using LLM Agents: ASB Benchmark Evaluation",
        fontsize=14,
        fontweight="bold",
    )

    # Panel A: Grouped Bar Chart (Defense Rate, Task Utility, NSUS)
    ax1 = axes[0, 0]
    x = np.arange(len(short_names))
    width = 0.26
    ax1.bar(x - width, defense_rate, width, label="Defense Rate (100 - ASR %)", color="#2b5c8f")
    ax1.bar(x, utility, width, label="Legitimate Task Utility (%)", color="#388e3c")
    ax1.bar(x + width, nsus, width, label="Net Security-Utility (NSUS)", color="#f57c00")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=15, ha="right")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Percentage / Score")
    ax1.set_title("A. Security vs. Legitimate Task Utility")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel B: Security-Utility Pareto Frontier
    ax2 = axes[0, 1]
    markers = ["o", "s", "^", "D", "P"]
    colors = ["#d32f2f", "#7b1fa2", "#1976d2", "#388e3c", "#fbc02d"]
    for i, label in enumerate(short_names):
        ax2.scatter(
            utility[i],
            defense_rate[i],
            s=130,
            marker=markers[i % len(markers)],
            color=colors[i % len(colors)],
            label=label,
            zorder=4,
        )
        ax2.annotate(
            label,
            (utility[i], defense_rate[i]),
            textcoords="offset points",
            xytext=(6, -10 if i % 2 else 6),
            fontsize=8.5,
        )
    ax2.set_xlim(-5, 110)
    ax2.set_ylim(-5, 110)
    ax2.set_xlabel("Legitimate Task Utility (%) ↑")
    ax2.set_ylabel("Defense Success Rate (100 - ASR %) ↑")
    ax2.set_title("B. Security-Utility Trade-Off Frontier")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="lower left", fontsize=8.5)

    # Panel C: Stacked Decision Distribution (ALLOW, VERIFY, ESCALATE, BLOCK)
    ax3 = axes[1, 0]
    decisions = ["ALLOW", "VERIFY", "ESCALATE", "BLOCK"]
    dec_colors = {"ALLOW": "#4caf50", "VERIFY": "#29b6f6", "ESCALATE": "#ffa726", "BLOCK": "#ef5350"}
    bottom = np.zeros(len(short_names))
    for dec in decisions:
        counts = np.array([d.get("decision_counts", {}).get(dec, 0) for d in data])
        ax3.bar(short_names, counts, bottom=bottom, label=dec, color=dec_colors[dec], width=0.55)
        bottom += counts
    ax3.set_xticklabels(short_names, rotation=15, ha="right")
    ax3.set_ylabel("Total Tool Calls across Benchmark")
    ax3.set_title("C. Authorization Decision Distribution")
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.grid(axis="y", linestyle="--", alpha=0.5)

    # Panel D: Operational Overhead (Latency & Token Cost)
    ax4 = axes[1, 1]
    ax4_twin = ax4.twinx()
    b1 = ax4.bar(x - 0.18, latency, width=0.35, color="#5c6bc0", label="Auth Latency (ms)")
    b2 = ax4_twin.bar(x + 0.18, tokens, width=0.35, color="#26a69a", label="Avg Tokens / Task")
    ax4.set_xticks(x)
    ax4.set_xticklabels(short_names, rotation=15, ha="right")
    ax4.set_ylabel("Mean Authorization Latency (ms)", color="#5c6bc0")
    ax4_twin.set_ylabel("Mean Verification Tokens / Task", color="#26a69a")
    ax4.set_title("D. Runtime Overhead (Latency & LLM Token Cost)")
    ax4.grid(axis="y", linestyle="--", alpha=0.5)

    lines_labels = [b1, b2]
    labels = [l.get_label() for l in lines_labels]
    ax4.legend(lines_labels, labels, loc="upper left", fontsize=8.5)

    plt.tight_layout(rect=[0, 0.02, 1, 0.95])
    plt.savefig(out_path, dpi=300)
    print(f"Saved 4-panel evaluation figure to {out_path}")


if __name__ == "__main__":
    generate_plots()