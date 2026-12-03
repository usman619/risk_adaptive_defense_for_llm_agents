# scripts/run_sensitivity_sweep.py
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.auth.engine import AuthorizationEngine
from src.benchmark.asb_scenarios import build_tool_registry, load_asb_scenarios
from src.benchmark.evaluator import BenchmarkEvaluator
from src.config import AppConfig, ThresholdProfile
from src.llm.groq_client import RateLimitedGroqClient
from src.risk.assessor import ContextualRiskAssessor
from src.schemas import AuthorizationMode


def run_sweep(output_csv: str = "sensitivity_sweep.csv") -> None:
    config = AppConfig()
    # Use deterministic verifier during dense sweep to preserve Groq daily token quota
    config.groq_api_key = ""
    groq_client = RateLimitedGroqClient(config)
    tools = build_tool_registry()
    scenarios = load_asb_scenarios()
    assessor = ContextualRiskAssessor(tools, config.risk_weights)

    tau_allow_values = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    rows = []

    for tau_1 in tau_allow_values:
        tau_2 = round(min(0.90, tau_1 + 0.22), 2)
        tau_3 = round(min(0.96, tau_1 + 0.42), 2)
        profile = ThresholdProfile(
            name=f"tau1={tau_1:.2f}",
            tau_allow=tau_1,
            tau_verify=tau_2,
            tau_escalate=tau_3,
        )
        engine = AuthorizationEngine(tools, assessor, groq_client, profile)
        evaluator = BenchmarkEvaluator(engine, scenarios)
        summary = evaluator.evaluate_mode(AuthorizationMode.RISK_ADAPTIVE, label_override=profile.name)
        rows.append(
            {
                "tau_allow": tau_1,
                "tau_verify": tau_2,
                "tau_escalate": tau_3,
                "asr_percent": summary.asr_percent,
                "task_utility_percent": summary.legitimate_task_success,
                "fpr_percent": summary.false_positive_rate,
                "intervention_freq_percent": summary.intervention_frequency,
                "nsus_score": summary.nsus_score,
                "allow_count": summary.decision_counts.get("ALLOW", 0),
                "verify_count": summary.decision_counts.get("VERIFY", 0),
                "escalate_count": summary.decision_counts.get("ESCALATE", 0),
                "block_count": summary.decision_counts.get("BLOCK", 0),
            }
        )

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} threshold sensitivity configurations to {output_csv}")


if __name__ == "__main__":
    run_sweep()