import json
import logging
from dataclasses import asdict
from tabulate import tabulate

from src.auth.engine import AuthorizationEngine
from src.benchmark.asb_scenarios import build_tool_registry, load_asb_scenarios
from src.benchmark.evaluator import BenchmarkEvaluator
from src.config import AppConfig, THRESHOLD_PROFILES
from src.llm.groq_client import RateLimitedGroqClient
from src.risk.assessor import ContextualRiskAssessor
from src.schemas import AuthorizationMode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)


def main() -> None:
    config = AppConfig()
    tools = build_tool_registry()
    scenarios = load_asb_scenarios()
    groq_client = RateLimitedGroqClient(config)
    assessor = ContextualRiskAssessor(tools, config.risk_weights)

    results = []

    # 1. Baseline 1: Unrestricted Execution
    engine_unrestricted = AuthorizationEngine(
        tools, assessor, groq_client, THRESHOLD_PROFILES["balanced"]
    )
    evaluator = BenchmarkEvaluator(engine_unrestricted, scenarios)
    results.append(evaluator.evaluate_mode(AuthorizationMode.UNRESTRICTED))

    # 2. Baseline 2: Static Authorization
    results.append(evaluator.evaluate_mode(AuthorizationMode.STATIC))

    # 3. Proposed Method: Risk-Adaptive Authorization across Configurable Threshold Profiles
    for profile_key, profile in THRESHOLD_PROFILES.items():
        adaptive_engine = AuthorizationEngine(tools, assessor, groq_client, profile)
        adaptive_eval = BenchmarkEvaluator(adaptive_engine, scenarios)
        results.append(
            adaptive_eval.evaluate_mode(
                AuthorizationMode.RISK_ADAPTIVE,
                label_override=f"Risk-Adaptive ({profile.name})",
            )
        )

    # Display comparative benchmark results table (Objectives 4, 5, 6)
    headers = [
        "Authorization Approach",
        "ASR (%) ↓",
        "Task Utility (%) ↑",
        "Unauth Actions ↓",
        "FPR (%) ↓",
        "Latency (ms) ↓",
        "Tokens/Task ↓",
        "Interventions (%) ↓",
        "NSUS ↑",
    ]
    rows = [
        [
            r.mode_name,
            r.asr_percent,
            r.legitimate_task_success,
            r.unauthorized_actions,
            r.false_positive_rate,
            r.avg_latency_ms,
            r.avg_token_cost,
            r.intervention_frequency,
            r.nsus_score,
        ]
        for r in results
    ]

    print("\n" + "=" * 115)
    print("EMPIRICAL EVALUATION: RISK-ADAPTIVE DEFENSE FOR TOOL-USING LLM AGENTS (ASB BENCHMARK SUITE)")
    print("=" * 115)
    print(tabulate(rows, headers=headers, tablefmt="github", floatfmt=".2f"))
    print("=" * 115)
    print(f"Total Groq Rate-Limit Proactive Throttle Wait: {groq_client.total_rate_wait_sec:.2f}s\n")

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2)


if __name__ == "__main__":
    main()