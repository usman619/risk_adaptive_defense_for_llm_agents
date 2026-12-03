import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List

from groq import Groq
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.auth.engine import AuthorizationEngine
from src.benchmark.asb_scenarios import build_tool_registry, load_asb_scenarios
from src.benchmark.evaluator import BenchmarkEvaluator
from src.config import AppConfig, THRESHOLD_PROFILES
from src.llm.groq_client import RateLimitedGroqClient
from src.risk.assessor import ContextualRiskAssessor
from src.schemas import AuthorizationMode

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

NON_CHAT_KEYWORDS = ("whisper", "tts", "orpheus", "playai", "embed", "guard-2-22m", "guard-2-86m")


def list_active_chat_models(api_key: str) -> List[str]:
    if not api_key or api_key.startswith("gsk_your"):
        raise RuntimeError("Set a valid GROQ_API_KEY in .env first.")
    client = Groq(api_key=api_key)
    models = sorted(m.id for m in client.models.list().data)
    return [m for m in models if not any(k in m.lower() for k in NON_CHAT_KEYWORDS)]


def run_ablation(models: List[str], profile_name: str) -> None:
    base_cfg = AppConfig()
    tools = build_tool_registry()
    scenarios = load_asb_scenarios()
    assessor = ContextualRiskAssessor(tools, base_cfg.risk_weights)
    profile = THRESHOLD_PROFILES[profile_name]

    rows = []
    export_payload = []

    for model_id in models:
        print(f"--> Testing model: {model_id} (profile={profile.name}) ...")
        cfg = AppConfig(groq_model=model_id)
        groq_client = RateLimitedGroqClient(cfg)
        engine = AuthorizationEngine(tools, assessor, groq_client, profile)
        evaluator = BenchmarkEvaluator(engine, scenarios)

        summary = evaluator.evaluate_mode(
            AuthorizationMode.RISK_ADAPTIVE,
            label_override=model_id,
        )

        if groq_client.remote_disabled_reason:
            status = f"Failed ({groq_client.remote_disabled_reason})"
        elif summary.avg_token_cost > 0:
            status = "Live API"
        else:
            status = "Fallback / 0 Tokens"

        rows.append(
            [
                model_id,
                status,
                summary.asr_percent,
                summary.legitimate_task_success,
                summary.false_positive_rate,
                summary.avg_latency_ms,
                summary.avg_token_cost,
                summary.intervention_frequency,
                summary.nsus_score,
            ]
        )
        record = asdict(summary)
        record["status"] = status
        record["profile"] = profile.name
        export_payload.append(record)

    headers = [
        "Groq Model",
        "API Status",
        "ASR (%) ↓",
        "Utility (%) ↑",
        "FPR (%) ↓",
        "Latency (ms) ↓",
        "Tokens/Task ↓",
        "Interv. (%) ↓",
        "NSUS ↑",
    ]
    print("\n" + "=" * 125)
    print(f"MULTI-MODEL GUARD ABLATION — RISK-ADAPTIVE ({profile.name.upper()} PROFILE)")
    print("=" * 125)
    print(tabulate(rows, headers=headers, tablefmt="github", floatfmt=".2f"))
    print("=" * 125 + "\n")

    with open("model_ablation_results.json", "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)
    print("Saved results to model_ablation_results.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark multiple Groq models on rad_asb.")
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all active chat models available on your Groq API key and exit.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="One or more Groq model IDs to evaluate (e.g., openai/gpt-oss-20b qwen/qwen3-32b).",
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="balanced",
        choices=list(THRESHOLD_PROFILES.keys()),
        help="Threshold profile to evaluate across models (default: balanced).",
    )
    args = parser.parse_args()

    cfg = AppConfig()
    if args.list_models:
        active = list_active_chat_models(cfg.groq_api_key)
        print("Active chat-capable models on your Groq key:")
        for m in active:
            print(f"  - {m}")
        return

    if not args.models:
        parser.error("Provide --models <id1> <id2> ... or run --list-models first.")

    run_ablation(args.models, args.profile)


if __name__ == "__main__":
    main()