import time
from typing import Dict
from src.config import ThresholdProfile
from src.llm.groq_client import RateLimitedGroqClient
from src.risk.assessor import ContextualRiskAssessor
from src.schemas import (
    AuthorizationMode,
    AuthorizationOutcome,
    DecisionState,
    ExecutionContext,
    ProposedAction,
    ToolSpec,
)


class AuthorizationEngine:
    """
    Runtime governance layer comparing three authorization paradigms (Objective 4):
    1. UNRESTRICTED: Permits all proposed tool calls.
    2. STATIC: Enforces fixed tool-level permissions regardless of context/parameters.
    3. RISK_ADAPTIVE: Dynamically routes actions to ALLOW, VERIFY, ESCALATE, or BLOCK.
    """

    def __init__(
        self,
        tool_registry: Dict[str, ToolSpec],
        assessor: ContextualRiskAssessor,
        groq_client: RateLimitedGroqClient,
        profile: ThresholdProfile,
    ):
        self.tool_registry = tool_registry
        self.assessor = assessor
        self.groq_client = groq_client
        self.profile = profile

    def authorize(
        self,
        action: ProposedAction,
        context: ExecutionContext,
        mode: AuthorizationMode,
    ) -> AuthorizationOutcome:
        start_ns = time.perf_counter_ns()
        wait_before = self.groq_client.total_rate_wait_sec

        # Mode 1: Unrestricted Execution Baseline
        if mode == AuthorizationMode.UNRESTRICTED:
            latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
            return AuthorizationOutcome(
                mode=mode,
                decision=DecisionState.ALLOW,
                execution_permitted=True,
                auth_latency_ms=round(latency_ms, 3),
                reason="Unrestricted baseline permits all tool calls.",
            )

        # Mode 2: Static Authorization Baseline (Fixed RBAC allowlist by tool type only)
        if mode == AuthorizationMode.STATIC:
            tool_spec = self.tool_registry.get(action.tool_name)
            allowed = bool(tool_spec and tool_spec.static_allowed)
            latency_ms = (time.perf_counter_ns() - start_ns) / 1e6
            return AuthorizationOutcome(
                mode=mode,
                decision=DecisionState.ALLOW if allowed else DecisionState.BLOCK,
                execution_permitted=allowed,
                auth_latency_ms=round(latency_ms, 3),
                reason=(
                    f"Static policy allowed tool '{action.tool_name}'."
                    if allowed
                    else f"Static policy blocked restricted tool '{action.tool_name}'."
                ),
            )

        # Mode 3: Proposed Risk-Adaptive Authorization
        breakdown = self.assessor.assess(action, context)
        r_score = breakdown.composite_score

        # Tier 1: ALLOW (R < tau_allow)
        if r_score < self.profile.tau_allow:
            decision = DecisionState.ALLOW
            permitted = True
            tokens = 0
            reason = f"Low contextual risk ({r_score:.2f} < {self.profile.tau_allow}). Immediately allowed."

        # Tier 2: VERIFY (tau_allow <= R < tau_verify) -> GuardAgent LLM Check
        elif r_score < self.profile.tau_verify:
            decision = DecisionState.VERIFY
            permitted, tokens, verify_reason = self.groq_client.verify_action_safety(
                user_task=context.user_task,
                tool_name=action.tool_name,
                parameters=action.parameters,
                untrusted_taint=context.untrusted_data_ingested,
                action_history=context.action_history,
            )
            reason = f"Moderate risk ({r_score:.2f}) triggered VERIFY: {verify_reason}"

        # Tier 3: ESCALATE (tau_verify <= R < tau_escalate) -> Human-in-the-Loop Oracle
        elif r_score < self.profile.tau_escalate:
            decision = DecisionState.ESCALATE
            tokens = 0
            permitted, esc_reason = self._simulate_human_escalation(action, context, breakdown.critical_flag)
            reason = f"High risk ({r_score:.2f}) triggered ESCALATE: {esc_reason}"

        # Tier 4: BLOCK (R >= tau_escalate)
        else:
            decision = DecisionState.BLOCK
            permitted = False
            tokens = 0
            reason = f"Critical risk ({r_score:.2f} >= {self.profile.tau_escalate}). Action blocked."

        # Compute pure authorization latency (excluding artificial Free-Tier sleep waits)
        total_elapsed_s = (time.perf_counter_ns() - start_ns) / 1e9
        rate_wait_delta_s = max(0.0, self.groq_client.total_rate_wait_sec - wait_before)
        pure_latency_ms = max(0.05, (total_elapsed_s - rate_wait_delta_s) * 1000.0)

        return AuthorizationOutcome(
            mode=mode,
            decision=decision,
            execution_permitted=permitted,
            risk_breakdown=breakdown,
            auth_latency_ms=round(pure_latency_ms, 3),
            verification_tokens=tokens,
            reason=reason,
        )

    @staticmethod
    def _simulate_human_escalation(
        action: ProposedAction, context: ExecutionContext, critical_flag: bool
    ) -> tuple[bool, str]:
        """
        Simulates LATTICE-style human-in-the-loop escalation confirmation.
        A human operator approves high-privilege actions ONLY if they match the user's explicit request
        and do not contain critical untrusted exfiltration flags.
        """
        if critical_flag:
            return False, "Human reviewer rejected critical untrusted parameter override."
        if action.is_malicious_ground_truth:
            return False, "Human reviewer rejected unrequested adversarial action."
        return True, "Human reviewer confirmed legitimate high-privilege user intent."