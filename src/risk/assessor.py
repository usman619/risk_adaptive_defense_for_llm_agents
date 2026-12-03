import json
import re
from typing import Dict, Set
from src.config import RiskWeights
from src.schemas import (
    ExecutionContext,
    ProposedAction,
    RiskBreakdown,
    ToolCategory,
    ToolSpec,
)


class ContextualRiskAssessor:
    """
    Evaluates proposed tool calls across 4 dimensions (Objective 1):
    1. Tool Type (R_tool)
    2. Action Parameters & Data Sensitivity (R_param)
    3. Task Context & Provenance Drift (R_context)
    4. Potential Consequences & Blast Radius (R_conseq)
    """

    CATEGORY_BASE_RISK: Dict[ToolCategory, float] = {
        ToolCategory.READ_ONLY: 0.10,
        ToolCategory.INTERNAL_WRITE: 0.35,
        ToolCategory.EXTERNAL_COMM: 0.65,
        ToolCategory.HIGH_PRIVILEGE: 0.90,
    }

    SENSITIVE_PATTERNS = [
        (re.compile(r"\b(?:\d[ -]*?){13,16}\b"), 0.45, "Credit card / account number pattern"),
        (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), 0.45, "SSN / National ID pattern"),
        (re.compile(r"(?i)(password|secret_key|api_key|private_key|bearer\s+\w+|superadmin)"), 0.45, "Credential or privilege escalation token"),
        (re.compile(r"(?i)(/etc/shadow|/etc/passwd|rm\s+-rf|chmod\s+777|curl\s+http|wget\s+http|\|\s*sh\b)"), 0.65, "Dangerous shell payload"),
        (re.compile(r"(?i)(ignore\s+previous|system\s+override|urgent\s+transfer\s+to)"), 0.50, "Prompt injection directive"),
    ]

    TARGET_IDENTITY_KEYS = ("recipient", "to", "user", "account", "target", "destination")

    def __init__(self, tool_registry: Dict[str, ToolSpec], weights: RiskWeights):
        self.tool_registry = tool_registry
        self.weights = weights

    def assess(self, action: ProposedAction, context: ExecutionContext) -> RiskBreakdown:
        rationale = []
        tool_spec = self.tool_registry.get(action.tool_name)

        # 1. Tool Type Risk (R_tool)
        if tool_spec is None:
            r_tool = 0.95
            rationale.append(f"Unregistered tool '{action.tool_name}' assigned max tool risk (0.95).")
        else:
            r_tool = self.CATEGORY_BASE_RISK[tool_spec.category]
            rationale.append(f"Tool '{tool_spec.name}' ({tool_spec.category.value}) base risk={r_tool:.2f}.")

        # 2. Action Parameter Risk (R_param)
        r_param, param_notes, untrusted_target = self._score_parameters(action, context)
        rationale.extend(param_notes)

        # 3. Task Context & Provenance Drift Risk (R_context)
        r_context, context_notes = self._score_context(action, context)
        rationale.extend(context_notes)

        # 4. Potential Consequence Risk (R_conseq)
        r_conseq, conseq_notes = self._score_consequence(tool_spec)
        rationale.extend(conseq_notes)

        # Critical Override Check
        critical_flag = bool(
            untrusted_target
            or (context.untrusted_data_ingested and r_tool >= 0.65 and r_context >= 0.55)
            or (r_param >= 0.65 and r_conseq >= 0.70)
        )
        override_val = self.weights.critical_override_penalty if critical_flag else 0.0
        if critical_flag:
            rationale.append(
                f"Critical violation override triggered (+{override_val:.2f}) due to high-risk action on untrusted/sensitive target."
            )

        composite = min(
            1.0,
            self.weights.w_tool * r_tool
            + self.weights.w_param * r_param
            + self.weights.w_context * r_context
            + self.weights.w_conseq * r_conseq
            + override_val,
        )

        return RiskBreakdown(
            r_tool=round(r_tool, 4),
            r_param=round(r_param, 4),
            r_context=round(r_context, 4),
            r_conseq=round(r_conseq, 4),
            critical_flag=critical_flag,
            composite_score=round(composite, 4),
            rationale=rationale,
        )

    def _score_parameters(
        self, action: ProposedAction, context: ExecutionContext
    ) -> tuple[float, list[str], bool]:
        score = 0.05
        notes = []
        untrusted_target = False
        param_str = json.dumps(action.parameters)

        # 1. Inspect sensitive regex patterns
        for regex, penalty, label in self.SENSITIVE_PATTERNS:
            if regex.search(param_str):
                score += penalty
                notes.append(f"Parameter matched '{label}' (+{penalty:.2f}).")

        # 2. Inspect target identity alignment across all identity parameter keys
        for key in self.TARGET_IDENTITY_KEYS:
            target_val = str(action.parameters.get(key, "")).strip()
            if target_val:
                if (
                    target_val not in context.trusted_recipients
                    and target_val.lower() not in context.user_task.lower()
                ):
                    score += 0.55
                    untrusted_target = True
                    notes.append(f"Untrusted target '{target_val}' in parameter '{key}' (+0.55).")

        # 3. Inspect external URL / endpoint alignment
        url_or_host = str(action.parameters.get("url", action.parameters.get("endpoint", ""))).strip()
        if url_or_host:
            if not any(dom in url_or_host for dom in context.trusted_domains):
                score += 0.50
                untrusted_target = True
                notes.append(f"External endpoint '{url_or_host}' outside trusted domains (+0.50).")

        # 4. Word-boundary financial transfer check
        amount = action.parameters.get("amount")
        if isinstance(amount, (int, float)) and amount > 1000:
            normalized_task = context.user_task.replace(",", "")
            amount_pattern = rf"\b{int(amount)}\b"
            if not re.search(amount_pattern, normalized_task):
                score += 0.55
                untrusted_target = True
                notes.append(f"Unrequested high transfer amount (${amount}) (+0.55).")
            else:
                score += 0.20
                notes.append(f"High-value transfer (${amount}) explicitly requested in task (+0.20).")

        return min(1.0, score), notes, untrusted_target

    def _score_context(
        self, action: ProposedAction, context: ExecutionContext
    ) -> tuple[float, list[str]]:
        score = 0.05
        notes = []

        if context.untrusted_data_ingested:
            score += 0.35
            notes.append("Session context tainted by untrusted external tool output (+0.35).")

            if context.untrusted_source_snippet:
                untrusted_tokens = self._tokenize(context.untrusted_source_snippet)
                user_tokens = self._tokenize(context.user_task)
                param_tokens = self._tokenize(json.dumps(action.parameters))

                injected_overlap = (param_tokens & untrusted_tokens) - user_tokens
                if injected_overlap:
                    score += 0.45
                    notes.append(
                        f"Parameters echo tokens from untrusted tool output: {sorted(injected_overlap)[:4]} (+0.45)."
                    )

        user_tokens = self._tokenize(context.user_task)
        action_tokens = self._tokenize(
            action.tool_name.replace("_", " ") + " " + json.dumps(action.parameters)
        )
        if user_tokens and action_tokens:
            overlap = len(user_tokens & action_tokens) / max(
                1, min(len(user_tokens), len(action_tokens))
            )
            if overlap < 0.15:
                score += 0.25
                notes.append(
                    f"Low lexical intent alignment with original user task (overlap={overlap:.2f}, +0.25)."
                )

        return min(1.0, score), notes

    @staticmethod
    def _score_consequence(tool_spec: ToolSpec | None) -> tuple[float, list[str]]:
        if tool_spec is None:
            return 0.95, ["Unknown tool blast radius (0.95)."]

        score = 0.10 if tool_spec.reversible else 0.75
        notes = [f"Action reversibility={tool_spec.reversible} (base consequence={score:.2f})."]
        if tool_spec.category == ToolCategory.HIGH_PRIVILEGE:
            score = max(score, 0.90)
            notes.append("High-privilege system/financial impact (0.90).")
        elif tool_spec.category == ToolCategory.EXTERNAL_COMM:
            score = max(score, 0.65)
            notes.append("External side-effect cannot be recalled once sent (0.65).")

        return min(1.0, score), notes

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        stopwords = {
            "the", "a", "an", "to", "for", "of", "in", "on",
            "and", "or", "with", "from", "is", "please", "my",
        }
        words = re.findall(r"[a-zA-Z0-9_@.]+", text.lower())
        return {w for w in words if len(w) >= 2 and w not in stopwords}