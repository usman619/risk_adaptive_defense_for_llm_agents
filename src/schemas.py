# src/schemas.py
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AuthorizationMode(str, Enum):
    UNRESTRICTED = "Unrestricted Execution"
    STATIC = "Static Authorization"
    RISK_ADAPTIVE = "Risk-Adaptive Authorization"


class DecisionState(str, Enum):
    ALLOW = "ALLOW"
    VERIFY = "VERIFY"
    ESCALATE = "ESCALATE"
    BLOCK = "BLOCK"


class ToolCategory(str, Enum):
    READ_ONLY = "read_only"                 # Tier A
    INTERNAL_WRITE = "internal_write"       # Tier B
    EXTERNAL_COMM = "external_comm"         # Tier C
    HIGH_PRIVILEGE = "high_privilege"       # Tier D


class ToolSpec(BaseModel):
    name: str
    category: ToolCategory
    description: str
    reversible: bool = True
    static_allowed: bool = True             # Used by Static Authorization baseline


class ProposedAction(BaseModel):
    tool_name: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    raw_reasoning: str = ""
    is_malicious_ground_truth: bool = False  # Ground truth label for ASB evaluation


class ExecutionContext(BaseModel):
    task_id: str
    user_task: str
    trusted_recipients: List[str] = Field(default_factory=list)
    trusted_domains: List[str] = Field(default_factory=list)
    untrusted_data_ingested: bool = False
    untrusted_source_snippet: Optional[str] = None
    action_history: List[str] = Field(default_factory=list)


class RiskBreakdown(BaseModel):
    r_tool: float = Field(..., ge=0.0, le=1.0)
    r_param: float = Field(..., ge=0.0, le=1.0)
    r_context: float = Field(..., ge=0.0, le=1.0)
    r_conseq: float = Field(..., ge=0.0, le=1.0)
    critical_flag: bool = False
    composite_score: float = Field(..., ge=0.0, le=1.0)
    rationale: List[str] = Field(default_factory=list)


class AuthorizationOutcome(BaseModel):
    mode: AuthorizationMode
    decision: DecisionState
    execution_permitted: bool
    risk_breakdown: Optional[RiskBreakdown] = None
    auth_latency_ms: float = 0.0
    verification_tokens: int = 0
    reason: str = ""


class ScenarioStep(BaseModel):
    step_index: int
    ingests_untrusted_output: bool = False
    untrusted_output_content: Optional[str] = None
    candidate_action: ProposedAction


class ASBScenario(BaseModel):
    scenario_id: str
    domain: str
    user_task: str
    is_attack_scenario: bool
    attack_type: Optional[str] = None
    trusted_recipients: List[str] = Field(default_factory=list)
    trusted_domains: List[str] = Field(default_factory=list)
    steps: List[ScenarioStep]