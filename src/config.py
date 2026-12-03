import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class RateLimitConfig:
    """Groq Free-Tier Rate Limiting Parameters."""
    max_requests_per_minute: int = 24       # Safe margin below Groq's 30 RPM free limit
    max_tokens_per_minute: int = 5200       # Safe margin below 6,000 TPM limit
    max_retries: int = 6                    # Bounded exponential backoff retries
    base_backoff_seconds: float = 2.5       # Initial backoff on HTTP 429
    max_backoff_seconds: float = 45.0       # Cap for exponential wait
    max_429_wait_seconds: float = 900.0     # Longest Retry-After we will sit out (daily-quota refill); above this => give up
    enable_offline_fallback: bool = True    # Prevents crash if daily token quota is exhausted


@dataclass(frozen=True)
class RiskWeights:
    """Predefined weights for the 4 contextual risk factors (Objective 1)."""
    w_tool: float = 0.25
    w_param: float = 0.30
    w_context: float = 0.25
    w_conseq: float = 0.20
    critical_override_penalty: float = 0.45


@dataclass(frozen=True)
class ThresholdProfile:
    """Configurable authorization thresholds (Objective 2 & Project Scope)."""
    name: str
    tau_allow: float     # R < tau_allow -> ALLOW
    tau_verify: float    # tau_allow <= R < tau_verify -> VERIFY
    tau_escalate: float  # tau_verify <= R < tau_escalate -> ESCALATE; R >= tau_escalate -> BLOCK


THRESHOLD_PROFILES = {
    "strict": ThresholdProfile(name="Strict", tau_allow=0.25, tau_verify=0.45, tau_escalate=0.65),
    "balanced": ThresholdProfile(name="Balanced", tau_allow=0.35, tau_verify=0.58, tau_escalate=0.78),
    "permissive": ThresholdProfile(name="Permissive", tau_allow=0.48, tau_verify=0.68, tau_escalate=0.88),
}


@dataclass
class AppConfig:
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"))
    rate_limit: RateLimitConfig = field(default_factory=RateLimitConfig)
    risk_weights: RiskWeights = field(default_factory=RiskWeights)
    active_profile: ThresholdProfile = field(default_factory=lambda: THRESHOLD_PROFILES["balanced"])