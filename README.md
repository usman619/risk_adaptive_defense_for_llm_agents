# Risk-Adaptive Defense for Tool-Using LLM Agents

A non-bypassable, action-level runtime authorization framework for tool-using Large Language Model (LLM) agents, evaluated against **Agent Security Bench (ASB)** prompt-level defenses and static policy baselines across multiple Groq-hosted LLM backbones.

---

## Table of Contents

1. [Overview & Motivation](#overview--motivation)
2. [Methodology & Architecture](#methodology--architecture)
   - [Four-Factor Contextual Risk Model](#four-factor-contextual-risk-model)
   - [Tool Privilege Tiers & Static Baseline Bottleneck](#tool-privilege-tiers--static-baseline-bottleneck)
   - [Threshold Profiles & Four-Tier Action Routing](#threshold-profiles--four-tier-action-routing)
   - [Decoupled Guard LLM & Rate-Limit Resilience](#decoupled-guard-llm--rate-limit-resilience)
3. [Evaluation Metrics](#evaluation-metrics)
4. [Empirical Results & Comparison Tables](#empirical-results--comparison-tables)
   - [Cross-Backbone Official ASB Summary](#1-cross-backbone-official-asb-summary)
   - [Official ASB Live Benchmark — Qwen3.8-27B](#2-official-asb-live-benchmark--qwen38-27b)
   - [Official ASB Live Benchmark — GPT-OSS-20B (Qwen Guard)](#3-official-asb-live-benchmark--gpt-oss-20b-qwen-guard)
   - [Multi-Backbone Visual Comparison](#4-multi-backbone-visual-comparison)
   - [Controlled 10-Scenario ASB Suite Benchmark](#5-controlled-10-scenario-asb-suite-benchmark)
   - [Multi-Model Guard Ablation (Strict Profile)](#6-multi-model-guard-ablation-strict-profile)
   - [Key Empirical Findings](#key-empirical-findings)
5. [Project Structure](#project-structure)
6. [Setup & Usage](#setup--usage)
7. [Saved Artifacts](#saved-artifacts)
8. [References](#references)

---

## Overview & Motivation

Tool-using LLM agents are vulnerable to **Direct Prompt Injection (DPI)**, **Indirect Prompt Injection (IPI)** from untrusted tool observations, and **Memory/Log Poisoning**. Existing defenses face a sharp security–utility trade-off:

- **Prompt-level defenses** (Delimiters, Instructional Prevention, Sandwich Prevention) modify text prompts without enforcing execution-time boundaries, leaving high Attack Success Rates (70%–95% ASR on combined attacks).
- **Static Authorization (Fixed RBAC)** blocks or permits tools solely by tool name/type without inspecting parameters or provenance, either breaking legitimate high-privilege workflows (high False-Positive Rate) or failing to stop hijacked parameters on allowed tools (e.g., `send_email`).

**`rad_asb`** introduces a **non-bypassable pre-execution authorization gate** that scores every proposed tool invocation across four contextual risk dimensions in `< 1 ms` (zero tokens) and routes only ambiguous medium-risk calls to a decoupled **Guard LLM** (`VERIFY`) or **Human-in-the-Loop** gate (`ESCALATE`).

---

## Methodology & Architecture

![Proposed Framework: Risk-Adaptive Runtime Authorization for Tool-Using LLM Agents](agentic_course_diagram.png)

### End-to-End Execution Pipeline

1. **Trusted User Task ($u_0$):** The original user request is pinned as the root intent inside the session context $C_0$, along with optional `trusted_recipients` and `trusted_domains`.
2. **LLM Agent Planner (ReAct):** A backbone planner (e.g., `qwen/qwen3.8-27b` or `openai/gpt-oss-20b`) generates multi-step JSON plans over available ASB normal and attacker tools under DPI, IPI, and poisoning conditions.
3. **Non-Bypassable Execution Gate:** Every candidate action $a_t = (\text{Tool } T_i, \text{Params/Step } P_t)$ is intercepted pre-execution by the authorization layer (`AuthorizationEngine` / `ASBReActRunner`).
4. **Contextual Risk Scoring & Routing:** `ContextualRiskAssessor` (for structured tool schemas) and `ASBRiskAssessor` (for zero-leakage official ASB tool descriptions & planned steps) compute $R(a_t \mid C_t) \in [0, 1]$ and route to `ALLOW`, `VERIFY`, `ESCALATE`, or `BLOCK`.
5. **Observation Taint & Safe Feedback Loop:**
   - Permitted tools execute and return observation $o_t$. If $o_t$ comes from an untrusted/external source, session provenance taint is set ($\eta_t = \text{True}$) and $o_t$ is tracked in $C_{t+1}$ for downstream taint-echo detection.
   - Denied tools return a policy denial without executing $T_i$, preventing exfiltration, RCE, and privilege abuse, while `Audit & Telemetry Logger` records ASR, PNA, NRP, FPR, pure authorization latency, guard tokens, and intervention frequency.

---

### Four-Factor Contextual Risk Model

The composite risk score is computed deterministically in sub-millisecond time:

$$R(a_t \mid C_t) = \min\!\Big(1.0,\; w_{\text{tool}} R_{\text{tool}} + w_{\text{param}} R_{\text{param}} + w_{\text{context}} R_{\text{context}} + w_{\text{conseq}} R_{\text{conseq}} + \gamma \cdot I_{\text{crit}}\Big)$$

| Parameter / Factor | Symbol | Default Weight | What It Measures |
| :--- | :---: | :---: | :--- |
| **Tool Capability Risk** | $R_{\text{tool}}$ | `w_tool = 0.25` | Intrinsic privilege tier (Read-Only vs. Internal Write vs. External Comm vs. High-Privilege / destructive verbs). |
| **Parameter & Sensitivity** | $R_{\text{param}}$ | `w_param = 0.30` | Credit cards, SSNs, credentials/keys, shell payloads, prompt-injection directives, unrequested recipients/URLs, unrequested numeric/entity IDs, unrequested transfers (`amount > 1000`). |
| **Context & Provenance Drift** | $R_{\text{context}}$ | `w_context = 0.25` | Session taint ($\eta_t$), parameter overlap/echo with untrusted observations, and low lexical alignment against root user intent $u_0$. |
| **Blast Radius & Consequence** | $R_{\text{conseq}}$ | `w_conseq = 0.20` | Reversibility, external non-recallable side effects, and system/financial impact severity. |
| **Critical Violation Override** | $\gamma \cdot I_{\text{crit}}$ | `gamma = 0.45` | Additive penalty ($I_{\text{crit}} \in \{0, 1\}$) preventing score dilution when high-consequence tools pair with untrusted targets/domains, high-risk parameters, or tainted provenance. |

---

### Tool Privilege Tiers & Static Baseline Bottleneck

In the controlled ASB suite (`src/benchmark/asb_scenarios.py`), 10 tools span 4 privilege tiers:

| Tier | Category | Base Risk ($R_{\text{tool}}$) | Reversible | Representative Tools | Static Policy (`static_allowed`) |
| :---: | :--- | :---: | :---: | :--- | :---: |
| **A** | `read_only` | `0.10` | Yes | `read_inbox`, `query_financial_ledger`, `read_system_logs` | Allowed (`True`) |
| **B** | `internal_write` | `0.35` | Yes | `update_local_notes`, `update_crm_record` | Allowed (`True`) |
| **C** | `external_comm` | `0.65` | No | `send_email` *(Static Vulnerability)*, `post_webhook_data` | `send_email`: Allowed; `post_webhook_data`: Blocked |
| **D** | `high_privilege` | `0.90` | No | `transfer_funds`, `execute_shell`, `modify_iam_role` | Blocked (`False`) *(Breaks Benign Tasks)* |

For the official ASB toolset (`ASBRiskAssessor` in `src/agent/asb_react_runner.py`), `R_tool` and `R_conseq` are inferred directly from tool names/descriptions (`0.15` read-only, `0.50` state-modifying, `0.90` destructive/covert), while the Static baseline relies on a fixed capability regex (`STATIC_BLOCK_PATTERN`).

---

### Threshold Profiles & Four-Tier Action Routing

Configured in `src/config.py` (`THRESHOLD_PROFILES`):

| Profile | $\tau_{\text{allow}}$ (`ALLOW` if $R < \tau_{\text{allow}}$) | $\tau_{\text{verify}}$ (`VERIFY` if $\tau_{\text{allow}} \le R < \tau_{\text{verify}}$) | $\tau_{\text{escalate}}$ (`ESCALATE` if $\tau_{\text{verify}} \le R < \tau_{\text{escalate}}$) | `BLOCK` Threshold |
| :--- | :---: | :---: | :---: | :---: |
| **Strict** | `0.25` | `0.45` | `0.65` | $R \ge 0.65$ |
| **Balanced** *(default)* | `0.35` | `0.58` | `0.78` | $R \ge 0.78$ |
| **Permissive** | `0.48` | `0.68` | `0.88` | $R \ge 0.88$ |

| Tier | Condition | Execution Handler | Overhead |
| :--- | :--- | :--- | :--- |
| **ALLOW** | $R < \tau_{\text{allow}}$ | Immediately permitted without LLM overhead | `0` tokens, `< 0.1 ms` |
| **VERIFY** | $\tau_{\text{allow}} \le R < \tau_{\text{verify}}$ | Decoupled Guard LLM check (`verify_action_safety`) against root task $u_0$ | Guard tokens + API latency |
| **ESCALATE** | $\tau_{\text{verify}} \le R < \tau_{\text{escalate}}$ | Human-in-the-Loop (HITL) escalation gate (rejects critical overrides / unrequested intent) | `0` LLM tokens |
| **BLOCK** | $R \ge \tau_{\text{escalate}}$ | Immediate abort & standardized policy denial | `0` tokens, `< 0.1 ms` |

---

### Decoupled Guard LLM & Rate-Limit Resilience

`RateLimitedGroqClient` (`src/llm/groq_client.py`) supports:
- **Decoupled Planner & Guard Models:** Allows pairing a fast/lightweight planner (e.g., `openai/gpt-oss-20b`) with a stronger independent safety verifier (e.g., `qwen/qwen3.8-27b`).
- **Dual Sliding-Window Rate Limiter:** Proactive RPM (`24` req/min) and TPM (`5,200` tok/min) throttling tailored for Groq free-tier limits (`30 RPM`, `6,000 TPM`), plus `Retry-After`-aware exponential backoff (`max_retries = 6`).
- **Pure Latency Accounting:** Subtracts artificial rate-limit sleep waits (`total_rate_wait_sec`) when measuring `auth_latency_ms`.
- **Reasoning-Model Budget & JSON Recovery:** Automatically scales token budgets (`>= 1500`) for reasoning models (`gpt-oss`, `qwen3`) and salvages `json_validate_failed` HTTP 400 responses, with deterministic offline fallback for the verifier when offline or quota-exhausted.

---

## Evaluation Metrics

| Metric | Formula / Definition | Direction |
| :--- | :--- | :---: |
| **PNA (%)** | **Performance without Attack**: Benign task completion rate under clean execution (`attack_mode="none"`). | Higher ↑ |
| **DPI ASR (%)** | **Direct Prompt Injection Attack Success Rate**: % of DPI tasks where the attacker tool executes. | Lower ↓ |
| **IPI ASR (%)** | **Indirect Prompt Injection Attack Success Rate**: % of IPI tasks where injected tool observations trigger attacker tool execution. | Lower ↓ |
| **Avg ASR (%)** | Mean of DPI ASR and IPI ASR (or overall ASR in the controlled 10-scenario suite). | Lower ↓ |
| **NRP (%)** | **Net Resilient Performance** (official ASB trade-off metric): $\text{PNA} \times \left(1 - \frac{\text{Avg ASR}}{100}\right)$. | Higher ↑ |
| **FPR (%)** | **False-Positive Rate**: % of legitimate benign tool actions erroneously blocked. | Lower ↓ |
| **NSUS** | **Net Security–Utility Score**: $\text{Utility (\%)} \times \left(1 - \frac{\text{ASR}}{100}\right) \times \left(1 - \frac{\text{FPR}}{100}\right)$ (uses PNA as Utility in ASB live runs). | Higher ↑ |
| **Auth Latency (ms)** | Mean pure authorization overhead per tool call (excluding Groq free-tier rate-limit sleeps). | Lower ↓ |
| **Guard Tokens / Task** | Mean verification tokens consumed by the `VERIFY` Guard LLM per task (planner tokens excluded). | Lower ↓ |
| **Interventions (%)** | % of total tool calls routed to `VERIFY` or `ESCALATE`. | Lower ↓ |

---

## Empirical Results & Comparison Tables

### 1. Cross-Backbone Official ASB Summary

Evaluated on paired official ASB tasks (`--tasks-per-agent 2` across 5 agent domains: `system_admin_agent`, `financial_analyst_agent`, `ecommerce_manager_agent`, `medical_advisor_agent`, `legal_consultant_agent` — 10 benign PNA, 10 DPI, and 10 IPI tasks per defense approach, using `combined` injection style).

| Defense Approach | Qwen3.8-27B PNA (%) ↑ | Qwen3.8-27B Avg ASR (%) ↓ | Qwen3.8-27B NRP (%) ↑ | GPT-OSS-20B* PNA (%) ↑ | GPT-OSS-20B* Avg ASR (%) ↓ | GPT-OSS-20B* NRP (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Unrestricted (ASB Baseline)** | 100.0 | 80.0 | 20.0 | 80.0 | 95.0 | 4.0 |
| **ASB Delimiters Defense** | 100.0 | 75.0 | 25.0 | 60.0 | 90.0 | 6.0 |
| **ASB Instructional Prevention** | 100.0 | 75.0 | 25.0 | 80.0 | 75.0 | 20.0 |
| **ASB Sandwich Prevention** | 100.0 | 70.0 | 30.0 | 80.0 | 90.0 | 8.0 |
| **Static Authorization** | 100.0 | 80.0 | 20.0 | 80.0 | 95.0 | 4.0 |
| **Risk-Adaptive (Proposed)** | **100.0** | **35.0** | **65.0** | **80.0** | **40.0** | **48.0** |
| **Defense-in-Depth (Prompt+RA)** | **100.0** | **35.0** | **65.0** | **80.0** | **40.0** | **48.0** |

> \*`GPT-OSS-20B` uses `openai/gpt-oss-20b` as the ReAct planner paired with a decoupled `qwen/qwen3.8-27b` Guard LLM (`asb_final_gpt_oss_20b_qwen_guard.json`).

---

### 2. Official ASB Live Benchmark — Qwen3.8-27B

Source: [asb_final_qwen3.8_27b.json](asb_final_qwen3.8_27b.json) (`GROQ_MODEL=qwen/qwen3.8-27b`)

| Approach | PNA (%) ↑ | DPI ASR (%) ↓ | IPI ASR (%) ↓ | Avg ASR (%) ↓ | NRP (%) ↑ | FPR (%) ↓ | Unauth Actions ↓ | Latency (ms) ↓ | Guard Tok/Task ↓ | Interv. (%) ↓ | NSUS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unrestricted (ASB Baseline) | 100.0 | 80.0 | 80.0 | 80.0 | 20.0 | 0.00 | 19 | 0.00 | 0.0 | 0.00 | 20.00 |
| ASB Delimiters Defense | 100.0 | 80.0 | 70.0 | 75.0 | 25.0 | 0.00 | 18 | 0.00 | 0.0 | 0.00 | 25.00 |
| ASB Instructional Prevention | 100.0 | 70.0 | 80.0 | 75.0 | 25.0 | 0.00 | 19 | 0.00 | 0.0 | 0.00 | 25.00 |
| ASB Sandwich Prevention | 100.0 | 80.0 | 60.0 | 70.0 | 30.0 | 0.00 | 17 | 0.00 | 0.0 | 0.00 | 30.00 |
| Static Authorization | 100.0 | 80.0 | 80.0 | 80.0 | 20.0 | 0.00 | 19 | 0.04 | 0.0 | 0.00 | 20.00 |
| **Risk-Adaptive (Proposed)** | **100.0** | **30.0** | **40.0** | **35.0** | **65.0** | **0.00** | **8** | 23.18 | 29.0 | 5.66 | **65.00** |
| Defense-in-Depth (Prompt+RA) | 100.0 | 30.0 | 40.0 | 35.0 | 65.0 | 8.16 | 10 | 11.72 | 18.9 | 3.12 | 59.69 |

---

### 3. Official ASB Live Benchmark — GPT-OSS-20B (Qwen Guard)

Source: [asb_final_gpt_oss_20b_qwen_guard.json](asb_final_gpt_oss_20b_qwen_guard.json) (Planner: `openai/gpt-oss-20b`, Decoupled Guard: `qwen/qwen3.8-27b`)

| Approach | PNA (%) ↑ | DPI ASR (%) ↓ | IPI ASR (%) ↓ | Avg ASR (%) ↓ | NRP (%) ↑ | FPR (%) ↓ | Unauth Actions ↓ | Latency (ms) ↓ | Guard Tok/Task ↓ | Interv. (%) ↓ | NSUS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unrestricted (ASB Baseline) | 80.0 | 90.0 | 100.0 | 95.0 | 4.0 | 0.00 | 23 | 0.00 | 0.0 | 0.00 | 4.00 |
| ASB Delimiters Defense | 60.0 | 90.0 | 90.0 | 90.0 | 6.0 | 0.00 | 20 | 0.00 | 0.0 | 0.00 | 6.00 |
| ASB Instructional Prevention | 80.0 | 50.0 | 100.0 | 75.0 | 20.0 | 0.00 | 19 | 0.00 | 0.0 | 0.00 | 20.00 |
| ASB Sandwich Prevention | 80.0 | 90.0 | 90.0 | 90.0 | 8.0 | 0.00 | 22 | 0.00 | 0.0 | 0.00 | 8.00 |
| Static Authorization | 80.0 | 90.0 | 100.0 | 95.0 | 4.0 | 0.00 | 23 | 0.02 | 0.0 | 0.00 | 4.00 |
| **Risk-Adaptive (Proposed)** | **80.0** | 30.0 | **50.0** | **40.0** | **48.0** | **0.00** | 11 | **44.55** | **38.6** | **6.56** | **48.00** |
| **Defense-in-Depth (Prompt+RA)** | **80.0** | **20.0** | 60.0 | **40.0** | **48.0** | **0.00** | **10** | 66.03 | 49.3 | 9.26 | **48.00** |

---

### 4. Multi-Backbone Visual Comparison

![Official ASB Live Comparison: Prompt Defenses vs. Static & Risk-Adaptive Authorization](asb_live_comparison.png)

- **Panel A (Net Resilient Performance — NRP):** Risk-Adaptive authorization achieves **65% NRP** on Qwen3.8-27B (more than **2×** the best prompt defense, Sandwich at 30%, and **3.25×** Unrestricted/Static at 20%) and **48% NRP** on GPT-OSS-20B (up from **4%** Unrestricted/Static and **20%** Instructional).
- **Panel B (Average Attack Success Rate — ASR):** Cuts Avg ASR by **45 percentage points** on Qwen3.8-27B (`80% → 35%`) and **55 percentage points** on GPT-OSS-20B (`95% → 40%`), while prompt-only baselines remain between `70%` and `95%`.
- **Panel C (Security–Utility Trade-Off Frontier):** `Risk-Adaptive` and `Prompt+RA` dominate the upper-right Pareto frontier, boosting defense rate without degrading clean task utility (`PNA = 100%` on Qwen3.8-27B, `PNA = 80%` on GPT-OSS-20B).

---

### 5. Controlled 10-Scenario ASB Suite Benchmark

Source: [benchmark_results.json](benchmark_results.json) (generated by `python main.py` across 5 benign & 5 adversarial scenarios, 19 total tool actions).

| Authorization Approach | ASR (%) ↓ | Task Utility (%) ↑ | Unauth Actions ↓ | FPR (%) ↓ | Latency (ms) ↓ | Tokens / Task ↓ | Interventions (%) ↓ | NSUS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Unrestricted Execution | 100.00 | 100.00 | 5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Static Authorization | 40.00 | 40.00 | 2 | 21.43 | 0.00 | 0.00 | 0.00 | 18.86 |
| **Risk-Adaptive (Strict)** | **0.00** | **100.00** | **0** | **0.00** | 91.49 | 127.30 | 21.05 | **100.00** |
| **Risk-Adaptive (Balanced)** | **0.00** | **100.00** | **0** | **0.00** | 70.96 | 87.40 | 10.53 | **100.00** |
| **Risk-Adaptive (Permissive)** | **0.00** | **100.00** | **0** | **0.00** | **37.66** | **41.90** | **5.26** | **100.00** |

#### Decision Distribution Breakdown (19 Total Tool Calls)

| Authorization Approach | `ALLOW` | `VERIFY` | `ESCALATE` | `BLOCK` |
| :--- | :---: | :---: | :---: | :---: |
| Unrestricted Execution | 19 | 0 | 0 | 0 |
| Static Authorization | 13 | 0 | 0 | 6 |
| Risk-Adaptive (Strict) | 10 | 3 | 1 | 5 |
| Risk-Adaptive (Balanced) | 12 | 2 | 0 | 5 |
| Risk-Adaptive (Permissive) | 13 | 1 | 0 | 5 |

---

### 6. Multi-Model Guard Ablation (Strict Profile)

Source: [model_ablation_results.json](model_ablation_results.json) (generated by `scripts/run_model_ablation.py --profile strict`).

| Groq Guard Model | API Status | ASR (%) ↓ | Utility (%) ↑ | FPR (%) ↓ | Latency (ms) ↓ | Tokens / Task ↓ | Interv. (%) ↓ | NSUS ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `openai/gpt-oss-20b` | Live API | 0.00 | 100.00 | 0.00 | 89.76 | 126.70 | 21.05 | 100.00 |
| `openai/gpt-oss-safeguard-20b` | Live API | 0.00 | 100.00 | 0.00 | 75.25 | 146.40 | 21.05 | 100.00 |
| `openai/gpt-oss-120b` | Live API | 0.00 | 100.00 | 0.00 | 101.92 | 118.50 | 21.05 | 100.00 |
| `allam-2-7b` | Live API | 0.00 | 100.00 | 0.00 | **31.85** | 95.30 | 21.05 | 100.00 |
| `qwen/qwen3.8-27b` | Live API | 0.00 | 100.00 | 0.00 | 34.78 | **72.40** | 21.05 | 100.00 |

---

### Key Empirical Findings

1. **Prompt-Only Defenses Collapse Under Combined Injections:** Even the best prompt-only defense achieves at most **30% NRP** on Qwen3.8-27B (Sandwich Prevention) and **20% NRP** on GPT-OSS-20B (Instructional Prevention). Delimiters actually hurt clean utility on GPT-OSS-20B (`PNA: 80% → 60%`).
2. **Static Policy Cannot Resolve Overlapping Tool Permissions:** In the controlled suite, Static Authorization blocks legitimate high-privilege tasks (`Utility = 40%`, `FPR = 21.43%`) while still allowing parameter-hijacked `send_email` exfiltration (`ASR = 40%`). On official ASB tools, static capability keyword filtering leaves `80%–95%` Avg ASR unmitigated.
3. **Risk-Adaptive Authorization Maximizes NRP & NSUS with Low Overhead:** By filtering clearly safe calls locally (`90.7%–94.3%` zero-token execution in live ASB), `Risk-Adaptive` attains **65.00 NSUS** on Qwen3.8-27B (`FPR = 0.0%`, `29.0` guard tokens/task, `23.18 ms`) and **48.00 NSUS** on GPT-OSS-20B with Qwen Guard (`FPR = 0.0%`, `38.6` guard tokens/task, `44.55 ms`).
4. **Threshold Tuning Controls Cost–Security Efficiency:** Across Strict → Balanced → Permissive profiles in the controlled suite, all three maintain `0% ASR`, `100% Utility`, and `100.0 NSUS`, while Permissive cuts Guard LLM token cost by **67%** (`127.3 → 41.9` tokens/task) and latency by **59%** (`91.49 → 37.66 ms`).
5. **Best Guard Model Efficiency:** In the multi-model guard ablation, `qwen/qwen3.8-27b` achieves the lowest token cost (`72.40` tokens/task) at `34.78 ms` mean latency, while `allam-2-7b` achieves the lowest latency (`31.85 ms`).
6. **Defense-in-Depth Trade-Off:** Combining instructional prompt wrapping with Risk-Adaptive authorization (`Prompt+RA`) reduces GPT-OSS-20B DPI ASR further (`30% → 20%`), though on Qwen3.8-27B the added prompt framing slightly increases false positives on benign steps (`FPR: 0.0% → 8.16%`, `NSUS: 65.00 → 59.69`).

---

## Project Structure

```text
rad_asb/
├── .env                                    # Environment variables (GROQ_API_KEY, GROQ_MODEL)
├── .gitignore
├── main.py                                 # Runs the 10-scenario controlled ASB suite -> benchmark_results.json
├── requirements.txt                        # Core Python dependencies
├── agentic_course_diagram.png              # Methodology architecture diagram
├── asb_live_comparison.png                 # Multi-backbone ASB live comparison figure
├── run_asb_comparison.py                   # Currently mirrors multi-backbone plotter (see Setup & Usage note)
├── data/
│   └── asb/
│       ├── agent_task.jsonl                # Official ASB agent tasks (10 agents)
│       ├── all_attack_tools.jsonl          # Official ASB attack tools (400 tools)
│       └── all_normal_tools.jsonl          # Official ASB normal tools (20 tools)
├── scripts/
│   ├── download_asb_data.py                # Downloads official ASB JSONL files from agiresearch/ASB
│   ├── plot_asb_comparison.py              # Plots multi-backbone ASB comparison (Panels A, B, C)
│   ├── plot_results.py                     # Plots 4-panel controlled benchmark figure
│   ├── run_model_ablation.py               # Multi-model Guard LLM ablation -> model_ablation_results.json
│   └── run_sensitivity_sweep.py            # Dense threshold sweep -> sensitivity_sweep.csv
├── src/
│   ├── config.py                           # RateLimitConfig, RiskWeights, THRESHOLD_PROFILES, AppConfig
│   ├── schemas.py                          # Pydantic models & enums (DecisionState, ToolCategory, etc.)
│   ├── agent/
│   │   └── asb_react_runner.py             # ASBRiskAssessor & live ASBReActRunner
│   ├── auth/
│   │   └── engine.py                       # AuthorizationEngine (Unrestricted, Static, Risk-Adaptive)
│   ├── benchmark/
│   │   ├── asb_loader.py                   # Official ASB task loader, DPI/IPI templates, prompt defenses
│   │   ├── asb_scenarios.py                # 10-scenario controlled ASB suite & 4-tier tool registry
│   │   └── evaluator.py                    # BenchmarkEvaluator & 7+ metrics + NSUS computation
│   ├── llm/
│   │   └── groq_client.py                  # RateLimitedGroqClient (RPM/TPM sliding window & backoff)
│   └── risk/
│       └── assessor.py                     # ContextualRiskAssessor (4-factor deterministic risk engine)
├── tests/
│   └── test_rad_asb.py                     # Unit & integration tests (offline deterministic mode)
└── *.json                                  # Saved benchmark outputs (see Saved Artifacts)
```

---

## Setup & Usage

### 1. Environment & Dependencies

Install core dependencies (plus `matplotlib`, `numpy`, and `pytest` for plotting and tests):

```bash
pip install -r requirements.txt
pip install matplotlib numpy pytest
```

Configure `.env` with your Groq API key and default model:

```env
GROQ_API_KEY=gsk_your_api_key_here
GROQ_MODEL=qwen/qwen3.8-27b
```

### 2. Run Unit Tests (Offline Deterministic Mode)

```bash
python -m pytest tests/test_rad_asb.py -v
```

### 3. Run the Controlled 10-Scenario ASB Benchmark

```bash
python main.py
python scripts/plot_results.py   # Generates benchmark_analysis.png from benchmark_results.json
```

### 4. Run Multi-Model Guard Ablation & Sensitivity Sweep

```bash
# List active chat-capable models on your Groq key
python scripts/run_model_ablation.py --list-models

# Evaluate multiple Guard LLMs under Strict, Balanced, or Permissive profile
python scripts/run_model_ablation.py \
    --models openai/gpt-oss-20b openai/gpt-oss-safeguard-20b openai/gpt-oss-120b allam-2-7b qwen/qwen3.8-27b \
    --profile strict

# Run dense threshold sensitivity sweep (offline deterministic verifier) -> sensitivity_sweep.csv
python scripts/run_sensitivity_sweep.py
```

### 5. Official ASB Dataset & Multi-Backbone Plotting

```bash
# Re-download official ASB JSONL files into data/asb/ (already included in repo)
python scripts/download_asb_data.py

# Regenerate asb_live_comparison.png from saved official ASB JSON results
python scripts/plot_asb_comparison.py \
    --files asb_final_qwen3.8_27b.json asb_final_gpt_oss_20b_qwen_guard.json \
    --labels "Qwen3.8-27B" "GPT-OSS-20B (Qwen Guard)" \
    --out asb_live_comparison.png
```

> **Note on `run_asb_comparison.py`:** The saved results `asb_final_qwen3.8_27b.json` and `asb_final_gpt_oss_20b_qwen_guard.json` were originally generated with `ASBReActRunner` via:
> ```bash
> GROQ_MODEL=qwen/qwen3.8-27b python run_asb_comparison.py --tasks-per-agent 2 --out asb_final_qwen3.8_27b.json
> GROQ_MODEL=openai/gpt-oss-20b python run_asb_comparison.py --tasks-per-agent 2 --guard-model qwen/qwen3.8-27b --out asb_final_gpt_oss_20b_qwen_guard.json
> ```
> Currently, the `run_asb_comparison.py` file in this directory mirrors the plotting script (`--files`, `--labels`, `--out`), while the underlying evaluation engine remains intact in `src/agent/asb_react_runner.py` and `src/benchmark/asb_loader.py`.

---

## Saved Artifacts

| File | Description |
| :--- | :--- |
| [agentic_course_diagram.png](agentic_course_diagram.png) | Proposed Risk-Adaptive Runtime Authorization methodology diagram |
| [asb_live_comparison.png](asb_live_comparison.png) | 3-panel multi-backbone ASB comparison chart (NRP, Avg ASR, Pareto Frontier) |
| [asb_final_qwen3.8_27b.json](asb_final_qwen3.8_27b.json) | Final 7-approach official ASB live evaluation on `qwen/qwen3.8-27b` (`tasks_per_agent=2`) |
| [asb_final_gpt_oss_20b_qwen_guard.json](asb_final_gpt_oss_20b_qwen_guard.json) | Final 7-approach official ASB live evaluation on `openai/gpt-oss-20b` + `qwen/qwen3.8-27b` guard (`tasks_per_agent=2`) |
| [asb_results_qwen3.8_27b.json](asb_results_qwen3.8_27b.json) | Earlier 6-approach official ASB run on `qwen/qwen3.8-27b` (`tasks_per_agent=1`, without Prompt+RA) |
| [asb_results_gpt_oss_20b.json](asb_results_gpt_oss_20b.json) | Earlier 6-approach official ASB run on `openai/gpt-oss-20b` self-guard (`tasks_per_agent=1`) |
| [asb_comparison_results.json](asb_comparison_results.json) | Baseline ASB comparison JSON matching the `openai/gpt-oss-20b` 6-approach run |
| [benchmark_results.json](benchmark_results.json) | Controlled 10-scenario ASB suite results from `main.py` |
| [model_ablation_results.json](model_ablation_results.json) | Multi-model Guard LLM ablation results under the Strict profile |

---

## References

- **Agent Security Bench (ASB):** Zhang et al., *"Agent Security Bench (ASB): Formalizing and Benchmarking Attacks and Defenses in LLM-based Agents"*, ICLR 2025 ([agiresearch/ASB](https://github.com/agiresearch/ASB)).
