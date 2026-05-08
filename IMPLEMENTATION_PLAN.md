# BranchArena Implementation Plan (CLI-First)

## Document Control
- **Document Title:** BranchArena Implementation Plan (CLI-First)
- **Version:** 1.1
- **Date:** 2026-03-28
- **Owner:** Platform Engineering
- **Status:** Draft for execution

## 1. Executive Summary

BranchArena is a collaboration and branch-promotion platform designed for teams that prefer terminal workflows over web interfaces. The system combines Git-native automation, event-driven coordination, and policy-based promotion to keep `main` continuously improved without unsafe local overrides.

The primary user experience is through CLI commands, git hooks, chat notifications, and optional lightweight terminal UI (TUI). A web app is not required for normal operation.

## 2. Principles

- CLI-first and Git-native by default.
- Policy and safety over speed-only automation.
- Deterministic evaluation and explainable decisions.
- Human and agent collaboration under identical guardrails.
- No destructive local sync behavior.

## 3. Objectives and Non-Objectives

### 3.1 Objectives
- Provide live collaboration signals and branch status in terminal workflows.
- Evaluate candidate commits continuously with deterministic CI.
- Promote only policy-compliant commits to protected `main`.
- Safely synchronize teammates using local CLI daemon rules.
- Keep complete auditability of decision and provenance data.

### 3.2 Non-Objectives (v1)
- Full-featured browser dashboard.
- CRDT-based source code replacement for Git.
- Autonomous merges that bypass branch protections.

## 4. User Experience (No Web App Required)

### 4.1 CLI Surface
- `brancharena status` - current repo health, top candidates, last promotion.
- `brancharena watch` - live event stream in terminal.
- `brancharena eval <sha|branch>` - trigger on-demand evaluation.
- `brancharena promote --candidate <sha>` - request policy-checked promotion.
- `brancharena explain <decision-id>` - show promotion rationale.
- `brancharena sync` - safe local update from promoted baseline.
- `brancharena agent run` - submit provider-agnostic agent tasks.

### 4.2 Optional Interfaces
- Slack/Discord notifications for promotion events and failures.
- Optional TUI (`brancharena tui`) for teams that want an ncurses-style panel.

## 5. Functional Requirements

### FR-1: Evented Collaboration
- Provide realtime terminal-consumable events for teammate activity, agent actions, CI states, and promotions.

### FR-2: Continuous Evaluation
- Trigger standardized CI checks and benchmark runs for candidate commits.

### FR-3: Policy-Based Promotion
- Enforce mandatory gates before score ranking.
- Merge to `main` only via Promotion Service.

### FR-4: Safe Local Sync
- Never overwrite dirty worktrees.
- Record pre-sync and post-sync refs for rollback.

### FR-5: Multi-Agent Interoperability
- Normalize provider APIs into one gateway and permission model.

### FR-6: Auditability
- Persist immutable decision records and event trails.

## 6. Non-Functional Requirements

### 6.1 Reliability
- Event ingestion success rate: **>= 99.95%** monthly.
- Promotion pipeline availability: **>= 99.9%** monthly.

### 6.2 Performance
- Event-to-terminal update latency p95: **<= 2.0s**.
- Promotion decision latency p95 after CI completion: **<= 3m**.

### 6.3 Safety
- Zero destructive sync incidents.
- No direct pushes to protected `main`.

### 6.4 Security
- Signed webhook verification, RBAC, secret vault, and branch protections mandatory.

## 7. Architecture (Headless/Service-First)

### 7.1 Core Components
1. **CLI + Local Daemon**: primary user interface and sync executor.
2. **Realtime Gateway**: emits event streams for CLI watch mode.
3. **Event Bus (NATS JetStream)**: durable message backbone.
4. **Git Integration Service**: webhook intake and provider API actions.
5. **CI Orchestrator**: executes required checks and benchmark workflows.
6. **Policy Engine**: evaluates gates + weighted scoring + thresholds.
7. **Promotion Service**: only actor allowed to merge protected branches.
8. **Agent Gateway**: provider abstraction, retries, and governance.
9. **Postgres**: metadata, decisions, and audit trails.
10. **Object Storage**: artifacts and logs.
11. **Observability Stack**: metrics/logs/traces/alerts.

### 7.2 Data Flow
1. Push event arrives from GitHub webhook.
2. Event bus publishes evaluation request.
3. CI runs tests/lint/security/benchmarks.
4. Scorecard persisted with artifacts.
5. Policy engine returns decision (`promote` or `reject`).
6. Promotion service merges via queue when approved.
7. CLI daemon receives event and safely syncs local clones.

## 8. Data Model

### 8.1 Core Tables
- `organizations`
- `users`
- `repositories`
- `branches`
- `commits`
- `evaluation_runs`
- `evaluation_metrics`
- `gate_results`
- `scorecards`
- `promotion_decisions`
- `promotions`
- `agent_tasks`
- `sync_events`
- `audit_log`

### 8.2 Retention
- Audit and promotion decisions: permanent by default.
- CI artifacts: 90 days default, configurable.

## 9. Event Contract

### 9.1 Naming
- `<domain>.<entity>.<action>.v<version>`

### 9.2 Required Events
- `git.webhook.received.v1`
- `branch.evaluation.started.v1`
- `branch.evaluation.completed.v1`
- `policy.decision.made.v1`
- `promotion.completed.v1`
- `sync.update.available.v1`
- `sync.update.applied.v1`
- `agent.task.started.v1`
- `agent.task.completed.v1`

### 9.3 Envelope Fields
- `event_id`, `event`, `occurred_at`, `org_id`, `repo_id`, `trace_id`, `payload`

## 10. Promotion Policy

### 10.1 Mandatory Gates
- Build passes.
- Required tests pass.
- Critical security findings = 0.
- Benchmark profile validation passes.

### 10.2 Weighted Scoring (v1)
- Correctness: 35
- Performance: 25
- Reliability: 15
- Code Quality: 15
- Maintainability: 10

### 10.3 Thresholds
- Minimum total score: 75
- Minimum delta versus `main`: +3
- Perf-sensitive repos: >= 5% gain with confidence >= 0.90
- Low confidence outcome: reject promotion

### 10.4 Tie Breakers
1. Lower flakiness index
2. Newer passing commit

### 10.5 Explainability
Decision payload must contain policy version, gate map, metric contributions, baseline SHA, candidate SHA, and rationale code.

## 11. Local Sync Specification

### 11.1 Safe Sync Algorithm
1. `git fetch --all --prune`
2. detect current branch and worktree state
3. if dirty: notify only, no mutation
4. if clean and tracking target baseline: fast-forward/rebase
5. write rollback marker (`reflog` tag)
6. emit `sync.update.applied.v1`

### 11.2 Modes
- `notify`: announce updates only
- `safe-auto`: clean-tree auto-update
- `stash-auto` (optional): auto-stash, update, apply, conflict-report

### 11.3 Guardrails
- No `reset --hard` in automated flow.
- No branch switching without explicit user flag.

## 12. Multi-Agent Governance

### 12.1 Agent Gateway Capabilities
- Unified request schema across providers.
- Retry budget, timeout policy, circuit breaker.
- Idempotency keys for task safety.

### 12.2 Permissions
- Agents can write only non-protected branches.
- Agents cannot merge to `main`.
- Optional required human approval for agent-originated promotions.

### 12.3 Provenance
Track provider, model, prompt hash, tools used, produced commit SHA, cost, latency.

## 13. Security and Compliance

### 13.1 Identity and Access
- OIDC/SSO support.
- Roles: `owner`, `maintainer`, `contributor`, `reviewer`, `agent_operator`.

### 13.2 Secret and Token Management
- Central vault, short-lived tokens where possible, least privilege scopes.

### 13.3 Integrity Controls
- Verify signed webhooks.
- Prevent webhook replay.
- Store artifact checksums.

### 13.4 Audit Controls
- Immutable event and decision log.
- Exportable per-repo compliance report.

## 14. Observability and SRE

### 14.1 Metrics
- webhook success/failure rate
- event bus lag
- CI queue depth and duration
- policy decision latency
- sync success and conflict rates
- provider error/timeout rate

### 14.2 Alerts
- sustained webhook failures
- promotion queue stall
- benchmark flakiness drift
- sync failure surge
- provider circuit breaker open

### 14.3 Runbooks
- webhook outage
- stuck promotion
- false-positive winner rollback
- provider outage fallback

## 15. Implementation Roadmap (12 Weeks)

### Phase 0 (Weeks 1-2): Platform Foundation
- Service skeletons, IaC baseline, Postgres schema v1.
- GitHub App + webhook validation pipeline.
- CLI skeleton with `status` and `watch` commands.

### Phase 1 (Weeks 3-4): Evaluation Backbone
- CI orchestration and artifact persistence.
- Scoring and gate result ingestion.
- `brancharena eval` and `brancharena explain` commands.

### Phase 2 (Weeks 5-6): Promotion Engine
- Policy engine enforce mode.
- Promotion service + merge queue integration.
- `brancharena promote` command with rationale output.

### Phase 3 (Weeks 7-8): Sync Automation
- Local daemon and safe sync logic.
- `brancharena sync` modes and rollback markers.
- Notification integrations (Slack/Discord).

### Phase 4 (Weeks 9-10): Agent Gateway
- Two provider adapters and normalization.
- Provenance capture and role restrictions.
- `brancharena agent run` command.

### Phase 5 (Weeks 11-12): Reliability Hardening
- SLO dashboards, alerts, and runbooks.
- Load and chaos tests.
- production-readiness sign-off.

## 16. Team Plan

### 16.1 Recommended Roles
- Platform Engineer (eventing, policy, promotion)
- Integrations Engineer (GitHub, CI, providers)
- Developer Tooling Engineer (CLI, daemon, hooks)
- SRE/Infra Engineer (observability, incident readiness)
- Product/Security Owner (part-time)

## 17. Risks and Mitigations

- **Benchmark noise:** enforce repeated runs and confidence thresholds.
- **Agent misuse:** strict branch permissions, sandboxing, mandatory policy checks.
- **Opaque decisions:** required explainability payload and immutable decision logs.
- **Sync conflicts:** clean-tree-only automation, explicit conflict messages, easy rollback.

## 18. Testing Strategy

### 18.1 Test Matrix
- Unit: scoring, gate logic, policy parsing.
- Integration: webhook -> CI -> policy -> promotion.
- E2E: push candidate -> promotion -> local sync.
- Load: event stream and concurrent sync daemons.
- Chaos: broker outage, provider timeout, CI runner churn.

### 18.2 Release Gates
- Critical-path tests passing.
- No critical security findings.
- SLO validation in staging.

## 19. Rollback and Incident Response

### 19.1 Promotion Rollback
- Auto-generate revert PR on bad promotion.
- Global kill switch for auto-promotion.

### 19.2 Incident Response
- Severity levels and on-call rotation defined pre-launch.
- Mandatory post-incident review for Sev-1/Sev-2.

## 20. Production Readiness Checklist

- [ ] Protected branch rules verified.
- [ ] Promotion service is sole merge actor for `main`.
- [ ] Policy v1 approved and version-pinned.
- [ ] CLI sync safety tests pass across supported OSes.
- [ ] SLO dashboards and paging configured.
- [ ] Runbooks validated in drills.
- [ ] Security review approved.

## Appendix A: Initial Policy YAML

```yaml
version: "2026.03.1"
gates:
  build: required
  tests: required
  security_critical: must_be_zero
  benchmark_profile: required
scoring:
  correctness: 35
  performance: 25
  reliability: 15
  code_quality: 15
  maintainability: 10
thresholds:
  min_total: 75
  min_delta_vs_main: 3
  min_perf_gain_percent: 5
  min_confidence: 0.90
decision:
  on_tie: lower_flakiness_then_recent
  on_low_confidence: no_promotion
```

## Appendix B: Minimal CLI Command Contract

```text
brancharena status [--repo <name>]
brancharena watch [--repo <name>] [--events <pattern>]
brancharena eval <sha|branch> [--repo <name>]
brancharena promote --candidate <sha> [--repo <name>] [--dry-run]
brancharena explain <decision-id> [--json]
brancharena sync [--mode notify|safe-auto|stash-auto]
brancharena agent run --provider <name> --task-file <path>
```
