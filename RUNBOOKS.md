# BranchArena Runbooks (CLI-First)

## 1. Purpose

This document provides operational procedures for common incidents in BranchArena. It is intended for on-call engineers and maintainers.

## 2. Incident Severity

- **Sev-1:** Promotion path unavailable or unsafe promotion to `main`.
- **Sev-2:** Significant evaluation delays or sync failures affecting many users.
- **Sev-3:** Degraded auxiliary features with available workaround.

## 3. Global Emergency Actions

### 3.1 Pause Auto-Promotion
1. Enable global promotion kill switch in configuration.
2. Verify new promotion decisions are set to `paused` state.
3. Announce status in team channel.

### 3.2 Force Manual Review Mode
1. Update policy mode to `manual_approval_required`.
2. Confirm Promotion Service rejects automatic merges.

## 4. Runbook: Webhook Intake Failure

### Symptoms
- Drop in `git.webhook.received` events.
- Alert for webhook signature validation failures.

### Triage
1. Check Git provider webhook delivery logs.
2. Validate shared secret and signature logic.
3. Inspect ingress/load balancer availability.

### Mitigation
1. Restore webhook endpoint availability.
2. Replay failed webhook deliveries from provider.
3. Verify event bus backlog drains.

### Exit Criteria
- Webhook success rate returns to SLO.
- No event lag growth for 30 minutes.

## 5. Runbook: Stuck Promotion Queue

### Symptoms
- Candidates pass policy but are not merged.
- Queue depth rises with no dequeue activity.

### Triage
1. Check Promotion Service health and logs.
2. Verify Git provider merge API limits/errors.
3. Confirm queue lock state and dead-letter queue volume.

### Mitigation
1. Restart failed promotion worker shard.
2. Re-enqueue stalled items with idempotency keys.
3. Temporarily reduce concurrency if provider throttling occurs.

### Exit Criteria
- Queue drain rate normalizes.
- End-to-end promotion latency back within SLO.

## 6. Runbook: False Positive Promotion

### Symptoms
- Recently promoted commit causes regression.
- Team reports functional/performance degradation post-promotion.

### Immediate Actions
1. Enable promotion kill switch.
2. Generate automated revert PR for offending SHA.
3. Notify impacted teams with rollback ETA.

### Root Cause Analysis
1. Compare candidate scorecard vs baseline.
2. Inspect benchmark confidence and flakiness indicators.
3. Validate policy version and threshold configuration.

### Recovery
1. Merge revert PR after checks pass.
2. Patch policy thresholds if required.
3. Resume promotion in manual mode first, then auto.

## 7. Runbook: Sync Daemon Conflict Surge

### Symptoms
- Spike in `sync.update.failed` events.
- Users report frequent rebase/apply conflicts.

### Triage
1. Identify repos/branches with highest conflict rates.
2. Confirm sync mode distribution (`safe-auto` vs `stash-auto`).
3. Inspect release notes for daemon behavior changes.

### Mitigation
1. Temporarily force `notify` mode for affected repos.
2. Roll back daemon release if regression suspected.
3. Publish conflict-resolution guidance to users.

### Exit Criteria
- Conflict rate returns to baseline.
- No destructive sync incidents observed.

## 8. Runbook: Agent Provider Outage

### Symptoms
- Increased provider timeout/error rate.
- Circuit breaker opens for provider adapter.

### Triage
1. Check provider status page.
2. Verify internal network egress and DNS health.
3. Confirm adapter timeout and retry budget behavior.

### Mitigation
1. Route tasks to fallback provider per policy.
2. Reduce non-critical agent task throughput.
3. Queue deferred tasks for retry once provider recovers.

### Exit Criteria
- Error rate and latency stabilize.
- Circuit breaker closes automatically.

## 9. Runbook: Event Bus Lag Growth

### Symptoms
- Consumer lag alerts.
- Delayed CLI `watch` updates and promotion decisions.

### Triage
1. Inspect stream retention and disk pressure.
2. Check consumer health and ack rates.
3. Identify hot partitions/subjects.

### Mitigation
1. Scale consumer groups for affected subjects.
2. Reduce noisy non-critical event producers.
3. Increase stream resources if sustained demand exceeds capacity.

### Exit Criteria
- Consumer lag below threshold for 30 minutes.

## 10. Routine Operations

### Daily
- Review promotion decisions and rejects.
- Check benchmark flakiness trend.
- Inspect sync error trend.

### Weekly
- Verify backup integrity and restore sample.
- Review provider cost and latency distributions.
- Run policy drift and configuration sanity checks.

### Monthly
- Execute chaos drill (webhook outage or queue stall).
- Review SLO error budget consumption.
- Update runbook based on incident learnings.

## 11. Communication Templates

### 11.1 Incident Start
"BranchArena is investigating an incident affecting <component>. Auto-promotion is <enabled/paused>. Next update in 15 minutes."

### 11.2 Incident Resolved
"Incident resolved for <component>. Normal operations resumed. Post-incident summary will be shared by <date/time>."

## 12. Post-Incident Requirements

- Timeline with UTC timestamps.
- Root cause and contributing factors.
- Immediate fixes and long-term preventive actions.
- Owner and deadline for each follow-up.
