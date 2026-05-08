# BranchArena Architecture (CLI-First)

## 1. Purpose

This document defines the headless architecture for BranchArena. It is optimized for terminal-first teams and uses Git as the source of truth, with policy-based automation for branch promotion.

## 2. Architecture Overview

BranchArena is composed of service modules that operate through an event bus and are consumed primarily through a CLI and local daemon.

- CLI and daemon are the user-facing interface.
- Git provider remains source of truth for repositories and commits.
- CI and policy services decide candidate quality.
- Promotion service is the only service allowed to merge to protected `main`.

## 3. Core Services

### 3.1 CLI and Local Daemon
- Provides commands for status, watch, evaluate, explain, promote, sync, and agent task execution.
- Maintains local safety invariants during sync operations.

### 3.2 Git Integration Service
- Ingests GitHub webhooks.
- Validates signatures and deduplicates events.
- Emits normalized events to the event bus.

### 3.3 Event Bus (NATS JetStream)
- Durable pub/sub between services.
- Supports replay and consumer offsets.
- Carries all critical workflow events.

### 3.4 CI Orchestrator
- Triggers tests, lint, security scans, and benchmarks.
- Stores artifacts and run metadata.
- Emits run completion and metric events.

### 3.5 Policy Engine
- Applies required gates.
- Computes weighted score and threshold checks.
- Produces explainable decision records.

### 3.6 Promotion Service
- Enforces merge queue discipline.
- Executes approved promotions into protected `main`.
- Emits promotion events and rollback metadata.

### 3.7 Agent Gateway
- Normalizes multi-provider model calls.
- Applies permission and branch scope controls.
- Captures provenance and runtime telemetry.

### 3.8 Persistence and Artifacts
- Postgres stores metadata, scorecards, decisions, and audit records.
- Object storage stores CI artifacts and logs.

### 3.9 Realtime Gateway
- Streams event summaries to CLI `watch` and optional TUI.
- No business-state ownership.

## 4. Reference Workflow

1. Commit pushed to feature branch.
2. Git webhook validated and published to bus.
3. CI orchestrator runs quality pipelines.
4. Metrics and gates are persisted.
5. Policy engine evaluates candidate against current `main` baseline.
6. Promotion service merges approved candidate via queue.
7. Sync events are sent to local daemons.
8. Local daemon safely updates repositories if clean.

## 5. Boundaries and Responsibilities

- Git Integration Service owns provider semantics.
- CI Orchestrator owns execution reliability of checks.
- Policy Engine owns decision logic only.
- Promotion Service owns protected-branch writes.
- CLI/Daemon owns local developer machine operations.

No other component may merge to `main`.

## 6. Reliability and Safety Design

- Idempotency keys for webhook and promotion actions.
- Retry with backoff for transient provider or CI errors.
- Kill switch to pause automatic promotion globally.
- Decision records include policy version and baseline SHA.
- Sync daemon never mutates dirty worktrees.

## 7. Security Model

- Signed webhook verification and replay protection.
- RBAC for user and agent actions.
- Least-privilege tokens and short-lived credentials where possible.
- Immutable audit logging for policy and promotion events.

## 8. Deployment Topology (Initial)

- Single region, multi-AZ managed services.
- Stateless services horizontally scaled.
- Managed Postgres with daily backups and PITR.
- NATS JetStream cluster with stream retention policies.

## 9. Upgrade and Versioning

- Version all event contracts (`.v1`, `.v2`).
- Policy files are version-pinned and immutable once deployed.
- Schema migrations are additive-first with backward compatibility windows.

## 10. Architecture Decision Notes

- CLI-first reduces UI overhead and maintenance complexity.
- Event-driven design decouples evaluation and promotion.
- Protected-branch single writer prevents bypass paths.
- Explainable policy output is required for team trust.
