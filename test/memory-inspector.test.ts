import assert from "node:assert/strict";
import test from "node:test";

import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { encodeRecovery } from "../src/prompt-flow/turn-recovery.js";
import { operationOutcome } from "../src/protocol/operation-outcomes.js";
import type { NarrativeEvent, TaskState } from "../src/core/types.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";

test("MemoryInspector renders persisted usage by purpose and actor", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.audits?.push({
    id: "audit-1",
    kind: "llm",
    status: "ok",
    sessionId: "session-1",
    turnId: "turn-1",
    actorKind: "primary",
    purpose: "turn_understanding",
    model: "model-1",
    usage: {
      inputTokens: 100,
      outputTokens: 20,
      totalTokens: 120,
      cacheReadTokens: 60,
    },
    metadata: {
      comparisonStatus: "resolved_ooc",
      comparisonRoleCount: 2,
    },
    timestamp: 1,
  });

  const rendered = new MemoryInspector().render(document, "usage");
  assert.match(rendered, /turn_understanding:primary/u);
  assert.match(rendered, /"uncachedInputTokens": 40/u);
  assert.match(rendered, /"comparisonStatus": "resolved_ooc"/u);
  assert.match(rendered, /"comparisonRoleCount": 2/u);
});

test("MemoryInspector renders invocation memory read stages and withheld reasons", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const entry = {
    ref: {
      kind: "item" as const,
      id: "role-1",
      spaceId: "plain",
      contentHash: "hash-1",
    },
    reasons: ["scope_visible" as const],
    frameIds: ["frame-1"],
    required: false,
  };
  document.audits?.push({
    id: "audit-memory-read",
    kind: "prompt_injection",
    status: "ok",
    sessionId: "session-1",
    turnId: "turn-1",
    actorId: "primary-1",
    actorKind: "primary",
    timestamp: 1,
    memoryRead: {
      spaceId: "plain",
      protocolId: "plain",
      protocolVersion: "1",
      invocationId: "invocation-1",
      actorId: "primary-1",
      actorKind: "primary",
      hostVisibleSourceIds: ["raw-visible"],
      eligible: [entry],
      candidates: [entry],
      selected: [entry],
      disclosed: [entry],
      withheld: [{ entry, reason: "capacity" }],
      depth: "profile",
      completeness: {
        candidateCatalog: "complete",
        rawEvidence: "not_requested",
      },
    },
  });

  const rendered = new MemoryInspector().render(document, "invocations");
  assert.match(rendered, /"invocationId": "invocation-1"/u);
  assert.match(rendered, /"disclosed"/u);
  assert.match(rendered, /"reason": "capacity"/u);
  assert.match(rendered, /"id": "role-1"/u);
});

test("MemoryInspector renders operation checkpoints without raw payloads", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.sessions.push({
    sessionId: "session-operations",
    focus: { currentRole: "mainline" },
    turns: [],
    preparations: [{
      userMessageId: "message-1",
      turnId: "turn-1",
      spaceId: "plain",
      protocolId: "plain",
      protocolVersion: "1",
      inputHash: "input-hash",
      sourceIds: [],
      operationTrace: encodeRecovery([{
        sequence: 1,
        stage: "role_formation" as const,
        status: "blocked" as const,
        code: "empty_proposal",
        timestamp: 10,
      }]),
      operationResult: encodeRecovery({
        operation: "create_candidate",
        status: "not_formed",
        requestId: "request-1",
        reasonCode: "empty_proposal",
        reason: "No candidate proposal was produced.",
      }),
    }],
  });
  document.audits?.push({
    id: "prepare-audit-1",
    kind: "error",
    status: "failed",
    sessionId: "session-operations",
    turnId: "turn-1",
    errorType: "LlmTransportError",
    timestamp: 10,
    metadata: { operation: "prepare_turn", phase: "understand", userObservationId: "message-1" },
  });

  const operations = new MemoryInspector().inspect(document, "operations") as Array<Record<string, unknown>>;
  assert.equal(operations.length, 1);
  assert.equal(operations[0]?.integrity, "valid");
  assert.equal(operations[0]?.traceStatus, "valid");
  assert.deepEqual((operations[0]?.trace as Array<Record<string, unknown>>)[0], {
    sequence: 1,
    stage: "role_formation",
    status: "blocked",
    code: "empty_proposal",
    timestamp: 10,
  });
  assert.deepEqual(operations[0]?.result, {
    operation: "create_candidate",
    status: "not_formed",
    requestId: "request-1",
    fulfillment: "unknown",
    reasonCode: "empty_proposal",
    reason: "No candidate proposal was produced.",
  });
  assert.deepEqual(operations[0]?.audits, [{
    id: "prepare-audit-1",
    kind: "error",
    status: "failed",
    errorType: "LlmTransportError",
    phase: "understand",
  }]);
});

test("MemoryInspector keeps an audit-only preparation failure discoverable", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.audits?.push({
    id: "prepare-audit-only",
    kind: "error",
    status: "failed",
    sessionId: "session-audit-only",
    turnId: "turn-audit-only",
    errorType: "PersistenceError",
    timestamp: 10,
    metadata: {
      operation: "prepare_turn",
      phase: "save_observation",
      userObservationId: "message-audit-only",
    },
  });

  const operations = new MemoryInspector().inspect(document, "operations") as Array<Record<string, unknown>>;
  assert.deepEqual(operations, [{
    sessionId: "session-audit-only",
    turnId: "turn-audit-only",
    userMessageId: "message-audit-only",
    spaceId: "plain",
    recordedAt: 10,
    integrity: "not_recorded",
    traceStatus: "not_recorded",
    trace: [],
    lastKnownPhase: "save_observation",
    processing: { status: "failed", failurePhase: "save_observation" },
    host: { status: "unknown" }, commit: { status: "unknown" }, effects: [], effectsCompleteness: "unknown",
    notification: { status: "not_recorded" },
    audits: [{
      id: "prepare-audit-only",
      kind: "error",
      status: "failed",
      errorType: "PersistenceError",
      phase: "save_observation",
    }],
  }]);
});

test("MemoryInspector reports invalid operation checkpoint integrity", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const payload = encodeRecovery([{ stage: "routing", status: "failed" as const }]);
  document.sessions.push({
    sessionId: "session-invalid-operations",
    focus: { currentRole: "mainline" },
    turns: [],
    preparations: [{
      userMessageId: "message-1",
      turnId: "turn-1",
      spaceId: "plain",
      protocolId: "plain",
      protocolVersion: "1",
      inputHash: "input-hash",
      sourceIds: [],
      operationTrace: { ...payload, hash: "tampered" },
    }],
  });

  const operations = new MemoryInspector().inspect(document, "operations") as Array<Record<string, unknown>>;
  assert.equal(operations[0]?.integrity, "invalid");
  assert.deepEqual(operations[0]?.trace, []);
});

test("MemoryInspector marks a hash-valid but malformed trace as invalid", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.sessions.push({
    sessionId: "session-malformed-operations",
    focus: { currentRole: "mainline" },
    turns: [],
    preparations: [{
      userMessageId: "message-1",
      turnId: "turn-1",
      spaceId: "plain",
      protocolId: "plain",
      protocolVersion: "1",
      inputHash: "input-hash",
      sourceIds: [],
      operationTrace: encodeRecovery([{ stage: "not-a-real-stage", status: "failed" }]),
    }],
  });

  const operations = new MemoryInspector().inspect(document, "operations") as Array<Record<string, unknown>>;
  assert.equal(operations[0]?.integrity, "invalid");
  assert.deepEqual(operations[0]?.trace, []);
});

test("MemoryInspector derives indexed fulfillment and never treats malformed or legacy receipts as full", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const outcome = operationOutcome("request-1", "events[0]", { kind: "event", action: "create" }, {
    status: "failed", reasonCode: "commit_failed", reason: "Commit failed.",
  });
  const receipt = { operation: "integrate_memory", status: "applied", fulfillment: "full",
    outcomeVersion: 1, outcomes: [outcome] };
  document.sessions.push({ sessionId: "receipt-contract", focus: { currentRole: "mainline" }, turns: [],
    preparations: [receipt, { ...receipt, outcomes: [outcome, outcome] },
      { ...receipt, outcomeVersion: 2 }, { operation: "integrate_memory", status: "applied", fulfillment: "full" }]
      .map((result, index) => ({ userMessageId: `message-${index}`, turnId: `turn-${index}`,
        spaceId: "plain", protocolId: "plain", protocolVersion: "1", inputHash: "input-hash", sourceIds: [],
        operationResult: encodeRecovery(result) })),
  });
  const operations = new MemoryInspector().inspect(document, "operations") as Array<Record<string, any>>;
  assert.equal(operations[0]?.integrity, "valid");
  assert.equal(operations[0]?.result.status, "failed", "a stale scalar cannot hide the request leaf failure");
  assert.equal(operations[0]?.result.fulfillment, "none");
  for (const index of [1, 2]) {
    assert.equal(operations[index]?.integrity, "invalid");
    assert.equal(operations[index]?.result, undefined);
  }
  assert.equal(operations[3]?.integrity, "valid");
  assert.equal(operations[3]?.result.fulfillment, "unknown");
});

test("MemoryInspector renders a task timeline by occurrence time", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const task: TaskState = {
    id: "task-1",
    application: "coding",
    title: "退款任务",
    status: "paused",
    narrativeRole: "mainline",
    summary: "等待退款",
    epochId: "epoch-1",
    sourceIds: ["raw-1"],
    updatedAt: 1,
  };
  const event: NarrativeEvent = {
    id: "event-1",
    taskId: task.id,
    kind: "progressed",
    summary: "与供应商确认退款",
    occurredAt: {
      start: Date.parse("2026-07-19T00:00:00Z"),
      end: Date.parse("2026-07-20T00:00:00Z"),
      precision: "day",
      timezone: "UTC",
      confidence: 1,
    },
    reportedAt: Date.parse("2026-07-21T12:00:00Z"),
    publishedAt: Date.parse("2026-07-21T12:01:00Z"),
    originalTimeText: "前天",
    timezone: "UTC",
    anchors: [],
    sourceIds: ["raw-1"],
    confidence: 0.95,
    status: "active",
  };
  document.narrative.tasks.push(task);
  document.narrative.events.push(event);

  const rendered = new MemoryInspector().render(document, "timeline");
  assert.match(rendered, /2026-07-19: 与供应商确认退款/u);
  assert.doesNotMatch(rendered, /"rendered": "前天/u);

  const source = { ...task, id: "source-task", title: "退款开发验收" };
  const imported: NarrativeEvent = {
    ...event, id: "imported-event", kind: "task_completed", summary: "来源验收完成",
    relationOrigin: { relationId: "relation-1", taskId: source.id, eventId: "source-completed", direction: "source_to_linked" },
  };
  document.narrative.tasks.push(source);
  document.narrative.events.push(imported);
  const timeline = new MemoryInspector().inspect(document, "timeline") as Array<Record<string, unknown>>;
  const sourceEvidence = timeline.find((value) => value.id === imported.id);
  assert.equal(sourceEvidence?.taskId, task.id);
  assert.equal(sourceEvidence?.taskTitle, task.title);
  assert.equal(sourceEvidence?.sourceTaskTitle, source.title);
  assert.deepEqual(sourceEvidence?.relationOrigin, imported.relationOrigin);
  assert.match(String(sourceEvidence?.rendered), /Source Task ID: source-task; Relation ID: relation-1; Source Event ID: source-completed/u);
  assert.match(String(sourceEvidence?.rendered), /source lifecycle evidence, not the current Task's lifecycle/u);
  assert.equal("relationOrigin" in timeline.find((value) => value.id === event.id)!, false);
});

test("MemoryInspector groups semantic-role memory with lifecycle and provenance", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrative.items.push({
    id: "role-1",
    facet: "long_term_preference",
    statement: "Prefer concise answers",
    confidence: 0.95,
    authority: "confirmed",
    sourceIds: ["raw-1"],
    supportingTaskIds: ["task-a", "task-b"],
    scope: "entity",
    status: "published",
    exclusions: [{ kind: "definitional", statement: "Avoid unnecessary verbosity" }],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 2,
  });

  const roles = new MemoryInspector().inspect(document, "roles") as Record<string, unknown[]>;
  const item = roles["L1:long_term_preference"]?.[0] as Record<string, unknown>;
  assert.equal(item.authority, "confirmed");
  assert.equal(item.effectiveState, "effective");
  assert.deepEqual(item.sourceIds, ["raw-1"]);
  assert.deepEqual(item.exclusions, [{ kind: "definitional", statement: "Avoid unnecessary verbosity" }]);
  assert.ok(Array.isArray(roles["L5:negative_constraint"]));
});
