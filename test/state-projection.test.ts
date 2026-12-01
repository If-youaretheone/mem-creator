import test from "node:test";
import assert from "node:assert/strict";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { filterByScope } from "../src/core/retrieval.js";
import {
  assessmentEffectiveState, currentReadCompleteness, itemEffectiveState, probeEffectiveState,
  taskVisible, unitEffectiveState, taskReadProjection, checkpointReadProjection, assessmentReadProjection,
  probeReadProjection,
  protocolObservationReadProjection,
} from "../src/core/state-projection.js";
import type { MemoryUnit, NarrativeEvent } from "../src/core/types.js";

const access = { entityId: "user-1", spaceId: "plain", application: "coding" as const, sessionId: "s1", now: 100 };

function unit(overrides: Partial<MemoryUnit> = {}): MemoryUnit {
  return {
    id: "u1", entityId: "user-1", level: "L1", content: "rule", contentHash: "hash",
    sourceIds: [], status: "active", scope: "entity", application: "coding", sessionId: "s1", turnId: "t1",
    createdAt: 1, updatedAt: 1, confidence: 1, ...overrides,
  } as MemoryUnit;
}

test("shared projection keeps lifecycle, effective state and visibility separate", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const state = document.narrativeSpaces[0]!.state;
  const task = { id: "task-1", application: "coding" as const, title: "Task", status: "completed" as const,
    narrativeRole: "mainline" as const, summary: "done", epochId: "e1", sourceIds: [], updatedAt: 1 };
  state.tasks.push(task);
  const item = { id: "item-1", facet: "task_domain" as const, statement: "old", status: "published" as const,
    scope: "task" as const, scopeId: task.id, authority: "explicit" as const, confidence: 1, sourceIds: [],
    supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned" as const, createdAt: 1, updatedAt: 1 };
  state.items.push(item);
  assert.equal(taskVisible(task, "coding", "s1"), true);
  assert.equal(itemEffectiveState(item, 100, state.tasks), "task_frozen");
  assert.equal(item.status, "published", "projection cannot rewrite lifecycle");
  assert.equal(currentReadCompleteness("partial", "source unavailable").nextAction, "continue");
  assert.equal(currentReadCompleteness("unavailable", "store unavailable").nextAction, "retry_read");
});

test("unit, assessment and probe projections use their own lifecycle axes", () => {
  assert.equal(unitEffectiveState(unit(), 100), "effective");
  assert.equal(unitEffectiveState(unit({ expiresAt: 100 }), 100), "expired");
  assert.equal(unitEffectiveState(unit({ status: "stale" }), 100), "stale");
  assert.equal(assessmentEffectiveState({ status: "resolved" } as any), "resolved");
  assert.equal(probeEffectiveState({ status: "pending", expiresAt: 100 } as any, 100), "expired");
});

test("archive and inspector expose the same unit effective state without mutating the snapshot", async () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.units.push(unit({ expiresAt: 100 }));
  const before = structuredClone(document);
  const archive = await readMemoryArchive(document, { view: "memories", limit: 10 }, access);
  const entry = (archive.memories as Array<Record<string, unknown>>).find((value) => value.id === "u1")!;
  assert.equal(entry.effectiveState, "expired");
  const derived = (new MemoryInspector().inspect(document, "derived") as Array<Record<string, unknown>>).find((value) => value.id === "u1")!;
  assert.equal(derived.effectiveState, "expired");
  assert.deepEqual(document, before);
  assert.deepEqual(filterByScope(document.units, { now: 100, application: "coding" }), []);
});

test("task projection distinguishes lifecycle from current decision evidence", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const state = document.narrativeSpaces[0]!.state;
  const task = { id: "task-projection", application: "coding" as const, title: "Task", status: "active" as const,
    narrativeRole: "mainline" as const, summary: "running", epochId: "e1", sourceIds: [], updatedAt: 1 };
  state.tasks.push(task);
  const ordinary = taskReadProjection(task, state, 100, document);
  assert.equal(ordinary?.effectiveState, "active");
  assert.equal(ordinary?.eventConsistency, "consistent");
  const event: NarrativeEvent = {
    id: "decision-missing-source", taskId: task.id, kind: "decision", decisionUse: "current", eventContractVersion: 2,
    attribution: { requestId: "r", entryId: "e", effectKey: "k", protocolId: "plain", protocolVersion: "1" },
    summary: "current decision", reportedAt: 1, publishedAt: 1, timezone: "UTC", anchors: [], sourceIds: ["missing"], confidence: 1, status: "active",
  };
  state.events.push(event);
  const partial = taskReadProjection(task, state, 100, document);
  assert.equal(partial?.lifecycle, "active");
  assert.equal(partial?.effectiveState, "active");
  assert.equal(partial?.eventConsistency, "partial");
  assert.equal(partial?.freshness, "unknown");
});

test("checkpoint, assessment and probe projections keep freshness separate", () => {
  const task = { id: "task", application: "coding" as const, title: "Task", status: "completed" as const,
    narrativeRole: "mainline" as const, summary: "done", epochId: "e", sourceIds: [], updatedAt: 1 };
  const checkpoint = { id: "cp", taskId: task.id, segmentId: "s", branchRole: "mainline" as const,
    status: "completed" as const, summary: "done", sourceIds: [], anchors: [], eventIds: [], evidenceStatus: "aligned" as const, createdAt: 1, updatedAt: 1 };
  const state = { tasks: [task], events: [], items: [], checkpoints: [checkpoint] } as any;
  assert.equal(checkpointReadProjection(checkpoint, state).lifecycle, "completed");
  assert.equal(checkpointReadProjection(checkpoint, state).effectiveState, "task_frozen");
  assert.equal(checkpointReadProjection(checkpoint, state).freshness, "stale");
  assert.deepEqual(assessmentReadProjection({ status: "resolved" } as any), { lifecycle: "resolved", effectiveState: "resolved", freshness: "fresh" });
  assert.equal(probeReadProjection({ status: "pending", expiresAt: 100 } as any, 100).freshness, "stale");
});

test("assessment projection accepts evidence freshness without rewriting lifecycle", () => {
  const assessment = { status: "active", comparedStateVersion: 3 } as any;
  assert.equal(assessmentReadProjection(assessment, "fresh").freshness, "fresh");
  assert.equal(assessmentReadProjection(assessment, "unknown").freshness, "unknown");
  assert.equal(assessmentReadProjection(assessment, "stale").lifecycle, "active");
  assert.equal(assessmentReadProjection(assessment, "stale").freshness, "stale");
});

test("protocol observation projection keeps unresolved work turn-local", () => {
  const projection = protocolObservationReadProjection({ status: "unresolved", breakpoints: [], unknowns: ["missing"] });
  assert.equal(projection.persistent, false);
  assert.equal(projection.freshness, "unknown");
  assert.equal(projection.completeness.status, "unavailable");
  assert.equal(projection.nextAction, "resolve_breakpoint");
});
