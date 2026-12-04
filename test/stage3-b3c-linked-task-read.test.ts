import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getNarrativeState } from "../src/core/narrative-spaces.js";
import { findTasksAt, findUnfinishedTasksAt } from "../src/core/retrieval.js";
import type { MemoryDocument, NarrativeEvent, TaskState } from "../src/core/types.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { hashContent } from "../src/core/memory-tape.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { makeContext } from "./helpers.js";

function store(document: MemoryDocument) {
  return {
    async load() { return document; },
    async save() {},
    async update<T>(_entityId: string, mutate: (value: MemoryDocument) => T | Promise<T>) { return mutate(document); },
    async delete() {},
  };
}

function task(id: string, title: string): TaskState {
  return {
    id, application: "coding", title, status: "active", narrativeRole: "mainline",
    summary: `${title} summary`, epochId: `${id}-epoch`, sourceIds: [], updatedAt: 10,
  };
}

function fixture(): { document: MemoryDocument; source: TaskState } {
  const document = createEmptyMemoryDocument("entity-b3b2", 10);
  const source = task("source", "CSV export");
  source.sourceIds = ["raw-source"];
  document.narrative.tasks.push(source);
  document.units.push({
    id: "raw-source", entityId: document.entityId, application: "coding", scope: "task", scopeId: source.id,
    taskId: source.id, content: "240 sample rows passed", tokenCount: 4, contentHash: hashContent("240 sample rows passed"),
    level: "raw", sourceIds: ["observation-1"], confidence: 1, status: "active", createdAt: 10, updatedAt: 10,
  });
  return { document, source };
}

function event(id: string, taskId: string, sourceId: string, summary: string, publishedAt: number): NarrativeEvent {
  return {
    id, taskId, kind: "progressed", summary, reportedAt: publishedAt, publishedAt,
    timezone: "UTC", anchors: [], sourceIds: [sourceId], confidence: 1, status: "active",
  };
}

test("B3-B2 creates an atomic linked Task and reads only its authorized source projection", async () => {
  const { document, source } = fixture();
  const engine = new MemoryEngine(store(document), { createId: (() => {
    let n = 0;
    return () => `generated-${++n}`;
  })(), now: () => 20 });

  const created = engine.createLinkedTask(document, {
    sourceTaskId: source.id,
    title: "Release readiness summary",
    summary: "Compare evidence without rewriting the export task",
    readScope: ["task", "raw"],
  });
  assert.equal(document.narrative.tasks.length, 2);
  assert.equal(document.narrative.taskRelations.length, 1);
  const beforeSource = structuredClone(source);

  const result = await engine.readTaskRelation(document, {
    relationId: created.relation.id,
    linkedTaskId: created.task.id,
  });
  assert.equal(result.status, "found");
  assert.equal(result.task?.id, source.id);
  assert.deepEqual(result.events, []);
  assert.equal(result.units.map((unit) => unit.id).join(), "raw-source");
  assert.equal(result.refs.some((ref) => ref.kind === "raw"), false);
  assert.equal(result.refs.some((ref) => ref.kind === "unit" && ref.itemId === "raw-source"), true);
  assert.deepEqual(source, beforeSource);
  assert.deepEqual(document.narrative.taskRelations[0]?.readCursor, { sourceStateVersion: 0 });
  validateMemoryDocument(document);
});

test("B3-B2 scopes and boundaries are enforced without mutating the relation", async () => {
  const { document, source } = fixture();
  const engine = new MemoryEngine(store(document), { now: () => 20, createId: () => "linked" });
  const created = engine.createLinkedTask(document, {
    sourceTaskId: source.id,
    title: "Read-only note",
    readScope: ["task"],
  });
  const before = structuredClone(document.narrative.taskRelations[0]);
  const denied = await engine.readTaskRelation(document, {
    relationId: created.relation.id,
    linkedTaskId: "another-task",
  });
  assert.equal(denied.status, "denied");
  const empty = await engine.readTaskRelation(document, {
    relationId: created.relation.id,
    narrativeSpaceId: "plain",
  });
  assert.equal(empty.status, "found");
  assert.deepEqual(empty.units, []);
  assert.deepEqual(document.narrative.taskRelations[0], before);
  assert.equal(getNarrativeState(document, "plain").taskRelations.length, 1);
});

test("B3-B3 appends unseen source Events once and advances the relation cursor atomically", async () => {
  const { document, source } = fixture();
  const engine = new MemoryEngine(store(document), { now: () => 30, createId: (() => {
    let n = 0;
    return () => `sync-${++n}`;
  })() });
  const first = event("source-event-1", source.id, "raw-source", "240 sample rows passed", 11);
  engine.applyPatches(document, [{ op: "upsert_event", event: first }]);
  const created = engine.createLinkedTask(document, {
    sourceTaskId: source.id,
    title: "Release readiness summary",
    readScope: ["task", "event"],
  });
  assert.equal(created.relation.readCursor.eventId, first.id);
  const second = event("source-event-2", source.id, "raw-source", "Large-batch test is still pending", 20);
  engine.applyPatches(document, [{ op: "upsert_event", event: second }]);
  const beforeSourceEvents = structuredClone(document.narrative.events.filter((value) => value.taskId === source.id));

  const sync = await engine.synchronizeTaskRelation(document, {
    relationId: created.relation.id,
    linkedTaskId: created.task.id,
  });
  assert.equal(sync.status, "synchronized");
  assert.deepEqual(sync.appendedEvents.map((value) => value.relationOrigin?.eventId), [second.id]);
  assert.ok(sync.appendedEvents.every((value) => value.taskId === created.task.id));
  assert.deepEqual(document.narrative.events.filter((value) => value.taskId === source.id), beforeSourceEvents);
  assert.equal(document.narrative.taskRelations[0]?.readCursor.eventId, second.id);

  const beforeRepeatState = document.narrative.version;
  const beforeRepeatRelation = structuredClone(document.narrative.taskRelations[0]);
  const repeated = await engine.synchronizeTaskRelation(document, {
    relationId: created.relation.id,
    linkedTaskId: created.task.id,
  });
  assert.equal(repeated.status, "empty");
  assert.deepEqual(repeated.appendedEvents, []);
  assert.equal(document.narrative.version, beforeRepeatState);
  assert.deepEqual(document.narrative.taskRelations[0], beforeRepeatRelation);
  assert.equal(document.narrative.events.filter((value) =>
    value.taskId === created.task.id && value.relationOrigin?.relationId === created.relation.id,
  ).length, 1);
  validateMemoryDocument(document);
});

test("synchronizing source lifecycle retains evidence without changing linked historical status", async () => {
  const { document, source } = fixture();
  let n = 0;
  const engine = new MemoryEngine(store(document), { now: () => 20, createId: () => `lifecycle-sync-${++n}` });
  const created = engine.createLinkedTask(document, {
    sourceTaskId: source.id, title: "Release readiness judgment", readScope: ["task", "event"],
  });
  const lifecycle = (id: string, taskId: string, kind: NarrativeEvent["kind"], at: number): NarrativeEvent => ({
    ...event(id, taskId, "raw-source", id, at), kind,
    occurredAt: { start: at, end: at + 1, precision: "minute", timezone: "UTC", confidence: 1 },
  });
  engine.applyPatches(document, [
    { op: "upsert_event", event: lifecycle("linked-opened", created.task.id, "task_opened", 20) },
    { op: "upsert_event", event: lifecycle("source-paused", source.id, "task_suspended", 21) },
    { op: "upsert_event", event: lifecycle("source-resumed", source.id, "task_resumed", 22) },
    { op: "upsert_event", event: lifecycle("source-completed", source.id, "task_completed", 23) },
  ]);
  const sourceBefore = structuredClone(source);
  const sync = await engine.synchronizeTaskRelation(document, { relationId: created.relation.id, linkedTaskId: created.task.id });
  assert.equal(sync.status, "synchronized");
  assert.equal(sync.appendedEvents.length, 3);
  for (const [at, sourceStatus] of [[21, "paused"], [22, "active"], [23, "completed"]] as const) {
    const statuses = findTasksAt(document, at);
    assert.equal(statuses.find((value) => value.task.id === source.id)?.status, sourceStatus);
    const linked = statuses.find((value) => value.task.id === created.task.id);
    assert.equal(linked?.status, "active");
    assert.equal(linked?.event.id, "linked-opened");
    assert.ok(findUnfinishedTasksAt(document, at).some((value) => value.task.id === created.task.id));
  }
  assert.deepEqual(source, sourceBefore);
  assert.equal(document.narrative.taskRelations[0]?.readCursor.eventId, "source-completed");
  const viewRequest = {
    context: makeContext({ entityId: document.entityId, taskId: created.task.id, now: 30 }),
    queries: [], visibleSourceIds: [],
  };
  const view = engine.buildView(document, viewRequest);
  const imported = sync.appendedEvents.find((value) => value.relationOrigin?.eventId === "source-completed")!;
  const storyRef = view.memoryRead?.selected.find((entry) => entry.ref.id === imported.id)?.ref;
  const reviewFrame = new PromptComposer().buildMemoryReviewFrames({
    intent: "timeline_review", scope: { kind: "cross_task", taskIds: [created.task.id] },
    result: { kind: "event_occurrences", occurrences: [{ task: created.task, event: imported }] }, evidence: [],
  })[0];
  assert.ok(storyRef);
  assert.deepEqual(reviewFrame?.readRefs?.find((ref) => ref.id === imported.id), storyRef);
  const changedOrigin = structuredClone(document);
  getNarrativeState(changedOrigin, "plain").events.find((value) => value.id === imported.id)!.relationOrigin!.eventId = "different-source-event";
  const changedView = engine.buildView(changedOrigin, viewRequest);
  assert.notEqual(changedView.memoryRead?.selected.find((entry) => entry.ref.id === imported.id)?.ref.contentHash, storyRef.contentHash);
  const beforeRepeat = structuredClone(document);
  const repeat = await engine.synchronizeTaskRelation(document, { relationId: created.relation.id, linkedTaskId: created.task.id });
  assert.equal(repeat.status, "empty");
  assert.deepEqual(document, beforeRepeat);
  validateMemoryDocument(document);
});

test("B3-B3 requires the linked Task identity for an active pull", async () => {
  const { document, source } = fixture();
  const engine = new MemoryEngine(store(document));
  const created = engine.createLinkedTask(document, {
    sourceTaskId: source.id,
    title: "Release readiness summary",
    readScope: ["task", "event"],
  });
  const missingIdentity = await engine.synchronizeTaskRelation(document, {
    relationId: created.relation.id,
  } as never);
  assert.equal(missingIdentity.status, "denied");
  assert.match(missingIdentity.reason ?? "", /linked Task identity is required/u);

  const result = await engine.synchronizeTaskRelation(document, {
    relationId: created.relation.id,
    linkedTaskId: "",
  });
  assert.equal(result.status, "denied");
  assert.match(result.reason ?? "", /linked Task identity is required/u);
  assert.deepEqual(document.narrative.events, []);
  assert.equal(document.narrative.taskRelations[0]?.readCursor.eventId, undefined);
});

test("B3-B3 refuses to guess a historical baseline when a legacy cursor has no event anchor", async () => {
  const { document, source } = fixture();
  const engine = new MemoryEngine(store(document));
  const existing = event("legacy-baseline-event", source.id, "raw-source", "Existing history", 11);
  engine.applyPatches(document, [{ op: "upsert_event", event: existing }]);
  const created = engine.createLinkedTask(document, {
    sourceTaskId: source.id,
    title: "Linked summary",
    readScope: ["task", "event"],
  });
  const relation = document.narrative.taskRelations[0]!;
  relation.readCursor = { sourceStateVersion: relation.readCursor.sourceStateVersion };
  const before = structuredClone(document);
  const result = await engine.synchronizeTaskRelation(document, {
    relationId: created.relation.id,
    linkedTaskId: created.task.id,
  });
  assert.equal(result.status, "unavailable");
  assert.match(result.reason ?? "", /no event anchor/u);
  assert.deepEqual(document, before);
});

test("B3-B3 refuses an Event ID collision without changing source, linked history, or cursor", async () => {
  const { document, source } = fixture();
  const generated = ["linked-collision", "linked-epoch", "relation-collision", "source-event-collision"];
  const engine = new MemoryEngine(store(document), { now: () => 30, createId: () => generated.shift() ?? "unexpected" });
  const sourceEvent = event("source-event-collision", source.id, "raw-source", "Source progress", 11);
  const created = engine.createLinkedTask(document, { sourceTaskId: source.id, title: "Linked summary", readScope: ["task", "event"] });
  engine.applyPatches(document, [{ op: "upsert_event", event: sourceEvent }]);
  const before = structuredClone(document);
  await assert.rejects(engine.synchronizeTaskRelation(document, {
    relationId: created.relation.id,
    linkedTaskId: created.task.id,
  }), /cannot overwrite/u);
  assert.deepEqual(document, before);
});

test("B3-B3 never lets a linked Task authorize or append to its source", async () => {
  const { document, source } = fixture();
  const engine = new MemoryEngine(store(document), { now: () => 40, createId: (() => {
    let n = 0;
    return () => `append-${++n}`;
  })() });
  const created = engine.createLinkedTask(document, {
    sourceTaskId: source.id,
    title: "Release readiness summary",
    readScope: ["task", "event"],
  });
  const original = event("source-original", source.id, "raw-source", "Original source history", 12);
  engine.applyPatches(document, [{ op: "upsert_event", event: original }]);
  const before = structuredClone(document);
  assert.throws(() => engine.authorizeTaskRelationSourceAppend(document, {
    relationId: created.relation.id,
    linkedTaskId: created.task.id,
  }), /cannot authorize writes/u);
  assert.throws(() => engine.appendTaskRelationProgressToSource(document, {
    relationId: created.relation.id,
    linkedTaskId: created.task.id,
    summary: "Rollback test gap identified",
    sourceIds: ["not-used"],
  }), /cannot append progress/u);
  assert.deepEqual(document, before);
  validateMemoryDocument(document);
});
