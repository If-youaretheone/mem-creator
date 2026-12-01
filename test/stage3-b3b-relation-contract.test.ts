import assert from "node:assert/strict";
import test from "node:test";

import { InvalidMemoryOperationError } from "../src/core/errors.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { createNarrativeSpace, getNarrativeState } from "../src/core/narrative-spaces.js";
import type { TaskRelationRecord, TaskState } from "../src/core/types.js";
import {
  createEmptyMemoryDocument,
  validateMemoryDocument,
} from "../src/storage/schema.js";

function makeStore(document: ReturnType<typeof createEmptyMemoryDocument>) {
  return {
    async load() { return document; },
    async save() {},
    async update<T>(_entityId: string, mutate: (value: typeof document) => T | Promise<T>) {
      return mutate(document);
    },
    async delete() {},
  };
}

function makeTask(id: string, title = id): TaskState {
  return {
    id,
    application: "coding",
    title,
    status: "active",
    narrativeRole: "mainline",
    summary: `${title} summary`,
    epochId: `${id}-epoch`,
    sourceIds: ["legacy-source"],
    updatedAt: 10,
  };
}

function makeRelation(
  entityId: string,
  spaceId: string,
  protocolId: string,
  linkedTaskId = "review",
  sourceTaskId = "source",
): TaskRelationRecord {
  return {
    id: "relation-1",
    linkedTaskId,
    sourceTaskId,
    relationKind: "comparison",
    entityId,
    spaceId,
    protocolId,
    readScope: {
      kinds: ["task", "segment", "checkpoint", "event", "item"],
    },
    readCursor: {
      sourceStateVersion: 0,
    },
    permissions: {
      read: true,
      appendToLinked: true,
      appendToSource: false,
    },
    status: "active",
    createdAt: 10,
    updatedAt: 10,
  };
}

function relationDocument() {
  const document = createEmptyMemoryDocument("entity-b3b", 10);
  document.narrative.tasks.push(makeTask("review", "Review task"), makeTask("source", "Source task"));
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: 10,
  }));
  const ddp = getNarrativeState(document, "ddp");
  ddp.tasks.push(makeTask("ddp-review", "DDP review"), makeTask("ddp-source", "DDP source"));
  return document;
}

test("B3-B1 persists a same-space relation and repeated IDs are idempotent", () => {
  const document = relationDocument();
  const engine = new MemoryEngine(makeStore(document), { now: () => 20 });
  const relation = makeRelation(document.entityId, "plain", "plain");

  engine.applyPatches(document, [{ op: "upsert_task_relation", spaceId: "plain", relation }]);
  engine.applyPatches(document, [{
    op: "upsert_task_relation",
    spaceId: "plain",
    relation: { ...relation, updatedAt: 21 },
  }]);

  assert.equal(document.narrative.taskRelations.length, 1);
  assert.equal(document.narrative.taskRelations[0]?.updatedAt, 21);
  assert.deepEqual(document.narrative.taskRelations[0]?.readCursor, { sourceStateVersion: 0 });
  validateMemoryDocument(document);
});

test("B3-B1 keeps source and linked Task contents untouched", () => {
  const document = relationDocument();
  const engine = new MemoryEngine(makeStore(document));
  const before = structuredClone(document.narrative.tasks);

  engine.applyPatches(document, [{
    op: "upsert_task_relation",
    spaceId: "plain",
    relation: makeRelation(document.entityId, "plain", "plain"),
  }]);

  assert.deepEqual(document.narrative.tasks, before);
  assert.equal(document.narrative.taskRelations[0]?.permissions.appendToSource, false);
  assert.deepEqual(document.narrative.taskRelations[0]?.readScope.kinds, [
    "task", "segment", "checkpoint", "event", "item",
  ]);
});

test("B3-B1 rejects missing, self-referential, entity, space, protocol, and cross-space relations", () => {
  const document = relationDocument();
  const engine = new MemoryEngine(makeStore(document));
  const apply = (relation: TaskRelationRecord, spaceId = "plain") =>
    engine.applyPatches(document, [{ op: "upsert_task_relation", spaceId, relation }]);

  assert.throws(() => apply(makeRelation(document.entityId, "plain", "plain", "missing")), InvalidMemoryOperationError);
  assert.throws(() => apply(makeRelation(document.entityId, "plain", "plain", "source", "source")), InvalidMemoryOperationError);
  assert.throws(() => apply(makeRelation("other-entity", "plain", "plain")), InvalidMemoryOperationError);
  assert.throws(() => apply(makeRelation(document.entityId, "ddp", "ddp")), InvalidMemoryOperationError);
  assert.throws(() => apply(makeRelation(document.entityId, "plain", "ddp")), InvalidMemoryOperationError);
  assert.throws(() => apply(makeRelation(document.entityId, "ddp", "ddp", "review", "source"), "ddp"), InvalidMemoryOperationError);
});

test("B3-B1 rejects source writes unconditionally in the single-agent contract", () => {
  const document = relationDocument();
  const engine = new MemoryEngine(makeStore(document));
  assert.throws(() => engine.applyPatches(document, [{
    op: "upsert_task_relation",
    spaceId: "plain",
    relation: {
      ...makeRelation(document.entityId, "plain", "plain"),
      permissions: { read: true, appendToLinked: true, appendToSource: true },
    },
  }]), /append.*source/i);
});

test("B3-B1 schema rejects persisted source-write permission and reverse relation origins", () => {
  const document = relationDocument();
  const relation = makeRelation(document.entityId, "plain", "plain");
  assert.throws(() => validateMemoryDocument({
    ...structuredClone(document),
    narrativeSpaces: document.narrativeSpaces.map((space) => ({
      ...space,
      state: {
        ...space.state,
        taskRelations: [{ ...relation, permissions: { ...relation.permissions, appendToSource: true } }],
      },
    })),
  }), /appendToSource.*false/u);
  const reverseEvent = {
    id: "reverse-event",
    taskId: relation.linkedTaskId,
    kind: "progressed" as const,
    summary: "reverse",
    reportedAt: 20,
    publishedAt: 20,
    timezone: "UTC",
    anchors: [],
    sourceIds: ["legacy-source"],
    relationOrigin: {
      relationId: relation.id,
      taskId: relation.linkedTaskId,
      direction: "linked_to_source" as "source_to_linked",
    },
    confidence: 1,
    status: "active" as const,
  };
  assert.throws(() => validateMemoryDocument({
    ...structuredClone(document),
    narrativeSpaces: document.narrativeSpaces.map((space) => ({
      ...space,
      state: {
        ...space.state,
        taskRelations: [relation],
        events: [reverseEvent],
      },
    })),
  }), /direction/u);
});

test("B3-B1 treats taskRelations as an empty collection for older schema documents", () => {
  const document = createEmptyMemoryDocument("legacy-b3b", 10);
  const state = document.narrativeSpaces[0]!.state as unknown as Record<string, unknown>;
  delete state.taskRelations;

  validateMemoryDocument(document);
  assert.deepEqual(document.narrative.taskRelations, []);
});
