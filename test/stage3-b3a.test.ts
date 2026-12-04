import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import type { TaskState } from "../src/core/types.js";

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

function makeTask(id: string, title: string): TaskState {
  return {
    id,
    application: "coding",
    title,
    status: "active",
    narrativeRole: "mainline",
    summary: `${title} summary`,
    epochId: `${id}-epoch`,
    sourceIds: [],
    updatedAt: 10,
  };
}

test("B3-A discovers only lightweight candidates in the requested protocol space", () => {
  const document = createEmptyMemoryDocument("entity-b3a", 10);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: 10,
  }));
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!.state;
  plain.tasks.push(makeTask("plain-billing", "Billing export"));
  ddp.tasks.push(
    makeTask("ddp-billing", "Billing maturity review"),
    makeTask("ddp-retry", "Background retry review"),
  );
  const session = {
    sessionId: "session-b3a",
    narrativeSpaceId: "ddp",
    currentTaskId: "ddp-billing",
    focus: { currentRole: "mainline" as const },
    turns: [],
  };
  document.sessions.push(session);

  const engine = new MemoryEngine(makeStore(document));
  const result = engine.discoverTaskCandidates(document, {
    entityId: document.entityId,
    narrativeSpaceId: "ddp",
    query: { text: "review", limit: 10 },
  });

  assert.equal(result.status, "found");
  assert.deepEqual(result.candidates.map((candidate) => candidate.taskId), [
    "ddp-billing",
    "ddp-retry",
  ]);
  assert.ok(result.candidates.every((candidate) =>
    candidate.narrativeSpaceId === "ddp" && candidate.protocolId === "ddp",
  ));
  assert.equal("summary" in result.candidates[0]!, false);
  assert.equal("sourceIds" in result.candidates[0]!, false);
  assert.equal(session.currentTaskId, "ddp-billing");

  const plainResult = engine.discoverTaskCandidates(document, {
    entityId: document.entityId,
    narrativeSpaceId: "plain",
    query: { text: "billing", limit: 10 },
  });
  assert.deepEqual(plainResult.candidates.map((candidate) => candidate.taskId), ["plain-billing"]);
});

test("B3-A can narrow candidates by explicit Task IDs without leaving the space", () => {
  const document = createEmptyMemoryDocument("entity-b3a-explicit", 10);
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
  plain.tasks.push(makeTask("task-a", "First project"), makeTask("task-b", "Second project"));
  const engine = new MemoryEngine(makeStore(document));
  const result = engine.discoverTaskCandidates(document, {
    entityId: document.entityId,
    query: { taskIds: ["task-b"] },
  });
  assert.equal(result.status, "found");
  assert.deepEqual(result.candidates.map((candidate) => candidate.taskId), ["task-b"]);
});

test("B3-A denies candidate discovery across entities", () => {
  const document = createEmptyMemoryDocument("entity-b3a-owner", 10);
  const engine = new MemoryEngine(makeStore(document));
  const result = engine.discoverTaskCandidates(document, {
    entityId: "entity-b3a-other",
    query: { text: "anything" },
  });
  assert.equal(result.status, "denied");
  assert.deepEqual(result.candidates, []);
});

test("B3-A exposes empty candidate discovery without mutating the document", () => {
  const document = createEmptyMemoryDocument("entity-b3a-empty", 10);
  const before = JSON.stringify(document);
  const engine = new MemoryEngine(makeStore(document));
  const result = engine.discoverTaskCandidates(document, {
    entityId: document.entityId,
    query: { text: "missing" },
  });
  assert.equal(result.status, "empty");
  assert.deepEqual(result.candidates, []);
  assert.equal(JSON.stringify(document), before);
});

test("B3-B resolves only an exact candidate and keeps weak matches ambiguous", () => {
  const document = createEmptyMemoryDocument("entity-b3b", 10);
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
  plain.tasks.push(
    makeTask("task-billing-240", "Billing CSV export"),
    makeTask("task-billing-360", "Billing CSV export follow-up"),
  );
  const engine = new MemoryEngine(makeStore(document));

  const exact = engine.resolveTaskCandidateReference(document, {
    entityId: document.entityId,
    reference: "Billing CSV export",
    query: { text: "Billing CSV export", limit: 10 },
  });
  assert.equal(exact.status, "resolved");
  assert.equal(exact.taskId, "task-billing-240");
  assert.deepEqual(exact.candidates, []);

  const weak = engine.resolveTaskCandidateReference(document, {
    entityId: document.entityId,
    reference: "Billing CSV",
    query: { text: "Billing CSV", limit: 10 },
  });
  assert.equal(weak.status, "ambiguous");
  assert.deepEqual(weak.candidates.map((candidate) => candidate.id), [
    "task-billing-240",
    "task-billing-360",
  ]);
  assert.equal("summary" in weak.candidates[0]!, false);
  assert.equal("sourceIds" in weak.candidates[0]!, false);

  const missing = engine.resolveTaskCandidateReference(document, {
    entityId: document.entityId,
    reference: "Release checklist",
    query: { text: "Release checklist", limit: 10 },
  });
  assert.equal(missing.status, "not_found");
  assert.deepEqual(missing.candidates, []);
});

test("B3-B candidate resolution preserves space and entity boundaries", () => {
  const document = createEmptyMemoryDocument("entity-b3b-boundary", 10);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: 10,
  }));
  document.narrativeSpaces.find((space) => space.id === "plain")!.state.tasks.push(
    makeTask("plain-task", "Shared release task"),
  );
  document.narrativeSpaces.find((space) => space.id === "ddp")!.state.tasks.push(
    makeTask("ddp-task", "Shared release task"),
  );
  const before = JSON.stringify(document);
  const engine = new MemoryEngine(makeStore(document));

  const ddp = engine.resolveTaskCandidateReference(document, {
    entityId: document.entityId,
    narrativeSpaceId: "ddp",
    reference: "Shared release task",
    query: { text: "Shared release task", limit: 10 },
  });
  assert.equal(ddp.status, "resolved");
  assert.equal(ddp.taskId, "ddp-task");

  const denied = engine.resolveTaskCandidateReference(document, {
    entityId: "other-entity",
    reference: "Shared release task",
    query: { text: "Shared release task", limit: 10 },
  });
  assert.equal(denied.status, "denied");
  assert.deepEqual(denied.candidates, []);
  assert.equal(JSON.stringify(document), before);
});
