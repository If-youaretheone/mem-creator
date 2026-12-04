import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import {
  LocalRetrievalProvider,
  type RetrievalProvider,
} from "../src/core/retrieval-contract.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeUnit } from "./helpers.js";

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

test("B2-C1 retrieves qualified local references within the current space", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: 10,
  }));
  document.units.push(makeUnit({
    id: "plain-unit",
    content: "plain billing note",
    metadata: { narrativeSpaceId: "plain" },
  }));
  document.units.push(makeUnit({
    id: "ddp-unit",
    content: "billing maturity note",
    metadata: { narrativeSpaceId: "ddp" },
  }));
  const engine = new MemoryEngine(makeStore(document));

  const result = await engine.retrieve(document, {
    entityId: document.entityId,
    narrativeSpaceId: "ddp",
    strategy: "keyword",
    query: { text: "maturity" },
  });
  assert.equal(result.status, "found");
  assert.deepEqual(result.units.map((unit) => unit.id), ["ddp-unit"]);
  assert.deepEqual(result.refs[0], {
    entityId: "user-1",
    narrativeSpaceId: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    kind: "unit",
    itemId: "ddp-unit",
  });
});

test("B2-C1 makes empty and unsupported retrieval states explicit", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  const engine = new MemoryEngine(makeStore(document));
  const empty = await engine.retrieve(document, {
    entityId: "user-1",
    query: { text: "missing" },
  });
  assert.equal(empty.status, "empty");
  const unsupported = await engine.retrieve(document, {
    entityId: "user-1",
    strategy: "vector",
    query: { text: "anything" },
  });
  assert.equal(unsupported.status, "unsupported");
});

test("B2-C1 keeps entity access outside the local provider", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  const engine = new MemoryEngine(makeStore(document));
  const result = await engine.retrieve(document, {
    entityId: "other-user",
    query: { text: "anything" },
  });
  assert.equal(result.status, "denied");
  assert.deepEqual(result.units, []);
});

test("B2-C1 allows replacing the provider without changing the engine contract", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  const provider: RetrievalProvider = {
    id: "test-provider",
    supports: () => true,
    async retrieve() {
      return { status: "unavailable", providerId: "test-provider", refs: [], units: [] };
    },
  };
  const engine = new MemoryEngine(makeStore(document), { retrievalProvider: provider });
  const result = await engine.retrieve(document, {
    entityId: "user-1",
    query: { text: "anything" },
  });
  assert.equal(result.status, "unavailable");
  assert.equal(result.providerId, "test-provider");
});

test("legacy search remains available", () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  const unit = makeUnit({ content: "keep legacy search" });
  document.units.push(unit);
  const engine = new MemoryEngine(makeStore(document));
  assert.deepEqual(engine.search(document, { text: "legacy search" }).map((value) => value.id), [unit.id]);
});

test("B2-C2 shares Task-scoped local selection between search and retrieve", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  const taskA = makeUnit({
    id: "raw-task-a",
    level: "raw",
    taskId: "task-a",
    content: "same export evidence",
  });
  const taskB = makeUnit({
    id: "raw-task-b",
    level: "raw",
    taskId: "task-b",
    content: "same export evidence",
  });
  document.units.push(taskA, taskB);
  const engine = new MemoryEngine(makeStore(document));
  const query = { text: "export evidence", includeRaw: true, taskId: "task-a" };
  const legacy = engine.search(document, query).map((unit) => unit.id);
  const result = await engine.retrieve(document, {
    entityId: document.entityId,
    query,
  });
  assert.equal(result.status, "found");
  assert.deepEqual(result.units.map((unit) => unit.id), legacy);
  assert.deepEqual(result.units.map((unit) => unit.id), ["raw-task-a"]);
});

test("B2-C3 applies structured metadata and time filters without keyword coupling", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  document.units.push(
    makeUnit({
      id: "metadata-match",
      content: "same visible phrase",
      metadata: { sourceType: "test", verified: true },
      createdAt: 20,
      updatedAt: 30,
    }),
    makeUnit({
      id: "metadata-mismatch",
      content: "same visible phrase",
      metadata: { sourceType: "production", verified: true },
      createdAt: 20,
      updatedAt: 30,
    }),
    makeUnit({
      id: "outside-time",
      content: "same visible phrase",
      metadata: { sourceType: "test", verified: true },
      createdAt: 2,
      updatedAt: 3,
    }),
  );
  const engine = new MemoryEngine(makeStore(document));
  const result = await engine.retrieve(document, {
    entityId: document.entityId,
    strategy: "metadata",
    query: {
      text: "same visible phrase",
      metadata: { sourceType: "test", verified: true },
      updatedWithin: { start: 25, end: 40, precision: "minute", timezone: "UTC", confidence: 1 },
    },
  });
  assert.equal(result.status, "found");
  assert.deepEqual(result.units.map((unit) => unit.id), ["metadata-match"]);
});

test("B2-C3 expands same-space Task scope but never crosses protocol space", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: 10,
  }));
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!.state;
  ddp.tasks.push(
    {
      id: "ddp-task-a",
      application: "coding",
      title: "DDP task A",
      status: "active",
      narrativeRole: "mainline",
      summary: "DDP task A",
      epochId: "epoch-a",
      sourceIds: [],
      updatedAt: 10,
    },
    {
      id: "ddp-task-b",
      application: "coding",
      title: "DDP task B",
      status: "active",
      narrativeRole: "mainline",
      summary: "DDP task B",
      epochId: "epoch-b",
      sourceIds: [],
      updatedAt: 10,
    },
  );
  document.units.push(
    makeUnit({
      id: "ddp-raw-a",
      level: "raw",
      scope: "task",
      scopeId: "ddp-task-a",
      taskId: "ddp-task-a",
      content: "release checklist evidence",
      metadata: { narrativeSpaceId: "ddp", sourceType: "test" },
    }),
    makeUnit({
      id: "ddp-raw-b",
      level: "raw",
      scope: "task",
      scopeId: "ddp-task-b",
      taskId: "ddp-task-b",
      content: "release checklist evidence",
      metadata: { narrativeSpaceId: "ddp", sourceType: "test" },
    }),
    makeUnit({
      id: "plain-raw-c",
      level: "raw",
      scope: "task",
      scopeId: "plain-task-c",
      taskId: "plain-task-c",
      content: "release checklist evidence",
      metadata: { narrativeSpaceId: "plain", sourceType: "test" },
    }),
  );
  const engine = new MemoryEngine(makeStore(document));
  const query = {
    text: "release checklist",
    includeRaw: true,
    metadata: { sourceType: "test" },
  };
  const sameSpace = await engine.retrieve(document, {
    entityId: document.entityId,
    narrativeSpaceId: "ddp",
    taskScope: "same_space_tasks",
    query,
  });
  assert.equal(sameSpace.status, "found");
  assert.deepEqual(sameSpace.units.map((unit) => unit.id), ["ddp-raw-a", "ddp-raw-b"]);
  assert.ok(sameSpace.refs.every((ref) => ref.narrativeSpaceId === "ddp"));

  const explicitTask = await engine.retrieve(document, {
    entityId: document.entityId,
    narrativeSpaceId: "ddp",
    taskScope: "explicit_tasks",
    query: { ...query, taskIds: ["ddp-task-b"] },
  });
  assert.equal(explicitTask.status, "found");
  assert.deepEqual(explicitTask.units.map((unit) => unit.id), ["ddp-raw-b"]);
});

test("B2-C3 rejects a same-id Raw from another narrative space", async () => {
  const document = createEmptyMemoryDocument("user-1", 10);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: 10,
  }));
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!.state;
  plain.tasks.push({
    id: "shared-task-id",
    application: "coding",
    title: "Plain task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Plain task",
    epochId: "plain-epoch",
    sourceIds: [],
    updatedAt: 10,
  });
  ddp.tasks.push({
    id: "shared-task-id",
    application: "coding",
    title: "DDP task",
    status: "active",
    narrativeRole: "mainline",
    summary: "DDP task",
    epochId: "ddp-epoch",
    sourceIds: [],
    updatedAt: 10,
  });
  document.units.push(
    makeUnit({
      id: "plain-shared-raw",
      level: "raw",
      taskId: "shared-task-id",
      content: "same task id evidence",
      metadata: { narrativeSpaceId: "plain" },
    }),
    makeUnit({
      id: "ddp-shared-raw",
      level: "raw",
      taskId: "shared-task-id",
      content: "same task id evidence",
      metadata: { narrativeSpaceId: "ddp" },
    }),
  );
  const engine = new MemoryEngine(makeStore(document));
  const result = await engine.retrieve(document, {
    entityId: document.entityId,
    narrativeSpaceId: "ddp",
    taskScope: "current_task",
    query: { text: "same task id evidence", includeRaw: true, taskId: "shared-task-id" },
  });
  assert.equal(result.status, "found");
  assert.deepEqual(result.units.map((unit) => unit.id), ["ddp-shared-raw"]);
});
