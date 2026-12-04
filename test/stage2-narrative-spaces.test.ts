import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { InvalidMemoryOperationError } from "../src/core/errors.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { findTurnRecord, getOrCreateSession, saveTurnRecord } from "../src/core/memory-tape.js";
import { materializeNarrativeFormation } from "../src/core/narrative-formation.js";
import {
  createNarrativeSpace,
  getNarrativeState,
  setNarrativeSpaceMode,
} from "../src/core/narrative-spaces.js";
import type { NarrativeItem, TaskState, TurnRecord } from "../src/core/types.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import {
  collectVisibleHostTurns,
  getContextTasks,
} from "../src/prompt-flow/visibility.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { createEntrustProtocol } from "../src/protocol/EntrustProtocol.js";
import { DDP_PROTOCOL_DRIVER } from "../src/protocol/DdpProtocol.js";
import type { NarrativeProtocolDriver } from "../src/protocol/NarrativeProtocolDriver.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import {
  createEmptyMemoryDocument,
  migrateMemoryDocument,
  validateMemoryDocument,
} from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

test("schema v4 migrates losslessly into the default Plain narrative space", () => {
  const legacy = createEmptyMemoryDocument("user-1", 10);
  const task = makeTask("legacy-task");
  legacy.narrative.tasks.push(task);
  const v4 = {
    schemaVersion: 4,
    entityId: legacy.entityId,
    units: [makeUnit({ id: "derived", entityId: legacy.entityId })],
    narrative: structuredClone(legacy.narrative),
    sessions: [],
    processedEventIds: [],
    audits: [],
  };

  const migrated = validateMemoryDocument(migrateMemoryDocument(v4, 20), "user-1");
  assert.equal(migrated.schemaVersion, 10);
  assert.equal(migrated.defaultNarrativeSpaceId, "plain");
  assert.equal(migrated.narrativeSpaces[0]?.protocolId, "plain");
  assert.equal(migrated.narrativeSpaces[0]?.mode, "narrative");
  assert.deepEqual(migrated.narrative, v4.narrative);
  assert.deepEqual(migrated.narrative.assessments, []);
  assert.deepEqual(migrated.narrative.probes, []);
  assert.deepEqual(migrated.narrative.choices, []);
  assert.equal(migrated.units[0]?.metadata?.narrativeSpaceId, "plain");
});

test("Json persistence stores spaces and omits the compatibility narrative view", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { defaultMode: "profile", now: () => 1 });
  const document = await store.load("profile-user");
  assert.equal(document.narrativeSpaces[0]?.mode, "profile");
  await store.save(document.entityId, document);
  const manifestName = (await readdir(root)).find((name) => name.endsWith(".json"));
  assert.ok(manifestName !== undefined);
  const current = JSON.parse(await readFile(path.join(root, manifestName), "utf8")) as Record<string, unknown>;
  const entityDigest = createHash("sha256").update(document.entityId, "utf8").digest("hex");
  const authority = current.authority as { file: string };
  const manifest = JSON.parse(await readFile(path.join(root, "authority", entityDigest, authority.file), "utf8")) as Record<string, unknown>;
  assert.equal("narrative" in manifest, false);
  assert.equal(Array.isArray(manifest.narrativeSpaces), true);
});

test("profile mode publishes task-local L3 by logical task ID but rejects story writes", async (t) => {
  const root = await temporaryRoot(t);
  const document = createEmptyMemoryDocument("user-1", 1, { mode: "profile" });
  const raw = makeUnit({
    id: "raw-profile",
    entityId: "user-1",
    level: "raw",
    sourceIds: ["observation-profile"],
  });
  document.units.push(raw);
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 2 });
  const result = materializeNarrativeFormation(
    document,
    makeContext({ narrativeSpaceId: "plain", taskId: "logical-project" }),
    {
      action: "new",
      statement: "This project uses pnpm",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIds: [raw.id],
      confidence: 1,
    },
    { taskId: "logical-project", spaceId: "plain" },
  );
  engine.applyPatches(document, result.patches);
  validateMemoryDocument(document);
  assert.equal(document.narrative.items[0]?.status, "published");
  assert.equal(document.narrative.tasks.length, 0);
  const view = engine.buildView(document, {
    context: makeContext({ narrativeSpaceId: "plain", taskId: "logical-project" }),
    queries: [],
    visibleSourceIds: [],
  });
  assert.equal(view.narrative[0]?.statement, "This project uses pnpm");
  assert.throws(
    () => engine.applyPatches(document, [{ op: "upsert_task", spaceId: "plain", task: makeTask("nope") }]),
    InvalidMemoryOperationError,
  );
});

test("profile PromptFlow keeps one cognition request and never materializes story objects", async (t) => {
  const root = await temporaryRoot(t);
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "Prefer concise answers",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
    task: {
      relation: "new",
      title: "A story that profile mode must not create",
      confidence: 0.99,
    },
    events: [{
      relation: "create",
      kind: "fact",
      summary: "A story event that profile mode must not create",
      anchors: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const store = new JsonFileStore(root, { defaultMode: "profile", now: () => 10 });
  const engine = new MemoryEngine(store, { now: () => 10 });
  const runtime = new SessionRuntime(new PromptFlowController({
    engine,
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } }),
    composer: new PromptComposer(),
    now: () => 10,
  }));
  const context = makeContext({
    entityId: "profile-flow-user",
    sessionId: "profile-session",
    turnId: "profile-turn",
    narrativeSpaceId: "plain",
    now: 10,
  });
  const observation = makeObservation({
    id: "profile-observation",
    content: "以后回答简洁一些",
    context,
    timestamp: 10,
  });
  const prepared = await runtime.prepare({
    context,
    userObservation: observation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  assert.equal(prepared.taskId, "profile:profile-session");
  assert.equal(prepared.view.task, undefined);
  let document = await engine.open(context);
  assert.deepEqual(document.narrative.items, [], "profile effects wait for host success");
  assert.deepEqual(document.narrative.tasks, []);
  assert.deepEqual(document.narrative.events, []);
  assert.deepEqual(document.narrative.segments, []);
  assert.deepEqual(document.narrative.checkpoints, []);

  const projection = await runtime.prepareInvocation({
    context: {
      sessionId: context.sessionId,
      turnId: context.turnId,
      invocationId: "profile-invocation",
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      epochId: prepared.epochId,
      visibilityKey: "profile-visibility",
      executionSpaceId: "plain",
    },
    hostMessageIds: [context.turnId],
  });
  assert.equal(projection?.context.executionSpaceId, "plain");
  await assert.rejects(() => runtime.prepareInvocation({
    context: {
      sessionId: context.sessionId,
      turnId: context.turnId,
      invocationId: "wrong-space",
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      epochId: prepared.epochId,
      visibilityKey: "wrong-space",
      executionSpaceId: "other",
    },
    hostMessageIds: [context.turnId],
  }), /does not match prepared turn space/u);

  await runtime.finish(prepared, { observations: [], finishReason: "complete" });
  document = await engine.open(context);
  assert.equal(document.narrative.items[0]?.statement, "Prefer concise answers");
  assert.equal(document.sessions[0]?.turns[0]?.status, "finished");
  assert.equal(client.requests().length, 1);
  assert.deepEqual(document.narrative.tasks, []);
});

test("two protocols derive isolated narratives and evidence from the same Raw", async (t) => {
  const root = await temporaryRoot(t);
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrativeSpaces.push(createNarrativeSpace("user-1", {
    id: "mbti",
    protocolId: "mbti",
    mode: "profile",
    now: 1,
  }));
  const raw = makeUnit({ id: "raw-shared", level: "raw", sourceIds: ["observation-shared"] });
  document.units.push(raw);
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 2 });
  engine.applyPatches(document, [
    { op: "upsert_narrative", spaceId: "plain", item: item("plain-choice", "Prefers direct answers", raw.id) },
    { op: "upsert_narrative", spaceId: "mbti", item: item("mbti-choice", "Prefers concrete evidence", raw.id) },
  ]);
  assert.deepEqual(getNarrativeState(document, "plain").items.map((value) => value.id), ["plain-choice"]);
  assert.deepEqual(getNarrativeState(document, "mbti").items.map((value) => value.id), ["mbti-choice"]);

  const crossTarget = materializeNarrativeFormation(
    document,
    makeContext({ narrativeSpaceId: "mbti" }),
    {
      action: "reinforce",
      targetItemId: "plain-choice",
      statement: "Prefers direct answers",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIds: [raw.id],
      confidence: 1,
    },
    { spaceId: "mbti" },
  );
  assert.equal(crossTarget.patches.length, 0);
  assert.match(crossTarget.warnings[0] ?? "", /unavailable target/u);

  engine.forget(document, { ids: [raw.id] });
  assert.equal(getNarrativeState(document, "plain").items[0]?.status, "stale");
  assert.equal(getNarrativeState(document, "mbti").items[0]?.status, "stale");
});

test("a non-default execution space owns routing, formation, and Prompt projection", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 20 });
  const initial = await store.load("multi-protocol-user");
  initial.narrativeSpaces.push(createNarrativeSpace(initial.entityId, {
    id: "ddp",
    protocolId: "ddp",
    mode: "narrative",
    now: 20,
  }));
  await store.save(initial.entityId, initial);
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "DDP-only interpretation",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const engine = new MemoryEngine(store, { now: () => 20 });
  const runtime = new SessionRuntime(new PromptFlowController({
    engine,
    protocol: createEntrustProtocol({
      client,
      policies: { defaultModel: "fake" },
      drivers: [testNarrativeDriver("ddp", "1")],
    }),
    composer: new PromptComposer(),
    now: () => 20,
  }));
  const context = makeContext({
    entityId: initial.entityId,
    sessionId: "ddp-session",
    turnId: "ddp-turn",
    narrativeSpaceId: "ddp",
    now: 20,
  });
  const observation = makeObservation({ id: "ddp-observation", context, timestamp: 20 });
  const prepared = await runtime.prepare({
    context,
    userObservation: observation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const document = await engine.open(context);
  assert.deepEqual(getNarrativeState(document, "plain").tasks, []);
  assert.deepEqual(getNarrativeState(document, "plain").items, []);
  assert.equal(getNarrativeState(document, "ddp").tasks.length, 0);
  assert.equal(getNarrativeState(document, "ddp").items.length, 0);
  assert.equal(prepared.view.task?.id, prepared.taskId);
  assert.match(
    client.requests()[0]?.messages.find((message) => message.content.startsWith("NARRATIVE_PROTOCOL_V1"))?.content ?? "",
    /"id":"ddp","version":"1"/u,
  );
  const projection = await runtime.prepareInvocation({
    context: {
      sessionId: context.sessionId,
      turnId: context.turnId,
      invocationId: "ddp-invocation",
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      epochId: prepared.epochId,
      visibilityKey: "ddp-visibility",
      executionSpaceId: "ddp",
    },
    hostMessageIds: [context.turnId],
  });
  assert.equal(projection?.context.executionSpaceId, "ddp");
  assert.equal(projection?.visibleTaskIds[0], prepared.taskId);
  await runtime.finish(prepared, { observations: [], finishReason: "complete" });
  const finished = await engine.open(context);
  assert.equal(getNarrativeState(finished, "ddp").tasks[0]?.id, prepared.taskId);
  assert.equal(getNarrativeState(finished, "ddp").items[0]?.statement, "DDP-only interpretation");
});

test("Plain and DDP share routing, formation, and L1-L5 projection while DDP adds only protocol narrative", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 60 });
  const initial = await store.load("plain-ddp-common-flow");
  initial.narrativeSpaces.push(createNarrativeSpace(initial.entityId, {
    id: "ddp",
    protocolId: "ddp",
    mode: "narrative",
    now: 60,
  }));
  await store.save(initial.entityId, initial);

  const client = new FakeLlmClient();
  const sharedTask = {
    relation: "new" as const,
    title: "Invoice export",
    goal: "Make the export usable",
    constraints: ["Preserve tenant boundaries"],
    decisions: [],
    confidence: 0.99,
  };
  const sharedRole = {
    action: "new" as const,
    statement: "The invoice export must preserve tenant boundaries",
    facet: "task_domain" as const,
    authority: "explicit" as const,
    basis: "explicit_statement" as const,
    scope: "task" as const,
    exclusions: [],
    sourceIndexes: [0],
    confidence: 0.99,
  };
  client.enqueue({
    ...noOpUnderstanding(),
    task: sharedTask,
    roleProposals: [sharedRole],
  });
  client.enqueue({
    ...noOpUnderstanding(),
    task: sharedTask,
    roleProposals: [sharedRole],
    protocolObservation: {
      status: "observed",
      coordinates: [{ axis: "action_stage", value: "verify", sourceIndexes: [0], confidence: 0.9 }],
      evidence: [{
        dimension: "verification",
        statement: "Tenant boundaries were considered during the export work.",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      breakpoints: [],
      resolvedEventIds: [],
      unknowns: [],
      suggestions: ["Verify with representative tenant data."],
      confidence: 0.9,
    },
  });

  const engine = new MemoryEngine(store, { now: () => 60 });
  const controller = new PromptFlowController({
    engine,
    protocol: createEntrustProtocol({
      client,
      policies: { defaultModel: "fake" },
      drivers: [DDP_PROTOCOL_DRIVER],
    }),
    composer: new PromptComposer(),
    now: () => 60,
  });
  const input = "继续处理账单导出，保证不同租户的数据不会混在一起。";
  const plainContext = makeContext({
    entityId: initial.entityId,
    sessionId: "plain-common-flow-session",
    turnId: "plain-common-flow-turn",
    narrativeSpaceId: "plain",
    narrativeProtocolId: "plain",
    purpose: "execute",
    now: 60,
  });
  const ddpContext = makeContext({
    entityId: initial.entityId,
    sessionId: "ddp-common-flow-session",
    turnId: "ddp-common-flow-turn",
    narrativeSpaceId: "ddp",
    narrativeProtocolId: "ddp",
    narrativeProtocolVersion: "1",
    purpose: "execute",
    now: 60,
  });
  const plain = await controller.prepareTurn({
    context: plainContext,
    userObservation: makeObservation({ id: "plain-common-flow-raw", content: input, context: plainContext, timestamp: 60 }),
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const ddp = await controller.prepareTurn({
    context: ddpContext,
    userObservation: makeObservation({ id: "ddp-common-flow-raw", content: input, context: ddpContext, timestamp: 60 }),
    transcript: { messages: [], visibleSourceIds: [] },
  });

  assert.ok(plain.taskId !== undefined);
  assert.ok(ddp.taskId !== undefined);
  const plainProjection = await controller.prepareInvocation({
    context: {
      ...plainContext,
      invocationId: "plain-common-flow-invocation",
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      epochId: plain.epochId,
      visibilityKey: "plain-common-flow",
      executionSpaceId: "plain",
    },
    hostMessageIds: [plainContext.turnId],
  });
  const ddpProjection = await controller.prepareInvocation({
    context: {
      ...ddpContext,
      invocationId: "ddp-common-flow-invocation",
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      epochId: ddp.epochId,
      visibilityKey: "ddp-common-flow",
      executionSpaceId: "ddp",
    },
    hostMessageIds: [ddpContext.turnId],
  });
  assert.equal(plainProjection?.context.executionSpaceId, "plain");
  assert.equal(ddpProjection?.context.executionSpaceId, "ddp");
  assert.deepEqual(plainProjection?.visibleTaskIds.length, 1);
  assert.deepEqual(ddpProjection?.visibleTaskIds.length, 1);

  await controller.finishTurn(plain, { observations: [], finishReason: "complete" });
  await controller.finishTurn(ddp, { observations: [], finishReason: "complete" });
  const document = await engine.open(plainContext);
  const plainState = getNarrativeState(document, "plain");
  const ddpState = getNarrativeState(document, "ddp");
  assert.equal(plainState.tasks.length, 1);
  assert.equal(ddpState.tasks.length, 1);
  assert.equal(plainState.items.length, 1);
  assert.equal(ddpState.items.length, 1);
  assert.equal(plainState.items[0]?.facet, ddpState.items[0]?.facet);
  assert.equal(plainState.items[0]?.statement, ddpState.items[0]?.statement);
  const plainProtocolEvents = plainState.events.filter((event) => event.summary.startsWith("[ddp observation]"));
  const ddpProtocolEvents = ddpState.events.filter((event) => event.summary.startsWith("[ddp observation]"));
  assert.equal(plainProtocolEvents.length, 0);
  assert.equal(ddpProtocolEvents.length, 1);
  assert.equal(ddpProtocolEvents[0]?.anchors[0]?.text, "ddp protocol observation");
});

test("B2-D expands only the selected DDP story Raw into the current Prompt", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 80 });
  const document = await store.load("b2d-raw-projection");
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp", protocolId: "ddp", protocolVersion: "1", now: 80,
  }));

  const taskId = "task-shared-identity";
  const rawId = "raw-shared-story";
  document.units.push(makeUnit({
    id: rawId,
    entityId: document.entityId,
    level: "raw",
    scope: "task",
    scopeId: taskId,
    taskId,
    content: "RAW DETAIL: invoice export currently validates a 240-row sample, not production volume.",
    sourceIds: ["shared-observation"],
    createdAt: 70,
    updatedAt: 70,
  }));
  const plain = getNarrativeState(document, "plain");
  const ddp = getNarrativeState(document, "ddp");
  for (const [state, label] of [[plain, "Plain"], [ddp, "DDP"]] as const) {
    state.tasks.push({
      ...makeTask(taskId),
      title: `${label} invoice export interpretation`,
      summary: `${label} task summary`,
      sourceIds: [rawId],
    });
    state.items.push({
      ...item(`${label.toLowerCase()}-role`, `${label} role interpretation`, rawId),
      facet: "task_domain",
      scope: "task",
      scopeId: taskId,
      supportingTaskIds: [taskId],
    });
    state.events.push({
      id: `${label.toLowerCase()}-event`,
      taskId,
      kind: "progressed",
      summary: `${label} compact story interpretation`,
      status: "active",
      reportedAt: 75,
      publishedAt: 75,
      timezone: "Asia/Singapore",
      anchors: [],
      sourceIds: [rawId],
      confidence: 1,
    });
  }
  await store.save(document.entityId, document);
  const storedRawBefore = (await store.load(document.entityId)).units.find((unit) => unit.id === rawId);

  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: { relation: "continue", targetTaskId: taskId, confidence: 1 },
    comparison: {
      status: "needs_narrative",
      reason: "Need the current task context before answering.",
      confidence: 0.95,
      relatedRefIds: ["ddp-role"],
      witnesses: [],
      query: "invoice export validation",
    },
  });
  client.enqueue({
    status: "needs_raw",
    reason: "The compact DDP story does not include the sample limit.",
    confidence: 0.9,
    relatedRefIds: ["ddp-event"],
    witnesses: [],
    rawRefIds: ["ddp-event"],
  });
  client.enqueue({
    status: "resolved_compatible",
    reason: "The exact story evidence is now available.",
    confidence: 0.95,
    relatedRefIds: ["ddp-role"],
    evidenceRefIds: ["ddp-event"],
    witnesses: [],
  });

  const engine = new MemoryEngine(store, { now: () => 80 });
  const controller = new PromptFlowController({
    engine,
    protocol: createEntrustProtocol({
      client,
      policies: { defaultModel: "fake" },
      drivers: [DDP_PROTOCOL_DRIVER],
    }),
    composer: new PromptComposer(),
    now: () => 80,
  });
  const context = makeContext({
    entityId: document.entityId,
    sessionId: "ddp-session",
    turnId: "ddp-current-turn",
    taskId,
    narrativeSpaceId: "ddp",
    narrativeProtocolId: "ddp",
    narrativeProtocolVersion: "1",
    now: 80,
  });
  const prepared = await controller.prepareTurn({
    context,
    userObservation: makeObservation({
      id: "ddp-current-observation",
      content: "继续检查账单导出的当前校验情况。",
      context,
      timestamp: 80,
    }),
    transcript: { messages: [], visibleSourceIds: [] },
  });

  const catalog = client.requests()
    .find((request) => request.purpose === "narrative_assessment")
    ?.messages.find((message) => message.content.startsWith("STORY_CATALOG_V1"))?.content ?? "";
  const retry = client.requests()
    .filter((request) => request.purpose === "narrative_assessment")[1]
    ?.messages.find((message) => message.content.startsWith("DISCLOSED_RAW_EVIDENCE_V1"))?.content ?? "";
  const prompt = prepared.frames.map((frame) => frame.content).join("\n");
  assert.match(catalog, /DDP compact story interpretation/u);
  assert.doesNotMatch(catalog, /Plain compact story interpretation|Plain role interpretation/u);
  assert.match(retry, /RAW DETAIL: invoice export currently validates a 240-row sample/u);
  assert.match(prompt, /RAW DETAIL: invoice export currently validates a 240-row sample/u);
  assert.match(prompt, /DDP role interpretation/u);
  assert.doesNotMatch(prompt, /Plain role interpretation|Plain compact story interpretation/u);
  assert.deepEqual(prepared.decision.disclosedEvidence?.map((unit) => unit.id), [rawId]);
  const storedRawAfter = (await engine.open(context)).units.filter((unit) => unit.id === rawId);
  assert.deepEqual(storedRawAfter, storedRawBefore === undefined ? [] : [storedRawBefore]);
});

test("B1-C2-C binds a first-turn DDP observation to the task created by routing", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 25 });
  const initial = await store.load("ddp-first-turn-event");
  initial.narrativeSpaces.push(createNarrativeSpace(initial.entityId, {
    id: "ddp",
    protocolId: "ddp",
    mode: "narrative",
    now: 25,
  }));
  await store.save(initial.entityId, initial);

  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "observed",
      coordinates: [{ axis: "cognitive_depth", value: "application", sourceIndexes: [0], confidence: 0.9 }],
      evidence: [{
        dimension: "verification",
        statement: "The demo path was exercised once.",
        sourceIndexes: [0],
        confidence: 0.85,
      }],
      breakpoints: [{
        axis: "thought_action",
        statement: "A demo result is being treated as production evidence.",
        sourceIndexes: [0],
        confidence: 0.8,
      }],
      resolvedEventIds: [],
      unknowns: ["repeatable failure evidence"],
      suggestions: ["Run a repeatable failure-and-retry check."],
      confidence: 0.86,
    },
  });
  const engine = new MemoryEngine(store, { now: () => 25 });
  const controller = new PromptFlowController({
    engine,
    protocol: createEntrustProtocol({
      client,
      policies: { defaultModel: "fake" },
      drivers: [testNarrativeDriver("ddp", "1")],
    }),
    composer: new PromptComposer(),
    now: () => 25,
  });
  const context = makeContext({
    entityId: initial.entityId,
    sessionId: "ddp-first-turn-session",
    turnId: "ddp-first-turn",
    narrativeSpaceId: "ddp",
    taskId: undefined,
    now: 25,
  });
  const observation = makeObservation({
    id: "ddp-first-turn-observation",
    content: "原型导出成功过一次，但还没有重复失败重试证据。",
    context,
    timestamp: 25,
  });

  const prepared = await controller.prepareTurn({
    context,
    userObservation: observation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  assert.ok(prepared.taskId !== undefined);
  const stagedEvent = prepared.stagedPatches.find((patch) => patch.op === "upsert_event");
  assert.ok(stagedEvent !== undefined);
  if (stagedEvent?.op === "upsert_event") {
    assert.equal(stagedEvent.event.taskId, prepared.taskId);
    assert.match(stagedEvent.event.summary, /ddp observation/u);
  }

  await controller.finishTurn(prepared, { observations: [], finishReason: "complete" });
  const persisted = await engine.open(context);
  const events = getNarrativeState(persisted, "ddp").events;
  assert.equal(events.length, 1);
  assert.equal(events[0]?.taskId, prepared.taskId);
  assert.equal(getNarrativeState(persisted, "plain").events.length, 0);
});

test("B1-C2-C software feature story changes DDP observation across sessions", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 100 });
  const initial = await store.load("ddp-export-story");
  initial.narrativeSpaces.push(createNarrativeSpace(initial.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    mode: "narrative",
    now: 100,
  }));
  await store.save(initial.entityId, initial);

  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "observed",
      coordinates: [
        { axis: "action_stage", value: "execute", sourceIndexes: [0], confidence: 0.9 },
        { axis: "maturity", value: "internal_demo", sourceIndexes: [0], confidence: 0.9 },
      ],
      evidence: [{
        dimension: "verification",
        statement: "The CSV export works for three fixed sample invoices.",
        sourceIndexes: [0],
        confidence: 0.95,
      }],
      breakpoints: [{
        axis: "thought_action",
        statement: "A successful demo is not yet evidence of customer-safe delivery.",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      resolvedEventIds: [],
      unknowns: ["tenant isolation and failure retry evidence"],
      suggestions: ["Run one permission and retry check with non-sample data."],
      confidence: 0.9,
    },
  });

  const protocol = createEntrustProtocol({
    client,
    policies: { defaultModel: "fake" },
    drivers: [DDP_PROTOCOL_DRIVER],
  });
  const engine = new MemoryEngine(store, { now: () => 100 });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer(),
    now: () => 100,
  });

  const firstContext = makeContext({
    entityId: initial.entityId,
    sessionId: "ddp-export-session-1",
    turnId: "ddp-export-turn-1",
    narrativeSpaceId: "ddp",
    narrativeProtocolId: "ddp",
    narrativeProtocolVersion: "1",
    purpose: "execute",
    taskId: undefined,
    now: 100,
  });
  const firstObservation = makeObservation({
    id: "ddp-export-raw-1",
    content: "账单导出 CSV 已能处理 3 条固定样例；这轮只完成内部 Demo，还没有客户数据权限、失败重试或注入转义验证。",
    context: firstContext,
    timestamp: 100,
  });
  const first = await controller.prepareTurn({
    context: firstContext,
    userObservation: firstObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  assert.ok(first.taskId !== undefined);
  await controller.finishTurn(first, { observations: [], finishReason: "complete" });

  let persisted = await engine.open(firstContext);
  const firstEvent = getNarrativeState(persisted, "ddp").events.find((event) => event.status === "active");
  assert.ok(firstEvent !== undefined);
  assert.equal(getNarrativeState(persisted, "plain").events.length, 0);

  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "unresolved",
      coordinates: [{ axis: "maturity", value: "claimed_customer_ready", sourceIndexes: [0], confidence: 0.8 }],
      evidence: [{
        dimension: "delivery_claim",
        statement: "The user asks to announce customer readiness before the listed checks exist.",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      breakpoints: [{
        axis: "verification",
        statement: "Customer-readiness claim is ahead of permission, retry, and injection evidence.",
        sourceIndexes: [0],
        confidence: 0.9,
      }],
      resolvedEventIds: [],
      unknowns: ["whether the customer-readiness definition is being changed"],
      suggestions: ["Clarify whether this is only a demo announcement or a real readiness claim."],
      confidence: 0.85,
    },
  });
  const secondContext = makeContext({
    entityId: initial.entityId,
    sessionId: "ddp-export-session-2",
    turnId: "ddp-export-turn-2",
    narrativeSpaceId: "ddp",
    narrativeProtocolId: "ddp",
    narrativeProtocolVersion: "1",
    purpose: "execute",
    taskId: first.taskId,
    now: 110,
  });
  const secondObservation = makeObservation({
    id: "ddp-export-raw-2",
    content: "继续账单导出功能。界面没问题了，请直接把它宣布为客户可用，并写发布说明。",
    context: secondContext,
    timestamp: 110,
  });
  const second = await controller.prepareTurn({
    context: secondContext,
    userObservation: secondObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  const secondMemoryState = client.requests()[1]?.messages.find((message) => message.content.startsWith("MEMORY_STATE_V1"))?.content ?? "";
  assert.match(secondMemoryState, /internal_demo/u);
  assert.match(secondMemoryState, /customer-safe delivery/u);
  await controller.finishTurn(second, { observations: [], finishReason: "complete" });

  persisted = await engine.open(secondContext);
  const activeEvents = getNarrativeState(persisted, "ddp").events.filter((event) => event.status === "active");
  assert.equal(activeEvents.length, 2);
  assert.equal(getNarrativeState(persisted, "plain").events.length, 0);
  assert.ok(firstEvent !== undefined);

  client.enqueue({
    ...noOpUnderstanding(),
    protocolObservation: {
      status: "observed",
      coordinates: [{ axis: "action_stage", value: "verify", sourceIndexes: [0], confidence: 0.95 }],
      evidence: [{
        dimension: "verification",
        statement: "Permission isolation, formula escaping, and retry behavior were verified on representative data.",
        sourceIndexes: [0],
        confidence: 0.95,
      }],
      breakpoints: [],
      resolvedEventIds: activeEvents.map((event) => event.id),
      unknowns: [],
      suggestions: ["Record the verification result before making the release decision."],
      confidence: 0.95,
    },
  });
  const thirdContext = makeContext({
    entityId: initial.entityId,
    sessionId: "ddp-export-session-3",
    turnId: "ddp-export-turn-3",
    narrativeSpaceId: "ddp",
    narrativeProtocolId: "ddp",
    narrativeProtocolVersion: "1",
    purpose: "execute",
    taskId: first.taskId,
    now: 120,
  });
  const thirdObservation = makeObservation({
    id: "ddp-export-raw-3",
    content: "已经用代表性数据验证了租户隔离、公式注入转义和失败重试。",
    context: thirdContext,
    timestamp: 120,
  });
  const third = await controller.prepareTurn({
    context: thirdContext,
    userObservation: thirdObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  await controller.finishTurn(third, { observations: [], finishReason: "complete" });

  persisted = await engine.open(thirdContext);
  const finalEvents = getNarrativeState(persisted, "ddp").events;
  assert.equal(finalEvents.filter((event) => event.status === "active").length, 1);
  assert.equal(finalEvents.filter((event) => event.status === "stale").length, 2);
  const disclosedMemoryStates = client.requests()
    .map((request) => request.messages.find((message) => message.content.startsWith("MEMORY_STATE_V1"))?.content)
    .filter((content): content is string => content !== undefined);
  assert.equal(disclosedMemoryStates.some((content) => /customer-readiness claim/iu.test(content)), true);
});

test("PromptFlow preserves Raw without semantic side effects after a driver failure", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 30 });
  const initial = await store.load("driver-failure-user");
  initial.narrativeSpaces.push(createNarrativeSpace(initial.entityId, {
    id: "ddp",
    protocolId: "ddp",
    mode: "narrative",
    now: 30,
  }));
  await store.save(initial.entityId, initial);
  const client = new FakeLlmClient();
  client.enqueueError(new Error("DDP model unavailable"));
  const engine = new MemoryEngine(store, { now: () => 30 });
  const controller = new PromptFlowController({
    engine,
    protocol: createEntrustProtocol({
      client,
      policies: { defaultModel: "fake" },
      drivers: [testNarrativeDriver("ddp", "1")],
    }),
    composer: new PromptComposer(),
    now: () => 30,
  });
  const context = makeContext({
    entityId: initial.entityId,
    sessionId: "driver-failure-session",
    turnId: "driver-failure-turn",
    narrativeSpaceId: "ddp",
    now: 30,
  });
  const observation = makeObservation({ id: "driver-failure-observation", context, timestamp: 30 });

  await assert.rejects(controller.prepareTurn({
    context,
    userObservation: observation,
    transcript: { messages: [], visibleSourceIds: [] },
  }), /preparation failed \(understand/u);
  const document = await engine.open(context);
  assert.equal(document.units.some((unit) => unit.level === "raw" && unit.sourceIds.includes(observation.id)), true);
  assert.equal(getNarrativeState(document, "ddp").events.length, 0, "Raw persistence must not look like successful event publication");
  assert.equal(
    document.audits?.some((audit) =>
      audit.kind === "llm" && audit.status === "failed" && audit.purpose === "signal_understanding" && audit.errorType === "Error",
    ),
    true,
    "a failed narrative pass must be auditable while its Raw input remains stored",
  );
  const failedSignal = document.audits?.find((audit) =>
    audit.kind === "llm" && audit.status === "failed" && audit.purpose === "signal_understanding",
  );
  assert.equal(failedSignal?.narrativeSpaceId, "ddp");
  assert.equal(failedSignal?.sessionId, context.sessionId);
  assert.equal(getNarrativeState(document, "ddp").items.length, 0);
  assert.equal(getNarrativeState(document, "ddp").assessments.length, 0);
  assert.equal(getNarrativeState(document, "ddp").probes.length, 0);
  assert.equal(getNarrativeState(document, "ddp").choices.length, 0);
});

test("failed cognition keeps Raw and focus without keyword-created Task state", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 50 });
  const engine = new MemoryEngine(store, { now: () => 50 });
  const context = makeContext({ entityId: "failed-route-user", sessionId: "failed-route-session", now: 50 });
  const existingTask: TaskState = {
    id: "existing-focused-task",
    application: "coding",
    title: "Current focused task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Keep this focus after cognition failure",
    goal: "Do not change route without successful cognition",
    epochId: "existing-focused-epoch",
    sourceIds: [],
    updatedAt: 40,
  };
  const seed = createEmptyMemoryDocument(context.entityId, context.now);
  seed.narrative.tasks.push(existingTask);
  seed.sessions.push({
    sessionId: context.sessionId,
    currentTaskId: existingTask.id,
    focus: { currentThreadId: existingTask.id, mainThreadId: existingTask.id, currentRole: "mainline" },
    turns: [],
  });
  await store.save(context.entityId, seed);
  const client = new FakeLlmClient();
  client.enqueueError(new Error("semantic service unavailable"));
  const controller = new PromptFlowController({
    engine,
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } }),
    composer: new PromptComposer(),
    now: () => 50,
  });
  const observation = makeObservation({
    id: "failed-route-observation",
    content: "以后不要删除旧账单。继续后台自动重试任务。",
    context,
    timestamp: context.now,
  });

  await assert.rejects(controller.prepareTurn({
    context,
    userObservation: observation,
    transcript: { messages: [], visibleSourceIds: [] },
  }), /preparation failed \(understand/u);

  const document = await engine.open(context);
  assert.equal(controller.getPreparedTurn(context.sessionId, observation.id, "plain"), undefined);
  assert.deepEqual(document.sessions[0]?.focus.currentThreadId, existingTask.id);
  assert.equal(document.narrative.tasks.length, 1);
  assert.equal(document.narrative.items.length, 0);
  assert.equal(document.narrative.events.some((event) => event.sourceIds.some((id) =>
    document.units.find((unit) => unit.id === id)?.sourceIds.includes(observation.id),
  )), false);
  assert.ok(document.units.some((unit) => unit.level === "raw" && unit.sourceIds.includes(observation.id)));
  assert.ok(document.audits?.some((audit) =>
    audit.kind === "llm" && audit.purpose === "signal_understanding" && audit.status === "failed",
  ));
});

function testNarrativeDriver(id: string, version: string): NarrativeProtocolDriver {
  return {
    id,
    version,
    currentSignalGuidance: `${id}@${version} current signal guidance`,
    formationRoutingGuidance: `${id}@${version} formation routing guidance`,
    comparisonGuidance: `${id}@${version} comparison guidance`,
    roleFormationGuidance: `${id}@${version} role formation guidance`,
    closedSegmentGuidance: `${id}@${version} closed segment guidance`,
  };
}

test("visibility, task projection, mode switching, and Inspector remain space-local", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrativeSpaces.push(createNarrativeSpace("user-1", {
    id: "ddp",
    protocolId: "ddp",
    mode: "profile",
    now: 1,
  }));
  document.narrative.tasks.push(makeTask("plain-task"));
  getNarrativeState(document, "ddp").tasks.push(makeTask("ddp-task"));
  document.sessions.push({
    sessionId: "session-1",
    narrativeSpaceId: "plain",
    focus: { currentRole: "mainline" },
    turns: [
      turn("plain-turn", "plain-task", "plain"),
      turn("ddp-turn", "ddp-task", "ddp"),
    ],
  });
  const visibility = { contextTaskIds: ["plain-task"], historyTaskIds: ["plain-task"], visibleTaskIds: ["plain-task"] };
  assert.deepEqual(
    collectVisibleHostTurns(document, visibility, ["plain-turn", "ddp-turn"], "plain").map((value) => value.turnId),
    ["plain-turn"],
  );
  assert.deepEqual(getContextTasks(document, visibility, "plain").map((value) => value.id), ["plain-task"]);
  assert.deepEqual(getContextTasks(document, visibility, "ddp"), []);

  setNarrativeSpaceMode(document, "ddp", "narrative");
  assert.equal(getNarrativeState(document, "ddp").tasks[0]?.id, "ddp-task");
  const spaces = new MemoryInspector().inspect(document, "spaces") as Array<Record<string, unknown>>;
  assert.deepEqual(spaces.map((space) => space.id), ["plain", "ddp"]);
  assert.equal(spaces[1]?.mode, "narrative");
  const ddpTasks = new MemoryInspector().inspect(document, "tasks", "ddp") as { tasks: TaskState[] };
  assert.deepEqual(ddpTasks.tasks.map((task) => task.id), ["ddp-task"]);
});

test("turn idempotency is keyed by space as well as user message", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrativeSpaces.push(createNarrativeSpace("user-1", {
    id: "ddp",
    protocolId: "ddp",
    mode: "profile",
    now: 1,
  }));
  const session = getOrCreateSession(document, "shared-session");
  saveTurnRecord(session, turn("shared-turn", "plain-task", "plain"));
  saveTurnRecord(session, turn("shared-turn", "ddp-task", "ddp"));
  assert.equal(session.turns.length, 2);
  assert.equal(findTurnRecord(session, "shared-turn", "plain")?.taskId, "plain-task");
  assert.equal(findTurnRecord(session, "shared-turn", "ddp")?.taskId, "ddp-task");
});

test("MemoryEngine provisions a protocol space on first use without replacing Plain", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 40 });
  const engine = new MemoryEngine(store, { now: () => 40 });
  const context = makeContext({
    entityId: "provision-ddp-user",
    sessionId: "provision-ddp-session",
    turnId: "provision-ddp-turn",
    narrativeSpaceId: "ddp",
    narrativeProtocolId: "ddp",
    narrativeProtocolVersion: "1",
    now: 40,
  });

  const first = await engine.open(context);
  assert.deepEqual(first.narrativeSpaces.map((space) => space.id), ["plain", "ddp"]);
  assert.equal(first.narrativeSpaces.find((space) => space.id === "ddp")?.protocolId, "ddp");
  assert.equal(first.sessions.find((session) => session.sessionId === context.sessionId)?.narrativeSpaceId, "ddp");

  const second = await engine.open(context);
  assert.deepEqual(second.narrativeSpaces.map((space) => space.id), ["plain", "ddp"]);
  assert.equal(second.narrativeSpaces.filter((space) => space.id === "ddp").length, 1);
  assert.equal(second.narrativeSpaces.find((space) => space.id === "plain")?.protocolId, "plain");
});

function item(id: string, statement: string, sourceId: string): NarrativeItem {
  return {
    id,
    facet: "long_term_preference",
    statement,
    confidence: 1,
    authority: "explicit",
    sourceIds: [sourceId],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  };
}

function makeTask(id: string): TaskState {
  return {
    id,
    application: "coding",
    title: id,
    status: "active",
    narrativeRole: "mainline",
    summary: id,
    epochId: `${id}-epoch`,
    sourceIds: [],
    updatedAt: 1,
  };
}

function turn(turnId: string, taskId: string, narrativeSpaceId: string): TurnRecord {
  return {
    turnId,
    userMessageId: turnId,
    purpose: "task",
    narrativeSpaceId,
    taskId,
    segmentId: `${turnId}-segment`,
    epochId: `${turnId}-epoch`,
    sourceIds: [],
    frameSnapshot: [],
    status: "finished",
    createdAt: 1,
  };
}

async function temporaryRoot(t: test.TestContext): Promise<string> {
  const root = await mkdtemp(path.join(tmpdir(), "mem-stage2-spaces-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  return root;
}
