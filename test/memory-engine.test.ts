import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getOrCreateSession } from "../src/core/memory-tape.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { expandEvidence } from "../src/core/retrieval.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

test("MemoryEngine records observations transactionally", async (t) => {
  const root = await temporaryRoot(t);
  const engine = new MemoryEngine(new JsonFileStore(root), { maxUnitTokens: 5 });
  const observation = makeObservation({ content: "one two three four five six" });
  const units = await engine.recordObservation(observation);

  assert.ok(units.length > 1);
  const loaded = await engine.open(observation.context);
  assert.equal(loaded.units.length, units.length);
});

test("MemoryEngine opens a light index and expands Raw only for selected sources", async (t) => {
  const root = await temporaryRoot(t);
  const engine = new MemoryEngine(new JsonFileStore(root));
  const context = makeContext();
  const raw = makeUnit({
    id: "raw-selected",
    level: "raw",
    scope: "session",
    scopeId: context.sessionId,
    sessionId: context.sessionId,
    turnId: context.turnId,
    sourceIds: ["observation-selected"],
  });
  const derived = makeUnit({ id: "derived-selected", sourceIds: [raw.id] });
  await engine.update(context.entityId, (document) => document.units.push(raw, derived));

  const index = await engine.openIndex(context);
  assert.deepEqual(index.units.map((unit) => unit.id), [derived.id]);
  const evidence = await engine.expandStoredEvidence(index, [derived.id]);
  assert.deepEqual(evidence.units.map((unit) => unit.id), [raw.id, derived.id]);
  assert.deepEqual(evidence.missingSourceIds, []);
});

test("snapshot and index readers detach shared store results before read normalization", async () => {
  const source = createEmptyMemoryDocument("user-1", 1);
  const session = getOrCreateSession(source, "session-1");
  session.activeSegmentId = "missing-segment";
  const store = {
    async load() { return source; },
    async loadIndex() { return source; },
    async save() {},
    async update<T>(_entityId: string, mutate: (document: typeof source) => T | Promise<T>) { return mutate(source); },
    async delete() {},
  };
  const engine = new MemoryEngine(store);

  const snapshot = await engine.openSnapshot(makeContext({ sessionId: "session-1" }));
  assert.equal(snapshot.sessions[0]?.activeSegmentId, undefined, "normalization applies only to the detached view");
  assert.equal(source.sessions[0]?.activeSegmentId, "missing-segment");
  snapshot.sessions[0]!.focus.currentRole = "aside";
  assert.equal(source.sessions[0]!.focus.currentRole, "mainline");

  const index = await engine.openIndex(makeContext({ sessionId: "session-1" }));
  assert.notEqual(index, source);
  index.sessions[0]!.focus.currentRole = "subtopic";
  assert.equal(source.sessions[0]!.focus.currentRole, "mainline");
});

test("buildView does not repeat raw content already visible in the host transcript", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  const raw = makeUnit({ id: "mu_raw", level: "raw", sourceIds: ["message-visible"] });
  const remembered = makeUnit({ id: "mu_memory", content: "Always use TypeScript", sourceIds: [raw.id] });
  document.units.push(raw, remembered);

  const view = engine.buildView(document, {
    context: makeContext(),
    queries: [{ text: "TypeScript", includeRaw: true }],
    visibleSourceIds: ["message-visible"],
  });
  assert.deepEqual(view.evidence.map((unit) => unit.id), ["mu_memory"]);
  assert.deepEqual(view.memoryRead?.hostVisibleSourceIds, ["message-visible"]);
  assert.equal(view.memoryRead?.selected.some((entry) => entry.ref.id === raw.id), false);
  assert.equal(view.memoryRead?.withheld.some((value) =>
    value.reason === "already_visible" && value.entry.ref.id === raw.id
  ), true);
});

test("buildView projects only owned, unexpired pending narrative probes", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const context = makeContext({
    sessionId: "session-probe",
    taskId: "task-probe",
    actorId: "primary",
    recipientId: "host",
    now: 100,
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrative.tasks.push({
    id: "task-probe",
    application: context.application,
    title: "Probe task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Probe task",
    epochId: "epoch-probe",
    sourceIds: [],
    updatedAt: 90,
  });
  document.narrative.probes.push(
    {
      id: "probe-visible",
      kind: "narrative_ambiguity",
      status: "pending",
      delivery: "after_response",
      sessionId: context.sessionId,
      taskId: context.taskId,
      actorId: context.actorId,
      recipientId: context.recipientId,
      question: "Which earlier option do you mean?",
      candidateRefs: [],
      sourceIds: ["probe-source"],
      confidence: 0.8,
      dedupeKey: "probe-visible",
      createdAt: 90,
      expiresAt: 110,
      deliveredTurnId: "turn-probe",
    },
    {
      id: "probe-other-session",
      kind: "narrative_ambiguity",
      status: "pending",
      delivery: "after_response",
      sessionId: "other-session",
      question: "Do not leak this probe.",
      candidateRefs: [],
      sourceIds: ["probe-source"],
      confidence: 0.8,
      dedupeKey: "probe-other-session",
      createdAt: 90,
      expiresAt: 110,
      deliveredTurnId: "turn-probe",
    },
    {
      id: "probe-expired",
      kind: "narrative_ambiguity",
      status: "pending",
      delivery: "after_response",
      sessionId: context.sessionId,
      question: "Do not show this expired probe.",
      candidateRefs: [],
      sourceIds: ["probe-source"],
      confidence: 0.8,
      dedupeKey: "probe-expired",
      createdAt: 80,
      expiresAt: 100,
      deliveredTurnId: "turn-probe",
    },
  );

  const view = engine.buildView(document, {
    context,
    queries: [],
    visibleSourceIds: [],
  });
  assert.deepEqual(view.probes.map((probe) => probe.id), ["probe-visible"]);
});

test("buildView conservatively rejects a structurally invalid profile selection", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  const role = (id: string, statement: string) => ({
    id,
    facet: "long_term_preference" as const,
    statement,
    confidence: 1,
    authority: "explicit" as const,
    sourceIds: [`${id}-source`],
    supportingTaskIds: [],
    scope: "entity" as const,
    status: "published" as const,
    exclusions: [],
    evidenceStatus: "aligned" as const,
    createdAt: 1,
    updatedAt: 1,
  });
  document.narrative.items.push(
    role("role-candidate", "Compare the tradeoffs before important choices."),
    role("role-outside-candidates", "Leave the final choice to the user."),
  );

  const view = engine.buildView(document, {
    context: makeContext(),
    queries: [],
    visibleSourceIds: [],
    narrativeSelection: {
      status: "resolved",
      candidateItemIds: ["role-candidate"],
      selectedItemIds: ["role-outside-candidates"],
      reason: "Invalid direct caller input",
      confidence: 1,
      catalogCompleteness: "complete",
    },
  });

  assert.deepEqual(view.narrative.map((item) => item.id).sort(), [
    "role-candidate",
    "role-outside-candidates",
  ]);
  assert.equal(view.memoryRead?.completeness.candidateCatalog, "ambiguous");
  const candidateIds = new Set(view.memoryRead?.candidates.map((entry) => entry.ref.id));
  assert.equal(view.memoryRead?.selected.every((entry) => candidateIds.has(entry.ref.id)), true);
});

test("MemoryEngine rejects a cross-entity view", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  assert.throws(
    () => engine.buildView(createEmptyMemoryDocument("user-1", 1), {
      context: makeContext({ entityId: "user-2" }),
      queries: [],
      visibleSourceIds: [],
    }),
    /cross entity boundaries/,
  );
});

test("Raw retrieval uses persisted turn ownership instead of leaking across tasks in one session", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  document.units.push(
    makeUnit({
      id: "raw-a",
      level: "raw",
      scope: "session",
      scopeId: "session-1",
      sessionId: "session-1",
      turnId: "turn-a",
      content: "shared word from task A",
    }),
    makeUnit({
      id: "raw-b",
      level: "raw",
      scope: "session",
      scopeId: "session-1",
      sessionId: "session-1",
      turnId: "turn-b",
      content: "shared word from task B",
    }),
  );
  document.sessions.push({
    sessionId: "session-1",
    focus: { currentRole: "mainline" },
    turns: [
      ownedTurn("turn-a", "task-a"),
      ownedTurn("turn-b", "task-b"),
    ],
  });

  assert.deepEqual(
    engine.search(document, { text: "shared word", includeRaw: true, taskId: "task-a" })
      .map((unit) => unit.id),
    ["raw-a"],
  );
});

test("buildView keeps Task, checkpoint, role, Probe, Raw, and read refs on the explicit Task", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const context = makeContext({ taskId: "task-b", now: 100 });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  const task = (id: string) => ({
    id,
    application: context.application,
    title: id,
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: id,
    epochId: `epoch-${id}`,
    sourceIds: [],
    publishedCheckpointId: `checkpoint-${id}`,
    updatedAt: 10,
  });
  document.narrative.tasks.push(task("task-a"), task("task-b"));
  document.narrative.checkpoints.push(
    checkpointForTask("task-a", "checkpoint-task-a"),
    checkpointForTask("task-b", "checkpoint-task-b"),
  );
  document.sessions.push({
    sessionId: context.sessionId,
    focus: { currentThreadId: "task-a", currentRole: "mainline" },
    turns: [ownedTurn("turn-a", "task-a"), ownedTurn("turn-b", "task-b")],
  });
  document.narrative.items.push(taskRole("role-task-a", "task-a"), taskRole("role-task-b", "task-b"));
  document.narrative.probes.push(
    taskProbe("probe-task-a", "task-a", context.sessionId),
    taskProbe("probe-task-b", "task-b", context.sessionId),
  );
  document.units.push(
    makeUnit({
      id: "raw-task-a",
      level: "raw",
      scope: "session",
      scopeId: context.sessionId,
      sessionId: context.sessionId,
      turnId: "turn-a",
      content: "needle from task A",
    }),
    makeUnit({
      id: "raw-task-b",
      level: "raw",
      scope: "session",
      scopeId: context.sessionId,
      sessionId: context.sessionId,
      turnId: "turn-b",
      content: "needle from task B",
    }),
    makeUnit({
      id: "memory-task-a",
      scope: "task",
      scopeId: "task-a",
      taskId: "task-a",
      content: "needle memory from task A",
    }),
    makeUnit({
      id: "memory-task-b",
      scope: "task",
      scopeId: "task-b",
      taskId: "task-b",
      content: "needle memory from task B",
    }),
  );

  const view = engine.buildView(document, {
    context,
    queries: [{ text: "needle", includeRaw: true, taskId: "task-a" }],
    visibleSourceIds: [],
  });

  assert.equal(view.task?.id, "task-b");
  assert.equal(view.checkpoint?.id, "checkpoint-task-b");
  assert.deepEqual(view.narrative.map((item) => item.id), ["role-task-b"]);
  assert.deepEqual(view.probes.map((probe) => probe.id), ["probe-task-b"]);
  assert.deepEqual(view.evidence.map((unit) => unit.id).sort(), ["memory-task-b", "raw-task-b"]);
  assert.equal(view.memoryRead?.eligible.some((entry) => entry.ref.id === "raw-task-a"), false);
  assert.equal(view.memoryRead?.selected.some((entry) => entry.ref.id === "memory-task-a"), false);
  assert.equal(view.memoryRead?.selected.some((entry) => entry.ref.id === "checkpoint-task-a"), false);
  assert.equal(view.memoryRead?.selected.some((entry) => entry.ref.id === "task-a"), false);
  const selectedRefIds = new Set(view.memoryRead?.selected.map((entry) => entry.ref.id));
  assert.equal(selectedRefIds.has("task-b"), true);
  assert.equal(selectedRefIds.has("checkpoint-task-b"), true);
  assert.equal(selectedRefIds.has("role-task-b"), true);
  assert.equal(selectedRefIds.has("probe-task-b"), true);
  assert.equal(selectedRefIds.has("raw-task-b"), true);
});

test("buildView rejects an explicit inaccessible Task instead of falling back to focus", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const context = makeContext({ taskId: "missing-task" });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrative.tasks.push({
    id: "focused-task",
    application: context.application,
    title: "Focused task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Focused task",
    epochId: "epoch-focused",
    sourceIds: [],
    updatedAt: 1,
  }, {
    id: "private-task",
    application: context.application,
    title: "Private task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Private task",
    epochId: "epoch-private",
    visibility: "session",
    ownerSessionId: "another-session",
    sourceIds: [],
    updatedAt: 1,
  }, {
    id: "other-application-task",
    application: "life",
    title: "Other application task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Other application task",
    epochId: "epoch-other-app",
    sourceIds: [],
    updatedAt: 1,
  }, {
    id: "shared-task",
    application: context.application,
    title: "Shared task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Shared task",
    epochId: "epoch-shared",
    sourceIds: [],
    updatedAt: 1,
  });
  document.sessions.push({
    sessionId: context.sessionId,
    focus: { currentThreadId: "focused-task", currentRole: "mainline" },
    turns: [],
  });

  assert.throws(
    () => engine.buildView(document, { context, queries: [], visibleSourceIds: [] }),
    /references missing task 'missing-task'/,
  );

  assert.throws(() => engine.buildView(document, {
    context: { ...context, taskId: "private-task" },
    queries: [],
    visibleSourceIds: [],
  }), /cannot access session task 'private-task'/);
  assert.throws(() => engine.buildView(document, {
    context: { ...context, taskId: "other-application-task" },
    queries: [],
    visibleSourceIds: [],
  }), /another application/);
  assert.throws(() => engine.buildView(document, {
    context: { ...context, taskId: "shared-task", actorKind: "subagent", actorId: "agent-a" },
    queries: [],
    visibleSourceIds: [],
  }), /another session or actor/);
});

test("buildView preserves the focused Task over a newer active Task", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const context = makeContext();
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrative.tasks.push(
    {
      id: "focused-task",
      application: context.application,
      title: "Focused task",
      status: "paused",
      narrativeRole: "mainline",
      summary: "Focused task",
      epochId: "epoch-focused",
      sourceIds: [],
      updatedAt: 1,
    },
    {
      id: "newer-active-task",
      application: context.application,
      title: "Newer active task",
      status: "active",
      narrativeRole: "mainline",
      summary: "Newer active task",
      epochId: "epoch-newer",
      sourceIds: [],
      updatedAt: 2,
    },
  );
  document.sessions.push({
    sessionId: context.sessionId,
    focus: { currentThreadId: "focused-task", currentRole: "mainline" },
    turns: [],
  });

  const view = engine.buildView(document, { context, queries: [], visibleSourceIds: [] });
  assert.equal(view.task?.id, "focused-task");
});

test("buildView does not guess a Task when the Session has no focus", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const context = makeContext();
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrative.tasks.push(
    { id: "older-active-task", application: context.application, title: "Older active Task", summary: "Old story",
      status: "active", narrativeRole: "mainline", epochId: "epoch-older", sourceIds: [], updatedAt: 1 },
    { id: "newer-active-task", application: context.application, title: "Newer active Task", summary: "New story",
      status: "active", narrativeRole: "mainline", epochId: "epoch-newer", sourceIds: [], updatedAt: 2 },
  );
  document.narrative.items.push({
    id: "task-only-rule", revision: 1, statement: "Rule from an unrelated active Task", status: "published",
    facet: "task_domain", authority: "explicit", confidence: 1, sourceIds: [], supportingTaskIds: ["newer-active-task"],
    scope: "task", scopeId: "newer-active-task", exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1,
  });

  const view = engine.buildView(document, { context, queries: [], visibleSourceIds: [] });

  assert.equal(view.task, undefined);
  assert.equal(view.story, undefined);
  assert.equal(view.narrative.some((item) => item.id === "task-only-rule"), false);
});

test("B2-B restores only the current protocol and Task story across sessions", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp", protocolId: "ddp", protocolVersion: "1", now: 1,
  }));
  document.units.push(makeUnit({ id: "raw-shared", level: "raw", sourceIds: ["shared-message"] }));
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!.state;
  for (const [state, prefix] of [[plain, "plain"], [ddp, "ddp"]] as const) {
    for (const suffix of ["a", "b"]) {
      state.tasks.push({
        id: `${prefix}-task-${suffix}`,
        application: "coding", title: `${prefix} task ${suffix}`,
        status: "active", narrativeRole: "mainline", summary: `${prefix} task ${suffix}`,
        epochId: `${prefix}-epoch-${suffix}`, sourceIds: ["raw-shared"], updatedAt: 1,
      });
      state.events.push({
        id: `${prefix}-event-${suffix}`, taskId: `${prefix}-task-${suffix}`,
        kind: "progressed", summary: `${prefix} story ${suffix}`,
        reportedAt: 1, publishedAt: 1, timezone: "UTC", anchors: [],
        sourceIds: ["raw-shared"], confidence: 1, status: "active",
      });
      state.assessments.push({
        id: `${prefix}-assessment-${suffix}`, kind: "ooc", status: "active",
        subject: "current_signal", spaceId: prefix, protocolId: prefix,
        protocolVersion: "1", comparedStateVersion: 1, turnId: `turn-${suffix}`,
        taskId: `${prefix}-task-${suffix}`, currentRefs: [], relatedRefs: [],
        witnesses: [], sourceIds: ["raw-shared"], confidence: 1,
        dedupeKey: `${prefix}-assessment-${suffix}`, createdAt: 1,
      });
      state.choices.push({
        id: `${prefix}-choice-${suffix}`, status: "active", scope: "task",
        scopeId: `${prefix}-task-${suffix}`, turnId: `turn-${suffix}`,
        taskId: `${prefix}-task-${suffix}`, assessmentIds: [],
        decision: `${prefix} decision ${suffix}`, selectedRefs: [], rejectedRefs: [],
        sourceIds: ["raw-shared"], confidence: 1, createdAt: 1,
      });
      state.probes.push(taskProbe(`${prefix}-probe-${suffix}`, `${prefix}-task-${suffix}`, "new-session"));
      state.items.push({ ...taskRole(`${prefix}-role-${suffix}`, `${prefix}-task-${suffix}`), sourceIds: ["raw-shared"] });
    }
  }

  const composer = new PromptComposer();
  const read = (spaceId: string, taskId: string, sessionId: string) => engine.buildView(document, {
    context: makeContext({ narrativeSpaceId: spaceId, taskId, sessionId, now: 100 }),
    queries: [], visibleSourceIds: [],
  });
  const ddpView = read("ddp", "ddp-task-a", "new-session");
  const ddpFrames = composer.buildPromptFrames(ddpView, {});
  const ddpText = ddpFrames.map((frame) => frame.content).join("\n");
  assert.equal(ddpView.task?.id, "ddp-task-a");
  assert.deepEqual(ddpView.story?.events.map((event) => event.id), ["ddp-event-a"]);
  assert.deepEqual(ddpView.story?.assessments.map((assessment) => assessment.id), ["ddp-assessment-a"]);
  assert.deepEqual(ddpView.story?.choices.map((choice) => choice.id), ["ddp-choice-a"]);
  assert.deepEqual(ddpView.story?.probes.map((probe) => probe.id), ["ddp-probe-a"]);
  assert.deepEqual(ddpView.narrative.map((item) => item.id), ["ddp-role-a"]);
  assert.match(ddpText, /Current ddp@1 task story index/);
  assert.match(ddpText, /ddp story a/);
  assert.doesNotMatch(ddpText, /ddp story b|plain story a|plain story b|plain-role|ddp decision b|ddp-probe-b/);
  const eligible = new Set(ddpView.memoryRead?.eligible.map((entry) => entry.ref.id));
  for (const entry of ddpView.memoryRead?.selected ?? []) assert.equal(eligible.has(entry.ref.id), true);
  assert.equal(ddpView.memoryRead?.selected.find((entry) => entry.ref.id === "ddp-event-a")?.ref.spaceId, "ddp");
  for (const id of ["ddp-assessment-a", "ddp-choice-a", "ddp-probe-a"]) {
    assert.equal(ddpView.memoryRead?.selected.find((entry) => entry.ref.id === id)?.ref.spaceId, "ddp");
  }
  for (const id of ["ddp-event-b", "ddp-assessment-b", "ddp-choice-b", "ddp-probe-b"]) {
    assert.equal(ddpView.memoryRead?.selected.some((entry) => entry.ref.id === id), false);
  }

  const plainView = read("plain", "plain-task-a", "another-session");
  const plainText = composer.buildPromptFrames(plainView, {}).map((frame) => frame.content).join("\n");
  assert.match(plainText, /Current plain@1 task story index/);
  assert.match(plainText, /plain story a/);
  assert.doesNotMatch(plainText, /ddp story|plain story b|ddp-role/);
  assert.equal(plainView.memoryRead?.selected.find((entry) => entry.ref.id === "plain-event-a")?.ref.spaceId, "plain");
});

test("B2-B keeps only post-checkpoint events in the current Task story index", () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  const state = document.narrative;
  const taskId = "task-checkpoint-boundary";
  document.units.push(makeUnit({ id: "raw-checkpoint-boundary", level: "raw", sourceIds: ["source-checkpoint-boundary"] }));
  state.tasks.push({
    id: taskId,
    application: "coding",
    title: "Checkpoint boundary",
    status: "active",
    narrativeRole: "mainline",
    summary: "Checkpoint boundary",
    epochId: "epoch-checkpoint-boundary",
    sourceIds: [],
    publishedCheckpointId: "checkpoint-boundary",
    updatedAt: 10,
  });
  state.checkpoints.push({
    id: "checkpoint-boundary",
    taskId,
    segmentId: "segment-checkpoint-boundary",
    branchRole: "mainline",
    status: "suspended",
    summary: "The first segment is already summarized.",
    sourceIds: [],
    anchors: [],
    eventIds: ["event-covered"],
    evidenceStatus: "aligned",
    createdAt: 10,
    updatedAt: 10,
  });
  state.events.push(
    {
      id: "event-covered",
      taskId,
      kind: "progressed",
      summary: "Covered by checkpoint",
      reportedAt: 9,
      publishedAt: 9,
      timezone: "UTC",
      anchors: [],
      sourceIds: ["raw-checkpoint-boundary"],
      confidence: 1,
      status: "active",
    },
    {
      id: "event-after",
      taskId,
      kind: "progressed",
      summary: "Happened after checkpoint",
      reportedAt: 11,
      publishedAt: 11,
      timezone: "UTC",
      anchors: [],
      sourceIds: ["raw-checkpoint-boundary"],
      confidence: 1,
      status: "active",
    },
    {
      id: "event-stale",
      taskId,
      kind: "progressed",
      summary: "Stale event",
      reportedAt: 12,
      publishedAt: 12,
      timezone: "UTC",
      anchors: [],
      sourceIds: [],
      confidence: 1,
      status: "stale",
    },
  );

  const view = engine.buildView(document, {
    context: makeContext({ taskId, sessionId: "resumed-session", now: 20 }),
    queries: [],
    visibleSourceIds: [],
  });

  assert.equal(view.checkpoint?.id, "checkpoint-boundary");
  assert.deepEqual(view.story?.events.map((event) => event.id), ["event-after"]);
  assert.deepEqual(view.story?.evidenceSourceIds, ["raw-checkpoint-boundary"]);
});

test("B2-D shares exact Raw across protocols without sharing Task-derived narrative", async () => {
  const engine = new MemoryEngine({
    async load(entityId) { return createEmptyMemoryDocument(entityId, 1); },
    async save() {},
    async update(_entityId, mutate) { return mutate(createEmptyMemoryDocument("user-1", 1)); },
    async delete() {},
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrativeSpaces.push(createNarrativeSpace(document.entityId, {
    id: "ddp", protocolId: "ddp", protocolVersion: "1", now: 1,
  }));
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!.state;
  const sharedTaskId = "task-shared-identity";
  const sharedRawId = "raw-shared-observation";
  document.units.push(makeUnit({
    id: sharedRawId,
    level: "raw",
    scope: "task",
    scopeId: sharedTaskId,
    taskId: sharedTaskId,
    content: "The export preview completed for the same 240-row invoice sample.",
    sourceIds: ["message-shared"],
  }));

  for (const [state, prefix] of [[plain, "plain"], [ddp, "ddp"]] as const) {
    state.tasks.push({
      id: sharedTaskId,
      application: "coding",
      title: `${prefix} interpretation of invoice export`,
      status: "active",
      narrativeRole: "mainline",
      summary: `${prefix} task summary`,
      epochId: `${prefix}-epoch`,
      sourceIds: [sharedRawId],
      publishedCheckpointId: `${prefix}-checkpoint`,
      updatedAt: 10,
    });
    state.items.push({
      ...taskRole(`${prefix}-role`, sharedTaskId),
      statement: `${prefix} role interpretation`,
      sourceIds: [sharedRawId],
    });
    state.checkpoints.push({
      ...checkpointForTask(sharedTaskId, `${prefix}-checkpoint`),
      summary: `${prefix} checkpoint`,
      sourceIds: [sharedRawId],
      updatedAt: 10,
    });
    state.events.push({
      id: `${prefix}-event`,
      taskId: sharedTaskId,
      kind: "progressed",
      summary: `${prefix} event interpretation`,
      reportedAt: 10,
      publishedAt: 10,
      timezone: "UTC",
      anchors: [],
      sourceIds: [sharedRawId],
      confidence: 1,
      status: "active",
    });
    state.assessments.push({
      id: `${prefix}-assessment`,
      kind: "ooc",
      status: "active",
      subject: "current_signal",
      spaceId: prefix,
      protocolId: prefix,
      protocolVersion: "1",
      comparedStateVersion: 1,
      turnId: `${prefix}-turn`,
      taskId: sharedTaskId,
      currentRefs: [],
      relatedRefs: [],
      witnesses: [],
      sourceIds: [sharedRawId],
      confidence: 1,
      dedupeKey: `${prefix}-assessment`,
      createdAt: 10,
    });
    state.probes.push({
      ...taskProbe(`${prefix}-probe`, sharedTaskId, "new-session"),
      sourceIds: [sharedRawId],
    });
    state.choices.push({
      id: `${prefix}-choice`,
      status: "active",
      scope: "task",
      scopeId: sharedTaskId,
      turnId: `${prefix}-turn`,
      taskId: sharedTaskId,
      assessmentIds: [],
      decision: `${prefix} decision`,
      selectedRefs: [],
      rejectedRefs: [],
      sourceIds: [sharedRawId],
      confidence: 1,
      createdAt: 10,
    });
  }

  const composer = new PromptComposer();
  const read = (spaceId: "plain" | "ddp") => engine.buildView(document, {
    context: makeContext({
      narrativeSpaceId: spaceId,
      taskId: sharedTaskId,
      sessionId: "new-session",
      now: 100,
    }),
    queries: [{ ids: [sharedRawId], includeRaw: true }],
    visibleSourceIds: [],
  });
  for (const [spaceId, own, other] of [
    ["plain", "plain", "ddp"],
    ["ddp", "ddp", "plain"],
  ] as const) {
    const view = read(spaceId);
    const frames = composer.buildPromptFrames(view, {});
    const prompt = frames.map((frame) => frame.content).join("\n");
    const selected = view.memoryRead?.selected ?? [];
    assert.equal(view.task?.id, sharedTaskId);
    assert.equal(view.task?.title, `${own} interpretation of invoice export`);
    assert.deepEqual(view.narrative.map((item) => item.id), [`${own}-role`]);
    assert.equal(view.checkpoint?.id, `${own}-checkpoint`);
    assert.deepEqual(view.story?.events.map((event) => event.id), [`${own}-event`]);
    assert.deepEqual(view.story?.assessments.map((item) => item.id), [`${own}-assessment`]);
    assert.deepEqual(view.story?.probes.map((item) => item.id), [`${own}-probe`]);
    assert.deepEqual(view.story?.choices.map((item) => item.id), [`${own}-choice`]);
    assert.deepEqual(view.evidence.map((unit) => unit.id), [sharedRawId]);
    assert.match(prompt, new RegExp(`${own} event interpretation`));
    assert.doesNotMatch(prompt, new RegExp(`${other} event interpretation|${other} role interpretation|${other} decision`));
    assert.ok(prompt.includes("same 240-row invoice sample"));
    assert.ok(view.story?.evidenceSourceIds.includes(sharedRawId));
    const expanded = expandEvidence(document, view.story?.evidenceSourceIds ?? []);
    assert.deepEqual(expanded.units.map((unit) => unit.id), [sharedRawId]);
    assert.deepEqual(expanded.missingSourceIds, []);
    const incomplete = expandEvidence(document, [
      ...(view.story?.evidenceSourceIds ?? []),
      `${spaceId}-missing-source`,
    ]);
    assert.deepEqual(incomplete.missingSourceIds, [`${spaceId}-missing-source`]);
    assert.ok(selected.every((entry) => entry.ref.spaceId === spaceId));
    for (const id of [`${other}-role`, `${other}-checkpoint`, `${other}-event`, `${other}-assessment`, `${other}-probe`, `${other}-choice`]) {
      assert.equal(selected.some((entry) => entry.ref.id === id), false);
    }
  }
});

test("MemoryEngine rejects an event whose source cannot be grounded", async (t) => {
  const root = await temporaryRoot(t);
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 10 });
  const context = makeContext({ now: 10 });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrative.tasks.push({
    id: "task-grounding",
    application: context.application,
    title: "Grounding contract",
    status: "active",
    narrativeRole: "mainline",
    summary: "Grounding contract",
    epochId: "epoch-grounding",
    sourceIds: [],
    updatedAt: 10,
  });

  assert.throws(() => engine.applyPatches(document, [{
    op: "upsert_event",
    event: {
      id: "event-ungrounded",
      taskId: "task-grounding",
      kind: "fact",
      summary: "An ungrounded fact",
      reportedAt: 10,
      publishedAt: 10,
      timezone: "UTC",
      anchors: [],
      sourceIds: ["missing-source"],
      confidence: 1,
      status: "active",
    },
  }]));
  assert.deepEqual(document.narrative.events, []);
});

async function temporaryRoot(t: test.TestContext): Promise<string> {
  const root = await mkdtemp(path.join(tmpdir(), "mem-engine-test-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  return root;
}

function ownedTurn(turnId: string, taskId: string) {
  return {
    turnId,
    userMessageId: `message-${turnId}`,
    taskId,
    segmentId: `segment-${taskId}`,
    epochId: `epoch-${taskId}`,
    sourceIds: [],
    frameSnapshot: [],
    status: "finished" as const,
    createdAt: 1,
    finishedAt: 2,
  };
}

function checkpointForTask(taskId: string, id: string) {
  return {
    id,
    taskId,
    segmentId: `segment-${taskId}`,
    branchRole: "mainline" as const,
    status: "suspended" as const,
    summary: id,
    sourceIds: [],
    anchors: [],
    eventIds: [],
    evidenceStatus: "aligned" as const,
    createdAt: 1,
    updatedAt: 1,
  };
}

function taskRole(id: string, taskId: string) {
  return {
    id,
    facet: "task_domain" as const,
    statement: id,
    confidence: 1,
    authority: "explicit" as const,
    sourceIds: [`source-${id}`],
    supportingTaskIds: [taskId],
    scope: "task" as const,
    scopeId: taskId,
    status: "published" as const,
    exclusions: [],
    evidenceStatus: "legacy_unverified" as const,
    createdAt: 1,
    updatedAt: 1,
  };
}

function taskProbe(id: string, taskId: string, sessionId: string) {
  return {
    id,
    kind: "narrative_ambiguity" as const,
    status: "pending" as const,
    delivery: "after_response" as const,
    sessionId,
    taskId,
    question: id,
    candidateRefs: [],
    sourceIds: [`source-${id}`],
    confidence: 1,
    dedupeKey: id,
    createdAt: 1,
    expiresAt: 200,
    deliveredTurnId: "turn-1",
  };
}
