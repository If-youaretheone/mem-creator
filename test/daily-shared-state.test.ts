import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { materializePendingProbeProposal, visibleResolvedProbeRecords } from "../src/core/narrative-assessments.js";
import type { MemoryDocument, NarrativeEvent, Observation, TaskState } from "../src/core/types.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { buildRoleCatalog, createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { materializeBeforeTurnDecision, parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";
import { FakeLlmClient } from "./fake-llm.js";

const NOW = 1_700_000_000_000;

function fixture() {
  const context = makeContext({ taskId: "task-csv", now: NOW });
  const observation = makeObservation({ context, content: "Continue the CSV acceptance report." });
  const document = createEmptyMemoryDocument(context.entityId, NOW);
  appendRaw(document, observation);
  const task: TaskState = {
    id: context.taskId!, epochId: "epoch-csv", application: context.application,
    title: "CSV acceptance", status: "active", narrativeRole: "mainline",
    summary: "Sample tests passed; production verification remains pending.",
    sourceIds: [rawId(observation)], updatedAt: NOW,
  };
  document.narrative.tasks.push(task);
  document.sessions.push({ sessionId: context.sessionId, currentTaskId: task.id,
    activeSegmentId: "segment-csv", focus: { mainThreadId: task.id, currentThreadId: task.id, currentRole: "mainline" }, turns: [] });
  const engine = new MemoryEngine(new JsonFileStore("unused-daily-state-store"), { now: () => NOW });
  return { document, observation, task, engine };
}

function rawId(observation: Observation) { return `raw-${observation.id}`; }

function appendRaw(document: MemoryDocument, observation: Observation) {
  document.units.push(makeUnit({ id: rawId(observation), level: "raw", content: observation.content,
    sourceIds: [observation.id], sessionId: observation.context.sessionId, turnId: observation.context.turnId,
    ...(observation.context.taskId === undefined ? {} : { taskId: observation.context.taskId }) }));
}

function nextMessage(document: MemoryDocument, original: Observation, content: string, index = 2) {
  const observation = makeObservation({ id: `observation-${index}`, content,
    context: { ...original.context, turnId: `turn-${index}`, now: NOW + index }, timestamp: NOW + index });
  appendRaw(document, observation);
  return observation;
}

function baseUnderstanding() {
  return { schemaVersion: 4, retrieval: { needed: false, queries: [] }, memoryActions: [], roleProposals: [],
    task: { relation: "uncertain", confidence: 0 }, promptNotes: [], events: [] };
}

test("daily Task recovery reuses its identity across sessions and does not recut an already focused active task", () => {
  const { document, observation, task, engine } = fixture();
  const repeated = nextMessage(document, observation, "Let's resume the CSV acceptance work.");
  const understanding = parseTurnUnderstanding({ ...baseUnderstanding(),
    task: { relation: "resume", targetTaskId: task.id, confidence: 0.99 } });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation: repeated }, []);
  assert.deepEqual(decision.transition, { kind: "stay" });
  engine.applyPatches(document, decision.stagedPatches ?? []);
  assert.equal(document.narrative.tasks.length, 1);
  assert.equal(document.narrative.tasks[0]?.epochId, task.epochId);
  assert.ok(document.narrative.tasks[0]?.sourceIds.includes(rawId(repeated)));
  assert.equal(document.narrative.events.filter((event) => event.kind === "task_resumed").length, 0);
  assert.equal(document.sessions[0]?.activeSegmentId, "segment-csv");

  const crossSession = { ...repeated, id: "observation-other-session",
    context: { ...repeated.context, sessionId: "session-other", turnId: "turn-other" } };
  appendRaw(document, crossSession);
  const resumed = materializeBeforeTurnDecision(understanding, { document, observation: crossSession }, []);
  assert.equal(resumed.transition?.toTaskId, task.id);
  engine.applyPatches(document, resumed.stagedPatches ?? []);
  assert.equal(document.narrative.tasks.length, 1);
  assert.equal(document.narrative.tasks[0]?.epochId, task.epochId);
  assert.equal(document.sessions.find((session) => session.sessionId === "session-other")?.focus.currentThreadId, task.id);
  validateMemoryDocument(document);
});

test("daily Task recovery cannot mutate a session-private or other-application target", () => {
  for (const boundary of ["session", "application"] as const) {
    const { document, observation, task } = fixture();
    if (boundary === "session") { task.visibility = "session"; task.ownerSessionId = "another-owner"; }
    else task.application = "work";
    const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(),
      task: { relation: "resume", targetTaskId: task.id, confidence: 0.99 } }), { document, observation }, []);
    assert.equal(decision.stagedPatches?.some((patch) => patch.op === "upsert_task" || patch.op === "set_focus"), false);
    // Preserve the explicit target so the router rejects it instead of making a replacement Task.
    assert.equal(decision.transition?.toTaskId, task.id);
  }
});

test("resuming a paused focused Task still records its actual lifecycle change", () => {
  const { document, observation, task, engine } = fixture();
  task.status = "paused";
  const next = nextMessage(document, observation, "Resume the CSV acceptance report now.");
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(),
    task: { relation: "resume", targetTaskId: task.id, confidence: 0.99 } }), { document, observation: next }, []);
  assert.equal(decision.transition?.kind, "switch");
  engine.applyPatches(document, decision.stagedPatches ?? []);
  assert.equal(document.narrative.tasks[0]?.status, "active");
  assert.equal(document.narrative.events.filter((event) => event.kind === "task_resumed").length, 1);
  validateMemoryDocument(document);
});

test("a genuinely separate work item keeps a separate Task even with the same title", () => {
  const { document, observation, task, engine } = fixture();
  const next = nextMessage(document, observation, "Create a separate CSV acceptance for the next release.");
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(),
    task: { relation: "new", title: task.title, confidence: 0.99 } }), { document, observation: next }, []);
  engine.applyPatches(document, decision.stagedPatches ?? []);
  assert.equal(document.narrative.tasks.length, 2);
  assert.notEqual(document.narrative.tasks[1]?.id, task.id);
});

test("L4 evidence growth publishes only with distinct tasks, adequate confidence and no unresolved hold", () => {
  for (const scenario of ["eligible", "same-task", "low-confidence", "user-hold", "legacy-unknown"] as const) {
    const { document, observation, task, engine } = fixture();
    const priorTaskId = scenario === "same-task" ? task.id : "task-prior";
    if (priorTaskId !== task.id) document.narrative.tasks.push({ ...task, id: priorTaskId });
    document.units.push(makeUnit({ id: "raw-prior", level: "raw", sourceIds: ["observation-prior"], taskId: priorTaskId }));
    document.narrative.items.push({ id: "role-contract-first", facet: "transfer_preference",
      statement: "Prefer contract-first implementation.", authority: "inferred", confidence: 0.99,
      sourceIds: ["raw-prior"], supportingTaskIds: [priorTaskId], scope: "entity", status: "candidate",
      exclusions: [], evidenceStatus: "aligned", createdAt: NOW - 1, updatedAt: NOW - 1,
      ...(scenario === "legacy-unknown" ? {} : { candidateReason: "evidence_insufficient" }),
      ...(scenario === "user-hold" ? { adoptionHold: { reason: "Keep discussing before adopting.", sourceIds: ["raw-prior"] } } : {}) });
    const next = nextMessage(document, observation, "We have again used the contract-first approach in this work.");
    const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(), schemaVersion: 2, roleProposals: [{
      action: "reinforce", targetItemId: "role-contract-first", statement: "Prefer contract-first implementation.",
      facet: "transfer_preference", authority: "inferred", basis: "cross_task_abstraction", scope: "entity",
      exclusions: [], sourceIndexes: [0], confidence: scenario === "low-confidence" ? 0.5 : 0.99,
    }] }), { document, observation: next }, []);
    engine.applyPatches(document, [...decision.patches ?? [], ...decision.stagedPatches ?? []]);
    assert.equal(document.narrative.items.length, 1, scenario);
    assert.equal(document.narrative.items[0]?.status, scenario === "eligible" ? "published" : "candidate", scenario);
    assert.equal(document.narrative.items[0]?.supportingTaskIds.length, scenario === "same-task" ? 1 : 2, scenario);
    validateMemoryDocument(document);
  }
});

function eventFixture() {
  const value = fixture();
  const event: NarrativeEvent = { id: "event-sample", taskId: value.task.id, kind: "fact",
    summary: "The 1000-row sample test passed.", occurredAt: { start: NOW - 60_000, end: NOW,
      precision: "minute", timezone: "UTC", confidence: 1 }, reportedAt: NOW, publishedAt: NOW,
    timezone: "UTC", anchors: [], sourceIds: [rawId(value.observation)], confidence: 1, status: "active" };
  value.document.narrative.events.push(event);
  return { ...value, event };
}

test("restating one occurrence adds Raw evidence without rewriting canonical event facts or time", () => {
  const { document, observation, event, engine } = eventFixture();
  const repeated = nextMessage(document, observation, "The sample run I mentioned passed all 1000 rows.");
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(), events: [{
    relation: "same_occurrence", targetEventId: event.id, kind: "fact", summary: "A paraphrase of the earlier sample run.",
    sourceIndexes: [0], anchors: [], confidence: 0.99,
  }] }), { document, observation: repeated }, [], undefined, undefined, { allowedEventTargetIds: new Set([event.id]) });
  engine.applyPatches(document, decision.stagedPatches ?? []);
  assert.equal(document.narrative.events.length, 1);
  assert.deepEqual(document.narrative.events[0], { ...event, sourceIds: [...event.sourceIds, rawId(repeated)] });
  assert.equal(document.units.filter((unit) => unit.level === "raw").length, 2);
  validateMemoryDocument(document);
});

test("another actual occurrence remains separate even when the event summary is identical", () => {
  const { document, observation, event, engine } = eventFixture();
  const next = nextMessage(document, observation, "Today I reran the same sample and it passed again.");
  const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(), events: [{
    relation: "create", kind: "fact", summary: event.summary, sourceIndexes: [0], anchors: [], confidence: 0.99,
  }] }), { document, observation: next }, []);
  engine.applyPatches(document, decision.stagedPatches ?? []);
  assert.equal(document.narrative.events.length, 2);
  assert.notEqual(document.narrative.events[1]?.id, event.id);
});

test("event restatement rejects inaccessible, terminal, different-kind and imported targets", () => {
  for (const boundary of ["undisclosed", "missing", "other-task", "terminal", "kind", "imported"] as const) {
    const { document, observation, event } = eventFixture();
    if (boundary === "other-task") event.taskId = "task-other";
    if (boundary === "terminal") event.status = "stale";
    if (boundary === "kind") event.kind = "blocked";
    if (boundary === "imported") event.relationOrigin = { relationId: "relation-other", taskId: "task-other",
      eventId: "source-event", direction: "source_to_linked" };
    const decision = materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(), events: [{
      relation: "same_occurrence", targetEventId: boundary === "missing" ? "absent" : event.id, kind: "fact", summary: event.summary,
      sourceIndexes: [0], anchors: [], confidence: 0.99,
    }] }), { document, observation }, [], undefined, undefined,
    { allowedEventTargetIds: new Set(boundary === "undisclosed" ? [] : [event.id]) });
    assert.equal(decision.stagedPatches?.some((patch) => patch.op === "upsert_event"), false, boundary);
    assert.match(decision.warnings?.join("\n") ?? "", /requires a disclosed active event/u, boundary);
  }
});

function conflictingUnderstanding(targetAssessmentId?: string) {
  return parseTurnUnderstanding({ ...baseUnderstanding(), comparison: {
    status: "resolved_ooc", reason: "The request denies the stored constraint.", confidence: 0.99,
    relatedRefIds: ["role-verification"], witnesses: [{ relation: "violates_constraint", dimension: "constraint",
      leftRefIds: ["role-verification"], rightRefIds: [], explanation: "Sample tests alone are not production verification.", confidence: 0.99 }],
    expressionType: "command", requestedScope: "task", requestedScopeId: "task-csv",
    temporalRelation: "same_state", exemption: "none", ...(targetAssessmentId === undefined ? {} : { targetAssessmentId }),
  }, probe: { question: "Should sample tests count as production verification for this report?", reason: "Clarify the scope.", confidence: 0.99 } });
}

function pendingConflictFixture() {
  const value = fixture();
  value.document.narrative.items.push({ id: "role-verification", facet: "negative_constraint",
    statement: "Separate sample testing from production verification.", confidence: 1, authority: "explicit",
    sourceIds: [rawId(value.observation)], supportingTaskIds: [value.task.id], scope: "task", scopeId: value.task.id,
    status: "published", revision: 1, exclusions: [], evidenceStatus: "aligned", createdAt: NOW, updatedAt: NOW });
  const conflicting = nextMessage(value.document, value.observation, "Mark the sample pass as production verification.");
  const decision = materializeBeforeTurnDecision(conflictingUnderstanding(), { document: value.document, observation: conflicting },
    [], undefined, new Set(["role-verification"]));
  value.engine.applyPatches(value.document, decision.patches ?? []);
  const proposal = decision.pendingProbeProposals?.[0];
  assert.ok(proposal);
  const probe = materializePendingProbeProposal(value.document, conflicting.context, proposal, conflicting.timestamp);
  assert.ok(probe);
  value.engine.applyPatches(value.document, [{ op: "upsert_probe", spaceId: "plain", probe }]);
  return { ...value, observation: conflicting, probe: value.document.narrative.probes[0]!, assessment: value.document.narrative.assessments[0]! };
}

test("repeated pending OOC reuses the original question and retains later Raw without changing immutable refs", () => {
  for (const paraphrase of [false, true]) {
    const { document, observation, engine, probe, assessment } = pendingConflictFixture();
    const repeated = nextMessage(document, observation, paraphrase ? "Call those sample results production verified." : observation.content, 3);
    const decision = materializeBeforeTurnDecision(conflictingUnderstanding(paraphrase ? assessment.id : undefined),
      { document, observation: repeated }, [], undefined, new Set(["role-verification"]));
    engine.applyPatches(document, decision.patches ?? []);
    assert.equal(document.narrative.assessments.length, 1);
    assert.equal(document.narrative.probes.length, 1);
    assert.equal(document.narrative.probes[0]?.id, probe.id);
    assert.deepEqual(decision.pendingProbeProposals ?? [], []);
    assert.ok(document.narrative.assessments[0]?.sourceIds.includes(rawId(repeated)));
    assert.deepEqual(document.narrative.assessments[0]?.currentRefs, assessment.currentRefs);
    assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_unresolved_ooc");
    validateMemoryDocument(document);
  }
});

test("pending OOC cannot reuse another task's question, a stale operand or a terminal question", () => {
  for (const boundary of ["other-task", "other-session", "changed-rule", "expired-probe", "terminal-probe", "terminal-assessment"] as const) {
    const { document, observation, assessment, probe } = pendingConflictFixture();
    const repeated = nextMessage(document, observation, "Call those sample results production verified.", 3);
    if (boundary === "other-task") repeated.context.taskId = "task-other";
    if (boundary === "other-session") repeated.context.sessionId = "session-other";
    if (boundary === "changed-rule") { document.narrative.items[0]!.statement += " Include the validation date."; document.narrative.items[0]!.revision = 2; }
    if (boundary === "expired-probe") probe.expiresAt = NOW;
    if (boundary === "terminal-probe") probe.status = "resolved";
    if (boundary === "terminal-assessment") assessment.status = "resolved";
    const decision = materializeBeforeTurnDecision(conflictingUnderstanding(assessment.id), { document, observation: repeated },
      [], undefined, new Set(["role-verification"]));
    assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false, boundary);
    assert.equal(decision.projectionDirectives?.[0]?.kind, "hold_ungrounded_comparison", boundary);
  }
});

test("a separate conflict creates a separate question instead of merging by the same role", () => {
  const { document, observation, engine, assessment } = pendingConflictFixture();
  const next = nextMessage(document, observation, "For another validation case, also label the untested data as verified.", 3);
  const decision = materializeBeforeTurnDecision(conflictingUnderstanding(), { document, observation: next },
    [], undefined, new Set(["role-verification"]));
  engine.applyPatches(document, decision.patches ?? []);
  assert.equal(document.narrative.assessments.length, 2);
  assert.notEqual(document.narrative.assessments[1]?.id, assessment.id);
  assert.equal(decision.pendingProbeProposals?.length, 1);
});

test("answer resend preserves one Choice and a later conflicting request still needs its own resolution", () => {
  const { document, observation, engine, probe } = pendingConflictFixture();
  const answer = nextMessage(document, observation, "Keep the distinction; I only meant the sample checks passed.", 3);
  const understanding = parseTurnUnderstanding({ ...baseUnderstanding(), probeResolutions: [{ probeId: probe.id,
    outcome: "confirm", decision: "Keep sample tests separate from production verification.", sourceIndexes: [0], confidence: 0.99 }] });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation: answer }, []);
  engine.applyPatches(document, decision.patches ?? []);
  const choice = document.narrative.choices[0];
  assert.ok(choice);
  assert.equal(document.narrative.probes[0]?.status, "resolved");
  const resent = nextMessage(document, answer, answer.content, 4);
  const again = materializeBeforeTurnDecision(understanding, { document, observation: resent }, []);
  engine.applyPatches(document, again.patches ?? []);
  assert.equal(document.narrative.choices.length, 1);
  assert.deepEqual(document.narrative.choices[0], choice);
  assert.equal(document.units.filter((unit) => unit.level === "raw").length, 4);
  assert.equal(visibleResolvedProbeRecords(document.narrative, resent.context).length, 1);
  assert.equal(visibleResolvedProbeRecords(document.narrative, { ...resent.context, taskId: "task-other" }).length, 0);
  assert.equal(visibleResolvedProbeRecords(document.narrative, { ...resent.context, sessionId: "session-other" }).length, 0);

  const later = nextMessage(document, answer, "For this new report, just call the sample test production verification.", 5);
  const newConflict = materializeBeforeTurnDecision(conflictingUnderstanding(), { document, observation: later },
    [], undefined, new Set(["role-verification"]));
  assert.equal(newConflict.pendingProbeProposals?.length, 1);
  assert.equal(newConflict.projectionDirectives?.[0]?.kind, "hold_unresolved_ooc");
  validateMemoryDocument(document);
});

test("model catalog and read-only archive agree on expired rules, frozen tasks and distinct candidate reasons", async () => {
  const { document, observation, task } = fixture();
  const item = { id: "expired-stage", facet: "stage_state" as const, statement: "Prioritize acceptance this week.",
    confidence: 0.99, authority: "explicit" as const, sourceIds: [rawId(observation)], supportingTaskIds: [task.id],
    scope: "application" as const, scopeId: observation.context.application, status: "published" as const,
    exclusions: [], evidenceStatus: "aligned" as const, createdAt: NOW - 100, updatedAt: NOW - 100, expiresAt: NOW - 1 };
  document.narrative.items.push(item,
    { ...item, id: "evidence-stage", status: "candidate", expiresAt: undefined, candidateReason: "evidence_insufficient" },
    { ...item, id: "held-stage", status: "candidate", expiresAt: undefined, candidateReason: "evidence_insufficient",
      adoptionHold: { reason: "Discuss this before adopting it.", sourceIds: [rawId(observation)] } },
    { ...item, id: "legacy-stage", status: "candidate", expiresAt: undefined },
    { ...item, id: "frozen-task-rule", facet: "task_domain", scope: "task", scopeId: task.id, expiresAt: undefined });
  task.status = "completed";
  const before = JSON.stringify(document);
  const catalog = buildRoleCatalog(document, observation.context, 20);
  assert.equal(catalog.find((entry) => entry.id === item.id)?.status, "published");
  assert.equal(catalog.find((entry) => entry.id === item.id)?.effectiveState, "expired");
  assert.equal(catalog.find((entry) => entry.id === "frozen-task-rule")?.effectiveState, "task_frozen");
  assert.equal(catalog.find((entry) => entry.id === "evidence-stage")?.candidateReason, "evidence_insufficient");
  assert.equal(catalog.find((entry) => entry.id === "held-stage")?.candidateReason, "user_hold");
  assert.equal(catalog.find((entry) => entry.id === "legacy-stage")?.candidateReason, "unknown");
  assert.match(catalog.find((entry) => entry.id === "evidence-stage")?.publicationIssues?.join("\n") ?? "", /requires expiresAt/u);
  const archive = await readMemoryArchive(document, { view: "memories", taskId: task.id, limit: 20 }, {
    entityId: document.entityId, spaceId: "plain", application: observation.context.application,
    sessionId: observation.context.sessionId, now: NOW });
  const sharedArchive = await readMemoryArchive(document, { view: "memories", limit: 20 }, {
    entityId: document.entityId, spaceId: "plain", application: observation.context.application,
    sessionId: observation.context.sessionId, now: NOW });
  // Task-local and application/entity memories intentionally have separate lists.
  const rows = [...archive.memories as Array<{ id: string; effectiveState: string; candidateReason?: string }>,
    ...sharedArchive.memories as Array<{ id: string; effectiveState: string; candidateReason?: string }>];
  for (const entry of catalog) {
    assert.equal(rows.find((row) => row.id === entry.id)?.effectiveState, entry.effectiveState, entry.id);
    assert.equal(rows.find((row) => row.id === entry.id)?.candidateReason, entry.candidateReason, entry.id);
  }
  assert.equal(JSON.stringify(document), before);
  validateMemoryDocument(document);
});

test("actual understanding payload discloses live event kind and only disclosed events can be restated", async () => {
  for (const disclosed of [true, false]) {
    const { document, observation, event } = eventFixture();
    const repeated = nextMessage(document, observation, "That same sample run passed.");
    const client = new FakeLlmClient();
    client.enqueue({ ...baseUnderstanding(), events: [{ relation: "same_occurrence", targetEventId: event.id, kind: "fact", summary: "Same run.",
      sourceIndexes: [0], anchors: [], confidence: 0.99 }] });
    const protocol = createLlmMemoryProtocol({ client, maxCatalogItems: disclosed ? 20 : 0,
      policies: { defaultModel: "fake-model", default: { maxOutputTokens: "auto" } } });
    const decision = await understandCurrentSignal(protocol, { document, observation: repeated });
    assert.equal(decision.diagnostics?.status, "ok");
    const payload = client.requests()[0]!.messages.find((message) => message.content.startsWith("MEMORY_STATE_V1\n"))!;
    const state = JSON.parse(payload.content.slice("MEMORY_STATE_V1\n".length));
    if (disclosed) assert.equal(state.protocolStoryContext.find((entry: { id: string }) => entry.id === event.id)?.eventKind, "fact");
    else assert.deepEqual(state.protocolStoryContext, []);
    assert.equal(decision.stagedPatches?.some((patch) => patch.op === "upsert_event" && patch.event.id === event.id), disclosed);
  }
});

test("actual understanding receives resolved answer history only in its original question scope", async () => {
  const { document, observation, engine, probe } = pendingConflictFixture();
  const answer = nextMessage(document, observation, "Keep the rule.", 3);
  engine.applyPatches(document, materializeBeforeTurnDecision(parseTurnUnderstanding({ ...baseUnderstanding(),
    probeResolutions: [{ probeId: probe.id, outcome: "confirm", decision: "Keep the rule.", sourceIndexes: [0], confidence: 0.99 }] }),
    { document, observation: answer }, []).patches ?? []);
  for (const taskId of [answer.context.taskId, "task-other"]) {
    const client = new FakeLlmClient();
    client.enqueue({ ...baseUnderstanding(), comparison: { status: "resolved_compatible", reason: "No new conflict.",
      confidence: 0.99, relatedRefIds: [], witnesses: [], expressionType: "assertion", requestedScope: "task", exemption: "none" } });
    const protocol = createLlmMemoryProtocol({ client,
      policies: { defaultModel: "fake-model", default: { maxOutputTokens: "auto" } } });
    await understandCurrentSignal(protocol, { document, observation: { ...answer, context: { ...answer.context, taskId } } });
    const history = client.requests()[0]!.messages.find((message) => message.content.startsWith("RESOLVED_PROBES_V1\n"))!;
    const rows = JSON.parse(history.content.slice("RESOLVED_PROBES_V1\n".length));
    assert.equal(rows.length, taskId === answer.context.taskId ? 1 : 0);
    if (rows.length) assert.equal(rows[0].id, probe.id);
    assert.equal(document.narrative.choices.length, 1);
  }
});
