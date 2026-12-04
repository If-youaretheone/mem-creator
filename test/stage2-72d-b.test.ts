import assert from "node:assert/strict";
import test from "node:test";

import {
  createRawNarrativeRef,
  createSpaceNarrativeRef,
  expirePendingProbeRecords,
  visiblePendingProbeRecords,
} from "../src/core/narrative-assessments.js";
import { applyNarrativePatch } from "../src/core/narrative.js";
import { getNarrativeState } from "../src/core/narrative-spaces.js";
import type {
  MemoryDocument,
  NarrativeAssessment,
  ProbeRecord,
  TurnContext,
} from "../src/core/types.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { materializeBeforeTurnDecision, parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";

const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

test("7.2-D2-B carries an owned Probe across sessions but not across actors", () => {
  const state = createEmptyMemoryDocument("user-1", 1).narrative;
  const owner = makeContext({
    sessionId: "session-a",
    actorId: "primary-agent",
    actorKind: "primary",
    recipientId: "host",
    taskId: "task-moon",
    now: 100,
  });
  const probe = bareProbe({
    id: "probe-owned",
    sessionId: owner.sessionId,
    actorId: owner.actorId,
    actorKind: owner.actorKind,
    recipientId: owner.recipientId,
    taskId: owner.taskId,
    expiresAt: 200,
  });
  state.probes.push(probe);

  assert.deepEqual(
    visiblePendingProbeRecords(state, { ...owner, sessionId: "session-b", turnId: "b" })
      .map((candidate) => candidate.id),
    [probe.id],
  );
  assert.deepEqual(
    visiblePendingProbeRecords(state, {
      ...owner,
      sessionId: "session-b",
      turnId: "b",
      actorId: "other-agent",
    }),
    [],
  );
  assert.deepEqual(
    visiblePendingProbeRecords(state, {
      ...owner,
      sessionId: "session-b",
      turnId: "b",
      actorKind: "subagent",
    }),
    [],
  );
  assert.deepEqual(
    visiblePendingProbeRecords(state, {
      ...owner,
      sessionId: "session-b",
      turnId: "b",
      recipientId: "other-recipient",
    }),
    [],
  );
  assert.deepEqual(
    visiblePendingProbeRecords(state, {
      ...owner,
      sessionId: "session-b",
      turnId: "b",
      taskId: "other-task",
    }),
    [],
  );
});

test("7.2-D2-B keeps an unowned Probe session-local and expires it deterministically", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const state = document.narrative;
  const probe = bareProbe({
    id: "probe-session-only",
    sessionId: "session-a",
    expiresAt: 100,
  });
  state.probes.push(probe);
  const sameSession = makeContext({ sessionId: "session-a", now: 99 });
  const otherSession = makeContext({ sessionId: "session-b", now: 99 });
  assert.equal(visiblePendingProbeRecords(state, sameSession).length, 1);
  assert.equal(visiblePendingProbeRecords(state, otherSession).length, 0);

  const expired = expirePendingProbeRecords(state, 100);
  assert.deepEqual(expired.map((candidate) => candidate.id), [probe.id]);
  applyNarrativePatch(state, { op: "upsert_probe", spaceId: "plain", probe: expired[0]! }, 100);
  assert.equal(state.probes[0]?.status, "expired");
  assert.equal(visiblePendingProbeRecords(state, { ...sameSession, now: 101 }).length, 0);
});

test("7.2-D2-B resolves a cross-session Probe atomically and accepts the same retry only once", () => {
  const { document, engine, probe, assessment, answerObservation, answerContext } = resolutionFixture();
  const understanding = parseTurnUnderstanding({
    schemaVersion: 4,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    task: { relation: "continue", constraints: [], decisions: [], confidence: 0.99 },
    promptNotes: [],
    review: { intent: "none", includeEvidence: false, confidence: 0 },
    events: [],
    probeResolutions: [{
      probeId: probe.id,
      outcome: "confirm",
      decision: "Keep the remembered rule after this explicit choice.",
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const decision = materializeBeforeTurnDecision(
    understanding,
    { document, observation: answerObservation },
    [],
  );
  assert.deepEqual(
    (decision.patches ?? []).map((patch) => patch.op),
    ["upsert_choice", "upsert_probe", "upsert_assessment"],
  );
  engine.applyPatches(document, decision.patches ?? []);
  engine.applyPatches(document, decision.patches ?? []);
  assert.equal(document.narrative.choices.length, 1);
  assert.equal(document.narrative.probes.find((candidate) => candidate.id === probe.id)?.status, "resolved");
  assert.equal(document.narrative.assessments.find((candidate) => candidate.id === assessment.id)?.status, "resolved");

  const competing = structuredClone(decision.patches ?? []).map((patch) => {
    if (patch.op !== "upsert_choice") return patch;
    return {
      ...patch,
      choice: { ...patch.choice, id: "choice-competing-answer", decision: "A different concurrent answer." },
    };
  });
  assert.throws(() => engine.applyPatches(document, competing), /already terminal|already has Choice/u);
  assert.equal(answerContext.sessionId, "session-b");
});

test("7.2-D2-B grounded replay answers a task-bound Probe across sessions", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: {
      relation: "resume",
      targetTaskId: "task-grounded-probe",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueue({
    status: "resolved_compatible",
    reason: "The user explicitly limits the contradiction to this invocation.",
    confidence: 0.99,
    relatedRefIds: ["grounded-probe-role"],
    witnesses: [],
    expressionType: "exception",
    requestedScope: "current_invocation",
    temporalRelation: "same_state",
    exemption: "explicit_exception",
    exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly limits the departure to this invocation." },
    probeResolutions: [{
      probeId: "grounded-probe",
      outcome: "confirm",
      decision: "This invocation is an exception; keep the remembered rule afterward.",
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });

  const protocol = createLlmMemoryProtocol({ client, policies });
  const answerContext = makeContext({
    sessionId: "grounded-answer-session",
    turnId: "grounded-answer-turn",
    actorId: "primary-agent",
    actorKind: "primary",
    recipientId: "host",
    taskId: undefined,
    now: 200,
  });
  const observation = makeObservation({
    id: "grounded-answer-observation",
    content: "This invocation is an exception; keep the original rule afterward.",
    context: answerContext,
    timestamp: answerContext.now,
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  const oldRaw = makeUnit({
    id: "grounded-probe-old-raw",
    level: "raw",
    content: "The remembered rule applies to this task.",
    sourceIds: ["grounded-probe-old-observation"],
    sessionId: "grounded-origin-session",
    turnId: "grounded-origin-turn",
    createdAt: 100,
    updatedAt: 100,
  });
  const oocRaw = makeUnit({
    id: "grounded-probe-ooc-raw",
    level: "raw",
    content: "Give me the conflicting form for this task.",
    sourceIds: ["grounded-probe-ooc-observation"],
    sessionId: "grounded-origin-session",
    turnId: "grounded-ooc-turn",
    createdAt: 110,
    updatedAt: 110,
  });
  const currentRaw = makeUnit({
    id: "grounded-probe-current-raw",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
    sessionId: answerContext.sessionId,
    turnId: answerContext.turnId,
    createdAt: answerContext.now,
    updatedAt: answerContext.now,
  });
  document.units.push(oldRaw, oocRaw, currentRaw);
  document.narrative.tasks.push({
    id: "task-grounded-probe",
    application: answerContext.application,
    title: "Grounded Probe task",
    status: "active",
    narrativeRole: "mainline",
    summary: "A task with a pending narrative Probe.",
    epochId: "grounded-probe-epoch",
    sourceIds: [oldRaw.id],
    updatedAt: 100,
  });
  document.narrative.items.push({
    id: "grounded-probe-role",
    facet: "task_domain",
    statement: "The remembered rule applies to this task.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: [oldRaw.id],
    supportingTaskIds: ["task-grounded-probe"],
    scope: "task",
    scopeId: "task-grounded-probe",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 100,
    updatedAt: 100,
  });
  const assessment: NarrativeAssessment = {
    id: "grounded-probe-assessment",
    kind: "ooc",
    status: "active",
    subject: "current_signal",
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    comparedStateVersion: document.narrative.version,
    turnId: "grounded-ooc-turn",
    currentRefs: [createRawNarrativeRef(document, oocRaw.id)],
    relatedRefs: [createSpaceNarrativeRef(document, "plain", "item", "grounded-probe-role")],
    witnesses: [{
      relation: "violates_constraint",
      dimension: "constraint",
      leftRefs: [createSpaceNarrativeRef(document, "plain", "item", "grounded-probe-role")],
      rightRefs: [createRawNarrativeRef(document, oocRaw.id)],
      explanation: "The earlier request conflicts with the remembered rule.",
      sourceIds: [oldRaw.id, oocRaw.id],
      confidence: 0.99,
    }],
    sourceIds: [oldRaw.id, oocRaw.id],
    confidence: 0.99,
    dedupeKey: "ooc:grounded-probe",
    createdAt: 110,
  };
  document.narrative.assessments.push(assessment);
  document.narrative.probes.push({
    ...bareProbe({
      id: "grounded-probe",
      sessionId: "grounded-origin-session",
      actorId: answerContext.actorId,
      actorKind: answerContext.actorKind,
      recipientId: answerContext.recipientId,
      taskId: "task-grounded-probe",
      expiresAt: 1_000,
      deliveredTurnId: "grounded-ooc-turn",
      assessmentId: assessment.id,
      candidateRefs: [createSpaceNarrativeRef(document, "plain", "assessment", assessment.id)],
      sourceIds: [oldRaw.id, oocRaw.id],
    }),
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "signal_understanding",
  ]);
  const replayPrompt = client.requests()[1]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.match(replayPrompt, /PENDING_PROBES_V1/u);
  assert.match(replayPrompt, /grounded-probe/u);
  const operations = (decision.patches ?? []).map((patch) => patch.op);
  assert.deepEqual(operations, ["upsert_choice", "upsert_probe", "upsert_assessment"]);
});

function resolutionFixture(): {
  document: MemoryDocument;
  engine: MemoryEngine;
  probe: ProbeRecord;
  assessment: NarrativeAssessment;
  answerObservation: ReturnType<typeof makeObservation>;
  answerContext: TurnContext;
} {
  const ownerContext = makeContext({
    sessionId: "session-a",
    turnId: "ooc-turn",
    actorId: "primary-agent",
    actorKind: "primary",
    recipientId: "host",
    now: 100,
  });
  const answerContext = makeContext({
    sessionId: "session-b",
    turnId: "answer-turn",
    actorId: "primary-agent",
    actorKind: "primary",
    recipientId: "host",
    now: 200,
  });
  const answerObservation = makeObservation({
    id: "answer-observation",
    content: "This is the one explicit exception; retain the remembered rule afterward.",
    context: answerContext,
    timestamp: answerContext.now,
  });
  const document = createEmptyMemoryDocument("user-1", 1);
  const oldRaw = makeUnit({
    id: "raw-remembered",
    level: "raw",
    content: "The remembered rule says to keep the original format.",
    sourceIds: ["old-observation"],
    sessionId: ownerContext.sessionId,
    turnId: ownerContext.turnId,
    createdAt: 90,
    updatedAt: 90,
  });
  const currentRaw = makeUnit({
    id: "raw-answer",
    level: "raw",
    content: answerObservation.content,
    sourceIds: [answerObservation.id],
    sessionId: answerContext.sessionId,
    turnId: answerContext.turnId,
    createdAt: answerContext.now,
    updatedAt: answerContext.now,
  });
  document.units.push(oldRaw, currentRaw);
  document.narrative.items.push({
    id: "item-remembered",
    facet: "task_domain",
    statement: "Keep the original format for this work.",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: [oldRaw.id],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 90,
    updatedAt: 90,
  });
  const engine = new MemoryEngine(new JsonFileStore("unused-stage2-d2-b-store"), { now: () => 200 });
  const currentRef = createRawNarrativeRef(document, currentRaw.id);
  const itemRef = createSpaceNarrativeRef(document, "plain", "item", "item-remembered");
  const assessment: NarrativeAssessment = {
    id: "assessment-cross-session",
    kind: "ooc",
    status: "active",
    subject: "current_signal",
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    comparedStateVersion: document.narrative.version,
    turnId: answerContext.turnId,
    currentRefs: [currentRef],
    relatedRefs: [itemRef],
    witnesses: [{
      relation: "violates_constraint",
      dimension: "constraint",
      leftRefs: [itemRef],
      rightRefs: [currentRef],
      explanation: "The answer explicitly chooses whether the remembered rule remains in force.",
      sourceIds: [oldRaw.id, currentRaw.id],
      confidence: 0.99,
    }],
    sourceIds: [oldRaw.id, currentRaw.id],
    confidence: 0.99,
    dedupeKey: "ooc:cross-session",
    createdAt: 100,
  };
  engine.applyPatches(document, [{ op: "upsert_assessment", spaceId: "plain", assessment }]);
  const probe: ProbeRecord = {
    ...bareProbe({
      id: "probe-cross-session",
      sessionId: ownerContext.sessionId,
      actorId: ownerContext.actorId,
      actorKind: ownerContext.actorKind,
      recipientId: ownerContext.recipientId,
      expiresAt: 1_000,
    }),
    assessmentId: assessment.id,
    candidateRefs: [createSpaceNarrativeRef(document, "plain", "assessment", assessment.id)],
    sourceIds: [oldRaw.id, currentRaw.id],
  };
  engine.applyPatches(document, [{ op: "upsert_probe", spaceId: "plain", probe }]);
  return { document, engine, probe, assessment, answerObservation, answerContext };
}

function bareProbe(overrides: Partial<ProbeRecord> = {}): ProbeRecord {
  return {
    id: "probe-test",
    kind: "narrative_ambiguity",
    status: "pending",
    delivery: "after_response",
    sessionId: "session-1",
    question: "Which choice should be retained?",
    candidateRefs: [],
    sourceIds: ["raw-source"],
    confidence: 0.9,
    dedupeKey: "probe-test",
    createdAt: 1,
    expiresAt: 1_000,
    deliveredTurnId: "turn-probe",
    ...overrides,
  };
}
