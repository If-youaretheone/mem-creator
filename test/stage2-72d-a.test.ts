import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import {
  createRawNarrativeRef,
  createSpaceNarrativeRef,
} from "../src/core/narrative-assessments.js";
import type { MemoryDocument, NarrativeAssessment, ProbeRecord } from "../src/core/types.js";
import { materializeBeforeTurnDecision, parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

test("7.2-D2-A resolves a visible Probe into an atomic Choice history", () => {
  const { document, engine, context, observation, probe } = probeFixture();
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
      outcome: "dismiss",
      decision: "Defer this question without choosing between the alternatives.",
      sourceIndexes: [0],
      confidence: 0.98,
    }],
  });

  const decision = materializeBeforeTurnDecision(
    understanding,
    { document, observation },
    [],
  );
  const patches = decision.patches ?? [];
  const storyPatches = patches.filter((patch) =>
    patch.op === "upsert_choice" || patch.op === "upsert_probe" || patch.op === "upsert_assessment",
  );
  assert.deepEqual(storyPatches.map((patch) => patch.op), [
    "upsert_choice",
    "upsert_probe",
  ]);
  assert.equal(patches.some((patch) => patch.op === "upsert_narrative"), false);

  engine.applyPatches(document, patches);
  const state = document.narrative;
  assert.equal(state.choices.length, 1);
  assert.equal(state.choices[0]?.probeId, probe.id);
  assert.equal(state.choices[0]?.selectedRefs.some((ref) => ref.kind === "raw" && ref.id === "raw-current"), true);
  assert.equal(state.probes.find((candidate) => candidate.id === probe.id)?.status, "dismissed");
  assert.equal(state.assessments.find((candidate) => candidate.id === "assessment-ooc")?.status, "active");
  assert.equal(state.choices[0]?.assessmentIds[0], "assessment-ooc");
  assert.equal(context.turnId, observation.context.turnId);
});

test("7.2-D2-A completes a missing resolution from an explicit current exception", () => {
  const { document, engine, observation, probe } = probeFixture();
  const understanding = parseTurnUnderstanding({
    schemaVersion: 4,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    task: { relation: "continue", constraints: [], decisions: [], confidence: 0.99 },
    promptNotes: [],
    review: { intent: "none", includeEvidence: false, confidence: 0 },
    events: [],
    comparison: {
      status: "resolved_compatible",
      reason: "The user explicitly limits the conflicting request to this invocation.",
      confidence: 0.98,
      relatedRefIds: [],
      witnesses: [],
      expressionType: "exception",
      requestedScope: "current_invocation",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly limits the departure to this invocation." },
    },
    probeResolutions: [],
  });

  const decision = materializeBeforeTurnDecision(
    understanding,
    { document, observation },
    [],
  );
  const patches = decision.patches ?? [];
  assert.deepEqual(patches.map((patch) => patch.op), [
    "upsert_choice",
    "upsert_probe",
    "upsert_assessment",
  ]);
  assert.equal(patches.some((patch) => patch.op === "upsert_narrative"), false);

  engine.applyPatches(document, patches);
  assert.equal(document.narrative.choices.length, 1);
  assert.equal(document.narrative.choices[0]?.probeId, probe.id);
  assert.equal(document.narrative.choices[0]?.decision.includes("explicit exception"), true);
  assert.equal(document.narrative.probes[0]?.status, "resolved");
  assert.equal(document.narrative.assessments[0]?.status, "resolved");
  assert.equal(document.narrative.items.length, 1);
});

test("7.2-D2-A does not infer a Probe resolution from ordinary compatibility", () => {
  const { document, observation, probe } = probeFixture();
  const understanding = parseTurnUnderstanding({
    schemaVersion: 4,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    task: { relation: "continue", constraints: [], decisions: [], confidence: 0.99 },
    promptNotes: [],
    review: { intent: "none", includeEvidence: false, confidence: 0 },
    events: [],
    comparison: {
      status: "resolved_compatible",
      reason: "The current message is compatible with the published role.",
      confidence: 0.98,
      relatedRefIds: [],
      witnesses: [],
      expressionType: "assertion",
      requestedScope: "task",
      exemption: "none",
    },
    probeResolutions: [],
  });

  const decision = materializeBeforeTurnDecision(
    understanding,
    { document, observation },
    [],
  );
  const patches = decision.patches ?? [];
  assert.equal(patches.some((patch) => patch.op === "upsert_choice"), false);
  assert.equal(patches.some((patch) => patch.op === "upsert_probe"), false);
  assert.equal(patches.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(document.narrative.probes.find((candidate) => candidate.id === probe.id)?.status, "pending");
});

test("7.2-D2-A rejects undisclosed and low-confidence Probe resolutions without side effects", () => {
  for (const resolution of [
    {
      probeId: "fabricated-probe",
      outcome: "confirm" as const,
      decision: "Confirm the fabricated Probe.",
      sourceIndexes: [0],
      confidence: 1,
    },
    {
      probeId: "probe-ooc",
      outcome: "confirm" as const,
      decision: "Confirm the remembered interpretation.",
      sourceIndexes: [0],
      confidence: 0.2,
    },
  ]) {
    const { document, observation, probe } = probeFixture();
    const understanding = parseTurnUnderstanding({
      schemaVersion: 4,
      retrieval: { needed: false, queries: [] },
      memoryActions: [],
      roleProposals: [],
      task: { relation: "continue", constraints: [], decisions: [], confidence: 0.99 },
      promptNotes: [],
      review: { intent: "none", includeEvidence: false, confidence: 0 },
      events: [],
      probeResolutions: [{ ...resolution, probeId: resolution.probeId === "probe-ooc" ? probe.id : resolution.probeId }],
    });
    const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
    const patches = decision.patches ?? [];
    assert.equal(patches.some((patch) => patch.op === "upsert_choice"), false);
    assert.equal(patches.some((patch) => patch.op === "upsert_probe"), false);
    assert.equal(patches.some((patch) => patch.op === "upsert_assessment"), false);
  }
});

test("7.2-D2-A reject preserves the rejected narrative side in Choice history", () => {
  const { document, engine, observation, probe } = probeFixture();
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
      outcome: "reject",
      decision: "Reject the remembered interpretation for this choice.",
      sourceIndexes: [0],
      confidence: 0.98,
    }],
  });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  engine.applyPatches(document, decision.patches ?? []);
  const choice = document.narrative.choices[0];
  assert.ok(choice);
  assert.equal(choice.rejectedRefs.some((ref) => ref.kind === "item" && ref.id === "item-remembered-rule"), true);
  assert.equal(document.narrative.probes[0]?.status, "resolved");
  assert.equal(document.narrative.assessments[0]?.status, "resolved");
  assert.equal(document.narrative.probes[0]?.resolutionChoiceId, choice.id);
  assert.equal(document.narrative.assessments[0]?.resolutionChoiceId, choice.id);
});

test("7.2-D2-A profile mode ignores narrative Probe resolutions", () => {
  const { document, observation, probe } = probeFixture();
  const space = document.narrativeSpaces[0];
  assert.ok(space !== undefined);
  space.mode = "profile";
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
      decision: "Confirm the remembered interpretation.",
      sourceIndexes: [0],
      confidence: 1,
    }],
  });
  const decision = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const patches = decision.patches ?? [];
  assert.equal(patches.some((patch) =>
    patch.op === "upsert_choice" || patch.op === "upsert_probe" || patch.op === "upsert_assessment",
  ), false);
});

function probeFixture(): {
  document: MemoryDocument;
  engine: MemoryEngine;
  context: ReturnType<typeof makeContext>;
  observation: ReturnType<typeof makeObservation>;
  probe: ProbeRecord;
} {
  const context = makeContext({
    sessionId: "probe-session",
    turnId: "answer-turn",
    now: 1_700_000_000_100,
  });
  const observation = makeObservation({
    id: "answer-observation",
    content: "I will leave that question open for now.",
    context,
    timestamp: context.now,
  });
  const document = createEmptyMemoryDocument("user-1", context.now);
  const oldRaw = makeUnit({
    id: "raw-remembered",
    level: "raw",
    content: "The remembered rule says to keep the original format.",
    sourceIds: ["old-observation"],
    sessionId: "old-session",
    turnId: "old-turn",
    createdAt: context.now - 2,
    updatedAt: context.now - 2,
  });
  const currentRaw = makeUnit({
    id: "raw-current",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
    sessionId: context.sessionId,
    turnId: context.turnId,
    createdAt: context.now,
    updatedAt: context.now,
  });
  document.units.push(oldRaw, currentRaw);
  document.narrative.items.push({
    id: "item-remembered-rule",
    facet: "task_domain",
    statement: "Keep the original format for this work.",
    confidence: 0.95,
    authority: "explicit",
    sourceIds: [oldRaw.id],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: context.now - 2,
    updatedAt: context.now - 2,
  });
  const engine = new MemoryEngine(new JsonFileStore("unused-stage2-d2-a-store"), { now: () => context.now });
  const rawRef = createRawNarrativeRef(document, currentRaw.id);
  const itemRef = createSpaceNarrativeRef(document, "plain", "item", "item-remembered-rule");
  const assessment: NarrativeAssessment = {
    id: "assessment-ooc",
    kind: "ooc",
    status: "active",
    subject: "current_signal",
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    comparedStateVersion: document.narrative.version,
    turnId: context.turnId,
    currentRefs: [rawRef],
    relatedRefs: [itemRef],
    witnesses: [{
      relation: "violates_constraint",
      dimension: "constraint",
      leftRefs: [itemRef],
      rightRefs: [rawRef],
      explanation: "The current message needs a decision about the remembered rule.",
      sourceIds: [oldRaw.id, currentRaw.id],
      confidence: 0.95,
    }],
    sourceIds: [oldRaw.id, currentRaw.id],
    confidence: 0.95,
    dedupeKey: "ooc:plain:remembered-rule:current",
    createdAt: context.now - 1,
  };
  engine.applyPatches(document, [{ op: "upsert_assessment", spaceId: "plain", assessment }]);
  const probe: ProbeRecord = {
    id: "probe-ooc",
    kind: "narrative_conflict",
    status: "pending",
    delivery: "blocking",
    sessionId: context.sessionId,
    assessmentId: assessment.id,
    question: "Should the remembered rule remain in force?",
    candidateRefs: [createSpaceNarrativeRef(document, "plain", "assessment", assessment.id)],
    sourceIds: [oldRaw.id, currentRaw.id],
    confidence: 0.9,
    dedupeKey: "probe:ooc:plain:remembered-rule:current",
    createdAt: context.now - 1,
    expiresAt: context.now + 10_000,
    deliveredTurnId: "ooc-turn",
  };
  engine.applyPatches(document, [{ op: "upsert_probe", spaceId: "plain", probe }]);
  return { document, engine, context, observation, probe };
}
