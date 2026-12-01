import assert from "node:assert/strict";
import test from "node:test";

import { InvalidMemoryOperationError } from "../src/core/errors.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { deleteUnits } from "../src/core/memory-tape.js";
import {
  createRawNarrativeRef,
  createSpaceNarrativeRef,
} from "../src/core/narrative-assessments.js";
import { createNarrativeSpace, getNarrativeState } from "../src/core/narrative-spaces.js";
import type {
  MemoryDocument,
  NarrativeAssessment,
  NarrativeChoice,
  NarrativeItem,
  ProbeRecord,
} from "../src/core/types.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import {
  createEmptyMemoryDocument,
  migrateMemoryDocument,
  validateMemoryDocument,
} from "../src/storage/schema.js";
import { makeUnit } from "./helpers.js";

test("schema v5 to v7 initializes story-comparison collections and transition history", () => {
  const current = createEmptyMemoryDocument("user-1", 1);
  const v5 = structuredClone(current) as unknown as Record<string, unknown>;
  v5.schemaVersion = 5;
  const spaces = v5.narrativeSpaces as Array<{ state: Record<string, unknown> }>;
  const state = spaces[0]?.state;
  assert.ok(state !== undefined);
  delete state.assessments;
  delete state.probes;
  delete state.choices;

  const migrated = validateMemoryDocument(migrateMemoryDocument(v5), "user-1");
  assert.equal(migrated.schemaVersion, 10);
  assert.deepEqual(migrated.narrative.assessments, []);
  assert.deepEqual(migrated.narrative.probes, []);
  assert.deepEqual(migrated.narrative.choices, []);
  assert.deepEqual(migrated.narrative.transitions, []);
});

test("Assessment, ProbeRecord, and Choice form a traceable space-local history", () => {
  const { document, engine, raw } = comparisonDocument();
  const assessment = makeAssessment(document, raw.id);
  engine.applyPatches(document, [{ op: "upsert_assessment", spaceId: "plain", assessment }]);

  const probe = makeProbe(document, raw.id, assessment.id);
  engine.applyPatches(document, [{ op: "upsert_probe", spaceId: "plain", probe }]);

  const choice = makeChoice(document, raw.id, assessment.id, probe.id);
  engine.applyPatches(document, [{ op: "upsert_choice", spaceId: "plain", choice }]);
  validateMemoryDocument(document);

  assert.equal(document.narrative.assessments[0]?.witnesses[0]?.relation, "denies_published_fact");
  assert.equal(document.narrative.probes[0]?.assessmentId, assessment.id);
  assert.deepEqual(document.narrative.choices[0]?.assessmentIds, [assessment.id]);
  const spaces = new MemoryInspector().inspect(document, "spaces") as Array<{
    counts: Record<string, number>;
  }>;
  assert.equal(spaces[0]?.counts.assessments, 1);
  assert.equal(spaces[0]?.counts.probes, 1);
  assert.equal(spaces[0]?.counts.choices, 1);
  const inspected = new MemoryInspector().inspect(document, "assessments") as Array<typeof assessment & {
    readProjection: { lifecycle: string; effectiveState: string; freshness: string };
  }>;
  assert.deepEqual(inspected.map(({ readProjection: _projection, ...value }) => value), [assessment]);
  assert.equal(inspected[0]?.readProjection.lifecycle, "active");
  assert.equal(inspected[0]?.readProjection.effectiveState, "active");
  assert.ok(["fresh", "stale", "unknown"].includes(inspected[0]?.readProjection.freshness ?? ""));

  engine.applyPatches(document, [{
    op: "upsert_assessment",
    assessment: {
      ...assessment,
      status: "resolved",
      resolvedAt: 40,
      resolutionChoiceId: choice.id,
    },
  }, {
    op: "upsert_probe",
    probe: {
      ...probe,
      status: "resolved",
      resolvedAt: 40,
      resolutionChoiceId: choice.id,
    },
  }]);
  validateMemoryDocument(document);
  assert.equal(document.narrative.assessments[0]?.status, "resolved");
  assert.equal(document.narrative.assessments[0]?.witnesses.length, 1);
  assert.equal(document.narrative.probes[0]?.status, "resolved");
});

test("live comparison writes reject stale versions, bad hashes, fabricated IDs, and cross-space refs", () => {
  const malformedFixture = comparisonDocument();
  const withoutWitness = makeAssessment(malformedFixture.document, malformedFixture.raw.id, "no-witness");
  withoutWitness.witnesses = [];
  assert.throws(
    () => malformedFixture.engine.applyPatches(malformedFixture.document, [{
      op: "upsert_assessment",
      assessment: withoutWitness,
    }]),
    /must include a conflict witness/u,
  );
  const withoutCurrentRaw = makeAssessment(
    malformedFixture.document,
    malformedFixture.raw.id,
    "no-current-raw",
  );
  withoutCurrentRaw.currentRefs = [...withoutCurrentRaw.relatedRefs];
  assert.throws(
    () => malformedFixture.engine.applyPatches(malformedFixture.document, [{
      op: "upsert_assessment",
      assessment: withoutCurrentRaw,
    }]),
    /must anchor the current Raw/u,
  );

  const staleFixture = comparisonDocument();
  const stale = makeAssessment(staleFixture.document, staleFixture.raw.id);
  staleFixture.engine.applyPatches(staleFixture.document, [{
    op: "upsert_task",
    spaceId: "plain",
    task: {
      id: "task-newer",
      application: "coding",
      title: "Newer state",
      status: "active",
      narrativeRole: "mainline",
      summary: "Newer state",
      epochId: "epoch-newer",
      sourceIds: [staleFixture.raw.id],
      updatedAt: 2,
    },
  }]);
  assert.throws(
    () => staleFixture.engine.applyPatches(staleFixture.document, [{
      op: "upsert_assessment",
      spaceId: "plain",
      assessment: stale,
    }]),
    /stale state version/u,
  );

  const invalidFixture = comparisonDocument();
  const badHash = makeAssessment(invalidFixture.document, invalidFixture.raw.id, "bad-hash");
  badHash.relatedRefs[0] = { ...badHash.relatedRefs[0]!, contentHash: "not-the-disclosed-hash" };
  assert.throws(
    () => invalidFixture.engine.applyPatches(invalidFixture.document, [{
      op: "upsert_assessment",
      assessment: badHash,
    }]),
    /stale content hash/u,
  );
  const fabricated = makeAssessment(invalidFixture.document, invalidFixture.raw.id, "fabricated");
  fabricated.relatedRefs[0] = { ...fabricated.relatedRefs[0]!, id: "fabricated-item" };
  assert.throws(
    () => invalidFixture.engine.applyPatches(invalidFixture.document, [{
      op: "upsert_assessment",
      assessment: fabricated,
    }]),
    /was not found/u,
  );

  invalidFixture.document.narrativeSpaces.push(createNarrativeSpace("user-1", {
    id: "ddp",
    protocolId: "ddp",
    now: 1,
  }));
  getNarrativeState(invalidFixture.document, "ddp").items.push({
    ...profileItem(invalidFixture.raw.id),
    id: "ddp-item",
  });
  const crossSpace = makeAssessment(invalidFixture.document, invalidFixture.raw.id, "cross-space");
  crossSpace.relatedRefs = [createSpaceNarrativeRef(
    invalidFixture.document,
    "ddp",
    "item",
    "ddp-item",
  )];
  crossSpace.witnesses[0]!.leftRefs = crossSpace.relatedRefs;
  assert.throws(
    () => invalidFixture.engine.applyPatches(invalidFixture.document, [{
      op: "upsert_assessment",
      spaceId: "plain",
      assessment: crossSpace,
    }]),
    /crosses from 'plain' into 'ddp'/u,
  );
});

test("active assessments and pending probes are deduplicated, and profile rejects story objects", () => {
  const fixture = comparisonDocument();
  const first = makeAssessment(fixture.document, fixture.raw.id);
  fixture.engine.applyPatches(fixture.document, [{ op: "upsert_assessment", assessment: first }]);
  const duplicate = makeAssessment(fixture.document, fixture.raw.id, "assessment-duplicate");
  assert.throws(
    () => fixture.engine.applyPatches(fixture.document, [{ op: "upsert_assessment", assessment: duplicate }]),
    /dedupe key/u,
  );

  const firstProbe = makeProbe(fixture.document, fixture.raw.id, first.id);
  fixture.engine.applyPatches(fixture.document, [{ op: "upsert_probe", probe: firstProbe }]);
  const duplicateProbe = makeProbe(fixture.document, fixture.raw.id, first.id, "probe-duplicate");
  assert.throws(
    () => fixture.engine.applyPatches(fixture.document, [{ op: "upsert_probe", probe: duplicateProbe }]),
    /dedupe key/u,
  );

  const choice = makeChoice(fixture.document, fixture.raw.id, first.id, firstProbe.id);
  const profile = comparisonDocument("profile");
  for (const patch of [
    { op: "upsert_assessment" as const, assessment: first },
    { op: "upsert_probe" as const, probe: firstProbe },
    { op: "upsert_choice" as const, choice },
  ]) {
    assert.throws(
      () => profile.engine.applyPatches(profile.document, [patch]),
      InvalidMemoryOperationError,
    );
  }
});

test("source deletion stales Assessment and Choice and expires only the pending Probe", () => {
  const { document, engine, raw } = comparisonDocument();
  const assessment = makeAssessment(document, raw.id);
  engine.applyPatches(document, [{ op: "upsert_assessment", assessment }]);
  const probe = makeProbe(document, raw.id, assessment.id);
  engine.applyPatches(document, [{ op: "upsert_probe", probe }]);
  const choice = makeChoice(document, raw.id, assessment.id, probe.id);
  engine.applyPatches(document, [{ op: "upsert_choice", choice }]);

  const deleted = deleteUnits(document, { ids: [raw.id] }, 50);
  assert.ok(deleted.staleNarrativeIds.includes(assessment.id));
  assert.ok(deleted.staleNarrativeIds.includes(probe.id));
  assert.ok(deleted.staleNarrativeIds.includes(choice.id));
  assert.equal(document.narrative.assessments[0]?.status, "stale");
  assert.equal(document.narrative.probes[0]?.status, "expired");
  assert.equal(document.narrative.probes[0]?.expiresAt, 50);
  assert.equal(document.narrative.choices[0]?.status, "stale");
});

function comparisonDocument(mode: "profile" | "narrative" = "narrative") {
  const document = createEmptyMemoryDocument("user-1", 1, { mode });
  const rememberedRaw = makeUnit({
    id: "raw-remembered",
    entityId: "user-1",
    level: "raw",
    content: "Remember this as a standing rule: never use metaphors in explanations.",
    sourceIds: ["observation-remembered"],
    sessionId: "session-remembered",
    turnId: "turn-remembered",
  });
  const raw = makeUnit({
    id: "raw-current",
    entityId: "user-1",
    level: "raw",
    content: "I have always wanted metaphors in every explanation; there was never a no-metaphor rule.",
    sourceIds: ["observation-current"],
    sessionId: "session-current",
    turnId: "turn-current",
  });
  document.units.push(rememberedRaw, raw);
  document.narrative.items.push(profileItem(rememberedRaw.id));
  return {
    document,
    raw,
    engine: new MemoryEngine(new JsonFileStore("unused-narrative-assessment-store"), { now: () => 10 }),
  };
}

function profileItem(sourceId: string): NarrativeItem {
  return {
    id: "item-no-metaphor-rule",
    facet: "negative_constraint",
    statement: "Never use metaphors in explanations",
    confidence: 0.96,
    authority: "confirmed",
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

function makeAssessment(
  document: MemoryDocument,
  rawId: string,
  id = "assessment-ooc",
): NarrativeAssessment {
  const rawRef = createRawNarrativeRef(document, rawId);
  const itemRef = createSpaceNarrativeRef(document, "plain", "item", "item-no-metaphor-rule");
  const state = getNarrativeState(document, "plain");
  return {
    id,
    kind: "ooc",
    status: "active",
    subject: "current_signal",
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    comparedStateVersion: state.version,
    turnId: "turn-current",
    taskId: "task-current",
    currentRefs: [rawRef],
    relatedRefs: [itemRef],
    witnesses: [{
      relation: "denies_published_fact",
      dimension: "constraint",
      leftRefs: [itemRef],
      rightRefs: [rawRef],
      explanation: "The current claim denies that the published no-metaphor choice ever existed.",
      sourceIds: ["raw-remembered", rawId],
      confidence: 0.97,
    }],
    sourceIds: ["raw-remembered", rawId],
    confidence: 0.97,
    dedupeKey: "ooc:plain:no-metaphor-rule:current",
    createdAt: 10,
  };
}

function makeProbe(
  document: MemoryDocument,
  rawId: string,
  assessmentId: string,
  id = "probe-ooc",
): ProbeRecord {
  return {
    id,
    kind: "narrative_conflict",
    status: "pending",
    delivery: "after_response",
    sessionId: "session-current",
    taskId: "task-current",
    actorId: "primary",
    actorKind: "primary",
    assessmentId,
    question: "Are you changing the earlier no-metaphor rule now, or saying that choice never happened?",
    candidateRefs: [createSpaceNarrativeRef(document, "plain", "assessment", assessmentId)],
    sourceIds: ["raw-remembered", rawId],
    confidence: 0.8,
    dedupeKey: "probe:plain:no-metaphor-rule:current",
    createdAt: 20,
    expiresAt: 200,
    deliveredTurnId: "turn-current",
  };
}

function makeChoice(
  document: MemoryDocument,
  rawId: string,
  assessmentId: string,
  probeId: string,
): NarrativeChoice {
  let choiceRaw = document.units.find((unit) => unit.id === "raw-choice");
  if (choiceRaw === undefined) {
    choiceRaw = makeUnit({
      id: "raw-choice",
      entityId: document.entityId,
      level: "raw",
      content: "The earlier no-metaphor choice did happen; I am changing it now for future answers.",
      sourceIds: ["observation-choice"],
      sessionId: "session-current",
      turnId: "turn-choice",
    });
    document.units.push(choiceRaw);
  }
  return {
    id: "choice-replace-boundary",
    status: "active",
    scope: "entity",
    turnId: "turn-choice",
    assessmentIds: [assessmentId],
    probeId,
    decision: "The user acknowledged the earlier choice and replaced it from this turn onward.",
    selectedRefs: [
      createRawNarrativeRef(document, choiceRaw.id),
      createSpaceNarrativeRef(document, "plain", "assessment", assessmentId),
    ],
    rejectedRefs: [],
    sourceIds: ["raw-remembered", rawId, choiceRaw.id],
    confidence: 1,
    createdAt: 30,
  };
}
