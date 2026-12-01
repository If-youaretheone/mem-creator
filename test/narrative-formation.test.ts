import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { createRawNarrativeRef, createSpaceNarrativeRef } from "../src/core/narrative-assessments.js";
import { materializeNarrativeFormation } from "../src/core/narrative-formation.js";
import { narrativeItemEffectiveState, narrativeCandidateReason } from "../src/core/narrative-roles.js";
import type { NarrativeFormationProposal, TaskState } from "../src/core/types.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeUnit } from "./helpers.js";

test("an explicit L1 statement publishes directly from grounded Raw", () => {
  const { document, engine } = setup();
  const result = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, result.patches);

  assert.equal(result.item?.status, "published");
  assert.deepEqual(result.item?.sourceIds, ["raw-1"]);
  assert.equal(document.units.filter((unit) => unit.level !== "raw").length, 0);
});

test("formation retains a real definition boundary but drops one that negates its governed role", () => {
  const { document, engine } = setup();
  const result = materializeNarrativeFormation(document, context(), proposal({
    statement: "When there are two or more actual options, compare the important differences before I decide.",
    authority: "explicit",
    basis: "explicit_statement",
    governingAxes: ["comparison_process", "decision_authority"],
    exclusions: [
      {
        kind: "definitional",
        statement: "This does not apply when there is only one actual option.",
        axis: "option_count",
      },
      {
        kind: "definitional",
        statement: "This does not apply when someone else decides for me.",
        axis: "decision_authority",
      },
    ],
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, result.patches);

  assert.equal(result.item?.status, "published");
  assert.deepEqual(result.item?.exclusions, [{
    kind: "definitional",
    statement: "This does not apply when there is only one actual option.",
    axis: "option_count",
  }]);
  assert.match(result.warnings.join("\n"), /dropped 1 definition exclusion/u);
});

test("an inferred pattern creates Phenomenon evidence and a hidden candidate", () => {
  const { document, engine } = setup();
  const result = materializeNarrativeFormation(document, context(), proposal({
    basis: "observed_pattern",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, result.patches);

  const evidence = document.units.find((unit) => unit.level === "phenomenon");
  assert.ok(evidence !== undefined);
  assert.deepEqual(evidence.sourceIds, ["raw-1"]);
  assert.equal(result.item?.status, "candidate");
  assert.deepEqual(result.item?.sourceIds, [evidence.id]);
  const view = engine.buildView(document, {
    context: context(),
    queries: [],
    visibleSourceIds: [],
  });
  assert.deepEqual(view.narrative, []);
});

test("an explicit L2 without a grounded expiry remains a candidate", () => {
  const { document } = setup();
  const result = materializeNarrativeFormation(document, context(), proposal({
    facet: "stage_state",
    statement: "The user is in a focused phase",
    authority: "explicit",
    basis: "explicit_statement",
    scope: "application",
  }), { taskId: "task-1", now: NOW });

  assert.equal(result.item?.status, "candidate");
  assert.match(result.warnings[0] ?? "", /requires expiresAt/u);
});

test("an exact repeated rule reuses its identity and retains both Raw sources", () => {
  const { document, engine } = setup();
  const first = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
    sourceIds: ["raw-1"],
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, first.patches);

  document.units.push(makeUnit({
    id: "raw-2",
    level: "raw",
    sourceIds: ["observation-2"],
  }));
  const duplicate = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
    sourceIds: ["raw-2"],
  }), { taskId: "task-1", now: NOW + 1 });

  engine.applyPatches(document, duplicate.patches);
  assert.equal(duplicate.item?.id, first.item?.id);
  assert.deepEqual(duplicate.warnings, []);
  assert.equal(document.narrative.items.length, 1);
  assert.deepEqual(document.narrative.items[0]?.sourceIds, ["raw-1", "raw-2"]);
  assert.equal(document.units.filter((unit) => unit.level === "raw").length, 2);
  const unchanged = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit", basis: "explicit_statement", sourceIds: ["raw-2"],
  }), { taskId: "task-1", now: NOW + 2 });
  assert.deepEqual(unchanged.patches, []);
  assert.equal(unchanged.item?.id, first.item?.id);
});

test("an explicit proposal without publication authority remains a candidate", () => {
  const { document } = setup();
  const result = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW, allowPublication: false });

  assert.equal(result.item?.status, "candidate");
  assert.equal(result.item?.authority, "explicit");
});

test("a candidate evolution is stored independently without replacing the published target", () => {
  const { document, engine } = setup();
  const original = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, original.patches);
  assert.ok(original.item !== undefined);

  document.units.push(makeUnit({ id: "raw-2", level: "raw", sourceIds: ["observation-2"] }));
  const draft = materializeNarrativeFormation(document, context(), proposal({
    action: "supersede",
    targetItemId: original.item.id,
    statement: "Prefer concise answers only after checking the important evidence",
    authority: "explicit",
    basis: "explicit_statement",
    sourceIds: ["raw-2"],
  }), {
    taskId: "task-1",
    now: NOW + 1,
    allowPublication: false,
    allowUnpublishedEvolutionCandidate: true,
  });
  engine.applyPatches(document, draft.patches);

  assert.equal(draft.item?.status, "candidate");
  assert.equal(draft.item?.statement, "Prefer concise answers only after checking the important evidence");
  assert.equal(document.narrative.items.length, 2);
  assert.equal(document.narrative.items.find((item) => item.id === original.item?.id)?.status, "published");
  assert.equal(document.narrative.transitions.length, 0);
});

test("cross-task evidence reinforces one L4 candidate without fuzzy merging", () => {
  const { document, engine } = setup();
  const first = materializeNarrativeFormation(document, context(), proposal({
    facet: "transfer_preference",
    statement: "Prefer contract-first implementation",
    basis: "cross_task_abstraction",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, first.patches);
  const candidate = first.item;
  assert.ok(candidate !== undefined);

  document.units.push(makeUnit({
    id: "raw-2",
    level: "raw",
    sourceIds: ["observation-2"],
    taskId: "task-2",
    scope: "task",
    scopeId: "task-2",
  }));
  const second = materializeNarrativeFormation(document, context(), proposal({
    action: "reinforce",
    targetItemId: candidate.id,
    facet: "transfer_preference",
    statement: candidate.statement,
    basis: "cross_task_abstraction",
    sourceIds: ["raw-2"],
  }), { taskId: "task-2", now: NOW + 1 });
  engine.applyPatches(document, second.patches);

  assert.equal(document.narrative.items.length, 1);
  assert.equal(second.item?.status, "published");
  assert.deepEqual(second.item?.supportingTaskIds.sort(), ["task-1", "task-2"]);
});

test("an invalid evolution target is rejected without touching other layers", () => {
  const { document } = setup();
  const result = materializeNarrativeFormation(document, context(), proposal({
    action: "supersede",
    targetItemId: "invented-item",
  }), { taskId: "task-1", now: NOW });

  assert.deepEqual(result.patches, []);
  assert.match(result.warnings[0] ?? "", /unavailable target/u);
  assert.equal(document.narrative.items.length, 0);
});

test("explicit supersession replaces the current profile value without retaining a stale role", () => {
  const { document, engine } = setup();
  const original = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, original.patches);
  assert.ok(original.item !== undefined);

  const replacement = materializeNarrativeFormation(document, context(), proposal({
    action: "supersede",
    targetItemId: original.item.id,
    statement: "Prefer concise answers unless detail is requested",
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW + 1 });
  engine.applyPatches(document, replacement.patches);

  assert.equal(document.narrative.items.find((item) => item.id === original.item?.id)?.revision, 2);
  assert.equal(replacement.item?.status, "published");
  assert.equal(replacement.item?.statement, "Prefer concise answers unless detail is requested");
  assert.deepEqual(document.narrative.items.map((item) => item.id), [replacement.item?.id]);
  assert.equal(document.narrative.transitions.length, 1);
});

test("same-position same-statement supersession reinforces evidence without revision or transition", () => {
  const { document, engine } = setup();
  const original = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, original.patches);
  assert.ok(original.item !== undefined);

  document.units.push(makeUnit({
    id: "raw-2",
    level: "raw",
    sourceIds: ["observation-2"],
  }));
  const repeated = materializeNarrativeFormation(document, context(), proposal({
    action: "supersede",
    targetItemId: original.item.id,
    statement: "  Prefer   concise answers  ",
    authority: "explicit",
    basis: "explicit_statement",
    sourceIds: ["raw-2"],
  }), { taskId: "task-1", now: NOW + 1 });
  engine.applyPatches(document, repeated.patches);

  assert.equal(document.narrative.items[0]?.revision, 1);
  assert.deepEqual(document.narrative.items[0]?.sourceIds.sort(), ["raw-1", "raw-2"]);
  assert.deepEqual(document.narrative.transitions, []);
  assert.equal(repeated.patches.some((candidate) => candidate.op === "replace_narrative"), false);
});

test("an explicit reframe changes narrative function only through an exact active target", () => {
  const { document, engine } = setup();
  const local = materializeNarrativeFormation(document, context(), proposal({
    facet: "task_domain",
    statement: "Offer two alternatives in this task",
    authority: "explicit",
    basis: "explicit_statement",
    scope: "task",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, local.patches);
  assert.ok(local.item !== undefined);

  document.units.push(makeUnit({
    id: "raw-2",
    level: "raw",
    sourceIds: ["observation-2"],
  }));
  const reframed = materializeNarrativeFormation(document, context(), proposal({
    action: "reframe",
    targetItemId: local.item.id,
    facet: "long_term_preference",
    statement: "Prefer seeing two alternatives before choosing",
    roleReason: "The user explicitly says this is their general way of choosing, not a local task rule.",
    authority: "explicit",
    basis: "explicit_statement",
    scope: "entity",
    sourceIds: ["raw-2"],
  }), { taskId: "task-1", now: NOW + 1 });
  engine.applyPatches(document, reframed.patches);

  assert.equal(document.narrative.items.length, 1);
  assert.equal(document.narrative.items[0]?.facet, "long_term_preference");
  assert.equal(document.narrative.items[0]?.statement, "Prefer seeing two alternatives before choosing");
  assert.equal(document.narrative.items.some((item) => item.id === local.item?.id), true);
  assert.equal(document.narrative.items[0]?.revision, 2);
  assert.equal(document.narrative.transitions.length, 1);
});

test("narrative replacement keeps one current item and records a transition", () => {
  const { document, engine } = setup();
  const original = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, original.patches);
  assert.ok(original.item !== undefined);
  document.units.push(makeUnit({ id: "raw-2", level: "raw", sourceIds: ["observation-2"] }));

  const replacement = materializeNarrativeFormation(document, context(), proposal({
    action: "supersede",
    targetItemId: original.item.id,
    statement: "Prefer concise answers unless detail is requested",
    authority: "explicit",
    basis: "explicit_statement",
    sourceIds: ["raw-2"],
  }), { taskId: "task-1", now: NOW + 1 });
  engine.applyPatches(document, replacement.patches);

  assert.equal(document.narrative.items.length, 1);
  assert.equal(document.narrative.items[0]?.id, original.item.id);
  assert.equal(document.narrative.items[0]?.revision, 2);
  assert.equal(document.narrative.transitions.length, 1);
  assert.equal(document.narrative.transitions[0]?.profileItemId, original.item.id);
  assert.equal(document.narrative.transitions[0]?.before.revision, 1);
  assert.equal(document.narrative.transitions[0]?.after.revision, 2);
});

test("revoking a published narrative keeps a revisioned before/after transition", () => {
  const { document, engine } = setup();
  const original = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, original.patches);
  assert.ok(original.item !== undefined);

  const revoked = materializeNarrativeFormation(document, context(), proposal({
    action: "revoke",
    targetItemId: original.item.id,
    statement: original.item.statement,
    authority: "explicit",
    basis: "negative_feedback",
  }), { taskId: "task-1", now: NOW + 1 });
  engine.applyPatches(document, revoked.patches);

  const current = document.narrative.items[0];
  const transition = document.narrative.transitions[0];
  assert.equal(current?.status, "revoked");
  assert.equal(current?.revision, 2);
  assert.equal(revoked.patches.some((patch) => patch.op === "replace_narrative" && patch.evolution === "revoke"), true);
  assert.equal(transition?.evolution, "revoke");
  assert.equal(transition?.before.revision, 1);
  assert.equal(transition?.after.revision, 2);
  assert.equal(transition?.before.status, "published");
  assert.equal(transition?.after.status, "revoked");
  assert.equal(transition?.before.statement, original.item.statement);
  assert.equal(transition?.after.statement, original.item.statement);
});

test("replacement invalidates only derived objects that explicitly reference the item", () => {
  const { document, engine } = setup();
  const original = materializeNarrativeFormation(document, context(), proposal({
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, original.patches);
  assert.ok(original.item !== undefined);

  const itemRef = createSpaceNarrativeRef(document, "plain", "item", original.item.id);
  const rawRef = createRawNarrativeRef(document, "raw-1");
  document.narrative.assessments.push({
    id: "assessment-dependent",
    kind: "ooc",
    status: "active",
    subject: "current_signal",
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    comparedStateVersion: document.narrative.version,
    turnId: "turn-dependent",
    taskId: "task-1",
    currentRefs: [itemRef],
    relatedRefs: [],
    witnesses: [],
    sourceIds: ["raw-1"],
    confidence: 1,
    dedupeKey: "assessment-dependent",
    createdAt: NOW,
  });
  document.narrative.assessments.push({
    id: "assessment-raw-only",
    kind: "ooc",
    status: "active",
    subject: "current_signal",
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    comparedStateVersion: document.narrative.version,
    turnId: "turn-raw-only",
    taskId: "task-1",
    currentRefs: [rawRef],
    relatedRefs: [],
    witnesses: [],
    sourceIds: ["raw-1"],
    confidence: 1,
    dedupeKey: "assessment-raw-only",
    createdAt: NOW,
  });
  document.narrative.probes.push({
    id: "probe-dependent",
    kind: "narrative_conflict",
    status: "pending",
    delivery: "after_response",
    sessionId: "session-1",
    taskId: "task-1",
    actorId: "primary",
    actorKind: "primary",
    question: "Which rule applies?",
    candidateRefs: [itemRef],
    sourceIds: ["raw-1"],
    confidence: 1,
    dedupeKey: "probe-dependent",
    createdAt: NOW,
    expiresAt: NOW + 1000,
    deliveredTurnId: "turn-dependent",
  });
  document.narrative.choices.push({
    id: "choice-dependent",
    status: "active",
    scope: "entity",
    turnId: "turn-dependent",
    taskId: "task-1",
    assessmentIds: ["assessment-dependent"],
    decision: "Use the referenced rule.",
    selectedRefs: [itemRef],
    rejectedRefs: [],
    sourceIds: ["raw-1"],
    confidence: 1,
    createdAt: NOW,
  });

  const replacement = materializeNarrativeFormation(document, context(), proposal({
    action: "supersede",
    targetItemId: original.item.id,
    statement: "Prefer concise answers unless detail is requested",
    authority: "explicit",
    basis: "explicit_statement",
  }), { taskId: "task-1", now: NOW + 1 });
  engine.applyPatches(document, replacement.patches);

  assert.equal(document.narrative.assessments.find((item) => item.id === "assessment-dependent")?.status, "stale");
  assert.equal(document.narrative.probes.find((item) => item.id === "probe-dependent")?.status, "expired");
  assert.equal(document.narrative.choices.find((item) => item.id === "choice-dependent")?.status, "stale");
  assert.equal(document.narrative.assessments.find((item) => item.id === "assessment-raw-only")?.status, "active");
});

test("profile mode preserves complete accepted-change history without story machinery", () => {
  const document = createEmptyMemoryDocument("profile-user", NOW, { mode: "profile" });
  const engine = new MemoryEngine(new JsonFileStore("unused-profile-store"));
  document.units.push(makeUnit({ id: "profile-raw-1", level: "raw", sourceIds: ["profile-observation-1"] }));
  const first = materializeNarrativeFormation(document, context(), proposal({
    sourceIds: ["profile-raw-1"],
    authority: "explicit",
    basis: "explicit_statement",
  }), { now: NOW });
  engine.applyPatches(document, first.patches);
  document.units.push(makeUnit({ id: "profile-raw-2", level: "raw", sourceIds: ["profile-observation-2"] }));
  const second = materializeNarrativeFormation(document, context(), proposal({
    action: "supersede",
    targetItemId: first.item?.id,
    sourceIds: ["profile-raw-2"],
    statement: "Prefer concise answers unless detail is requested",
    authority: "explicit",
    basis: "explicit_statement",
  }), { now: NOW + 1 });
  engine.applyPatches(document, second.patches);
  assert.equal(document.narrative.items.length, 1);
  assert.equal(document.narrative.items[0]?.revision, 2);
  assert.equal(document.narrative.transitions.length, 1);
  assert.deepEqual(document.narrative.transitions[0]?.before.item, first.item);
  assert.deepEqual(document.narrative.transitions[0]?.after.item, second.item);
});

test("reframe without a narrative-function reason has no side effect", () => {
  const { document, engine } = setup();
  const local = materializeNarrativeFormation(document, context(), proposal({
    facet: "task_domain",
    statement: "Offer two alternatives in this task",
    authority: "explicit",
    basis: "explicit_statement",
    scope: "task",
  }), { taskId: "task-1", now: NOW });
  engine.applyPatches(document, local.patches);
  assert.ok(local.item !== undefined);

  const rejected = materializeNarrativeFormation(document, context(), proposal({
    action: "reframe",
    targetItemId: local.item.id,
    facet: "long_term_preference",
    statement: "Prefer seeing two alternatives before choosing",
    authority: "explicit",
    basis: "explicit_statement",
    scope: "entity",
  }), { taskId: "task-1", now: NOW + 1 });

  assert.deepEqual(rejected.patches, []);
  assert.match(rejected.warnings[0] ?? "", /requires a protocol-owned role reason/u);
  assert.equal(document.narrative.items[0]?.facet, "task_domain");
});

for (const facet of ["long_term_preference", "stage_state", "task_domain", "transfer_preference", "negative_constraint"] as const) {
  test(`clear ${facet} repetition preserves its role, scope, revision and adds sources`, () => {
    const { document, engine } = setup();
    const rule = proposal({ facet, authority: "explicit", basis: "explicit_statement",
      scope: facet === "task_domain" ? "task" : "entity",
      ...(facet === "stage_state" ? { expiresAt: NOW + 10_000 } : {}) });
    const first = materializeNarrativeFormation(document, context(), rule, { taskId: "task-1" });
    engine.applyPatches(document, first.patches);
    document.units.push(makeUnit({ id: "raw-again", level: "raw", sourceIds: ["obs-again"] }));
    const repeated = materializeNarrativeFormation(document, context(), { ...rule, sourceIds: ["raw-again"] }, { taskId: "task-1" });
    engine.applyPatches(document, repeated.patches);
    assert.equal(document.narrative.items.length, 1);
    assert.equal(repeated.item?.id, first.item?.id);
    assert.equal(repeated.item?.revision, 1);
    assert.equal(repeated.item?.status, "published");
    assert.equal(repeated.item?.scopeId, first.item?.scopeId);
    assert.deepEqual(repeated.item?.sourceIds, ["raw-1", "raw-again"]);
  });
}

test("an exact disclosed paraphrase reinforces canonical meaning; independent similar text stays separate", () => {
  const { document, engine } = setup();
  const first = materializeNarrativeFormation(document, context(), proposal({ authority: "explicit", basis: "explicit_statement" }));
  engine.applyPatches(document, first.patches);
  document.units.push(makeUnit({ id: "raw-again", level: "raw", sourceIds: ["obs-again"] }));
  const repeated = materializeNarrativeFormation(document, context(), proposal({ action: "reinforce",
    targetItemId: first.item!.id, statement: "Start with the short explanation", sourceIds: ["raw-again"],
    authority: "explicit", basis: "explicit_statement" }));
  engine.applyPatches(document, repeated.patches);
  assert.equal(repeated.item?.statement, first.item?.statement);
  assert.equal(repeated.item?.id, first.item?.id);
  const independent = materializeNarrativeFormation(document, context(), proposal({
    statement: "Prefer concise code comments", sourceIds: ["raw-again"], authority: "explicit", basis: "explicit_statement" }));
  engine.applyPatches(document, independent.patches);
  assert.equal(document.narrative.items.length, 2);
  const wrongScope = materializeNarrativeFormation(document, context(), proposal({ action: "reinforce",
    targetItemId: first.item!.id, scope: "application" }));
  assert.deepEqual(wrongScope.patches, []);
});

for (const reason of ["user_hold", "unknown", "unresolved_change", "evidence_insufficient"] as const) {
  test(`additional explicit evidence respects candidate reason ${reason}`, () => {
    const { document, engine } = setup();
    const first = materializeNarrativeFormation(document, context(), proposal(), { taskId: "task-1", allowPublication: false });
    engine.applyPatches(document, first.patches);
    const item = document.narrative.items[0]!;
    if (reason === "user_hold") item.adoptionHold = { reason: "Consider this later", sourceIds: ["raw-1"] };
    else if (reason === "unknown") delete item.candidateReason;
    else item.candidateReason = reason;
    document.units.push(makeUnit({ id: "raw-explicit", level: "raw", sourceIds: ["obs-explicit"] }));
    const second = materializeNarrativeFormation(document, context(), proposal({ action: "reinforce",
      targetItemId: item.id, authority: "explicit", basis: "explicit_statement", sourceIds: ["raw-explicit"] }));
    engine.applyPatches(document, second.patches);
    assert.equal(second.item?.status, reason === "evidence_insufficient" ? "published" : "candidate");
    if (reason !== "evidence_insufficient") assert.equal(narrativeCandidateReason(second.item!), reason);
    assert.equal(document.narrative.items.length, 1);
    assert.equal(document.units.filter((unit) => unit.level === "raw").length, 2);
  });
}

test("L2 gains a grounded expiry, expires without implicit renewal, then reuses identity on explicit renewal", () => {
  const { document, engine } = setup();
  const rule = proposal({ facet: "stage_state", scope: "application", authority: "explicit", basis: "explicit_statement" });
  const first = materializeNarrativeFormation(document, context(), rule);
  engine.applyPatches(document, first.patches);
  assert.equal(first.item?.status, "candidate");
  assert.equal(first.item?.adoptionHold, undefined, "A missing expiry does not mean the user deferred adoption");
  const pastDeadline = materializeNarrativeFormation(document, context(), { ...rule, expiresAt: NOW - 1 });
  assert.deepEqual(pastDeadline.patches, []);
  assert.match(pastDeadline.warnings.join(" "), /validity period has already ended/u);
  assert.doesNotMatch(pastDeadline.warnings.join(" "), /requires a grounded current explicit instruction/u);
  const publish = materializeNarrativeFormation(document, context(), { ...rule, expiresAt: NOW + 100 });
  engine.applyPatches(document, publish.patches);
  assert.equal(publish.item?.status, "published");
  assert.equal(narrativeItemEffectiveState(publish.item!, NOW + 101), "expired");
  document.units.push(makeUnit({ id: "raw-later", level: "raw", sourceIds: ["obs-later"] }));
  const repeated = materializeNarrativeFormation(document, { ...context(), now: NOW + 101 }, { ...rule, sourceIds: ["raw-later"] });
  engine.applyPatches(document, repeated.patches);
  assert.equal(repeated.item?.expiresAt, NOW + 100);
  assert.equal(narrativeItemEffectiveState(repeated.item!, NOW + 101), "expired");
  const forbidden = materializeNarrativeFormation(document, { ...context(), now: NOW + 102 },
    { ...rule, authority: "inferred", expiresAt: NOW + 200 });
  assert.deepEqual(forbidden.patches, []);
  const renewed = materializeNarrativeFormation(document, { ...context(), now: NOW + 102 }, { ...rule, expiresAt: NOW + 200, sourceIds: ["raw-later"] });
  engine.applyPatches(document, renewed.patches);
  assert.equal(renewed.item?.id, first.item?.id);
  assert.equal(narrativeItemEffectiveState(renewed.item!, NOW + 102), "effective");
});

test("L3 stored publication does not imply effectiveness after its Task freezes or disappears", () => {
  const { document, engine } = setup();
  const result = materializeNarrativeFormation(document, context(), proposal({
    facet: "task_domain", scope: "task", authority: "explicit", basis: "explicit_statement" }));
  engine.applyPatches(document, result.patches);
  assert.equal(narrativeItemEffectiveState(result.item!, NOW, document.narrative.tasks), "effective");
  document.narrative.tasks[0]!.status = "completed";
  assert.equal(narrativeItemEffectiveState(result.item!, NOW, document.narrative.tasks), "task_frozen");
  assert.equal(narrativeItemEffectiveState(result.item!, NOW, []), "task_unavailable");
});

const NOW = 1_700_000_000_000;

test("exact repeated reframe and revoke never advance revision or add transitions", () => {
  const { document, engine } = setup();
  const first = materializeNarrativeFormation(document, context(), proposal({ authority: "explicit", basis: "explicit_statement" }));
  engine.applyPatches(document, first.patches);
  const reframe = proposal({ action: "reframe", targetItemId: first.item!.id, facet: "negative_constraint",
    authority: "explicit", basis: "negative_feedback", roleReason: "A rejected path, not a default preference" });
  engine.applyPatches(document, materializeNarrativeFormation(document, context(), reframe).patches);
  const again = materializeNarrativeFormation(document, context(), reframe);
  assert.equal(again.item?.revision, 2); assert.deepEqual(again.patches, []);
  const revoke = { ...reframe, action: "revoke" as const };
  engine.applyPatches(document, materializeNarrativeFormation(document, context(), revoke).patches);
  const withdrawn = structuredClone(document.narrative.items[0]!);
  const repeat = materializeNarrativeFormation(document, context(), revoke);
  assert.deepEqual(repeat.item, withdrawn); assert.deepEqual(repeat.patches, []);
  assert.equal(document.narrative.transitions.length, 2);
  for (const overrides of [
    { action: "reinforce" as const }, { action: "supersede" as const }, { action: "reframe" as const },
    { authority: "inferred" as const }, { sourceIds: ["missing"] }, { scope: "application" as const },
  ]) assert.equal(materializeNarrativeFormation(document, context(), { ...revoke, ...overrides }).item, undefined);
  assert.equal(materializeNarrativeFormation(document, context(), revoke, { allowPublication: false }).item, undefined);
  document.narrative.items[0]!.status = "stale";
  assert.equal(materializeNarrativeFormation(document, context(), revoke).item, undefined);
});

function context() {
  return makeContext({ taskId: "task-1", now: NOW });
}

function proposal(overrides: Partial<NarrativeFormationProposal> = {}): NarrativeFormationProposal {
  return {
    action: "new",
    statement: "Prefer concise answers",
    facet: "long_term_preference",
    authority: "inferred",
    basis: "observed_pattern",
    scope: "entity",
    exclusions: [],
    sourceIds: ["raw-1"],
    confidence: 0.96,
    ...overrides,
  };
}

function setup() {
  const document = createEmptyMemoryDocument("user-1", NOW);
  document.units.push(makeUnit({
    id: "raw-1",
    level: "raw",
    sourceIds: ["observation-1"],
    taskId: "task-1",
    scope: "task",
    scopeId: "task-1",
  }));
  document.narrative.tasks.push(task("task-1"), task("task-2"));
  return {
    document,
    engine: new MemoryEngine(new JsonFileStore("unused-formation-test"), { now: () => NOW }),
  };
}

function task(id: string): TaskState {
  return {
    id,
    application: "coding",
    title: id,
    status: "active",
    narrativeRole: "mainline",
    summary: id,
    epochId: `epoch-${id}`,
    sourceIds: ["raw-1"],
    updatedAt: NOW,
  };
}
