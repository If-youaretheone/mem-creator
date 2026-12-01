import assert from "node:assert/strict";
import test from "node:test";
import { createOperationContinuation, mergeOperationContinuation, restoreOperationContinuation, validateOperationContinuation } from "../src/prompt-flow/operation-continuation.js";
import { indexOperationEffects, operationOutcome } from "../src/protocol/operation-outcomes.js";
import type { ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import type { MemoryPatch } from "../src/core/types.js";
import type { PreparedTurn } from "../src/prompt-flow/types.js";
import { makeUnit } from "./helpers.js";
import { hashContent } from "../src/core/memory-tape.js";
import { parseAuthenticatedClarificationOriginTarget, parseTypedClarificationTarget } from "../src/prompt-flow/question-targets.js";

const valid = {
  sourceIds: ["raw-1"],
  stagedPatches: [],
  deferredRoutingPatches: [],
};

test("continuation validation accepts only the executable root contract", () => {
  assert.deepEqual(validateOperationContinuation(valid), valid);
});

test("continuation validation rejects legacy decision payloads", () => {
  assert.throws(() => validateOperationContinuation({ ...valid, decision: {} }), /unsupported field 'decision'/u);
});

test("continuation validation rejects missing required effect arrays", () => {
  const missing = { sourceIds: ["raw-1"], stagedPatches: [] };
  assert.throws(() => validateOperationContinuation(missing), /deferredRoutingPatches must be an array/u);
});

test("continuation validation rejects non-string source identities", () => {
  assert.throws(() => validateOperationContinuation({ ...valid, sourceIds: ["raw-1", 3] }), /sourceIds must be/u);
});

test("continuation recursively rejects unknown outcome and clarification fields", () => {
  const { owner, decision } = pendingDecision();
  const question = decision.pendingClarifications![0]!;
  assert.throws(() => validateOperationContinuation({ ...valid,
    operationOutcomes: [{ ...owner, unexpected: true }], pendingClarifications: [question] }), /operationOutcomes.*unsupported field/u);
  assert.throws(() => validateOperationContinuation({ ...valid,
    operationOutcomes: [owner], pendingClarifications: [{ ...question, unexpected: true }] }), /pendingClarifications.*unsupported field/u);
});

test("linked recovery cannot bypass operation owner closure", () => {
  const { owner } = pendingDecision();
  const json = JSON.stringify({ relations: [], reads: [], probes: [], warnings: [] });
  assert.throws(() => validateOperationContinuation({ ...valid, linked: { json, hash: hashContent(json) },
    stagedPatches: [{ op: "add_unit", unit: makeUnit({ id: "unowned-linked" }) }],
    operationOutcomes: [owner], pendingClarifications: [{ kind: "content", entryId: owner.entryId, question: "Who?" }] }),
    /unattributed protocol effect|owner-closed/u);
});

test("continuation rejects effects without owners and duplicate effect identities", () => {
  const patch: MemoryPatch = { op: "add_unit", unit: makeUnit({ id: "orphan-effect" }) };
  assert.throws(() => validateOperationContinuation({ ...valid, stagedPatches: [patch] }), /unattributed protocol effect/u);
  const owner = operationOutcome("turn", "owner", { kind: "memory_action", action: "remember" });
  indexOperationEffects(owner, [patch]);
  assert.throws(() => validateOperationContinuation({ ...valid, stagedPatches: [patch, patch], operationOutcomes: [owner] }), /duplicate executable effect/u);
});

test("continuation rejects malformed nested routing effects and nested save_turn", () => {
  const { owner } = pendingDecision();
  const routingEffects = { userObservationId: "user", protocolId: "protocol", protocolVersion: "1",
    context: { entityId: "entity", sessionId: "session", turnId: "turn", application: "coding", purpose: "memory", now: 1 }, patches: [{ op: "save_turn" }],
    before: [], sessionBefore: { focus: { currentRole: "mainline" } }, sessionAfter: { focus: { currentRole: "mainline" } },
    bindings: [], access: [], relations: [] };
  assert.throws(() => validateOperationContinuation({ ...valid, routingEffects,
    operationOutcomes: [owner], pendingClarifications: [{ kind: "content", entryId: owner.entryId, question: "Who?" }] }), /save_turn/u);
  assert.throws(() => validateOperationContinuation({ ...valid, routingEffects: { patches: [], unexpected: true } }), /routingEffects.*unsupported field/u);
});

test("continuation recursively rejects unsafe routing Task fields and linked relation permissions", () => {
  const task = { id: "task", application: "coding", title: "Task", status: "active", narrativeRole: "mainline",
    summary: "summary", epochId: "epoch", sourceIds: [], updatedAt: 1, unexpected: true };
  const routingJson = JSON.stringify({ task });
  assert.throws(() => validateOperationContinuation({ ...valid,
    routing: { json: routingJson, hash: hashContent(routingJson) } }), /routing\.task.*unsupported field/u);

  const linkedJson = JSON.stringify({ relations: [{ id: "relation", linkedTaskId: "linked", sourceTaskId: "source",
    relationKind: "reference", entityId: "entity", spaceId: "space", protocolId: "protocol",
    readScope: { kinds: ["task"] }, readCursor: { sourceStateVersion: 0 },
    permissions: { read: true, appendToLinked: true, appendToSource: true }, status: "active", createdAt: 1, updatedAt: 1 }],
  reads: [], probes: [], warnings: [] });
  assert.throws(() => validateOperationContinuation({ ...valid,
    linked: { json: linkedJson, hash: hashContent(linkedJson) } }), /permissions/u);
});

test("continuation deeply checks patch payloads and memory unit integrity", () => {
  const unit = makeUnit({ id: "nested-unit" }) as unknown as Record<string, unknown>;
  assert.throws(() => validateOperationContinuation({ ...valid,
    stagedPatches: [{ op: "add_unit", unit: { ...unit, nestedAuthority: true } }] }), /unit.*unsupported field/u);
  assert.throws(() => validateOperationContinuation({ ...valid,
    stagedPatches: [{ op: "add_unit", unit: { ...unit, content: "changed", contentHash: "stale" } }] }), /content hash/u);
  const narrative = { id: "item", revision: 1, facet: "stage_state", statement: "s", confidence: 1, authority: "explicit",
    sourceIds: ["raw"], supportingTaskIds: [], scope: "entity", status: "candidate", exclusions: [], evidenceStatus: "aligned",
    createdAt: 1, updatedAt: 1, unknownNestedField: true };
  assert.throws(() => validateOperationContinuation({ ...valid, stagedPatches: [{ op: "upsert_narrative", item: narrative }] }),
    /item.*unsupported field/u);
});

test("routing recovery and executable deferred routing effects have one identical slot", () => {
  const deferred = [{ op: "set_focus", spaceId: "space", sessionId: "session", focus: { currentRole: "mainline" } }];
  const routingJson = JSON.stringify({ deferredRoutingPatches: deferred });
  assert.throws(() => validateOperationContinuation({ ...valid,
    deferredRoutingPatches: [], routing: { json: routingJson, hash: hashContent(routingJson) } }), /deferred effects conflict/u);
  const duplicatedJson = JSON.stringify({ deferredRoutingPatches: deferred });
  const routingEffects = { userObservationId: "user", protocolId: "protocol", protocolVersion: "1",
    context: { entityId: "entity", sessionId: "session", turnId: "turn", application: "coding", purpose: "memory", now: 1 },
    patches: deferred, before: [], sessionBefore: { focus: { currentRole: "mainline" } },
    sessionAfter: { focus: { currentRole: "mainline" } }, bindings: [], access: [], relations: [] };
  assert.throws(() => validateOperationContinuation({ ...valid, deferredRoutingPatches: deferred,
    routing: { json: duplicatedJson, hash: hashContent(duplicatedJson) }, routingEffects }), /two executable owners/u);
});

test("linked read identity and cursor cannot exceed the relation baseline", () => {
  const relation = { id: "relation", linkedTaskId: "linked", sourceTaskId: "source", relationKind: "reference", entityId: "entity",
    spaceId: "space", protocolId: "protocol", readScope: { kinds: ["task"] }, readCursor: { sourceStateVersion: 2 },
    permissions: { read: true, appendToLinked: true, appendToSource: false }, status: "active", createdAt: 1, updatedAt: 1 };
  const linkedJson = JSON.stringify({ relations: [relation], reads: [{ status: "found", relationId: "relation", linkedTaskId: "other",
    sourceTaskId: "source", sourceStateVersion: 3 }], probes: [], warnings: [] });
  assert.throws(() => validateOperationContinuation({ ...valid,
    linked: { json: linkedJson, hash: hashContent(linkedJson) } }), /identity\/version conflicts/u);
});

test("continuation restore reconstructs only the validated owned execution subset", () => {
  const { decision } = pendingDecision();
  const continuation = { ...valid, operationOutcomes: decision.operationOutcomes, pendingClarifications: decision.pendingClarifications,
    stagedPatches: decision.stagedPatches };
  const restored = restoreOperationContinuation(validateOperationContinuation(continuation));
  assert.deepEqual(restored.operationOutcomes, decision.operationOutcomes);
  assert.deepEqual(restored.pendingClarifications, decision.pendingClarifications);
  assert.deepEqual(restored.retrievalQueries, []);
  assert.deepEqual(restored.probes, []);
});

test("candidate metadata cannot claim effects without a candidate operation owner", () => {
  assert.throws(() => validateOperationContinuation({ ...valid, candidateFormation: {
    operation: "integrate_memory", status: "ready", reason: "ready", effectKeys: ["unowned"],
  } }), /candidateFormation\.effectKeys.*not owned/u);
  assert.throws(() => validateOperationContinuation({ ...valid, candidateFormation: {
    operation: "integrate_memory", status: "not_formed", reason: "empty", ambiguities: ["hidden decision"],
  } }), /candidateFormation.*unsupported field/u);
});

test("continuation rejects duplicate baseline and guard identities", () => {
  const precondition = { collection: "items", id: "item", spaceId: "space", hash: "hash" };
  assert.throws(() => validateOperationContinuation({ ...valid, protocolPreconditions: [precondition, precondition] }), /duplicate target/u);
  const source = { itemId: "item", hash: "hash" };
  assert.throws(() => validateOperationContinuation({ ...valid, formationSources: [source, source] }), /duplicate source/u);
});

test("authenticated clarification origins exclude retrieval outcomes while preserving read-only ambiguity", () => {
  const resolved = { kind: "resolved", taskIds: ["task"] };
  assert.deepEqual(parseTypedClarificationTarget(resolved), resolved);
  assert.throws(() => parseAuthenticatedClarificationOriginTarget(resolved));
  assert.throws(() => parseAuthenticatedClarificationOriginTarget({ kind: "not_found" }));
  assert.throws(() => parseAuthenticatedClarificationOriginTarget({ kind: "cross_task", taskIds: ["a", "b"] }));
  const ambiguous = { kind: "ambiguous", candidates: [{ id: "task", title: "Task", score: 0.5 }] };
  assert.deepEqual(parseAuthenticatedClarificationOriginTarget(ambiguous), ambiguous);
});

test("continuation producer projects the candidate plan into its allowlisted transfer fields", () => {
  const prepared = {
    sourceIds: ["raw-1"], stagedPatches: [], deferredRoutingPatches: [],
    decision: { candidateFormation: { operation: "integrate_memory", status: "not_formed", reason: "empty",
      reasonCode: "empty_proposal", patches: [{ op: "add_unit", unit: makeUnit({ id: "must-not-copy" }) }],
      ambiguities: ["must-not-copy"], clarifications: [{ kind: "content", question: "must-not-copy" }] } },
  } as unknown as PreparedTurn;
  const continuation = createOperationContinuation(prepared);
  assert.deepEqual(continuation.candidateFormation, {
    operation: "integrate_memory", status: "not_formed", reason: "empty", reasonCode: "empty_proposal",
  });
});

test("continuation requires every pending identity to have a matching pending request owner", () => {
  const owner = operationOutcome("turn", "owner", { kind: "role", action: "form" }, { status: "prepared" });
  assert.throws(() => validateOperationContinuation({ ...valid, operationOutcomes: [owner],
    pendingClarifications: [{ kind: "content", entryId: owner.entryId, question: "Who?" }] }), /pending request owner/u);
});

function pendingDecision() {
  const owner = operationOutcome("parent", "owner", { kind: "role", action: "form" }, { status: "needs_clarification", reason: "Who?" });
  const child = operationOutcome("parent", "question", { kind: "clarification", action: "resolve" }, {
    parentEntryId: owner.entryId, status: "needs_clarification" });
  const sibling = operationOutcome("parent", "clear", { kind: "memory_action", action: "remember" }, { parentEntryId: owner.entryId });
  const patch: MemoryPatch = { op: "add_unit", unit: makeUnit({ id: "clear-effect" }) };
  indexOperationEffects(sibling, [patch]);
  const other = operationOutcome("parent", "other", { kind: "role", action: "form" }, { status: "needs_clarification", reason: "Which?" });
  const decision: ProtocolDecision = { operationOutcomes: [owner, child, sibling, other], stagedPatches: [patch],
    pendingClarifications: [{ kind: "content", entryId: owner.entryId, question: "Who?" },
      { kind: "content", entryId: other.entryId, question: "Which?" }] };
  return { owner, child, sibling, other, decision };
}

function assertCapsule(decision: ProtocolDecision) {
  assert.doesNotThrow(() => validateOperationContinuation({ ...valid, operationOutcomes: decision.operationOutcomes,
    pendingClarifications: decision.pendingClarifications, stagedPatches: decision.stagedPatches }));
}

test("continuation retains every pending entry without an explicit current settlement", () => {
  const { decision, sibling } = pendingDecision();
  const before = structuredClone(decision);
  const merged = mergeOperationContinuation(decision, { operationOutcomes: [], pendingClarifications: [] });
  assert.deepEqual(merged.pendingClarifications, decision.pendingClarifications);
  assert.deepEqual(merged.stagedPatches, decision.stagedPatches);
  assert.deepEqual(merged.operationOutcomes!.find((entry) => entry.entryId === sibling.entryId), sibling);
  assert.deepEqual(decision, before, "merge does not mutate the source capsule");
  assertCapsule(merged);
});

for (const outcome of ["cancelled", "unanswered", "reasked"] as const) {
  test(`explicit ${outcome} settlement preserves exact pending ownership and prepared siblings`, () => {
    const { decision, owner, child, sibling, other } = pendingDecision();
    const settlement = operationOutcome("answer", `continuation:${owner.entryId}`, { kind: "clarification", action: "resolve" }, {
      purpose: outcome === "reasked" ? "support" : "request",
      status: outcome === "cancelled" ? "not_required" : "needs_clarification", reason: "Who?",
      reasonCode: `clarification_${outcome}` });
    const reasked = operationOutcome("answer", "current-question", { kind: "role", action: "form" }, {
      status: "needs_clarification", reason: "Still who?" });
    if (outcome === "reasked") settlement.dependsOn = [reasked.entryId];
    const answer: ProtocolDecision = { operationOutcomes: outcome === "reasked" ? [settlement, reasked] : [settlement],
      pendingClarifications: outcome === "cancelled" ? [] : [{ kind: "content", question: "Who?",
        entryId: outcome === "reasked" ? reasked.entryId : settlement.entryId }] };
    const merged = mergeOperationContinuation(decision, answer);
    for (const id of [owner.entryId, child.entryId]) {
      const retired = merged.operationOutcomes!.find((entry) => entry.entryId === id)!;
      assert.equal(retired.purpose, outcome === "cancelled" ? "support" : "request");
      assert.equal(retired.status, outcome === "cancelled" ? "not_required" : "needs_clarification");
      if (outcome === "cancelled") assert.equal(retired.reasonCode, "clarification_transferred");
    }
    assert.equal(merged.operationOutcomes!.find((entry) => entry.entryId === owner.entryId)!.parentEntryId,
      outcome === "cancelled" ? settlement.entryId : undefined);
    assert.deepEqual(merged.operationOutcomes!.find((entry) => entry.entryId === sibling.entryId), sibling);
    assert.deepEqual(merged.stagedPatches, decision.stagedPatches);
    assert.deepEqual(new Set(merged.pendingClarifications!.map((entry) => entry.entryId)), new Set([
      other.entryId, ...(outcome === "cancelled" ? [] : [owner.entryId]),
    ]));
    assertCapsule(merged);
    assert.deepEqual(mergeOperationContinuation(merged, answer), merged, "repeated merge cannot duplicate the question or effect");
  });
}

test("a settlement cannot retire a pending owner that carries executable effects", () => {
  const { decision, owner } = pendingDecision();
  owner.effectKeys = ["forbidden-effect"];
  const settlement = operationOutcome("answer", `continuation:${owner.entryId}`, { kind: "clarification", action: "resolve" }, { status: "not_required" });
  assert.throws(() => mergeOperationContinuation(decision, { operationOutcomes: [settlement] }), /cannot retire executable effects/);
});

test("a reasked descendant remains under its original pending owner without absorbing unrelated questions", () => {
  const { decision, owner, other, sibling } = pendingDecision();
  const reasked = operationOutcome("answer", "reasked", { kind: "role", action: "form" }, {
    status: "needs_clarification", reason: "Still who?" });
  const child = operationOutcome("answer", "reasked.child", { kind: "clarification", action: "resolve" }, {
    parentEntryId: reasked.entryId, status: "needs_clarification" });
  const grandchild = operationOutcome("answer", "reasked.child.detail", { kind: "clarification", action: "resolve" }, {
    parentEntryId: child.entryId, status: "needs_clarification" });
  const unrelated = operationOutcome("answer", "unrelated", { kind: "clarification", action: "resolve" }, {
    status: "needs_clarification" });
  const settlement = operationOutcome("answer", `continuation:${owner.entryId}`, { kind: "clarification", action: "resolve" }, {
    purpose: "support", status: "needs_clarification", dependsOn: [reasked.entryId] });
  const answer: ProtocolDecision = { operationOutcomes: [settlement, reasked, child, grandchild, unrelated],
    pendingClarifications: [grandchild, unrelated].map((entry) => ({ kind: "operation", entryId: entry.entryId, question: "Which?" })) };
  const merged = mergeOperationContinuation(decision, answer);
  assert.deepEqual(new Set(merged.pendingClarifications!.map((entry) => entry.entryId)),
    new Set([owner.entryId, other.entryId, unrelated.entryId]));
  assert.deepEqual(merged.operationOutcomes!.find((entry) => entry.entryId === sibling.entryId), sibling);
  assertCapsule(merged);
  assert.deepEqual(mergeOperationContinuation(merged, answer), merged);
});
