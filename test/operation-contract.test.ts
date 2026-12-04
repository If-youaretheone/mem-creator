import assert from "node:assert/strict";
import test from "node:test";
import type { MemoryOperationOutcome, MemoryOperationResult, MemoryPatch, NarrativeItem } from "../src/core/types.js";
import type { ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import { indexOperationEffects, isOperationOutcomes, operationOutcome, requestFulfillment,
  indexedOperationStatus, resolveOperationEligibility, settleOperationResult, validateOperationIndex } from "../src/protocol/operation-outcomes.js";
import { memoryCommandKey, normalizeFormationEffects, protocolEffectKey, resolveProtocolWriteConflicts, validateProtocolEffectOwners } from "../src/prompt-flow/protocol-effects.js";
import { materializeBeforeTurnDecision, materializeComparisonDecisionEffects, parseTurnUnderstanding, mergeProbeResolutionInputs } from "../src/protocol/semantic-decision.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { noOpUnderstanding } from "./fake-llm.js";
import { makeObservation, makeUnit } from "./helpers.js";
import { normalizedEntry, normalizeTurnOperations } from "../src/protocol/operation-normalization.js";
import { probeFixture, probeAnswer } from "./probe-fixtures.js";
import { setProbeResolutionOrigins } from "../src/protocol/probe-resolution-origins.js";
import { finalizePendingOperations } from "../src/protocol/composed-operations.js";

for (const source of ["root", "nested", "both"] as const) {
  test(`Probe original paths survive parse, registry and compilation: ${source}`, () => {
    const observation = makeObservation();
    const document = createEmptyMemoryDocument("user-1", observation.timestamp, { mode: "narrative" });
    document.units.push(makeUnit({ id: "raw-answer", level: "raw", sourceIds: [observation.id] }));
    document.narrative.assessments.push({ id: "a1", kind: "ambiguity", status: "active", subject: "current_signal",
      spaceId: document.defaultNarrativeSpaceId, protocolId: "plain", protocolVersion: "1", comparedStateVersion: 1,
      turnId: observation.context.turnId, currentRefs: [], relatedRefs: [], witnesses: [], sourceIds: [], confidence: 1,
      dedupeKey: "assessment", createdAt: observation.timestamp });
    document.narrative.probes.push({ id: "p1", kind: "narrative_ambiguity", status: "pending", delivery: "blocking",
      sessionId: observation.context.sessionId, assessmentId: "a1", question: "Which?", candidateRefs: [], sourceIds: [],
      confidence: 1, dedupeKey: "p1", createdAt: observation.timestamp, expiresAt: observation.timestamp + 60_000,
      deliveredTurnId: observation.context.turnId });
    const answer = { probeId: "p1", outcome: "confirm", decision: "confirmed", sourceIndexes: [0], confidence: 1 };
    const understanding = normalizeTurnOperations(parseTurnUnderstanding({ ...noOpUnderstanding(),
      ...(source === "nested" ? {} : { probeResolutions: [answer] }),
      comparison: { status: "not_relevant", reason: "No new comparison", confidence: 1,
        ...(source === "root" ? {} : { probeResolutions: [answer] }) } }), { document, observation });
    const paths = source === "root" ? ["probeResolutions[0]"] : source === "nested" ? ["comparison.probeResolutions[0]"]
      : ["probeResolutions[0]", "comparison.probeResolutions[0]"];
    const registered = normalizedEntry(understanding, paths[0]!);
    assert.ok(registered, "original input path must be registered");
    for (const path of paths) assert.equal(normalizedEntry(understanding, path), registered);
    const result = materializeComparisonDecisionEffects(understanding, { document, observation }, { confidence: 0.8 });
    const owners = result.outcomes.filter((outcome) => outcome.kind === "probe_resolution");
    assert.equal(owners.length, 1);
    assert.equal(owners[0]!.entryId, registered.entryId);
    assert.deepEqual(owners[0]!.originPaths, paths);
    assert.equal(owners[0]!.status, "prepared");
    for (const op of ["upsert_choice", "upsert_probe", "upsert_assessment"]) {
      assert.equal(result.patches.filter((patch) => patch.op === op).length, 1);
    }
    validateOperationIndex(result.outcomes, validateProtocolEffectOwners({ patches: result.patches }));
  });
}

const entry = (path: string, status: MemoryOperationOutcome["status"] = "prepared") =>
  operationOutcome("request-1", path, { kind: "role", action: "new" }, { status });

test("Probe deduplication preserves original indices through normalize, spread, parse and real compilation", () => {
  const input = probeFixture();
  const p = probeAnswer("p1"), q = probeAnswer("p2");
  const parsed = parseTurnUnderstanding({ ...noOpUnderstanding(), probeResolutions: [p, { ...p }, q] });
  const first = normalizeTurnOperations(parsed, input);
  const ownerP = normalizedEntry(first, "probeResolutions[0]")!;
  const ownerQ = normalizedEntry(first, "probeResolutions[2]")!;
  assert.equal(normalizedEntry(first, "probeResolutions[1]"), ownerP);
  assert.equal(normalizedEntry(first, "@probeResolutions[1]"), ownerQ);
  assert.notEqual(ownerP.entryId, ownerQ.entryId, "same answer text for different Probes must not merge");
  for (const value of [first, { ...first }, parseTurnUnderstanding({ ...first })]) {
    const normalized = normalizeTurnOperations(value, input);
    assert.equal(normalizedEntry(normalized, "probeResolutions[1]")!.entryId, ownerP.entryId);
    assert.equal(normalizedEntry(normalized, "probeResolutions[2]")!.entryId, ownerQ.entryId);
    const result = materializeComparisonDecisionEffects(normalized, input, { confidence: 0.8 });
    const owners = result.outcomes.filter((outcome) => outcome.kind === "probe_resolution");
    assert.deepEqual(owners.map((outcome) => [outcome.entryId, outcome.originPaths, outcome.status]), [
      [ownerP.entryId, ["probeResolutions[0]", "probeResolutions[1]"], "prepared"],
      [ownerQ.entryId, ["probeResolutions[2]"], "prepared"],
    ]);
    for (const op of ["upsert_choice", "upsert_probe", "upsert_assessment"]) assert.equal(result.patches.filter((patch) => patch.op === op).length, 2);
    validateOperationIndex(result.outcomes, validateProtocolEffectOwners({ patches: result.patches }));
  }
});

test("registered Probe answers reject conflicting payload, alias collision and lost metadata", () => {
  const input = probeFixture();
  const fresh = () => normalizeTurnOperations(parseTurnUnderstanding({ ...noOpUnderstanding(), probeResolutions: [probeAnswer("p1"), probeAnswer("p2")] }), input);
  assert.throws(() => parseTurnUnderstanding({ ...noOpUnderstanding(), probeResolutions: [probeAnswer("p1"), { ...probeAnswer("p1"), outcome: "reject" }] }), /Conflicting answers/);
  const conflict = fresh();
  conflict.probeResolutions![0]!.outcome = "reject";
  // A spread of an answer is deliberately not a provenance transfer.
  const lost = fresh(); lost.probeResolutions = lost.probeResolutions!.map((answer) => ({ ...answer }));
  assert.throws(() => normalizeTurnOperations(lost, input), /lost its original provenance/);
  const collided = fresh();
  setProbeResolutionOrigins(collided.probeResolutions![1]!, ["probeResolutions[0]"]);
  assert.throws(() => normalizeTurnOperations(collided, input), /Conflicting original Probe answer path/);
  assert.throws(() => normalizeTurnOperations(conflict, input), /Registered Probe answer changed/);
  const removed = fresh(); removed.probeResolutions = removed.probeResolutions!.slice(1);
  assert.throws(() => normalizeTurnOperations(removed, input), /registered Probe answer was removed/);
});

test("comparison-derived Probe answer has a distinct registered origin and one real effect owner", () => {
  const input = probeFixture(["p1"]);
  input.observation.content = "这一次临时例外，之后仍保留原规则";
  input.document.narrative.probes[0]!.kind = "narrative_conflict";
  input.document.narrative.assessments[0]!.kind = "ooc";
  const value = normalizeTurnOperations(parseTurnUnderstanding({ ...noOpUnderstanding(), comparison: {
    status: "resolved_compatible", reason: "明确临时例外", confidence: 1, relatedRefIds: [], witnesses: [],
    expressionType: "exception", requestedScope: "current_invocation", temporalRelation: "same_state", exemption: "explicit_exception",
    exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "仅本次例外" },
  } }), input);
  const comparison = normalizedEntry(value, "comparison")!;
  const result = materializeComparisonDecisionEffects(value, input, { confidence: 0.8 });
  const owner = result.outcomes.find((outcome) => outcome.kind === "probe_resolution")!;
  assert.ok(owner, JSON.stringify(result.warnings));
  assert.deepEqual(owner.originPaths, ["@derivedProbeResolutions[p1]"]);
  assert.equal(owner.entryId, normalizedEntry(value, owner.originPaths[0]!)!.entryId);
  assert.notEqual(owner.entryId, comparison.entryId);
  assert.equal(normalizedEntry(value, "comparison"), comparison);
  assert.equal(normalizedEntry(value, "probeResolutions[0]"), undefined);
  assert.equal(owner.status, "prepared");
  assert.equal(result.patches.filter((patch) => patch.op === "upsert_choice").length, 1);
  validateOperationIndex(result.outcomes, validateProtocolEffectOwners({ patches: result.patches }));
  assert.equal(normalizeTurnOperations(value, input), value);
  const full = materializeBeforeTurnDecision(value, input, []);
  const fullOwners = full.operationOutcomes!.filter((outcome) => outcome.kind === "probe_resolution");
  assert.equal(fullOwners.length, 1);
  assert.equal(fullOwners[0]!.entryId, owner.entryId);
  assert.deepEqual(fullOwners[0]!.originPaths, owner.originPaths);
  assert.equal(full.patches!.filter((patch) => patch.op === "upsert_choice").length, 1);
});

test("operation identity survives serialization and distinguishes request/path, not mutable status", () => {
  const original = entry("roleProposals[0]");
  assert.equal(JSON.parse(JSON.stringify(original)).entryId, original.entryId);
  assert.equal(entry("roleProposals[0]", "applied").entryId, original.entryId);
  assert.notEqual(entry("roleProposals[1]").entryId, original.entryId);
  assert.notEqual(operationOutcome("request-2", "roleProposals[0]", { kind: "role", action: "new" }).entryId, original.entryId);
});

test("effect references use the actual baseline and refresh the latest object revision", () => {
  const doc = createEmptyMemoryDocument("user-1", 1);
  const item: NarrativeItem = { id: "rule-1", revision: 1, statement: "Report the actual measured result",
    facet: "negative_constraint", status: "published", authority: "explicit", scope: "entity", confidence: 1,
    sourceIds: ["source-1"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 };
  doc.narrative.items.push(item);
  const outcome = entry("roleProposals[0]");
  indexOperationEffects(outcome, [{ op: "upsert_narrative", item: { ...item, sourceIds: ["source-1", "source-2"], updatedAt: 2 } }], doc);
  assert.equal(outcome.refs[0]?.change, "evidence_only");
  indexOperationEffects(outcome, [{ op: "upsert_narrative", item: { ...item, revision: 2, statement: "Report samples separately" } }], doc);
  assert.deepEqual(outcome.refs, [{ kind: "item", id: item.id, revision: 2, change: "updated" }]);
  assert.equal(outcome.effectKeys.length, 1, "an index references the owner; it does not duplicate payloads");
});

test("compiler enrichment preserves the identity of the same request operation", () => {
  const observation = makeObservation();
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const understanding = parseTurnUnderstanding(noOpUnderstanding());
  const first = materializeBeforeTurnDecision(understanding, { document, observation }, []);
  const enriched = materializeBeforeTurnDecision({ ...understanding, promptNotes: ["Disclosed additional context"] }, { document, observation }, []);
  assert.equal(first.operationOutcomes?.[0]?.entryId, enriched.operationOutcomes?.[0]?.entryId);
  assert.ok(first.operationOutcomes?.[0]?.entryId);
});

test("an effect has exactly one owner in preparations and indexed receipts", () => {
  const a = entry("a"), b = entry("b");
  const key = JSON.stringify(["upsert_assessment", "plain", "assessment"]);
  a.effectKeys = [key]; b.effectKeys = [key];
  assert.throws(() => validateOperationIndex([a, b], new Set([key])), /Multiple operation owners/);
  assert.throws(() => validateOperationIndex([{ ...a, effectKeys: [key, key] }], new Set([key])), /Multiple operation owners/);
  const settled = [a, b].map((value) => ({ ...value, kind: "probe_resolution" as const, action: "confirm" as const, status: "applied" as const }));
  assert.equal(isOperationOutcomes(settled), false);
  assert.throws(() => validateOperationIndex(settled, new Set([key])), /Multiple operation owners/);
  assert.equal(isOperationOutcomes([a, b]), false);
});

test("cross-opcode conflicts withdraw only their atomic and transitive dependency closure", () => {
  const patches: MemoryPatch[] = [
    { op: "update_unit", unitId: "same", changes: { content: "changed" } },
    { op: "delete_unit", unitId: "same" },
    { op: "update_unit", unitId: "peer", changes: { content: "peer" } },
    { op: "update_unit", unitId: "child", changes: { content: "child" } },
    { op: "update_unit", unitId: "grandchild", changes: { content: "grandchild" } },
    { op: "update_unit", unitId: "independent", changes: { content: "independent" } },
  ];
  const outcomes = patches.map((patch, i) => ({ ...entry(String(i)), effectKeys: [protocolEffectKey(patch)] }));
  outcomes[0]!.atomicGroup = outcomes[2]!.atomicGroup = "business-pair";
  outcomes[3]!.dependsOn = [outcomes[2]!.entryId]; outcomes[4]!.dependsOn = [outcomes[3]!.entryId];
  const decision: ProtocolDecision = { patches, operationOutcomes: outcomes };
  resolveProtocolWriteConflicts(decision, "plain");
  assert.deepEqual(decision.patches?.map((patch) => "unitId" in patch ? patch.unitId : ""), ["independent"]);
  assert.deepEqual(outcomes.map((outcome) => outcome.status), Array(5).fill("needs_clarification").concat("prepared"));
  validateOperationIndex(outcomes, validateProtocolEffectOwners(decision));
  const settled = settleOperationResult({ outcomeVersion: 1, outcomes } as MemoryOperationResult,
    "committed", "ok", "ok", "protocol_commit");
  assert.equal(settled.fulfillment, "partial");
});

test("independent writes and compiler-owned sequential effects remain eligible", () => {
  const patches: MemoryPatch[] = [{ op: "update_unit", unitId: "unit", changes: { content: "changed" } },
    { op: "delete_unit", unitId: "unit" },
    { op: "update_unit", unitId: "other", changes: { content: "other" } }];
  const a = entry("a"), b = entry("b");
  a.effectKeys = patches.slice(0, 2).map(protocolEffectKey); b.effectKeys = [protocolEffectKey(patches[2]!)];
  const decision: ProtocolDecision = { patches, operationOutcomes: [a, b] };
  resolveProtocolWriteConflicts(decision, "plain");
  assert.equal(decision.patches?.length, 3);
  validateOperationIndex([a, b], validateProtocolEffectOwners(decision));
});

test("commands and patches share target conflict checks before either executes", () => {
  const patch: MemoryPatch = { op: "delete_unit", unitId: "source" };
  const command = { op: "correct" as const, unitId: "source", content: "corrected", replacementId: "new" };
  const a = entry("a"), b = entry("b");
  a.effectKeys = [protocolEffectKey(patch)]; b.effectKeys = [memoryCommandKey(command)];
  const decision: ProtocolDecision = { patches: [patch], commands: [command], operationOutcomes: [a, b] };
  resolveProtocolWriteConflicts(decision, "plain");
  assert.deepEqual(decision.patches, []); assert.deepEqual(decision.commands, []);
  assert.equal(a.status, "needs_clarification"); assert.equal(b.status, "needs_clarification");
});

test("independent Probe answers compile together; an already resolved Assessment cannot acquire another answer", () => {
  const observation = makeObservation();
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  const state = document.narrative; document.narrativeSpaces[0]!.mode = "narrative";
  const spaceId = document.defaultNarrativeSpaceId;
  document.units.push(makeUnit({ id: "raw-answer", level: "raw", sourceIds: [observation.id] }));
  for (const id of ["a1", "a2"]) state.assessments.push({ id, kind: "ambiguity", status: "active", subject: "current_signal",
    spaceId, protocolId: "test", protocolVersion: "1", comparedStateVersion: 1, turnId: observation.context.turnId,
    currentRefs: [], relatedRefs: [], witnesses: [], sourceIds: [], confidence: 1, dedupeKey: "assessment", createdAt: observation.timestamp });
  for (const [id, assessmentId] of [["p1", "a1"], ["p2", "a2"], ["p3", "a1"]]) state.probes.push({ id: id!, kind: "narrative_ambiguity", status: "pending", delivery: "blocking",
    sessionId: observation.context.sessionId, assessmentId, question: id!, candidateRefs: [], sourceIds: [],
    confidence: 1, dedupeKey: id!, createdAt: observation.timestamp, expiresAt: observation.timestamp + 60_000,
    deliveredTurnId: observation.context.turnId });
  const result = materializeComparisonDecisionEffects({ probeResolutions: ["p1", "p2", "p3"].map((probeId) => ({ probeId,
    outcome: "confirm", decision: "confirmed", sourceIndexes: [0], confidence: 1 })) }, { document, observation }, { confidence: 0.8 });
  assert.equal(result.warnings.length, 1);
  assert.match(result.warnings[0]!, /p3.*Assessment.*no longer active/);
  assert.equal(result.patches.filter((patch) => patch.op === "upsert_assessment").length, 2);
  assert.equal(result.patches.filter((patch) => patch.op === "upsert_choice").length, 2);
  assert.deepEqual(result.outcomes.map((outcome) => outcome.status), ["prepared", "prepared", "denied"]);
  validateOperationIndex(result.outcomes, validateProtocolEffectOwners({ patches: result.patches }));
});

test("fulfillment counts requested leaves; supporting success cannot conceal a failed request", () => {
  const failed = entry("formationHint", "failed");
  const support = { ...entry("task", "applied"), purpose: "support" as const, parentEntryId: failed.entryId };
  assert.equal(requestFulfillment([failed, support]), "none");
  const success = entry("roleProposals[0]", "applied");
  assert.equal(requestFulfillment([failed, support, success]), "partial");
  const container = entry("formationHint", "not_required");
  success.parentEntryId = container.entryId;
  assert.equal(requestFulfillment([container, success, support]), "full");
  assert.equal(requestFulfillment([{ ...success, status: "unknown" }]), "unknown");
  assert.equal(requestFulfillment(undefined), "unknown");
  assert.equal(requestFulfillment([]), "none");
});

test("a denied independent event remains visible beside an applied lifecycle request", () => {
  const lifecycle = { ...operationOutcome("reset", "operations[0]", { kind: "lifecycle", action: "reset_scope" },
    { status: "applied" }), entryId: "lifecycle" };
  const event = { ...operationOutcome("reset", "events[0]", { kind: "event", action: "create" },
    { status: "denied", reasonCode: "confidence_below_threshold" }), entryId: "event" };

  assert.equal(indexedOperationStatus([lifecycle, event]), "denied");
  assert.equal(requestFulfillment([lifecycle, event]), "partial");
  assert.equal(requestFulfillment([{ ...lifecycle, purpose: "request" },
    { ...event, purpose: "support", parentEntryId: "lifecycle" }]), "full",
  "Only an explicitly owned support outcome is excluded from request fulfillment");
});

test("request aggregate gives blockers precedence over prepared siblings and ignores support and parent containers", () => {
  const pending = entry("pending", "prepared");
  const failed = entry("failed", "failed");
  const support = { ...entry("support", "applied"), purpose: "support" as const };
  const parent = entry("parent", "prepared");
  const child = entry("child", "needs_clarification"); child.parentEntryId = parent.entryId;

  assert.equal(indexedOperationStatus([pending, failed, support]), "failed");
  assert.equal(indexedOperationStatus([pending, { ...failed, status: "unknown" }, support]), "unknown");
  assert.equal(indexedOperationStatus([parent, child]), "needs_clarification",
    "request container state cannot hide its leaf result");
  assert.equal(indexedOperationStatus([pending, { ...failed, status: "denied" }, child]), "needs_clarification",
    "an unresolved request retains the next-action projection when a sibling is denied");
  assert.equal(indexedOperationStatus([{ ...failed, purpose: "support" }, pending]), "prepared",
    "a support blocker does not become a requested business result");
});

test("request status and fulfillment reducers cover every leaf-status combination through three requests", () => {
  const statuses: MemoryOperationOutcome["status"][] = ["prepared", "applied", "unchanged", "not_required",
    "needs_clarification", "denied", "failed", "unknown"];
  const priority: MemoryOperationOutcome["status"][] = ["unknown", "failed", "needs_clarification", "denied",
    "prepared", "applied", "not_required", "unchanged"];
  const expectedStatus = (values: MemoryOperationOutcome["status"][]) => {
    if (values.length === 0) return "unchanged";
    if (values.every((value) => value === "not_required")) return "not_formed";
    return priority.find((value) => values.includes(value)) === "not_required" ? "unchanged" :
      priority.find((value) => values.includes(value))!;
  };
  const expectedFulfillment = (values: MemoryOperationOutcome["status"][]) => {
    if (values.length === 0) return "none";
    if (values.every((value) => value === "not_required")) return "none";
    if (values.some((value) => value === "prepared" || value === "unknown")) return "unknown";
    const satisfied = values.filter((value) => ["applied", "unchanged", "not_required"].includes(value)).length;
    return satisfied === 0 ? "none" : satisfied === values.length ? "full" : "partial";
  };
  const visit = (values: MemoryOperationOutcome["status"][], count: number): void => {
    if (values.length === count) {
      const outcomes = values.map((status, index) => entry(`request-${index}`, status));
      assert.equal(indexedOperationStatus(outcomes), expectedStatus(values), JSON.stringify(values));
      assert.equal(requestFulfillment(outcomes), expectedFulfillment(values), JSON.stringify(values));
      assert.equal(indexedOperationStatus([...outcomes].reverse()), expectedStatus(values), "array order cannot change status");
      assert.equal(requestFulfillment([...outcomes].reverse()), expectedFulfillment(values), "array order cannot change fulfillment");
      return;
    }
    for (const status of statuses) visit([...values, status], count);
  };
  for (let count = 0; count <= 3; count++) visit([], count);
});

test("eligibility closes only explicit dependency and atomic relationships", () => {
  const a = entry("A"), b = entry("B", "needs_clarification"), c = entry("C");
  a.dependsOn = [b.entryId];
  const result = resolveOperationEligibility([a, b, c]);
  assert.deepEqual(result.blockedEntryIds, [a.entryId, b.entryId]);
  assert.deepEqual(result.submitEligibleEntryIds, [c.entryId]);
  assert.deepEqual(result.terminalEntryIds, []);
  assert.equal(result.reasons[a.entryId], "dependency_blocked");
  assert.equal(result.reasons[b.entryId], "needs_clarification");

  const p = entry("P"), childA = entry("child-A"), childB = entry("child-B", "failed");
  childA.parentEntryId = p.entryId; childB.parentEntryId = p.entryId;
  const siblings = resolveOperationEligibility([p, childA, childB]);
  assert.deepEqual(siblings.blockedEntryIds, [childB.entryId],
    "parentage describes ownership, not an implicit execution dependency");
  assert.deepEqual(siblings.submitEligibleEntryIds, [p.entryId, childA.entryId]);
  p.dependsOn = [childB.entryId];
  assert.deepEqual(resolveOperationEligibility([p, childA, childB]).blockedEntryIds, [p.entryId, childB.entryId]);

  const atomicA = entry("atomic-A"), atomicB = entry("atomic-B", "denied"), independent = entry("independent");
  atomicA.atomicGroup = atomicB.atomicGroup = "one-transaction";
  const atomic = resolveOperationEligibility([atomicA, atomicB, independent]);
  assert.deepEqual(atomic.blockedEntryIds, [atomicA.entryId, atomicB.entryId]);
  assert.deepEqual(atomic.submitEligibleEntryIds, [independent.entryId]);
  assert.deepEqual(atomic.terminalEntryIds, [atomicB.entryId]);
});

test("eligibility rejects parent cycles before attempting reconciliation", () => {
  const a = entry("cycle-a"), b = entry("cycle-b");
  a.parentEntryId = b.entryId; b.parentEntryId = a.entryId;
  assert.throws(() => resolveOperationEligibility([a, b]), /parent graph/);
});

test("multiple blockers propagate the strongest classification regardless of entry order", () => {
  const statuses = ["needs_clarification", "denied", "failed", "unknown"] as const;
  for (const [index, weaker] of statuses.entries()) for (const stronger of statuses.slice(index + 1)) {
    const low = entry("low", weaker), high = entry("high", stronger);
    const dependent = entry("dependent"), peer = entry("peer"), leaf = entry("leaf"), independent = entry("independent");
    dependent.dependsOn = [low.entryId, high.entryId];
    dependent.atomicGroup = peer.atomicGroup = "blocked-group";
    leaf.dependsOn = [peer.entryId];
    const facts = [entry("unchanged", "unchanged"), entry("not-required", "not_required"), entry("applied", "applied")];
    for (const fact of facts) fact.atomicGroup = "blocked-group";
    const graph = [leaf, peer, dependent, low, high, independent, ...facts];
    const original = structuredClone(graph);
    for (const ordered of [graph, [...graph].reverse()]) {
      const eligibility = resolveOperationEligibility(ordered);
      assert.deepEqual(new Set(eligibility.blockedEntryIds), new Set([low, high, dependent, peer, leaf].map((value) => value.entryId)));
      assert.deepEqual(eligibility.submitEligibleEntryIds, [independent.entryId]);
      assert.equal(eligibility.blockingStatuses[low.entryId], weaker);
      assert.equal(eligibility.blockingStatuses[high.entryId], stronger);
      for (const blocked of [dependent, peer, leaf]) assert.equal(eligibility.blockingStatuses[blocked.entryId], stronger);
      assert.deepEqual(new Set(eligibility.terminalEntryIds), new Set([
        ...facts.map((fact) => fact.entryId), ...(weaker === "denied" ? [low.entryId] : []),
        ...(stronger === "denied" ? [high.entryId] : []),
      ]));
      const settled = settleOperationResult({ outcomeVersion: 1, outcomes: ordered } as MemoryOperationResult,
        "committed", "ok", "ok", "protocol_commit");
      for (const blocked of [dependent, peer, leaf]) {
        assert.equal(settled.outcomes!.find((outcome) => outcome.entryId === blocked.entryId)!.status, stronger);
      }
      assert.equal(settled.outcomes!.find((outcome) => outcome.entryId === independent.entryId)!.status, "applied");
      for (const fact of facts) assert.equal(settled.outcomes!.find((outcome) => outcome.entryId === fact.entryId)!.status, fact.status);
    }
    assert.deepEqual(graph, original, "eligibility and settlement cannot mutate the input graph");
  }
});

for (const status of ["needs_clarification", "failed", "unknown", "denied"] as const) {
  test(`finalization consumes eligibility and preserves ${status} without inventing questions`, () => {
    const patches: MemoryPatch[] = ["dependent", "atomic-peer", "independent"].map((unitId) =>
      ({ op: "update_unit", unitId, changes: { content: unitId } }));
    const root = entry("blocked-root", status), dependent = entry("dependent"), peer = entry("atomic-peer"), independent = entry("independent");
    dependent.dependsOn = [root.entryId]; root.atomicGroup = peer.atomicGroup = "explicit-group";
    for (const [i, owner] of [dependent, peer, independent].entries()) owner.effectKeys = [protocolEffectKey(patches[i]!)];
    const expectedPatch = patches[2];
    const decision: ProtocolDecision = { patches, operationOutcomes: [root, dependent, peer, independent] };
    finalizePendingOperations(decision);
    assert.deepEqual(decision.patches, [expectedPatch]);
    assert.deepEqual(decision.operationOutcomes!.map((outcome) => outcome.status), [status, status, status, "prepared"]);
    assert.equal(decision.pendingClarifications?.length, status === "needs_clarification" ? 3 : 0);
    assert.ok(decision.operationOutcomes!.slice(0, 3).every((outcome) => outcome.effectKeys.length === 0));
    validateOperationIndex(decision.operationOutcomes!, validateProtocolEffectOwners(decision));
    const settled = settleOperationResult({ outcomeVersion: 1, outcomes: decision.operationOutcomes } as MemoryOperationResult,
      "committed", "ok", "ok", "protocol_commit");
    assert.equal(settled.outcomes!.at(-1)!.status, "applied");
    assert.equal(settled.fulfillment, status === "unknown" ? "unknown" : "partial");
  });
  test(`write conflict reconciliation does not turn independent ${status} into a question`, () => {
    const patches: MemoryPatch[] = [{ op: "delete_unit", unitId: "conflict" },
      { op: "update_unit", unitId: "conflict", changes: { content: "changed" } }];
    const a = entry("conflict-a"), b = entry("conflict-b"), independent = entry("independent-state", status);
    a.effectKeys = [protocolEffectKey(patches[0]!)]; b.effectKeys = [protocolEffectKey(patches[1]!)];
    const decision: ProtocolDecision = { patches, operationOutcomes: [a, b, independent] };
    resolveProtocolWriteConflicts(decision, "plain");
    assert.equal(independent.status, status);
  });
}

test("graph and effect validation rejects missing owners, cycles, blocked dependencies and partial atomic settlement", () => {
  const a = entry("a"), b = entry("b");
  a.effectKeys = ["effect-a"];
  assert.throws(() => validateOperationIndex([a], new Set()), /Dangling/);
  assert.throws(() => validateOperationIndex([], new Set(["effect-a"])), /Unattributed/);
  assert.throws(() => validateOperationIndex([a, a], new Set(a.effectKeys)), /Duplicate/);
  a.effectKeys = [];
  assert.throws(() => validateOperationIndex([{ ...a, parentEntryId: b.entryId }], new Set()), /parent graph/);
  assert.throws(() => validateOperationIndex([{ ...a, parentEntryId: b.entryId }, { ...b, parentEntryId: a.entryId }], new Set()), /parent graph/);
  assert.throws(() => validateOperationIndex([{ ...a, dependsOn: [b.entryId] }], new Set()), /dependency/);
  assert.throws(() => validateOperationIndex([{ ...a, dependsOn: [b.entryId] }, { ...b, dependsOn: [a.entryId] }], new Set()), /Cyclic/);
  assert.throws(() => validateOperationIndex([{ ...a, dependsOn: [b.entryId] }, { ...b, status: "denied" }], new Set()), /unsatisfied/);
  assert.throws(() => validateOperationIndex([{ ...a, atomicGroup: "g" }, { ...b, status: "needs_clarification", atomicGroup: "g" }], new Set()), /atomic group/);
  assert.throws(() => validateOperationIndex([{ ...a, status: "applied", atomicGroup: "g" }, { ...b, atomicGroup: "g" }], new Set()), /atomic group/);
  validateOperationIndex([{ ...a, dependsOn: [b.entryId] }, b], new Set());
  assert.equal(isOperationOutcomes([{ ...a, action: "unknown-action" }]), false);
});

test("settlement preserves known no-change results and does not invent indexed legacy success", () => {
  const receipt: MemoryOperationResult = { operation: "integrate_memory", status: "prepared", requestId: "request-1",
    entityId: "user-1", spaceId: "plain", protocolId: "plain", protocolVersion: "1", reason: "prepared",
    outcomeVersion: 1, outcomes: [entry("a"), entry("b", "unchanged"), entry("c", "needs_clarification")] };
  for (const event of ["committed", "failed", "denied", "unknown"] as const) {
    const result = settleOperationResult(receipt, event, "settled", "actual transaction result", "protocol_commit");
    assert.deepEqual(result.outcomes?.map((outcome) => outcome.status), [event === "committed" ? "applied" : event,
      "unchanged", "needs_clarification"]);
    assert.equal(result.fulfillment, event === "unknown" ? "unknown" : "partial");
    assert.equal(result.status, event === "unknown" ? "unknown" : event === "failed" ? "failed" : "needs_clarification",
      "aggregate status must follow request leaves, independently of the transaction event");
    assert.ok(isOperationOutcomes(JSON.parse(JSON.stringify(result.outcomes))));
  }
  const { outcomes: _outcomes, outcomeVersion: _version, ...legacy } = receipt;
  assert.equal(settleOperationResult(legacy, "committed", "ok", "ok", "protocol_commit").fulfillment, "unknown");
});

test("legacy effect keys migrate only when uniquely attributable; indexed duplicate payloads fail", () => {
  const patch: MemoryPatch = { op: "set_focus", sessionId: "session-1", focus: { currentRole: "mainline" } };
  const oldKey = JSON.stringify(["set_focus", "default", undefined]);
  const decision = { patches: [patch], candidateFormation: { effectKeys: [oldKey] } } as ProtocolDecision;
  normalizeFormationEffects(decision);
  assert.deepEqual(decision.candidateFormation?.effectKeys, [protocolEffectKey(patch)]);
  const ambiguous = { patches: [patch, { ...patch, sessionId: "session-2" }], candidateFormation: { effectKeys: [oldKey] } } as ProtocolDecision;
  assert.throws(() => normalizeFormationEffects(ambiguous), /ambiguous/);
  assert.throws(() => validateProtocolEffectOwners({ patches: [patch], stagedPatches: [structuredClone(patch)] }), /Duplicate executable/);
  const indexed = { patches: [patch], operationOutcomes: [], candidateFormation: { patches: [patch] } } as unknown as ProtocolDecision;
  assert.throws(() => normalizeFormationEffects(indexed), /second executable payload/);
});

test("canonical Probe answers merge equivalent locations and reject conflicting decisions", () => {
  const answer = { probeId: "probe-1", outcome: "confirm", sourceIndexes: [0], confidence: 1 };
  const merged = mergeProbeResolutionInputs([answer], [{ ...answer }]);
  assert.equal(merged.length, 1);
  assert.throws(() => mergeProbeResolutionInputs([answer], [{ ...answer, outcome: "reject" }]), /Conflicting answers/);
});

test("executable collection errors retain their path and Event relations require an explicit valid contract", () => {
  for (const field of ["memoryActions", "events", "roleProposals", "probeResolutions"] as const) {
    assert.throws(() => parseTurnUnderstanding({ ...noOpUnderstanding(), [field]: null }), (error: unknown) => {
      assert.ok(typeof error === "object" && error !== null && "issues" in error);
      assert.ok((error.issues as Array<{ path: string[] }>).some((issue) => issue.path.includes(field)));
      return true;
    });
  }
  for (const relation of ["continue", "resume", "close", "uncertain"] as const) {
    assert.throws(() => parseTurnUnderstanding({ ...noOpUnderstanding(), task: { relation, confidence: 1, decisions: ["new business content"] } }));
  }
  assert.doesNotThrow(() => parseTurnUnderstanding({ ...noOpUnderstanding(), events: [{ kind: "decision", summary: "New choice",
    confidence: 1, sourceIndexes: [0], relation: "replace_decision", targetEventId: "old-decision", decisionUse: "current" }] }));
  for (const extra of [{}, { relation: "create", targetEventId: "old-decision" }]) {
    assert.throws(() => parseTurnUnderstanding({ ...noOpUnderstanding(), events: [{ kind: "decision", summary: "New choice",
      confidence: 1, sourceIndexes: [0], decisionUse: "current", ...extra }] }));
  }
});
