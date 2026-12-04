import assert from "node:assert/strict";
import test from "node:test";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { hashContent } from "../src/core/memory-tape.js";
import { createSpaceNarrativeRef, resolveHistoricalNarrativeRef } from "../src/core/narrative-assessments.js";
import { materializeNarrativeFormation } from "../src/core/narrative-formation.js";
import { narrativeMutationBaseline } from "../src/core/narrative-roles.js";
import { checkpointDependenciesValid, resolveCurrentRuleRefs } from "../src/core/narrative.js";
import type { MemoryPatch, NarrativeCheckpoint, NarrativeFormationProposal, NarrativeItem } from "../src/core/types.js";
import type { ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { formationEffects, normalizeFormationEffects, protocolEffectKey } from "../src/prompt-flow/protocol-effects.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeUnit } from "./helpers.js";

const now = 1_700_000_000_000;
const context = makeContext({ taskId: "report", now });
const oldText = "附件放十行脱敏样例";
const newText = "附件只放校验摘要";

function setup(mode: "narrative" | "profile" = "narrative") {
  const document = createEmptyMemoryDocument("user-1", now, { mode });
  const engine = new MemoryEngine(new JsonFileStore("unused-unified-contract"), { now: () => now });
  document.units.push(makeUnit({ id: "raw-report", level: "raw", taskId: "report", scope: "task", scopeId: "report" }));
  if (mode === "narrative") document.narrative.tasks.push({ id: "report", title: "账单验收", application: "coding",
    status: "active", narrativeRole: "mainline", summary: oldText, goal: "整理验收报告",
    constraints: [oldText], decisions: [oldText], sourceIds: ["raw-report"], epochId: "report-epoch", updatedAt: now });
  const proposal: NarrativeFormationProposal = { action: "new", statement: oldText, facet: "task_domain",
    scope: "task", authority: "explicit", basis: "explicit_statement", exclusions: [], sourceIds: ["raw-report"], confidence: 1 };
  const first = materializeNarrativeFormation(document, context, proposal);
  engine.applyPatches(document, first.patches);
  const rule = document.narrative.items[0]!;
  const checkpoint: NarrativeCheckpoint = { id: "report-checkpoint", taskId: "report", segmentId: "report-segment",
    branchRole: "mainline", status: "suspended", summary: "样例正常；生产尚未验收", sourceIds: ["raw-report"],
    anchors: [], eventIds: [], evidenceStatus: "aligned", createdAt: now, updatedAt: now, ruleRefs: [{ itemId: rule.id }] };
  const correct = () => materializeNarrativeFormation(document, { ...context, turnId: "correct-report" }, {
    ...proposal, action: "supersede", targetItemId: rule.id, statement: newText,
  });
  return { document, engine, rule, checkpoint, correct, proposal };
}

test("Task and checkpoint project a single latest body while unrelated progress survives", () => {
  const h = setup();
  const historical = { ...createSpaceNarrativeRef(h.document, "plain", "item", h.rule.id), purpose: "historical" as const };
  h.engine.applyPatches(h.document, [{ op: "upsert_checkpoint", checkpoint: h.checkpoint }]);
  const progress = makeUnit({ id: "progress", content: "样例导出正常，生产未验收", taskId: "report", scope: "task", scopeId: "report" });
  h.engine.applyPatches(h.document, [{ op: "add_unit", unit: progress }, ...h.correct().patches]);
  const view = h.engine.buildView(h.document, { context, queries: [{ ids: [progress.id] }], visibleSourceIds: [] });
  const frames = new PromptComposer().buildPromptFrames(view, {});
  const prompt = frames.map((frame) => frame.content).join("\n");
  assert.equal(prompt.split(newText).length - 1, 1);
  assert.ok(!prompt.includes(oldText));
  assert.ok(prompt.includes("账单验收"));
  assert.ok(!prompt.includes("整理验收报告")); // initial goal is historical, not another rule channel
  assert.deepEqual(view.task?.ruleRefs, [{ itemId: h.rule.id }]);
  assert.deepEqual(view.checkpoint?.ruleRefs, [{ itemId: h.rule.id }]);
  assert.equal(view.evidence[0]?.id, progress.id);
  assert.equal(h.document.narrative.checkpoints[0]!.status, "suspended");
  assert.equal(h.document.narrative.tasks[0]!.constraints?.[0], oldText); // audit context is not rewritten
  assert.equal(h.document.narrative.tasks[0]!.goal, "整理验收报告");
  const snapshot = resolveHistoricalNarrativeRef(h.document.narrative, historical);
  assert.equal(snapshot.completeness, "complete");
  assert.equal((snapshot.value as NarrativeItem).statement, oldText);
});

for (const order of ["before", "after"] as const) test(`rule dependency invalidation uses the final batch image (${order})`, () => {
  const h = setup();
  const baseline = narrativeMutationBaseline(h.rule);
  const checkpoint = { ...h.checkpoint, ruleDependencies: [baseline] };
  const dependent = makeUnit({ id: "derived-rule", taskId: "report", scope: "task", scopeId: "report",
    ruleDependencies: [{ ...baseline, spaceId: "plain" }] });
  const derived: MemoryPatch[] = [{ op: "upsert_checkpoint", checkpoint }, { op: "add_unit", unit: dependent }];
  const correction = h.correct().patches;
  h.engine.applyPatches(h.document, order === "before" ? [...derived, ...correction] : [...correction, ...derived]);
  assert.equal(h.document.units.find((unit) => unit.id === dependent.id)!.status, "stale");
  assert.equal(h.document.narrative.checkpoints[0]!.status, "stale");
  const view = h.engine.buildView(h.document, { context, queries: [{ ids: [dependent.id] }], visibleSourceIds: [] });
  assert.equal(view.checkpoint, undefined);
  assert.deepEqual(view.evidence, []);
});

test("evidence-only reinforcement preserves dependencies and behavior revision", () => {
  const h = setup();
  h.engine.applyPatches(h.document, [{ op: "upsert_checkpoint", checkpoint: { ...h.checkpoint,
    ruleDependencies: [narrativeMutationBaseline(h.rule)] } }]);
  const reinforced = materializeNarrativeFormation(h.document, context, { ...h.proposal, action: "reinforce",
    targetItemId: h.rule.id, confidence: 0.95 });
  h.engine.applyPatches(h.document, reinforced.patches);
  assert.equal(h.document.narrative.items[0]!.revision, 1);
  assert.equal(h.document.narrative.transitions.length, 0);
  assert.equal(h.document.narrative.checkpoints[0]!.status, "suspended");
});

for (const invalidity of ["expiry", "scope", "withdrawal"] as const) test(`read-time dependency checks exclude ${invalidity} without waiting for a write`, async () => {
  const h = setup();
  if (invalidity === "expiry") h.rule.expiresAt = now + 10;
  const baseline = narrativeMutationBaseline(h.rule);
  const dependent = makeUnit({ id: "dependent", taskId: "report", scope: "task", scopeId: "report",
    ruleDependencies: [{ ...baseline, spaceId: "plain" }] });
  h.engine.applyPatches(h.document, [{ op: "add_unit", unit: dependent }, { op: "upsert_checkpoint",
    checkpoint: { ...h.checkpoint, ruleDependencies: [baseline] } }]);
  if (invalidity === "scope") h.document.narrative.items[0]!.scopeId = "meeting";
  if (invalidity === "withdrawal") h.document.narrative.items[0]!.status = "revoked";
  const readContext = { ...context, now: now + 20 };
  assert.deepEqual(h.engine.search(h.document, { ids: [dependent.id], now: readContext.now }), []);
  assert.equal((await h.engine.retrieve(h.document, { entityId: "user-1",
    query: { ids: [dependent.id], now: readContext.now } })).units.length, 0);
  assert.equal(h.engine.buildView(h.document, { context: readContext, queries: [], visibleSourceIds: [] }).checkpoint, undefined);
});

test("paused Task dependencies stay valid; foreign application and Task cannot borrow the rule", () => {
  const h = setup();
  h.document.narrative.tasks[0]!.status = "paused";
  const baseline = narrativeMutationBaseline(h.rule);
  assert.equal(checkpointDependenciesValid(h.document.narrative, { ...h.checkpoint, ruleDependencies: [baseline] }, now), true);
  const own = makeUnit({ id: "own", taskId: "report", scope: "task", scopeId: "report", ruleDependencies: [{ ...baseline, spaceId: "plain" }] });
  h.document.units.push(own, { ...own, id: "foreign-app", application: "work" }, { ...own, id: "foreign-task", taskId: "meeting", scopeId: "meeting" });
  assert.deepEqual(h.engine.search(h.document, { levels: ["phenomenon"], now }).map((unit) => unit.id), ["own"]);
});

for (const mode of ["narrative", "profile"] as const) test(`accepted history is complete in ${mode}, including legacy missing revision`, () => {
  const h = setup(mode);
  delete h.rule.revision;
  const historical = { ...createSpaceNarrativeRef(h.document, "plain", "item", h.rule.id), purpose: "historical" as const };
  const original = structuredClone(h.rule);
  h.engine.applyPatches(h.document, h.correct().patches);
  validateMemoryDocument(h.document, "user-1");
  validateMemoryDocument(h.document, "user-1");
  assert.deepEqual(h.document.narrative.transitions[0]!.before.item, original);
  const resolved = resolveHistoricalNarrativeRef(h.document.narrative, historical);
  assert.equal(resolved.completeness, "complete");
  assert.deepEqual(resolved.value, original);
  // Legacy slim history stays readable but cannot pretend to restore omitted fields.
  for (const side of ["before", "after"] as const) {
    const snapshot = h.document.narrative.transitions[0]![side];
    delete snapshot.item;
    const { contentHash: _hash, ...projection } = snapshot;
    snapshot.contentHash = hashContent(JSON.stringify(projection));
  }
  validateMemoryDocument(h.document, "user-1");
  assert.equal(resolveHistoricalNarrativeRef(h.document.narrative, historical).completeness, "partial");
});

test("current pointer follows a unique successor and rejects ambiguous successors", () => {
  const h = setup();
  const successor = { ...h.rule, id: "successor", statement: newText, supersedes: h.rule.id };
  h.engine.applyPatches(h.document, [{ op: "upsert_narrative", item: successor }]);
  assert.deepEqual(resolveCurrentRuleRefs(h.document.narrative, [{ itemId: h.rule.id }], context).map((item) => item.id), [successor.id]);
  h.document.narrative.items.push({ ...successor, id: "ambiguous-successor" });
  assert.deepEqual(resolveCurrentRuleRefs(h.document.narrative, [{ itemId: h.rule.id }], context), []);
});

test("legacy formation copies normalize to the existing guarded owner; conflicting payloads fail", () => {
  const h = setup();
  const patch: MemoryPatch = { op: "upsert_narrative", item: h.rule };
  const decision = { patches: [structuredClone(patch)], stagedPatches: [structuredClone(patch)],
    pendingCandidate: { patches: [structuredClone(patch)] }, candidateFormation: { patches: [structuredClone(patch)] } } as ProtocolDecision;
  normalizeFormationEffects(decision);
  normalizeFormationEffects(decision);
  assert.equal(decision.pendingCandidate!.patches.length, 1);
  assert.deepEqual(decision.patches, []);
  assert.deepEqual(decision.stagedPatches, []);
  assert.equal(decision.candidateFormation!.patches, undefined);
  assert.deepEqual(decision.candidateFormation!.effectKeys, [protocolEffectKey(patch)]);
  assert.equal(formationEffects(decision).length, 1);
  const conflicting = { patches: [patch], candidateFormation: { patches: [{ ...patch, item: { ...h.rule, statement: "different" } }] } } as ProtocolDecision;
  assert.throws(() => normalizeFormationEffects(conflicting), /Conflicting formation effects/);
});
