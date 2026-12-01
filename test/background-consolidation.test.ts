import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { hashContent } from "../src/core/memory-tape.js";
import { getNarrativeState } from "../src/core/narrative-spaces.js";
import { materializeNarrativeFormation } from "../src/core/narrative-formation.js";
import type { MemoryDocument, MemoryPatch, NarrativeCheckpoint, NarrativeEvent, SegmentRecord } from "../src/core/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController, type PromptFlowControllerOptions } from "../src/prompt-flow/PromptFlowController.js";
import type { TurnInput } from "../src/prompt-flow/types.js";
import type { MemoryProtocol, ProtocolClosedSegmentInput, ProtocolDecision, SegmentCognitionResult } from "../src/protocol/MemoryProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { validateMemoryDocument } from "../src/storage/schema.js";
import { materializeClosedSegmentResult, parseSegmentUnderstanding } from "../src/protocol/semantic-decision.js";
import { noOpSegmentUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}

function input(id: string, taskId?: string, space = "plain", sessionId = "session-1"): TurnInput {
  const context = makeContext({ turnId: id, taskId, narrativeSpaceId: space, sessionId });
  return { context, userObservation: makeObservation({ id, context, content: `Prepare the ${id} report` }),
    transcript: { messages: [{ messageId: id, role: "user", text: id, sourceIds: [id] }], visibleSourceIds: [id] } };
}

function result(request: ProtocolClosedSegmentInput): SegmentCognitionResult {
  const segment = request.segment;
  const checkpoint: NarrativeCheckpoint = {
    id: `checkpoint-${segment.id}`, taskId: segment.taskId, segmentId: segment.id,
    branchRole: segment.branchRole, status: "suspended", summary: "Report ready for review",
    sourceIds: [...segment.sourceIds], anchors: [], eventIds: [], evidenceStatus: "aligned",
    createdAt: segment.frozenAt!, updatedAt: request.context.now,
  };
  return { patches: [{ op: "upsert_checkpoint", checkpoint },
    { op: "upsert_segment", segment: { ...segment, status: "consolidated", checkpointId: checkpoint.id } },
    { op: "publish_checkpoint", taskId: segment.taskId, checkpointId: checkpoint.id }] };
}

for (const relation of ["pointer", "checkpoint_dependency", "unit_dependency", "evidence_only"] as const) {
  test(`delayed consolidation validates live rule relationships: ${relation}`, async (t) => {
    const h = await harness(t);
    const prepared = await h.complete("report");
    await h.mutate((doc) => {
      const formed = materializeNarrativeFormation(doc, prepared.context, {
        action: "new", statement: "报告附十行样例", facet: "task_domain", scope: "task",
        authority: "explicit", basis: "explicit_statement", exclusions: [],
        sourceIds: doc.narrative.segments[0]!.sourceIds, confidence: 1,
      });
      h.engine.applyPatches(doc, formed.patches);
      // Closing a task pauses it. Its rules still apply to its own checkpoint.
      doc.narrative.tasks[0]!.status = "paused";
    });
    const rule = (await h.load()).narrative.items[0]!;
    const gate = h.gate();
    await h.controller.closeSessionSegment(prepared.context);
    const request = await gate.called.promise;
    const base = noOpSegmentUnderstanding();
    const output = materializeClosedSegmentResult(parseSegmentUnderstanding({ ...base,
      checkpoint: { ...base.checkpoint, ruleIds: [rule.id],
        usedRuleIds: relation === "checkpoint_dependency" || relation === "evidence_only" ? [rule.id] : [] },
      memories: [{ content: "样例导出正常，生产尚未验收", facet: "task_domain", scope: "task",
        level: "phenomenon", confidence: 0.99, sourceIndexes: [0],
        usedRuleIds: relation === "unit_dependency" || relation === "evidence_only" ? [rule.id] : [] }],
    }), request);
    await h.mutate((doc) => {
      if (relation === "evidence_only") {
        doc.narrative.items[0]!.confidence = 0.95;
        doc.narrative.items[0]!.supportingTaskIds = [prepared.taskId!];
      } else h.engine.applyPatches(doc, materializeNarrativeFormation(doc, prepared.context, {
        action: "supersede", targetItemId: rule.id, statement: "报告只附校验摘要", facet: "task_domain", scope: "task",
        authority: "explicit", basis: "explicit_statement", exclusions: [],
        sourceIds: rule.sourceIds, confidence: 1,
      }).patches);
    });
    gate.done.resolve(output);
    await h.controller.awaitConsolidation(prepared.segmentId!);
    const saved = await h.load();
    if (relation === "pointer" || relation === "evidence_only") {
      assert.equal(saved.narrative.checkpoints.length, 1);
      assert.deepEqual(saved.narrative.checkpoints[0]!.ruleRefs, [{ itemId: rule.id }]);
      const view = h.engine.buildView(saved, { context: prepared.context, queries: [], visibleSourceIds: [] });
      assert.equal(view.checkpoint?.id, saved.narrative.checkpoints[0]!.id);
      assert.equal(view.narrative[0]!.statement, relation === "pointer" ? "报告只附校验摘要" : rule.statement);
      assert.equal(saved.units.filter((unit) => unit.level !== "raw").length, 1);
    } else {
      assert.equal(saved.narrative.checkpoints.length, 0);
      assert.equal(saved.units.filter((unit) => unit.level !== "raw").length, 0);
      assert.match(String(saved.audits?.at(-1)?.metadata?.message), /checkpoint_rule_changed|unit_rule_changed/);
    }
  });
}

async function harness(t: test.TestContext, onConsolidation?: PromptFlowControllerOptions["onConsolidation"]) {
  const root = await mkdtemp(path.join(tmpdir(), "mem-background-"));
  const gates: Array<{ called: ReturnType<typeof deferred<ProtocolClosedSegmentInput>>; done: ReturnType<typeof deferred<SegmentCognitionResult>> }> = [];
  let decision: ProtocolDecision = {};
  let calls = 0;
  const protocol: MemoryProtocol = {
    id: "background-test",
    understand: async (request) => {
      if (request.kind === "current_signal") return { kind: "current_signal", decision: structuredClone(decision) };
      const gate = gates[calls++]!;
      gate.called.resolve(request);
      return { kind: "closed_segment", result: await gate.done.promise };
    },
    compress: async () => ({ patches: [] }),
  };
  const engine = new MemoryEngine(new JsonFileStore(root));
  // Identical timestamps intentionally ensure ownership cannot rely on time alone.
  const controller = new PromptFlowController({ engine, protocol, composer: new PromptComposer(), now: () => 100, onConsolidation });
  t.after(async () => {
    for (const gate of gates) gate.done.resolve({ patches: [] });
    await Promise.all(gates.map(async (gate) => {
      // Only already-started calls need draining.
      if (gates.indexOf(gate) < calls) await controller.awaitConsolidation((await gate.called.promise).segment.id);
    }));
    await rm(root, { recursive: true, force: true });
  });
  const gate = () => {
    const entry = { called: deferred<ProtocolClosedSegmentInput>(), done: deferred<SegmentCognitionResult>() };
    gates.push(entry); return entry;
  };
  const complete = async (id: string, taskId?: string, space = "plain", sessionId = "session-1") => {
    const prepared = await controller.prepareTurn(input(id, taskId, space, sessionId));
    await controller.finishTurn(prepared, { observations: [], finishReason: "complete" });
    return prepared;
  };
  return { engine, controller, gate, complete, calls: () => calls,
    decide: (value: ProtocolDecision) => { decision = value; },
    load: () => engine.open(makeContext()),
    mutate: (change: (document: MemoryDocument) => void) => engine.update("user-1", change) };
}

function setCompetingCommittedOwner(segment: SegmentRecord, checkpointId = "new-owner-checkpoint"): void {
  const attemptId = `${segment.consolidationAttempt!.attemptId}-new-owner`;
  segment.status = "consolidated";
  segment.checkpointId = checkpointId;
  segment.consolidation = { status: "committed", phase: "publication", reason: "new_owner",
    timestamp: 101, attemptId, checkpointId };
  segment.consolidationAttempt = { ...segment.consolidationAttempt!, attemptId, status: "committed", updatedAt: 101 };
}

test("legal derived evidence and checkpoint publish together, without changing live focus", async (t) => {
  const h = await harness(t);
  const first = await h.complete("samples");
  const gate = h.gate();
  await h.controller.closeSessionSegment(first.context);
  const request = await gate.called.promise;
  const update = materializeClosedSegmentResult(parseSegmentUnderstanding({ ...noOpSegmentUnderstanding(),
    memories: [{ content: "样例导出正常，生产尚未验收", facet: "task_domain", scope: "task", level: "phenomenon", confidence: 0.99, sourceIndexes: [0] }],
  }), request);
  const before = await h.load();
  gate.done.resolve(update);
  await h.controller.awaitConsolidation(first.segmentId!);
  const saved = await h.load();
  assert.equal(saved.narrative.segments[0]!.status, "consolidated");
  assert.equal(saved.narrative.segments[0]!.consolidation?.status, "committed");
  assert.equal(saved.narrative.segments[0]!.consolidation?.publication, "current");
  assert.equal(saved.narrative.segments[0]!.consolidation?.checkpointId, saved.narrative.checkpoints[0]!.id);
  assert.equal(saved.narrative.checkpoints.length, 1);
  assert.equal(saved.units.filter((unit) => unit.level !== "raw").length, 1);
  assert.deepEqual(saved.units.find((unit) => unit.level !== "raw")!.sourceIds, request.segment.sourceIds);
  assert.deepEqual(saved.sessions[0]!.focus, before.sessions[0]!.focus);
});

for (const scenario of ["historical", "reinforced", "pointer_replaced", "prose_replaced", "unrelated"] as const) {
  test(`Event reference contract survives actual asynchronous publication: ${scenario}`, async (t) => {
    const h = await harness(t);
    const prepared = await h.complete("report");
    const space = (await h.load()).narrativeSpaces.find((entry) => entry.id === prepared.context.narrativeSpaceId)!;
    const decision = (id: string, replaces?: string): NarrativeEvent => ({
      id, taskId: prepared.taskId!, segmentId: prepared.segmentId, kind: "decision",
      summary: id === "A" ? "Use sample" : "Use checksum", eventContractVersion: 2, decisionUse: "current",
      supersedesEventId: replaces,
      attribution: { requestId: id, entryId: id, effectKey: id, protocolId: space.protocolId, protocolVersion: space.protocolVersion },
      reportedAt: 100, publishedAt: 100, timezone: "UTC", sourceIds: [], anchors: [], confidence: 1, status: "active",
    });
    await h.mutate((doc) => {
      const sources = doc.narrative.segments[0]!.sourceIds;
      h.engine.applyPatches(doc, [{ op: "upsert_event", event: { ...decision("A"), sourceIds: [...sources] } }]);
      if (scenario === "historical") h.engine.applyPatches(doc,
        [{ op: "upsert_event", event: { ...decision("B", "A"), sourceIds: [...sources] } }]);
    });
    const gate = h.gate();
    await h.controller.closeSessionSegment(prepared.context);
    const request = await gate.called.promise;
    const base = noOpSegmentUnderstanding();
    const used = scenario === "pointer_replaced" ? [] : ["A"];
    const output = materializeClosedSegmentResult(parseSegmentUnderstanding({ ...base, schemaVersion: 4,
      checkpoint: { ...base.checkpoint, summary: "Report work in progress",
        coveredEventIds: scenario === "historical" ? ["A", "B"] : ["A"], usedEventIds: used,
        decisionIds: scenario === "historical" ? ["B"] : ["A"] },
      memories: [{ content: scenario === "historical" ? "The earlier sample choice is historical" : "Report work in progress",
        facet: "task_domain", scope: "task", level: "phenomenon", confidence: 1,
        sourceIndexes: [0], usedRuleIds: [], usedEventIds: used }],
    }), request);
    assert.ok(output.checkpoint, "compiler must accept its disclosed catalog");
    await h.mutate((doc) => {
      if (scenario === "reinforced") {
        const raw = { ...structuredClone(doc.units[0]!), id: "additional-raw", sourceIds: [] };
        doc.units.push(raw);
        h.engine.applyPatches(doc, [{ op: "upsert_event", event: { ...doc.narrative.events[0]!,
          sourceIds: [...doc.narrative.events[0]!.sourceIds, raw.id], confidence: 0.95 } }]);
      }
      if (scenario === "pointer_replaced" || scenario === "prose_replaced") h.engine.applyPatches(doc,
        [{ op: "upsert_event", event: { ...decision("B", "A"), sourceIds: [...doc.narrative.segments[0]!.sourceIds] } }]);
      if (scenario === "unrelated") h.engine.applyPatches(doc,
        [{ op: "upsert_event", event: { ...decision("unrelated"), sourceIds: [...doc.narrative.segments[0]!.sourceIds] } }]);
    });
    gate.done.resolve(output);
    await h.controller.awaitConsolidation(prepared.segmentId!);
    const saved = await h.load();
    const memories = saved.units.filter((unit) => unit.level !== "raw");
    if (scenario === "prose_replaced") {
      assert.equal(saved.narrative.segments[0]!.status, "failed");
      assert.equal(saved.narrative.checkpoints.length, 0);
      assert.equal(memories.length, 0);
      assert.match(String(saved.audits?.at(-1)?.metadata?.message), /unit_event_changed/);
      return;
    }
    assert.equal(saved.narrative.segments[0]!.status, "consolidated");
    assert.equal(saved.narrative.tasks[0]!.publishedCheckpointId, output.checkpoint.id);
    assert.equal(saved.narrative.checkpoints.length, 1);
    assert.equal(memories.length, 1);
    const view = h.engine.buildView(saved, { context: prepared.context, queries: [], visibleSourceIds: [] });
    assert.equal(view.checkpoint?.id, output.checkpoint.id);
    assert.deepEqual(view.checkpoint?.decisionRefs, [{ eventId: scenario === "historical" || scenario === "pointer_replaced" ? "B" : "A" }]);
    if (scenario === "reinforced") assert.ok(saved.narrative.events[0]!.sourceIds.includes("additional-raw"));
  });
}

for (const outcome of ["empty", "unterminated", "mixed_failed"] as const) test(`invalid archive batch is terminal and atomic: ${outcome}`, async (t) => {
  const h = await harness(t);
  const first = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(first.context);
  const request = await gate.called.promise;
  const output = result(request);
  if (outcome === "empty") output.patches = [];
  if (outcome === "unterminated") output.patches = output.patches.filter((patch) => patch.op !== "upsert_segment");
  if (outcome === "mixed_failed") output.patches.find((patch) => patch.op === "upsert_segment")!.segment.status = "failed";
  gate.done.resolve(output);
  await h.controller.awaitConsolidation(first.segmentId!);
  const saved = await h.load();
  assert.equal(saved.narrative.segments[0]!.status, "failed");
  assert.equal(saved.narrative.checkpoints.length, 0);
  assert.equal(saved.narrative.tasks[0]!.publishedCheckpointId, undefined);
  assert.equal(saved.units.filter((unit) => unit.level !== "raw").length, 0);
  assert.equal(saved.audits?.at(-1)?.metadata?.phase, "publication");
});

for (const change of ["delete_segment", "source_deleted", "source_revoked", "source_content", "source_expired", "host_commit_revoked", "sealed_range", "task_ownership", "protocol", "space_disabled", "new_owner"] as const) {
  for (const outcome of ["success", "failure"] as const) test(`background ${outcome} cannot overwrite invalidated ${change}`, async (t) => {
    const h = await harness(t);
    const prepared = await h.complete("report");
    const gate = h.gate();
    await h.controller.closeSessionSegment(prepared.context);
    const request = await gate.called.promise;
    await h.mutate((doc) => {
      const state = getNarrativeState(doc, "plain");
      const segment = state.segments.find((entry) => entry.id === prepared.segmentId)!;
      const source = doc.units.find((entry) => entry.id === segment.sourceIds[0])!;
      if (change === "delete_segment") state.segments = state.segments.filter((entry) => entry.id !== segment.id);
      if (change === "source_deleted") doc.units = doc.units.filter((entry) => entry.id !== source.id);
      if (change === "source_revoked") source.status = "stale";
      if (change === "source_content") { source.content = "The user corrected the report"; source.contentHash = hashContent(source.content); }
      if (change === "source_expired") source.expiresAt = 99;
      if (change === "host_commit_revoked") {
        // Simulate withdrawn success evidence in a legacy record, not a late cancel of a committed turn.
        doc.sessions[0]!.turns[0]!.status = "aborted";
        delete doc.sessions[0]!.turns[0]!.lifecycle;
      }
      if (change === "sealed_range") segment.endTurnId = "changed-end";
      if (change === "task_ownership") { state.tasks[0]!.visibility = "session"; state.tasks[0]!.ownerSessionId = "foreign"; }
      if (change === "protocol") {
        doc.narrativeSpaces[0]!.protocolVersion = "2";
        for (const session of doc.sessions) for (const entry of session.preparations ?? []) entry.protocolVersion = "2";
      }
      if (change === "space_disabled") doc.narrativeSpaces[0]!.status = "disabled";
      if (change === "new_owner") {
        segment.status = "consolidated";
        segment.checkpointId = "new-owner-checkpoint";
        segment.consolidation = { status: "committed", phase: "publication", reason: "new_owner",
          timestamp: 101, attemptId: `${segment.consolidationAttempt!.attemptId}-new-owner`, checkpointId: "new-owner-checkpoint" };
        segment.consolidationAttempt = { ...segment.consolidationAttempt!, attemptId: `${segment.consolidationAttempt!.attemptId}-new-owner`, status: "committed", updatedAt: 101 };
      }
    });
    const before = await h.load();
    if (outcome === "success") gate.done.resolve(result(request));
    else gate.done.reject(new Error("Delayed network failure"));
    await h.controller.awaitConsolidation(prepared.segmentId!);
    const saved = await h.load();
    assert.deepEqual(saved.narrative.segments, before.narrative.segments);
    assert.deepEqual(saved.narrative.tasks, before.narrative.tasks);
    assert.equal(saved.narrative.checkpoints.length, 0);
    const boundary = (saved.audits ?? []).filter((entry) => entry.metadata?.phase === (outcome === "success" ? "publication" : "failure_cleanup"));
    assert.equal(boundary.length, 1);
    assert.ok(boundary[0]!.metadata?.reasonCode);
  });
}

for (const diagnostics of ["failed", "skipped"] as const) test(`stale ${diagnostics} diagnostics do not fail the newer owner`, async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  await gate.called.promise;
  await h.mutate((doc) => { setCompetingCommittedOwner(doc.narrative.segments[0]!); });
  gate.done.resolve({ patches: [], diagnostics: { status: diagnostics, purpose: "segment_understanding" } });
  await h.controller.awaitConsolidation(prepared.segmentId!);
  assert.equal((await h.load()).narrative.segments[0]!.status, "consolidated");
});

test("old committed archive survives current cancellation and unrelated Session progress", async (t) => {
  const h = await harness(t);
  const first = await h.complete("old-report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(first.context);
  const request = await gate.called.promise;
  const current = await h.controller.prepareTurn(input("new-report", first.taskId));
  await h.controller.abortTurn(current, "host cancelled");
  const other = await h.complete("meeting", undefined, "plain", "session-2");
  await h.mutate((doc) => { doc.narrative.tasks.find((entry) => entry.id === first.taskId)!.summary = "Newer task summary"; });
  const before = await h.load();
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(first.segmentId!);
  const saved = await h.load();
  assert.equal(saved.narrative.checkpoints.length, 1);
  assert.equal(saved.narrative.tasks.find((entry) => entry.id === first.taskId)!.summary, "Newer task summary");
  assert.deepEqual(saved.sessions.map((entry) => entry.focus), before.sessions.map((entry) => entry.focus));
  assert.equal(saved.sessions.find((entry) => entry.sessionId === other.context.sessionId)!.currentTaskId, other.taskId);
});

test("newer checkpoint finishes first; older valid archive does not move the recovery pointer backwards", async (t) => {
  const h = await harness(t);
  const first = await h.complete("first-report");
  const oldGate = h.gate();
  await h.controller.closeSessionSegment(first.context);
  const older = await oldGate.called.promise;
  const second = await h.complete("second-report", first.taskId);
  const newGate = h.gate();
  await h.controller.closeSessionSegment(second.context);
  const newer = await newGate.called.promise;
  newGate.done.resolve(result(newer));
  await h.controller.awaitConsolidation(second.segmentId!);
  oldGate.done.resolve(result(older));
  await h.controller.awaitConsolidation(first.segmentId!);
  const saved = await h.load();
  assert.equal(saved.narrative.checkpoints.length, 2);
  assert.equal(saved.narrative.tasks[0]!.publishedCheckpointId, `checkpoint-${second.segmentId}`);
  assert.equal(saved.narrative.segments.find((entry) => entry.id === first.segmentId)!.consolidation?.publication, "not_current");
  assert.equal(saved.narrative.segments.find((entry) => entry.id === second.segmentId)!.consolidation?.publication, "current");
});

for (const collision of ["checkpoint_foreign", "checkpoint_changed", "unit_foreign", "event_foreign", "wrong_space", "bad_anchor", "bad_event_reference", "forbidden_focus"] as const) test(`publication rejects the whole result: ${collision}`, async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  const output = result(request);
  const checkpoint = output.patches.find((entry) => entry.op === "upsert_checkpoint")!.checkpoint;
  await h.mutate((doc) => {
    if (collision === "checkpoint_foreign" || collision === "checkpoint_changed") {
      doc.narrative.checkpoints.push({ ...checkpoint, segmentId: collision === "checkpoint_foreign" ? "foreign-segment" : checkpoint.segmentId, summary: "Already written by a different result" });
    }
    if (collision === "unit_foreign") doc.units.push(makeUnit({ id: "collision", taskId: "foreign", content: "Same content" }));
    if (collision === "event_foreign") {
      doc.narrative.segments.push({ ...request.segment, id: "foreign-segment" });
      doc.narrative.events.push({ id: "collision", taskId: prepared.taskId!, segmentId: "foreign-segment", kind: "fact", summary: "Foreign fact", reportedAt: 100, publishedAt: 100, timezone: "UTC", anchors: [], sourceIds: request.segment.sourceIds, confidence: 1, status: "active" });
    }
  });
  if (collision === "unit_foreign") output.patches.unshift({ op: "add_unit", unit: makeUnit({ id: "collision", taskId: prepared.taskId!, content: "Same content", sourceIds: request.segment.sourceIds }) });
  if (collision === "event_foreign") output.patches.unshift({ op: "upsert_event", event: { id: "collision", taskId: prepared.taskId!, segmentId: prepared.segmentId, kind: "fact", summary: "Overwrite", reportedAt: 100, publishedAt: 100, timezone: "UTC", anchors: [], sourceIds: request.segment.sourceIds, confidence: 1, status: "active" } });
  if (collision === "wrong_space") output.patches.find((entry) => entry.op === "upsert_checkpoint")!.spaceId = "foreign-space";
  if (collision === "bad_anchor") checkpoint.anchors = [{ kind: "result", text: "Foreign evidence", sourceIds: ["foreign-raw"] }];
  if (collision === "bad_event_reference") checkpoint.eventIds = ["foreign-event"];
  if (collision === "forbidden_focus") (output.patches as MemoryPatch[]).push({ op: "set_focus", sessionId: "session-1", focus: { currentRole: "mainline", currentThreadId: "foreign" } });
  const before = await h.load();
  gate.done.resolve(output);
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.deepEqual(saved.narrative.checkpoints, before.narrative.checkpoints);
  assert.deepEqual(saved.narrative.events, before.narrative.events);
  assert.deepEqual(saved.units, before.units);
  assert.deepEqual(saved.sessions[0]!.focus, before.sessions[0]!.focus);
  assert.equal(saved.narrative.segments[0]!.status, "failed");
  assert.match(String(saved.audits?.at(-1)!.metadata?.message), /ownership violation/);
});

test("unqualified background patches stay in their owning non-default protocol space", async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("report", undefined, "independent");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.equal(getNarrativeState(saved, "independent").checkpoints.length, 1);
  assert.equal(getNarrativeState(saved, "plain").checkpoints.length, 0);
});

for (const ending of ["aborted", "error", "commit_failed"] as const) test(`uncommitted switch ${ending} does not start consolidation`, async (t) => {
  const h = await harness(t);
  const first = await h.complete("report");
  h.decide({ transition: { kind: "switch", toTaskId: "next", cut: "before_current" }, stagedPatches: [{ op: "upsert_task", task: {
    id: "next", application: "coding", title: "Meeting", summary: "Meeting", status: "active", narrativeRole: "mainline", epochId: "meeting-epoch", sourceIds: [], updatedAt: 100,
  } }] });
  const pending = await h.controller.prepareTurn(input("switch"));
  if (ending === "commit_failed") {
    await h.mutate((doc) => { doc.narrative.segments[0]!.endTurnId = "changed"; });
    await assert.rejects(h.controller.finishTurn(pending, { observations: [], finishReason: "complete" }));
  } else await h.controller.finishTurn(pending, { observations: [], finishReason: ending });
  assert.equal(h.calls(), 0);
  assert.equal((await h.load()).narrative.segments.find((entry) => entry.id === first.segmentId)!.status, "active");
});

test("duplicate completion and boundary callbacks do not enqueue the same archive twice", async (t) => {
  const h = await harness(t);
  const first = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(first.context);
  const request = await gate.called.promise;
  await h.controller.closeSessionSegment(first.context);
  await h.controller.finishTurn(first, { observations: [], finishReason: "complete" });
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(first.segmentId!);
  assert.equal(h.calls(), 1);
  assert.equal((await h.load()).narrative.checkpoints.length, 1);
});

for (const change of ["delete_segment", "missing_source", "uncommitted_source"] as const) test(`startup rejects ${change} instead of reconstructing a frozen segment`, async (t) => {
  const h = await harness(t);
  const first = await h.complete("report");
  const update = h.engine.update.bind(h.engine);
  let invalidated = false;
  t.mock.method(h.engine, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => update(entityId, async (doc) => {
    const segment = doc.narrative.segments.find((entry) => entry.id === first.segmentId);
    if (!invalidated && segment?.status === "frozen") {
      invalidated = true;
      if (change === "delete_segment") doc.narrative.segments = [];
      if (change === "missing_source") doc.units = doc.units.filter((unit) => !segment.sourceIds.includes(unit.id));
      if (change === "uncommitted_source") {
        doc.sessions[0]!.turns[0]!.status = "aborted";
        delete doc.sessions[0]!.turns[0]!.lifecycle;
      }
    }
    return mutate(doc);
  }, beforeCommit));
  await h.controller.closeSessionSegment(first.context);
  await h.controller.awaitConsolidation(first.segmentId!);
  const saved = await h.load();
  assert.equal(h.calls(), 0);
  assert.equal(saved.narrative.checkpoints.length, 0);
  if (change === "delete_segment") assert.equal(saved.narrative.segments.length, 0);
  else assert.equal(saved.narrative.segments[0]!.status, "frozen");
  assert.equal(saved.audits?.at(-1)?.metadata?.phase, "start");
});

for (const race of ["none", "new_owner", "new_pointer"] as const) test(`empty evidence cleanup respects its live segment claim: ${race}`, async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("empty-report");
  // An authorized forget operation has removed the segment's evidence.
  await h.mutate((doc) => { doc.narrative.segments[0]!.sourceIds = []; doc.units = []; });
  const update = h.engine.update.bind(h.engine);
  let changed = false;
  t.mock.method(h.engine, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => update(entityId, async (doc) => {
    const segment = doc.narrative.segments[0]!;
    if (race !== "none" && !changed && segment.status === "consolidating") {
      changed = true;
      const checkpoint: NarrativeCheckpoint = { id: "new-empty-owner", taskId: segment.taskId, segmentId: segment.id,
        branchRole: segment.branchRole, status: "suspended", summary: "New owner", sourceIds: [], anchors: [],
        eventIds: [], evidenceStatus: "aligned", createdAt: 100, updatedAt: 100 };
      doc.narrative.checkpoints.push(checkpoint);
      doc.narrative.tasks[0]!.publishedCheckpointId = checkpoint.id;
      if (race === "new_owner") {
        segment.status = "consolidated";
        segment.checkpointId = checkpoint.id;
        segment.consolidation = { status: "committed", phase: "publication", reason: "new_owner",
          timestamp: 101, attemptId: `${segment.consolidationAttempt!.attemptId}-new-owner`, checkpointId: checkpoint.id };
        segment.consolidationAttempt = { ...segment.consolidationAttempt!, attemptId: `${segment.consolidationAttempt!.attemptId}-new-owner`, status: "committed", updatedAt: 101 };
      }
    }
    return mutate(doc);
  }, beforeCommit));
  await h.controller.closeSessionSegment(prepared.context);
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.equal(h.calls(), 0);
  assert.equal(saved.narrative.segments[0]!.status, race === "new_pointer" ? "consolidating" : "consolidated");
  assert.equal(saved.narrative.segments[0]!.checkpointId, race === "new_owner" ? "new-empty-owner" : undefined);
  assert.equal(saved.narrative.tasks[0]!.publishedCheckpointId, race === "none" ? undefined : "new-empty-owner");
});

test("independent entities with identical segment IDs do not suppress each other's consolidation", async (t) => {
  const h = await harness(t);
  const first = await h.complete("report");
  const otherInput = input("report");
  otherInput.context.entityId = "user-2";
  const other = await h.controller.prepareTurn(otherInput);
  await h.controller.finishTurn(other, { observations: [], finishReason: "complete" });
  assert.equal(other.segmentId, first.segmentId);
  const firstGate = h.gate();
  const secondGate = h.gate();
  await h.controller.closeSessionSegment(first.context);
  const firstRequest = await firstGate.called.promise;
  await h.controller.closeSessionSegment(other.context);
  const secondRequest = await secondGate.called.promise;
  firstGate.done.resolve(result(firstRequest));
  secondGate.done.resolve(result(secondRequest));
  await h.controller.awaitConsolidation(first.segmentId!);
  assert.equal(h.calls(), 2);
  assert.equal((await h.load()).narrative.checkpoints.length, 1);
  assert.equal((await h.engine.open(other.context)).narrative.checkpoints.length, 1);
});

test("a revoked referenced event prevents checkpoint publication even when Raw is unchanged", async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("report");
  await h.mutate((doc) => {
    const segment = doc.narrative.segments[0]!;
    doc.narrative.events.push({ id: "report-event", taskId: segment.taskId, segmentId: segment.id,
      kind: "fact", summary: "Samples validated", reportedAt: 100, publishedAt: 100, timezone: "UTC",
      sourceIds: segment.sourceIds, anchors: [], confidence: 1, status: "active" });
  });
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  await h.mutate((doc) => { doc.narrative.events.find((entry) => entry.id === "report-event")!.status = "stale"; });
  const output = result(request);
  output.patches.find((patch) => patch.op === "upsert_checkpoint")!.checkpoint.eventIds = ["report-event"];
  gate.done.resolve(output);
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.equal(saved.narrative.checkpoints.length, 0);
  assert.equal(saved.narrative.events.find((entry) => entry.id === "report-event")!.status, "stale");
  assert.match(String(saved.audits?.at(-1)?.metadata?.message), /checkpoint_event_dependencies_missing/);
});

test("background model failure is settled and delivered independently of foreground success", async (t) => {
  const outcomes: string[] = [];
  const h = await harness(t, async (_, __, result) => { outcomes.push(result.status); });
  const prepared = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  await gate.called.promise;
  gate.done.reject(new Error("provider unavailable"));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.deepEqual(outcomes, ["failed"]);
  assert.equal(saved.narrative.segments[0]!.consolidation?.status, "failed");
  assert.equal(saved.sessions[0]!.turns[0]!.status, "finished");
  assert.equal(saved.narrative.checkpoints.length, 0);
});

test("notification failure cannot relabel committed background work", async (t) => {
  let delivered = 0;
  const h = await harness(t, async () => { delivered++; throw new Error("toast unavailable"); });
  const prepared = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  gate.done.resolve(result(await gate.called.promise));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.equal(delivered, 1);
  assert.equal(saved.narrative.segments[0]!.consolidation?.status, "committed");
  assert.equal(saved.narrative.checkpoints.length, 1);
  assert.equal(saved.audits?.at(-1)?.metadata?.reasonCode, "notification_failed");
});

for (const detached of [false, true]) test(`notification acknowledgement respects its settlement, detached=${detached}`, async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  if (detached) await h.mutate((doc) => { setCompetingCommittedOwner(doc.narrative.segments[0]!); });
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const before = await h.load();
  const settled = before.audits!.find((entry) => entry.kind === "consolidation")!.metadata!.consolidationResult as
    import("../src/core/types.js").ConsolidationResult;
  await h.controller.consolidationNotification(prepared.context, prepared.segmentId!, { ...settled, timestamp: -1 }, "delivered");
  assert.deepEqual((await h.load()).narrative.segments, before.narrative.segments, "Unmatched acknowledgement cannot alter a different settlement");
  await h.controller.consolidationNotification(prepared.context, prepared.segmentId!, settled, "delivered");
  await h.controller.consolidationNotification(prepared.context, prepared.segmentId!, settled, "failed");
  const saved = await h.load();
  const auditResult = saved.audits!.find((entry) => entry.kind === "consolidation")!.metadata!.consolidationResult as typeof settled;
  assert.equal(auditResult.notification?.status, "delivered");
  if (detached) assert.deepEqual(saved.narrative.segments, before.narrative.segments, "Lost ownership leaves the segment untouched");
  else assert.equal(saved.narrative.segments[0]!.consolidation?.notification?.status, "delivered");
});

for (const written of [false, true]) test(`ambiguous publication reads back actual settlement, written=${written}`, async (t) => {
  const outcomes: string[] = [];
  const h = await harness(t, async (_, __, result) => { outcomes.push(result.status); });
  const prepared = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  const update = h.engine.update.bind(h.engine);
  let injected = false;
  t.mock.method(h.engine, "update", async <T>(id: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    if (!injected) {
      injected = true;
      if (written) await update(id, mutate, beforeCommit);
      throw new Error("write acknowledgement lost");
    }
    return update(id, mutate, beforeCommit);
  });
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.deepEqual(outcomes, [written ? "committed" : "unknown"]);
  assert.equal(saved.narrative.checkpoints.length, written ? 1 : 0);
  assert.equal(saved.narrative.segments[0]!.consolidation?.status, written ? "committed" : "unknown");
  assert.equal(h.calls(), 1, "No silent model replay");
});

test("publication storage failure cannot let subsequent failure cleanup overwrite a newer owner", async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  const update = h.engine.update.bind(h.engine);
  let failed = false;
  t.mock.method(h.engine, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    if (!failed) {
      failed = true;
      await update(entityId, (doc) => { setCompetingCommittedOwner(doc.narrative.segments[0]!); });
      throw new Error("Injected publication storage failure");
    }
    return update(entityId, mutate, beforeCommit);
  });
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const saved = await h.load();
  assert.equal(saved.narrative.segments[0]!.status, "consolidated");
  assert.equal(saved.narrative.checkpoints.length, 0);
  assert.equal(saved.audits?.at(-1)?.metadata?.reasonCode, "segment_changed");
});

test("first block explicitly reclaims an unknown consolidation attempt before scheduling a new owner", async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("recoverable-report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  const update = h.engine.update.bind(h.engine);
  let injected = false;
  t.mock.method(h.engine, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    if (!injected) {
      injected = true;
      throw new Error("write acknowledgement lost during consolidation recovery setup");
    }
    return update(entityId, mutate, beforeCommit);
  });
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const unknown = await h.load();
  const unknownSegment = unknown.narrative.segments[0]!;
  assert.equal(unknownSegment.status, "consolidating");
  assert.equal(unknownSegment.consolidation?.status, "unknown");
  assert.equal(unknownSegment.consolidationAttempt?.status, "unknown");
  const oldAttempt = unknownSegment.consolidationAttempt!.attemptId;
  assert.deepEqual(await h.controller.listConsolidationRecoveryCandidates(prepared.context, 0), [{
    segmentId: prepared.segmentId!, spaceId: "plain", status: "unknown", attemptId: oldAttempt,
    updatedAt: unknownSegment.consolidationAttempt!.updatedAt, reason: "explicit_readback_required",
  }]);

  const retryGate = h.gate();
  const recovery = await h.controller.recoverConsolidation(prepared.context, prepared.segmentId!, oldAttempt, {
    action: "reclaim", reason: "readback proved the publication transaction did not commit",
  });
  assert.equal(recovery, "reclaimed");
  const retryRequest = await retryGate.called.promise;
  retryGate.done.resolve(result(retryRequest));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const recovered = await h.load();
  const recoveredSegment = recovered.narrative.segments[0]!;
  assert.equal(recoveredSegment.status, "consolidated");
  assert.equal(recoveredSegment.consolidation?.status, "committed");
  assert.notEqual(recoveredSegment.consolidationAttempt?.attemptId, oldAttempt);
  assert.equal(recoveredSegment.consolidationAttempt?.status, "committed");
});

test("first block rejects consolidation recovery from the wrong session or turn owner", async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("owner-fenced-report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  const update = h.engine.update.bind(h.engine);
  let injected = false;
  t.mock.method(h.engine, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    if (!injected) {
      injected = true;
      throw new Error("write acknowledgement lost during owner fence setup");
    }
    return update(entityId, mutate, beforeCommit);
  });
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const unknown = await h.load();
  const segment = unknown.narrative.segments[0]!;
  const attemptId = segment.consolidationAttempt!.attemptId;
  await assert.rejects(
    h.controller.recoverConsolidation({ ...prepared.context, sessionId: "other-session", turnId: "other-turn" }, segment.id, attemptId, {
      action: "terminate", reason: "must be rejected by the persisted owner fence",
    }),
    /does not own the current attempt/,
  );
  const unchanged = await h.load();
  const unchangedSegment = unchanged.narrative.segments[0]!;
  assert.equal(unchangedSegment.status, "consolidating");
  assert.equal(unchangedSegment.consolidationAttempt?.attemptId, attemptId);
  assert.equal(unchangedSegment.consolidationAttempt?.status, "unknown");
});

test("first block can safely terminate an unknown consolidation without invoking the model again", async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("terminable-report");
  const gate = h.gate();
  await h.controller.closeSessionSegment(prepared.context);
  const request = await gate.called.promise;
  const update = h.engine.update.bind(h.engine);
  let injected = false;
  t.mock.method(h.engine, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    if (!injected) {
      injected = true;
      throw new Error("write acknowledgement lost during consolidation termination setup");
    }
    return update(entityId, mutate, beforeCommit);
  });
  gate.done.resolve(result(request));
  await h.controller.awaitConsolidation(prepared.segmentId!);
  const unknown = await h.load();
  const attemptId = unknown.narrative.segments[0]!.consolidationAttempt!.attemptId;
  const callsBefore = h.calls();
  const recovery = await h.controller.recoverConsolidation(prepared.context, prepared.segmentId!, attemptId, {
    action: "terminate", reason: "publication outcome cannot be verified safely",
  });
  const terminated = await h.load();
  assert.equal(recovery, "terminated");
  assert.equal(terminated.narrative.segments[0]!.status, "failed");
  assert.equal(terminated.narrative.segments[0]!.consolidation?.status, "failed");
  assert.equal(terminated.narrative.segments[0]!.consolidationAttempt?.status, "terminated");
  assert.equal(h.calls(), callsBefore);
});

test("fourth block schema rejects contradictory Segment and consolidation attempt states", async (t) => {
  const h = await harness(t);
  const prepared = await h.complete("segment-state-schema");
  const baseline = await h.load();
  const segmentId = prepared.segmentId!;
  const attempt = {
    attemptId: "attempt-schema",
    owner: { entityId: "user-1", spaceId: "plain", sessionId: "session-1", turnId: prepared.context.turnId },
    closeStatus: "completed" as const,
    status: "processing" as const,
    startedAt: 100,
    updatedAt: 100,
  };
  const invalidCases = [
    { name: "processing attempt on frozen Segment", segmentStatus: "frozen" as const, attemptStatus: "processing" as const },
    { name: "unknown result without matching unknown attempt", segmentStatus: "consolidating" as const,
      attemptStatus: "processing" as const, result: { status: "unknown", phase: "storage", reason: "x", timestamp: 100,
        attemptId: "another-attempt" } },
    { name: "committed result while attempt is processing", segmentStatus: "consolidated" as const,
      attemptStatus: "processing" as const },
    { name: "failed attempt on active Segment", segmentStatus: "active" as const, attemptStatus: "failed" as const,
      result: { status: "failed", phase: "cognition", reason: "x", timestamp: 100, attemptId: "attempt-schema" } },
    { name: "reclaimed attempt with stale unknown result", segmentStatus: "frozen" as const,
      attemptStatus: "reclaimed" as const, result: { status: "unknown", phase: "storage", reason: "x", timestamp: 100,
        attemptId: "attempt-schema" } },
  ] as const;

  for (const invalid of invalidCases) {
    const document = structuredClone(baseline);
    const state = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
    const segment = state.segments.find((entry) => entry.id === segmentId)!;
    segment.status = invalid.segmentStatus;
    segment.consolidationAttempt = { ...attempt, status: invalid.attemptStatus };
    segment.consolidation = "result" in invalid ? invalid.result : undefined;
    assert.throws(() => validateMemoryDocument(document, "user-1"), /legal lifecycle combination/, invalid.name);
  }

  const legal = structuredClone(baseline);
  const state = legal.narrativeSpaces.find((space) => space.id === "plain")!.state;
  const live = state.segments.find((entry) => entry.id === segmentId)!;
  live.status = "consolidating";
  live.consolidationAttempt = attempt;
  live.consolidation = undefined;
  validateMemoryDocument(legal, "user-1");

  const legalTerminalCombinations = [
    { name: "unknown", segmentStatus: "consolidating", attemptStatus: "unknown", resultStatus: "unknown" },
    { name: "committed", segmentStatus: "consolidated", attemptStatus: "committed", resultStatus: "committed" },
    { name: "failed", segmentStatus: "failed", attemptStatus: "failed", resultStatus: "failed" },
    { name: "terminated", segmentStatus: "failed", attemptStatus: "terminated", resultStatus: "failed" },
    { name: "discarded", segmentStatus: "frozen", attemptStatus: "discarded", resultStatus: "discarded" },
    { name: "reclaimed", segmentStatus: "frozen", attemptStatus: "reclaimed", resultStatus: undefined },
  ] as const;
  for (const combination of legalTerminalCombinations) {
    const document = structuredClone(baseline);
    const narrative = document.narrativeSpaces.find((space) => space.id === "plain")!.state;
    const candidate = narrative.segments.find((entry) => entry.id === segmentId)!;
    candidate.status = combination.segmentStatus;
    candidate.consolidationAttempt = { ...attempt, status: combination.attemptStatus };
    candidate.consolidation = combination.resultStatus === undefined ? undefined : {
      status: combination.resultStatus, phase: "test", reason: combination.name, timestamp: 101, attemptId: attempt.attemptId,
    };
    validateMemoryDocument(document, "user-1");
  }
});
