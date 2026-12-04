import assert from "node:assert/strict";
import test from "node:test";
import type { MemoryDocument, NarrativeItem, TurnPreparationRecord, TurnRecord } from "../src/core/types.js";
import { readMemoryArchive, type ArchiveQuery } from "../src/inspect/MemoryArchiveReader.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { encodeRecovery } from "../src/prompt-flow/turn-recovery.js";
import { indexedOperationStatus, operationOutcome, requestFulfillment } from "../src/protocol/operation-outcomes.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeUnit } from "./helpers.js";

const inspector = new MemoryInspector();
function addOperation(document: MemoryDocument, id = "one", sessionId = "source-session", taskId = "A") {
  const before: NarrativeItem = { id: `candidate-${id}`, revision: 1, statement: "Separate sample tests from production verification",
    status: "candidate", facet: "task_domain", authority: "explicit", scope: "task", scopeId: taskId, confidence: 1,
    supportingTaskIds: [], exclusions: [], sourceIds: ["original-raw"], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 };
  const after: NarrativeItem = { ...before, status: "published", authority: "confirmed", updatedAt: 2 };
  document.narrative.items.push(after);
  (document.narrative.candidateDecisions ??= []).push({ id: `decision-${id}`, action: "confirm", before, after: structuredClone(after),
    observationId: `message-${id}`, turnId: `turn-${id}`, actorKind: "primary", sourceIds: ["decision-raw"], createdAt: 2 });
  const result = { operation: "confirm_candidate", status: "applied", requestId: `request-${id}`, taskId,
    itemId: before.id, revision: 1, decisionId: `decision-${id}`, reasonCode: "candidate_decision_applied", reason: "private reason must not appear in the host summary" };
  const preparation: TurnPreparationRecord = { userMessageId: `message-${id}`, turnId: `turn-${id}`, spaceId: "plain",
    protocolId: "plain", protocolVersion: "1", inputHash: "input", sourceIds: [], hostCompletedAt: 2,
    operationResult: encodeRecovery(result), operationTrace: encodeRecovery([
      { stage: "candidate_commit", status: "completed", code: "candidate_decision_applied", detail: "private trace detail" },
    ]) };
  const finish = { decision: {}, stagedPatches: [], deferredRoutingPatches: [] };
  const turn: TurnRecord = { turnId: preparation.turnId, userMessageId: preparation.userMessageId, narrativeSpaceId: "plain",
    taskId, sourceIds: [], frameSnapshot: [], status: "finished", createdAt: 1, finishedAt: 2, recovery: encodeRecovery(finish) };
  let session = document.sessions.find((entry) => entry.sessionId === sessionId);
  if (session === undefined) { session = { sessionId, narrativeSpaceId: "plain", focus: { currentRole: "mainline" }, turns: [], preparations: [] }; document.sessions.push(session); }
  session.turns.push(turn); session.preparations!.push(preparation);
  document.units.push(makeUnit({ id: `raw-${id}`, level: "raw", sessionId, turnId: turn.turnId, application: "coding",
    sourceIds: [preparation.userMessageId], content: "FULL RAW MUST NOT BE LOADED" }));
  return { preparation, turn, result, finish, after };
}
function fixture() {
  const document = createEmptyMemoryDocument("user-1", 1);
  for (const id of ["A", "B", "private", "life"]) document.narrative.tasks.push({ id, title: id, summary: "private Task history",
    application: id === "life" ? "life" : "coding", status: "active", narrativeRole: "mainline", epochId: `epoch-${id}`,
    sourceIds: [], updatedAt: 1, visibility: id === "private" ? "session" : "application", ownerSessionId: "source-session" });
  return { document, ...addOperation(document) };
}

test("operation view separates host failures, superseding, preparation failures and commit failures without writing", async () => {
  for (const cause of ["host_error", "new_turn", "preparation_failure", "user_cancel", "unknown"] as const) {
    const f = fixture();
    f.document.narrative.candidateDecisions = [];
    delete f.preparation.hostCompletedAt;
    delete f.preparation.operationResult;
    delete f.preparation.operationTrace;
    f.turn.status = cause === "preparation_failure" ? "prepared" : "aborted";
    f.turn.lifecycle = { outcome: cause === "new_turn" ? "superseded" :
      ["host_error", "preparation_failure"].includes(cause) ? "failed" : "aborted",
      cause, observedAt: 3, commitStatus: "not_started" };
    const before = structuredClone(f.document);
    const result = row(f.document);
    assert.deepEqual(result.lifecycle, f.turn.lifecycle);
    assert.equal(result.host.status, cause === "host_error" ? "failed" : cause === "new_turn" ? "superseded" :
      cause === "preparation_failure" ? "unknown" : "aborted");
    assert.equal(result.commit.status, "not_committed");
    const archive = await readMemoryArchive(f.document, { view: "operations", taskId: "A", limit: 5 },
      { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "source-session", now: 3 });
    assert.deepEqual((archive.operations as any[])[0]?.lifecycle, f.turn.lifecycle);
    assert.deepEqual(f.document, before);
  }
});
const row = (document: MemoryDocument, id = "turn-one") =>
  (inspector.inspect(document, "operations") as Array<Record<string, any>>).find((entry) => entry.turnId === id)!;

test("ordinary transaction uses persisted lifecycle after recovery cleanup without inventing a rule receipt", () => {
  const f = fixture();
  delete f.preparation.operationResult;
  delete f.preparation.operationTrace;
  delete f.turn.recovery;
  f.document.narrative.candidateDecisions = [];
  assert.equal(row(f.document).commit.status, "unknown", "legacy finished alone proves no commit");
  f.turn.lifecycle = { outcome: "completed", cause: "unknown", observedAt: 3, commitStatus: "committed" };
  const before = structuredClone(f.document);
  assert.equal(row(f.document).commit.status, "committed");
  assert.equal(row(f.document).commit.evidence, "persisted_turn_lifecycle");
  assert.equal(row(f.document).result, undefined);
  assert.deepEqual(f.document, before);
  f.turn.status = "prepared";
  assert.notEqual(row(f.document).commit.status, "committed");
  f.turn.status = "finished";
  f.turn.lifecycle.outcome = "aborted";
  assert.notEqual(row(f.document).commit.status, "committed");
  f.turn.recovery = encodeRecovery(f.finish);
  assert.notEqual(row(f.document).commit.status, "committed", "a finish snapshot cannot override contradictory persisted lifecycle");
  delete f.turn.recovery;
  f.turn.lifecycle.outcome = "completed";
  f.preparation.operationResult = encodeRecovery({ nonsense: true });
  assert.equal(row(f.document).commit.status, "unknown", "invalid result cannot be hidden by transaction evidence");
  delete f.preparation.operationResult;
  f.turn.recovery = encodeRecovery({ malformed: true });
  assert.equal(row(f.document).commit.status, "unknown", "invalid recovery cannot be hidden by lifecycle evidence");
});

test("lifecycle commit failure and later recovery display the actual current outcome without erasing the failure trace", () => {
  const f = fixture();
  delete f.preparation.operationResult;
  f.document.narrative.candidateDecisions = [];
  f.preparation.operationTrace = encodeRecovery([
    { stage: "protocol_commit", status: "failed", code: "protocol_persistence_failed" },
  ]);
  f.turn.status = "prepared";
  f.turn.lifecycle = { outcome: "completed", cause: "unknown", observedAt: 3, commitStatus: "failed" };
  const failed = row(f.document);
  assert.equal(failed.host.status, "succeeded");
  assert.equal(failed.commit.status, "failed");
  assert.equal(failed.processing.status, "prepared", "the turn remains prepared until a lifecycle transition confirms failure");
  f.turn.status = "finished";
  f.turn.lifecycle = { ...f.turn.lifecycle, commitStatus: "committed", observedAt: 4 };
  const before = structuredClone(f.document);
  const recovered = row(f.document);
  assert.equal(recovered.processing.status, "finished");
  assert.equal(recovered.commit.status, "committed");
  assert.equal(recovered.processing.stoppedStage, "protocol_commit");
  assert.deepEqual(f.document, before);
});

test("completed trace is not a commit; host success, commit failure and notification failure are independent", () => {
  const f = fixture();
  f.document.narrative.candidateDecisions = [];
  f.preparation.operationResult = encodeRecovery({ ...f.result, status: "prepared" });
  delete f.preparation.hostCompletedAt;
  f.turn.status = "prepared";
  assert.equal(row(f.document).host.status, "unknown");
  assert.equal(row(f.document).commit.status, "pending");
  f.preparation.hostCompletedAt = 3;
  f.preparation.operationResult = encodeRecovery({ ...f.result, status: "failed" });
  f.preparation.operationTrace = encodeRecovery([{ stage: "candidate_commit", status: "failed", code: "candidate_persistence_failed" }]);
  f.document.audits ??= [];
  f.document.audits.push({ id: "diagnostic-failure", kind: "error", status: "failed", sessionId: "source-session",
    turnId: f.turn.turnId, timestamp: 4, metadata: { phase: "candidate_commit" } });
  f.turn.status = "prepared";
  assert.equal(row(f.document).host.status, "succeeded");
  assert.equal(row(f.document).commit.status, "pending", "prepared lifecycle remains pending despite failed result or diagnostics");
  assert.equal(row(f.document).processing.status, "prepared", "trace failure remains diagnostic without lifecycle authority");
  assert.equal(row(f.document).processing.stoppedStage, "candidate_commit");
  const successful = fixture();
  successful.preparation.notification = { status: "failed", timestamp: 3 };
  assert.equal(row(successful.document).commit.status, "committed");
  assert.equal(row(successful.document).notification.status, "failed");
});

test("request fulfillment, shared commit, and notification remain separate result axes", () => {
  const f = fixture();
  f.turn.lifecycle = { outcome: "completed", cause: "unknown", observedAt: 3, commitStatus: "committed" };
  f.preparation.notification = { status: "failed", timestamp: 3 };
  const completed = operationOutcome("request-1", "operations[0]", { kind: "memory_action", action: "remember" }, {
    status: "applied", reasonCode: "committed", reason: "The independent request was saved.",
  });
  const rejected = operationOutcome("request-2", "operations[1]", { kind: "memory_action", action: "remember" }, {
    status: "denied", reasonCode: "precondition_rejected", reason: "This request was rejected.",
  });
  f.preparation.operationResult = encodeRecovery({ operation: "integrate_memory", status: "prepared", fulfillment: "full",
    outcomeVersion: 1, outcomes: [completed, rejected], requestId: "request-1", entityId: "user-1", spaceId: "plain",
    protocolId: "plain", protocolVersion: "1", reason: "stale aggregate" });

  const before = structuredClone(f.document);
  const result = row(f.document);
  assert.equal(result.result.status, "denied");
  assert.equal(result.result.fulfillment, "partial");
  assert.equal(result.commit.status, "committed");
  assert.equal(result.notification.status, "failed");
  assert.deepEqual(f.document, before, "inspection derives the projection without rewriting the stored receipt");
});

test("ordinary request lifecycle projects preparation, commit, and notification as one reachable flow", () => {
  const f = fixture();
  const prepared = operationOutcome("request-1", "operations[0]", { kind: "memory_action", action: "remember" }, {
    status: "prepared", reasonCode: "awaiting_commit", reason: "Waiting for the shared transaction.",
  });
  f.preparation.operationResult = encodeRecovery({ operation: "integrate_memory", status: "prepared", fulfillment: "unknown",
    outcomeVersion: 1, outcomes: [prepared], requestId: "request-1", entityId: "user-1", spaceId: "plain",
    protocolId: "plain", protocolVersion: "1", reason: "stale aggregate" });
  f.turn.status = "prepared";
  f.turn.lifecycle = { outcome: "unknown", cause: "unknown", observedAt: 2, commitStatus: "prepared" };

  const awaitingCommit = row(f.document);
  assert.equal(awaitingCommit.result.status, "prepared");
  assert.equal(awaitingCommit.result.fulfillment, "unknown");
  assert.equal(awaitingCommit.commit.status, "pending");
  assert.equal(awaitingCommit.notification.status, "not_recorded");

  const applied = operationOutcome("request-1", "operations[0]", { kind: "memory_action", action: "remember" }, {
    status: "applied", reasonCode: "committed", reason: "The request effect was saved.",
  });
  f.preparation.operationResult = encodeRecovery({ operation: "integrate_memory", status: "prepared", fulfillment: "none",
    outcomeVersion: 1, outcomes: [applied], requestId: "request-1", entityId: "user-1", spaceId: "plain",
    protocolId: "plain", protocolVersion: "1", reason: "stale aggregate" });
  f.turn.status = "finished";
  f.turn.lifecycle = { outcome: "completed", cause: "unknown", observedAt: 3, commitStatus: "committed" };
  f.preparation.notification = { status: "failed", timestamp: 3 };

  const completed = row(f.document);
  assert.equal(completed.result.status, "applied");
  assert.equal(completed.result.fulfillment, "full");
  assert.equal(completed.commit.status, "committed");
  assert.equal(completed.notification.status, "failed", "delivery failure does not undo the saved request or Turn");
});

test("historical receipt and original decision ID survive later current-state changes and legacy abort", () => {
  const f = fixture();
  f.after.status = "revoked"; f.after.revision = 2;
  const result = row(f.document);
  assert.equal(result.commit.status, "committed");
  assert.equal(result.result.decisionId, "decision-one");
  assert.equal(result.historicalDecision.committedStatus, "published");
  assert.equal(result.historicalDecision.currentStateMatches, false);
  assert.equal(result.currentTarget.storedStatus, "revoked");
  assert.equal(result.currentTarget.revision, 2);
  f.preparation.operationResult = encodeRecovery({ ...f.result, status: "already_applied" });
  assert.equal(row(f.document).commit.status, "already_applied");
  assert.equal(row(f.document).result.decisionId, "decision-one");
  // A historical early commit is not erased just because its old host turn was aborted.
  f.preparation.operationResult = encodeRecovery({ ...f.result, status: "prepared" });
  delete f.preparation.hostCompletedAt; f.turn.status = "aborted";
  assert.equal(row(f.document).host.status, "aborted");
  assert.equal(row(f.document).commit.status, "committed");
  f.document.narrative.items = [];
  assert.equal(row(f.document).currentTarget.status, "unknown");
});

test("corrupt or malformed evidence remains unknown even when its hash or finished label looks valid", () => {
  for (const fault of ["hash", "result", "recovery-shape", "unsupported-effect", "foreign-session", "missing-recovery"] as const) {
    const f = fixture();
    delete f.preparation.operationResult;
    f.document.narrative.candidateDecisions = [];
    if (fault === "hash") f.turn.recovery!.hash = "wrong";
    if (fault === "result") f.preparation.operationResult = encodeRecovery({ operation: "confirm_candidate", status: "applied", revision: "one" });
    if (fault === "recovery-shape") f.turn.recovery = encodeRecovery({ decision: {} });
    if (fault === "unsupported-effect") f.turn.recovery = encodeRecovery({ ...f.finish, stagedPatches: [{ op: "invented" }] });
    if (fault === "foreign-session") f.turn.recovery = encodeRecovery({ ...f.finish, stagedPatches: [{ op: "set_focus", sessionId: "other", focus: {} }] });
    if (fault === "missing-recovery") delete f.turn.recovery;
    assert.equal(row(f.document).host.status, "succeeded");
    assert.equal(row(f.document).commit.status, "unknown", fault);
  }
});

test("structural transaction exposes partial preparation targets without treating them as independent receipts", () => {
  const f = fixture();
  delete f.preparation.operationResult;
  f.turn.recovery = encodeRecovery({ ...f.finish, stagedPatches: [
    { op: "upsert_task", task: f.document.narrative.tasks[0] },
    { op: "upsert_event", event: { id: "event-A", taskId: "A", kind: "progressed", summary: "Samples checked",
      reportedAt: 2, publishedAt: 2, timezone: "UTC", anchors: [], sourceIds: ["raw-one"], confidence: 1, status: "active" } },
  ] });
  const result = row(f.document);
  assert.equal(result.commit.status, "committed");
  assert.equal(result.commit.evidence, "finished_turn_transaction");
  assert.equal(result.effectsCompleteness, "partial");
  assert.deepEqual(result.effects.map((effect: any) => effect.objectId), ["A", "event-A"]);
  assert.match(result.effectsMeaning, /not independently a commit receipt/u);
});

test("bounded operations are readonly, narrow and isolated by Session, exact Task/item, application and protocol", async () => {
  const f = fixture();
  addOperation(f.document, "private", "source-session", "private");
  addOperation(f.document, "life", "source-session", "life");
  const wrongProtocol = addOperation(f.document, "protocol");
  wrongProtocol.preparation.protocolVersion = "2";
  const snapshot = JSON.stringify(f.document);
  let rawReads = 0;
  const read = (query: ArchiveQuery, application: "coding" | "life" = "coding") => readMemoryArchive(f.document, query,
    { entityId: "user-1", spaceId: "plain", application, sessionId: "new-session", now: 10 }, async () => { rawReads++; return []; });
  assert.deepEqual((await read({ view: "operations" })).operations, []);
  assert.deepEqual((await read({ view: "operations", requestId: "request-one" })).operations, []);
  assert.deepEqual((await read({ view: "operations", turnId: "turn-one" })).operations, []);
  const queried = await read({ view: "operations", taskId: "A", requestId: "request-one" });
  const rows = queried.operations as Array<Record<string, any>>;
  assert.equal(rows.length, 1);
  assert.equal(rows[0]!.result.decisionId, "decision-one");
  assert.equal(rows[0]!.currentTarget.observedAt, 10);
  assert.ok(rows[0]!.host !== undefined && rows[0]!.commit !== undefined && rows[0]!.processing !== undefined);
  for (const diagnostic of ["effects", "trace", "integrity", "finishRecoveryIntegrity", "historicalDecision"]) {
    assert.equal(diagnostic in rows[0]!, false);
  }
  assert.equal(((await read({ view: "operations", objectKind: "item", objectId: "candidate-one" })).operations as unknown[]).length, 1);
  assert.deepEqual((await read({ view: "operations", taskId: "B", requestId: "request-one" })).operations, []);
  assert.equal((await read({ view: "operations", taskId: "private" })).status, "not_found");
  assert.equal((await read({ view: "operations", taskId: "life" })).status, "not_found");
  assert.deepEqual((await read({ view: "operations", taskId: "life" }, "life")).operations, []); // recorded operation was coding
  assert.doesNotMatch(JSON.stringify(queried), /FULL RAW|private reason|private trace detail|private Task history/u);
  assert.equal(rawReads, 0);
  assert.equal(JSON.stringify(f.document), snapshot);
});

test("operation pagination tolerates clock ticks but invalidates on real target state changes", async () => {
  const f = fixture(); addOperation(f.document, "two"); addOperation(f.document, "three");
  const access = { entityId: "user-1", spaceId: "plain", application: "coding" as const, sessionId: "new-session", now: 10 };
  const query: ArchiveQuery = { view: "operations", taskId: "A", limit: 1 };
  const first = await readMemoryArchive(f.document, query, access);
  assert.equal(first.hasMore, true);
  const second = await readMemoryArchive(f.document, { ...query, cursor: first.nextCursor as string }, { ...access, now: 11 });
  assert.equal(second.status, undefined);
  assert.notDeepEqual(second.operations, first.operations);
  f.after.revision = 2;
  const stale = await readMemoryArchive(f.document, { ...query, cursor: first.nextCursor as string }, { ...access, now: 12 });
  assert.equal(stale.status, "stale_or_mismatched_cursor");
});

test("scoped operation summary retains failure location and separates a failed new attempt from current saved state", async () => {
  const f = fixture();
  f.preparation.operationResult = encodeRecovery({ ...f.result, status: "failed" });
  f.preparation.operationTrace = encodeRecovery([
    { stage: "intent", status: "completed", detail: "internal history" },
    { stage: "signal_understanding", status: "failed", code: "understanding_failed", errorType: "LlmTransportError" },
  ]);
  f.preparation.notification = { status: "failed", timestamp: 3 };
  const queried = await readMemoryArchive(f.document, { view: "operations", taskId: "A" },
    { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "new-session", now: 10 });
  const summary = (queried.operations as Array<Record<string, any>>)[0]!;
  assert.equal(summary.result.status, "failed");
  assert.equal(summary.processing.stoppedStage, "signal_understanding");
  assert.equal(summary.processing.errorType, "LlmTransportError");
  assert.equal(summary.currentTarget.storedStatus, "published");
  assert.equal(summary.notification.status, "failed");
  assert.doesNotMatch(JSON.stringify(queried), /internal history|private reason|private trace/u);
});
