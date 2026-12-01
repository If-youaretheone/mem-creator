import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getOrCreateSession, rawSourceHash, saveTurnRecord, updateRawSourceIntegration } from "../src/core/memory-tape.js";
import type { MemoryDocument, Observation } from "../src/core/types.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation } from "./helpers.js";

function harness() {
  let document = createEmptyMemoryDocument("user-1", 1);
  let writes = 0;
  let reads = 0;
  let updateQueue = Promise.resolve();
  let lease: { leaseId: string; active: boolean } | undefined;
  let leaseHolderCount = 0;
  let leaseCounter = 0;
  const store = {
    reconciliationCapabilities: { atomicEntityPublication: true, entityUpdatesSerialized: true, writerScope: "single_instance" as const, processLeaseRecovery: true },
    async inspectEntityLease() {
      if (lease === undefined) return { status: "absent" as const };
      return lease.active || leaseHolderCount > 0 ? { status: "active" as const, leaseId: lease.leaseId } : { status: "terminated" as const, leaseId: lease.leaseId };
    },
    async withEntityLease<T>(_entityId: string, operation: (value: { leaseId: string; abandonedLeaseId?: string }) => Promise<T>) {
      if (lease?.active) throw new Error("entity lease is active");
      const abandonedLeaseId = lease?.leaseId;
      lease = { leaseId: `lease-${++leaseCounter}`, active: true };
      const current = lease;
      leaseHolderCount += 1;
      const leaseValue = { leaseId: current.leaseId, ...(abandonedLeaseId === undefined ? {} : { abandonedLeaseId }), retainOnRelease: false };
      try { return await operation(leaseValue); }
      finally { current.active = false; leaseHolderCount -= 1; if (!leaseValue.retainOnRelease) lease = undefined; }
    },
    async load() { reads += 1; return structuredClone(document); },
    async save(_entityId: string, next: MemoryDocument) { writes += 1; document = structuredClone(next); },
    async update<T>(_entityId: string, mutate: (value: MemoryDocument) => T | Promise<T>) {
      let release!: () => void;
      const previous = updateQueue;
      updateQueue = new Promise<void>((resolve) => { release = resolve; });
      await previous;
      try {
        const next = structuredClone(document);
        const result = await mutate(next);
        document = next;
        writes += 1;
        return result;
      } finally { release(); }
    },
    async delete() { writes += 1; },
  };
  let generatedId = 0;
  return { engine: new MemoryEngine(store, { createId: () => `generated-${++generatedId}` }), get document() { return document; }, get writes() { return writes; }, get reads() { return reads; }, store,
    abandonLease(leaseId: string) { lease = { leaseId, active: false }; } };
}

function addSource(h: ReturnType<typeof harness>, id: string, turnId = `turn-${id}`, timestamp = 1): Observation {
  const observation = makeObservation({ id, timestamp, context: makeContext({ turnId, now: timestamp }), content: `raw:${id}` });
  const units = h.engine.appendObservation(h.document, observation);
  const source = h.document.rawSources.find((entry) => entry.sourceId === id)!;
  source.hostEvidenceRef = turnId;
  const session = getOrCreateSession(h.document, observation.context.sessionId);
  saveTurnRecord(session, {
    turnId, userMessageId: id, purpose: "memory_formation", narrativeSpaceId: "plain", sourceIds: [], frameSnapshot: [],
    status: "finished", lifecycle: { outcome: "completed", cause: "unknown", observedAt: timestamp, commitStatus: "committed" },
    createdAt: timestamp, finishedAt: timestamp,
  });
  void units;
  return observation;
}

test("D-B.2 discovery returns ready for eligible head without writing or claiming", async () => {
  const h = harness();
  addSource(h, "pending-a");
  const before = structuredClone(h.document);
  const writes = h.writes;
  const report = await h.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.deepEqual(report, { entityId: "user-1", spaceId: "plain", classification: "ready", reasonCode: "source_eligibility_verified",
    blocksFollowingSources: true, sourceId: "pending-a", sourcePosition: 1, integrationStatus: "pending" });
  assert.equal(h.writes, writes);
  assert.equal(h.reads, 1);
  assert.deepEqual(h.document, before);
});

test("D-B.2 discovery treats committed attempt turn as read-only receipt", async () => {
  const h = harness();
  const observation = addSource(h, "committed-a");
  const source = h.document.rawSources[0]!;
  const units = source.rawUnitIds.map((id) => h.document.units.find((unit) => unit.id === id)!);
  updateRawSourceIntegration(h.document, source.sourceId, "plain", {
    status: "processing", attemptId: "attempt-a", attemptTurnId: "replay-a", resultRef: "replay-a",
  }, 2);
  const session = getOrCreateSession(h.document, observation.context.sessionId);
  saveTurnRecord(session, {
    turnId: "replay-a", userMessageId: source.sourceId, purpose: "memory_formation", narrativeSpaceId: "plain",
    sourceIds: units.map((unit) => unit.id), frameSnapshot: [], status: "finished",
    lifecycle: { outcome: "completed", cause: "unknown", observedAt: 3, commitStatus: "committed" }, createdAt: 2, finishedAt: 3,
  });
  const before = structuredClone(h.document);
  const writes = h.writes;
  const report = await h.engine.reconcileRawSourceAttempt("user-1", "plain", source.sourceId, "attempt-a");
  assert.equal(report.classification, "integrated");
  assert.equal(report.reasonCode, "committed_attempt_turn_receipt_verified");
  assert.equal(report.resultRef, "replay-a");
  assert.equal(h.writes, writes);
  assert.deepEqual(h.document, before);
});

test("D-B.2 processing without a receipt remains unknown and blocks later sources", async () => {
  const h = harness();
  addSource(h, "processing-a", "turn-a", 1);
  addSource(h, "pending-b", "turn-b", 2);
  updateRawSourceIntegration(h.document, "processing-a", "plain", {
    status: "processing", attemptId: "attempt-a", attemptTurnId: "replay-a",
  }, 3);
  const writes = h.writes;
  const report = await h.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(report.classification, "unknown");
  assert.equal(report.reasonCode, "runner_lease_evidence_missing");
  assert.equal(report.sourceId, "processing-a");
  assert.equal(report.blocksFollowingSources, true);
  assert.equal(h.writes, writes);
  assert.equal(h.document.rawSources[1]!.integrations[0]!.status, "pending");
});

test("D-B.2 never authorizes takeover while the persisted runner lease is active", async () => {
  const h = harness();
  addSource(h, "live-runner");
  let discovery!: import("../src/core/types.js").RawSourceRecoveryReport;
  await h.store.withEntityLease("user-1", async (lease) => {
    updateRawSourceIntegration(h.document, "live-runner", "plain", {
      status: "processing", attemptId: "live-attempt", attemptTurnId: "live-turn", runnerLeaseId: lease.leaseId,
    }, 10);
    discovery = await h.engine.reconcileRawSourceAttempt("user-1", "plain", "live-runner", "live-attempt");
  });
  assert.equal(discovery.classification, "unknown");
  assert.equal(discovery.reasonCode, "runner_process_still_alive");
  assert.equal(discovery.blocksFollowingSources, true);
});

test("D-B.2 attempt readback rejects a stale non-head owner without mutation", async () => {
  const h = harness();
  addSource(h, "head-a", "turn-a", 1);
  addSource(h, "later-b", "turn-b", 2);
  updateRawSourceIntegration(h.document, "head-a", "plain", { status: "processing", attemptId: "head-attempt", attemptTurnId: "head-replay" }, 3);
  updateRawSourceIntegration(h.document, "later-b", "plain", { status: "processing", attemptId: "later-attempt", attemptTurnId: "later-replay" }, 4);
  const before = structuredClone(h.document);
  const report = await h.engine.reconcileRawSourceAttempt("user-1", "plain", "later-b", "later-attempt");
  assert.equal(report.classification, "unknown");
  assert.equal(report.reasonCode, "attempt_not_current_head");
  assert.equal(report.sourceId, "head-a");
  assert.deepEqual(h.document, before);
});

test("D-B.2 fails closed on invalid source identity and unavailable capability", async () => {
  const h = harness();
  addSource(h, "broken-a");
  h.document.rawSources[0]!.sourceHash = "tampered";
  const report = await h.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(report.classification, "blocked");
  assert.equal(report.reasonCode, "source_hash_mismatch");

  const h2 = harness();
  addSource(h2, "processing-a", "turn-b", 2);
  updateRawSourceIntegration(h2.document, "processing-a", "plain", { status: "processing", attemptId: "attempt-b", attemptTurnId: "replay-b" }, 3);
  Object.defineProperty(h2.store, "reconciliationCapabilities", { value: undefined, configurable: true });
  const unknown = await h2.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(unknown.classification, "unknown");
  assert.equal(unknown.reasonCode, "store_reconciliation_capability_unavailable");
});

test("D-B.2 unknown on storage read failure without mutating business state", async () => {
  const h = harness();
  h.store.load = async () => { throw new Error("disk unavailable"); };
  const report = await h.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(report.classification, "unknown");
  assert.equal(report.reasonCode, "entity_read_or_validation_failed");
  assert.equal(h.writes, 0);
});

test("D-B.2 repeats integrated receipt readback without writes after the head advances", async () => {
  const h = harness();
  const observation = addSource(h, "integrated-a");
  const source = h.document.rawSources[0]!;
  const units = source.rawUnitIds.map((id) => h.document.units.find((unit) => unit.id === id)!);
  updateRawSourceIntegration(h.document, source.sourceId, "plain", {
    status: "processing", attemptId: "attempt-a", attemptTurnId: "replay-a", resultRef: "replay-a",
  }, 2);
  updateRawSourceIntegration(h.document, source.sourceId, "plain", { status: "integrated" }, 3);
  const session = getOrCreateSession(h.document, observation.context.sessionId);
  saveTurnRecord(session, {
    turnId: "replay-a", userMessageId: source.sourceId, purpose: "memory_formation", narrativeSpaceId: "plain",
    sourceIds: units.map((unit) => unit.id), frameSnapshot: [], status: "finished",
    lifecycle: { outcome: "completed", cause: "unknown", observedAt: 3, commitStatus: "committed" }, createdAt: 2, finishedAt: 3,
  });
  addSource(h, "next-pending", "turn-next", 4);
  const before = structuredClone(h.document);
  const writes = h.writes;
  const one = await h.engine.reconcileRawSourceAttempt("user-1", "plain", source.sourceId, "attempt-a");
  const two = await h.engine.reconcileRawSourceAttempt("user-1", "plain", source.sourceId, "attempt-a");
  assert.equal(one.classification, "integrated");
  assert.equal(one.resultRef, "replay-a");
  assert.deepEqual(two, one);
  assert.equal(h.writes, writes);
  assert.deepEqual(h.document, before);
});

test("D-B.2 keeps source integrations isolated by space", async () => {
  const h = harness();
  addSource(h, "space-a");
  const other = structuredClone(h.document.narrativeSpaces[0]!);
  other.id = "other-space";
  h.document.narrativeSpaces.push(other);
  const report = await h.engine.discoverRawSourceRecovery("user-1", "other-space");
  assert.equal(report.classification, "blocked");
  assert.equal(report.reasonCode, "integration_missing");
  assert.equal(h.document.rawSources[0]!.integrations[0]!.spaceId, "plain");
  assert.equal(h.writes, 0);
});

test("D-B.2 rejects host evidence and transcript references that no longer resolve", async () => {
  const h = harness();
  addSource(h, "bad-host");
  h.document.rawSources[0]!.hostEvidenceRef = "missing-host-turn";
  const hostReport = await h.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(hostReport.classification, "blocked");
  assert.equal(hostReport.reasonCode, "host_completion_unproven");

  const h2 = harness();
  addSource(h2, "bad-transcript");
  const source = h2.document.rawSources[0]!;
  source.transcriptRefs = [{ messageId: "missing-transcript", role: "user", sourceIds: [] }];
  source.sourceHash = rawSourceHash(source, source.rawUnitIds.map((id) => h2.document.units.find((unit) => unit.id === id)!), h2.document.entityId);
  const transcriptReport = await h2.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(transcriptReport.classification, "blocked");
  assert.equal(transcriptReport.reasonCode, "transcript_reference_incomplete");
});

test("D-B.2 reports attempt ledger conflicts as unknown without changing the owner", async () => {
  const h = harness();
  addSource(h, "ledger-conflict");
  updateRawSourceIntegration(h.document, "ledger-conflict", "plain", {
    status: "processing", attemptId: "attempt-a", attemptTurnId: "replay-a",
  }, 2);
  const integration = h.document.rawSources[0]!.integrations[0]!;
  integration.attempts![0]!.attemptTurnId = "different-turn";
  const before = structuredClone(h.document);
  const report = await h.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(report.classification, "unknown");
  assert.equal(report.reasonCode, "attempt_ledger_conflict");
  assert.deepEqual(h.document, before);
  assert.equal(h.writes, 0);
});

test("D-B.2 treats legacy unordered and missing per-space integration as stop points", async () => {
  const legacy = harness();
  addSource(legacy, "legacy-a");
  legacy.document.rawSources[0]!.sourcePosition = undefined;
  legacy.document.rawSources[0]!.replayRoot = false;
  legacy.document.rawSources[0]!.integrations[0]!.status = "legacy_unordered";
  const legacyReport = await legacy.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(legacyReport.classification, "legacy_unordered");
  assert.equal(legacyReport.reasonCode, "legacy_unordered");
  assert.equal(legacy.writes, 0);

  const missing = harness();
  addSource(missing, "missing-integration");
  missing.document.rawSources[0]!.integrations = [];
  const missingReport = await missing.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(missingReport.classification, "blocked");
  assert.equal(missingReport.reasonCode, "integration_missing");
  assert.equal(missing.writes, 0);
});

test("D-B.2 treats protocol drift and malformed snapshots as unknown or blocked", async () => {
  const protocol = harness();
  addSource(protocol, "protocol-drift");
  protocol.document.rawSources[0]!.origin.protocolVersion = "old-version";
  const protocolReport = await protocol.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(protocolReport.classification, "blocked");
  assert.equal(protocolReport.reasonCode, "source_protocol_mismatch");
  assert.equal(protocol.writes, 0);

  const malformed = harness();
  malformed.store.load = async () => ({ entityId: "someone-else" }) as MemoryDocument;
  const malformedReport = await malformed.engine.discoverRawSourceRecovery("user-1", "plain");
  assert.equal(malformedReport.classification, "unknown");
  assert.equal(malformedReport.reasonCode, "entity_read_or_validation_failed");
  assert.equal(malformed.writes, 0);
});

test("D-B.2 rejects a mismatched requested attempt on the same source", async () => {
  const h = harness();
  addSource(h, "attempt-mismatch");
  updateRawSourceIntegration(h.document, "attempt-mismatch", "plain", {
    status: "processing", attemptId: "actual-attempt", attemptTurnId: "replay-actual",
  }, 2);
  const before = structuredClone(h.document);
  const report = await h.engine.reconcileRawSourceAttempt("user-1", "plain", "attempt-mismatch", "other-attempt");
  assert.equal(report.classification, "unknown");
  assert.equal(report.reasonCode, "attempt_not_current_head");
  assert.equal(report.attemptId, "actual-attempt");
  assert.deepEqual(h.document, before);
  assert.equal(h.writes, 0);
});

function markDurablyFailedSafe(h: ReturnType<typeof harness>, sourceId: string, attemptId = "failed-attempt", attemptTurnId = "failed-turn") {
  updateRawSourceIntegration(h.document, sourceId, "plain", { status: "processing", attemptId, attemptTurnId }, 10);
  updateRawSourceIntegration(h.document, sourceId, "plain", { status: "failed_safe", attemptId, attemptTurnId }, 11);
  return { attemptId, attemptTurnId };
}

function retryProof(h: ReturnType<typeof harness>, sourceId: string, attemptId: string) {
  const source = h.document.rawSources.find((entry) => entry.sourceId === sourceId)!;
  return { kind: "persisted_failed_safe" as const, attemptId, sourcePosition: source.sourcePosition!, sourceHash: source.sourceHash };
}

function integratedRunner(context: import("../src/core/MemoryEngine.js").RawSourceReplayContext) {
  return Promise.resolve({
    status: "integrated" as const,
    resultRef: context.attemptTurnId,
    commit(document: MemoryDocument) {
      const session = getOrCreateSession(document, context.source.origin.sessionId);
      saveTurnRecord(session, {
        turnId: context.attemptTurnId, userMessageId: context.source.sourceId, purpose: "memory_formation",
        narrativeSpaceId: context.spaceId, sourceIds: [...context.source.rawUnitIds], frameSnapshot: [], status: "finished",
        lifecycle: { outcome: "completed", cause: "unknown", observedAt: 20, commitStatus: "committed" }, createdAt: 20, finishedAt: 20,
      });
    },
  });
}

test("D-B.3 explicitly resumes a persisted failed-safe attempt with a new owner and one shared-runner commit", async () => {
  const h = harness();
  addSource(h, "retry-a");
  const failed = markDurablyFailedSafe(h, "retry-a");
  const proof = retryProof(h, "retry-a", failed.attemptId);
  let runnerCalls = 0;
  const result = await h.engine.resumeRawSource("user-1", "plain", "retry-a", failed.attemptId, proof, async (context) => {
    runnerCalls += 1;
    return integratedRunner(context);
  });
  assert.equal(result.status, "integrated", JSON.stringify({ result, runnerCalls, integration: h.document.rawSources[0]!.integrations[0], turns: h.document.sessions[0]!.turns }));
  assert.notEqual(result.attemptId, failed.attemptId);
  assert.equal(runnerCalls, 1);
  const integration = h.document.rawSources[0]!.integrations[0]!;
  assert.equal(integration.status, "integrated");
  assert.equal(integration.attemptId, result.attemptId);
  assert.equal(integration.attempts?.find((attempt) => attempt.attemptId === failed.attemptId)?.status, "failed_safe");
  assert.equal(integration.attempts?.find((attempt) => attempt.attemptId === result.attemptId)?.status, "integrated");
  assert.equal(h.document.sessions[0]!.turns.filter((turn) => turn.turnId === result.attemptId).length, 0);
  assert.equal(h.document.sessions[0]!.turns.filter((turn) => turn.turnId.startsWith("replay_generated-")).length, 1);
});

test("D-B.3 resumes processing only when the matching runner lease is proven terminated", async () => {
  const h = harness();
  addSource(h, "crashed-runner");
  updateRawSourceIntegration(h.document, "crashed-runner", "plain", {
    status: "processing", attemptId: "old-attempt", attemptTurnId: "old-turn", runnerLeaseId: "dead-lease",
  }, 10);
  h.abandonLease("dead-lease");
  const report = await h.engine.reconcileRawSourceAttempt("user-1", "plain", "crashed-runner", "old-attempt");
  assert.equal(report.classification, "interrupted_safe");
  assert.equal(report.reasonCode, "terminated_runner_verified");
  const proof = { kind: "terminated_runner_lease" as const, attemptId: "old-attempt", runnerLeaseId: "dead-lease",
    sourcePosition: h.document.rawSources[0]!.sourcePosition!, sourceHash: h.document.rawSources[0]!.sourceHash };
  let runnerCalls = 0;
  const result = await h.engine.resumeRawSource("user-1", "plain", "crashed-runner", "old-attempt", proof, async (context) => {
    runnerCalls += 1;
    return integratedRunner(context);
  });
  assert.equal(result.status, "integrated");
  assert.equal(runnerCalls, 1);
  const integration = h.document.rawSources[0]!.integrations[0]!;
  assert.equal(integration.status, "integrated");
  assert.notEqual(integration.attemptId, "old-attempt");
  assert.equal(integration.attempts?.find((attempt) => attempt.attemptId === "old-attempt")?.status, "processing");
  assert.equal(integration.attempts?.find((attempt) => attempt.attemptId === result.attemptId)?.status, "integrated");
});

test("D-B.3 rejects unknown, stale identity, changed proof, and unsupported store writer scope before runner", async () => {
  const h = harness();
  addSource(h, "resume-unknown");
  updateRawSourceIntegration(h.document, "resume-unknown", "plain", {
    status: "processing", attemptId: "unknown-attempt", attemptTurnId: "unknown-turn",
  }, 10);
  const unknown = await h.engine.resumeRawSource("user-1", "plain", "resume-unknown", "unknown-attempt", {
    kind: "persisted_failed_safe", attemptId: "unknown-attempt", sourcePosition: 1, sourceHash: h.document.rawSources[0]!.sourceHash,
  }, async () => { throw new Error("must not execute"); });
  assert.equal(unknown.status, "blocked");
  assert.equal(h.document.rawSources[0]!.integrations[0]!.status, "processing");
  assert.equal(h.writes, 0);

  const safe = harness();
  addSource(safe, "resume-proof");
  const failed = markDurablyFailedSafe(safe, "resume-proof");
  const badProof = { ...retryProof(safe, "resume-proof", failed.attemptId), sourceHash: "stale-hash" };
  let runnerCalls = 0;
  const mismatch = await safe.engine.resumeRawSource("user-1", "plain", "resume-proof", failed.attemptId, badProof, async () => {
    runnerCalls += 1; return { status: "integrated" };
  });
  assert.equal(mismatch.status, "blocked");
  assert.equal(runnerCalls, 0);
  assert.equal(safe.document.rawSources[0]!.integrations[0]!.status, "failed_safe");
  assert.equal(safe.writes, 0);

  Object.defineProperty(safe.store, "reconciliationCapabilities", { value: { atomicEntityPublication: true,
    entityUpdatesSerialized: true, writerScope: "unknown" as const }, configurable: true });
  const unsupported = await safe.engine.resumeRawSource("user-1", "plain", "resume-proof", failed.attemptId,
    retryProof(safe, "resume-proof", failed.attemptId), async () => { runnerCalls += 1; return { status: "integrated" }; });
  assert.equal(unsupported.status, "blocked");
  assert.equal(runnerCalls, 0);
  assert.equal(safe.writes, 0);
});

test("D-B.3 concurrent resumes admit one new attempt and never duplicate runner effects", async () => {
  const h = harness();
  addSource(h, "resume-race");
  const failed = markDurablyFailedSafe(h, "resume-race");
  const proof = retryProof(h, "resume-race", failed.attemptId);
  let runnerCalls = 0;
  const runner = async (context: import("../src/core/MemoryEngine.js").RawSourceReplayContext) => {
    runnerCalls += 1;
    return integratedRunner(context);
  };
  const results = await Promise.all([
    h.engine.resumeRawSource("user-1", "plain", "resume-race", failed.attemptId, proof, runner),
    h.engine.resumeRawSource("user-1", "plain", "resume-race", failed.attemptId, proof, runner),
  ]);
  assert.equal(results.filter((result) => result.status === "integrated").length, 1);
  assert.equal(runnerCalls, 1);
  assert.equal(h.document.rawSources[0]!.integrations[0]!.attempts?.filter((attempt) => attempt.status === "processing").length, 0);
  assert.equal(h.document.sessions[0]!.turns.filter((turn) => turn.turnId.startsWith("replay_generated-")).length, 1);
});

test("D-B.3 settles ambiguous post-commit acknowledgement by receipt readback without a second runner", async () => {
  const h = harness();
  addSource(h, "lost-ack");
  const failed = markDurablyFailedSafe(h, "lost-ack");
  const proof = retryProof(h, "lost-ack", failed.attemptId);
  const originalUpdate = h.store.update.bind(h.store);
  let updates = 0;
  h.store.update = async (entityId, mutate) => {
    const result = await originalUpdate(entityId, mutate);
    updates += 1;
    if (updates === 2) throw new Error("ack lost after durable publish");
    return result;
  };
  let runnerCalls = 0;
  const result = await h.engine.resumeRawSource("user-1", "plain", "lost-ack", failed.attemptId, proof, async (context) => {
    runnerCalls += 1;
    return integratedRunner(context);
  });
  assert.equal(result.status, "integrated");
  assert.equal(runnerCalls, 1);
  assert.equal(h.document.rawSources[0]!.integrations[0]!.status, "integrated");
  assert.equal(h.document.sessions[0]!.turns.filter((turn) => turn.turnId.startsWith("replay_generated-")).length, 1);
});

test("D-B.3 retains runner lease when settlement remains processing and cannot be read back", async () => {
  const h = harness();
  addSource(h, "uncertain-settlement");
  const originalUpdate = h.store.update.bind(h.store);
  let updates = 0;
  h.store.update = async (entityId, mutate) => {
    updates += 1;
    if (updates === 2) throw new Error("settlement publication failed before commit");
    return originalUpdate(entityId, mutate);
  };
  const result = await h.engine.replayNextRawSource("user-1", "plain", async (context) => integratedRunner(context));
  assert.equal(result.status, "unknown");
  assert.equal(h.document.rawSources[0]!.integrations[0]!.status, "processing");
  assert.equal(h.document.rawSources[0]!.integrations[0]!.runnerLeaseId, "lease-1");
  assert.deepEqual(await h.store.inspectEntityLease(), { status: "terminated", leaseId: "lease-1" });
  const report = await h.engine.reconcileRawSourceAttempt("user-1", "plain", "uncertain-settlement", result.attemptId!);
  assert.equal(report.classification, "interrupted_safe");
  assert.equal(report.runnerLeaseId, "lease-1");
});
