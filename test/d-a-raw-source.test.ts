import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { appendUnits, getOrCreateSession, registerRawSource, saveTurnRecord, selectNextRawSource, splitObservation, updateRawSourceIntegration } from "../src/core/memory-tape.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import type { MemoryDocument, Observation } from "../src/core/types.js";
import { makeContext, makeObservation } from "./helpers.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";

function harness(document = createEmptyMemoryDocument("user-1", 1)) {
  const store = {
    async load() { return document; },
    async save(_entityId: string, next: MemoryDocument) { document = next; },
    async update<T>(_entityId: string, mutate: (value: MemoryDocument) => T | Promise<T>) {
      return mutate(document);
    },
    async delete() { /* test store */ },
  };
  return { document, engine: new MemoryEngine(store) };
}

function user(id: string, turnId: string, timestamp: number): Observation {
  return makeObservation({ id, timestamp, context: makeContext({ turnId, now: timestamp }), content: id });
}

function hostCompleted(document: MemoryDocument, sourceId: string, sessionId: string, turnId: string): void {
  const session = getOrCreateSession(document, sessionId);
  saveTurnRecord(session, {
    turnId,
    userMessageId: sourceId,
    purpose: "memory_formation",
    narrativeSpaceId: document.defaultNarrativeSpaceId,
    sourceIds: [],
    frameSnapshot: [],
    status: "finished",
    lifecycle: { outcome: "completed", cause: "unknown", observedAt: 1, commitStatus: "committed" },
    createdAt: 1,
    finishedAt: 1,
  });
}

test("D-A registers one stable source position for an observation and its chunks", () => {
  const h = harness();
  const first = user("source-a", "turn-a", 300);
  const units = h.engine.appendObservation(h.document, first);
  assert.equal(h.document.rawSources.length, 1);
  assert.equal(h.document.rawSources[0]!.sourcePosition, 1);
  assert.deepEqual(h.document.rawSources[0]!.rawUnitIds, units.map((unit) => unit.id));
  h.engine.appendObservation(h.document, first);
  assert.equal(h.document.rawSources.length, 1);
  const second = user("source-b", "turn-b", 100);
  h.engine.appendObservation(h.document, second);
  assert.deepEqual(h.document.rawSources.map((source) => source.sourcePosition), [1, 2]);
});

test("D-A selection is fail-closed and does not use timestamps or array order", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-a", "turn-a", 300));
  h.engine.appendObservation(h.document, user("source-b", "turn-b", 100));
  h.document.rawSources[0]!.hostEvidenceRef = "turn-a";
  assert.equal(selectNextRawSource(h.document, "plain").status, "blocked");
  hostCompleted(h.document, "source-a", "session-1", "turn-a");
  h.document.rawSources.reverse();
  const selected = selectNextRawSource(h.document, "plain");
  assert.equal(selected.status, "ready");
  if (selected.status === "ready") assert.equal(selected.source.sourceId, "source-a");
  h.document.rawSources.find((source) => source.sourceId === "source-a")!.rawUnitIds = ["missing"];
  const blocked = await h.engine.replayNextRawSource("user-1", "plain", async () => ({ status: "integrated" }));
  assert.equal(blocked.status, "blocked");
});

test("D-A keeps Raw source chunks in numeric chunk order and verifies source identity", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const observation = user("many-chunks", "turn-many", 1);
  observation.content = "abcdefghijkl".replace(/[a-l]/g, (value) => String.fromCharCode(value.charCodeAt(0) + 0x4e00));
  const units = splitObservation(observation, { maxTokens: 1 });
  appendUnits(document, units);
  const source = registerRawSource(document, observation, units);
  assert.deepEqual(source.rawUnitIds, [...units].sort((a, b) =>
    Number(a.metadata?.chunkIndex) - Number(b.metadata?.chunkIndex)).map((unit) => unit.id));
  assert.equal(source.rawUnitIds.length, 12);
});

test("D-A refuses a source whose persisted hash no longer matches its Raw chunks", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-hash", "turn-hash", 1));
  h.document.rawSources[0]!.hostEvidenceRef = "turn-hash";
  hostCompleted(h.document, "source-hash", "session-1", "turn-hash");
  h.document.rawSources[0]!.sourceHash = "tampered";
  let calls = 0;
  const result = await h.engine.replayNextRawSource("user-1", "plain", async () => {
    calls += 1;
    return { status: "integrated" };
  });
  assert.equal(result.status, "blocked");
  assert.equal(calls, 0);
});

test("D-A explicit replay claims once, settles once, and does not auto-retry", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-a", "turn-a", 1));
  h.document.rawSources[0]!.hostEvidenceRef = "turn-a";
  hostCompleted(h.document, "source-a", "session-1", "turn-a");
  let calls = 0;
  const result = await h.engine.replayNextRawSource("user-1", "plain", async (context) => {
    calls += 1;
    assert.equal(context.source.sourceId, "source-a");
    assert.equal(context.attemptId, "attempt-a");
    return { status: "integrated", resultRef: "receipt-a" };
  }, { attemptId: "attempt-a", attemptTurnId: "replay-turn-a" });
  assert.deepEqual(result, { status: "integrated", sourceId: "source-a", attemptId: "attempt-a", resultRef: "receipt-a" });
  assert.equal(calls, 1);
  const repeat = await h.engine.replayNextRawSource("user-1", "plain", async () => {
    calls += 1;
    return { status: "integrated" };
  });
  assert.deepEqual(repeat, { status: "no_work", reason: "no_replay_root" });
  assert.equal(calls, 1);
});

test("D-A stops at an earlier pending source without host evidence", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-a", "turn-a", 1));
  h.engine.appendObservation(h.document, user("source-b", "turn-b", 2));
  let calls = 0;
  const result = await h.engine.replayNextRawSource("user-1", "plain", async () => {
    calls += 1;
    return { status: "integrated" };
  });
  assert.equal(result.status, "blocked");
  assert.equal(calls, 0);
});

test("D-A controller replay invokes current_signal and records a replay turn", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-controller", "turn-a", 1));
  h.document.rawSources[0]!.hostEvidenceRef = "turn-a";
  hostCompleted(h.document, "source-controller", "session-1", "turn-a");
  let understandCalls = 0;
  const controller = new PromptFlowController({
    engine: h.engine,
    composer: new PromptComposer(),
    protocol: {
      id: "plain",
      async understand(input) {
        understandCalls += 1;
        assert.equal(input.kind, "current_signal");
        // A replay adapter receives a complete no-op decision.  An omitted
        // operation index is an incomplete legacy payload; the shared
        // finalizer must fail closed on that shape rather than treating it as
        // a successful replay.
        return { kind: "current_signal", decision: { patches: [], operationOutcomes: [], pendingClarifications: [] } };
      },
      async compress() { return { patches: [] }; },
    },
  });
  const result = await controller.replayNextRawSource("user-1", "plain");
  assert.equal(result.status, "integrated");
  assert.equal(understandCalls, 1);
  assert.equal(h.document.rawSources[0]!.integrations[0]!.status, "integrated");
  assert.equal(h.document.sessions[0]?.turns.length, 1);
});

test("D-A clarification is a stop point and cannot run a later source", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-a", "turn-a", 1));
  h.engine.appendObservation(h.document, user("source-b", "turn-b", 2));
  h.document.rawSources.forEach((source) => {
    source.hostEvidenceRef = source.origin.turnId;
    hostCompleted(h.document, source.sourceId, source.origin.sessionId, source.origin.turnId);
  });
  let calls = 0;
  const controller = new PromptFlowController({
    engine: h.engine,
    composer: new PromptComposer(),
    protocol: {
      id: "plain",
      async understand() {
        calls += 1;
        return {
          kind: "current_signal",
          decision: {
            operationOutcomes: [{
              entryId: "entry-a", originPaths: ["operations[0]"], purpose: "request",
              kind: "role", action: "form", status: "needs_clarification",
              reasonCode: "blocking_clarification", reason: "需要确认", effectKeys: [], refs: [], stage: "protocol_commit",
            }],
            pendingClarifications: [{ kind: "operation", entryId: "entry-a", question: "需要确认" }],
          },
        };
      },
      async compress() { return { patches: [] }; },
    },
  });
  const result = await controller.replayNextRawSource("user-1", "plain");
  assert.equal(result.status, "partial");
  assert.equal(calls, 1);
  assert.equal(h.document.rawSources[1]!.integrations[0]!.status, "pending");
});

test("D-B.1 keeps a processing Raw attempt blocked until evidence-based recovery exists", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-recover", "turn-recover", 1));
  h.document.rawSources[0]!.hostEvidenceRef = "turn-recover";
  hostCompleted(h.document, "source-recover", "session-1", "turn-recover");
  updateRawSourceIntegration(h.document, "source-recover", "plain", {
    status: "processing", attemptId: "attempt-old", attemptTurnId: "replay-old",
  }, 10);

  let calls = 0;
  const result = await h.engine.replayNextRawSource("user-1", "plain", async () => {
    calls += 1;
    return { status: "integrated" };
  });
  assert.deepEqual(result, { status: "blocked", sourceId: "source-recover", reason: "source is processing" });
  assert.equal(calls, 0);
  const integration = h.document.rawSources[0]!.integrations[0]!;
  assert.equal(integration.status, "processing");
  assert.equal(integration.attemptId, "attempt-old");
  assert.equal(integration.attemptTurnId, "replay-old");
});

test("D-B.1 keeps an unknown Raw attempt isolated instead of reclassifying it", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-unknown", "turn-unknown", 1));
  h.document.rawSources[0]!.hostEvidenceRef = "turn-unknown";
  hostCompleted(h.document, "source-unknown", "session-1", "turn-unknown");
  updateRawSourceIntegration(h.document, "source-unknown", "plain", {
    status: "unknown", attemptId: "attempt-unknown", attemptTurnId: "replay-unknown",
  }, 10);
  const before = await h.engine.replayNextRawSource("user-1", "plain", async () => ({ status: "integrated", resultRef: "must-not-run" }));
  assert.equal(before.status, "blocked");
  const after = h.document.rawSources[0]!.integrations[0]!;
  assert.equal(after.status, "unknown");
  assert.equal(after.attemptId, "attempt-unknown");
  assert.equal(after.attemptTurnId, "replay-unknown");
});

test("first block recovery scan reports only stale processing and unknown attempts", async () => {
  const h = harness();
  h.engine.appendObservation(h.document, user("source-scan-a", "turn-scan-a", 1));
  h.engine.appendObservation(h.document, user("source-scan-b", "turn-scan-b", 2));
  updateRawSourceIntegration(h.document, "source-scan-a", "plain", {
    status: "processing", attemptId: "attempt-scan-a", attemptTurnId: "replay-scan-a",
  }, 10);
  updateRawSourceIntegration(h.document, "source-scan-b", "plain", {
    status: "unknown", attemptId: "attempt-scan-b", attemptTurnId: "replay-scan-b",
  }, 20);
  const candidates = await h.engine.listRawSourceRecoveryCandidates("user-1", "plain", 100, 50);
  assert.deepEqual(candidates.map((entry) => [entry.sourceId, entry.status, entry.reason]), [
    ["source-scan-a", "processing", "processing_attempt_is_stale"],
    ["source-scan-b", "unknown", "explicit_readback_required"],
  ]);
});
