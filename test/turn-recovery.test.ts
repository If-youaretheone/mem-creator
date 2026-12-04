import assert from "node:assert/strict";
import { mkdtemp, readdir, readFile, rm, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { hashContent } from "../src/core/memory-tape.js";
import { ensureNarrativeSpace, getNarrativeState } from "../src/core/narrative-spaces.js";
import { createRawNarrativeRef, createSpaceNarrativeRef } from "../src/core/narrative-assessments.js";
import type { MemoryDocument, NarrativeEvent, TaskState } from "../src/core/types.js";
import { DocumentValidationError, TurnPreparationError } from "../src/core/errors.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { encodeRecovery } from "../src/prompt-flow/turn-recovery.js";
import type { TurnInput } from "../src/prompt-flow/types.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import type { MemoryProtocol, ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import { indexOperationEffects, operationOutcome } from "../src/protocol/operation-outcomes.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { validateMemoryDocument } from "../src/storage/schema.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

const now = 1_700_000_000_000;
function input(id: string, space = "plain", taskId?: string): TurnInput {
  const context = makeContext({ turnId: id, narrativeSpaceId: space, taskId, now });
  return {
    context, userObservation: makeObservation({ id, content: id, context }),
    transcript: { messages: [{ messageId: id, role: "user", text: id, sourceIds: [id] }], visibleSourceIds: [id] },
  };
}
function task(id: string): TaskState {
  return { id, application: "coding", title: id, summary: id, status: "active", narrativeRole: "mainline", epochId: `${id}-epoch`, sourceIds: ["source-raw"], updatedAt: now };
}
function event(id: string, taskId = "source"): NarrativeEvent {
  return { id, taskId, kind: "progressed", summary: id, reportedAt: now, publishedAt: now, timezone: "Asia/Shanghai", anchors: [], sourceIds: ["source-raw"], confidence: 1, status: "active" };
}
function linkedDecision(): ProtocolDecision {
  return {
    transition: { kind: "switch", toTaskId: "linked", cut: "before_current" },
    stagedPatches: [{ op: "upsert_task", task: task("linked") }, { op: "set_focus", sessionId: "session-1", focus: { currentThreadId: "linked", mainThreadId: "linked", currentRole: "mainline" } }],
    linkedTask: { action: "create", sourceTaskIds: ["source"], relationKind: "dependency", confidence: 1 },
  };
}
async function harness(t: test.TestContext, space = "plain", mode: "profile" | "narrative" = "narrative") {
  const root = await mkdtemp(path.join(tmpdir(), "turn-recovery-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  let decision: ProtocolDecision = {};
  let calls = 0;
  let closedCalls = 0;
  let baseline: string | undefined;
  const protocol: MemoryProtocol = {
    id: "recovery-test",
    understand: async (request) => {
      if (request.kind === "closed_segment") { closedCalls++; return { kind: "closed_segment", result: { patches: [] } }; }
      calls++;
      return { kind: "current_signal", decision: structuredClone(decision) };
    },
    groundComparison: async (request) => { baseline = request.initialTaskId; return {}; },
    compress: async () => ({ patches: [] }),
  };
  function restart() {
    const store = new JsonFileStore(root, { defaultMode: mode, now: () => now });
    const engine = new MemoryEngine(store, { now: () => now });
    const composer = new PromptComposer({ stableInstructions: [] });
    const controller = new PromptFlowController({ engine, composer, protocol, now: () => now });
    return { engine, composer, controller, store };
  }
  const h = restart();
  await h.engine.update("user-1", (doc) => {
    ensureNarrativeSpace(doc, space);
    const state = getNarrativeState(doc, space);
    doc.units.push(makeUnit({ id: "source-raw", level: "raw", content: "240 samples verified", taskId: "source", scope: "task", scopeId: "source", sessionId: "seed", turnId: "seed" }));
    state.tasks.push(task("source"));
    state.events.push(event("source-first"));
  });
  return { ...h, protocol, restart, decide: (value: ProtocolDecision) => { decision = value; }, calls: () => calls, closedCalls: () => closedCalls, baseline: () => baseline };
}
function failCompose(t: test.TestContext, composer: PromptComposer) {
  return t.mock.method(composer, "buildPromptFrames", () => { throw new Error("injected compose failure"); });
}
const complete = { observations: [], finishReason: "complete" as const };

async function manifestCheckpoint(store: JsonFileStore) {
  const filename = (await readdir(store.rootDir)).find((entry) => entry.endsWith(".json"));
  assert.ok(filename);
  const target = path.join(store.rootDir, filename);
  const metadata = await stat(target, { bigint: true });
  // Equal document bytes alone miss an unnecessary atomic manifest replacement.
  return { bytes: await readFile(target, "utf8"), ino: metadata.ino,
    mtimeNs: metadata.mtimeNs, ctimeNs: metadata.ctimeNs, birthtimeNs: metadata.birthtimeNs };
}

function trackPublications(t: test.TestContext, store: JsonFileStore) {
  const update = store.update.bind(store);
  let count = 0;
  t.mock.method(store, "update", <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) =>
    update(entityId, mutate, () => { beforeCommit?.(); count++; }));
  return () => count;
}

async function consumedTransfer(t: test.TestContext, id: string, consume = true) {
  const h = await harness(t, "plain", "profile");
  const decision = dependencyDecision(id, "needs_clarification");
  for (const entry of decision.operationOutcomes!) if (entry.originPaths.some((path) => ["a", "b", "peer"].includes(path))) {
    entry.kind = "clarification"; entry.action = "resolve";
  }
  h.decide(decision);
  const parent = await h.controller.prepareTurn(input(id));
  const origin = await h.controller.registerClarification(parent, id, parent.decision.clarification!.question);
  const context = { ...parent.context, turnId: `${id}-answer-turn` };
  const observation = makeObservation({ id: `opencode-question-${id}-answer`, context,
    content: "Still unclear", metadata: { clarificationOrigin: origin } });
  const answer: TurnInput = { context, userObservation: observation,
    transcript: { messages: [{ messageId: observation.id, role: "user", text: observation.content, sourceIds: [observation.id] }],
      visibleSourceIds: [observation.id] } };
  if (consume) await h.controller.consumeClarification(parent, observation);
  h.decide({});
  return { ...h, id, parent, answer, parentRecord: (doc: MemoryDocument) => doc.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)! };
}

test("3C duplicate consume and concurrent answer preparation freeze one owner and one capsule across restart", async (t) => {
  const h = await consumedTransfer(t, "claim-once");
  const before = await h.store.load("user-1");
  const capsule = h.parentRecord(before).clarification!.effects!;
  const payload = JSON.parse(capsule.json);
  assert.deepEqual(payload.stagedPatches.map((patch: { unit: { id: string } }) => patch.unit.id), [`${h.id}-c`],
    "only the independent sibling survives the 3B blocked dependency/atomic-group closure");
  assert.deepEqual(payload.sourceIds, h.parent.sourceIds);
  const consumedCheckpoint = await manifestCheckpoint(h.store);
  await Promise.all([h.controller.consumeClarification(h.parent, h.answer.userObservation),
    h.controller.consumeClarification(h.parent, h.answer.userObservation)]);
  assert.deepEqual(h.parentRecord(await h.store.load("user-1")).clarification!.effects, capsule);
  assert.deepEqual(await manifestCheckpoint(h.store), consumedCheckpoint);
  await assert.rejects(h.controller.consumeClarification(h.parent, { ...h.answer.userObservation, content: "different answer" }));
  await assert.rejects(h.controller.finishTurn(h.parent, complete), /transfer|handed off/i);
  const [first, repeated] = await Promise.all([h.controller.prepareTurn(h.answer), h.controller.prepareTurn(h.answer)]);
  assert.equal(first, repeated);
  await assert.rejects(h.controller.prepareTurn({ ...h.answer, context: { ...h.answer.context, turnId: "conflicting-child" } }));
  // Late parent cleanup and repeated delivery cannot revoke the already claimed child.
  await h.controller.abortTurn(h.parent, { outcome: "failed", cause: "host_error" });
  await h.controller.consumeClarification(h.parent, h.answer.userObservation);
  const claimed = await h.store.load("user-1");
  const transfer = h.parentRecord(claimed).clarification!.transfer!;
  const childRecord = claimed.sessions[0]!.preparations!.find((entry) => entry.userMessageId === h.answer.userObservation.id)!;
  assert.equal(transfer.status, "claimed");
  assert.equal(transfer.packageHash, capsule.hash);
  assert.equal(transfer.claimedBy!.inputHash, childRecord.inputHash);
  assert.equal(transfer.claimedBy!.continuationHash, childRecord.continuation!.hash);
  assert.equal(claimed.sessions[0]!.preparations!.filter((entry) => entry.userMessageId === h.answer.userObservation.id).length, 1);
  const projected = structuredClone(claimed), inspector = new MemoryInspector();
  const access = { entityId: "user-1", spaceId: "plain", application: "coding" as const, sessionId: "session-1", now };
  for (let count = 0; count < 2; count++) {
    inspector.inspect(projected, "operations", "plain");
    inspector.inspect(projected, "conversation", "plain");
    await readMemoryArchive(projected, { view: "tasks" }, access);
  }
  assert.deepEqual(projected, claimed, "inspect and history cannot mutate a claimed capsule, owner or execution source");
  assert.deepEqual(await h.store.load("user-1"), claimed);
  const restarted = h.restart(); const calls = h.calls();
  const restored = await restarted.controller.prepareTurn(h.answer);
  assert.equal(h.calls(), calls, "restart restores the durable preparation without understanding again");
  const receipt = await restarted.controller.finishTurn(restored, complete);
  assert.equal(receipt.operationResult!.fulfillment, "partial");
  const saved = await h.store.load("user-1");
  assert.equal(h.parentRecord(saved).clarification!.transfer!.status, "applied");
  assert.equal(h.parentRecord(saved).clarification!.effects, undefined);
  assert.equal(saved.units.filter((unit) => unit.id === `${h.id}-c`).length, 1);
  const history = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === restored.userObservationId)!.effectHistory;
  assert.equal(history!.filter((entry) => entry.objectKind === "unit").length, 1);
  const committedCheckpoint = await manifestCheckpoint(h.store);
  assert.deepEqual((await h.restart().controller.finishTurn(restored, complete)).operationResult, receipt.operationResult);
  await assert.rejects(h.controller.consumeClarification(h.parent, h.answer.userObservation));
  assert.deepEqual(await manifestCheckpoint(h.store), committedCheckpoint);
  assert.deepEqual((await h.store.load("user-1")).sessions[0]!.preparations!.find((entry) => entry.userMessageId === restored.userObservationId)!.effectHistory, history);
});

test("4A restart before consume leaves no transfer owner or synthesized child", async (t) => {
  const h = await harness(t, "plain", "profile");
  const id = "pre-consume-restart";
  const decision = dependencyDecision(id, "needs_clarification");
  for (const entry of decision.operationOutcomes!) if (entry.originPaths.some((path) => ["a", "b", "peer"].includes(path))) {
    entry.kind = "clarification"; entry.action = "resolve";
  }
  h.decide(decision);
  const parent = await h.controller.prepareTurn(input(id));
  const origin = await h.controller.registerClarification(parent, id, parent.decision.clarification!.question);
  const context = { ...parent.context, turnId: `${id}-answer-turn` };
  const observation = makeObservation({ id: `opencode-question-${id}-answer`, context,
    content: "Still unclear", metadata: { clarificationOrigin: origin } });
  const answer: TurnInput = { context, userObservation: observation,
    transcript: { messages: [{ messageId: observation.id, role: "user", text: observation.content, sourceIds: [observation.id] }],
      visibleSourceIds: [observation.id] } };
  const before = await h.store.load("user-1");
  const parentRecord = before.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
  assert.equal(parentRecord.clarification!.transfer, undefined);
  assert.equal(parentRecord.clarification!.effects, undefined);
  assert.equal(before.sessions[0]!.preparations!.some((entry) => entry.userMessageId === observation.id), false);

  const restarted = h.restart();
  assert.deepEqual(await restarted.store.load("user-1"), before,
    "restart before consume must not synthesize a package, claimant, child or business effect");
  await assert.rejects(restarted.controller.prepareTurn(answer), (error: unknown) => {
    assert.ok(error instanceof TurnPreparationError);
    assert.equal(error.diagnostic.phase, "save_observation");
    assert.equal(error.diagnostic.errorType, "InvalidMemoryOperationError");
    return true;
  });
  const rejected = await h.store.load("user-1");
  assert.equal(rejected.audits!.length, (before.audits?.length ?? 0) + 1);
  assert.equal(rejected.audits!.at(-1)!.errorType, "InvalidMemoryOperationError");
  assert.deepEqual({ ...rejected, audits: [] }, { ...before, audits: [] },
    "rejection may append its failure audit but cannot create transfer authority or a child checkpoint");
});

test("4A terminating a registered question before consume cannot produce a late transfer", async (t) => {
  const h = await consumedTransfer(t, "terminated-before-consume", false);
  await h.controller.abortTurn(h.parent, { outcome: "aborted", cause: "user_cancel" });
  const saved = await h.store.load("user-1");
  const parent = h.parentRecord(saved);
  const turn = saved.sessions[0]!.turns.find((entry) => entry.userMessageId === h.id)!;
  assert.equal(turn.status, "aborted");
  assert.equal(turn.lifecycle!.cause, "user_cancel");
  assert.equal(turn.lifecycle!.commitStatus, "not_started");
  assert.equal(turn.recovery, undefined);
  assert.equal(parent.clarification!.transfer, undefined);
  assert.equal(parent.clarification!.effects, undefined);
  assert.equal(parent.decision, undefined);
  assert.equal(parent.effectHistory, undefined);
  assert.equal(saved.units.some((unit) => unit.id === `${h.id}-c`), false);
  const checkpoint = await manifestCheckpoint(h.store);
  await assert.rejects(h.controller.consumeClarification(h.parent, h.answer.userObservation));
  await assert.rejects(h.restart().controller.finishTurn(h.parent, complete));
  assert.deepEqual(await h.store.load("user-1"), saved);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
  await assert.rejects(h.restart().controller.prepareTurn(h.answer));
  const rejected = await h.store.load("user-1");
  assert.equal(rejected.sessions[0]!.preparations!.some((entry) => entry.userMessageId === h.answer.userObservation.id), false);
  assert.equal(h.parentRecord(rejected).clarification!.transfer, undefined);
  assert.equal(rejected.units.some((unit) => unit.id === `${h.id}-c`), false);
});

test("4A concurrent first consume publishes one authenticated package and acknowledges the duplicate without writing", async (t) => {
  const h = await consumedTransfer(t, "concurrent-first-consume", false);
  const publications = trackPublications(t, h.store);
  const snapshot = h.engine.openSnapshot.bind(h.engine);
  let readers = 0;
  let release!: () => void;
  const bothRead = new Promise<void>((resolve) => { release = resolve; });
  const barrier = t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof snapshot>) => {
    const document = await snapshot(...args);
    if (++readers === 2) release();
    await bothRead;
    return document;
  });
  await Promise.all([h.controller.consumeClarification(h.parent, h.answer.userObservation),
    h.controller.consumeClarification(h.parent, h.answer.userObservation)]);
  barrier.mock.restore();
  assert.equal(publications(), 1, "the queued duplicate must skip publication after authenticating the first package");
  const saved = await h.store.load("user-1");
  assert.equal(h.parentRecord(saved).clarification!.transfer!.status, "available");
  assert.equal(h.parentRecord(saved).clarification!.transfer!.claimedBy, undefined);
  assert.equal(saved.units.some((unit) => unit.id === `${h.id}-c`), false);
  const checkpoint = await manifestCheckpoint(h.store);
  await assert.rejects(h.controller.consumeClarification(h.parent, { ...h.answer.userObservation, content: "conflicting answer" }));
  assert.equal(publications(), 1);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
});

test("4A concurrent child aborts settle once and preserve genuine persistence errors", async (t) => {
  const h = await consumedTransfer(t, "concurrent-child-abort");
  const child = await h.controller.prepareTurn(h.answer);
  const publications = trackPublications(t, h.store);
  await Promise.all([h.controller.abortTurn(child, { outcome: "aborted", cause: "user_cancel" }),
    h.controller.abortInput(h.answer, { outcome: "failed", cause: "host_error" })]);
  assert.equal(publications(), 1);
  const saved = await h.store.load("user-1");
  const checkpoint = await manifestCheckpoint(h.store);
  assert.equal(h.parentRecord(saved).clarification!.transfer!.status, "cancelled");
  assert.equal(h.parentRecord(saved).clarification!.effects, undefined);
  assert.equal(saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!.continuation, undefined);
  assert.equal(saved.units.some((unit) => unit.id === `${h.id}-c`), false);
  const failure = new Error("injected termination persistence failure");
  const brokenStore = t.mock.method(h.store, "update", async () => { throw failure; });
  await assert.rejects(h.controller.abortTurn(child, { outcome: "aborted", cause: "dispose" }), (error: unknown) => error === failure);
  brokenStore.mock.restore();
  assert.deepEqual(await h.store.load("user-1"), saved);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
});

test("4A a known termination may refine an unknown cause once without reopening a cancelled transfer", async (t) => {
  const h = await consumedTransfer(t, "refine-termination-cause");
  await h.controller.abortTurn(h.parent, new Error("unclassified host interruption"));
  const unknown = await h.store.load("user-1");
  assert.equal(unknown.sessions[0]!.turns.find((entry) => entry.userMessageId === h.id)!.lifecycle!.cause, "unknown");
  const publications = trackPublications(t, h.store);
  await h.controller.abortInput(input(h.id), { outcome: "failed", cause: "host_error" });
  assert.equal(publications(), 1, "new trusted cause evidence is a real diagnostic transition");
  const refined = await h.store.load("user-1");
  assert.equal(refined.sessions[0]!.turns.find((entry) => entry.userMessageId === h.id)!.lifecycle!.cause, "host_error");
  assert.deepEqual(h.parentRecord(refined).clarification, h.parentRecord(unknown).clarification);
  assert.equal(refined.units.some((unit) => unit.id === `${h.id}-c`), false);
  const checkpoint = await manifestCheckpoint(h.store);
  await h.controller.abortTurn(h.parent, { outcome: "aborted", cause: "dispose" });
  assert.equal(publications(), 1);
  assert.deepEqual(await h.store.load("user-1"), refined);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
});

test("4A an available transfer stays unclaimed on restart until the strict answer preparation runs", async (t) => {
  const h = await consumedTransfer(t, "available-restart");
  await h.controller.finishTurn(h.parent, { observations: [], finishReason: "tool" });
  const before = await h.store.load("user-1");
  const parent = h.parentRecord(before);
  const packageHash = parent.clarification!.transfer!.packageHash;
  assert.equal(parent.clarification!.transfer!.status, "available");
  assert.ok(packageHash);
  assert.equal(parent.clarification!.transfer!.claimedBy, undefined);
  assert.equal(before.sessions[0]!.preparations!.some((entry) => entry.userMessageId === h.answer.userObservation.id), false);

  const restarted = h.restart();
  assert.deepEqual(await restarted.store.load("user-1"), before,
    "opening the controller after restart must not scan, claim or prepare an available package");
  const callsBeforeAnswer = h.calls();
  const child = await restarted.controller.prepareTurn(h.answer);
  assert.equal(h.calls(), callsBeforeAnswer + 1, "only the explicitly supplied, authenticated answer starts preparation");

  const after = await restarted.store.load("user-1");
  const claimed = h.parentRecord(after).clarification!.transfer!;
  const childRecord = after.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!;
  assert.equal(claimed.status, "claimed");
  assert.equal(claimed.packageHash, packageHash);
  assert.deepEqual(claimed.claimedBy, {
    userMessageId: child.userObservationId,
    spaceId: child.context.narrativeSpaceId,
    turnId: child.context.turnId,
    inputHash: childRecord.inputHash,
    continuationHash: childRecord.continuation!.hash,
  });
  assert.equal(after.units.filter((unit) => unit.level === "raw" && unit.sourceIds.includes(child.userObservationId)).length, 1);
  assert.equal(after.units.some((unit) => unit.id === `${h.id}-c`), false);
  assert.equal(childRecord.effectHistory, undefined);
  validateMemoryDocument(after);
});

test("4A a claimed checkpoint interrupted before cognition resumes only through the same authenticated answer", async (t) => {
  const h = await consumedTransfer(t, "claimed-mid-prepare-restart");
  let signalCognitionStarted!: () => void;
  const cognitionStarted = new Promise<void>((resolve) => { signalCognitionStarted = resolve; });
  const originalUnderstand = h.protocol.understand.bind(h.protocol);
  let holdFirstCall = true;
  h.protocol.understand = async (request) => {
    if (request.kind === "current_signal" && holdFirstCall) {
      holdFirstCall = false;
      signalCognitionStarted();
      await new Promise<never>(() => {}); // Simulate process loss after the atomic claim checkpoint.
    }
    return originalUnderstand(request);
  };

  void h.controller.prepareTurn(h.answer);
  await cognitionStarted;
  const interrupted = await h.store.load("user-1");
  const interruptedParent = h.parentRecord(interrupted);
  const interruptedTransfer = interruptedParent.clarification!.transfer!;
  const interruptedChild = interrupted.sessions[0]!.preparations!.find((entry) => entry.userMessageId === h.answer.userObservation.id)!;
  assert.equal(interruptedTransfer.status, "claimed");
  assert.ok(interruptedChild.continuation);
  assert.equal(interrupted.sessions[0]!.turns.some((entry) => entry.userMessageId === h.answer.userObservation.id), false,
    "the checkpoint is durable before the child has a completed preparation record");
  assert.equal(interrupted.units.some((unit) => unit.id === `${h.id}-c`), false);

  const restarted = h.restart();
  assert.deepEqual(await restarted.store.load("user-1"), interrupted,
    "restart alone must not renew the claimed child's host authorization or mutate its checkpoint");
  const callsBeforeResume = h.calls();
  const resumed = await restarted.controller.prepareTurn(h.answer);
  assert.equal(h.calls(), callsBeforeResume + 1,
    "the same authenticated host answer may resume missing preparation work; the old claim alone does not trigger it");
  const prepared = await restarted.store.load("user-1");
  const parentTransfer = h.parentRecord(prepared).clarification!.transfer!;
  const childRecord = prepared.sessions[0]!.preparations!.filter((entry) => entry.userMessageId === resumed.userObservationId);
  assert.equal(childRecord.length, 1);
  assert.equal(parentTransfer.status, "claimed");
  assert.deepEqual(parentTransfer.claimedBy, interruptedTransfer.claimedBy,
    "resumption keeps the original package and sole child identity");
  assert.equal(childRecord[0]!.continuation!.hash, interruptedChild.continuation!.hash);
  assert.equal(prepared.units.filter((unit) => unit.level === "raw" && unit.sourceIds.includes(resumed.userObservationId)).length, 1);
  assert.equal(prepared.units.some((unit) => unit.id === `${h.id}-c`), false);
  assert.equal(childRecord[0]!.effectHistory, undefined);
  validateMemoryDocument(prepared);
  const receipt = await restarted.controller.finishTurn(resumed, complete);
  assert.equal(receipt.lifecycle!.commitStatus, "committed");
  const finished = await h.store.load("user-1");
  assert.equal(h.parentRecord(finished).clarification!.transfer!.status, "applied");
  assert.equal(finished.units.filter((unit) => unit.id === `${h.id}-c`).length, 1);
  assert.equal(finished.sessions[0]!.preparations!.find((entry) => entry.userMessageId === resumed.userObservationId)!
    .effectHistory!.filter((entry) => entry.objectKind === "unit").length, 1);
});

for (const tamper of ["package_hash", "parent_turn", "parent_input", "entry_set", "unknown_field",
  "child_turn", "child_input", "child_hash", "child_space", "terminal_effects"] as const) {
  test(`3C schema rejects an inconsistent persisted transfer (${tamper})`, async (t) => {
    const h = await consumedTransfer(t, `identity-${tamper}`);
    await h.controller.prepareTurn(h.answer);
    const before = await h.store.load("user-1");
    const corrupted = structuredClone(before);
    const transfer = h.parentRecord(corrupted).clarification!.transfer!;
    if (tamper === "package_hash") transfer.packageHash = "0".repeat(64);
    if (tamper === "parent_turn") transfer.parentTurnId = "foreign-parent";
    if (tamper === "parent_input") transfer.parentInputHash = "0".repeat(64);
    if (tamper === "entry_set") transfer.entryIds = ["foreign-entry"];
    if (tamper === "unknown_field") Object.assign(transfer, { decision: {} });
    if (tamper === "child_turn") transfer.claimedBy!.turnId = "foreign-child";
    if (tamper === "child_input") transfer.claimedBy!.inputHash = "0".repeat(64);
    if (tamper === "child_hash") transfer.claimedBy!.continuationHash = "0".repeat(64);
    if (tamper === "child_space") transfer.claimedBy!.spaceId = "foreign-space";
    if (tamper === "terminal_effects") transfer.status = "applied";
    assert.throws(() => validateMemoryDocument(corrupted), DocumentValidationError);
    assert.deepEqual(await h.store.load("user-1"), before, "validation is read-only and cannot repair authority");
  });
}

test("3C strict claim upgrades a legacy available capsule only after authenticating the answer", async (t) => {
  const h = await consumedTransfer(t, "legacy-available");
  await h.store.update("user-1", (document) => {
    h.parentRecord(document).clarification!.transfer = { status: "available" };
  });
  const child = await h.restart().controller.prepareTurn(h.answer);
  const saved = await h.store.load("user-1");
  const binding = h.parentRecord(saved).clarification!;
  assert.equal(binding.transfer!.status, "claimed");
  assert.equal(binding.transfer!.packageHash, binding.effects!.hash);
  assert.equal(binding.transfer!.parentTurnId, h.parent.context.turnId);
  assert.equal(binding.transfer!.claimedBy!.turnId, child.context.turnId);
  assert.ok(binding.transfer!.claimedBy!.continuationHash);
  assert.equal(saved.units.some((unit) => unit.id === `${h.id}-c`), false);
  validateMemoryDocument(saved);
});

test("3C legacy claimed records remain readable but cannot renew a child's execution authority", async (t) => {
  const h = await consumedTransfer(t, "legacy-claimed");
  const child = await h.controller.prepareTurn(h.answer);
  await h.store.update("user-1", (document) => {
    h.parentRecord(document).clarification!.transfer = { status: "claimed",
      claimedBy: { userMessageId: child.userObservationId, spaceId: "plain" } };
  });
  validateMemoryDocument(await h.store.load("user-1"));
  await assert.rejects(h.restart().controller.prepareTurn(h.answer), (error: unknown) => {
    assert.ok(error instanceof TurnPreparationError);
    assert.equal(error.diagnostic.phase, "save_observation");
    assert.equal(error.diagnostic.errorType, "InvalidMemoryOperationError");
    return true;
  });
  const saved = await h.store.load("user-1");
  assert.equal(saved.units.some((unit) => unit.id === `${h.id}-c`), false);
  assert.equal(h.parentRecord(saved).clarification!.transfer!.status, "cancelled");
  assert.equal(h.parentRecord(saved).clarification!.effects, undefined);
});

for (const terminal of ["cancel", "error", "replacement", "abort_input", "session_boundary", "dispose"] as const) {
  test(`3C claimed child terminal revokes both executable checkpoints (${terminal})`, async (t) => {
    const h = await consumedTransfer(t, `claimed-${terminal}`);
    const child = await h.controller.prepareTurn(h.answer);
    const claimedTransfer = h.parentRecord(await h.store.load("user-1")).clarification!.transfer!;
    if (terminal === "cancel") await h.controller.abortTurn(child, { outcome: "aborted", cause: "user_cancel" });
    if (terminal === "error") await h.controller.finishTurn(child, { observations: [], finishReason: "error" });
    if (terminal === "replacement") await h.controller.prepareTurn(input("unrelated-new-input"));
    if (terminal === "abort_input") await h.controller.abortInput(h.answer, { outcome: "aborted", cause: "user_cancel" });
    if (terminal === "session_boundary") await h.controller.closeSessionSegment(child.context);
    if (terminal === "dispose") await h.controller.abortTurn(child, { outcome: "aborted", cause: "dispose" });
    const saved = await h.store.load("user-1"), parent = h.parentRecord(saved);
    assert.equal(parent.clarification!.transfer!.status, "cancelled");
    assert.deepEqual(parent.clarification!.transfer, { ...claimedTransfer, status: "cancelled" });
    assert.ok(parent.clarification!.transfer!.claimedBy!.continuationHash);
    assert.equal(parent.clarification!.effects, undefined);
    const record = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!;
    assert.equal(record.continuation, undefined); assert.equal(record.decision, undefined);
    assert.equal(record.effectHistory, undefined);
    const turn = saved.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId)!;
    assert.equal(turn.status, "aborted");
    assert.equal(turn.lifecycle!.cause, terminal === "error" ? "host_error" : terminal === "replacement" ? "new_turn" :
      terminal === "session_boundary" ? "session_switch" : terminal === "dispose" ? "dispose" : "user_cancel");
    assert.equal(turn.lifecycle!.commitStatus, "not_started");
    assert.equal(turn.recovery, undefined);
    const receipt = JSON.parse(record.operationResult!.json);
    assert.equal(receipt.fulfillment, "none");
    assert.equal(receipt.outcomes.find((entry: { originPaths: string[] }) => entry.originPaths.includes("c")).status,
      terminal === "error" ? "failed" : "denied");
    assert.equal(saved.units.some((unit) => unit.id === `${h.id}-c`), false);
    const checkpoint = await manifestCheckpoint(h.store);
    if (terminal === "cancel") await h.controller.abortTurn(child, { outcome: "aborted", cause: "user_cancel" });
    if (terminal === "error") await assert.rejects(h.controller.finishTurn(child, { observations: [], finishReason: "error" }), /Aborted|superseded/);
    if (terminal === "replacement") await h.controller.abortTurn(child,
      { outcome: "superseded", cause: "new_turn", supersededBy: "unrelated-new-input" });
    if (terminal === "abort_input") await h.controller.abortInput(h.answer, { outcome: "aborted", cause: "user_cancel" });
    if (terminal === "session_boundary") await h.controller.closeSessionSegment(child.context);
    if (terminal === "dispose") await h.controller.abortTurn(child, { outcome: "aborted", cause: "dispose" });
    assert.deepEqual(await h.store.load("user-1"), saved,
      "replaying a terminal event must not rewrite the settled owner, payload or history");
    assert.deepEqual(await manifestCheckpoint(h.store), checkpoint,
      "replaying a terminal event must not republish an identical manifest");
    await assert.rejects(h.restart().controller.prepareTurn(h.answer));
    await assert.rejects(h.controller.consumeClarification(h.parent, h.answer.userObservation));
    validateMemoryDocument(saved);
  });
}

test("3C another question hands the retained sibling to the next child without reviving an ancestor", async (t) => {
  const h = await consumedTransfer(t, "ask-again");
  const originalBinding = h.parentRecord(await h.store.load("user-1")).clarification!;
  const originalCapsule = JSON.parse(originalBinding.effects!.json);
  const child = await h.controller.prepareTurn(h.answer);
  const origin = await h.controller.registerClarification(child, "ask-again-second", child.decision.clarification!.question);
  const next: TurnInput = input("opencode-question-ask-again-second-answer", "plain");
  next.context = { ...child.context, turnId: next.context.turnId };
  next.userObservation.context = next.context; next.userObservation.metadata = { clarificationOrigin: origin };
  await h.controller.consumeClarification(child, next.userObservation);
  const available = await h.store.load("user-1");
  const nextBinding = available.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!.clarification!;
  const nextCapsule = JSON.parse(nextBinding.effects!.json);
  assert.equal(nextBinding.transfer!.status, "available");
  assert.equal(nextBinding.transfer!.packageHash, nextBinding.effects!.hash);
  assert.deepEqual(nextCapsule.stagedPatches, originalCapsule.stagedPatches,
    "reasking retains the sibling's exact prepared effect instead of rebuilding it from the answer");
  const originalSibling = originalCapsule.operationOutcomes.find((entry: { originPaths: string[] }) => entry.originPaths.includes("c"));
  const nextSibling = nextCapsule.operationOutcomes.find((entry: { originPaths: string[] }) => entry.originPaths.includes("c"));
  assert.equal(nextSibling.entryId, originalSibling.entryId);
  assert.deepEqual(nextSibling.effectKeys, originalSibling.effectKeys);
  assert.ok(originalCapsule.sourceIds.every((id: string) => nextCapsule.sourceIds.includes(id)));
  const checkpoint = await manifestCheckpoint(h.store);
  await h.controller.consumeClarification(child, next.userObservation);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
  await h.controller.finishTurn(child, { observations: [], finishReason: "tool" });
  await assert.rejects(h.controller.finishTurn(child, complete), /transfer|handed off/i);
  const finalChild = await h.controller.prepareTurn(next);
  const transferred = await h.store.load("user-1");
  assert.equal(h.parentRecord(transferred).clarification!.transfer!.status, "invalidated");
  assert.equal(h.parentRecord(transferred).clarification!.transfer!.packageHash, originalBinding.transfer!.packageHash);
  assert.equal(h.parentRecord(transferred).clarification!.effects, undefined);
  assert.equal(transferred.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!.clarification!.transfer!.status, "claimed");
  const nextTransfer = transferred.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!.clarification!.transfer!;
  const finalRecord = transferred.sessions[0]!.preparations!.find((entry) => entry.userMessageId === finalChild.userObservationId)!;
  assert.equal(nextTransfer.packageHash, nextBinding.effects!.hash);
  assert.equal(nextTransfer.claimedBy!.continuationHash, finalRecord.continuation!.hash);
  assert.equal(nextTransfer.claimedBy!.inputHash, finalRecord.inputHash);
  assert.equal(transferred.units.some((unit) => unit.id === `${h.id}-c`), false);
  const receipt = await h.controller.finishTurn(finalChild, complete);
  assert.equal(receipt.operationResult!.fulfillment, "partial");
  const saved = await h.store.load("user-1");
  assert.equal(saved.units.filter((unit) => unit.id === `${h.id}-c`).length, 1);
  assert.equal(h.parentRecord(saved).clarification!.transfer!.status, "invalidated");
  assert.equal(saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!.clarification!.transfer!.status, "applied");
  assert.equal(saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === finalChild.userObservationId)!
    .effectHistory!.filter((entry) => entry.objectKind === "unit").length, 1);
  const committedCheckpoint = await manifestCheckpoint(h.store);
  assert.deepEqual((await h.restart().controller.finishTurn(finalChild, complete)).operationResult, receipt.operationResult);
  await h.controller.abortTurn(finalChild, { outcome: "failed", cause: "host_error" });
  await h.controller.abortInput(next, { outcome: "aborted", cause: "dispose" });
  await assert.rejects(h.controller.consumeClarification(h.parent, h.answer.userObservation));
  assert.deepEqual(await h.store.load("user-1"), saved);
  assert.deepEqual(await manifestCheckpoint(h.store), committedCheckpoint);
});

for (const failure of ["claim_before", "claim_after", "commit_before", "commit_after", "unknown_before", "unknown_after"] as const) {
  test(`3C durable transfer fault injection (${failure})`, async (t) => {
    const h = await consumedTransfer(t, `transfer-fault-${failure}`);
    const claim = failure.startsWith("claim");
    const child = claim ? undefined : await h.controller.prepareTurn(h.answer);
    const beforeClaim = claim ? await h.store.load("user-1") : undefined;
    const callsBefore = h.calls();
    let atClaimFault: MemoryDocument | undefined;
    let durableAtClaimFault: MemoryDocument | undefined;
    const update = h.store.update.bind(h.store); let injected = false;
    const mocked = t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
      let hit = false;
      const result = await update(entityId, async (doc) => {
        const result = await mutate(doc);
        hit = !injected && (claim ? h.parentRecord(doc).clarification!.transfer!.status === "claimed" :
          doc.sessions[0]!.turns.some((entry) => entry.userMessageId === h.answer.userObservation.id && entry.status === "finished"));
        if (hit) {
          injected = true;
          if (claim) atClaimFault = structuredClone(doc);
          if (failure.endsWith("before")) throw new Error("injected rollback");
        }
        return result;
      }, beforeCommit);
      if (hit) {
        if (claim) durableAtClaimFault = await h.store.load(entityId);
        throw new Error("injected lost acknowledgement");
      }
      return result;
    });
    let restoreRead = () => {};
    if (failure.startsWith("unknown")) {
      const snapshot = h.engine.openSnapshot.bind(h.engine);
      const read = t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof snapshot>) => {
        if (injected) throw new Error("read reconciliation unavailable");
        return snapshot(...args);
      });
      restoreRead = () => read.mock.restore();
    }
    if (claim) {
      await assert.rejects(h.controller.prepareTurn(h.answer));
      assert.equal(h.calls(), callsBefore, "claim failures must not enter or retry cognition");
      assert.equal(h.parentRecord(beforeClaim!).clarification!.transfer!.status, "available");
      assert.equal(beforeClaim!.sessions[0]!.preparations!.some((entry) => entry.userMessageId === h.answer.userObservation.id), false);
      const claimant = h.parentRecord(atClaimFault!).clarification!.transfer!.claimedBy!;
      const checkpoint = atClaimFault!.sessions[0]!.preparations!.find((entry) => entry.userMessageId === h.answer.userObservation.id)!;
      assert.equal(h.parentRecord(atClaimFault!).clarification!.transfer!.status, "claimed");
      assert.equal(claimant.inputHash, checkpoint.inputHash);
      assert.equal(claimant.continuationHash, checkpoint.continuation!.hash);
      if (failure === "claim_after") assert.deepEqual(durableAtClaimFault, JSON.parse(JSON.stringify(atClaimFault)),
        "lost acknowledgement follows publication of both halves of the claim in the same document");
      else assert.equal(durableAtClaimFault, undefined, "rollback never reaches the post-publication fault");
    }
    else {
      const result = await h.controller.finishTurn(child!, complete);
      assert.equal(result.lifecycle!.commitStatus, failure === "commit_after" ? "committed" : failure.startsWith("unknown") ? "unknown" : "failed");
      if (failure === "commit_before") assert.equal(result.commitRecovery, undefined);
    }
    mocked.mock.restore();
    restoreRead();
    const saved = await h.store.load("user-1"), parent = h.parentRecord(saved);
    const committed = failure === "commit_after" || failure === "unknown_after";
    const expected = claim ? "cancelled" : committed ? "applied" : failure === "unknown_before" ? "claimed" : "invalidated";
    assert.equal(parent.clarification!.transfer!.status, expected);
    assert.equal(saved.units.filter((unit) => unit.id === `${h.id}-c`).length, committed ? 1 : 0);
    assert.equal(parent.clarification!.effects !== undefined, expected === "claimed",
      "unknown acknowledgement does not change the atomic durable result or grant replay authority");
    if (claim || failure === "commit_before") {
      const failed = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === h.answer.userObservation.id);
      assert.equal(failed?.continuation, undefined);
      await assert.rejects(h.restart().controller.prepareTurn(h.answer));
    }
    if (committed) {
      const receipt = await h.restart().controller.finishTurn(child!, complete);
      assert.equal(receipt.lifecycle!.commitStatus, "committed");
      assert.deepEqual(await h.store.load("user-1"), saved, "receipt reconciliation cannot replay or append anything");
    }
    if (failure === "unknown_before") {
      const restarted = h.restart();
      await assert.rejects(restarted.controller.finishTurn(child!, complete), /active/);
      assert.deepEqual(await h.store.load("user-1"), saved, "a retained claim is not automatic host authorization after restart");
    }
    validateMemoryDocument(saved);
  });
}

test("4B transferred unknown reconciliation proves an uncommitted child and invalidates it without replay", async (t) => {
  const h = await consumedTransfer(t, "4b-reconcile-not-written");
  assert.deepEqual(h.store.reconciliationCapabilities, {
    atomicEntityPublication: true, entityUpdatesSerialized: true, writerScope: "single_instance", processLeaseRecovery: true,
  });
  const child = await h.controller.prepareTurn(h.answer);
  const beforeFinish = await h.store.load("user-1");
  const beforeFinishCheckpoint = await manifestCheckpoint(h.store);
  const premature = await h.controller.reconcileTransferredCommit(child);
  assert.equal(premature.status, "rejected", "preparation alone does not register unknown-commit authority");
  assert.deepEqual(await manifestCheckpoint(h.store), beforeFinishCheckpoint);
  assert.deepEqual(await h.store.load("user-1"), beforeFinish);
  const originalOpenSnapshot = h.engine.openSnapshot.bind(h.engine);
  let unavailable = true;
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalOpenSnapshot>) => {
    if (unavailable) throw new Error("injected read outage");
    return originalOpenSnapshot(...args);
  });
  unavailable = false;
  const update = h.store.update.bind(h.store);
  let injected = false;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) =>
    update(entityId, async (document) => {
      const result = await mutate(document);
      const turn = document.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId);
      if (!injected && turn?.status === "finished") {
        injected = true;
        unavailable = true;
        throw new Error("injected pre-publication failure");
      }
      return result;
    }, beforeCommit));
  const unknown = await h.controller.finishTurn(child, complete);
  assert.equal(unknown.lifecycle?.commitStatus, "unknown");
  const before = await h.store.load("user-1");
  const beforeCheckpoint = await manifestCheckpoint(h.store);
  const parentBefore = h.parentRecord(before);
  const childBefore = before.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!;
  assert.equal(parentBefore.clarification!.transfer!.status, "claimed");
  assert.equal(childBefore.continuation !== undefined, true);
  assert.equal(before.units.some((unit) => unit.id === `${h.id}-c`), false);

  unavailable = false;
  const reconciled = await new SessionRuntime(h.controller).reconcileTransferredCommit(child);
  assert.equal(reconciled.status, "invalidated", JSON.stringify(reconciled));
  assert.equal(reconciled.result.lifecycle?.commitStatus, "failed");
  const after = await h.store.load("user-1");
  const parentAfter = h.parentRecord(after);
  const childAfter = after.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!;
  assert.equal(parentAfter.clarification!.transfer!.status, "invalidated");
  assert.equal(childAfter.continuation, undefined);
  assert.equal(childAfter.effectHistory, undefined);
  assert.equal(after.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId)?.recovery, undefined,
    "cleanup-only invalidation also removes the turn-level executable recovery checkpoint");
  assert.equal(after.units.some((unit) => unit.id === `${h.id}-c`), false);
  assert.equal(after.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId)?.lifecycle?.commitStatus, "failed");
  const invalidatedResult = JSON.parse(childAfter.operationResult!.json) as {
    status: string; reasonCode: string; outcomes?: Array<{ originPaths: string[]; status: string; stage: string; reasonCode?: string }>;
  };
  assert.equal(invalidatedResult.status, "failed");
  assert.equal(invalidatedResult.reasonCode, "formation_persistence_failed");
  assert.deepEqual(invalidatedResult.outcomes?.find((entry) => entry.originPaths.includes("c")) && {
    status: invalidatedResult.outcomes.find((entry) => entry.originPaths.includes("c"))!.status,
    stage: invalidatedResult.outcomes.find((entry) => entry.originPaths.includes("c"))!.stage,
    reasonCode: invalidatedResult.outcomes.find((entry) => entry.originPaths.includes("c"))!.reasonCode,
  }, { status: "failed", stage: "protocol_commit", reasonCode: "commit_unverified" });
  assert.notDeepEqual(await manifestCheckpoint(h.store), beforeCheckpoint, "cleanup-only invalidation is the one required durable write");
  await assert.rejects(h.restart().controller.prepareTurn(h.answer));
  validateMemoryDocument(after);
});

test("4B transferred unknown remains isolated when the store cannot prove reconciliation safety", async (t) => {
  const h = await consumedTransfer(t, "4b-reconcile-unsupported");
  const child = await h.controller.prepareTurn(h.answer);
  const originalOpenSnapshot = h.engine.openSnapshot.bind(h.engine);
  let unavailable = true;
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalOpenSnapshot>) => {
    if (unavailable) throw new Error("injected read outage");
    return originalOpenSnapshot(...args);
  });
  unavailable = false;
  const update = h.store.update.bind(h.store);
  let injected = false;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) =>
    update(entityId, async (document) => {
      const result = await mutate(document);
      const turn = document.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId);
      if (!injected && turn?.status === "finished") {
        injected = true;
        unavailable = true;
        throw new Error("injected pre-publication failure");
      }
      return result;
    }, beforeCommit));
  const unknown = await h.controller.finishTurn(child, complete);
  assert.equal(unknown.lifecycle?.commitStatus, "unknown");
  unavailable = false;
  const beforeReadFailure = await h.store.load("user-1");
  const beforeReadFailureCheckpoint = await manifestCheckpoint(h.store);
  unavailable = true;
  const readFailure = await h.controller.reconcileTransferredCommit(child);
  assert.equal(readFailure.status, "unknown");
  assert.match(readFailure.reason, /read-only reconciliation is unavailable/i);
  unavailable = false;
  assert.deepEqual(await h.store.load("user-1"), beforeReadFailure);
  assert.deepEqual(await manifestCheckpoint(h.store), beforeReadFailureCheckpoint);
  Object.defineProperty(h.store, "reconciliationCapabilities", { value: undefined, configurable: true });
  const before = await h.store.load("user-1");
  const checkpoint = await manifestCheckpoint(h.store);
  const result = await h.controller.reconcileTransferredCommit(child);
  assert.equal(result.status, "unknown");
  assert.match(result.reason, /atomic|single-writer|store/i);
  assert.deepEqual(await h.store.load("user-1"), before);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint, "unsupported reconciliation must not publish cleanup");
  assert.equal(h.parentRecord(before).clarification!.transfer!.status, "claimed");
});

test("4B transferred unknown rejects a tampered child identity without writing", async (t) => {
  const h = await consumedTransfer(t, "4b-reconcile-tampered");
  const child = await h.controller.prepareTurn(h.answer);
  const originalOpenSnapshot = h.engine.openSnapshot.bind(h.engine);
  let unavailable = true;
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalOpenSnapshot>) => {
    if (unavailable) throw new Error("injected read outage");
    return originalOpenSnapshot(...args);
  });
  unavailable = false;
  const update = h.store.update.bind(h.store);
  let injected = false;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) =>
    update(entityId, async (document) => {
      const result = await mutate(document);
      const turn = document.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId);
      if (!injected && turn?.status === "finished") {
        injected = true;
        unavailable = true;
        throw new Error("injected pre-publication failure");
      }
      return result;
    }, beforeCommit));
  const unknown = await h.controller.finishTurn(child, complete);
  assert.equal(unknown.lifecycle?.commitStatus, "unknown");
  unavailable = false;
  const originalRead = h.engine.openSnapshot.bind(h.engine);
  let tamper: "host_checkpoint" | "child_identity" = "host_checkpoint";
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalRead>) => {
    const document = await originalRead(...args);
    const record = document.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!;
    if (tamper === "host_checkpoint") record.hostCompletedAt = (record.hostCompletedAt ?? now) + 1;
    else record.inputHash = "f".repeat(64); // read-boundary fault injection; persistent schema remains valid.
    return document;
  });
  const before = await h.store.load("user-1");
  const checkpoint = await manifestCheckpoint(h.store);
  const checkpointMismatch = await h.controller.reconcileTransferredCommit(child);
  assert.equal(checkpointMismatch.status, "unknown", "contradictory host-completion evidence cannot prove not-written");
  assert.deepEqual(await h.store.load("user-1"), before);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
  tamper = "child_identity";
  const result = await h.controller.reconcileTransferredCommit(child);
  assert.equal(result.status, "rejected");
  assert.match(result.reason, /identity/i);
  assert.deepEqual(await h.store.load("user-1"), before);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
});

test("4B transferred unknown qualification is bound to the original PreparedTurn identity", async (t) => {
  const h = await consumedTransfer(t, "4b-reconcile-prepared-identity");
  const child = await h.controller.prepareTurn(h.answer);
  const originalOpenSnapshot = h.engine.openSnapshot.bind(h.engine);
  let unavailable = true;
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalOpenSnapshot>) => {
    if (unavailable) throw new Error("injected read outage");
    return originalOpenSnapshot(...args);
  });
  unavailable = false;
  const update = h.store.update.bind(h.store);
  let injected = false;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) =>
    update(entityId, async (document) => {
      const result = await mutate(document);
      if (!injected && document.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId)?.status === "finished") {
        injected = true;
        unavailable = true;
        throw new Error("injected pre-publication failure");
      }
      return result;
    }, beforeCommit));
  assert.equal((await h.controller.finishTurn(child, complete)).lifecycle?.commitStatus, "unknown");
  unavailable = false;
  const before = await h.store.load("user-1");
  const checkpoint = await manifestCheckpoint(h.store);
  child.userObservationId = `${child.userObservationId}-tampered`;
  const rejected = await new SessionRuntime(h.controller).reconcileTransferredCommit(child);
  assert.equal(rejected.status, "rejected");
  assert.match(rejected.reason, /identity/i);
  assert.deepEqual(await h.store.load("user-1"), before);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint);
});

test("4B transferred unknown reads a committed receipt without publishing another write", async (t) => {
  const h = await consumedTransfer(t, "4b-reconcile-written");
  const child = await h.controller.prepareTurn(h.answer);
  const originalOpenSnapshot = h.engine.openSnapshot.bind(h.engine);
  let unavailable = false;
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalOpenSnapshot>) => {
    if (unavailable) throw new Error("injected lost-ack read outage");
    return originalOpenSnapshot(...args);
  });
  const update = h.store.update.bind(h.store);
  let lostAck = false;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    let childWasPublished = false;
    const result = await update(entityId, async (document) => {
      const output = await mutate(document);
      const session = document.sessions.find((entry) => entry.sessionId === child.context.sessionId);
      childWasPublished = session?.turns.find((entry) => entry.userMessageId === child.userObservationId)?.status === "finished";
      return output;
    }, beforeCommit);
    if (!lostAck && childWasPublished) {
      lostAck = true;
      unavailable = true;
      throw new Error("injected post-publication acknowledgement loss");
    }
    return result;
  });
  const unknown = await h.controller.finishTurn(child, complete);
  assert.equal(unknown.lifecycle?.commitStatus, "unknown");
  unavailable = false;
  const committed = await h.store.load("user-1");
  assert.equal(h.parentRecord(committed).clarification!.transfer!.status, "applied");
  assert.equal(committed.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId)?.lifecycle?.commitStatus,
    "committed");
  const checkpoint = await manifestCheckpoint(h.store);
  const reconciled = await new SessionRuntime(h.controller).reconcileTransferredCommit(child);
  assert.equal(reconciled.status, "receipt");
  const committedChild = committed.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)!;
  assert.deepEqual(reconciled.result.operationResult, JSON.parse(committedChild.operationResult!.json));
  assert.deepEqual(reconciled.result.effectHistory, committedChild.effectHistory);
  assert.deepEqual(await h.store.load("user-1"), committed);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint, "receipt reconciliation is a real read-only exit");
});

test("4B cleanup acknowledgement loss stays unknown, then terminal recheck is read-only", async (t) => {
  const h = await consumedTransfer(t, "4b-reconcile-cleanup-ack");
  const child = await h.controller.prepareTurn(h.answer);
  const originalOpenSnapshot = h.engine.openSnapshot.bind(h.engine);
  let unavailable = false;
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalOpenSnapshot>) => {
    if (unavailable) throw new Error("injected reconciliation read outage");
    return originalOpenSnapshot(...args);
  });
  const update = h.store.update.bind(h.store);
  let mode: "finish_not_written" | "lose_cleanup_ack" | "done" = "finish_not_written";
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    let cleanupWasPublished = false;
    const result = await update(entityId, async (document) => {
      const output = await mutate(document);
      const session = document.sessions.find((entry) => entry.sessionId === child.context.sessionId);
      const turn = session?.turns.find((entry) => entry.userMessageId === child.userObservationId);
      const parent = session?.preparations?.find((entry) => entry.userMessageId === h.id);
      if (mode === "finish_not_written" && turn?.status === "finished") {
        unavailable = true;
        throw new Error("injected pre-publication failure");
      }
      cleanupWasPublished = mode === "lose_cleanup_ack" && parent?.clarification?.transfer?.status === "invalidated";
      return output;
    }, beforeCommit);
    if (cleanupWasPublished) {
      mode = "done";
      unavailable = true;
      throw new Error("injected cleanup acknowledgement loss");
    }
    return result;
  });
  const unknown = await h.controller.finishTurn(child, complete);
  assert.equal(unknown.lifecycle?.commitStatus, "unknown");
  unavailable = false;
  mode = "lose_cleanup_ack";
  const first = await h.controller.reconcileTransferredCommit(child);
  assert.equal(first.status, "unknown");
  const invalidated = await h.store.load("user-1");
  assert.equal(h.parentRecord(invalidated).clarification!.transfer!.status, "invalidated");
  assert.equal(invalidated.sessions[0]!.preparations!.find((entry) => entry.userMessageId === child.userObservationId)?.continuation, undefined);
  unavailable = false;
  const checkpoint = await manifestCheckpoint(h.store);
  const second = await h.controller.reconcileTransferredCommit(child);
  assert.equal(second.status, "invalidated");
  assert.deepEqual(await h.store.load("user-1"), invalidated);
  assert.deepEqual(await manifestCheckpoint(h.store), checkpoint, "terminal readback does not retry or rewrite cleanup");
});

test("4B concurrent reconciliation claims one cleanup publication and returns one durable terminal fact", async (t) => {
  const h = await consumedTransfer(t, "4b-reconcile-race");
  const child = await h.controller.prepareTurn(h.answer);
  const originalOpenSnapshot = h.engine.openSnapshot.bind(h.engine);
  let unavailable = false;
  t.mock.method(h.engine, "openSnapshot", async (...args: Parameters<typeof originalOpenSnapshot>) => {
    if (unavailable) throw new Error("injected pre-publication read outage");
    return originalOpenSnapshot(...args);
  });
  const update = h.store.update.bind(h.store);
  let injected = false;
  let cleanupPublications = 0;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (document: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    let publishesCleanup = false;
    return update(entityId, async (document) => {
      const result = await mutate(document);
      if (!injected && document.sessions[0]!.turns.find((entry) => entry.userMessageId === child.userObservationId)?.status === "finished") {
        injected = true;
        unavailable = true;
        throw new Error("injected pre-publication failure");
      }
      publishesCleanup = document.sessions[0]!.preparations?.find((entry) => entry.userMessageId === h.id)
        ?.clarification?.transfer?.status === "invalidated";
      return result;
    }, () => {
      if (publishesCleanup) cleanupPublications++;
      beforeCommit?.();
    });
  });
  assert.equal((await h.controller.finishTurn(child, complete)).lifecycle?.commitStatus, "unknown");
  unavailable = false;
  const before = await manifestCheckpoint(h.store);
  const runtime = new SessionRuntime(h.controller);
  const results = await Promise.all([runtime.reconcileTransferredCommit(child), runtime.reconcileTransferredCommit(child)]);
  assert.deepEqual(results.map((result) => result.status), ["invalidated", "invalidated"]);
  assert.equal(cleanupPublications, 1, "serialized identity/status recheck allows exactly one cleanup publication");
  const after = await manifestCheckpoint(h.store);
  assert.notDeepEqual(after, before);
  assert.equal(h.parentRecord(await h.store.load("user-1")).clarification!.transfer!.status, "invalidated");
  const terminalCheckpoint = await manifestCheckpoint(h.store);
  const repeated = await runtime.reconcileTransferredCommit(child);
  assert.equal(repeated.status, "rejected", "terminal qualification is consumed after the winning cleanup");
  assert.deepEqual(await manifestCheckpoint(h.store), terminalCheckpoint);
});

function dependencyDecision(id: string, status: "prepared" | "needs_clarification" | "failed" | "denied" | "unknown"): ProtocolDecision {
  const identity = `${id}\0${id}`;
  const parent = operationOutcome(identity, "parent", { kind: "memory_action", action: "remember" },
    { purpose: "support", status: "not_required" });
  const entries = ["a", "b", "c", "peer"].map((path) => operationOutcome(identity, path,
    { kind: "memory_action", action: "remember" }, { status: "prepared", parentEntryId: parent.entryId }));
  const [a, b, , peer] = entries;
  a!.dependsOn = [b!.entryId]; a!.atomicGroup = peer!.atomicGroup = "dependent-group";
  const patches = entries.flatMap((entry, index) => {
    if (index === 1 && status !== "prepared") {
      entry.status = status; entry.reasonCode = `fixture_${status}`; entry.reason = status; return [];
    }
    const patch = { op: "add_unit" as const, unit: makeUnit({ id: `${id}-${["a", "b", "c", "peer"][index]}`,
      sourceIds: [id], content: `${id}-${index}` }) };
    indexOperationEffects(entry, [patch]); return [patch];
  });
  return { stagedPatches: patches, operationOutcomes: [parent, ...entries] };
}

for (const fault of ["parent_cycle", "dependency_cycle", "missing_dependency", "missing_owner"] as const) {
  test(`invalid operation graph fails preparation without creating business clarification (${fault})`, async (t) => {
    const h = await harness(t, "plain", "profile"); const id = `invalid-graph-${fault}`;
    const decision = dependencyDecision(id, "prepared");
    const [parent, a, b, c] = decision.operationOutcomes!;
    if (fault === "parent_cycle") parent!.parentEntryId = a!.entryId;
    if (fault === "dependency_cycle") b!.dependsOn = [a!.entryId];
    if (fault === "missing_dependency") a!.dependsOn = ["nonexistent-entry"];
    if (fault === "missing_owner") decision.operationOutcomes = decision.operationOutcomes!.filter((entry) => entry.entryId !== c!.entryId);
    h.decide(decision);
    const turn = input(id, "plain", "source");
    await assert.rejects(h.controller.prepareTurn(turn), TurnPreparationError);
    const assertFailed = (document: MemoryDocument) => {
      const preparation = document.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
      const failedTurn = document.sessions[0]!.turns.find((entry) => entry.userMessageId === id)!;
      assert.equal(failedTurn.lifecycle?.cause, "preparation_failure");
      assert.equal(failedTurn.lifecycle?.outcome, "failed");
      assert.equal(failedTurn.lifecycle?.commitStatus, "not_started");
      const trace = JSON.parse(preparation.operationTrace!.json) as { status: string; code: string }[];
      assert.ok(trace.some((entry) => entry.status === "failed" && entry.code.startsWith("preparation_")));
      assert.equal(preparation.clarification, undefined);
      assert.equal(preparation.continuation, undefined);
      assert.equal(preparation.operationResult, undefined, "a rejected preparation has no business receipt");
      assert.equal(preparation.effectHistory, undefined);
      assert.equal(document.units.some((unit) => unit.id.startsWith(`${id}-`)), false);
      validateMemoryDocument(document);
    };
    assertFailed(await h.store.load("user-1"));
    await assert.rejects(h.restart().controller.prepareTurn(turn), TurnPreparationError);
    assertFailed(await h.store.load("user-1"));
  });
}

for (const status of ["needs_clarification", "failed", "denied", "unknown"] as const) {
  test(`controller/store reconciles dependency and atomic closure without blocking an independent sibling (${status})`, async (t) => {
    const h = await harness(t, "plain", "profile"); const id = `closure-${status}`;
    h.decide(dependencyDecision(id, status));
    const prepared = await h.controller.prepareTurn(input(id, "plain", "source"));
    const statuses = (entries: NonNullable<ProtocolDecision["operationOutcomes"]>) => entries.slice(1).map((entry) => entry.status);
    assert.deepEqual(statuses(prepared.decision.operationOutcomes!), [status, status, "prepared", status]);
    assert.equal(prepared.decision.pendingClarifications?.length ?? 0, status === "needs_clarification" ? 3 : 0);
    const before = await h.store.load("user-1");
    const record = before.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    const persisted = JSON.parse(record.decision!.json) as ProtocolDecision;
    assert.deepEqual(statuses(persisted.operationOutcomes!), [status, status, "prepared", status]);
    assert.deepEqual(persisted.stagedPatches?.filter((patch) => patch.op === "add_unit").map((patch) => patch.unit.id), [`${id}-c`]);
    assert.equal(before.units.some((unit) => unit.id.startsWith(`${id}-`)), false);
    assert.equal(record.effectHistory, undefined);
    const first = await h.controller.finishTurn(prepared, complete);
    assert.deepEqual(statuses(first.operationResult!.outcomes!), [status, status, "applied", status]);
    assert.equal(first.operationResult!.fulfillment, status === "unknown" ? "unknown" : "partial");
    const saved = await h.store.load("user-1");
    assert.deepEqual(saved.units.filter((unit) => unit.id.startsWith(`${id}-`)).map((unit) => unit.id), [`${id}-c`]);
    const committed = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    assert.equal(committed.decision, undefined);
    assert.deepEqual(committed.effectHistory!.filter((entry) => entry.objectKind === "unit").map((entry) => entry.objectId), [`${id}-c`]);
    assert.equal(committed.effectHistory!.find((entry) => entry.objectId === `${id}-c`)!.attribution.entryId,
      prepared.decision.operationOutcomes![3]!.entryId);
    const history = structuredClone(committed.effectHistory);
    const duplicate = await h.restart().controller.finishTurn(prepared, complete);
    assert.deepEqual(duplicate.operationResult, first.operationResult);
    const repeated = await h.store.load("user-1");
    assert.deepEqual(repeated.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!.effectHistory, history);
    assert.equal(repeated.units.filter((unit) => unit.id === `${id}-c`).length, 1);
    validateMemoryDocument(repeated);
  });
}

for (const status of ["needs_clarification", "failed", "denied", "unknown"] as const) {
  test(`profile focus preservation retains a terminal or unresolved task support classification (${status})`, async (t) => {
    const h = await harness(t, "plain", "profile"); const id = `task-support-${status}`;
    const decision = dependencyDecision(id, "prepared");
    const support = operationOutcome(`${id}\0${id}`, "task-support", { kind: "task", action: "continue" },
      { purpose: "support", status, reasonCode: `fixture_${status}`, reason: status });
    decision.operationOutcomes!.push(support); h.decide(decision);
    const prepared = await h.controller.prepareTurn(input(id, "plain", "source"));
    assert.equal(prepared.decision.operationOutcomes!.find((entry) => entry.entryId === support.entryId)!.status, status);
    const before = await h.store.load("user-1");
    const preparation = before.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    const persisted = JSON.parse(preparation.decision!.json) as ProtocolDecision;
    assert.equal(persisted.operationOutcomes!.find((entry) => entry.entryId === support.entryId)!.status, status);
    assert.equal(preparation.effectHistory, undefined);
    const receipt = await h.controller.finishTurn(prepared, complete);
    assert.equal(receipt.operationResult!.outcomes!.find((entry) => entry.entryId === support.entryId)!.status, status);
    assert.equal(receipt.operationResult!.fulfillment, "full");
    const saved = await h.store.load("user-1");
    const record = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    assert.equal(record.effectHistory!.filter((entry) => entry.objectKind === "unit").length, 4);
    assert.equal(saved.units.filter((unit) => unit.id.startsWith(`${id}-`)).length, 4);
    assert.equal(record.decision, undefined);
    validateMemoryDocument(saved);
  });
}

for (const failure of ["none", "before", "after"] as const) {
  test(`controller/store commits a complete eligible atomic group with durable acknowledgement (${failure})`, async (t) => {
    const h = await harness(t, "plain", "profile"); const id = `atomic-${failure}`;
    h.decide(dependencyDecision(id, "prepared"));
    const prepared = await h.controller.prepareTurn(input(id, "plain", "source"));
    const before = await h.store.load("user-1");
    assert.equal(before.units.some((unit) => unit.id.startsWith(`${id}-`)), false);
    assert.ok(prepared.decision.operationOutcomes!.slice(1).every((entry) => entry.status === "prepared"));
    if (failure !== "none") {
      const update = h.store.update.bind(h.store); let injected = false;
      t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
        let hit = false;
        const result = await update(entityId, async (doc) => {
          const value = await mutate(doc);
          hit = !injected && doc.sessions[0]?.turns.some((turn) => turn.userMessageId === id && turn.status === "finished") === true;
          if (hit) { injected = true; if (failure === "before") throw new Error("atomic rollback"); }
          return value;
        }, beforeCommit);
        if (hit) throw new Error("acknowledgement lost");
        return result;
      });
    }
    const receipt = await h.controller.finishTurn(prepared, complete);
    const saved = await h.store.load("user-1");
    const committed = failure !== "before";
    assert.equal(receipt.lifecycle?.commitStatus, committed ? "committed" : "failed");
    assert.ok(receipt.operationResult!.outcomes!.slice(1).every((entry) => entry.status === (committed ? "applied" : "failed")));
    assert.equal(saved.units.filter((unit) => unit.id.startsWith(`${id}-`)).length, committed ? 4 : 0);
    const record = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    assert.equal(record.effectHistory?.filter((entry) => entry.objectKind === "unit").length ?? 0, committed ? 4 : 0);
    if (committed) {
      assert.deepEqual((await h.restart().controller.finishTurn(prepared, complete)).operationResult, receipt.operationResult);
      assert.deepEqual((await h.store.load("user-1")).sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!.effectHistory,
        record.effectHistory);
    }
    validateMemoryDocument(saved);
  });
}

for (const failure of [false, true]) {
test(`preparing the consumed answer preserves only its authenticated transfer across supersession (compose failure=${failure})`, async (t) => {
  const h = await harness(t, "plain", "profile"); const id = "answer-supersession";
  const request = input(id, "plain");
  const decision = dependencyDecision(id, "needs_clarification");
  for (const entry of decision.operationOutcomes!) if (entry.originPaths.some((path) => ["a", "b", "peer"].includes(path))) {
    entry.kind = "clarification"; entry.action = "resolve";
  }
  h.decide(decision);
  const prepared = await h.controller.prepareTurn(request);
  const origin = await h.controller.registerClarification(prepared, "answer-supersession", prepared.decision.clarification!.question);
  const context = { ...prepared.context, turnId: "distinct-answer-turn" };
  const observation = makeObservation({ id: "opencode-question-answer-supersession-answer", context,
    content: "Still unclear", metadata: { clarificationOrigin: origin } });
  await h.controller.consumeClarification(prepared, observation);
  await h.controller.finishTurn(prepared, { observations: [], finishReason: "tool" });
  h.decide({});
  const answerInput: TurnInput = { context, userObservation: observation,
    transcript: { messages: [{ messageId: observation.id, role: "user", text: observation.content, sourceIds: [observation.id] }],
      visibleSourceIds: [observation.id] } };
  if (failure) {
    failCompose(t, h.composer);
    await assert.rejects(h.controller.prepareTurn(answerInput), (error: unknown) => {
      assert.ok(error instanceof TurnPreparationError);
      assert.equal(error.diagnostic.phase, "compose");
      return true;
    });
    const saved = await h.store.load("user-1");
    const parent = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    assert.equal(parent.clarification!.transfer!.status, "cancelled");
    assert.ok(parent.clarification!.transfer!.packageHash);
    assert.equal(parent.clarification!.effects, undefined);
    const failed = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === observation.id)!;
    assert.equal(failed.continuation, undefined);
    assert.equal(failed.decision, undefined);
    assert.equal(failed.effectHistory, undefined);
    const receipt = JSON.parse(failed.operationResult!.json);
    assert.equal(receipt.outcomes.find((entry: { originPaths: string[] }) => entry.originPaths.includes("c")).status, "failed");
    assert.equal(receipt.fulfillment, "none");
    assert.equal(saved.units.some((unit) => unit.id === `${id}-c`), false);
    assert.equal(saved.sessions[0]!.turns.find((entry) => entry.userMessageId === observation.id)!.lifecycle!.cause, "preparation_failure");
    await assert.rejects(h.controller.finishTurn(prepared, complete));
    await assert.rejects(h.restart().controller.prepareTurn(answerInput));
    assert.equal((await h.store.load("user-1")).units.some((unit) => unit.id === `${id}-c`), false);
    validateMemoryDocument(saved);
    return;
  }
  const answer = await h.controller.prepareTurn(answerInput);
  const saved = await h.store.load("user-1");
  const parent = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
  assert.equal(parent.clarification!.transfer!.status, "claimed");
  assert.equal(parent.clarification!.transfer!.claimedBy!.userMessageId, observation.id);
  assert.ok(parent.clarification!.effects);
  assert.equal(parent.decision, undefined);
  const parentTurn = saved.sessions[0]!.turns.find((entry) => entry.turnId === id)!;
  assert.equal(parentTurn.lifecycle!.outcome, "superseded");
  assert.equal(parentTurn.lifecycle!.supersededBy, context.turnId);
  assert.ok(answer.stagedPatches.some((patch) => patch.op === "add_unit" && patch.unit.id === `${id}-c`));
  assert.equal(saved.units.some((unit) => unit.id === `${id}-c`), false);
  await assert.rejects(h.controller.finishTurn(prepared, complete));
  validateMemoryDocument(saved);
});
}

for (const terminal of ["cancel", "abort_input", "host_error", "replacement", "session_boundary", "restart", "dispose"] as const) {
  test(`termination revokes a consumed transfer with an executable sibling and rejects late answers (${terminal})`, async (t) => {
    const h = await harness(t, "plain", "profile"); const id = `transfer-${terminal}`;
    const request = input(id, "plain");
    const decision = dependencyDecision(id, "needs_clarification");
    for (const entry of decision.operationOutcomes!) if (entry.originPaths.some((path) => ["a", "b", "peer"].includes(path))) {
      entry.kind = "clarification"; entry.action = "resolve";
    }
    h.decide(decision);
    const prepared = await h.controller.prepareTurn(request);
    const origin = await h.controller.registerClarification(prepared, `question-${terminal}`, prepared.decision.clarification!.question);
    const context = { ...prepared.context, turnId: `answer-${terminal}` };
    const observation = makeObservation({ id: `opencode-question-question-${terminal}-answer`, context, content: "answer", metadata: { clarificationOrigin: origin } });
    const answer: TurnInput = { context, userObservation: observation,
      transcript: { messages: [{ messageId: observation.id, role: "user", text: observation.content, sourceIds: [observation.id] }],
        visibleSourceIds: [observation.id] } };
    await h.controller.consumeClarification(prepared, observation);
    const consumed = await h.store.load("user-1");
    const available = consumed.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    assert.equal(available.clarification!.transfer!.status, "available");
    assert.ok(available.clarification!.effects!.json.includes(`${id}-c`));
    if (terminal === "abort_input") await h.controller.abortInput(request, { outcome: "aborted", cause: "user_cancel" });
    else if (terminal === "replacement") {
      h.decide({}); await h.controller.prepareTurn(input(`${id}-new`, "plain"));
    } else if (terminal === "session_boundary") await h.controller.closeSessionSegment(prepared.context);
    else await (terminal === "restart" ? h.restart().controller : h.controller).abortTurn(prepared,
      terminal === "host_error" ? { outcome: "failed", cause: "host_error" } :
        terminal === "dispose" ? { outcome: "aborted", cause: "dispose" } : { outcome: "aborted", cause: "user_cancel" });
    const saved = await h.store.load("user-1");
    const record = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!;
    assert.equal(record.clarification!.transfer!.status, "cancelled");
    assert.equal(record.clarification!.effects, undefined);
    assert.equal(record.decision, undefined);
    assert.equal(record.continuation, undefined);
    const receipt = JSON.parse(record.operationResult!.json);
    assert.equal(receipt.outcomes.find((entry: { originPaths: string[] }) => entry.originPaths.includes("c")).status,
      terminal === "host_error" ? "failed" : "denied");
    assert.equal(receipt.fulfillment, "none");
    assert.equal(record.effectHistory, undefined);
    assert.equal(saved.units.some((unit) => unit.id.startsWith(`${id}-`)), false);
    const restarted = h.restart();
    const checkpoint = await manifestCheckpoint(h.store);
    if (terminal === "abort_input") await h.controller.abortInput(request, { outcome: "aborted", cause: "user_cancel" });
    else if (terminal === "replacement") await h.controller.prepareTurn(input(`${id}-new`, "plain"));
    else if (terminal === "session_boundary") await h.controller.closeSessionSegment(prepared.context);
    else await (terminal === "restart" ? h.restart().controller : h.controller).abortTurn(prepared,
      terminal === "host_error" ? { outcome: "failed", cause: "host_error" } :
        terminal === "dispose" ? { outcome: "aborted", cause: "dispose" } : { outcome: "aborted", cause: "user_cancel" });
    assert.deepEqual(await h.store.load("user-1"), saved,
      "replaying parent termination after available-transfer cleanup must be a persistent no-op");
    assert.deepEqual(await manifestCheckpoint(h.store), checkpoint,
      "replaying parent termination must not republish an identical manifest");
    await assert.rejects(restarted.controller.finishTurn(prepared, complete));
    await assert.rejects(restarted.controller.prepareTurn(answer));
    const rejected = await h.store.load("user-1");
    assert.equal(rejected.units.some((unit) => unit.id.startsWith(`${id}-`)), false);
    assert.equal(rejected.sessions[0]!.preparations!.find((entry) => entry.userMessageId === id)!.clarification!.transfer!.status, "cancelled");
    validateMemoryDocument(rejected);
  });
}

for (const [outcome, cause] of [
  ["failed", "host_error"], ["aborted", "user_cancel"], ["superseded", "new_turn"],
  ["aborted", "session_switch"], ["aborted", "dispose"], ["unknown", "unknown"],
] as const) test(`unified lifecycle blocks late commit and clears effects (${outcome}/${cause})`, async (t) => {
  const h = await harness(t);
  h.decide(linkedDecision());
  const original = input(`terminal-${cause}`);
  const prepared = await h.controller.prepareTurn(original);
  await h.controller.abortTurn(prepared, { outcome, cause, ...(cause === "new_turn" ? { supersededBy: "next" } : {}) });
  await h.controller.abortTurn(prepared, new Error("late generic abort"));
  const saved = await h.store.load("user-1");
  const turn = saved.sessions[0]!.turns[0]!;
  assert.equal(turn.lifecycle?.outcome, outcome);
  assert.equal(turn.lifecycle?.cause, cause);
  assert.equal(turn.lifecycle?.commitStatus, "not_started");
  if (cause === "new_turn") assert.equal(turn.lifecycle?.supersededBy, "next");
  assert.equal(turn.recovery, undefined);
  assert.equal(saved.sessions[0]!.preparations![0]!.routingEffects, undefined);
  assert.equal(saved.sessions[0]!.preparations![0]!.decision, undefined);
  assert.equal(saved.narrative.tasks.some((entry) => entry.id === "linked"), false);
  assert.equal(saved.narrative.taskRelations.length, 0);
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.sourceIds.includes(original.userObservation.id)));
  await assert.rejects(h.restart().controller.finishTurn(prepared, complete), /Aborted/);
  validateMemoryDocument(saved);
});

test("tool continuation stays provisional and committed lifecycle survives duplicate finish and late cancellation", async (t) => {
  const h = await harness(t);
  h.decide(linkedDecision());
  const prepared = await h.controller.prepareTurn(input("lifecycle-success"));
  await h.controller.finishTurn(prepared, { observations: [], finishReason: "tool" });
  const provisional = await h.store.load("user-1");
  assert.equal(provisional.sessions[0]!.turns[0]!.lifecycle?.outcome, "unknown");
  assert.equal(provisional.sessions[0]!.preparations![0]!.hostCompletedAt, undefined);
  assert.equal(provisional.narrative.tasks.some((entry) => entry.id === "linked"), false);
  const first = await h.controller.finishTurn(prepared, complete);
  assert.equal(first.lifecycle?.outcome, "completed");
  assert.equal(first.lifecycle?.commitStatus, "committed");
  await h.controller.abortTurn(prepared, { outcome: "aborted", cause: "user_cancel" });
  assert.deepEqual((await h.controller.finishTurn(prepared, complete)).lifecycle, first.lifecycle);
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.tasks.filter((entry) => entry.id === "linked").length, 1);
  assert.equal(saved.narrative.taskRelations.length, 1);
  const legacy = structuredClone(saved);
  delete legacy.sessions[0]!.turns[0]!.lifecycle;
  validateMemoryDocument(legacy);
  for (const field of ["outcome", "cause", "commitStatus", "observedAt"] as const) {
    const invalid = structuredClone(saved);
    Object.assign(invalid.sessions[0]!.turns[0]!.lifecycle!, { [field]: "invalid" });
    assert.throws(() => validateMemoryDocument(invalid), DocumentValidationError);
  }
});

for (const explicit of [false, true]) test(`signal cancellation during cognition preserves evidence (${explicit ? "user" : "unknown"})`, async (t) => {
  const h = await harness(t);
  const abort = new AbortController();
  const original = input("signal-interruption", "plain", "source");
  let enter!: () => void; let release!: () => void;
  const entered = new Promise<void>((resolve) => { enter = resolve; });
  const blocked = new Promise<void>((resolve) => { release = resolve; });
  t.mock.method(h.protocol, "understand", async () => {
    enter(); await blocked; return { kind: "current_signal" as const, decision: linkedDecision() };
  });
  const rejected = assert.rejects(h.controller.prepareTurn({ ...original, signal: abort.signal }), TurnPreparationError);
  await entered;
  abort.abort(explicit ? { outcome: "aborted", cause: "user_cancel" } : undefined);
  release(); await rejected;
  // A second explicit recording also waits for the signal listener's durable transaction.
  await h.controller.abortInput(original, abort.signal.reason);
  const saved = await h.store.load("user-1");
  assert.equal(saved.sessions[0]!.turns[0]!.lifecycle?.cause, explicit ? "user_cancel" : "unknown");
  assert.equal(saved.sessions[0]!.turns[0]!.lifecycle?.outcome, "aborted");
  assert.equal(saved.narrative.tasks.some((entry) => entry.id === "linked"), false);
});

for (const tamper of ["none", "long_request", "scope", "actor", "protocol", "target", "source", "source_content", "newer_request"] as const) test(`durable clarification binding rejects changed origin (${tamper})`, async (t) => {
  const h = await harness(t);
  const original = input("clarify-draft");
  const owner = operationOutcome(`${original.userObservation.id}\0${original.context.turnId}`, "candidateDecision",
    { kind: "role", action: "confirm" }, { status: "needs_clarification", reason: "Which report draft?" });
  h.decide({ candidateDecision: { action: "confirm", status: "needs_clarification", reason: "Which report draft?" },
    operationOutcomes: [owner], pendingClarifications: [{ entryId: owner.entryId, kind: "target", question: owner.reason,
      target: { action: "confirm" } }] });
  if (tamper === "long_request") {
    original.userObservation.content = "The report draft must distinguish samples from production. ".repeat(100);
    original.transcript.messages[0]!.text = original.userObservation.content;
  }
  const prepared = await h.controller.prepareTurn(original);
  const origin = await h.controller.registerClarification(prepared, "question-draft", "Which report draft?");
  const context = { ...prepared.context, turnId: "opencode-question-question-draft-answer", purpose: "review" as const };
  const answer = makeObservation({ id: context.turnId, context, content: "The first report draft; do not adopt a different rule.",
    metadata: { clarificationOrigin: origin } });
  await h.controller.consumeClarification(prepared, answer);
  await h.controller.abortTurn(prepared, "continued by answer");
  if (tamper === "scope") origin.context.application = "life";
  if (tamper === "actor") context.actorId = "another-actor";
  if (tamper === "protocol") context.narrativeProtocolVersion = "another-version";
  if (tamper === "target") origin.target = { action: "reject" };
  if (tamper === "source") await h.engine.update("user-1", (doc) => {
    doc.units = doc.units.filter((unit) => !unit.sourceIds.includes(original.userObservation.id));
  });
  if (tamper === "source_content") await h.engine.update("user-1", (doc) => {
    const source = doc.units.find((unit) => unit.sourceIds.includes(original.userObservation.id))!;
    source.content = "another original request";
    source.contentHash = hashContent(source.content);
  });
  if (tamper === "newer_request") {
    h.decide({});
    await h.controller.prepareTurn(input("new-unrelated-request"));
  }
  h.decide({ candidateDecision: { action: "confirm", status: "needs_clarification", reason: "Still ambiguous" } });
  const resumed = h.restart();
  const continuation = { context, userObservation: answer, transcript: { messages: [], visibleSourceIds: [] } };
  if (tamper === "none" || tamper === "long_request") {
    const continued = await resumed.controller.prepareTurn(continuation);
    assert.equal(continued.purpose, "candidate_decision");
  } else await assert.rejects(resumed.controller.prepareTurn(continuation), TurnPreparationError);
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.candidateDecisions?.length ?? 0, 0);
});

test("restart cannot drop the required source relation and publish an orphan Task", async (t) => {
  const h = await harness(t);
  h.decide({ ...linkedDecision(), linkedTask: { action: "create", sourceTaskIds: ["missing-source"], confidence: 1 } });
  const turn = input("unresolved-after-restart");
  await h.controller.prepareTurn(turn);
  const recovered = h.restart();
  const prepared = await recovered.controller.prepareTurn(turn);
  await assert.rejects(recovered.controller.finishTurn(prepared, complete), /Required Task relation remains unresolved/u);
  const document = await recovered.store.load("user-1");
  assert.deepEqual(document.narrative.tasks.map((task) => task.id), ["source"]);
  assert.equal(document.narrative.taskRelations.length, 0);
});

test("temporary Task is available to invocation projection but only its own Session can inspect its pending identity", async (t) => {
  const h = await harness(t);
  h.decide(linkedDecision());
  const turn = input("temporary-linked");
  const prepared = await h.controller.prepareTurn(turn);
  const projection = await h.controller.prepareInvocation({ context: {
    sessionId: turn.context.sessionId, turnId: turn.context.turnId, invocationId: "tool-loop",
    actorId: "primary", actorKind: "primary", purpose: "chat", epochId: prepared.epochId, visibilityKey: "test",
  }, hostMessageIds: [turn.userObservation.id] });
  assert.equal(projection?.context.taskId, "linked");
  assert.ok(projection?.visibleTurnIds.includes(turn.context.turnId));
  const document = await h.store.load("user-1");
  const before = structuredClone(document);
  const access = { entityId: "user-1", spaceId: "plain", application: "coding" as const, sessionId: "session-1", now };
  assert.equal((await readMemoryArchive(document, { view: "task", taskId: "linked" }, access)).status, "not_committed");
  assert.equal((await readMemoryArchive(document, { view: "task", taskId: "linked" }, { ...access, sessionId: "foreign" })).status, "not_found");
  const listed = await readMemoryArchive(document, { view: "tasks" }, access);
  assert.equal(JSON.stringify(listed).includes('"id":"linked"'), false);
  assert.deepEqual(document, before, "viewing must not mutate preparation or committed state");
  await h.controller.recordObservation(prepared, makeObservation({ id: "tool-fact", kind: "tool_result", role: "tool", content: "actual tool result", context: turn.context }));
  await h.controller.abortTurn(prepared, "host failed");
  const aborted = await h.store.load("user-1");
  assert.equal(aborted.narrative.tasks.length, 1);
  assert.equal(aborted.narrative.taskRelations.length, 0);
  assert.ok(aborted.units.some((unit) => unit.content === "actual tool result"));
  assert.equal(aborted.units.find((unit) => unit.content === "actual tool result")?.taskId, undefined);
  assert.equal(aborted.sessions[0]?.preparations?.[0]?.routingEffects, undefined);
});

for (const change of ["relation_revoked", "target_segment_changed", "source_private", "unrelated_update", "untouched_target_summary"] as const) {
  test(`routing commit rechecks local dependencies without overwriting concurrent state: ${change}`, async (t) => {
    const h = await harness(t);
    h.decide(linkedDecision());
    await h.controller.finishTurn(await h.controller.prepareTurn(input("create-dependency")), complete);
    await h.engine.update("user-1", (doc) => { doc.narrative.events.push(event("source-next")); });
    h.decide({ linkedTask: { action: "synchronize", sourceTaskIds: [], confidence: 1 } });
    const prepared = await h.controller.prepareTurn(input("sync-dependency", "plain", "linked"));
    const cursor = structuredClone((await h.store.load("user-1")).narrative.taskRelations[0]!.readCursor);
    await h.engine.update("user-1", (doc) => {
      if (change === "relation_revoked") doc.narrative.taskRelations[0]!.status = "revoked";
      if (change === "target_segment_changed") doc.narrative.segments.find((segment) => segment.id === prepared.segmentId)!.updatedAt = now + 1;
      if (change === "untouched_target_summary") doc.narrative.tasks.find((task) => task.id === "linked")!.summary = "concurrent target change";
      if (change === "source_private") { const source = doc.narrative.tasks.find((task) => task.id === "source")!;
        source.visibility = "session"; source.ownerSessionId = "foreign-session"; }
      doc.units.push(makeUnit({ id: "concurrent-unrelated", content: "preserve concurrent update" }));
    });
    const allowed = change === "unrelated_update" || change === "untouched_target_summary";
    if (allowed) await h.controller.finishTurn(prepared, complete);
    else await assert.rejects(h.controller.finishTurn(prepared, complete), /changed|accessible/u);
    const saved = await h.store.load("user-1");
    assert.ok(saved.units.some((unit) => unit.id === "concurrent-unrelated"));
    assert.equal(saved.narrative.events.some((event) => event.relationOrigin?.eventId === "source-next"), allowed);
    if (!allowed) {
      assert.deepEqual(saved.narrative.taskRelations[0]!.readCursor, cursor);
      const trace = JSON.parse(saved.sessions[0]!.preparations!.at(-1)!.operationTrace!.json);
      assert.equal(trace.at(-1).stage, "routing");
      assert.equal(trace.at(-1).code, "routing_persistence_failed");
    }
    if (change === "target_segment_changed") assert.equal(saved.narrative.segments.find((segment) => segment.id === prepared.segmentId)?.updatedAt, now + 1);
    if (change === "untouched_target_summary") assert.equal(saved.narrative.tasks.find((task) => task.id === "linked")?.summary, "concurrent target change");
  });
}

test("aborting synchronization leaves both target history and source cursor unchanged", async (t) => {
  const h = await harness(t);
  h.decide(linkedDecision());
  await h.controller.finishTurn(await h.controller.prepareTurn(input("create-for-abort")), complete);
  await h.engine.update("user-1", (doc) => { doc.narrative.events.push(event("source-unread")); });
  const before = (await h.store.load("user-1")).narrative;
  h.decide({ linkedTask: { action: "synchronize", sourceTaskIds: [], confidence: 1 } });
  const prepared = await h.controller.prepareTurn(input("sync-then-abort", "plain", "linked"));
  assert.ok(prepared.frames.some((frame) => frame.content.includes("source-unread")));
  await h.controller.abortTurn(prepared, "host cancelled");
  const after = (await h.store.load("user-1")).narrative;
  assert.deepEqual(after.taskRelations, before.taskRelations);
  assert.deepEqual(after.events, before.events);
  assert.deepEqual(after.tasks, before.tasks);
});

test("pending routing validator rejects foreign ownership, malformed targets and unsupported effects", async (t) => {
  const h = await harness(t);
  h.decide(linkedDecision());
  await h.controller.prepareTurn(input("validate-routing"));
  const saved = await h.store.load("user-1");
  for (const change of ["session", "turn", "space", "op", "baseline", "task", "binding"] as const) {
    const document = structuredClone(saved);
    const preparation = document.sessions[0]!.preparations![0]!;
    const pending = JSON.parse(preparation.routingEffects!.json);
    if (change === "session") pending.context.sessionId = "foreign";
    if (change === "turn") pending.context.turnId = "foreign";
    if (change === "space") pending.patches[0].spaceId = "ddp";
    if (change === "op") pending.patches[0] = { op: "delete_unit", unitId: "source-raw" };
    if (change === "baseline") pending.before = [];
    if (change === "task") pending.patches.find((patch: { op: string }) => patch.op === "upsert_task").task.constraints = 42;
    if (change === "binding") pending.bindings.push({ unitId: "source-raw", before: { scope: "task", scopeId: "source", taskId: "source" },
      after: { scope: "task", scopeId: "linked", taskId: "linked", content: "unsupported Raw content" } });
    preparation.routingEffects = encodeRecovery(pending);
    assert.throws(() => validateMemoryDocument(document, "user-1"), /must be/u, change);
  }
});

for (const space of ["plain", "ddp"]) {
  test(`restart recovers pending routing without publishing or duplicating Task, relation or cognition (${space})`, async (t) => {
    const h = await harness(t, space);
    h.decide(linkedDecision());
    failCompose(t, h.composer);
    const turn = input("create-linked", space);
    await assert.rejects(h.controller.prepareTurn(turn), TurnPreparationError);
    const before = await h.engine.open(turn.context);
    const state = getNarrativeState(before, space);
    assert.equal(state.tasks.length, 1);
    assert.equal(state.taskRelations.length, 0);
    const pending = JSON.parse(before.sessions[0]!.preparations![0]!.routingEffects!.json);
    const relationId = pending.patches.find((patch: { op: string }) => patch.op === "upsert_task_relation").relation.id;
    const recovered = h.restart();
    const prepared = await recovered.controller.prepareTurn({ ...turn, context: { ...turn.context, now: now + 500 } });
    assert.equal(h.calls(), 1);
    assert.equal(h.baseline(), undefined);
    const after = await recovered.engine.open(turn.context);
    assert.deepEqual(getNarrativeState(after, space), state);
    assert.equal(after.units.length, before.units.length);
    assert.equal(prepared.decision.linkedTaskRelations?.[0]?.id, relationId);
    await recovered.controller.finishTurn(prepared, complete);
    const finished = await recovered.engine.open(turn.context);
    assert.equal(getNarrativeState(finished, space).tasks.length, 2);
    assert.equal(getNarrativeState(finished, space).taskRelations[0]?.id, relationId);
    assert.equal(finished.sessions[0]?.turns[0]?.status, "finished");
    assert.equal(finished.sessions[0]?.preparations?.[0]?.routing, undefined);
    assert.equal(getNarrativeState(finished, space).taskRelations[0]?.permissions.appendToSource, false);
  });

  test(`retry synchronization preserves the prepared read range without advancing its cursor early (${space})`, async (t) => {
    const h = await harness(t, space);
    h.decide(linkedDecision());
    const created = await h.controller.prepareTurn(input("create", space));
    await h.controller.finishTurn(created, complete);
    await h.engine.update("user-1", (doc) => { getNarrativeState(doc, space).events.push(event("source-second")); });
    h.decide({ linkedTask: { action: "synchronize", sourceTaskIds: [], confidence: 1 } });
    failCompose(t, h.composer);
    const sync = input("sync", space, "linked");
    await assert.rejects(h.controller.prepareTurn(sync), TurnPreparationError);
    const before = await h.engine.open(sync.context);
    const state = getNarrativeState(before, space);
    assert.equal(state.events.some((e) => e.relationOrigin?.eventId === "source-second"), false);
    const cursor = structuredClone(state.taskRelations[0]!.readCursor);
    await h.engine.update("user-1", (doc) => { getNarrativeState(doc, space).events.push(event("source-third")); });
    const recovered = h.restart();
    const prepared = await recovered.controller.prepareTurn(sync);
    assert.equal(h.calls(), 2);
    const after = getNarrativeState(await recovered.engine.open(sync.context), space);
    assert.deepEqual(after.taskRelations[0]!.readCursor, cursor);
    assert.equal(after.events.some((e) => e.relationOrigin?.eventId === "source-third"), false);
    assert.equal(prepared.frames.some((frame) => frame.content.includes("source-third")), false);
    assert.deepEqual(after.tasks.find((entry) => entry.id === "source"), state.tasks.find((entry) => entry.id === "source"));
    assert.deepEqual(after.events.filter((e) => e.taskId === "linked"), state.events.filter((e) => e.taskId === "linked"));
    await recovered.controller.finishTurn(prepared, complete);
    const finished = getNarrativeState(await recovered.engine.open(sync.context), space);
    assert.equal(finished.taskRelations[0]?.readCursor.eventId, "source-second");
    assert.equal(finished.events.filter((e) => e.relationOrigin?.eventId === "source-second").length, 1);
    assert.equal(finished.events.some((e) => e.relationOrigin?.eventId === "source-third"), false);
  });

  test(`prepared restart preserves staged effects and duplicate finish cannot append new Raw (${space})`, async (t) => {
    const h = await harness(t, space);
    h.decide({ stagedPatches: [{ op: "add_unit", unit: makeUnit({ id: "inferred", content: "pending inference" }) }] });
    const turn = input("prepared", space, "source");
    const first = await h.controller.prepareTurn(turn);
    assert.equal((await h.engine.open(turn.context)).units.some((u) => u.id === "inferred"), false);
    const recovered = h.restart();
    const restored = await recovered.controller.prepareTurn(turn);
    assert.deepEqual(restored.stagedPatches, first.stagedPatches);
    assert.equal(restored.epochFrameKey, first.epochFrameKey);
    assert.equal(h.calls(), 1);
    await recovered.controller.finishTurn(restored, complete);
    const before = await recovered.engine.open(turn.context);
    assert.equal(before.units.filter((u) => u.id === "inferred").length, 1);
    const duplicate = await recovered.controller.finishTurn(restored, { observations: [makeObservation({ id: "late-output", role: "assistant", context: turn.context })], finishReason: "complete" });
    assert.deepEqual(duplicate.committedUnitIds, [], "duplicate completion must not report input Raw as newly committed output");
    const after = await recovered.engine.open(turn.context);
    assert.deepEqual(after.units, before.units);
    assert.equal(after.sessions[0]?.turns[0]?.recovery, undefined);
    assert.equal(after.sessions[0]?.preparations?.[0]?.decision, undefined);
  });
}

test("correction waits for host success even after compose failure and process restart", async (t) => {
  const h = await harness(t);
  await h.engine.update("user-1", (doc) => { doc.units.push(makeUnit({ id: "old-fact", content: "old fact" })); });
  h.decide({ commands: [{ op: "correct", unitId: "old-fact", content: "corrected fact" }] });
  failCompose(t, h.composer);
  const turn = input("correction", "plain", "source");
  await assert.rejects(h.controller.prepareTurn(turn), TurnPreparationError);
  const before = await h.engine.open(turn.context);
  assert.equal(before.sessions[0]?.turns[0]?.lifecycle?.cause, "preparation_failure");
  assert.equal(before.sessions[0]?.turns[0]?.lifecycle?.outcome, "failed");
  assert.notEqual(before.sessions[0]?.preparations?.[0]?.immediateApplied, true);
  assert.equal(before.units.find((unit) => unit.id === "old-fact")?.status, "active");
  const recovered = h.restart();
  const prepared = await recovered.controller.prepareTurn(turn);
  assert.deepEqual((await h.engine.open(turn.context)).units, before.units);
  assert.equal(h.calls(), 1);
  await recovered.controller.finishTurn(prepared, complete);
  await recovered.controller.finishTurn(prepared, complete);
  const finished = await recovered.engine.open(turn.context);
  assert.equal(finished.units.find((unit) => unit.id === "old-fact")?.status, "stale");
  assert.equal(finished.units.filter((unit) => unit.content === "corrected fact").length, 1);
});

test("aborted turns cannot be revived by late completion or prepare replay", async (t) => {
  const h = await harness(t);
  h.decide({ stagedPatches: [{ op: "add_unit", unit: makeUnit({ id: "discarded" }) }] });
  const turn = input("aborted", "plain", "source");
  const prepared = await h.controller.prepareTurn(turn);
  await h.controller.abortTurn(prepared, new Error("host failed"));
  await assert.rejects(h.restart().controller.finishTurn(prepared, { observations: [makeObservation({ id: "late", context: turn.context })], finishReason: "complete" }), /Aborted/u);
  const doc = await h.engine.open(turn.context);
  assert.equal(doc.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(doc.units.some((u) => u.id === "discarded" || u.sourceIds.includes("late")), false);
  assert.equal(doc.sessions[0]?.preparations?.[0]?.decision, undefined);
  await assert.rejects(h.restart().controller.prepareTurn(turn), TurnPreparationError);
});

test("reused message identity rejects changed content in memory and after restart", async (t) => {
  const h = await harness(t);
  const turn = input("same-id", "plain", "source");
  await h.controller.prepareTurn(turn);
  const altered = { ...turn, userObservation: { ...turn.userObservation, content: "other content" } };
  await assert.rejects(h.controller.prepareTurn(altered), TurnPreparationError);
  await assert.rejects(h.restart().controller.prepareTurn(altered), TurnPreparationError);
  assert.equal(h.calls(), 1);
});

test("equal timestamps do not permit old preparation or late finish to replace newer focus", async (t) => {
  const h = await harness(t);
  h.decide({ stagedPatches: [{ op: "add_unit", unit: makeUnit({ id: "old-pending" }) }] });
  const old = input("older", "plain", "source");
  const prepared = await h.controller.prepareTurn(old);
  h.decide(linkedDecision());
  const newer = await h.controller.prepareTurn(input("newer"));
  const before = await h.engine.open(old.context);
  assert.equal(before.sessions[0]?.turns.find((entry) => entry.turnId === "older")?.lifecycle?.outcome, "superseded");
  assert.equal(before.sessions[0]?.turns.find((entry) => entry.turnId === "older")?.lifecycle?.supersededBy, "newer");
  await assert.rejects(h.restart().controller.prepareTurn(old), TurnPreparationError);
  await assert.rejects(h.controller.finishTurn(prepared, complete), /superseded/u);
  const after = await h.engine.open(old.context);
  assert.deepEqual(after.sessions[0]?.focus, before.sessions[0]?.focus);
  assert.notEqual(after.sessions[0]?.focus.currentThreadId, newer.taskId);
  assert.equal(after.units.some((u) => u.id === "old-pending"), false);
  await h.controller.finishTurn(newer, complete);
  assert.equal((await h.engine.open(old.context)).sessions[0]?.focus.currentThreadId, newer.taskId);
});

test("late successful cognition cannot commit after a newer input", async (t) => {
  const h = await harness(t);
  const understand = h.protocol;
  // Block only the first current signal, then let the second input complete.
  let release!: () => void;
  let entered!: () => void;
  const blocked = new Promise<void>((r) => { release = r; });
  const ready = new Promise<void>((r) => { entered = r; });
  const original = understand.understand.bind(understand);
  t.mock.method(understand, "understand", async (request: Parameters<MemoryProtocol["understand"]>[0]) => {
    if (request.kind === "current_signal" && request.observation.id === "blocked") { entered(); await blocked; }
    return original(request);
  });
  const pending = h.controller.prepareTurn(input("blocked", "plain", "source"));
  const rejected = assert.rejects(pending, TurnPreparationError);
  await ready;
  await h.controller.prepareTurn(input("new-input", "plain", "source"));
  release();
  await rejected;
  assert.equal((await h.engine.open(makeContext())).sessions[0]?.preparationHead?.userMessageId, "new-input");
});

for (const mode of ["profile", "review"] as const) {
  test(`restart recovers failed prepare and saved finish state (${mode})`, async (t) => {
    const h = await harness(t, "plain", mode === "profile" ? "profile" : "narrative");
    h.decide(mode === "review" ? { review: { intent: "historical_task_review", taskReference: "source", includeEvidence: false, confidence: 1 } } : { stagedPatches: [{ op: "add_unit", unit: makeUnit({ id: "profile-inferred" }) }] });
    failCompose(t, h.composer);
    const turn = input(`mode-${mode}`);
    await assert.rejects(h.controller.prepareTurn(turn), TurnPreparationError);
    const recovered = h.restart();
    const prepared = await recovered.controller.prepareTurn(turn);
    const restored = await h.restart().controller.prepareTurn(turn);
    assert.equal(restored.purpose, prepared.purpose);
    assert.deepEqual(restored.stagedPatches, prepared.stagedPatches);
    // Each controller owns its own ephemeral execution signal after restart.
    await recovered.controller.finishTurn(prepared, complete);
    assert.equal(h.calls(), 1);
    if (mode === "profile") assert.ok((await recovered.engine.open(turn.context)).units.some((u) => u.id === "profile-inferred"));
  });
}

for (const committed of [false, true]) {
  test(`route transaction failure ${committed ? "after" : "before"} acknowledgement remains recoverable`, async (t) => {
    const h = await harness(t);
    h.decide(linkedDecision());
    const update = h.store.update.bind(h.store);
    let injected = false;
    t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>) => {
      let hit = false;
      const result = await update(entityId, async (doc) => {
        const before = doc.sessions[0]?.preparations?.[0]?.routing;
        const value = await mutate(doc);
        hit = !injected && before === undefined && doc.sessions[0]?.preparations?.[0]?.routing !== undefined;
        if (hit) { injected = true; if (!committed) throw new Error("transaction failed before save"); }
        return value;
      });
      if (hit) throw new Error("transaction saved but acknowledgement lost");
      return result;
    });
    const turn = input("uncertain");
    await assert.rejects(h.controller.prepareTurn(turn), TurnPreparationError);
    const before = await h.engine.open(turn.context);
    assert.equal(before.narrative.taskRelations.length, 0);
    assert.equal(before.sessions[0]?.preparations?.[0]?.routing !== undefined, committed);
    const recovered = h.restart();
    const prepared = await recovered.controller.prepareTurn(turn);
    assert.equal((await recovered.engine.open(turn.context)).narrative.taskRelations.length, 0);
    await recovered.controller.finishTurn(prepared, complete);
    assert.equal((await recovered.engine.open(turn.context)).narrative.taskRelations.length, 1);
    assert.equal(h.calls(), 1);
  });
}

for (const reason of ["revoked", "forgotten"]) {
  test(`saved source disclosure fails closed when ${reason}`, async (t) => {
    const h = await harness(t);
    h.decide(linkedDecision());
    const created = await h.controller.prepareTurn(input("create-read"));
    await h.controller.finishTurn(created, complete);
    h.decide({ linkedTask: { action: "read", sourceTaskIds: [], confidence: 1 } });
    const turn = input("read", "plain", "linked");
    await h.controller.prepareTurn(turn);
    await h.engine.update("user-1", (doc) => {
      if (reason === "revoked") doc.narrative.taskRelations[0]!.status = "revoked";
      else doc.units.find((u) => u.id === "source-raw")!.status = "deleted";
    });
    await assert.rejects(h.restart().controller.prepareTurn(turn), TurnPreparationError);
  });
}

test("checkpoint validator rejects corrupt, foreign, malformed and Raw-expanded recovery", async (t) => {
  const h = await harness(t);
  const turn = input("validation", "plain", "source");
  await h.controller.prepareTurn(turn);
  const original = await h.engine.open(turn.context);
  for (const payload of [
    { json: "{}", hash: "wrong" },
    encodeRecovery({ patches: [{ op: "add_unit", unit: makeUnit({ entityId: "another-owner" }) }] }),
    encodeRecovery({ patches: [{ op: "upsert_event", spaceId: "ddp", event: event("bad") }] }),
    encodeRecovery({ patches: [{ op: "set_focus", sessionId: "another-session", focus: {} }] }),
    encodeRecovery({ patches: [{ op: "add_unit", unit: makeUnit({ level: "raw" }) }] }),
    encodeRecovery({ stagedPatches: [{ op: "unknown" }] }),
    encodeRecovery({ stagedPatches: [{ op: "upsert_event" }] }),
    encodeRecovery({ commands: [{ op: "unknown" }] }),
    encodeRecovery({ protocolPreconditions: [{ collection: "units", id: "source-raw", hash: "bad" }] }),
    encodeRecovery({ protocolPreconditions: [{ collection: "unknown", id: "source-raw", hash: "a".repeat(64) }] }),
    encodeRecovery({ protocolPreconditions: [{ collection: "units", id: "source-raw", hash: "a".repeat(64),
      patches: [{ op: "upsert_event", spaceId: "ddp", event: event("hidden-cross-space-write") }] }] }),
  ]) {
    const doc = structuredClone(original);
    doc.sessions[0]!.preparations![0]!.decision = payload;
    assert.throws(() => validateMemoryDocument(doc, "user-1"), DocumentValidationError);
  }
});

test("legacy prepared without pending effects is rejected; finished legacy remains readable", async (t) => {
  const h = await harness(t);
  const turn = input("legacy", "plain", "source");
  await h.controller.prepareTurn(turn);
  await h.engine.update("user-1", (doc) => {
    delete doc.sessions[0]!.turns[0]!.recovery;
    delete doc.sessions[0]!.turns[0]!.lifecycle;
    delete doc.sessions[0]!.preparations;
    delete doc.sessions[0]!.preparationHead;
  });
  await assert.rejects(h.restart().controller.prepareTurn(turn), TurnPreparationError);
  await h.engine.update("user-1", (doc) => {
    doc.sessions[0]!.turns[0]!.status = "finished";
    delete doc.sessions[0]!.turns[0]!.lifecycle;
  });
  assert.equal((await h.restart().engine.open(turn.context)).sessions[0]?.turns[0]?.status, "finished");
});

for (const space of ["plain", "ddp"]) {
  test(`restart restores finish-gated Event and Probe exactly once (${space})`, async (t) => {
    const h = await harness(t, space);
    await h.engine.update("user-1", (doc) => {
      const s = doc.narrativeSpaces.find((entry) => entry.id === space)!;
      s.state.assessments.push({
        id: "pending-assessment", kind: "ambiguity", status: "active", subject: "current_signal",
        spaceId: space, protocolId: s.protocolId, protocolVersion: s.protocolVersion,
        comparedStateVersion: s.state.version, turnId: "probe-turn", taskId: "source",
        currentRefs: [createRawNarrativeRef(doc, "source-raw")], relatedRefs: [], witnesses: [],
        sourceIds: ["source-raw"], confidence: 1, dedupeKey: "pending-assessment-key", createdAt: now,
      });
    });
    h.decide({
      stagedPatches: [{ op: "upsert_event", spaceId: space, event: event("finish-event") }],
      pendingProbeProposals: [{
        id: "finish-probe", kind: "narrative_ambiguity", delivery: "after_response",
        assessmentId: "pending-assessment", question: "Which scope applies?", reason: "Unclear scope",
        sourceIds: ["source-raw"], confidence: 1, dedupeKey: "probe:pending-assessment-key",
      }],
    });
    const turn = input("probe-turn", space, "source");
    const prepared = await h.controller.prepareTurn(turn);
    const before = getNarrativeState(await h.engine.open(turn.context), space);
    assert.equal(before.probes.length, 0);
    assert.equal(before.events.some((entry) => entry.id === "finish-event"), false);
    const recovered = h.restart();
    const restored = await recovered.controller.prepareTurn(turn);
    assert.deepEqual(restored.decision.pendingProbeProposals, prepared.decision.pendingProbeProposals);
    await recovered.controller.finishTurn(restored, complete);
    await h.restart().controller.finishTurn(restored, complete);
    const after = getNarrativeState(await recovered.engine.open(turn.context), space);
    assert.equal(after.events.filter((entry) => entry.id === "finish-event").length, 1);
    assert.equal(after.probes.length, 1);
    assert.equal(after.probes[0]?.deliveredTurnId, turn.context.turnId);
    assert.equal(h.calls(), 1);
  });

  test(`restart restores after-current focus only at finish (${space})`, async (t) => {
    const h = await harness(t, space);
    h.decide({ stagedPatches: [{ op: "set_focus", sessionId: "session-1", focus: { currentThreadId: "source", mainThreadId: "source", currentRole: "mainline" } }] });
    const first = await h.controller.prepareTurn(input("open-source", space, "source"));
    await h.controller.finishTurn(first, complete);
    h.decide({
      transition: { kind: "switch", toTaskId: "linked", cut: "after_current" },
      stagedPatches: linkedDecision().stagedPatches,
    });
    const turn = input("defer-focus", space, "source");
    const prepared = await h.controller.prepareTurn(turn);
    assert.equal(prepared.taskId, "source");
    assert.equal((await h.engine.open(turn.context)).sessions[0]?.focus.currentThreadId, "source");
    const recovered = h.restart();
    const restored = await recovered.controller.prepareTurn(turn);
    assert.deepEqual(restored.deferredRoutingPatches, prepared.deferredRoutingPatches);
    await recovered.controller.finishTurn(restored, complete);
    await recovered.controller.awaitConsolidation(restored.segmentId!);
    const before = await recovered.engine.open(turn.context);
    assert.equal(before.sessions[0]?.focus.currentThreadId, "linked");
    await h.restart().controller.finishTurn(restored, complete);
    const after = await recovered.engine.open(turn.context);
    assert.deepEqual(after.sessions[0]?.focus, before.sessions[0]?.focus);
    assert.deepEqual(getNarrativeState(after, space).segments, getNarrativeState(before, space).segments);
  });
}

test("routing replay does not repeat completed background consolidation", async (t) => {
  const h = await harness(t);
  const understand = h.protocol.understand.bind(h.protocol);
  t.mock.method(h.protocol, "understand", async (request: Parameters<MemoryProtocol["understand"]>[0]) => {
    if (request.kind !== "closed_segment") return understand(request);
    await understand(request);
    return { kind: "closed_segment" as const, result: { patches: [{
      op: "upsert_segment" as const, spaceId: "plain",
      segment: { ...request.segment, status: "consolidated" as const, updatedAt: now },
    }] } };
  });
  const first = await h.controller.prepareTurn(input("open-source", "plain", "source"));
  await h.controller.finishTurn(first, complete);
  h.decide(linkedDecision());
  failCompose(t, h.composer);
  const turn = input("switch-failure");
  await assert.rejects(h.controller.prepareTurn(turn), TurnPreparationError);
  await h.controller.awaitConsolidation(first.segmentId!);
  assert.equal(h.closedCalls(), 0);
  const recovered = h.restart();
  const prepared = await recovered.controller.prepareTurn(turn);
  assert.equal(h.closedCalls(), 0);
  await recovered.controller.finishTurn(prepared, complete);
  await recovered.controller.awaitConsolidation(first.segmentId!);
  await recovered.controller.finishTurn(prepared, complete);
  assert.equal(h.closedCalls(), 1);
  assert.equal((await recovered.engine.open(turn.context)).narrative.segments.find((s) => s.id === first.segmentId)?.status, "consolidated");
});

for (const committed of [false, true]) {
  test(`finish transaction failure ${committed ? "after" : "before"} acknowledgement commits pending effects once`, async (t) => {
    const h = await harness(t);
    h.decide({ stagedPatches: [{ op: "upsert_event", event: event("finish-once") }] });
    const turn = input("finish-uncertain", "plain", "source");
    const prepared = await h.controller.prepareTurn(turn);
    const update = h.store.update.bind(h.store);
    let injected = false;
    t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>) => {
      let hit = false;
      const result = await update(entityId, async (doc) => {
        const value = await mutate(doc);
        hit = !injected && doc.sessions[0]?.turns[0]?.status === "finished";
        if (hit) { injected = true; if (!committed) throw new Error("finish save failed"); }
        return value;
      });
      if (hit) throw new Error("finish acknowledgement lost");
      return result;
    });
    const output = { ...complete, observations: [makeObservation({ id: "finish-output", role: "assistant", context: turn.context })] };
    if (committed) await h.controller.finishTurn(prepared, output);
    else await assert.rejects(h.controller.finishTurn(prepared, output));
    const before = await h.engine.open(turn.context);
    assert.equal(before.narrative.events.some((entry) => entry.id === "finish-once"), committed);
    const recovered = h.restart();
    const restored = committed ? prepared : await recovered.controller.prepareTurn(turn);
    await recovered.controller.finishTurn(restored, output);
    const after = await recovered.engine.open(turn.context);
    assert.equal(after.narrative.events.filter((entry) => entry.id === "finish-once").length, 1);
    assert.equal(after.units.filter((unit) => unit.sourceIds.includes("finish-output")).length, 1);
    assert.equal(after.sessions[0]?.turns[0]?.status, "finished");
    assert.equal(h.calls(), 1);
  });
}

test("protocol switch never recovers previous protocol focus or executable preparation", async (t) => {
  const h = await harness(t);
  h.decide(linkedDecision());
  const old = input("plain-linked");
  await h.controller.prepareTurn(old);
  await h.engine.update("user-1", (doc) => { ensureNarrativeSpace(doc, "ddp"); });
  h.decide({});
  const current = await h.controller.prepareTurn(input("ddp-current", "ddp"));
  assert.equal(h.baseline(), undefined);
  assert.notEqual(current.taskId, "linked");
  assert.equal(current.context.narrativeSpaceId, "ddp");
  await assert.rejects(h.restart().controller.prepareTurn(old), TurnPreparationError);
  const doc = await h.engine.open(current.context);
  assert.equal(getNarrativeState(doc, "ddp").taskRelations.length, 0);
  assert.equal(doc.sessions[0]?.preparationHead?.spaceId, "ddp");
});

test("observation identity mismatch is rejected before any Raw or cognition", async (t) => {
  const h = await harness(t);
  const turn = input("foreign-observation");
  for (const context of [
    { ...turn.context, entityId: "foreign" },
    { ...turn.context, sessionId: "foreign" },
    { ...turn.context, turnId: "foreign" },
  ]) {
    await assert.rejects(h.controller.prepareTurn({ ...turn, userObservation: { ...turn.userObservation, context } }), TurnPreparationError);
  }
  assert.equal(h.calls(), 0);
  assert.equal((await h.engine.open(turn.context)).units.length, 1);
});

test("recovery rejects changed transcript and observation timestamp", async (t) => {
  const h = await harness(t);
  const turn = input("fingerprint", "plain", "source");
  await h.controller.prepareTurn(turn);
  await assert.rejects(h.restart().controller.prepareTurn({ ...turn, transcript: { ...turn.transcript, visibleSourceIds: [] } }), TurnPreparationError);
  await assert.rejects(h.restart().controller.prepareTurn({ ...turn, userObservation: { ...turn.userObservation, timestamp: now + 1 } }), TurnPreparationError);
});

for (const mode of ["profile", "review"] as const) {
  for (const outcome of ["abort", "complete", "restart"] as const) {
    test(`protocol patches and commands share the host gate (${mode}, ${outcome})`, async (t) => {
      const h = await harness(t, "plain", mode === "profile" ? "profile" : "narrative");
      await h.engine.update("user-1", (doc) => { doc.units.push(makeUnit({ id: "old-fact", content: "old fact" })); });
      h.decide({
        ...(mode === "review" ? { review: { intent: "historical_task_review", taskReference: "source", includeEvidence: false, confidence: 1 } as const } : {}),
        patches: [{ op: "add_unit", unit: makeUnit({ id: "immediate-inference" }) }],
        stagedPatches: [{ op: "add_unit", unit: makeUnit({ id: "staged-inference" }) }],
        commands: [{ op: "correct", unitId: "old-fact", content: "corrected fact" }],
      });
      const turn = input(`${mode}-${outcome}`);
      const prepared = await h.controller.prepareTurn(turn);
      const replacementId = prepared.stagedCommands?.find((command) => command.op === "correct")?.replacementId;
      assert.ok(replacementId);
      const before = await h.store.load("user-1");
      assert.equal(before.units.find((unit) => unit.id === "old-fact")?.status, "active");
      assert.equal(before.units.some((unit) => unit.id === "immediate-inference" || unit.id === "staged-inference" || unit.id === replacementId), false);
      const owner = outcome === "restart" ? h.restart() : h;
      const restored = outcome === "restart" ? await owner.controller.prepareTurn(turn) : prepared;
      assert.deepEqual(restored.stagedCommands, prepared.stagedCommands);
      if (outcome === "abort") await owner.controller.abortTurn(restored, "host failed");
      else {
        await owner.controller.finishTurn(restored, complete);
        await h.restart().controller.finishTurn(restored, complete);
      }
      const after = await h.store.load("user-1");
      assert.equal(after.units.find((unit) => unit.id === "old-fact")?.status, outcome === "abort" ? "active" : "stale");
      for (const id of [replacementId, "immediate-inference", "staged-inference"]) {
        assert.equal(after.units.filter((unit) => unit.id === id).length, outcome === "abort" ? 0 : 1);
      }
      assert.equal(h.calls(), 1);
    });
  }
}

function installAssessmentDecision(t: test.TestContext, h: Awaited<ReturnType<typeof harness>>, space: string) {
  const original = h.protocol.understand.bind(h.protocol);
  t.mock.method(h.protocol, "understand", async (request: Parameters<MemoryProtocol["understand"]>[0]) => {
    if (request.kind !== "current_signal") return original(request);
    await original(request);
    const raw = request.document.units.find((unit) => unit.level === "raw" && unit.sourceIds.includes(request.observation.id))!;
    const state = getNarrativeState(request.document, space);
    const rawRef = createRawNarrativeRef(request.document, raw.id);
    return { kind: "current_signal" as const, decision: { patches: [{
      op: "upsert_assessment" as const, spaceId: space, assessment: {
        id: "host-assessment", kind: "ambiguity" as const, status: "active" as const, subject: "current_signal" as const,
        spaceId: space, protocolId: space, protocolVersion: "1", comparedStateVersion: state.version,
        turnId: request.observation.context.turnId, taskId: "source", currentRefs: [rawRef], relatedRefs: [], witnesses: [],
        sourceIds: [raw.id], confidence: 1, dedupeKey: "host-assessment", createdAt: now,
      },
    }, {
      op: "upsert_probe" as const, spaceId: space, probe: {
        id: "host-probe", kind: "narrative_ambiguity" as const, status: "pending" as const, delivery: "after_response" as const,
        sessionId: "session-1", taskId: "source", assessmentId: "host-assessment", question: "Only this report, or future reports?",
        candidateRefs: [rawRef], sourceIds: [raw.id], confidence: 1, dedupeKey: "host-probe", createdAt: now,
        expiresAt: now + 1000, deliveredTurnId: request.observation.context.turnId,
      },
    }], stagedPatches: [
      { op: "upsert_event" as const, spaceId: space, event: event("protocol-progress") },
      { op: "upsert_task" as const, spaceId: space, routing: false, task: { ...state.tasks[0]!, narrativeRole: "aside" as const } },
    ] } };
  });
}

for (const space of ["plain", "ddp"]) {
  for (const outcome of ["abort", "restart"] as const) {
    test(`Assessment, Probe, role and progress are provisional (${space}, ${outcome})`, async (t) => {
      const h = await harness(t, space);
      installAssessmentDecision(t, h, space);
      const turn = input("protocol-effects", space, "source");
      const prepared = await h.controller.prepareTurn(turn);
      const before = getNarrativeState(await h.store.load("user-1"), space);
      assert.equal(before.assessments.length, 0);
      assert.equal(before.probes.length, 0);
      assert.equal(before.tasks[0]?.narrativeRole, "mainline");
      assert.equal(before.events.some((entry) => entry.id === "protocol-progress"), false);
      await h.controller.finishTurn(prepared, { finishReason: "tool", observations: [makeObservation({
        id: "sample-tool", role: "tool", kind: "tool_result", content: "sample export succeeded", context: turn.context,
      })] });
      if (outcome === "abort") await h.controller.finishTurn(prepared, { finishReason: "error", observations: [] });
      else {
        const recovered = h.restart();
        const restored = await recovered.controller.prepareTurn(turn);
        await recovered.controller.finishTurn(restored, complete);
        await recovered.controller.finishTurn(restored, complete);
      }
      const after = await h.store.load("user-1");
      const state = getNarrativeState(after, space);
      assert.equal(state.assessments.length, outcome === "abort" ? 0 : 1);
      assert.equal(state.probes.length, outcome === "abort" ? 0 : 1);
      assert.equal(state.tasks[0]?.narrativeRole, outcome === "abort" ? "mainline" : "aside");
      assert.equal(state.events.filter((entry) => entry.id === "protocol-progress").length, outcome === "abort" ? 0 : 1);
      assert.equal(after.units.filter((unit) => unit.content === "sample export succeeded").length, 1);
    });
  }
}

for (const outcome of ["abort", "restart", "assistant_only"] as const) {
  test(`Choice requires a real user answer and waits for host success (${outcome})`, async (t) => {
    const h = await harness(t);
    installAssessmentDecision(t, h, "plain");
    const seed = await h.controller.prepareTurn(input("question", "plain", "source"));
    await h.controller.finishTurn(seed, complete);
    t.mock.method(h.protocol, "understand", async (request: Parameters<MemoryProtocol["understand"]>[0]) => {
      assert.equal(request.kind, "current_signal");
      if (request.kind !== "current_signal") throw new Error("unexpected consolidation");
      const raw = outcome === "assistant_only" ? request.document.units.find((unit) => unit.id === "assistant-answer")! :
        request.document.units.find((unit) => unit.level === "raw" && unit.sourceIds.includes(request.observation.id))!;
      const state = getNarrativeState(request.document, "plain");
      return { kind: "current_signal" as const, decision: { patches: [{
        op: "upsert_choice" as const, choice: {
          id: "one-report-exception", status: "active" as const, scope: "task" as const, scopeId: "source", taskId: "source",
          turnId: request.observation.context.turnId, assessmentIds: ["host-assessment"], probeId: "host-probe",
          decision: "Exception for this report only; do not change the long-term rule",
          selectedRefs: [createRawNarrativeRef(request.document, raw.id), createSpaceNarrativeRef(request.document, "plain", "assessment", "host-assessment")],
          rejectedRefs: [], sourceIds: [...state.assessments[0]!.sourceIds, raw.id], confidence: 1, createdAt: now,
        },
      }, { op: "upsert_probe" as const, probe: { ...state.probes[0]!, status: "resolved" as const, resolvedAt: now, resolutionChoiceId: "one-report-exception" } },
      { op: "upsert_assessment" as const, assessment: { ...state.assessments[0]!, status: "resolved" as const, resolvedAt: now, resolutionChoiceId: "one-report-exception" } }] } };
    });
    const turn = input("answer", "plain", "source");
    if (outcome === "assistant_only") {
      await h.engine.update("user-1", (doc) => { doc.units.push(makeUnit({ id: "assistant-answer", level: "raw", sessionId: "session-1", turnId: "answer", metadata: { observationRole: "assistant" } })); });
      await assert.rejects(h.controller.prepareTurn(turn), (error: unknown) => {
        assert.ok(error instanceof TurnPreparationError);
        assert.equal(error.diagnostic.phase, "build_view");
        assert.equal(error.diagnostic.errorType, "InvalidMemoryOperationError");
        return true;
      });
    } else {
      const prepared = await h.controller.prepareTurn(turn);
      assert.equal((await h.store.load("user-1")).narrative.probes[0]?.status, "pending");
      if (outcome === "abort") await h.controller.abortTurn(prepared, "cancelled answer");
      else {
        const recovered = h.restart();
        const restored = await recovered.controller.prepareTurn(turn);
        await recovered.controller.finishTurn(restored, complete);
        await recovered.controller.finishTurn(restored, complete);
      }
    }
    const state = (await h.store.load("user-1")).narrative;
    assert.equal(state.choices.length, outcome === "restart" ? 1 : 0);
    assert.equal(state.probes[0]?.status, outcome === "restart" ? "resolved" : "pending");
    assert.equal(state.items.length, 0, "a one-time Choice must not be promoted to a long-term rule");
  });
}

for (const changed of [false, true]) {
  test(`protocol commit preserves unrelated updates and rejects changed targets (${changed})`, async (t) => {
    const h = await harness(t, "plain", "profile");
    await h.engine.update("user-1", (doc) => { doc.units.push(makeUnit({ id: "target", content: "old content" })); });
    h.decide({ commands: [{ op: "correct", unitId: "target", content: "new content" }] });
    const prepared = await h.controller.prepareTurn(input("local-preconditions"));
    await h.engine.update("user-1", (doc) => {
      doc.units.push(makeUnit({ id: "unrelated", content: "preserve me" }));
      if (changed) doc.units.find((unit) => unit.id === "target")!.confidence = 0.4;
    });
    if (changed) await assert.rejects(h.controller.finishTurn(prepared, complete), /Protocol target.*changed/u);
    else await h.controller.finishTurn(prepared, complete);
    const saved = await h.store.load("user-1");
    assert.ok(saved.units.some((unit) => unit.id === "unrelated"));
    assert.equal(saved.units.some((unit) => unit.content === "new content"), !changed);
    if (changed) {
      const trace = JSON.parse(saved.sessions[0]!.preparations![0]!.operationTrace!.json);
      assert.equal(trace.at(-1).stage, "protocol_commit");
      assert.equal(trace.at(-1).code, "protocol_persistence_failed");
      assert.ok(saved.sessions[0]!.preparations![0]!.hostCompletedAt);
      const operations = JSON.parse(new MemoryInspector().render(saved, "operations", "plain"));
      assert.equal(operations[0].integrity, "valid");
      assert.equal(operations[0].traceStatus, "valid");
      assert.equal(operations[0].trace.at(-1).stage, "protocol_commit");
      assert.equal(operations[0].trace.at(-1).status, "failed");
    }
  });
}

test("forget freezes the prepared target set and preserves later host/tool facts", async (t) => {
  const h = await harness(t, "plain", "profile");
  h.decide({ commands: [{ op: "forget", selector: { application: "coding" } }] });
  const prepared = await h.controller.prepareTurn(input("forget-frozen"));
  const ids = prepared.stagedCommands?.[0]?.op === "forget" ? prepared.stagedCommands[0].selector.ids : [];
  assert.ok(ids?.includes("source-raw"));
  const output = makeObservation({ id: "later-host-fact", role: "assistant", content: "actual host answer", context: prepared.context });
  await h.controller.recordObservation(prepared, makeObservation({ id: "later-tool-fact", role: "tool", kind: "tool_result", content: "actual tool fact", context: prepared.context }));
  await h.controller.finishTurn(prepared, { ...complete, observations: [output] });
  const saved = await h.store.load("user-1");
  assert.equal(saved.units.find((unit) => unit.id === "source-raw")?.status, "deleted");
  for (const content of ["actual host answer", "actual tool fact"]) assert.equal(saved.units.find((unit) => unit.content === content)?.status, "active");
});

for (const changed of [false, true]) {
  test(`command invalidation rechecks derived targets in other protocol spaces (${changed})`, async (t) => {
    const h = await harness(t, "plain", "profile");
    await h.engine.update("user-1", (doc) => {
      ensureNarrativeSpace(doc, "ddp");
      const state = getNarrativeState(doc, "ddp");
      state.tasks.push(task("source"));
      state.events.push(event("derived-ddp"));
    });
    h.decide({ commands: [{ op: "forget", selector: { ids: ["source-raw"] } }] });
    const turn = input("cross-space-command");
    const prepared = await h.controller.prepareTurn(turn);
    assert.ok(prepared.protocolPreconditions?.some((entry) => entry.spaceId === "ddp" && entry.id === "derived-ddp"));
    if (changed) await h.engine.update("user-1", (doc) => {
      getNarrativeState(doc, "ddp").events[0]!.summary = "concurrent revision";
    });
    const recovered = h.restart();
    const restored = await recovered.controller.prepareTurn(turn);
    if (changed) await assert.rejects(recovered.controller.finishTurn(restored, complete), /Protocol target.*changed/u);
    else await recovered.controller.finishTurn(restored, complete);
    const saved = await h.store.load("user-1");
    assert.equal(saved.units.find((unit) => unit.id === "source-raw")?.status, changed ? "active" : "deleted");
    const derived = getNarrativeState(saved, "ddp").events[0]!;
    assert.equal(derived.status, changed ? "active" : "stale");
    assert.equal(derived.summary, changed ? "concurrent revision" : "derived-ddp");
  });
}

for (const outcome of ["abort", "restart"] as const) {
  test(`technical compaction rotates only provisional epoch, not business segment (${outcome})`, async (t) => {
    const h = await harness(t);
    const seed = await h.controller.prepareTurn(input("epoch-seed", "plain", "source"));
    await h.controller.finishTurn(seed, complete);
    h.decide({ stagedPatches: [{ op: "upsert_event", event: event("after-compaction") }] });
    const turn = input("compaction", "plain", "source");
    const prepared = await h.controller.prepareTurn(turn);
    await assert.rejects(h.controller.closeSegment(prepared), /successfully committed/u);
    const once = await h.controller.rotateEpoch(prepared);
    const twice = await h.controller.rotateEpoch(once);
    assert.notEqual(once.epochId, twice.epochId);
    await assert.rejects(h.controller.rotateEpoch(prepared), /current executable preparation/u);
    assert.equal(twice.segmentId, prepared.segmentId);
    assert.deepEqual(twice.sourceIds, prepared.sourceIds);
    let saved = await h.store.load("user-1");
    assert.equal(saved.narrative.tasks[0]?.epochId, seed.epochId);
    assert.equal(saved.narrative.segments.length, 1);
    assert.equal(saved.narrative.segments[0]?.status, "active");
    assert.equal(h.closedCalls(), 0);
    if (outcome === "abort") await h.controller.abortTurn(twice, "cancelled compaction turn");
    else {
      const recovered = h.restart();
      const restored = await recovered.controller.prepareTurn(turn);
      assert.equal(restored.epochId, twice.epochId);
      assert.equal(restored.segmentId, twice.segmentId);
      await recovered.controller.finishTurn(restored, complete);
      await recovered.controller.finishTurn(restored, complete);
    }
    saved = await h.store.load("user-1");
    assert.equal(saved.narrative.tasks[0]?.epochId, outcome === "abort" ? seed.epochId : twice.epochId);
    assert.equal(saved.narrative.events.filter((entry) => entry.id === "after-compaction").length, outcome === "abort" ? 0 : 1);
    assert.equal(saved.narrative.segments[0]?.status, "active");
    assert.equal(h.closedCalls(), 0);
  });
}

for (const changed of [false, true]) {
  test(`compaction and recovery preserve untouched formation source validation (${changed})`, async (t) => {
    const h = await harness(t);
    await h.engine.update("user-1", (doc) => {
      doc.narrative.items.push({ id: "existing-rule", revision: 1, statement: "Separate sample and production verification",
        facet: "long_term_preference", status: "published", authority: "explicit", scope: "entity", confidence: 1,
        sourceIds: ["source-raw"], supportingTaskIds: ["source"], exclusions: [], evidenceStatus: "aligned", createdAt: now, updatedAt: now });
    });
    const before = (await h.store.load("user-1")).narrative.items[0]!;
    h.decide({ formationSources: [{ itemId: before.id, hash: hashContent(JSON.stringify(before)) }],
      stagedPatches: [{ op: "upsert_event", event: event("based-on-existing-rule") }] });
    const request = input("compact-existing-source", "plain", "source");
    const prepared = await h.controller.prepareTurn(request);
    const rotated = await h.controller.rotateEpoch(prepared);
    assert.ok(rotated.protocolPreconditions?.some((entry) => entry.collection === "items" && entry.id === before.id));
    if (changed) await h.engine.update("user-1", (doc) => { doc.narrative.items[0]!.revision = 2; });
    const restarted = h.restart();
    const restored = await restarted.controller.prepareTurn(request);
    if (changed) await assert.rejects(restarted.controller.finishTurn(restored, complete), /Protocol target.*changed/u);
    else await restarted.controller.finishTurn(restored, complete);
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.events.some((entry) => entry.id === "based-on-existing-rule"), !changed);
    assert.equal(saved.narrative.items.length, 1);
  });
}

test("compaction cannot refresh a changed protocol target into a valid baseline", async (t) => {
  const h = await harness(t);
  await h.engine.update("user-1", (doc) => { doc.units.push(makeUnit({ id: "target" })); });
  h.decide({ commands: [{ op: "correct", unitId: "target", content: "new content" }] });
  const prepared = await h.controller.prepareTurn(input("compaction-race", "plain", "source"));
  await h.engine.update("user-1", (doc) => { doc.units.find((unit) => unit.id === "target")!.confidence = 0.2; });
  await assert.rejects(h.controller.rotateEpoch(prepared), /Protocol target.*changed/u);
  assert.equal(h.closedCalls(), 0);
});

for (const outcome of ["abort", "permission_revoked"] as const) {
  test(`after-current never seals or schedules on failed commit (${outcome})`, async (t) => {
    const h = await harness(t);
    await h.engine.update("user-1", (doc) => { doc.narrative.tasks.push(task("linked")); });
    const first = await h.controller.prepareTurn(input("deferred-seed", "plain", "source"));
    await h.controller.finishTurn(first, complete);
    const priorFocus = structuredClone((await h.store.load("user-1")).sessions[0]!.focus);
    h.decide({ transition: { kind: "switch", toTaskId: "linked", cut: "after_current" }, stagedPatches: [
      { op: "set_focus", sessionId: "session-1", focus: { currentThreadId: "linked", mainThreadId: "linked", currentRole: "mainline" } },
    ] });
    const prepared = await h.controller.prepareTurn(input("deferred-failure", "plain", "source"));
    if (outcome === "abort") await h.controller.abortTurn(prepared, "cancelled switch");
    else {
      await h.engine.update("user-1", (doc) => { const target = doc.narrative.tasks.find((entry) => entry.id === "linked")!;
        target.visibility = "session"; target.ownerSessionId = "other-session"; });
      await assert.rejects(h.controller.finishTurn(prepared, complete), /accessible/u);
    }
    const saved = await h.store.load("user-1");
    assert.deepEqual(saved.sessions[0]?.focus, priorFocus);
    assert.equal(saved.narrative.segments.find((entry) => entry.id === first.segmentId)?.status, "active");
    assert.equal(h.closedCalls(), 0);
  });
}

test("session boundary aborts the pending tail and consolidates only earlier committed scope", async (t) => {
  const h = await harness(t);
  const first = await h.controller.prepareTurn(input("session-seed", "plain", "source"));
  await h.controller.finishTurn(first, complete);
  h.decide({ stagedPatches: [{ op: "upsert_event", event: event("cancelled-tail") }] });
  const pending = await h.controller.prepareTurn(input("session-tail", "plain", "source"));
  await h.controller.recordObservation(pending, makeObservation({ id: "tail-tool", role: "tool", kind: "tool_result", content: "tail tool succeeded", context: pending.context }));
  const closed = await h.controller.closeSessionSegment(pending.context);
  assert.equal(closed, first.segmentId);
  await h.controller.awaitConsolidation(closed!);
  const saved = await h.store.load("user-1");
  const segment = saved.narrative.segments.find((entry) => entry.id === closed)!;
  assert.equal(segment.endTurnId, first.context.turnId);
  const tailRaw = saved.units.filter((unit) => unit.turnId === pending.context.turnId);
  assert.ok(tailRaw.some((unit) => unit.content === "tail tool succeeded"));
  assert.equal(segment.sourceIds.some((id) => tailRaw.some((unit) => unit.id === id)), false);
  assert.equal(saved.narrative.events.some((entry) => entry.id === "cancelled-tail"), false);
  assert.equal(saved.sessions[0]?.turns.at(-1)?.status, "aborted");
  assert.equal(h.closedCalls(), 1);
  await assert.rejects(h.controller.finishTurn(pending, complete));
});

test("session boundary does not publish or consolidate a provisional first Task", async (t) => {
  const h = await harness(t);
  h.decide(linkedDecision());
  const pending = await h.controller.prepareTurn(input("session-first-failed"));
  assert.equal(await h.controller.closeSessionSegment(pending.context), undefined);
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.tasks.some((entry) => entry.id === "linked"), false);
  assert.equal(saved.narrative.taskRelations.length, 0);
  assert.equal(saved.sessions[0]?.turns.at(-1)?.status, "aborted");
  assert.equal(h.closedCalls(), 0);
});

test("expired Probe maintenance is provisional and commits only with a successful turn", async (t) => {
  const h = await harness(t);
  await h.engine.update("user-1", (doc) => { doc.narrative.probes.push({
    id: "expired-probe", kind: "narrative_ambiguity", status: "pending", delivery: "after_response", sessionId: "session-1", taskId: "source",
    question: "old question", candidateRefs: [createRawNarrativeRef(doc, "source-raw")], sourceIds: ["source-raw"],
    confidence: 1, dedupeKey: "expired-probe", createdAt: now - 100, expiresAt: now - 1, deliveredTurnId: "seed",
  }); });
  const prepared = await h.controller.prepareTurn(input("expire-cancelled", "plain", "source"));
  assert.equal((await h.store.load("user-1")).narrative.probes[0]?.status, "pending");
  await h.controller.abortTurn(prepared, "host cancelled");
  assert.equal((await h.store.load("user-1")).narrative.probes[0]?.status, "pending");
  await h.controller.finishTurn(await h.controller.prepareTurn(input("expire-success", "plain", "source")), complete);
  assert.equal((await h.store.load("user-1")).narrative.probes[0]?.status, "expired");
});
