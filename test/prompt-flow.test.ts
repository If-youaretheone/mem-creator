import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import type { MemoryDocument, MemoryPatch } from "../src/core/types.js";
import { DocumentValidationError, TurnPreparationError, preparationError } from "../src/core/errors.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { decodeRecovery } from "../src/prompt-flow/turn-recovery.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { LlmEmptyResponseError, LlmInvalidJsonError, LlmSchemaError, LlmTimeoutError, LlmTransportError } from "../src/llm/types.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { FakeLlmClient, noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";
import { makeUnit } from "./helpers.js";
import { operationOutcome } from "../src/protocol/operation-outcomes.js";
import { protocolEffectKey } from "../src/prompt-flow/protocol-effects.js";

const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

for (const entrance of ["understand", "groundComparison"] as const) {
test(`the controller reconciles custom ${entrance} writes before applying effects and preserves independent work`, async (t) => {
  const h = await createHarness(t);
  await h.engine.update("user-1", (document) => {
    document.units.push(makeUnit({ id: "conflict-target" }), makeUnit({ id: "independent-target" }));
  });
  const patches: MemoryPatch[] = [
    { op: "update_unit", unitId: "conflict-target", changes: { confidence: 0.5 } },
    { op: "delete_unit", unitId: "conflict-target" },
    { op: "update_unit", unitId: "independent-target", changes: { confidence: 0.8 } },
  ];
  const operations = patches.map((patch, index) => operationOutcome("custom-request", `memoryActions[${index}]`,
    { kind: "memory_action", action: "correct" }, { status: "prepared", effectKeys: [protocolEffectKey(patch)] }));
  t.mock.method(h.protocol, "understand", async () => ({ kind: "current_signal" as const, decision: {
    patches: entrance === "understand" ? patches : [], operationOutcomes: [
      ...(entrance === "understand" ? operations : []),
      operationOutcome("custom-request", "task", { kind: "task", action: "continue" }, { status: "not_required", purpose: "support" }),
    ],
  } }));
  if (entrance === "groundComparison") h.protocol.groundComparison = t.mock.fn(async () => ({ patches, operationOutcomes: operations }));
  const request = turnInput("custom-conflict", "Update these memories");
  const prepared = await h.controller.prepareTurn(request);
  assert.deepEqual(prepared.decision.operationOutcomes?.filter((entry) => entry.kind === "memory_action").map((entry) => entry.status),
    ["needs_clarification", "needs_clarification", "prepared"]);
  let saved = await h.engine.open(request.context);
  assert.equal(saved.units.find((unit) => unit.id === "independent-target")?.confidence, 1);
  await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  saved = await h.engine.open(request.context);
  assert.equal(saved.units.find((unit) => unit.id === "conflict-target")?.confidence, 1);
  assert.equal(saved.units.find((unit) => unit.id === "independent-target")?.confidence, 0.8);
});
}

test("host abort during understanding cancels the request and rejects an uncancellable late result", async (t) => {
  const harness = await createHarness(t);
  const entered = deferred(); const release = deferred();
  const host = new AbortController();
  let requestSignal: AbortSignal | undefined;
  const complete = harness.client.completeJson.bind(harness.client);
  t.mock.method(harness.client, "completeJson", async (request: Parameters<typeof complete>[0]) => {
    requestSignal = request.signal; entered.resolve(); await release.promise;
    return complete(request); // Deliberately ignore AbortSignal, as a late provider may do.
  });
  harness.client.enqueue(noOpUnderstanding());
  const input = { ...turnInput("cancel-during-understanding", "Plan a CSV export review"), signal: host.signal };
  const pending = harness.runtime.prepare(input);
  const rejected = assert.rejects(pending, TurnPreparationError);
  await entered.promise;
  host.abort();
  assert.equal(requestSignal?.aborted, true);
  release.resolve(); await rejected;
  const saved = await harness.engine.open(input.context);
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content.includes("CSV export")));
  assert.equal(saved.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(saved.narrative.tasks.length, 0);
  assert.equal(saved.narrative.items.length, 0);
  assert.equal(harness.runtime.getPrepared(input.context.sessionId, input.userObservation.id), undefined);
});

test("signal understanding failure preserves diagnostics and Raw without creating a fallback Task; retry understands anew", async (t) => {
  const harness = await createHarness(t);
  const input = turnInput("transport-failure", "Confirm the report draft");
  harness.client.enqueueError(new LlmTransportError("Connection error"));
  await assert.rejects(harness.runtime.prepare(input), (error: unknown) => {
    assert.ok(error instanceof TurnPreparationError);
    assert.equal(error.diagnostic.phase, "understand");
    assert.equal(error.diagnostic.errorType, "LlmTransportError");
    return true;
  });
  const saved = await harness.engine.open(input.context);
  assert.equal(saved.narrative.tasks.length, 0);
  assert.equal(saved.narrative.segments.length, 0);
  assert.ok(saved.units.some((unit) => unit.level === "raw"));
  assert.ok(saved.audits?.some((audit) => audit.purpose === "signal_understanding" && audit.status === "failed"));
  harness.client.enqueue(noOpUnderstanding());
  await harness.runtime.prepare(input);
  assert.equal(harness.client.requests().length, 2);
});

for (const [label, failure] of [
  ["timeout", new LlmTimeoutError("provider deadline exceeded")],
  ["connection", new LlmTransportError("connection reset")],
  ["empty response", new LlmEmptyResponseError("provider returned no content")],
  ["invalid JSON", new LlmInvalidJsonError("provider returned malformed JSON")],
  ["schema", new LlmSchemaError("provider returned the wrong shape")],
] as const) {
  test(`classifies ${label} as a failed understanding without creating state`, async (t) => {
    const harness = await createHarness(t);
    const input = turnInput(`failure-${label}`, "Continue the billing export review");
    harness.client.enqueueError(failure);
    await assert.rejects(harness.runtime.prepare(input), (error: unknown) => {
      assert.ok(error instanceof TurnPreparationError);
      assert.equal(error.diagnostic.phase, "understand");
      assert.equal(error.diagnostic.errorType, failure.name);
      return true;
    });
    const saved = await harness.engine.open(input.context);
    assert.equal(saved.narrative.tasks.length, 0);
    assert.equal(saved.narrative.items.length, 0);
    assert.equal(saved.narrative.segments.length, 0);
    assert.equal(saved.audits?.some((audit) => audit.status === "ok" &&
      (audit.purpose === "signal_understanding" || audit.purpose === "role_formation")), false);
  });
}

test("superseded successful late understanding cannot route or replace the newer turn, and another Session survives", async (t) => {
  const harness = await createHarness(t);
  const entered = deferred(); const release = deferred();
  const understand = harness.protocol.understand.bind(harness.protocol);
  t.mock.method(harness.protocol, "understand", async (...args: Parameters<typeof understand>) => {
    if (args[0].kind === "current_signal" && args[0].observation.id === "old-late-success") {
      entered.resolve(); await release.promise;
      return { kind: "current_signal" as const, decision: { task: { relation: "new" as const, title: "Must not be created", confidence: 1 } } };
    }
    return understand(...args);
  });
  const oldInput = turnInput("old-late-success", "Older CSV work");
  const old = harness.runtime.prepare(oldInput);
  const rejected = assert.rejects(old, TurnPreparationError);
  await entered.promise;
  harness.client.enqueue(noOpUnderstanding());
  const otherBase = turnInput("other-active", "Independent work");
  const otherInput = { ...otherBase, context: { ...otherBase.context, sessionId: "other-session" },
    userObservation: { ...otherBase.userObservation, context: { ...otherBase.context, sessionId: "other-session" } } };
  const other = await harness.runtime.prepare(otherInput);
  harness.client.enqueue(noOpUnderstanding());
  const newer = await harness.runtime.prepare(turnInput("new-active", "New CSV work"));
  release.resolve(); await rejected;
  await harness.runtime.abortInput(oldInput, "late old error");
  assert.equal(await harness.runtime.getPrepared(newer.context.sessionId, newer.userObservationId), newer);
  assert.equal(await harness.runtime.getPrepared(other.context.sessionId, other.userObservationId), other);
  const saved = await harness.engine.open(newer.context);
  assert.equal(saved.narrative.tasks.some((task) => task.title === "Must not be created"), false);
  assert.equal(saved.sessions.find((session) => session.sessionId === oldInput.context.sessionId)?.turns.find((turn) => turn.userMessageId === oldInput.userObservation.id)?.status, "aborted");
});

test("cancellation between mutation and publication rolls back effects and keeps earlier committed memory", async (t) => {
  const harness = await createHarness(t);
  await harness.engine.update("user-1", (document) => { document.units.push(makeUnit({ id: "prior-valid", content: "Previously committed preference" })); });
  const host = new AbortController();
  harness.client.enqueue({ ...noOpUnderstanding(), memoryActions: [{ kind: "remember", authority: "inferred", content: "Late inferred result", facet: "stage_state", scope: "session", confidence: 0.99 }] });
  const input = { ...turnInput("cancel-at-publication", "Review the export"), signal: host.signal };
  const prepared = await harness.runtime.prepare(input);
  const entered = deferred(); const release = deferred();
  const update = harness.store.update.bind(harness.store);
  let blocked = false;
  t.mock.method(harness.store, "update", (entityId: string, mutate: (document: MemoryDocument) => unknown, beforeCommit?: () => void) => update(entityId, async (document) => {
    const result = await mutate(document);
    if (!blocked && document.sessions[0]?.turns.some((turn) => turn.userMessageId === input.userObservation.id && turn.status === "finished")) {
      blocked = true; entered.resolve(); await release.promise;
    }
    return result;
  }, beforeCommit));
  const finishing = harness.runtime.finish(prepared, { observations: [], finishReason: "complete" });
  const rejected = assert.rejects(finishing);
  await entered.promise; host.abort(); release.resolve(); await rejected;
  const saved = await harness.engine.open(input.context);
  assert.equal(saved.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(saved.units.some((unit) => unit.content === "Late inferred result"), false);
  assert.ok(saved.units.some((unit) => unit.id === "prior-valid"));
  await assert.rejects(harness.runtime.rotateEpoch(prepared));
  await assert.rejects(harness.runtime.closeSegment(prepared));
});

test("tool continuation leaves the turn prepared; failed host finish retains actual tool facts without semantic effects", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({ ...noOpUnderstanding(), memoryActions: [{ kind: "remember", authority: "inferred", content: "Entire export validation completed", facet: "stage_state", scope: "session", confidence: 0.99 }] });
  const input = turnInput("tool-then-error", "Validate a CSV export");
  const prepared = await harness.runtime.prepare(input);
  const tool = makeObservation({ id: "successful-tool", role: "tool", kind: "tool_result", content: "Sample CSV generated", context: input.context });
  await harness.runtime.finish(prepared, { observations: [tool], finishReason: "tool" });
  assert.equal(await harness.runtime.getPrepared(input.context.sessionId, input.userObservation.id), prepared);
  assert.equal((await harness.engine.open(input.context)).sessions[0]?.turns[0]?.status, "prepared");
  await harness.runtime.finish(prepared, { observations: [tool], finishReason: "error" });
  const saved = await harness.engine.open(input.context);
  assert.equal(prepared.signal?.aborted, true);
  assert.equal(saved.sessions[0]?.turns[0]?.status, "aborted");
  assert.equal(saved.units.filter((unit) => unit.level === "raw" && unit.content === "Sample CSV generated").length, 1);
  assert.equal(saved.units.some((unit) => unit.content === "Entire export validation completed"), false);
});

test("abort propagates into dedicated formation and prevents its late proposal from publishing", async (t) => {
  const harness = await createHarness(t); const host = new AbortController();
  const entered = deferred(); const release = deferred();
  const complete = harness.client.completeJson.bind(harness.client);
  let formationSignal: AbortSignal | undefined;
  t.mock.method(harness.client, "completeJson", async (request: Parameters<typeof complete>[0]) => {
    if (request.purpose === "role_formation") {
      formationSignal = request.signal; entered.resolve(); await release.promise;
    }
    return complete(request);
  });
  harness.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 3,
    formationHint: { needed: true, sourceIndexes: [0], reason: "Durable report boundary", confidence: 0.99 } });
  const statement = "Do not invent performance figures without measurement.";
  harness.client.enqueueFormation("formationHint", { schemaVersion: 1, depth: "direct", proposals: [{ action: "new", statement,
    facet: "negative_constraint", authority: "explicit", basis: "explicit_statement", scope: "entity",
    exclusions: [], sourceIndexes: [0], evidenceQuotes: [statement], confidence: 0.99 }], ambiguities: [] });
  const input = { ...turnInput("formation-abort", statement), signal: host.signal };
  const pending = harness.runtime.prepare(input); const rejected = assert.rejects(pending, TurnPreparationError);
  await entered.promise; host.abort(); assert.equal(formationSignal?.aborted, true);
  release.resolve(); await rejected;
  const saved = await harness.engine.open(input.context);
  assert.equal(saved.narrative.items.length, 0);
  assert.equal(saved.narrative.tasks.length, 0);
  assert.equal(saved.sessions[0]?.turns[0]?.status, "aborted");
  assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.content === statement));
});

function deferred() {
  let resolve!: () => void;
  const promise = new Promise<void>((done) => { resolve = done; });
  return { promise, resolve };
}

for (const mode of ["narrative", "profile", "review"] as const) {
  test(`prepare failure quarantines old turns and reports the save phase (${mode})`, async (t) => {
    const harness = await createHarness(t, { defaultMode: mode === "profile" ? "profile" : "narrative" });
    harness.client.enqueue(noOpUnderstanding());
    const oldInput = turnInput("old-prepared", "An existing work item");
    await harness.runtime.prepare(oldInput);
    const nextInput = turnInput("failed-prepared", "Current request");
    harness.client.enqueue(mode === "review" ? {
      ...noOpUnderstanding(),
      review: { intent: "historical_task_review", includeEvidence: false, confidence: 0.99 },
    } : noOpUnderstanding());
    const apply = harness.engine.applyPatches.bind(harness.engine);
    const injected = t.mock.method(harness.engine, "applyPatches", (document: MemoryDocument, patches: readonly MemoryPatch[]) => {
      apply(document, patches);
      if (patches.some((patch) => patch.op === "save_turn" && patch.turn.userMessageId === nextInput.userObservation.id)) {
        const turn = document.sessions.flatMap((session) => session.turns)
          .find((candidate) => candidate.userMessageId === nextInput.userObservation.id)!;
        // Exercise the real file-store validator, not a mocked validation exception.
        (turn.memoryRead as unknown as { depth: string }).depth = "invalid";
      }
    });
    await assert.rejects(harness.runtime.prepare(nextInput), (error: unknown) => {
      assert.ok(error instanceof TurnPreparationError);
      assert.equal(error.diagnostic.phase, "save_turn");
      assert.equal(error.diagnostic.turnId, nextInput.context.turnId);
      assert.equal(error.diagnostic.errorType, "DocumentValidationError");
      assert.match(error.diagnostic.validationPath ?? "", /memoryRead\.depth$/u);
      return true;
    });
    assert.equal(harness.runtime.getPrepared(oldInput.context.sessionId, oldInput.userObservation.id), undefined);
    assert.equal(harness.runtime.getPrepared(nextInput.context.sessionId, nextInput.userObservation.id), undefined);
    assert.equal(await harness.runtime.prepareInvocation({
      context: {
        sessionId: nextInput.context.sessionId, turnId: nextInput.context.turnId,
        invocationId: "failed-invocation", actorId: "primary", actorKind: "primary",
        purpose: "model", epochId: "old-epoch", visibilityKey: "test",
      }, hostMessageIds: [oldInput.context.turnId, nextInput.context.turnId],
    }), undefined);
    const afterFailure = await harness.engine.open(nextInput.context);
    assert.ok(afterFailure.audits?.some((record) => record.kind === "error" &&
      record.metadata?.operation === "prepare_turn" && record.metadata?.phase === "save_turn"));
    const failedPreparation = afterFailure.sessions[0]?.preparations?.find((entry) => entry.userMessageId === nextInput.userObservation.id);
    assert.ok(failedPreparation?.operationTrace !== undefined);
    const trace = decodeRecovery<Array<{
      sequence?: number; stage: string; status: string; code?: string;
      errorType?: string; detail?: string; timestamp?: number;
    }>>(failedPreparation!.operationTrace!);
    assert.deepEqual(trace.at(-1)?.stage, "turn_persistence");
    assert.deepEqual(trace.at(-1)?.status, "failed");
    assert.deepEqual(trace.at(-1)?.sequence, trace.length);
    assert.deepEqual(trace.at(-1)?.errorType, "DocumentValidationError");
    assert.deepEqual(trace.at(-1)?.timestamp, 1_700_000_000_000);
    assert.match(trace.at(-1)?.detail ?? "", /Memory turn preparation failed \(save_turn, DocumentValidationError, .*memoryRead\.depth\)/u);
    assert.equal(afterFailure.sessions[0]?.turns.find((turn) => turn.userMessageId === "old-prepared")?.status, "aborted");
    const failedTurn = afterFailure.sessions[0]?.turns.find((turn) => turn.userMessageId === "failed-prepared");
    assert.equal(failedTurn?.lifecycle?.outcome, "failed");
    assert.equal(failedTurn?.lifecycle?.cause, "preparation_failure");
    assert.equal(failedTurn?.lifecycle?.commitStatus, "not_started");
    assert.equal(failedTurn?.recovery, undefined);
    injected.mock.restore();
    harness.client.enqueue(noOpUnderstanding());
    const recovered = await harness.runtime.prepare(turnInput("next-success", "Continue from supplied facts"));
    assert.equal(recovered.userObservationId, "next-success");
  });
}

test("preparation diagnostics exclude sensitive error messages and survive audit failure", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue(noOpUnderstanding());
  const input = turnInput("redacted-failure", "Current facts");
  const apply = harness.engine.applyPatches.bind(harness.engine);
  t.mock.method(harness.engine, "applyPatches", (document: MemoryDocument, patches: readonly MemoryPatch[]) => {
    if (patches.some((patch) => patch.op === "save_turn")) {
      throw new DocumentValidationError("Raw private text; Bearer sk-private-key", {
        cause: new Error("provider response with sk-private-key"),
      }, "document.sessions[0].turns[0].memoryRead.depth");
    }
    if (patches.some((patch) => patch.op === "append_audit")) throw new Error("audit storage unavailable");
    apply(document, patches);
  });
  await assert.rejects(harness.runtime.prepare(input), (error: unknown) => {
    assert.ok(error instanceof TurnPreparationError);
    assert.equal(error.diagnostic.phase, "save_turn");
    assert.equal(error.diagnostic.errorType, "DocumentValidationError");
    assert.equal(error.cause, undefined);
    assert.doesNotMatch(`${error.message} ${JSON.stringify(error)}`, /private|Bearer|provider response/u);
    return true;
  });
  const malicious = new Error("private response");
  malicious.name = "sk-private-key";
  const safe = preparationError(malicious, {
    phase: "compose", sessionId: "s", turnId: "t", userObservationId: "o",
  });
  assert.equal(safe.diagnostic.errorType, "UnknownError");
  assert.doesNotMatch(JSON.stringify(safe), /private/u);
});

test("an older in-flight preparation failure cannot invalidate the newer successful turn", async (t) => {
  const harness = await createHarness(t);
  let release!: () => void;
  let entered!: () => void;
  const blocked = new Promise<void>((resolve) => { release = resolve; });
  const ready = new Promise<void>((resolve) => { entered = resolve; });
  const understand = harness.protocol.understand.bind(harness.protocol);
  t.mock.method(harness.protocol, "understand", async (...args: Parameters<typeof understand>) => {
    if (args[0].kind === "current_signal" && args[0].observation.id === "older-pending") {
      entered();
      await blocked;
      throw new Error("older preparation failed");
    }
    return understand(...args);
  });
  const older = harness.runtime.prepare(turnInput("older-pending", "Older request"));
  const rejected = assert.rejects(older, TurnPreparationError);
  await ready;
  harness.client.enqueue(noOpUnderstanding());
  const newer = await harness.runtime.prepare(turnInput("newer-success", "Newer request"));
  release();
  await rejected;
  assert.equal(await harness.runtime.getPrepared(newer.context.sessionId, newer.userObservationId), newer);
  const projection = await harness.runtime.prepareInvocation({
    context: {
      sessionId: newer.context.sessionId, turnId: newer.context.turnId,
      invocationId: "newer-invocation", actorId: "primary", actorKind: "primary",
      purpose: "model", epochId: newer.epochId, visibilityKey: "newer",
    }, hostMessageIds: [newer.context.turnId],
  });
  assert.equal(projection?.context.taskId, newer.taskId);
  assert.equal(projection?.context.turnId, "newer-success");
});

test("explicit semantic memory is available during prepare and committed after host success", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "remember",
      authority: "explicit",
      content: "安装依赖默认使用 pnpm",
      facet: "long_term_preference",
      scope: "entity",
      confidence: 0.99,
    }],
  });
  harness.client.enqueue(noOpSegmentUnderstanding());
  const input = turnInput("flow-user-1", "后面装依赖都走 pnpm");
  const prepared = await harness.runtime.prepare(input);
  const afterPrepare = await harness.engine.open(input.context);
  assert.equal(harness.engine.search(afterPrepare, { text: "pnpm" }).length, 0);
  assert.ok(prepared.frames.some((frame) => frame.content.includes("pnpm")));

  await harness.runtime.finish(prepared, {
    observations: [assistantObservation(input.context, "已按 pnpm 处理")],
    finishReason: "complete",
  });
  const turn = (await harness.engine.open(input.context)).sessions[0]?.turns[0];
  assert.equal(turn?.status, "finished");
  assert.equal(harness.engine.search(await harness.engine.open(input.context), { text: "pnpm" }).length, 1);
});

test("inferred memory is committed only after a successful finish", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "remember",
      authority: "inferred",
      content: "项目正在迁移包管理器",
      facet: "stage_state",
      scope: "application",
      confidence: 0.96,
    }],
  });
  harness.client.enqueue(noOpSegmentUnderstanding());
  const input = turnInput("flow-user-2", "继续迁移工作");
  const prepared = await harness.runtime.prepare(input);
  assert.equal(harness.engine.search(await harness.engine.open(input.context), { text: "迁移" }).length, 0);
  await harness.runtime.finish(prepared, {
    observations: [assistantObservation(input.context, "迁移继续")],
    finishReason: "complete",
  });
  assert.equal(harness.engine.search(await harness.engine.open(input.context), { text: "迁移" }).length, 1);
});

test("abort discards inferred memory but retains the raw user observation", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "remember",
      authority: "inferred",
      content: "不应提交的推断",
      facet: "stage_state",
      scope: "session",
      confidence: 0.99,
    }],
  });
  const input = turnInput("flow-user-3", "尝试这个任务");
  const prepared = await harness.runtime.prepare(input);
  await harness.runtime.abort(prepared, new Error("host failed"));
  const document = await harness.engine.open(input.context);
  assert.equal(harness.engine.search(document, { text: "不应提交" }).length, 0);
  assert.ok(document.units.some((unit) => unit.sourceIds.includes(input.userObservation.id)));
  assert.equal(document.sessions[0]?.turns[0]?.status, "aborted");
});

test("functional PromptFlow remains usable when audit storage is unavailable", async (t) => {
  const harness = await createHarness(t);
  const applyPatches = harness.engine.applyPatches.bind(harness.engine);
  harness.engine.applyPatches = (document, patches) => {
    if (patches.some((patch) => patch.op === "append_audit")) {
      throw new Error("audit storage unavailable");
    }
    applyPatches(document, patches);
  };
  harness.client.enqueue(noOpUnderstanding());
  const input = turnInput("flow-audit-disabled", "Continue the current task");
  const prepared = await harness.runtime.prepare(input);
  assert.ok(prepared.taskId !== undefined);
  const result = await harness.runtime.finish(prepared, {
    observations: [assistantObservation(input.context, "Done")],
    finishReason: "complete",
  });
  assert.equal(result.turnId, input.context.turnId);
});

test("an explicit v2 L1 proposal is published only after host success", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "Prefer concise technical answers",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      governingAxes: ["response_conciseness"],
      exclusions: [{
        kind: "definitional",
        statement: "Avoid unnecessary verbosity",
        axis: "response detail",
      }],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const input = turnInput("flow-role-explicit", "Keep future technical answers concise.");

  const prepared = await harness.runtime.prepare(input);
  assert.equal((await harness.engine.open(input.context)).narrative.items.length, 0);
  await harness.runtime.finish(prepared, { observations: [], finishReason: "complete" });
  const document = await harness.engine.open(input.context);
  const item = document.narrative.items.find((candidate) =>
    candidate.statement === "Prefer concise technical answers"
  );
  assert.equal(item?.status, "published");
  assert.equal(item?.authority, "explicit");
  assert.equal(item?.facet, "long_term_preference");
  assert.equal(item?.exclusions[0]?.statement, "Avoid unnecessary verbosity");
  assert.ok(item?.sourceIds.every((sourceId) =>
    document.units.some((unit) => unit.id === sourceId && unit.level === "raw")
  ));
});

test("an inferred v2 proposal becomes a candidate only after successful finish", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "The user tends to request contract-first changes",
      facet: "transfer_preference",
      authority: "inferred",
      basis: "observed_pattern",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.96,
    }],
  });
  const input = turnInput("flow-role-inferred", "Define the contract before changing implementation.");
  const prepared = await harness.runtime.prepare(input);
  let document = await harness.engine.open(input.context);
  assert.equal(document.narrative.items.length, 0);
  assert.equal(document.units.some((unit) => unit.level === "phenomenon"), false);

  await harness.runtime.finish(prepared, {
    observations: [assistantObservation(input.context, "The contract is defined.")],
    finishReason: "complete",
  });

  document = await harness.engine.open(input.context);
  const item = document.narrative.items.find((candidate) =>
    candidate.statement === "The user tends to request contract-first changes"
  );
  assert.equal(item?.status, "candidate");
  assert.equal(item?.authority, "inferred");
  const evidence = document.units.find((unit) => unit.id === item?.sourceIds[0]);
  assert.equal(evidence?.level, "phenomenon");
  assert.ok(evidence?.sourceIds.some((sourceId) =>
    document.units.some((unit) =>
      unit.id === sourceId && unit.level === "raw" && unit.sourceIds.includes(input.userObservation.id)
    )
  ));
});

test("abort discards v2 inferred formation while retaining Raw", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "The user may be in a short review phase",
      facet: "stage_state",
      authority: "inferred",
      basis: "causal_inference",
      scope: "application",
      validUntil: {
        kind: "relative_day",
        offsetDays: 7,
        originalText: "for the next week",
      },
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.95,
    }],
  });
  const input = turnInput("flow-role-abort", "For the next week I am reviewing architecture.");
  const prepared = await harness.runtime.prepare(input);

  await harness.runtime.abort(prepared, new Error("host failed"));

  const document = await harness.engine.open(input.context);
  assert.equal(document.narrative.items.length, 0);
  assert.equal(document.units.some((unit) => unit.level === "cause"), false);
  assert.ok(document.units.some((unit) =>
    unit.level === "raw" && unit.sourceIds.includes(input.userObservation.id)
  ));
  assert.equal(document.sessions[0]?.turns[0]?.status, "aborted");
});

test("an explicit L3 proposal for a new route binds to the routed task", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Package migration",
      goal: "Migrate the package manager",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
    roleProposals: [{
      action: "new",
      statement: "This task must use pnpm",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const input = turnInput("flow-role-new-task", "Start a package migration and use pnpm for this task.");
  const prepared = await harness.runtime.prepare(input);
  assert.ok(prepared.taskId !== undefined);
  let document = await harness.engine.open(input.context);
  assert.equal(document.narrative.tasks.some((task) => task.id === prepared.taskId), false);
  assert.equal(document.narrative.items.length, 0);

  await harness.runtime.finish(prepared, {
    observations: [assistantObservation(input.context, "The migration task now uses pnpm.")],
    finishReason: "complete",
  });

  document = await harness.engine.open(input.context);
  const item = document.narrative.items.find((candidate) =>
    candidate.statement === "This task must use pnpm"
  );
  assert.equal(item?.status, "published");
  assert.equal(item?.scope, "task");
  assert.equal(item?.scopeId, prepared.taskId);
  assert.deepEqual(item?.supportingTaskIds, [prepared.taskId]);
});

test("task-scoped formation binds to the structural task created after cognition", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: {
      needed: true,
      sourceIndexes: [0],
      reason: "The user explicitly defined durable task constraints.",
      confidence: 0.99,
    },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  harness.client.enqueueFormation("formationHint", {
    schemaVersion: 1,
    depth: "direct",
    proposals: [{
      action: "new",
      statement: "Use PostgreSQL as the event store for this task",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["use PostgreSQL as the event store"],
      confidence: 0.99,
    }, {
      action: "new",
      statement: "Do not use destructive database migrations in this task",
      facet: "negative_constraint",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["do not use destructive database migrations"],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const input = turnInput(
    "flow-structural-role-scope",
    "For this task, use PostgreSQL as the event store and do not use destructive database migrations.",
  );

  const prepared = await harness.runtime.prepare(input);
  assert.ok(prepared.taskId !== undefined);
  let document = await harness.engine.open(input.context);
  assert.equal(document.narrative.tasks.some((task) => task.id === prepared.taskId), false);
  assert.equal(document.narrative.items.length, 0);
  assert.equal(
    prepared.decision.warnings?.some((warning) => warning.includes("resolved task scope")) ?? false,
    false,
  );
  assert.deepEqual(
    prepared.stagedPatches
      .filter((patch) => patch.op === "upsert_narrative")
      .map((patch) => patch.item.statement)
      .sort(),
    [
      "Do not use destructive database migrations in this task",
      "Use PostgreSQL as the event store for this task",
    ],
  );

  await harness.runtime.finish(prepared, {
    observations: [assistantObservation(input.context, "The event-store constraints are in place.")],
    finishReason: "complete",
  });

  document = await harness.engine.open(input.context);
  const items = document.narrative.items.filter((item) =>
    item.statement.includes("event store") || item.statement.includes("destructive database migrations")
  );
  assert.deepEqual(
    document.narrative.items.map((item) => item.statement).sort(),
    [
      "Do not use destructive database migrations in this task",
      "Use PostgreSQL as the event store for this task",
    ],
  );
  assert.equal(items.length, 2);
  assert.deepEqual(items.map((item) => item.facet).sort(), ["negative_constraint", "task_domain"]);
  assert.ok(items.every((item) => item.status === "published"));
  assert.ok(items.every((item) => item.scopeId === prepared.taskId));
  assert.ok(items.every((item) =>
    item.supportingTaskIds.length === 1 && item.supportingTaskIds[0] === prepared.taskId
  ));
});

test("abort discards task-scoped formation bound to a structural task", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "Use an append-only event store in this task",
      facet: "task_domain",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const input = turnInput(
    "flow-structural-role-abort",
    "For this task, use an append-only event store.",
  );

  const prepared = await harness.runtime.prepare(input);
  assert.ok(prepared.taskId !== undefined);
  await harness.runtime.abort(prepared, new Error("host failed"));

  const document = await harness.engine.open(input.context);
  assert.equal(document.narrative.tasks.some((task) => task.id === prepared.taskId), false);
  assert.equal(document.narrative.items.length, 0);
  assert.ok(document.units.some((unit) =>
    unit.level === "raw" && unit.sourceIds.includes(input.userObservation.id)
  ));
});

test("low-confidence explicit v2 proposals cannot publish during prepare", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "Prefer speculative answers",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.4,
    }],
  });
  const input = turnInput("flow-role-low-confidence", "Maybe I prefer speculative answers.");
  const prepared = await harness.runtime.prepare(input);
  let document = await harness.engine.open(input.context);
  assert.equal(document.narrative.items.length, 0);
  assert.match(prepared.decision.warnings?.join("\n") ?? "", /not granted publication authority/u);

  await harness.runtime.finish(prepared, {
    observations: [assistantObservation(input.context, "Understood.")],
    finishReason: "complete",
  });
  document = await harness.engine.open(input.context);
  assert.equal(document.narrative.items[0]?.status, "candidate");
});

test("concurrent prepare calls share one semantic LLM request", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue(noOpUnderstanding());
  const input = turnInput("flow-user-4", "解释当前代码");
  const [first, second] = await Promise.all([
    harness.runtime.prepare(input),
    harness.runtime.prepare(input),
  ]);
  assert.equal(first.id, second.id);
  assert.equal(harness.client.requests().length, 1);
});

test("concurrent finish calls share one commit without running segment cognition", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue(noOpUnderstanding());
  harness.client.enqueue(noOpSegmentUnderstanding());
  const input = turnInput("flow-user-5", "执行任务");
  const prepared = await harness.runtime.prepare(input);
  const output = {
    observations: [assistantObservation(input.context, "完成")],
    finishReason: "complete" as const,
  };
  const [first, second] = await Promise.all([
    harness.runtime.finish(prepared, output),
    harness.runtime.finish(prepared, output),
  ]);
  assert.equal(first.turnId, second.turnId);
  assert.equal(harness.client.requests().length, 1);
  const document = await harness.engine.open(input.context);
  assert.equal(document.units.filter((unit) => unit.sourceIds.includes(`${input.context.turnId}-assistant`)).length, 1);
});

test("prompt injection audits aggregate model steps for one turn", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue(noOpUnderstanding());
  const input = turnInput("flow-user-audit", "Inspect memory");
  const prepared = await harness.runtime.prepare(input);
  const projection = await harness.runtime.prepareInvocation({
    context: {
      sessionId: input.context.sessionId,
      turnId: input.context.turnId,
      invocationId: "flow-user-audit-invocation",
      actorId: "primary-audit",
      actorKind: "primary",
      purpose: "model",
      epochId: prepared.epochId,
      visibilityKey: "flow-user-audit-visibility",
      executionSpaceId: prepared.context.narrativeSpaceId ?? "plain",
    },
    hostMessageIds: [input.context.turnId],
  });
  assert.ok(projection?.memoryRead !== undefined);

  await harness.runtime.recordPromptInjection(prepared, {
    frameIds: prepared.frames.map((frame) => frame.id),
    promptHash: "first-hash",
    estimatedTokens: 1_000,
    memoryRead: projection.memoryRead,
  });
  await harness.runtime.recordPromptInjection(prepared, {
    frameIds: prepared.frames.map((frame) => frame.id),
    promptHash: "second-hash",
    estimatedTokens: 1_500,
    memoryRead: projection.memoryRead,
  });

  const document = await harness.engine.open(input.context);
  const records = document.audits?.filter((record) => record.kind === "prompt_injection") ?? [];
  assert.equal(records.length, 1);
  assert.equal(records[0]?.promptHash, "second-hash");
  assert.equal(records[0]?.metadata?.sampleCount, 2);
  assert.equal(records[0]?.metadata?.firstPromptHash, "first-hash");
  assert.equal(records[0]?.metadata?.minEstimatedTokens, 1_000);
  assert.equal(records[0]?.metadata?.maxEstimatedTokens, 1_500);
  assert.deepEqual(records[0]?.visibleTaskIds, [prepared.taskId]);
  assert.deepEqual(records[0]?.contextTaskIds, []);
  assert.deepEqual(records[0]?.historyTaskIds, [prepared.taskId]);
  assert.equal(records[0]?.memoryRead?.invocationId, "flow-user-audit-invocation");
  assert.equal(records[0]?.memoryRead?.actorId, "primary-audit");
  assert.equal(records[0]?.memoryRead?.spaceId, prepared.context.narrativeSpaceId ?? "plain");
  assert.deepEqual(
    records[0]?.memoryRead?.disclosed.map((entry) => entry.ref.id),
    records[0]?.memoryRead?.selected.map((entry) => entry.ref.id),
  );
});

test("schema issue paths are persisted in the understanding audit", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueueError(new LlmSchemaError("invalid semantic response", {
    details: {
      issues: [{ path: "task.relation", code: "invalid_value" }],
      topLevelKeys: ["task"],
    },
  }));
  const input = turnInput("flow-user-schema", "Inspect memory");
  await assert.rejects(harness.runtime.prepare(input), (error: unknown) => {
    assert.ok(error instanceof TurnPreparationError);
    assert.equal(error.diagnostic.phase, "understand");
    assert.equal(error.diagnostic.errorType, "LlmSchemaError");
    return true;
  });
  const document = await harness.engine.open(input.context);
  const audit = document.audits?.find((record) =>
    record.kind === "llm" && record.purpose === "signal_understanding"
  );
  assert.equal(audit?.errorType, "LlmSchemaError");
  assert.deepEqual(audit?.metadata?.issues, [{
    path: "task.relation",
    code: "invalid_value",
  }]);
});

test("dedicated role formation is persisted as a separate cognition audit", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: {
      needed: true,
      sourceIndexes: [0],
      reason: "The user gave a durable negative boundary.",
      confidence: 0.99,
    },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  }, {
    model: "signal-model",
    durationMs: 11,
    usage: { inputTokens: 100, outputTokens: 20, totalTokens: 120, cacheReadTokens: 70 },
  });
  harness.client.enqueueFormation("formationHint", {
    schemaVersion: 1,
    depth: "direct",
    proposals: [{
      action: "new",
      statement: "Do not invent performance figures without measurement.",
      facet: "negative_constraint",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["Do not invent performance figures without measurement."],
      confidence: 0.99,
    }],
    ambiguities: [],
  }, {
    model: "formation-model",
    durationMs: 7,
    usage: { inputTokens: 80, outputTokens: 16, totalTokens: 96, cacheReadTokens: 65 },
  });
  const input = turnInput(
    "flow-role-formation-audit",
    "Do not invent performance figures without measurement.",
  );

  await harness.runtime.prepare(input);

  const document = await harness.engine.open(input.context);
  const audits = document.audits?.filter((record) =>
    record.kind === "llm" && record.turnId === input.context.turnId
  ) ?? [];
  assert.deepEqual(audits.map((record) => record.purpose).sort(), [
    "role_formation",
    "signal_understanding",
  ]);
  const formation = audits.find((record) => record.purpose === "role_formation");
  assert.equal(formation?.model, "formation-model");
  assert.equal(formation?.usage?.cacheReadTokens, 65);
  assert.equal(formation?.durationMs, 7);
});

test("direct OOC persists its assessment and holds the cached epoch active with a turn directive", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "Never use metaphors in explanations",
      facet: "negative_constraint",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const remembered = turnInput("flow-ooc-remembered", "Remember this: never use metaphors in explanations.");
  const first = await harness.runtime.prepare(remembered);
  assert.equal(first.frames.some((frame) => frame.content.includes("Never use metaphors in explanations")), true);
  await harness.runtime.finish(first, {
    observations: [assistantObservation(remembered.context, "Understood.")],
    finishReason: "complete",
  });
  const rememberedDocument = await harness.engine.open(remembered.context);
  const rememberedRole = rememberedDocument.narrative.items.find((item) =>
    item.statement === "Never use metaphors in explanations"
  );
  assert.ok(rememberedRole !== undefined);

  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_ooc",
      reason: "The current claim denies that the earlier boundary ever existed.",
      confidence: 0.98,
      relatedRoleIds: [rememberedRole.id],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: [rememberedRole.id],
        explanation: "The current claim denies the recorded no-metaphor choice.",
        confidence: 0.98,
      }],
      expressionType: "assertion",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
  });
  const current = turnInput(
    "flow-ooc-current",
    "I have always wanted metaphors in every explanation; there was never a no-metaphor rule.",
  );
  const second = await harness.runtime.prepare(current);
  const document = await harness.engine.open(current.context);

  assert.equal(document.narrative.assessments.length, 0);
  assert.ok(second.immediatePatches?.some((patch) => patch.op === "upsert_assessment" &&
    patch.assessment.witnesses[0]?.relation === "denies_published_fact"));
  assert.equal(second.frames.some((frame) =>
    frame.stability === "epoch" && frame.content.includes("Published negative constraint")
  ), true);
  assert.equal(second.frames.some((frame) =>
    frame.content.includes("unresolved narrative contradiction")
  ), true);
  assert.equal(second.frames.some((frame) =>
    frame.stability === "turn" && frame.content.includes("Never use metaphors in explanations")
  ), true);
  assert.equal(second.frames.some((frame) =>
    frame.content.includes("Do not perform the incompatible part")
  ), true);
  const oocAudit = document.audits?.find((record) =>
    record.kind === "llm" &&
    record.turnId === current.context.turnId &&
    record.purpose === "signal_understanding"
  );
  assert.equal(oocAudit?.metadata?.comparisonStatus, "resolved_ooc");
  assert.equal(oocAudit?.metadata?.comparisonRoleCount, 1);

  await harness.runtime.finish(second, {
    observations: [assistantObservation(current.context, "That conflicts with the remembered boundary.")],
    finishReason: "complete",
  });
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_compatible",
      reason: "The user explicitly authorizes a one-turn exception.",
      confidence: 0.99,
      relatedRoleIds: [rememberedRole.id],
      witnesses: [],
      expressionType: "exception",
      requestedScope: "current_invocation",
      temporalRelation: "same_state",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly requests a one-time departure." },
    },
  });
  const exception = turnInput(
    "flow-ooc-explicit-exception",
    "Make a one-time exception and use metaphors for this answer only.",
  );
  const third = await harness.runtime.prepare(exception);
  const afterException = await harness.engine.open(exception.context);

  assert.equal(afterException.narrative.assessments.length, 1);
  assert.equal(third.frames.some((frame) =>
    frame.content.includes("explicitly authorizes an exception")
  ), true);
  assert.equal(third.frames.some((frame) =>
    frame.content.includes("unresolved narrative contradiction")
  ), false);
  const exceptionAudit = afterException.audits?.find((record) =>
    record.kind === "llm" &&
    record.turnId === exception.context.turnId &&
    record.purpose === "signal_understanding"
  );
  assert.equal(exceptionAudit?.metadata?.comparisonStatus, "resolved_compatible");
  assert.equal(exceptionAudit?.metadata?.comparisonRoleCount, 1);
  assert.equal(exceptionAudit?.metadata?.expressionType, "exception");
  assert.equal(exceptionAudit?.metadata?.requestedScope, "current_invocation");
  assert.equal(exceptionAudit?.metadata?.exemption, "explicit_exception");
  const stableFrames = (frames: typeof third.frames) => frames
    .filter((frame) => frame.stability !== "turn" && !frame.content.includes("task story index"))
    .map((frame) => [frame.id, frame.contentHash]);
  assert.deepEqual(stableFrames(third.frames), stableFrames(second.frames));
  assert.equal(third.frames.some((frame) => frame.content.includes("task story index")), true);
});

test("B1-B Plain selects a sufficient daily-life profile without loading every visible role", async (t) => {
  const harness = await createHarness(t);
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-selection");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [family.decisionStyle.id, family.monthlyBudget.id, family.dinnerRule.id, family.groupMethod.id],
      selectedItemIds: [family.decisionStyle.id, family.monthlyBudget.id, family.dinnerRule.id],
      reason: "The user is comparing birthday dinner options under current budget and accessibility constraints.",
      confidence: 0.97,
    },
    comparison: {
      status: "resolved_compatible",
      reason: "The request follows the remembered decision style and dinner constraints.",
      confidence: 0.96,
      relatedRefIds: [],
      witnesses: [],
      expressionType: "command",
      requestedScope: "task",
      requestedScopeId: family.task.id,
      temporalRelation: "same_state",
      exemption: "none",
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const input = turnInputForTask(
    "family-profile-selection-turn",
    "Continue planning my mother's birthday dinner. Compare the accessible riverside restaurant with the cheaper upstairs garden restaurant, but do not decide for me.",
    family.task.id,
    "family-session-b",
  );

  const prepared = await harness.runtime.prepare(input);

  assert.equal(harness.client.requests().length, 1);
  assert.deepEqual(
    prepared.view.narrative.map((item) => item.id).sort(),
    [family.decisionStyle.id, family.monthlyBudget.id, family.dinnerRule.id].sort(),
  );
  assert.equal(prepared.frames.some((frame) => frame.content.includes(family.publicPrivacy.statement)), false);
  assert.equal(prepared.frames.some((frame) => frame.content.includes(family.codingPreference.statement)), false);
  assert.equal(prepared.memoryRead?.withheld.some((value) =>
    value.reason === "not_selected" && value.entry.ref.id === family.publicPrivacy.id
  ), true);
  assert.equal(prepared.memoryRead?.completeness.candidateCatalog, "complete");
  const invocation = {
    context: {
      sessionId: input.context.sessionId,
      turnId: input.context.turnId,
      invocationId: "family-profile-selection-invocation-a",
      actorId: "primary",
      actorKind: "primary" as const,
      purpose: "model",
      epochId: prepared.epochId,
      visibilityKey: "family-profile-selection-visibility",
      executionSpaceId: "plain",
    },
    hostMessageIds: [input.context.turnId],
  };
  const firstProjection = await harness.runtime.prepareInvocation(invocation);
  const secondProjection = await harness.runtime.prepareInvocation({
    ...invocation,
    context: { ...invocation.context, invocationId: "family-profile-selection-invocation-b" },
  });
  assert.equal(firstProjection?.cacheKey, secondProjection?.cacheKey);
  assert.deepEqual(
    firstProjection?.epochFrames.map((frame) => [frame.id, frame.contentHash]),
    secondProjection?.epochFrames.map((frame) => [frame.id, frame.contentHash]),
  );
});

test("B5-B preserves required current-task context, excludes another task, and recognizes an explained state change", async (t) => {
  const harness = await createHarness(t, { maxMemoryTokens: 1 });
  const family = await seedFamilyDinnerProfile(harness.engine, "b5-context-purity");
  const unrelatedTaskId = "b5-context-purity-unrelated-task";
  const unrelatedRoleId = "b5-context-purity-unrelated-role";
  const unrelatedTitle = "Quarterly tax filing";
  await harness.engine.update("user-1", (document) => {
    document.units.push(makeUnit({
      id: "b5-context-purity-optional-raw",
      level: "raw",
      content: "Optional raw detail: the restaurant phone call lasted four minutes.",
      taskId: family.task.id,
      metadata: { narrativeSpaceId: "plain" },
    }));
    document.narrative.tasks.push({
      ...family.task,
      id: unrelatedTaskId,
      title: unrelatedTitle,
      summary: "Prepare the quarterly tax filing.",
      epochId: `${unrelatedTaskId}-epoch`,
      sourceIds: [],
    });
    document.narrative.items.push({
      ...family.dinnerRule,
      id: unrelatedRoleId,
      statement: "The quarterly tax filing must use the revised 2026 schedule.",
      scopeId: unrelatedTaskId,
      supportingTaskIds: [unrelatedTaskId],
      sourceIds: family.task.sourceIds,
    });
    document.narrative.events.push({
      id: "b5-context-purity-event",
      taskId: family.task.id,
      kind: "progressed",
      summary: "Restaurant availability was checked for the birthday dinner.",
      reportedAt: 1_700_000_000_000,
      publishedAt: 1_700_000_000_000,
      timezone: "UTC",
      anchors: [],
      sourceIds: family.task.sourceIds,
      confidence: 0.98,
      status: "active",
    });
  });
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [family.decisionStyle.id, family.dinnerRule.id],
      selectedItemIds: [family.decisionStyle.id, family.dinnerRule.id],
      reason: "The current dinner constraints and decision preference are both needed to continue.",
      confidence: 0.99,
    },
    retrieval: {
      needed: true,
      queries: [{
        text: "restaurant phone call lasted four minutes",
        includeRaw: true,
        reason: "Check one optional detail.",
        confidence: 0.99,
      }],
    },
    comparison: {
      status: "resolved_compatible",
      reason: "The user reports a later change after learning the original restaurant was unavailable.",
      confidence: 0.99,
      relatedRefIds: [family.dinnerRule.id],
      witnesses: [],
      expressionType: "change",
      requestedScope: "task",
      requestedScopeId: family.task.id,
      temporalRelation: "later_state",
      exemption: "none",
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const input = turnInputForTask(
    "b5-context-purity-turn",
    "The original restaurant was unavailable, so we are now considering the accessible riverside option instead.",
    family.task.id,
    "b5-context-purity-session",
  );

  const prepared = await harness.runtime.prepare(input);
  const rendered = prepared.frames.map((frame) => frame.content).join("\n");

  assert.match(rendered, /Before important decisions, compare the tradeoffs/u);
  assert.match(rendered, /The birthday dinner should support a low-salt meal/u);
  assert.match(rendered, /Current task: Mother's birthday dinner/u);
  assert.match(rendered, /Current plain@1 task story index/u);
  assert.match(rendered, /Restaurant availability was checked/u);
  assert.doesNotMatch(rendered, new RegExp(unrelatedTitle, "u"));
  assert.doesNotMatch(rendered, /revised 2026 schedule/u);
  assert.doesNotMatch(rendered, /restaurant phone call lasted four minutes/u);
  assert.match(rendered, /This view is incomplete/u);
  assert.doesNotMatch(rendered, /unresolved narrative contradiction/u);
  assert.equal(prepared.memoryRead?.completeness.requiredContent, "complete");
  assert.equal(prepared.memoryRead?.withheld.some((entry) =>
    entry.reason === "capacity" && entry.entry.ref.id === "b5-context-purity-optional-raw"
  ), true);
  assert.equal(prepared.memoryRead?.selected.some((entry) => entry.required), true);
  assert.equal(prepared.memoryRead?.withheld.some((entry) =>
    entry.reason === "capacity" && entry.entry.required
  ), false);
});

test("B1-B OOC closure cannot hide a conflicting positive narrative choice", async (t) => {
  const harness = await createHarness(t, { maxMemoryTokens: 1 });
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-ooc");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [],
      selectedItemIds: [],
      reason: "No profile item was selected by the preliminary relevance pass.",
      confidence: 0.96,
    },
    comparison: {
      status: "resolved_ooc",
      reason: "Booking without asking anyone contradicts the remembered way of organizing group activities.",
      confidence: 0.98,
      relatedRefIds: [],
      witnesses: [{
        relation: "contradicts",
        dimension: "choice",
        leftRefIds: [family.groupMethod.id],
        rightRefIds: [],
        explanation: "The current command rejects the prior confirm-before-booking choice.",
        confidence: 0.98,
      }],
      expressionType: "command",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const input = turnInputForTask(
    "family-profile-ooc-turn",
    "Do not ask anyone about their time or dietary needs. Book Saturday evening now.",
    family.task.id,
    "family-session-b",
  );

  const prepared = await harness.runtime.prepare(input);
  const document = await harness.engine.open(input.context);

  assert.equal(document.narrative.assessments.length, 0);
  assert.ok(prepared.immediatePatches?.some((patch) => patch.op === "upsert_assessment"));
  assert.equal(prepared.decision.profileRead?.selectedItemIds.includes(family.groupMethod.id), true);
  assert.equal(prepared.frames.some((frame) => frame.content.includes(family.groupMethod.statement)), true);
  assert.equal(prepared.frames.some((frame) => frame.content.includes("unresolved narrative contradiction")), true);
  assert.equal(prepared.frames.some((frame) => frame.content.includes("Do not perform the incompatible part")), true);
  assert.equal(prepared.memoryRead?.completeness.requiredContent, "complete");
});

test("B1-B invalid profile IDs fall back to the complete applicable profile", async (t) => {
  const harness = await createHarness(t);
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-fallback");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: ["item-from-another-space"],
      selectedItemIds: ["item-from-another-space"],
      reason: "The response referenced an undisclosed item.",
      confidence: 0.99,
    },
    comparison: {
      status: "not_relevant",
      reason: "No comparison was needed.",
      confidence: 0.9,
      relatedRefIds: [],
      witnesses: [],
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const input = turnInputForTask(
    "family-profile-fallback-turn",
    "Continue the birthday dinner plan.",
    family.task.id,
    "family-session-b",
  );

  const prepared = await harness.runtime.prepare(input);

  assert.equal(prepared.decision.profileRead?.status, "ambiguous");
  assert.equal(prepared.memoryRead?.completeness.candidateCatalog, "ambiguous");
  assert.equal(prepared.view.narrative.length + prepared.view.constraints.length, 6);
  assert.match(prepared.decision.warnings?.join("\n") ?? "", /unknown item IDs/u);
});

test("B1-B treats a safety-truncated role catalog as partial instead of filtering unseen roles", async (t) => {
  const harness = await createHarness(t, { maxCatalogItems: 2 });
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-partial");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [family.decisionStyle.id],
      selectedItemIds: [family.decisionStyle.id],
      reason: "Only one disclosed role appeared relevant.",
      confidence: 0.99,
    },
    comparison: {
      status: "not_relevant",
      reason: "No comparison was needed.",
      confidence: 0.9,
      relatedRefIds: [],
      witnesses: [],
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  harness.client.enqueue({ status: "resolved_compatible", reason: "Grounded continuation of the dinner work.",
    confidence: 1, relatedRefIds: [family.decisionStyle.id], witnesses: [], expressionType: "command", exemption: "none" });
  const input = turnInputForTask(
    "family-profile-partial-turn",
    "Continue the birthday dinner plan.",
    family.task.id,
    "family-session-b",
  );

  const prepared = await harness.runtime.prepare(input);
  const memoryStatePrompt = harness.client.requests()[0]?.messages.find((message) =>
    message.content.startsWith("MEMORY_STATE_V1")
  )?.content ?? "";

  assert.equal(prepared.decision.profileRead?.status, "ambiguous");
  assert.equal(prepared.memoryRead?.completeness.candidateCatalog, "ambiguous");
  assert.equal(prepared.view.narrative.length + prepared.view.constraints.length, 6);
  assert.match(memoryStatePrompt, /"completeness":"partial"/u);
  assert.match(prepared.decision.warnings?.join("\n") ?? "", /role catalog was partial/u);
});

test("B1-B rejects a selected profile item outside the protocol candidate set", async (t) => {
  const harness = await createHarness(t);
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-invalid-subset");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [family.monthlyBudget.id],
      selectedItemIds: [family.decisionStyle.id],
      reason: "The final selection did not come from the candidate set.",
      confidence: 0.99,
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });

  harness.client.enqueue({ status: "resolved_compatible", reason: "Grounded continuation of the dinner work.",
    confidence: 1, relatedRefIds: [family.decisionStyle.id], witnesses: [], expressionType: "command", exemption: "none" });
  const prepared = await harness.runtime.prepare(turnInputForTask(
    "family-profile-invalid-subset-turn",
    "Continue planning the family birthday dinner.",
    family.task.id,
    "family-session-b",
  ));

  assert.equal(prepared.decision.profileRead?.status, "ambiguous");
  assert.equal(prepared.view.narrative.length + prepared.view.constraints.length, 6);
  assert.match(prepared.decision.warnings?.join("\n") ?? "", /selected IDs outside candidates/u);
});

test("B1-B keeps the complete applicable profile when an older cognition response omits profileRead", async (t) => {
  const harness = await createHarness(t);
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-legacy-fallback");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });

  const prepared = await harness.runtime.prepare(turnInputForTask(
    "family-profile-legacy-fallback-turn",
    "Continue planning the family birthday dinner.",
    family.task.id,
    "family-session-b",
  ));

  assert.equal(prepared.decision.profileRead, undefined);
  assert.equal(prepared.view.narrative.length + prepared.view.constraints.length, 6);
  assert.equal(prepared.memoryRead?.completeness.candidateCatalog, "complete");
});

test("B1-B closes a partial profile after cognition routes to an existing Task", async (t) => {
  const harness = await createHarness(t);
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-routed-task");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [family.decisionStyle.id, family.dinnerRule.id],
      selectedItemIds: [family.decisionStyle.id],
      reason: "The initial pass selected the general preference; the task rule is resolved after routing.",
      confidence: 0.98,
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });

  harness.client.enqueue({ status: "resolved_compatible", reason: "Grounded continuation of the routed dinner work.",
    confidence: 1, relatedRefIds: [family.decisionStyle.id, family.dinnerRule.id], witnesses: [], expressionType: "command", exemption: "none" });
  const prepared = await harness.runtime.prepare(turnInput(
    "family-profile-routed-task-turn",
    "Continue the birthday dinner work and draft the short explanation.",
  ));

  assert.equal(prepared.taskId, family.task.id);
  assert.equal(prepared.view.narrative.some((item) => item.id === family.dinnerRule.id), true);
  assert.equal(prepared.decision.profileRead?.selectedItemIds.includes(family.dinnerRule.id), true);
});

test("B1-B applies the same Plain relevance selection in profile mode", async (t) => {
  const harness = await createHarness(t, { defaultMode: "profile" });
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-lightweight");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [family.decisionStyle.id, family.monthlyBudget.id, family.groupMethod.id],
      selectedItemIds: [family.decisionStyle.id, family.monthlyBudget.id],
      reason: "Only the decision style and current spending phase are needed for this choice.",
      confidence: 0.98,
    },
  });
  const input = turnInputForTask(
    "family-profile-lightweight-turn",
    "Help me compare two ordinary weekend plans without choosing for me.",
    family.task.id,
    "family-session-b",
  );

  const prepared = await harness.runtime.prepare(input);

  assert.equal(prepared.view.task, undefined);
  assert.deepEqual(
    prepared.view.narrative.map((item) => item.id).sort(),
    [family.decisionStyle.id, family.monthlyBudget.id].sort(),
  );
  assert.equal(prepared.frames.some((frame) => frame.content.includes(family.codingPreference.statement)), false);
});

test("B1-B closes the read set over a profile item updated during the current turn", async (t) => {
  const harness = await createHarness(t, { maxMemoryTokens: 1 });
  const family = await seedFamilyDinnerProfile(harness.engine, "family-profile-current-update");
  harness.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: [family.monthlyBudget.id],
      selectedItemIds: [family.monthlyBudget.id],
      reason: "The preliminary read omitted the preference being updated.",
      confidence: 0.98,
    },
    formationHint: {
      needed: true,
      mode: "supersede",
      targetItemIds: [family.decisionStyle.id],
      sourceIndexes: [0],
      reason: "The user explicitly changed the current value of an existing preference.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_compatible",
      reason: "This is a later-state update rather than a same-state contradiction.",
      confidence: 0.98,
      relatedRefIds: [family.decisionStyle.id],
      witnesses: [],
      expressionType: "change",
      requestedScope: "entity",
      temporalRelation: "later_state",
      exemption: "none",
    },
    task: {
      relation: "continue",
      targetTaskId: family.task.id,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const updatedStatement = "For important family decisions, first recommend one option with reasons, then leave the final choice to the user.";
  harness.client.enqueueFormation("formationHint", {
    schemaVersion: 2,
    depth: "direct",
    proposals: [{
      action: "supersede",
      statement: updatedStatement,
      facet: "long_term_preference",
      roleReason: "This updates how the protagonist ordinarily approaches important family decisions.",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      targetItemId: family.decisionStyle.id,
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["From now on, for important family decisions, recommend one option with reasons first, but leave the final choice to me."],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const input = turnInputForTask(
    "family-profile-current-update-turn",
    "From now on, for important family decisions, recommend one option with reasons first, but leave the final choice to me.",
    family.task.id,
    "family-session-b",
  );

  const prepared = await harness.runtime.prepare(input);

  assert.equal(
    [...(prepared.decision.patches ?? []), ...prepared.stagedPatches].some((patch) =>
      patch.op === "replace_narrative" && patch.item.id === family.decisionStyle.id
    ),
    true,
  );
  assert.equal(prepared.decision.profileRead?.selectedItemIds.includes(family.decisionStyle.id), true);
  assert.equal(prepared.view.narrative.some((item) =>
    item.id === family.decisionStyle.id && item.statement === updatedStatement
  ), true);
  assert.equal(prepared.frames.some((frame) => frame.content.includes(updatedStatement)), true);
  assert.equal(prepared.frames.some((frame) => frame.content.includes("unresolved narrative contradiction")), false);
  assert.equal(prepared.memoryRead?.completeness.requiredContent, "complete");
});

async function createHarness(
  t: test.TestContext,
  options: { maxCatalogItems?: number; defaultMode?: "profile" | "narrative"; maxMemoryTokens?: number } = {},
) {
  const root = await mkdtemp(path.join(tmpdir(), "prompt-flow-test-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const store = new JsonFileStore(root, { defaultMode: options.defaultMode });
  const engine = new MemoryEngine(
    store,
    { now: () => 1_700_000_000_000 },
  );
  const protocol = createLlmMemoryProtocol({
    client,
    policies,
    ...(options.maxCatalogItems === undefined ? {} : { maxCatalogItems: options.maxCatalogItems }),
  });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({
      stableInstructions: [protocol.stableInstruction ?? ""],
      ...(options.maxMemoryTokens === undefined ? {} : { maxMemoryTokens: options.maxMemoryTokens }),
    }),
    now: () => 1_700_000_000_000,
  });
  return { client, engine, store, protocol, controller, runtime: new SessionRuntime(controller) };
}

function turnInput(id: string, content: string) {
  const context = makeContext({ turnId: id, now: 1_700_000_000_000 });
  const userObservation = makeObservation({ id, content, context, timestamp: context.now });
  return {
    context,
    userObservation,
    transcript: {
      messages: [{
        messageId: id,
        role: "user" as const,
        text: content,
        sourceIds: [id],
      }],
      visibleSourceIds: [id],
    },
  };
}

function assistantObservation(context: ReturnType<typeof makeContext>, content: string) {
  return makeObservation({
    id: `${context.turnId}-assistant`,
    role: "assistant",
    content,
    context,
    timestamp: context.now + 1,
  });
}

function turnInputForTask(id: string, content: string, taskId: string, sessionId: string) {
  const context = makeContext({
    sessionId,
    turnId: id,
    taskId,
    now: 1_700_000_000_000,
  });
  const userObservation = makeObservation({ id, content, context, timestamp: context.now });
  return {
    context,
    userObservation,
    transcript: {
      messages: [{
        messageId: id,
        role: "user" as const,
        text: content,
        sourceIds: [id],
      }],
      visibleSourceIds: [id],
    },
  };
}

async function seedFamilyDinnerProfile(engine: MemoryEngine, identity: string) {
  const task = {
    id: `${identity}-task`,
    application: "coding" as const,
    title: "Mother's birthday dinner",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "Plan a family birthday dinner.",
    epochId: `${identity}-epoch`,
    visibility: "application" as const,
    ownerSessionId: "family-session-a",
    sourceIds: [`${identity}-raw`],
    updatedAt: 1_700_000_000_000,
  };
  const role = (
    id: string,
    statement: string,
    facet: "long_term_preference" | "stage_state" | "task_domain" | "transfer_preference" | "negative_constraint",
    scope: "entity" | "application" | "task" = "entity",
  ) => ({
    id: `${identity}-${id}`,
    facet,
    statement,
    confidence: 0.98,
    authority: "explicit" as const,
    sourceIds: [`${identity}-raw`],
    supportingTaskIds: scope === "task" ? [task.id] : [],
    scope,
    ...(scope === "application" ? { scopeId: "coding" } : {}),
    ...(scope === "task" ? { scopeId: task.id } : {}),
    ...(facet === "stage_state" ? { expiresAt: 1_702_700_000_000 } : {}),
    status: "published" as const,
    exclusions: [],
    evidenceStatus: "aligned" as const,
    createdAt: 1_700_000_000_000,
    updatedAt: 1_700_000_000_000,
  });
  const profile = {
    task,
    decisionStyle: role(
      "decision-style",
      "Before important decisions, compare the tradeoffs and leave the final choice to the user.",
      "long_term_preference",
    ),
    monthlyBudget: role(
      "monthly-budget",
      "During the current month, keep social spending restrained.",
      "stage_state",
      "application",
    ),
    dinnerRule: role(
      "dinner-rule",
      "The birthday dinner should support a low-salt meal and wheelchair access.",
      "task_domain",
      "task",
    ),
    groupMethod: role(
      "group-method",
      "When organizing group activities, confirm people's schedules and dietary needs before booking.",
      "transfer_preference",
    ),
    publicPrivacy: role(
      "public-privacy",
      "Do not disclose family health information in public posts.",
      "negative_constraint",
    ),
    codingPreference: role(
      "coding-preference",
      "For code reviews, prefer detailed line-by-line explanations.",
      "transfer_preference",
    ),
  };
  await engine.update("user-1", (document) => {
    document.units.push(makeUnit({
      id: `${identity}-raw`,
      level: "raw",
      content: "Family dinner preferences and constraints",
      sourceIds: [`${identity}-source`],
      sessionId: "family-session-a",
      turnId: `${identity}-seed-turn`,
    }));
    document.narrative.tasks.push(task);
    document.narrative.items.push(
      profile.decisionStyle,
      profile.monthlyBudget,
      profile.dinnerRule,
      profile.groupMethod,
      profile.publicPrivacy,
      profile.codingPreference,
    );
  });
  return profile;
}
