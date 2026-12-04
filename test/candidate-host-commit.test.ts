import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getOrCreateSession } from "../src/core/memory-tape.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import type { MemoryDocument, NarrativeItem } from "../src/core/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { encodeRecovery, finishRecovery } from "../src/prompt-flow/turn-recovery.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

const time = 1_700_000_000_000;
const complete = { finishReason: "complete" as const, observations: [] };
type Operation = "create" | "confirm" | "reject";

for (const outcome of ["valid", "aborted", "new_request", "changed_target", "expired", "missing_source", "permission", "no_host_success"] as const) {
  test(`controlled recovery retains original authorization and revalidates live state (${outcome})`, async (t) => {
    const h = await harness(t, "confirm", outcome === "permission");
    const prepared = await h.runtime.prepare(h.input);
    const operationIds = prepared.decision.operationOutcomes!.map((entry) => entry.entryId);
    const update = h.store.update.bind(h.store);
    let failed = false;
    t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) =>
      update(entityId, async (doc) => {
        const value = await mutate(doc);
        if (!failed && doc.sessions[0]?.turns[0]?.status === "finished") {
          failed = true; throw new Error("temporary storage fault");
        }
        return value;
      }, beforeCommit));
    assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "failed");
    assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "candidate");
    if (outcome === "aborted") await h.runtime.abort(prepared, "user cancelled");
    if (outcome === "new_request") {
      h.enqueue();
      const context = { ...h.input.context, turnId: "retry-new" };
      const fresh = await h.runtime.prepare({ ...h.input, context, userObservation: { ...h.input.userObservation, id: "retry-new", context } });
      assert.equal(h.client.requests().length, 2); // a new request is understood again
      assert.ok(fresh.decision.operationOutcomes!.every((entry) => !operationIds.includes(entry.entryId)));
      const replaced = await h.store.load("user-1");
      const previous = replaced.sessions[0]!.preparations!.find((entry) => entry.userMessageId === h.input.userObservation.id)!;
      assert.equal(previous.decision, undefined);
      assert.equal(previous.continuation, undefined);
      assert.equal(previous.effectHistory, undefined);
      assert.equal(replaced.narrative.candidateDecisions?.length ?? 0, 0);
    }
    if (outcome === "changed_target") await h.engine.update("user-1", (doc) => { doc.narrative.items[0]!.revision = 2; });
    if (outcome === "expired") h.advance();
    if (outcome === "permission") await h.engine.update("user-1", (doc) => {
      doc.narrative.tasks[0]!.visibility = "session";
      doc.narrative.tasks[0]!.ownerSessionId = "another-session";
    });
    if (outcome === "missing_source") await h.engine.update("user-1", (doc) => {
      doc.units = doc.units.filter((unit) => !unit.sourceIds.includes(h.input.userObservation.id));
    });
    if (outcome === "aborted" || outcome === "new_request" || outcome === "no_host_success") {
      await assert.rejects(h.runtime.recover(prepared, outcome === "no_host_success" ? { ...complete, finishReason: "tool" } : complete));
    } else {
      const result = await h.runtime.recover(prepared, complete);
      assert.equal(result.operationResult?.status, outcome === "valid" ? "applied" : "failed");
      if (outcome === "valid") {
        const finished = await h.runtime.finish(prepared, complete);
        assert.equal(finished.operationResult?.status, "applied");
        assert.deepEqual(finished.operationResult?.outcomes?.map((entry) => entry.entryId), operationIds);
        assert.ok(finished.operationResult?.outcomes?.every((entry) => entry.status !== "prepared"));
        assert.deepEqual((await h.restart().runtime.recover(prepared, complete)).operationResult, finished.operationResult);
        assert.equal((await h.store.load("user-1")).narrative.candidateDecisions?.length, 1);
      }
    }
    assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, outcome === "valid" ? "published" : "candidate");
  });
}

test("recovery returns the committed receipt after execution ends without replaying effects", async (t) => {
  const h = await harness(t, "confirm");
  const abort = new AbortController();
  const prepared = await h.runtime.prepare({ ...h.input, signal: abort.signal });
  const committed = await h.runtime.finish(prepared, complete);
  assert.equal(committed.operationResult?.status, "applied");
  abort.abort({ outcome: "aborted", cause: "user_cancel" });
  await h.runtime.abort(prepared, abort.signal.reason);
  h.client.enqueue({ ...noOpUnderstanding(), comparison: { status: "resolved_compatible", reason: "Continue without changing the report rule.",
    confidence: 1, relatedRefIds: ["candidate-report"], witnesses: [], expressionType: "command", exemption: "none" } });
  const context = { ...h.input.context, turnId: "new-work" };
  await h.runtime.prepare({ ...h.input, context,
    userObservation: { ...h.input.userObservation, id: "new-work", content: "Continue the report outline", context } });
  const before = await h.store.load("user-1");
  assert.equal(before.narrative.candidateDecisions?.length, 1);
  const calls = h.client.requests().length;
  for (const runtime of [h.runtime, h.restart().runtime]) {
    const result = await runtime.recover(prepared, complete);
    assert.deepEqual(result.operationResult, committed.operationResult);
    assert.deepEqual(result.lifecycle, committed.lifecycle);
  }
  assert.deepEqual(await h.store.load("user-1"), before, "receipt lookup must not append output or replay decisions");
  assert.equal(h.client.requests().length, calls);
  await assert.rejects(h.runtime.recover(prepared, { ...complete, finishReason: "tool" }), /fresh host completion/u);
});

test("notification lookup is read-only and delivery changes only its preparation metadata", async (t) => {
  const h = await harness(t, "confirm");
  const prepared = await h.runtime.prepare(h.input);
  const before = await h.store.load("user-1");
  t.mock.method(h.engine, "open", async () => {
    throw new Error("notification lookup must not use lifecycle open");
  });

  assert.equal(await h.runtime.operationNotification(prepared), false);
  assert.deepEqual(await h.store.load("user-1"), before);

  await h.runtime.operationNotification(prepared, "delivered");
  const after = await h.store.load("user-1");
  const withoutNotification = (document: MemoryDocument) => {
    const copy = structuredClone(document);
    for (const session of copy.sessions) {
      for (const preparation of session.preparations ?? []) delete preparation.notification;
    }
    return copy;
  };
  assert.deepEqual(withoutNotification(after), withoutNotification(before));
  assert.equal(after.sessions[0]?.preparations?.[0]?.notification?.status, "delivered");
});

test("a new Task can commit independently while its ambiguous role formation remains unresolved", async (t) => {
  const h = await harness(t, "create", true, true, true);
  const prepared = await h.runtime.prepare(h.input);
  assert.ok(prepared.taskId);
  const task = prepared.decision.operationOutcomes!.find((entry) => entry.kind === "task");
  assert.equal(task?.status, "prepared");
  assert.equal((await h.store.load("user-1")).narrative.tasks.length, 1);
  const result = await h.runtime.finish(prepared, complete);
  assert.equal(result.operationResult?.fulfillment, "partial");
  assert.equal(result.operationResult?.outcomes?.find((entry) => entry.kind === "task")?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.tasks.length, 2);
  assert.equal(saved.narrative.items.length, 0);
});

async function harness(t: TestContext, operation: Operation, taskScoped = false, newLinkedTask = false, clarifyFormation = false) {
  const root = await mkdtemp(path.join(tmpdir(), "candidate-host-commit-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  let now = time;
  const store = new JsonFileStore(root);
  const document = createEmptyMemoryDocument("user-1", time);
  const candidate: NarrativeItem = { id: "candidate-report", revision: 1, statement: "报告将样例测试与生产验证分开说明",
    facet: taskScoped ? "task_domain" : "long_term_preference", status: "candidate", authority: "explicit",
    scope: taskScoped ? "task" : "entity", ...(taskScoped ? { scopeId: "report-task" } : {}),
    confidence: 0.99, sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned",
    createdAt: time - 1, updatedAt: time - 1, expiresAt: time + 1000 };
  if (operation !== "create") document.narrative.items.push(candidate);
  if (taskScoped) document.narrative.tasks.push({ id: "report-task", title: "账单导出验收", application: "coding",
    status: "active", narrativeRole: "mainline", epochId: "report-epoch", summary: "验收报告", sourceIds: [], updatedAt: time });
  document.units.push(makeUnit({ id: "raw-origin", level: "raw", sourceIds: ["origin"] }));
  await store.save("user-1", document);
  const content = operation === "create" ? "报告将样例测试与生产验证分开说明，先保存为待讨论草稿。" :
    `${operation} candidate-report revision 1${taskScoped ? " in Task report-task" : ""}`;
  const context = makeContext({ actorKind: "primary", actorId: "main", narrativeSpaceId: "plain",
    narrativeProtocolId: "plain", narrativeProtocolVersion: "1", ...(taskScoped && !newLinkedTask ? { taskId: "report-task" } : {}) });
  const input = { context, userObservation: makeObservation({ content, context }),
    transcript: { messages: [], visibleSourceIds: [] } };
  const client = new FakeLlmClient();
  const enqueue = () => {
    if (operation !== "create") {
      client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: operation,
        targets: [{ itemId: candidate.id, revision: 1, ...(taskScoped ? { taskId: "report-task" } : {}) }], targetReference: "report draft",
        sourceIndexes: [0], evidenceQuotes: [content], confidence: 0.99 } });
    } else {
      client.enqueue({ ...noOpUnderstanding(), schemaVersion: 3, formationHint: { needed: true, mode: "candidate", userRequested: true,
        sourceIndexes: [0], reason: "Explicit draft request", confidence: 0.99 },
        ...(newLinkedTask ? { task: { relation: "new", title: "上线判断", confidence: 0.99 },
          linkedTask: { action: "create", sourceTaskIds: ["report-task"], relationKind: "dependency", confidence: 0.99 } } : {}) });
      client.enqueueFormation("formationHint", clarifyFormation ? { schemaVersion: 2, depth: "direct", proposals: [], ambiguities: [],
        blockingClarifications: [{ kind: "scope", question: "只适用于这项报告，还是所有报告？" }] } :
      { schemaVersion: 2, depth: "direct", proposals: [{ action: "new", statement: candidate.statement,
        facet: candidate.facet, authority: "explicit", basis: "explicit_statement", scope: candidate.scope,
        roleReason: "User discussion draft", exclusions: [], sourceIndexes: [0], evidenceQuotes: [content], confidence: 0.99 }], ambiguities: [] });
    }
  };
  enqueue();
  const restart = () => {
    const engine = new MemoryEngine(store, { now: () => now });
    const protocol = createLlmMemoryProtocol({ client,
      policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } });
    const controller = new PromptFlowController({ engine, protocol, composer: new PromptComposer(), now: () => now });
    return { engine, controller, protocol, runtime: new SessionRuntime(controller) };
  };
  return { ...restart(), restart, store, client, input, enqueue, advance: () => { now += 1001; } };
}

for (const operation of ["confirm", "reject"] as const) {
  for (const projection of ["missing", "conflicting"] as const) {
    test(`indexed ${operation} commits its exact Task target with ${projection} display projections`, async (t) => {
      const h = await harness(t, operation, true);
      const understand = h.protocol.understand.bind(h.protocol);
      t.mock.method(h.protocol, "understand", async (...args: Parameters<typeof understand>) => {
        const result = await understand(...args);
        assert.equal(result.kind, "current_signal");
        if (result.kind !== "current_signal") throw new Error("Expected a current signal decision");
        if (projection === "missing") {
          delete result.decision.candidateDecision;
          delete result.decision.candidateFormation;
          delete result.decision.memoryOperationResult;
        } else {
          Object.assign(result.decision.candidateDecision!, { action: operation === "confirm" ? "reject" : "confirm",
            status: "denied", itemId: "foreign-candidate", taskId: "foreign-task", revision: 77 });
          result.decision.candidateFormation!.status = "failed";
          result.decision.candidateFormation!.effectKeys = [];
        }
        return result;
      });
      const prepared = await h.runtime.prepare(h.input);
      assert.equal(prepared.purpose, "candidate_decision");
      assert.equal(prepared.decision.pendingCandidate?.context.taskId, "report-task");
      assert.equal(prepared.decision.memoryOperationResult?.operation, `${operation}_candidate`);
      const result = await h.runtime.finish(prepared, complete);
      assert.equal(result.operationResult?.status, "applied", JSON.stringify(result.operationResult));
      const saved = await h.store.load("user-1");
      assert.equal(saved.narrative.items[0]!.status, operation === "confirm" ? "published" : "revoked");
      assert.equal(saved.narrative.candidateDecisions?.length, 1);
      assert.equal(saved.narrative.candidateDecisions![0]!.action, operation);
      assert.equal(saved.narrative.tasks.length, 1);
      assert.deepEqual((await h.runtime.finish(prepared, complete)).operationResult, result.operationResult);
    });
  }
}

for (const existingFocus of [false, true]) test(`Task decision requires switching first (existing focus=${existingFocus})`, async (t) => {
  const h = await harness(t, "confirm", true);
  delete h.input.context.taskId;
  if (existingFocus) await h.engine.update("user-1", (doc) => {
    doc.narrative.tasks.push({ id: "other-task", title: "unrelated work", status: "active", application: "coding",
      narrativeRole: "mainline", epochId: "other-epoch", summary: "DO NOT DISCLOSE THIS HISTORY", sourceIds: [], updatedAt: time });
    const session = getOrCreateSession(doc, h.input.context.sessionId);
    session.narrativeSpaceId = "plain"; session.currentTaskId = "other-task";
    session.focus = { currentRole: "mainline", currentThreadId: "other-task", mainThreadId: "other-task" };
  });
  const before = await h.store.load("user-1");
  const oldFocus = before.sessions.find((session) => session.sessionId === h.input.context.sessionId)?.focus;
  const prepared = await h.runtime.prepare(h.input);
  assert.equal(prepared.purpose, "candidate_decision");
  assert.equal(prepared.taskId, undefined);
  assert.equal(prepared.decision.pendingCandidate, undefined);
  assert.equal(prepared.decision.memoryOperationResult?.status, "denied");
  assert.doesNotMatch(JSON.stringify(prepared.frames), /DO NOT DISCLOSE THIS HISTORY/u);
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "candidate");
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "denied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "candidate");
  assert.deepEqual(saved.narrative.tasks, before.narrative.tasks);
  assert.deepEqual(saved.sessions.find((session) => session.sessionId === h.input.context.sessionId)!.focus,
    oldFocus ?? { currentRole: "mainline" });
  const rows = new MemoryInspector().inspect(saved, "operations") as Array<Record<string, any>>;
  assert.equal(rows.at(-1)!.host.status, "succeeded");
  assert.equal(rows.at(-1)!.commit.status, "committed", "the shared Turn transaction may commit while the requested candidate decision is denied");
  assert.equal(saved.narrative.candidateDecisions?.length ?? 0, 0);
  // Model a completed explicit task switch before a new confirmation turn.
  await h.engine.update("user-1", (doc) => {
    const session = getOrCreateSession(doc, h.input.context.sessionId);
    session.narrativeSpaceId = "plain"; session.currentTaskId = "report-task";
    session.focus = { currentRole: "mainline", currentThreadId: "report-task", mainThreadId: "report-task" };
  });
  h.input.context.turnId = "switched-decision-turn";
  h.input.userObservation.id = "switched-decision-user";
  h.enqueue();
  const active = h.restart().runtime;
  const switched = await active.prepare(h.input);
  assert.equal(switched.decision.pendingCandidate?.context.taskId, "report-task");
  assert.equal(switched.decision.pendingCandidate?.selection, undefined);
  assert.equal((await active.finish(switched, complete)).operationResult?.status, "applied");
  const decisionId = (await h.store.load("user-1")).narrative.candidateDecisions![0]!.id;
  h.input.context.turnId = "repeat-decision-turn";
  h.input.userObservation.id = "repeat-decision-user";
  h.enqueue();
  const repeat = await h.restart().runtime.prepare(h.input);
  assert.equal(repeat.decision.memoryOperationResult?.status, "unchanged");
  assert.equal(repeat.decision.memoryOperationResult?.decisionId, decisionId);
  assert.equal((await h.store.load("user-1")).narrative.candidateDecisions!.length, 1);
});

test("legacy separate-focus preparation cannot commit or recover a cross-Task decision", async (t) => {
  const h = await harness(t, "confirm", true);
  const prepared = await h.runtime.prepare(h.input);
  const pending = prepared.decision.pendingCandidate!;
  // Preserve the old optional payload format, but remove its former bypass semantics.
  pending.selection = { focusTaskId: "other-task" };
  await h.engine.update("user-1", (doc) => {
    const turn = doc.sessions[0]!.turns[0]!;
    turn.recovery = finishRecovery(prepared);
  });
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "failed");
  assert.equal((await h.runtime.recover(prepared, complete)).operationResult?.status, "failed");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "candidate");
  assert.equal((await h.store.load("user-1")).narrative.candidateDecisions?.length ?? 0, 0);
});

test("changing current focus after preparation prevents candidate commit", async (t) => {
  const h = await harness(t, "confirm", true);
  const prepared = await h.runtime.prepare(h.input);
  await h.engine.update("user-1", (doc) => {
    const session = doc.sessions[0]!;
    session.currentTaskId = "other-task";
    session.focus.currentThreadId = "other-task";
  });
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "failed");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "candidate");
});

for (const outcome of ["success", "abort", "invalid_candidate", "invalid_source", "write_failure", "cancel_wait"] as const) {
  test(`new linked Task, relation and task candidate commit together: ${outcome}`, async (t) => {
    const h = await harness(t, "create", true, true);
    const prepared = await h.runtime.prepare(h.input);
    assert.ok(prepared.taskId && prepared.taskId !== "report-task");
    assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
    let document = await h.store.load("user-1");
    assert.equal(document.narrative.tasks.length, 1);
    assert.equal(document.narrative.taskRelations.length, 0);
    assert.equal(document.narrative.items.length, 0);
    if (outcome === "abort") {
      await h.runtime.abort(prepared, "cancelled");
      await assert.rejects(h.runtime.finish(prepared, complete));
    } else {
      if (outcome === "invalid_candidate") await h.engine.update("user-1", (doc) => {
        // A conflicting live object must not be overwritten by the prepared candidate.
        const patch = [...(prepared.decision.patches ?? []), ...(prepared.decision.stagedPatches ?? [])]
          .find((patch) => patch.op === "upsert_narrative");
        assert.ok(patch?.op === "upsert_narrative");
        doc.narrative.items.push({ ...patch.item, statement: "concurrent live item", scopeId: "report-task", supportingTaskIds: ["report-task"] });
      });
      if (outcome === "invalid_source") await h.engine.update("user-1", (doc) => {
        doc.narrative.tasks[0]!.visibility = "session"; doc.narrative.tasks[0]!.ownerSessionId = "other-session";
      });
      if (outcome === "write_failure") {
        const update = h.store.update.bind(h.store);
        let injected = false;
        t.mock.method(h.store, "update", async <T>(id: string, mutate: (doc: MemoryDocument) => T | Promise<T>, guard?: () => void) =>
          update(id, async (doc) => { const result = await mutate(doc);
            if (!injected && doc.sessions[0]?.turns[0]?.status === "finished") { injected = true; throw new Error("write failed"); }
            return result;
          }, guard));
      }
      if (outcome === "cancel_wait") {
        let enter!: () => void; let release!: () => void;
        const entered = new Promise<void>((resolve) => { enter = resolve; });
        const gate = new Promise<void>((resolve) => { release = resolve; });
        const update = h.store.update.bind(h.store);
        t.mock.method(h.store, "update", async <T>(id: string, mutate: (doc: MemoryDocument) => T | Promise<T>, guard?: () => void) =>
          update(id, async (doc) => { const result = await mutate(doc);
            if (doc.sessions[0]?.turns[0]?.status === "finished") { enter(); await gate; }
            return result;
          }, guard));
        const rejected = assert.rejects(h.runtime.finish(prepared, complete));
        await entered;
        const aborted = h.runtime.abort(prepared, "cancelled during commit");
        release();
        await Promise.all([rejected, aborted]);
      } else {
        const result = await h.runtime.finish(prepared, { ...complete, observations: [
          makeObservation({ id: "mixed-host-output", role: "assistant", content: "host completed", context: h.input.context }),
        ] });
        assert.equal(result.operationResult?.status, outcome === "success" ? "applied" : "failed");
        document = await h.store.load("user-1");
        assert.equal(document.units.filter((unit) => unit.sourceIds.includes("mixed-host-output")).length, 1);
      }
    }
    document = await h.store.load("user-1");
    assert.equal(document.narrative.tasks.length, outcome === "success" ? 2 : 1);
    assert.equal(document.narrative.taskRelations.length, outcome === "success" ? 1 : 0);
    const candidate = document.narrative.items.find((item) => item.scopeId === prepared.taskId);
    assert.equal(candidate?.status, outcome === "success" ? "candidate" : undefined);
    if (outcome === "invalid_candidate") assert.equal(document.narrative.items[0]?.statement, "concurrent live item");
    if (outcome === "success") {
      assert.ok(document.units.filter((unit) => unit.turnId === h.input.context.turnId).every((unit) => unit.taskId === prepared.taskId));
      await h.runtime.finish(prepared, complete);
      assert.equal((await h.store.load("user-1")).narrative.items.length, 1);
    }
  });
}

for (const operation of ["create", "confirm", "reject"] as const) {
  test(`${operation}: tool loop never commits, restart and concurrent host finish commit exactly once`, async (t) => {
    const h = await harness(t, operation);
    const prepared = await h.runtime.prepare(h.input);
    assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
    assert.equal(prepared.decision.memoryOperationResult?.notifyUser, true);
    const before = (await h.store.load("user-1")).narrative.items;
    await h.runtime.finish(prepared, { finishReason: "tool", observations: [] });
    assert.deepEqual((await h.store.load("user-1")).narrative.items, before);
    const restarted = h.restart();
    const restored = await restarted.runtime.prepare(h.input);
    const calls = h.client.requests().length;
    const results = await Promise.all([restarted.runtime.finish(restored, complete), restarted.runtime.finish(restored, complete)]);
    assert.equal(results[0]?.operationResult?.status, "applied");
    assert.deepEqual(results[0]?.operationResult, results[1]?.operationResult);
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, 1);
    assert.equal(saved.narrative.items[0]?.status, operation === "create" ? "candidate" : operation === "confirm" ? "published" : "revoked");
    assert.equal(saved.narrative.candidateDecisions?.length ?? 0, operation === "create" ? 0 : 1);
    assert.equal(saved.sessions[0]?.turns[0]?.status, "finished");
    assert.equal((await restarted.runtime.finish(restored, complete)).operationResult?.status, "applied");
    assert.equal(h.client.requests().length, calls);
  });

  for (const stop of ["abort", "supersede"] as const) test(`${operation}: ${stop} discards pending effects and late finish cannot revive them`, async (t) => {
    const h = await harness(t, operation);
    const prepared = await h.runtime.prepare(h.input);
    const before = (await h.store.load("user-1")).narrative.items;
    if (stop === "abort") await h.runtime.abort(prepared, "host failed");
    else {
      h.client.enqueue(noOpUnderstanding());
      const context = { ...h.input.context, turnId: "new-turn" };
      await h.runtime.prepare({ context, userObservation: makeObservation({ id: "new-user", context }), transcript: h.input.transcript });
    }
    await assert.rejects(h.runtime.finish(prepared, complete));
    const saved = await h.store.load("user-1");
    assert.deepEqual(saved.narrative.items, before);
    assert.equal(saved.narrative.candidateDecisions, undefined);
  });
}

for (const change of ["revision", "content", "expiry", "task_private", "task_complete", "space_disabled", "source_revoked"] as const) {
  test(`confirmation commit rechecks ${change} and preserves the live target`, async (t) => {
    const h = await harness(t, "confirm", change.startsWith("task_"));
    const prepared = await h.runtime.prepare(h.input);
    if (change === "expiry") h.advance();
    else await h.engine.update("user-1", (doc) => {
      if (change === "revision") doc.narrative.items[0]!.revision = 2;
      if (change === "content") doc.narrative.items[0]!.statement = "Changed report draft";
      if (change === "task_private") { doc.narrative.tasks[0]!.visibility = "session"; doc.narrative.tasks[0]!.ownerSessionId = "other-session"; }
      if (change === "task_complete") doc.narrative.tasks[0]!.status = "completed";
      if (change === "space_disabled") doc.narrativeSpaces[0]!.status = "disabled";
      if (change === "source_revoked") doc.units.filter((unit) => unit.sourceIds.includes(h.input.userObservation.id)).forEach((unit) => { unit.status = "stale"; });
    });
    const before = (await h.store.load("user-1")).narrative.items;
    const result = await h.runtime.finish(prepared, complete);
    assert.equal(result.operationResult?.status, "failed");
    assert.equal(result.operationResult?.trace?.at(-1)?.stage, "candidate_commit");
    const saved = await h.store.load("user-1");
    assert.deepEqual(saved.narrative.items, before);
    assert.equal(saved.narrative.candidateDecisions, undefined);
    assert.ok(saved.sessions[0]?.preparations?.[0]?.hostCompletedAt !== undefined);
    assert.equal(saved.sessions[0]?.turns[0]?.status, "prepared");
  });
}

for (const committed of [false, true]) test(`atomic commit failure ${committed ? "after" : "before"} storage acknowledgement reports the actual durable result`, async (t) => {
  const h = await harness(t, "confirm");
  const prepared = await h.runtime.prepare(h.input);
  const update = h.store.update.bind(h.store);
  let injected = false;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    let hit = false;
    const result = await update(entityId, async (doc) => {
      const result = await mutate(doc);
      hit = !injected && doc.sessions[0]?.turns[0]?.status === "finished";
      if (hit) { injected = true; if (!committed) throw new Error("atomic write failed"); }
      return result;
    }, beforeCommit);
    if (hit) throw new Error("storage acknowledgement lost");
    return result;
  });
  const output = { ...complete, observations: [makeObservation({ id: "host-output", role: "assistant", context: h.input.context })] };
  const result = await h.runtime.finish(prepared, output);
  assert.equal(result.operationResult?.status, committed ? "applied" : "failed");
  assert.equal(result.lifecycle?.outcome, "completed");
  assert.equal(result.lifecycle?.commitStatus, committed ? "committed" : "failed");
  let saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]?.status, committed ? "published" : "candidate");
  assert.equal(saved.units.filter((unit) => unit.sourceIds.includes("host-output")).length, 1);
  if (!committed) {
    await h.runtime.operationNotification(prepared, "delivered"); // prior failure toast
    const restarted = h.restart();
    const restored = await restarted.runtime.prepare(h.input);
    assert.equal(h.client.requests().length, 1);
    assert.equal((await restarted.runtime.recover(restored, output)).operationResult?.status, "applied");
    assert.equal(await restarted.runtime.operationNotification(restored), false); // success still needs its own toast
  }
  saved = await h.store.load("user-1");
  assert.equal(saved.narrative.candidateDecisions?.length, 1);
  assert.equal(saved.units.filter((unit) => unit.sourceIds.includes("host-output")).length, 1);
  assert.equal(saved.sessions[0]?.turns[0]?.status, "finished");
});

for (const committed of [false, true]) test(`unavailable acknowledgement and reconciliation stay unknown until readonly reentry (${committed ? "written" : "not written"})`, async (t) => {
  const h = await harness(t, "confirm");
  const prepared = await h.runtime.prepare(h.input);
  assert.ok(prepared.decision.operationOutcomes?.some((entry) => entry.status === "prepared" && entry.effectKeys.length > 0));
  const preparedRecord = (await h.store.load("user-1")).sessions[0]!.preparations![0]!;
  assert.ok(preparedRecord.decision);
  assert.equal(preparedRecord.effectHistory, undefined);
  const update = h.store.update.bind(h.store);
  const load = h.store.load.bind(h.store);
  let injected = false;
  let unavailable = false;
  t.mock.method(h.store, "load", async (entityId: string) => {
    if (unavailable) throw new Error("reconciliation unavailable");
    return load(entityId);
  });
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => {
    let hit = false;
    const result = await update(entityId, async (doc) => {
      const result = await mutate(doc);
      hit = !injected && doc.sessions[0]?.turns[0]?.status === "finished";
      if (hit) {
        injected = true;
        if (!committed) { unavailable = true; throw new Error("write failed"); }
      }
      return result;
    }, beforeCommit);
    if (hit) { unavailable = true; throw new Error("acknowledgement lost"); }
    return result;
  });
  const unknown = await h.runtime.finish(prepared, complete);
  assert.equal(unknown.lifecycle?.commitStatus, "unknown");
  assert.equal(unknown.operationResult?.status, "unknown");
  assert.equal(unknown.operationResult?.fulfillment, "unknown");
  assert.ok(unknown.operationResult?.outcomes?.some((o) => o.status === "unknown"));
  unavailable = false;
  const saved = await load("user-1");
  assert.equal(saved.narrative.items[0]?.status, committed ? "published" : "candidate");
  assert.equal(saved.narrative.candidateDecisions?.length ?? 0, committed ? 1 : 0);
  const stored = saved.sessions[0]!.preparations![0]!;
  assert.equal(stored.effectHistory?.filter((entry) => entry.objectKind === "item").length ?? 0, committed ? 1 : 0);
  if (committed) {
    assert.equal(stored.decision, undefined);
    assert.equal(JSON.parse(stored.operationResult!.json).fulfillment, "full");
  } else assert.ok(stored.decision, "An unverified transaction retains its authenticated effects for explicit fact-checking recovery");
  const restarted = h.restart();
  const restored = committed ? prepared : await restarted.runtime.prepare(h.input);
  assert.equal(h.client.requests().length, 1, "Reentry reads saved understanding rather than invoking the model again");
  assert.equal((await load("user-1")).narrative.candidateDecisions?.length ?? 0, committed ? 1 : 0,
    "Readonly reentry cannot replay an unknown commit");
  assert.deepEqual((await load("user-1")).sessions[0]!.preparations![0]!.effectHistory, stored.effectHistory);
  const resolved = await restarted.runtime.recover(restored, complete);
  assert.equal(resolved.operationResult?.status, "applied");
  assert.equal(resolved.lifecycle?.commitStatus, "committed");
  const settled = await load("user-1");
  assert.equal(settled.narrative.candidateDecisions?.length, 1);
  const receipt = settled.sessions[0]!.preparations![0]!;
  assert.deepEqual(JSON.parse(receipt.operationResult!.json), resolved.operationResult);
  assert.equal(receipt.effectHistory?.filter((entry) => entry.objectKind === "item").length, 1);
  assert.deepEqual((await h.restart().runtime.finish(restored, complete)).operationResult, resolved.operationResult);
  assert.deepEqual(await load("user-1"), settled, "Duplicate finish must preserve receipt, history and revision");
  validateMemoryDocument(settled);
});

test("host completion checkpoint failure is distinct from candidate commit failure and remains recoverable", async (t) => {
  const h = await harness(t, "confirm");
  const prepared = await h.runtime.prepare(h.input);
  const update = h.store.update.bind(h.store);
  let injected = false;
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => update(entityId, async (doc) => {
    const result = await mutate(doc);
    if (!injected && doc.sessions[0]?.preparations?.[0]?.hostCompletedAt !== undefined) {
      injected = true; throw new Error("host checkpoint unavailable");
    }
    return result;
  }, beforeCommit));
  const output = { ...complete, observations: [makeObservation({ id: "host-fact", role: "assistant", context: h.input.context })] };
  const result = await h.runtime.finish(prepared, output);
  assert.equal(result.operationResult?.status, "failed");
  assert.equal(result.operationResult?.trace?.at(-1)?.stage, "turn_persistence");
  assert.equal(result.lifecycle?.outcome, "unknown");
  assert.equal(result.lifecycle?.commitStatus, "failed");
  assert.equal((await h.store.load("user-1")).units.filter((unit) => unit.sourceIds.includes("host-fact")).length, 1);
  const restarted = h.restart();
  assert.equal((await restarted.runtime.recover(await restarted.runtime.prepare(h.input), output)).operationResult?.status, "applied");
});

test("cancellation while final transaction waits blocks candidate writes", async (t) => {
  const h = await harness(t, "confirm");
  const prepared = await h.runtime.prepare(h.input);
  const update = h.store.update.bind(h.store);
  let enter!: () => void; let release!: () => void;
  const entered = new Promise<void>((resolve) => { enter = resolve; });
  const gate = new Promise<void>((resolve) => { release = resolve; });
  t.mock.method(h.store, "update", async <T>(entityId: string, mutate: (doc: MemoryDocument) => T | Promise<T>, beforeCommit?: () => void) => update(entityId, async (doc) => {
    const result = await mutate(doc);
    if (doc.sessions[0]?.turns[0]?.status === "finished") { enter(); await gate; }
    return result;
  }, beforeCommit));
  const finishing = h.runtime.finish(prepared, complete);
  const rejected = assert.rejects(finishing);
  await entered;
  const aborting = h.runtime.abort(prepared, "user cancelled");
  release();
  await Promise.all([rejected, aborting]);
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]?.status, "candidate");
  assert.equal(saved.narrative.candidateDecisions, undefined);
});

test("recovery validator rejects nested unsupported effects, malformed patches and foreign sessions", async (t) => {
  const h = await harness(t, "confirm");
  await h.runtime.prepare(h.input);
  const document = await h.store.load("user-1");
  for (const change of ["unsupported", "malformed", "session"] as const) {
    const corrupt = structuredClone(document);
    const preparation = corrupt.sessions[0]!.preparations![0]!;
    const decision = JSON.parse(preparation.decision!.json);
    if (change === "unsupported") decision.pendingCandidate.patches = [{ op: "delete_unit", unitId: "raw-origin" }];
    if (change === "malformed") decision.pendingCandidate.patches = [{ op: "decide_candidate" }];
    if (change === "session") decision.pendingCandidate.context.sessionId = "foreign-session";
    preparation.decision = encodeRecovery(decision);
    assert.throws(() => validateMemoryDocument(corrupt, "user-1"), /must be/u, change);
  }
});
