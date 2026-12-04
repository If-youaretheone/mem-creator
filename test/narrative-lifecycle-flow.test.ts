import assert from "node:assert/strict";
import { answerMap, pendingTarget } from "./clarification-fixtures.js";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getOrCreateSession } from "../src/core/memory-tape.js";
import { makeTransition } from "../src/core/narrative-formation.js";
import { narrativeMutationBaseline } from "../src/core/narrative-roles.js";
import { ensureNarrativeSpace } from "../src/core/narrative-spaces.js";
import type { MemoryDocument, NarrativeItem } from "../src/core/types.js";
import { resolveCurrentRuleRefs } from "../src/core/narrative.js";
import { LlmSchemaError } from "../src/llm/types.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { readMemoryStateSummary } from "../src/inspect/MemoryStateSummary.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import type { TurnInput } from "../src/prompt-flow/types.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { buildLifecycleCatalog } from "../src/protocol/narrative-lifecycle.js";
import { materializeBeforeTurnDecision, parseTurnUnderstanding, type TurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

const NOW = 1_700_000_000_000;
const complete = { finishReason: "complete" as const, observations: [] };
type Intent = NonNullable<TurnUnderstanding["lifecycle"]>;

function item(overrides: Partial<NarrativeItem> = {}): NarrativeItem {
  return { id: "attachment-rule", revision: 1, statement: "验收报告附十行脱敏样例。", facet: "task_domain",
    status: "published", authority: "explicit", scope: "task", scopeId: "report", confidence: 1,
    sourceIds: ["raw-origin"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned",
    createdAt: NOW - 1, updatedAt: NOW - 1, ...overrides };
}

function input(turnId = "delete-turn", content = "忘记这项验收工作的十行样例记忆，后续不再加载。",
  contextOverrides = {}): TurnInput {
  const context = makeContext({ turnId, taskId: "report", actorKind: "primary", narrativeSpaceId: "plain",
    narrativeProtocolId: "plain", narrativeProtocolVersion: "1", ...contextOverrides });
  return { context, userObservation: makeObservation({ id: turnId, content, context }),
    transcript: { messages: [], visibleSourceIds: [] } };
}

function enqueue(client: FakeLlmClient, request: TurnInput, intent: Partial<Intent> = {},
  resolutions?: ReturnType<typeof answerMap>) {
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 4,
    ...(resolutions === undefined ? {} : { clarificationResolutions: resolutions }), lifecycle: { action: "delete", itemId: "attachment-rule",
    revision: 1, sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1, ...intent } });
}

function enqueueNewRule(client: FakeLlmClient, request: TurnInput) {
  client.enqueueFormation("formationHint", { schemaVersion: 2, depth: "direct", proposals: [{ action: "new",
    statement: "这项报告的日期使用中文年月日。", facet: "task_domain", scope: "task", authority: "explicit",
    basis: "explicit_statement", roleReason: "明确的独立报告要求", exclusions: [], sourceIndexes: [0],
    evidenceQuotes: [request.userObservation.content], confidence: 1 }], ambiguities: [], blockingClarifications: [] });
}

async function harness(t: TestContext, items: NarrativeItem[] = [item()]) {
  const root = await mkdtemp(path.join(tmpdir(), "narrative-lifecycle-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const store = new JsonFileStore(root);
  const doc = createEmptyMemoryDocument("user-1", NOW);
  doc.narrative.items = items;
  doc.units.push(makeUnit({ id: "raw-origin", level: "raw", sourceIds: ["origin"] }));
  for (const id of ["report", "meeting"]) doc.narrative.tasks.push({ id, title: id, application: "coding",
    status: "active", narrativeRole: "mainline", epochId: `${id}-epoch`, summary: id, sourceIds: [], updatedAt: NOW,
    ruleRefs: items.filter((entry) => entry.scopeId === id).map((entry) => ({ itemId: entry.id })) });
  const session = getOrCreateSession(doc, "session-1");
  session.narrativeSpaceId = "plain"; session.currentTaskId = "report";
  session.focus = { currentRole: "mainline", mainThreadId: "report", currentThreadId: "report" };
  await store.save("user-1", doc);
  const client = new FakeLlmClient();
  const restart = () => {
    const engine = new MemoryEngine(store, { now: () => NOW });
    const controller = new PromptFlowController({ engine, protocol: createLlmMemoryProtocol({ client,
      policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } } }),
      composer: new PromptComposer(), now: () => NOW });
    return { engine, controller, runtime: new SessionRuntime(controller) };
  };
  return { store, client, restart, ...restart() };
}

test("logical delete uses the common host gate, retains full history and returns the actual receipt", async (t) => {
  const h = await harness(t); const request = input(); enqueue(h.client, request);
  const before = await h.store.load("user-1");
  const prepared = await h.runtime.prepare(request);
  assert.equal(prepared.purpose, "memory_formation");
  assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
  assert.equal(prepared.decision.pendingCandidate, undefined);
  assert.equal(prepared.decision.candidateFormation?.patches, undefined, "one executable owner");
  assert.equal(prepared.view.narrative.some((entry) => entry.id === "attachment-rule"), false);
  const prompt = prepared.frames.map((frame) => frame.content).join("\n");
  assert.match(prompt, /logical deletion/iu);
  assert.match(prompt, /not physical erasure or Undo/u);
  assert.match(prompt, /persistence awaits this host turn's successful completion/u);
  assert.deepEqual(h.client.requests().map((call) => call.purpose), ["signal_understanding"], "no second formation path");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "published");
  const result = await h.runtime.finish(prepared, complete);
  assert.equal(result.operationResult?.status, "applied");
  assert.equal(result.operationResult?.items?.[0]?.status, "deleted");
  assert.equal(result.operationResult?.lifecycle?.action, "delete");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.revision, 2);
  assert.deepEqual(saved.narrative.tasks, before.narrative.tasks);
  assert.deepEqual(saved.sessions[0]!.focus, before.sessions[0]!.focus);
  assert.deepEqual(saved.units.find((unit) => unit.id === "raw-origin"), before.units[0]);
  assert.equal(saved.narrative.transitions.length, 1);
  assert.equal(saved.narrative.transitions[0]!.evolution, "delete");
  assert.deepEqual(saved.narrative.transitions[0]!.before.item, before.narrative.items[0]);
  assert.deepEqual(saved.narrative.transitions[0]!.after.item, saved.narrative.items[0]);
  assert.deepEqual(resolveCurrentRuleRefs(saved.narrative, [{ itemId: "attachment-rule" }], request.context), []);
  validateMemoryDocument(saved);
  const rows = new MemoryInspector().inspect(saved, "operations") as Array<Record<string, any>>;
  assert.equal(rows.at(-1)?.result?.lifecycle?.action, "delete");
  assert.equal(rows.at(-1)?.commit?.status, "committed");
});

test("legacy forget mirroring a lifecycle delete has one owner and one committed transition", async (t) => {
  const h = await harness(t);
  const request = input("delete-mirrored", "删除已保存的验收报告样例记忆。", { narrativeSpaceId: "plain" });
  h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
    operations: [{ kind: "lifecycle", proposal: { action: "delete", itemId: "attachment-rule", revision: 1,
      sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 } }],
    memoryActions: [{ kind: "forget", authority: "explicit", targetIds: ["attachment-rule"],
      targetDescription: "验收报告样例记忆", confidence: 1 }],
  });

  const prepared = await h.runtime.prepare(request);
  const outcomes = prepared.decision.operationOutcomes ?? [];
  const lifecycle = outcomes.find((outcome) => outcome.kind === "lifecycle");
  const mirror = outcomes.find((outcome) => outcome.kind === "memory_action");
  assert.equal(lifecycle?.status, "prepared");
  assert.equal(mirror?.status, "not_required");
  assert.equal(mirror?.reasonCode, "represented_by_lifecycle");
  assert.deepEqual(prepared.decision.commands, []);

  const receipt = await h.runtime.finish(prepared, complete);
  assert.equal(receipt.operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "deleted");
  assert.equal(saved.narrative.transitions.length, 1);
  assert.equal(saved.narrative.transitions[0]!.evolution, "delete");
  const requestOutcomes = receipt.operationResult?.outcomes?.filter((outcome) => outcome.purpose === "request") ?? [];
  assert.deepEqual(requestOutcomes.map((outcome) => outcome.kind), ["lifecycle"]);
  assert.deepEqual(requestOutcomes.map((outcome) => outcome.status), ["applied"]);
  validateMemoryDocument(saved);
});

test("task deletion and reset stay consistent across current state, archive and operation receipts", async (t) => {
  const h = await harness(t, [item(), item({ id: "date-rule", statement: "日期写成中文年月日。" })]);
  const access = { entityId: "user-1", spaceId: "plain", application: "coding" as const,
    sessionId: "session-1", now: NOW };
  const deleteRequest = input("delete-attachment"); enqueue(h.client, deleteRequest);
  const first = await h.runtime.prepare(deleteRequest);
  assert.equal((await h.runtime.finish(first, complete)).operationResult?.status, "applied");
  let saved = await h.store.load("user-1");
  let state = await readMemoryStateSummary(saved, access, { taskId: "report", limit: 10 });
  assert.ok("taskRules" in state);
  if (!("taskRules" in state)) return;
  assert.equal(state.taskRules.entries?.find((entry) => entry.id === "attachment-rule")?.status, "deleted");
  assert.equal(state.taskRules.entries?.find((entry) => entry.id === "date-rule")?.status, "published");
  assert.deepEqual(resolveCurrentRuleRefs(saved.narrative, [{ itemId: "attachment-rule" }, { itemId: "date-rule" }],
    deleteRequest.context).map((entry) => entry.id), ["date-rule"]);

  const resetRequest = input("reset-report", "这项验收工作的报告约定都忘记，验收进度仍保留。");
  enqueue(h.client, resetRequest, { action: "reset_scope", itemId: undefined, revision: undefined,
    scope: "task", scopeId: "report" });
  const reset = await h.runtime.prepare(resetRequest);
  assert.equal((await h.runtime.finish(reset, complete)).operationResult?.status, "applied");
  saved = await h.store.load("user-1");
  state = await readMemoryStateSummary(saved, access, { taskId: "report", limit: 10 });
  assert.ok("taskRules" in state);
  if (!("taskRules" in state)) return;
  assert.deepEqual(state.taskRules.entries?.map((entry) => entry.status), ["deleted", "deleted"]);
  assert.deepEqual(resolveCurrentRuleRefs(saved.narrative,
    [{ itemId: "attachment-rule" }, { itemId: "date-rule" }], resetRequest.context), []);
  assert.equal(saved.narrative.tasks.find((task) => task.id === "report")?.status, "active");
  assert.equal(saved.units.find((unit) => unit.id === "raw-origin")?.status, "active");
  assert.equal(saved.narrative.transitions.filter((transition) => transition.evolution === "delete").length, 2);
  const snapshot = JSON.stringify(saved);
  const history = await readMemoryArchive(saved, { view: "memories", taskId: "report", status: "deleted", limit: 10 }, access);
  assert.deepEqual((history.memories as Array<{ id: string }>).map((entry) => entry.id),
    ["attachment-rule", "date-rule"]);
  const operations = await readMemoryArchive(saved, { view: "operations", taskId: "report", limit: 10 }, access);
  const results = (operations.operations as Array<{ result?: { lifecycle?: { action: string; scopeId?: string }; status: string } }>).
    filter((entry) => entry.result?.lifecycle !== undefined);
  assert.deepEqual(results.map((entry) => entry.result?.lifecycle?.action), ["delete", "reset_scope"]);
  assert.deepEqual(results.map((entry) => entry.result?.status), ["applied", "applied"]);
  assert.deepEqual(results.map((entry) => entry.result?.lifecycle?.scopeId), ["report", "report"]);
  assert.equal(JSON.stringify(saved), snapshot, "inspection cannot mutate the committed state");
});

for (const status of ["published", "candidate"] as const) {
  test(`partial forgetting preserves the other meaning, identity and ${status} state through the shared replacement`, async (t) => {
    const remaining = "本项工作的报告先写结论，再写验证范围。";
    const compound = item({ statement: `${remaining}日期使用中文年月日。`, status,
      ...(status === "candidate" ? { adoptionHold: { reason: "会上再定", sourceIds: ["raw-origin"] } } : {}) });
    const h = await harness(t, [compound]);
    const request = input("partial-forget", "忘记日期格式的约定，报告先写结论再写验证范围仍保留。");
    enqueue(h.client, request, { retainedStatement: remaining });
    const before = await h.store.load("user-1");
    const prepared = await h.runtime.prepare(request);
    assert.equal(prepared.decision.memoryOperationResult?.lifecycle?.partial, true);
    assert.deepEqual((await h.store.load("user-1")).narrative.items, before.narrative.items);
    const prompt = prepared.frames.map((frame) => frame.content).join("\n");
    assert.match(prompt, /Partial forgetting/u);
    assert.match(prompt, /do not claim the entire object was deleted/u);
    assert.equal(prepared.view.narrative.some((entry) => /中文年月日/u.test(entry.statement)), false);
    const outcome = await h.runtime.finish(prepared, complete);
    assert.equal(outcome.operationResult?.status, "applied");
    assert.equal(outcome.operationResult?.items?.[0]?.status, status);
    assert.match(outcome.operationResult!.reason, /remaining meaning/u);
    const saved = await h.store.load("user-1");
    const revised = saved.narrative.items[0]!;
    assert.equal(revised.id, compound.id);
    assert.equal(revised.statement, remaining);
    assert.equal(revised.revision, 2);
    assert.equal(revised.status, status);
    assert.deepEqual(revised.adoptionHold, compound.adoptionHold);
    assert.equal(revised.scopeId, compound.scopeId);
    assert.deepEqual(saved.narrative.tasks, before.narrative.tasks);
    assert.equal(saved.narrative.transitions[0]!.evolution, "supersede");
    assert.deepEqual(saved.narrative.transitions[0]!.before.item, before.narrative.items[0]);
    assert.deepEqual(saved.narrative.transitions[0]!.after.item, revised);
    assert.equal(h.client.requests().length, 1, "no second understanding/formation executor");
    assert.deepEqual((await h.restart().runtime.finish(prepared, complete)).operationResult, outcome.operationResult);
    validateMemoryDocument(saved);
  });
}

for (const outcome of ["abort", "version_changed", "reset_with_remainder", "deleted_target", "unchanged_remainder"] as const) {
  test(`partial forgetting ${outcome} never drops the whole object`, async (t) => {
    const compound = item({ statement: "报告先写结论，日期使用中文年月日。", ...(outcome === "deleted_target" ? { status: "deleted" } : {}) });
    const h = await harness(t, [compound]);
    const request = input();
    enqueue(h.client, request, { retainedStatement: outcome === "unchanged_remainder" ? compound.statement : "报告先写结论。",
      ...(outcome === "reset_with_remainder" ? { action: "reset_scope", scope: "task", scopeId: "report",
        itemId: undefined, revision: undefined } : {}) });
    const prepared = await h.runtime.prepare(request);
    if (outcome === "version_changed") await h.engine.update("user-1", (doc) => { doc.narrative.items[0]!.revision = 2; });
    const result = await h.runtime.finish(prepared, { ...complete, finishReason: outcome === "abort" ? "aborted" : "complete" });
    assert.notEqual(result.operationResult?.status, "applied");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.statement, compound.statement);
    assert.equal(saved.narrative.items[0]!.status, compound.status);
    assert.equal(saved.narrative.transitions.length, 0);
  });
}

for (const outcome of ["aborted", "error", "tool", "superseded"] as const) {
  test(`host ${outcome} never commits a prepared deletion`, async (t) => {
    const h = await harness(t); const request = input(); enqueue(h.client, request);
    const prepared = await h.runtime.prepare(request);
    if (outcome === "superseded") {
      const next = input("new-work"); h.client.enqueue(noOpUnderstanding());
      await h.runtime.prepare(next);
      await assert.rejects(h.runtime.finish(prepared, complete));
    } else await h.runtime.finish(prepared, { ...complete, finishReason: outcome });
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.status, "published");
    assert.equal(saved.narrative.transitions.length, 0);
  });
}

for (const change of ["revision", "focus", "cleared_focus", "space", "evidence", "permission", "protocol"] as const) {
  test(`commit rechecks live ${change} without partial deletion`, async (t) => {
    const h = await harness(t); const request = input(); enqueue(h.client, request);
    const prepared = await h.runtime.prepare(request);
    await h.engine.update("user-1", (doc) => {
      if (change === "revision") doc.narrative.items[0]!.revision = 2;
      if (change === "focus") {
        doc.sessions[0]!.focus.currentThreadId = "meeting"; doc.sessions[0]!.currentTaskId = "meeting";
      }
      if (change === "cleared_focus") {
        delete doc.sessions[0]!.focus.currentThreadId; delete doc.sessions[0]!.currentTaskId;
      }
      if (change === "space") {
        ensureNarrativeSpace(doc, "another-space", { now: NOW });
        doc.sessions[0]!.narrativeSpaceId = "another-space";
      }
      if (change === "evidence") doc.narrative.items[0]!.sourceIds.push("concurrent-evidence");
      if (change === "permission") {
        doc.narrative.tasks[0]!.visibility = "session"; doc.narrative.tasks[0]!.ownerSessionId = "other";
      }
      if (change === "protocol") doc.narrativeSpaces[0]!.status = "paused";
    });
    const result = await h.runtime.finish(prepared, complete);
    assert.equal(result.operationResult?.status, "failed");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.status, "published");
    assert.equal(saved.narrative.transitions.length, 0);
  });
}

for (const scope of ["task", "application", "entity"] as const) {
  test(`reset exactly ${scope} L1-L5 memory, keeping all other scopes and Raw`, async (t) => {
    const h = await harness(t, [item(), item({ id: "held", status: "candidate" }),
      item({ id: "meeting-rule", scopeId: "meeting" }),
      item({ id: "coding-rule", scope: "application", scopeId: "coding", facet: "negative_constraint" }),
      item({ id: "life-rule", scope: "application", scopeId: "life", facet: "negative_constraint" }),
      item({ id: "shared-rule", scope: "entity", scopeId: undefined, facet: "long_term_preference" })]);
    const request = input("reset", "重置这个明确范围内的记忆规则，原文和任务保留。");
    enqueue(h.client, request, { action: "reset_scope", itemId: undefined, revision: undefined, scope,
      ...(scope === "entity" ? {} : { scopeId: scope === "task" ? "report" : "coding" }) });
    const before = await h.store.load("user-1");
    const prepared = await h.runtime.prepare(request);
    assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
    assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "applied");
    const saved = await h.store.load("user-1");
    for (const entry of saved.narrative.items) {
      assert.equal(entry.status, entry.scope === scope && (scope === "entity" || entry.scopeId === (scope === "task" ? "report" : "coding"))
        ? "deleted" : before.narrative.items.find((old) => old.id === entry.id)!.status);
    }
    assert.deepEqual(saved.narrative.tasks, before.narrative.tasks);
    assert.deepEqual(saved.units.find((unit) => unit.id === "raw-origin"), before.units[0]);
  });
}

test("scope membership changes reject the whole reset instead of silently broadening or skipping", async (t) => {
  const h = await harness(t); const request = input();
  enqueue(h.client, request, { action: "reset_scope", itemId: undefined, revision: undefined, scope: "task", scopeId: "report" });
  const prepared = await h.runtime.prepare(request);
  await h.engine.update("user-1", (doc) => { doc.narrative.items.push(item({ id: "new-rule" })); });
  const result = await h.runtime.finish(prepared, complete);
  assert.equal(result.operationResult?.status, "failed");
  assert.match(result.operationResult!.reason, /membership changed/u);
  assert.deepEqual((await h.store.load("user-1")).narrative.items.map((entry) => entry.status), ["published", "published"]);
});

test("repeat delete and empty reset return verified unchanged after restart, without another history record", async (t) => {
  const h = await harness(t); const request = input(); enqueue(h.client, request);
  const prepared = await h.runtime.prepare(request);
  const committed = await h.runtime.finish(prepared, complete);
  assert.deepEqual((await h.restart().runtime.finish(prepared, complete)).operationResult, committed.operationResult);
  const repeated = input("repeat"); enqueue(h.client, repeated, { revision: 2 });
  const repeatedRuntime = h.restart().runtime;
  const repeat = await repeatedRuntime.prepare(repeated);
  assert.equal((await repeatedRuntime.finish(repeat, complete)).operationResult?.status, "unchanged");
  const resetRequest = input("reset-empty"); enqueue(h.client, resetRequest, { action: "reset_scope", itemId: undefined,
    revision: undefined, scope: "task", scopeId: "report" });
  const active = h.restart().runtime; const reset = await active.prepare(resetRequest);
  assert.equal(reset.decision.memoryOperationResult?.status, "unchanged");
  assert.equal(reset.decision.operationOutcomes?.[0]?.status, "unchanged");
  const result = await active.finish(reset, complete);
  assert.equal(result.operationResult?.status, "unchanged");
  assert.equal(result.operationResult?.outcomes?.[0]?.status, "unchanged");
  assert.equal(result.operationResult?.fulfillment, "full");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.transitions.length, 1);
  assert.equal(saved.narrative.items[0]?.status, "deleted");
  const archived = await readMemoryArchive(saved, { view: "operations", taskId: "report", limit: 10 },
    { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "session-1", now: NOW });
  const operation = (archived.operations as Array<{ result?: { status: string; fulfillment?: string } }>).at(-1);
  assert.equal(operation?.result?.status, "unchanged");
  assert.equal(operation?.result?.fulfillment, "full");
});

for (const scenario of ["another_task", "another_application", "subagent", "missing_target", "unknown_scope", "old_revision", "no_evidence"] as const) {
  test(`unsafe lifecycle selection ${scenario} cannot fall back to Task creation`, async (t) => {
    const h = await harness(t); const request = input("invalid", undefined,
      scenario === "another_task" ? { taskId: "meeting" } : scenario === "subagent" ? { actorKind: "subagent" } : {});
    const intent: Partial<Intent> = scenario === "another_application" ? { action: "reset_scope", itemId: undefined,
      revision: undefined, scope: "application", scopeId: "life" } :
      scenario === "unknown_scope" ? { action: "reset_scope", itemId: undefined, revision: undefined } :
      scenario === "missing_target" ? { itemId: "invented" } : scenario === "old_revision" ? { revision: 42 } :
      scenario === "no_evidence" ? { evidenceQuotes: ["not in current message"] } : {};
    enqueue(h.client, request, intent);
    if (scenario === "subagent") {
      await assert.rejects(h.runtime.prepare(request), /TurnPreparationError/u);
      assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "published");
      return;
    }
    const prepared = await h.runtime.prepare(request);
    assert.notEqual(prepared.decision.memoryOperationResult?.status, "prepared");
    await h.runtime.finish(prepared, complete);
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.status, "published");
    assert.equal(saved.narrative.tasks.length, 2);
  });
}

for (const answerKind of ["resolve", "cancel", "omitted", "retarget"] as const) {
  test(`lifecycle clarification ${answerKind} stays on the bound common path across restart`, async (t) => {
    const h = await harness(t);
    const request = input("clarify-delete", "忘记之前说的附件要求。");
    enqueue(h.client, request, { itemId: undefined, revision: undefined, clarification: "你指哪条附件要求？" });
    const original = await h.runtime.prepare(request);
    h.client.enqueue({ binding: "bound", entryIds: original.decision.pendingClarifications!.map((entry) => entry.entryId), reason: "明确选择待问删除请求" });
    const origin = await h.runtime.registerHostClarification(original, "choose-memory", "你指哪条附件要求？");
    const answer = input("opencode-question-choose-memory-answer", answerKind === "cancel" ? "算了，保留。" : "就是十行脱敏样例那条。");
    answer.context = { ...original.context, turnId: answer.context.turnId }; answer.userObservation.context = answer.context;
    answer.userObservation.metadata = { clarificationOrigin: origin };
    await h.runtime.consumeClarification(original, answer.userObservation);
    await h.runtime.abort(original, "continued by answer");
    if (answerKind === "omitted") h.client.enqueue(noOpUnderstanding());
    else if (answerKind === "cancel") h.client.enqueue({ ...noOpUnderstanding(),
      clarificationResolutions: answerMap(origin!, "formation", answer.userObservation.content, "cancelled") });
    else enqueue(h.client, answer, answerKind === "retarget"
      ? { action: "reset_scope", itemId: undefined, revision: undefined, scope: "task", scopeId: "report" } : {},
      answerMap(origin!, "formation", answer.userObservation.content, "resolved", ["lifecycle"]));
    const active = h.restart().runtime;
    const prepared = await active.prepare(answer);
    assert.equal(prepared.purpose, "memory_formation");
    const outcome = await active.finish(prepared, complete);
    assert.equal(outcome.operationResult?.status, answerKind === "resolve" ? "applied" : answerKind === "cancel" ? "not_formed" : "needs_clarification");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.status, answerKind === "resolve" ? "deleted" : "published");
    assert.equal(saved.narrative.transitions.length, answerKind === "resolve" ? 1 : 0);
    assert.equal(saved.narrative.tasks.length, 2);
  });
}

test("lifecycle presence does not veto independent Task and event operations; malformed actions fail parsing", () => {
  const lifecycle = { action: "reset_scope", scope: "entity", sourceIndexes: [0], evidenceQuotes: ["忘记"], confidence: 1 };
  for (const extra of [{ task: { relation: "new", title: "验收", confidence: 1 } },
    { events: [{ kind: "fact", relation: "create", summary: "样例测试正常", anchors: [], sourceIndexes: [0], confidence: 1 }] }]) {
    const signal = parseTurnUnderstanding({ ...noOpUnderstanding(), lifecycle, ...extra });
    const request = input("mixed", "忘记保存的约定；样例测试正常。");
    const decision = materializeBeforeTurnDecision(signal, {
      document: createEmptyMemoryDocument("user-1", NOW), observation: request.userObservation,
    }, []);
    assert.ok(decision.operationOutcomes!.some((entry) => ["task", "event"].includes(entry.kind) && entry.status === "prepared"));
    assert.ok([...decision.patches ?? [], ...decision.stagedPatches ?? []].some((patch) =>
      patch.op === "upsert_task" || patch.op === "upsert_event"));
  }
  assert.throws(() => parseTurnUnderstanding({ ...noOpUnderstanding(), lifecycle: { ...lifecycle, action: "erase_raw" } }));
});

const compatibleComparison = { status: "resolved_compatible", reason: "Removing saved memory does not conflict with retaining progress.",
  expressionType: "command", relatedRefIds: [], witnesses: [], confidence: 1 };

for (const action of ["delete", "reset_scope", "confirm", "reject"] as const) {
  for (const referenceCase of ["current_id", "current_title", "foreign", "ambiguous", "private", "missing", "focus_mismatch", "conflicting_pair"] as const) {
    test(`${action}: context reference ${referenceCase} validates once without routing or fallback writes`, async (t) => {
      const candidate = action === "confirm" || action === "reject";
      const h = await harness(t, [item(candidate ? { status: "candidate" } : {})]);
      const baseline = await h.store.load("user-1");
      if (referenceCase === "ambiguous") baseline.narrative.tasks[1]!.title = "report";
      if (referenceCase === "private") baseline.narrative.tasks.push({ ...baseline.narrative.tasks[0]!,
        id: "private", title: "private", visibility: "session", ownerSessionId: "other-session" });
      if (referenceCase === "missing") {
        delete baseline.sessions[0]!.focus.currentThreadId;
        delete baseline.sessions[0]!.currentTaskId;
      }
      await h.store.save("user-1", baseline);
      const request = input(`reference-${action}-${referenceCase}`, candidate ? "采用或放弃之前暂存的附件约定。" : undefined);
      if (referenceCase === "missing") delete request.context.taskId;
      if (referenceCase === "focus_mismatch") request.context.taskId = "meeting";
      const taskReference = referenceCase === "conflicting_pair" ? { targetTaskId: "report", targetTaskReference: "meeting" } :
        referenceCase === "current_id" || referenceCase === "focus_mismatch" || referenceCase === "missing"
        ? { targetTaskId: "report" } : referenceCase === "foreign" ? { targetTaskId: "meeting" } :
          { targetTaskReference: referenceCase === "private" ? "private" : "report" };
      const exact = candidate ? { candidateDecision: { action, targets: [{ itemId: "attachment-rule", revision: 1 }],
        targetReference: "附件约定", sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 } } :
        { lifecycle: { action, ...(action === "delete" ? { itemId: "attachment-rule", revision: 1 } :
          { scope: "task", scopeId: "report", facet: "task_domain" }),
          sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 } };
      const understanding = parseTurnUnderstanding({ ...noOpUnderstanding(), schemaVersion: 4,
        task: { relation: "continue", confidence: 1, ...taskReference }, ...exact });
      const directDocument = structuredClone(baseline);
      directDocument.units.push(makeUnit({ id: "direct-user-raw", level: "raw", sessionId: request.context.sessionId,
        turnId: request.context.turnId, sourceIds: [request.userObservation.id], metadata: { observationRole: "user" } }));
      const direct = materializeBeforeTurnDecision(understanding, { document: directDocument, observation: request.userObservation }, []);
      const valid = referenceCase === "current_id" || referenceCase === "current_title";
      assert.equal(candidate ? direct.candidateDecision?.status : direct.candidateFormation?.status,
        valid ? candidate ? "prepared" : "ready" : "needs_clarification");
      assert.deepEqual(direct.transition, { kind: "stay" });
      h.client.enqueue(understanding);
      const prepared = await h.runtime.prepare(request);
      assert.equal(prepared.decision.memoryOperationResult?.status, valid ? "prepared" : "needs_clarification");
      const beforeFinish = await h.store.load("user-1");
      assert.equal(beforeFinish.narrative.items[0]!.revision, 1);
      const outcome = await h.runtime.finish(prepared, complete);
      assert.equal(outcome.operationResult?.status, valid ? "applied" : "needs_clarification");
      const saved = await h.store.load("user-1");
      assert.deepEqual(saved.narrative.tasks, baseline.narrative.tasks);
      assert.deepEqual(saved.narrative.events, baseline.narrative.events);
      assert.deepEqual(saved.sessions[0]!.focus, baseline.sessions[0]!.focus);
      if (!valid) assert.deepEqual(saved.narrative.items, baseline.narrative.items);
      assert.deepEqual(h.client.requests().map((call) => call.purpose), ["signal_understanding"]);
    });
  }
}

for (const action of ["delete", "reset_scope", "confirm", "reject"] as const) {
  test(`${action} accepts supporting understanding without executing another semantic path`, async (t) => {
    const candidate = action === "confirm" || action === "reject";
    const h = await harness(t, [item(candidate ? { status: "candidate" } : {})]);
    const request = input(`metadata-${action}`, action === "confirm" ? "采用之前暂存的十行样例附件约定。" :
      action === "reject" ? "之前暂存的十行样例附件约定不采用了。" : action === "reset_scope" ?
        "清掉这项验收工作保存的报告约定，工作进度保留。" : undefined);
    const exact = candidate ? { candidateDecision: { action, targets: [{ itemId: "attachment-rule", revision: 1 }],
      targetReference: "十行样例", sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 } } :
      { lifecycle: { action, ...(action === "delete" ? { itemId: "attachment-rule", revision: 1 } :
        { scope: "task", scopeId: "report", facet: "task_domain" }),
      sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 } };
    h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 4, ...exact, comparison: compatibleComparison,
      formationHint: { needed: false, sourceIndexes: [], confidence: 1 },
      profileRead: { status: "resolved", candidateItemIds: ["attachment-rule"], selectedItemIds: ["attachment-rule"],
        reason: "Referenced memory", confidence: 1 }, events: [], probeResolutions: [],
      review: { intent: "none", includeEvidence: false, confidence: 1 } });
    const baseline = await h.store.load("user-1");
    const prepared = await h.runtime.prepare(request);
    assert.equal((await h.store.load("user-1")).narrative.items[0]!.revision, 1);
    const outcome = await h.runtime.finish(prepared, complete);
    assert.equal(outcome.operationResult?.status, "applied");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.status, candidate ? action === "confirm" ? "published" : "revoked" : "deleted");
    assert.deepEqual(saved.narrative.tasks, baseline.narrative.tasks);
    assert.deepEqual(saved.narrative.events, baseline.narrative.events);
    assert.deepEqual(saved.narrative.assessments, baseline.narrative.assessments);
    assert.deepEqual(h.client.requests().map((call) => call.purpose), ["signal_understanding"]);
    const prompt = h.client.requests()[0]!.messages.map((message) => message.content).join("\n");
    assert.match(prompt, /OBJECT of the user's instruction/u);
    assert.match(prompt, /explicitly asks to forget its saved memory, use lifecycle ONCE/u);
    assert.match(prompt, /independently clear role formation/u);
  });
}

test("an undisclosed exact target remains unresolved alongside an independent progress event", async (t) => {
  const h = await harness(t);
  const request = input("unresolved-and-progress", "删除保存的某条约定，样例测试已正常完成。");
  h.client.enqueue({ ...noOpUnderstanding(), lifecycle: { action: "delete", itemId: "missing", revision: 1,
    sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 },
    events: [{ kind: "fact", relation: "create", summary: "样例测试正常完成", anchors: [], sourceIndexes: [0], confidence: 1 }] });
  const prepared = await h.runtime.prepare(request);
  assert.equal(prepared.decision.operationOutcomes?.find((entry) => entry.kind === "lifecycle")?.status, "needs_clarification");
  assert.equal(prepared.decision.operationOutcomes?.find((entry) => entry.kind === "event")?.status, "prepared");
  const result = await h.runtime.finish(prepared, complete);
  assert.equal(result.operationResult?.fulfillment, "partial");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "published");
  assert.equal(saved.narrative.events.length, 1);
});

test("early failure stays attached to frozen preparation context, not later focus or an operation target", async (t) => {
  const h = await harness(t); const request = input("failure-context"); delete request.context.taskId;
  const completeJson = h.client.completeJson.bind(h.client);
  t.mock.method(h.client, "completeJson", async (_call: Parameters<typeof completeJson>[0]) => {
    // Change persisted focus while the provider is in flight. No business
    // decision has returned and there is no authorized operation target yet.
    await h.engine.update("user-1", (doc) => { doc.sessions[0]!.focus.currentThreadId = "meeting";
      doc.sessions[0]!.currentTaskId = "meeting"; });
    throw new LlmSchemaError("sensitive provider text");
  });
  await assert.rejects(h.runtime.prepare(request));
  const saved = await h.restart().engine.open(request.context);
  assert.equal(saved.sessions[0]!.preparations![0]!.initialTaskId, "report");
  assert.equal(saved.sessions[0]!.turns[0]!.taskId, undefined, "context is not an operation target");
  assert.equal(saved.sessions[0]!.turns[0]!.lifecycle?.cause, "preparation_failure");
  assert.equal(saved.narrative.items[0]!.status, "published");
  assert.equal(saved.narrative.tasks.length, 2);
  assert.equal(saved.audits!.filter((audit) => audit.status === "failed").length, 2);
  assert.ok(saved.audits!.filter((audit) => audit.status === "failed")
    .every((audit) => audit.metadata?.application === "coding"), "each failed audit retains its own application provenance");
  const access = { entityId: "user-1", spaceId: "plain", application: "coding" as const, sessionId: "session-1", now: NOW };
  const read = (taskId: string, overrides = {}) => readMemoryArchive(saved, { view: "operations", taskId }, { ...access, ...overrides });
  const operations = (await read("report")).operations as Array<Record<string, any>>;
  assert.equal(operations.length, 1);
  assert.equal(operations[0]!.contextTaskId, "report");
  assert.equal(operations[0]!.taskId, undefined);
  assert.equal(operations[0]!.processing.status, "failed");
  assert.equal(operations[0]!.processing.failurePhase, "understand");
  assert.equal(operations[0]!.commit.status, "not_committed");
  const index = await h.store.loadIndex("user-1");
  assert.equal(index.units.some((unit) => unit.level === "raw"), false);
  const indexedPage = await readMemoryArchive(index, { view: "operations", taskId: "report" }, { ...access, sessionId: "" });
  assert.equal((indexedPage.operations as unknown[]).length, 1, "CLI index-only diagnostics use the frozen audit application");
  const indexedSummary = await readMemoryStateSummary(index, { ...access, sessionId: "" }, { taskId: "report" });
  assert.ok("recentFailures" in indexedSummary);
  if ("recentFailures" in indexedSummary) assert.equal(indexedSummary.recentFailures.total, 2);
  assert.equal(((await read("meeting")).operations as unknown[]).length, 0);
  assert.equal((await read("report", { application: "life" })).status, "not_found");
  const summary = await readMemoryStateSummary(saved, access, { taskId: "report" });
  assert.ok("recentFailures" in summary);
  if ("recentFailures" in summary) assert.equal(summary.recentFailures.total, 2);
  const otherSummary = await readMemoryStateSummary(saved, access, { taskId: "meeting" });
  if ("recentFailures" in otherSummary) assert.equal(otherSummary.recentFailures.total, 0);
  assert.doesNotMatch(JSON.stringify(operations), /sensitive provider text/u);
  saved.narrative.tasks[0]!.visibility = "session"; saved.narrative.tasks[0]!.ownerSessionId = "session-1";
  assert.equal((await read("report", { sessionId: "another-session" })).status, "not_found");
});

test("a bound lifecycle cannot discard companions when the signal omits lifecycle", async (t) => {
  const h = await harness(t, [item(), item({ id: "draft", status: "candidate", statement: "报告先写结论。" })]);
  const request = input("bound-companions");
  enqueue(h.client, request, { itemId: undefined, revision: undefined, clarification: "你指哪条附件要求？" });
  const original = await h.runtime.prepare(request);
  const origin = await h.runtime.registerClarification(original, "bound-mixed", "你指哪条附件要求？");
  const answer = input("opencode-question-bound-mixed-answer", "附件那条，另外采用候选。");
  answer.context = { ...original.context, turnId: answer.context.turnId }; answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  await h.runtime.consumeClarification(original, answer.userObservation);
  await h.runtime.finish(original, { ...complete, finishReason: "tool" });
  h.client.enqueue({ ...noOpUnderstanding(), candidateDecision: { action: "confirm", targets: [{ itemId: "draft", revision: 1 }],
    targetReference: "候选", sourceIndexes: [0], evidenceQuotes: [answer.userObservation.content], confidence: 1 } });
  const active = h.restart().runtime;
  const prepared = await active.prepare(answer);
  const rebound = await active.registerClarification(prepared, "bound-mixed-again", prepared.decision.probes![0]!.question);
  assert.ok(origin.target !== undefined && "kind" in origin.target && origin.target.kind === "operations");
  assert.ok(rebound.target !== undefined && "kind" in rebound.target && rebound.target.kind === "operations");
  const originalEntry = origin.target.entries[0]!;
  const reboundEntry = rebound.target.entries.find((entry) => entry.entryId === originalEntry.entryId);
  assert.deepEqual((reboundEntry?.target as any)?.lifecycle,
    pendingTarget(origin).lifecycle,
    "asking again must retain the original frozen operation rather than reopening its authority");
  const requests = prepared.decision.operationOutcomes!.filter((entry) => entry.purpose === "request");
  assert.equal(requests.length, 2);
  const pending = requests.find((entry) => entry.entryId === originalEntry.entryId)!;
  const companion = requests.find((entry) => entry.originPaths[0] === "candidateDecision")!;
  assert.equal(pending.status, "needs_clarification");
  assert.deepEqual(pending.originPaths, original.decision.operationOutcomes!
    .find((entry) => entry.entryId === originalEntry.entryId)!.originPaths);
  assert.equal(companion.status, "prepared");
  assert.ok(companion.effectKeys.length > 0);
  assert.notEqual(companion.entryId, pending.entryId);
  const waiting = await h.store.load("user-1");
  const preparation = waiting.sessions[0]!.preparations!.find((entry) => entry.userMessageId === answer.userObservation.id)!;
  assert.deepEqual(JSON.parse(preparation.decision!.json).operationOutcomes, prepared.decision.operationOutcomes);
  assert.equal(preparation.effectHistory, undefined);
  assert.equal(waiting.narrative.items[1]!.status, "candidate");
  const settled = (await active.finish(prepared, complete)).operationResult!;
  assert.equal(settled.status, "needs_clarification");
  assert.equal(settled.fulfillment, "partial");
  assert.equal(settled.outcomes?.find((entry) => entry.entryId === pending.entryId)?.status, "needs_clarification");
  assert.equal(settled.outcomes?.find((entry) => entry.entryId === companion.entryId)?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "published");
  assert.equal(saved.narrative.items[1]!.status, "published");
  const committed = saved.sessions[0]!.preparations!.find((entry) => entry.userMessageId === answer.userObservation.id)!;
  assert.deepEqual(JSON.parse(committed.operationResult!.json), settled);
  assert.equal(committed.effectHistory?.some((entry) => entry.attribution.entryId === pending.entryId), false);
  const history = committed.effectHistory?.find((entry) => entry.objectKind === "item" && entry.objectId === "draft");
  assert.equal(history?.attribution.entryId, companion.entryId);
  assert.ok(companion.effectKeys.includes(history!.attribution.effectKey));
  validateMemoryDocument(saved);
});

for (const answerKind of ["omitted", "mixed", "retargeted", "cancelled"] as const) test(`bound candidate ${answerKind} answer retains its operation through restart`, async (t) => {
  const h = await harness(t, [item({ status: "candidate" })]);
  const request = input(`candidate-${answerKind}`, "采用附件草稿。");
  const proposal = { action: "confirm" as const, targets: [{ itemId: "attachment-rule", revision: 2 }],
    targetReference: "附件草稿", sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 };
  h.client.enqueue({ ...noOpUnderstanding(), candidateDecision: proposal });
  const prepared = await h.runtime.prepare(request);
  assert.equal(prepared.decision.candidateDecision?.status, "needs_clarification");
  const origin = await h.runtime.registerClarification(prepared, "candidate-question", prepared.decision.probes![0]!.question);
  const answer = input(`opencode-question-candidate-question-answer`, answerKind === "cancelled" ? "算了，取消这次采用请求，草稿先留着。" : "采用原草稿，另外还要加一条要求。");
  answer.context = { ...prepared.context, turnId: answer.context.turnId }; answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  await h.runtime.consumeClarification(prepared, answer.userObservation);
  await h.runtime.abort(prepared, "continued by answer");
  h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
    ...(answerKind === "omitted" ? {} : {
      clarificationResolutions: answerMap(origin, "candidateDecision", answer.userObservation.content,
        answerKind === "cancelled" ? "cancelled" : "resolved", answerKind === "cancelled" ? [] : ["candidateDecision"]),
      ...(answerKind === "cancelled" ? {} : { candidateDecision: { ...proposal,
        targets: [{ itemId: answerKind === "retargeted" ? "another-item" : "attachment-rule", revision: 1 }],
        evidenceQuotes: [answer.userObservation.content] } }),
    }),
    ...(["retargeted", "cancelled"].includes(answerKind) ? {} : {
      task: { relation: "continue", confidence: 1 },
      formationHint: { needed: true, userRequested: true, reason: "新增要求" },
    }),
  });
  if (answerKind === "omitted" || answerKind === "mixed") enqueueNewRule(h.client, answer);
  const active = h.restart().runtime;
  const resumed = await active.prepare(answer);
  const candidateOutcome = resumed.decision.operationOutcomes?.find((entry) =>
    entry.purpose === "request" && (entry.originPaths[0] === "candidateDecision" ||
      entry.originPaths[0] === `continuation:${(origin.target as any).entries[0].entryId}`));
  assert.equal(candidateOutcome?.status, answerKind === "cancelled" ? "not_required" :
    answerKind === "mixed" ? "prepared" : "needs_clarification");
  if (answerKind === "cancelled") {
    assert.equal(candidateOutcome?.reasonCode, "clarification_cancelled");
    assert.equal(resumed.decision.probes?.length ?? 0, 0);
  } else if (answerKind !== "mixed") {
    const rebound = await active.registerClarification(resumed, "candidate-again", resumed.decision.probes![0]!.question);
    const target = (rebound.target as any).entries?.find((entry: any) => entry.target?.action === "confirm")?.target ?? rebound.target;
    for (const key of ["action", "itemId", "revision", "taskId"] as const)
      assert.equal(target[key], pendingTarget(origin)[key], key);
  }
  const receipt = (await active.finish(resumed, complete)).operationResult!;
  assert.equal(receipt.status, answerKind === "cancelled" ? "not_formed" :
    answerKind === "mixed" ? "applied" : "needs_clarification");
  if (answerKind === "omitted") assert.equal(receipt.fulfillment, "partial");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, answerKind === "mixed" ? "published" : "candidate");
  assert.equal(saved.narrative.candidateDecisions?.length ?? 0, answerKind === "mixed" ? 1 : 0);
  assert.equal(saved.narrative.items.length, answerKind === "omitted" || answerKind === "mixed" ? 2 : 1,
    JSON.stringify({ outcomes: resumed.decision.operationOutcomes, warnings: resumed.decision.warnings, diagnostics: resumed.decision.diagnostics }));
  assert.equal(h.client.requests().length, answerKind === "omitted" || answerKind === "mixed" ? 3 : 2);
});

test("mixed exact and formation writes share the host gate without excluding one another", async (t) => {
  const h = await harness(t); const request = input("mixed-delete", "忘记附件记忆，另外新增一条日期要求。");
  h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, task: { relation: "continue", confidence: 1 },
    comparison: { status: "resolved_compatible", reason: "独立日期要求", relatedRefIds: [], witnesses: [], confidence: 1 },
    lifecycle: { action: "delete", itemId: "attachment-rule", revision: 1,
    sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 },
    formationHint: { needed: true, userRequested: true, mode: "new", sourceIndexes: [0], confidence: 1 } });
  enqueueNewRule(h.client, request);
  const baseline = await h.store.load("user-1");
  const prepared = await h.runtime.prepare(request);
  assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
  assert.equal(prepared.decision.memoryOperationResult?.notifyUser, true);
  assert.ok(prepared.decision.operationOutcomes?.filter((entry) => entry.purpose === "request" && entry.reasonCode !== "expanded_into_operations")
    .every((entry) => entry.status === "prepared"), JSON.stringify({outcomes: prepared.decision.operationOutcomes, warnings: prepared.decision.warnings, diagnostics: prepared.decision.diagnostics}));
  assert.deepEqual((await h.store.load("user-1")).narrative.items, baseline.narrative.items);
  const result = await h.runtime.finish(prepared, complete);
  assert.equal(result.operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "deleted");
  assert.equal(saved.narrative.items[1]!.status, "published");
  assert.deepEqual(saved.narrative.tasks, baseline.narrative.tasks);
  assert.deepEqual(saved.narrative.events, baseline.narrative.events);
  // Only the deleted rule has a before/after transition; a newly published
  // independent rule has no predecessor to transition from.
  assert.equal(saved.narrative.transitions.length, 1, JSON.stringify({
    outcomes: prepared.decision.operationOutcomes,
    warnings: prepared.decision.warnings,
    diagnostics: prepared.decision.diagnostics,
  }));
  assert.equal(h.client.requests().length, 2, "one understanding pass and the ordinary formation pass");
  const page = await readMemoryArchive(saved, { view: "operations", taskId: "report" },
    { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "session-1", now: NOW });
  const rows = page.operations as Array<Record<string, any>>;
  assert.equal(rows.length, 1);
  assert.equal(rows[0]!.result.status, "applied");
  assert.equal(rows[0]!.processing.failurePhase, undefined);
});

for (const route of ["module", "host"] as const) {
  for (const answerKind of ["resolve", "cancel", "unclear", "switch"] as const) {
    test(`operation ambiguity ${route}/${answerKind} uses the bound question across restart`, async (t) => {
      const h = await harness(t);
      const request = input("clarify-operation", "之前保存的附件约定现在不要了。");
      const question = "你是撤回附件约定，还是删除保存的这条记忆？";
      h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 5,
        operationClarification: { kind: "operation", question } });
      const original = await h.runtime.prepare(request);
      const baseline = await h.store.load("user-1");
      assert.equal(original.decision.memoryOperationResult?.status, "needs_clarification");
      assert.equal(original.decision.memoryOperationResult?.reason, question);
      assert.equal(original.taskId, "report");
      assert.equal(original.stagedPatches.length, 0);
      assert.equal(original.stagedCommands?.length ?? 0, 0);
      h.client.enqueue({ binding: "unbound", entryIds: [], reason: "普通会议问题" });
      assert.equal(await h.runtime.registerHostClarification(original, "unrelated", "会议定在几点？"), undefined);
      if (route === "host") h.client.enqueue({ binding: "bound",
        entryIds: original.decision.pendingClarifications!.map((entry) => entry.entryId), reason: "明确选择操作歧义请求" });
      const origin = route === "module" ? await h.runtime.registerClarification(original, "choose-operation", question) :
        await h.runtime.registerHostClarification(original, "choose-operation", question);
      assert.equal((origin!.target as { kind: string }).kind, "operations");
      const answer = input("opencode-question-choose-operation-answer", answerKind === "resolve" ? "删除保存的记忆。" :
        answerKind === "cancel" ? "算了，先保留。" : answerKind === "switch" ? "改去另一项工作。" : "我还没想好。");
      answer.context = { ...original.context, turnId: answer.context.turnId };
      answer.userObservation.context = answer.context;
      answer.userObservation.metadata = { clarificationOrigin: origin };
      await h.runtime.consumeClarification(original, answer.userObservation);
      await h.runtime.abort(original, "continued by answer");
      if (answerKind === "resolve") h.client.enqueue({ ...noOpUnderstanding(), lifecycle: {
        action: "delete", itemId: "attachment-rule", revision: 1, sourceIndexes: [0],
        evidenceQuotes: [answer.userObservation.content], confidence: 1 },
        clarificationResolutions: answerMap(origin!, "operation", answer.userObservation.content, "resolved", ["lifecycle"]) });
      else h.client.enqueue({ ...noOpUnderstanding(),
        ...(answerKind === "cancel" ? { clarificationResolutions: answerMap(origin!, "operation", answer.userObservation.content, "cancelled") } : {}),
        ...(answerKind === "unclear" ? { operationClarification: { kind: "operation", question } } : {}),
        ...(answerKind === "switch" ? { task: { relation: "new", title: "another", confidence: 1 } } : {}),
      });
      const active = h.restart().runtime;
      const prepared = await active.prepare(answer);
      const result = await active.finish(prepared, complete);
      assert.equal(result.operationResult?.status, answerKind === "resolve" ? "applied" :
        answerKind === "cancel" ? "not_formed" : "needs_clarification");
      const saved = await h.store.load("user-1");
      assert.equal(saved.narrative.items[0]!.status, answerKind === "resolve" ? "deleted" : "published");
      assert.deepEqual(saved.narrative.tasks, baseline.narrative.tasks);
      assert.deepEqual(saved.sessions[0]!.focus, baseline.sessions[0]!.focus);
      assert.equal(saved.narrative.transitions.length, answerKind === "resolve" ? 1 : 0);
      assert.deepEqual((await active.finish(prepared, complete)).operationResult, result.operationResult,
        "repeated delivery reuses the result");
      const calls = h.client.requests();
      assert.ok(calls.every((call) => call.purpose === "signal_understanding"));
      assert.deepEqual(calls.map((call) => call.messages.some((message) => message.content.startsWith("REGISTERED_REQUESTS\n"))),
        [false, true, ...(route === "host" ? [true] : []), false],
        "only initial/answer understanding and the explicitly requested host binding checks run");
    });
  }
}

test("diagnostic fallback supports old and audit-only failures but never overrides an actual target", async (t) => {
  const h = await harness(t); const request = input("diagnostic-fallback");
  t.mock.method(h.client, "completeJson", async () => { throw new LlmSchemaError("provider text"); });
  await assert.rejects(h.runtime.prepare(request));
  const saved = await h.store.load("user-1");
  const access = { entityId: "user-1", spaceId: "plain", application: "coding" as const, sessionId: "session-1", now: NOW };
  const read = (taskId: string, overrides = {}) => readMemoryArchive(saved, { view: "operations", taskId }, { ...access, ...overrides });
  const countFailures = async (taskId: string, overrides = {}) => {
    const summary = await readMemoryStateSummary(saved, { ...access, ...overrides }, { taskId });
    assert.ok("recentFailures" in summary);
    return "recentFailures" in summary ? summary.recentFailures.total : -1;
  };
  for (const audit of saved.audits ?? []) if (audit.metadata) delete audit.metadata.contextTaskId;
  assert.equal(((await read("report")).operations as unknown[]).length, 1, "old preparation supplies frozen context");
  assert.equal(await countFailures("report"), 2);
  const failure = saved.audits!.find((audit) => audit.metadata?.operation === "prepare_turn")!;
  // Later preparation history may be unavailable; the error's own frozen
  // provenance remains diagnostic only, without inventing a Turn target.
  saved.sessions[0]!.preparations = [];
  saved.audits = [failure];
  failure.metadata = { ...failure.metadata, contextTaskId: "report", application: "coding" };
  assert.equal(((await read("report", { sessionId: "another-session" })).operations as unknown[]).length, 1);
  assert.equal(await countFailures("report", { sessionId: "another-session" }), 1);
  failure.taskId = "meeting";
  assert.equal(((await read("report")).operations as unknown[]).length, 0);
  assert.equal(await countFailures("report"), 0);
  assert.equal(((await read("meeting")).operations as unknown[]).length, 1);
  assert.equal(await countFailures("meeting"), 1);
  delete failure.taskId;
  delete failure.metadata.application;
  saved.units = saved.units.filter((unit) => unit.turnId !== request.context.turnId);
  assert.equal(((await read("report", { sessionId: "another-session" })).operations as unknown[]).length, 0);
  assert.equal(await countFailures("report", { sessionId: "another-session" }), 0);
  failure.metadata.application = "life";
  assert.equal(((await read("report")).operations as unknown[]).length, 0);
  assert.equal(await countFailures("report"), 0);
  failure.metadata.application = "coding";
  failure.narrativeSpaceId = "another-space";
  assert.equal(((await read("report")).operations as unknown[]).length, 0);
  assert.equal(await countFailures("report"), 0);
  delete failure.narrativeSpaceId;
  const other = ensureNarrativeSpace(saved, "another-space", { protocolId: "plain", now: NOW }).space;
  other.state.tasks = structuredClone(saved.narrative.tasks);
  assert.equal(((await read("report", { spaceId: "another-space" })).operations as unknown[]).length, 0,
    "legacy unspecified space means default space, not every space with the same Task ID");
  assert.equal(await countFailures("report", { spaceId: "another-space" }), 0);
});

test("operation catalog discloses only current authorized scope; deleted is operation history only", async (t) => {
  const h = await harness(t, [item(), item({ id: "other", scopeId: "meeting" }), item({ id: "deleted", status: "deleted" })]);
  const request = input();
  const catalog = buildLifecycleCatalog({ document: await h.store.load("user-1"), observation: request.userObservation, transcript: request.transcript });
  assert.deepEqual(catalog.items.map((entry) => entry.id), ["attachment-rule", "deleted"]);
});

for (const retry of ["controlled", "fresh_request"] as const) {
  test(`atomic storage failure leaves deletion unapplied, ${retry} commits only once`, async (t) => {
    const h = await harness(t); const request = input(); enqueue(h.client, request);
    const prepared = await h.runtime.prepare(request);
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
    const unchanged = await h.store.load("user-1");
    assert.equal(unchanged.narrative.items[0]!.status, "published");
    assert.equal(unchanged.narrative.transitions.length, 0);
    if (retry === "controlled") {
      assert.equal((await h.runtime.recover(prepared, complete)).operationResult?.status, "applied");
    } else {
      const fresh = input("delete-again"); enqueue(h.client, fresh);
      const active = h.restart().runtime; const next = await active.prepare(fresh);
      assert.equal((await active.finish(next, complete)).operationResult?.status, "applied");
      await assert.rejects(h.runtime.recover(prepared, complete));
    }
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.status, "deleted");
    assert.equal(saved.narrative.transitions.length, 1);
  });
}

test("restart restores prepared deletion through the shared recovery without another understanding call", async (t) => {
  const h = await harness(t); const request = input(); enqueue(h.client, request);
  await h.runtime.prepare(request);
  const active = h.restart().runtime; const restored = await active.prepare(request);
  assert.equal(h.client.requests().length, 1);
  assert.equal((await active.finish(restored, complete)).operationResult?.status, "applied");
  assert.equal((await h.store.load("user-1")).narrative.transitions.length, 1);
});

test("new membership also blocks an initially empty scope reset", async (t) => {
  const h = await harness(t, []); const request = input();
  enqueue(h.client, request, { action: "reset_scope", itemId: undefined, revision: undefined, scope: "task", scopeId: "report" });
  const prepared = await h.runtime.prepare(request);
  await h.engine.update("user-1", (doc) => { doc.narrative.items.push(item()); });
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "failed");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "published");
});

test("facet reset includes expired and held targets but never other facets or terminal history", async (t) => {
  const h = await harness(t, [item({ createdAt: NOW - 2, expiresAt: NOW - 1 }), item({ id: "held", status: "candidate" }),
    item({ id: "constraint", facet: "negative_constraint" }), item({ id: "revoked", status: "revoked", revokedAt: NOW - 1 })]);
  const request = input();
  enqueue(h.client, request, { action: "reset_scope", itemId: undefined, revision: undefined,
    scope: "task", scopeId: "report", facet: "task_domain" });
  const prepared = await h.runtime.prepare(request);
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "applied");
  assert.deepEqual((await h.store.load("user-1")).narrative.items.map((entry) => entry.status),
    ["deleted", "deleted", "published", "revoked"]);
  const page = await readMemoryArchive(await h.store.load("user-1"), { view: "operations", taskId: "report", limit: 10 },
    { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "session-1", now: NOW });
  const receipt = (page.operations as Array<{ result?: { lifecycle?: { facet?: string } } }>).at(-1)?.result;
  assert.equal(receipt?.lifecycle?.facet, "task_domain");
});

test("application reset works without a current Task and does not create one", async (t) => {
  const h = await harness(t, [item({ scope: "application", scopeId: "coding", facet: "negative_constraint" })]);
  await h.engine.update("user-1", (doc) => { doc.sessions[0]!.focus = { currentRole: "mainline" };
    delete doc.sessions[0]!.currentTaskId; doc.narrative.tasks = []; });
  const request = input(); delete request.context.taskId;
  enqueue(h.client, request, { action: "reset_scope", itemId: undefined, revision: undefined, scope: "application", scopeId: "coding" });
  const prepared = await h.runtime.prepare(request);
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "deleted");
  assert.deepEqual(saved.narrative.tasks, []);
  assert.equal(saved.sessions[0]!.focus.currentThreadId, undefined);
});

test("ready lifecycle cannot be reopened by a host question", async (t) => {
  const h = await harness(t); const request = input(); enqueue(h.client, request);
  const original = await h.runtime.prepare(request);
  const origin = await h.runtime.registerHostClarification(original, "delete-ready", "是十行样例那条吗？");
  assert.equal(origin, undefined);
  const answer = input("opencode-question-delete-ready-answer", "是的，就是十行样例那条。");
  answer.context = { ...original.context, turnId: answer.context.turnId }; answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  await assert.rejects(h.runtime.consumeClarification(original, answer.userObservation), /does not belong/u);
  assert.equal(h.client.requests().length, 1, "a ready operation is not offered to the binding model");
  assert.equal((await h.runtime.finish(original, complete)).operationResult?.status, "applied");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "deleted");
});

test("logical deletion invalidates explicit rule dependencies, not unrelated progress sharing Raw", async (t) => {
  const h = await harness(t);
  await h.engine.update("user-1", (doc) => {
    const baseline = narrativeMutationBaseline(doc.narrative.items[0]!);
    h.engine.applyPatches(doc, [{ op: "add_unit", unit: makeUnit({ id: "dependent", scope: "task", scopeId: "report",
      taskId: "report", sourceIds: ["raw-origin"], ruleDependencies: [{ ...baseline, spaceId: "plain" }] }) },
      { op: "add_unit", unit: makeUnit({ id: "progress", scope: "task", scopeId: "report", taskId: "report", sourceIds: ["raw-origin"] }) }]);
  });
  const request = input(); enqueue(h.client, request);
  const prepared = await h.runtime.prepare(request);
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.units.find((unit) => unit.id === "dependent")!.status, "stale");
  assert.equal(saved.units.find((unit) => unit.id === "progress")!.status, "active");
  assert.equal(saved.units.find((unit) => unit.id === "raw-origin")!.status, "active");
});

for (const invalidity of ["identity", "content"] as const) {
  test(`delete transition rejects a full snapshot with altered ${invalidity}`, async (t) => {
    const h = await harness(t); const doc = await h.store.load("user-1");
    const before = doc.narrative.items[0]!;
    const after = { ...before, status: "deleted" as const, revision: 2, updatedAt: NOW };
    const transition = makeTransition(invalidity === "identity" ? { ...before, id: "different-id" } : before,
      invalidity === "content" ? { ...after, confidence: 0.1 } : after, "delete", input().context, "report", ["raw-origin"], NOW);
    doc.narrative.transitions.push(transition);
    assert.throws(() => validateMemoryDocument(doc));
  });
}
