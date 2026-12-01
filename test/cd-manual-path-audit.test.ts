import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { validateMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

// Provider-boundary scenario audit, NOT a simulation of DeepSeek's language accuracy.
// Start empty rather than pre-seeding the objects whose creation is under test.
const NOW = 1_700_000_000_000;
const complete = { finishReason: "complete" as const, observations: [] };
const structure = "报告先写结论，再写验证范围；样例测试和生产验证分开说明。";
const date = "本项工作的报告日期使用中文年月日。";
const attachment = "本项工作的验收报告只附十行脱敏样例，不附完整一千行。";
const progress = "1000 行样例导出正常，生产数据验证尚未开展。";

async function harness(t: TestContext) {
  const root = await mkdtemp(path.join(tmpdir(), "cd-manual-audit-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const store = new JsonFileStore(root);
  const client = new FakeLlmClient();
  const restart = () => new SessionRuntime(new PromptFlowController({
    engine: new MemoryEngine(store, { now: () => NOW }),
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } }),
    composer: new PromptComposer(), now: () => NOW,
  }));
  let sequence = 0;
  const request = (content: string, taskId?: string, sessionId = "session-1") => {
    const turnId = `audit-${++sequence}`;
    const context = makeContext({ turnId, taskId, sessionId, narrativeSpaceId: "plain",
      narrativeProtocolId: "plain", narrativeProtocolVersion: "1", actorKind: "primary" });
    return { context, userObservation: makeObservation({ id: turnId, content, context }),
      transcript: { messages: [], visibleSourceIds: [] } };
  };
  return { store, client, restart, request, runtime: restart() };
}

function understanding(task: Record<string, unknown>, extra = {}) {
  return { ...noOpUnderstanding(), schemaVersion: 4, task: { confidence: 1, ...task }, ...extra };
}

function formation(statements: string[], quote: string) {
  return { schemaVersion: 1, depth: "direct", ambiguities: [], proposals: statements.map((statement) => ({
    action: "new", statement, facet: "task_domain", authority: "explicit", basis: "explicit_statement",
    scope: "task", confidence: 1, sourceIndexes: [0], evidenceQuotes: [quote],
  })) };
}

async function openTask(h: Awaited<ReturnType<typeof harness>>, withFormation = true, pollutedGoal = false, explicitNoFormation = false) {
  const content = `开始付款批次 CSV 导出验收。${progress}${structure}${date}请写两句说明，不生成文件。`;
  const request = h.request(content);
  h.client.enqueue(understanding({ relation: "new", title: "付款批次 CSV 导出验收",
    goal: pollutedGoal ? `整理报告。${date}` : "整理付款批次的导出验收说明。",
    constraints: [structure, date] }, {
    events: [{ relation: "create", kind: "fact", summary: progress, sourceIndexes: [0], confidence: 1, anchors: [] }],
    ...(withFormation ? { formationHint: { needed: true, sourceIndexes: [0], confidence: 1 } } :
      explicitNoFormation ? { formationHint: { needed: false, reason: "本次理解未识别出规则形成请求。", sourceIndexes: [0], confidence: 1 } } : {}),
  }));
  if (withFormation) h.client.enqueueFormation("formationHint", formation([structure, date], content));
  const prepared = await h.runtime.prepare(request);
  if (!withFormation) {
    const frame = prepared.frames.find((entry) => entry.content.includes(explicitNoFormation ? "formation_not_requested" : "formation_routing_unspecified"));
    assert.ok(frame);
    assert.match(frame.content, /not a memory-save receipt/u);
    assert.match(frame.content, /extra user confirmation/u);
  }
  const before = await h.store.load("user-1");
  assert.equal(before.narrative.tasks.length, 0);
  assert.equal(before.narrative.items.length, 0);
  assert.equal(before.narrative.events.length, 0);
  await h.runtime.finish(prepared, complete);
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.tasks.length, 1);
  assert.ok(saved.narrative.events.some((event) => event.summary === progress));
  return saved.narrative.tasks[0]!.id;
}

test("explicit no-formation remains a successful Task turn, never a fabricated rule save or forced clarification", async (t) => {
  const h = await harness(t);
  const taskId = await openTask(h, false, false, true);
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.length, 0);
  const rows = await readMemoryArchive(saved, { view: "operations", taskId, limit: 10 },
    { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "session-1", now: NOW });
  const operation = (rows.operations as any[])[0]!;
  assert.equal(operation.commit.status, "committed");
  assert.equal(operation.result.operation, "integrate_memory");
  assert.equal(operation.result.status, "applied");
  assert.deepEqual(operation.result.items, []);
  assert.deepEqual(operation.formationRouting, { status: "not_requested", code: "formation_not_requested" });
  assert.deepEqual(h.client.requests().map((call) => call.purpose), ["signal_understanding"]);
});

test("C-D original four rounds: empty Task -> rules -> attachment -> delete -> facet reset -> restarted read", async (t) => {
  const h = await harness(t);
  const taskId = await openTask(h);
  let saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.length, 2);
  assert.ok(saved.narrative.items.every((item) => item.status === "published" && item.scopeId === taskId));
  // Task links are a read-time projection, not another persisted copy of every rule.

  const add = h.request(`${attachment}生产验证仍未开展，请更新说明。`, taskId);
  h.client.enqueue(understanding({ relation: "continue", targetTaskId: taskId }, {
    formationHint: { needed: true, sourceIndexes: [0], confidence: 1 },
    comparison: { status: "resolved_compatible", reason: "附件新增约定与报告结构和日期要求兼容。",
      confidence: 1, relatedRefIds: [], witnesses: [], expressionType: "command", exemption: "none" },
  }));
  h.client.enqueueFormation("formationHint", formation([attachment], add.userObservation.content));
  const addition = await h.runtime.prepare(add);
  assert.equal((await h.store.load("user-1")).narrative.items.length, 2);
  const added = await h.runtime.finish(addition, complete);
  assert.equal(added.operationResult?.status, "applied", JSON.stringify(added.operationResult));
  saved = await h.store.load("user-1");
  const target = saved.narrative.items.find((item) => item.statement === attachment)!;
  assert.ok(target);
  const eventsBefore = structuredClone(saved.narrative.events);
  const taskBefore = structuredClone(saved.narrative.tasks);
  const rawBefore = saved.units.filter((unit) => unit.level === "raw").map((unit) => unit.id);

  const del = h.request("忘记已保存的十行附件约定，今后不再加载这条记忆。保留其他约定与验收进度，请改写两句说明。", taskId);
  h.client.enqueue(understanding({ relation: "continue", targetTaskId: taskId, targetTaskReference: "付款批次 CSV 导出验收" }, { lifecycle: { action: "delete", itemId: target.id,
    revision: target.revision ?? 1, confidence: 1, sourceIndexes: [0], evidenceQuotes: [del.userObservation.content] } }));
  const deletion = await h.runtime.prepare(del);
  assert.equal(deletion.view.narrative.some((item) => item.id === target.id), false);
  assert.ok(deletion.view.narrative.some((item) => item.statement === date));
  assert.equal((await h.store.load("user-1")).narrative.items.find((item) => item.id === target.id)?.status, "published");
  assert.equal((await h.runtime.finish(deletion, complete)).operationResult?.status, "applied");
  saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.find((item) => item.id === target.id)?.status, "deleted");
  assert.deepEqual(saved.narrative.events, eventsBefore);
  assert.deepEqual(saved.narrative.tasks, taskBefore);

  const reset = h.request("只重置这项工作保存的报告格式和附件约定，保留任务、原文和验收进度。", taskId);
  h.client.enqueue(understanding({ relation: "continue", targetTaskId: taskId }, { lifecycle: { action: "reset_scope", scope: "task",
    scopeId: taskId, facet: "task_domain", confidence: 1, sourceIndexes: [0], evidenceQuotes: [reset.userObservation.content] } }));
  const resetting = await h.runtime.prepare(reset);
  assert.equal((await h.runtime.finish(resetting, complete)).operationResult?.status, "applied");
  saved = await h.store.load("user-1");
  assert.ok(saved.narrative.items.every((item) => item.status === "deleted"));
  assert.equal(saved.narrative.transitions.filter((entry) => entry.evolution === "delete").length, 3);
  assert.deepEqual(saved.narrative.events, eventsBefore);
  assert.deepEqual(saved.narrative.tasks, taskBefore);
  assert.ok(rawBefore.every((id) => saved.units.some((unit) => unit.id === id && unit.status === "active")));
  validateMemoryDocument(saved);
  const archive = await readMemoryArchive(saved, { view: "memories", taskId, status: "deleted", limit: 10 },
    { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "session-1", now: NOW });
  assert.equal((archive.memories as unknown[]).length, 3);

  const resumed = h.request("继续付款批次验收，依据当前有效信息写两句说明。", undefined, "session-2");
  h.client.enqueue(understanding({ relation: "resume", targetTaskId: taskId }));
  const recovered = await h.restart().prepare(resumed);
  assert.equal(recovered.view.task?.id, taskId);
  assert.equal(recovered.view.narrative.length, 0);
  assert.equal(recovered.frames.some((frame) => frame.kind === "narrative" && frame.content.includes(attachment)), false);
  assert.deepEqual(h.client.requests().map((call) => call.purpose), ["signal_understanding", "role_formation",
    "signal_understanding", "role_formation", "signal_understanding", "signal_understanding", "signal_understanding"]);
});

for (const withFormation of [false, true]) test(`reset never reloads historical goal as a current rule (formation=${withFormation})`, async (t) => {
  const h = await harness(t);
  const taskId = await openTask(h, withFormation, true);
  let saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.length, withFormation ? 2 : 0);
  assert.deepEqual(h.client.requests().map((call) => call.purpose),
    withFormation ? ["signal_understanding", "role_formation"] : ["signal_understanding"]);
  assert.ok(saved.narrative.tasks[0]!.constraints?.includes(date));
  if (!withFormation) {
    const operations = await readMemoryArchive(saved, { view: "operations", taskId, limit: 10 },
      { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "session-1", now: NOW });
    const first = (operations.operations as any[]).find((entry) => entry.turnId === "audit-1");
    assert.equal(first.commit.status, "committed");
    assert.equal(first.commit.evidence, "saved_result");
    assert.equal(first.result.operation, "integrate_memory");
    assert.deepEqual(first.result.items, [], "a Task result must not claim a rule save");
    assert.deepEqual(first.formationRouting, { status: "not_requested", code: "formation_routing_unspecified" });
    const diagnostic = (new MemoryInspector().inspect(saved, "operations") as any[]).find((entry) => entry.turnId === "audit-1");
    assert.ok(diagnostic.trace.some((entry: any) => entry.code === "formation_routing_unspecified"));
  }
  const request = h.request("重置这项工作保存的报告约定，保留任务和验收进度。", taskId);
  h.client.enqueue(understanding({ relation: "continue" }, { lifecycle: { action: "reset_scope", scope: "task",
    scopeId: taskId, facet: "task_domain", confidence: 1, sourceIndexes: [0], evidenceQuotes: [request.userObservation.content] } }));
  const prepared = await h.runtime.prepare(request);
  assert.equal(prepared.frames.some((frame) => frame.kind === "task" && frame.content.includes(`整理报告。${date}`)), false,
    "historical goal remains stored but is excluded from functional current requirements");
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, withFormation ? "applied" : "unchanged");
  saved = await h.store.load("user-1");
  assert.ok(saved.narrative.tasks[0]!.goal?.includes(date));
});

test("C-D short three rounds: empty Task -> delete date -> reset remaining rules", async (t) => {
  const h = await harness(t);
  const taskId = await openTask(h);
  const dateRule = (await h.store.load("user-1")).narrative.items.find((item) => item.statement === date)!;
  const request = h.request("请忘记日期写成中文年月日的记忆，结构约定和验收进度保留。", taskId);
  h.client.enqueue(understanding({ relation: "continue" }, { lifecycle: { action: "delete", itemId: dateRule.id,
    revision: dateRule.revision ?? 1, sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1 } }));
  const prepared = await h.runtime.prepare(request);
  assert.ok(prepared.view.narrative.some((item) => item.statement === structure));
  assert.ok(prepared.view.narrative.every((item) => item.statement !== date));
  assert.equal((await h.runtime.finish(prepared, complete)).operationResult?.status, "applied");
  const reset = h.request("报告规范重新拟定，清掉这项工作保存的其余报告规范，进度保留。", taskId);
  h.client.enqueue(understanding({ relation: "continue" }, { lifecycle: { action: "reset_scope", scope: "task", scopeId: taskId,
    facet: "task_domain", sourceIndexes: [0], evidenceQuotes: [reset.userObservation.content], confidence: 1 } }));
  const resetting = await h.runtime.prepare(reset);
  assert.equal((await h.runtime.finish(resetting, complete)).operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.tasks.length, 1);
  assert.ok(saved.narrative.items.every((item) => item.status === "deleted"));
  assert.ok(saved.narrative.events.some((event) => event.summary === progress));
  assert.equal(saved.narrative.transitions.filter((entry) => entry.evolution === "delete").length, 2);
});

for (const action of ["delete", "reset_scope"] as const) {
  test(`${action} accepts context-reference metadata for shared current-focus validation`, () => {
    const lifecycle = { action, ...(action === "delete" ? { itemId: "rule", revision: 1 } : { scope: "task", scopeId: "current" }),
      sourceIndexes: [0], evidenceQuotes: ["忘记"], confidence: 1 };
    assert.doesNotThrow(() => parseTurnUnderstanding(understanding({ relation: "continue" }, { lifecycle })));
    assert.doesNotThrow(() => parseTurnUnderstanding(understanding({ relation: "continue", targetTaskId: "current" }, { lifecycle })));
  });
}

for (const action of ["confirm", "reject"] as const) {
  test(`candidate ${action} accepts context-reference metadata for shared current-focus validation`, () => {
    const candidateDecision = { action, targetReference: "这条规则", targets: [{ itemId: "rule", revision: 1 }],
      sourceIndexes: [0], evidenceQuotes: ["采用"], confidence: 1 };
    assert.doesNotThrow(() => parseTurnUnderstanding(understanding({ relation: "continue" }, { candidateDecision })));
    assert.doesNotThrow(() => parseTurnUnderstanding(understanding({ relation: "continue", targetTaskId: "current" }, { candidateDecision })));
  });
}
