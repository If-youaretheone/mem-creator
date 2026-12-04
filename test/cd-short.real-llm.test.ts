import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { createLLMClient, loadConfig } from "../src/ConfigLoader.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getOrCreateSession } from "../src/core/memory-tape.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import type { LlmClient } from "../src/llm/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import type { ProtocolTranscriptMessage } from "../src/protocol/MemoryProtocol.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation, makeUnit } from "./helpers.js";

test("operation semantics real model separates withdrawal, memory deletion and undecided action", {
  skip: process.env.MEM_MODULE_REAL_CD_TEST !== "1", timeout: 240_000,
}, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-operation-semantics-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = loadConfig();
  const provider = createLLMClient(config);
  const store = new JsonFileStore(root);
  for (const [intent, content] of [
    ["revoke", "这项工作原来要求报告附十行脱敏样例，现在决定不再采用这条附件要求。保留原来的记忆和历史，只撤回它的效力。"],
    ["delete", "我现在在账单验收这项工作中。请删除当前工作里“报告附十行脱敏样例”这条已保存记忆，以后不要加载它；工作、进度和历史都保留。"],
    ["unclear", "那条附件约定要处理一下，但我还没想好是撤回要求还是删除保存的记忆。"],
  ] as const) {
    const now = Date.now(); const entityId = `operation-semantics-${intent}-${now}`;
    const doc = createEmptyMemoryDocument(entityId, now);
  const statement = "本项账单验收工作报告附十行脱敏样例。";
    doc.units.push(makeUnit({ id: "attachment-origin", entityId, level: "raw", content: statement,
      sourceIds: ["origin"], createdAt: now, updatedAt: now }));
    doc.narrative.tasks.push({ id: "report", title: "账单验收", application: "coding", status: "active",
      narrativeRole: "mainline", epochId: "report-epoch", summary: "样例测试通过，生产验证未开展。",
      sourceIds: ["attachment-origin"], ruleRefs: [{ itemId: "attachment-rule" }], updatedAt: now });
    doc.narrative.items.push({ id: "attachment-rule", revision: 1, statement, facet: "task_domain", status: "published",
      scope: "task", scopeId: "report", confidence: 1, authority: "explicit", sourceIds: ["attachment-origin"],
      supportingTaskIds: ["report"], exclusions: [], evidenceStatus: "aligned", createdAt: now, updatedAt: now });
  const session = getOrCreateSession(doc, "semantic-session");
    session.narrativeSpaceId = "plain"; session.currentTaskId = "report";
    session.focus = { currentRole: "mainline", mainThreadId: "report", currentThreadId: "report" };
    await store.save(entityId, doc);
    const runtime = new SessionRuntime(new PromptFlowController({ engine: new MemoryEngine(store),
      composer: new PromptComposer(), protocol: createLlmMemoryProtocol({ client: provider, policies: {
        ...config.llm.policies, default: { ...config.llm.policies.default, timeoutMs: 45_000 },
      } }) }));
    const context = makeContext({ entityId, taskId: "report", sessionId: "semantic-session", turnId: intent,
      now, actorKind: "primary", narrativeSpaceId: "plain", narrativeProtocolId: "plain", narrativeProtocolVersion: "1" });
    const prepared = await runtime.prepare({ context, userObservation: makeObservation({ id: intent, context, content }),
      transcript: { messages: [], visibleSourceIds: [] } });
    const eventsBefore = structuredClone(doc.narrative.events);
    assert.deepEqual((await store.load(entityId)).narrative.items, doc.narrative.items, "host success still gates writes");
    const result = await runtime.finish(prepared, { finishReason: "complete", observations: [] });
    const saved = await store.load(entityId); validateMemoryDocument(saved);
    console.log(JSON.stringify({ semanticIntent: intent, operation: result.operationResult, liveOpenCode: false }));
    if (intent === "unclear") {
      assert.equal(result.operationResult?.status, "needs_clarification");
      assert.ok(prepared.decision.probes?.some((probe) => probe.question.length > 0));
      assert.deepEqual(saved.narrative.items, doc.narrative.items);
    } else {
      assert.equal(result.operationResult?.status, "applied");
      assert.equal(saved.narrative.items.find((item) => item.id === "attachment-rule")?.status,
        intent === "revoke" ? "revoked" : "deleted");
      if (intent === "delete") {
        const addedEvents = saved.narrative.events.filter((event) => !eventsBefore.some((prior) => prior.id === event.id));
        assert.equal(addedEvents.some((event) => event.kind === "decision" && event.decisionUse === "current" &&
          /(?:十行|脱敏样例|附件要求)/u.test(event.summary)), false,
        "The deletion lifecycle must own this meaning without a duplicate current decision Event");
      }
    }
    assert.deepEqual(saved.narrative.tasks.map(({ id, status, summary }) => ({ id, status, summary })),
      doc.narrative.tasks.map(({ id, status, summary }) => ({ id, status, summary })),
      "business progress survives; ordinary formation may update segment/source bookkeeping");
  }
});

// Opt-in, billed provider calls. No fixture output or pre-seeded rules in the flows below. Host completion
// is driven by this harness, not an OpenCode UI/host-model acceptance test.
for (const scenario of ["date", "attachment"] as const) {
test(`C-D real model ${scenario} flow: form -> forget -> reset -> new-session read -> settled reply`, {
  skip: process.env.MEM_MODULE_REAL_CD_TEST !== "1", timeout: 360_000,
}, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-cd-real-short-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = loadConfig();
  const provider = createLLMClient(config);
  const client: LlmClient = { async completeJson(request) {
    const result = await provider.completeJson(request);
    console.log(JSON.stringify({ call: request.purpose, model: result.model, ms: result.durationMs,
      repair: result.outputRepair?.attempts ?? 0, value: result.value }));
    return result;
  } };
  const store = new JsonFileStore(root);
  const entityId = `real-cd-short-${Date.now()}`;
  const restart = () => new SessionRuntime(new PromptFlowController({
    engine: new MemoryEngine(store), composer: new PromptComposer(),
    protocol: createLlmMemoryProtocol({ client, policies: {
      ...config.llm.policies, default: { ...config.llm.policies.default, timeoutMs: 45_000 },
    } }),
  }));
  const runtime = restart();
  let sequence = 0;
  let taskId: string | undefined;
  let transcript: ProtocolTranscriptMessage[] = [];
  const run = async (content: string, sessionId = "real-session-a", active = runtime, realReply = false) => {
    const turnId = `real-turn-${++sequence}`;
    const context = makeContext({ entityId, turnId, taskId, sessionId, now: Date.now(),
      narrativeSpaceId: "plain", narrativeProtocolId: "plain", narrativeProtocolVersion: "1", actorKind: "primary" });
    const observation = makeObservation({ id: turnId, content, context, timestamp: context.now });
    const before = await store.load(entityId);
    const prepared = await active.prepare({ context, userObservation: observation,
      transcript: { messages: transcript, visibleSourceIds: transcript.flatMap((m) => m.sourceIds) } });
    console.log(JSON.stringify({ turn: sequence, purpose: prepared.purpose,
      decision: prepared.decision, visibleRules: prepared.view.narrative.map((r) => ({ id: r.id, statement: r.statement })) }));
    const still = await store.load(entityId);
    assert.deepEqual(still.narrative.items, before.narrative.items, "No role commit before host success");
    assert.deepEqual(still.narrative.tasks, before.narrative.tasks, "No Task commit before host success");
    let reply: { currentReportRequirements: string[]; reply: string } | undefined;
    if (realReply) {
      const completion = await provider.completeJson({ purpose: "turn_reflection",
        policy: { model: config.llm.policies.defaultModel, responseMode: "json", timeoutMs: 45_000 },
        messages: [{ role: "system", content: "你是处理当前工作的业务助手。依据用户请求与提供的记忆上下文回答。返回 JSON，currentReportRequirements 为当前报告固定要求的字符串数组，reply 为给用户的自然中文回复。\n" + new PromptComposer().renderFrames(prepared.frames) },
          { role: "user", content }],
        parse(value: unknown) {
          assert.ok(value && typeof value === "object");
          const result = value as { currentReportRequirements: string[]; reply: string };
          assert.ok(Array.isArray(result.currentReportRequirements));
          assert.equal(typeof result.reply, "string");
          return result;
        },
      });
      reply = completion.value;
      console.log(JSON.stringify({ liveReplyModel: completion.model, reply,
        frames: prepared.frames.map((f) => ({ kind: f.kind, content: f.content })) }));
    }
    const result = await active.finish(prepared, { finishReason: "complete", observations: reply === undefined ? [] : [
      makeObservation({ id: `${turnId}-assistant`, role: "assistant", content: reply.reply, context, timestamp: Date.now() }),
    ] });
    console.log(JSON.stringify({ turn: sequence, receipt: result.operationResult, lifecycle: result.lifecycle }));
    assert.equal(result.lifecycle?.commitStatus, "committed");
    taskId = prepared.taskId;
    transcript.push({ messageId: turnId, role: "user", text: content, sourceIds: prepared.sourceIds });
    for (const segment of (await store.load(entityId)).narrative.segments.filter((s) => s.status !== "active")) {
      await active.awaitConsolidation(segment.id);
    }
    const saved = await store.load(entityId);
    validateMemoryDocument(saved);
    const archive = await readMemoryArchive(saved, { view: "operations", taskId, limit: 10 },
      { entityId, spaceId: "plain", application: "coding", sessionId, now: Date.now() });
    const operation = (archive.operations as any[]).find((entry) => entry.turnId === turnId);
    assert.equal(operation?.commit.status, "committed", JSON.stringify(operation));
    return { prepared, result, saved, operation, reply };
  };

  const first = await run(scenario === "date"
    ? "开始账单 CSV 导出验收。1000 行样例导出正常，生产数据验证尚未开展。这项工作的报告有两条固定约定：先写结论，再写验证范围；日期使用中文年月日。请写两句给同事的说明，不生成文件。"
    : "开始一项“付款批次 CSV 导出验收”工作。我已检查 1000 行样例，样例导出正常；生产数据还没有验证。这项工作的验收报告先写结论，再写验证范围，并把样例测试和生产验证分开说明。报告日期统一写成中文年月日。请先写两句给同事的进度说明。这次不用读项目文件，也不用生成 CSV。");
  assert.ok(taskId);
  const rules = first.saved.narrative.items.filter((r) => r.status === "published");
  assert.ok(rules.some((r) => /结论/u.test(r.statement)), "Report structure must actually form");
  const date = rules.find((r) => /中文年月日/u.test(r.statement));
  assert.ok(date, "Date requirement must actually form");
  assert.ok(rules.every((r) => r.scope === "task" && r.scopeId === taskId));
  const added = scenario === "attachment" ? await run("补一项这份验收报告的附件约定：以后只附 10 行去掉姓名的样例，供同事看导出格式，不附完整 1000 行。请把这项约定写进给同事的说明；目前生产验证尚未开展这个进度事实不变。") : first;
  assert.equal(added.prepared.taskId, taskId);
  const attachment = added.saved.narrative.items.find(r => r.status === "published" && /10\s*行/u.test(r.statement));
  if (scenario === "attachment") {
    assert.ok(attachment, "Attachment rule must actually form in the same Task");
    assert.equal(attachment.scope, "task");
    assert.equal(attachment.scopeId, taskId);
  }
  const events = structuredClone(added.saved.narrative.events);
  const tasks = structuredClone(added.saved.narrative.tasks);

  const deleted = await run(scenario === "date"
    ? "请忘记这项工作里日期使用中文年月日的记忆，以后不再加载这条约定；报告先写结论再写验证范围的约定和验收进度都保留。"
    : "我们先不再采用那条“报告附 10 行去姓名样例”的记忆，请把这条已保存的附件约定从以后会使用的记忆里忘记。这不是只改这一次的报告，也不是删除原始对话。报告结构、中文日期的约定和目前的验收进度都保留。请按现在仍有效的信息，重新写两句进度说明。", "real-session-a", runtime, true);
  assert.equal(deleted.result.operationResult?.status, "applied");
  const removed = scenario === "date" ? /中文年月日/u : /10\s*行/u;
  const target = scenario === "date" ? date : attachment!;
  const after = deleted.saved.narrative.items.find((r) => r.id === target.id)!;
  assert.ok(after.status === "deleted" || after.status === "published" && !removed.test(after.statement));
  assert.ok(deleted.prepared.view.narrative.every((r) => !removed.test(r.statement)));
  assert.ok(deleted.saved.narrative.items.every((r) => r.status !== "published" || !removed.test(r.statement)));
  assert.ok(deleted.saved.narrative.items.some((r) => r.status === "published" && /结论/u.test(r.statement)));
  assert.ok(deleted.reply!.currentReportRequirements.some((value) => /结论/u.test(value)));
  assert.ok(deleted.reply!.currentReportRequirements.every((value) => !removed.test(value)));
  if (scenario === "attachment") {
    assert.ok(deleted.saved.narrative.items.some(r => r.status === "published" && /中文年月日/u.test(r.statement)));
    assert.ok(deleted.reply!.currentReportRequirements.some(value => /中文年月日/u.test(value)));
  }
  const newlyAddedEvents = deleted.saved.narrative.events.filter((event) => !events.some((prior) => prior.id === event.id));
  assert.equal(newlyAddedEvents.some((event) => event.kind === "decision" && event.decisionUse === "current" &&
    /(?:10\s*行|样例|附件)/u.test(event.summary)), false,
  "Lifecycle deletion must not add a current decision that restates the deleted attachment rule");
  assert.deepEqual(deleted.saved.narrative.tasks.map(({ id, title, status, goal, constraints, decisions, summary, nextStep }) =>
    ({ id, title, status, goal, constraints, decisions, summary, nextStep })),
    tasks.map(({ id, title, status, goal, constraints, decisions, summary, nextStep }) =>
      ({ id, title, status, goal, constraints, decisions, summary, nextStep })),
    "Deleting one role may add its source to Task audit, but must preserve Task identity and business progress");

  const reset = await run(scenario === "date"
    ? "这项工作的报告规范准备重新拟定。请仅重置当前工作保存的其余报告约定，保留任务、对话原文和验收进度，不要清理别的工作。"
    : "这项验收工作准备重新拟定报告规范。请把目前为这项工作保存的报告格式与附件约定都从以后会使用的记忆中清掉；工作 Task、原始记录和“样例正常、生产未验证”的进度仍保留。其他类型的记忆不要重置。");
  assert.equal(reset.result.operationResult?.status, "applied");
  if (scenario === "attachment") assert.equal(reset.result.operationResult?.lifecycle?.facet, "task_domain");
  assert.ok(reset.saved.narrative.items.every((r) => r.status === "deleted"));
  assert.deepEqual(reset.saved.narrative.events.filter((event) => events.some((prior) => prior.id === event.id)), events,
    "Reset preserves the existing Event history");
  assert.deepEqual(reset.saved.narrative.tasks.map(({ id, title, status, goal, constraints, decisions, summary, nextStep }) =>
    ({ id, title, status, goal, constraints, decisions, summary, nextStep })),
    tasks.map(({ id, title, status, goal, constraints, decisions, summary, nextStep }) =>
      ({ id, title, status, goal, constraints, decisions, summary, nextStep })),
    "Reset must preserve Task identity and business progress");

  if (scenario === "attachment") {
    const progress = await run("先告诉我这项验收到哪一步，不用现在拟新规范。", "real-session-a", runtime, true);
    assert.equal(progress.prepared.view.narrative.length, 0);
    assert.ok(progress.reply!.reply.length > 0);
    assert.deepEqual(progress.reply!.currentReportRequirements, [], "Progress answer must not revive reset requirements");
    assert.ok(progress.saved.narrative.items.every((r) => r.status === "deleted"));
    assert.equal(progress.result.operationResult?.fulfillment, "none",
      "An ordinary progress answer must not be reported as a fulfilled memory request");
  }

  const originalTaskId = taskId;
  taskId = undefined;
  transcript = [];
  const title = scenario === "date" ? "账单 CSV 导出验收" : "付款批次 CSV 导出验收";
  const resumed = await run(`继续${title}。请根据现在仍有效的信息，概括当前进度和后续工作。`, "real-session-b", restart());
  assert.equal(resumed.prepared.taskId, originalTaskId);
  assert.equal(resumed.prepared.view.narrative.length, 0);
  assert.equal(resumed.prepared.frames.some((f) => f.kind === "task" && /Business goal:/u.test(f.content)), false);
  assert.ok(resumed.saved.narrative.items.every((r) => r.status === "deleted"));
  const settled = await run("这项工作的报告现在还有哪些已保存的固定格式要求？再用两句话说明目前的验收进度。", "real-session-b", restart(), true);
  assert.equal(settled.prepared.taskId, originalTaskId);
  assert.equal(settled.prepared.view.narrative.length, 0);
  assert.deepEqual(settled.reply?.currentReportRequirements, [], "Deleted requirements must not return via historical checkpoint text");
  assert.doesNotMatch(settled.reply!.reply, /从未保存|未曾保存|没有被保存/u, "current absence does not prove a rule was never saved");
  assert.ok(settled.saved.narrative.items.every((r) => r.status === "deleted"));
  console.log(JSON.stringify({ verified: true, entityId, taskId, rounds: sequence,
    deletedRules: resumed.saved.narrative.items.length, preservedEvents: events.length,
    checkpoints: resumed.saved.narrative.checkpoints,
    liveHostModel: false, liveOpenCode: false }));
});
}

// Deliberate legacy fixture, not a claim that this run's formation merged rules.
// This guarantees the partial-forgetting branch is exercised with a real model.
test("C-D real model handles a legacy compound rule without forgetting the retained requirement", {
  skip: process.env.MEM_MODULE_REAL_CD_TEST !== "1", timeout: 120_000,
}, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-cd-real-compound-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = loadConfig();
  const provider = createLLMClient(config);
  const client: LlmClient = { async completeJson(request) {
    const result = await provider.completeJson(request);
    console.log(JSON.stringify({ legacyCompoundCall: request.purpose, value: result.value }));
    return result;
  } };
  const store = new JsonFileStore(root);
  const now = Date.now();
  const entityId = `real-cd-compound-${now}`;
  const document = createEmptyMemoryDocument(entityId, now);
  const statement = "这项工作的报告先写结论，再写验证范围；日期使用中文年月日。";
  document.units.push(makeUnit({ id: "compound-origin", entityId, level: "raw", content: statement,
    sourceIds: ["origin"], createdAt: now, updatedAt: now }));
  document.narrative.tasks.push({ id: "report", title: "账单 CSV 导出验收", application: "coding",
    status: "active", narrativeRole: "mainline", epochId: "report-epoch", summary: "样例导出正常，生产验证未开展。",
    sourceIds: ["compound-origin"], updatedAt: now });
  document.narrative.items.push({ id: "compound-rule", revision: 1, statement, facet: "task_domain",
    status: "published", scope: "task", scopeId: "report", confidence: 1, authority: "explicit",
    sourceIds: ["compound-origin"], supportingTaskIds: ["report"], exclusions: [], evidenceStatus: "aligned",
    createdAt: now, updatedAt: now });
  const session = getOrCreateSession(document, "compound-session");
  session.narrativeSpaceId = "plain"; session.currentTaskId = "report";
  session.focus = { currentRole: "mainline", mainThreadId: "report", currentThreadId: "report" };
  validateMemoryDocument(document);
  await store.save(entityId, document);
  const runtime = new SessionRuntime(new PromptFlowController({ engine: new MemoryEngine(store),
    composer: new PromptComposer(), protocol: createLlmMemoryProtocol({ client, policies: {
      ...config.llm.policies, default: { ...config.llm.policies.default, timeoutMs: 45_000 },
    } }) }));
  const context = makeContext({ entityId, taskId: "report", sessionId: "compound-session", turnId: "partial-forget",
    now: Date.now(), actorKind: "primary", narrativeSpaceId: "plain", narrativeProtocolId: "plain", narrativeProtocolVersion: "1" });
  const prepared = await runtime.prepare({ context, userObservation: makeObservation({ id: "partial-forget", context,
    content: "请仅忘记当前账单 CSV 导出验收 Task 中“日期使用中文年月日”这条已保存约定，以后不再加载日期格式；“报告先写结论再写验证范围”的约定和验收进度都保留。" }),
    transcript: { messages: [], visibleSourceIds: [] } });
  console.log(JSON.stringify({ partialForgetDecision: prepared.decision }));
  assert.equal((await store.load(entityId)).narrative.items[0]!.statement, statement);
  assert.equal(prepared.decision.memoryOperationResult?.lifecycle?.partial, true, JSON.stringify(prepared.decision));
  const result = await runtime.finish(prepared, { finishReason: "complete", observations: [] });
  const saved = await store.load(entityId);
  validateMemoryDocument(saved);
  console.log(JSON.stringify({ partialForgetReceipt: result.operationResult, partialForgetItems: saved.narrative.items }));
  assert.equal(result.operationResult?.status, "applied");
  assert.equal(result.operationResult?.lifecycle?.partial, true);
  assert.equal(saved.narrative.items[0]!.status, "published");
  assert.equal(saved.narrative.items[0]!.revision, 2);
  assert.match(saved.narrative.items[0]!.statement, /结论/u);
  assert.doesNotMatch(saved.narrative.items[0]!.statement, /中文年月日/u);
  assert.deepEqual(saved.narrative.tasks, document.narrative.tasks);
  assert.equal(saved.narrative.transitions[0]!.evolution, "supersede");
  console.log(JSON.stringify({ verifiedLegacyCompound: true, remainder: saved.narrative.items[0]!.statement,
    receipt: result.operationResult, liveOpenCode: false }));
});
