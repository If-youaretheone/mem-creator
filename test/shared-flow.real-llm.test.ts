import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { createLLMClient, loadConfig } from "../src/ConfigLoader.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { eventSourcesAvailable, resolveCurrentDecisions } from "../src/core/decision-events.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import type { ProtocolTranscriptMessage } from "../src/protocol/MemoryProtocol.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { validateMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation } from "./helpers.js";

// Billed opt-in test. Real memory-provider output, no seeded business objects.
// The harness supplies host completion; this is NOT OpenCode/UI acceptance.
async function harness(t: test.TestContext) {
  const root = await mkdtemp(path.join(tmpdir(), "shared-flow-real-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = loadConfig();
  // Test-only route override: leave the user's proxy/configuration untouched.
  if (process.env.MEM_MODULE_REAL_DIRECT === "1") {
    delete config.llm.proxy;
    delete config.llm.connectionHost;
  }
  const provider = createLLMClient(config);
  const store = new JsonFileStore(root);
  const entityId = `real-shared-${path.basename(root)}`;
  const restart = () => new SessionRuntime(new PromptFlowController({
    engine: new MemoryEngine(store), composer: new PromptComposer(),
    protocol: createLlmMemoryProtocol({ client: { async completeJson(request) {
      let result;
      try {
        result = await provider.completeJson(request);
      } catch (error) {
        const failure = error as { name?: string; details?: Record<string, unknown> };
        // Only application-owned schema locations and shapes; never provider text.
        if (failure.name === "LlmSchemaError") console.log(JSON.stringify({
          scenario: t.name, call: request.purpose, failure: failure.name,
          issues: failure.details?.issues, issueShapes: failure.details?.issueShapes,
          repair: failure.details?.outputRepair,
        }));
        throw error;
      }
      console.log(JSON.stringify({ scenario: t.name, call: request.purpose, model: result.model,
        ms: result.durationMs, repair: result.outputRepair?.attempts ?? 0, value: result.value }));
      return result;
    } }, policies: { ...config.llm.policies,
      default: { ...config.llm.policies.default, timeoutMs: 60_000 } } }),
  }));
  let runtime = restart();
  let taskId: string | undefined;
  let sequence = 0;
  let sessionId = "real-a";
  let transcript: ProtocolTranscriptMessage[] = [];
  return { store, entityId, async run(content: string, realReply = false) {
    const turnId = `shared-${++sequence}`;
    const context = makeContext({ entityId, sessionId, turnId, taskId, now: Date.now(),
      narrativeSpaceId: "plain", narrativeProtocolId: "plain", narrativeProtocolVersion: "1", actorKind: "primary" });
    const before = await store.load(entityId);
    const prepared = await runtime.prepare({ context,
      userObservation: makeObservation({ id: turnId, content, context, timestamp: context.now }),
      transcript: { messages: transcript, visibleSourceIds: transcript.flatMap((m) => m.sourceIds) } });
    const pending = await store.load(entityId);
    assert.deepEqual(pending.narrative.items, before.narrative.items, "Roles await host success");
    assert.deepEqual(pending.narrative.events, before.narrative.events, "Events await host success");
    assert.deepEqual(pending.narrative.tasks, before.narrative.tasks, "Task changes await host success");
    let reply: string | undefined;
    if (realReply) {
      const completion = await provider.completeJson({ purpose: "turn_reflection",
        policy: { model: config.llm.policies.defaultModel, responseMode: "json", timeoutMs: 60_000 },
        messages: [{ role: "system", content: "你是业务助手。依据用户本轮请求和记忆上下文自然回答，返回 JSON 对象，reply 为中文回复。\n" + new PromptComposer().renderFrames(prepared.frames) },
          ...transcript.map((entry) => ({ role: entry.role as "user" | "assistant", content: entry.text })),
          { role: "user", content }],
        parse(value: unknown) { assert.ok(value && typeof value === "object" && "reply" in value && typeof value.reply === "string"); return value.reply; },
      });
      reply = completion.value;
      console.log(JSON.stringify({ scenario: t.name, call: "business_reply", model: completion.model, reply }));
    }
    const result = await runtime.finish(prepared, { finishReason: "complete", observations: reply === undefined ? [] : [
      makeObservation({ id: `${turnId}-reply`, content: reply, role: "assistant", context, timestamp: Date.now() }),
    ] });
    taskId = prepared.taskId;
    transcript.push({ messageId: turnId, role: "user", text: content, sourceIds: prepared.sourceIds });
    if (reply !== undefined) transcript.push({ messageId: `${turnId}-reply`, role: "assistant", text: reply, sourceIds: [] });
    for (const segment of (await store.load(entityId)).narrative.segments.filter((s) => s.status !== "active")) {
      await runtime.awaitConsolidation(segment.id);
    }
    const saved = await store.load(entityId);
    validateMemoryDocument(saved);
    for (const segment of saved.narrative.segments.filter((entry) => entry.status !== "active")) {
      assert.equal(segment.status, "consolidated", `Background did not finish: ${JSON.stringify(segment)}`);
      assert.equal(segment.consolidation?.status, "committed", `Background did not commit: ${JSON.stringify(segment)}`);
      assert.ok(segment.checkpointId && saved.narrative.checkpoints.some((entry) => entry.id === segment.checkpointId),
        `No actual persisted checkpoint: ${JSON.stringify(segment)}`);
    }
    assert.equal(result.lifecycle?.commitStatus, "committed", JSON.stringify(result));
    assert.ok(result.operationResult?.outcomes?.every((o) => o.status !== "prepared"), JSON.stringify(result));
    const receipt = result.operationResult!;
    const outcomeSummary = JSON.stringify({ fulfillment: receipt.fulfillment,
      outcomes: receipt.outcomes?.map((o) => ({ kind: o.kind, action: o.action,
        purpose: o.purpose, status: o.status, reasonCode: o.reasonCode })) });
    assert.ok(receipt.outcomes?.every((o) => ["applied", "unchanged", "not_required"].includes(o.status)), outcomeSummary);
    // An ordinary output-only continuation can have supporting memory reads and
    // routing alone. "none" then means no requested memory mutation, not failure.
    assert.equal(receipt.fulfillment, receipt.outcomes?.some((o) => o.purpose === "request") ? "full" : "none", outcomeSummary);
    const archive = await readMemoryArchive(saved, { view: "operations", taskId, limit: 25 },
      { entityId, spaceId: "plain", application: "coding", sessionId, now: Date.now() });
    const operation = (archive.operations as Array<{ turnId?: string; commit?: { status?: string } }>).find((o) => o.turnId === turnId);
    assert.equal(operation?.commit?.status, "committed");
    console.log(JSON.stringify({ scenario: t.name, turn: sequence, taskId, receipt: result.operationResult,
      roles: saved.narrative.items.map((r) => ({ id: r.id, statement: r.statement, status: r.status, scope: r.scope })),
      events: saved.narrative.events.map((e) => ({ id: e.id, summary: e.summary, use: e.decisionUse, replaces: e.supersedesEventId })) }));
    return { saved, prepared, result, taskId, reply };
  }, newSession() { runtime = restart(); taskId = undefined; sessionId = "real-b"; transcript = []; } };
}

test("isolated real model: explicitly change one effective rule without asking again", {
  skip: process.env.MEM_MODULE_REAL_SHARED_TEST !== "1", timeout: 240_000,
}, async (t) => {
  const h = await harness(t);
  const first = await h.run("开始整理账单验收报告。这项工作中报告日期统一用 YYYY-MM-DD。请写一句说明，不生成文件。");
  const original = first.saved.narrative.items.find((r) => r.status === "published" && /YYYY-MM-DD/u.test(r.statement));
  assert.ok(original, "setup: an effective date rule exists");
  assert.equal(first.saved.narrative.events.filter((e) => e.kind === "decision" && e.decisionUse === "current").length, 0,
    "a rule-only request has no competing current business decision");
  const changed = await h.run("这项报告的日期改成中文年月日，免得同事看错。请按新要求重写那句说明。", true);
  assert.match(changed.reply!, /中文|年月日/u);
  assert.doesNotMatch(changed.reply!, /确认放弃|不会采用新格式|不能.*改|仍须.*确认/u);
  const updated = changed.saved.narrative.items.find((r) => r.id === original.id)!;
  assert.equal(updated.revision, (original.revision ?? 1) + 1);
  assert.match(updated.statement, /中文|年月日/u);
  assert.doesNotMatch(updated.statement, /YYYY-MM-DD/u);
  assert.equal(changed.saved.narrative.items.length, first.saved.narrative.items.length);
  assert.equal(changed.saved.narrative.events.filter((e) => e.kind === "decision" && e.decisionUse === "current").length, 0);
  assert.ok(!changed.saved.narrative.probes.some((p) => p.status === "pending"));
  assert.equal(changed.result.operationResult?.fulfillment, "full");
  const repeated = await h.run("报告日期仍然用中文年月日，这项要求不变。请把说明再写简短一点。");
  assert.equal(repeated.saved.narrative.items.length, changed.saved.narrative.items.length);
  assert.equal(repeated.saved.narrative.items.find((r) => r.id === original.id)!.revision, updated.revision,
    "repetition can add evidence but cannot manufacture another content revision");
  assert.equal(repeated.saved.narrative.events.filter((e) => e.kind === "decision" && e.decisionUse === "current").length, 0);
});

for (const adoption of ["exact", "refined"] as const) {
test(`isolated real model: user hold, repetition and ${adoption} adoption`, {
  skip: process.env.MEM_MODULE_REAL_SHARED_TEST !== "1", timeout: 300_000,
}, async (t) => {
  const h = await harness(t);
  const first = await h.run("开始整理账单验收报告。这项工作的报告附 20 行脱敏样例这个想法先记着，会上再定，现在不作为要求。请写一句进度说明，不生成文件。");
  const draft = first.saved.narrative.items.find((r) => r.status === "candidate" && /20\s*行/u.test(r.statement));
  assert.ok(draft, "the held rule actually exists");
  assert.equal(draft.scope, "task");
  assert.equal(draft.scopeId, first.taskId);
  assert.equal(first.saved.narrative.items.filter((r) => r.status === "published").length, 0);
  assert.equal(first.saved.narrative.events.filter((e) => e.kind === "decision" && e.decisionUse === "current").length, 0,
    "holding a rule must not leave the same proposition effective as an Event");
  const repeated = await h.run("会上要讨论的还是附 20 行脱敏样例这个想法，暂时没决定采用，先保持原状。");
  assert.equal(repeated.saved.narrative.items.length, first.saved.narrative.items.length);
  assert.equal(repeated.saved.narrative.items.find((r) => r.id === draft.id)!.status, "candidate");
  assert.ok(!repeated.prepared.view.narrative.some((r) => r.id === draft.id));
  const adopted = await h.run(adoption === "exact"
    ? "会上决定了，就采用之前暂存的附件方案：这项报告附 20 行脱敏样例。请写进说明，不生成附件。"
    : "会上决定了，暂存的附件想法改为只附 10 行脱敏样例，作为这项报告的正式要求，20 行的旧想法不用了。请写进说明，不生成附件。");
  const row = adoption === "exact" ? /20\s*行/u : /10\s*行/u;
  const effective = adopted.saved.narrative.items.filter((r) => r.status === "published");
  assert.equal(effective.length, 1);
  assert.match(effective[0]!.statement, row);
  assert.equal(effective[0]!.scopeId, first.taskId);
  assert.ok(!adopted.saved.narrative.items.some((r) => r.status === "candidate"));
  if (adoption === "exact") assert.equal(effective[0]!.id, draft.id);
  else assert.doesNotMatch(effective[0]!.statement, /20\s*行/u);
  assert.ok(adopted.prepared.view.narrative.some((r) => row.test(r.statement)));
});
}

for (const operation of ["forget", "reset"] as const) {
test(`isolated real model: ${operation} only the selected task rules`, {
  skip: process.env.MEM_MODULE_REAL_SHARED_TEST !== "1", timeout: 240_000,
}, async (t) => {
  const h = await harness(t);
  const first = await h.run("开始整理账单验收报告。1000 行样例导出正常，生产数据尚未验证。这项工作报告先写结论，再写验证范围；日期统一用中文年月日。请写两句说明，不生成文件。");
  const date = first.saved.narrative.items.find((r) => r.status === "published" && /年月日/u.test(r.statement));
  const order = first.saved.narrative.items.find((r) => r.status === "published" && /结论/u.test(r.statement));
  assert.ok(date && order && date.id !== order.id, "setup has two independent effective rules");
  const changed = await h.run(operation === "forget"
    ? "请忘记这项工作保存的中文年月日日期约定，以后不再加载。先写结论再写验证范围的要求和验收进度都保留。"
    : "请重置这项工作保存的报告约定，准备重新拟定。仅清除这些约定，Task、原始对话和验收进度都保留。");
  assert.equal(changed.saved.narrative.items.find((r) => r.id === date.id)!.status, "deleted");
  assert.equal(changed.saved.narrative.items.find((r) => r.id === order.id)!.status, operation === "forget" ? "published" : "deleted");
  assert.deepEqual(changed.saved.narrative.events, first.saved.narrative.events, "forgetting rules cannot rewrite progress or decisions");
  assert.deepEqual(changed.saved.narrative.tasks, first.saved.narrative.tasks);
  assert.doesNotMatch(changed.prepared.view.narrative.map((r) => r.statement).join("\n"), /年月日/u);
});
}

test("isolated real model: a temporary decision changes once and repetition keeps its identity", {
  skip: process.env.MEM_MODULE_REAL_SHARED_TEST !== "1", timeout: 300_000,
}, async (t) => {
  const h = await harness(t);
  const first = await h.run("开始安排这周的仓库盘点。这次决定先东区、再西区，只是本次工作安排，不是长期规则。请写一句通知。");
  const current = (saved: typeof first.saved) => resolveCurrentDecisions(saved.narrative, first.taskId!,
    (e) => eventSourcesAvailable(saved, e, Date.now())).current;
  assert.equal(current(first.saved).length, 1);
  const original = current(first.saved)[0]!;
  const changed = await h.run("这次盘点改为先西区、再东区，替换刚才的顺序。请改写通知。");
  assert.equal(current(changed.saved).length, 1);
  const replacement = current(changed.saved)[0]!;
  assert.equal(replacement.supersedesEventId, original.id);
  const repeated = await h.run("就按先西区、再东区的安排，顺序不变。请把通知写短些。");
  assert.deepEqual(current(repeated.saved).map((e) => e.id), [replacement.id]);
  assert.equal(repeated.saved.narrative.items.filter((r) => r.status === "published").length, 0);
});

test("shared real model: correct, add and hold use one commit and current rule view", {
  skip: process.env.MEM_MODULE_REAL_SHARED_TEST !== "1", timeout: 480_000,
}, async (t) => {
  const h = await harness(t);
  const first = await h.run("开始账单导出验收工作。1000 行样例导出正常，生产数据尚未验证。这项工作报告的日期统一用 YYYY-MM-DD。请写两句进度说明，不生成文件。");
  const original = first.saved.narrative.items.find((r) => r.status === "published" && /YYYY-MM-DD/u.test(r.statement));
  assert.ok(original, "The initial rule actually forms");
  const mixed = await h.run("这项报告的日期改成中文年月日，免得同事看错。另外，报告先写结论，再交代验证范围。我还想在每次报告后附 20 行脱敏样例，方便同事看格式；这个想法先留着，会上再决定采用与否，现在不算正式要求。请按已经确定的要求改写刚才那两句说明，不用做附件。");
  const updated = mixed.saved.narrative.items.find((r) => r.id === original.id)!;
  assert.equal(updated.status, "published");
  assert.ok((updated.revision ?? 1) > (original.revision ?? 1));
  assert.match(updated.statement, /中文|年月日/u);
  assert.doesNotMatch(updated.statement, /YYYY-MM-DD/u);
  assert.ok(mixed.saved.narrative.items.some((r) => r.status === "published" && /结论/u.test(r.statement)));
  assert.ok(mixed.saved.narrative.items.some((r) => r.status === "candidate" && /20\s*行/u.test(r.statement)));
  assert.ok(mixed.saved.narrative.items.every((r) => r.scope === "task" && r.scopeId === first.taskId));
  assert.equal(mixed.result.operationResult?.fulfillment, "full");
  const adopted = await h.run("会上决定了，附件改为只附 10 行脱敏样例，作为这项报告的正式要求；之前暂存的 20 行方案不用了。请按已确定的要求改写说明，不生成附件。");
  assert.ok(adopted.saved.narrative.items.some((r) => r.status === "published" && /10\s*行/u.test(r.statement)));
  assert.ok(!adopted.saved.narrative.items.some((r) => r.status === "candidate"));
  assert.ok(!adopted.saved.narrative.probes.some((p) => p.status === "pending"));
  const repeated = await h.run("日期还是中文年月日，报告先写结论再说验证范围，附件仍为 10 行脱敏样例。请把说明写简短些，不生成文件。");
  assert.equal(repeated.saved.narrative.items.length, adopted.saved.narrative.items.length);
  assert.deepEqual(repeated.saved.narrative.items.map((r) => [r.id, r.revision, r.status]),
    adopted.saved.narrative.items.map((r) => [r.id, r.revision, r.status]));
  h.newSession();
  const resumed = await h.run("继续账单导出验收工作，按现在已经确定的报告和附件要求写两句进度说明，不生成文件。");
  assert.equal(resumed.taskId, first.taskId);
  const visible = resumed.prepared.view.narrative.map((r) => r.statement).join("\n");
  assert.match(visible, /中文|年月日/u);
  assert.match(visible, /结论/u);
  assert.match(visible, /10\s*行/u);
  assert.doesNotMatch(visible, /YYYY-MM-DD|20\s*行/u);
});

test("shared real model: changed temporary decisions survive closing and a new Session", {
  skip: process.env.MEM_MODULE_REAL_SHARED_TEST !== "1", timeout: 600_000,
}, async (t) => {
  const h = await harness(t);
  const first = await h.run("开始仓库盘点安排工作。这次我们决定先盘点东区，再盘点西区。只是本次工作的安排，不是长期规则。请写一句给同事的通知。");
  const current = (saved: typeof first.saved) => resolveCurrentDecisions(saved.narrative, first.taskId!,
    (e) => eventSourcesAvailable(saved, e, Date.now())).current;
  const a = current(first.saved)[0];
  assert.ok(a, "A current temporary decision actually forms");
  const second = await h.run("安排改一下，这次先盘点西区，再盘点东区，刚才的顺序不用了。请改写通知。");
  const b = current(second.saved).find((e) => e.supersedesEventId === a.id);
  assert.ok(b, "Changed decision appends a replacement, not evidence for the opposite decision");
  const third = await h.run("还是按原来的顺序，这次先盘点东区，再盘点西区，取代刚刚西区优先的安排。请改写通知。");
  const last = current(third.saved).find((e) => e.supersedesEventId === b.id);
  assert.ok(last, "Returning to A is a new occurrence");
  assert.notEqual(last.id, a.id);
  const repeated = await h.run("确认一下，当前还是先东区再西区，这个安排不变。请把通知再写简短一点。");
  assert.deepEqual(current(repeated.saved).map((e) => e.id), current(third.saved).map((e) => e.id));
  const closed = await h.run("仓库盘点安排工作到此收尾，不再继续调整。现在开始一项新的工作：准备下周的项目例会，先列两个议题。");
  const archived = closed.saved.narrative.segments.find((segment) => segment.taskId === first.taskId && segment.status === "consolidated");
  assert.ok(archived?.consolidation?.checkpointId, "Closed work has a settled checkpoint");
  assert.equal(closed.saved.narrative.tasks.find((task) => task.id === first.taskId)!.publishedCheckpointId, archived.checkpointId);
  h.newSession();
  const resumed = await h.run("继续仓库盘点安排工作，我们最后定下的盘点顺序是什么？请写一句通知。", true);
  assert.match(resumed.reply!, /东区[\s\S]*西区/u);
  assert.equal(resumed.taskId, first.taskId);
  assert.deepEqual(current(resumed.saved).map((e) => e.id), current(third.saved).map((e) => e.id));
  const frames = new PromptComposer().renderFrames(resumed.prepared.frames);
  assert.ok(frames.includes(last.summary), "Current terminal must reach the host even after checkpoint coverage");
  assert.equal(resumed.prepared.view.checkpoint?.id, archived.checkpointId, "Resume actually reads the published checkpoint");
  assert.ok(resumed.saved.narrative.items.every((r) => r.status !== "published"), "Temporary arrangement does not become an effective role");
});
