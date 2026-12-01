import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

test("stage 1: semantic memory is recalled across sessions without keyword rules", async (t) => {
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
    }, {
      kind: "remember",
      authority: "explicit",
      content: "不要混用 npm",
      facet: "negative_constraint",
      scope: "entity",
      confidence: 0.98,
    }],
  });
  const first = input("stage1-a1", "后面装依赖都走 pnpm，别再混用 npm 了", "session-a");
  await finish(harness.runtime, await harness.runtime.prepare(first), "已处理");

  harness.client.enqueue({
    ...noOpUnderstanding(),
    retrieval: {
      needed: true,
      queries: [{ text: "项目安装依赖包管理器", includeRaw: false, reason: "需要已有偏好", confidence: 0.95 }],
    },
  });
  const second = input("stage1-a2", "继续把依赖装完", "session-b");
  const prepared = await harness.runtime.prepare(second);
  assert.ok(prepared.view.evidence.some((unit) => unit.content.includes("pnpm")));
  assert.ok(prepared.frames.some((frame) => frame.content.includes("pnpm")));
  assert.equal(harness.client.requests().length, 2);
});

test("stage 1: semantic correction preserves audit and ambiguous deletion asks first", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "remember",
      authority: "explicit",
      content: "默认使用 npm",
      facet: "long_term_preference",
      scope: "entity",
      confidence: 0.99,
    }],
  });
  const first = input("stage1-b1", "以后包管理器就按 npm 来", "session-a");
  await finish(harness.runtime, await harness.runtime.prepare(first), "明白");
  const before = await harness.engine.open(first.context);
  const old = harness.engine.search(before, { text: "npm" })[0];
  assert.ok(old !== undefined);

  harness.client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "correct",
      authority: "explicit",
      targetIds: [old.id],
      targetDescription: "包管理器偏好",
      replacement: "默认使用 bun",
      confidence: 0.98,
    }],
  });
  const correction = input("stage1-b2", "把之前包管理器那条改成 bun", "session-a");
  const correctionPrepared = await harness.runtime.prepare(correction);
  assert.equal((await harness.engine.open(correction.context)).units.find((unit) => unit.id === old.id)?.status, "active");
  await finish(harness.runtime, correctionPrepared, "已更新");
  const corrected = await harness.engine.open(correction.context);
  assert.equal(corrected.units.find((unit) => unit.id === old.id)?.status, "stale");
  assert.equal(harness.engine.search(corrected, { text: "bun" })[0]?.supersedes, old.id);

  harness.client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "forget",
      authority: "explicit",
      targetIds: [],
      targetDescription: "那个包管理器设置",
      confidence: 0.8,
    }],
  });
  const ambiguous = input("stage1-b3", "那个先别留了", "session-a");
  const prepared = await harness.runtime.prepare(ambiguous);
  assert.equal(prepared.decision.commands?.length, 0);
  assert.equal(prepared.view.probes.length, 1);
  assert.equal(harness.engine.search(await harness.engine.open(ambiguous.context), { text: "bun" }).length, 1);
});

test("stage 1: tool result remains Raw without a switch and LLM failure does not block", async (t) => {
  const harness = await createHarness(t);
  harness.client.enqueue(noOpUnderstanding());
  const first = input("stage1-c1", "读取项目配置", "session-a");
  const prepared = await harness.runtime.prepare(first);
  await harness.runtime.finish(prepared, {
    observations: [
      assistant(first.context, "读取完成", "assistant-c1"),
      makeObservation({
        id: "tool-c1",
        role: "tool",
        kind: "tool_result",
        content: "packageManager=pnpm@10",
        context: first.context,
      }),
    ],
    finishReason: "complete",
  });

  harness.client.enqueueError(new Error("memory model unavailable"));
  const second = input("stage1-c2", "继续安装", "session-a");
  await assert.rejects(harness.runtime.prepare(second), /preparation failed \(understand/u);
  assert.equal(harness.runtime.getPrepared(second.context.sessionId, second.userObservation.id), undefined);
  const document = await harness.engine.open(second.context);
  assert.equal(harness.engine.search(document, { text: "packageManager pnpm" }).length, 0);
  assert.ok(document.units.some((unit) => unit.sourceIds.includes("tool-c1")));
  assert.equal(
    document.sessions.find((session) => session.sessionId === second.context.sessionId)
      ?.focus.currentThreadId,
    prepared.taskId,
  );
});

async function createHarness(t: test.TestContext) {
  const root = await mkdtemp(path.join(tmpdir(), "stage1-acceptance-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 1_700_000_000_000 });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const runtime = new SessionRuntime(new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => 1_700_000_000_000,
  }));
  return { client, engine, runtime };
}

function input(id: string, content: string, sessionId: string) {
  const context = makeContext({ sessionId, turnId: id, now: 1_700_000_000_000 });
  return {
    context,
    userObservation: makeObservation({ id, content, context, timestamp: context.now }),
    transcript: {
      messages: [{ messageId: id, role: "user" as const, text: content, sourceIds: [id] }],
      visibleSourceIds: [id],
    },
  };
}

function assistant(context: ReturnType<typeof makeContext>, content: string, id: string) {
  return makeObservation({ id, role: "assistant", content, context, timestamp: context.now + 1 });
}

async function finish(runtime: SessionRuntime, prepared: Awaited<ReturnType<SessionRuntime["prepare"]>>, text: string) {
  return runtime.finish(prepared, {
    observations: [assistant(prepared.context, text, `${prepared.context.turnId}-assistant`)],
    finishReason: "complete",
  });
}
