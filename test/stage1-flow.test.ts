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

test("展示阶段 1 的 LLM PromptFlow", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "stage1-flow-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 1_700_000_000_000 });
  const protocol = createLlmMemoryProtocol({
    client,
    policies: { defaultModel: "fake", default: { maxOutputTokens: "auto" } },
  });
  const composer = new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] });
  const runtime = new SessionRuntime(new PromptFlowController({
    engine,
    protocol,
    composer,
    now: () => 1_700_000_000_000,
  }));

  client.enqueue({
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
  const first = flowInput("stage1-flow-1", "后面装依赖都走 pnpm", "session-a");
  const preparedFirst = await runtime.prepare(first);
  show("第 1 轮：LLM 理解无关键词记忆", {
    user: first.userObservation.content,
    llmPurpose: client.requests()[0]?.purpose,
    patches: preparedFirst.decision.patches?.map((patch) => patch.op),
    frames: preparedFirst.frames.map((frame) => ({ kind: frame.kind, content: frame.content })),
  });
  await runtime.finish(preparedFirst, {
    observations: [assistant(first.context, "已使用 pnpm", "stage1-flow-a1")],
    finishReason: "complete",
  });

  client.enqueue({
    ...noOpUnderstanding(),
    retrieval: {
      needed: true,
      queries: [{ text: "安装依赖 pnpm", includeRaw: false, reason: "继续任务需要偏好", confidence: 0.98 }],
    },
  });
  const second = flowInput("stage1-flow-2", "继续把依赖装完", "session-b");
  const preparedSecond = await runtime.prepare(second);
  assert.equal(preparedSecond.view.evidence[0]?.content, "安装依赖默认使用 pnpm");
  show("第 2 轮：LLM 主动决定召回", {
    user: second.userObservation.content,
    retrieval: preparedSecond.decision.retrievalQueries,
    evidence: preparedSecond.view.evidence.map((unit) => unit.content),
    stablePrefixHash: composer.hashStablePrefix(preparedSecond.frames),
  });

  const memoryId = preparedSecond.view.evidence[0]?.id;
  assert.ok(memoryId !== undefined);
  client.enqueue({
    ...noOpUnderstanding(),
    memoryActions: [{
      kind: "correct",
      authority: "explicit",
      targetIds: [memoryId],
      targetDescription: "包管理器偏好",
      replacement: "安装依赖默认使用 bun",
      confidence: 0.99,
    }],
  });
  const third = flowInput("stage1-flow-3", "把之前包管理器那条改成 bun", "session-b");
  const preparedThird = await runtime.prepare(third);
  assert.equal(engine.search(await engine.open(third.context), { text: "bun" }).length, 0);
  await runtime.finish(preparedThird, { observations: [], finishReason: "complete" });
  const corrected = await engine.open(third.context);
  const replacement = engine.search(corrected, { text: "bun" })[0];
  assert.ok(replacement !== undefined);
  show("第 3 轮：语义修正与审计", {
    user: third.userObservation.content,
    oldMemory: { id: memoryId, status: corrected.units.find((unit) => unit.id === memoryId)?.status },
    replacement: {
      id: replacement.id,
      content: replacement.content,
      supersedes: replacement.supersedes,
      sourceTurn: replacement.turnId,
    },
  });

  const restarted = new MemoryEngine(new JsonFileStore(root));
  const restored = await restarted.open(makeContext({ entityId: "user-1", sessionId: "restart" }));
  show("重启恢复", {
    activeMemory: restarted.search(restored, { text: "bun" }).map((unit) => unit.content),
    oldMemoryStatus: restored.units.find((unit) => unit.id === memoryId)?.status,
    storedTurns: restored.sessions.reduce((total, session) => total + session.turns.length, 0),
  });
});

function flowInput(id: string, content: string, sessionId: string) {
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

function show(step: string, details: Record<string, unknown>): void {
  console.log(`\n=== ${step} ===`);
  console.log(JSON.stringify(details, null, 2));
}
