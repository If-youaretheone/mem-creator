import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import type { TurnInput } from "../src/prompt-flow/types.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

async function setup(t: TestContext) {
  const root = await mkdtemp(path.join(tmpdir(), "mem-refresh-"));
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 100 });
  const controller = new PromptFlowController({ engine, now: () => 100,
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } }),
    composer: new PromptComposer() });
  // An existing task in a different session: it must be disclosed but must not
  // become this session's task just because it exists.
  client.enqueue({ ...noOpUnderstanding(), task: { relation: "new", title: "供应商对账验收", confidence: 1 } });
  const seeded = await controller.prepareTurn(input("seed", "开始供应商对账验收", "seed-session"));
  await controller.finishTurn(seeded, { observations: [], finishReason: "complete" });
  t.after(async () => {
    await controller.awaitConsolidation(seeded.segmentId!);
    await rm(root, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
  });
  return { client, engine, controller, taskId: seeded.taskId! };
}

function input(turnId = "current", text = "继续昨天的验收任务", sessionId = "current-session"): TurnInput {
  const context = makeContext({ turnId, sessionId, now: 100 });
  const observation = makeObservation({ id: `observation-${turnId}`, content: text, context,
    metadata: { hostMessageIds: [`host-${turnId}`] } });
  return { context, userObservation: observation, transcript: {
    messages: [{ messageId: `host-${turnId}`, role: "user", text, sourceIds: [observation.id] }],
    visibleSourceIds: [observation.id],
  } };
}

function withEvidence(original: TurnInput, taskId: string) {
  return { messages: [...original.transcript!.messages, {
    messageId: "lookup-result", role: "tool" as const,
    text: `昨天的验收任务是供应商对账验收，taskId=${taskId}`,
    sourceIds: ["lookup-result"],
  }], visibleSourceIds: [...original.transcript!.visibleSourceIds, "lookup-result"] };
}

function resume(taskId: string) {
  return { ...noOpUnderstanding(), task: { relation: "resume", targetTaskId: taskId, confidence: 1 } };
}

test("an explicit task loads its head before the first host invocation", async (t) => {
  const { client, controller, engine, taskId } = await setup(t);
  client.enqueue(resume(taskId));
  const prepared = await controller.prepareTurn(input("explicit", "恢复供应商对账验收任务"));
  assert.equal(prepared.taskId, taskId);
  assert.match(prepared.frames.map((frame) => frame.content).join("\n"), /Current task: 供应商对账验收/u);
  const document = await engine.open(prepared.context);
  assert.equal(document.sessions.find((s) => s.sessionId === prepared.context.sessionId)?.currentTaskId, undefined,
    "head is available before committing task focus");
  await controller.abortTurn(prepared, "test cleanup");
});

test("same-turn evidence refreshes the head, preserves raw authority and commits only the latest plan", async (t) => {
  const { client, controller, engine, taskId } = await setup(t);
  const original = input();
  client.enqueue(noOpUnderstanding());
  const first = await controller.prepareTurn(original);
  assert.notEqual(first.taskId, taskId, "unresolved input has not selected the existing task");
  assert.equal(await controller.refreshTurn(first, original.transcript), first, "identical refresh is a no-op");
  assert.equal(client.requests().length, 2);
  client.enqueue(resume(taskId));
  const updated = await controller.refreshTurn(first, withEvidence(original, taskId));
  assert.equal(updated.taskId, taskId);
  assert.equal(updated.userObservationId, first.userObservationId);
  assert.equal(updated.context.entityId, original.context.entityId);
  assert.equal(updated.context.now, original.context.now);
  assert.deepEqual(updated.sourceIds, first.sourceIds);
  assert.match(updated.frames.map((frame) => frame.content).join("\n"), /Current task: 供应商对账验收/u);
  const request = client.requests().at(-1)!;
  const current = JSON.parse(request.messages.find((m) => m.content.startsWith("CURRENT_MESSAGE_V1\n"))!.content.slice("CURRENT_MESSAGE_V1\n".length));
  assert.equal(current.text, original.userObservation.content);
  const recent = request.messages.find((m) => m.content.startsWith("RECENT_TRANSCRIPT_V1\n"))!.content;
  assert.ok(recent.includes(taskId));
  assert.ok(!recent.includes("host-current"), "current host user message must not be presented twice");
  await assert.rejects(controller.finishTurn(first, { observations: [], finishReason: "complete" }), /replaced/u);
  await assert.rejects(controller.abortTurn(first, "old preparation"), /replaced/u);
  let document = await engine.open(updated.context);
  assert.equal(document.sessions.find((s) => s.sessionId === updated.context.sessionId)?.currentTaskId, undefined);
  assert.equal(document.units.filter((unit) => unit.level === "raw" && unit.sourceIds.includes(original.userObservation.id)).length, 1);
  await controller.finishTurn(updated, { observations: [], finishReason: "complete" });
  await controller.finishTurn(updated, { observations: [], finishReason: "complete" });
  document = await engine.open(updated.context);
  const session = document.sessions.find((s) => s.sessionId === updated.context.sessionId)!;
  assert.equal(session.currentTaskId, taskId);
  assert.equal(session.turns.filter((turn) => turn.userMessageId === original.userObservation.id && turn.status === "finished").length, 1);
});

test("a failed same-turn refresh cannot commit its old preparation", async (t) => {
  const { client, controller, engine, taskId } = await setup(t);
  const original = input();
  client.enqueue(noOpUnderstanding());
  const first = await controller.prepareTurn(original);
  client.enqueueError(new Error("network offline"));
  await assert.rejects(controller.refreshTurn(first, withEvidence(original, taskId)));
  await assert.rejects(controller.finishTurn(first, { observations: [], finishReason: "complete" }));
  const document = await engine.open(first.context);
  assert.equal(document.sessions.find((s) => s.sessionId === first.context.sessionId)?.currentTaskId, undefined);
  assert.equal(document.narrative.tasks.length, 1, "only the seeded task is durable");
});

test("history changes and generated system frames do not trigger cognition, but changed tool evidence does", async (t) => {
  const { client, controller, taskId } = await setup(t);
  const original = input();
  client.enqueue(noOpUnderstanding());
  const first = await controller.prepareTurn(original);
  const historical = { messageId: "old-assistant", role: "assistant" as const,
    text: "历史任务", sourceIds: ["old-source"] };
  const system = { messageId: "generated-head", role: "system" as const,
    text: "生成的 head", sourceIds: [] };
  assert.equal(await controller.refreshTurn(first, { messages: [historical, ...original.transcript.messages, system],
    visibleSourceIds: ["old-source"] }), first);
  assert.equal(await controller.refreshTurn(first, { messages: [], visibleSourceIds: [] }), first);
  assert.equal(client.requests().length, 2);
  client.enqueue(resume(taskId));
  const evidence = withEvidence(original, taskId);
  const updated = await controller.refreshTurn(first, evidence);
  assert.equal(await controller.refreshTurn(updated, evidence), updated);
  client.enqueue(resume(taskId));
  const changed = structuredClone(evidence);
  changed.messages.at(-1)!.text += "；已确认是用户要求继续的任务";
  const latest = await controller.refreshTurn(updated, changed);
  assert.notEqual(latest, updated);
  assert.equal(latest.taskId, taskId);
  assert.equal(client.requests().length, 4);
  await controller.abortTurn(latest, "test cleanup");
});

test("read-only task inspection remains outside the current task", async (t) => {
  const { client, controller, engine, taskId } = await setup(t);
  const original = input("inspect", "只查一下昨天的验收任务，不要切换任务");
  client.enqueue(noOpUnderstanding());
  const first = await controller.prepareTurn(original);
  client.enqueue(noOpUnderstanding());
  const updated = await controller.refreshTurn(first, withEvidence(original, taskId));
  assert.notEqual(updated.taskId, taskId, "lookup evidence must not activate the inspected task");
  await controller.finishTurn(updated, { observations: [], finishReason: "complete" });
  const document = await engine.open(updated.context);
  assert.notEqual(document.sessions.find((s) => s.sessionId === updated.context.sessionId)?.currentTaskId, taskId);
});

test("completion racing a refresh cannot publish the old plan", async (t) => {
  const { client, controller, engine, taskId } = await setup(t);
  const original = input();
  client.enqueue(noOpUnderstanding());
  const first = await controller.prepareTurn(original);
  client.enqueue(resume(taskId));
  let entered!: () => void;
  let release!: () => void;
  const waiting = new Promise<void>((resolve) => { entered = resolve; });
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const complete = client.completeJson.bind(client);
  t.mock.method(client, "completeJson", async (request: Parameters<FakeLlmClient["completeJson"]>[0]) => {
    entered();
    await gate;
    return complete(request);
  });
  const refresh = controller.refreshTurn(first, withEvidence(original, taskId));
  await waiting;
  const staleFinish = assert.rejects(controller.finishTurn(first, { observations: [], finishReason: "complete" }), /replaced/u);
  release();
  const updated = await refresh;
  await staleFinish;
  await controller.finishTurn(updated, { observations: [], finishReason: "complete" });
  const document = await engine.open(updated.context);
  assert.equal(document.sessions.find((s) => s.sessionId === updated.context.sessionId)?.currentTaskId, taskId);
});

for (const interruption of ["cancel", "new-turn"] as const) {
  test(`a refresh interrupted by ${interruption} cannot restore its old task focus`, async (t) => {
    const { client, controller, engine, taskId } = await setup(t);
    const abort = new AbortController();
    const original = { ...input(), signal: abort.signal };
    client.enqueue(noOpUnderstanding());
    const first = await controller.prepareTurn(original);
    client.enqueue(resume(taskId));
    let entered!: () => void;
    let release!: () => void;
    const waiting = new Promise<void>((resolve) => { entered = resolve; });
    const gate = new Promise<void>((resolve) => { release = resolve; });
    const complete = client.completeJson.bind(client);
    const mock = t.mock.method(client, "completeJson", async (request: Parameters<FakeLlmClient["completeJson"]>[0]) => {
      const response = await complete(request);
      entered();
      await gate;
      return response;
    });
    const refreshing = assert.rejects(controller.refreshTurn(first, withEvidence(original, taskId)));
    await waiting;
    mock.mock.restore();
    if (interruption === "cancel") abort.abort("user cancelled");
    else {
      client.enqueue(noOpUnderstanding());
      const next = await controller.prepareTurn(input("next", "现在处理另一件事"));
      await controller.finishTurn(next, { observations: [], finishReason: "complete" });
    }
    release();
    await refreshing;
    await assert.rejects(controller.finishTurn(first, { observations: [], finishReason: "complete" }));
    const document = await engine.open(first.context);
    assert.notEqual(document.sessions.find((s) => s.sessionId === first.context.sessionId)?.currentTaskId, taskId);
    assert.ok(document.sessions.find((s) => s.sessionId === first.context.sessionId)?.turns
      .every((turn) => turn.userMessageId !== original.userObservation.id || turn.status !== "finished"));
  });
}
