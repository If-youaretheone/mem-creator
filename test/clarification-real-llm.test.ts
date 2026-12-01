import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { createLLMClient, loadConfig } from "../src/ConfigLoader.js";
import { protocolEffectKey } from "../src/prompt-flow/protocol-effects.js";
import type { Observation, TurnContext } from "../src/core/types.js";
const protocolEffectKeySafe = (effect: unknown): string => { try { return protocolEffectKey(effect as never); } catch { return "invalid"; } };
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import type { ProtocolTranscriptMessage } from "../src/protocol/MemoryProtocol.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { validateMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation } from "./helpers.js";

// Billed opt-in test. Real memory-provider output over the clarification chain:
// host question binding, answer-turn continuation, durable effect history and
// idempotent replay. No seeded business objects. The harness supplies host
// completion; this is NOT OpenCode/UI acceptance.
async function harness(t: test.TestContext) {
  const root = await mkdtemp(path.join(tmpdir(), "clarification-real-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const config = loadConfig();
  const provider = createLLMClient(config);
  const store = new JsonFileStore(root);
  const entityId = `real-clarification-${path.basename(root)}`;
  const restart = () => new SessionRuntime(new PromptFlowController({
    engine: new MemoryEngine(store), composer: new PromptComposer(),
    protocol: createLlmMemoryProtocol({ client: { async completeJson(request) {
      let result;
      try {
        result = await provider.completeJson(request);
      } catch (error) {
        const failure = error as { name?: string; details?: Record<string, unknown> };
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
      default: { ...config.llm.policies.default, timeoutMs: 90_000 } } }),
  }));
  let runtime = restart();
  let sequence = 0;
  let sessionId = "real-a";
  let transcript: ProtocolTranscriptMessage[] = [];
  type RunResult = {
    saved: Awaited<ReturnType<JsonFileStore["load"]>>;
    prepared: Awaited<ReturnType<SessionRuntime["prepare"]>>;
    result: Awaited<ReturnType<SessionRuntime["finish"]>> | undefined;
    origin: NonNullable<Awaited<ReturnType<SessionRuntime["registerHostClarification"]>>> | undefined;
    question: string | undefined;
  };
  return { store, entityId, runtime: () => runtime, async run(content: string, turnKind: "request" | "answer"): Promise<RunResult> {
    const turnId = `clarify-${++sequence}`;
    const context = makeContext({ entityId, sessionId, turnId, now: Date.now(),
      narrativeSpaceId: "plain", narrativeProtocolId: "plain", narrativeProtocolVersion: "1", actorKind: "primary" });
    const before = await store.load(entityId);
    const prepared = await runtime.prepare({ context,
      userObservation: makeObservation({ id: turnId, content, context, timestamp: context.now }),
      transcript: { messages: transcript, visibleSourceIds: transcript.flatMap((m) => m.sourceIds) } });
    const pending = await store.load(entityId);
    assert.deepEqual(pending.narrative.items, before.narrative.items, "Roles await host success");
    assert.deepEqual(pending.narrative.events, before.narrative.events, "Events await host success");
    assert.deepEqual(pending.narrative.tasks, before.narrative.tasks, "Task changes await host success");
    const question = prepared.decision.clarification?.question;
    console.log(JSON.stringify({ scenario: t.name, debug: "prepare", turnId,
      outcomeKeys: (prepared.decision.operationOutcomes ?? []).flatMap((o) => o.effectKeys),
      immediate: (prepared.immediatePatches ?? []).map(protocolEffectKeySafe),
      staged: (prepared.stagedPatches ?? []).map(protocolEffectKeySafe),
      routing: (prepared.routingEffects?.patches ?? []).map(protocolEffectKeySafe) }));
    let origin: Awaited<ReturnType<typeof runtime.registerHostClarification>> | undefined;
    if (turnKind === "request" && question) {
      const callId = `q-${turnId}`;
      origin = await runtime.registerHostClarification(prepared, callId, question);
      assert.ok(origin, "host question must bind to a clarification target");
      console.log(JSON.stringify({ scenario: t.name, turn: sequence, hostQuestion: question }));
    }
    if (turnKind === "request" && question) {
      // The turn stays open so the answer can continue it; commit happens on
      // the answer turn, mirroring the host flow.
      return { saved: pending, prepared, result: undefined, origin, question };
    }
    const result = await runtime.finish(prepared, { finishReason: "complete", observations: [] });
    transcript.push({ messageId: turnId, role: "user", text: content, sourceIds: prepared.sourceIds });
    const saved = await store.load(entityId);
    validateMemoryDocument(saved);
    assert.equal(result.lifecycle?.commitStatus, "committed", JSON.stringify(result));
    return { saved, prepared, result, origin, question };
  }, async answerTurn(firstPrepared: Awaited<ReturnType<SessionRuntime["prepare"]>>, origin: NonNullable<RunResult["origin"]>, content: string): Promise<{
    saved: Awaited<ReturnType<JsonFileStore["load"]>>;
    answerPrepared: Awaited<ReturnType<SessionRuntime["prepare"]>>;
    result: Awaited<ReturnType<SessionRuntime["finish"]>>;
  }> {
    const turnId = `opencode-question-${origin.callId}-answer`;
    const answer: Observation = { id: turnId, role: "user", kind: "message", content, timestamp: Date.now(),
      context: { ...origin.context, turnId } as TurnContext, metadata: { clarificationOrigin: origin } };
    await runtime.consumeClarification(firstPrepared, answer);
    await runtime.finish(firstPrepared, { finishReason: "tool", observations: [answer] });
    await runtime.abort(firstPrepared, "continued by answer");
    runtime = restart();
    const answerPrepared = await runtime.prepare({ context: answer.context,
      userObservation: answer,
      transcript: { messages: [...transcript, { messageId: turnId, role: "user", text: content, sourceIds: [] }], visibleSourceIds: transcript.flatMap((m) => m.sourceIds) } });
    const result = await runtime.finish(answerPrepared, { finishReason: "complete", observations: [] });
    transcript.push({ messageId: turnId, role: "user", text: content, sourceIds: answerPrepared.sourceIds });
    const saved = await store.load(entityId);
    validateMemoryDocument(saved);
    return { saved, answerPrepared, result };
  }, newSession() { runtime = restart(); sessionId = "real-b"; transcript = []; } };
}

test("real model clarification chain: bind, answer, commit with effect history, replay idempotently", {
  skip: process.env.MEM_MODULE_REAL_CLARIFY_TEST !== "1", timeout: 600_000,
}, async (t) => {
  const h = await harness(t);
  // Turn 1: one explicit rule plus one deliberately open item. The real model
  // should either form both (plain commit; still a valid outcome) or ask about
  // the open one while keeping the explicit rule prepared.
  const first = await h.run(
    "开始账单导出验收工作。验收期间的报告日期规则由我直接定：统一用中文年月日。" +
    "另外把验收结束后的数据清理责任人作为本验收任务的持续规则保存，但这个人我还没想好，先问我。",
    "request");
  const firstTurnId = "clarify-1";
  const firstSaved = first.saved;
  const items = firstSaved.narrative.items;
  if (!first.question) {
    const dateRule = items.find((r) => /年月日/u.test(r.statement));
    assert.ok(dateRule, JSON.stringify({ items: items.map((r) => ({ statement: r.statement, status: r.status })) }));
  }
  console.log(JSON.stringify({ stage: "turn1", items: items.map((r) => ({ id: r.id, statement: r.statement, status: r.status })),
    clarification: first.question, originTarget: first.origin?.target }));

  if (first.question && first.origin) {
    // Turn 2 answers the host question. The date rule already prepared in
    // turn 1 must ride along; the answer must not ask again about the date.
    const second = await h.answerTurn(first.prepared, first.origin,
      "清理责任人是小李。日期就用刚才说的中文年月日。");
    const final = second.saved;
    const date = final.narrative.items.find((r) => /年月日/u.test(r.statement));
    const owner = final.narrative.items.find((r) => /小李/u.test(r.statement) || /清理/u.test(r.statement) && /小李/u.test(r.statement));
    assert.ok(date, "date rule must survive the answer turn");
    assert.ok(owner, "owner rule must form from the answer");
    assert.equal(second.result.operationResult?.status, "applied", JSON.stringify(second.result.operationResult));
    assert.ok(second.result.operationResult?.outcomes?.every((o) => o.status !== "prepared"), JSON.stringify(second.result.operationResult));
    assert.ok(second.result.operationResult !== undefined, "answer turn must produce an operation receipt");
    const parentRecord = final.sessions
      .find((s) => s.preparations?.some((p) => p.turnId === firstTurnId));
    const binding = parentRecord?.preparations?.find((p) => p.turnId === firstTurnId)?.clarification;
    assert.equal(binding?.answerId, `opencode-question-${first.origin.callId}-answer`);
    const answerRecord = final.sessions.flatMap((s) => s.preparations ?? [])
      .find((p) => p.userMessageId === second.answerPrepared.userObservationId);
    assert.ok(answerRecord, "the answer must produce a durable successor preparation");
    assert.equal(answerRecord?.continuation, undefined,
      "registered operations clarifications carry answer ownership, not executable effects from the host question");

    // Idempotent replay: finishing an already-finished turn must return the
    // same operationResult and effectHistory without reapplying anything.
    const replay = await h.runtime().finish(second.answerPrepared, { finishReason: "complete", observations: [] });
    assert.deepEqual(replay.operationResult, second.result.operationResult, "replay receipt must match the first commit");
    assert.deepEqual(replay.effectHistory, second.result.effectHistory, "replay history must match the first commit");
    const reread = await h.store.load(h.entityId);
    assert.equal(reread.narrative.items.filter((r) => r.statement === date?.statement).length,
      final.narrative.items.filter((r) => r.statement === date?.statement).length, "replay must not duplicate items");
  } else {
    // Both items formed directly: plain commit path, still asserts history.
    assert.ok(first.result, "plain commit must finish this turn");
    assert.ok(first.result.operationResult?.outcomes?.every((o) => o.status !== "prepared"), JSON.stringify(first.result.operationResult));
    assert.ok(first.result.effectHistory !== undefined, "commit must carry durable effect history");
  }

  // New session read-back: both facts readable, no duplicates, no re-ask.
  h.newSession();
  const readBack = await h.run("继续账单导出验收工作。请分别说明当前记录的报告日期规则和数据清理责任人。", "request");
  const saved = readBack.saved;
  const dates = saved.narrative.items.filter((r) => /年月日/u.test(r.statement));
  const owners = saved.narrative.items.filter((r) => /小李/u.test(r.statement));
  assert.ok(dates.length >= 1, "date rule must be readable in a new session");
  assert.ok(owners.length >= 1, "owner rule must be readable in a new session");
  const activeDates = dates.filter((r) => r.status === "published");
  const activeOwners = owners.filter((r) => r.status === "published");
  assert.equal(activeDates.length, 1, JSON.stringify(dates.map((r) => ({ statement: r.statement, status: r.status }))));
  assert.equal(activeOwners.length, 1, JSON.stringify(owners.map((r) => ({ statement: r.statement, status: r.status }))));
  const archive = await readMemoryArchive(saved, { view: "operations", taskId: readBack.prepared.taskId, limit: 25 },
    { entityId: h.entityId, spaceId: "plain", application: "coding", sessionId: "real-b", now: Date.now() });
  const operations = archive.operations as Array<{ turnId?: string; commit?: { status?: string } }>;
  assert.ok(operations.every((o) => o.commit?.status !== "prepared"), JSON.stringify(operations.map((o) => o.commit)));
});
