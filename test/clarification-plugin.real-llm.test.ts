import assert from "node:assert/strict";
import { mkdir, mkdtemp, writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import type { PluginInput } from "@opencode-ai/plugin";
import type { AssistantMessage, Message, Part, UserMessage } from "@opencode-ai/sdk";
import { createLLMClient, loadConfig } from "../src/ConfigLoader.js";
import { createOpencodeMemoryPlugin } from "../src/adapters/opencode/plugin.js";
import type { MemoryDocument, MemoryOperationResult, TurnPreparationRecord } from "../src/core/types.js";
import type { JsonCompletionRequest, LlmClient } from "../src/llm/types.js";
import type { ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import type { PendingOperationsTarget } from "../src/protocol/composed-operations.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { validateMemoryDocument } from "../src/storage/schema.js";

// Billed, explicit opt-in. The real plugin hooks run against a host API fixture;
// this is not a real OpenCode process or UI acceptance. Every run is retained.
const enabled = process.env.MEM_MODULE_REAL_CLARIFY_PLUGIN_TEST === "1";
const options = { skip: !enabled, timeout: 600_000 };

test("real plugin clarification: module question, short answer, prepared sibling and Task", options, async (t) => {
  await verifyModuleQuestion(t, "开始账单导出验收工作。验收期间的报告日期规则由我直接定：统一用中文年月日。" +
    "另外把验收结束后的数据清理责任人作为本验收任务的持续规则保存，但这个人我还没想好，先问我。");
});

test("real plugin clarification: explicit question before saving, no placeholder draft", options, async (t) => {
  await verifyModuleQuestion(t, "开始账单导出验收工作。验收期间所有报告的日期必须统一用中文年月日，请记为本任务的持续规则。" +
    "另外，验收结束后的数据清理必须由一位指定负责人完成，这也要记为本任务的持续规则。" +
    "请先问我具体负责人是谁，得到答复后再保存完整规则；不要把未定内容保存为候选或草稿。");
});

async function verifyModuleQuestion(t: test.TestContext, content: string) {
  const h = await harness(t, false);
  await h.enter(content);
  const first = await h.snapshot("01-request");
  h.noErrors(); h.noBusiness(first);
  const originalTasks = preparedTasks(preparation(first, h.parentId));
  assert.equal(originalTasks.length, 1, "The original request must prepare exactly one Task");
  const decision = decisionOf(preparation(first, h.parentId));
  const pending = decision.pendingClarifications ?? [];
  assert.equal(pending.length, 1, "Exactly one owner must ask for the missing person; a duplicate question under the date owner is a failure");
  assert.ok(decision.operationOutcomes?.some((entry) => entry.kind === "role" && entry.status === "prepared"),
    "The explicit date rule must already have a prepared owner");
  const question = pending.map((entry) => entry.question).join("\n");
  assert.ok(question.trim(), "The actual module pending must supply a question");
  h.noBusiness(first);
  const dateBefore = JSON.stringify(decision.stagedPatches ?? []);
  assert.match(dateBefore, /年月日/u, "The date rule must be compiled before the answer");
  await h.bindAndAnswer(question, pending.map((entry) => entry.entryId!));
  const afterAnswer = await h.snapshot("03-answer-prepared");
  h.noErrors(); h.noBusiness(afterAnswer);
  const parent = preparation(afterAnswer, h.parentId);
  assert.equal(parent.clarification?.transfer?.status, "claimed");
  assert.equal(parent.clarification?.transfer?.claimedBy?.userMessageId, "opencode-question-owner-answer");
  assert.ok(parent.clarification?.effects, "The real plugin consumption must create a durable transfer");
  assert.match(parent.clarification.effects.json, /年月日/u, "The prepared sibling must enter the transfer");
  assert.match(parent.clarification.effects.json, /upsert_task|"task"/u, "The original provisional Task must transfer");
  h.answerFormsOnlyOwner();
  const final = await h.complete();
  const dates = final.narrative.items.filter((item) => item.status === "published" && /年月日/u.test(item.statement));
  const owners = final.narrative.items.filter((item) => item.status === "published" && /小李/u.test(item.statement));
  assert.equal(dates.length, 1, "Exactly one explicit date rule must commit");
  assert.equal(owners.length, 1, "The short answer must form exactly one owner rule");
  assert.equal(final.narrative.items.length, 2, "Only the date rule and the completed owner rule may be stored");
  assert.deepEqual(final.narrative.tasks, originalTasks, "The answer must preserve exactly the original Task without adding or rewriting one");
  assert.equal(dates[0]!.scopeId, final.narrative.tasks[0]!.id);
  assert.equal(owners[0]!.scopeId, final.narrative.tasks[0]!.id);
  await h.verifyReplay(final);
  h.pass();
}

test("real plugin host question with no module pending (initial registration + empty formation fixtures)", options, async (t) => {
  // A controlled boundary precondition, not an all-real natural-output claim:
  // The initial registration and empty formation explicitly fix this boundary.
  // Corrected natural understanding is allowed to ask directly (the two tests
  // above cover that). Binding, answer understanding and formation stay real.
  const h = await harness(t, true);
  await h.enter("请把今后所有项目的默认数据清理负责人作为长期规则记住。负责人用同一个人，但具体人选我还没想好，先问我。");
  const first = await h.snapshot("01-request");
  h.noErrors(); h.noBusiness(first);
  assert.deepEqual(h.fixtureCalls(), { registration: 1, formation: 1 }, "Both declared boundary fixtures must actually be used");
  const decision = decisionOf(preparation(first, h.parentId));
  assert.equal(decision.pendingClarifications?.length ?? 0, 0);
  assert.equal(decision.candidateFormation?.status, "not_formed", "An empty formation may retain a diagnostic, but no executable candidate");
  assert.equal(decision.stagedPatches?.length ?? 0, 0);
  assert.equal(decision.patches?.length ?? 0, 0);
  const requests = (decision.operationOutcomes ?? []).filter((entry) => entry.purpose === "request");
  const eligible = requests.filter((entry) => entry.kind === "role" && entry.status === "unknown" && entry.clarificationTarget);
  assert.equal(eligible.length, 1, "Must have one genuine registered unformed request");
  assert.ok(!requests.some((entry) => entry.status === "prepared"), "No prepared sibling may bootstrap host ownership");
  const initialTasks = preparedTasks(preparation(first, h.parentId));
  assert.equal(initialTasks.length, 1, "The initial structural routing fallback must be explicit, not attributed to the answer");
  await h.bindAndAnswer("今后所有项目的默认数据清理负责人是谁？", [eligible[0]!.entryId]);
  const afterAnswer = await h.snapshot("03-answer-prepared");
  h.noErrors(); h.noBusiness(afterAnswer);
  h.answerFormsOnlyOwner();
  const final = await h.complete();
  const owners = final.narrative.items.filter((item) => item.status === "published" && /小李/u.test(item.statement));
  assert.equal(owners.length, 1, "The real short-answer output must produce the requested rule");
  assert.equal(final.narrative.items.length, 1, "No unrelated rule or placeholder draft may be stored");
  assert.equal(owners[0]!.scope, "entity");
  assert.deepEqual(final.narrative.tasks, initialTasks, "The answer must preserve exactly the original structural Task, without adding or rewriting one");
  await h.verifyReplay(final);
  h.pass();
});

async function harness(t: test.TestContext, emptyFirstFormation: boolean) {
  await mkdir(path.resolve("logs"), { recursive: true });
  const root = await mkdtemp(path.resolve("logs", "clarification-plugin-real-"));
  console.log(JSON.stringify({ scenario: t.name, evidenceRoot: root, emptyFirstFormation }));
  const config = loadConfig();
  const provider = createLLMClient(config);
  const store = new JsonFileStore(path.join(root, "memory"));
  const entityId = `real-${path.basename(root)}`;
  const messages: Array<{ info: Message; parts: Part[] }> = [];
  const user: UserMessage = { id: "user-1", sessionID: "session-1", role: "user", time: { created: Date.now() },
    agent: "build", model: { providerID: "host-fixture", modelID: "host-fixture" } };
  const errors: ReturnType<typeof errorDetails>[] = [];
  const calls: Array<{ purpose: string; fixture: boolean; binding: boolean }> = [];
  const answerFormations: Array<{ proposals?: Array<{ statement: string }>; blockingClarifications?: unknown[] }> = [];
  let fixtureCount = 0;
  let registrationCount = 0;
  let passed = false;
  let phase = "setup";
  const save = (name: string, value: unknown) => writeFile(path.join(root, `${name}.json`), JSON.stringify(value, null, 2), "utf8");
  const client: LlmClient = { async completeJson<T>(request: JsonCompletionRequest<T>) {
    const binding = request.messages.some((message) => message.content.startsWith("REGISTERED_REQUESTS\n"));
    const registration = emptyFirstFormation && phase === "request" && request.purpose === "signal_understanding" && !binding && registrationCount === 0;
    const formation = emptyFirstFormation && phase === "request" && request.purpose === "role_formation" && fixtureCount === 0;
    const fixture = registration || formation;
    const number = calls.push({ purpose: request.purpose, fixture, binding });
    const prefix = `call-${String(number).padStart(2, "0")}`;
    const parseAttempts: unknown[] = [];
    await save(`${prefix}-request`, { phase, purpose: request.purpose, policy: request.policy, messages: request.messages, fixture, binding,
      fixtureStage: registration ? "initial-registration" : formation ? "initial-empty-formation" : undefined });
    try {
      const result = fixture ? {
        value: request.parse(registration ? {
          schemaVersion: 6, retrieval: { needed: false, queries: [] }, memoryActions: [], roleProposals: [],
          operations: [{ kind: "formation", hint: { needed: true, mode: "new", userRequested: true, sourceIndexes: [0],
            reason: "保存今后所有项目的默认数据清理负责人规则；具体人选尚缺。", confidence: 0.95 } }],
          task: { relation: "uncertain", confidence: 0 }, promptNotes: [],
        } : { schemaVersion: 2, depth: "direct", proposals: [], ambiguities: [], blockingClarifications: [] }),
        rawText: `EXPLICIT TEST FIXTURE: ${registration ? "initial registration" : "initial empty formation"}`, model: "fixture",
        usage: { inputTokens: 0, outputTokens: 0, totalTokens: 0, cacheReadTokens: 0 }, durationMs: 0,
      } : await provider.completeJson({ ...request, parse(value) {
        // Capture rejected provider JSON too; leave the production parser and
        // its rejection/repair rules unchanged.
        parseAttempts.push(structuredClone(value));
        return request.parse(value);
      } });
      if (formation) fixtureCount++;
      if (registration) registrationCount++;
      if (phase === "short-answer" && request.purpose === "role_formation") answerFormations.push(result.value as typeof answerFormations[number]);
      await save(`${prefix}-result`, result);
      console.log(JSON.stringify({ scenario: t.name, call: number, phase, purpose: request.purpose, binding, fixture,
        model: result.model, ms: result.durationMs, repair: result.outputRepair?.attempts ?? 0 }));
      return result;
    } catch (error) {
      await save(`${prefix}-error`, errorDetails(error));
      throw error;
    } finally {
      if (parseAttempts.length > 0) await save(`${prefix}-parse-attempts`, parseAttempts);
    }
  } };
  const hooks = await createOpencodeMemoryPlugin({
    config: { ...config, entityId, memoryRoot: path.join(root, "memory"), memoryMode: "narrative", memoryProtocol: "plain",
      opencode: { ...config.opencode, enabled: true } },
    llmClient: client, onError(error, operation) { errors.push({ ...errorDetails(error), operation }); },
  })({ client: { tui: { showToast: async () => ({ data: true }) }, session: {
    get: async ({ path: { id } }: { path: { id: string } }) => ({ data: { id } }), messages: async () => ({ data: messages }),
  } }, directory: root, worktree: root, project: {}, experimental_workspace: { register() {} },
    serverUrl: new URL("http://localhost"), $: {} } as unknown as PluginInput);
  t.after(async () => {
    await save("summary", { scenario: t.name, passed, phase, errors, calls, emptyFirstFormation,
      realCalls: calls.filter((call) => !call.fixture).length, fixtureCount, registrationCount, host: "plugin hooks + host API fixture; no real OpenCode" });
  });
  const parentId = `opencode-message-${user.id}`;
  const answerId = "opencode-question-owner-answer";
  const question = { tool: "question", sessionID: user.sessionID, callID: "owner" };
  let args: { questions: Array<{ question: string }> };
  const result = { title: "Answer", output: "小李", metadata: { answers: [["小李"]] } };
  const noErrors = () => assert.deepEqual(errors, [], JSON.stringify(errors));
  const idle = () => hooks.event?.({ event: { type: "session.idle", properties: { sessionID: user.sessionID } } });
  return {
    parentId, fixtureCalls: () => ({ registration: registrationCount, formation: fixtureCount }), noErrors, pass() { passed = true; phase = "verified"; },
    answerFormsOnlyOwner() {
      assert.equal(answerFormations.length, 1);
      assert.equal(answerFormations[0]!.blockingClarifications?.length ?? 0, 0, "A complete answer must not re-ask the old question");
      assert.equal(answerFormations[0]!.proposals?.length, 1);
      assert.match(answerFormations[0]!.proposals![0]!.statement, /小李/u);
      assert.doesNotMatch(answerFormations[0]!.proposals![0]!.statement, /年月日/u, "The prepared date sibling must transfer without model reconstruction");
    },
    async snapshot(name: string) { const document = await store.load(entityId); await save(name, document); return document; },
    noBusiness(document: MemoryDocument) {
      assert.equal(document.narrative.items.length, 0, "No rule may commit before host success");
      assert.equal(document.narrative.tasks.length, 0, "No Task may commit before host success");
      assert.equal(document.narrative.events.length, 0, "No Event may commit before host success");
    },
    async enter(content: string) {
      phase = "request";
      const parts: Part[] = [{ id: "user-1-text", sessionID: user.sessionID, messageID: user.id, type: "text", text: content }];
      messages.push({ info: user, parts });
      await hooks["chat.message"]?.({ sessionID: user.sessionID, messageID: user.id }, { message: user, parts });
    },
    async bindAndAnswer(text: string, expectedIds: string[]) {
      phase = "host-binding"; args = { questions: [{ question: text }] };
      await hooks["tool.execute.before"]?.(question, { args });
      const bound = await store.load(entityId); await save("02-bound", bound); noErrors();
      const origin = JSON.parse(preparation(bound, parentId).clarification?.origin?.json ?? "null");
      assert.ok(origin, "A real binding output must produce a durable origin");
      const target: PendingOperationsTarget = origin.target;
      assert.equal(target.kind, "operations");
      assert.deepEqual(target.entries.map((entry) => entry.entryId).sort(), [...expectedIds].sort(), "Only the selected pending/request owners may bind");
      assert.ok(calls.some((call) => call.binding && !call.fixture), "Ownership must be assessed by the real provider");
      phase = "short-answer";
      await hooks["tool.execute.after"]?.({ ...question, args }, result);
      noErrors();
      const answer = await store.load(entityId);
      assert.ok(preparation(answer, answerId), "The plugin must prepare the short answer as the actual successor");
      const parentTurn = answer.sessions.flatMap((session) => session.turns).find((turn) => turn.turnId === user.id);
      assert.equal(parentTurn?.lifecycle?.outcome, "superseded");
      assert.equal(parentTurn.lifecycle.supersededBy, answerId);
    },
    async complete() {
      phase = "host-success";
      const assistant: AssistantMessage = { id: "assistant-1", sessionID: user.sessionID, role: "assistant",
        time: { created: Date.now(), completed: Date.now() }, parentID: user.id,
        modelID: "host-fixture", providerID: "host-fixture", mode: "build", path: { cwd: root, root }, cost: 0,
        tokens: { input: 10, output: 5, reasoning: 0, cache: { read: 0, write: 0 } }, finish: "stop" };
      messages.push({ info: assistant, parts: [] });
      await idle();
      const final = await store.load(entityId); await save("04-committed", final); noErrors(); validateMemoryDocument(final);
      const record = preparation(final, answerId);
      const receipt: MemoryOperationResult = JSON.parse(record.operationResult?.json ?? "null");
      assert.equal(receipt?.status, "applied", JSON.stringify(receipt));
      assert.ok(receipt.outcomes?.every((outcome) => outcome.status !== "prepared"));
      assert.ok(record.effectHistory?.length, "Successful submission must retain durable effect history");
      return final;
    },
    async verifyReplay(final: MemoryDocument) {
      phase = "duplicate-hooks";
      const before = calls.length;
      await hooks["tool.execute.after"]?.({ ...question, args }, result);
      await idle(); await idle();
      const replay = await store.load(entityId); await save("05-replay", replay); noErrors();
      assert.equal(calls.length, before, "Duplicate callbacks must not re-run model calls");
      assert.deepEqual(replay.narrative, final.narrative, "Duplicate callbacks must not repeat business effects");
      assert.deepEqual(preparation(replay, answerId).operationResult, preparation(final, answerId).operationResult);
      assert.deepEqual(preparation(replay, answerId).effectHistory, preparation(final, answerId).effectHistory);
    },
  };
}

function preparation(document: MemoryDocument, id: string): TurnPreparationRecord {
  const record = document.sessions.flatMap((session) => session.preparations ?? []).find((entry) => entry.userMessageId === id);
  assert.ok(record, `Missing durable preparation ${id}`); return record;
}
function decisionOf(record: TurnPreparationRecord): ProtocolDecision {
  assert.ok(record.decision); return JSON.parse(record.decision.json);
}
function preparedTasks(record: TurnPreparationRecord): MemoryDocument["narrative"]["tasks"] {
  assert.ok(record.routingEffects, "The initial routing preparation must be durable");
  const routing = JSON.parse(record.routingEffects.json) as {
    patches: Array<{ op: string; task?: MemoryDocument["narrative"]["tasks"][number] }> };
  return routing.patches.flatMap((patch) => patch.op === "upsert_task" ? [patch.task!] : []);
}
function errorDetails(error: unknown): { name: string; message: string; details?: unknown; cause?: unknown; operation?: string } {
  if (!(error instanceof Error)) return { name: "Unknown", message: String(error) };
  const detail = error as Error & { details?: Record<string, unknown> };
  return { name: error.name, message: error.message,
    ...(detail.details ? { details: { issues: detail.details.issues, issueShapes: detail.details.issueShapes,
      outputRepair: detail.details.outputRepair, diagnostic: detail.details.diagnostic } } : {}),
    ...(error.cause ? { cause: errorDetails(error.cause) } : {}) };
}
