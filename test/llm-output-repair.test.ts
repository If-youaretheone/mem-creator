import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import type OpenAI from "openai";
import { z } from "zod";
import { OpenAICompatibleLlmClient } from "../src/llm/LLMClient.js";
import {
  LlmEmptyResponseError, LlmInvalidJsonError, LlmSchemaError, LlmTimeoutError, LlmTransportError,
  type JsonCompletionRequest, type LlmCallPurpose
} from "../src/llm/types.js";
import { parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { operationOutcome } from "../src/protocol/operation-outcomes.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";

type Call = { body: { messages: Array<{ role: string; content: string }> }; options: { signal: AbortSignal; timeout: number; maxRetries?: number } };
function response(content: string, finish_reason = "stop") {
  return {
    model: "test-model", choices: [{ message: { content }, finish_reason }],
    usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15, prompt_cache_hit_tokens: 3 }
  };
}
function fixture(queue: Array<ReturnType<typeof response> | Error | ((call: Call) => ReturnType<typeof response> | Promise<ReturnType<typeof response>>)>, now?: () => number) {
  const calls: Call[] = [];
  const sdk = {
    chat: {
      completions: {
        create: async (body: Call["body"], options: Call["options"]) => {
          const call = { body, options }; calls.push(call);
          const entry = queue.shift();
          assert.notEqual(entry, undefined, "unexpected extra provider request");
          if (entry instanceof Error) throw entry;
          return typeof entry === "function" ? entry(call) : entry;
        }
      }
    }
  } as unknown as OpenAI;
  return { calls, client: new OpenAICompatibleLlmClient({ apiKey: "test", client: sdk, ...(now === undefined ? {} : { now }) }) };
}
const simpleSchema = z.object({ kind: z.enum(["result", "process"]), text: z.string() }).strict();
const base: JsonCompletionRequest<z.infer<typeof simpleSchema>> = {
  purpose: "signal_understanding",
  messages: [{ role: "system", content: "Use the schema." }, { role: "user", content: "Report the sample result." }],
  policy: { model: "test-model", responseMode: "json", timeoutMs: 2000 }, parse: (value) => simpleSchema.parse(value)
};

for (const change of ["drop", "add", "retarget", "change_action"] as const) {
  test(`format correction cannot change an identified operation (${change})`, async () => {
    const good = { ...noOpUnderstanding(), schemaVersion: 4,
      events: [{ relation: "create", kind: "fact", summary: "Sample completed", sourceIndexes: [0], confidence: 1,
        anchors: [{ kind: "result", text: "Sample completed", sourceIndexes: [0] }] }],
      task: { relation: "continue", targetTaskId: "task-1", confidence: 1 } };
    const bad = { ...good, events: good.events.map((event) => ({ ...event, anchors: [{ ...event.anchors[0]!, kind: "unsupported" }] })) };
    const corrected = structuredClone(good);
    if (change === "drop") corrected.events = [];
    if (change === "add") corrected.events.push({ ...corrected.events[0]!, summary: "Another occurrence" });
    if (change === "retarget") corrected.task.targetTaskId = "task-2";
    if (change === "change_action") corrected.task.relation = "resume";
    const f = fixture([response(JSON.stringify(bad)), response(JSON.stringify(corrected))]);
    await assert.rejects(f.client.completeJson({ ...base, parse: parseTurnUnderstanding }), LlmSchemaError);
    assert.equal(f.calls.length, 2);
  });
}

test("format correction permits equivalent nested-to-root Probe answer normalization", async () => {
  const answer = { probeId: "probe-1", outcome: "confirm", decision: "Use the chosen format", sourceIndexes: [0], confidence: 1 };
  const comparison = { status: "resolved_compatible", reason: "Answer recorded", confidence: 1 };
  const bad = { ...noOpUnderstanding(), comparison: { ...comparison, probeResolutions: [answer] },
    task: { relation: "unsupported", confidence: 1 } };
  const good = { ...noOpUnderstanding(), comparison, probeResolutions: [answer] };
  const f = fixture([response(JSON.stringify(bad)), response(JSON.stringify(good))]);
  const result = await f.client.completeJson({ ...base, parse: parseTurnUnderstanding });
  assert.equal(result.value.probeResolutions?.length, 1);
  assert.equal(result.value.comparison?.probeResolutions, undefined);
  assert.equal(f.calls.length, 2);
});

for (const mutation of ["add_answer", "swap_targets"] as const) {
  test(`format correction preserves individual operation ownership (${mutation})`, async () => {
    const answer = { probeId: "probe-1", outcome: "confirm", decision: "Chosen", sourceIndexes: [0], confidence: 1 };
    const makeCorrection = (target: string) => ({ kind: "correct", authority: "explicit", targetIds: [target],
      targetDescription: "Report requirement", replacement: "Actual result", confidence: 1 });
    const good = { ...noOpUnderstanding(), memoryActions: [makeCorrection("unit-1"), makeCorrection("unit-2")], probeResolutions: [answer] };
    const bad = { ...good, task: { relation: "unsupported", confidence: 1 } };
    const corrected = structuredClone(good);
    if (mutation === "add_answer") corrected.probeResolutions.push({ ...answer, probeId: "probe-2" });
    else corrected.memoryActions.reverse();
    const f = fixture([response(JSON.stringify(bad)), response(JSON.stringify(corrected))]);
    await assert.rejects(f.client.completeJson({ ...base, parse: parseTurnUnderstanding }), LlmSchemaError);
    assert.equal(f.calls.length, 2);
  });
}

for (const purpose of ["turn_understanding", "turn_reflection", "signal_understanding", "role_formation",
  "segment_understanding", "narrative_assessment", "memory_compression", "narrative_synthesis", "probe_generation"] satisfies LlmCallPurpose[]) {
  test(`shared output correction repairs an enum once, without another executor (${purpose})`, async () => {
    const bad = '{"kind":"unsupported","text":"样例正常，生产未验证"}';
    const good = '{"kind":"result","text":"样例正常，生产未验证"}';
    const f = fixture([response(bad), response(good)]);
    const originalMessages = structuredClone(base.messages);
    const result = await f.client.completeJson({ ...base, purpose });
    assert.deepEqual(result.value, simpleSchema.parse(JSON.parse(good)));
    assert.equal(f.calls.length, 2);
    assert.deepEqual(f.calls[1]!.body.messages.slice(0, 2), originalMessages);
    assert.equal(f.calls[1]!.body.messages[2]!.content, bad);
    assert.match(f.calls[1]!.body.messages[3]!.content, /allowedValues.*result.*process/u);
    assert.equal(f.calls[1]!.options.maxRetries, 0);
    assert.equal(f.calls[0]!.options.signal, f.calls[1]!.options.signal, "one cancellation/deadline scope");
    assert.deepEqual(base.messages, originalMessages, "do not mutate the caller's transcript");
    assert.deepEqual(result.usage, { inputTokens: 20, outputTokens: 10, totalTokens: 30, cacheReadTokens: 6 });
    assert.equal(result.outputRepair?.attempts, 2);
    assert.doesNotMatch(JSON.stringify(result.outputRepair), /unsupported|样例/u);
  });
}

test("valid provider output needs no correction or diagnostic noise", async () => {
  const f = fixture([response('{"kind":"result","text":"ok"}')]);
  const result = await f.client.completeJson(base);
  assert.equal(f.calls.length, 1); assert.equal(result.outputRepair, undefined);
});

for (const bad of ['{', 'explanation before {"kind":"result","text":"ok"}']) {
  test(`invalid JSON is corrected once (${bad.slice(0, 10)})`, async () => {
    const f = fixture([response(bad), response('{"kind":"result","text":"ok"}')]);
    const result = await f.client.completeJson(base);
    assert.equal(result.outputRepair?.firstFailure.errorType, "LlmInvalidJsonError");
    assert.equal(f.calls.length, 2);
  });
}

for (const malformed of [{ kind: 5, text: "ok" }, { kind: "result" },
{ kind: "result", text: "ok", extra: "not in schema" }]) {
  test(`structural field errors use the same correction (${JSON.stringify(malformed)})`, async () => {
    const f = fixture([response(JSON.stringify(malformed)), response('{"kind":"result","text":"ok"}')]);
    assert.equal((await f.client.completeJson(base)).value.kind, "result");
    assert.equal(f.calls.length, 2);
  });
}

test("two malformed responses stop, retaining first and final issue paths and total usage", async () => {
  const f = fixture([response('{"kind":"wrong","text":"private body"}'), response('{"kind":5,"text":"private body"}')]);
  await assert.rejects(f.client.completeJson(base), (error: unknown) => {
    assert.ok(error instanceof LlmSchemaError);
    assert.equal(error.usage?.totalTokens, 30);
    assert.equal((error.details?.outputRepair as { firstFailure: { issues: unknown[] } }).firstFailure.issues.length, 1);
    assert.deepEqual(error.details?.issues, [{ path: "kind", code: "invalid_value" }]);
    assert.doesNotMatch(JSON.stringify(error.details), /private body|wrong/u);
    return true;
  });
  assert.equal(f.calls.length, 2);
});

test("operation-loss diagnostics retain the redacted first schema failure", async () => {
  const good = { ...noOpUnderstanding(), events: [{ relation: "create", kind: "fact", summary: "saved", sourceIndexes: [0], confidence: 1,
    anchors: [{ kind: "result", text: "saved", sourceIndexes: [0] }] }] };
  const bad = { ...good, events: [{ ...good.events[0]!, anchors: [{ ...good.events[0]!.anchors[0]!, kind: "unsupported" }] }] };
  const changed = { ...good, events: [] };
  const f = fixture([response(JSON.stringify(bad)), response(JSON.stringify(changed))]);
  await assert.rejects(f.client.completeJson({ ...base, parse: parseTurnUnderstanding }), (error: unknown) => {
    assert.ok(error instanceof LlmSchemaError);
    assert.equal(error.details?.invariant, "repair_operation_loss");
    assert.equal((error.details?.outputRepair as { attempts: number }).attempts, 2);
    assert.equal((error.details?.outputRepair as { firstFailure: { errorType: string } }).firstFailure.errorType, "LlmSchemaError");
    return true;
  });
});

test("a malformed correction can fail as invalid JSON without losing the first diagnostics", async () => {
  const f = fixture([response('{"kind":"wrong","text":"ok"}'), response('{')]);
  await assert.rejects(f.client.completeJson(base), (error: unknown) => {
    assert.ok(error instanceof LlmInvalidJsonError);
    assert.equal((error.details?.outputRepair as { attempts: number }).attempts, 2);
    assert.equal(error.usage?.totalTokens, 30); return true;
  });
});

for (const kind of ["invariant", "nested_custom", "programmer"] as const) {
  test(`non-structural errors cannot be retried to evade validation (${kind})`, async () => {
    const f = fixture([response('{"kind":"result","text":"ok"}')]);
    await assert.rejects(f.client.completeJson({
      ...base, parse: () => {
        if (kind === "programmer") throw new Error("implementation fault");
        const custom = {
          code: "custom", path: ["task"], message: "private message",
          params: { invariant: "exact_operation_exclusive", operation: "lifecycle" }
        };
        throw { issues: [kind === "invariant" ? custom : { code: "invalid_union", path: [], errors: [[custom]] }] };
      }
    }), LlmSchemaError);
    assert.equal(f.calls.length, 1);
  });
}

test("a structurally valid mixed lifecycle decision reaches composition checks without output repair", async () => {
  const f = fixture([response(JSON.stringify({
    ...noOpUnderstanding(), schemaVersion: 4,
    task: { relation: "new", title: "another task", confidence: 1 },
    lifecycle: {
      action: "reset_scope", scope: "task", scopeId: "task-1", facet: "task_domain",
      confidence: 1, sourceIndexes: [0], evidenceQuotes: ["clear report rules"]
    }
  }))]);
  const result = await f.client.completeJson({ ...base, parse: parseTurnUnderstanding });
  assert.equal(result.value.lifecycle?.action, "reset_scope");
  assert.equal(result.value.task.relation, "new", "parsing must not erase a companion operation");
  assert.equal(f.calls.length, 1);
});

for (const variant of ["pre", "between", "during"] as const) {
  test(`caller cancellation prevents correction or use of its answer (${variant})`, async () => {
    const controller = new AbortController();
    const cancelled = new Error("host cancelled");
    const f = fixture([
      () => { if (variant === "between") controller.abort(cancelled); return response('{"kind":"wrong","text":"ok"}'); },
      () => { controller.abort(cancelled); return response('{"kind":"result","text":"ok"}'); },
    ]);
    if (variant === "pre") controller.abort(cancelled);
    await assert.rejects(f.client.completeJson({ ...base, signal: controller.signal }), (error: unknown) => error === cancelled);
    assert.equal(f.calls.length, variant === "pre" ? 0 : variant === "between" ? 1 : 2);
  });
}

test("correction spends the remaining deadline, not a fresh full timeout", async () => {
  let now = 100;
  const f = fixture([
    () => { now = 700; return response('{"kind":"wrong","text":"ok"}'); },
    response('{"kind":"result","text":"ok"}'),
  ], () => now);
  await f.client.completeJson({ ...base, policy: { ...base.policy, timeoutMs: 1000 } });
  assert.equal(f.calls[0]!.options.timeout, 1000);
  assert.equal(f.calls[1]!.options.timeout, 400);
});

test("expired output deadline prevents another request even when the SDK returns late", async () => {
  const f = fixture([async () => {
    await new Promise((resolve) => setTimeout(resolve, 30));
    return response('{"kind":"wrong","text":"ok"}');
  }]);
  await assert.rejects(f.client.completeJson({ ...base, policy: { ...base.policy, timeoutMs: 5 } }), LlmTimeoutError);
  assert.equal(f.calls.length, 1);
});

for (const variant of ["transport", "empty", "truncated"] as const) {
  test(`unrelated provider failures do not start format retries (${variant})`, async () => {
    const f = fixture([variant === "transport" ? new Error("network unavailable") :
      variant === "empty" ? response("") : response("{", "length")]);
    await assert.rejects(f.client.completeJson(base), variant === "transport" ? LlmTransportError :
      variant === "empty" ? LlmEmptyResponseError : LlmInvalidJsonError);
    assert.equal(f.calls.length, 1);
  });
}

test("network failure on correction preserves its origin and does not launch another correction", async () => {
  const f = fixture([response('{"kind":"wrong","text":"ok"}'), new Error("network unavailable")]);
  await assert.rejects(f.client.completeJson(base), (error: unknown) => {
    assert.ok(error instanceof LlmTransportError);
    assert.equal((error.details?.outputRepair as { attempts: number }).attempts, 2);
    assert.equal(error.usage?.totalTokens, 15); return true;
  });
  assert.equal(f.calls.length, 2);
});

for (const host of ["completed", "aborted", "bad_correction"] as const) {
  test(`first-turn event anchor failure uses the same task/host/atomic pipeline (${host})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "memory-output-repair-"));
    t.after(() => rm(root, { force: true, recursive: true }));
    const context = makeContext({ narrativeSpaceId: "plain", actorKind: "primary" });
    const observation = makeObservation({ content: "开始付款批次验收，1000行样例正常，生产尚未验证。", context });
    const good = {
      ...noOpUnderstanding(), schemaVersion: 4,
      task: { relation: "new", title: "付款批次验收", confidence: 1 },
      events: [{
        relation: "create", kind: "fact", summary: "1000行样例正常，生产尚未验证。", confidence: 1, sourceIndexes: [0],
        anchors: [{ kind: "result", text: "样例正常", sourceIndexes: [0] }]
      }]
    };
    const bad = structuredClone(good); bad.events[0]!.anchors[0]!.kind = "unsupported";
    const f = fixture([response(JSON.stringify(bad)), response(JSON.stringify(host === "bad_correction" ? bad : good))]);
    const store = new JsonFileStore(root);
    const engine = new MemoryEngine(store, { now: () => context.now });
    const controller = new PromptFlowController({
      engine,
      protocol: createLlmMemoryProtocol({ client: f.client, policies: { defaultModel: "test-model" } }),
      composer: new PromptComposer(), now: () => context.now
    });
    const runtime = new SessionRuntime(controller);
    const request = { context, userObservation: observation, transcript: { messages: [], visibleSourceIds: [] } };
    if (host === "bad_correction") {
      await assert.rejects(runtime.prepare(request));
      const saved = await store.load(context.entityId);
      assert.equal(saved.narrative.tasks.length, 0);
      assert.equal(saved.narrative.events.length, 0);
      assert.ok(saved.audits?.some((audit) => audit.status === "failed" && audit.metadata?.outputRepair !== undefined));
      const archive = await readMemoryArchive(await store.loadIndex(context.entityId), { view: "operations", limit: 10 },
        { entityId: context.entityId, spaceId: "plain", application: "coding", sessionId: context.sessionId, now: context.now });
      assert.match(JSON.stringify(archive), /outputRepair/u, "a failed first turn needs no invented Task to locate its error");
    } else {
      const prepared = await runtime.prepare(request);
      const pending = await store.load(context.entityId);
      assert.equal(pending.narrative.tasks.length, 0, "corrected decision is not host success");
      assert.equal(pending.narrative.events.length, 0);
      await runtime.finish(prepared, { finishReason: host === "completed" ? "complete" : "aborted", observations: [] });
      const saved = await store.load(context.entityId);
      assert.equal(saved.narrative.tasks.length, host === "completed" ? 1 : 0);
      assert.equal(saved.narrative.events.filter((event) => event.kind === "fact").length, host === "completed" ? 1 : 0);
      const audit = saved.audits?.find((entry) => entry.kind === "llm" && entry.purpose === "signal_understanding");
      assert.equal(audit?.status, "ok");
      assert.equal((audit?.metadata?.outputRepair as { attempts: number }).attempts, 2);
      assert.equal(audit?.usage?.totalTokens, 30);
      if (host === "completed") {
        const index = await store.loadIndex(context.entityId);
        const indexedAudit = index.audits?.find((entry) => entry.purpose === "signal_understanding");
        assert.ok(indexedAudit?.metadata);
        indexedAudit.metadata.outputRepair = { attempts: 2, rawText: "private-correction-body",
          firstFailure: { errorType: "LlmSchemaError", rawText: "private-first-body",
            issues: [{ path: "events.0.anchors.0.kind", code: "invalid_value", message: "private-schema-message" }] } };
        const archive = await readMemoryArchive(index, { view: "operations", limit: 10 },
          { entityId: context.entityId, spaceId: "plain", application: "coding", sessionId: context.sessionId, now: context.now });
        assert.match(JSON.stringify(archive), /outputRepair/u, "repair is visible through normal indexed diagnostics");
        assert.doesNotMatch(JSON.stringify(archive), /private-correction-body|private-first-body|private-schema-message/u);
      }
    }
    assert.equal(f.calls.length, 2);
  });
}

test("actual role formation preserves its correction diagnostics in the existing child audit", async () => {
  const observation = makeObservation({ id: "formation-observation", content: "不要编造性能数字；没有实际测量就明确说没有测量。" });
  const document = createEmptyMemoryDocument(observation.context.entityId, observation.timestamp);
  document.units.push(makeUnit({ id: "formation-raw", level: "raw", sourceIds: [observation.id] }));
  const signal = { ...noOpUnderstanding(), schemaVersion: 3,
    formationHint: { needed: true, sourceIndexes: [0], reason: "Explicit durable requirement", confidence: 1 } };
  const requestEntryId = operationOutcome(`${observation.id}\0${observation.context.turnId}`, "formationHint", { kind: "role", action: "form" }).entryId;
  const good = { schemaVersion: "1", depth: "direct", proposals: [{ requestEntryId, action: "new",
    statement: "没有实测不得编造性能数字", facet: "negative_constraint", authority: "explicit", basis: "explicit_statement",
    scope: "entity", exclusions: [], sourceIndexes: [0],
    evidenceQuotes: ["不要编造性能数字"], confidence: 1 }], ambiguities: [] };
  const f = fixture([response(JSON.stringify(signal)), response(JSON.stringify({ ...good, depth: "unsupported" })), response(JSON.stringify(good))]);
  const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client: f.client, policies: { defaultModel: "test-model" } }),
    { document, observation });
  const diagnostic = decision.diagnostics?.children?.find((child) => child.purpose === "role_formation");
  assert.equal(diagnostic?.status, "ok");
  assert.equal((diagnostic?.details?.outputRepair as { attempts: number }).attempts, 2);
  assert.equal(diagnostic?.usage?.totalTokens, 30);
  assert.ok(decision.patches?.some((patch) => patch.op === "upsert_narrative"));
  assert.equal(f.calls.length, 3);
});

test("candidate formation correction may move the rejected action into the disclosed draft lineage", async () => {
  const candidate = { itemId: "candidate-l2", revision: 3 };
  const request = { ...base, purpose: "role_formation" as const };
  const initial = {
    schemaVersion: 2,
    proposals: [{ action: "supersede", targetItemId: candidate.itemId, statement: "阶段规则",
      facet: "stage_state", scope: "entity", authority: "explicit", basis: "explicit_statement" }],
  };
  const corrected = {
    schemaVersion: 2,
    proposals: [{ action: "new", statement: "阶段规则的修订版本", facet: "stage_state", scope: "entity",
      authority: "explicit", basis: "explicit_statement",
      draftSource: { ...candidate, disposition: "retain" } }],
  };
  const parse = (value: unknown) => {
    const object = value as { proposals?: Array<Record<string, unknown>> };
    const proposal = object.proposals?.[0];
    if (proposal?.action !== "new") {
      const issue = {
        code: "invalid_value" as const, values: ["new"], path: ["proposals", 0, "action"],
        message: "A held candidate must be represented as a new draft.",
        params: { invariant: "candidate_evolution_requires_new", candidateRef: candidate },
      };
      throw new z.ZodError([issue]);
    }
    if (proposal.draftSource === undefined) throw new Error("missing draft source");
    return value as typeof corrected;
  };
  const f = fixture([response(JSON.stringify(initial)), response(JSON.stringify(corrected))]);
  const result = await f.client.completeJson({ ...request, messages: base.messages, parse });
  assert.equal((result.value as typeof corrected).proposals[0]!.action, "new");
  assert.deepEqual((result.value as typeof corrected).proposals[0]!.draftSource, { ...candidate, disposition: "retain" });
  assert.equal(f.calls.length, 2);
});

for (const kind of ["proposal", "question"] as const) for (const badId of [undefined, "unknown"] as const)
  for (const corrected of [true, false]) {
    test(`formation owner uses one explicit correction, never singleton guessing (${kind}/${badId ?? "missing"}/${corrected})`, async () => {
      const observation = makeObservation({ content: "日期使用中文年月日。" });
      const document = createEmptyMemoryDocument(observation.context.entityId, observation.timestamp);
      document.units.push(makeUnit({ id: "raw", level: "raw", sourceIds: [observation.id] }));
      const hint = { needed: true, mode: "new", sourceIndexes: [0], reason: "Explicit rule", confidence: 1 };
      const signal = { ...noOpUnderstanding(), schemaVersion: 6, operations: [{ kind: "formation", hint }] };
      const id = operationOutcome(`${observation.id}\0${observation.context.turnId}`, "operations[0]", { kind: "role", action: "form" }).entryId;
      const proposal = { action: "new", statement: "日期使用中文年月日", facet: "long_term_preference", authority: "explicit",
        basis: "explicit_statement", roleReason: "User's lasting date format preference", scope: "entity", exclusions: [],
        sourceIndexes: [0], evidenceQuotes: ["日期使用中文年月日"], confidence: 1 };
      const formed = (requestEntryId?: string) => ({ schemaVersion: 2, depth: "direct", ambiguities: [],
        proposals: kind === "proposal" ? [{ ...proposal, requestEntryId }] : [],
        blockingClarifications: kind === "question" ? [{ requestEntryId, kind: "scope", question: "用于哪些报告？" }] : [] });
      const f = fixture([response(JSON.stringify(signal)), response(JSON.stringify(formed(badId))),
        response(JSON.stringify(formed(corrected ? id : badId)))]);
      const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client: f.client, policies: { defaultModel: "test-model" } }),
        { document, observation });
      const diagnostic = decision.diagnostics?.children?.find((child) => child.purpose === "role_formation");
      assert.equal(diagnostic?.status, corrected ? "ok" : "failed", JSON.stringify(diagnostic));
      assert.equal((diagnostic?.details?.outputRepair as { attempts: number }).attempts, 2);
      assert.equal(f.calls.length, 3);
      if (!corrected) assert.equal([...decision.patches ?? [], ...decision.stagedPatches ?? []]
        .some((patch) => patch.op === "upsert_narrative"), false);
      else if (kind === "question") assert.equal(decision.pendingClarifications?.[0]?.entryId, id);
      else assert.ok(decision.operationOutcomes?.some((entry) => entry.parentEntryId === id && entry.status === "prepared"));
    });
  }

for (const malformed of ["unknown_owner", "invalid_json"] as const) {
  test(`untrusted formation cannot save independent Task/Event siblings (${malformed})`, async (t) => {
    const root = await mkdtemp(path.join(tmpdir(), "memory-formation-structure-"));
    t.after(() => rm(root, { force: true, recursive: true }));
    const context = makeContext({ narrativeSpaceId: "plain", actorKind: "primary" });
    const observation = makeObservation({ context, content: "开始报告任务，样例已完成；以后日期使用中文年月日。" });
    const signal = { ...noOpUnderstanding(), schemaVersion: 6,
      task: { relation: "new", title: "报告任务", confidence: 1 },
      events: [{ relation: "create", kind: "fact", summary: "样例已完成", sourceIndexes: [0], confidence: 1,
        anchors: [{ kind: "result", text: "样例已完成", sourceIndexes: [0] }] }],
      operations: [{ kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0],
        reason: "Explicit lasting date format", confidence: 1 } }] };
    const bad = malformed === "invalid_json" ? "{" : JSON.stringify({ schemaVersion: 2, depth: "direct",
      proposals: [], ambiguities: [], blockingClarifications: [
        { requestEntryId: "unknown", kind: "scope", question: "哪些报告使用这个格式？" }] });
    const replies = () => [response(JSON.stringify(signal)), response(bad), response(bad)];
    const f = fixture(replies());
    const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client: f.client, policies: { defaultModel: "test-model" } }),
      { document: createEmptyMemoryDocument(context.entityId, context.now), observation });
    assert.equal(decision.diagnostics?.status, "failed");
    assert.equal(decision.diagnostics?.errorType, malformed === "invalid_json" ? "LlmInvalidJsonError" : "LlmSchemaError");
    const child = decision.diagnostics?.children?.find((entry) => entry.purpose === "role_formation");
    assert.equal((child?.details?.outputRepair as { attempts: number }).attempts, 2);
    assert.equal(decision.patches?.length ?? 0, 0);
    assert.equal(decision.stagedPatches?.length ?? 0, 0);
    assert.equal(decision.commands?.length ?? 0, 0);
    assert.equal(decision.pendingClarifications?.length ?? 0, 0, "a protocol fault is not business ambiguity");
    assert.equal(f.calls.length, 3);

    const runtimeFixture = fixture(replies());
    const store = new JsonFileStore(root);
    const runtime = new SessionRuntime(new PromptFlowController({
      engine: new MemoryEngine(store, { now: () => context.now }),
      protocol: createLlmMemoryProtocol({ client: runtimeFixture.client, policies: { defaultModel: "test-model" } }),
      composer: new PromptComposer(), now: () => context.now
    }));
    await assert.rejects(runtime.prepare({ context, userObservation: observation,
      transcript: { messages: [], visibleSourceIds: [] } }));
    const saved = await store.load(context.entityId);
    assert.equal(saved.narrative.tasks.length, 0);
    assert.equal(saved.narrative.events.length, 0);
    assert.equal(saved.narrative.items.length, 0);
    assert.ok(saved.audits?.some((entry) => entry.purpose === "role_formation" && entry.status === "failed"));
    assert.equal(runtimeFixture.calls.length, 3);
  });
}

test("formation correction cannot retarget an already valid owner while fixing another owner", async () => {
  const observation = makeObservation();
  const document = createEmptyMemoryDocument(observation.context.entityId, observation.timestamp);
  const hint = { needed: true, mode: "new", sourceIndexes: [0], reason: "Explicit rule", confidence: 1 };
  const signal = { ...noOpUnderstanding(), schemaVersion: 6,
    operations: [{ kind: "formation", hint }, { kind: "formation", hint: { ...hint, reason: "Another rule" } }] };
  const ids = [0, 1].map((i) => operationOutcome(`${observation.id}\0${observation.context.turnId}`,
    `operations[${i}]`, { kind: "role", action: "form" }).entryId);
  const formed = { schemaVersion: 2, depth: "direct", proposals: [], ambiguities: [], blockingClarifications: [
    { requestEntryId: ids[0], kind: "scope", question: "日期用于哪些报告？" },
    { requestEntryId: "unknown", kind: "content", question: "责任人是谁？" },
  ] };
  const changed = structuredClone(formed);
  changed.blockingClarifications[0]!.requestEntryId = ids[1];
  changed.blockingClarifications[1]!.requestEntryId = ids[1];
  const f = fixture([response(JSON.stringify(signal)), response(JSON.stringify(formed)), response(JSON.stringify(changed))]);
  const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client: f.client, policies: { defaultModel: "test-model" } }),
    { document, observation });
  assert.equal(decision.diagnostics?.status, "failed");
  assert.equal(decision.pendingClarifications?.length ?? 0, 0);
  assert.equal(f.calls.length, 3);
});

for (const corrected of [true, false]) {
  test(`closed-segment correction uses its original contract and diagnostics (${corrected})`, async () => {
    const context = makeContext({ taskId: "sealed-task" });
    const good = noOpSegmentUnderstanding();
    const bad = { ...good, compressionHint: "unsupported" };
    const f = fixture([response(JSON.stringify(bad)), response(JSON.stringify(corrected ? good : bad))]);
    const result = await createLlmMemoryProtocol({ client: f.client, policies: { defaultModel: "test-model" } }).understand({
      kind: "closed_segment", document: createEmptyMemoryDocument(context.entityId, context.now), context,
      segment: { id: "sealed", taskId: "sealed-task", sessionId: context.sessionId, epochId: "epoch", branchRole: "mainline",
        status: "frozen", startTurnId: context.turnId, sourceIds: ["sealed-source"], createdAt: context.now, updatedAt: context.now },
      observations: [makeObservation({ id: "sealed-source", context })], closeStatus: "suspended",
    });
    assert.equal(result.kind, "closed_segment");
    if (result.kind !== "closed_segment") throw new Error("Unexpected cognition result");
    assert.equal(result.result.diagnostics?.status, corrected ? "ok" : "failed");
    assert.equal((result.result.diagnostics?.details?.outputRepair as { attempts: number }).attempts, 2);
    assert.equal(result.result.diagnostics?.usage?.totalTokens, 30);
    if (!corrected) assert.equal(result.result.patches.length, 0);
    assert.equal(f.calls.length, 2);
  });
}
