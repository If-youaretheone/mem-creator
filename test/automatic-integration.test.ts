import assert from "node:assert/strict";
import { answerMap, pendingTarget } from "./clarification-fixtures.js";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { materializeNarrativeFormation } from "../src/core/narrative-formation.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { buildRoleCatalog, createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { parseTurnUnderstanding } from "../src/protocol/semantic-decision.js";
import { operationOutcome } from "../src/protocol/operation-outcomes.js";
import { LlmTransportError } from "../src/llm/types.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";
import type { MemoryDocument, MemoryPatch, NarrativeItem } from "../src/core/types.js";

const now = 1_700_000_000_000;
const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

test("a rule correction survives the task-grounded comparison entrance", async (t) => {
  const h = await harness(t); await seedEffectiveRules(h);
  const text = "这项报告日期改成中文年月日，请重写说明。";
  // Unlike correctionHint, this enters the comparison replay that the actual
  // failed manual request used. It must carry its already understood intent.
  const initial = hint("supersede", { targetItemIds: ["existing-rule"] });
  h.client.enqueue(initial);
  h.client.enqueue(correctionHint("supersede").comparison);
  h.client.enqueueFormation("formationHint", formation([proposal(text, { action: "supersede", targetItemId: "existing-rule",
    statement: "报告日期用中文年月日", adoption: "integrate" })]));
  const prepared = await h.controller.prepareTurn(input("grounded-correction", text));
  const replay = h.client.requests().find((r) => r.messages.some((m) => m.content.includes("grounded_comparison_replay_v1")));
  assert.ok(replay);
  const grounding = replay.messages.find((m) => m.content.startsWith("GROUNDING_CONTEXT_V1\n"))!;
  assert.deepEqual(JSON.parse(grounding.content.split("\n").slice(1).join("\n")).formationHint.targetItemIds, ["existing-rule"]);
  const formationInput = h.client.requests().find((r) => r.purpose === "role_formation")!.messages
    .find((m) => m.content.startsWith("FORMATION_INPUT_V1\n"))!;
  assert.equal(JSON.parse(formationInput.content.split("\n").slice(1).join("\n")).comparison.expressionType, "change");
  assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.revision, 1);
  const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.revision, 2);
  assert.equal(saved.narrative.items[0]!.statement, "报告日期用中文年月日");
  assert.equal(saved.narrative.probes.length, 0, "a clear replacement does not ask for another confirmation");
});

test("a finished turn replays with identical effects and no new effect history", async (t) => {
  const h = await harness(t); await seedEffectiveRules(h);
  const text = "这项报告日期改成中文年月日，请重写说明。";
  h.client.enqueue(hint("supersede", { targetItemIds: ["existing-rule"] }));
  h.client.enqueue(correctionHint("supersede").comparison);
  h.client.enqueueFormation("formationHint", formation([proposal(text, { action: "supersede", targetItemId: "existing-rule",
    statement: "报告日期用中文年月日", adoption: "integrate" })]));
  const prepared = await h.controller.prepareTurn(input("idempotent-replay", text));
  const first = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(first.operationResult?.status, "applied");
  const saved = await h.store.load("user-1");
  const preparation = saved.sessions[0]!.preparations?.find((entry) =>
    entry.userMessageId === "idempotent-replay");
  assert.ok(preparation?.effectHistory?.length);
  assert.ok(preparation.effectHistory.every((entry) => entry.objectId !== undefined &&
    entry.afterHash !== entry.beforeHash));
  assert.ok(preparation.effectHistory.some((entry) =>
    entry.objectKind === "item" && entry.objectId === "existing-rule" &&
    entry.attribution.effectKey !== JSON.stringify(["commit_projection", "default", "item", "existing-rule"])));
  const appliedRequest = first.operationResult!.outcomes!.find((entry) => entry.purpose === "request" && entry.status === "applied" &&
    entry.effectKeys.some((effectKey) => preparation.effectHistory!.some((history) => history.attribution.entryId === entry.entryId &&
      history.attribution.effectKey === effectKey)));
  assert.ok(appliedRequest, "the committed example has an applied request with an indexed effect");
  assert.ok(preparation.effectHistory.some((entry) => entry.attribution.entryId === appliedRequest.entryId &&
    appliedRequest.effectKeys.includes(entry.attribution.effectKey)), "the applied request must reverse-resolve to its durable owner history");
  assert.equal(saved.narrative.items[0]!.revision, 2, "the request receipt is backed by the resulting persisted object");
  const before = JSON.stringify(preparation.effectHistory);
  const replay = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(replay.operationResult?.status, first.operationResult.status);
  assert.deepEqual(replay.effectHistory, first.effectHistory);
  const after = await h.store.load("user-1");
  assert.equal(JSON.stringify(after.sessions[0]!.preparations?.find((entry) =>
    entry.userMessageId === "idempotent-replay")?.effectHistory), before,
    "a replayed finish neither rewrites history nor re-applies effects");
  assert.equal(after.narrative.items[0]!.revision, 2, "a replay does not bump the target revision again");
});

test("two clear formation operations share one formation call and keep separate owners", async (t) => {
  const h = await harness(t);
  const request = input("multi-formation", "报告日期用中文年月日；报告先写结论，再写验证范围。");
  const identity = `${request.userObservation.id}\0${request.context.turnId}`;
  const dateOwner = operationOutcome(identity, "operations[0]", { kind: "role", action: "form" }).entryId;
  const structureOwner = operationOutcome(identity, "operations[1]", { kind: "role", action: "form" }).entryId;
  h.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 6,
    task: { relation: "continue", confidence: 1 },
    operations: [
      { kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0], reason: "日期要求", confidence: 1 } },
      { kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0], reason: "结构要求", confidence: 1 } },
    ],
  });
  h.client.enqueue(formation([
    proposal(request.userObservation.content, {
      requestEntryId: dateOwner,
      statement: "报告日期用中文年月日",
      facet: "task_domain",
    }),
    proposal(request.userObservation.content, {
      requestEntryId: structureOwner,
      statement: "报告先写结论，再写验证范围",
      facet: "task_domain",
    }),
  ]));

  const prepared = await h.controller.prepareTurn(request);
  const outcomes = prepared.decision.operationOutcomes!;
  assert.equal(h.client.requests().filter((entry) => entry.purpose === "role_formation").length, 1);
  assert.deepEqual(
    outcomes.filter((entry) => entry.originPaths.some((path) => path.startsWith("operations["))).map((entry) => entry.status),
    ["prepared", "prepared"],
  );
  assert.deepEqual(
    outcomes.filter((entry) => entry.originPaths.some((path) => path.startsWith("roleProposals["))).map((entry) => entry.parentEntryId),
    [dateOwner, structureOwner],
  );

  const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.fulfillment, "full");
  const saved = await h.store.load("user-1");
  assert.deepEqual(saved.narrative.items.map((item) => item.statement).sort(), [
    "报告先写结论，再写验证范围",
    "报告日期用中文年月日",
  ]);
});

test("an ambiguous formation does not block an independent clear lifecycle operation", async (t) => {
  const h = await harness(t, "narrative");
  await seedEffectiveRules(h);
  const request = input("mixed-question-operation", "忘记旧日期规则；新的日期表达方式我还需要确认。");
  const identity = `${request.userObservation.id}\0${request.context.turnId}`;
  const formationOwner = operationOutcome(identity, "operations[0]", { kind: "role", action: "form" }).entryId;
  h.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 6,
    task: { relation: "continue", confidence: 1 },
    operations: [
      { kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0], reason: "日期表达待确认", confidence: 1 } },
      { kind: "lifecycle", proposal: {
        action: "delete", itemId: "existing-rule", revision: 1,
        sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1,
      } },
    ],
  });
  h.client.enqueue(formation([], [{
    kind: "content", requestEntryId: formationOwner,
    question: "新的日期表达方式具体是什么？",
  }]));

  const prepared = await h.controller.prepareTurn(request);
  const outcomes = prepared.decision.operationOutcomes!;
  assert.equal(outcomes.find((entry) => entry.kind === "lifecycle")?.status, "prepared");
  assert.equal(outcomes.find((entry) => entry.originPaths.includes("operations[0]"))?.status, "needs_clarification");
  assert.equal(prepared.decision.pendingClarifications?.length, 1);

  await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.find((item) => item.id === "existing-rule")?.status, "deleted");
  assert.equal(saved.narrative.items.find((item) => item.id === "other-rule")?.status, "published");
});

test("a bound compound clarification persists its executable continuation", async (t) => {
  const h = await harness(t, "narrative");
  await seedEffectiveRules(h);
  const request = input("persist-compound-continuation", "忘记旧日期规则；新的日期表达方式我还需要确认。");
  const identity = `${request.userObservation.id}\0${request.context.turnId}`;
  const formationOwner = operationOutcome(identity, "operations[0]", { kind: "role", action: "form" }).entryId;
  h.client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 6,
    task: { relation: "continue", confidence: 1 },
    operations: [
      { kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0], reason: "日期表达待确认", confidence: 1 } },
      { kind: "lifecycle", proposal: {
        action: "delete", itemId: "existing-rule", revision: 1,
        sourceIndexes: [0], evidenceQuotes: [request.userObservation.content], confidence: 1,
      } },
    ],
  });
  h.client.enqueue(formation([], [{
    kind: "content", requestEntryId: formationOwner, question: "新的日期表达方式具体是什么？",
  }]));

  const prepared = await h.controller.prepareTurn(request);
  const question = prepared.decision.clarification?.question;
  assert.ok(question);
  h.client.enqueue({ binding: "bound", entryIds: [formationOwner], reason: "问题属于该形成请求" });
  const callId = "compound-continuation-question";
  const origin = await h.controller.registerHostClarification(prepared, callId, question);
  assert.ok(origin);
  assert.equal((origin.target as { kind?: string }).kind, "operations");

  const answer = input(`opencode-question-${callId}-answer`, "新的日期表达方式用中文年月日，只适用于这项工作。");
  answer.userObservation.metadata = { clarificationOrigin: origin };
  await h.controller.consumeClarification(prepared, answer.userObservation);

  // Reading through the real store also runs document validation. This is the
  // regression that previously failed with clarification.effects.decision.
  const saved = await h.store.load("user-1");
  const binding = saved.sessions[0]!.preparations!.find((entry) => entry.turnId === request.context.turnId)?.clarification;
  assert.equal(binding?.answerId, answer.userObservation.id);
  assert.ok(binding?.effects?.json);
  const continuation = JSON.parse(binding.effects.json) as {
    operationOutcomes?: Array<{ entryId: string }>; stagedPatches?: unknown[]; pendingClarifications?: unknown[];
  };
  assert.ok((continuation.operationOutcomes?.length ?? 0) > 0);
  assert.ok(Array.isArray(continuation.stagedPatches));
  assert.equal(continuation.pendingClarifications?.length, 1);
  const parent = saved.sessions[0]!.preparations!.find((entry) => entry.turnId === request.context.turnId)!;
  assert.deepEqual(binding.transfer, { status: "available", packageHash: binding.effects.hash,
    parentTurnId: parent.turnId, parentInputHash: parent.inputHash,
    entryIds: continuation.operationOutcomes!.map((entry) => entry.entryId).sort() });
});

test("a host question binds an unformed formation request instead of a prepared sibling", async (t) => {
  const h = await harness(t, "narrative");
  await seedEffectiveRules(h);
  const text = "报告日期改成英文年月日；另外新增附件样例约定，但具体信息还没定。";
  const request = input("host-question-unformed", text);
  const identity = `${request.userObservation.id}\0${request.context.turnId}`;
  const dateOwner = operationOutcome(identity, "operations[0]", { kind: "role", action: "form" }).entryId;
  const attachmentOwner = operationOutcome(identity, "operations[1]", { kind: "role", action: "form" }).entryId;
  const understanding = correctionHint("supersede", ["existing-rule"]) as Record<string, unknown>;
  understanding.schemaVersion = 6;
  delete understanding.formationHint;
  understanding.operations = [
    { kind: "formation", hint: {
      needed: true, mode: "supersede", targetItemIds: ["existing-rule"],
      sourceIndexes: [0], reason: "日期修改", confidence: 1,
    } },
    { kind: "formation", hint: {
      needed: true, mode: "new", sourceIndexes: [0], reason: "附件信息未定", confidence: 1,
    } },
  ];
  h.client.enqueue(understanding);
  h.client.enqueue(formation([proposal(text, {
    requestEntryId: dateOwner, action: "supersede", targetItemId: "existing-rule",
    statement: "报告日期用英文年月日",
  })]));

  const prepared = await h.controller.prepareTurn(request);
  const attachment = prepared.decision.operationOutcomes?.find((entry) => entry.originPaths.includes("operations[1]"));
  assert.equal(attachment?.reasonCode, "no_formation_proposal");
  h.client.enqueue({ binding: "bound", entryIds: [attachmentOwner], reason: "仅附件请求待补充" });
  const callId = "host-unformed-question";
  const origin = await h.controller.registerHostClarification(prepared, callId, "附件样例约定还缺哪些信息？");
  assert.ok(origin);
  const target = origin.target as { kind?: string; entries?: Array<{ entryId: string }> };
  assert.equal(target.kind, "operations");
  assert.deepEqual(target.entries?.map((entry) => entry.entryId), [attachmentOwner]);

  const answer = input(`opencode-question-${callId}-answer`, "附件样例定为报告附十行脱敏样例，只适用于这项工作。");
  answer.context = { ...origin.context, turnId: answer.context.turnId };
  answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  const answerOwner = operationOutcome(`${answer.userObservation.id}\0${answer.context.turnId}`,
    "operations[0]", { kind: "role", action: "form" }).entryId;
  await h.controller.consumeClarification(prepared, answer.userObservation);
  const saved = await h.store.load("user-1");
  const binding = saved.sessions[0]!.preparations!.find((entry) => entry.turnId === request.context.turnId)?.clarification;
  assert.ok(binding?.effects?.json);
  const continuation = JSON.parse(binding.effects.json) as {
    operationOutcomes?: Array<{ status: string; originPaths: string[] }>;
    pendingClarifications?: Array<{ entryId?: string }>;
  };
  assert.equal(continuation.pendingClarifications?.[0]?.entryId, attachmentOwner);
  assert.ok(continuation.operationOutcomes?.some((entry) => entry.originPaths.includes("operations[0]") && entry.status === "prepared"));

  await h.controller.finishTurn(prepared, { finishReason: "tool", observations: [answer.userObservation] });
  await h.controller.abortTurn(prepared, "continued by answer");
  const answerText = answer.userObservation.content;
  h.client.enqueue({
    ...noOpUnderstanding(), schemaVersion: 6, task: { relation: "continue", confidence: 1 },
    operations: [{ kind: "formation", continuationId: attachmentOwner, hint: {
      needed: true, mode: "new", sourceIndexes: [0], reason: "附件信息已补齐", confidence: 1,
    } }],
    clarificationResolutions: [{ entryId: attachmentOwner, outcome: "resolved", operationPaths: ["operations[0]"],
      evidenceQuotes: [answerText] }],
  });
  h.client.enqueue({ status: "not_relevant", reason: "The attachment is independent of the saved date rule",
    confidence: 1, relatedRefIds: [], witnesses: [] });
  h.client.enqueue(formation([proposal(answerText, {
    requestEntryId: answerOwner, statement: "报告附十行脱敏样例",
  })]));
  const restarted = h.restart();
  const answerPrepared = await restarted.controller.prepareTurn(answer);
  assert.equal(answerPrepared.decision.memoryOperationResult?.status, "prepared", JSON.stringify(answerPrepared.decision.warnings));
  const result = await restarted.controller.finishTurn(answerPrepared, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.status, "applied");
  const final = await h.store.load("user-1");
  assert.equal(final.narrative.items.find((item) => item.id === "existing-rule")?.revision, 2);
  assert.match(final.narrative.items.find((item) => item.id === "existing-rule")?.statement ?? "", /英文年月日/u);
  assert.ok(final.narrative.items.some((item) => item.statement === "报告附十行脱敏样例" && item.status === "published"));
  const parent = final.sessions[0]!.preparations!.find((entry) => entry.turnId === request.context.turnId)!;
  const child = final.sessions[0]!.preparations!.find((entry) => entry.userMessageId === answer.userObservation.id)!;
  assert.equal(parent.clarification!.transfer!.status, "applied");
  assert.equal(parent.clarification!.effects, undefined);
  assert.equal(parent.clarification!.transfer!.packageHash, binding.effects.hash);
  assert.deepEqual(parent.clarification!.transfer!.claimedBy, {
    userMessageId: child.userMessageId, spaceId: child.spaceId, turnId: child.turnId,
    inputHash: child.inputHash, continuationHash: parent.clarification!.transfer!.claimedBy!.continuationHash,
  });
  assert.ok(parent.clarification!.transfer!.claimedBy!.continuationHash);
  assert.equal(child.continuation, undefined);
  assert.ok(child.effectHistory!.some((entry) => entry.objectKind === "item"));
});

test("a retained-rule conflict cannot report formation success just because its Task committed", async (t) => {
  const h = await harness(t, "narrative"); await seedEffectiveRules(h);
  const text = "开始整理验收报告，原约定不变，但这一份就用中文日期。";
  h.client.enqueue({ ...hint(), task: { relation: "new", title: "验收报告", confidence: 1 },
    profileRead: { status: "resolved", candidateItemIds: ["existing-rule"], selectedItemIds: ["existing-rule"],
      reason: "The requested action conflicts with a retained rule", confidence: 1 },
    comparison: { status: "resolved_ooc", reason: "The old rule is retained without an authorized exception",
      confidence: 1, relatedRefIds: ["existing-rule"], witnesses: [{ relation: "contradicts", dimension: "constraint",
        leftRefIds: ["existing-rule"], rightRefIds: [], explanation: "Different date format", confidence: 1 }],
      expressionType: "command", temporalRelation: "same_state", requestedScope: "entity", exemption: "none" } });
  h.client.enqueueFormation("formationHint", formation([proposal(text, { statement: "报告日期用中文", comparisonRefIds: ["existing-rule"] })]));
  const prepared = await h.controller.prepareTurn(input("blocked-formation-task", text));
  const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(h.client.requests().length, 2, "formation classifies each proposition before its own comparison guard");
  assert.equal(result.operationResult?.fulfillment, "partial");
  assert.ok(result.operationResult?.outcomes?.some((o) => o.originPaths.includes("roleProposals[0]") &&
    o.status === "denied" && o.reasonCode === "formation_comparison_blocked"));
  assert.equal(result.operationResult?.reasonCode, "evidence_rejected");
  assert.ok(!result.operationResult?.trace?.some((step) => step.code === "formation_committed"));
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.tasks.length, 1);
  assert.equal(saved.narrative.items[0]!.revision, 1);
  assert.equal(saved.narrative.items.length, 2);
});

for (const adoption of ["integrate", "hold"] as const) {
  test(`one rule has one authority even when initial understanding repeats it as a decision (${adoption})`, async (t) => {
    const h = await harness(t, "narrative");
    const text = "这项验收报告先写结论，再写验证范围。";
    h.client.enqueue({ ...hint(adoption === "hold" ? "candidate" : "new"),
      task: { relation: "new", title: "验收报告", confidence: 1 },
      events: [{ relation: "create", kind: "decision", decisionUse: "current", summary: text, sourceIndexes: [0], confidence: 1 },
        { relation: "create", kind: "fact", summary: "样例导出正常", sourceIndexes: [0], confidence: 1 },
        { relation: "create", kind: "decision", decisionUse: "current", summary: "本次验收会议安排在周二", sourceIndexes: [0], confidence: 1 }] });
    h.client.enqueueFormation("formationHint", formation([proposal(text, { eventIndexes: [0], statement: text, facet: "task_domain", scope: "task",
      adoption, ...(adoption === "hold" ? { holdReason: "会上决定" } : {}) })]));
    const prepared = await h.controller.prepareTurn(input(`owned-rule-${adoption}`, text));
    const receipt = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    assert.equal(receipt.operationResult?.fulfillment, "full");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, 1);
    assert.equal(saved.narrative.items[0]!.status, adoption === "hold" ? "candidate" : "published");
    assert.deepEqual(saved.narrative.events.filter((e) => e.kind === "decision").map((e) => e.summary), ["本次验收会议安排在周二"],
      "an independent temporary decision retains its own authority");
    assert.equal(saved.narrative.events.filter((e) => e.kind === "fact").length, 1, "independent progress is preserved");
    const alias = receipt.operationResult!.outcomes!.find((o) => o.originPaths.includes("events[0]"))!;
    const owner = receipt.operationResult!.outcomes!.find((o) => o.entryId === alias.parentEntryId)!;
    assert.equal(alias.reasonCode, "represented_by_role");
    assert.equal(owner.status, "applied");
    assert.deepEqual(alias.effectKeys, []);
    assert.deepEqual(alias.refs, owner.refs);
  });
}

for (const failure of ["evidence", "clarification", "host"] as const) {
  test(`a rejected or interrupted role cannot fall back to a competing decision Event (${failure})`, async (t) => {
    const h = await harness(t, "narrative");
    const text = "这项验收报告先写结论，再写验证范围。";
    h.client.enqueue({ ...hint(), task: { relation: "new", title: "验收报告", confidence: 1 },
      events: [{ relation: "create", kind: "decision", decisionUse: "current", summary: text, sourceIndexes: [0], confidence: 1 }] });
    h.client.enqueueFormation("formationHint", formation(failure === "clarification" ? [] : [proposal(failure === "evidence" ? "不存在的证据" : text, {
      eventIndexes: [0], statement: text, facet: "task_domain", scope: "task", adoption: "integrate",
    })], failure === "clarification" ? [{ kind: "scope", question: "适用哪些报告？", eventIndexes: [0] }] : []));
    const prepared = await h.controller.prepareTurn(input(`owner-${failure}`, text));
    const alias = prepared.decision.operationOutcomes!.find((o) => o.originPaths.includes("events[0]"))!;
    const owner = prepared.decision.operationOutcomes!.find((o) => o.entryId === alias.parentEntryId)!;
    if (failure !== "host") {
      assert.equal(alias.status, owner.status);
      assert.ok(!["prepared", "applied", "unchanged", "not_required"].includes(owner.status));
    }
    const result = await h.controller.finishTurn(prepared, { finishReason: failure === "host" ? "error" : "complete", observations: [] });
    if (failure !== "host") {
      assert.notEqual(result.operationResult?.reasonCode, "formation_persisted");
      assert.ok(!result.operationResult?.trace?.some((step) => step.code === "formation_committed"),
        "committing a supporting Task cannot report that a blocked rule formed");
    }
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, 0);
    assert.equal(saved.narrative.events.filter((e) => e.kind === "decision").length, 0);
  });
}

for (const finish of ["complete", "error", "blocked"] as const) {
  test(`compound decision is represented by its atomic rules (${finish})`, async (t) => {
    const h = await harness(t, "narrative");
    const text = "报告先写结论，日期统一用中文年月日。";
    h.client.enqueue({ ...hint(), task: { relation: "new", title: "验收报告", confidence: 1 },
      events: [{ relation: "create", kind: "decision", decisionUse: "current", summary: text, sourceIndexes: [0], confidence: 1 }] });
    h.client.enqueueFormation("formationHint", formation(finish === "blocked" ? [] : [
      proposal(text, { eventIndexes: [0], statement: "报告先写结论", facet: "task_domain", scope: "task" }),
      proposal(text, { eventIndexes: [0], statement: "报告日期用中文年月日", facet: "task_domain", scope: "task" }),
    ], finish === "blocked" ? [{ kind: "scope", question: "具体适用于哪种报告？", eventIndexes: [0] }] : []));
    const prepared = await h.controller.prepareTurn(input(`compound-${finish}`, text));
    const alias = prepared.decision.operationOutcomes!.find((o) => o.originPaths.includes("events[0]"))!;
    if (finish === "blocked") assert.ok(alias.parentEntryId);
    else { assert.equal(alias.dependsOn!.length, 2); assert.equal(alias.parentEntryId, undefined); }
    const result = await h.controller.finishTurn(prepared, { finishReason: finish === "error" ? "error" : "complete", observations: [] });
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, finish === "complete" ? 2 : 0);
    assert.equal(saved.narrative.events.filter((e) => e.kind === "decision").length, 0);
    if (finish === "complete") {
      assert.equal(result.operationResult?.fulfillment, "full");
      assert.equal(result.operationResult!.outcomes!.find((o) => o.entryId === alias.entryId)!.refs.length, 2);
    }
  });
}

for (const finish of ["complete", "error", "stale"] as const) {
  test(`exact adoption from formation uses the existing candidate decision (${finish})`, async (t) => {
    const h = await harness(t); await seedDrafts(h);
    await h.engine.update("user-1", (document) => {
      document.narrative.items[0]!.statement = "验收报告附20行脱敏样例";
      document.narrative.items[0]!.adoptionHold = { reason: "会上再定", sourceIds: ["old-raw"] };
    });
    const text = "会上决定了，采用报告附20行脱敏样例的方案。";
    h.client.enqueue(hint("new", { targetItemIds: ["existing-rule"] }));
    h.client.enqueueFormation("formationHint", formation([proposal(text, { adoption: "integrate", statement: "验收报告附20行脱敏样例",
      draftSource: { itemId: "existing-rule", revision: 1, disposition: "retain" } })]));
    const prepared = await h.controller.prepareTurn(input(`normalize-adoption-${finish}`, text));
    assert.ok(prepared.decision.operationOutcomes!.some((o) => o.action === "confirm" && o.status === "prepared"));
    assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "candidate");
    if (finish === "stale") await h.engine.update("user-1", (document) => {
      document.narrative.items[0]!.revision = 2;
      document.narrative.items[0]!.statement = "验收报告附30行脱敏样例";
    });
    const result = await h.controller.finishTurn(prepared, { finishReason: finish === "error" ? "error" : "complete", observations: [] });
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, 2);
    assert.equal(saved.narrative.items[0]!.status, finish === "complete" ? "published" : "candidate");
    assert.equal(saved.narrative.candidateDecisions?.length ?? 0, finish === "complete" ? 1 : 0);
    if (finish === "complete") {
      assert.equal(result.operationResult?.fulfillment, "full");
      assert.equal(saved.narrative.candidateDecisions![0]!.action, "confirm");
      assert.equal(saved.narrative.candidateDecisions![0]!.after.id, "existing-rule");
    }
  });
}

test("draft refinement cannot be promoted to published-rule correction by comparison", async (t) => {
  const h = await harness(t); await seedDrafts(h);
  const text = "会后改用邮件跟进，邮件列清负责人和截止日期，短会方案不用了。";
  h.client.enqueue({ ...correctionHint("supersede"), formationHint: hint("new", { targetItemIds: ["existing-rule"] }).formationHint });
  h.client.enqueueFormation("formationHint", formation([proposal(text, { statement: "会后发邮件跟进，列清负责人和截止日期",
    draftSource: { itemId: "existing-rule", revision: 1, disposition: "reject" } })]));
  const prepared = await h.controller.prepareTurn(input("draft-comparison-route", text));
  const request = h.client.requests().find((r) => r.purpose === "role_formation")!;
  const formationInput = JSON.parse(request.messages.find((m) => m.content.startsWith("FORMATION_INPUT_V1\n"))!.content.split("\n").slice(1).join("\n"));
  assert.equal(formationInput.requests[0].formationMode, "new");
  const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.fulfillment, "full");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.find((r) => r.id === "existing-rule")!.status, "revoked");
  assert.equal(saved.narrative.items.filter((r) => r.status === "published").length, 1);
});

for (const defect of ["out_of_range", "fact"] as const) {
  test(`formation cannot claim an unavailable or independent Event (${defect})`, async (t) => {
    const h = await harness(t, "narrative");
    h.client.enqueue({ ...hint(), task: { relation: "new", title: "验收报告", confidence: 1 },
      events: [{ relation: "create", kind: "fact", summary: "样例导出正常", sourceIndexes: [0], confidence: 1 }] });
    h.client.enqueueFormation("formationHint", formation([proposal(rule, { eventIndexes: [defect === "fact" ? 0 : 9] })]));
    await assert.rejects(h.controller.prepareTurn(input(`invalid-owner-${defect}`)));
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, 0);
    assert.equal(saved.narrative.events.length, 0);
  });
}

for (const finishReason of ["complete", "error"] as const) {
  test(`one natural request corrects, adds and holds through the shared commit (${finishReason})`, async (t) => {
    const h = await harness(t); await seedEffectiveRules(h);
    const text = "日期改成中文年月日。另外，报告先写结论。附完整样例的想法先保留，暂不采用。";
    h.client.enqueue(correctionHint("supersede"));
    h.client.enqueueFormation("formationHint", formation([
      proposal(text, { action: "supersede", targetItemId: "existing-rule", statement: "报告日期用中文年月日", adoption: "integrate" }),
      proposal(text, { statement: "报告先写结论", adoption: "integrate" }),
      proposal(text, { statement: "报告附完整样例", adoption: "hold", holdReason: "暂不采用" }),
    ]));
    const prepared = await h.controller.prepareTurn(input(`mixed-${finishReason}`, text));
    assert.equal(prepared.decision.memoryOperationResult?.items?.length, 3);
    assert.equal(prepared.decision.candidateFormation?.patches, undefined);
    assert.equal(prepared.decision.pendingCandidate, undefined);
    assert.equal(prepared.view.narrative.find((item) => item.id === "existing-rule")?.statement, "报告日期用中文年月日");
    assert.deepEqual((await h.store.load("user-1")).narrative.items[0], savedRule());
    await h.controller.finishTurn(prepared, { finishReason, observations: [] });
    const saved = await h.store.load("user-1");
    if (finishReason === "complete") {
      assert.equal(saved.narrative.items.length, 4);
      assert.equal(saved.narrative.items[0]!.revision, 2);
      assert.equal(saved.narrative.items.find((item) => item.statement === "报告先写结论")?.status, "published");
      assert.equal(saved.narrative.items.find((item) => item.statement === "报告附完整样例")?.status, "candidate");
      assert.equal(saved.narrative.transitions.length, 1);
    } else assert.equal(saved.narrative.items.length, 2);
  });
}

test("contradictory operations withdraw their correction group and retain independent additions", async (t) => {
  const h = await harness(t); await seedEffectiveRules(h);
  h.client.enqueue(correctionHint("supersede"));
  h.client.enqueueFormation("formationHint", formation([
    proposal(rule, { action: "supersede", targetItemId: "existing-rule", statement: "中文日期" }),
    proposal(rule, { action: "revoke", targetItemId: "existing-rule", statement: savedRule().statement }),
    proposal(rule, { statement: "独立新增规则" }),
  ]));
  const prepared = await h.controller.prepareTurn(input("conflicting-operations"));
  assert.equal(prepared.decision.memoryOperationResult?.status, "needs_clarification");
  assert.match(JSON.stringify(prepared.decision.warnings), /Multiple operations/u);
  const receipt = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const saved = await h.store.load("user-1");
  assert.deepEqual(saved.narrative.items[0], savedRule());
  assert.equal(saved.narrative.items.find((item) => item.statement === "独立新增规则")?.status, "published");
  assert.equal(receipt.operationResult?.fulfillment, "partial");
  assert.ok(receipt.operationResult?.outcomes?.some((entry) => entry.status === "needs_clarification"));
});

test("unresolved selected correction cannot masquerade as new while an independent fact commits", async (t) => {
  const h = await harness(t, "narrative"); await seedEffectiveRules(h);
  const text = "报告日期改成中文年月日。另外，1000 行样例导出正常。";
  h.client.enqueue({ ...correctionHint("supersede"), task: { relation: "new", title: "验收报告", confidence: 1 },
    events: [{ relation: "create", kind: "fact",
    summary: "1000 行样例导出正常", sourceIndexes: [0], confidence: 1 }] });
  h.client.enqueueFormation("formationHint", formation([proposal(text, { statement: "报告日期用中文年月日", comparisonRefIds: ["existing-rule"] })]));
  const prepared = await h.controller.prepareTurn(input("unresolved-with-independent-fact", text));
  const receipt = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const saved = await h.store.load("user-1");
  assert.deepEqual(saved.narrative.items[0], savedRule());
  assert.equal(saved.narrative.items.length, 2, "no duplicate replacement rule is published");
  assert.equal(saved.narrative.events.filter((event) => event.kind === "fact" &&
    event.summary === "1000 行样例导出正常").length, 1);
  assert.equal(receipt.operationResult?.fulfillment, "partial");
  assert.ok(receipt.operationResult?.outcomes?.some((entry) => entry.reasonCode === "selected_correction_unresolved"));
});

for (const secondTarget of ["other-rule", "not-disclosed"] as const) {
  test(`multiple corrections resolve every target before committing (${secondTarget})`, async (t) => {
    const h = await harness(t); await seedEffectiveRules(h);
    h.client.enqueue(correctionHint("supersede", ["existing-rule", "other-rule"]));
    h.client.enqueueFormation("formationHint", formation([
      proposal(rule, { action: "supersede", targetItemId: "existing-rule", statement: "中文日期" }),
      proposal(rule, { action: "supersede", targetItemId: secondTarget, statement: "报告注明验证范围和样本数" }),
      proposal(rule, { statement: "报告先写结论" }),
    ]));
    const prepared = await h.controller.prepareTurn(input(`multiple-${secondTarget}`));
    const receipt = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    const saved = await h.store.load("user-1");
    if (secondTarget === "other-rule") {
      assert.equal(saved.narrative.items[0]!.revision, 2);
      assert.equal(saved.narrative.items[1]!.revision, 2);
      assert.equal(saved.narrative.items.length, 3);
    } else {
      assert.equal(prepared.decision.memoryOperationResult?.status, "needs_clarification");
      assert.ok(receipt.operationResult?.outcomes?.some((entry) => entry.reasonCode === "selected_correction_unresolved"));
      assert.equal(saved.narrative.items[0]!.revision, 2, "an independent resolved correction still commits");
      assert.equal(saved.narrative.items[1]!.revision, 1);
      assert.equal(saved.narrative.items.length, 3);
      assert.equal(saved.narrative.items.find((item) => item.statement === "报告先写结论")?.status, "published");
      assert.equal(receipt.operationResult?.fulfillment, "partial");
    }
  });
}

for (const entrance of ["module", "host"] as const) {
  test(`${entrance} question carries the original correction baseline across evidence-only changes`, async (t) => {
    const h = await harness(t); await seedEffectiveRules(h);
    h.client.enqueue(correctionHint("supersede"));
    h.client.enqueueFormation("formationHint", formation([], entrance === "module" ? [{ kind: "content", question: "日期怎么改？" }] : []));
    const original = await h.controller.prepareTurn(input(`unified-question-${entrance}`));
    if (entrance === "host") h.client.enqueue({ binding: "bound", entryIds: [original.decision.operationOutcomes!.find((entry) => entry.originPaths.includes("formationHint"))!.entryId], reason: "补充原修改请求" });
    const origin = await (entrance === "host" ? h.controller.registerHostClarification(original, `question-${entrance}`, "日期怎么改？") :
      h.controller.registerClarification(original, `question-${entrance}`, "日期怎么改？"));
    assert.ok(origin);
    const target = pendingTarget(origin) as { mode: string; targetRefs: Array<{ itemId: string; revision: number; behaviorHash?: string }> };
    assert.equal(target.mode, "supersede");
    assert.deepEqual(target.targetRefs.map(({ itemId, revision }) => ({ itemId, revision })), [{ itemId: "existing-rule", revision: 1 }]);
    assert.ok(target.targetRefs[0]?.behaviorHash);
    const answer = input(`opencode-question-question-${entrance}-answer`, "后续报告都用中文年月日。");
    answer.context = { ...original.context, turnId: answer.context.turnId }; answer.userObservation.context = answer.context;
    answer.userObservation.metadata = { clarificationOrigin: origin };
    await h.controller.consumeClarification(original, answer.userObservation);
    await h.controller.abortTurn(original, "continued by answer");
    await h.engine.update("user-1", (doc) => {
      doc.units.push(makeUnit({ id: "extra-evidence", level: "raw" }));
      doc.narrative.items[0]!.sourceIds.push("extra-evidence");
      doc.narrative.items[0]!.confidence = 0.99;
    });
    h.client.enqueue({ ...correctionHint("supersede", ["existing-rule"]),
      clarificationResolutions: answerMap(origin, "formation", answer.userObservation.content, "resolved", ["formationHint"]) });
    h.client.enqueueFormation("formationHint", formation([proposal(answer.userObservation.content, {
      action: "supersede", targetItemId: "existing-rule", statement: "报告日期用中文年月日",
    })]));
    const restarted = h.restart(); const prepared = await restarted.controller.prepareTurn(answer);
    assert.equal(prepared.decision.memoryOperationResult?.status, "prepared", JSON.stringify(prepared.decision.warnings));
    assert.equal((await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] })).operationResult?.status, "applied");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items[0]!.revision, 2);
    assert.ok(saved.narrative.items[0]!.sourceIds.includes("extra-evidence"));
    assert.equal(saved.narrative.transitions.length, 1);
  });
}

for (const adoption of ["unchanged", "unchanged_via_formation", "refined"] as const) {
  test(`held replacement ${adoption} adoption changes the original rule and retires its draft atomically`, async (t) => {
    const h = await harness(t); await seedEffectiveRules(h);
    const text = "日期改成中文的想法先保留，暂不采用。";
    h.client.enqueue(correctionHint("candidate", ["existing-rule"]));
    h.client.enqueueFormation("formationHint", formation([proposal(text, { action: "supersede", targetItemId: "existing-rule",
      statement: "报告日期用中文年月日", adoption: "hold", holdReason: "暂不采用" })]));
    const held = await h.controller.prepareTurn(input(`hold-${adoption}`, text));
    await h.controller.finishTurn(held, { finishReason: "complete", observations: [] });
    const draft = (await h.store.load("user-1")).narrative.items.find((item) => item.status === "candidate")!;
    assert.equal(draft.replacement?.target.itemId, "existing-rule");
    const answer = input(`adopt-${adoption}`, adoption !== "refined" ? "采用刚才的中文日期草稿。" : "采用中文日期，但日期后面增加星期。");
    if (adoption === "unchanged") h.client.enqueue({ ...noOpUnderstanding(), candidateDecision: {
      action: "confirm", targets: [{ itemId: draft.id, revision: draft.revision }], targetReference: draft.id,
      sourceIndexes: [0], evidenceQuotes: [answer.userObservation.content], confidence: 1,
    } });
    else if (adoption === "unchanged_via_formation") {
      h.client.enqueue({ ...correctionHint("supersede", [draft.id]),
        formationHint: hint("new", { targetItemIds: [draft.id] }).formationHint });
      h.client.enqueueFormation("formationHint", formation([proposal(answer.userObservation.content, { statement: draft.statement,
        draftSource: { itemId: draft.id, revision: draft.revision, disposition: "retain" }, adoption: "integrate" })]));
    } else {
      const understanding = correctionHint("supersede", [draft.id]);
      understanding.comparison.relatedRefIds = ["existing-rule"];
      h.client.enqueue(understanding);
      h.client.enqueueFormation("formationHint", formation([proposal(answer.userObservation.content, { statement: "报告日期用中文年月日并增加星期",
        draftSource: { itemId: draft.id, revision: draft.revision, disposition: "reject" }, adoption: "integrate" })]));
    }
    const restarted = h.restart();
    const next = await restarted.controller.prepareTurn(answer);
    assert.equal(next.decision.memoryOperationResult?.status, "prepared", JSON.stringify({
      outcomes: next.decision.operationOutcomes,
      warnings: next.decision.warnings,
      diagnostics: next.decision.diagnostics,
      result: next.decision.memoryOperationResult,
    }));
    assert.equal((await restarted.controller.finishTurn(next, { finishReason: "complete", observations: [] })).operationResult?.status, "applied");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.find((item) => item.id === draft.id)?.status, "revoked");
    assert.equal(saved.narrative.items.find((item) => item.id === "existing-rule")?.revision, 2);
    assert.equal(saved.narrative.items.length, 3, "the original identity owns the new meaning");
    assert.equal(saved.narrative.transitions.length, 1);
    assert.equal(saved.narrative.candidateDecisions?.length, 1);
  });
}
const rule = "以后验收报告先写结论，再说明验证范围；现在不需要生成报告。";
function correctionHint(mode: "supersede" | "reframe" | "revoke" | "candidate", targets = ["existing-rule"], extra = {}) {
  return { ...hint(mode, { targetItemIds: targets, ...extra }), comparison: {
    status: "resolved_compatible", reason: "The user makes a later lasting decision", confidence: 1,
    relatedRefIds: targets, witnesses: [], expressionType: "change", temporalRelation: "later_state",
    requestedScope: "entity", exemption: "none",
  } };
}
function hint(mode = "new", extra = {}) {
  return { ...noOpUnderstanding(), schemaVersion: 4, formationHint: {
    needed: true, mode, userRequested: true, sourceIndexes: [0], reason: "Report rule", confidence: 1, ...extra,
  } };
}
function proposal(text = rule, extra = {}) {
  return { action: "new", statement: "验收报告先写结论", facet: "long_term_preference", scope: "entity",
    authority: "explicit", basis: "explicit_statement", roleReason: "Ordinary reporting preference", exclusions: [],
    sourceIndexes: [0], evidenceQuotes: [text], confidence: 1, ...extra };
}
function formation(proposals: unknown[], blockingClarifications: unknown[] = []) {
  return { schemaVersion: 2, depth: "direct", proposals, ambiguities: [], blockingClarifications };
}
function sameRuleHint(itemId: string, mode = "new") {
  return { ...hint(mode), comparison: {
    status: "resolved_compatible", reason: "The user reiterates the same report rule", confidence: 1,
    relatedRefIds: [itemId], witnesses: [], expressionType: "assertion", temporalRelation: "same_state",
    requestedScope: "entity", exemption: "none",
  } };
}
function savedRule(status: "candidate" | "published" = "published"): NarrativeItem {
  return { id: "existing-rule", revision: 1, statement: "Report dates use YYYY-MM-DD", facet: "long_term_preference",
    status, authority: "explicit", confidence: 1, scope: "entity", sourceIds: ["old-raw"], supportingTaskIds: [],
    exclusions: [], evidenceStatus: "aligned", createdAt: now, updatedAt: now };
}
function input(id: string, content = rule) {
  const context = makeContext({ turnId: id });
  return { context, userObservation: makeObservation({ id, content, context }),
    transcript: { messages: [{ messageId: id, role: "user" as const, text: content, sourceIds: [id] }], visibleSourceIds: [id] } };
}
async function harness(t: test.TestContext, mode: "profile" | "narrative" = "profile") {
  const root = await mkdtemp(path.join(tmpdir(), "automatic-integration-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const store = new JsonFileStore(root, { defaultMode: mode });
  let clock = now;
  const restart = () => {
    const engine = new MemoryEngine(store, { now: () => clock });
    const protocol = createLlmMemoryProtocol({ client, policies });
    const controller = new PromptFlowController({ engine, protocol, composer: new PromptComposer(), now: () => clock });
    return { engine, controller, protocol };
  };
  return { client, store, restart, advance: (time: number) => { clock = time; }, ...restart() };
}

async function seedDrafts(h: Awaited<ReturnType<typeof harness>>) {
  await h.engine.open(makeContext());
  await h.engine.update("user-1", (document) => {
    document.units.push(makeUnit({ id: "old-raw", level: "raw" }));
    document.narrative.items.push({ ...savedRule("candidate"), statement: "会后发邮件，或第二天开短会，两种方案暂不采用" },
      { ...savedRule("candidate"), id: "unselected", statement: "报告附样例，先不采用" });
  });
}

async function seedEffectiveRules(h: Awaited<ReturnType<typeof harness>>) {
  await h.engine.open(makeContext());
  await h.engine.update("user-1", (document) => {
    document.units.push(makeUnit({ id: "old-raw", level: "raw" }));
    document.narrative.items.push(savedRule(), { ...savedRule(), id: "other-rule", statement: "Reports include the validation scope" });
  });
}

for (const mode of ["supersede", "reframe", "revoke"] as const) {
  for (const failure of ["none", "host_error", "cancelled", "understanding", "formation", "persistence", "lost_ack"] as const) {
    test(`C-C ${mode}: natural resend follows actual state (${failure})`, async (t) => {
      const h = await harness(t, "narrative"); await seedEffectiveRules(h);
      const text = mode === "revoke" ? "撤掉统一日期格式的要求，其他要求照旧。" :
        mode === "reframe" ? "日期格式是为了避免误读的约束，不是我的个人偏好。" : "日期以后改成中文年月日。";
      const finalStatement = mode === "supersede" ? "报告日期用中文年月日" : savedRule().statement;
      const queue = () => {
        const understanding = correctionHint(mode);
        // A withdrawn target is operation history, not an active comparison operand.
        if (mode === "revoke") understanding.comparison.relatedRefIds = [];
        h.client.enqueue(understanding);
        if (failure === "formation" && h.client.requests().length === 0) h.client.enqueueError(new Error("connection reset"));
        else h.client.enqueueFormation("formationHint", formation([proposal(text, { action: mode, targetItemId: "existing-rule",
          statement: finalStatement, ...(mode === "reframe" ? { facet: "negative_constraint" } : {}) })]));
      };
      if (failure === "understanding") h.client.enqueueError(new Error("connection reset"));
      else queue();
      let attemptedPersistenceFailure = false; let lostAck = false;
      const apply = h.engine.applyPatches.bind(h.engine);
      t.mock.method(h.engine, "applyPatches", (doc: MemoryDocument, patches: readonly MemoryPatch[]) => {
        if (failure === "persistence" && !attemptedPersistenceFailure &&
            patches.some((patch) => patch.op === "save_turn" && patch.turn.status === "finished")) {
          attemptedPersistenceFailure = true; throw new Error("storage temporarily unavailable");
        }
        return apply(doc, patches);
      });
      const save = h.store.save.bind(h.store);
      t.mock.method(h.store, "save", async (entity: string, doc: MemoryDocument) => {
        await save(entity, doc);
        if (failure === "lost_ack" && !lostAck && doc.sessions.some((session) => session.turns.some((turn) => turn.status === "finished"))) {
          lostAck = true; throw new Error("response lost after saving");
        }
      });
      if (failure === "understanding" || failure === "formation") await assert.rejects(h.controller.prepareTurn(input(`cc-first-${mode}-${failure}`, text)));
      else {
        const first = await h.controller.prepareTurn(input(`cc-first-${mode}-${failure}`, text));
        const receipt = await h.controller.finishTurn(first, { finishReason: failure === "host_error" ? "error" :
          failure === "cancelled" ? "aborted" : "complete", observations: [] });
        if (failure === "none" || failure === "lost_ack") assert.equal(receipt.operationResult?.status, "applied");
        if (failure === "persistence") assert.equal(receipt.operationResult?.status, "failed");
      }
      const committed = failure === "none" || failure === "lost_ack";
      const before = await h.store.load("user-1");
      assert.equal(before.narrative.items[0]!.revision, committed ? 2 : 1);
      assert.equal(before.narrative.transitions.length, committed ? 1 : 0);
      queue();
      const restarted = h.restart();
      const next = await restarted.controller.prepareTurn(input(`cc-resend-${mode}-${failure}`, text));
      assert.equal(next.decision.memoryOperationResult?.status, committed && mode === "revoke" ? "unchanged" : "prepared", JSON.stringify(next.decision.warnings));
      const receipt = await restarted.controller.finishTurn(next, { finishReason: "complete", observations: [] });
      assert.equal(receipt.operationResult?.status, committed && mode === "revoke" ? "unchanged" : "applied", "new evidence writes once; an already withdrawn target only verifies its baseline");
      const saved = await h.store.load("user-1");
      assert.equal(saved.narrative.items.length, 2);
      assert.equal(saved.narrative.items[0]!.revision, 2);
      assert.equal(saved.narrative.items[0]!.statement, finalStatement);
      assert.equal(saved.narrative.items[0]!.status, mode === "revoke" ? "revoked" : "published");
      assert.equal(saved.narrative.transitions.length, 1, "one actual change, not one transition per request");
      assert.ok(saved.units.some((unit) => unit.id === "old-raw"));
      assert.deepEqual(saved.narrative.items[1], { ...savedRule(), id: "other-rule", statement: "Reports include the validation scope" });
      const requests = h.client.requests();
      if (committed && mode === "revoke") {
        const understandingMessage = requests.filter((request) => request.purpose === "signal_understanding").at(-1)!;
        assert.match(JSON.stringify(understandingMessage.messages), /revokedOperationTargets/u);
        assert.equal(buildRoleCatalog(saved, makeContext(), 30).some((item) => item.id === "existing-rule"), false);
        assert.equal(next.view.narrative.some((item) => item.id === "existing-rule"), false);
      }
      const afterRestart = h.restart();
      assert.deepEqual((await afterRestart.controller.finishTurn(next, { finishReason: "complete", observations: [] })).operationResult,
        receipt.operationResult, "same host callback replays the durable receipt");
      assert.equal((await h.store.load("user-1")).narrative.transitions.length, 1);
    });
  }
}

test("a repeated withdrawal still validates its target at commit time", async (t) => {
  const h = await harness(t); await seedEffectiveRules(h);
  await h.engine.update("user-1", (doc) => { doc.narrative.items[0]!.status = "revoked"; doc.narrative.items[0]!.revokedAt = now; });
  const understanding = correctionHint("revoke"); understanding.comparison.relatedRefIds = [];
  h.client.enqueue(understanding); h.client.enqueueFormation("formationHint", formation([proposal(rule, { action: "revoke", targetItemId: "existing-rule", statement: savedRule().statement })]));
  const next = await h.controller.prepareTurn(input("repeat-withdraw"));
  assert.equal(next.decision.memoryOperationResult?.items?.[0]?.change, "unchanged");
  await h.engine.update("user-1", (doc) => { doc.narrative.items[0]!.revision = 3; });
  const receipt = await h.controller.finishTurn(next, { finishReason: "complete", observations: [] });
  assert.equal(receipt.operationResult?.status, "failed");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.revision, 3);
});

for (const mode of ["supersede", "revoke"] as const) {
  for (const host of ["complete", "error", "aborted"] as const) {
    test(`effective rule ${mode} uses the ordinary host-gated pipeline (${host})`, async (t) => {
      const h = await harness(t); await seedEffectiveRules(h);
      const text = mode === "supersede" ? "报告日期以后改用中文年月日，今天只写给同事的说明。" :
        "报告日期格式以后不统一要求了，撤掉原来的格式规则，其他报告要求照旧。";
      h.client.enqueue(correctionHint(mode));
      h.client.enqueueFormation("formationHint", formation([proposal(text, { action: mode, targetItemId: "existing-rule",
        statement: mode === "revoke" ? savedRule().statement : "报告日期用中文年月日" })]));
      const prepared = await h.controller.prepareTurn(input(`correction-${mode}-${host}`, text));
      assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
      assert.deepEqual((await h.store.load("user-1")).narrative.items[0], savedRule(), "prepare never changes effective state");
      const receipt = await h.controller.finishTurn(prepared, { finishReason: host, observations: [] });
      if (host === "complete") assert.equal(receipt.operationResult?.status, "applied", JSON.stringify(receipt.operationResult));
      if (host === "complete") await h.controller.finishTurn(prepared, { finishReason: host, observations: [] });
      const saved = await h.store.load("user-1");
      assert.equal(saved.narrative.items.length, 2);
      assert.deepEqual(saved.narrative.items[1], { ...savedRule(), id: "other-rule", statement: "Reports include the validation scope" });
      if (host !== "complete") assert.deepEqual(saved.narrative.items[0], savedRule());
      else {
        assert.equal(saved.narrative.items[0]!.status, mode === "revoke" ? "revoked" : "published");
        assert.equal(saved.narrative.items[0]!.statement, mode === "revoke" ? savedRule().statement : "报告日期用中文年月日");
        assert.ok(saved.units.some((unit) => unit.id === "old-raw"), "withdrawal never deletes evidence");
      }
    });
  }
}

test("a held correction keeps the effective rule while saving its alternative", async (t) => {
  const h = await harness(t); await seedEffectiveRules(h);
  const text = "我在考虑报告日期改成中文，先保留这个想法，没决定采用，原来的要求继续。";
  h.client.enqueue(correctionHint("candidate", ["existing-rule"], { holdReason: "没决定采用" }));
  h.client.enqueueFormation("formationHint", formation([proposal(text, { action: "supersede", targetItemId: "existing-rule", statement: "报告日期用中文年月日" })]));
  const prepared = await h.controller.prepareTurn(input("hold-correction", text));
  await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const saved = await h.store.load("user-1");
  assert.deepEqual(saved.narrative.items[0], savedRule());
  assert.equal(saved.narrative.items.filter((item) => item.status === "candidate").length, 1);
});

for (const kind of ["discussion", "temporary"] as const) {
  test(`ordinary ${kind} does not change an effective rule`, async (t) => {
    const h = await harness(t); await seedEffectiveRules(h);
    const text = kind === "discussion" ? "中文日期和数字日期哪个更易读？我们先比较，暂不作决定。" :
      "这封说明的日期先用中文，后面的报告仍按原来的格式。";
    h.client.enqueue({ ...noOpUnderstanding(), comparison: {
      status: "resolved_compatible", reason: "No lasting change", confidence: 1,
      relatedRefIds: kind === "temporary" ? ["existing-rule"] : [], witnesses: [],
      expressionType: kind === "temporary" ? "exception" : "hypothesis", temporalRelation: "same_state",
      requestedScope: kind === "temporary" ? "current_invocation" : "entity",
      exemption: kind === "temporary" ? "explicit_exception" : "none",
      ...(kind === "temporary" ? { exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "An explicit exception for this invocation only." } } : {}),
    } });
    const prepared = await h.controller.prepareTurn(input(`no-correction-${kind}`, text));
    await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    assert.deepEqual((await h.store.load("user-1")).narrative.items, [savedRule(),
      { ...savedRule(), id: "other-rule", statement: "Reports include the validation scope" }]);
    assert.equal(h.client.requests().length, 1);
  });
}

for (const defect of ["wrong_action", "wrong_target", "foreign_task"] as const) {
  test(`correction rejects ${defect} without altering any effective object`, async (t) => {
    const h = await harness(t); await seedEffectiveRules(h);
    if (defect === "foreign_task") await h.engine.update("user-1", (document) => {
      document.narrative.tasks.push({ id: "foreign-task", application: "coding", title: "Another report", status: "active",
        narrativeRole: "mainline", summary: "Another report", epochId: "foreign-epoch", sourceIds: ["old-raw"], updatedAt: now });
      Object.assign(document.narrative.items[0]!, { scope: "task", scopeId: "foreign-task", facet: "task_domain" });
    });
    const before = (await h.store.load("user-1")).narrative.items;
    h.client.enqueue(correctionHint("revoke"));
    h.client.enqueueFormation("formationHint", formation([proposal(rule, { action: defect === "wrong_action" ? "supersede" : "revoke",
      targetItemId: defect === "wrong_target" ? "other-rule" : "existing-rule",
      ...(defect === "foreign_task" ? { scope: "task", facet: "task_domain" } : {}) })]));
    const prepared = await h.controller.prepareTurn(input(`unsafe-correction-${defect}`));
    assert.equal(prepared.decision.memoryOperationResult?.status, "needs_clarification");
    await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    assert.deepEqual((await h.store.load("user-1")).narrative.items, before);
  });
}

for (const answerKind of ["resolved", "cancelled", "temporary", "unclear", "changed_version", "wrong_target", "wrong_operation"] as const) {
  test(`correction clarification binds the original target and survives restart (${answerKind})`, async (t) => {
    const h = await harness(t); await seedEffectiveRules(h);
    h.client.enqueue(correctionHint("supersede"));
    h.client.enqueueFormation("formationHint", formation([], [{ kind: "content", question: "报告日期想改成哪种格式？" }]));
    const original = await h.controller.prepareTurn(input(`correction-question-${answerKind}`, "原来的日期格式不太好读，我想换一种。"));
    const origin = await h.controller.registerClarification(original, `correct-${answerKind}`, "报告日期想改成哪种格式？");
    const binding = pendingTarget(origin) as { mode: string; targetRefs: { itemId: string; revision: number }[] };
    assert.equal(binding.mode, "supersede");
    assert.deepEqual(binding.targetRefs.map(({ itemId, revision }) => ({ itemId, revision })), [{ itemId: "existing-rule", revision: 1 }]);
    const answer = input(`opencode-question-correct-${answerKind}-answer`, "改成中文年月日，后续报告都这样。");
    answer.context = { ...original.context, turnId: answer.context.turnId };
    answer.userObservation.context = answer.context;
    answer.userObservation.metadata = { clarificationOrigin: origin };
    await h.controller.consumeClarification(original, answer.userObservation);
    await h.controller.abortTurn(original, "continued by answer");
    if (answerKind === "changed_version") await h.engine.update("user-1", (document) => {
      document.narrative.items[0]!.revision = 2; document.narrative.items[0]!.statement = "Report dates use ISO format";
    });
    const before = (await h.store.load("user-1")).narrative.items;
    const resolution: "cancelled" | "temporary" | "unclear" | "resolved" =
      answerKind === "cancelled" || answerKind === "temporary" || answerKind === "unclear" ? answerKind : "resolved";
    h.client.enqueue({ ...(resolution === "resolved" ? correctionHint("supersede", ["existing-rule"]) : noOpUnderstanding()),
      clarificationResolutions: answerMap(origin, "formation", answer.userObservation.content,
        resolution === "temporary" ? "cancelled" : resolution, resolution === "resolved" ? ["formationHint"] : []) });
    if (resolution === "resolved") h.client.enqueueFormation("formationHint", formation([proposal(answer.userObservation.content, {
      action: answerKind === "wrong_operation" ? "reinforce" : "supersede", statement: "报告日期用中文年月日",
      targetItemId: answerKind === "wrong_target" ? "other-rule" : "existing-rule",
    })]));
    const restarted = h.restart(); const prepared = await restarted.controller.prepareTurn(answer);
    assert.equal(prepared.decision.memoryOperationResult?.status, answerKind === "resolved" ? "prepared" :
      ["cancelled", "temporary"].includes(answerKind) ? "not_formed" : "needs_clarification");
    await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, 2);
    assert.equal(saved.narrative.items[1]!.statement, before[1]!.statement);
    if (answerKind === "resolved") assert.equal(saved.narrative.items[0]!.statement, "报告日期用中文年月日");
    else assert.deepEqual(saved.narrative.items, before);
  });
}

for (const focusChanged of [false, true]) test(`a mixed correction answer preserves the full bound target when asking again: focusChanged=${focusChanged}`, async (t) => {
  const h = await harness(t); await seedEffectiveRules(h);
  h.client.enqueue(correctionHint("supersede"));
  h.client.enqueueFormation("formationHint", formation([], [{ kind: "content", question: "报告日期想改成哪种格式？" }]));
  const original = await h.controller.prepareTurn(input("correction-mixed", "原来的日期格式不太好读，我想换一种。"));
  const origin = await h.controller.registerClarification(original, "correction-mixed-question", "报告日期想改成哪种格式？");
  const answer = input("opencode-question-correction-mixed-question-answer", "先删掉那条日期记忆，另外继续改报告。");
  answer.context = { ...original.context, turnId: answer.context.turnId }; answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  await h.controller.consumeClarification(original, answer.userObservation);
  await h.controller.abortTurn(original, "continued by answer");
  const before = (await h.store.load("user-1")).narrative.items;
  h.client.enqueue({ ...noOpUnderstanding(),
    clarificationResolutions: answerMap(origin, "formation", answer.userObservation.content, "unclear") });
  const active = h.restart().controller;
  const prepared = await active.prepareTurn(answer);
  assert.equal(prepared.decision.memoryOperationResult?.status, "needs_clarification");
  const saved = await h.store.load("user-1");
  assert.equal(saved.sessions[0]!.preparations!.at(-1)!.initialTaskId, undefined,
    "a profile presentation identifier cannot become the answer's authorized Task");
  if (focusChanged) {
    await h.engine.update("user-1", (document) => {
      document.narrative.tasks.push({ id: "new-focus", application: "coding", title: "另一项任务", status: "active",
        narrativeRole: "mainline", summary: "另一项任务", epochId: "new-focus-epoch", sourceIds: [], updatedAt: now });
      document.sessions[0]!.focus.currentThreadId = document.sessions[0]!.currentTaskId = "new-focus";
    });
    await assert.rejects(active.registerClarification(prepared, "correction-mixed-again", prepared.decision.probes![0]!.question),
      /Task focus changed/);
    assert.equal((await h.store.load("user-1")).sessions[0]!.preparations!.at(-1)!.clarification, undefined);
    assert.deepEqual((await h.store.load("user-1")).narrative.items, before);
    return;
  }
  const rebound = await active.registerClarification(prepared, "correction-mixed-again", prepared.decision.probes![0]!.question);
  assert.deepEqual(pendingTarget(rebound), pendingTarget(origin), "no reopening target, version, scope or operation");
  await active.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.deepEqual((await h.store.load("user-1")).narrative.items, before);
});

for (const outcome of ["retain", "reject", "abort", "changed_source", "changed_retained_source"] as const) {
  test(`selecting a compound draft publishes only the final meaning atomically (${outcome})`, async (t) => {
    const h = await harness(t); await seedDrafts(h);
    const text = "以后采用会后邮件跟进，邮件列清负责人和截止日期。短会先不采用。";
    h.client.enqueue(hint("new", { targetItemIds: ["existing-rule"] }));
    h.client.enqueueFormation("formationHint", formation([proposal(text, { statement: "会后发邮件跟进，列清负责人和截止日期",
      draftSource: { itemId: "existing-rule", revision: 1, disposition: outcome === "retain" || outcome === "changed_retained_source" ? "retain" : "reject" } })]));
    const request = input(`select-${outcome}`, text);
    const prepared = await h.controller.prepareTurn(request);
    assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
    assert.equal((await h.store.load("user-1")).narrative.items.length, 2);
    if (outcome === "abort") await h.controller.abortTurn(prepared, "host failed");
    else {
      if (outcome === "changed_source" || outcome === "changed_retained_source") await h.engine.update("user-1", (document) => {
        document.narrative.items[0]!.statement += "，范围改变";
        document.narrative.items[0]!.revision = 2;
      });
      const restarted = h.restart();
      const restored = await restarted.controller.prepareTurn(request);
      const receipt = await restarted.controller.finishTurn(restored, { finishReason: "complete", observations: [] });
      assert.equal(receipt.operationResult?.status, outcome === "changed_source" || outcome === "changed_retained_source" ? "failed" : "applied");
      await restarted.controller.finishTurn(restored, { finishReason: "complete", observations: [] });
    }
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.find((item) => item.id === "unselected")!.status, "candidate");
    assert.equal(saved.narrative.items.find((item) => item.id === "existing-rule")!.status,
      outcome === "reject" ? "revoked" : "candidate");
    const published = saved.narrative.items.filter((item) => item.status === "published");
    assert.equal(published.length, outcome === "reject" || outcome === "retain" ? 1 : 0);
    if (published[0]) {
      assert.equal(published[0].statement, "会后发邮件跟进，列清负责人和截止日期");
      assert.ok(published[0].sourceIds.includes("old-raw"));
      assert.equal(saved.narrative.items.length, 3);
    }
  });
}

for (const defect of ["revision", "unknown", "scope", "held_closure"] as const) {
  test(`draft-derived formation rejects unsafe source or closure (${defect})`, async (t) => {
    const h = await harness(t); await seedDrafts(h);
    h.client.enqueue(hint(defect === "held_closure" ? "candidate" : "new", { targetItemIds: ["existing-rule"] }));
    h.client.enqueueFormation("formationHint", formation([proposal(rule, {
      scope: defect === "scope" ? "task" : "entity",
      draftSource: { itemId: defect === "unknown" ? "invented" : "existing-rule",
        revision: defect === "revision" ? 2 : 1, disposition: "reject" },
    })]));
    const prepared = await h.controller.prepareTurn(input(`invalid-draft-${defect}`));
    assert.notEqual(prepared.decision.memoryOperationResult?.status, "prepared");
    await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    assert.deepEqual((await h.store.load("user-1")).narrative.items.map((item) => item.status), ["candidate", "candidate"]);
  });
}

test("a formation clarification can adopt the exact unchanged candidate after restart", async (t) => {
  const h = await harness(t); await seedDrafts(h);
  h.client.enqueue(hint());
  h.client.enqueueFormation("formationHint", formation([], [{ kind: "target", question: "采用哪条草稿？" }]));
  const original = await h.controller.prepareTurn(input("clarify-adoption", "采用之前那条规则。"));
  const origin = await h.controller.registerClarification(original, "choose-rule", "采用哪条草稿？");
  const answer = input("opencode-question-choose-rule-answer", "采用样例附件草稿，内容不改。");
  answer.context = { ...original.context, turnId: answer.context.turnId };
  answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  await h.controller.consumeClarification(original, answer.userObservation);
  await h.controller.abortTurn(original, "continued by answer");
  h.client.enqueue({ ...noOpUnderstanding(),
    clarificationResolutions: answerMap(origin, "formation", answer.userObservation.content, "resolved", ["candidateDecision"]),
    candidateDecision: { action: "confirm",
    targets: [{ itemId: "unselected", revision: 1 }], targetReference: "样例附件",
    sourceIndexes: [0], evidenceQuotes: [answer.userObservation.content], confidence: 1 } });
  const restarted = h.restart(); const prepared = await restarted.controller.prepareTurn(answer);
  assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
  assert.equal((await h.store.load("user-1")).narrative.items[1]!.status, "candidate");
  await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const saved = await h.store.load("user-1");
  assert.deepEqual(saved.narrative.items.map((item) => [item.id, item.status]),
    [["existing-rule", "candidate"], ["unselected", "published"]]);
  assert.equal(saved.narrative.tasks.length, 0);
  assert.equal(saved.narrative.candidateDecisions!.length, 1);
});

test("a bound role correction stays pending when signal understanding omits formation hint", async (t) => {
  const h = await harness(t, "narrative"); await seedEffectiveRules(h);
  h.client.enqueue(correctionHint("supersede"));
  h.client.enqueueFormation("formationHint", formation([], [{ kind: "content", question: "报告日期想改成哪种格式？" }]));
  const original = await h.controller.prepareTurn(input("bound-correction-omitted-hint", "原来的日期格式不太好读，我想换一种。"));
  const origin = await h.controller.registerClarification(original, "bound-correction", "报告日期想改成哪种格式？");
  const answer = input("opencode-question-bound-correction-answer", "改成中文年月日，后续报告都这样。");
  answer.context = { ...original.context, turnId: answer.context.turnId };
  answer.userObservation.context = answer.context;
  answer.userObservation.metadata = { clarificationOrigin: origin };
  await h.controller.consumeClarification(original, answer.userObservation);
  await h.controller.abortTurn(original, "continued by answer");

  // An omitted current operation cannot be manufactured from the old request.
  h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 4,
    comparison: correctionHint("supersede").comparison });
  const restarted = h.restart();
  const callsBefore = h.client.requests().length;
  const prepared = await restarted.controller.prepareTurn(answer);
  assert.equal(prepared.decision.memoryOperationResult?.status, "needs_clarification");
  assert.equal(h.client.requests().length, callsBefore + 1, "no fabricated formation routing");
  assert.deepEqual(pendingTarget({ target: prepared.decision.pendingClarifications?.[0]?.target }), pendingTarget(origin));
  const receipt = await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(receipt.operationResult?.status, "needs_clarification");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "published");
  assert.equal(saved.narrative.items[0]!.revision, 1);
  assert.equal(saved.narrative.transitions.length, 0);
});

test("exact adoption cannot silently drop simultaneous formation or task changes", () => {
  const exact = { ...noOpUnderstanding(), candidateDecision: { action: "confirm",
    targets: [{ itemId: "unselected", revision: 1 }], targetReference: "draft",
    sourceIndexes: [0], evidenceQuotes: ["adopt"], confidence: 1 } };
  assert.doesNotThrow(() => parseTurnUnderstanding(exact));
  // A Task reference is context metadata, not a switch. Its identity and
  // accessibility are checked against live focus by the shared materializer.
  assert.doesNotThrow(() => parseTurnUnderstanding({ ...exact,
    task: { ...exact.task, targetTaskId: "another-task" } }));
  for (const extra of [hint(), { roleProposals: [proposal()] }, { formationHint: { needed: true } },
    { task: { ...exact.task, relation: "new", title: "Changed work" } }, { task: { ...exact.task, relation: "resume", targetTaskId: "another-task" } }]) {
    const mixed = parseTurnUnderstanding({ ...exact, ...extra, candidateDecision: exact.candidateDecision });
    assert.ok(mixed.candidateDecision, "composition retains the exact item alongside its companions");
  }
  assert.throws(() => parseTurnUnderstanding({ ...exact, task: { ...exact.task, title: "Malformed uncertain Task" } }));
});

test("a failed draft-derived meaning withdraws its whole composition but preserves an independent rule", async (t) => {
  const h = await harness(t); await seedDrafts(h);
  const text = "采用邮件跟进：列清负责人，同时列清截止日期。另外，报告先写结论。";
  h.client.enqueue(hint("new", { targetItemIds: ["existing-rule"] }));
  const draftSource = { itemId: "existing-rule", revision: 1, disposition: "reject" };
  h.client.enqueueFormation("formationHint", formation([proposal(text, { statement: "跟进邮件列清负责人", draftSource }),
    proposal("not present in the current message", { statement: "跟进邮件列清截止日期", draftSource }),
    proposal(text, { statement: "报告先写结论" })]));
  const prepared = await h.controller.prepareTurn(input("draft-component-failure", text));
  const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items[0]!.status, "candidate");
  assert.equal(saved.narrative.candidateDecisions?.length ?? 0, 0);
  assert.deepEqual(saved.narrative.items.filter((item) => item.status === "published").map((item) => item.statement), ["报告先写结论"]);
  assert.equal(result.operationResult?.fulfillment, "partial");
  const outcomes = result.operationResult!.outcomes!;
  const first = outcomes.find((entry) => entry.originPaths.includes("roleProposals[0]"))!;
  const second = outcomes.find((entry) => entry.originPaths.includes("roleProposals[1]"))!;
  assert.equal(first.atomicGroup, second.atomicGroup);
  assert.equal(first.status, "needs_clarification");
  assert.deepEqual(first.effectKeys, []);
});

test("two final meanings from one draft close it once in the same host-gated transaction", async (t) => {
  const h = await harness(t); await seedDrafts(h);
  const text = "采用邮件跟进：列清负责人，同时列清截止日期。这两点今后都执行。";
  h.client.enqueue(hint("new", { targetItemIds: ["existing-rule"] }));
  const draftSource = { itemId: "existing-rule", revision: 1, disposition: "reject" };
  h.client.enqueueFormation("formationHint", formation([proposal(text, { statement: "跟进邮件列清负责人", draftSource }),
    proposal(text, { statement: "跟进邮件列清截止日期", draftSource })]));
  const prepared = await h.controller.prepareTurn(input("two-final-meanings", text));
  assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
  assert.equal((await h.store.load("user-1")).narrative.items.length, 2);
  const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.status, "applied");
  assert.equal(result.operationResult?.items?.find((item) => item.itemId === "existing-rule")?.status, "revoked");
  assert.equal(result.operationResult?.items?.filter((item) => item.status === "published").length, 2);
  const saved = await h.store.load("user-1");
  assert.deepEqual(saved.narrative.items.map((item) => item.status), ["revoked", "candidate", "published", "published"]);
  assert.equal(saved.narrative.candidateDecisions!.length, 1);
});

for (const outcome of ["success", "abort", "commit_failure", "lost_ack"] as const) {
  test(`automatic multi-object formation has a truthful host-gated receipt (${outcome})`, async (t) => {
    const h = await harness(t);
    h.client.enqueue(hint());
    h.client.enqueueFormation("formationHint", formation([proposal(), proposal(rule, { statement: "验收报告说明验证范围" })]));
    const request = input(`auto-${outcome}`);
    const prepared = await h.controller.prepareTurn(request);
    assert.equal(prepared.decision.memoryOperationResult?.operation, "integrate_memory");
    assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
    assert.equal(prepared.decision.memoryOperationResult?.items?.length, 2);
    assert.equal((await h.store.load("user-1")).narrative.items.length, 0);
    const restarted = h.restart();
    const restored = await restarted.controller.prepareTurn(request);
    assert.equal(h.client.requests().length, 2, "restart restores preparation without another LLM call");
    if (outcome === "abort") {
      await restarted.controller.abortTurn(restored, "host failed");
      assert.equal((await h.store.load("user-1")).narrative.items.length, 0);
      return;
    }
    if (outcome === "commit_failure") {
      const apply = restarted.engine.applyPatches.bind(restarted.engine);
      t.mock.method(restarted.engine, "applyPatches", (doc: MemoryDocument, patches: readonly MemoryPatch[]) => {
        if (patches.some((patch) => patch.op === "save_turn" && patch.turn.status === "finished")) throw new Error("commit unavailable");
        return apply(doc, patches);
      });
      const failed = await restarted.controller.finishTurn(restored, { finishReason: "complete", observations: [] });
      assert.equal(failed.operationResult?.status, "failed");
      assert.equal(failed.operationResult?.reasonCode, "formation_persistence_failed");
      const saved = await h.store.load("user-1");
      assert.equal(saved.narrative.items.length, 0);
      const receipt = JSON.parse(saved.sessions[0]!.preparations![0]!.operationResult!.json);
      assert.equal(receipt.status, "failed");
      assert.equal(receipt.reasonCode, "formation_persistence_failed");
      return;
    }
    if (outcome === "lost_ack") {
      const save = h.store.save.bind(h.store);
      let lost = false;
      t.mock.method(h.store, "save", async (entityId: string, document: MemoryDocument) => {
        await save(entityId, document);
        if (!lost && document.sessions.some((session) => session.turns.some((turn) => turn.status === "finished"))) {
          lost = true; throw new Error("ack lost after durable commit");
        }
      });
    }
    const result = await restarted.controller.finishTurn(restored, { finishReason: "complete", observations: [] });
    assert.equal(result.operationResult?.status, "applied");
    assert.equal(result.operationResult?.items?.length, 2);
    assert.ok(result.operationResult?.items?.every((item) => item.status === "published"));
    await restarted.controller.finishTurn(restored, { finishReason: "complete", observations: [] });
    assert.equal((await h.store.load("user-1")).narrative.items.length, 2);
  });
}

for (const selection of ["complete", "low_confidence", "unknown_id", "missing"] as const) {
  test(`independent rule bypasses comparison only with reliable empty selection (${selection})`, async () => {
    const client = new FakeLlmClient();
    client.enqueue({ ...hint(), ...(selection === "missing" ? {} : { profileRead: {
      status: "resolved", candidateItemIds: selection === "unknown_id" ? ["invented"] : [], selectedItemIds: [],
      reason: "Date format is unrelated", confidence: selection === "low_confidence" ? 0.1 : 1,
    } }) });
    if (selection !== "complete") client.enqueueError(new Error("comparison unavailable"));
    else client.enqueueFormation("formationHint", formation([proposal()]));
    const observation = makeObservation({ content: rule });
    const document = createEmptyMemoryDocument("user-1", now);
    document.narrative.items.push(savedRule());
    document.units.push(makeUnit({ id: "current-raw", level: "raw", content: rule, sourceIds: [observation.id] }));
    const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), { document, observation });
    if (selection === "complete") assert.equal(decision.candidateFormation?.status, "ready");
    else {
      assert.equal(decision.diagnostics?.status, "failed");
      assert.equal(decision.candidateFormation, undefined);
      assert.equal(decision.patches?.length ?? 0, 0);
    }
    assert.equal(client.requests()[1]?.purpose, selection === "complete" ? "role_formation" : "signal_understanding");
    assert.equal(document.narrative.items[0]!.status, "published");
  });
}

test("user hold overrides later-state routing, persists restart and cannot be released by discussion", async (t) => {
  const h = await harness(t);
  await h.engine.update("user-1", (document) => {
    document.units.push(makeUnit({ id: "old-raw", level: "raw" })); document.narrative.items.push(savedRule());
  });
  const draft = "以后报告日期改用中文格式，先记下这个想法，暂时不要采用。";
  h.client.enqueue({ ...hint("candidate", { holdReason: "暂时不要采用" }), comparison: {
    status: "resolved_compatible", reason: "Later alternative draft", confidence: 1, relatedRefIds: ["existing-rule"],
    witnesses: [], expressionType: "change", temporalRelation: "later_state", requestedScope: "entity", exemption: "none",
  } });
  h.client.enqueueFormation("formationHint", formation([proposal(draft, { action: "supersede", targetItemId: "existing-rule", statement: "报告日期采用中文格式" })]));
  const prepared = await h.controller.prepareTurn(input("held-draft", draft));
  await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const document = await h.store.load("user-1");
  const held = document.narrative.items.find((item) => item.status === "candidate")!;
  assert.equal(held.adoptionHold?.reason, "暂时不要采用");
  assert.equal(document.narrative.items.find((item) => item.id === "existing-rule")?.status, "published");
  const restarted = h.restart();
  const loaded = await restarted.engine.open(makeContext());
  for (const action of ["reinforce", "supersede", "reframe"] as const) {
    const result = materializeNarrativeFormation(loaded, makeContext(), {
      action, targetItemId: held.id, statement: held.statement, facet: held.facet, scope: held.scope,
      authority: "explicit", basis: "explicit_statement", roleReason: "Discuss the same draft", exclusions: [],
      sourceIds: held.sourceIds, confidence: 1,
    });
    assert.notEqual(result.item?.status, "published");
  }
});

test("natural adoption of a held draft reuses its object and receipt after restart", async (t) => {
  const h = await harness(t);
  const draft = "以后验收报告附20行脱敏样例，先记下来，下次再决定是否采用。";
  h.client.enqueue(hint("candidate", { holdReason: "下次再决定是否采用" }));
  h.client.enqueueFormation("formationHint", formation([proposal(draft, { statement: "验收报告附20行脱敏样例" })]));
  const savedDraft = await h.controller.prepareTurn(input("save-draft", draft));
  await h.controller.finishTurn(savedDraft, { finishReason: "complete", observations: [] });
  const held = (await h.store.load("user-1")).narrative.items[0]!;
  const adoption = "样例附件的想法我决定采用了，以后报告都附上，现在先不用生成文件。";
  const enqueueAdoption = () => h.client.enqueue({ ...noOpUnderstanding(), candidateDecision: {
    action: "confirm", targets: [{ itemId: held.id, revision: held.revision ?? 1 }],
    targetReference: "样例附件的想法", sourceIndexes: [0], evidenceQuotes: [adoption], confidence: 1,
  } });
  enqueueAdoption();
  const restarted = h.restart();
  const prepared = await restarted.controller.prepareTurn(input("adopt-draft", adoption));
  assert.equal(prepared.decision.memoryOperationResult?.status, "prepared");
  assert.equal((await h.store.load("user-1")).narrative.items[0]!.status, "candidate");
  const receipt = await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  assert.equal(receipt.operationResult?.status, "applied");
  const adopted = (await h.store.load("user-1")).narrative.items;
  assert.equal(adopted.length, 1);
  assert.equal(adopted[0]!.id, held.id);
  assert.equal(adopted[0]!.status, "published");
  assert.deepEqual(adopted[0]!.adoptionHold, held.adoptionHold, "historical hold remains evidence, status controls adoption");
  enqueueAdoption();
  const repeat = await h.restart().controller.prepareTurn(input("repeat-adoption", adoption));
  assert.equal(repeat.decision.memoryOperationResult?.status, "unchanged");
  assert.equal(repeat.decision.memoryOperationResult?.decisionId, receipt.operationResult?.decisionId);
  assert.equal((await h.store.load("user-1")).narrative.candidateDecisions!.length, 1);
});

for (const outcome of ["blocking", "empty", "evidence", "transport"] as const) {
  test(`ordinary formation reports its actual stopping point (${outcome})`, async () => {
    const client = new FakeLlmClient(); client.enqueue(hint());
    if (outcome === "transport") client.enqueueError(new LlmTransportError("connection reset"));
    else client.enqueueFormation("formationHint", formation(outcome === "empty" || outcome === "blocking" ? [] : [proposal(outcome === "evidence" ? "invented source" : rule)],
      outcome === "blocking" ? [{ kind: "scope", question: "Only this task or all future reports?" }] : []));
    const observation = makeObservation({ content: rule });
    const document = createEmptyMemoryDocument("user-1", now);
    document.units.push(makeUnit({ id: "raw", level: "raw", content: rule, sourceIds: [observation.id] }));
    const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), { document, observation });
    if (outcome === "transport") {
      assert.equal(decision.diagnostics?.status, "failed");
      assert.equal(decision.candidateFormation, undefined);
      assert.equal(decision.patches?.length ?? 0, 0);
    } else assert.equal(decision.candidateFormation?.reasonCode, { blocking: "blocking_clarification", empty: "empty_proposal",
      evidence: "evidence_rejected" }[outcome]);
    assert.equal(decision.candidateFormation?.patches, undefined);
  });
}

for (const resolution of ["resolved", "cancelled", "unclear", "temporary"] as const) {
  test(`ordinary formation question survives restart and resumes only its pending meaning (${resolution})`, async (t) => {
    const h = await harness(t);
    h.client.enqueue(hint());
    h.client.enqueueFormation("formationHint", formation([], [{ kind: "scope", question: "Only this project or all future reports?" }]));
    const original = await h.controller.prepareTurn(input(`original-${resolution}`));
    assert.equal(original.decision.memoryOperationResult?.status, "needs_clarification");
    const origin = await h.controller.registerClarification(original, `question-${resolution}`, "Only this project or all future reports?");
    assert.equal((origin.target as { kind?: string }).kind, "operations");
    const continuation = input(`opencode-question-question-${resolution}-answer`, resolution === "resolved" ? "所有以后的报告。" : resolution);
    continuation.context = { ...original.context, turnId: continuation.context.turnId };
    continuation.userObservation.context = continuation.context;
    continuation.userObservation.metadata = { clarificationOrigin: origin };
    await h.controller.consumeClarification(original, continuation.userObservation);
    await h.controller.abortTurn(original, "continued by answer");
    h.client.enqueue({ ...(resolution === "resolved" ? hint("new") : noOpUnderstanding()),
      clarificationResolutions: answerMap(origin, "formation", continuation.userObservation.content,
        resolution === "temporary" ? "cancelled" : resolution, resolution === "resolved" ? ["formationHint"] : []) });
    if (resolution === "resolved") h.client.enqueueFormation("formationHint", formation([proposal(continuation.userObservation.content)]));
    const restarted = h.restart();
    const prepared = await restarted.controller.prepareTurn(continuation);
    assert.equal((await h.store.load("user-1")).narrative.items.length, 0);
    assert.equal(prepared.decision.memoryOperationResult?.status,
      resolution === "resolved" ? "prepared" : resolution === "unclear" ? "needs_clarification" : "not_formed");
    if (resolution === "temporary" || resolution === "cancelled") {
      assert.ok(prepared.decision.operationOutcomes?.some((o) => o.reasonCode === "clarification_cancelled"));
      assert.ok(!prepared.decision.operationOutcomes?.some((o) => o.status === "failed"),
        "an explicit cancellation/exception is not an execution failure");
    }
    await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    await restarted.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, resolution === "resolved" ? 1 : 0);
    assert.equal(saved.narrative.tasks.length, 0);
  });
}

for (const failure of ["host_error", "cancelled", "understanding", "formation", "persistence", "lost_ack"] as const) {
  test(`a natural resend uses committed state and the new host authorization (${failure})`, async (t) => {
    const h = await harness(t);
    if (failure === "understanding") h.client.enqueueError(new Error("connection reset"));
    else {
      h.client.enqueue(hint());
      if (failure === "formation") h.client.enqueueError(new Error("connection reset"));
      else h.client.enqueueFormation("formationHint", formation([proposal()]));
    }
    const first = input(`first-${failure}`);
    if (failure === "understanding" || failure === "formation") await assert.rejects(h.controller.prepareTurn(first));
    else {
      const prepared = await h.controller.prepareTurn(first);
      if (failure === "host_error" || failure === "cancelled") {
        await h.controller.finishTurn(prepared, { finishReason: failure === "host_error" ? "error" : "aborted", observations: [] });
      } else {
        if (failure === "persistence") {
          const apply = h.engine.applyPatches.bind(h.engine);
          let failed = false;
          t.mock.method(h.engine, "applyPatches", (doc: MemoryDocument, patches: readonly MemoryPatch[]) => {
            if (!failed && patches.some((patch) => patch.op === "save_turn" && patch.turn.status === "finished")) {
              failed = true; throw new Error("storage temporarily unavailable");
            }
            return apply(doc, patches);
          });
        }
        if (failure === "lost_ack") {
          const save = h.store.save.bind(h.store);
          let lost = false;
          t.mock.method(h.store, "save", async (entity: string, doc: MemoryDocument) => {
            await save(entity, doc);
            if (!lost && doc.sessions.some((session) => session.turns.some((turn) => turn.status === "finished"))) {
              lost = true; throw new Error("response lost after saving");
            }
          });
        }
        const receipt = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
        if (failure === "persistence") {
          assert.equal(receipt.operationResult?.status, "failed");
          assert.equal(receipt.commitRecovery, "revalidate_original_turn");
        }
        if (failure === "lost_ack") assert.equal(receipt.operationResult?.status, "applied");
      }
    }
    const before = await h.store.load("user-1");
    assert.equal(before.narrative.items.length, failure === "lost_ack" ? 1 : 0);
    assert.equal(before.narrative.tasks.length, 0, "understanding failure is not a new work item");
    const text = "之后的验收报告还是先写结论，再写验证范围。我们继续讨论报告提纲。";
    h.client.enqueue(before.narrative.items[0] ? sameRuleHint(before.narrative.items[0].id) : hint());
    h.client.enqueueFormation("formationHint", formation([proposal(text)]));
    const next = await h.controller.prepareTurn(input(`resend-${failure}`, text));
    assert.equal(next.decision.memoryOperationResult?.status, "prepared");
    const result = await h.controller.finishTurn(next, { finishReason: "complete", observations: [] });
    assert.equal(result.operationResult?.status, "applied");
    assert.notEqual(result.operationResult?.status, "already_applied", "ordinary formation is not a candidate decision");
    assert.equal(result.operationResult?.items?.[0]?.change, failure === "lost_ack" ? "evidence_only" : "created");
    const saved = await h.store.load("user-1");
    assert.equal(saved.narrative.items.length, 1);
    const item = saved.narrative.items[0]!;
    assert.equal(item.status, "published");
    if (failure === "lost_ack") assert.equal(item.id, before.narrative.items[0]!.id);
    const sources = saved.units.filter((unit) => item.sourceIds.includes(unit.id));
    assert.ok(sources.some((unit) => unit.sourceIds.includes(`resend-${failure}`)));
    assert.equal(sources.some((unit) => unit.sourceIds.includes(`first-${failure}`)), failure === "lost_ack",
      "failed rounds remain Raw history without becoming supporting evidence");
    assert.ok(saved.units.some((unit) => unit.level === "raw" && unit.sourceIds.includes(`first-${failure}`)));
    assert.equal(saved.narrative.candidateDecisions?.length ?? 0, 0);
    const restarted = h.restart();
    assert.deepEqual((await restarted.controller.finishTurn(next, { finishReason: "complete", observations: [] })).operationResult,
      result.operationResult, "durable receipt survives restart without another write");
    assert.equal((await h.store.load("user-1")).narrative.items.length, 1);
  });
}

for (const changed of [false, true]) {
  test(`zero-delta formation reports verified existing objects with commit-time validation (changed=${changed})`, async (t) => {
    const h = await harness(t);
    h.client.enqueue(hint()); h.client.enqueueFormation("formationHint", formation([proposal()]));
    const first = await h.controller.prepareTurn(input("save-rule"));
    await h.controller.finishTurn(first, { finishReason: "complete", observations: [] });
    const request = input("verify-rule");
    // This input's evidence already belongs to the object, as can happen when
    // the shared formation pipeline has already integrated the same source.
    await h.engine.update("user-1", (doc) => {
      const raw = h.engine.appendObservation(doc, request.userObservation);
      doc.narrative.items[0]!.sourceIds.push(...raw.map((unit) => unit.id));
    });
    const before = (await h.store.load("user-1")).narrative.items[0]!;
    h.client.enqueue(sameRuleHint(before.id)); h.client.enqueueFormation("formationHint", formation([proposal()]));
    const prepared = await h.controller.prepareTurn(request);
    assert.equal(prepared.decision.memoryOperationResult?.status, "unchanged");
    assert.equal(prepared.decision.memoryOperationResult?.items?.[0]?.change, "unchanged");
    if (changed) await h.engine.update("user-1", (doc) => { doc.narrative.items[0]!.revision = 2; });
    const result = await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
    assert.equal(result.operationResult?.status, changed ? "failed" : "unchanged");
    const saved = await h.store.load("user-1");
    if (changed) {
      assert.equal(result.commitRecovery, undefined, "obsolete validation failures are not automatic storage retries");
      assert.match(result.operationResult!.reason, /changed after preparation/u);
    } else {
      assert.deepEqual(saved.narrative.items[0], before);
      assert.equal(result.operationResult?.items?.[0]?.effectiveState, "effective");
      const operations = new MemoryInspector().inspect(saved, "operations") as Array<any>;
      assert.equal(operations.find((entry) => entry.turnId === request.context.turnId)?.commit.status, "no_change");
    }
  });
}

test("ordinary formation recovery survives restart but cannot revive a cancelled preparation", async (t) => {
  const h = await harness(t);
  h.client.enqueue(hint()); h.client.enqueueFormation("formationHint", formation([proposal()]));
  const request = input("recover-ordinary");
  const prepared = await h.controller.prepareTurn(request);
  const apply = h.engine.applyPatches.bind(h.engine);
  let fail = true;
  t.mock.method(h.engine, "applyPatches", (doc: MemoryDocument, patches: readonly MemoryPatch[]) => {
    if (fail && patches.some((patch) => patch.op === "save_turn" && patch.turn.status === "finished")) {
      fail = false; throw new Error("temporary storage fault");
    }
    return apply(doc, patches);
  });
  assert.equal((await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] })).commitRecovery, "revalidate_original_turn");
  const restarted = h.restart();
  const restored = await restarted.controller.prepareTurn(request);
  assert.equal(h.client.requests().length, 2);
  assert.equal((await restarted.controller.recoverTurn(restored, { finishReason: "complete", observations: [] })).operationResult?.status, "applied");
  assert.equal((await h.store.load("user-1")).narrative.items.length, 1);
  h.client.enqueue(sameRuleHint((await h.store.load("user-1")).narrative.items[0]!.id));
  h.client.enqueueFormation("formationHint", formation([proposal()]));
  const cancelled = await restarted.controller.prepareTurn(input("cancelled-ordinary"));
  await restarted.controller.abortTurn(cancelled, "user cancelled");
  await assert.rejects(restarted.controller.recoverTurn(cancelled, { finishReason: "complete", observations: [] }));
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.length, 1);
  assert.equal(saved.units.filter((unit) => saved.narrative.items[0]!.sourceIds.includes(unit.id))
    .some((unit) => unit.sourceIds.includes("cancelled-ordinary")), false);
});


for (const projection of ["normal", "missing", "conflicting"] as const) {
test(`concurrent exact creations reject the obsolete effect with ${projection} projections and a natural resend uses the winner`, async (t) => {
  const h = await harness(t);
  const firstRequest = input("create-first");
  h.client.enqueue(hint()); h.client.enqueueFormation("formationHint", formation([proposal()]));
  const first = await h.controller.prepareTurn(firstRequest);
  const otherRequest = input("create-other");
  otherRequest.context.sessionId = "other-session";
  const other = h.restart();
  const understand = other.protocol.understand.bind(other.protocol);
  t.mock.method(other.protocol, "understand", async (...args: Parameters<typeof understand>) => {
    const result = await understand(...args);
    assert.equal(result.kind, "current_signal");
    if (result.kind !== "current_signal") throw new Error("Expected a current signal decision");
    if (projection === "missing") delete result.decision.candidateFormation;
    else if (projection === "conflicting") Object.assign(result.decision.candidateFormation!, {
      status: "failed", effectKeys: [], items: [],
    });
    return result;
  });
  h.client.enqueue(hint()); h.client.enqueueFormation("formationHint", formation([proposal()]));
  const competing = await other.controller.prepareTurn(otherRequest);
  assert.notEqual(first.decision.memoryOperationResult?.itemId, competing.decision.memoryOperationResult?.itemId);
  await h.controller.finishTurn(first, { finishReason: "complete", observations: [] });
  const refused = await other.controller.finishTurn(competing, { finishReason: "complete", observations: [] });
  assert.equal(refused.operationResult?.status, "failed");
  assert.equal(refused.commitRecovery, undefined);
  assert.match(refused.operationResult!.reason, /committed after preparation/u);
  const before = await h.store.load("user-1");
  assert.equal(before.narrative.items.length, 1);
  const nextRequest = input("resend-other"); nextRequest.context.sessionId = "other-session";
  h.client.enqueue(sameRuleHint(before.narrative.items[0]!.id)); h.client.enqueueFormation("formationHint", formation([proposal()]));
  const next = await other.controller.prepareTurn(nextRequest);
  const result = await other.controller.finishTurn(next, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.status, "applied");
  assert.equal(result.operationResult?.outcomes?.flatMap((entry) => entry.refs)
    .find((ref) => ref.kind === "item" && ref.id === before.narrative.items[0]!.id)?.change, "evidence_only");
  if (projection === "normal") assert.equal(result.operationResult?.items?.[0]?.change, "evidence_only");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.length, 1);
  assert.equal(saved.narrative.items[0]!.id, before.narrative.items[0]!.id);
  assert.deepEqual(saved.narrative.items[0]!.supportingTaskIds.sort(), ["profile:other-session", "profile:session-1"]);
});
}

test("expiry changes are real updates, and expiry at commit is not reported as effective", async (t) => {
  const h = await harness(t);
  const text = "11月15日之前报告先写结论。";
  const timed = (quote: string, day: number) => proposal(quote, { facet: "stage_state",
    validUntil: { kind: "calendar_date", year: 2023, month: 11, day, originalText: `11月${day}日` } });
  h.client.enqueue(hint()); h.client.enqueueFormation("formationHint", formation([timed(text, 15)]));
  const original = await h.controller.prepareTurn(input("timed-original", text));
  await h.controller.finishTurn(original, { finishReason: "complete", observations: [] });
  const before = (await h.store.load("user-1")).narrative.items[0]!;
  const extendedText = "这项报告安排继续，到11月20日为止仍先写结论。";
  h.client.enqueue(sameRuleHint(before.id)); h.client.enqueueFormation("formationHint", formation([timed(extendedText, 20)]));
  const next = await h.controller.prepareTurn(input("timed-extend", extendedText));
  const result = await h.controller.finishTurn(next, { finishReason: "complete", observations: [] });
  assert.equal(result.operationResult?.items?.[0]?.change, "updated");
  const extended = (await h.store.load("user-1")).narrative.items[0]!;
  assert.equal(extended.id, before.id);
  assert.ok(extended.expiresAt! > before.expiresAt!);
  h.client.enqueue(sameRuleHint(before.id)); h.client.enqueueFormation("formationHint", formation([timed(extendedText, 20)]));
  const waiting = await h.controller.prepareTurn(input("timed-waiting", extendedText));
  h.advance(extended.expiresAt! + 1);
  const expired = await h.controller.finishTurn(waiting, { finishReason: "complete", observations: [] });
  assert.equal(expired.operationResult?.status, "applied");
  assert.equal(expired.operationResult?.items?.[0]?.status, "published");
  assert.equal(expired.operationResult?.items?.[0]?.effectiveState, "expired");
  assert.equal((await h.store.load("user-1")).narrative.items.length, 1);
});

test("natural repetition of a held rule only adds evidence and does not adopt it", async (t) => {
  const h = await harness(t);
  const text = "报告先写结论这个想法先记着，暂时不要采用，我们先讨论一下。";
  h.client.enqueue(hint("candidate", { holdReason: "暂时不要采用" })); h.client.enqueueFormation("formationHint", formation([proposal(text)]));
  const prepared = await h.controller.prepareTurn(input("hold-first", text));
  await h.controller.finishTurn(prepared, { finishReason: "complete", observations: [] });
  const before = (await h.store.load("user-1")).narrative.items[0]!;
  const repeatText = "上次说的先写结论，我们继续讨论这样安排的优缺点。";
  h.client.enqueue(sameRuleHint(before.id)); h.client.enqueueFormation("formationHint", formation([proposal(repeatText)]));
  const repeated = await h.controller.prepareTurn(input("hold-discuss", repeatText));
  const receipt = await h.controller.finishTurn(repeated, { finishReason: "complete", observations: [] });
  assert.equal(receipt.operationResult?.items?.[0]?.change, "evidence_only");
  assert.equal(receipt.operationResult?.items?.[0]?.effectiveState, "candidate");
  const saved = await h.store.load("user-1");
  assert.equal(saved.narrative.items.length, 1);
  assert.equal(saved.narrative.items[0]!.status, "candidate");
  assert.deepEqual(saved.narrative.items[0]!.adoptionHold, before.adoptionHold);
  assert.equal(saved.narrative.candidateDecisions?.length ?? 0, 0);
});

export { harness, seedEffectiveRules, input, correctionHint, proposal, formation, hint };
