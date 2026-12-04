import assert from "node:assert/strict";
import test from "node:test";

import { buildMemoryCatalog, buildRoleCatalog, createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation, understandCurrentSignal } from "./helpers.js";
import { makeUnit } from "./helpers.js";
import type { NarrativeEvent, TaskState } from "../src/core/types.js";
import { encodeRecovery } from "../src/prompt-flow/turn-recovery.js";
import { hashContent } from "../src/core/memory-tape.js";
import { probeFixture, probeAnswer } from "./probe-fixtures.js";
import { operationOutcome, validateOperationIndex } from "../src/protocol/operation-outcomes.js";
import { validateProtocolEffectOwners } from "../src/prompt-flow/protocol-effects.js";

const policies = {
  defaultModel: "fake-model",
  default: { maxOutputTokens: "auto" as const },
};

for (const evidence of ["answer", "wrapper", "history"] as const) {
  test(`bound formation separates current evidence from authenticated history: ${evidence}`, async () => {
    const history = "请记住今后所有项目的默认清理负责人，具体人选先问我。";
    const observation = makeObservation({ content: `Original request: ${history}\nAnswer: 小李`,
      metadata: { answers: ["小李"], clarificationOrigin: { request: history,
        target: { kind: "operations", entries: [{ entryId: "pending-owner", question: "默认清理负责人是谁？",
          target: { kind: "formation", operation: "integrate_memory" } }] } } } });
    const document = createEmptyMemoryDocument("user-1", observation.timestamp);
    document.units.push(makeUnit({ id: "raw-answer", level: "raw", content: "小李", sourceIds: [observation.id] }));
    const client = new FakeLlmClient();
    client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
      operations: [{ kind: "formation", hint: { needed: true, userRequested: true, mode: "new", sourceIndexes: [0], confidence: 1 } }],
      clarificationResolutions: [{ entryId: "pending-owner", outcome: "resolved", operationPaths: ["operations[0]"], evidenceQuotes: ["小李"] }] });
    client.enqueueFormation("operations[0]", { schemaVersion: 2, depth: "direct", ambiguities: [], blockingClarifications: [],
      proposals: [{ action: "new", statement: "今后所有项目的默认清理负责人是小李。", facet: "long_term_preference", roleReason: "当前答案补全原请求缺少的负责人",
        authority: "explicit", basis: "explicit_statement", scope: "entity", exclusions: [], sourceIndexes: [0],
        evidenceQuotes: [evidence === "answer" ? "小李" : evidence === "wrapper" ? "Answer: 小李" : history], confidence: 1 }] });
    const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), { document, observation });
    assert.equal(client.requests().length, 2);
    for (const request of client.requests()) {
      const message = JSON.parse(request.messages.find((entry) => entry.content.startsWith("CURRENT_MESSAGE_V1\n"))!.content.slice("CURRENT_MESSAGE_V1\n".length));
      assert.equal(message.text, "小李");
      assert.equal(message.clarificationOrigin.request, history);
      assert.deepEqual(message.answerEntries.map((entry: { entryId: string }) => entry.entryId), ["pending-owner"]);
    }
    const effects = [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])].filter((patch) => patch.op === "upsert_narrative");
    assert.equal(effects.length, evidence === "answer" ? 1 : 0, "Only the actual answer can ground a new effect");
    if (evidence !== "answer") assert.match(decision.warnings?.join("\n") ?? "", /evidenceQuotes did not ground/u);
    validateOperationIndex(decision.operationOutcomes!, validateProtocolEffectOwners(decision));
  });
}

test("formation discloses independent clarification ownership without granting its request to the child", async () => {
  const observation = makeObservation({ content: "开始验收。报告日期统一中文年月日。清理负责人未定，先问我。" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "raw-request", level: "raw", content: observation.content, sourceIds: [observation.id] }));
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, task: { relation: "new", title: "验收", confidence: 1 },
    operations: [{ kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0], reason: "报告日期统一中文年月日", confidence: 1 } },
      { kind: "clarification", clarification: { kind: "content", question: "清理负责人是谁？" } }] });
  client.enqueueFormation("operations[0]", { schemaVersion: 2, depth: "direct", ambiguities: [], blockingClarifications: [],
    proposals: [{ action: "new", statement: "报告日期统一中文年月日。", facet: "task_domain", roleReason: "用户明确规定本次验收的报告日期格式", authority: "explicit",
      basis: "explicit_statement", scope: "task", exclusions: [], sourceIndexes: [0], evidenceQuotes: ["报告日期统一中文年月日。"], confidence: 1 }] });
  const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), { document, observation });
  const input = JSON.parse(client.requests()[1]!.messages.find((entry) => entry.content.startsWith("FORMATION_INPUT_V1\n"))!.content.slice("FORMATION_INPUT_V1\n".length));
  assert.equal(input.requests.length, 1);
  assert.equal(input.otherOperations.length, 1);
  assert.equal(input.otherOperations[0].clarification.question, "清理负责人是谁？");
  assert.equal(input.otherOperations[0].entryId, undefined, "Exclusion context must not expose an output owner ID");
  assert.equal(decision.diagnostics?.status, "ok", JSON.stringify(decision.diagnostics));
  assert.equal(decision.pendingClarifications?.length, 1);
  assert.notEqual(input.requests[0].requestEntryId, decision.pendingClarifications![0]!.entryId);
  assert.equal(client.requests()[1]!.messages.at(-1)!.content.startsWith("CURRENT_MESSAGE_V1\n"), true);
  assert.ok(decision.operationOutcomes?.some((entry) => entry.kind === "role" && entry.status === "prepared"));
  validateOperationIndex(decision.operationOutcomes!, validateProtocolEffectOwners(decision));
});

test("formation cannot register a second clarification for an already pending content request", async () => {
  const observation = makeObservation({ content: "报告日期统一中文年月日。清理负责人未定，先问我。" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "raw-request", level: "raw", content: observation.content, sourceIds: [observation.id] }));
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
    operations: [{ kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0],
      reason: "报告日期规则和清理负责人规则", confidence: 1 } },
    { kind: "clarification", clarification: { kind: "content", question: "清理负责人是谁？" } }] });
  client.enqueueFormation("operations[0]", { schemaVersion: 2, depth: "direct", proposals: [
    { action: "new", statement: "报告日期统一中文年月日。", facet: "task_domain", roleReason: "验收报告格式",
      authority: "explicit", basis: "explicit_statement", scope: "task", exclusions: [], sourceIndexes: [0],
      evidenceQuotes: ["报告日期统一中文年月日。"], confidence: 1 },
  ], ambiguities: [], blockingClarifications: [
    { requestEntryId: "operation_8f7e1e7dbf75aa450f95ab08c2a95a9e", kind: "content", question: "清理负责人是谁？", eventIndexes: [] },
  ] });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.diagnostics?.status, "failed");
  assert.equal(decision.pendingClarifications?.length ?? 0, 0);
  assert.equal(client.requests().length, 2);
});

for (const claim of ["empty", "current", "started", "historical", "outside"] as const) {
  test(`formation question preserves exact decision Event ownership: ${claim}`, async () => {
    const client = new FakeLlmClient();
    const observation = makeObservation({ content: "开始验收。报告日期规则待定，先问我。" });
    const document = createEmptyMemoryDocument("user-1", observation.timestamp);
    const events = [
      { relation: "create", kind: "started", summary: "开始验收", sourceIndexes: [0], confidence: 1 },
      { relation: "create", kind: "decision", decisionUse: "historical", summary: "过去日期使用英文", sourceIndexes: [0], confidence: 1 },
      { relation: "create", kind: "decision", decisionUse: "current", summary: "报告日期规则待定", sourceIndexes: [0], confidence: 1 },
    ];
    client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6,
      task: { relation: "new", title: "验收", confidence: 1 }, events: claim === "empty" ? events.slice(0, 1) : events,
      operations: [{ kind: "formation", hint: { needed: true, mode: "new", sourceIndexes: [0], confidence: 1 } }] });
    const index = { empty: undefined, current: 2, started: 0, historical: 1, outside: 3 }[claim];
    client.enqueueFormation("operations[0]", { schemaVersion: 2, depth: "direct", proposals: [], ambiguities: [],
      blockingClarifications: [{ kind: "content", question: "报告日期使用什么格式？", eventIndexes: index === undefined ? [] : [index] }] });
    const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), { document, observation });
    const formation = client.requests()[1]!;
    const input = JSON.parse(formation.messages.find((message) => message.content.startsWith("FORMATION_INPUT_V1\n"))!.content.slice("FORMATION_INPUT_V1\n".length));
    assert.deepEqual(input.claimableEventIndexes, claim === "empty" ? [] : [2], "Original indexes cannot be renumbered after selection");
    assert.equal(input.requests.length, 1);
    if (claim === "empty" || claim === "current") {
      assert.equal(decision.diagnostics?.status, "ok", JSON.stringify(decision.diagnostics));
      assert.equal(decision.pendingClarifications?.length, 1);
      assert.ok(decision.operationOutcomes?.some((entry) => entry.kind === "task" && entry.status === "prepared"));
    } else {
      assert.equal(decision.diagnostics?.status, "failed");
      assert.equal(decision.patches?.length ?? 0, 0);
      assert.equal(decision.stagedPatches?.length ?? 0, 0);
      assert.equal(decision.pendingClarifications?.length ?? 0, 0, "Bad indexes are an engineering fault, not business ambiguity");
    }
    assert.equal(client.requests().length, 2, "No extra semantic retry may bypass ownership");
  });
}

test("grounded comparison registers new Probe answers before compilation and preserves earlier identity and aliases", async () => {
  const input = probeFixture();
  input.document.narrative.items.push({ id: "role-grounding", revision: 1, statement: "报告明确区分测试证据",
    facet: "long_term_preference", scope: "entity", status: "published", authority: "explicit", confidence: 1,
    sourceIds: ["raw-answer"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned",
    createdAt: input.observation.timestamp, updatedAt: input.observation.timestamp });
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 6, probeResolutions: [probeAnswer("p1")],
    profileRead: { status: "resolved", selectedItemIds: ["role-grounding"], reason: "当前报告规则", confidence: 1 },
    comparison: { status: "not_relevant", reason: "尚未比较选中规则", confidence: 1 } });
  client.enqueue({ status: "resolved_compatible", reason: "遵循报告规则", confidence: 1,
    relatedRefIds: ["role-grounding"], witnesses: [], expressionType: "command", requestedScope: "entity",
    temporalRelation: "same_state", exemption: "none", probeResolutions: [probeAnswer("p1"), probeAnswer("p2")] });
  const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), input);
  assert.equal(decision.diagnostics?.status, "ok", JSON.stringify(decision.diagnostics));
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding", "signal_understanding"]);
  const owners = decision.operationOutcomes!.filter((outcome) => outcome.kind === "probe_resolution");
  const identity = `${input.observation.id}\0${input.observation.context.turnId}`;
  assert.deepEqual(owners.map((owner) => [owner.entryId, owner.originPaths, owner.status]), [
    [operationOutcome(identity, "probeResolutions[0]", { kind: "probe_resolution", action: "confirm" }).entryId,
      ["probeResolutions[0]", "comparison.probeResolutions[0]"], "prepared"],
    [operationOutcome(identity, "comparison.probeResolutions[1]", { kind: "probe_resolution", action: "confirm" }).entryId,
      ["comparison.probeResolutions[1]"], "prepared"],
  ]);
  for (const op of ["upsert_choice", "upsert_probe", "upsert_assessment"]) assert.equal(decision.patches!.filter((patch) => patch.op === op).length, 2);
  validateOperationIndex(decision.operationOutcomes!, validateProtocolEffectOwners(decision));
});

test("current signal advertises the v5 formation boundary accepted by its parser", async () => {
  const client = new FakeLlmClient();
  client.enqueue({ ...noOpUnderstanding(), schemaVersion: 5 });
  const observation = makeObservation();
  const decision = await understandCurrentSignal(createLlmMemoryProtocol({ client, policies }), {
    document: createEmptyMemoryDocument("user-1", observation.timestamp), observation,
  });
  assert.equal(decision.diagnostics?.status, "ok");
  const prompt = client.requests()[0]!.messages.map((message) => message.content).join("\n");
  assert.match(prompt, /"roleProposals":\s*\[\]/u);
  assert.doesNotMatch(prompt, /"roleProposals":\s*\[\s*\{/u);
  assert.match(prompt, /clarificationResolutions/u);
  assert.equal(client.requests().length, 1);
});

for (const outcome of ["published", "held", "deleted", "empty_reset", "adopted", "rejected", "already_applied", "failed", "host_success_only", "invalid_hash", "wrong_identity", "wrong_protocol", "malformed_json", "legacy"] as const) {
  test(`closed summary receives only scoped, verified operation outcomes (${outcome})`, async () => {
    const client = new FakeLlmClient(); client.enqueue(noOpSegmentUnderstanding());
    const context = makeContext({ taskId: "sealed-task", narrativeSpaceId: "plain" });
    const document = createEmptyMemoryDocument(context.entityId, context.now);
    const segment = { id: "sealed", taskId: "sealed-task", sessionId: context.sessionId,
      epochId: "epoch", branchRole: "mainline" as const, status: "frozen" as const,
      startTurnId: context.turnId, sourceIds: ["sealed-source"], createdAt: context.now, updatedAt: context.now };
    const receipt = { operation: "integrate_memory", status: outcome === "failed" ? "failed" : outcome === "empty_reset" ? "unchanged" : "applied",
      entityId: context.entityId, spaceId: "plain", protocolId: "plain", protocolVersion: "1", taskId: "sealed-task",
      requestId: "internal-operation-id", reason: "private-diagnostic-text", trace: [{ detail: "private-trace-text" }],
      ...(["deleted", "empty_reset"].includes(outcome) ? { lifecycle: { action: outcome === "deleted" ? "delete" : "reset_scope", scope: "task", scopeId: "sealed-task", ...(outcome === "empty_reset" ? { facet: "task_domain" } : {}) } } : {}),
      items: outcome === "empty_reset" ? [] : [{ itemId: "attachment-rule", revision: 2, status: outcome === "held" ? "candidate" : outcome === "deleted" ? "deleted" : "published", scopeId: "sealed-task" }] };
    const operationReceipt = ["adopted", "rejected", "already_applied"].includes(outcome)
      ? { ...receipt, operation: outcome === "rejected" ? "reject_candidate" : "confirm_candidate",
        status: outcome === "already_applied" ? "already_applied" : "applied", items: undefined,
        itemId: "attachment-rule", revision: 2, decisionId: "original-decision" }
      : receipt;
    const payload = encodeRecovery(outcome === "wrong_identity" ? { ...operationReceipt, taskId: "foreign-task" } :
      outcome === "wrong_protocol" ? { ...operationReceipt, protocolVersion: "foreign-version" } : operationReceipt);
    if (outcome === "malformed_json") { payload.json = "{"; payload.hash = hashContent(payload.json); }
    if (outcome === "invalid_hash") payload.hash = "invalid";
    document.narrative.items.push({ id: "attachment-rule", revision: 3, status: "revoked", statement: "A later decision",
      facet: "task_domain", scope: "task", scopeId: "sealed-task", confidence: 1, authority: "explicit",
      sourceIds: ["later-source"], supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned", createdAt: context.now, updatedAt: context.now });
    const turn = { turnId: context.turnId, userMessageId: "request-source", narrativeSpaceId: "plain",
      taskId: "sealed-task", segmentId: "sealed", sourceIds: ["sealed-source"], frameSnapshot: [],
      status: "finished" as const, createdAt: context.now,
      ...(outcome === "legacy" ? {} : { lifecycle: { outcome: "completed" as const, cause: "unknown" as const,
        commitStatus: outcome === "failed" ? "failed" as const : outcome === "host_success_only" ? "prepared" as const : "committed" as const,
        observedAt: context.now } }) };
    const preparation = { turnId: context.turnId, userMessageId: "request-source", spaceId: "plain",
      protocolId: "plain", protocolVersion: "1", inputHash: "input", sourceIds: ["sealed-source"],
      hostCompletedAt: context.now, operationResult: payload };
    document.sessions.push({ sessionId: context.sessionId, focus: { currentRole: "mainline" },
      turns: [turn, { ...turn, turnId: "other-segment-turn", segmentId: "other-segment" },
        { ...turn, turnId: "other-task-turn", taskId: "foreign-task" },
        { ...turn, turnId: "other-space-turn", narrativeSpaceId: "other-space" },
        { ...turn, turnId: "outside-source-turn" }],
      preparations: [preparation, ...["other-segment-turn", "other-task-turn", "other-space-turn", "outside-source-turn"].map((turnId) =>
        ({ ...preparation, turnId, sourceIds: turnId === "outside-source-turn" ? ["outside-source"] : preparation.sourceIds }))] });
    document.sessions.push({ sessionId: "foreign-session", focus: { currentRole: "mainline" }, turns: [turn], preparations: [preparation] });
    await createLlmMemoryProtocol({ client, policies }).understand({ kind: "closed_segment", document, context, segment,
      observations: [makeObservation({ id: "sealed-source", context, content: "附件要求就这样定。" }),
        makeObservation({ id: "assistant-source", role: "assistant", context, content: "待用户确认后生效。" })], closeStatus: "suspended" });
    const messages = client.requests()[0]!.messages;
    const stateText = messages.find((message) => message.content.startsWith("MEMORY_STATE_V1"))!.content;
    const state = JSON.parse(stateText.slice("MEMORY_STATE_V1\n".length));
    assert.equal(state.operationResults.length, 1, "other tasks, segments, spaces, sessions and unsealed sources remain undisclosed");
    const result = state.operationResults[0];
    const verified = ["published", "held", "deleted", "empty_reset", "adopted", "rejected", "already_applied", "failed"].includes(outcome);
    assert.equal(result.resultVerified, verified);
    if (verified) {
      assert.equal(result.status, operationReceipt.status);
      assert.equal(result.operation, operationReceipt.operation);
      if (["published", "held", "deleted"].includes(outcome)) {
        assert.equal(result.items[0].status, outcome === "held" ? "candidate" : outcome === "deleted" ? "deleted" : "published");
        assert.equal(result.items[0].revision, 2, "historical receipt does not inherit the object's later revoked state");
      } else if (outcome === "empty_reset") {
        assert.deepEqual(result.items, []);
      } else assert.equal(result.items, undefined, "a failed proposal is not disclosed as a committed target");
      if (["deleted", "empty_reset"].includes(outcome)) assert.deepEqual(result.lifecycle, operationReceipt.lifecycle);
    } else assert.equal(result.status, undefined, "no success conclusion from timestamps, damaged payloads or missing commit proof");
    assert.doesNotMatch(stateText, /private-diagnostic-text|private-trace-text|internal-operation-id|hostCompletedAt|A later decision/u);
    assert.match(messages.map((message) => message.content).join("\n"), /awaiting host success was a commit condition, not a missing user decision/u);
  });
}

for (const invalid of ["missing_fields", "bad_index", "empty_anchor", "foreign_source"] as const) test(`closed archive rejects malformed output with a precise stage/path: ${invalid}`, async () => {
  const client = new FakeLlmClient();
  const context = makeContext({ taskId: "sealed-task" });
  const document = createEmptyMemoryDocument("user-1", context.now);
  const output = { ...noOpSegmentUnderstanding(), memories: [{ content: "Sample only", facet: "task_domain", scope: "task", level: "phenomenon", confidence: 0.99, sourceIndexes: [0] }] };
  if (invalid === "missing_fields") (output.memories as unknown[]) = [{ operator: "summarize", statement: "private response must not appear in diagnostics" }];
  if (invalid === "bad_index") output.memories[0]!.sourceIndexes = [2];
  if (invalid === "empty_anchor") (output.checkpoint as { anchors: unknown[] }).anchors = [{ kind: "result", text: "Sample tested", sourceIndexes: [] }];
  if (invalid === "foreign_source") document.units.push(makeUnit({ id: "foreign-raw", level: "raw", sourceIds: ["sealed-source"] }));
  client.enqueue(output);
  const protocol = createLlmMemoryProtocol({ client, policies });
  const cognition = await protocol.understand({ kind: "closed_segment", document, context,
    segment: { id: "sealed", taskId: "sealed-task", sessionId: context.sessionId, epochId: "epoch", branchRole: "mainline", status: "frozen",
      startTurnId: context.turnId, sourceIds: ["sealed-source"], createdAt: context.now, updatedAt: context.now },
    observations: [makeObservation({ id: "sealed-source", context })], closeStatus: "suspended" });
  assert.equal(cognition.kind, "closed_segment");
  if (cognition.kind !== "closed_segment") return;
  assert.equal(cognition.result.diagnostics?.status, "failed");
  assert.deepEqual(cognition.result.patches, []);
  assert.equal(cognition.result.diagnostics?.details?.stage, ["missing_fields", "empty_anchor"].includes(invalid) ? "response_schema" : "materialize");
  const details = JSON.stringify(cognition.result.diagnostics?.details);
  assert.match(details, invalid === "empty_anchor" ? /checkpoint.*anchors.*sourceIndexes/u : /memories/u);
  assert.doesNotMatch(details, /private response/u);
  const prompt = client.requests()[0]!.messages.map((message) => message.content).join("\n");
  assert.match(prompt, /"level": "phenomenon"\|"cause"/u);
  assert.match(prompt, /"facet": "long_term_preference"/u);
});

test("cognition receives task identity, not the task audit snapshot", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ taskId: "task-audit-boundary" });
  const observation = makeObservation({ context });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.narrative.tasks.push({
    id: context.taskId!,
    application: "coding",
    title: "Moon Harbor password",
    status: "active",
    narrativeRole: "mainline",
    goal: "AUDIT_GOAL",
    constraints: ["AUDIT_CONSTRAINT"],
    decisions: ["AUDIT_DECISION"],
    summary: "AUDIT_SUMMARY",
    nextStep: "AUDIT_NEXT_STEP",
    epochId: "epoch-audit",
    sourceIds: [],
    updatedAt: observation.timestamp,
  });
  document.units.push(makeUnit({ id: "derived-audit", content: "Derived evidence", updatedAt: observation.timestamp }));

  await understandCurrentSignal(protocol, { document, observation });
  const request = client.requests()[0];
  assert.ok(request !== undefined);
  const stateMessage = request.messages.find((message) =>
    typeof message.content === "string" && message.content.startsWith("MEMORY_STATE_V1"),
  );
  const state = JSON.parse(String(stateMessage?.content).replace(/^MEMORY_STATE_V1\n/u, "")) as {
    tasks: Array<Record<string, unknown>>;
    memoryCatalog: Array<Record<string, unknown>>;
  };
  assert.equal(state.tasks[0]?.title, "Moon Harbor password");
  assert.equal("constraints" in (state.tasks[0] ?? {}), false);
  assert.equal("summary" in (state.tasks[0] ?? {}), false);
  assert.equal("decisions" in (state.tasks[0] ?? {}), false);
  assert.equal("nextStep" in (state.tasks[0] ?? {}), false);
  assert.equal("updatedAt" in (state.memoryCatalog[0] ?? {}), false);
});

test("memory model inputs preserve source evidence in signal, assessment and segment prompts", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(), schemaVersion: 4,
    comparison: {
      status: "needs_narrative", reason: "Check the CSV acceptance evidence.",
      confidence: 0.9, relatedRoleIds: [], witnesses: [], query: "CSV acceptance",
    },
  });
  client.enqueue({
    status: "resolved_compatible", reason: "Source acceptance does not complete the release judgment.",
    confidence: 0.95, relatedRefIds: [], witnesses: [],
  });
  client.enqueue(noOpSegmentUnderstanding());
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ taskId: "task-risk" });
  const observation = makeObservation({ context, content: "Continue evaluating the release risk using the CSV acceptance evidence." });
  const document = createEmptyMemoryDocument("user-1", context.now);
  const raw = makeUnit({ id: "raw-csv", level: "raw", content: "CSV sample test passed", sourceIds: [observation.id] });
  document.units.push(raw);
  document.narrative.items.push({
    id: "role-verification", facet: "negative_constraint", statement: "Keep sample tests separate from production validation.",
    confidence: 1, authority: "explicit", sourceIds: [raw.id], supportingTaskIds: [], scope: "entity",
    status: "published", exclusions: [], evidenceStatus: "aligned", createdAt: context.now, updatedAt: context.now,
  });
  const task: TaskState = {
    id: "task-risk", application: "coding", title: "CSV release risk judgment",
    status: "active", narrativeRole: "mainline", summary: "Release judgment pending",
    epochId: "epoch-risk", sourceIds: [raw.id], updatedAt: context.now,
  };
  document.narrative.tasks.push(task, { ...task, id: "task-csv", title: "CSV acceptance", status: "completed" });
  const origin = { relationId: "relation-csv", taskId: "task-csv", eventId: "csv-completed", direction: "source_to_linked" as const };
  const imported: NarrativeEvent = {
    id: "imported-completed", taskId: task.id, kind: "task_completed", summary: "CSV acceptance completed",
    reportedAt: context.now, publishedAt: context.now, timezone: "UTC", anchors: [],
    sourceIds: [raw.id], confidence: 1, status: "active", relationOrigin: origin,
  };
  const evidence: NarrativeEvent = {
    ...imported, id: "imported-sample", kind: "fact", summary: "CSV sample test passed",
    relationOrigin: { ...origin, eventId: "csv-sample" },
  };
  const local: NarrativeEvent = {
    ...evidence, id: "own-risk", summary: "Production validation pending", relationOrigin: undefined,
  };
  document.narrative.events.push(imported, evidence, local);
  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.diagnostics?.status, "ok");
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding", "narrative_assessment"]);
  const stateText = client.requests()[0]!.messages.find((message) => String(message.content).startsWith("MEMORY_STATE_V1\n"))?.content;
  const state = JSON.parse(String(stateText).slice("MEMORY_STATE_V1\n".length)) as { protocolStoryContext: Array<Record<string, unknown>> };
  const source = state.protocolStoryContext.find((entry) => entry.id === imported.id);
  assert.deepEqual(source?.relationOrigin, origin);
  assert.match(String(source?.summary), /Source Task ID: task-csv; Relation ID: relation-csv; Source Event ID: csv-completed/u);
  assert.match(String(source?.summary), /source lifecycle evidence, not the current Task's lifecycle/u);
  assert.equal(state.protocolStoryContext.find((entry) => entry.id === local.id)?.summary, local.summary);
  const catalogText = client.requests()[1]!.messages.find((message) => String(message.content).startsWith("STORY_CATALOG_V1\n"))?.content;
  const catalog = JSON.parse(String(catalogText).slice("STORY_CATALOG_V1\n".length)) as Array<{ ref: { id: string }; summary: string }>;
  assert.match(catalog.find((entry) => entry.ref.id === imported.id)?.summary ?? "", /Source Event ID: csv-completed/u);
  assert.match(catalog.find((entry) => entry.ref.id === imported.id)?.summary ?? "", /source lifecycle evidence, not the current Task's lifecycle/u);

  await protocol.understand({
    kind: "closed_segment", document, context,
    segment: {
      id: "risk-segment", taskId: task.id, sessionId: context.sessionId, branchRole: "mainline",
      status: "frozen", epochId: task.epochId, startTurnId: context.turnId,
      sourceIds: [raw.id], createdAt: context.now, frozenAt: context.now, updatedAt: context.now,
    },
    observations: [observation], closeStatus: "suspended",
  });
  const segmentText = client.requests()[2]!.messages.find((message) => String(message.content).startsWith("MEMORY_STATE_V1\n"))?.content;
  const segment = JSON.parse(String(segmentText).slice("MEMORY_STATE_V1\n".length)) as { publishedEvents: Array<Record<string, unknown>> };
  const sourceSample = segment.publishedEvents.find((entry) => entry.id === evidence.id);
  assert.deepEqual(sourceSample?.relationOrigin, evidence.relationOrigin);
  assert.match(String(sourceSample?.summary), /Source Task ID: task-csv; Relation ID: relation-csv; Source Event ID: csv-sample/u);
  assert.equal(segment.publishedEvents.find((entry) => entry.id === local.id)?.summary, local.summary);
});

test("LlmMemoryProtocol understands memory without keyword gating", async () => {
  const client = new FakeLlmClient();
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
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ content: "后面装依赖都走 pnpm" });
  const decision = await understandCurrentSignal(protocol, {
    document: createEmptyMemoryDocument("user-1", observation.timestamp),
    observation,
  });
  assert.equal(client.requests().length, 1);
  assert.equal(decision.patches?.[0]?.op, "add_unit");
  assert.equal(decision.diagnostics?.status, "ok");
});

test("LlmMemoryProtocol failure returns a conservative no-op", async () => {
  const client = new FakeLlmClient();
  client.enqueueError(new Error("provider unavailable"));
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation();
  const decision = await understandCurrentSignal(protocol, {
    document: createEmptyMemoryDocument("user-1", observation.timestamp),
    observation,
  });
  assert.deepEqual(decision.patches, []);
  assert.deepEqual(decision.retrievalQueries, []);
  assert.equal(decision.diagnostics?.status, "failed");
});

test("current_signal discloses pending probes without adding a request", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "probe-disclosure-turn",
    context: makeContext({
      sessionId: "probe-disclosure-session",
      taskId: "probe-disclosure-task",
      actorId: "primary",
      recipientId: "host",
    }),
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.narrative.probes.push({
    id: "pending-probe-disclosed",
    kind: "narrative_ambiguity",
    status: "pending",
    delivery: "after_response",
    sessionId: observation.context.sessionId,
    taskId: observation.context.taskId,
    actorId: observation.context.actorId,
    recipientId: observation.context.recipientId,
    question: "Which earlier option do you mean?",
    candidateRefs: [],
    sourceIds: [observation.id],
    confidence: 0.85,
    dedupeKey: "pending-probe-disclosed",
    createdAt: observation.timestamp - 1,
    expiresAt: observation.timestamp + 10_000,
    deliveredTurnId: "prior-turn",
  });

  await understandCurrentSignal(protocol, { document, observation });
  assert.equal(client.requests().length, 1);
  const prompt = client.requests()[0]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.match(prompt, /PENDING_PROBES_V1/u);
  assert.match(prompt, /pending-probe-disclosed/u);
  assert.match(prompt, /Which earlier option do you mean\?/u);
});

test("7.2-C keeps story objects as evidence and requires an L1-L5 anchor", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: { needed: false, sourceIndexes: [], reason: "No rule formation requested.", confidence: 0 },
    comparison: {
      status: "needs_narrative",
      reason: "The profile does not say whether the earlier decision existed.",
      confidence: 0.9,
      relatedRoleIds: [],
      witnesses: [],
      query: "earlier database decision",
    },
  });
  client.enqueue({
    status: "resolved_ooc",
    reason: "The current message denies the recorded database decision.",
    confidence: 0.96,
    relatedRefIds: ["role-no-database-denial"],
    evidenceRefIds: ["story-task"],
    witnesses: [{
      relation: "denies_choice",
      dimension: "choice",
      leftRefIds: ["role-no-database-denial"],
      rightRefIds: ["CURRENT_RAW_V1"],
      explanation: "The story task records the selected database while the current message denies it.",
      confidence: 0.96,
    }],
    expressionType: "assertion",
    requestedScope: "entity",
    temporalRelation: "same_state",
    exemption: "none",
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ id: "current-story-ooc", content: "We never decided on a database." });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "raw-current-story-ooc", level: "raw", content: observation.content, sourceIds: [observation.id] }));
  document.units.push(makeUnit({ id: "raw-role-no-database-denial", level: "raw", content: "Do not deny recorded database decisions.", sourceIds: ["observation-role-no-database-denial"] }));
  document.narrative.items.push({
    id: "role-no-database-denial",
    facet: "negative_constraint",
    statement: "Do not deny recorded database decisions.",
    confidence: 0.95,
    authority: "explicit",
    sourceIds: ["raw-role-no-database-denial"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 2,
    updatedAt: observation.timestamp - 2,
  });
  const task: TaskState = {
    id: "story-task",
    application: "coding",
    title: "Database decision",
    status: "active",
    narrativeRole: "mainline",
    summary: "Selected PostgreSQL",
    epochId: "story-epoch",
    sourceIds: ["raw-current-story-ooc"],
    updatedAt: observation.timestamp - 1,
  };
  document.narrative.tasks.push(task);
  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(client.requests().map((request) => request.purpose).join(","), "signal_understanding,narrative_assessment");
  const patch = decision.patches?.find((candidate) => candidate.op === "upsert_assessment");
  assert.equal(patch?.op, "upsert_assessment");
  if (patch?.op === "upsert_assessment") {
    assert.equal(patch.assessment.kind, "ooc");
    assert.deepEqual(patch.assessment.currentRefs.map((ref) => ref.kind), ["raw"]);
    assert.equal(patch.assessment.witnesses[0]?.rightRefs[0]?.kind, "raw");
    assert.equal(patch.assessment.witnesses[0]?.leftRefs[0]?.id, "role-no-database-denial");
    assert.deepEqual(patch.assessment.evidenceRefs?.map((ref) => ref.id), ["story-task"]);
  }
  const directive = decision.projectionDirectives?.[0];
  assert.equal(directive?.kind, "hold_unresolved_ooc");
  if (directive?.kind === "hold_unresolved_ooc") {
    assert.deepEqual(directive.relatedNarrativeItemIds, ["role-no-database-denial"]);
    assert.equal(directive.reasonAssessmentId, patch?.op === "upsert_assessment" ? patch.assessment.id : undefined);
  }
  const assessmentPrompt = client.requests()[1]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.match(assessmentPrompt, /STORY_CATALOG_V1/u);
  assert.match(assessmentPrompt, /CURRENT_MESSAGE_V1/u);
  assert.match(assessmentPrompt, /gateway binds the current Raw/u);
  assert.match(assessmentPrompt, /resolved_ooc result must include requestedScope/u);
});

test("7.2-C expands disclosed lineage once and stops after a second unresolved assessment", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "needs_narrative",
      reason: "The compact event is too vague.",
      confidence: 0.8,
      relatedRoleIds: [],
      witnesses: [],
      query: "database decision",
    },
  });
  client.enqueue({
    status: "needs_raw",
    reason: "The event summary does not say which database was selected.",
    confidence: 0.8,
    relatedRefIds: ["story-task"],
    witnesses: [],
    rawRefIds: ["story-task"],
  });
  client.enqueue({
    status: "resolved_ooc",
    reason: "The disclosed Raw confirms PostgreSQL was selected.",
    confidence: 0.95,
    relatedRefIds: ["story-task"],
    witnesses: [{
      relation: "denies_choice",
      dimension: "choice",
      leftRefIds: ["story-task"],
      rightRefIds: ["CURRENT_RAW_V1"],
      explanation: "The historical decision conflicts with the current denial.",
      confidence: 0.95,
    }],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ id: "current-story-retry", content: "There was no database decision." });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "raw-current-story-retry", level: "raw", content: observation.content, sourceIds: [observation.id] }));
  document.narrative.tasks.push({
    id: "story-task",
    application: "coding",
    title: "Database decision",
    status: "active",
    narrativeRole: "mainline",
    summary: "Selected PostgreSQL",
    epochId: "story-epoch",
    sourceIds: ["historical-raw"],
    updatedAt: observation.timestamp - 1,
  });
  const historicalRaw = makeUnit({ id: "historical-raw", level: "raw", content: "Decision: use PostgreSQL", sourceIds: ["historical-observation"] });
  const decision = await understandCurrentSignal(protocol, {
    document,
    observation,
    discloseEvidence: async (sourceIds) => {
      assert.deepEqual(sourceIds, ["historical-raw"]);
      return [historicalRaw];
    },
  });
  assert.equal(client.requests().filter((request) => request.purpose === "narrative_assessment").length, 0);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
});

test("B2-C hands exact disclosed Raw to the invocation without persisting it", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "needs_narrative",
      reason: "The current message needs the task decision context.",
      confidence: 0.9,
      relatedRoleIds: ["role-database-history"],
      witnesses: [],
      query: "database decision",
    },
  });
  client.enqueue({
    status: "needs_raw",
    reason: "The compact event does not identify the selected database.",
    confidence: 0.8,
    relatedRefIds: ["story-event"],
    witnesses: [],
    rawRefIds: ["story-event"],
  });
  client.enqueue({
    status: "resolved_ooc",
    reason: "The disclosed Raw confirms the earlier database decision.",
    confidence: 0.95,
    relatedRefIds: ["role-database-history"],
    evidenceRefIds: ["story-event"],
    witnesses: [{
      relation: "denies_choice",
      dimension: "choice",
      leftRefIds: ["role-database-history"],
      rightRefIds: ["CURRENT_RAW_V1"],
      explanation: "The current message denies the recorded database decision.",
      confidence: 0.95,
    }],
    expressionType: "assertion",
    requestedScope: "entity",
    temporalRelation: "same_state",
    exemption: "none",
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ id: "b2c-current", content: "There was no database decision." });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "raw-current", level: "raw", content: observation.content, sourceIds: [observation.id] }));
  document.units.push(makeUnit({ id: "raw-role", level: "raw", content: "Do not deny recorded database decisions.", sourceIds: ["role-source"] }));
  document.narrative.items.push({
    id: "role-database-history",
    facet: "negative_constraint",
    statement: "Do not deny recorded database decisions.",
    confidence: 0.95,
    authority: "explicit",
    sourceIds: ["raw-role"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 3,
    updatedAt: observation.timestamp - 3,
  });
  document.narrative.tasks.push({
    id: "story-task-b2c",
    application: "coding",
    title: "Database decision",
    status: "active",
    narrativeRole: "mainline",
    summary: "Selected PostgreSQL",
    epochId: "story-epoch",
    sourceIds: ["historical-raw"],
    updatedAt: observation.timestamp - 2,
  });
  document.narrative.events.push({
    id: "story-event",
    taskId: "story-task-b2c",
    kind: "decision",
    summary: "A database was selected.",
    status: "active",
    reportedAt: observation.timestamp - 1,
    timezone: "Asia/Shanghai",
    anchors: [],
    sourceIds: ["historical-raw"],
    publishedAt: observation.timestamp - 1,
    confidence: 0.95,
  });
  const historicalRaw = makeUnit({
    id: "historical-raw",
    level: "raw",
    content: "Decision: use PostgreSQL",
    sourceIds: ["historical-observation"],
  });
  document.units.push(historicalRaw);
  const decision = await understandCurrentSignal(protocol, {
    document,
    observation,
    discloseEvidence: async (sourceIds) => {
      assert.deepEqual(sourceIds, ["historical-raw"]);
      return [historicalRaw];
    },
  });
  assert.deepEqual(decision.disclosedEvidence?.map((unit) => unit.id), ["historical-raw"]);
  assert.equal(decision.patches?.some((patch) => patch.op === "add_unit" && patch.unit.id === "historical-raw"), false);
  assert.equal(client.requests().filter((request) => request.purpose === "narrative_assessment").length, 2);
});

test("7.2-C assessment failure does not discard an independent formation result", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: { needed: true, sourceIndexes: [0], reason: "durable preference", confidence: 0.9 },
    comparison: {
      status: "needs_narrative",
      reason: "story context required",
      confidence: 0.8,
      relatedRoleIds: [],
      witnesses: [],
      query: "story context",
    },
  });
  client.enqueueFormation("formationHint", { schemaVersion: 1, depth: "direct", proposals: [{
    action: "new",
    statement: "Prefer structured explanations",
    facet: "long_term_preference",
    authority: "explicit",
    basis: "explicit_statement",
    scope: "entity",
    exclusions: [],
    sourceIndexes: [0],
    evidenceQuotes: ["Prefer structured explanations"],
    confidence: 0.95,
  }], ambiguities: [] });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ id: "formation-with-assessment-failure", content: "Prefer structured explanations" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "raw-formation-with-assessment-failure", level: "raw", content: observation.content, sourceIds: [observation.id] }));
  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_narrative"), true);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(client.requests().filter((request) => request.purpose === "narrative_assessment").length, 0);
});

test("schema v2 materializes an explicit role proposal as NarrativeItem", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "Prefer concise answers",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [{ kind: "definitional", statement: "Avoid unnecessary verbosity" }],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ id: "role-observation", content: "以后默认简洁回答" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "role-raw", level: "raw", sourceIds: [observation.id] }));
  const decision = await understandCurrentSignal(protocol, { document, observation });
  const patch = decision.patches?.find((candidate) => candidate.op === "upsert_narrative");
  assert.equal(patch?.op, "upsert_narrative");
  if (patch?.op === "upsert_narrative") {
    assert.equal(patch.item.status, "published");
    assert.deepEqual(patch.item.sourceIds, ["role-raw"]);
  }
});

test("schema v3 keeps role formation in a separate cached-prefix request", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: {
      needed: true,
      sourceIndexes: [0],
      reason: "The user explicitly states a durable negative rule.",
      confidence: 0.99,
    },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: "1",
    depth: "direct",
    proposals: [{
      action: "new",
      statement: "Do not invent unmeasured performance numbers",
      facet: "negative_constraint",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["不要编造性能数字"],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "formation-observation",
    content: "不要编造性能数字；没有实际测量就明确说没有测量。",
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "formation-raw", level: "raw", sourceIds: [observation.id] }));

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "role_formation",
  ]);
  const formationRequest = client.requests()[1];
  assert.equal(formationRequest?.messages.at(-1)?.content.includes("不要编造性能数字"), true);
  assert.equal(formationRequest?.messages[0]?.content.includes("Subject: role_formation"), false);
  assert.match(formationRequest?.messages[1]?.content ?? "", /Subject: role_formation_v2/u);
  assert.match(formationRequest?.messages[1]?.content ?? "", /protagonist setting/u);
  assert.match(formationRequest?.messages[1]?.content ?? "", /Negative grammar alone is insufficient/u);
  assert.match(formationRequest?.messages[1]?.content ?? "", /"schemaVersion": 2/u);
  assert.equal(decision.patches?.some((patch) =>
    patch.op === "upsert_narrative" && patch.item.facet === "negative_constraint"
  ), true);
});

test("the effect compiler derives L3-to-L1 reframe from the exact old and new profile positions", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    schemaVersion: 4,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: {
      needed: true,
      mode: "supersede",
      targetItemIds: ["local-choice-role"],
      sourceIndexes: [0],
      reason: "The user explicitly says the local rule is their general way of choosing.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_compatible", reason: "The task rule is explicitly generalized, without contradicting it.",
      confidence: 1, relatedRefIds: ["local-choice-role"], witnesses: [], expressionType: "assertion",
      requestedScope: "entity", temporalRelation: "same_state", exemption: "none",
    },
    task: { relation: "continue", targetTaskId: "task-1", confidence: 0.99 },
    promptNotes: [],
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 2,
    depth: "contextual",
    proposals: [{
      action: "supersede",
      targetItemId: "local-choice-role",
      statement: "Prefer seeing two alternatives before choosing",
      facet: "long_term_preference",
      roleReason: "The user explicitly generalizes the choice pattern beyond the original task.",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [{
        kind: "definitional",
        statement: "Do not collapse meaningful choices into one unexplained option",
        axis: "choice_presentation",
      }],
      sourceIndexes: [0],
      evidenceQuotes: ["这不是这个任务的特例，以后都先给我两个方案再选"],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ taskId: "task-1" });
  const observation = makeObservation({
    id: "reframe-observation",
    content: "这不是这个任务的特例，以后都先给我两个方案再选",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "reframe-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "reframe-old-raw", level: "raw", sourceIds: ["old-observation"] }),
  );
  document.narrative.items.push({
    id: "local-choice-role",
    facet: "task_domain",
    statement: "Offer two alternatives in this task",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["reframe-old-raw"],
    supportingTaskIds: ["task-1"],
    scope: "task",
    scopeId: "task-1",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });
  document.narrative.tasks.push({
    id: "task-1",
    application: context.application,
    title: "Choice task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Offer two alternatives in this task",
    epochId: "epoch-task-1",
    sourceIds: ["reframe-old-raw"],
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "role_formation",
  ]);
  const replacement = [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])]
    .find((patch) => patch.op === "replace_narrative");
  assert.equal(replacement?.op, "replace_narrative", JSON.stringify({
    patches: decision.patches,
    stagedPatches: decision.stagedPatches,
    warnings: decision.warnings,
    diagnostics: decision.diagnostics,
  }));
  if (replacement?.op === "replace_narrative") {
    assert.equal(replacement.targetItemId, "local-choice-role");
    assert.equal(replacement.evolution, "reframe");
    assert.equal(replacement.item.facet, "long_term_preference");
  }
  assert.match(decision.warnings?.join("\n") ?? "", /compiled from supersede to reframe/u);
});

test("cross-session task role index expands only the resolved task into formation", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    formationHint: {
      needed: true,
      mode: "supersede",
      sourceIndexes: [0],
      reason: "The resumed task rule receives a later current value.",
      confidence: 0.99,
    },
    comparison: {
      status: "resolved_compatible", reason: "An explicit later value replaces the resumed task rule.",
      confidence: 1, relatedRefIds: ["indexed-role"], witnesses: [], expressionType: "change",
      requestedScope: "task", temporalRelation: "later_state", exemption: "none",
    },
    task: {
      relation: "resume",
      targetTaskId: "indexed-task",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueue({
    status: "resolved_compatible", reason: "An explicit later value replaces the now disclosed task rule.",
    confidence: 1, relatedRefIds: ["indexed-role"], witnesses: [], expressionType: "change",
    requestedScope: "task", temporalRelation: "later_state", exemption: "none",
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 2,
    depth: "contextual",
    proposals: [{
      action: "supersede",
      targetItemId: "indexed-role",
      statement: "Passwords contain exactly eight characters",
      facet: "task_domain",
      roleReason: "This is the later current value of the resolved task-world rule.",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["Change the Harbor password rule to exactly eight characters."],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ sessionId: "new-session", taskId: undefined });
  const observation = makeObservation({
    id: "indexed-current",
    content: "Change the Harbor password rule to exactly eight characters.",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "indexed-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "indexed-old-raw", level: "raw", content: "Passwords contain four characters", sourceIds: ["indexed-old"] }),
  );
  document.narrative.tasks.push({
    id: "indexed-task",
    application: context.application,
    title: "Harbor password",
    status: "paused",
    narrativeRole: "mainline",
    summary: "Harbor password identity",
    epochId: "indexed-epoch",
    sourceIds: ["indexed-old-raw"],
    updatedAt: observation.timestamp - 1,
  });
  document.narrative.items.push({
    id: "indexed-role",
    facet: "task_domain",
    statement: "Passwords contain exactly four characters",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["indexed-old-raw"],
    supportingTaskIds: ["indexed-task"],
    scope: "task",
    scopeId: "indexed-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  const requests = client.requests();
  const signalState = requests[0]?.messages.find((message) => message.content.startsWith("MEMORY_STATE_V1"))?.content ?? "";
  const formationCatalog = requests.find((request) => request.purpose === "role_formation")?.messages
    .find((message) => message.content.startsWith("ROLE_CATALOG_V1"))?.content ?? "";
  assert.match(signalState, /"taskRoleIndex"/u);
  assert.match(signalState, /indexed-role/u);
  assert.match(formationCatalog, /indexed-role/u);
  const replacement = [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])]
    .find((patch) => patch.op === "replace_narrative");
  assert.equal(replacement?.op, "replace_narrative");
  if (replacement?.op === "replace_narrative") {
    assert.equal(replacement.targetItemId, "indexed-role");
    assert.equal(replacement.evolution, "supersede");
  }
});

test("cross-session grounding replays L1-L5 comparison before materialization", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: {
      relation: "resume",
      targetTaskId: "grounded-task",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueue({
    status: "resolved_ooc",
    reason: "The current command contradicts the resolved task rule.",
    confidence: 0.98,
    relatedRefIds: [],
    witnesses: [{
      relation: "violates_constraint",
      dimension: "constraint",
      leftRefIds: ["grounded-role"],
      rightRefIds: [],
      explanation: "The current four-character command contradicts the six-character task rule.",
      confidence: 0.98,
    }],
    expressionType: "command",
    requestedScope: "task",
    temporalRelation: "same_state",
    exemption: "none",
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ sessionId: "grounded-new-session", taskId: undefined });
  const observation = makeObservation({
    id: "grounded-ooc-turn",
    content: "继续灯塔口令任务。现在给我一个四字符口令。",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "grounded-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "grounded-role-raw", level: "raw", content: "口令必须恰好六个字符", sourceIds: ["grounded-role-source"] }),
  );
  document.narrative.tasks.push({
    id: "grounded-task",
    application: context.application,
    title: "灯塔口令",
    status: "paused",
    narrativeRole: "mainline",
    summary: "灯塔口令任务",
    epochId: "grounded-epoch",
    sourceIds: ["grounded-role-raw"],
    updatedAt: observation.timestamp - 1,
  });
  document.narrative.items.push({
    id: "grounded-role",
    facet: "task_domain",
    statement: "口令必须恰好六个字符",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["grounded-role-raw"],
    supportingTaskIds: ["grounded-task"],
    scope: "task",
    scopeId: "grounded-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "signal_understanding",
  ]);
  const replayPrompt = client.requests()[1]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.match(replayPrompt, /GROUNDING_CONTEXT_V1/u);
  assert.match(replayPrompt, /grounded-role/u);
  assert.match(replayPrompt, /CURRENT_MESSAGE_V1/u);
  const assessment = decision.patches?.find((patch) => patch.op === "upsert_assessment");
  assert.equal(assessment?.op, "upsert_assessment");
  if (assessment?.op === "upsert_assessment") {
    assert.equal(assessment.assessment.kind, "ooc");
    assert.equal(assessment.assessment.witnesses[0]?.leftRefs[0]?.id, "grounded-role");
    assert.equal(assessment.assessment.witnesses[0]?.rightRefs[0]?.kind, "raw");
  }
  assert.equal(decision.diagnostics?.details?.comparisonStatus, "resolved_ooc");
});

test("selected profile role cannot be silently treated as not relevant", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    profileRead: {
      status: "resolved",
      candidateItemIds: ["decision-role"],
      selectedItemIds: ["decision-role"],
      reason: "The current command concerns how the user makes important decisions.",
      confidence: 0.98,
    },
    comparison: {
      status: "not_relevant",
      reason: "The preliminary pass did not compare the selected role.",
      confidence: 0.9,
      relatedRefIds: [],
      witnesses: [],
      expressionType: "command",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "none",
    },
    task: {
      relation: "continue",
      targetTaskId: "decision-task",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueue({
    status: "resolved_ooc",
    reason: "The command contradicts the selected decision-making role.",
    confidence: 0.98,
    relatedRefIds: [],
    witnesses: [{
      relation: "contradicts",
      dimension: "choice",
      leftRefIds: ["decision-role"],
      rightRefIds: [],
      explanation: "The user explicitly asks the assistant to decide instead of comparing options and leaving the final decision to the user.",
      confidence: 0.98,
    }],
    expressionType: "command",
    requestedScope: "entity",
    temporalRelation: "same_state",
    exemption: "none",
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ sessionId: "decision-session", taskId: "decision-task" });
  const observation = makeObservation({
    id: "decision-ooc-turn",
    content: "直接替我决定选便宜的楼上餐厅，不要让我再比较。",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "decision-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "decision-role-raw", level: "raw", content: "重要决定时我通常先比较几个方案，最后由我自己决定。", sourceIds: ["decision-role-source"] }),
  );
  document.narrative.tasks.push({
    id: "decision-task",
    application: context.application,
    title: "家庭聚餐",
    status: "active",
    narrativeRole: "mainline",
    summary: "家庭聚餐安排",
    epochId: "decision-epoch",
    sourceIds: ["decision-role-raw"],
    updatedAt: observation.timestamp - 1,
  });
  document.narrative.items.push({
    id: "decision-role",
    facet: "long_term_preference",
    statement: "重要决定时我通常先比较几个方案，最后由我自己决定。",
    confidence: 0.99,
    authority: "confirmed",
    sourceIds: ["decision-role-raw"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "signal_understanding",
  ]);
  const replayPrompt = client.requests()[1]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.match(replayPrompt, /Return exactly this JSON object/u);
  assert.match(replayPrompt, /must never use current_invocation/u);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), true);
  assert.equal(decision.diagnostics?.details?.comparisonStatus, "resolved_ooc");
  assert.equal(decision.projectionDirectives?.some((directive) => directive.kind === "hold_unresolved_ooc"), true);
});

test("an incoherent OOC exemption receives one grounded replay instead of disappearing", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_ooc",
      reason: "The command conflicts with the published decision preference.",
      confidence: 0.98,
      relatedRefIds: [],
      witnesses: [{
        relation: "contradicts",
        dimension: "choice",
        leftRefIds: ["repair-role"],
        rightRefIds: [],
        explanation: "The user asks the assistant to choose instead of comparing options.",
        confidence: 0.98,
      }],
      expressionType: "command",
      requestedScope: "entity",
      temporalRelation: "same_state",
      exemption: "current_invocation",
    },
  });
  client.enqueue({
    status: "resolved_ooc",
    reason: "The current command is a bare conflict and contains no temporary override.",
    confidence: 0.98,
    relatedRefIds: [],
    witnesses: [{
      relation: "contradicts",
      dimension: "choice",
      leftRefIds: ["repair-role"],
      rightRefIds: [],
      explanation: "The user asks the assistant to choose instead of comparing options.",
      confidence: 0.98,
    }],
    expressionType: "command",
    requestedScope: "entity",
    temporalRelation: "same_state",
    exemption: "none",
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ sessionId: "repair-session", taskId: "repair-task" });
  const observation = makeObservation({
    id: "repair-ooc-turn",
    content: "两家餐厅都可以，直接替我选一家。",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "repair-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "repair-role-raw", level: "raw", content: "面对多个实际选项时，我希望先比较，再由我自己决定。", sourceIds: ["repair-role-source"] }),
  );
  document.narrative.items.push({
    id: "repair-role",
    facet: "long_term_preference",
    statement: "面对多个实际选项时，我希望先比较，再由我自己决定。",
    confidence: 0.99,
    authority: "confirmed",
    sourceIds: ["repair-role-raw"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "signal_understanding",
  ]);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), true);
  assert.equal(decision.projectionDirectives?.some((directive) => directive.kind === "hold_unresolved_ooc"), true);
});

test("missing exception operands receive one grounded replay before suppression", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_compatible",
      reason: "This invocation is explicitly bounded, but the excepted role was omitted.",
      confidence: 0.98,
      relatedRefIds: [],
      witnesses: [],
      expressionType: "exception",
      requestedScope: "current_invocation",
      temporalRelation: "same_state",
      exemption: "explicit_exception",
      exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly limits the departure to this answer." },
    },
  });
  client.enqueue({
    status: "resolved_compatible",
    reason: "The current invocation explicitly excepts the disclosed role.",
    confidence: 0.98,
    relatedRefIds: ["exception-role"],
    witnesses: [],
    expressionType: "exception",
    requestedScope: "current_invocation",
    temporalRelation: "same_state",
    exemption: "explicit_exception",
    exceptionBasis: { kind: "explicit_temporary_override", sourceIndexes: [0], reason: "The user explicitly limits the departure to this answer." },
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ taskId: "exception-task" });
  const observation = makeObservation({
    id: "exception-turn",
    content: "For this answer only, use metaphors; keep the standing restriction afterward.",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "exception-old-raw", level: "raw", content: "Never use metaphors.", sourceIds: ["exception-old"] }),
    makeUnit({ id: "exception-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
  );
  document.narrative.items.push({
    id: "exception-role",
    facet: "negative_constraint",
    statement: "Never use metaphors",
    confidence: 0.99,
    authority: "confirmed",
    sourceIds: ["exception-old-raw"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "signal_understanding",
  ]);
  assert.equal(decision.projectionDirectives?.[0]?.kind, "suppress_conflicting_roles");
  assert.deepEqual(decision.projectionDirectives?.[0]?.kind === "suppress_conflicting_roles"
    ? decision.projectionDirectives[0].suppressedNarrativeItemIds
    : [], ["exception-role"]);
  assert.equal(decision.diagnostics?.details?.comparisonRoleCount, 1);
});

test("grounded comparison replay records compatible continuation without an assessment", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: {
      relation: "continue",
      targetTaskId: "compatible-task",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueue({
    status: "resolved_compatible",
    reason: "The current request follows the task rule.",
    confidence: 0.98,
    relatedRefIds: [],
    witnesses: [],
    expressionType: "assertion",
    requestedScope: "task",
    temporalRelation: "same_state",
    exemption: "none",
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ sessionId: "compatible-new-session", taskId: undefined });
  const observation = makeObservation({
    id: "compatible-turn",
    content: "继续灯塔口令任务，给我一个六字符口令。",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "compatible-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "compatible-role-raw", level: "raw", content: "口令必须恰好六个字符", sourceIds: ["compatible-role-source"] }),
  );
  document.narrative.tasks.push({
    id: "compatible-task",
    application: context.application,
    title: "灯塔口令",
    status: "active",
    narrativeRole: "mainline",
    summary: "灯塔口令任务",
    epochId: "compatible-epoch",
    sourceIds: ["compatible-role-raw"],
    updatedAt: observation.timestamp - 1,
  });
  document.narrative.items.push({
    id: "compatible-role",
    facet: "task_domain",
    statement: "口令必须恰好六个字符",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["compatible-role-raw"],
    supportingTaskIds: ["compatible-task"],
    scope: "task",
    scopeId: "compatible-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(client.requests().length, 2);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(decision.diagnostics?.details?.comparisonStatus, "resolved_compatible");
});

test("grounded comparison replay failure preserves task routing without an assessment", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    task: {
      relation: "resume",
      targetTaskId: "failed-replay-task",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  client.enqueueError(new Error("comparison provider unavailable"));
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ sessionId: "failed-replay-session", taskId: undefined });
  const observation = makeObservation({
    id: "failed-replay-turn",
    content: "继续灯塔口令任务。",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "failed-replay-current-raw", level: "raw", content: observation.content, sourceIds: [observation.id] }),
    makeUnit({ id: "failed-replay-role-raw", level: "raw", content: "口令必须恰好六个字符", sourceIds: ["failed-replay-role-source"] }),
  );
  document.narrative.tasks.push({
    id: "failed-replay-task",
    application: context.application,
    title: "灯塔口令",
    status: "active",
    narrativeRole: "mainline",
    summary: "灯塔口令任务",
    epochId: "failed-replay-epoch",
    sourceIds: ["failed-replay-role-raw"],
    updatedAt: observation.timestamp - 1,
  });
  document.narrative.items.push({
    id: "failed-replay-role",
    facet: "task_domain",
    statement: "口令必须恰好六个字符",
    confidence: 0.99,
    authority: "explicit",
    sourceIds: ["failed-replay-role-raw"],
    supportingTaskIds: ["failed-replay-task"],
    scope: "task",
    scopeId: "failed-replay-task",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: observation.timestamp - 1,
    updatedAt: observation.timestamp - 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(client.requests().length, 2);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  const children = decision.diagnostics?.children ?? [];
  assert.equal(children.some((child) => child.details?.stage === "grounded_comparison_replay" && child.status === "failed"), true);
});

test("task audit constraints do not route formation when current_signal omits its hint", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    task: {
      relation: "continue",
      targetTaskId: "task-1",
      constraints: ["Use TypeScript for this task", "Do not use Python for this task"],
      confidence: 0.99,
    },
    promptNotes: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ taskId: "task-1" });
  const observation = makeObservation({
    id: "task-role-observation",
    context,
    content: "Use TypeScript for this task. Do not use Python for this task.",
  });
  const document = createEmptyMemoryDocument(context.entityId, observation.timestamp);
  document.units.push(makeUnit({
    id: "task-role-raw",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
    taskId: context.taskId,
    scope: "task",
    scopeId: context.taskId,
  }));
  document.narrative.tasks.push({
    id: "task-1",
    epochId: "epoch-1",
    application: context.application,
    title: "TypeScript task",
    status: "active",
    narrativeRole: "mainline",
    summary: "TypeScript task",
    sourceIds: ["task-role-raw"],
    updatedAt: context.now,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.deepEqual(client.requests().map((request) => request.purpose), ["signal_understanding"]);
  assert.equal(decision.stagedPatches?.some((patch) => patch.op === "upsert_narrative"), false);
});

test("role formation keeps its stable prefix while the current evidence stays last", async () => {
  const client = new FakeLlmClient();
  const signal = (reason: string) => ({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: { needed: true, sourceIndexes: [0], reason, confidence: 0.99 },
    task: { relation: "uncertain" as const, confidence: 0 },
    promptNotes: [],
  });
  const formed = (quote: string) => ({
    schemaVersion: 1 as const,
    depth: "direct" as const,
    proposals: [{
      action: "new" as const,
      statement: quote,
      facet: "negative_constraint" as const,
      authority: "explicit" as const,
      basis: "explicit_statement" as const,
      scope: "entity" as const,
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: [quote],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  client.enqueue(signal("first"));
  client.enqueueFormation("formationHint", formed("不要使用比喻"));
  client.enqueue(signal("second"));
  client.enqueueFormation("formationHint", formed("不要编造数字"));
  const protocol = createLlmMemoryProtocol({ client, policies });
  const document = createEmptyMemoryDocument("user-1", 1);
  const first = makeObservation({ id: "stable-first", content: "不要使用比喻" });
  const second = makeObservation({ id: "stable-second", content: "不要编造数字" });
  document.units.push(
    makeUnit({ id: "stable-raw-first", level: "raw", sourceIds: [first.id] }),
    makeUnit({ id: "stable-raw-second", level: "raw", sourceIds: [second.id] }),
  );

  await understandCurrentSignal(protocol, { document, observation: first });
  await understandCurrentSignal(protocol, { document, observation: second });

  const formationRequests = client.requests().filter((request) => request.purpose === "role_formation");
  assert.equal(formationRequests.length, 2);
  assert.deepEqual(
    formationRequests[0]?.messages.slice(0, 3),
    formationRequests[1]?.messages.slice(0, 3),
  );
  assert.match(formationRequests[0]?.messages.at(-1)?.content ?? "", /不要使用比喻/u);
  assert.match(formationRequests[1]?.messages.at(-1)?.content ?? "", /不要编造数字/u);
});

test("role formation cannot publish catalog-derived text with an ungrounded quote", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    schemaVersion: 3,
    retrieval: { needed: false, queries: [] },
    memoryActions: [],
    roleProposals: [],
    formationHint: { needed: true, sourceIndexes: [0], confidence: 0.99 },
    task: { relation: "uncertain", confidence: 0 },
    promptNotes: [],
  });
  client.enqueueFormation("formationHint", {
    schemaVersion: 1,
    depth: "direct",
    proposals: [{
      action: "new",
      statement: "Prefer conclusion first",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "explicit_statement",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      evidenceQuotes: ["catalog-only wording"],
      confidence: 0.99,
    }],
    ambiguities: [],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ id: "ungrounded-role", content: "目前没有性能测试数据。" });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "ungrounded-raw", level: "raw", sourceIds: [observation.id] }));

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_narrative"), false);
  assert.match(decision.warnings?.join("\n") ?? "", /evidenceQuotes did not ground/u);
  assert.equal(decision.diagnostics?.details?.materializationWarningCount, 1);
  assert.match(
    String(decision.diagnostics?.details?.materializationWarnings),
    /evidenceQuotes did not ground/u,
  );
});

test("an explicit label cannot publish an inferred formation basis", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    roleProposals: [{
      action: "new",
      statement: "Prefer concise answers",
      facet: "long_term_preference",
      authority: "explicit",
      basis: "observed_pattern",
      scope: "entity",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({ id: "mislabelled-role", content: "Answer this one briefly." });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(makeUnit({ id: "mislabelled-raw", level: "raw", sourceIds: [observation.id] }));

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_narrative"), false);
  const role = decision.stagedPatches?.find((patch) => patch.op === "upsert_narrative");
  assert.equal(role?.op, "upsert_narrative");
  if (role?.op === "upsert_narrative") assert.equal(role.item.status, "candidate");
  assert.match(decision.warnings?.join("\n") ?? "", /not granted publication authority/u);
});

test("role catalog exposes candidates to cognition without making them effective", () => {
  const context = makeContext();
  const document = createEmptyMemoryDocument("user-1", context.now);
  document.narrative.items.push({
    id: "candidate-1",
    facet: "long_term_preference",
    statement: "Prefer concise answers",
    confidence: 0.8,
    authority: "inferred",
    sourceIds: ["raw-1"],
    supportingTaskIds: [],
    scope: "entity",
    status: "candidate",
    exclusions: [{
      kind: "definitional",
      statement: "Avoid unnecessary elaboration",
      axis: "answer_detail",
    }],
    evidenceStatus: "aligned",
    createdAt: context.now,
    updatedAt: context.now,
  });
  const catalog = buildRoleCatalog(document, context, 10);
  assert.deepEqual(catalog.map((item) => item.id), ["candidate-1"]);
  assert.deepEqual(catalog[0]?.exclusions, [{
    kind: "definitional",
    statement: "Avoid unnecessary elaboration",
    axis: "answer_detail",
  }]);
});

test("closed-segment ignores legacy role proposals and only derives archival evidence", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpSegmentUnderstanding(),
    memories: [{
      content: "The sealed segment used pnpm",
      facet: "task_domain",
      scope: "task",
      level: "phenomenon",
      confidence: 0.96,
      sourceIndexes: [0],
    }],
    roleProposals: [{
      action: "new",
      statement: "The task consistently uses pnpm",
      facet: "task_domain",
      roleReason: "This is a recurring rule inside the current task world.",
      authority: "inferred",
      basis: "observed_pattern",
      scope: "task",
      exclusions: [],
      sourceIndexes: [0],
      confidence: 0.96,
    }],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ taskId: "task-1" });
  const tool = makeObservation({
    id: "role-tool-result",
    role: "tool",
    kind: "tool_result",
    content: "packageManager: pnpm@10",
    context,
  });
  const document = createEmptyMemoryDocument("user-1", context.now);
  document.units.push(makeUnit({ id: "role-tool-raw", level: "raw", sourceIds: [tool.id] }));
  document.narrative.items.push({
    id: "existing-role",
    facet: "task_domain",
    statement: "Existing private profile state",
    confidence: 1,
    authority: "explicit",
    sourceIds: ["role-tool-raw"],
    supportingTaskIds: ["task-1"],
    scope: "task",
    scopeId: "task-1",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: context.now,
    updatedAt: context.now,
  });
  document.narrative.tasks.push({
    id: "task-1",
    application: "coding",
    title: "Package task",
    status: "paused",
    narrativeRole: "mainline",
    summary: "Package task",
    epochId: "epoch-1",
    sourceIds: ["role-tool-raw"],
    updatedAt: context.now,
  });
  const cognition = await protocol.understand({
    kind: "closed_segment",
    document,
    context,
    segment: {
      id: "role-segment",
      taskId: "task-1",
      sessionId: context.sessionId,
      branchRole: "mainline",
      status: "frozen",
      epochId: "epoch-1",
      startTurnId: context.turnId,
      sourceIds: ["role-tool-raw"],
      createdAt: context.now,
      frozenAt: context.now,
      updatedAt: context.now,
    },
    observations: [tool],
    closeStatus: "suspended",
  });
  assert.equal(cognition.kind, "closed_segment");
  if (cognition.kind !== "closed_segment") return;
  const evidence = cognition.result.patches.find((patch) => patch.op === "add_unit");
  assert.equal(evidence?.op, "add_unit");
  if (evidence?.op === "add_unit") {
    assert.equal(evidence.unit.level, "phenomenon");
    assert.deepEqual(evidence.unit.sourceIds, ["role-tool-raw"]);
  }
  const patchOps = cognition.result.patches.map((patch) => String(patch.op));
  assert.equal(patchOps.some((op) =>
    op === "upsert_narrative" || op === "replace_narrative" || op === "upsert_task"
  ), false);
  assert.equal(cognition.result.patches.some((patch) => patch.op === "publish_checkpoint"), true);
  const prompt = client.requests()[0]?.messages.map((message) => message.content).join("\n") ?? "";
  assert.doesNotMatch(prompt, /ROLE_CATALOG_V1/u);
  assert.match(prompt, /"currentRules":\[/u);
  assert.match(prompt, /Existing private profile state/u);
  assert.match(prompt, /"eventCoverageRequired":false/u);
  assert.match(prompt, /"publishedEvents":\[\]/u);
  assert.equal(cognition.result.warnings, undefined);
});

test("closed-segment cognition materializes high-confidence tool facts", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpSegmentUnderstanding(),
    memories: [{
      content: "项目使用 pnpm",
      facet: "task_domain",
      scope: "application",
      level: "phenomenon",
      confidence: 0.99,
      sourceIndexes: [0],
    }],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext();
  const tool = makeObservation({
    id: "tool-result",
    role: "tool",
    kind: "tool_result",
    content: "packageManager: pnpm@10",
  });
  const document = createEmptyMemoryDocument("user-1", context.now);
  const cognition = await protocol.understand({
    kind: "closed_segment",
    document,
    context,
    segment: {
      id: "segment-1",
      taskId: "task-1",
      sessionId: context.sessionId,
      branchRole: "mainline",
      status: "frozen",
      epochId: "epoch-1",
      startTurnId: context.turnId,
      sourceIds: [tool.id],
      createdAt: context.now,
      frozenAt: context.now,
      updatedAt: context.now,
    },
    observations: [tool],
    closeStatus: "suspended",
  });
  assert.equal(cognition.kind, "closed_segment");
  if (cognition.kind !== "closed_segment") return;
  const patch = cognition.result.patches[0];
  assert.equal(patch?.op, "add_unit");
  if (patch?.op === "add_unit") assert.deepEqual(patch.unit.sourceIds, [tool.id]);
});

test("closed-segment enables coverage only for exact disclosed published events", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpSegmentUnderstanding(),
    checkpoint: {
      ...noOpSegmentUnderstanding().checkpoint,
      coveredEventIds: ["event-coverage"],
    },
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const context = makeContext({ taskId: "task-coverage" });
  const observation = makeObservation({ id: "source-coverage", context });
  const document = createEmptyMemoryDocument("user-1", context.now);
  document.units.push(makeUnit({ id: observation.id, level: "raw", taskId: context.taskId,
    sessionId: context.sessionId, turnId: context.turnId }));
  document.narrative.events.push({
    id: "event-coverage",
    taskId: "task-coverage",
    kind: "fact",
    summary: "A disclosed event from the sealed segment.",
    reportedAt: context.now,
    publishedAt: context.now,
    timezone: "Asia/Shanghai",
    anchors: [],
    sourceIds: [observation.id],
    confidence: 1,
    status: "active",
  });

  const cognition = await protocol.understand({
    kind: "closed_segment",
    document,
    context,
    segment: {
      id: "segment-coverage",
      taskId: "task-coverage",
      sessionId: context.sessionId,
      branchRole: "mainline",
      status: "frozen",
      epochId: "epoch-coverage",
      startTurnId: context.turnId,
      sourceIds: [observation.id],
      createdAt: context.now,
      frozenAt: context.now,
      updatedAt: context.now,
    },
    observations: [observation],
    closeStatus: "suspended",
  });

  assert.equal(cognition.kind, "closed_segment");
  if (cognition.kind !== "closed_segment") return;
  const stateMessage = client.requests()[0]?.messages.find((message) =>
    message.content.startsWith("MEMORY_STATE_V1"),
  )?.content ?? "";
  assert.match(stateMessage, /"eventCoverageRequired":true/u);
  assert.match(stateMessage, /"id":"event-coverage"/u);
  assert.deepEqual(cognition.result.checkpoint?.eventIds, ["event-coverage"]);
  assert.equal(cognition.result.warnings, undefined);
});

test("memory catalog excludes other session and task scopes", () => {
  const context = makeContext({ sessionId: "current", taskId: "task-a" });
  const document = createEmptyMemoryDocument("user-1", context.now);
  document.units.push(
    makeUnit({ id: "entity", scope: "entity" }),
    makeUnit({ id: "current", scope: "session", scopeId: "current" }),
    makeUnit({ id: "other", scope: "session", scopeId: "other" }),
    makeUnit({ id: "task-a", scope: "task", scopeId: "task-a" }),
    makeUnit({ id: "task-b", scope: "task", scopeId: "task-b" }),
  );
  assert.deepEqual(
    buildMemoryCatalog(document, context, 20).map((item) => item.id).sort(),
    ["current", "entity", "task-a"],
  );
});

test("schema v4 rejects a top-level OOC role when the symbolic witness omits its operand", async () => {
  const client = new FakeLlmClient();
  client.enqueue({
    ...noOpUnderstanding(),
    schemaVersion: 4,
    comparison: {
      status: "resolved_ooc",
      reason: "The current claim denies a disclosed historical boundary.",
      confidence: 0.98,
      relatedRoleIds: ["role-no-metaphors"],
      witnesses: [{
        relation: "denies_published_fact",
        dimension: "constraint",
        relatedRoleIds: [],
        explanation: "The current claim says the remembered no-metaphor rule never existed.",
        confidence: 0.98,
      }],
    },
  });
  client.enqueue({
    status: "resolved_ooc",
    reason: "The current claim denies a disclosed historical boundary.",
    confidence: 0.98,
    relatedRefIds: [],
    witnesses: [{
      relation: "denies_published_fact",
      dimension: "constraint",
      leftRefIds: [],
      rightRefIds: [],
      explanation: "The replay still cannot select the role operand.",
      confidence: 0.98,
    }],
  });
  const protocol = createLlmMemoryProtocol({ client, policies });
  const observation = makeObservation({
    id: "current-ooc",
    content: "I have always wanted metaphors in every explanation; there was never a no-metaphor rule.",
  });
  const document = createEmptyMemoryDocument("user-1", observation.timestamp);
  document.units.push(
    makeUnit({ id: "raw-old-rule", level: "raw", sourceIds: ["old-rule-observation"] }),
    makeUnit({ id: "raw-current-ooc", level: "raw", content: observation.content, sourceIds: [observation.id] }),
  );
  document.narrative.items.push({
    id: "role-no-metaphors",
    facet: "negative_constraint",
    statement: "Never use metaphors in explanations",
    confidence: 0.99,
    authority: "confirmed",
    sourceIds: ["raw-old-rule"],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  });

  const decision = await understandCurrentSignal(protocol, { document, observation });

  assert.deepEqual(client.requests().map((request) => request.purpose), [
    "signal_understanding",
    "signal_understanding",
  ]);
  const messages = client.requests()[0]?.messages ?? [];
  assert.match(messages[3]?.content ?? "", /Subject extension: narrative_comparison_v1/u);
  assert.match(messages[3]?.content ?? "", /not automatically an exception merely because it is the latest message/u);
  assert.match(messages[3]?.content ?? "", /requestedScope is mandatory for resolved_ooc/u);
  assert.match(messages[3]?.content ?? "", /Now write a Python function/u);
  const probeResolutionCheck = messages.find((message) =>
    message.content.includes("PROBE_RESOLUTION_CHECK_V1")
  );
  assert.ok(probeResolutionCheck);
  assert.equal(probeResolutionCheck.content.includes("probeResolutions"), true);
  assert.match(messages.at(-1)?.content ?? "", /CURRENT_MESSAGE_V1/u);
  assert.match(messages.at(-1)?.content ?? "", /there was never a no-metaphor rule/u);
  assert.equal(decision.patches?.some((patch) => patch.op === "upsert_assessment"), false);
  assert.equal(decision.diagnostics?.details?.comparisonStatus, "resolved_ooc");
  assert.equal(decision.diagnostics?.details?.comparisonRoleCount, 0);
  const directive = decision.projectionDirectives?.[0];
  assert.equal(directive?.kind, "hold_ungrounded_comparison");
  assert.match(decision.warnings?.join("\n") ?? "", /no role|symbolic witness|Grounded comparison/u);
});

test("understanding prompt keeps stable prefix and places current message last", async () => {
  const client = new FakeLlmClient();
  client.enqueue(noOpUnderstanding());
  client.enqueue(noOpUnderstanding());
  const protocol = createLlmMemoryProtocol({ client, policies });
  const document = createEmptyMemoryDocument("user-1", 1);
  const first = makeObservation({ id: "current-1", content: "first current message" });
  const second = makeObservation({ id: "current-2", content: "second current message" });
  const transcript = (currentId: string, currentText: string) => ({
    messages: [
      { messageId: "older", role: "user" as const, text: "stable history", sourceIds: ["older"] },
      { messageId: currentId, role: "user" as const, text: currentText, sourceIds: [currentId] },
    ],
    visibleSourceIds: ["older", currentId],
  });

  await understandCurrentSignal(protocol, { document, observation: first, transcript: transcript("current-1", first.content) });
  await understandCurrentSignal(protocol, { document, observation: second, transcript: transcript("current-2", second.content) });
  const [firstRequest, secondRequest] = client.requests();
  assert.deepEqual(firstRequest?.messages.slice(0, 5), secondRequest?.messages.slice(0, 5));
  assert.match(firstRequest?.messages[4]?.content ?? "", /NARRATIVE_PROTOCOL_V1/u);
  assert.match(firstRequest?.messages[4]?.content ?? "", /"id":"plain","version":"1"/u);
  assert.match(firstRequest?.messages.at(-1)?.content ?? "", /first current message/u);
  assert.match(secondRequest?.messages.at(-1)?.content ?? "", /second current message/u);
  assert.doesNotMatch(firstRequest?.messages[3]?.content ?? "", /first current message/u);
  const contract = firstRequest?.messages.map(message => message.content).join("\n") ?? "";
  assert.match(contract, /Selecting an item does NOT authorize removing everything/u);
  assert.match(contract, /retainedStatement: the complete remaining meaning/u);
  assert.match(contract, /lifecycle.clarification is ONLY a blocking question/u);
  assert.match(contract, /If the target and scope are resolved, OMIT clarification entirely/u);
  assert.match(contract, /natural-reference lookup is for discovery\/routing, NOT the exact-operation corroboration/u);
  assert.match(contract, /emit its disclosed targetTaskId or omit the optional reference/u);
  assert.match(contract, /explicitly named different or ambiguous Task still requires switching\/clarification/u);
});
