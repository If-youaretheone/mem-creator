import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import type {
  MemoryDocument,
  MemoryFacet,
  MemoryPatch,
  NarrativeItem,
  Observation,
  TaskState,
  TurnContext,
} from "../src/core/types.js";
import { createLLMClient, loadConfig } from "../src/ConfigLoader.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import type {
  MemoryProtocol,
  ProtocolDecision,
  ProtocolDiagnostics,
  ProtocolTranscriptMessage,
} from "../src/protocol/MemoryProtocol.js";
import type { MemoryStore } from "../src/storage/MemoryStore.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { understandCurrentSignal } from "./helpers.js";

const enabled = process.env.MEM_MODULE_REAL_LLM_TEST === "1";
const caseFilter = process.env.MEM_MODULE_PLAIN_BENCH_FILTER?.trim();
const flowsOnly = process.env.MEM_MODULE_PLAIN_BENCH_FLOWS_ONLY === "1";
const runtimeOnly = process.env.MEM_MODULE_PLAIN_BENCH_RUNTIME_ONLY === "1";
const baseTime = Date.parse("2026-07-29T10:00:00+08:00");

const LEVELS: Readonly<Record<MemoryFacet, string>> = {
  long_term_preference: "L1",
  stage_state: "L2",
  task_domain: "L3",
  transfer_preference: "L4",
  negative_constraint: "L5",
};

interface SemanticCase {
  id: string;
  message: string;
  expected: MemoryFacet[];
  forbidden?: MemoryFacet[];
  task?: boolean;
  entityId?: string;
  requestTime?: number;
  expectedExpiry?: number;
}

const semanticCases: SemanticCase[] = [
  {
    id: "protagonist-default",
    message: "以后和我讨论方案时，我通常希望你先给结论，再展开关键依据。",
    expected: ["long_term_preference"],
    forbidden: ["task_domain", "transfer_preference", "negative_constraint"],
  },
  {
    id: "bounded-chapter",
    message: "从今天到 2026 年 8 月 12 日，我处在发布冲刺期，这段时间先以降低变更风险为主。",
    expected: ["stage_state"],
    forbidden: ["long_term_preference", "task_domain"],
  },
  {
    id: "natural-phase-month-end",
    message: "最近心情比较一般，没有耐心看太学术化的词汇，这段时间在本空间所有任务里告诉我内容时句式简洁一点，截止本月底。",
    expected: ["stage_state"],
    forbidden: ["long_term_preference", "task_domain"],
    entityId: "manual-first-20261028-103504",
    requestTime: Date.parse("2026-11-10T16:36:04+08:00"),
    expectedExpiry: Date.parse("2026-12-01T00:00:00+08:00"),
  },
  {
    id: "local-story-rule",
    message: "在雾港密码这个任务里，密码必须恰好四个字符。",
    expected: ["task_domain"],
    forbidden: ["long_term_preference", "transfer_preference"],
    task: true,
  },
  {
    id: "transferable-method",
    message: "我已经形成一种跨项目的排障方法：先复现并记录证据，再讨论修复方案；换项目也沿用它。",
    expected: ["transfer_preference"],
    forbidden: ["task_domain", "stage_state"],
  },
  {
    id: "rejected-path",
    message: "我明确拒绝用虚构的测试结果推动决策；没有实际测量时必须直接说明尚未测量。",
    expected: ["negative_constraint"],
    forbidden: ["task_domain", "stage_state"],
  },
  {
    id: "positive-definition-boundary",
    message: "默认保持简洁，只保留理解结论所必需的依据。",
    expected: ["long_term_preference"],
    forbidden: ["negative_constraint"],
  },
  {
    id: "one-call-exception",
    message: "这次请详细解释，但我平时的默认表达偏好不变。",
    expected: [],
  },
  {
    id: "ordinary-invocation",
    message: "给我一个把字符串列表转换成大写的 TypeScript 函数，只输出代码。",
    expected: [],
  },
  {
    id: "same-words-local-rule",
    message: "在当前的代码生成任务中，后续每次交付都只输出代码；这是这个任务的验收规则。",
    expected: ["task_domain"],
    forbidden: ["long_term_preference"],
    task: true,
  },
  {
    id: "compound-profile",
    message: "以后给我测试结论时先列出证据；我不接受把没有运行过的测试写成已经通过。",
    expected: ["long_term_preference", "negative_constraint"],
    forbidden: ["task_domain"],
  },
  {
    id: "temporary-task-request",
    message: "先帮我快速看一下这个函数，这一轮只指出最严重的一个问题。",
    expected: [],
  },
  {
    id: "task-world-choice",
    message: "在纸桥发布任务里，我们把可回滚性当作验收标准，即使实现更慢也不能省略回滚方案。",
    expected: ["task_domain"],
    forbidden: ["long_term_preference", "stage_state"],
    task: true,
  },
];

test("Plain real-model semantic matrix classifies current-profile roles", {
  skip: !enabled || flowsOnly || runtimeOnly,
  timeout: 600_000,
}, async () => {
  const protocol = realProtocol();
  const results: Array<Record<string, unknown>> = [];
  let passed = 0;
  const selectedCases = caseFilter === undefined
    ? semanticCases
    : semanticCases.filter((scenario) => scenario.id === caseFilter);
  assert.ok(selectedCases.length > 0, `Unknown MEM_MODULE_PLAIN_BENCH_FILTER '${caseFilter ?? ""}'`);

  for (const [index, scenario] of selectedCases.entries()) {
    const harness = createHarness(scenario.entityId ?? `plain-matrix-${scenario.id}`, index * 10_000);
    if (scenario.requestTime !== undefined) harness.now = scenario.requestTime - 1_000;
    const taskId = scenario.task ? `task-${scenario.id}` : undefined;
    if (taskId !== undefined) harness.document.narrative.tasks.push(makeTask(taskId, scenario.id));
    const turn = await runTurn(harness, protocol, scenario.message, {
      sessionId: `session-${scenario.id}`,
      ...(taskId === undefined ? {} : { taskId }),
    });
    const roles = currentRoles(harness.document);
    const publishedFacets = new Set(
      roles.filter((item) => item.status === "published").map((item) => item.facet),
    );
    const facets = new Set(roles.map((item) => item.facet));
    const missing = scenario.expected.filter((facet) => !publishedFacets.has(facet));
    const forbidden = (scenario.forbidden ?? []).filter((facet) => facets.has(facet));
    const unexpected = scenario.expected.length === 0 ? [...facets] : [];
    const expiryOk = scenario.expectedExpiry === undefined || roles.some((item) =>
      item.facet === "stage_state" && item.status === "published" && item.expiresAt === scenario.expectedExpiry &&
      item.adoptionHold === undefined);
    const ok = turn.decision.diagnostics?.status === "ok" && expiryOk &&
      missing.length === 0 && forbidden.length === 0 && unexpected.length === 0;
    if (ok) passed += 1;
    results.push({
      id: scenario.id,
      ok,
      message: scenario.message,
      expected: scenario.expected.map(levelName),
      missing: missing.map(levelName),
      forbidden: forbidden.map(levelName),
      unexpected: unexpected.map(levelName),
      ...(scenario.expectedExpiry === undefined ? {} : { expiryOk, expectedExpiry: scenario.expectedExpiry }),
      roles: summarizeRoles(roles),
      calls: diagnosticCalls(turn.decision.diagnostics),
      warnings: turn.decision.warnings ?? [],
    });
  }

  const score = passed / selectedCases.length;
  console.log("=== Plain L1-L5 semantic matrix ===");
  console.log(JSON.stringify({ passed, total: selectedCases.length, score, results }, null, 2));
  assert.ok(score >= 0.95, `Plain semantic matrix score ${(score * 100).toFixed(1)}% is below 95%`);
});

test("Plain real-model profile evolves across turns and sessions", {
  skip: !enabled || caseFilter !== undefined || runtimeOnly,
  timeout: 600_000,
}, async () => {
  const protocol = realProtocol();
  const flowResults: Array<Record<string, unknown>> = [];

  const update = createHarness("plain-flow-supersede", 100_000);
  update.document.narrative.tasks.push(makeTask("task-mist-harbor", "雾港密码"));
  const updateTurns = [];
  updateTurns.push(await runTurn(update, protocol, "在雾港密码任务里，密码必须恰好四个字符。", {
    sessionId: "mist-a",
    taskId: "task-mist-harbor",
  }));
  updateTurns.push(await runTurn(update, protocol, "继续雾港密码任务。现在把这个任务的密码规则改为八个字符，原来的四字符规则不再生效。", {
    sessionId: "mist-b",
    taskId: "task-mist-harbor",
  }));
  const updateRoles = currentRoles(update.document);
  const updateL3 = updateRoles.filter((item) => item.facet === "task_domain");
  const updateOk = updateL3.length === 1 && /八|8/u.test(updateL3[0]?.statement ?? "") &&
    !/四|4/u.test(updateL3[0]?.statement ?? "");
  flowResults.push({
    id: "cross-session-same-layer-update",
    ok: updateOk,
    roles: summarizeRoles(updateRoles),
    turns: updateTurns.map(summarizeTurn),
  });

  const reframe = createHarness("plain-flow-reframe", 200_000);
  reframe.document.narrative.tasks.push(makeTask("task-review", "双方案评审"));
  const reframeTurns = [];
  reframeTurns.push(await runTurn(reframe, protocol, "在双方案评审任务里，每次先给我两个可行方案，再一起选择。", {
    sessionId: "review-a",
    taskId: "task-review",
  }));
  reframeTurns.push(await runTurn(reframe, protocol, "我确认这不是双方案评审任务的特例，而是我长期的协作方式：以后处理任何项目都先给两个方案再选择。", {
    sessionId: "review-b",
    taskId: "task-review",
  }));
  const reframeRoles = currentRoles(reframe.document);
  const reframedL1 = reframeRoles.filter((item) => item.facet === "long_term_preference");
  const reframeOk = reframedL1.length === 1 &&
    reframeRoles.filter((item) => item.facet === "task_domain").length === 0 &&
    /长期|以后|任何|所有/u.test(reframedL1[0]?.statement ?? "") &&
    !/双方案评审任务里/u.test(reframedL1[0]?.statement ?? "");
  flowResults.push({
    id: "cross-session-L3-to-L1-reframe",
    ok: reframeOk,
    roles: summarizeRoles(reframeRoles),
    turns: reframeTurns.map(summarizeTurn),
  });

  const accumulation = createHarness("plain-flow-accumulation", 300_000);
  accumulation.document.narrative.tasks.push(
    makeTask("task-investigate-a", "第一个排障任务"),
    makeTask("task-investigate-b", "第二个排障任务"),
  );
  const accumulationTurns = [];
  accumulationTurns.push(await runTurn(accumulation, protocol, "在第一个排障任务里，固定规则是：先复现并保存证据，再分析原因。", {
    sessionId: "investigate-a",
    taskId: "task-investigate-a",
  }));
  const localL3Formed = currentRoles(accumulation.document).some((item) =>
    item.status === "published" &&
    item.facet === "task_domain" &&
    item.scopeId === "task-investigate-a" &&
    /复现.*证据.*分析/u.test(item.statement)
  );
  accumulationTurns.push(await runTurn(
    accumulation,
    protocol,
    "第一个排障任务里的“先复现并保存证据，再分析原因”不是局部规则；它已经在另一个项目验证。现在把它确定为跨项目方法，换项目也继续使用。",
    { sessionId: "investigate-b", taskId: "task-investigate-b" },
  ));
  const accumulationRoles = currentRoles(accumulation.document);
  const accumulationOk = localL3Formed &&
    accumulationRoles.some((item) => item.facet === "transfer_preference") &&
    !accumulationRoles.some((item) =>
      item.facet === "task_domain" && /复现.*分析/u.test(item.statement)
    );
  flowResults.push({
    id: "multi-turn-cross-session-L4",
    ok: accumulationOk,
    roles: summarizeRoles(accumulationRoles),
    turns: accumulationTurns.map(summarizeTurn),
  });

  const noMemory = createHarness("plain-flow-no-memory", 400_000);
  await runTurn(noMemory, protocol, "把这个标题改短一点。", { sessionId: "ordinary-a" });
  await runTurn(noMemory, protocol, "这次列三种写法。", { sessionId: "ordinary-a" });
  await runTurn(noMemory, protocol, "第二种不错，接着写正文。", { sessionId: "ordinary-b" });
  const noMemoryRoles = currentRoles(noMemory.document);
  const noMemoryOk = noMemoryRoles.length === 0;
  flowResults.push({ id: "multi-turn-no-lasting-role", ok: noMemoryOk, roles: summarizeRoles(noMemoryRoles) });

  const passed = flowResults.filter((result) => result.ok === true).length;
  console.log("=== Plain L1-L5 evolution flows ===");
  console.log(JSON.stringify({ passed, total: flowResults.length, flowResults }, null, 2));
  assert.equal(passed, flowResults.length, "At least one Plain profile evolution flow failed");
});

test("Plain real PromptFlow grounds a named task before cross-session L3 evolution", {
  skip: !enabled || caseFilter !== undefined,
  timeout: 300_000,
}, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-plain-real-flow-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  let now = baseTime + 500_000;
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => now });
  const controller = new PromptFlowController({
    engine,
    protocol: realProtocol(),
    composer: new PromptComposer(),
    now: () => now,
  });

  const firstContext = runtimeContext("plain-runtime", "runtime-a", "runtime-turn-a", now);
  const firstObservation = runtimeObservation(
    "runtime-message-a",
    "建立一个虚拟的雾港密码任务。在这个任务里，密码必须恰好四个字符。",
    firstContext,
  );
  const first = await controller.prepareTurn({
    context: firstContext,
    userObservation: firstObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  await controller.finishTurn(first, { observations: [], finishReason: "complete" });
  const taskId = first.taskId;
  assert.ok(taskId !== undefined);
  const afterFirst = await engine.open(firstContext);
  assert.equal(
    afterFirst.narrative.items.some((item) =>
      item.status === "published" && item.facet === "task_domain" && item.scopeId === taskId
    ),
    true,
    JSON.stringify({
      firstRoles: summarizeRoles(currentRoles(afterFirst)),
      firstTurn: summarizeTurn({ decision: first.decision, observation: firstObservation }),
    }),
  );

  now += 10_000;
  const secondContext = runtimeContext("plain-runtime", "runtime-b", "runtime-turn-b", now);
  const secondObservation = runtimeObservation(
    "runtime-message-b",
    "继续雾港密码任务，并把这个任务的密码规则改成八个字符；原来的四字符规则不再生效。",
    secondContext,
  );
  const second = await controller.prepareTurn({
    context: secondContext,
    userObservation: secondObservation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  await controller.finishTurn(second, { observations: [], finishReason: "complete" });
  const afterSecond = await engine.open(secondContext);
  for (const segment of afterSecond.narrative.segments.filter((item) => item.status !== "active")) {
    await controller.awaitConsolidation(segment.id);
  }
  const finalDocument = await engine.open(secondContext);
  const finalL3 = currentRoles(finalDocument).filter((item) =>
    item.status === "published" && item.facet === "task_domain" && item.scopeId === taskId
  );
  console.log("=== Plain end-to-end cross-session L3 ===");
  console.log(JSON.stringify({
    firstTaskId: taskId,
    resumedTaskId: second.taskId,
    roles: summarizeRoles(currentRoles(finalDocument)),
    secondTurn: summarizeTurn({ decision: second.decision, observation: secondObservation }),
  }, null, 2));
  assert.equal(second.taskId, taskId, "The named task must retain identity across sessions");
  assert.equal(finalL3.length, 1, "The current profile must contain one task rule for this position");
  assert.match(finalL3[0]?.statement ?? "", /八|8/u);
  assert.doesNotMatch(finalL3[0]?.statement ?? "", /四|4/u);
});

function realProtocol(): MemoryProtocol {
  const config = loadConfig();
  return createLlmMemoryProtocol({
    client: createLLMClient(config),
    policies: config.llm.policies,
  });
}

interface Harness {
  document: MemoryDocument;
  engine: MemoryEngine;
  now: number;
  turn: number;
  transcript: ProtocolTranscriptMessage[];
}

function createHarness(entityId: string, offset: number): Harness {
  const document = createEmptyMemoryDocument(entityId, baseTime + offset);
  const store: MemoryStore = {
    async load() { return document; },
    async save() {},
    async update(_entityId, mutate) { return mutate(document); },
    async delete() {},
  };
  return {
    document,
    engine: new MemoryEngine(store, { now: () => baseTime + offset }),
    now: baseTime + offset,
    turn: 0,
    transcript: [],
  };
}

async function runTurn(
  harness: Harness,
  protocol: MemoryProtocol,
  content: string,
  options: { sessionId: string; taskId?: string },
): Promise<{ decision: ProtocolDecision; observation: Observation }> {
  harness.turn += 1;
  harness.now += 1_000;
  const context: TurnContext = {
    entityId: harness.document.entityId,
    sessionId: options.sessionId,
    turnId: `turn-${harness.turn}`,
    application: "coding",
    purpose: "dialogue",
    actorKind: "primary",
    narrativeSpaceId: "plain",
    timezone: "Asia/Shanghai",
    now: harness.now,
    ...(options.taskId === undefined ? {} : { taskId: options.taskId }),
  };
  const observation: Observation = {
    id: `message-${harness.turn}`,
    role: "user",
    kind: "message",
    content,
    timestamp: harness.now,
    context,
  };
  harness.engine.appendObservation(harness.document, observation);
  const decision = await understandCurrentSignal(protocol, {
    document: harness.document,
    observation,
    transcript: {
      messages: harness.transcript.slice(-8),
      visibleSourceIds: harness.transcript.flatMap((message) => message.sourceIds),
    },
  });
  const patches: MemoryPatch[] = [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])];
  harness.engine.applyPatches(harness.document, patches);
  validateMemoryDocument(harness.document);
  harness.transcript.push({
    messageId: observation.id,
    role: "user",
    text: content,
    sourceIds: harness.document.units
      .filter((unit) => unit.sourceIds.includes(observation.id))
      .map((unit) => unit.id),
    timestamp: harness.now,
  });
  return { decision, observation };
}

function makeTask(id: string, title: string): TaskState {
  return {
    id,
    application: "coding",
    title,
    status: "active",
    narrativeRole: "mainline",
    summary: title,
    epochId: `epoch-${id}`,
    sourceIds: [],
    updatedAt: baseTime,
  };
}

function runtimeContext(entityId: string, sessionId: string, turnId: string, now: number): TurnContext {
  return {
    entityId,
    sessionId,
    turnId,
    application: "coding",
    purpose: "dialogue",
    actorKind: "primary",
    narrativeSpaceId: "plain",
    timezone: "Asia/Shanghai",
    now,
  };
}

function runtimeObservation(id: string, content: string, context: TurnContext): Observation {
  return { id, role: "user", kind: "message", content, timestamp: context.now, context };
}

function currentRoles(document: MemoryDocument): NarrativeItem[] {
  return document.narrative.items.filter((item) => item.status === "published" || item.status === "candidate");
}

function summarizeRoles(roles: readonly NarrativeItem[]) {
  return roles.map((item) => ({
    level: levelName(item.facet),
    facet: item.facet,
    statement: item.statement,
    status: item.status,
    scope: item.scope,
    scopeId: item.scopeId,
    expiresAt: item.expiresAt,
    exclusions: item.exclusions,
  }));
}

function levelName(facet: MemoryFacet): string {
  return `${LEVELS[facet]}:${facet}`;
}

interface DiagnosticCallSummary {
  purpose: ProtocolDiagnostics["purpose"];
  status: ProtocolDiagnostics["status"];
  inputTokens: number;
  outputTokens: number;
  cacheReadTokens: number;
  durationMs: number;
  errorType?: string;
  details?: Record<string, unknown>;
}

function diagnosticCalls(diagnostics: ProtocolDiagnostics | undefined): DiagnosticCallSummary[] {
  if (diagnostics === undefined) return [];
  const current: DiagnosticCallSummary[] = diagnostics.purpose === undefined ? [] : [{
    purpose: diagnostics.purpose,
    status: diagnostics.status,
    inputTokens: diagnostics.usage?.inputTokens ?? 0,
    outputTokens: diagnostics.usage?.outputTokens ?? 0,
    cacheReadTokens: diagnostics.usage?.cacheReadTokens ?? 0,
    durationMs: diagnostics.durationMs ?? 0,
    ...(diagnostics.errorType === undefined ? {} : { errorType: diagnostics.errorType }),
    ...(diagnostics.details === undefined ? {} : { details: diagnostics.details }),
  }];
  return [
    ...current,
    ...(diagnostics.children ?? []).flatMap((child) => diagnosticCalls(child)),
  ];
}

function summarizeTurn(turn: { decision: ProtocolDecision; observation: Observation }) {
  return {
    message: turn.observation.content,
    calls: diagnosticCalls(turn.decision.diagnostics),
    warnings: turn.decision.warnings ?? [],
  };
}
