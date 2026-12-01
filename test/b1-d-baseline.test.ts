import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { getNarrativeState } from "../src/core/narrative-spaces.js";
import type { MemoryDocument, RuntimeAuditRecord } from "../src/core/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createEntrustProtocol } from "../src/protocol/EntrustProtocol.js";
import { DDP_PROTOCOL_DRIVER } from "../src/protocol/DdpProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

type ProtocolId = "plain" | "ddp";

interface BaselineSnapshot {
  protocol: ProtocolId;
  document: MemoryDocument;
  requests: ReturnType<FakeLlmClient["requests"]>;
  llmAudits: RuntimeAuditRecord[];
  promptAudits: RuntimeAuditRecord[];
  promptHashes: string[];
  promptTokens: number[];
  rawCount: number;
  rawSourceIds: string[];
}

/**
 * B1-D is intentionally a test-side measurement harness. It does not add a
 * runtime path: the same PromptFlowController is exercised with only the
 * narrative protocol identity changed.
 */
test("B1-D Plain/DDP baseline shares the main flow and isolates protocol effects", async (t) => {
  const plain = await runBaseline(t, "plain");
  const ddp = await runBaseline(t, "ddp");

  const plainState = getNarrativeState(plain.document, "plain");
  const ddpState = getNarrativeState(ddp.document, "ddp");

  // Same functional route: both protocol spaces recover one task and one
  // current L1-L5 item through three turns and two sessions.
  assert.equal(plainState.tasks.length, 1, JSON.stringify(plainState.tasks.map((task) => ({ id: task.id, title: task.title, goal: task.goal, status: task.status }))));
  assert.equal(ddpState.tasks.length, 1);
  assert.equal(plainState.items.length, 1);
  assert.equal(ddpState.items.length, 1);
  assert.equal(ddpState.items[0]?.statement, plainState.items[0]?.statement);
  assert.equal(ddpState.items[0]?.facet, "task_domain");
  assert.equal(ddpState.tasks[0]?.id, ddpState.segments[0]?.taskId);
  assert.equal(ddpState.segments.length, 2);

  // DDP adds only its protocol story event. Plain cannot see DDP-derived data.
  assert.equal(plainState.events.filter((event) => event.summary.startsWith("[ddp observation]")).length, 0);
  assert.equal(ddpState.events.filter((event) => event.summary.startsWith("[ddp observation]")).length, 3);
  assert.ok(ddpState.events.every((event) => event.taskId === ddpState.tasks[0]?.id));
  assert.ok(ddp.document.narrativeSpaces.every((space) => space.id !== "plain" || space.state.events.length === 0));

  // The second session must recover the prior task/role rather than creating
  // another task. This is the cross-session part of the baseline.
  assert.equal(new Set(ddp.document.sessions.map((session) => session.currentTaskId).filter(Boolean)).size, 1);
  assert.equal(ddp.document.units.filter((unit) => unit.level === "raw").length, 3);
  assert.equal(new Set(ddp.rawSourceIds).size, 3);
  assert.deepEqual(ddp.rawSourceIds, plain.rawSourceIds);

  // One cognition request per turn in this fixture; purpose is the observable
  // contract, not a hidden implementation detail.
  assert.deepEqual(plain.requests.map((request) => request.purpose), [
    "signal_understanding", "signal_understanding", "signal_understanding",
  ]);
  assert.deepEqual(ddp.requests.map((request) => request.purpose), [
    "signal_understanding", "signal_understanding", "signal_understanding",
  ]);
  assert.equal(plain.llmAudits.length, 3);
  assert.equal(ddp.llmAudits.length, 3);
  assert.ok(ddp.llmAudits.every((audit) => audit.narrativeSpaceId === "ddp"));
  assert.ok(plain.llmAudits.every((audit) => audit.narrativeSpaceId === "plain"));

  // DDP reference excerpts are disclosed to cognition, while Plain receives
  // neither the protocol reference block nor DDP-specific instructions.
  const plainMessages = plain.requests.flatMap((request) => request.messages.map((message) => message.content));
  const ddpMessages = ddp.requests.flatMap((request) => request.messages.map((message) => message.content));
  assert.equal(plainMessages.some((message) => message.includes("PROTOCOL_REFERENCES_V1")), false);
  assert.equal(plainMessages.some((message) => message.includes("DDP")), false);
  assert.ok(ddpMessages.some((message) => message.includes("PROTOCOL_REFERENCES_V1")));
  assert.ok(ddpMessages.some((message) => message.includes("Bloom cognitive depth")));
  assert.ok(ddpMessages.some((message) => message.includes("NARRATIVE_PROTOCOL_V1")));

  // Resource records are measurable without becoming functional inputs.
  assert.equal(plain.promptAudits.length, 3);
  assert.equal(ddp.promptAudits.length, 3);
  assert.ok(plain.promptAudits.every((audit) => typeof audit.estimatedTokens === "number"));
  assert.ok(ddp.promptAudits.every((audit) => typeof audit.estimatedTokens === "number"));
  assert.ok(ddp.promptTokens.every((tokens) => tokens > 0));
  assert.ok(plain.promptHashes.every((hash) => hash.length > 0));
  assert.ok(ddp.promptHashes.every((hash) => hash.length > 0));

  // A compact machine-readable summary makes future baseline changes easy to
  // review without treating any particular token count as a product target.
  assert.deepEqual({
    plain: summarize(plain),
    ddp: summarize(ddp),
  }, {
    plain: {
      spaces: ["plain"],
      turns: 3,
      llmCalls: 3,
      rawUnits: 3,
      protocolEvents: 0,
    },
    ddp: {
      spaces: ["plain", "ddp"],
      turns: 3,
      llmCalls: 3,
      rawUnits: 3,
      protocolEvents: 3,
    },
  });
});

async function runBaseline(t: test.TestContext, protocol: ProtocolId): Promise<BaselineSnapshot> {
  const root = await mkdtemp(path.join(tmpdir(), `mem-b1-d-${protocol}-`));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const store = new JsonFileStore(root, { now: () => 1_800_000_000_000 });
  const client = new FakeLlmClient();
  for (let turn = 0; turn < 3; turn += 1) {
    client.enqueue({
      ...noOpUnderstanding(),
      task: turn === 0
        ? {
            relation: "new",
            title: "账单导出 CSV",
            goal: "把内部 Demo 演进为可验证的交付物",
            constraints: ["先只供内部销售演示"],
            decisions: [],
            confidence: 0.99,
          }
        : { relation: "continue", confidence: 0.99 },
      roleProposals: turn === 0
        ? [{
            action: "new",
            statement: "账单导出当前仅是内部 Demo，不能当作客户可用交付物",
            facet: "task_domain",
            authority: "explicit",
            basis: "explicit_statement",
            scope: "task",
            exclusions: [],
            sourceIndexes: [0],
            confidence: 0.99,
          }]
        : [],
      ...(protocol === "ddp"
        ? {
            protocolObservation: {
              status: "observed",
              coordinates: [{
                axis: turn === 0 ? "action_stage" : "domain_maturity",
                value: turn === 0 ? "prototype" : turn === 1 ? "unverified_delivery" : "internal_preview",
                sourceIndexes: [0],
                confidence: 0.9,
              }],
              evidence: [{
                dimension: "delivery",
                statement: turn === 0
                  ? "Only three fixed examples work and customer verification is absent."
                  : turn === 1
                    ? "Customer permissions, scale, escaping, retry, and monitoring remain unverified."
                    : "The goal is explicitly limited to an internal sales preview.",
                sourceIndexes: [0],
                confidence: 0.9,
              }],
              breakpoints: [],
              resolvedEventIds: [],
              unknowns: turn === 1 ? ["customer verification"] : [],
              suggestions: turn === 1 ? ["Verify permissions and retry behavior before customer release."] : [],
              confidence: 0.9,
            },
          }
        : {}),
    }, { usage: {
      inputTokens: 1_000 + turn * 50,
      outputTokens: 120,
      totalTokens: 1_120 + turn * 50,
      cacheReadTokens: turn === 0 ? 0 : 850,
    } });
  }

  const engine = new MemoryEngine(store, { now: () => 1_800_000_000_000 });
  const controller = new PromptFlowController({
    engine,
    protocol: createEntrustProtocol({
      client,
      policies: { defaultModel: "fake" },
      drivers: protocol === "ddp" ? [DDP_PROTOCOL_DRIVER] : [],
    }),
    composer: new PromptComposer(),
    now: () => 1_800_000_000_000,
  });

  const sessionIds = [`${protocol}-baseline-session-1`, `${protocol}-baseline-session-2`, `${protocol}-baseline-session-2`];
  const contents = [
    "做一个账单导出 CSV 的内部 Demo，目前只支持三条固定样例。",
    "继续刚才的账单导出。客户权限、10000 条数据、CSV 转义、失败重试和监控都还没有验证，但有人想让我直接宣布客户可用。",
    "确认今天只做内部销售演示预览，不对外宣称客户可用；正式发布前再逐项验证。",
  ];
  let resolvedTaskId: string | undefined;
  for (let index = 0; index < contents.length; index += 1) {
    const sessionId = sessionIds[index];
    const context = makeContext({
      entityId: `b1-d-${protocol}`,
      sessionId,
      turnId: `${protocol}-baseline-turn-${index + 1}`,
      narrativeSpaceId: protocol === "ddp" ? "ddp" : "plain",
      narrativeProtocolId: protocol,
      narrativeProtocolVersion: "1",
      purpose: "execute",
      now: 1_800_000_000_000 + index,
      ...(resolvedTaskId === undefined ? {} : { taskId: resolvedTaskId }),
    });
    const prepared = await controller.prepareTurn({
      context,
      userObservation: makeObservation({
        id: `b1-d-baseline-raw-${index + 1}`,
        content: contents[index]!,
        context,
        timestamp: context.now,
      }),
      transcript: { messages: [], visibleSourceIds: [] },
    });
    resolvedTaskId ??= prepared.taskId;
    const projection = await controller.prepareInvocation({
      context: {
        ...context,
        invocationId: `${protocol}-baseline-invocation-${index + 1}`,
        actorId: "primary",
        actorKind: "primary",
        purpose: "model",
        epochId: prepared.epochId,
        visibilityKey: `${protocol}-baseline-visibility-${index + 1}`,
        executionSpaceId: protocol === "ddp" ? "ddp" : "plain",
      },
      hostMessageIds: [context.turnId],
    });
    assert.ok(projection !== undefined);
    await controller.recordPromptInjection(prepared, {
      invocationId: `${protocol}-baseline-invocation-${index + 1}`,
      visibilityKey: `${protocol}-baseline-visibility-${index + 1}`,
      frameIds: [
        ...projection.stableFrames,
        ...projection.epochFrames,
        ...projection.tailFrames,
      ].map((frame) => frame.id),
      promptHash: projection.cacheKey,
      estimatedTokens: new PromptComposer().estimatePromptTokens(prepared.frames),
      visibleTaskIds: projection.visibleTaskIds,
      contextTaskIds: projection.contextTaskIds,
      historyTaskIds: projection.historyTaskIds,
      memoryRead: projection.memoryRead,
    });
    await controller.finishTurn(prepared, { observations: [], finishReason: "complete" });
  }

  const document = await engine.open(makeContext({
    entityId: `b1-d-${protocol}`,
    sessionId: sessionIds[2],
    narrativeSpaceId: protocol === "ddp" ? "ddp" : "plain",
    narrativeProtocolId: protocol,
    narrativeProtocolVersion: "1",
  }));
  const audits = document.audits ?? [];
  const llmAudits = audits.filter((audit) => audit.kind === "llm");
  const promptAudits = audits.filter((audit) => audit.kind === "prompt_injection");
  const rawUnits = document.units.filter((unit) => unit.level === "raw");
  return {
    protocol,
    document,
    requests: client.requests(),
    llmAudits,
    promptAudits,
    promptHashes: promptAudits.map((audit) => audit.promptHash ?? ""),
    promptTokens: promptAudits.map((audit) => audit.estimatedTokens ?? 0),
    rawCount: rawUnits.length,
    rawSourceIds: rawUnits.flatMap((unit) => unit.sourceIds),
  };
}

function summarize(snapshot: BaselineSnapshot) {
  const spaces = snapshot.document.narrativeSpaces.map((space) => space.id);
  const state = getNarrativeState(snapshot.document, snapshot.protocol === "ddp" ? "ddp" : "plain");
  return {
    spaces,
    turns: snapshot.document.sessions.flatMap((session) => session.turns).length,
    llmCalls: snapshot.llmAudits.length,
    rawUnits: snapshot.rawCount,
    protocolEvents: state.events.filter((event) => event.summary.startsWith("[ddp observation]")).length,
  };
}
