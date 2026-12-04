import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import type { MemoryUnit, MemoryView, Observation } from "../src/core/types.js";
import type { MemoryProtocol, ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import { createPlainProtocol } from "../src/protocol/PlainProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { makeContext, makeObservation, understandCurrentSignal } from "./helpers.js";

interface FlowResult {
  rawUnits: MemoryUnit[];
  decision: ProtocolDecision;
  view: MemoryView;
}

test("展示阶段 0 的完整用户记忆流程", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-stage0-flow-"));
  t.after(async () => rm(root, { recursive: true, force: true }));

  const protocol = createPlainProtocol();
  const engine = new MemoryEngine(new JsonFileStore(root), {
    createId: () => "flow-correction-id",
  });

  show("启动", {
    storage: root,
    components: ["MemoryEngine", "PlainProtocol", "JsonFileStore"],
  });

  const remember = makeObservation({
    id: "flow-message-1",
    content: "请记住：默认使用 pnpm",
    context: makeContext({ sessionId: "session-a", turnId: "turn-1" }),
  });
  const remembered = await executeTurn(engine, protocol, remember);
  const memoryId = remembered.decision.patches?.find((patch) => patch.op === "add_unit")?.unit.id;
  assert.ok(memoryId !== undefined);
  show("第 1 轮：保存明确记忆", {
    user: remember.content,
    rawUnitIds: remembered.rawUnits.map((unit) => unit.id),
    protocolAction: "add_unit",
    publishedMemoryId: memoryId,
  });

  const query = makeObservation({
    id: "flow-message-2",
    content: "查询记忆 pnpm",
    context: makeContext({ sessionId: "session-b", turnId: "turn-2", now: remember.context.now + 1 }),
    timestamp: remember.timestamp + 1,
  });
  const recalled = await executeTurn(engine, protocol, query);
  assert.deepEqual(recalled.view.evidence.map((unit) => unit.content), ["默认使用 pnpm"]);
  show("第 2 轮：跨会话召回", {
    user: query.content,
    retrievalQuery: recalled.decision.retrievalQueries?.[0],
    recalled: recalled.view.evidence.map((unit) => ({ id: unit.id, content: unit.content })),
    rawHistoryRepeated: false,
  });

  const correction = makeObservation({
    id: "flow-message-3",
    content: `修正记忆 ${memoryId} 为 默认使用 bun`,
    context: makeContext({ sessionId: "session-b", turnId: "turn-3", now: remember.context.now + 2 }),
    timestamp: remember.timestamp + 2,
  });
  const corrected = await executeTurn(engine, protocol, correction);
  assert.equal(corrected.decision.commands?.[0]?.op, "correct");

  const afterCorrection = await engine.open(correction.context);
  const replacement = engine.search(afterCorrection, { text: "bun" })[0];
  assert.ok(replacement !== undefined);
  assert.equal(replacement.supersedes, memoryId);
  assert.equal(afterCorrection.units.find((unit) => unit.id === memoryId)?.status, "stale");
  show("第 3 轮：修正并保留审计链", {
    user: correction.content,
    oldMemory: { id: memoryId, status: "stale" },
    replacement: {
      id: replacement.id,
      content: replacement.content,
      supersedes: replacement.supersedes,
      sourceTurn: replacement.turnId,
    },
  });

  const ambiguousDelete = makeObservation({
    id: "flow-message-4",
    content: "删除包管理器相关的记忆",
    context: makeContext({ sessionId: "session-b", turnId: "turn-4", now: remember.context.now + 3 }),
    timestamp: remember.timestamp + 3,
  });
  const protectedResult = await executeTurn(engine, protocol, ambiguousDelete);
  assert.equal(protectedResult.decision.commands, undefined);
  assert.equal(protectedResult.decision.probes?.length, 1);
  assert.equal(engine.search(await engine.open(ambiguousDelete.context), { text: "bun" }).length, 1);
  show("第 4 轮：阻止模糊删除", {
    user: ambiguousDelete.content,
    deleteExecuted: false,
    probe: protectedResult.decision.probes?.[0]?.question,
  });

  const exactDelete = makeObservation({
    id: "flow-message-5",
    content: `删除记忆 ${replacement.id}`,
    context: makeContext({ sessionId: "session-b", turnId: "turn-5", now: remember.context.now + 4 }),
    timestamp: remember.timestamp + 4,
  });
  const deleted = await executeTurn(engine, protocol, exactDelete);
  assert.equal(deleted.decision.commands?.[0]?.op, "forget");
  assert.equal(engine.search(await engine.open(exactDelete.context), { text: "bun" }).length, 0);
  show("第 5 轮：按 ID 精确删除", {
    user: exactDelete.content,
    deletedMemoryId: replacement.id,
    activeMatchesAfterDelete: 0,
  });

  const restarted = new MemoryEngine(new JsonFileStore(root));
  const restored = await restarted.open(makeContext({
    sessionId: "session-after-restart",
    turnId: "turn-6",
    now: remember.context.now + 5,
  }));
  assert.equal(restarted.search(restored, { text: "pnpm" }).length, 0);
  assert.equal(restarted.search(restored, { text: "bun" }).length, 0);
  assert.ok(restored.units.some((unit) => unit.id === replacement.id && unit.status === "deleted"));
  show("重启恢复", {
    documentReloaded: true,
    deletedMemoryStillDeleted: true,
    auditUnitsRetained: restored.units.length,
  });
});

async function executeTurn(
  engine: MemoryEngine,
  protocol: MemoryProtocol,
  observation: Observation,
): Promise<FlowResult> {
  return engine.update(observation.context.entityId, async (document) => {
    const rawUnits = engine.appendObservation(document, observation);
    const decision = await understandCurrentSignal(protocol, { document, observation });
    engine.applyPatches(document, decision.patches ?? []);
    engine.applyCommands(document, decision.commands ?? []);
    const view = engine.buildView(document, {
      context: observation.context,
      queries: decision.retrievalQueries ?? [],
      visibleSourceIds: [observation.id],
    });
    return { rawUnits, decision, view };
  });
}

function show(step: string, details: Record<string, unknown>): void {
  console.log(`\n=== ${step} ===`);
  console.log(JSON.stringify(details, null, 2));
}
