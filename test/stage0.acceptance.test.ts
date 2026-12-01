import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import type { MemoryDocument, Observation } from "../src/core/types.js";
import type { MemoryProtocol, ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import { createPlainProtocol } from "../src/protocol/PlainProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

test("stage 0: explicit memory survives restart and remains entity-isolated", async (t) => {
  const root = await temporaryRoot(t);
  const protocol = createPlainProtocol();
  const engine = new MemoryEngine(new JsonFileStore(root), { createId: () => "replacement-id" });
  const remember = makeObservation({ content: "请记住：默认使用 pnpm" });
  await processObservation(engine, protocol, remember);

  const restarted = new MemoryEngine(new JsonFileStore(root));
  const own = await restarted.open(makeContext({ sessionId: "new-session" }));
  assert.deepEqual(
    restarted.search(own, { text: "pnpm", application: "coding", sessionId: "new-session" })
      .map((unit) => unit.content),
    ["默认使用 pnpm"],
  );
  const other = await restarted.open(makeContext({ entityId: "user-2" }));
  assert.equal(other.units.length, 0);
});

test("stage 0: deleting a turn invalidates memory derived from that turn", async (t) => {
  const root = await temporaryRoot(t);
  const protocol = createPlainProtocol();
  const engine = new MemoryEngine(new JsonFileStore(root));
  await processObservation(engine, protocol, makeObservation({
    id: "message-remember",
    content: "记住以后都使用简洁回答",
  }));
  await processObservation(engine, protocol, makeObservation({
    id: "message-delete",
    content: "删除 turn-1 轮",
    context: makeContext({ turnId: "turn-2" }),
  }));

  const document = await engine.open(makeContext({ turnId: "turn-3" }));
  assert.equal(engine.search(document, { text: "简洁" }).length, 0);
  assert.ok(document.units.some((unit) => unit.turnId === "turn-1" && unit.status === "deleted"));
  assert.ok(document.units.some(
    (unit) => unit.facet === "long_term_preference" && unit.status !== "active",
  ));
});

test("stage 0: correction keeps audit history while only returning the replacement", async (t) => {
  const root = await temporaryRoot(t);
  const protocol = createPlainProtocol();
  const engine = new MemoryEngine(new JsonFileStore(root), { createId: () => "replacement0000000000000000" });
  await processObservation(engine, protocol, makeObservation({ content: "记住默认使用 npm" }));
  const before = await engine.open(makeContext());
  const memoryId = before.units.find((unit) => unit.facet === "long_term_preference")?.id;
  assert.ok(memoryId !== undefined);

  await processObservation(engine, protocol, makeObservation({
    id: "message-correct",
    content: `修正记忆 ${memoryId} 为 默认使用 pnpm`,
    context: makeContext({ turnId: "turn-2" }),
  }));
  const after = await engine.open(makeContext({ turnId: "turn-3" }));
  assert.equal(engine.search(after, { text: "npm" }).length, 0);
  assert.equal(engine.search(after, { text: "pnpm" })[0]?.supersedes, memoryId);
  assert.equal(after.units.find((unit) => unit.id === memoryId)?.status, "stale");
  const replacement = engine.search(after, { text: "pnpm" })[0];
  assert.equal(replacement?.turnId, "turn-2");
  assert.ok(replacement?.sourceIds.some((sourceId) => sourceId.startsWith("mu_")));
});

test("stage 0: expired memory is excluded and ambiguous deletion is not executed", async (t) => {
  const root = await temporaryRoot(t);
  const protocol = createPlainProtocol({ temporaryMemoryTtlMs: 10 });
  const engine = new MemoryEngine(new JsonFileStore(root));
  const temporary = makeObservation({ content: "这次使用详细回答" });
  await processObservation(engine, protocol, temporary);
  const ambiguous = makeObservation({
    id: "message-ambiguous",
    content: "删除关于回答方式的记忆",
    context: makeContext({ turnId: "turn-2", now: temporary.context.now + 20 }),
    timestamp: temporary.timestamp + 20,
  });
  const decision = await processObservation(engine, protocol, ambiguous);
  assert.equal(decision.probes?.length, 1);

  const document = await engine.open(ambiguous.context);
  assert.equal(engine.search(document, { text: "详细", now: ambiguous.context.now }).length, 0);
  assert.ok(document.units.some((unit) => unit.facet === "stage_state" && unit.status === "active"));
});

test("stage 0: explicit negative constraints are classified without an LLM", async () => {
  const protocol = createPlainProtocol();
  const document = createEmptyMemoryDocument("user-1", 1);
  document.units.push(makeUnit({ id: "mu_raw", level: "raw", sourceIds: ["negative-message"] }));
  const decision = await understandCurrentSignal(protocol, {
    document,
    observation: makeObservation({ id: "negative-message", content: "以后不要用比喻" }),
  });
  const patch = decision.patches?.[0];
  assert.equal(patch?.op, "add_unit");
  if (patch?.op === "add_unit") {
    assert.equal(patch.unit.facet, "negative_constraint");
    assert.equal(patch.unit.content, "不要用比喻");
  }
});

async function processObservation(
  engine: MemoryEngine,
  protocol: MemoryProtocol,
  observation: Observation,
): Promise<ProtocolDecision> {
  return engine.update(observation.context.entityId, async (document) => {
    engine.appendObservation(document, observation);
    const decision = await understandCurrentSignal(protocol, { document, observation });
    engine.applyPatches(document, decision.patches ?? []);
    engine.applyCommands(document, decision.commands ?? []);
    return decision;
  });
}

async function temporaryRoot(t: test.TestContext): Promise<string> {
  const root = await mkdtemp(path.join(tmpdir(), "mem-stage0-test-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  return root;
}
