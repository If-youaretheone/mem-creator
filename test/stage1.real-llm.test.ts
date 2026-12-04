import assert from "node:assert/strict";
import test from "node:test";

import { createLLMClient, loadConfig } from "../src/ConfigLoader.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { DDP_PROTOCOL_DRIVER } from "../src/protocol/DdpProtocol.js";
import { createEntrustProtocol } from "../src/protocol/EntrustProtocol.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeObservation, makeUnit, understandCurrentSignal } from "./helpers.js";

const enabled = process.env.MEM_MODULE_REAL_LLM_TEST === "1";

test("real DDP current signal keeps the common contract and protocol observation", { skip: !enabled }, async () => {
  const config = loadConfig();
  const protocol = createEntrustProtocol({
    client: createLLMClient(config),
    policies: config.llm.policies,
    drivers: [DDP_PROTOCOL_DRIVER],
  });
  const context = makeContext({ narrativeSpaceId: "ddp" });
  const observation = makeObservation({
    id: "real-ddp-csv-signal",
    content: "账单 CSV 导出是持续任务：目前 Demo 只能导出固定 10 条，字段顺序为 invoice_id、amount_cents、issued_at。分页和大数据量测试完成前，不应称为生产可用。请记住这个任务现状。",
    context,
  });
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrativeSpaces.push(createNarrativeSpace(context.entityId, {
    id: "ddp",
    protocolId: "ddp",
    protocolVersion: "1",
    now: context.now,
  }));
  document.units.push(makeUnit({
    id: "real-ddp-csv-raw",
    level: "raw",
    content: observation.content,
    sourceIds: [observation.id],
  }));

  const decision = await understandCurrentSignal(protocol, { document, observation });
  assert.equal(decision.diagnostics?.status, "ok", `diagnostics=${JSON.stringify(decision.diagnostics)}`);
  assert.ok(decision.protocolObservation, `decision=${JSON.stringify(decision)}`);
  assert.ok(
    decision.stagedPatches?.some((patch) => patch.op === "upsert_task"),
    `common Task routing was not materialized: ${JSON.stringify(decision)}`,
  );
  assert.ok(
    decision.stagedPatches?.some((patch) => patch.op === "upsert_event"),
    `DDP observation was not materialized as a story Event: ${JSON.stringify(decision)}`,
  );
  console.log("=== DeepSeek DDP common-contract smoke ===");
  console.log(JSON.stringify({
    protocolObservation: decision.protocolObservation,
    stagedPatchOps: decision.stagedPatches?.map((patch) => patch.op),
    rolePatchCount: decision.patches?.filter((patch) => patch.op === "upsert_narrative").length ?? 0,
    diagnostics: decision.diagnostics,
  }, null, 2));
});

test("real memory LLM returns a valid semantic decision", { skip: !enabled }, async () => {
  const config = loadConfig();
  const protocol = createLlmMemoryProtocol({
    client: createLLMClient(config),
    policies: config.llm.policies,
  });
  const observation = makeObservation({ content: "后面装依赖都走 pnpm，不要再混用 npm" });
  const decision = await understandCurrentSignal(protocol, {
    document: createEmptyMemoryDocument(observation.context.entityId, observation.timestamp),
    observation,
  });
  assert.equal(
    decision.diagnostics?.status,
    "ok",
    `diagnostics=${JSON.stringify(decision.diagnostics)}`,
  );
  assert.ok((decision.patches?.length ?? 0) > 0);
  console.log("=== DeepSeek 阶段 1 真实语义判别 ===");
  console.log(JSON.stringify({
    user: observation.content,
    retrievalQueries: decision.retrievalQueries ?? [],
    committedPatches: decision.patches ?? [],
    stagedPatches: decision.stagedPatches ?? [],
    probes: decision.probes ?? [],
    diagnostics: decision.diagnostics,
  }, null, 2));
});

test("real memory LLM preserves explicit task requirements", { skip: !enabled }, async () => {
  const config = loadConfig();
  const protocol = createLlmMemoryProtocol({
    client: createLLMClient(config),
    policies: config.llm.policies,
  });
  const observation = makeObservation({
    id: "real-task-requirements",
    content: [
      "Design a read-only mem inspect command for this project.",
      "The first version must support JSON only and write results under artifacts.",
      "Only design the interface for now; do not modify code.",
    ].join(" "),
  });
  const decision = await understandCurrentSignal(protocol, {
    document: createEmptyMemoryDocument(observation.context.entityId, observation.timestamp),
    observation,
    transcript: { messages: [], visibleSourceIds: [] },
  });
  assert.equal(
    decision.diagnostics?.status,
    "ok",
    `diagnostics=${JSON.stringify(decision.diagnostics)}`,
  );
  const taskPatch = decision.stagedPatches?.find((patch) => patch.op === "upsert_task");
  assert.equal(taskPatch?.op, "upsert_task");
  if (taskPatch?.op !== "upsert_task") return;
  const taskText = [
    taskPatch.task.title,
    taskPatch.task.goal,
    taskPatch.task.summary,
    ...(taskPatch.task.constraints ?? []),
    ...(taskPatch.task.decisions ?? []),
  ].join("\n").toLowerCase();
  assert.match(taskText, /json/u);
  assert.match(taskText, /artifacts/u);
  assert.match(taskText, /do not modify|without (editing|modifying)|no code changes/u);
  console.log("=== DeepSeek explicit task requirements ===");
  console.log(JSON.stringify({
    task: taskPatch.task,
    diagnostics: decision.diagnostics,
  }, null, 2));
});

test("real memory LLM creates an evidence-linked checkpoint for a closed segment", { skip: !enabled }, async () => {
  const config = loadConfig();
  const protocol = createLlmMemoryProtocol({
    client: createLLMClient(config),
    policies: config.llm.policies,
  });
  const context = makeObservation().context;
  const document = createEmptyMemoryDocument(context.entityId, context.now);
  document.narrative.tasks.push({
    id: "real-task",
    epochId: "real-epoch",
    application: context.application,
    title: "Inspect package manager",
    status: "paused",
    narrativeRole: "mainline",
    summary: "Inspect the package manager without editing files",
    sourceIds: ["real-user", "real-assistant"],
    updatedAt: context.now,
  });
  const segment = {
    id: "real-segment",
    taskId: "real-task",
    sessionId: context.sessionId,
    branchRole: "mainline" as const,
    status: "frozen" as const,
    epochId: "real-epoch",
    startTurnId: context.turnId,
    sourceIds: ["real-user", "real-assistant"],
    createdAt: context.now,
    frozenAt: context.now,
    updatedAt: context.now,
  };
  const cognition = await protocol.understand({
    kind: "closed_segment",
    document,
    context,
    segment,
    closeStatus: "suspended",
    observations: [
      makeObservation({
        id: "real-user",
        content: "Read package.json, do not modify files, and tell me which package manager is configured.",
        context,
      }),
      makeObservation({
        id: "real-assistant",
        role: "assistant",
        content: "package.json declares pnpm@10. The repository was not modified.",
        context,
      }),
    ],
  });
  assert.equal(cognition.kind, "closed_segment");
  if (cognition.kind !== "closed_segment") return;
  assert.equal(cognition.result.diagnostics?.status, "ok");
  assert.ok(cognition.result.checkpoint !== undefined);
  assert.ok((cognition.result.checkpoint?.anchors.length ?? 0) > 0);
  console.log("=== DeepSeek closed segment checkpoint ===");
  console.log(JSON.stringify({
    checkpoint: cognition.result.checkpoint,
    diagnostics: cognition.result.diagnostics,
  }, null, 2));
});
