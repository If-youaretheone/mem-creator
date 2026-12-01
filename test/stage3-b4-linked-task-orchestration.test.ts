import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { ensureNarrativeSpace, getNarrativeState } from "../src/core/narrative-spaces.js";
import type { NarrativeEvent } from "../src/core/types.js";
import { getOrCreateSession, hashContent } from "../src/core/memory-tape.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol, PLAIN_PROTOCOL_DRIVER } from "../src/protocol/LlmMemoryProtocol.js";
import { DDP_PROTOCOL_DRIVER } from "../src/protocol/DdpProtocol.js";
import { NarrativeProtocolRegistry } from "../src/protocol/NarrativeProtocolDriver.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { FakeLlmClient, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

function input(id: string, content: string, sessionId: string) {
  const context = makeContext({
    sessionId,
    turnId: id,
    now: 1_700_000_000_000 + (id === "source-turn" ? 0 : 10),
  });
  const userObservation = makeObservation({ id, content, context, timestamp: context.now });
  return {
    context,
    userObservation,
    transcript: {
      messages: [{ messageId: id, role: "user" as const, text: content, sourceIds: [id] }],
      visibleSourceIds: [id],
    },
  };
}

async function harness(t: test.TestContext) {
  const root = await mkdtemp(path.join(tmpdir(), "stage3-b4-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 1_700_000_000_000 });
  const protocol = createLlmMemoryProtocol({
    client, policies,
    driverRegistry: new NarrativeProtocolRegistry([PLAIN_PROTOCOL_DRIVER, DDP_PROTOCOL_DRIVER]),
  });
  const restart = () => new SessionRuntime(new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => 1_700_000_000_000,
  }));
  return { client, engine, root, runtime: restart(), restart };
}

test("B3-B4 naturally creates a relation without reading its source, then explicitly synchronizes new progress", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const sourceId = "source-billing-export";
  const source = {
    id: sourceId,
    application: "coding" as const,
    title: "实现账单 CSV 导出",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "将账单导出为 CSV 并验证样例",
    goal: "完成可检查的账单 CSV 导出",
    constraints: [],
    decisions: [],
    epochId: "source-billing-epoch",
    sourceIds: ["source-raw"],
    updatedAt: 1_700_000_000_000,
  };
  const sourceEvent = {
    id: "source-progress-event",
    taskId: source.id,
    kind: "progressed" as const,
    summary: "240 条样例已验证，生产规模尚未验证",
    reportedAt: 1_700_000_000_001,
    publishedAt: 1_700_000_000_001,
    timezone: "Asia/Shanghai",
    anchors: [],
    sourceIds: ["source-raw"],
    confidence: 1,
    status: "active" as const,
  };
  const seedContext = makeContext({ turnId: "seed", sessionId: "seed-session" });
  await engine.update(seedContext.entityId, (document) => {
    document.units.push({
      id: "source-raw",
      entityId: document.entityId,
      application: "coding",
      scope: "task",
      scopeId: source.id,
      taskId: source.id,
      content: "240 条样例已验证，生产规模尚未验证",
      tokenCount: 10,
      contentHash: hashContent("240 条样例已验证，生产规模尚未验证"),
      level: "raw",
      sourceIds: ["source-observation"],
      confidence: 1,
      status: "active",
      createdAt: seedContext.now,
      updatedAt: seedContext.now,
    });
    engine.applyPatches(document, [{
      op: "upsert_task",
      spaceId: "plain",
      task: source,
    }, {
      op: "upsert_event",
      spaceId: "plain",
      event: sourceEvent,
    }]);
  });
  const before = await engine.open(seedContext);
  const sourceBeforeLinked = structuredClone(
    before.narrative.tasks.find((task) => task.id === source.id),
  );

  const linkedInput = input(
    "linked-turn",
    "把刚才的导出工作整理成一份发布判断，保留已验证和未知边界",
    "linked-session",
  );
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "账单导出发布判断",
      summary: "基于导出工作的证据形成新的判断",
      goal: "区分已验证范围与生产未知范围",
      confidence: 0.99,
    },
    linkedTask: {
      action: "create",
      sourceTaskIds: [source.id],
      relationKind: "comparison",
      title: "账单导出发布判断",
      summary: "基于来源证据形成自己的发布判断",
      goal: "区分已验证范围与生产未知范围",
      confidence: 0.99,
    },
  });
  const linkedPrepared = await runtime.prepare(linkedInput);
  assert.equal((await engine.open(linkedInput.context)).narrative.taskRelations.length, 0);
  const relationFrame = linkedPrepared.frames.find((frame) => frame.content.includes(`Source Task ID: ${source.id}`));
  assert.ok(relationFrame);
  assert.match(relationFrame.content, /Task relation preparation \(pending host success; not a commit receipt/u);
  assert.match(relationFrame.content, /source content has not been loaded/u);
  assert.doesNotMatch(relationFrame.content, /Task relation established/u);
  assert.equal(relationFrame.replay, "current_turn");
  await runtime.finish(linkedPrepared, { observations: [], finishReason: "complete" });
  const linkedDocument = await engine.open(linkedInput.context);
  const relation = linkedDocument.narrative.taskRelations.find((item) =>
    item.linkedTaskId === linkedPrepared.taskId && item.sourceTaskId === source.id,
  );
  assert.ok(relation, JSON.stringify({
    linkedTaskId: linkedPrepared.taskId,
    tasks: linkedDocument.narrative.tasks.map((task) => ({ id: task.id, title: task.title })),
    relations: linkedDocument.narrative.taskRelations,
    intent: linkedPrepared.decision.linkedTask,
    transition: linkedPrepared.decision.transition,
    warnings: linkedPrepared.decision.warnings,
    diagnostics: linkedPrepared.decision.diagnostics,
    requests: client.requests().map((request) => request.purpose),
  }));
  assert.equal(linkedDocument.narrative.tasks.length, 2);
  const linkedTask = linkedDocument.narrative.tasks.find((task) => task.id === linkedPrepared.taskId);
  assert.equal(linkedTask?.title, "账单导出发布判断");
  assert.equal(linkedTask?.goal, "区分已验证范围与生产未知范围");
  assert.equal(linkedTask?.summary, "基于来源证据形成自己的发布判断");
  assert.equal(linkedPrepared.decision.linkedTaskReads, undefined);
  assert.equal(linkedPrepared.decision.linkedTaskRelations?.[0]?.id, relation.id);
  assert.ok(linkedPrepared.frames.some((frame) => frame.content.includes(`Source Task ID: ${source.id}`)));
  assert.equal(linkedPrepared.frames.some((frame) => frame.content.includes(sourceEvent.summary)), false);
  assert.equal(linkedDocument.narrative.events.some((event) => event.relationOrigin?.relationId === relation.id), false);
  assert.deepEqual(linkedDocument.narrative.tasks.find((task) => task.id === source.id), sourceBeforeLinked);

  const laterSourceEvent = {
    ...sourceEvent,
    id: "source-large-batch-event",
    summary: "尚未测试生产规模数据",
    reportedAt: sourceEvent.reportedAt + 10,
    publishedAt: sourceEvent.publishedAt + 10,
  };
  await engine.update(seedContext.entityId, (document) => {
    engine.applyPatches(document, [{ op: "upsert_event", spaceId: "plain", event: laterSourceEvent }]);
  });
  const beforeSync = await engine.open(seedContext);
  assert.equal(beforeSync.narrative.events.some((event) =>
    event.taskId === linkedPrepared.taskId && event.relationOrigin?.eventId === laterSourceEvent.id,
  ), false);
  const syncBase = input(
    "linked-sync-turn",
    "把来源后来新增的进展也纳入判断",
    "linked-session-2",
  );
  const syncInput = {
    ...syncBase,
    context: { ...syncBase.context, taskId: linkedPrepared.taskId },
    userObservation: {
      ...syncBase.userObservation,
      context: { ...syncBase.userObservation.context, taskId: linkedPrepared.taskId },
    },
  };
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "continue",
      targetTaskId: linkedPrepared.taskId,
      confidence: 0.99,
    },
    linkedTask: {
      action: "synchronize",
      sourceTaskIds: [source.id],
      confidence: 0.99,
    },
  });
  const synchronized = await runtime.prepare(syncInput);
  assert.equal((await engine.open(syncInput.context)).narrative.events.some((event) =>
    event.relationOrigin?.eventId === laterSourceEvent.id), false);
  await runtime.finish(synchronized, { observations: [], finishReason: "complete" });
  const afterSync = await engine.open(syncInput.context);
  const imported = afterSync.narrative.events.filter((event) => event.relationOrigin?.relationId === relation.id);
  assert.equal(imported.length, 1, JSON.stringify({
    reads: synchronized.decision.linkedTaskReads?.map((read) => ({ status: read.status, events: read.events.map((event) => event.id) })),
    intent: synchronized.decision.linkedTask,
    warnings: synchronized.decision.warnings,
    diagnostics: synchronized.decision.diagnostics,
    relation: afterSync.narrative.taskRelations.find((item) => item.id === relation.id),
    events: afterSync.narrative.events.map((event) => ({ id: event.id, origin: event.relationOrigin })),
  }));
  assert.equal(imported[0]?.summary, laterSourceEvent.summary);
  assert.equal(synchronized.decision.linkedTaskReads?.[0]?.events.some((event) => event.id === laterSourceEvent.id), true);
  assert.deepEqual(afterSync.narrative.tasks.find((task) => task.id === source.id), sourceBeforeLinked);
  const signalRequest = [...client.requests()]
    .reverse()
    .find((request) => request.purpose === "signal_understanding");
  const memoryStateMessage = signalRequest?.messages.find((message) =>
    typeof message.content === "string" && message.content.startsWith("MEMORY_STATE_V1"),
  );
  assert.match(String(memoryStateMessage?.content), /taskRelations/u);
  assert.match(String(memoryStateMessage?.content), /sourceTaskTitle/u);
  assert.match(String(memoryStateMessage?.content), /taskDiscoveryOrder.*ask_first/u);
  assert.ok(signalRequest?.messages.some((message) =>
    typeof message.content === "string" && message.content.includes("Retrieval order is mandatory"),
  ));
  await runtime.awaitConsolidation(linkedPrepared.segmentId!);
});

for (const spaceId of ["plain", "ddp"] as const) {
  test(`${spaceId}: relation creation discloses only metadata; explicit reads persist source Segment/Event/Raw refs`, async (t) => {
    const { client, engine, root, runtime } = await harness(t);
    const otherSpaceId = spaceId === "plain" ? "ddp" : "plain";
    const seed = makeContext({ sessionId: "source-owner", narrativeSpaceId: spaceId });
    const source = {
      id: "source-with-chapter", application: "coding" as const,
      title: "账单月份筛选开发", status: "active" as const,
      narrativeRole: "mainline" as const, summary: "筛选开发工作",
      epochId: "source-epoch", sourceIds: ["chapter-raw"], updatedAt: seed.now,
    };
    const segment = {
      id: "source-chapter", taskId: source.id, sessionId: seed.sessionId,
      branchRole: "mainline" as const, status: "active" as const,
      epochId: source.epochId, startTurnId: "source-start", sourceIds: ["chapter-raw"],
      createdAt: seed.now, updatedAt: seed.now,
    };
    const event = {
      id: "chapter-progress", taskId: source.id, segmentId: segment.id,
      kind: "progressed" as const, summary: "已通过 731 条样例，真实生产规模未知",
      reportedAt: seed.now, publishedAt: seed.now, timezone: "Asia/Shanghai",
      anchors: [], sourceIds: ["chapter-raw"], confidence: 1, status: "active" as const,
    };
    const rawContent = "原始验证证据：731 条样例通过，不能推断生产就绪。";
    await engine.update(seed.entityId, (document) => {
      ensureNarrativeSpace(document, spaceId);
      ensureNarrativeSpace(document, otherSpaceId);
      document.units.push({
        id: "chapter-raw", entityId: document.entityId, application: "coding",
        scope: "task", scopeId: source.id, taskId: source.id,
        content: rawContent, tokenCount: 20, contentHash: hashContent(rawContent),
        level: "raw", sourceIds: ["source-observation"], confidence: 1, status: "active",
        createdAt: seed.now, updatedAt: seed.now,
      });
      document.units.push({
        ...document.units[0]!, id: "other-protocol-raw", content: "另一协议独有的判断，不可串入",
        contentHash: hashContent("另一协议独有的判断，不可串入"), sourceIds: ["other-protocol-observation"],
      });
      engine.applyPatches(document, [
        { op: "upsert_task", spaceId, task: source },
        { op: "upsert_segment", spaceId, segment },
        { op: "upsert_event", spaceId, event },
        // The same identity in a different protocol must never supply the read.
        { op: "upsert_task", spaceId: otherSpaceId, task: { ...source, sourceIds: ["other-protocol-raw"] } },
        { op: "upsert_event", spaceId: otherSpaceId, event: {
          ...event, id: "other-protocol-event", segmentId: undefined,
          summary: "另一协议独有的判断，不可串入", sourceIds: ["other-protocol-raw"],
        } },
      ]);
    });
    const sourceSnapshot = async () => {
      const document = await new JsonFileStore(root).load(seed.entityId);
      const state = getNarrativeState(document, spaceId);
      return {
        task: state.tasks.find((task) => task.id === source.id),
        segments: state.segments.filter((item) => item.taskId === source.id),
        events: state.events.filter((item) => item.taskId === source.id),
        raw: document.units.filter((unit) => unit.id === "chapter-raw"),
      };
    };
    const before = await sourceSnapshot();
    const turn = (id: string, text: string, taskId?: string) => {
      const base = input(id, text, `${spaceId}-linked-session`);
      const context = {
        ...base.context, narrativeSpaceId: spaceId, narrativeProtocolId: spaceId,
        narrativeProtocolVersion: "1", ...(taskId === undefined ? {} : { taskId }),
      };
      return { ...base, context, userObservation: { ...base.userObservation, context } };
    };
    const readSpy = t.mock.method(engine, "readTaskRelation");
    const evidenceSpy = t.mock.method(engine, "expandStoredEvidence");
    const createTurn = turn("chapter-create", "另建上线判断，只建立与筛选开发的关联，暂不读取来源");
    client.enqueue({
      ...noOpUnderstanding(),
      task: { relation: "new", title: "账单筛选上线判断", confidence: 0.99 },
      linkedTask: { action: "create", sourceTaskIds: [source.id], relationKind: "dependency", confidence: 0.99 },
    });
    const created = await runtime.prepare(createTurn);
    assert.equal(created.decision.diagnostics?.status, "ok");
    assert.equal(readSpy.mock.callCount(), 0);
    assert.equal(evidenceSpy.mock.calls.some((call) => call.arguments[1].includes("chapter-raw")), false);
    assert.equal(created.decision.linkedTaskReads, undefined);
    const relation = created.decision.linkedTaskRelations?.[0];
    assert.ok(relation);
    assert.equal(relation.protocolId, spaceId);
    assert.deepEqual(relation.permissions, { read: true, appendToLinked: true, appendToSource: false });
    const relationFrame = created.frames.find((frame) => frame.content.includes(`Relation: ${relation.id}`));
    assert.ok(relationFrame);
    assert.match(relationFrame.content, /source content has not been loaded/u);
    assert.equal(relationFrame.readRefs?.length ?? 0, 0);
    assert.equal(created.frames.some((frame) => frame.content.includes(event.summary) || frame.content.includes(rawContent)), false);
    await runtime.finish(created, {
      observations: [makeObservation({
        id: "chapter-create-reply", role: "assistant", content: "已建立关联，尚未读取来源。",
        context: createTurn.context,
      })], finishReason: "complete",
    });
    const afterCreate = await new JsonFileStore(root).load(seed.entityId);
    assert.equal(afterCreate.sessions.find((session) => session.sessionId === createTurn.context.sessionId)
      ?.turns.find((item) => item.userMessageId === createTurn.userObservation.id)?.status, "finished");
    assert.equal(getNarrativeState(afterCreate, spaceId).taskRelations.length, 1);
    assert.equal(getNarrativeState(afterCreate, otherSpaceId).taskRelations.length, 0);
    assert.equal(getNarrativeState(afterCreate, spaceId).events.some((item) => item.relationOrigin !== undefined), false);
    assert.deepEqual(await sourceSnapshot(), before);

    const readTurn = turn("chapter-read", "现在读取关联来源的验证进展，不导入进展", created.taskId);
    client.enqueue({
      ...noOpUnderstanding(),
      task: { relation: "continue", targetTaskId: created.taskId, confidence: 0.99 },
      linkedTask: { action: "read", sourceTaskIds: [], confidence: 0.99 },
    });
    const read = await runtime.prepare(readTurn);
    assert.equal(read.decision.diagnostics?.status, "ok");
    assert.equal(readSpy.mock.callCount(), 1);
    assert.equal(read.decision.linkedTaskRelations, undefined);
    const projection = read.decision.linkedTaskReads?.[0];
    assert.equal(projection?.segments[0]?.id, segment.id);
    assert.deepEqual(projection?.events.map((item) => item.id), [event.id]);
    assert.equal(projection?.units[0]?.content, rawContent);
    assert.ok(read.frames.some((frame) => frame.content.includes(rawContent)));
    assert.equal(read.frames.some((frame) => frame.content.includes("另一协议独有的判断，不可串入")), false);
    const preparedDocument = await new JsonFileStore(root).load(seed.entityId);
    const readRecord = preparedDocument.sessions.find((session) => session.sessionId === readTurn.context.sessionId)
      ?.turns.find((item) => item.userMessageId === readTurn.userObservation.id);
    assert.equal(readRecord?.status, "prepared");
    for (const [kind, id] of [["segment", segment.id], ["event", event.id], ["raw", "chapter-raw"]]) {
      assert.ok(readRecord?.frameSnapshot.some((frame) => frame.readRefs?.some((ref) =>
        ref.kind === kind && ref.id === id && ref.spaceId === spaceId,
      )), `Missing persisted ${kind} source reference`);
    }
    const invocation = await runtime.prepareInvocation({
      context: { ...read.context, epochId: read.epochId, invocationId: "chapter-read-invocation", actorId: "primary", actorKind: "primary", visibilityKey: "chapter-read", executionSpaceId: spaceId },
      hostMessageIds: [readTurn.userObservation.id],
    });
    assert.ok(invocation?.tailFrames.some((frame) => frame.readRefs?.some((ref) => ref.kind === "segment" && ref.id === segment.id)));
    await runtime.finish(read, {
      observations: [makeObservation({
        id: "chapter-read-reply", role: "assistant", content: "731 条样例已验证，生产规模未知。",
        context: readTurn.context,
      })], finishReason: "complete",
    });
    const afterRead = await new JsonFileStore(root).load(seed.entityId);
    const finished = afterRead.sessions.find((session) => session.sessionId === readTurn.context.sessionId)
      ?.turns.find((item) => item.userMessageId === readTurn.userObservation.id);
    assert.equal(finished?.status, "finished");
    assert.deepEqual(getNarrativeState(afterRead, spaceId).taskRelations[0]?.readCursor, relation.readCursor);
    assert.equal(getNarrativeState(afterRead, spaceId).events.some((item) => item.relationOrigin !== undefined), false);
    assert.deepEqual(await sourceSnapshot(), before);

    const laterEvent = { ...event, id: "chapter-later-progress", summary: "分页导出新增 1000 条样例通过，生产规模仍未知", publishedAt: seed.now + 1 };
    await engine.update(seed.entityId, (document) => {
      engine.applyPatches(document, [{ op: "upsert_event", spaceId, event: laterEvent }]);
    });
    const latestSource = await sourceSnapshot();
    client.enqueue({
      ...noOpUnderstanding(),
      task: { relation: "continue", targetTaskId: created.taskId, confidence: 0.99 },
    });
    const ordinary = await runtime.prepare(turn("chapter-ordinary", "继续规划当前判断工作的下一步", created.taskId));
    assert.equal(readSpy.mock.callCount(), 1, "Source progress must not trigger automatic reads");
    assert.equal(ordinary.decision.linkedTaskReads, undefined);
    assert.equal(ordinary.frames.some((frame) => frame.content.includes(laterEvent.summary)), false);
    await runtime.finish(ordinary, { observations: [], finishReason: "complete" });

    for (const id of ["chapter-sync", "chapter-sync-again"]) {
      client.enqueue({
        ...noOpUnderstanding(),
        task: { relation: "continue", targetTaskId: created.taskId, confidence: 0.99 },
        linkedTask: { action: "synchronize", sourceTaskIds: [], confidence: 0.99 },
      });
      const synchronized = await runtime.prepare(turn(id, "将来源新进展纳入当前判断", created.taskId));
      await runtime.finish(synchronized, { observations: [], finishReason: "complete" });
      const saved = await new JsonFileStore(root).load(seed.entityId);
      const state = getNarrativeState(saved, spaceId);
      const imported: NarrativeEvent[] = state.events.filter((item) => item.relationOrigin?.relationId === relation.id);
      assert.equal(imported.length, 1, "Repeated synchronization must not duplicate imported progress");
      assert.equal(imported[0]?.taskId, created.taskId);
      assert.equal(imported[0]?.relationOrigin?.eventId, laterEvent.id);
      assert.equal(state.taskRelations[0]?.readCursor.eventId, laterEvent.id);
      assert.equal(state.taskRelations[0]?.permissions.appendToSource, false);
      assert.deepEqual(await sourceSnapshot(), latestSource);
    }
  });
}

test("B3-B4 upgrades a new Task read intent into an atomic relation create", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const seed = makeContext({ sessionId: "read-create-seed", turnId: "read-create-seed" });
  const source = {
    id: "read-create-source",
    application: "coding" as const,
    title: "后台重试工作",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "重试机制验证",
    goal: "完成重试机制验证",
    constraints: [],
    decisions: [],
    epochId: "read-create-source-epoch",
    sourceIds: [],
    updatedAt: seed.now,
  };
  await engine.update(seed.entityId, (document) => {
    engine.applyPatches(document, [{ op: "upsert_task", spaceId: "plain", task: source }]);
  });
  const turn = input("read-create-turn", "另开一项工作，基于后台重试工作整理上线判断", "read-create-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "重试上线判断", confidence: 0.99 },
    linkedTask: {
      action: "read",
      sourceTaskIds: [source.id],
      relationKind: "comparison",
      confidence: 0.99,
    },
  });
  const prepared = await runtime.prepare(turn);
  const document = await engine.open(turn.context);
  assert.equal(document.narrative.taskRelations.length, 0);
  await runtime.finish(prepared, { observations: [], finishReason: "complete" });
  const committed = await engine.open(turn.context);
  assert.equal(committed.narrative.taskRelations.length, 1);
  assert.equal(committed.narrative.taskRelations[0]?.sourceTaskId, source.id);
  assert.equal(committed.narrative.taskRelations[0]?.linkedTaskId, prepared.taskId);
  assert.equal(prepared.view.probes.length, 0);
  assert.equal(prepared.decision.linkedTaskRelations?.[0]?.sourceTaskId, source.id);
  assert.equal(prepared.decision.linkedTaskReads, undefined);
});

test("B3-B4 defaults relation-external discovery to ask_first", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const seed = makeContext({ sessionId: "ask-first-seed", turnId: "ask-first-seed" });
  const source = {
    id: "ask-first-source",
    application: "coding" as const,
    title: "账单导出实现",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "导出功能",
    goal: "完成导出",
    constraints: [],
    decisions: [],
    epochId: "ask-first-source-epoch",
    sourceIds: [],
    updatedAt: seed.now,
  };
  await engine.update(seed.entityId, (document) => {
    engine.applyPatches(document, [{ op: "upsert_task", spaceId: "plain", task: source }]);
  });
  const turn = input("ask-first-turn", "另开一项工作，基于导出工作整理判断", "ask-first-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "导出判断", confidence: 0.99 },
    linkedTask: {
      action: "create",
      sourceTaskIds: [],
      sourceTaskReferences: ["导出工作"],
      confidence: 0.99,
    },
  });
  const prepared = await runtime.prepare(turn);
  const document = await engine.open(turn.context);
  assert.equal(document.entityPolicy?.taskDiscoveryOrder, "ask_first");
  assert.equal(document.narrative.taskRelations.length, 0);
  assert.equal(prepared.view.probes.length, 1);
  assert.match(prepared.view.probes[0]?.question ?? "", /关联哪项已有工作/u);
});

test("B3-B4 creates a relation from an exact disclosed source identity under ask_first", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const seed = makeContext({ sessionId: "exact-source-seed", turnId: "exact-source-seed" });
  const source = {
    id: "exact-source-task",
    application: "coding" as const,
    title: "账单筛选按钮",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "筛选按钮开发",
    goal: "完成筛选按钮",
    constraints: [],
    decisions: [],
    epochId: "exact-source-epoch",
    sourceIds: [],
    updatedAt: seed.now,
  };
  await engine.update(seed.entityId, (document) => {
    engine.applyPatches(document, [{ op: "upsert_task", spaceId: "plain", task: source }]);
  });
  const turn = input("exact-source-linked", "建立上线判断", "exact-source-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "筛选按钮上线判断", confidence: 0.99 },
    linkedTask: {
      action: "create",
      sourceTaskIds: [],
      sourceTaskReferences: [source.id],
      relationKind: "comparison",
      confidence: 0.99,
    },
  });
  const prepared = await runtime.prepare(turn);
  assert.equal((await engine.open(turn.context)).narrative.taskRelations.length, 0);
  await runtime.finish(prepared, { observations: [], finishReason: "complete" });
  const document = await engine.open(turn.context);
  assert.equal(document.narrative.tasks.length, 2);
  assert.equal(document.narrative.taskRelations.length, 1);
  assert.equal(document.narrative.taskRelations[0]?.sourceTaskId, source.id);
  assert.equal(document.narrative.taskRelations[0]?.linkedTaskId, prepared.taskId);
  assert.equal(prepared.view.probes.length, 0);
});

test("B3-B4 resolves natural source references and discloses relation state", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const source = {
    id: "source-natural-export",
    application: "coding" as const,
    title: "按日期范围导出账单 CSV",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "导出功能的当前验证工作",
    goal: "完成账单 CSV 导出",
    constraints: [],
    decisions: [],
    epochId: "source-natural-epoch",
    sourceIds: ["natural-raw"],
    updatedAt: 1_700_000_000_000,
  };
  const sourceEvent = {
    id: "source-natural-event",
    taskId: source.id,
    kind: "progressed" as const,
    summary: "240 条样例已验证",
    reportedAt: 1_700_000_000_001,
    publishedAt: 1_700_000_000_001,
    timezone: "Asia/Shanghai",
    anchors: [],
    sourceIds: ["natural-raw"],
    confidence: 1,
    status: "active" as const,
  };
  const seed = makeContext({ sessionId: "natural-seed", turnId: "natural-seed" });
  await engine.update(seed.entityId, (document) => {
    document.units.push({
      id: "natural-raw",
      entityId: document.entityId,
      application: "coding",
      scope: "task",
      scopeId: source.id,
      taskId: source.id,
      content: "240 条样例已验证",
      tokenCount: 8,
      contentHash: hashContent("240 条样例已验证"),
      level: "raw",
      sourceIds: ["natural-observation"],
      confidence: 1,
      status: "active",
      createdAt: seed.now,
      updatedAt: seed.now,
    });
    engine.applyPatches(document, [
      { op: "upsert_task", spaceId: "plain", task: source },
      { op: "upsert_event", spaceId: "plain", event: sourceEvent },
    ]);
  });
  await engine.setEntityPolicy(seed.entityId, { taskDiscoveryOrder: "search_first" });
  const turn = input("natural-linked-turn", "请建立账单导出发布判断", "natural-linked-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "账单导出发布判断",
      summary: "根据导出开发工作形成发布判断",
      goal: "区分已验证范围与未知范围",
      confidence: 0.99,
    },
    linkedTask: {
      action: "create",
      sourceTaskIds: [],
      sourceTaskReferences: ["账单导出"],
      relationKind: "comparison",
      title: "账单导出发布判断",
      confidence: 0.99,
    },
  });
  const prepared = await runtime.prepare(turn);
  assert.equal((await engine.open(turn.context)).narrative.taskRelations.length, 0);
  await runtime.finish(prepared, { observations: [], finishReason: "complete" });
  const document = await engine.open(turn.context);
  const relation = document.narrative.taskRelations.find((candidate) =>
    candidate.sourceTaskId === source.id && candidate.linkedTaskId === prepared.taskId,
  );
  assert.ok(relation, JSON.stringify({
    tasks: document.narrative.tasks,
    relations: document.narrative.taskRelations,
    intent: prepared.decision.linkedTask,
    warnings: prepared.decision.warnings,
    probes: prepared.view.probes,
  }));
  assert.equal(prepared.decision.linkedTask?.sourceTaskIds[0], source.id);
  assert.ok(prepared.frames.some((frame) => frame.content.includes(`Source Task ID: ${source.id}`)));
  assert.equal(prepared.decision.linkedTaskReads, undefined);
  assert.ok(prepared.decision.diagnostics?.status !== "failed");
});

test("B3-B4 does not silently create a relation for an unknown source", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const turn = input("unknown-source", "整理那个工作的进展", "unknown-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "整理工作进展", confidence: 0.99 },
    linkedTask: {
      action: "create",
      sourceTaskIds: ["task-that-does-not-exist"],
      title: "整理工作进展",
      confidence: 0.99,
    },
  });
  const prepared = await runtime.prepare(turn);
  const document = await engine.open(turn.context);
  assert.equal(document.narrative.taskRelations.length, 0);
  assert.equal(prepared.decision.linkedTaskReads, undefined);
  assert.equal(prepared.view.probes.length, 1);
  assert.match(prepared.view.probes[0]?.question ?? "", /具体工作/u);
  const linked = prepared.decision.operationOutcomes!.find((entry) => entry.kind === "linked_task")!;
  assert.equal(linked.status, "needs_clarification");
  assert.equal(linked.reasonCode, "linked_task_unresolved");
  assert.ok(prepared.decision.pendingClarifications?.some((entry) => entry.entryId === linked.entryId));
  const preparation = document.sessions.find((entry) => entry.sessionId === turn.context.sessionId)!
    .preparations!.find((entry) => entry.userMessageId === turn.userObservation.id)!;
  assert.deepEqual(JSON.parse(preparation.decision!.json).operationOutcomes, prepared.decision.operationOutcomes);
  assert.equal(preparation.effectHistory, undefined);
  const result = await runtime.finish(prepared, { observations: [], finishReason: "complete" });
  assert.equal(result.operationResult?.status, "needs_clarification");
  assert.equal(result.operationResult?.outcomes?.find((entry) => entry.entryId === linked.entryId)?.status, "needs_clarification");
  const saved = await engine.open(turn.context);
  assert.equal(saved.narrative.tasks.length, 0);
  assert.equal(saved.narrative.taskRelations.length, 0);
  const committed = saved.sessions.find((entry) => entry.sessionId === turn.context.sessionId)!
    .preparations!.find((entry) => entry.userMessageId === turn.userObservation.id)!;
  assert.deepEqual(JSON.parse(committed.operationResult!.json), result.operationResult);
  assert.equal(committed.effectHistory?.some((entry) => entry.objectKind === "task" || entry.objectKind === "focus"), false);
});

for (const relation of ["new", "aside", "continue"] as const) {
  for (const confidence of [0.5, 0.99]) {
    test(`required relation ${relation}/${confidence} preserves independent effects and restart boundaries`, async (t) => {
      const h = await harness(t);
      const turn = input(`required-relation-${relation}-${confidence}`, "整理之前的工作，另外记住我的称呼是小林。", "required-relation-session");
      const existingTask = { id: "existing-task", application: "coding" as const, title: "当前工作",
        summary: "保持当前工作", status: "active" as const, narrativeRole: "mainline" as const,
        epochId: "existing-epoch", sourceIds: [], updatedAt: turn.context.now };
      const focus = { currentThreadId: existingTask.id, mainThreadId: existingTask.id, currentRole: "mainline" as const };
      await h.engine.update(turn.context.entityId, (document) => {
        h.engine.applyPatches(document, [{ op: "upsert_task", spaceId: "plain", task: existingTask }]);
        const session = getOrCreateSession(document, turn.context.sessionId);
        session.narrativeSpaceId = "plain"; session.currentTaskId = existingTask.id;
        session.epochId = existingTask.epochId; session.focus = focus;
      });
      h.client.enqueue({ ...noOpUnderstanding(), schemaVersion: 5,
        task: { relation, ...(relation === "continue" ? { targetTaskId: existingTask.id } : { title: "新的关联判断" }), confidence: 0.99 },
        linkedTask: { action: "create", sourceTaskIds: ["missing-source"], confidence },
        memoryActions: [{ kind: "remember", authority: "explicit", content: "用户的称呼是小林",
          facet: "long_term_preference", scope: "entity", confidence: 1 }],
      });
      const prepared = await h.runtime.prepare(turn);
      const task = prepared.decision.operationOutcomes!.find((entry) => entry.kind === "task")!;
      const linked = prepared.decision.operationOutcomes!.find((entry) => entry.kind === "linked_task")!;
      const independent = prepared.decision.operationOutcomes!.find((entry) => entry.kind === "memory_action")!;
      assert.equal(linked.status, confidence < 0.9 ? "denied" : "needs_clarification");
      assert.equal(independent.status, "prepared");
      if (relation === "continue") {
        assert.equal(task.atomicGroup, undefined);
        assert.equal(linked.atomicGroup, undefined);
        assert.equal(task.status, "prepared");
      } else {
        assert.equal(task.atomicGroup, task.entryId);
        assert.equal(linked.atomicGroup, task.entryId);
        assert.equal(task.status, linked.status);
        assert.deepEqual(task.effectKeys, []);
      }
      const waiting = await h.engine.open(turn.context);
      const stored = waiting.sessions.find((entry) => entry.sessionId === turn.context.sessionId)!
        .preparations!.find((entry) => entry.userMessageId === turn.userObservation.id)!;
      assert.deepEqual(JSON.parse(stored.decision!.json).operationOutcomes, prepared.decision.operationOutcomes);
      assert.equal(stored.effectHistory, undefined);
      assert.equal(waiting.units.some((unit) => unit.content === "用户的称呼是小林"), false);
      if (relation !== "continue") {
        assert.equal(stored.routingEffects, undefined);
        assert.equal(stored.routing, undefined);
        assert.equal(stored.linked, undefined);
        assert.equal(stored.groundedDecision, undefined);
      }
      const active = h.restart();
      const restored = await active.prepare(turn);
      assert.deepEqual(restored.decision.operationOutcomes, prepared.decision.operationOutcomes);
      const result = await active.finish(restored, { observations: [], finishReason: "complete" });
      assert.equal(result.operationResult?.fulfillment, "partial");
      assert.equal(result.operationResult?.outcomes?.find((entry) => entry.entryId === independent.entryId)?.status, "applied");
      assert.equal(result.operationResult?.outcomes?.find((entry) => entry.entryId === linked.entryId)?.status, linked.status);
      const saved = await h.engine.open(turn.context);
      assert.deepEqual(saved.narrative.tasks.map((entry) => entry.id), [existingTask.id]);
      assert.equal(saved.narrative.taskRelations.length, 0);
      const session = saved.sessions.find((entry) => entry.sessionId === turn.context.sessionId)!;
      assert.equal(session.currentTaskId, existingTask.id);
      if (relation !== "continue") {
        assert.deepEqual(saved.narrative.tasks, [existingTask]);
        assert.deepEqual(session.focus, focus);
      }
      assert.equal(saved.units.filter((unit) => unit.content === "用户的称呼是小林").length, 1);
      const committed = session.preparations!.find((entry) => entry.userMessageId === turn.userObservation.id)!;
      assert.deepEqual(JSON.parse(committed.operationResult!.json), result.operationResult);
      assert.ok(committed.effectHistory?.some((entry) => entry.objectKind === "unit" && entry.attribution.entryId === independent.entryId));
      assert.equal(committed.effectHistory?.some((entry) => entry.attribution.entryId === linked.entryId), false);
      const repeated = await h.restart().finish(restored, { observations: [], finishReason: "complete" });
      assert.deepEqual(repeated.operationResult, result.operationResult);
      assert.deepEqual(await h.engine.open(turn.context), saved);
    });
  }
}

test("B3-B4 turns an unresolved source reference into a clarification Probe", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const turn = input("unresolved-source", "帮我把之前的工作单独整理成判断", "unresolved-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "进展判断", confidence: 0.99 },
    linkedTask: {
      action: "create",
      sourceTaskIds: [],
      title: "进展判断",
      summary: "整理来源进展",
      confidence: 0.99,
    },
  });
  const prepared = await runtime.prepare(turn);
  const document = await engine.open(turn.context);
  assert.equal(document.narrative.taskRelations.length, 0);
  assert.equal(prepared.view.probes.length, 1);
  assert.match(prepared.view.probes[0]?.question ?? "", /关联哪项已有工作/u);
});

test("B3-B4 resolves a unique natural targetTaskReference without requiring an internal ID", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const source = {
    id: "target-natural-task",
    application: "coding" as const,
    title: "账单 CSV 导出",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "账单导出工作",
    epochId: "target-natural-epoch",
    sourceIds: [],
    updatedAt: 1_700_000_000_000,
  };
  const seed = makeContext({ turnId: "target-seed", sessionId: "target-seed" });
  await engine.update(seed.entityId, (document) => {
    engine.applyPatches(document, [{ op: "upsert_task", spaceId: "plain", task: source }]);
  });
  const turn = input("target-natural-turn", "继续账单 CSV 导出", "target-natural-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "continue", targetTaskReference: "账单 CSV 导出", confidence: 0.99 },
  });
  const prepared = await runtime.prepare(turn);
  assert.equal(prepared.taskId, source.id);
  assert.equal(prepared.decision.transition?.toTaskId, source.id);
});

test("B3-B4 reads a sole linked source when the model omits source and relation IDs", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const source = {
    id: "sole-source-task",
    application: "coding" as const,
    title: "唯一来源工作",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: "来源摘要",
    epochId: "sole-source-epoch",
    sourceIds: [],
    updatedAt: 1_700_000_000_000,
  };
  const seed = makeContext({ turnId: "sole-seed", sessionId: "sole-seed" });
  await engine.update(seed.entityId, (document) => {
    engine.applyPatches(document, [{ op: "upsert_task", spaceId: "plain", task: source }]);
  });
  const createTurn = input("sole-create", "建立一个读取来源进展的工作", "sole-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "来源汇总", summary: "汇总来源", confidence: 0.99 },
    linkedTask: { action: "create", sourceTaskIds: [source.id], relationKind: "reference", confidence: 0.99 },
  });
  const linked = await runtime.prepare(createTurn);
  await runtime.finish(linked, { observations: [], finishReason: "complete" });
  const readTurn = input("sole-read", "继续使用这个关联工作的来源进展", "sole-read-session");
  const readInput = {
    ...readTurn,
    context: { ...readTurn.context, taskId: linked.taskId },
    userObservation: { ...readTurn.userObservation, context: { ...readTurn.userObservation.context, taskId: linked.taskId } },
  };
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "continue", targetTaskId: linked.taskId, confidence: 0.99 },
    linkedTask: { action: "read", sourceTaskIds: [], confidence: 0.99 },
  });
  const read = await runtime.prepare(readInput);
  assert.equal(read.decision.linkedTaskReads?.length, 1);
  assert.equal(read.decision.linkedTaskReads?.[0]?.task?.id, source.id);
  assert.equal(read.view.probes.length, 0);
});

test("B3-B4 probes instead of guessing when a natural source reference matches two Tasks", async (t) => {
  const { client, engine, runtime } = await harness(t);
  const tasks = ["ambiguous-source-a", "ambiguous-source-b"].map((id) => ({
    id,
    application: "coding" as const,
    title: "同名导出工作",
    status: "active" as const,
    narrativeRole: "mainline" as const,
    summary: id,
    epochId: `${id}-epoch`,
    sourceIds: [],
    updatedAt: 1_700_000_000_000,
  }));
  const seed = makeContext({ turnId: "ambiguous-seed", sessionId: "ambiguous-seed" });
  await engine.update(seed.entityId, (document) => {
    engine.applyPatches(document, tasks.map((task) => ({ op: "upsert_task" as const, spaceId: "plain", task })));
  });
  const turn = input("ambiguous-linked", "把同名导出工作整理成判断", "ambiguous-session");
  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "new", title: "导出判断", confidence: 0.99 },
    linkedTask: { action: "create", sourceTaskIds: [], sourceTaskReferences: ["同名导出工作"], confidence: 0.99 },
  });
  const prepared = await runtime.prepare(turn);
  const document = await engine.open(turn.context);
  assert.equal(document.narrative.taskRelations.length, 0);
  assert.equal(prepared.view.probes.length, 1);
  assert.match(prepared.view.probes[0]?.question ?? "", /已有工作|关联哪项/u);
});

test("Plain and DDP use the same linked Task relation flow while keeping spaces separate", async () => {
  const document = createEmptyMemoryDocument("entity-plain-ddp-linked", 10);
  document.narrativeSpaces.push({
    id: "ddp", protocolId: "ddp", protocolVersion: "1", mode: "narrative", status: "active",
    state: structuredClone(document.narrativeSpaces[0]!.state),
  });
  const plain = document.narrativeSpaces.find((space) => space.id === "plain")!;
  const ddp = document.narrativeSpaces.find((space) => space.id === "ddp")!;
  const engine = new MemoryEngine({
    async load() { return document; }, async save() {}, async update<T>(_id: string, mutate: (value: typeof document) => T | Promise<T>) { return mutate(document); }, async delete() {},
  });
  const source = (id: string) => ({
    id, application: "coding" as const, title: id, status: "active" as const,
    narrativeRole: "mainline" as const, summary: id, epochId: `${id}-epoch`, sourceIds: [], updatedAt: 10,
  });
  plain.state.tasks.push(source("plain-source"));
  ddp.state.tasks.push(source("ddp-source"));
  engine.createLinkedTask(document, { narrativeSpaceId: "plain", sourceTaskId: "plain-source", title: "Plain linked", readScope: ["task"] });
  engine.createLinkedTask(document, { narrativeSpaceId: "ddp", sourceTaskId: "ddp-source", title: "DDP linked", readScope: ["task"] });
  assert.equal(plain.state.taskRelations.length, 1);
  assert.equal(ddp.state.taskRelations.length, 1);
  assert.equal(plain.state.taskRelations[0]?.protocolId, "plain");
  assert.equal(ddp.state.taskRelations[0]?.protocolId, "ddp");
  assert.equal(plain.state.taskRelations[0]?.sourceTaskId, "plain-source");
  assert.equal(ddp.state.taskRelations[0]?.sourceTaskId, "ddp-source");
  const [plainRead, ddpRead] = [
    engine.readTaskRelation(document, { narrativeSpaceId: "plain", relationId: plain.state.taskRelations[0]!.id, linkedTaskId: plain.state.taskRelations[0]!.linkedTaskId }),
    engine.readTaskRelation(document, { narrativeSpaceId: "ddp", relationId: ddp.state.taskRelations[0]!.id, linkedTaskId: ddp.state.taskRelations[0]!.linkedTaskId }),
  ];
  const results = await Promise.all([plainRead, ddpRead]);
  assert.deepEqual(results.map((result) => result.task?.id), ["plain-source", "ddp-source"]);
  assert.deepEqual(results.map((result) => result.status), ["found", "found"]);
});
