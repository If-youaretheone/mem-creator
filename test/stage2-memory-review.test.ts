import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createEntrustProtocol } from "../src/protocol/EntrustProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import type { MemoryStore } from "../src/storage/MemoryStore.js";
import type { MemoryDocument, MemoryUnit } from "../src/core/types.js";
import { FakeLlmClient, noOpSegmentUnderstanding, noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

const now = Date.parse("2026-07-23T12:00:00+08:00");
const policies = { defaultModel: "fake", default: { maxOutputTokens: "auto" as const } };

test("A -> memory review -> A keeps task focus and segment history pure", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "stage2-review-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new FakeLlmClient();
  const store = new TrackingStore(new JsonFileStore(root));
  const engine = new MemoryEngine(store, { now: () => now });
  const protocol = createEntrustProtocol({ client, policies });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => now,
  });

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "实现 PromptFlow 网关",
      goal: "完成调用级记忆投影",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
  });
  const firstInput = turnInput("a1", "开始实现 PromptFlow 网关");
  const first = await controller.prepareTurn(firstInput);
  assert.equal(first.purpose, "task");
  await controller.finishTurn(first, {
    observations: [assistantObservation(firstInput.context, "已建立任务")],
    finishReason: "complete",
  });

  const beforeReview = await engine.open(firstInput.context);
  const focusBefore = structuredClone(beforeReview.sessions[0]?.focus);
  const segmentBefore = beforeReview.narrative.segments.find((item) => item.id === first.segmentId);
  const segmentSourceIds = [...(segmentBefore?.sourceIds ?? [])];
  const taskCount = beforeReview.narrative.tasks.length;

  client.enqueue({
    ...noOpUnderstanding(),
    review: {
      intent: "historical_task_review",
      temporal: { kind: "relative_day", offsetDays: 0, originalText: "今天" },
      statuses: ["active", "paused"],
      includeEvidence: false,
      confidence: 0.99,
    },
  });
  const reviewInput = turnInput("review-1", "今天还有什么事没做完？");
  const review = await controller.prepareTurn(reviewInput);
  assert.equal(review.purpose, "memory_review");
  assert.equal(review.taskId, undefined);
  assert.equal(review.segmentId, undefined);
  assert.equal(review.review?.result.kind, "task_status");
  if (review.review?.result.kind === "task_status") {
    assert.equal(review.review.result.entries[0]?.task.id, first.taskId);
  }
  assert.ok(review.frames.some((frame) => frame.content.includes("Read-only memory review")));
  assert.ok(review.frames.every((frame) => frame.stability !== "epoch"));

  const reviewProjection = await controller.prepareInvocation({
    context: {
      sessionId: reviewInput.context.sessionId,
      turnId: reviewInput.context.turnId,
      invocationId: "inv-review",
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      epochId: review.epochId,
      visibilityKey: "review",
    },
    hostMessageIds: ["a1", "review-1"],
  });
  assert.deepEqual(reviewProjection?.visibleTurnIds, []);
  assert.deepEqual(reviewProjection?.historyTaskIds, []);
  assert.equal(reviewProjection?.tailFrames.some((frame) => frame.content.includes("实现 PromptFlow 网关")), true);
  assert.equal(store.evidenceLoads, 0);

  await controller.finishTurn(review, {
    observations: [assistantObservation(reviewInput.context, "PromptFlow 网关仍未完成")],
    finishReason: "complete",
  });
  const afterReview = await engine.open(reviewInput.context);
  assert.equal(afterReview.narrative.tasks.length, taskCount);
  assert.deepEqual(afterReview.sessions[0]?.focus, focusBefore);
  const segmentAfter = afterReview.narrative.segments.find((item) => item.id === first.segmentId);
  assert.deepEqual(segmentAfter?.sourceIds, segmentSourceIds);
  const reviewTurn = afterReview.sessions[0]?.turns.find((turn) => turn.turnId === "review-1");
  assert.equal(reviewTurn?.purpose, "memory_review");
  assert.equal(reviewTurn?.taskId, undefined);
  assert.ok(afterReview.units
    .filter((unit) => unit.turnId === "review-1")
    .every((unit) => unit.taskId === undefined));

  client.enqueue({
    ...noOpUnderstanding(),
    review: {
      intent: "memory_lookup",
      query: "PromptFlow",
      includeEvidence: true,
      confidence: 0.99,
    },
  });
  const evidenceInput = turnInput("review-2", "精确核对 PromptFlow 任务的原话");
  const evidenceReview = await controller.prepareTurn(evidenceInput);
  assert.equal(evidenceReview.purpose, "memory_review");
  assert.ok(evidenceReview.review?.evidence.some((unit) => unit.level === "raw"));
  assert.equal(
    evidenceReview.frames.filter((frame) => frame.kind === "evidence").length,
    evidenceReview.review?.evidence.length,
  );
  assert.equal(store.evidenceLoads, 1);
  await controller.finishTurn(evidenceReview, {
    observations: [assistantObservation(evidenceInput.context, "原始记录已核对")],
    finishReason: "complete",
  });

  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "continue", targetTaskId: first.taskId, confidence: 0.99 },
  });
  const resumedInput = turnInput("a2", "继续");
  const resumed = await controller.prepareTurn(resumedInput);
  assert.equal(resumed.purpose, "task");
  assert.equal(resumed.taskId, first.taskId);
  assert.equal(resumed.segmentId, first.segmentId);
  const resumedProjection = await controller.prepareInvocation({
    context: {
      sessionId: resumedInput.context.sessionId,
      turnId: resumedInput.context.turnId,
      invocationId: "inv-a2",
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      taskId: resumed.taskId,
      segmentId: resumed.segmentId,
      epochId: resumed.epochId,
      visibilityKey: "task-a",
    },
    hostMessageIds: ["a1", "review-1", "review-2", "a2"],
  });
  assert.deepEqual(resumedProjection?.visibleTurnIds, ["a1", "a2"]);
});

test("two cross-session tonight notes form separate events and exact review opens one source", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "stage2-tonight-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  let clock = Date.parse("2026-07-21T19:00:00+08:00");
  const client = new FakeLlmClient();
  const store = new TrackingStore(new JsonFileStore(root));
  const engine = new MemoryEngine(store, { now: () => clock });
  const protocol = createEntrustProtocol({ client, policies });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer({ stableInstructions: [protocol.stableInstruction ?? ""] }),
    now: () => clock,
  });

  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "new",
      title: "Evening log ZEPHYR-619",
      goal: "Keep dated evening notes",
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
    events: [{
      relation: "create",
      kind: "fact",
      summary: "The user plans to attend a reading group at the south-city bookstore.",
      temporal: { kind: "calendar_date", year: 2026, month: 7, day: 21, originalText: "July 21" },
      anchors: [{ kind: "time", text: "tonight", sourceIndexes: [0] }],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  const firstInput = datedTurnInput("tonight-a", "tonight-1", "Tonight I will attend a reading group at the south-city bookstore.", clock);
  const first = await controller.prepareTurn(firstInput);
  await controller.finishTurn(first, { observations: [], finishReason: "complete" });

  clock = Date.parse("2026-07-23T19:00:00+08:00");
  client.enqueue({
    ...noOpUnderstanding(),
    task: {
      relation: "resume",
      targetTaskId: first.taskId,
      constraints: [],
      decisions: [],
      confidence: 0.99,
    },
    events: [{
      relation: "create",
      kind: "fact",
      summary: "The user plans to sort photos at home and not go out.",
      temporal: { kind: "calendar_date", year: 2026, month: 7, day: 23, originalText: "July 23" },
      anchors: [{ kind: "time", text: "tonight", sourceIndexes: [0] }],
      sourceIndexes: [0],
      confidence: 0.99,
    }],
  });
  client.enqueue(noOpSegmentUnderstanding());
  const secondInput = datedTurnInput("tonight-b", "tonight-2", "Continue the Evening log: tonight I will sort photos at home and not go out.", clock);
  const second = await controller.prepareTurn(secondInput);
  if (first.segmentId !== undefined) await controller.awaitConsolidation(first.segmentId);
  await controller.finishTurn(second, { observations: [], finishReason: "complete" });

  client.enqueue({
    ...noOpUnderstanding(),
    task: { relation: "uncertain", confidence: 0.99 },
    probe: {
      question: "Should I resume a task?",
      reason: "The task relation is uncertain.",
      confidence: 0.99,
    },
    review: {
      intent: "timeline_review",
      taskReference: "Evening log ZEPHYR-619",
      query: "tonight",
      includeEvidence: true,
      confidence: 0.99,
    },
  });
  const timelineInput = datedTurnInput(
    "tonight-review",
    "tonight-3",
    "In Evening log ZEPHYR-619, which dates did both mentions of tonight mean?",
    clock + 1,
  );
  const timeline = await controller.prepareTurn(timelineInput);
  assert.equal(timeline.review?.intent, "timeline_review");
  assert.equal(timeline.review?.result.kind, "event_occurrences");
  const facts = timeline.review?.result.kind === "event_occurrences"
    ? timeline.review.result.occurrences.map(({ event }) => event).filter((event) => event.kind === "fact")
    : [];
  assert.equal(facts.length, 2);
  assert.deepEqual(facts.map((event) => event.originalTimeText), ["Tonight", "tonight"]);
  assert.deepEqual(
    facts.map((event) => new Date(event.occurredAt?.start ?? 0).toISOString()),
    ["2026-07-20T16:00:00.000Z", "2026-07-22T16:00:00.000Z"],
  );
  assert.notDeepEqual(facts[0]?.sourceIds, facts[1]?.sourceIds);
  assert.deepEqual(timeline.review?.evidence, []);
  assert.equal(timeline.frames.some((frame) => frame.kind === "probe"), false);
  assert.equal(store.evidenceLoads, 0);
  await controller.finishTurn(timeline, { observations: [], finishReason: "complete" });

  client.enqueue({
    ...noOpUnderstanding(),
    review: {
      intent: "memory_lookup",
      taskReference: "Evening log ZEPHYR-619",
      query: "tonight",
      includeEvidence: true,
      confidence: 0.99,
    },
  });
  const exactInput = datedTurnInput("tonight-exact", "tonight-4", "Quote my July 21 note exactly.", clock + 2);
  const exact = await controller.prepareTurn(exactInput);
  const raw = exact.review?.evidence.filter((unit) => unit.level === "raw") ?? [];
  assert.equal(exact.review?.result.kind, "memory_lookup");
  if (exact.review?.result.kind === "memory_lookup") {
    assert.equal(exact.review.result.occurrences.filter(({ event }) => event.kind === "fact").length, 1);
  }
  assert.equal(raw.length, 1);
  assert.equal(raw[0]?.turnId, "tonight-1");
  assert.equal(exact.frames.filter((frame) => frame.kind === "evidence").length, raw.length);
});

class TrackingStore implements MemoryStore {
  evidenceLoads = 0;

  constructor(private readonly delegate: MemoryStore) {}

  load(entityId: string): Promise<MemoryDocument> {
    return this.delegate.load(entityId);
  }

  loadIndex(entityId: string): Promise<MemoryDocument> {
    return this.delegate.loadIndex?.(entityId) ?? this.delegate.load(entityId);
  }

  loadEvidence(entityId: string, sourceIds: readonly string[]): Promise<MemoryUnit[]> {
    this.evidenceLoads += 1;
    return this.delegate.loadEvidence?.(entityId, sourceIds) ?? Promise.resolve([]);
  }

  save(entityId: string, document: MemoryDocument): Promise<void> {
    return this.delegate.save(entityId, document);
  }

  update<T>(
    entityId: string,
    mutate: (document: MemoryDocument) => T | Promise<T>,
  ): Promise<T> {
    return this.delegate.update(entityId, mutate);
  }

  delete(entityId: string): Promise<void> {
    return this.delegate.delete(entityId);
  }
}

function turnInput(id: string, content: string) {
  const context = makeContext({
    turnId: id,
    now,
    timezone: "Asia/Shanghai",
    purpose: "execute",
  });
  return {
    context,
    userObservation: makeObservation({ id, content, context, timestamp: now }),
    transcript: {
      messages: [{ messageId: id, role: "user" as const, text: content, sourceIds: [id] }],
      visibleSourceIds: [id],
    },
  };
}

function assistantObservation(context: ReturnType<typeof makeContext>, content: string) {
  return makeObservation({
    id: `${context.turnId}-assistant`,
    role: "assistant",
    content,
    context,
    timestamp: now + 1,
  });
}

function datedTurnInput(sessionId: string, turnId: string, content: string, timestamp: number) {
  const context = makeContext({
    sessionId,
    turnId,
    now: timestamp,
    timezone: "Asia/Shanghai",
    purpose: "execute",
  });
  return {
    context,
    userObservation: makeObservation({ id: turnId, content, context, timestamp }),
    transcript: {
      messages: [{ messageId: turnId, role: "user" as const, text: content, sourceIds: [turnId] }],
      visibleSourceIds: [turnId],
    },
  };
}
