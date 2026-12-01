import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { TurnPreparationError } from "../src/core/errors.js";
import type {
  JsonCompletionRequest,
  LlmClient,
  LlmResult,
  LlmUsage,
} from "../src/llm/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import { createLlmMemoryProtocol } from "../src/protocol/LlmMemoryProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { noOpUnderstanding } from "./fake-llm.js";
import { makeContext, makeObservation } from "./helpers.js";

const EMPTY_USAGE: LlmUsage = {
  inputTokens: 10,
  outputTokens: 2,
  totalTokens: 12,
  cacheReadTokens: 8,
};

test("switch changes the visible task immediately and consolidates the frozen segment in background", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-switch-flow-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new ControlledCognitionClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 100 });
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer(),
    now: () => 100,
  });

  client.enqueueSignal(taskSignal("new", { title: "Task A", goal: "Implement A" }));
  const first = await controller.prepareTurn(turnInput("a1", "Implement task A"));
  const firstEpoch = first.frames.filter((frame) => frame.stability === "epoch");
  await controller.finishTurn(first, {
    observations: [assistantObservation(first.context, "A is partially complete", "a1-answer")],
    finishReason: "complete",
  });

  client.enqueueSignal(taskSignal("aside", {
    targetTaskId: first.taskId,
    title: "Task B",
    goal: "Answer B",
  }));
  client.enqueueSegment(segmentResult("A was suspended after partial implementation"));
  const second = await controller.prepareTurn(turnInput("b1", "As an aside, answer task B"));
  assert.notEqual(second.taskId, first.taskId);
  const bProjection = await controller.prepareInvocation({
    context: invocation("b1", second, "inv-b1"),
    hostMessageIds: ["a1", "b1"],
  });
  assert.deepEqual(bProjection?.visibleTurnIds, ["b1"]);
  assert.equal(client.segmentCompleted, 0);
  await controller.finishTurn(second, {
    observations: [assistantObservation(second.context, "B answer", "b1-answer")],
    finishReason: "complete",
  });

  client.enqueueSignal({
    ...taskSignal("resume", { targetTaskId: first.taskId }),
    task: {
      relation: "resume",
      targetTaskId: first.taskId,
      confidence: 0.99,
    },
    promptNotes: ["Current-call instruction only"],
  });
  client.enqueueSegment(segmentResult("B was answered and closed"));
  const third = await controller.prepareTurn(turnInput("a2", "Continue task A"));
  const aProjection = await controller.prepareInvocation({
    context: invocation("a2", third, "inv-a2"),
    hostMessageIds: ["a1", "b1", "a2"],
  });
  assert.equal(third.taskId, first.taskId);
  assert.deepEqual(aProjection?.visibleTurnIds, ["a1", "a2"]);
  const resumedEpoch = third.frames.filter((frame) => frame.stability === "epoch");
  assert.equal(resumedEpoch.length, firstEpoch.length);
  const storyFrame = resumedEpoch.find((frame) => frame.content.includes("task story index"));
  assert.ok(storyFrame, "resumed task must expose its story index");
  assert.match(storyFrame.content, /task_opened/);
  assert.match(storyFrame.content, /task_suspended/);
  assert.match(storyFrame.content, /task_resumed/);
  const taskFrame = resumedEpoch.find((frame) => frame.content.includes("Current task:"));
  assert.ok(taskFrame, "resumed task must expose task identity");
  assert.ok(taskFrame.content.includes(first.taskId!), "task frame must contain the resumed task ID");
  assert.equal(client.segmentCompleted, 0);

  await controller.finishTurn(third, { observations: [], finishReason: "complete" });
  client.releaseSegments();
  await Promise.all([
    controller.awaitConsolidation(first.segmentId!),
    controller.awaitConsolidation(second.segmentId!),
  ]);
  const document = await engine.open(third.context);
  assert.equal(document.narrative.checkpoints.length, 2);
  assert.equal(document.narrative.tasks.find((task) => task.id === first.taskId)?.summary, "Implement A");
  assert.equal(client.requests.filter((purpose) => purpose === "signal_understanding").length, 3);
  assert.equal(client.requests.filter((purpose) => purpose === "segment_understanding").length, 2);
});

test("an explicit missing Task target fails instead of falling back to focus or creating a task", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-task-target-boundary-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new ControlledCognitionClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 100 });
  const protocol = createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } });
  const controller = new PromptFlowController({
    engine,
    protocol,
    composer: new PromptComposer(),
    now: () => 100,
  });

  client.enqueueSignal(taskSignal("new", { title: "Existing task", goal: "Keep this task" }));
  const first = await controller.prepareTurn(turnInput("target-a", "Start the existing task"));
  await controller.finishTurn(first, { observations: [], finishReason: "complete" });

  const missingId = "task-from-another-space";
  client.enqueueSignal(taskSignal("continue", { targetTaskId: missingId }));
  await assert.rejects(
    controller.prepareTurn(turnInput("target-b", "Continue the explicitly named task")),
    (error: unknown) => {
      assert.ok(error instanceof TurnPreparationError);
      assert.equal(error.diagnostic.phase, "route");
      assert.equal(error.diagnostic.errorType, "InvalidMemoryOperationError");
      return true;
    },
  );

  const document = await engine.open(first.context);
  assert.equal(document.narrative.tasks.length, 1);
  assert.equal(document.narrative.tasks[0]?.id, first.taskId);
  assert.equal(document.narrative.tasks.some((task) => task.id === missingId), false);
});

test("an empty entity cannot resume a nonexistent Task from a bare continue request", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-empty-continue-boundary-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new ControlledCognitionClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 100 });
  const controller = new PromptFlowController({
    engine,
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } }),
    composer: new PromptComposer(),
    now: () => 100,
  });

  const missingId = "task-from-another-empty-entity";
  client.enqueueSignal(taskSignal("continue", { targetTaskId: missingId }));
  await assert.rejects(
    controller.prepareTurn(turnInput("empty-continue", "Continue")),
    (error: unknown) => {
      assert.ok(error instanceof TurnPreparationError);
      assert.equal(error.diagnostic.phase, "route");
      assert.equal(error.diagnostic.errorType, "InvalidMemoryOperationError");
      return true;
    },
  );

  const document = await engine.open(makeContext());
  assert.equal(document.narrative.tasks.length, 0);
  assert.equal(document.narrative.items.length, 0);
  assert.equal(document.narrative.segments.length, 0);
});

test("a session boundary freezes its active segment without globally closing the task", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-session-boundary-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new ControlledCognitionClient();
  const store = new JsonFileStore(root);
  const engine = new MemoryEngine(store, { now: () => 200 });
  const controller = new PromptFlowController({
    engine,
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } }),
    composer: new PromptComposer(),
    now: () => 200,
  });

  client.enqueueSignal(taskSignal("new", { title: "Task C", goal: "Continue task C later" }));
  const prepared = await controller.prepareTurn({
    ...turnInput("c1", "Start task C"),
    context: makeContext({ sessionId: "session-boundary", turnId: "c1", now: 200 }),
    userObservation: makeObservation({
      id: "c1",
      content: "Start task C",
      context: makeContext({ sessionId: "session-boundary", turnId: "c1", now: 200 }),
      timestamp: 200,
    }),
  });
  await controller.finishTurn(prepared, {
    observations: [assistantObservation(prepared.context, "Task C is ready", "c1-answer")],
    finishReason: "complete",
  });

  client.enqueueSegment(segmentResult("Task C was suspended at the new-session boundary"));
  const segmentId = await controller.closeSessionSegment(prepared.context, "suspended");
  assert.equal(segmentId, prepared.segmentId);

  // Simulate a delayed host write restoring the stale pointer while consolidation is pending.
  await store.update(prepared.context.entityId, (document) => {
    const session = document.sessions.find((candidate) => candidate.sessionId === prepared.context.sessionId);
    if (session !== undefined) session.activeSegmentId = prepared.segmentId;
  });
  client.releaseSegments();
  await controller.awaitConsolidation(prepared.segmentId!);

  const document = await engine.open(prepared.context);
  const task = document.narrative.tasks.find((candidate) => candidate.id === prepared.taskId);
  const segment = document.narrative.segments.find((candidate) => candidate.id === prepared.segmentId);
  const checkpoint = document.narrative.checkpoints.find((candidate) => candidate.segmentId === prepared.segmentId);
  const session = document.sessions.find((candidate) => candidate.sessionId === prepared.context.sessionId);
  assert.equal(task?.status, "active");
  assert.equal(task?.activeSegmentId, prepared.segmentId);
  assert.equal(segment?.status, "consolidated");
  assert.equal(checkpoint?.status, "suspended");
  assert.equal(session?.activeSegmentId, undefined);
});

test("an immediate cross-session resume uses frozen Raw while its checkpoint is pending", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-session-recovery-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  const client = new ControlledCognitionClient();
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => 300 });
  const controller = new PromptFlowController({
    engine,
    protocol: createLlmMemoryProtocol({ client, policies: { defaultModel: "fake" } }),
    composer: new PromptComposer(),
    now: () => 300,
  });

  client.enqueueSignal(taskSignal("new", { title: "Recoverable task", goal: "Remember pending result" }));
  const first = await controller.prepareTurn(turnInputInSession(
    "session-old",
    "old-1",
    "Start the recoverable task",
    300,
  ));
  await controller.finishTurn(first, {
    observations: [assistantObservation(first.context, "Pending result is DELTA-417", "old-answer")],
    finishReason: "complete",
  });

  client.enqueueSegment(segmentResult("The pending result was saved"));
  assert.equal(await controller.closeSessionSegment(first.context, "suspended"), first.segmentId);

  client.enqueueSignal(taskSignal("resume", { targetTaskId: first.taskId }));
  const resumed = await controller.prepareTurn(turnInputInSession(
    "session-new",
    "new-1",
    "Resume the recoverable task",
    300,
  ));
  assert.equal(resumed.taskId, first.taskId);
  const recoveryFrame = resumed.frames.find(
    (frame) => frame.kind === "evidence" && frame.content.includes("DELTA-417"),
  );
  assert.ok(recoveryFrame);
  assert.match(recoveryFrame.content, /Historical evidence from a closed segment/u);
  assert.match(recoveryFrame.content, /is not a current instruction/u);

  client.releaseSegments();
  await controller.awaitConsolidation(first.segmentId!);
});

class ControlledCognitionClient implements LlmClient {
  readonly requests: string[] = [];
  segmentCompleted = 0;
  private readonly signals: unknown[] = [];
  private readonly segments: unknown[] = [];
  private release!: () => void;
  private readonly gate = new Promise<void>((resolve) => {
    this.release = resolve;
  });

  enqueueSignal(value: unknown): void {
    this.signals.push(value);
  }

  enqueueSegment(value: unknown): void {
    this.segments.push(value);
  }

  releaseSegments(): void {
    this.release();
  }

  async completeJson<T>(request: JsonCompletionRequest<T>): Promise<LlmResult<T>> {
    this.requests.push(request.purpose);
    const segment = request.purpose === "segment_understanding";
    if (segment) await this.gate;
    const queue = segment ? this.segments : this.signals;
    const raw = queue.shift();
    if (raw === undefined) throw new Error(`No fake response for ${request.purpose}`);
    if (segment) this.segmentCompleted += 1;
    return {
      value: request.parse(raw),
      rawText: JSON.stringify(raw),
      model: "fake",
      usage: EMPTY_USAGE,
      durationMs: 1,
    };
  }
}

function taskSignal(
  relation: "new" | "aside" | "resume" | "continue",
  task: { targetTaskId?: string; title?: string; goal?: string },
) {
  return {
    ...noOpUnderstanding(),
    task: {
      relation,
      ...task,
      constraints: [],
      decisions: [],
      summary: task.goal,
      confidence: 0.99,
    },
  };
}

function segmentResult(summary: string) {
  return {
    schemaVersion: 1,
    memories: [],
    checkpoint: {
      status: "suspended",
      summary,
      anchors: [{ kind: "process", text: summary, sourceIndexes: [0] }],
    },
    compressionHint: "none",
  };
}

function turnInput(turnId: string, content: string) {
  return turnInputInSession("session-main", turnId, content, 100);
}

function turnInputInSession(sessionId: string, turnId: string, content: string, now: number) {
  const context = makeContext({ sessionId, turnId, now });
  return {
    context,
    userObservation: makeObservation({ id: turnId, content, context, timestamp: now }),
    transcript: {
      messages: [{ messageId: turnId, role: "user" as const, text: content, sourceIds: [turnId] }],
      visibleSourceIds: [turnId],
    },
  };
}

function assistantObservation(
  context: ReturnType<typeof makeContext>,
  content: string,
  id: string,
) {
  return makeObservation({ id, role: "assistant", content, context, timestamp: 101 });
}

function invocation(
  turnId: string,
  prepared: Awaited<ReturnType<PromptFlowController["prepareTurn"]>>,
  invocationId: string,
) {
  return {
    sessionId: prepared.context.sessionId,
    turnId,
    invocationId,
    actorId: "build",
    actorKind: "primary" as const,
    purpose: "model",
    taskId: prepared.taskId,
    segmentId: prepared.segmentId,
    epochId: prepared.epochId,
    visibilityKey: `primary:${prepared.taskId}`,
  };
}
