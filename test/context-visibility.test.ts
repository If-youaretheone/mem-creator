import assert from "node:assert/strict";
import test from "node:test";
import type { AssistantMessage, Part, UserMessage } from "@opencode-ai/sdk";

import { projectVisibleMessages } from "../src/adapters/opencode/message-transform.js";
import { hashContent } from "../src/core/memory-tape.js";
import type {
  PromptFrame,
  TaskState,
  TurnContext,
  TurnRecord,
} from "../src/core/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import type { PromptProjection } from "../src/prompt-flow/types.js";
import {
  collectVisibleFrameIds,
  collectVisibleHostTurns,
  resolveVisibilityDirective,
} from "../src/prompt-flow/visibility.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";

test("visibility directive retains child history and hides sibling history", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const parent = task("task-a", "mainline");
  const child = task("task-b", "subtopic", parent.id);
  const sibling = task("task-c", "subtopic", parent.id);
  document.narrative.tasks.push(parent, child, sibling);
  document.sessions.push({
    sessionId: "session-1",
    focus: {
      mainThreadId: parent.id,
      currentThreadId: child.id,
      returnThreadId: parent.id,
      currentRole: "subtopic",
    },
    turns: [turn("b1", child.id), turn("c1", sibling.id)],
  });
  const visibility = resolveVisibilityDirective(
    document,
    context(child.id),
    child.id,
    { contextTaskIds: [parent.id], historyTaskIds: [child.id] },
  );

  assert.deepEqual(visibility.contextTaskIds, [parent.id]);
  assert.deepEqual(visibility.historyTaskIds, [child.id]);
  assert.deepEqual(visibility.visibleTaskIds, [parent.id, child.id]);
  assert.deepEqual(
    collectVisibleHostTurns(document, visibility, ["b1", "c1"]).map((item) => item.turnId),
    ["b1"],
  );
});

test("new inherited context is anchored at the current turn and is not duplicated", () => {
  const parent = task("task-a", "mainline");
  const composer = new PromptComposer();
  const inherited = composer.buildInheritedTaskFrames(parent)[0]!;
  const childEpoch = frame("child epoch", "frame-child-epoch", "epoch");
  const b1 = user("b1");
  const b1Answer = assistant("b1-answer", b1.id);
  const b2 = user("b2");
  const messages = [
    { info: b1, parts: [text(b1, "child history")] },
    { info: b1Answer, parts: [text(b1Answer, "child answer")] },
    { info: b2, parts: [text(b2, "current child question")] },
  ];
  const turns = [turn("b1", "task-b")];
  const projection = projectionFor("b2", ["b1", "b2"], childEpoch, inherited);
  const projected = projectVisibleMessages(messages, projection, turns);

  assert.deepEqual(projected[0]?.parts, messages[0]?.parts);
  assert.equal(hasFrame(projected[2]?.parts ?? [], inherited.id), true);
  assert.equal(hasFrame(projected[0]?.parts ?? [], inherited.id), false);

  const savedTurns = [
    turns[0]!,
    { ...turn("b2", "task-b"), frameSnapshot: [childEpoch, inherited] },
  ];
  const document = createEmptyMemoryDocument("user-1", 1);
  document.narrative.tasks.push(parent, task("task-b", "subtopic", parent.id));
  document.sessions.push({
    sessionId: "session-1",
    focus: { mainThreadId: parent.id, currentThreadId: "task-b", currentRole: "subtopic" },
    turns: savedTurns,
  });
  const visibility = resolveVisibilityDirective(
    document,
    context("task-b"),
    "task-b",
    { contextTaskIds: [parent.id] },
  );
  assert.equal(collectVisibleFrameIds(document, visibility, ["b1", "b2"]).has(inherited.id), true);
});

function projectionFor(
  turnId: string,
  visibleTurnIds: string[],
  epochFrame: PromptFrame,
  tailFrame: PromptFrame,
): PromptProjection {
  return {
    context: {
      sessionId: "session-1",
      turnId,
      invocationId: `inv-${turnId}`,
      actorId: "primary",
      actorKind: "primary",
      purpose: "model",
      taskId: "task-b",
      segmentId: "segment-b",
      epochId: "epoch-b",
      visibilityKey: "primary:task-b",
    },
    visibleTaskIds: ["task-a", "task-b"],
    contextTaskIds: ["task-a"],
    historyTaskIds: ["task-b"],
    visibleTurnIds,
    visibleSourceIds: [],
    stableFrames: [],
    epochFrames: [epochFrame],
    tailFrames: [tailFrame],
    cacheKey: "cache-b",
  };
}

function task(id: string, role: TaskState["narrativeRole"], parentTaskId?: string): TaskState {
  return {
    id,
    application: "coding",
    title: id,
    status: "active",
    narrativeRole: role,
    ...(parentTaskId === undefined ? {} : { parentTaskId, returnToTaskId: parentTaskId }),
    summary: `${id} summary`,
    epochId: `epoch-${id}`,
    sourceIds: [],
    updatedAt: 1,
  };
}

function context(taskId: string): TurnContext {
  return {
    entityId: "user-1",
    sessionId: "session-1",
    turnId: "current",
    taskId,
    application: "coding",
    purpose: "execute",
    actorId: "primary",
    actorKind: "primary",
    now: 1,
  };
}

function turn(turnId: string, taskId: string): TurnRecord {
  return {
    turnId,
    userMessageId: `opencode-message-${turnId}`,
    taskId,
    segmentId: `segment-${taskId}`,
    epochId: `epoch-${taskId}`,
    sourceIds: [],
    frameSnapshot: [],
    status: "finished",
    createdAt: 1,
    finishedAt: 2,
  };
}

function frame(content: string, id: string, stability: PromptFrame["stability"]): PromptFrame {
  return {
    id,
    kind: "task",
    content,
    priority: "high",
    stability,
    sourceIds: [],
    contentHash: hashContent(content),
  };
}

function user(id: string): UserMessage {
  return {
    id,
    sessionID: "session-1",
    role: "user",
    time: { created: 1 },
    agent: "build",
    model: { providerID: "test", modelID: "test" },
  };
}

function assistant(id: string, parentID: string): AssistantMessage {
  return {
    id,
    sessionID: "session-1",
    role: "assistant",
    parentID,
    time: { created: 2, completed: 3 },
    modelID: "test",
    providerID: "test",
    mode: "build",
    path: { cwd: ".", root: "." },
    cost: 0,
    tokens: { input: 1, output: 1, reasoning: 0, cache: { read: 0, write: 0 } },
    finish: "stop",
  };
}

function text(message: UserMessage | AssistantMessage, value: string): Part {
  return {
    id: `${message.id}-part`,
    sessionID: message.sessionID,
    messageID: message.id,
    type: "text",
    text: value,
  };
}

function hasFrame(parts: readonly Part[], frameId: string): boolean {
  return parts.some((part) =>
    part.type === "text" && part.metadata?.memModuleFrameId === frameId
  );
}
