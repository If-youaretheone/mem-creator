import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import type { TaskState, TurnContext, TurnRecord } from "../src/core/types.js";
import { PromptComposer } from "../src/prompt-flow/PromptComposer.js";
import { PromptFlowController } from "../src/prompt-flow/PromptFlowController.js";
import type { MemoryProtocol } from "../src/protocol/MemoryProtocol.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { makeObservation } from "./helpers.js";

test("controller persists an explicit visibility plan and appends inherited context once", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-visibility-flow-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  let now = 10;
  const engine = new MemoryEngine(new JsonFileStore(root), { now: () => now });
  const parent = task("task-a", "mainline");
  const child = task("task-b", "subtopic", parent.id);
  const sibling = task("task-c", "subtopic", parent.id);
  await engine.update("user-1", (document) => {
    document.narrative.tasks.push(parent, child, sibling);
    document.sessions.push({
      sessionId: "session-1",
      currentTaskId: child.id,
      focus: {
        mainThreadId: parent.id,
        currentThreadId: child.id,
        returnThreadId: parent.id,
        currentRole: "subtopic",
      },
      turns: [turn("b1", child.id), turn("c1", sibling.id)],
    });
  });
  const controller = new PromptFlowController({
    engine,
    protocol: visibilityProtocol(parent.id, child.id),
    composer: new PromptComposer(),
    now: () => now,
  });

  const first = await controller.prepareTurn(turnInput("session-1", "b2", child.id, ["b1", "c1", "b2"], now));
  const inherited = first.frames.find((frame) => frame.content.includes("Inherited task context"));
  assert.ok(inherited);
  assert.equal(inherited.stability, "turn");
  assert.deepEqual(first.visibility.contextTaskIds, [parent.id]);
  const firstProjection = await controller.prepareInvocation({
    context: invocation(first.context, first.taskId!, first.segmentId!, first.epochId, "b2"),
    hostMessageIds: ["b1", "c1", "b2"],
  });
  assert.deepEqual(firstProjection?.visibleTurnIds, ["b1", "b2"]);
  assert.deepEqual(firstProjection?.visibleTaskIds, [parent.id, child.id]);
  await controller.finishTurn(first, { observations: [], finishReason: "complete" });

  now += 1;
  const second = await controller.prepareTurn(turnInput(
    "session-1",
    "b3",
    child.id,
    ["b1", "c1", "b2", "b3"],
    now,
  ));
  assert.equal(second.frames.some((frame) => frame.id === inherited.id), false);
  const persisted = await engine.open(second.context);
  const previous = persisted.sessions
    .find((session) => session.sessionId === "session-1")
    ?.turns.find((item) => item.turnId === "b2");
  assert.equal(previous?.frameSnapshot.some((frame) => frame.id === inherited.id), true);
  assert.deepEqual(previous?.visibilitySnapshot?.contextTaskIds, [parent.id]);

  await engine.update("user-1", (document) => {
    document.sessions.push({
      sessionId: "session-2",
      currentTaskId: child.id,
      focus: {
        mainThreadId: parent.id,
        currentThreadId: child.id,
        returnThreadId: parent.id,
        currentRole: "subtopic",
      },
      turns: [],
    });
  });
  now += 1;
  const crossSession = await controller.prepareTurn(turnInput("session-2", "b4", child.id, ["b4"], now));
  assert.equal(crossSession.frames.some((frame) => frame.id === inherited.id), true);
});

function visibilityProtocol(parentTaskId: string, childTaskId: string): MemoryProtocol {
  return {
    id: "test-visibility",
    async understand(input) {
      if (input.kind === "closed_segment") {
        return { kind: "closed_segment", result: { patches: [] } };
      }
      return {
        kind: "current_signal",
        decision: {
          visibility: {
            contextTaskIds: [parentTaskId],
            historyTaskIds: [childTaskId],
          },
        },
      };
    },
    async compress() {
      return { patches: [] };
    },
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

function turnInput(
  sessionId: string,
  turnId: string,
  taskId: string,
  messageIds: string[],
  now: number,
) {
  const context: TurnContext = {
    entityId: "user-1",
    sessionId,
    turnId,
    taskId,
    application: "coding",
    purpose: "execute",
    actorId: "primary",
    actorKind: "primary",
    now,
  };
  return {
    context,
    userObservation: makeObservation({ id: turnId, content: turnId, context, timestamp: now }),
    transcript: {
      messages: messageIds.map((messageId) => ({
        messageId,
        role: "user" as const,
        text: messageId,
        sourceIds: [messageId],
      })),
      visibleSourceIds: [...messageIds],
    },
  };
}

function invocation(
  context: TurnContext,
  taskId: string,
  segmentId: string,
  epochId: string,
  turnId: string,
) {
  return {
    sessionId: context.sessionId,
    turnId,
    invocationId: `inv-${turnId}`,
    actorId: "primary",
    actorKind: "primary" as const,
    purpose: "model",
    taskId,
    segmentId,
    epochId,
    visibilityKey: `primary:${taskId}`,
  };
}
