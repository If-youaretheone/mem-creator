import assert from "node:assert/strict";
import test from "node:test";
import type { AssistantMessage, Part, UserMessage } from "@opencode-ai/sdk";

import { hashContent } from "../src/core/memory-tape.js";
import type { PromptFrame, TurnRecord } from "../src/core/types.js";
import {
  applyPromptProjectionInPlace,
  deriveInvocationId,
  getSessionId,
  projectVisibleMessages,
  rebuildOpencodeMessages,
} from "../src/adapters/opencode/message-transform.js";
import type { PromptProjection } from "../src/prompt-flow/types.js";
import { CURRENT_TURN_FRAME_IDENTITIES } from "../src/prompt-flow/frame-replay.js";

test("model invocation identity is stable for one transcript and changes with a new assistant continuation", () => {
  const user = userMessage("invoke-user");
  const first = [{ info: user, parts: [textPart(user, "request")] }];
  const firstId = deriveInvocationId(first);
  assert.ok(firstId);
  assert.equal(deriveInvocationId(structuredClone(first)), firstId,
    "repeated projection of an unchanged transcript stays within one invocation identity");

  const toolAssistant = assistantMessage("tool-call", user.id);
  const afterToolCall = [...first, { info: toolAssistant, parts: [textPart(toolAssistant, "tool call")] }];
  const nextId = deriveInvocationId(afterToolCall);
  assert.ok(nextId);
  assert.notEqual(nextId, firstId,
    "a transcript advanced by an assistant tool-call receives a fresh invocation identity");

  const nextAssistant = assistantMessage("continued-answer", user.id);
  const afterContinuation = [...afterToolCall,
    { info: nextAssistant, parts: [textPart(nextAssistant, "continued")] }];
  assert.notEqual(deriveInvocationId(afterContinuation), nextId,
    "each further assistant continuation produces a distinct invocation identity");
});

test("operation feedback is current-turn only in both replay paths, including legacy snapshots", () => {
  const old = userMessage("old");
  const current = userMessage("current");
  const original = [
    { info: old, parts: [textPart(old, "Save draft")] },
    { info: current, parts: [textPart(current, "Confirm draft")] },
  ];
  const legacy = CURRENT_TURN_FRAME_IDENTITIES.map((identity): PromptFrame => {
    const frame = { ...promptFrame(`Old ${identity} prepared`), kind: "task" as const };
    frame.id = `frame_${hashContent(`task\0${identity}\0${frame.contentHash}`).slice(0, 24)}`;
    return frame;
  });
  const marked: PromptFrame = { ...promptFrame("Marked pending result", "marked"), replay: "current_turn" };
  const relation = { ...promptFrame("Task relation established (source content has not been loaded):\nRelation: rel-old (reference)"), kind: "task" as const };
  relation.id = `frame_${hashContent(`task\0task-relation:rel-old\0${relation.contentHash}`).slice(0, 24)}`;
  const relationEvidence = { ...relation, id: "ordinary-evidence", content: relation.content + "\nThis is historical evidence." };
  const markedRelation: PromptFrame = { ...promptFrame("Task relation preparation\nRelation: rel-new (reference)", "new-relation-prepared"), kind: "task", replay: "current_turn" };
  // Similar user prose is evidence, not a module operation identity.
  const evidence = promptFrame("Evidence mentioning memory-operation-result and prepared", "evidence");
  const turns = [turnRecord("old", "task-a", "s1", "epoch-a"), turnRecord("current", "task-a", "s2", "epoch-a")];
  turns[0]!.frameSnapshot = [...legacy, marked, evidence, relation, relationEvidence, markedRelation];
  const currentResult: PromptFrame = { ...marked, id: "current-result", content: "Current pending result" };
  turns[1]!.frameSnapshot = [currentResult];
  const snapshot = structuredClone(turns);
  const replayed = rebuildOpencodeMessages(original, turns);
  const projection: PromptProjection = {
    context: { sessionId: current.sessionID, turnId: current.id, invocationId: "inv", actorId: "build",
      actorKind: "primary", purpose: "model", taskId: "task-a", segmentId: "s2", epochId: "epoch-a", visibilityKey: "a" },
    visibleTaskIds: ["task-a"], contextTaskIds: [], historyTaskIds: ["task-a"], visibleTurnIds: ["old", "current"],
    visibleSourceIds: [], stableFrames: [], epochFrames: [], tailFrames: [currentResult], cacheKey: "a",
  };
  for (const output of [replayed, projectVisibleMessages(original, projection, turns)]) {
    const texts = output.flatMap((message) => message.parts.flatMap((part) => part.type === "text" ? [part.text] : [])).join("\n");
    assert.doesNotMatch(texts, /Old .* prepared|Marked pending result/u);
    assert.match(texts, /Evidence mentioning/u);
    assert.match(texts, /Current pending result/u);
    // Only the ordinary historical evidence remains; the legacy preparation is removed.
    assert.equal(texts.match(/Relation: rel-old/gu)?.length, 1);
    assert.match(texts, /This is historical evidence/u);
    assert.doesNotMatch(texts, /Relation: rel-new/u);
    assert.match(texts, /Save draft/u);
    assert.match(texts, /Confirm draft/u);
  }
  assert.deepEqual(rebuildOpencodeMessages(replayed, turns), replayed);
  const projected = projectVisibleMessages(original, projection, turns);
  assert.deepEqual(projectVisibleMessages(projected, projection, turns), projected);
  assert.deepEqual(turns, snapshot);
  // Tool-loop calls before a new user turn must still see that turn's preparation.
  const toolLoop = rebuildOpencodeMessages([original[0]!], [turns[0]!]);
  assert.equal(toolLoop[0]!.parts.filter((part) => part.type === "text" && part.synthetic).length,
    turns[0]!.frameSnapshot.length);
});

test("opencode transform replays one stable frame without changing original text", () => {
  const message = userMessage("message-1");
  const originalPart = textPart(message, "用户原始内容");
  const frame = promptFrame("Remember pnpm");
  const turn: TurnRecord = {
    turnId: "turn-1",
    userMessageId: "opencode-message-message-1",
    taskId: "task-1",
    segmentId: "segment-1",
    epochId: "epoch-1",
    sourceIds: ["source-1"],
    frameSnapshot: [frame],
    status: "finished",
    createdAt: 1,
    finishedAt: 2,
  };
  const original = [{ info: message, parts: [originalPart] }];
  const first = rebuildOpencodeMessages(original, [turn]);
  const second = rebuildOpencodeMessages(first, [turn]);

  assert.equal(getSessionId(first), "session-1");
  assert.deepEqual(first, second);
  assert.equal(first[0]?.parts.filter((part) => part.type === "text" && part.synthetic).length, 1);
  assert.equal(first[0]?.parts.some((part) => part.type === "text" && part.text === "用户原始内容"), true);
  assert.deepEqual(original[0]?.parts, [originalPart]);
});

test("opencode projection unloads unrelated task messages and restores the original epoch", () => {
  const a1 = userMessage("a1");
  const a1Answer = assistantMessage("a1-answer", a1.id);
  const b1 = userMessage("b1");
  const b1Answer = assistantMessage("b1-answer", b1.id);
  const a2 = userMessage("a2");
  const messages = [
    { info: a1, parts: [textPart(a1, "task A")] },
    { info: a1Answer, parts: [textPart(a1Answer, "A result")] },
    { info: b1, parts: [textPart(b1, "task B")] },
    { info: b1Answer, parts: [textPart(b1Answer, "B result")] },
    { info: a2, parts: [textPart(a2, "resume A")] },
  ];
  const epochFrame = promptFrame("Task A immutable epoch");
  epochFrame.stability = "epoch";
  const turns: TurnRecord[] = [
    turnRecord("a1", "task-a", "segment-a1", "epoch-a"),
    turnRecord("b1", "task-b", "segment-b1", "epoch-b"),
    turnRecord("a2", "task-a", "segment-a2", "epoch-a"),
  ];
  const originalATail = promptFrame("A1 retrieved evidence", "frame-a1-tail");
  turns[0] = { ...turns[0]!, frameSnapshot: [originalATail] };
  const currentATail = promptFrame("A2 clarification probe", "frame-a2-tail");
  const projection: PromptProjection = {
    context: {
      sessionId: "session-1",
      turnId: "a2",
      invocationId: "inv-a2",
      actorId: "build",
      actorKind: "primary",
      purpose: "model",
      taskId: "task-a",
      segmentId: "segment-a2",
      epochId: "epoch-a",
      visibilityKey: "primary-a",
    },
    visibleTaskIds: ["task-a"],
    contextTaskIds: [],
    historyTaskIds: ["task-a"],
    visibleTurnIds: ["a1", "a2"],
    visibleSourceIds: [],
    stableFrames: [],
    epochFrames: [epochFrame],
    tailFrames: [currentATail],
    cacheKey: "cache-a",
  };

  const first = projectVisibleMessages(messages, projection, turns);
  const second = projectVisibleMessages(first, projection, turns);
  assert.deepEqual(first.map((message) => message.info.id), ["a1", "a1-answer", "a2"]);
  assert.deepEqual(first, second);
  assert.equal(first.some((message) => message.info.id === "b1" || message.info.id === "b1-answer"), false);
  assert.equal(first[0]?.parts.some(
    (part) => part.type === "text" && part.synthetic && part.text.includes("immutable epoch"),
  ), true);
  assert.equal(first[0]?.parts.some(
    (part) => part.type === "text" && part.synthetic && part.text.includes("A1 retrieved evidence"),
  ), true);
  assert.equal(first[2]?.parts.some(
    (part) => part.type === "text" && part.synthetic && part.text.includes("A2 clarification probe"),
  ), true);
});

test("OpenCode projection mutates the host message array in place", () => {
  const a1 = userMessage("a1");
  const b1 = userMessage("b1");
  const messages = [
    { info: a1, parts: [textPart(a1, "task A")] },
    { info: b1, parts: [textPart(b1, "task B")] },
  ];
  const hostLocalReference = messages;
  const projection: PromptProjection = {
    context: {
      sessionId: "session-1",
      turnId: "b1",
      invocationId: "inv-b1",
      actorId: "build",
      actorKind: "primary",
      purpose: "model",
      taskId: "task-b",
      segmentId: "segment-b1",
      epochId: "epoch-b",
      visibilityKey: "primary-b",
    },
    visibleTaskIds: ["task-b"],
    contextTaskIds: [],
    historyTaskIds: ["task-b"],
    visibleTurnIds: ["b1"],
    visibleSourceIds: [],
    stableFrames: [],
    epochFrames: [],
    tailFrames: [],
    cacheKey: "cache-b",
  };

  applyPromptProjectionInPlace(messages, projection, [
    turnRecord("a1", "task-a", "segment-a1", "epoch-a"),
    turnRecord("b1", "task-b", "segment-b1", "epoch-b"),
  ]);

  assert.strictEqual(messages, hostLocalReference);
  assert.deepEqual(hostLocalReference.map((message) => message.info.id), ["b1"]);
});

test("OpenCode projection preserves visible non-text parts byte for byte", () => {
  const current = userMessage("current");
  const parts: Part[] = [
    textPart(current, "current task"),
    opaquePart(current, "reasoning", 1, { text: "internal reasoning", time: { start: 1, end: 2 } }),
    opaquePart(current, "file", 2, {
      mime: "text/plain",
      filename: "notes.txt",
      url: "data:text/plain;base64,bm90ZXM=",
    }),
    opaquePart(current, "tool", 3, {
      callID: "call-1",
      tool: "read",
      state: { status: "completed", input: {}, output: "result", title: "read", metadata: {}, time: { start: 1, end: 2 } },
    }),
  ];
  const messages = [{ info: current, parts }];
  const projection: PromptProjection = {
    context: {
      sessionId: "session-1",
      turnId: current.id,
      invocationId: "inv-current",
      actorId: "build",
      actorKind: "primary",
      purpose: "model",
      taskId: "task-current",
      segmentId: "segment-current",
      epochId: "epoch-current",
      visibilityKey: "primary-current",
    },
    visibleTaskIds: ["task-current"],
    contextTaskIds: [],
    historyTaskIds: ["task-current"],
    visibleTurnIds: [current.id],
    visibleSourceIds: [],
    stableFrames: [],
    epochFrames: [],
    tailFrames: [],
    cacheKey: "cache-current",
  };

  const projected = projectVisibleMessages(messages, projection, [
    turnRecord(current.id, "task-current", "segment-current", "epoch-current"),
  ]);

  assert.deepEqual(projected[0]?.parts, parts);
});

test("a new epoch frame is anchored after the previous epoch history", () => {
  const old = userMessage("a1");
  const oldAnswer = assistantMessage("a1-answer", old.id);
  const current = userMessage("a2");
  const messages = [
    { info: old, parts: [textPart(old, "task A before the confirmed constraint")] },
    { info: oldAnswer, parts: [textPart(oldAnswer, "previous answer")] },
    { info: current, parts: [textPart(current, "task A with a confirmed constraint")] },
  ];
  const epochFrame = promptFrame("Task A epoch after confirmed constraint");
  epochFrame.stability = "epoch";
  const projection: PromptProjection = {
    context: {
      sessionId: "session-1",
      turnId: "a2",
      invocationId: "inv-a2-new-epoch",
      actorId: "build",
      actorKind: "primary",
      purpose: "model",
      taskId: "task-a",
      segmentId: "segment-a2",
      epochId: "epoch-a2",
      visibilityKey: "primary-a",
    },
    visibleTaskIds: ["task-a"],
    contextTaskIds: [],
    historyTaskIds: ["task-a"],
    visibleTurnIds: ["a1", "a2"],
    visibleSourceIds: [],
    stableFrames: [],
    epochFrames: [epochFrame],
    tailFrames: [],
    cacheKey: "cache-a2",
  };
  const turns = [
    turnRecord("a1", "task-a", "segment-a1", "epoch-a1"),
    turnRecord("a2", "task-a", "segment-a2", "epoch-a2"),
  ];
  const previousEpochFrame = promptFrame("Task A previous epoch", "frame-a1-epoch");
  previousEpochFrame.stability = "epoch";
  turns[0] = { ...turns[0]!, frameSnapshot: [previousEpochFrame] };

  const projected = projectVisibleMessages(messages, projection, turns);

  assert.equal(projected[0]?.parts.some(
    (part) => part.type === "text" && part.synthetic && part.text.includes("previous epoch"),
  ), true);
  assert.equal(projected[0]?.parts.some(
    (part) => part.type === "text" && part.text.includes("before the confirmed constraint"),
  ), true);
  assert.deepEqual(projected[1]?.parts, messages[1]?.parts);
  assert.equal(projected[2]?.parts[0]?.type, "text");
  assert.equal(
    projected[2]?.parts[0]?.type === "text" && projected[2].parts[0].synthetic,
    true,
  );
});

function userMessage(id: string): UserMessage {
  return {
    id,
    sessionID: "session-1",
    role: "user",
    time: { created: 1 },
    agent: "build",
    model: { providerID: "test", modelID: "test" },
  };
}

function assistantMessage(id: string, parentID: string): AssistantMessage {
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

function textPart(message: UserMessage | AssistantMessage, text: string): Part {
  return {
    id: `${message.id}-part`,
    sessionID: message.sessionID,
    messageID: message.id,
    type: "text",
    text,
  };
}

function opaquePart(
  message: UserMessage | AssistantMessage,
  type: string,
  index: number,
  fields: Record<string, unknown>,
): Part {
  return {
    id: `${message.id}-${type}-${index}`,
    sessionID: message.sessionID,
    messageID: message.id,
    type,
    ...fields,
  } as unknown as Part;
}

function turnRecord(turnId: string, taskId: string, segmentId: string, epochId: string): TurnRecord {
  return {
    turnId,
    userMessageId: `opencode-message-${turnId}`,
    taskId,
    segmentId,
    epochId,
    sourceIds: [],
    frameSnapshot: [],
    status: "finished",
    createdAt: 1,
    finishedAt: 2,
  };
}

function promptFrame(content: string, id = "frame-1"): PromptFrame {
  return {
    id,
    kind: "evidence",
    content,
    priority: "normal",
    stability: "turn",
    sourceIds: ["source-1"],
    contentHash: hashContent(content),
  };
}
