import assert from "node:assert/strict";
import test from "node:test";
import type { AssistantMessage, Part, TextPart, UserMessage } from "@opencode-ai/sdk";
import { createOpencodeClient } from "@opencode-ai/sdk";

import {
  observationFromChatMessage,
  observationsFromSessionMessages,
  observationsFromToolParts,
  transcriptFromMessages,
  turnOutputFromSession,
} from "../src/adapters/opencode/event-bridge.js";
import type { PreparedTurn } from "../src/prompt-flow/types.js";
import { makeContext } from "./helpers.js";

test("completion requires a matching terminal assistant, not idle, tool continuation or a summary", () => {
  const user = userMessage();
  const prepared = { context: makeContext({ sessionId: user.sessionID }),
    userObservationId: `opencode-message-${user.id}` } as PreparedTurn;
  const output = (info?: AssistantMessage, parts: Part[] = []) => turnOutputFromSession([
    { info: user, parts: [] }, ...(info === undefined ? [] : [{ info, parts }]),
  ], prepared);
  assert.equal(output(), undefined);
  const assistant = assistantMessage(user.id);
  assert.equal(output({ ...assistant, time: { created: 2 } }), undefined);
  for (const finish of ["tool-calls", "length", "content-filter", undefined]) {
    assert.equal(output({ ...assistant, finish }), undefined);
  }
  assert.equal(output({ ...assistant, parentID: "older-user" }), undefined);
  assert.equal(output({ ...assistant, sessionID: "another-session" }), undefined);
  assert.equal(output({ ...assistant, summary: true }), undefined);
  for (const status of ["pending", "running"] as const) {
    const part = { id: "tool", sessionID: user.sessionID, messageID: assistant.id,
      type: "tool", tool: "read", callID: "call", state: status === "pending"
        ? { status, input: {}, raw: "" } : { status, input: {}, time: { start: 2 } } } satisfies Part;
    assert.equal(output(assistant, [part]), undefined);
  }
  assert.equal(output(assistant)?.finishReason, "complete");
  assert.equal(output({ ...assistant, error: { name: "MessageAbortedError", data: { message: "Aborted" } } })?.finishReason, "aborted");
  assert.equal(output({ ...assistant, error: { name: "UnknownError", data: { message: "Failed" } } })?.finishReason, "error");
  const continuing = { ...assistant, id: "new-assistant", finish: "tool-calls" };
  assert.equal(turnOutputFromSession([{ info: user, parts: [] }, { info: assistant, parts: [] },
    { info: continuing, parts: [] }], prepared), undefined, "latest matching assistant owns completion");
});

test("question continuation uses its real host parent and excludes foreign assistant evidence", () => {
  const user = userMessage(); const assistant = assistantMessage(user.id);
  const prepared = { context: makeContext({ sessionId: user.sessionID }),
    userObservationId: "opencode-question-call-answer", hostUserMessageId: user.id } as PreparedTurn;
  const messages = [{ info: user, parts: [] }, { info: assistant, parts: [textPart(assistant, "Actual response")] },
    { info: { ...assistant, id: "foreign", sessionID: "another-session" }, parts: [textPart(assistant, "Foreign response")] }];
  const result = turnOutputFromSession(messages, prepared);
  assert.equal(result?.finishReason, "complete");
  assert.deepEqual(result?.observations.map((observation) => observation.content), ["Actual response"]);
});

test("pinned OpenCode SDK sends notifications through the workspace-scoped TUI endpoint", async () => {
  const directory = "C:\\workspace\\个人记忆";
  const requests: Request[] = [];
  const client = createOpencodeClient({ baseUrl: "http://localhost:4096", directory,
    fetch: async (input) => { requests.push(new Request(input)); return Response.json(true); } });
  const body = { title: "记忆模块", message: "草稿已保存", variant: "success" as const, duration: 5000 };
  const result = await client.tui.showToast({ body });
  assert.equal(result.data, true);
  assert.equal(requests.length, 1);
  assert.equal(requests[0]!.method, "POST");
  assert.equal(new URL(requests[0]!.url).pathname, "/tui/show-toast");
  assert.equal(requests[0]!.headers.get("x-opencode-directory"), encodeURIComponent(directory));
  assert.deepEqual(await requests[0]!.json(), body);
});

test("chat.message becomes one user Observation and ignores synthetic text", () => {
  const message = userMessage();
  const parts: Part[] = [
    textPart(message, "真实输入"),
    syntheticTextPart(message, "内部块"),
  ];
  const observation = observationFromChatMessage(
    { sessionID: message.sessionID, messageID: message.id },
    { message, parts },
    { entityId: "user-1" },
  );
  assert.equal(observation?.content, "真实输入");
  assert.equal(observation?.id, "opencode-message-user-message");
});

test("session messages create assistant observations for the prepared turn", () => {
  const user = userMessage();
  const assistant = assistantMessage(user.id);
  const prepared: PreparedTurn = {
    id: "prepared",
    purpose: "task",
    context: makeContext({ sessionId: user.sessionID, turnId: user.id }),
    userObservationId: `opencode-message-${user.id}`,
    taskId: "task-1",
    segmentId: "segment-1",
    epochId: "epoch-1",
    sourceIds: ["source-1"],
    decision: {},
    view: { narrative: [], evidence: [], constraints: [], probes: [], withheldCount: 0 },
    frames: [],
    frameSnapshot: [],
    visibility: {
      contextTaskIds: [],
      historyTaskIds: ["task-1"],
      visibleTaskIds: ["task-1"],
    },
    stagedPatches: [],
    deferredRoutingPatches: [],
    preparedAt: 1,
  };
  const messages = [
    { info: user, parts: [textPart(user, "问题")] },
    { info: assistant, parts: [textPart(assistant, "回答")] },
  ];
  assert.equal(observationsFromSessionMessages(messages, prepared)[0]?.content, "回答");
  assert.equal(transcriptFromMessages(messages).messages.length, 2);
});

test("transcripts disclose only terminal tool results and actual conversation text", () => {
  const user = userMessage();
  const assistant = assistantMessage(user.id);
  const tools: Part[] = (["pending", "running", "completed", "error"] as const).map((status) => ({
    id: `part-${status}`, sessionID: user.sessionID, messageID: assistant.id,
    type: "tool", tool: "memory_inspect", callID: `call-${status}`,
    state: status === "pending" ? { status, input: {}, raw: "" }
      : status === "running" ? { status, input: {}, time: { start: 2 } }
      : status === "completed" ? { status, input: { view: "tasks" }, output: "供应商对账验收",
        title: "任务目录", metadata: {}, time: { start: 2, end: 3 } }
      : { status, input: { view: "task" }, error: "暂不可用", time: { start: 2, end: 3 } },
  }));
  const result = transcriptFromMessages([
    { info: user, parts: [textPart(user, "继续昨天的验收任务"), syntheticTextPart(user, "generated head")] },
    { info: { ...assistant, summary: true }, parts: [textPart(assistant, "old summary"), ...tools] },
    { info: assistant, parts: [textPart(assistant, "我先定位任务"), ...tools] },
  ]);
  assert.deepEqual(result.messages.map((message) => message.role), ["user", "assistant", "tool", "tool"]);
  assert.deepEqual(result.messages.slice(2).map((message) => message.messageId),
    ["opencode-tool-call-completed-result", "opencode-tool-call-error-error"]);
  assert.match(result.messages[2]!.text, /供应商对账验收/u);
  assert.match(result.messages[3]!.text, /暂不可用/u);
  assert.doesNotMatch(JSON.stringify(result), /generated head|old summary|call-pending|call-running/u);
  assert.deepEqual(result.visibleSourceIds, result.messages.flatMap((message) => message.sourceIds));
});

test("tool error parts become tool_error observations", () => {
  const observation = observationsFromToolParts([{
    id: "tool-part",
    sessionID: "session-1",
    messageID: "assistant-message",
    type: "tool",
    callID: "call-error",
    tool: "read",
    state: {
      status: "error",
      input: { filePath: "missing" },
      error: "File not found",
      time: { start: 1, end: 2 },
    },
  }], makeContext())[0];
  assert.equal(observation?.kind, "tool_error");
  assert.equal(observation?.id, "opencode-tool-call-error-error");
});

function userMessage(): UserMessage {
  return {
    id: "user-message",
    sessionID: "session-1",
    role: "user",
    time: { created: 1 },
    agent: "build",
    model: { providerID: "test", modelID: "test" },
  };
}

function assistantMessage(parentID: string): AssistantMessage {
  return {
    id: "assistant-message",
    sessionID: "session-1",
    role: "assistant",
    time: { created: 2, completed: 3 },
    parentID,
    modelID: "test",
    providerID: "test",
    mode: "build",
    path: { cwd: ".", root: "." },
    cost: 0,
    tokens: { input: 0, output: 0, reasoning: 0, cache: { read: 0, write: 0 } },
    finish: "stop",
  };
}

function textPart(message: UserMessage | AssistantMessage, text: string): Part {
  return {
    id: `${message.id}-${text}`,
    sessionID: message.sessionID,
    messageID: message.id,
    type: "text",
    text,
  };
}

function syntheticTextPart(message: UserMessage, text: string): TextPart {
  return {
    id: "synthetic",
    sessionID: message.sessionID,
    messageID: message.id,
    type: "text",
    text,
    synthetic: true,
  };
}
