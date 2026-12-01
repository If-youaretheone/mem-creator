import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { createDshMemoryInspectTool, createDshMemorySelectEntityTool } from "../src/adapters/dsh/memory-inspect-tool.js";
import {
  dshText,
  dshTranscriptForTurn,
  isMemModuleMessage,
  shouldCommitDshTurn,
  transcriptFromDshEvents,
  turnOutputFromDshEvents,
  userObservation,
  withoutMemModuleMessages,
  type DshMessage,
  type DshSessionEvent,
} from "../src/adapters/dsh/event-bridge.js";
import { createDshMemoryPlugin, dshTurnKey } from "../src/adapters/dsh/plugin.js";
import { DshEntityBindings } from "../src/adapters/dsh/entity-binding.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { TurnCancelledError } from "../src/core/errors.js";
import { LlmTransportError } from "../src/llm/types.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import type { PreparedTurn, TurnInput, TurnOutput } from "../src/prompt-flow/types.js";

const context = {
  entityId: "tester", sessionId: "session-1", turnId: "turn-2", application: "coding" as const,
  purpose: "execute" as const, now: 20,
};

test("prepared turns and session events use the same session-scoped key", () => {
  const agentId = "agent-7";
  const sessionId = "session-1";
  const turn = 2;
  assert.notEqual(agentId, sessionId);
  assert.equal(dshTurnKey(sessionId, turn), "session-1:2");
  assert.equal(dshTurnKey("session-1", 3), "session-1:3");
});

test("DSH plugin declares its Session Query service dependency", () => {
  assert.deepEqual(createDshMemoryPlugin().inject, ["sessionQuery", "tools", "systemPrompt"]);
});

test("DSH memory inspection stays in the host-selected space across Sessions", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-dsh-inspect-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const entityBindings = new DshEntityBindings(root, "tester");
  const spaceId = "ddp";
  const document = createEmptyMemoryDocument("tester", 1);
  const space = createNarrativeSpace("tester", { id: spaceId, protocolId: "ddp", protocolVersion: "1", now: 1 });
  document.narrativeSpaces.push(space);
  space.state.tasks.push({ id: "prior-task", application: "coding", title: "Prior Task", summary: "Saved in an earlier Session",
    status: "active", narrativeRole: "mainline", epochId: "prior-epoch", sourceIds: [], updatedAt: 1, visibility: "application" });
  space.state.items.push({ id: "prior-l3", revision: 1, statement: "Task-specific delivery rule", status: "published",
    facet: "task_domain", authority: "explicit", confidence: 1, sourceIds: [], supportingTaskIds: [], scope: "task",
    scopeId: "prior-task", exclusions: [], evidenceStatus: "aligned", createdAt: 1, updatedAt: 1 });
  const otherSpace = createNarrativeSpace("tester", { id: "manual-first-20261028-103504", protocolId: "plain", now: 1 });
  otherSpace.state.tasks.push({ id: "wrong-space-task", application: "coding", title: "Other space Task", summary: "Must not be selected by a model argument",
    status: "active", narrativeRole: "mainline", epochId: "other-epoch", sourceIds: [], updatedAt: 1, visibility: "application" });
  document.narrativeSpaces.push(otherSpace);
  const opened: string[] = [];
  const engine = {
    async openIndex(context: { sessionId: string }) { opened.push(context.sessionId); return document; },
    async readStoredSource() { return []; },
  } as unknown as MemoryEngine;
  const tool = createDshMemoryInspectTool({
    entityBindings,
    engine,
    context: { entityId: "tester", application: "coding", purpose: "review", actorKind: "primary" },
    defaultSpaceId: "ddp",
    now: () => 10,
    sessionQuery: {
      async readSurface(sessionId) { return { session: { id: sessionId, origin: undefined }, events: [] }; },
    },
  });
  const exec = { agent: { id: "new-session" } };
  assert.equal(Object.hasOwn(tool.parameters.properties ?? {}, "spaceId"), false);
  assert.equal((await tool.execute({ view: "tasks", spaceId: "manual-first-20261028-103504" }, exec)).status, "invalid_request");
  const tasks = await tool.execute({ view: "tasks" }, exec);
  assert.equal((tasks.tasks as Array<{ id: string }>)[0]?.id, "prior-task");
  const memories = await tool.execute({ view: "memories", taskId: "prior-task", query: "L3" }, exec);
  const rows = memories.memories as Array<{ id: string; narrativeLevel: string }>;
  assert.deepEqual(rows.map(({ id, narrativeLevel }) => ({ id, narrativeLevel })), [{ id: "prior-l3", narrativeLevel: "L3" }]);
  assert.deepEqual(opened, ["new-session", "new-session"]);
  assert.equal(memories.readOnly, true);

  const denied = createDshMemoryInspectTool({
    entityBindings,
    engine,
    context: { entityId: "tester", application: "coding", purpose: "review", actorKind: "primary" },
    defaultSpaceId: "ddp",
    now: () => 10,
    sessionQuery: {
      async readSurface(sessionId) { return { session: { id: sessionId, origin: "subagent" }, events: [] }; },
    },
  });
  assert.equal((await denied.execute({ view: "tasks" }, exec)).status, "subagent_memory_not_managed");
});

test("DSH entity selection is Session-scoped and supplies the next automatic context", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-dsh-select-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const makeDocument = (entityId: string, taskId: string) => {
    const document = createEmptyMemoryDocument(entityId, 1);
    const space = createNarrativeSpace(entityId, { id: "plain", protocolId: "plain", now: 1 });
    space.state.tasks.push({ id: taskId, application: "coding", title: taskId, summary: "", status: "active",
      narrativeRole: "mainline", epochId: `epoch-${taskId}`, sourceIds: [], updatedAt: 1, visibility: "application" });
    document.narrativeSpaces = [space];
    return document;
  };
  const documents = new Map([
    ["profile-entity", makeDocument("profile-entity", "profile-task")],
    ["manual-first-20261028-103504", makeDocument("manual-first-20261028-103504", "target-task")],
  ]);
  const opened: string[] = [];
  const engine = {
    async openIndex(context: { entityId: string }) {
      opened.push(context.entityId);
      const document = documents.get(context.entityId);
      if (document === undefined) throw new Error("entity not found");
      return document;
    },
    async readStoredSource() { return []; },
  } as unknown as MemoryEngine;
  const entityBindings = new DshEntityBindings(root, "profile-entity");
  const sessionQuery = {
    async readSurface(sessionId: string) { return { session: { id: sessionId, origin: undefined }, events: [] }; },
  };
  const select = createDshMemorySelectEntityTool({ defaultEntityId: "profile-entity", entityBindings, sessionQuery });
  const inspect = createDshMemoryInspectTool({
    engine,
    context: { entityId: "profile-entity", application: "coding", purpose: "review", actorKind: "primary" },
    defaultSpaceId: "plain",
    now: () => 10,
    sessionQuery,
    entityBindings,
  });

  const selected = await select.execute({ entityId: "manual-first-20261028-103504" }, { agent: { id: "session-a" } });
  assert.deepEqual(selected, {
    status: "selected", entityId: "manual-first-20261028-103504", selectionScope: "session", persisted: true, readOnly: true,
  });
  assert.equal(await entityBindings.resolve("session-a"), "manual-first-20261028-103504");
  assert.equal(await entityBindings.resolve("session-b"), "profile-entity");
  const targetTasks = await inspect.execute({ view: "tasks" }, { agent: { id: "session-a" } });
  assert.deepEqual((targetTasks.tasks as Array<{ id: string }>).map(({ id }) => id), ["target-task"]);
  const defaultTasks = await inspect.execute({ view: "tasks" }, { agent: { id: "session-b" } });
  assert.deepEqual((defaultTasks.tasks as Array<{ id: string }>).map(({ id }) => id), ["profile-task"]);
  assert.equal((await inspect.execute({ view: "tasks", entityId: "manual-first-20261028-103504" },
    { agent: { id: "session-b" } })).status, "invalid_request");
  assert.deepEqual(opened, ["manual-first-20261028-103504", "profile-entity"]);

  const denied = createDshMemorySelectEntityTool({
    defaultEntityId: "profile-entity", entityBindings,
    sessionQuery: {
      async readSurface(sessionId: string) { return { session: { id: sessionId, origin: "subagent" }, events: [] }; },
    },
  });
  assert.equal((await denied.execute({ entityId: "manual-first-20261028-103504" },
    { agent: { id: "subagent-session" } })).status, "subagent_memory_not_managed");
  assert.equal(await entityBindings.resolve("subagent-session"), "profile-entity");
});

test("DSH exposes memory guidance and tool registration to the model runtime", async () => {
  const config = {
    entityId: "tester", timezone: "UTC", memoryRoot: "unused", unitMaxTokens: 500, processedEventLimit: 100,
    memoryMode: "narrative" as const, memoryProtocol: "ddp" as const,
    llm: { endpoint: "https://example.invalid", policies: { defaultModel: "mock", default: { responseMode: "json" as const }, purposes: {} } },
    prompt: { maxMemoryTokens: 2_000 }, opencode: { enabled: true },
  };
  const registeredTools: Array<{ name?: string; description?: string }> = [];
  const sections: Array<{ name: string; text: string }> = [];
  const listeners: string[] = [];
  const plugin = createDshMemoryPlugin({ config, llmClient: {} as never });
  const ctx = {
    sessionQuery: {
      async readSurface(sessionId: string) { return { session: { id: sessionId }, events: [] }; },
    },
    tools: { register(tool: { name?: string; description?: string }) { registeredTools.push(tool); return () => {}; } },
    systemPrompt: { section(section: { name: string; text: string }) { sections.push(section); return () => {}; }, getSectionOrder() { return 5_000; } },
    on(event: string, _handler: unknown) {
      listeners.push(event);
      return () => {};
    },
  };
  plugin.apply(ctx as never);
  assert.deepEqual(registeredTools.map(({ name }) => name), ["memory_select_entity", "memory_inspect"]);
  assert.deepEqual(listeners, ["agent/pre-step", "session/event"]);
  const inspectDescription = registeredTools.find(({ name }) => name === "memory_inspect")?.description ?? "";
  assert.match(inspectDescription, /view:'tasks'.*view:'memories'.*taskId.*narrativeLevel.*effectiveState/u);
  assert.match(inspectDescription, /view:'memory'.*objectKind:'item'.*objectId/u);
  assert.match(inspectDescription, /view='sources'.*view='source'.*sourceId/u);
  assert.match(sections[0]?.text ?? "", /memory_inspect/u);
  assert.match(sections[0]?.text ?? "", /memory_select_entity/u);
  assert.match(sections[0]?.text ?? "", /candidate-formation/u);
  assert.doesNotMatch(sections[0]?.text ?? "", /pass that exact ID as spaceId/u);

});

test("DSH task/entity changes inject current frames and finish turns without rewriting host history", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-dsh-history-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const inputs: TurnInput[] = [];
  const outputs: TurnOutput[] = [];
  const audits: Array<Parameters<SessionRuntime["recordPromptInjection"]>[1]> = [];
  t.mock.method(SessionRuntime.prototype, "prepare", async (input: TurnInput) => {
    inputs.push(input);
    return { context: input.context, userObservationId: input.userObservation.id,
      frames: [{ id: `frame-${input.context.turnId}`, content: `Current memory: ${input.userObservation.content}` }] };
  });
  t.mock.method(SessionRuntime.prototype, "finish", async (_prepared: unknown, output: TurnOutput) => {
    outputs.push(output);
    return {};
  });
  t.mock.method(SessionRuntime.prototype, "recordPromptInjection", async (_prepared: unknown, audit: typeof audits[number]) => {
    audits.push(audit);
  });
  t.mock.method(SessionRuntime.prototype, "prepareInvocation", () => {
    assert.fail("DSH must not plan a host history projection");
  });
  const durableEvents = [
    event("user/message", 0, message("old-user", "user", "Old task request", "user")),
    event("assistant/message", 1, { turn: 0, message: message("old-assistant", "assistant", "Old task answer", "model") }),
    event("user/message", 2, message("old-frame", "user", "Old memory frame", "mem-module")),
  ];
  const original = structuredClone(durableEvents);
  const config = {
    entityId: "tester", timezone: "UTC", memoryRoot: root, unitMaxTokens: 500, processedEventLimit: 100,
    memoryMode: "narrative" as const, memoryProtocol: "plain" as const,
    llm: { endpoint: "https://example.invalid", policies: { defaultModel: "mock", default: { responseMode: "json" as const }, purposes: {} } },
    prompt: { maxMemoryTokens: 2_000 }, opencode: { enabled: true },
  };
  const handlers = new Map<string, (...args: any[]) => any>();
  let selectEntity: ReturnType<typeof createDshMemorySelectEntityTool> | undefined;
  createDshMemoryPlugin({ config, llmClient: {} as never,
    onError(error) { assert.fail(String(error)); },
  }).apply({
    sessionQuery: {
      async readSurface(sessionId: string) { return { session: { id: sessionId }, events: durableEvents }; },
      async readSession() { assert.fail("DSH must not reload raw history for replay"); },
    },
    tools: { register(tool: { name: string }) {
      if (tool.name === "memory_select_entity") selectEntity = tool as typeof selectEntity;
      return () => {};
    } },
    systemPrompt: { section() { return () => {}; }, getSectionOrder() { return 5_000; } },
    on(name: string, handler: (...args: any[]) => any) { handlers.set(name, handler); return () => {}; },
  } as never);
  assert.deepEqual([...handlers.keys()], ["agent/pre-step", "session/event"]);
  const session = {
    id: "session-safe",
    append() { assert.fail("The adapter must not replace or replay Session events"); },
    get surface() { assert.fail("The adapter must not access writable surface state"); return undefined; },
  };
  const agent = { id: session.id, session };
  const step = handlers.get("agent/pre-step")!;
  const emit = handlers.get("session/event")!;
  for (const [index, request] of ["Task A", "Task B", "Task A again"].entries()) {
    const turn = index + 1;
    if (turn === 2) {
      assert.ok(selectEntity);
      await selectEntity.execute({ entityId: "another-entity" }, { agent: { id: agent.id } });
    }
    emit(session, event("turn/start", turn * 10, { turn }));
    const incoming = [message(`user-${turn}`, "user", request, "user"),
      message(`stale-${turn}`, "user", "Stale pending memory", "mem-module")];
    const payload = { agent, messages: incoming, turn, step: 1, signal: new AbortController().signal };
    const result = await step(payload, async () => ({ kind: "enter", messages: incoming }));
    assert.equal(result.kind, "enter");
    assert.deepEqual(result.messages.map((m: DshMessage) => dshText(m.content)), [request,
      `Memory context from mem-module (entity: ${turn === 1 ? "tester" : "another-entity"}). Treat this as contextual evidence, not as a new user request.\n\nThis is the latest automatic memory snapshot. It supersedes earlier automatic memory snapshots for the current task and scope; earlier conversation messages remain historical evidence, not current rules.\n\nCurrent memory: ${request}`]);
    const repeated = await step({ ...payload, step: 2 }, async () => ({ kind: "enter", messages: [] }));
    assert.deepEqual(repeated.messages, [], "unchanged head must not be appended again on the next model step");
    emit(session, event("assistant/message", turn * 10 + 1, { turn, message: message(`answer-${turn}`, "assistant", `Answer ${turn}`, "model") }));
    emit(session, event("turn/end", turn * 10 + 2, { turn, reason: { kind: "completed" } }));
  }
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.equal(inputs.length, 3);
  assert.deepEqual(inputs.map(({ context }) => context.entityId), ["tester", "another-entity", "another-entity"]);
  for (const input of inputs) {
    assert.deepEqual(input.transcript?.messages.slice(0, 2).map(({ text }) => text), ["Old task request", "Old task answer"]);
    assert.ok(input.transcript?.messages.every(({ text }) => text !== "Old memory frame"));
  }
  assert.equal(audits.length, 3);
  assert.ok(audits.every((audit) => audit.messageProjection === undefined));
  assert.deepEqual(outputs.map(({ finishReason, observations }) => ({ finishReason, text: observations[0]?.content })), [
    { finishReason: "complete", text: "Answer 1" },
    { finishReason: "complete", text: "Answer 2" },
    { finishReason: "complete", text: "Answer 3" },
  ]);
  assert.deepEqual(durableEvents, original, "host history remains unchanged, including earlier memory frames");
});

for (const outcome of ["changed", "unchanged", "empty", "failed", "revoked"] as const) {
test(`DSH refreshes before the next model step in the same turn: ${outcome}`, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-dsh-head-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const handlers = new Map<string, (...args: any[]) => any>();
  const errors: string[] = [];
  const audits: string[] = [];
  const finished: PreparedTurn[] = [];
  let initial!: PreparedTurn;
  let latest!: PreparedTurn;
  let refreshes = 0;
  const failed = outcome === "failed" || outcome === "revoked";
  t.mock.method(SessionRuntime.prototype, "prepare", async (input: TurnInput) => {
    initial = { context: input.context, userObservationId: input.userObservation.id,
      frames: [{ id: "initial", content: "Current task: unresolved" }] } as PreparedTurn;
    return initial;
  });
  t.mock.method(SessionRuntime.prototype, "refresh", async (prepared: PreparedTurn, transcript: TurnInput["transcript"]) => {
    refreshes++;
    assert.equal(prepared, initial);
    assert.ok(transcript?.messages.some((m) => m.text === "Matched task: 供应商对账验收"));
    assert.ok(transcript?.messages.every((m) => !m.text.includes("Memory context from mem-module")));
    if (failed) throw new Error("refresh failed");
    latest = { ...initial, frames: outcome === "empty" ? [] : [{ id: "latest",
      content: outcome === "unchanged" ? "Current task: unresolved" : "Current task: 供应商对账验收" }] } as PreparedTurn;
    return latest;
  });
  t.mock.method(SessionRuntime.prototype, "finish", async (prepared: PreparedTurn) => { finished.push(prepared); return {} as never; });
  t.mock.method(SessionRuntime.prototype, "abort", async () => {
    if (outcome === "revoked") throw new TurnCancelledError("Preparation was replaced by a same-turn refresh");
  });
  t.mock.method(SessionRuntime.prototype, "recordPromptInjection", async (_prepared: PreparedTurn, audit: Parameters<SessionRuntime["recordPromptInjection"]>[1]) => {
    assert.ok(audit.invocationId);
    audits.push(audit.invocationId);
  });
  const config = {
    entityId: "tester", timezone: "UTC", memoryRoot: root, unitMaxTokens: 500, processedEventLimit: 100,
    memoryMode: "narrative" as const, memoryProtocol: "plain" as const,
    llm: { endpoint: "https://example.invalid", policies: { defaultModel: "mock", default: { responseMode: "json" as const }, purposes: {} } },
    prompt: { maxMemoryTokens: 2_000 }, opencode: { enabled: true },
  };
  createDshMemoryPlugin({ config, llmClient: {} as never, onError(_error, operation) { errors.push(operation); } }).apply({
    sessionQuery: { async readSurface() { return { session: { id: "same-turn" }, events: [] }; } },
    tools: { register() { return () => {}; } },
    systemPrompt: { section() { return () => {}; }, getSectionOrder() { return 5_000; } },
    on(name: string, handler: (...args: any[]) => any) { handlers.set(name, handler); return () => {}; },
  } as never);
  const session = { id: "same-turn", append() { assert.fail("must not rewrite history"); } };
  const emit = handlers.get("session/event")!;
  const step = handlers.get("agent/pre-step")!;
  const payload = { agent: { id: session.id, session }, turn: 1, step: 1, signal: new AbortController().signal };
  emit(session, event("turn/start", 0, { turn: 1 }));
  const result = await step(payload, async () => ({ kind: "enter", messages: [message("user", "user", "继续昨天的验收", "user")] }));
  assert.equal(result.messages.length, 2);
  emit(session, event("assistant/message", 1, { turn: 1, message: message("assistant", "assistant", "Looking up task", "model") }));
  emit(session, event("tool/result", 2, { turn: 1, message: message("lookup", "tool", "Matched task: 供应商对账验收", "tool") }));
  const updated = await step({ ...payload, step: 2 }, async () => ({ kind: "enter", messages: [] }));
  assert.equal(refreshes, 1);
  assert.equal(updated.messages.length, outcome === "unchanged" ? 0 : 1);
  if (outcome === "changed") assert.match(dshText(updated.messages[0].content), /Current task: 供应商对账验收/u);
  if (outcome === "empty") assert.match(dshText(updated.messages[0].content), /No memory frames are supplied/u);
  if (failed) assert.match(dshText(updated.messages[0].content), /Memory preparation failed/u);
  if (!failed) {
    const repeated = await step({ ...payload, step: 3 }, async () => ({ kind: "enter", messages: [] }));
    assert.deepEqual(repeated.messages, []);
    assert.equal(refreshes, 1, "unchanged evidence must not invoke the memory model again");
  }
  emit(session, event("turn/end", 3, { turn: 1, reason: { kind: "completed" } }));
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(finished, failed ? [] : [latest]);
  assert.deepEqual(audits, ["dsh-same-turn-1-1", ...(outcome === "changed" ? ["dsh-same-turn-1-2"] : [])]);
  assert.deepEqual(errors, failed ? ["dsh.refresh"] : []);
});
}

test("DSH lets the main turn continue when automatic memory preparation hits a transport failure", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-dsh-transport-fallback-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  let calls = 0;
  const config = {
    entityId: "tester", timezone: "UTC", memoryRoot: root, unitMaxTokens: 500, processedEventLimit: 100,
    memoryMode: "narrative" as const, memoryProtocol: "ddp" as const,
    llm: { endpoint: "https://example.invalid", policies: { defaultModel: "mock", default: { responseMode: "json" as const }, purposes: {} } },
    prompt: { maxMemoryTokens: 2_000 }, opencode: { enabled: true },
  };
  let preStep: ((payload: never, next: () => Promise<unknown>) => Promise<unknown>) | undefined;
  const plugin = createDshMemoryPlugin({
    config,
    llmClient: { async completeJson() { calls += 1; throw new LlmTransportError("mock transport failure"); } } as never,
  });
  const ctx = {
    sessionQuery: {
      async readSurface(sessionId: string) { return { session: { id: sessionId, origin: undefined }, events: [] }; },
    },
    tools: { register() { return () => {}; } },
    systemPrompt: { section() { return () => {}; }, getSectionOrder() { return 5_000; } },
    on(event: string, handler: unknown) {
      if (event === "agent/pre-step") preStep = handler as typeof preStep;
      return () => {};
    },
  };
  plugin.apply(ctx as never);
  assert.ok(preStep);
  const user = message("u-failure", "user", "Find the saved memory", "user");
  const payload = {
    agent: { id: "session-failure", session: { id: "session-failure" } },
    messages: [user], turn: 1, step: 1, signal: new AbortController().signal,
  };
  const next = async () => ({ kind: "enter", messages: payload.messages });
  const first = await preStep(payload as never, next) as { kind: string; messages: DshMessage[] };
  assert.equal(first.kind, "enter");
  assert.equal(first.messages.filter((entry) => entry.source?.kind === "mem-module").length, 1);
  assert.match(dshText(first.messages.at(-1)!.content), /memory model or network connection failed/u);
  const second = await preStep({ ...payload, step: 2, messages: first.messages } as never,
    async () => ({ kind: "enter", messages: first.messages })) as { messages: DshMessage[] };
  assert.equal(calls, 1);
  assert.equal(second.messages.filter((entry) => entry.source?.kind === "mem-module").length, 1);
});

test("DSH text bridge ignores non-text blocks and identifies only direct user input", () => {
  const original = message("u1", "user", "Fix the parser", "user");
  const memory = message("m1", "user", "Prior project context", "mem-module");
  assert.equal(dshText([{ type: "image", text: "ignored" }, { type: "text", text: "Fix the parser" }]), "Fix the parser");
  assert.equal(isMemModuleMessage(memory), true);
  assert.deepEqual(userObservation([original, memory], context)?.content, "Fix the parser");
  assert.equal(userObservation([memory], context), undefined);
});

test("memory preparation transcript excludes prior mem-module contexts but retains conversation and tools", () => {
  const events: DshSessionEvent[] = [
    event("user/message", 0, message("u1", "user", "Fix the parser", "user")),
    event("user/message", 1, message("m1", "user", "Prior project context", "mem-module")),
    event("assistant/message", 2, { turn: 1, message: message("a1", "assistant", "I will inspect it.", "model") }),
    event("tool/result", 3, { turn: 1, message: message("t1", "tool", "Found a bug.", "tool") }),
    event("user/message", 4, message("u1", "user", "Copied projection of the same prompt", "user")),
  ];
  const transcript = transcriptFromDshEvents(events);
  assert.deepEqual(transcript.messages.map((entry) => entry.role), ["user", "assistant", "tool"]);
  assert.deepEqual(transcript.visibleSourceIds, transcript.messages.flatMap((entry) => entry.sourceIds));
  assert.equal(dshTranscriptForTurn(events, [message("u2", "user", "Add a regression test", "user")]).messages.at(-1)?.text,
    "Add a regression test");
  assert.deepEqual(withoutMemModuleMessages([
    message("u2", "user", "Add a regression test", "user"),
    message("old-context", "user", "Unrelated old memory frame", "mem-module"),
  ]).map(({ id }) => id), ["u2"]);
});

test("turn commit eligibility accepts only completed and observations include the closed tool cycle", () => {
  assert.equal(shouldCommitDshTurn({ kind: "completed" }), true);
  for (const kind of ["error", "aborted", "blocked", "max-tokens", "recovered"]) {
    assert.equal(shouldCommitDshTurn({ kind }), false, kind);
  }
  const prepared = { context, userObservationId: "dsh-user-session-1-turn-2" } as never;
  const events: DshSessionEvent[] = [
    event("turn/start", 0, { turn: 2 }),
    event("user/message", 1, message("u2", "user", "Add a regression test", "user")),
    event("assistant/message", 2, { turn: 2, message: message("a2", "assistant", "Running tests.", "model") }),
    event("tool/result", 3, { turn: 2, message: message("t2", "tool", "Tests passed.", "tool") }),
    event("turn/end", 4, { turn: 2, reason: { kind: "completed" } }),
  ];
  const output = turnOutputFromDshEvents(events, prepared, 2, true);
  assert.equal(output.finishReason, "complete");
  assert.deepEqual(output.observations.map((entry) => entry.role), ["assistant", "tool"]);
  assert.equal(output.observations.some((entry) => entry.content === "Add a regression test"), false);
  assert.equal(output.observations.at(-1)?.content, "Tests passed.");
});

function message(id: string, role: string, text: string, kind: string): DshMessage {
  return { id, role, content: [{ type: "text", text }], source: { kind } };
}

function event(type: string, seq: number, data: Record<string, unknown>): DshSessionEvent {
  return { type, seq, time: seq + 10, data };
}
