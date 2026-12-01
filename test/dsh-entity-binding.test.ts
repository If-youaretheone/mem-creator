import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fs from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test, { type TestContext } from "node:test";
import { promisify } from "node:util";

import { DshEntityBindingError, DshEntityBindings } from "../src/adapters/dsh/entity-binding.js";
import { createDshMemoryInspectTool, createDshMemorySelectEntityTool } from "../src/adapters/dsh/memory-inspect-tool.js";
import { createDshMemoryPlugin } from "../src/adapters/dsh/plugin.js";
import { type DshMessage, type DshSessionEvent, dshText } from "../src/adapters/dsh/event-bridge.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { LlmTransportError } from "../src/llm/types.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { SessionRuntime } from "../src/runtime/SessionRuntime.js";
import type { PreparedTurn, TurnInput, TurnOutput } from "../src/prompt-flow/types.js";

async function temporaryRoot(t: TestContext): Promise<string> {
  const root = await fs.mkdtemp(path.join(tmpdir(), "mem-dsh-binding-"));
  t.after(() => fs.rm(root, { recursive: true, force: true }));
  return root;
}

async function bindingFile(bindings: DshEntityBindings): Promise<string> {
  const files = (await fs.readdir(bindings.directory)).filter((name) => name.endsWith(".json"));
  assert.equal(files.length, 1);
  return path.join(bindings.directory, files[0]!);
}

test("entity bindings survive new instances; session and root defaults stay independent", async (t) => {
  const root = await temporaryRoot(t);
  const first = new DshEntityBindings(root, "default-a", () => 123);
  assert.equal(await first.resolve("session-a"), "default-a");
  await first.select("session-a", "chosen");
  const restarted = new DshEntityBindings(root, "default-b");
  assert.equal(await restarted.resolve("session-a"), "chosen");
  assert.equal(await restarted.resolve("new-session"), "default-b");
  await restarted.select("session-a", "default-b");
  assert.equal(await first.resolve("session-a"), "default-b", "another instance must not retain a stale cache");
  assert.equal(await new DshEntityBindings(root, "default-c").resolve("session-a"), "default-b",
    "explicit selection of the default stays explicit after configuration changes");
  assert.equal(await new DshEntityBindings(await temporaryRoot(t), "isolated").resolve("session-a"), "isolated");
});

test("entity bindings survive actual Node process exit and restart", async (t) => {
  const root = await temporaryRoot(t);
  const source = new URL("../src/adapters/dsh/entity-binding.ts", import.meta.url).href;
  const program = `import { DshEntityBindings } from ${JSON.stringify(source)};
    const [root, operation] = process.argv.slice(1);
    const bindings = new DshEntityBindings(root, 'local-user');
    if (operation === 'select') await bindings.select('reopened-session', 'manual-first-20261028-103504');
    console.log(await bindings.resolve('reopened-session'));`;
  const run = promisify(execFile);
  const args = ["--import", "tsx", "--input-type=module", "--eval", program, root];
  const selected = await run(process.execPath, [...args, "select"]);
  const restored = await run(process.execPath, [...args, "read"]);
  assert.equal(selected.stdout.trim(), "manual-first-20261028-103504");
  assert.equal(restored.stdout.trim(), selected.stdout.trim());
});

test("invalid or unreadable bindings never fall back; explicit selection repairs them", async (t) => {
  const bindings = new DshEntityBindings(await temporaryRoot(t), "local-user");
  await bindings.select("session-a", "selected");
  const file = await bindingFile(bindings);
  const record = JSON.parse(await fs.readFile(file, "utf8")) as Record<string, unknown>;
  for (const invalid of ["{", "null", JSON.stringify({ ...record, version: 2 }),
    JSON.stringify({ ...record, sessionId: "different-session" }),
    JSON.stringify({ ...record, entityId: " " }), JSON.stringify({ ...record, selectedAt: "yesterday" })]) {
    await fs.writeFile(file, invalid);
    await assert.rejects(bindings.resolve("session-a"), DshEntityBindingError);
  }
  const denied = t.mock.method(fs, "readFile", async () => {
    throw Object.assign(new Error("access denied"), { code: "EACCES" });
  });
  await assert.rejects(bindings.resolve("session-a"), DshEntityBindingError);
  denied.mock.restore();
  await bindings.select("session-a", "repaired");
  assert.equal(await bindings.resolve("session-a"), "repaired");
});

test("failed publication and cancelled selection preserve the previous binding", async (t) => {
  const bindings = new DshEntityBindings(await temporaryRoot(t), "local-user");
  await bindings.select("session-a", "before");
  const rename = t.mock.method(fs, "rename", async () => { throw new Error("rename failed"); });
  await assert.rejects(bindings.select("session-a", "after"), DshEntityBindingError);
  assert.equal(await bindings.resolve("session-a"), "before");
  rename.mock.restore();
  const abort = new AbortController();
  const mkdir = fs.mkdir.bind(fs);
  const interrupted = t.mock.method(fs, "mkdir", async (...args: Parameters<typeof fs.mkdir>) => {
    const result = await mkdir(...args);
    abort.abort();
    return result;
  });
  await assert.rejects(bindings.select("session-a", "cancelled", abort.signal));
  interrupted.mock.restore();
  assert.equal(await bindings.resolve("session-a"), "before");
  assert.deepEqual((await fs.readdir(bindings.directory)).filter((name) => name.endsWith(".tmp")), []);
  const orphan = `${await bindingFile(bindings)}.crashed.tmp`;
  await fs.writeFile(orphan, '{"entityId":"unfinished"');
  assert.equal(await bindings.resolve("session-a"), "before");
  const alreadyCancelled = AbortSignal.abort();
  await assert.rejects(bindings.select("session-a", "cancelled", alreadyCancelled));
  assert.equal(await bindings.resolve("session-a"), "before");
});

test("overlapping selections and reads use one ordered queue across instances", async (t) => {
  const root = await temporaryRoot(t);
  const a = new DshEntityBindings(root, "local-user");
  const b = new DshEntityBindings(root, "local-user");
  const results = await Promise.all([
    a.select("session-a", "first"), b.resolve("session-a"),
    b.select("session-a", "second"), a.resolve("session-a"),
  ]);
  assert.equal(results[1], "first");
  assert.equal(results[3], "second");
});

test("tools reject a wrong session identity and never acknowledge a failed binding write", async (t) => {
  const bindings = new DshEntityBindings(await temporaryRoot(t), "local-user");
  await bindings.select("session-a", "before");
  const sessionQuery = { async readSurface(id: string) { return { session: { id }, events: [] }; } };
  const select = createDshMemorySelectEntityTool({ defaultEntityId: "local-user", entityBindings: bindings, sessionQuery });
  const rename = t.mock.method(fs, "rename", async () => { throw new Error("write denied"); });
  const failed = await select.execute({ entityId: "after" }, { agent: { id: "session-a" } });
  assert.equal(failed.status, "entity_selection_unavailable");
  assert.notEqual(failed.persisted, true);
  assert.equal(await bindings.resolve("session-a"), "before");
  rename.mock.restore();
  const wrongSession = { async readSurface() { return { session: { id: "different-session" }, events: [] }; } };
  const deniedSelect = createDshMemorySelectEntityTool({ defaultEntityId: "local-user", entityBindings: bindings, sessionQuery: wrongSession });
  const deniedInspect = createDshMemoryInspectTool({ entityBindings: bindings, sessionQuery: wrongSession,
    context: { entityId: "local-user", application: "coding", purpose: "review" }, defaultSpaceId: "plain", now: () => 1,
    engine: { openIndex() { assert.fail("wrong identity must not query memory"); } } as unknown as MemoryEngine });
  assert.equal((await deniedSelect.execute({ entityId: "after" }, { agent: { id: "session-a" } })).status, "session_identity_unavailable");
  assert.equal((await deniedInspect.execute({ view: "tasks" }, { agent: { id: "session-a" } })).status, "session_identity_unavailable");
  assert.equal(await bindings.resolve("session-a"), "before");
});

type MemoryTool = ReturnType<typeof createDshMemoryInspectTool>;

function host(memoryRoot: string) {
  const errors: Array<{ error: unknown; operation: string }> = [];
  const tools = new Map<string, MemoryTool>();
  const handlers = new Map<string, (...args: any[]) => any>();
  const config = {
    entityId: "local-user", timezone: "UTC", memoryRoot, unitMaxTokens: 500, processedEventLimit: 100,
    memoryMode: "narrative" as const, memoryProtocol: "plain" as const,
    llm: { endpoint: "https://example.invalid", policies: { defaultModel: "mock", default: { responseMode: "json" as const }, purposes: {} } },
    prompt: { maxMemoryTokens: 2_000 }, opencode: { enabled: true },
  };
  createDshMemoryPlugin({ config, llmClient: {} as never,
    onError(error, operation) { errors.push({ error, operation }); },
  }).apply({
    sessionQuery: { async readSurface(id: string) { return { session: { id }, events: [] }; } },
    tools: { register(tool: MemoryTool) { tools.set(tool.name, tool); return () => {}; } },
    systemPrompt: { section() { return () => {}; }, getSectionOrder() { return 5_000; } },
    on(name: string, handler: (...args: any[]) => any) { handlers.set(name, handler); return () => {}; },
  } as never);
  return {
    errors,
    select: (sessionId: string, entityId: string) => tools.get("memory_select_entity")!.execute({ entityId }, { agent: { id: sessionId } }),
    inspect: (sessionId: string) => tools.get("memory_inspect")!.execute({ view: "tasks" }, { agent: { id: sessionId } }),
    step: async (sessionId: string, turn: number, step = 1, agentId = sessionId): Promise<DshMessage[]> => {
      const messages: DshMessage[] = step === 1 ? [{ id: `user-${sessionId}-${turn}`, role: "user",
        content: [{ type: "text", text: `Request ${turn}` }], source: { kind: "user" } }] : [];
      const decision = await handlers.get("agent/pre-step")!({ agent: { id: agentId, session: { id: sessionId } },
        messages, turn, step, signal: new AbortController().signal }, async () => ({ kind: "enter", messages }));
      return decision.messages as DshMessage[];
    },
    emit(sessionId: string, type: string, data: Record<string, unknown>) {
      handlers.get("session/event")!({ id: sessionId }, { type, seq: 1, time: 1, data } satisfies DshSessionEvent);
    },
  };
}

function captureMemory(t: TestContext) {
  const prepared: TurnInput[] = [];
  const finished: Array<{ prepared: PreparedTurn; output: TurnOutput }> = [];
  const opened: string[] = [];
  t.mock.method(SessionRuntime.prototype, "prepare", async (input: TurnInput) => {
    prepared.push(input);
    return { context: input.context, userObservationId: input.userObservation.id,
      frames: [{ id: `frame-${input.context.turnId}`, content: `Rules for ${input.context.entityId}` }] };
  });
  t.mock.method(SessionRuntime.prototype, "recordPromptInjection", async () => {});
  t.mock.method(SessionRuntime.prototype, "finish", async (pending: PreparedTurn, output: TurnOutput) => {
    finished.push({ prepared: pending, output });
    return {};
  });
  t.mock.method(MemoryEngine.prototype, "openIndex", async (context: { entityId: string }) => {
    opened.push(context.entityId);
    return createEmptyMemoryDocument(context.entityId, 1);
  });
  return { prepared, finished, opened };
}

test("recreated plugin restores one binding for automatic preparation and memory queries", async (t) => {
  const root = await temporaryRoot(t);
  const captured = captureMemory(t);
  const first = host(root);
  assert.equal((await first.select("session-a", "chosen")).persisted, true);
  const restarted = host(root);
  await restarted.inspect("session-a");
  const messages = await restarted.step("session-a", 1);
  assert.match(dshText(messages.at(-1)!.content), /entity: chosen/u);
  await restarted.step("new-session", 1);
  assert.deepEqual(captured.opened, ["chosen"]);
  assert.deepEqual(captured.prepared.map(({ context }) => context.entityId), ["chosen", "local-user"]);
  assert.deepEqual(restarted.errors, []);
});

test("selecting mid-turn preserves the prepared commit; queries and the next turn use the new entity", async (t) => {
  const root = await temporaryRoot(t);
  const captured = captureMemory(t);
  const adapter = host(root);
  await adapter.select("session-a", "entity-a");
  adapter.emit("session-a", "turn/start", { turn: 1 });
  await adapter.step("session-a", 1);
  await adapter.select("session-a", "entity-b");
  await adapter.inspect("session-a");
  const reused = await adapter.step("session-a", 1, 2);
  assert.deepEqual(reused, [], "the existing head is already in host history; do not append it again");
  adapter.emit("session-a", "turn/end", { turn: 1, reason: { kind: "completed" } });
  await adapter.step("session-a", 2);
  assert.deepEqual(captured.prepared.map(({ context }) => context.entityId), ["entity-a", "entity-b"]);
  assert.deepEqual(captured.opened, ["entity-b"]);
  assert.equal(captured.finished[0]?.prepared.context.entityId, "entity-a");
  assert.deepEqual(adapter.errors, []);
});

test("corrupt binding blocks both automatic and tool reads without querying the default; explicit select repairs it", async (t) => {
  const root = await temporaryRoot(t);
  const captured = captureMemory(t);
  const bindings = new DshEntityBindings(root, "local-user");
  await bindings.select("session-a", "entity-a");
  await fs.writeFile(await bindingFile(bindings), "{");
  const adapter = host(root);
  const messages = await adapter.step("session-a", 1);
  assert.match(dshText(messages.at(-1)!.content), /binding is unavailable/u);
  assert.equal((await adapter.inspect("session-a")).status, "entity_binding_unavailable");
  assert.equal(captured.prepared.length, 0);
  assert.equal(captured.opened.length, 0);
  assert.equal(adapter.errors[0]?.operation, "dsh.entity-binding");
  assert.equal((await adapter.select("session-a", "repaired")).persisted, true);
  await adapter.step("session-a", 1, 2);
  assert.equal(captured.prepared.length, 0, "repair does not re-route an already failed turn");
  await adapter.inspect("session-a");
  await adapter.step("session-a", 2);
  assert.deepEqual(captured.opened, ["repaired"]);
  assert.deepEqual(captured.prepared.map(({ context }) => context.entityId), ["repaired"]);
});

test("task changes, transport failures and aborted turns cannot reset a saved entity", async (t) => {
  const root = await temporaryRoot(t);
  const captured = captureMemory(t);
  const adapter = host(root);
  await adapter.select("session-a", "chosen");
  const prepare = t.mock.method(SessionRuntime.prototype, "prepare", async () => { throw new LlmTransportError("mock network failure"); });
  await adapter.step("session-a", 1);
  prepare.mock.restore();
  for (const turn of [2, 3, 4]) {
    adapter.emit("session-a", "turn/start", { turn });
    await adapter.step("session-a", turn);
    adapter.emit("session-a", "turn/end", { turn, reason: { kind: turn === 3 ? "aborted" : "completed" } });
  }
  await new Promise<void>((resolve) => setImmediate(resolve));
  assert.deepEqual(captured.prepared.map(({ context }) => context.entityId), ["chosen", "chosen", "chosen"]);
  assert.deepEqual(captured.finished.map(({ prepared }) => prepared.context.entityId), ["chosen", "chosen", "chosen"]);
  assert.equal(captured.finished[1]?.output.finishReason, "error");
  await host(root).step("session-a", 5);
  assert.equal(captured.prepared.at(-1)?.context.entityId, "chosen");
});

test("next preparation waits for the previous session commit even if an internal agent id differs", async (t) => {
  const root = await temporaryRoot(t);
  const captured = captureMemory(t);
  const adapter = host(root);
  let release!: () => void;
  let start!: () => void;
  const gate = new Promise<void>((resolve) => { release = resolve; });
  const started = new Promise<void>((resolve) => { start = resolve; });
  t.mock.method(SessionRuntime.prototype, "finish", async () => { start(); await gate; return {}; });
  adapter.emit("session-a", "turn/start", { turn: 1 });
  await adapter.step("session-a", 1, 1, "internal-agent");
  adapter.emit("session-a", "turn/end", { turn: 1, reason: { kind: "completed" } });
  await started;
  const next = adapter.step("session-a", 2, 1, "internal-agent");
  try {
    await new Promise<void>((resolve) => setImmediate(resolve));
    assert.equal(captured.prepared.length, 1, "do not prepare against state still being committed");
  } finally { release(); }
  await next;
  assert.equal(captured.prepared.length, 2);
});
