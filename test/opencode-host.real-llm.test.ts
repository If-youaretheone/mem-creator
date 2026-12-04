import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { createServer } from "node:http";
import { readFile, rm } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { loadConfig } from "../src/ConfigLoader.js";
import type { MemoryDocument } from "../src/core/types.js";

// Requires a local OpenCode binary and makes real, billed memory-model calls.
// The main model is a local SSE fixture; the memory model uses real DeepSeek.
test("actual OpenCode host loads configured transport and completes cognition", {
  skip: process.env.MEM_MODULE_REAL_HOST_TEST !== "1" && process.env.MEM_MODULE_REAL_CD_HOST_TEST !== "1",
  timeout: 300_000,
}, async () => {
  const lifecycleFlow = process.env.MEM_MODULE_REAL_CD_HOST_TEST === "1";
  const config = loadConfig();
  const entity = `transport-host-smoke-${randomUUID()}`;
  const memoryFile = path.join(config.memoryRoot, `${createHash("sha256").update(entity).digest("hex")}.json`);
  const env: NodeJS.ProcessEnv = {
    ...process.env, MEM_MODULE_ENTITY_ID: entity, MEM_MODULE_PROTOCOL: "plain", MEM_MODULE_DEBUG: "1",
  };
  let mainRequests = 0;
  const mainPayloads: string[] = [];
  const main = createServer((request, response) => {
    let body = "";
    request.setEncoding("utf8");
    request.on("data", chunk => { body += chunk; });
    request.on("end", () => {
      mainRequests++;
      mainPayloads.push(body);
      response.setHeader("content-type", "text/event-stream");
      const chunk = (delta: unknown, finish: string | null) => JSON.stringify({
        id: "host-fixture", object: "chat.completion.chunk", created: 1_790_000_000,
        model: "host-fixture", choices: [{index: 0, delta, finish_reason: finish}],
      });
      const content = lifecycleFlow ? "本轮说明已完成。" : "已记录：按月份筛选按钮目前只是计划，尚未实现或验证。";
      response.end(`data: ${chunk({role: "assistant", content}, null)}\n\ndata: ${chunk({}, "stop")}\n\ndata: [DONE]\n\n`);
    });
  });
  await new Promise<void>(resolve => main.listen(0, "127.0.0.1", resolve));
  const address = main.address();
  assert.ok(address && typeof address !== "string");
  env.OPENCODE_CONFIG_CONTENT = JSON.stringify({
    provider: {
      "memory-host-fixture": {
        npm: "@ai-sdk/openai-compatible", name: "Local transport test fixture",
        options: { baseURL: `http://127.0.0.1:${address.port}/v1`, apiKey: "local-fixture" },
        models: { "host-fixture": {name: "Local fixture", limit: {context: 100_000, output: 1_000}} },
      },
    },
  });
  delete env.BUN_BE_BUN;
  const executable = process.env.MEM_MODULE_TEST_OPENCODE_BIN ?? path.resolve("opencode-windows-x64/opencode.exe");
  const host = spawn(executable, ["serve", "--hostname", "127.0.0.1", "--port", "0"], {
    env, cwd: process.cwd(), windowsHide: true,
  });
  let output = "";
  let startupError: Error | undefined;
  host.on("error", error => { startupError = error; });
  host.stdout.on("data", chunk => { output += chunk; });
  host.stderr.on("data", chunk => { output += chunk; });
  const closed = new Promise<void>(resolve => host.on("close", () => resolve()));
  let sessionID: string | undefined;
  const sessionIDs: string[] = [];
  let base: string | undefined;
  async function request(route: string, body?: unknown, method = "POST"): Promise<unknown> {
    const response = await fetch(`${base}${route}`, {
      method, headers: { "content-type": "application/json" },
      ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      signal: AbortSignal.timeout(90_000),
    });
    assert.ok(response.ok, `Host HTTP status ${response.status}`);
    return response.json();
  }
  try {
    const deadline = Date.now() + 60_000;
    while (Date.now() < deadline) {
      if (startupError) throw startupError;
      base = output.match(/http:\/\/127\.0\.0\.1:\d+/u)?.[0];
      if (base) break;
      if (host.exitCode !== null) throw new Error("OpenCode host exited before listening");
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    assert.ok(base, "OpenCode must start listening");
    const session = await request("/session", { title: "Memory transport host diagnostic" }) as { id: string };
    sessionID = session.id;
    sessionIDs.push(sessionID);
    await request(`/session/${sessionID}/message`, {
      agent: "build", model: { providerID: "memory-host-fixture", modelID: "host-fixture" },
      parts: [{ type: "text", text: lifecycleFlow
        ? "不要扫描项目文件。开始账单 CSV 导出验收。1000 行样例导出正常，生产数据验证尚未开展。这项工作的报告有两条固定约定：先写结论，再写验证范围；日期使用中文年月日。请写两句给同事的说明，不生成文件。"
        : "不要扫描项目文件。请记录一项普通开发工作：给内部账单页面增加按月份筛选按钮。目前只是计划，尚未实现；实现并验证之前不能称为已完成。" }],
    });
    type Document = {
      audits?: Array<{kind: string; purpose?: string; status?: string; errorType?: string}>;
      narrativeSpaces?: Array<{id: string; state: {tasks: unknown[]; events: unknown[]}}>;
    };
    let document: Document | undefined;
    const commitDeadline = Date.now() + 20_000;
    while (Date.now() < commitDeadline) {
      document = JSON.parse(await readFile(memoryFile, "utf8")) as Document;
      if ((document.narrativeSpaces?.find(space => space.id === "plain")?.state.events.length ?? 0) > 0) break;
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    assert.ok(document);
    const audits = (document.audits ?? []).filter(item => item.kind === "llm");
    const auditSummary = audits.map(item => ({purpose: item.purpose, status: item.status, errorType: item.errorType}));
    assert.ok(audits.some(item => item.purpose === "signal_understanding" && item.status === "ok"),
      `Host cognition audit status: ${JSON.stringify(auditSummary)}`);
    assert.equal(audits.some(item => item.status === "failed"), false);
    const state = document.narrativeSpaces?.find(space => space.id === "plain")?.state;
    assert.ok(state && state.tasks.length > 0);
    assert.ok(state.events.length > 0, "actual host session.idle must commit narrative events");
    assert.ok(mainRequests > 0, "actual host must finish the assistant turn through the local main-model fixture");
    if (lifecycleFlow) {
      const read = async () => JSON.parse(await readFile(memoryFile, "utf8")) as MemoryDocument;
      const space = (doc: MemoryDocument) => doc.narrativeSpaces.find(entry => entry.id === "plain")!.state;
      const waitTurn = async (count: number) => {
        const deadline = Date.now() + 30_000;
        let doc = await read();
        while (Date.now() < deadline) {
          doc = await read();
          const turns = doc.sessions.find(entry => entry.sessionId === sessionID)?.turns ?? [];
          if (turns.length >= count && turns.at(-1)?.status === "finished") {
            assert.equal(turns.at(-1)?.lifecycle?.commitStatus, "committed");
            assert.equal(turns.at(-1)?.lifecycle?.outcome, "completed");
            return doc;
          }
          await new Promise(resolve => setTimeout(resolve, 100));
        }
        assert.fail(`Actual host did not finish round ${count}: ${JSON.stringify(doc.sessions.map(s => ({ sessionId: s.sessionId, turns: s.turns.map(t => ({ status: t.status, lifecycle: t.lifecycle })) })))}`);
      };
      const send = async (text: string, count: number) => {
        await request(`/session/${sessionID}/message`, {
          agent: "build", model: { providerID: "memory-host-fixture", modelID: "host-fixture" },
          parts: [{ type: "text", text }],
        });
        return waitTurn(count);
      };
      const first = await waitTurn(1);
      const taskId = first.sessions.find(s => s.sessionId === sessionID)!.currentTaskId;
      assert.ok(taskId);
      const rules = space(first).items.filter(r => r.status === "published");
      assert.ok(rules.some(r => /结论/u.test(r.statement)));
      assert.ok(rules.some(r => /中文年月日/u.test(r.statement)));
      assert.ok(rules.every(r => r.scope === "task" && r.scopeId === taskId));
      const events = structuredClone(space(first).events);
      const tasks = structuredClone(space(first).tasks);
      const forgotten = await send("请忘记这项工作里日期使用中文年月日的记忆，以后不再加载这条约定；报告先写结论再写验证范围的约定和验收进度都保留。", 2);
      assert.ok(space(forgotten).items.every(r => r.status !== "published" || !/中文年月日/u.test(r.statement)));
      assert.ok(space(forgotten).items.some(r => r.status === "published" && /结论/u.test(r.statement)));
      assert.deepEqual(space(forgotten).events, events);
      assert.deepEqual(space(forgotten).tasks, tasks);
      const reset = await send("这项工作的报告规范准备重新拟定。请仅重置当前工作保存的其余报告约定，保留任务、对话原文和验收进度，不要清理别的工作。", 3);
      assert.ok(space(reset).items.every(r => r.status === "deleted"));
      assert.deepEqual(space(reset).events, events);
      assert.deepEqual(space(reset).tasks, tasks);
      const resumed = await request("/session", { title: "C-D restore diagnostic" }) as { id: string };
      sessionID = resumed.id;
      sessionIDs.push(sessionID);
      const restored = await send("继续账单 CSV 导出验收。请说明目前的验收进度，以及现在仍然有效的报告格式要求。", 1);
      assert.equal(restored.sessions.find(s => s.sessionId === sessionID)?.currentTaskId, taskId);
      assert.ok(space(restored).items.every(r => r.status === "deleted"));
      const current = mainPayloads.at(-1)!;
      assert.match(current, /Current effective rule inventory/u);
      assert.match(current, /NO effective saved behavioral rules/u);
      assert.equal((current.match(/Current effective rule inventory/gu) ?? []).length, 1,
        "actual provider request must contain exactly one current inventory, not stale prior snapshots");
      assert.equal(restored.audits?.some(a => a.kind === "llm" && a.status === "failed"), false);
      console.log(JSON.stringify({ actualOpenCodeLifecycle: true, localMainModel: true, realMemoryModel: true,
        rounds: 4, rules: rules.length, preservedEvents: events.length,
        finalRules: space(restored).items.map(r => ({ id: r.id, status: r.status, revision: r.revision })) }));
    }
    console.log(JSON.stringify({ actualOpenCodeHost: true, localMainModel: true, realMemoryModel: true,
      audits: auditSummary, tasks: state.tasks.length, events: state.events.length }));
  } finally {
    if (base) for (const id of sessionIDs) await request(`/session/${id}`, undefined, "DELETE").catch(() => undefined);
    host.kill();
    await closed;
    main.closeAllConnections();
    await new Promise<void>(resolve => main.close(() => resolve()));
    // Only this test's uniquely named memory document is removed.
    await rm(memoryFile, { force: true });
  }
});
