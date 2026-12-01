import assert from "node:assert/strict";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { loadConfig } from "../src/ConfigLoader.js";
import { TokenTracker } from "../src/TokenTracker.js";

test("ConfigLoader uses a real TOML parser and purpose overrides", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-config-test-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  await writeFile(path.join(root, "config.toml"), [
    "[LLM]",
    "base_url = \"https://example.invalid/v1\"",
    'proxy = "http://127.0.0.1:1234"',
    'connection_host = "edge.example.invalid"',
    "[LLM.model]",
    "queue = [\"memory-model\"]",
    "[thinking]",
    "enable = false",
    "budget = 2048",
    "[llm_policies.turn_understanding]",
    "model = \"understanding-model\"",
    "timeout_ms = 12000",
    "thinking = { enable = false, budget = 1024 }",
    "[memory]",
    "mode = \"profile\"",
    "protocol = \"ddp\"",
    "entity_id = \"test-user\"",
    "unit_max_tokens = 750",
  ].join("\n"), "utf8");
  const config = loadConfig({
    cwd: root,
    env: { MEM_MODULE_LLM_API_KEY: "test-key" },
    purposePolicies: { turn_understanding: { temperature: 0.55 } },
  });
  assert.equal(config.entityId, "test-user");
  assert.equal(config.llm.endpoint, "https://example.invalid/v1");
  assert.equal(config.llm.proxy, "http://127.0.0.1:1234");
  assert.equal(config.llm.connectionHost, "edge.example.invalid");
  assert.equal(config.unitMaxTokens, 750);
  assert.equal(config.memoryMode, "profile");
  assert.equal(config.memoryProtocol, "ddp");
  assert.equal(config.llm.policies.defaultModel, "memory-model");
  assert.equal(config.llm.policies.purposes?.turn_understanding?.temperature, 0.55);
  assert.equal(config.llm.policies.purposes?.turn_understanding?.model, "understanding-model");
  assert.deepEqual(config.llm.policies.purposes?.turn_understanding?.thinking, {
    enabled: false,
    budgetTokens: 1024,
  });
  assert.deepEqual(config.llm.policies.default?.thinking, {
    enabled: false,
    budgetTokens: 2048,
  });
});

test("ConfigLoader lets the environment select the protocol and rejects invalid values", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-config-protocol-test-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  await writeFile(path.join(root, "config.toml"), "[memory]\nprotocol = \"ddp\"\n", "utf8");

  const overridden = loadConfig({
    cwd: root,
    env: { MEM_MODULE_LLM_API_KEY: "test-key", MEM_MODULE_PROTOCOL: "plain" },
  });
  assert.equal(overridden.memoryProtocol, "plain");
  const defaulted = loadConfig({ cwd: root, env: { MEM_MODULE_LLM_API_KEY: "test-key" } });
  assert.equal(defaulted.memoryProtocol, "ddp");
  await writeFile(path.join(root, "config.toml"), "[memory]\nprotocol = \"other\"\n", "utf8");
  assert.throws(
    () => loadConfig({ cwd: root, env: { MEM_MODULE_LLM_API_KEY: "test-key" } }),
    /Invalid discriminator value|Invalid input|Invalid option/u,
  );
});

test("ConfigLoader defaults to the Plain protocol", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-config-plain-protocol-test-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  await writeFile(path.join(root, "config.toml"), "[memory]\nmode = \"narrative\"\n", "utf8");
  const config = loadConfig({ cwd: root, env: { MEM_MODULE_LLM_API_KEY: "test-key" } });
  assert.equal(config.memoryProtocol, "plain");
});

test("TokenTracker separates cache reads from uncached input", () => {
  const tracker = new TokenTracker("session-1", () => 1);
  tracker.recordLlm({
    purpose: "turn_understanding",
    model: "memory-model",
    usage: {
      inputTokens: 1_000,
      outputTokens: 100,
      totalTokens: 1_100,
      cacheReadTokens: 650,
    },
    durationMs: 20,
  });
  assert.deepEqual(tracker.summary(), {
    inputTokens: 1_000,
    outputTokens: 100,
    totalTokens: 1_100,
    cacheReadTokens: 650,
    uncachedInputTokens: 350,
    calls: 1,
  });
});
