import assert from "node:assert/strict";
import test from "node:test";
import type OpenAI from "openai";

import {
  normalizeUsage,
  OpenAICompatibleLlmClient,
  parseJsonResponse,
} from "../src/llm/LLMClient.js";
import { resolveLlmPolicy } from "../src/llm/types.js";
import { LlmSchemaError, LlmTimeoutError } from "../src/llm/types.js";

test("connection host requires an explicit proxy and HTTPS endpoint", () => {
  assert.throws(() => new OpenAICompatibleLlmClient({
    apiKey: "fixture", connectionHost: "memory-route.invalid",
  }), /requires an HTTPS endpoint and an explicit proxy/u);
  assert.throws(() => new OpenAICompatibleLlmClient({
    apiKey: "fixture", proxy: "http://127.0.0.1:1234",
    baseURL: "http://memory-api.invalid", connectionHost: "memory-route.invalid",
  }), /requires an HTTPS endpoint and an explicit proxy/u);
});

test("LLM policy does not force temperature when it is not configured", () => {
  const policy = resolveLlmPolicy({
    defaultModel: "memory-model",
    default: { maxOutputTokens: "auto" },
  }, "turn_understanding", { catalogItems: 2 });
  assert.equal(policy.temperature, undefined);
  assert.equal(policy.model, "memory-model");
  assert.ok((policy.maxOutputTokens ?? 0) > 192);
});

test("LLM policy resolves parameters per purpose", () => {
  const policies = {
    defaultModel: "default-model",
    default: { responseMode: "json" as const },
    purposes: {
      turn_understanding: { model: "router-model", temperature: 0.6, maxOutputTokens: 700 },
      memory_compression: { model: "compression-model", maxOutputTokens: "auto" as const },
    },
  };
  const understanding = resolveLlmPolicy(policies, "turn_understanding");
  const compression = resolveLlmPolicy(policies, "memory_compression", { targetTokens: 3_000 });
  assert.equal(understanding.temperature, 0.6);
  assert.equal(understanding.maxOutputTokens, 700);
  assert.equal(compression.model, "compression-model");
  assert.equal(compression.maxOutputTokens, 3_000);
});

test("role formation defaults to a low-variance temperature and permits an override", () => {
  const defaults = {
    defaultModel: "memory-model",
    default: { temperature: 0.7 },
  };
  assert.equal(resolveLlmPolicy(defaults, "role_formation").temperature, 0.1);
  assert.equal(resolveLlmPolicy({
    ...defaults,
    purposes: { role_formation: { temperature: 0.25 } },
  }, "role_formation").temperature, 0.25);
});

test("signal understanding defaults to a low-variance temperature and permits current or legacy overrides", () => {
  const defaults = { defaultModel: "default-model", default: { temperature: 0.8 } };
  assert.equal(resolveLlmPolicy(defaults, "signal_understanding").temperature, 0.1);
  assert.equal(resolveLlmPolicy({
    ...defaults,
    purposes: { signal_understanding: { temperature: 0.2 } },
  }, "signal_understanding").temperature, 0.2);
  assert.equal(resolveLlmPolicy({
    ...defaults,
    purposes: { turn_understanding: { temperature: 0.3 } },
  }, "signal_understanding").temperature, 0.3);
});

test("usage normalization handles DeepSeek and OpenAI cache fields", () => {
  assert.deepEqual(normalizeUsage({
    prompt_tokens: 1_000,
    completion_tokens: 100,
    total_tokens: 1_100,
    prompt_cache_hit_tokens: 600,
  }), {
    inputTokens: 1_000,
    outputTokens: 100,
    totalTokens: 1_100,
    cacheReadTokens: 600,
  });
  assert.equal(normalizeUsage({
    prompt_tokens: 500,
    completion_tokens: 50,
    prompt_tokens_details: { cached_tokens: 300 },
  }).cacheReadTokens, 300);
});

test("JSON response parser accepts one complete code fence but rejects surrounding prose", () => {
  assert.deepEqual(parseJsonResponse("```json\n{\"ok\":true}\n```"), { ok: true });
  assert.throws(() => parseJsonResponse("Here is JSON: {\"ok\":true}"));
});

test("OpenAI compatible client sends explicit thinking policy", async () => {
  let sentBody: unknown;
  const sdk = {
    chat: {
      completions: {
        create: async (body: unknown) => {
          sentBody = body;
          return {
            model: "memory-model",
            choices: [{ message: { content: "{\"ok\":true}" } }],
            usage: { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 },
          };
        },
      },
    },
  } as unknown as OpenAI;
  const client = new OpenAICompatibleLlmClient({ apiKey: "test", client: sdk, now: () => 1 });
  await client.completeJson({
    purpose: "turn_understanding",
    policy: {
      model: "memory-model",
      responseMode: "json",
      thinking: { enabled: false, budgetTokens: 2_048 },
    },
    messages: [{ role: "user", content: "test" }],
    parse: (value) => value,
  });
  assert.deepEqual((sentBody as { thinking?: unknown }).thinking, { type: "disabled" });
});

test("connection check uses models.list without a chat completion", async () => {
  let modelListCalls = 0;
  let completionCalls = 0;
  const sdk = {
    models: { list: async () => { modelListCalls += 1; return { data: [{ id: "memory-model" }] }; } },
    chat: { completions: { create: async () => { completionCalls += 1; throw new Error("must not run"); } } },
  } as unknown as OpenAI;
  const client = new OpenAICompatibleLlmClient({ apiKey: "test", client: sdk });
  assert.deepEqual(await client.checkConnection(), {
    status: "ok", endpoint: "https://api.openai.com/v1", modelCount: 1,
  });
  assert.equal(modelListCalls, 1);
  assert.equal(completionCalls, 0);
});

test("connection check distinguishes authentication and network failures", async () => {
  const authSdk = { models: { list: async () => { throw Object.assign(new Error("unauthorized"), { status: 401 }); } } } as unknown as OpenAI;
  const auth = await new OpenAICompatibleLlmClient({ apiKey: "test", client: authSdk }).checkConnection();
  assert.equal(auth.status, "auth_failed");

  const networkSdk = { models: { list: async () => { throw Object.assign(new Error("connect failed"), { code: "UND_ERR_CONNECT_TIMEOUT" }); } } } as unknown as OpenAI;
  const network = await new OpenAICompatibleLlmClient({ apiKey: "test", client: networkSdk }).checkConnection();
  assert.equal(network.status, "unreachable");
  assert.match(network.detail ?? "", /connect failed/u);
});

test("transport errors retain the underlying network cause", async () => {
  const networkError = Object.assign(new TypeError("fetch failed"), { code: "UND_ERR_CONNECT_TIMEOUT" });
  const sdk = {
    chat: {
      completions: {
        create: async () => {
          throw Object.assign(new Error("Connection error."), { cause: networkError });
        },
      },
    },
  } as unknown as OpenAI;
  const client = new OpenAICompatibleLlmClient({ apiKey: "test", client: sdk });

  await assert.rejects(
    client.completeJson({
      purpose: "signal_understanding",
      policy: { model: "memory-model", responseMode: "json" },
      messages: [{ role: "user", content: "test" }],
      parse: (value) => value,
    }),
    (error: unknown) => {
      assert.match((error as Error).message, /UND_ERR_CONNECT_TIMEOUT/u);
      assert.match((error as Error).message, /fetch failed/u);
      return true;
    },
  );
});

test("timeout transport errors are classified separately from ordinary connection failures", async () => {
  const timeout = Object.assign(new Error("request timed out"), {
    name: "TimeoutError",
    code: "ETIMEDOUT",
  });
  const sdk = {
    chat: {
      completions: {
        create: async () => { throw timeout; },
      },
    },
  } as unknown as OpenAI;
  const client = new OpenAICompatibleLlmClient({ apiKey: "test", client: sdk });

  await assert.rejects(
    client.completeJson({
      purpose: "turn_understanding",
      policy: { model: "memory-model", responseMode: "json" },
      messages: [{ role: "user", content: "test" }],
      parse: (value) => value,
    }),
    (error: unknown) => {
      assert.ok(error instanceof LlmTimeoutError);
      assert.equal(error.cause, timeout);
      return true;
    },
  );
});

test("schema failures expose redacted issue paths without response values", async () => {
  const sdk = {
    chat: {
      completions: {
        create: async () => ({
          model: "memory-model",
          choices: [{ message: { content: "{\"task\":{\"relation\":\"wrong\"}}" } }],
          usage: {
            prompt_tokens: 100,
            completion_tokens: 10,
            total_tokens: 110,
            prompt_cache_hit_tokens: 75,
          },
        }),
      },
    },
  } as unknown as OpenAI;
  const client = new OpenAICompatibleLlmClient({ apiKey: "test", client: sdk });

  await assert.rejects(
    client.completeJson({
      purpose: "turn_understanding",
      policy: { model: "memory-model", responseMode: "json" },
      messages: [{ role: "user", content: "test" }],
      parse: () => {
        throw {
          issues: [{ path: ["task", "relation"], code: "invalid_value" }],
        };
      },
    }),
    (error: unknown) => {
      assert.ok(error instanceof LlmSchemaError);
      assert.deepEqual(error.details?.issues, [{
        path: "task.relation",
        code: "invalid_value",
      }]);
      assert.deepEqual(error.details?.topLevelKeys, ["task"]);
      assert.deepEqual(error.details?.issueShapes, [{ path: "task.relation", type: "string" }]);
      assert.equal(error.usage?.inputTokens, 200);
      assert.equal(error.usage?.cacheReadTokens, 150);
      assert.equal((error.details?.outputRepair as { attempts: number }).attempts, 2);
      assert.equal(error.model, "memory-model");
      assert.doesNotMatch(JSON.stringify(error.details), /wrong/u);
      return true;
    },
  );
});

test("schema diagnostics disclose only the whitelisted exact-operation invariant", async () => {
  const sdk = { chat: { completions: { create: async () => ({ model: "memory-model",
    choices: [{ message: { content: '{"lifecycle":{"action":"delete"}}' } }] }) } } } as unknown as OpenAI;
  const client = new OpenAICompatibleLlmClient({ apiKey: "test", client: sdk });
  await assert.rejects(client.completeJson({ purpose: "signal_understanding",
    policy: { model: "memory-model", responseMode: "json" }, messages: [{ role: "user", content: "test" }],
    parse: () => { throw { issues: [
      { path: ["task", "decisions"], code: "custom", message: "private message",
        params: { invariant: "exact_operation_exclusive", operation: "lifecycle", secret: "private params" } },
      { path: ["events"], code: "custom", params: { invariant: "private invariant", operation: "candidateDecision" } },
      { path: ["review"], code: "custom", params: { invariant: "exact_operation_exclusive", operation: "private operation" } },
    ] }; },
  }), (error: unknown) => {
    assert.ok(error instanceof LlmSchemaError);
    assert.deepEqual(error.details?.issues, [
      { path: "task.decisions", code: "custom", invariant: "exact_operation_exclusive", operation: "lifecycle" },
      { path: "events", code: "custom" }, { path: "review", code: "custom" },
    ]);
    assert.doesNotMatch(JSON.stringify(error.details), /private/u);
    return true;
  });
});
