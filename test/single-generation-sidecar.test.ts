import assert from "node:assert/strict";
import test from "node:test";

import {
  captureAndExpose,
  MEMORY_SIDECAR_TOOL_NAME,
  prepareModelRequest,
  SidecarProtocolError,
  splitSidecarCompletion,
  type ChatCompletion,
  type MemoryProposal,
} from "../demo/single-generation-sidecar/protocol.js";
import { startMockSidecarGateway } from "../demo/single-generation-sidecar/mock-openai-gateway.js";
import { inspectStablePrefix } from "../demo/single-generation-sidecar/real-openai-gateway.js";

function sidecarCompletion(overrides: {
  argumentsJson?: string;
  content?: string | null;
  finishReason?: string | null;
  additionalCalls?: ChatCompletion["choices"][number]["message"]["tool_calls"];
} = {}): ChatCompletion {
  return {
    id: "completion-1",
    model: "demo-model",
    choices: [{
      index: 0,
      finish_reason: overrides.finishReason ?? "tool_calls",
      message: {
        role: "assistant",
        content: overrides.content ?? null,
        tool_calls: [{
          id: "sidecar-1",
          type: "function",
          function: {
            name: MEMORY_SIDECAR_TOOL_NAME,
            arguments: overrides.argumentsJson ?? JSON.stringify({
              answer: "我会记住这项偏好。",
              proposal: { kind: "preference", text: "每周五收到项目进度摘要" },
            }),
          },
        }, ...(overrides.additionalCalls ?? [])],
      },
    }],
    usage: { prompt_tokens: 42, completion_tokens: 25, total_tokens: 67 },
  };
}

test("request injection preserves host tools and does not mutate the host request", () => {
  const hostRequest = {
    model: "demo-model",
    tools: [{ type: "function", function: { name: "search_docs" } }],
    tool_choice: "auto",
  };
  const prepared = prepareModelRequest(hostRequest);

  assert.equal(prepared.sidecarEnabled, true);
  assert.equal(hostRequest.tools.length, 1);
  assert.deepEqual(prepared.request.tools?.map((tool) => tool.function?.name), [
    "search_docs",
    MEMORY_SIDECAR_TOOL_NAME,
  ]);
});

test("a pinned host tool choice disables sidecar injection", () => {
  const hostRequest = { model: "demo-model", tool_choice: { type: "function", function: { name: "search_docs" } } };
  const prepared = prepareModelRequest(hostRequest);

  assert.equal(prepared.sidecarEnabled, false);
  assert.equal(prepared.request, hostRequest);
});

test("reserved tool name conflicts are rejected", () => {
  assert.throws(() => prepareModelRequest({
    tools: [{ type: "function", function: { name: MEMORY_SIDECAR_TOOL_NAME } }],
  }), SidecarProtocolError);
});

test("real gateway distinguishes a stable request prefix from a changing suffix", () => {
  const marker = "\n\nCurrent preference: ";
  const makeRequest = (suffix: string) => ({
    model: "deepseek-v4-flash",
    temperature: 0,
    tools: [{ type: "function", function: { name: MEMORY_SIDECAR_TOOL_NAME } }],
    messages: [
      { role: "system", content: "stable system frame" },
      { role: "user", content: `stable context${marker}${suffix}` },
    ],
  });
  const first = inspectStablePrefix(makeRequest("weekly summary"), marker);
  const second = inspectStablePrefix(makeRequest("conclusion before evidence"), marker);

  assert.ok(first);
  assert.ok(second);
  assert.equal(first.stablePrefixHash, second.stablePrefixHash);
  assert.notEqual(first.dynamicSuffixHash, second.dynamicSuffixHash);
  assert.equal(inspectStablePrefix(makeRequest("missing marker"), "absent"), undefined);
});

test("sidecar call becomes a normal assistant answer and stages one private proposal", async () => {
  const proposals: MemoryProposal[] = [];
  const completion = sidecarCompletion();
  const visible = await captureAndExpose(completion, (proposal) => { proposals.push(proposal); });

  assert.equal(visible.choices[0]?.message.content, "我会记住这项偏好。");
  assert.equal(visible.choices[0]?.finish_reason, "stop");
  assert.equal(visible.choices[0]?.message.tool_calls, undefined);
  assert.deepEqual(visible.usage, completion.usage);
  assert.deepEqual(proposals, [{ kind: "preference", text: "每周五收到项目进度摘要" }]);
  assert.equal(JSON.stringify(visible).includes(MEMORY_SIDECAR_TOOL_NAME), false);
});

test("ordinary assistant output and ordinary host tool calls pass through", () => {
  const ordinary: ChatCompletion = {
    id: "ordinary",
    model: "demo-model",
    choices: [{ index: 0, finish_reason: "stop", message: { role: "assistant", content: "普通回答" } }],
  };
  const hostTool: ChatCompletion = {
    id: "host-tool",
    model: "demo-model",
    choices: [{
      index: 0,
      finish_reason: "tool_calls",
      message: {
        role: "assistant",
        content: null,
        tool_calls: [{ id: "search-1", type: "function", function: { name: "search_docs", arguments: "{}" } }],
      },
    }],
  };

  assert.equal(splitSidecarCompletion(ordinary).completion, ordinary);
  assert.equal(splitSidecarCompletion(hostTool).completion, hostTool);
});

const invalidSidecars: Array<[string, ChatCompletion]> = [
  ["malformed JSON", sidecarCompletion({ argumentsJson: "{" })],
  ["mixed host tool call", sidecarCompletion({ additionalCalls: [
    { id: "search-1", type: "function", function: { name: "search_docs", arguments: "{}" } },
  ] })],
  ["duplicate sidecar calls", sidecarCompletion({ additionalCalls: [{
    id: "sidecar-2", type: "function", function: { name: MEMORY_SIDECAR_TOOL_NAME, arguments: "{}" },
  }] })],
  ["visible text", sidecarCompletion({ content: "可能提前泄露的文本" })],
  ["wrong finish reason", sidecarCompletion({ finishReason: "stop" })],
  ["extra payload field", sidecarCompletion({ argumentsJson: JSON.stringify({
    answer: "回答", proposal: { kind: "fact", text: "事实" }, debug: "不得透出",
  }) })],
  ["empty answer", sidecarCompletion({ argumentsJson: JSON.stringify({
    answer: " ", proposal: { kind: "fact", text: "事实" },
  }) })],
];

for (const [label, completion] of invalidSidecars) {
  test(`invalid sidecar is rejected before staging: ${label}`, async () => {
    let staged = 0;
    assert.throws(() => splitSidecarCompletion(completion), SidecarProtocolError);
    await assert.rejects(captureAndExpose(completion, () => { staged += 1; }), SidecarProtocolError);
    assert.equal(staged, 0);
  });
}

test("answer is not released if private staging fails", async () => {
  await assert.rejects(
    captureAndExpose(sidecarCompletion(), () => { throw new Error("staging unavailable"); }),
    /staging unavailable/u,
  );
});

test("local OpenAI-compatible gateway returns only the answer over SSE", async () => {
  const gateway = await startMockSidecarGateway({
    answer: "OpenCode sees this answer.",
    proposal: { kind: "fact", text: "Private sidecar proposal." },
  });
  try {
    const response = await fetch(`${gateway.baseURL}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ model: "sidecar-demo/fixture", stream: true, messages: [], tools: [] }),
    });
    const stream = await response.text();

    assert.equal(response.status, 200);
    assert.match(response.headers.get("content-type") ?? "", /text\/event-stream/u);
    assert.match(stream, /OpenCode sees this answer\./u);
    assert.doesNotMatch(stream, /__mem_module_sidecar_v1|Private sidecar proposal\./u);
    assert.match(stream, /"finish_reason":"stop"/u);
    assert.match(stream, /"usage":\{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0\}/u);
    assert.equal(gateway.stats.hostRequests, 1);
    assert.equal(gateway.stats.sidecarToolInjected, true);
    assert.deepEqual(gateway.stats.stagedProposals, [{ kind: "fact", text: "Private sidecar proposal." }]);
  } finally {
    await gateway.close();
  }
});
