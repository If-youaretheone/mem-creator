import assert from "node:assert/strict";
import { OpenAICompatibleLlmClient } from "../../src/llm/LLMClient.js";

const [proxy, endpoint, expected] = process.argv.slice(2);
const client = new OpenAICompatibleLlmClient({
  apiKey: "local-fixture-key", baseURL: endpoint!, proxy: proxy!,
  connectionHost: "memory-route.invalid", timeoutMs: 5_000, maxRetries: 0,
});
const request = {
  purpose: "signal_understanding" as const,
  policy: { model: "local-model", responseMode: "json" as const },
  messages: [{ role: "user" as const, content: "完整中文证据".repeat(5_000) }],
  parse: (value: unknown) => value,
};
if (expected === "certificate-error") {
  await assert.rejects(client.completeJson(request), /certificate|altname|hostname|CERT|TLS/iu);
} else {
  for (let attempt = 0; attempt < 2; attempt++) {
    assert.deepEqual((await client.completeJson(request)).value, { ok: true });
  }
}
