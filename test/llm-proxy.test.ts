import assert from "node:assert/strict";
import { createServer, type IncomingMessage, type Server } from "node:http";
import { connect } from "node:net";
import { createServer as createHttpsServer } from "node:https";
import { readFile } from "node:fs/promises";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import type { Duplex } from "node:stream";
import test from "node:test";

import { OpenAICompatibleLlmClient } from "../src/llm/LLMClient.js";

async function listen(server: Server): Promise<number> {
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  assert.ok(address && typeof address !== "string");
  return address.port;
}

test("configured proxy carries SDK requests in Node and Bun without target DNS or direct access", async () => {
  let proxyRequests = 0;
  let completions = 0;
  const prompt = "请记录开发工作的计划、约束与进展。".repeat(2_000);
  const sockets = new Set<Duplex>();
  const respond = (request: IncomingMessage, response: import("node:http").ServerResponse) => {
    let body = "";
    request.setEncoding("utf8");
    request.on("data", (chunk: string) => { body += chunk; });
    request.on("end", () => {
      assert.equal(JSON.parse(body).messages[0].content, prompt);
      completions += 1;
      response.setHeader("Content-Type", "application/json");
      response.end(JSON.stringify({
        id: "proxy-test",
        model: "memory-model",
        choices: [{ message: { content: '{"ok":true}' }, finish_reason: "stop" }],
        usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
      }));
    });
  };
  const upstream = createServer(respond);
  const upstreamPort = await listen(upstream);
  const proxy = createServer((request, response) => {
    proxyRequests += 1;
    assert.match(request.url ?? "", /^http:\/\/memory-proxy-test\.invalid/u);
    respond(request, response);
  });
  proxy.on("connect", (_request, socket, head) => {
    proxyRequests += 1;
    const tunnel = connect(upstreamPort, "127.0.0.1", () => {
      socket.write("HTTP/1.1 200 Connection Established\r\n\r\n");
      if (head.length > 0) tunnel.write(head);
      socket.pipe(tunnel);
      tunnel.pipe(socket);
    });
    sockets.add(socket);
    sockets.add(tunnel);
    socket.on("error", () => tunnel.destroy());
    tunnel.on("error", () => socket.destroy());
  });
  const proxyPort = await listen(proxy);
  try {
    const client = new OpenAICompatibleLlmClient({
      apiKey: "local-test-key",
      baseURL: "http://memory-proxy-test.invalid/v1",
      proxy: `http://127.0.0.1:${proxyPort}`,
      maxRetries: 0,
      timeoutMs: 2_000,
    });
    for (let attempt = 0; attempt < 2; attempt += 1) {
      const result = await client.completeJson({
        purpose: "signal_understanding",
        policy: { model: "memory-model", responseMode: "json" },
        messages: [{ role: "user", content: prompt }],
        parse: (value) => value,
      });
      assert.deepEqual(result.value, { ok: true });
    }
    assert.equal(completions, 2);
    assert.ok(proxyRequests >= 2, "every request must reach the configured proxy");
  } finally {
    for (const socket of sockets) socket.destroy();
    proxy.closeAllConnections();
    upstream.closeAllConnections();
    await Promise.all([proxy, upstream].map((server) => new Promise<void>((resolve) => server.close(() => resolve()))));
  }
});

test("connection host changes only proxy destination and retains API Host, SNI and certificate validation", async () => {
  const certPath = fileURLToPath(new URL("fixtures/memory-api-cert.pem", import.meta.url));
  const keyPath = fileURLToPath(new URL("fixtures/memory-api-key.pem", import.meta.url));
  const childPath = fileURLToPath(new URL("fixtures/llm-connection-route.ts", import.meta.url));
  const sockets = new Set<Duplex>();
  const destinations: string[] = [];
  let completions = 0;
  const upstream = createHttpsServer({ cert: await readFile(certPath), key: await readFile(keyPath) }, (request, response) => {
    assert.equal(request.headers.host, "memory-api.invalid");
    // Bun's HTTPS server shim does not expose TLSSocket.servername; the
    // wrong-authority case below still verifies TLS identity in both runtimes.
    if (process.versions.bun === undefined) {
      assert.equal((request.socket as import("node:tls").TLSSocket & {servername: string}).servername, "memory-api.invalid");
    }
    assert.equal(request.url, "/chat/completions");
    let body = "";
    request.setEncoding("utf8");
    request.on("data", chunk => { body += chunk; });
    request.on("end", () => {
      assert.equal(JSON.parse(body).messages[0].content, "完整中文证据".repeat(5_000));
      completions++;
      response.setHeader("content-type", "application/json");
      response.end(JSON.stringify({id: "fixture", model: "local-model", choices: [{message: {content: '{"ok":true}'}, finish_reason: "stop"}]}));
    });
  });
  const upstreamPort = await listen(upstream);
  const proxy = createServer();
  proxy.on("connect", (request, socket, head) => {
    destinations.push(request.url!);
    const tunnel = connect(upstreamPort, "127.0.0.1", () => {
      socket.write("HTTP/1.1 200 Connection Established\r\n\r\n");
      if (head.length) tunnel.write(head);
      socket.pipe(tunnel); tunnel.pipe(socket);
    });
    sockets.add(socket); sockets.add(tunnel);
    socket.on("error", () => tunnel.destroy());
    tunnel.on("error", () => socket.destroy());
  });
  const port = await listen(proxy);
  try {
    for (const [endpoint, expected] of [["memory-api.invalid", "success"], ["wrong-api.invalid", "certificate-error"]]) {
      const args = process.versions.bun ? ["run", childPath] : ["--import", "tsx", childPath];
      const child = spawn(process.execPath, [...args, `http://127.0.0.1:${port}`, `https://${endpoint}`, expected!], {
        env: {...process.env, NODE_EXTRA_CA_CERTS: certPath}, windowsHide: true,
      });
      let output = "";
      child.stdout.on("data", chunk => { output += chunk; });
      child.stderr.on("data", chunk => { output += chunk; });
      const code = await new Promise((resolve, reject) => { child.on("error", reject); child.on("close", resolve); });
      assert.equal(code, 0, output);
    }
    assert.equal(completions, 2, "wrong endpoint certificate must be rejected before sending credentials or prompt");
    assert.ok(destinations.length >= 2);
    assert.ok(destinations.every(destination => destination === "memory-route.invalid:443"));
  } finally {
    for (const socket of sockets) socket.destroy();
    proxy.closeAllConnections(); upstream.closeAllConnections();
    await Promise.all([proxy, upstream].map(server => new Promise<void>(resolve => server.close(() => resolve()))));
  }
});
