import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { loadConfig } from "../ConfigLoader.js";
import type { Application, MemoryDocument } from "../core/types.js";
import { MemoryInspector, type InspectionView } from "../inspect/MemoryInspector.js";
import { archiveViews, readMemoryArchive, type ArchiveAccess, type ArchiveQuery, type ArchiveView } from "../inspect/MemoryArchiveReader.js";
import { JsonFileStore } from "../storage/JsonFileStore.js";
import { ProtocolLibrary } from "../protocol/protocol-library.js";

const config = loadConfig();
const root = path.resolve(process.env.MEM_MODULE_WEB_ROOT ?? config.memoryRoot);
const port = parsePort(process.env.MEM_MODULE_WEB_PORT ?? process.argv[2] ?? "4310");
const host = process.env.MEM_MODULE_WEB_HOST ?? "127.0.0.1";
const store = new JsonFileStore(root);
const inspector = new MemoryInspector();
const staticRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../web");
const protocolLibrary = new ProtocolLibrary({ protocolsRoot: path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../../protocols") });
const indexHtml = await readFile(path.join(staticRoot, "index.html"), "utf8");

const server = createServer(async (request, response) => {
  try {
    await route(request, response);
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unexpected web server error";
    sendJson(response, 500, { error: message });
  }
});

server.listen(port, host, () => {
  process.stdout.write(`mem-module read-only viewer: http://${host}:${port}\n`);
  process.stdout.write(`memory root: ${root}\n`);
});

async function route(request: IncomingMessage, response: ServerResponse): Promise<void> {
  const requestUrl = new URL(request.url ?? "/", `http://${request.headers.host ?? `${host}:${port}`}`);
  if (!new Set(["GET", "HEAD", "POST", "DELETE"]).has(request.method ?? "")) {
    sendJson(response, 405, { error: "unsupported method" });
    return;
  }
  if (requestUrl.pathname === "/" || requestUrl.pathname === "/index.html") {
    response.writeHead(200, { "content-type": "text/html; charset=utf-8", "cache-control": "no-store" });
    if (request.method === "HEAD") {
      response.end();
      return;
    }
    response.end(indexHtml);
    return;
  }
  if (requestUrl.pathname === "/api/entities") {
    sendJson(response, 200, await listEntities());
    return;
  }
  const protocolMatch = /^\/api\/protocols(?:\/([^/]+)(?:\/documents(?:\/([^/]+))?)?)?$/u.exec(requestUrl.pathname);
  if (protocolMatch) {
    await routeProtocol(request, response, protocolMatch[1], protocolMatch[2], requestUrl.pathname.endsWith("/documents"));
    return;
  }
  const entityMatch = /^\/api\/entities\/([^/]+)(?:\/(.*))?$/u.exec(requestUrl.pathname);
  if (entityMatch === null) {
    sendJson(response, 404, { error: "not found" });
    return;
  }
  const entitySegment = entityMatch[1];
  if (entitySegment === undefined) {
    sendJson(response, 404, { error: "not found" });
    return;
  }
  const entityId = decodeSegment(entitySegment);
  const suffix = entityMatch[2] ?? "";
  const document = await store.loadIndex(entityId);
  if (suffix === "") {
    sendJson(response, 200, await entityOverview(document, requestUrl.searchParams));
    return;
  }
  const sourceMatch = /^source\/([^/]+)$/u.exec(suffix);
  if (sourceMatch !== null) {
    const sourceSegment = sourceMatch[1];
    if (sourceSegment === undefined) {
      sendJson(response, 404, { error: "not found" });
      return;
    }
    const sourceId = decodeSegment(sourceSegment);
    const units = await store.loadEvidence(entityId, [sourceId]);
    sendJson(response, 200, {
      readOnly: true,
      entityId,
      sourceId,
      found: units.length > 0,
      units: units.map((unit) => ({
        id: unit.id,
        level: unit.level,
        content: unit.content,
        createdAt: unit.createdAt,
        sessionId: unit.sessionId,
        turnId: unit.turnId,
        sourceIds: unit.sourceIds,
        metadata: unit.metadata,
      })),
    });
    return;
  }
  const viewMatch = /^view\/([^/]+)$/u.exec(suffix);
  if (viewMatch !== null) {
    const view = viewMatch[1];
    if (archiveViews.includes(view as ArchiveView)) {
      sendJson(response, 200, await archiveView(document, view as ArchiveView, requestUrl.searchParams));
      return;
    }
    if (legacyViews.includes(view as InspectionView)) {
      const space = optionalParam(requestUrl.searchParams, "space");
      sendJson(response, 200, {
        readOnly: true,
        entityId,
        view,
        data: inspector.inspect(document, view as InspectionView, space),
      });
      return;
    }
  }
  sendJson(response, 404, { error: "unknown entity resource" });
}

async function routeProtocol(
  request: IncomingMessage,
  response: ServerResponse,
  encodedProtocolId?: string,
  encodedDocumentName?: string,
  documentCollection = false,
): Promise<void> {
  if (!encodedProtocolId) {
    if (request.method !== "GET" && request.method !== "HEAD") { sendJson(response, 405, { error: "method not allowed" }); return; }
    const protocols = protocolLibrary.list() as Array<Record<string, unknown>>;
    const entities = await listEntities();
    const usage: Array<Record<string, unknown>> = [];
    for (const entity of entities.entities) {
      if (entity.status !== "available") continue;
      try {
        const document = await store.loadIndex(entity.entityId);
        for (const space of document.narrativeSpaces) {
          if (protocols.some((protocol) => protocol.id === space.protocolId)) {
            usage.push({ entityId: document.entityId, spaceId: space.id, protocolId: space.protocolId,
              protocolVersion: space.protocolVersion, status: space.status, isDefault: document.defaultNarrativeSpaceId === space.id });
          }
        }
      } catch { /* An unavailable entity is omitted from the protocol usage view. */ }
    }
    sendJson(response, 200, { protocols, usage });
    return;
  }
  const protocolId = decodeSegment(encodedProtocolId);
  if (documentCollection && encodedDocumentName === undefined && request.method === "POST") {
    if (!isLoopback(request.socket.remoteAddress) || !sameOrigin(request)) { sendJson(response, 403, { error: "协议资料只能由本机同源页面管理" }); return; }
    let body: Record<string, unknown>;
    try { body = await readJsonBody(request, 9 * 1024 * 1024); }
    catch (error) { sendJson(response, 400, { error: error instanceof Error ? error.message : "请求无效" }); return; }
    if (typeof body.fileName !== "string" || typeof body.content !== "string" ||
      (body.replace !== undefined && typeof body.replace !== "boolean")) {
      sendJson(response, 400, { error: "需要提供 fileName、content 和可选的 replace" });
      return;
    }
    try { sendJson(response, 201, protocolLibrary.upload(protocolId, body.fileName, body.content, body.replace === true)); }
    catch (error) { sendJson(response, 400, { error: error instanceof Error ? error.message : "上传失败" }); }
    return;
  }
  if (encodedDocumentName === undefined) {
    if (request.method !== "GET" && request.method !== "HEAD") { sendJson(response, 405, { error: "method not allowed" }); return; }
    sendJson(response, 200, protocolLibrary.detail(protocolId));
    return;
  }
  const documentName = decodeSegment(encodedDocumentName);
  if (encodedDocumentName.length > 0) {
    if (request.method !== "GET" && request.method !== "HEAD") { sendJson(response, 405, { error: "method not allowed" }); return; }
    sendJson(response, 200, protocolLibrary.document(protocolId, documentName));
    return;
  }
  if (request.method === "DELETE") {
    if (!isLoopback(request.socket.remoteAddress) || !sameOrigin(request)) { sendJson(response, 403, { error: "协议资料只能由本机同源页面管理" }); return; }
    try { sendJson(response, 200, protocolLibrary.delete(protocolId, documentName)); }
    catch (error) { sendJson(response, 400, { error: error instanceof Error ? error.message : "移除失败" }); }
    return;
  }
  sendJson(response, 405, { error: "method not allowed" });
}

function isLoopback(address: string | undefined): boolean {
  return address === "127.0.0.1" || address === "::1" || address === "::ffff:127.0.0.1";
}

function sameOrigin(request: IncomingMessage): boolean {
  const origin = request.headers.origin;
  const hostHeader = request.headers.host;
  if (origin === undefined || hostHeader === undefined) return false;
  try { return new URL(origin).host === hostHeader; } catch { return false; }
}

async function readJsonBody(request: IncomingMessage, maximumBytes: number): Promise<Record<string, unknown>> {
  if (!request.headers["content-type"]?.toLowerCase().startsWith("application/json")) throw new Error("请求必须使用 application/json");
  const chunks: Buffer[] = [];
  let length = 0;
  for await (const chunk of request) {
    const bytes = Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk);
    length += bytes.length;
    if (length > maximumBytes) throw new Error("请求内容过大");
    chunks.push(bytes);
  }
  const value: unknown = JSON.parse(Buffer.concat(chunks).toString("utf8"));
  if (typeof value !== "object" || value === null || Array.isArray(value)) throw new Error("请求内容必须是 JSON 对象");
  return value as Record<string, unknown>;
}

async function listEntities(): Promise<{ readOnly: true; entities: EntitySummary[] }> {
  const names = (await readdir(root, { withFileTypes: true }))
    .filter((entry) => entry.isFile() && /^[a-f0-9]{64}\.json$/u.test(entry.name))
    .map((entry) => entry.name)
    .sort();
  const entities: EntitySummary[] = [];
  for (const name of names) {
    try {
      const manifest = JSON.parse(await readFile(path.join(root, name), "utf8")) as Record<string, unknown>;
      const entityId = typeof manifest.entityId === "string" ? manifest.entityId : name.slice(0, -5);
      const document = await store.loadIndex(entityId);
      entities.push(summary(document));
    } catch (error) {
      entities.push({
        entityId: name.slice(0, -5),
        status: "unavailable",
        error: error instanceof Error ? error.message : "unable to read entity",
      });
    }
  }
  return { readOnly: true, entities };
}

async function entityOverview(document: MemoryDocument, search: URLSearchParams): Promise<Record<string, unknown>> {
  const space = optionalParam(search, "space") ?? document.defaultNarrativeSpaceId;
  return {
    readOnly: true,
    entityId: document.entityId,
    schemaVersion: document.schemaVersion,
    defaultNarrativeSpaceId: document.defaultNarrativeSpaceId,
    spaces: inspector.inspect(document, "spaces"),
    selectedSpace: space,
    tasks: inspector.inspect(document, "tasks", space),
    stories: inspector.inspect(document, "stories", space),
    roles: inspector.inspect(document, "roles", space),
    timeline: inspector.inspect(document, "timeline", space),
    operations: inspector.inspect(document, "operations", space),
  };
}

async function archiveView(document: MemoryDocument, view: ArchiveView, search: URLSearchParams): Promise<Record<string, unknown>> {
  const access: ArchiveAccess = {
    entityId: document.entityId,
    spaceId: optionalParam(search, "space") ?? document.defaultNarrativeSpaceId,
    application: parseApplication(optionalParam(search, "application")),
    sessionId: optionalParam(search, "session") ?? "web-viewer",
    now: Date.now(),
  };
  const query: ArchiveQuery = { view };
  for (const key of ["taskId", "objectKind", "objectId", "sourceId", "requestId", "turnId", "query", "status", "cursor", "beforeEventId", "beforeTaskId"]) {
    const value = optionalParam(search, key);
    if (value !== undefined) Object.assign(query, { [key]: value });
  }
  const limit = optionalParam(search, "limit");
  if (limit !== undefined) query.limit = parseLimit(limit);
  const result = await readMemoryArchive(document, query, access,
    async (sourceId) => store.loadEvidence(document.entityId, [sourceId]));
  return { readOnly: true, entityId: document.entityId, view, ...result as Record<string, unknown> };
}

function summary(document: MemoryDocument): EntitySummary {
  const activeSpace = document.narrativeSpaces.find((space) => space.id === document.defaultNarrativeSpaceId);
  const activityTimestamps = collectActivityTimestamps(document);
  return {
    entityId: document.entityId,
    status: "available",
    schemaVersion: document.schemaVersion,
    defaultNarrativeSpaceId: document.defaultNarrativeSpaceId,
    spaces: document.narrativeSpaces.length,
    tasks: activeSpace?.state.tasks.length ?? 0,
    events: activeSpace?.state.events.length ?? 0,
    memories: document.units.filter((unit) => unit.level !== "raw").length,
    sessions: document.sessions.length,
    activityTimestamps,
    activityEndAt: activityTimestamps.at(-1),
  };
}

/**
 * Timestamps used by the read-only entity picker. This intentionally records
 * dates where durable records were created, updated, reported, or observed;
 * it does not infer activity from an entity id or file mtime. The browser
 * maps these to local calendar days so date inputs use the user's timezone.
 */
function collectActivityTimestamps(document: MemoryDocument): number[] {
  const timestamps: number[] = [];
  const add = (value: unknown): void => {
    if (typeof value === "number" && Number.isFinite(value) && !Number.isNaN(new Date(value).getTime())) timestamps.push(value);
  };
  const addRecord = (record: Record<string, unknown> | undefined, keys: readonly string[]): void => {
    if (!record) return;
    for (const key of keys) add(record[key]);
  };
  for (const unit of document.units) addRecord(unit as unknown as Record<string, unknown>, ["createdAt", "updatedAt"]);
  for (const session of document.sessions) {
    for (const turn of session.turns) addRecord(turn as unknown as Record<string, unknown>, ["createdAt", "finishedAt"]);
    for (const preparation of session.preparations ?? []) {
      addRecord(preparation as unknown as Record<string, unknown>, ["hostCompletedAt"]);
      addRecord(preparation.notification, ["timestamp"]);
    }
  }
  for (const space of document.narrativeSpaces) {
    const state = space.state;
    for (const item of state.items) addRecord(item as unknown as Record<string, unknown>, ["createdAt", "updatedAt", "revokedAt"]);
    for (const task of state.tasks) addRecord(task as unknown as Record<string, unknown>, ["updatedAt"]);
    for (const segment of state.segments) addRecord(segment as unknown as Record<string, unknown>, ["createdAt", "updatedAt", "frozenAt"]);
    for (const checkpoint of state.checkpoints) addRecord(checkpoint as unknown as Record<string, unknown>, ["createdAt", "updatedAt"]);
    for (const event of state.events) {
      addRecord(event as unknown as Record<string, unknown>, ["reportedAt", "publishedAt"]);
      addRecord(event.occurredAt as unknown as Record<string, unknown>, ["start", "end"]);
    }
    for (const transition of state.transitions) addRecord(transition as unknown as Record<string, unknown>, ["createdAt"]);
    for (const assessment of state.assessments) addRecord(assessment as unknown as Record<string, unknown>, ["createdAt", "resolvedAt"]);
    for (const probe of state.probes) addRecord(probe as unknown as Record<string, unknown>, ["createdAt", "resolvedAt"]);
    for (const choice of state.choices) addRecord(choice as unknown as Record<string, unknown>, ["createdAt"]);
    for (const relation of state.taskRelations) addRecord(relation as unknown as Record<string, unknown>, ["createdAt", "updatedAt"]);
    for (const decision of state.candidateDecisions ?? []) addRecord(decision as unknown as Record<string, unknown>, ["createdAt"]);
    addRecord(state as unknown as Record<string, unknown>, ["updatedAt"]);
  }
  for (const source of document.rawSources) {
    addRecord(source.origin as unknown as Record<string, unknown>, ["timestamp"]);
    for (const integration of source.integrations) {
      addRecord(integration as unknown as Record<string, unknown>, ["updatedAt"]);
      for (const attempt of integration.attempts ?? []) addRecord(attempt as unknown as Record<string, unknown>, ["startedAt", "updatedAt"]);
    }
  }
  for (const audit of document.audits ?? []) addRecord(audit as unknown as Record<string, unknown>, ["timestamp"]);
  return [...new Set(timestamps)].sort((left, right) => left - right);
}

type EntitySummary = {
  entityId: string;
  status: "available" | "unavailable";
  schemaVersion?: number;
  defaultNarrativeSpaceId?: string;
  spaces?: number;
  tasks?: number;
  events?: number;
  memories?: number;
  sessions?: number;
  activityTimestamps?: number[];
  activityEndAt?: number;
  error?: string;
};

const legacyViews: readonly InspectionView[] = [
  "tasks", "stories", "timeline", "roles", "derived", "frames", "provenance", "usage", "segments",
  "checkpoints", "assessments", "probes", "choices", "transitions", "invocations", "operations", "spaces",
];

function optionalParam(params: URLSearchParams, key: string): string | undefined {
  const value = params.get(key)?.trim();
  return value === undefined || value.length === 0 ? undefined : value;
}

function parseApplication(value: string | undefined): Application {
  return value === "work" || value === "life" || value === "custom" ? value : "coding";
}

function parseLimit(value: string): number {
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 25) throw new Error("limit must be 1..25");
  return parsed;
}

function parsePort(value: string): number {
  const parsed = Number(value);
  if (!Number.isInteger(parsed) || parsed < 1 || parsed > 65535) throw new Error("port must be 1..65535");
  return parsed;
}

function decodeSegment(value: string): string {
  const decoded = decodeURIComponent(value);
  if (decoded.includes("/") || decoded.includes("\\") || decoded.includes("..")) throw new Error("invalid path segment");
  return decoded;
}

function sendJson(response: ServerResponse, status: number, value: unknown): void {
  const body = `${JSON.stringify(value)}\n`;
  response.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "content-length": Buffer.byteLength(body),
  });
  response.end(body);
}
