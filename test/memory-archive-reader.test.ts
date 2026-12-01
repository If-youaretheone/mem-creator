import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, writeFile, symlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { promisify } from "node:util";
import { pathToFileURL } from "node:url";
import test from "node:test";

import { createMemoryInspectTool } from "../src/adapters/opencode/memory-inspect-tool.js";
import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { eventDependency } from "../src/core/decision-events.js";
import { createNarrativeSpace } from "../src/core/narrative-spaces.js";
import type { MemoryDocument, NarrativeEvent, NarrativeItem, TaskState, ConsolidationResult } from "../src/core/types.js";
import { readMemoryArchive, type ArchiveAccess, type ArchiveQuery } from "../src/inspect/MemoryArchiveReader.js";
import { MemoryInspector } from "../src/inspect/MemoryInspector.js";
import { readMemoryStateSummary } from "../src/inspect/MemoryStateSummary.js";
import { taskInspectionView } from "../src/inspect/task-view.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeUnit } from "./helpers.js";

function task(id: string, overrides: Partial<TaskState> = {}): TaskState {
  return { id, application: "coding", title: id, summary: id, status: "active", narrativeRole: "mainline",
    epochId: `epoch-${id}`, sourceIds: [], updatedAt: 1, visibility: "application", ...overrides };
}
function item(id: string, overrides: Partial<NarrativeItem> = {}): NarrativeItem {
  return { id, revision: 1, statement: id, status: "published", facet: "long_term_preference", authority: "explicit",
    confidence: 1, scope: "entity", supportingTaskIds: [], exclusions: [], evidenceStatus: "aligned",
    createdAt: 1, updatedAt: 1, sourceIds: [`source-${id}`], ...overrides };
}
function fixture(spaceId = "plain") {
  const document = createEmptyMemoryDocument("user-1", 1);
  if (spaceId !== "plain") document.narrativeSpaces.push(createNarrativeSpace("user-1", {
    id: spaceId, protocolId: spaceId, protocolVersion: "1", now: 1,
  }));
  const state = document.narrativeSpaces.find((space) => space.id === spaceId)!.state;
  state.tasks.push(task("A", { sourceIds: ["raw-A"] }), task("B"),
    task("private", { visibility: "session", ownerSessionId: "other-session" }), task("life", { application: "life" }));
  state.items.push(item("published", { sourceIds: ["raw-A"], supportingTaskIds: ["A"], statement: "necessary ".repeat(300) }),
    item("candidate", { status: "candidate", authority: "inferred" }), item("revoked", { status: "revoked", revokedAt: 2 }),
    item("stale", { status: "stale" }), item("expired", { facet: "stage_state", expiresAt: 5 }),
    item("task-A", { facet: "task_domain", scope: "task", scopeId: "A", sourceIds: ["raw-A"] }),
    item("task-B", { facet: "task_domain", scope: "task", scopeId: "B" }),
    item("private-item", { facet: "task_domain", scope: "task", scopeId: "private" }),
    item("life-item", { facet: "stage_state", scope: "application", scopeId: "life", expiresAt: 100 }));
  const access: ArchiveAccess = { entityId: "user-1", spaceId, application: "coding", sessionId: "session-1", now: 10 };
  document.units.push(makeUnit({ id: "derived", taskId: "A", scope: "task", scopeId: "A", sourceIds: ["raw-A"], metadata: { narrativeSpaceId: spaceId } }),
    makeUnit({ id: "session-unit", scope: "session", scopeId: "session-1", sessionId: "session-1", metadata: { narrativeSpaceId: spaceId } }),
    makeUnit({ id: "private-unit", scope: "session", scopeId: "other-session", sessionId: "other-session", metadata: { narrativeSpaceId: spaceId } }),
    makeUnit({ id: "raw-A", level: "raw", scope: "session", scopeId: "source-session", sessionId: "source-session", taskId: "A",
      sourceIds: ["observation-A"], content: "x".repeat(1199) + "\u{1F600}" + "z".repeat(1400), metadata: { narrativeSpaceId: spaceId } }));
  const read = (query: ArchiveQuery) => readMemoryArchive(document, query, access, async (sourceId) =>
    document.units.filter((unit) => unit.id === sourceId || unit.level === "raw" && unit.sourceIds.includes(sourceId)));
  return { document, state, access, read };
}

function assertLosslessJson(value: unknown, path = "$", seen = new Set<object>()): void {
  if (value === null || typeof value === "string" || typeof value === "boolean") return;
  if (typeof value === "number") {
    assert.equal(Number.isFinite(value), true, `${path} must be a finite number`);
    return;
  }
  assert.equal(typeof value, "object", `${path} must be a JSON value`);
  assert.notEqual(value, undefined, `${path} must not be undefined`);
  assert.equal(seen.has(value as object), false, `${path} must not contain a cycle`);
  seen.add(value as object);
  if (Array.isArray(value)) {
    value.forEach((entry, index) => assertLosslessJson(entry, `${path}[${index}]`, seen));
  } else {
    const prototype = Object.getPrototypeOf(value);
    assert.ok(prototype === Object.prototype || prototype === null, `${path} must be a plain object`);
    for (const [key, entry] of Object.entries(value as Record<string, unknown>)) {
      assertLosslessJson(entry, `${path}.${key}`, seen);
    }
  }
  seen.delete(value as object);
}

test("archive views return lossless JSON, including optional fields in detailed records", async () => {
  const { read } = fixture();
  const queries: ArchiveQuery[] = [
    { view: "tasks" },
    { view: "task", taskId: "A" },
    { view: "timeline", taskId: "A" },
    { view: "relations", taskId: "A" },
    { view: "memories", taskId: "A", query: "L3" },
    { view: "memory", objectKind: "item", objectId: "task-A", taskId: "A" },
    { view: "sources", objectKind: "item", objectId: "task-A", taskId: "A" },
    { view: "source", objectKind: "item", objectId: "task-A", taskId: "A", sourceId: "raw-A" },
    { view: "operations", taskId: "A" },
  ];
  for (const query of queries) assertLosslessJson(await read(query), query.view);
});

test("state summary uses exact selection, reports partial pages and failure points without modifying data", async () => {
  const { document, state, access } = fixture();
  state.tasks[0]!.title = "账单 CSV 导出验收";
  state.items.push(item("held", { scope: "task", scopeId: "A", facet: "task_domain", status: "candidate",
    adoptionHold: { reason: "尚未决定", sourceIds: ["raw-A"] } }));
  document.audits = [{ id: "background-error", kind: "llm", sessionId: "session-1", turnId: "earlier",
    taskId: "A", narrativeSpaceId: "plain", segmentId: "segment-A", status: "failed", timestamp: 2,
    purpose: "segment_understanding", errorType: "LlmSchemaError", metadata: { stage: "response_schema", issues: [{ path: "memories.0.content", code: "invalid_type" }] } }];
  const snapshot = JSON.stringify(document);
  assert.equal((await readMemoryStateSummary(document, access, {})).status, "task_required");
  const summary = await readMemoryStateSummary(document, access, { title: "账单 CSV 导出验收", limit: 1 });
  assert.ok("taskRules" in summary);
  if (!("taskRules" in summary)) return;
  assert.equal(summary.taskRules.completeness, "partial");
  assert.equal(summary.taskRules.hasMore, true);
  assert.ok(summary.taskRules.nextCursor);
  const complete = await readMemoryStateSummary(document, access, { taskId: "A" });
  assert.ok("taskRules" in complete);
  if ("taskRules" in complete) assert.equal(complete.taskRules.entries?.find((item) => item.id === "held")?.candidateReason, "user_hold");
  assert.equal(summary.recentFailures.entries[0]!.stage, "response_schema");
  assert.equal(summary.currentSessionTaskId, undefined);
  assert.doesNotMatch(JSON.stringify(summary), /xxxxxxxxxx|other-session|private-item/u);
  assert.equal(JSON.stringify(document), snapshot);
  assert.equal((await readMemoryStateSummary(document, access, { taskId: "private" })).status, "not_found");
  assert.equal((await readMemoryStateSummary(document, access, { title: "账单" })).status, "task_not_found");
  state.tasks.push(task("duplicate", { title: "账单 CSV 导出验收" }));
  assert.equal((await readMemoryStateSummary(document, access, { title: "账单 CSV 导出验收" })).status, "task_selection_ambiguous");
});

test("background inspection reports persisted, detached and legacy results without inventing publication", async () => {
  const { document, state, access } = fixture();
  const committed: ConsolidationResult = { status: "committed", phase: "publication", reason: "saved", timestamp: 3,
    checkpointId: "checkpoint-A", publication: "current", notification: { status: "failed", timestamp: 4 } };
  state.segments.push(...["saved", "lost-claim", "legacy"].map((id) => ({ id, taskId: "A", sessionId: "session-1", epochId: "epoch-A",
    status: "consolidating" as const, branchRole: "mainline" as const, startTurnId: "t", sourceIds: [], createdAt: 1, updatedAt: 2,
    ...(id === "saved" ? { consolidation: committed } : {}) })));
  document.audits!.push({ id: "detached", kind: "consolidation", status: "skipped", sessionId: "session-1", turnId: "t",
    taskId: "A", segmentId: "lost-claim", narrativeSpaceId: "plain", timestamp: 3,
    metadata: { consolidationResult: { status: "discarded", phase: "publication", reason: "segment_changed", timestamp: 3 } } });
  const snapshot = JSON.stringify(document);
  const summary = await readMemoryStateSummary(document, access, { taskId: "A", limit: 2 });
  assert.ok("background" in summary);
  assert.equal(summary.background.completeness, "partial");
  assert.deepEqual(summary.background.entries.map((row) => row.result.status), ["discarded", "unverified"]);
  const detail = taskInspectionView(state.tasks[0]!, state, document, access.now);
  assert.deepEqual(detail.progress.background.map((row) => row.result.status), ["committed", "discarded", "unverified"]);
  assert.equal(detail.progress.background[0]!.result, committed);
  assert.equal(JSON.stringify(document), snapshot);
});

test("bounded Task and timeline reads resolve persisted Raw evidence for current decisions", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-ca-decision-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const { document, state, access } = fixture();
  const first: NarrativeEvent = { id: "decision-first", taskId: "A", kind: "decision", summary: "先东后西",
    eventContractVersion: 2, decisionUse: "current", attribution: { requestId: "r1", entryId: "e1",
      effectKey: "k1", protocolId: "plain", protocolVersion: "1" }, reportedAt: 2, publishedAt: 2,
    timezone: "UTC", anchors: [], sourceIds: ["raw-A"], confidence: 1, status: "active" };
  const final: NarrativeEvent = { ...first, id: "decision-final", summary: "先西后东", supersedesEventId: first.id,
    attribution: { requestId: "r2", entryId: "e2", effectKey: "k2", protocolId: "plain", protocolVersion: "1" },
    reportedAt: 3, publishedAt: 3 };
  state.events.push(first, final);
  state.tasks[0]!.publishedCheckpointId = "checkpoint-final";
  state.checkpoints.push({ id: "checkpoint-final", taskId: "A", segmentId: "segment-A", branchRole: "mainline",
    status: "suspended", summary: "最终先西后东", sourceIds: ["raw-A"], anchors: [], eventIds: [final.id],
    decisionRefs: [{ eventId: final.id }], eventDependencies: [eventDependency(state, final, "current")],
    evidenceStatus: "aligned", createdAt: 3, updatedAt: 3 });
  const store = new JsonFileStore(root);
  await store.save(document.entityId, document);
  const before = await diskSnapshot(root);
  const index = await store.loadIndex(document.entityId);
  assert.equal(index.units.some((unit) => unit.level === "raw"), false);
  const read = (query: ArchiveQuery) => readMemoryArchive(index, query, access,
    (sourceId) => store.loadEvidence(document.entityId, [sourceId]));
  const detail = (await read({ view: "task", taskId: "A" })).task as ReturnType<typeof taskInspectionView>;
  assert.equal(detail.progress.checkpoint?.id, "checkpoint-final");
  assert.equal(detail.progress.latestRecordedEvent?.id, final.id);
  const timeline = await read({ view: "timeline", taskId: "A" });
  assert.deepEqual((timeline.entries as Array<{ id: string; currentDecision: boolean }>).map((entry) =>
    [entry.id, entry.currentDecision]), [[first.id, false], [final.id, true]]);
  assert.equal(timeline.completeness, "complete");
  assert.equal(await diskSnapshot(root), before);
});

test("bounded receipts retain formation changes and permission-checked current targets across cursor pages", async () => {
  const { document, access, read } = fixture();
  const payload = (value: unknown) => { const json = JSON.stringify(value); return { json, hash: createHash("sha256").update(json).digest("hex") }; };
  document.sessions.push({ sessionId: "session-1", narrativeSpaceId: "plain", currentTaskId: "A",
    focus: { currentThreadId: "A", currentRole: "mainline" }, preparations: [1, 2, 3].map((index) => ({
      userMessageId: `message-${index}`, turnId: `turn-${index}`, spaceId: "plain", protocolId: "plain", protocolVersion: "1", inputHash: "input", sourceIds: [],
      operationResult: payload({ operation: "integrate_memory", status: "applied", requestId: `request-${index}`, taskId: "A",
        items: [{ itemId: "task-A", revision: 1, status: "published", scopeId: "A", change: "evidence_only", effectiveState: "effective" },
          { itemId: "private-item", revision: 1, status: "published", scopeId: "private", change: "created" }] }),
    })), turns: [1, 2, 3].map((index) => ({ turnId: `turn-${index}`, userMessageId: `message-${index}`, taskId: "A", narrativeSpaceId: "plain",
      sourceIds: [], frameSnapshot: [], status: "finished", createdAt: index, finishedAt: index })) });
  const snapshot = JSON.stringify(document);
  const first = await read({ view: "operations", taskId: "A", limit: 1 });
  const row = (first.operations as Array<Record<string, any>>)[0]!;
  assert.equal(row.commit.status, "committed");
  assert.equal(row.result.items[0].change, "evidence_only");
  assert.equal(row.result.itemsComplete, false);
  assert.deepEqual(row.currentTargets.map((target: any) => target.itemId), ["task-A"]);
  assert.doesNotMatch(JSON.stringify(first), /private-item|other-session/u);
  const second = await readMemoryArchive(document, { view: "operations", taskId: "A", limit: 1, cursor: first.nextCursor as string }, { ...access, now: 11 });
  assert.equal(second.status, undefined);
  assert.equal((second.operations as Array<Record<string, unknown>>)[0]!.turnId, "turn-2");
  assert.equal((await read({ view: "operations", taskId: "A", objectKind: "item", objectId: "task-A" })).operations instanceof Array, true);
  const summary = await readMemoryStateSummary(document, access, {});
  assert.ok("selectedTask" in summary);
  if ("selectedTask" in summary) assert.equal(summary.currentSessionTaskId, "A");
  assert.equal(JSON.stringify(document), snapshot);
});

for (const protocol of ["plain", "ddp"]) {
  test(`${protocol}: memory catalog separates candidates/history/effective state and hides unrelated Tasks/Raw`, async () => {
    const { document, read } = fixture(protocol);
    const snapshot = JSON.stringify(document);
    const result = await read({ view: "memories", limit: 25 });
    const rows = result.memories as Array<Record<string, unknown>>;
    assert.deepEqual(new Set(rows.map((row) => row.id)), new Set(["published", "candidate", "revoked", "stale", "expired", "session-unit"]));
    assert.equal(rows.find((row) => row.id === "expired")!.effectiveState, "expired");
    assert.equal(rows.find((row) => row.id === "candidate")!.effectiveState, "candidate");
    const published = rows.find((row) => row.id === "published")!;
    assert.equal(published.statementComplete, false);
    assert.equal(published.narrativeLevel, "L1");
    assert.equal((published.statement as string).length, 240);
    assert.deepEqual(published.ref, { entityId: "user-1", narrativeSpaceId: protocol, protocolId: protocol,
      protocolVersion: "1", kind: "item", itemId: "published" });
    const scoped = await read({ view: "memories", taskId: "A" });
    assert.deepEqual(new Set((scoped.memories as Array<{ id: string }>).map((row) => row.id)), new Set(["task-A", "derived"]));
    const l3 = (scoped.memories as Array<{ id: string; narrativeLevel?: string }>).find((row) => row.id === "task-A");
    assert.equal(l3?.narrativeLevel, "L3");
    assert.deepEqual((await read({ view: "memories", taskId: "A", query: "L3" })).memories,
      (scoped.memories as Array<Record<string, unknown>>).filter((row) => row.narrativeLevel === "L3"));
    const candidates = await read({ view: "memories", status: "candidate" });
    assert.deepEqual((candidates.memories as Array<{ id: string }>).map((row) => row.id), ["candidate"]);
    assert.equal(JSON.stringify(document), snapshot);
  });

  test(`${protocol}: exact details preserve long necessary content and do not load originals`, async () => {
    const { document, state, access } = fixture(protocol);
    state.tasks[0]!.summary = "necessary".repeat(1000);
    let reads = 0;
    const read = (query: ArchiveQuery) => readMemoryArchive(document, query, access, async () => { reads += 1; return []; });
    const detail = await read({ view: "memory", objectKind: "item", objectId: "published" });
    assert.deepEqual((detail.memory as NarrativeItem).sourceIds, ["raw-A"]);
    assert.equal((detail.memory as NarrativeItem).statement, state.items[0]!.statement);
    assert.equal(detail.completeness, "complete");
    const taskDetail = await read({ view: "task", taskId: "A" });
    assert.equal((taskDetail.task as ReturnType<typeof taskInspectionView>).initialContext.summary, state.tasks[0]!.summary);
    const sources = await read({ view: "sources", objectKind: "item", objectId: "published" });
    assert.equal((sources.sources as Array<{ contentDisclosed: boolean }>)[0]!.contentDisclosed, false);
    assert.equal(reads, 0);
    assert.equal((await read({ view: "memory" })).status, "object_required");
    assert.equal((await read({ view: "memory", objectKind: "item", objectId: "private-item" })).status, "not_found");
    assert.equal((await read({ view: "memory", objectKind: "item", objectId: "task-B", taskId: "A" })).status, "not_found");
  });

  test(`${protocol}: Task views distinguish initial instructions from later progress without rewriting history`, async () => {
    const { document, state, access } = fixture(protocol);
    document.units.push(makeUnit({ id: "later-raw", level: "raw", sourceIds: ["later-observation"],
      taskId: "A", metadata: { narrativeSpaceId: protocol } }));
    Object.assign(state.tasks[0]!, {
      summary: "建立关系，本轮不读取来源",
      constraints: ["本轮不同步"], nextStep: "等待后续授权",
      publishedCheckpointId: "checkpoint-A",
    });
    const checkpoint = {
      id: "checkpoint-A", taskId: "A", segmentId: "segment-A", branchRole: "mainline" as const,
      status: "suspended" as const, summary: "已按用户授权读取并同步来源", nextStep: "讨论尚未验证的风险",
      sourceIds: ["later-raw"], anchors: [], eventIds: ["event-A"], evidenceStatus: "aligned" as const,
      createdAt: 2, updatedAt: 2,
    };
    state.checkpoints.push(checkpoint, { ...checkpoint, id: "checkpoint-B", taskId: "B", updatedAt: 5 },
      { ...checkpoint, id: "stale-A", status: "stale", updatedAt: 6 });
    const event = {
      id: "event-A", taskId: "A", kind: "progressed" as const, summary: "生产规模仍未验证",
      reportedAt: 3, publishedAt: 3, timezone: "UTC", anchors: [], sourceIds: ["later-raw"], confidence: 1,
      status: "active" as const,
      relationOrigin: { relationId: "relation-A", taskId: "B", eventId: "source-event", direction: "source_to_linked" as const },
    };
    state.events.push(event, { ...event, id: "event-B", taskId: "B", publishedAt: 7 },
      { ...event, id: "stale-event-A", status: "stale", publishedAt: 8 });
    const snapshot = JSON.stringify(document);
    let rawReads = 0;
    const read = (query: ArchiveQuery) => readMemoryArchive(document, query, access, async () => { rawReads += 1; return []; });
    const detail = (await read({ view: "task", taskId: "A" })).task as ReturnType<typeof taskInspectionView>;
    const inspected = (new MemoryInspector().inspect(document, "tasks", protocol) as { tasks: Array<typeof detail> }).tasks.find((entry) => entry.id === "A")!;
    for (const value of [detail, inspected]) {
      assert.equal("summary" in value, false);
      assert.equal("constraints" in value, false);
      assert.equal("nextStep" in value, false);
      assert.equal(value.initialContext.summary, "建立关系，本轮不读取来源");
      assert.deepEqual(value.initialContext.constraints, ["本轮不同步"]);
      assert.equal(value.initialContext.nextStep, "等待后续授权");
      assert.match(value.initialContext.meaning, /Historical.*not current progress/u);
      assert.deepEqual(value.progress.checkpoint, checkpoint);
      assert.equal(value.progress.latestRecordedEvent?.id, event.id);
      assert.deepEqual(value.progress.latestRecordedEvent?.relationOrigin, event.relationOrigin);
      assert.match(value.progress.latestRecordedEvent?.summary ?? "", /Source Task ID: B/u);
    }
    const directory = (await read({ view: "tasks", taskId: "A" })).tasks as Array<Record<string, unknown>>;
    assert.equal("summary" in directory[0]!, false);
    assert.match(JSON.stringify(directory[0]!.initialContext), /Historical task-card preview/u);
    assert.equal(rawReads, 0);
    assert.equal(JSON.stringify(document), snapshot);
  });

  test(`${protocol}: catalog pagination has no duplicates or omissions and rejects changed scopes/snapshots`, async () => {
    const { state, read } = fixture(protocol);
    const ids: string[] = [];
    let cursor: string | undefined;
    do {
      const result = await read({ view: "memories", objectKind: "item", limit: 2, cursor });
      ids.push(...(result.memories as Array<{ id: string }>).map((row) => row.id));
      cursor = result.nextCursor as string | undefined;
    } while (cursor !== undefined);
    assert.equal(ids.length, 5);
    assert.equal(new Set(ids).size, 5);
    const page = await read({ view: "memories", limit: 2 });
    const next = page.nextCursor as string;
    const reordered = await read({ limit: 2, cursor: next, view: "memories" });
    assert.equal(reordered.status, undefined);
    assert.equal((reordered.memories as unknown[]).length, 2);
    assert.equal((await read({ view: "memories", cursor: "invalid" })).status, "invalid_cursor");
    assert.equal((await read({ view: "memories", query: "candidate", cursor: next })).status, "stale_or_mismatched_cursor");
    state.version += 1;
    assert.equal((await read({ view: "memories", cursor: next })).status, "stale_or_mismatched_cursor");
    assert.equal((await read({ view: "tasks", beforeTaskId: "unknown" })).status, "invalid_cursor");
    assert.equal((await read({ view: "memories", limit: 100 })).status, "invalid_limit");
  });

  test(`${protocol}: explicit source pages reassemble a long original without loss or UTF-16 splits`, async () => {
    const { document, read } = fixture(protocol);
    const query: ArchiveQuery = { view: "source", objectKind: "item", objectId: "published", sourceId: "raw-A" };
    let cursor: string | undefined;
    let content = "";
    let pages = 0;
    do {
      const result = await read({ ...query, cursor });
      assert.equal(result.status, "found");
      const row = (result.entries as Array<{ content: string; contentRange: { start: number; end: number; totalCharacters: number } }>)[0]!;
      assert.equal(row.contentRange.start, content.length);
      assert.ok(row.content.length <= 1200);
      assert.ok(!/[\uD800-\uDBFF]$/u.test(row.content));
      content += row.content;
      cursor = result.nextCursor as string | undefined;
      assert.equal(result.hasMore, cursor !== undefined);
      pages += 1;
    } while (cursor !== undefined);
    assert.equal(pages, 3);
    assert.equal(content, document.units.find((unit) => unit.id === "raw-A")!.content);
    assert.equal((await read({ ...query, sourceId: "private-unit" })).status, "source_not_referenced");
    assert.equal((await read({ view: "source", taskId: "A" })).status, "source_required");
    const first = await read(query);
    document.units.find((unit) => unit.id === "raw-A")!.content += "changed";
    assert.equal((await read({ ...query, cursor: first.nextCursor as string })).status, "stale_or_mismatched_cursor");
  });

  test(`${protocol}: referenced sources still cannot cross entity/protocol/application/private Task boundaries`, async () => {
    const { document, state, read } = fixture(protocol);
    const variants = [
      makeUnit({ id: "wrong-entity", entityId: "other", level: "raw", taskId: "A", metadata: { narrativeSpaceId: protocol } }),
      makeUnit({ id: "wrong-space", level: "raw", taskId: "A", metadata: { narrativeSpaceId: "foreign" } }),
      makeUnit({ id: "wrong-app", level: "raw", taskId: "A", application: "life", metadata: { narrativeSpaceId: protocol } }),
      makeUnit({ id: "private-raw", level: "raw", taskId: "private", metadata: { narrativeSpaceId: protocol } }),
      makeUnit({ id: "B-raw", level: "raw", taskId: "B", metadata: { narrativeSpaceId: protocol } }),
      makeUnit({ id: "deleted-raw", level: "raw", taskId: "A", status: "deleted", metadata: { narrativeSpaceId: protocol } }),
    ];
    document.units.push(...variants);
    state.tasks[0]!.sourceIds.push(...variants.map((unit) => unit.id), "missing");
    for (const unit of variants) {
      const result = await read({ view: "source", taskId: "A", sourceId: unit.id });
      assert.equal(result.status, "source_not_accessible", unit.id);
      assert.doesNotMatch(JSON.stringify(result), /TypeScript project memory/);
    }
    assert.equal((await read({ view: "source", taskId: "A", sourceId: "missing" })).status, "source_unavailable");
    assert.equal((await readMemoryArchive(document, { view: "memories" }, { entityId: "other", spaceId: protocol,
      application: "coding", sessionId: "session-1", now: 10 })).status, "access_unavailable");
    const other = createNarrativeSpace("user-1", { id: "foreign", protocolId: "foreign", now: 1 });
    other.state.items.push(item("foreign-secret"));
    document.narrativeSpaces.push(other);
    assert.equal((await read({ view: "memory", objectKind: "item", objectId: "foreign-secret" })).status, "not_found");
  });

  test(`${protocol}: source observation chunks preserve coverage and report read failures explicitly`, async () => {
    const { document, state, access, read } = fixture(protocol);
    state.tasks[0]!.sourceIds.push("multi-chunk");
    document.units.push(
      makeUnit({ id: "chunk-1", level: "raw", taskId: "A", sourceIds: ["multi-chunk"], content: "first",
        createdAt: 1, metadata: { narrativeSpaceId: protocol } }),
      makeUnit({ id: "chunk-2", level: "raw", taskId: "A", sourceIds: ["multi-chunk"], content: "second",
        createdAt: 2, metadata: { narrativeSpaceId: protocol } }),
    );
    const query: ArchiveQuery = { view: "source", taskId: "A", sourceId: "multi-chunk" };
    const first = await read(query);
    assert.equal(first.hasMore, true);
    const second = await read({ sourceId: "multi-chunk", taskId: "A", cursor: first.nextCursor as string, view: "source" });
    assert.equal(second.hasMore, false);
    assert.equal((second.entries as Array<{ content: string }>)[0]!.content, "second");
    document.units.find((unit) => unit.id === "chunk-2")!.taskId = "B";
    const partial = await read(query);
    assert.equal(partial.hasMore, false);
    assert.equal(partial.completeness, "partial");
    assert.deepEqual(partial.coverage, { accessibleUnits: 1, withheldUnits: 1 });
    const failed = await readMemoryArchive(document, query, access, async () => { throw new Error("storage unavailable"); });
    assert.equal(failed.status, "source_unavailable");
    assert.equal(failed.reason, "source_read_failed");
  });

  test(`${protocol}: completed Task freezes only task-domain roles, not other facets`, async () => {
    const { state, read } = fixture(protocol);
    state.tasks[0]!.status = "completed";
    state.items.push(item("task-preference", { scope: "task", scopeId: "A", facet: "long_term_preference" }));
    const result = await read({ view: "memories", taskId: "A" });
    const rows = result.memories as Array<{ id: string; effectiveState: string }>;
    assert.equal(rows.find((row) => row.id === "task-A")!.effectiveState, "task_frozen");
    assert.equal(rows.find((row) => row.id === "task-preference")!.effectiveState, "effective");
  });

  test(`${protocol}: relation-origin sources require an active readable relation and never move its cursor`, async () => {
    const { document, state, read } = fixture(protocol);
    state.tasks.find((task) => task.id === "B")!.sourceIds = ["raw-A"];
    state.taskRelations.push({ id: "relation", linkedTaskId: "B", sourceTaskId: "A", relationKind: "reference",
      entityId: "user-1", spaceId: protocol, protocolId: protocol, readScope: { kinds: ["task", "raw"] },
      readCursor: { sourceStateVersion: 1 }, permissions: { read: true, appendToLinked: true, appendToSource: false },
      status: "active", createdAt: 1, updatedAt: 1 });
    const before = JSON.stringify(document);
    const source = await read({ view: "source", taskId: "B", sourceId: "raw-A" });
    assert.equal(source.status, "found");
    await read({ view: "relations", taskId: "B" });
    assert.equal(JSON.stringify(document), before);
    state.taskRelations[0]!.readScope.kinds = ["task"];
    assert.equal((await read({ view: "source", taskId: "B", sourceId: "raw-A" })).status, "source_not_accessible");
    state.taskRelations[0]!.status = "paused";
    assert.equal((await read({ view: "source", taskId: "B", sourceId: "raw-A" })).status, "source_not_accessible");
  });

  test(`${protocol}: tasks, timelines, relations and source references all have bounded continuation`, async () => {
    const { state, read } = fixture(protocol);
    for (let index = 1; index <= 20; index += 1) {
      state.tasks.push(task(`extra-${index}`, { updatedAt: index }));
      state.events.push({ id: `event-${index}`, taskId: "A", kind: "progressed", summary: `progress ${index}`,
        reportedAt: index, publishedAt: index, timezone: "UTC", anchors: [], sourceIds: [`source-${index}`], confidence: 1, status: "active" });
      state.taskRelations.push({ id: `relation-${index}`, linkedTaskId: "A", sourceTaskId: `extra-${index}`, relationKind: "reference",
        entityId: "user-1", spaceId: protocol, protocolId: protocol, readScope: { kinds: ["task"] }, readCursor: { sourceStateVersion: 1 },
        permissions: { read: true, appendToLinked: true, appendToSource: false }, status: "active", createdAt: index, updatedAt: index });
    }
    state.tasks[0]!.sourceIds = Array.from({ length: 20 }, (_, index) => `source-${index}`);
    for (const view of ["tasks", "timeline", "relations", "sources"] as const) {
      const key = view === "timeline" ? "entries" : view;
      const query: ArchiveQuery = { view, ...(view === "tasks" ? {} : { taskId: "A" }), limit: 3 };
      let count = 0;
      const seen = new Set<string>();
      let cursor: string | undefined;
      do {
        const page = await read({ ...query, cursor });
        const rows = page[key] as Array<{ id?: string; sourceId?: string }>;
        assert.ok(rows.length <= 3);
        for (const row of rows) { count += 1; seen.add(row.id ?? row.sourceId!); }
        cursor = page.nextCursor as string | undefined;
      } while (cursor !== undefined);
      assert.equal(count, view === "tasks" ? 22 : 20, view);
      assert.equal(seen.size, count, view);
    }
    assert.equal((await read({ view: "timeline", taskId: "A", beforeEventId: "missing" })).status, "invalid_cursor");
    assert.equal((await read({ view: "timeline" })).status, "task_required");
  });
}

async function diskSnapshot(root: string): Promise<string> {
  const files = await readdir(root, { recursive: true });
  const content: Record<string, string> = {};
  for (const file of files.sort()) {
    if (file.endsWith(".json")) content[file] = await readFile(path.join(root, file), "utf8");
  }
  return JSON.stringify(content);
}

test("OpenCode read-only tools use targeted Raw storage and preserve every persisted file", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-ca-tool-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const { document } = fixture();
  const store = new JsonFileStore(root);
  await store.save(document.entityId, document);
  const before = await diskSnapshot(root);
  let rawReads = 0;
  const loadEvidence = store.loadEvidence.bind(store);
  store.loadEvidence = async (entity, sources) => { rawReads += 1; assert.deepEqual(sources, ["raw-A"]); return loadEvidence(entity, sources); };
  store.load = async () => { throw new Error("An index-capable store must never load the full Raw archive for inspection"); };
  const tool = createMemoryInspectTool({ engine: new MemoryEngine(store),
    context: { entityId: "user-1", application: "coding", purpose: "review" }, narrativeSpaceId: "plain",
    now: () => 10, resolveSessionActor: async () => ({ kind: "primary" }) });
  const context = { sessionID: "session-1", messageID: "inspect", agent: "build", directory: root,
    worktree: root, abort: new AbortController().signal, metadata() {}, ask() {} };
  const execute = async (args: ArchiveQuery) => {
    const result = await tool.execute(args as unknown as Record<string, unknown>, context as never);
    return JSON.parse(typeof result === "string" ? result : result.output) as Record<string, unknown>;
  };
  await execute({ view: "memories" });
  await execute({ view: "memory", objectKind: "item", objectId: "published" });
  await execute({ view: "sources", objectKind: "item", objectId: "published" });
  const operations = await execute({ view: "operations", taskId: "A", limit: 2 });
  assert.equal(operations.readOnly, true);
  assert.equal(operations.rawExpanded, false);
  assert.equal(rawReads, 0);
  const source = await execute({ view: "source", objectKind: "item", objectId: "published", sourceId: "raw-A" });
  assert.equal(source.status, "found");
  assert.equal(rawReads, 1);
  assert.equal(await diskSnapshot(root), before);
  const absent = createMemoryInspectTool({ engine: new MemoryEngine(store),
    context: { entityId: "absent", application: "coding", purpose: "review" }, narrativeSpaceId: "ddp",
    now: () => 10, resolveSessionActor: async () => ({ kind: "primary" }) });
  await absent.execute({ view: "memories" }, context as never);
  assert.equal(await diskSnapshot(root), before);
  const hash = createHash("sha256").update(document.entityId).digest("hex");
  assert.ok(before.includes(hash));
});

test("CLI bounded views share memory/source contracts and preserve legacy timeline output", async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-ca-cli-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const { document } = fixture();
  const store = new JsonFileStore(path.join(root, "data"));
  await store.save(document.entityId, document);
  await writeFile(path.join(root, "config.toml"), '[memory]\nentity_id="user-1"\nroot="data"\nprotocol="plain"\n');
  const before = await diskSnapshot(root);
  const cli = path.resolve("src/inspect/cli.ts");
  const tsx = pathToFileURL(path.resolve("node_modules/tsx/dist/loader.mjs")).href;
  const run = async (...args: string[]) => {
    const result = await promisify(execFile)(process.execPath, ["--import", tsx, cli, ...args], {
      cwd: root, env: { ...process.env, MEM_MODULE_ENTITY_ID: "user-1", MEM_MODULE_PROTOCOL: "plain" },
    });
    return JSON.parse(result.stdout);
  };
  const page = await run("--view", "memories", "--limit", "2", "--application", "coding", "--session", "session-1");
  assert.equal(page.memories.length, 2);
  assert.equal(page.hasMore, true);
  const detail = await run("--view", "memory", "--object-kind", "item", "--object", "published");
  assert.equal(detail.memory.statement, document.narrativeSpaces[0]!.state.items[0]!.statement);
  const source = await run("--view", "source", "--task", "A", "--source", "raw-A");
  assert.equal(source.status, "found");
  assert.equal(source.hasMore, true);
  assert.ok(Array.isArray(await run("--view", "timeline")));
  const timeline = await run("--view", "timeline", "--bounded", "--task", "A");
  assert.deepEqual(timeline.entries, []);
  const operations = await run("--view", "operations", "--task", "A", "--request", "request-missing", "--turn", "turn-missing", "--limit", "2");
  assert.equal(operations.disclosure, "operation_summary");
  assert.deepEqual(operations.operations, []);
  const summary = await run("--view", "state", "--task", "A");
  assert.equal(summary.selectedTask.id, "A");
  assert.equal((await run("--view", "state")).status, "task_required");
  await assert.rejects(run("--view", "memories", "--task", "--status", "published"),
    (error: any) => /--task requires a value/u.test(error.stderr));
  await assert.rejects(run("--view", "state", "--task", ""),
    (error: any) => /--task requires a value/u.test(error.stderr));
  assert.equal(await diskSnapshot(root), before);
});

test("PowerShell 5.1/7 inspection helpers preserve Chinese JSON and reject unavailable queries without writes", {
  skip: process.platform !== "win32",
}, async (t) => {
  const root = await mkdtemp(path.join(tmpdir(), "mem-state-ps-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const { document, state } = fixture();
  state.tasks[0]!.title = "账单 CSV 导出验收";
  state.items.find((item) => item.id === "task-A")!.statement = "样例测试与生产验证必须分开说明。";
  const store = new JsonFileStore(path.join(root, "data"));
  await store.save(document.entityId, document);
  await writeFile(path.join(root, "config.toml"), '[memory]\nentity_id="user-1"\nroot="data"\nprotocol="plain"\n');
  await symlink(path.resolve("src"), path.join(root, "src"), "junction");
  await symlink(path.resolve("node_modules"), path.join(root, "node_modules"), "junction");
  const before = await diskSnapshot(path.join(root, "data"));
  const helper = path.resolve("scripts/Show-MemoryState.ps1").replace(/'/gu, "''");
  const run = async (shell: string, expression: string) => {
    const command = `$ErrorActionPreference = 'Stop'; . ([scriptblock]::Create((Get-Content '${helper}' -Raw -Encoding UTF8))); ${expression}`;
    const encoded = Buffer.from(command, "utf16le").toString("base64");
    const result = await promisify(execFile)(shell, ["-NoProfile", "-NonInteractive", "-EncodedCommand", encoded], {
      cwd: root, env: { ...process.env, MEM_MODULE_ENTITY_ID: "user-1", MEM_MODULE_PROTOCOL: "plain",
        PATH: `${path.dirname(process.execPath)};${process.env.PATH ?? ""}` }, maxBuffer: 1024 * 1024,
    });
    return JSON.parse(result.stdout);
  };
  for (const shell of ["powershell.exe", "pwsh.exe"]) {
    try { await promisify(execFile)(shell, ["-NoProfile", "-NonInteractive", "-Command", "$PSVersionTable.PSVersion.ToString()"]); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code === "ENOENT") { t.diagnostic(`${shell} is unavailable`); continue; }
      throw error;
    }
    const summary = await run(shell, "Show-AutoHoldState");
    assert.equal(summary.selectedTask.title, "账单 CSV 导出验收", shell);
    assert.equal(summary.taskRules.entries[0].statement, "样例测试与生产验证必须分开说明。", shell);
    assert.equal(summary.readOnly, true);
    for (const expression of ["Show-MemoryState", "Show-MemoryState -TaskTitle '不存在'", "Show-MemoryState -EntityId '' -TaskId 'A'",
      "Read-MemoryInspection -InspectionArguments @('--view','memories','--task','--status','published')"]) {
      const failure = await run(shell, `try { ${expression}; throw 'unexpected success' } catch { @{ failed = $true; message = $_.Exception.Message } | ConvertTo-Json }`);
      assert.equal(failure.failed, true);
      assert.doesNotMatch(failure.message, /unexpected success/u, expression);
    }
  }
  assert.equal(await diskSnapshot(path.join(root, "data")), before);
});
