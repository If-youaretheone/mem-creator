import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, writeFile } from "node:fs/promises";
import path from "node:path";
import test from "node:test";
import { DocumentValidationError, UnsupportedSchemaVersionError } from "../src/core/errors.js";
import { cloneMemoryDocument, createNarrativeSpace } from "../src/core/narrative-spaces.js";
import { hashSpecBytes } from "../src/protocol/narrative-spec-hash.js";
import { StoryWorkspaceReader } from "../src/protocol/story-workspace-reader.js";
import { STORY_WORKSPACE_LIMITS, validateStoryWorkspace } from "../src/protocol/story-workspace-schema.js";
import type { StoryWorkspaceV1 } from "../src/protocol/story-workspace-types.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument, migrateMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { digest, fixture, identity, rehash } from "./story-workspace-fixtures.js";

const scope = { ...identity, taskIds: new Set(["task"]) };
function invalid(mutate: (w: StoryWorkspaceV1) => void, pattern: RegExp): void {
  const f = fixture(); mutate(f.w);
  assert.throws(() => validateStoryWorkspace(f.w, scope, "document.narrativeSpaces[0].state.storyWorkspace"), (error: unknown) => {
    assert.ok(error instanceof DocumentValidationError);
    assert.match(error.validationPath!, /^document\.narrativeSpaces\[0\]\.state\.storyWorkspace/u);
    assert.match(error.message, pattern); return true;
  });
}

test("D-A1 v9 to v10 is format-only across spaces, does not mutate input or invent workspace/confirmation/identity", () => {
  const legacy = createEmptyMemoryDocument("legacy-user", 10); legacy.schemaVersion = 9;
  legacy.narrativeSpaces.push(createNarrativeSpace("legacy-user", { id: "another", now: 20 }));
  const before = structuredClone(legacy);
  const migrated = validateMemoryDocument(migrateMemoryDocument(legacy, 999), "legacy-user");
  assert.deepEqual(structuredClone(legacy), before);
  assert.deepEqual(structuredClone(migrated), { ...before, schemaVersion: 10 });
  assert.ok(migrated.narrativeSpaces.every((s) => s.state.storyWorkspace === undefined));
  assert.equal(migrated.narrative, migrated.narrativeSpaces[0]!.state);
});

test("D-A1 pure reader preflight of real v9 manifest migrates in memory without rewriting or creating files", async () => {
  await mkdir(path.resolve("logs"), { recursive: true });
  const root = await mkdtemp(path.resolve("logs/story-d-a-v9-"));
  const f = fixture(); const legacy = createEmptyMemoryDocument(identity.entityId, 10); legacy.schemaVersion = 9;
  const filename = `${createHash("sha256").update(identity.entityId).digest("hex")}.json`;
  const serialized = JSON.stringify(legacy, null, 2);
  await writeFile(path.join(root, filename), serialized);
  const store = new JsonFileStore(root);
  const reader = new StoryWorkspaceReader(store, f.context);
  const result = await reader.readMaterials(f.request([], { identity: { entityId: identity.entityId, spaceId: "plain" } }));
  assert.equal(result.status, "not_enabled");
  assert.equal((await store.loadIndex(identity.entityId)).schemaVersion, 10);
  assert.equal(await readFile(path.join(root, filename), "utf8"), serialized);
  assert.deepEqual(await readdir(root), [filename]);
});

test("D-A1 future schemas and illegal v10 documents fail without downgrade", () => {
  const f = fixture();
  f.document.schemaVersion = 11;
  assert.throws(() => validateMemoryDocument(migrateMemoryDocument(f.document), identity.entityId), UnsupportedSchemaVersionError);
  f.document.schemaVersion = 10;
  (f.w as unknown as Record<string, unknown>).unsupported = true;
  assert.throws(() => validateMemoryDocument(f.document, identity.entityId), DocumentValidationError);
});

test("D-A1 fixed four sections allow explicit unknown/conflict/not_applicable but cannot be omitted", () => {
  const f = fixture();
  f.story.outline = { status: "unknown", reason: "尚未核对目标", refs: [] };
  f.story.continuation = { status: "conflict", reason: "两个目标未协调", refs: [] }; f.syncStory();
  validateStoryWorkspace(f.w, scope);
  invalid((w) => { delete (w.storyVersions[0] as unknown as Record<string, unknown>).archetype; }, /archetype/u);
});

test("D-A1 rejects lossy JSON, changed original UTF-8 bytes and changed semantic content", () => {
  invalid((w) => { (w as unknown as Record<string, unknown>).invalid = undefined; }, /lossless/u);
  invalid((w) => { w.sources[0]!.text += "\r\n"; }, /UTF-8/u);
  invalid((w) => { w.storyVersions[0]!.facts[0]!.text = "偷偷修改已发布解释"; }, /hash/u);
  invalid((w) => { w.specVersions[0]!.actions[0]!.nature = "修改"; }, /hash/u);
});

test("D-A1 identity, revision sequence, task and validity violations carry field paths", () => {
  invalid((w) => { w.sources.push(structuredClone(w.sources[0]!)); }, /duplicate semantic ID/u);
  invalid((w) => { w.sources[0]!.revision = 2; }, /start at 1/u);
  invalid((w) => { w.storyVersions[0]!.taskId = "other-task"; }, /task does not exist/u);
  invalid((w) => { w.storyVersions[0]!.validFrom = 10; w.storyVersions[0]!.expiresAt = 10; rehash(w.storyVersions[0]!); }, /validity interval/u);
  invalid((w) => { w.basisChanges.push({ id: "wrong-entity", identity: { ...identity, entityId: "other" }, targets: [], effect: "correct", effectiveAt: 1, authorityRef: { operationId: "op", resultHash: digest } }); }, /basisChanges/u);
});

test("D-A1 source spans bind exact original bytes and reject mismatched hash or out-of-range positions", () => {
  for (const mode of ["fragment", "range", "revision"] as const) invalid((w) => {
    const s = w.specVersions[0]!; const m = s.sourceMap[0]!;
    if (mode === "fragment") m.span.fragmentHash = hashSpecBytes("不是原文");
    if (mode === "range") m.span.end = 100000;
    if (mode === "revision") m.span.revision = 2;
    rehash(s);
  }, /source span\/hash mismatch/u);
});

test("D-A1 sources and workspaces have separate hard capacity limits", () => {
  invalid((w) => { const s = w.sources[0]!; s.text = "x".repeat(STORY_WORKSPACE_LIMITS.sourceBytes + 1); s.hash = hashSpecBytes(s.text); }, /64 KiB/u);
  invalid((w) => { w.sources[0]!.text = "x".repeat(STORY_WORKSPACE_LIMITS.workspaceBytes); }, /2 MiB/u);
});

test("D-A1 dangling head, mismatched receipt and proposal terminal state never load as published", () => {
  invalid((w) => { w.heads.storyByTask.task = "draft"; }, /head must refer/u);
  invalid((w) => { w.receipts[1]!.candidateHash = digest; }, /heads|receipt/u);
  invalid((w) => { w.receipts[1]!.baseRevision = 0; }, /receipt/u);
  invalid((w) => { w.proposals[1]!.status = "draft"; }, /terminal state/u);
  invalid((w) => { w.receipts.push(structuredClone(w.receipts[1]!)); }, /duplicate publication receipt/u);
});

test("D-A1 version/hash references are checked in sections, review scope and dependency field coverage", () => {
  invalid((w) => { w.storyVersions[0]!.outline = { status: "unknown", reason: "待核对", refs: [{ kind: "fact", id: "a", revision: 1, hash: digest }] }; rehash(w.storyVersions[0]!); }, /reference hash\/revision mismatch/u);
  invalid((w) => { w.storyVersions[0]!.dependencies.scope[0]!.hash = digest; rehash(w.storyVersions[0]!); }, /reference hash\/revision mismatch/u);
  invalid((w) => {
    const s = w.storyVersions[0]!; const r = s.dependencies.scope[0]!;
    s.dependencies.edges.push({ from: r, to: r, kind: "evidence", use: "current_basis", usesFields: { fields: ["text"], complete: true, refs: [{ ...r, hash: digest }], reviewId: "field-review" } }); rehash(s);
  }, /reference hash\/revision mismatch/u);
});

test("D-A1 missing historical evidence remains addressable and pending instead of being deleted or confirmed", async () => {
  const f = fixture();
  f.a.evidence.materialRefs.push({ kind: "source", id: "missing-history", revision: 1, hash: digest }); rehash(f.a); await f.approveDependencies();
  validateStoryWorkspace(f.w, scope);
  const r = await f.reader.readMaterials(f.request());
  assert.equal(r.materials[0]?.qualification?.status, "pending_review");
  assert.equal(f.a.evidence.materialRefs[0]?.id, "missing-history"); assert.equal(f.store.saves + f.store.updates, 0);
});

test("D-A1 real storage roundtrip preserves immutable published material and trusted evidence identity across restart", async () => {
  const f = fixture(); await f.approveDependencies();
  validateMemoryDocument(cloneMemoryDocument(f.document), identity.entityId);
  await mkdir(path.resolve("logs"), { recursive: true });
  const root = await mkdtemp(path.resolve("logs/story-d-a-roundtrip-"));
  await new JsonFileStore(root).save(identity.entityId, f.document);
  const store = new JsonFileStore(root); const loaded = await store.load(identity.entityId);
  assert.deepEqual(loaded.narrative.storyWorkspace, f.w);
  assert.deepEqual(loaded.rawSources, f.document.rawSources);
  const reader = new StoryWorkspaceReader(store, f.context);
  const r = await reader.readMaterials(f.request(undefined, { layer: "body", purpose: "historical_record" }));
  assert.equal(r.status, "complete"); assert.deepEqual(r.materials[0]?.body, f.a);
  assert.equal(r.materials[0]?.provenance?.adopted, false);
  assert.equal(r.costs.cacheHits, 0); assert.ok(r.costs.physical.bytes > 0);
});
