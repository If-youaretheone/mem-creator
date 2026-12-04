import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, readFile, rm, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import test from "node:test";

import { DocumentValidationError } from "../src/core/errors.js";
import { splitObservation } from "../src/core/memory-tape.js";
import {
  createRawNarrativeRef,
  createSpaceNarrativeRef,
} from "../src/core/narrative-assessments.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeObservation, makeUnit } from "./helpers.js";

test("publication guard rejects a cancelled transaction without replacing the manifest or leaving temp files", async (t) => {
  const root = await temporaryRoot(t); const store = new JsonFileStore(root);
  await store.update("user-1", (document) => { document.processedEventIds.push("prior-commit"); });
  const filename = (await readdir(root)).find((file) => file.endsWith(".json"))!;
  const before = await readFile(path.join(root, filename), "utf8");
  let checked = false;
  await assert.rejects(store.update("user-1", (document) => {
    document.processedEventIds.push("late-effect");
    document.units.push(makeUnit({ id: "late-raw", level: "raw" }));
  }, () => { checked = true; throw new Error("execution revoked"); }), /Failed to save/u);
  assert.equal(checked, true);
  assert.equal(await readFile(path.join(root, filename), "utf8"), before);
  assert.equal((await readdir(root)).some((file) => file.endsWith(".tmp")), false);
  const restored = await new JsonFileStore(root).load("user-1");
  assert.deepEqual(restored.processedEventIds, ["prior-commit"]);
  assert.equal(restored.units.length, 0);
});

test("JsonFileStore persists and reloads a validated document", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root, { now: () => 1 });
  const document = await store.load("user/with:unsafe-path");
  document.units.push(makeUnit({ entityId: document.entityId }));
  await store.save(document.entityId, document);

  const restarted = new JsonFileStore(root);
  const loaded = await restarted.load(document.entityId);
  assert.equal(loaded.units[0]?.content, "TypeScript project memory");
  const files = await readdir(root);
  assert.equal(files.filter((file) => file.endsWith(".json")).length, 1);
  assert.ok(files.some((file) => /^[a-f0-9]{64}\.json$/u.test(file)));
});

test("JsonFileStore serializes concurrent updates for one entity", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root);
  await Promise.all(
    Array.from({ length: 25 }, (_, index) =>
      store.update("user-1", async (document) => {
        await Promise.resolve();
        document.processedEventIds.push(`event-${index}`);
      }),
    ),
  );

  const loaded = await store.load("user-1");
  assert.equal(loaded.processedEventIds.length, 25);
  assert.equal(new Set(loaded.processedEventIds).size, 25);
  assert.ok((await readdir(root)).every((name) => !name.endsWith(".tmp")));
});

test("JsonFileStore entity lease blocks a live owner and reports a dead owner for safe takeover", async (t) => {
  const root = await temporaryRoot(t);
  const first = new JsonFileStore(root);
  const second = new JsonFileStore(root);
  let release!: () => void;
  let entered!: () => void;
  const enteredPromise = new Promise<void>((resolve) => { entered = resolve; });
  const hold = new Promise<void>((resolve) => { release = resolve; });
  const active = first.withEntityLease!("user-lease", async () => { entered(); await hold; });
  await enteredPromise;
  assert.equal((await second.inspectEntityLease!("user-lease")).status, "active");
  await assert.rejects(second.withEntityLease!("user-lease", async () => undefined), /still owned by a live process/u);
  release();
  await active;
  assert.deepEqual(await second.inspectEntityLease!("user-lease"), { status: "absent" });

  const leaseDir = path.join(root, ".entity-leases");
  await mkdir(leaseDir, { recursive: true });
  const entityId = "user-crashed-lease";
  const digest = createHash("sha256").update(entityId, "utf8").digest("hex");
  await writeFile(path.join(leaseDir, `${digest}.lock`), JSON.stringify({ entityId, leaseId: "old-dead-owner", processId: 2147483647 }));
  assert.deepEqual(await second.inspectEntityLease!(entityId), { status: "terminated", leaseId: "old-dead-owner" });
  await second.withEntityLease!(entityId, async (lease) => {
    assert.equal(lease.abandonedLeaseId, "old-dead-owner");
    assert.notEqual(lease.leaseId, "old-dead-owner");
  });
  assert.deepEqual(await second.inspectEntityLease!(entityId), { status: "absent" });
});

test("JsonFileStore reports corrupt JSON instead of resetting memory", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root);
  await store.save("user-1", await store.load("user-1"));
  const fileName = (await readdir(root)).find((name) => name.endsWith(".json"));
  assert.ok(fileName !== undefined);
  const filePath = path.join(root, fileName);
  await writeFile(filePath, "{broken", "utf8");

  await assert.rejects(() => store.load("user-1"), DocumentValidationError);
  assert.equal(await readFile(filePath, "utf8"), "{broken");
});

test("JsonFileStore keeps raw turns in immutable content-addressed segments", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root);
  const document = await store.load("user-1");
  const observation = makeObservation({ content: "raw evidence ".repeat(1_000) });
  document.units.push(...splitObservation(observation, { maxTokens: 100 }));
  await store.save("user-1", document);

  const manifestName = (await readdir(root)).find((name) => name.endsWith(".json"));
  assert.ok(manifestName !== undefined);
  const manifest = await readCurrentAuthority(root, "user-1") as {
    units: unknown[];
    rawSegments: Array<{ file: string }>;
  };
  assert.equal(manifest.units.length, 0);
  assert.equal(manifest.rawSegments.length, 1);
  const segmentDir = path.join(root, "segments", manifestName.replace(/\.json$/u, ""));
  const initialSegments = await readdir(segmentDir);
  assert.deepEqual(initialSegments, [manifest.rawSegments[0]?.file]);

  const loaded = await new JsonFileStore(root).load("user-1");
  assert.equal(loaded.units.map((unit) => unit.content).join(""), observation.content);
  await store.update("user-1", (current) => current.processedEventIds.push("event-1"));
  assert.deepEqual(await readdir(segmentDir), initialSegments);
});

test("JsonFileStore loads the narrative index without Raw and expands only requested evidence", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root);
  const document = await store.load("user-1");
  const first = splitObservation(makeObservation({
    id: "observation-first",
    content: "first raw evidence",
    context: { ...makeObservation().context, turnId: "turn-first" },
  }), { maxTokens: 500 });
  const second = splitObservation(makeObservation({
    id: "observation-second",
    content: "second raw evidence",
    context: { ...makeObservation().context, turnId: "turn-second" },
  }), { maxTokens: 500 });
  document.units.push(...first, ...second);
  await store.save("user-1", document);

  const manifestName = (await readdir(root)).find((name) => name.endsWith(".json"));
  assert.ok(manifestName !== undefined);
  const manifest = await readCurrentAuthority(root, "user-1") as {
    rawSegments: Array<{ file: string; unitIds: string[] }>;
  };
  const secondReference = manifest.rawSegments.find((reference) =>
    reference.unitIds.includes(second[0]?.id ?? "missing")
  );
  assert.ok(secondReference !== undefined);
  const segmentDir = path.join(root, "segments", manifestName.replace(/\.json$/u, ""));
  await unlink(path.join(segmentDir, secondReference.file));

  const index = await store.loadIndex("user-1");
  assert.equal(index.units.some((unit) => unit.level === "raw"), false);
  const evidence = await store.loadEvidence("user-1", [first[0]?.id ?? "missing"]);
  assert.deepEqual(evidence.map((unit) => unit.content), ["first raw evidence"]);
});

test("JsonFileStore validates Assessment Raw refs from the segment manifest without loading Raw", async (t) => {
  const root = await temporaryRoot(t);
  const store = new JsonFileStore(root);
  const document = await store.load("user-1");
  const remembered = splitObservation(makeObservation({
    id: "observation-remembered-ooc",
    content: "Never use metaphors in explanations.",
    context: { ...makeObservation().context, turnId: "turn-remembered-ooc" },
  }), { maxTokens: 500 });
  const current = splitObservation(makeObservation({
    id: "observation-current-ooc",
    content: "There was never a no-metaphor rule.",
    context: { ...makeObservation().context, turnId: "turn-current-ooc" },
  }), { maxTokens: 500 });
  const rememberedRaw = remembered[0];
  const currentRaw = current[0];
  assert.ok(rememberedRaw !== undefined);
  assert.ok(currentRaw !== undefined);
  document.units.push(...remembered, ...current);
  document.narrative.items.push({
    id: "role-no-metaphors",
    facet: "negative_constraint",
    statement: "Never use metaphors in explanations",
    confidence: 0.99,
    authority: "confirmed",
    sourceIds: [rememberedRaw.id],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  });
  const rememberedRef = createSpaceNarrativeRef(
    document,
    "plain",
    "item",
    "role-no-metaphors",
  );
  const currentRef = createRawNarrativeRef(document, currentRaw.id);
  document.narrative.assessments.push({
    id: "assessment-ooc",
    kind: "ooc",
    status: "active",
    subject: "current_signal",
    spaceId: "plain",
    protocolId: "plain",
    protocolVersion: "1",
    comparedStateVersion: document.narrative.version,
    turnId: "turn-current-ooc",
    currentRefs: [currentRef],
    relatedRefs: [rememberedRef],
    witnesses: [{
      relation: "denies_published_fact",
      dimension: "constraint",
      leftRefs: [rememberedRef],
      rightRefs: [currentRef],
      explanation: "The current claim denies the remembered rule.",
      sourceIds: [rememberedRaw.id, currentRaw.id],
      confidence: 0.99,
    }],
    sourceIds: [rememberedRaw.id, currentRaw.id],
    confidence: 0.99,
    dedupeKey: "ooc:plain:manual-index-regression",
    createdAt: 2,
  });
  await store.save("user-1", document);

  const index = await new JsonFileStore(root).loadIndex("user-1");

  assert.equal(index.units.some((unit) => unit.level === "raw"), false);
  assert.equal(index.narrative.assessments[0]?.currentRefs[0]?.id, currentRaw.id);
  assert.equal(index.narrative.assessments[0]?.relatedRefs[0]?.id, "role-no-metaphors");
});

test("JsonFileStore migrates a legacy single-file raw document on save", async (t) => {
  const root = await temporaryRoot(t);
  const entityId = "legacy-user";
  const document = createEmptyMemoryDocument(entityId, 1);
  document.units.push(...splitObservation(makeObservation({
    id: "legacy-observation",
    content: "legacy raw evidence",
    context: {
      ...makeObservation().context,
      entityId,
    },
  }), { maxTokens: 500 }));
  const digest = createHash("sha256").update(entityId).digest("hex");
  const manifestPath = path.join(root, `${digest}.json`);
  await writeFile(manifestPath, JSON.stringify(document), "utf8");

  const store = new JsonFileStore(root);
  const loaded = await store.load(entityId);
  assert.equal(loaded.units[0]?.content, "legacy raw evidence");
  await store.save(entityId, loaded);

  const manifest = await readCurrentAuthority(root, entityId) as {
    units: unknown[];
    rawSegments: unknown[];
  };
  assert.equal(manifest.units.length, 0);
  assert.equal(manifest.rawSegments.length, 1);
  assert.equal((await store.load(entityId)).units[0]?.content, "legacy raw evidence");
});

test("JsonFileStore migrates schema v1 tasks to evidence-honest legacy checkpoints", async (t) => {
  const root = await temporaryRoot(t);
  const entityId = "schema-v1-user";
  const digest = createHash("sha256").update(entityId).digest("hex");
  await writeFile(path.join(root, `${digest}.json`), JSON.stringify({
    schemaVersion: 1,
    entityId,
    units: [],
    narrative: {
      entityId,
      version: 1,
      items: [],
      tasks: [{
        id: "legacy-task",
        application: "coding",
        title: "Legacy task",
        status: "paused",
        narrativeRole: "mainline",
        summary: "Legacy summary",
        sourceIds: [],
        updatedAt: 1,
      }],
      updatedAt: 1,
    },
    sessions: [{
      sessionId: "legacy-session",
      currentTaskId: "legacy-task",
      focus: { mainThreadId: "legacy-task", currentThreadId: "legacy-task", currentRole: "mainline" },
      turns: [{
        turnId: "legacy-turn",
        userMessageId: "legacy-message",
        frameSnapshot: [],
        status: "finished",
        createdAt: 1,
        finishedAt: 2,
      }],
    }],
    processedEventIds: [],
    audits: [],
  }), "utf8");

  const loaded = await new JsonFileStore(root).load(entityId);
  assert.equal(loaded.schemaVersion, 10);
  assert.equal(loaded.narrative.tasks[0]?.epochId.startsWith("epoch_legacy_"), true);
  assert.equal(loaded.narrative.checkpoints[0]?.summary, "Legacy summary");
  assert.equal(loaded.narrative.checkpoints[0]?.evidenceStatus, "legacy_unverified");
  assert.deepEqual(loaded.narrative.checkpoints[0]?.anchors, []);
  assert.deepEqual(loaded.narrative.checkpoints[0]?.eventIds, []);
  assert.deepEqual(loaded.narrative.events, []);
  assert.equal(loaded.sessions[0]?.turns[0]?.taskId, "legacy-task");
});

test("JsonFileStore migrates stage 1 schema v2 without inventing timeline events", async (t) => {
  const root = await temporaryRoot(t);
  const entityId = "schema-v2-user";
  const digest = createHash("sha256").update(entityId).digest("hex");
  await writeFile(path.join(root, `${digest}.json`), JSON.stringify({
    schemaVersion: 2,
    entityId,
    units: [],
    narrative: {
      entityId,
      version: 1,
      items: [],
      tasks: [{
        id: "task-v2",
        application: "coding",
        title: "Stage 1 task",
        status: "paused",
        narrativeRole: "mainline",
        summary: "今晚继续处理",
        epochId: "epoch-v2",
        sourceIds: ["source-v2"],
        updatedAt: Date.parse("2026-07-21T12:00:00Z"),
      }],
      segments: [{
        id: "segment-v2",
        taskId: "task-v2",
        sessionId: "session-v2",
        branchRole: "mainline",
        status: "consolidated",
        epochId: "epoch-v2",
        startTurnId: "turn-v2",
        sourceIds: ["source-v2"],
        checkpointId: "checkpoint-v2",
        createdAt: Date.parse("2026-07-21T12:00:00Z"),
        updatedAt: Date.parse("2026-07-21T12:00:00Z"),
      }],
      checkpoints: [{
        id: "checkpoint-v2",
        taskId: "task-v2",
        segmentId: "segment-v2",
        branchRole: "mainline",
        status: "suspended",
        summary: "今晚继续处理",
        sourceIds: ["source-v2"],
        anchors: [{ kind: "time", text: "今晚", sourceIds: ["source-v2"] }],
        evidenceStatus: "aligned",
        createdAt: Date.parse("2026-07-21T12:00:00Z"),
        updatedAt: Date.parse("2026-07-21T12:00:00Z"),
      }],
      updatedAt: Date.parse("2026-07-21T12:00:00Z"),
    },
    sessions: [],
    processedEventIds: [],
    audits: [],
  }), "utf8");

  const loaded = await new JsonFileStore(root).load(entityId);
  assert.equal(loaded.schemaVersion, 10);
  assert.deepEqual(loaded.narrative.events, []);
  assert.deepEqual(loaded.narrative.checkpoints[0]?.eventIds, []);
  assert.equal(loaded.narrative.checkpoints[0]?.summary, "今晚继续处理");
});

test("JsonFileStore migrates v3 narrative roles without inventing evidence", async (t) => {
  const root = await temporaryRoot(t);
  const entityId = "schema-v3-role-user";
  const digest = createHash("sha256").update(entityId).digest("hex");
  await writeFile(path.join(root, `${digest}.json`), JSON.stringify({
    schemaVersion: 3,
    entityId,
    units: [],
    narrative: {
      entityId,
      version: 1,
      items: [{
        id: "legacy-stage",
        facet: "stage_state",
        statement: "User is focused today",
        confidence: 0.8,
        sourceIds: [],
        scope: "entity",
        status: "active",
        updatedAt: 10,
      }],
      tasks: [],
      segments: [],
      checkpoints: [],
      events: [],
      updatedAt: 10,
    },
    sessions: [],
    processedEventIds: [],
    audits: [],
  }), "utf8");

  const loaded = await new JsonFileStore(root).load(entityId);
  const migrated = loaded.narrative.items[0];
  assert.equal(loaded.schemaVersion, 10);
  assert.equal(migrated?.status, "published");
  assert.equal(migrated?.authority, "inferred");
  assert.equal(migrated?.evidenceStatus, "legacy_unverified");
  assert.equal(migrated?.createdAt, 10);
  assert.deepEqual(migrated?.sourceIds, []);
  assert.deepEqual(migrated?.supportingTaskIds, []);
  assert.deepEqual(migrated?.exclusions, []);
  assert.equal(migrated?.expiresAt, undefined);
});

async function temporaryRoot(t: test.TestContext): Promise<string> {
  const root = await mkdtemp(path.join(tmpdir(), "mem-module-test-"));
  t.after(async () => rm(root, { recursive: true, force: true }));
  return root;
}

async function readCurrentAuthority(root: string, entityId: string): Promise<Record<string, unknown>> {
  const digest = createHash("sha256").update(entityId, "utf8").digest("hex");
  const current = JSON.parse(await readFile(path.join(root, `${digest}.json`), "utf8")) as Record<string, unknown>;
  if (current.storageFormat !== "mem-module-current-root-v1") return current;
  const authority = current.authority as { file: string };
  return JSON.parse(await readFile(path.join(root, "authority", digest, authority.file), "utf8")) as Record<string, unknown>;
}
