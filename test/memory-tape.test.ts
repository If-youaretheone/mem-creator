import assert from "node:assert/strict";
import test from "node:test";

import {
  appendUnits,
  deleteUnits,
  replaceUnitContent,
  splitObservation,
} from "../src/core/memory-tape.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { traceNarrativeText } from "../src/core/narrative.js";
import { makeObservation, makeUnit } from "./helpers.js";

test("splitObservation creates stable detachable chunks without changing content", () => {
  const observation = makeObservation({ content: "alpha beta gamma delta" });
  const options = { maxTokens: 7, estimateTokens: (text: string) => Array.from(text).length };
  const first = splitObservation(observation, options);
  const second = splitObservation(observation, options);

  assert.equal(first.map((unit) => unit.content).join(""), observation.content);
  assert.ok(first.every((unit) => unit.tokenCount <= options.maxTokens));
  assert.deepEqual(first.map((unit) => unit.id), second.map((unit) => unit.id));
});

test("appendUnits is idempotent and rejects an ID collision", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const unit = makeUnit();
  appendUnits(document, [unit, { ...unit }]);
  assert.equal(document.units.length, 1);

  assert.throws(
    () => appendUnits(document, [{ ...unit, contentHash: "different" }]),
    /already exists with different content/,
  );
});

test("deleting a turn transitively invalidates derived units and narrative", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const raw = makeUnit({ id: "mu_raw", level: "raw", turnId: "turn-1" });
  const derived = makeUnit({
    id: "mu_derived",
    level: "cause",
    sourceIds: [raw.id],
    turnId: undefined,
  });
  document.units.push(raw, derived);
  document.narrative.items.push({
    id: "narrative-1",
    facet: "long_term_preference",
    statement: "Use TypeScript",
    confidence: 0.9,
    authority: "inferred",
    sourceIds: [derived.id],
    supportingTaskIds: [],
    scope: "entity",
    status: "published",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  });

  const result = deleteUnits(document, { turnId: "turn-1" }, 2);
  assert.deepEqual(result.deletedUnitIds, [raw.id]);
  assert.deepEqual(result.staleUnitIds, [derived.id]);
  assert.deepEqual(result.staleNarrativeIds, ["narrative-1"]);
  assert.equal(raw.status, "deleted");
  assert.equal(derived.status, "stale");
  assert.equal(document.narrative.items[0]?.status, "stale");
});

test("correction preserves the old unit and adds an auditable replacement", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const original = makeUnit({ id: "mu_original", content: "Use JavaScript" });
  document.units.push(original);

  const result = replaceUnitContent(document, original.id, "Use TypeScript", {
    now: 2,
    id: "mu_replacement",
  });

  assert.equal(original.status, "stale");
  assert.equal(result.replacementUnit.status, "active");
  assert.equal(result.replacementUnit.supersedes, original.id);
  assert.equal(result.replacementUnit.content, "Use TypeScript");
  assert.equal(document.units.length, 2);
});

test("deleteUnits refuses an unbounded deletion", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  assert.throws(() => deleteUnits(document, {}), /without a selector/);
});

test("a narrative anchor traces to Raw evidence and is invalidated locally on deletion", () => {
  const document = createEmptyMemoryDocument("user-1", 1);
  const raw = makeUnit({
    id: "raw-switch",
    level: "raw",
    content: "The task switched because the user returned to the mainline.",
    sourceIds: ["observation-switch"],
  });
  document.units.push(raw);
  document.narrative.checkpoints.push({
    id: "checkpoint-switch",
    taskId: "task-main",
    segmentId: "segment-aside",
    branchRole: "aside",
    status: "completed",
    summary: "The aside ended and the mainline resumed.",
    sourceIds: [raw.id],
    anchors: [{ kind: "cause", text: "the user returned to the mainline", sourceIds: [raw.id] }],
    eventIds: [],
    evidenceStatus: "aligned",
    createdAt: 1,
    updatedAt: 1,
  });

  assert.equal(traceNarrativeText(document.narrative, "returned to the mainline").length, 1);
  const deleted = deleteUnits(document, { ids: [raw.id] }, 2);
  assert.deepEqual(deleted.staleNarrativeIds, ["checkpoint-switch"]);
  assert.equal(traceNarrativeText(document.narrative, "returned to the mainline").length, 0);
});
