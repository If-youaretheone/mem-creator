import assert from "node:assert/strict";
import test from "node:test";

import {
  assertNarrativeLifecycleSelector,
  selectNarrativeLifecycleTargets,
} from "../src/core/narrative-lifecycle.js";
import type { NarrativeItem } from "../src/core/types.js";
import { applyNarrativePatch, findNarrativeItems, invalidateNarrativeBySources, resolveCurrentRuleRefs } from "../src/core/narrative.js";
import { isNarrativeItemEffective, narrativeBaselineMatches, narrativeMutationBaseline, publishNarrativeItem, revokeNarrativeItem } from "../src/core/narrative-roles.js";
import { materializeNarrativeFormation } from "../src/core/narrative-formation.js";
import { buildRoleCatalog } from "../src/protocol/LlmMemoryProtocol.js";
import { readMemoryArchive } from "../src/inspect/MemoryArchiveReader.js";
import { createEmptyMemoryDocument, validateMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeUnit } from "./helpers.js";

const NOW = 1_700_000_000_000;

test("C-D lifecycle selection is read-only and separates expiry from deletion", () => {
  const state = createEmptyMemoryDocument("entity-1", NOW).narrative;
  state.items.push(
    item({ id: "current", status: "published" }),
    item({ id: "expired", status: "published", expiresAt: NOW - 1 }),
    item({ id: "old", status: "revoked" }),
  );
  const before = structuredClone(state.items);

  const targets = selectNarrativeLifecycleTargets(state, { action: "delete", itemId: "expired" }, NOW);

  assert.deepEqual(targets, [{
    ...narrativeMutationBaseline(state.items[1]!),
    facet: "long_term_preference",
    scope: "entity",
    status: "published",
    effectiveState: "expired",
  }]);
  assert.deepEqual(state.items, before);
});

test("scope reset selects only actionable records in the exact scope", () => {
  const state = createEmptyMemoryDocument("entity-1", NOW).narrative;
  state.items.push(
    item({ id: "task-a", scope: "task", scopeId: "task-a", status: "published" }),
    item({ id: "task-b", scope: "task", scopeId: "task-b", status: "published" }),
    item({ id: "task-a-old", scope: "task", scopeId: "task-a", status: "stale" }),
    item({ id: "app-a", scope: "application", scopeId: "coding", status: "published" }),
  );

  const targets = selectNarrativeLifecycleTargets(state, {
    action: "reset_scope", scope: "task", scopeId: "task-a",
  }, NOW);
  assert.deepEqual(targets.map((target) => target.itemId), ["task-a"]);
});

test("malformed selectors fail before target lookup", () => {
  assert.throws(
    () => assertNarrativeLifecycleSelector({ action: "reset_scope", scope: "task" }),
    /task narrative selectors require scopeId/u,
  );
  assert.throws(
    () => assertNarrativeLifecycleSelector({ action: "delete", itemId: "x", scope: "entity", scopeId: "bad" }),
    /cannot include scopeId/u,
  );
  assert.throws(
    () => assertNarrativeLifecycleSelector({ action: "delete" }),
    /requires an itemId/u,
  );
});

test("scope reset never widens entity/application/task or facet boundaries", () => {
  const state = createEmptyMemoryDocument("entity-1", NOW).narrative;
  state.items.push(item({ id: "entity" }),
    item({ id: "coding", scope: "application", scopeId: "coding", facet: "negative_constraint" }),
    item({ id: "life", scope: "application", scopeId: "life" }),
    item({ id: "task", scope: "task", scopeId: "A" }),
    item({ id: "deleted", status: "deleted" }), item({ id: "revoked", status: "revoked" }));
  assert.deepEqual(selectNarrativeLifecycleTargets(state, { action: "reset_scope", scope: "entity" }, NOW)
    .map((target) => target.itemId), ["entity"]);
  assert.deepEqual(selectNarrativeLifecycleTargets(state, { action: "reset_scope", scope: "application", scopeId: "coding" }, NOW)
    .map((target) => target.itemId), ["coding"]);
  assert.deepEqual(selectNarrativeLifecycleTargets(state, { action: "reset_scope", scope: "application", scopeId: "coding", facet: "long_term_preference" }, NOW), []);
  assert.deepEqual(selectNarrativeLifecycleTargets(state, { action: "delete", itemId: "task", scope: "task", scopeId: "B" }, NOW), []);
  assert.deepEqual(selectNarrativeLifecycleTargets(state, { action: "delete", itemId: "missing" }, NOW), []);
  const target = selectNarrativeLifecycleTargets(state, { action: "delete", itemId: "entity" }, NOW)[0]!;
  assert.equal(narrativeBaselineMatches(state.items[0], target), true);
  assert.equal(narrativeBaselineMatches({ ...state.items[0]!, status: "deleted" }, target), false);
});

test("runtime-invalid lifecycle selectors and timestamps are rejected", () => {
  const invalid = [
    { action: "unknown" }, { action: "delete", itemId: " " },
    { action: "delete", itemId: 3 }, { action: "delete", itemId: "x", scope: "session" },
    { action: "delete", itemId: "x", facet: "unknown" },
    { action: "delete", itemId: "x", scopeId: "A" },
    { action: "reset_scope" }, { action: "reset_scope", scope: "entity", itemId: "x" },
    { action: "reset_scope", scope: "application", scopeId: "unknown" },
    { action: "reset_scope", scope: "task", scopeId: " " },
  ];
  for (const selector of invalid) assert.throws(() => assertNarrativeLifecycleSelector(selector as never));
  const state = createEmptyMemoryDocument("entity-1", NOW).narrative;
  for (const now of [NaN, Infinity, -Infinity]) assert.throws(() => selectNarrativeLifecycleTargets(
    state, { action: "reset_scope", scope: "entity" }, now), /finite timestamp/u);
});

test("deleted records remain terminal through updates, source invalidation and legacy supersession", () => {
  const state = createEmptyMemoryDocument("entity-1", NOW).narrative;
  const deleted = item({ status: "deleted" });
  state.items.push(deleted);
  const before = structuredClone(deleted);
  assert.throws(() => publishNarrativeItem(deleted, NOW), /cannot be published/u);
  assert.throws(() => revokeNarrativeItem(deleted, NOW), /cannot be revoked/u);
  for (const status of ["candidate", "published", "stale", "revoked"] as const) {
    assert.throws(() => applyNarrativePatch(state, { op: "upsert_narrative", item: { ...deleted, status } }, NOW), /cannot transition/u);
  }
  assert.throws(() => applyNarrativePatch(state, { op: "replace_narrative", targetItemId: deleted.id,
    evolution: "supersede", item: { ...deleted, revision: 2, status: "published" } }, NOW), /not active/u);
  assert.deepEqual(invalidateNarrativeBySources(state, ["raw-1"], NOW), []);
  applyNarrativePatch(state, { op: "upsert_narrative", item: item({ id: "successor", status: "published", supersedes: deleted.id }) }, NOW);
  assert.deepEqual(state.items[0], before);
  assert.deepEqual(resolveCurrentRuleRefs(state, [{ itemId: deleted.id }], makeContext({ now: NOW })), []);
  assert.deepEqual(findNarrativeItems(state, undefined, undefined, NOW).map((entry) => entry.id), ["successor"]);
});

test("deleted records persist with evidence and remain inspectable while excluded from ordinary targets", async () => {
  const document = createEmptyMemoryDocument("user-1", NOW);
  document.units.push(makeUnit({ id: "raw-1", level: "raw" }));
  const deleted = item({ status: "deleted" });
  document.narrative.items.push(deleted);
  const snapshot = JSON.stringify(document);
  const restored = validateMemoryDocument(JSON.parse(snapshot), "user-1");
  assert.deepEqual(restored.narrative.items[0], deleted);
  assert.equal(restored.units[0]!.id, "raw-1");
  const context = makeContext({ now: NOW });
  assert.equal(isNarrativeItemEffective(deleted, context), false);
  assert.deepEqual(buildRoleCatalog(restored, context, 10), []);
  assert.deepEqual(buildRoleCatalog(restored, context, 10, true), []);
  const archive = await readMemoryArchive(restored, { view: "memories", status: "deleted" },
    { entityId: "user-1", spaceId: "plain", application: "coding", sessionId: "session-1", now: NOW });
  assert.equal((archive.memories as Array<{ id: string; status: string }>)[0]?.status, "deleted");
  assert.deepEqual(restored.narrative.items[0]!.sourceIds, ["raw-1"]);
  assert.equal(JSON.stringify(document), snapshot);
});

test("ordinary formation rejects a deleted target but permits an explicit new independent record", () => {
  const document = createEmptyMemoryDocument("user-1", NOW);
  document.units.push(makeUnit({ id: "raw-1", level: "raw" }));
  const deleted = item({ status: "deleted" });
  document.narrative.items.push(deleted);
  const proposal = { action: "new" as const, statement: deleted.statement, facet: deleted.facet,
    authority: "explicit" as const, basis: "explicit_statement" as const, scope: deleted.scope,
    exclusions: [], sourceIds: ["raw-1"], confidence: 0.9 };
  const context = makeContext({ now: NOW });
  for (const action of ["reinforce", "supersede", "reframe", "revoke"] as const) {
    const result = materializeNarrativeFormation(document, context, { ...proposal, action, targetItemId: deleted.id });
    assert.deepEqual(result.patches, []);
    assert.match(result.warnings.join(" "), /not active/u);
  }
  const result = materializeNarrativeFormation(document, context, proposal);
  assert.equal(result.item?.status, "published");
  assert.notEqual(result.item?.id, deleted.id);
  assert.equal(document.narrative.items[0]!.status, "deleted");
});

function item(overrides: Partial<NarrativeItem> = {}): NarrativeItem {
  return {
    id: "item",
    revision: 1,
    facet: "long_term_preference",
    statement: "Prefer concise answers",
    confidence: 0.9,
    authority: "explicit",
    sourceIds: ["raw-1"],
    supportingTaskIds: [],
    scope: "entity",
    status: "candidate",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: NOW - 100,
    updatedAt: NOW - 100,
    ...overrides,
  };
}
