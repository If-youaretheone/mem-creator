import assert from "node:assert/strict";
import test from "node:test";

import { MemoryEngine } from "../src/core/MemoryEngine.js";
import { applyNarrativePatch } from "../src/core/narrative.js";
import {
  NARRATIVE_ROLE_POLICIES,
  assertNarrativeItemReplacement,
  definitionalExclusions,
  isNarrativeItemEffective,
  publishNarrativeItem,
  revokeNarrativeItem,
} from "../src/core/narrative-roles.js";
import type { NarrativeItem, TaskState } from "../src/core/types.js";
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { createEmptyMemoryDocument } from "../src/storage/schema.js";
import { makeContext, makeUnit } from "./helpers.js";

test("the five semantic roles are one policy-governed kernel", () => {
  assert.deepEqual(
    Object.values(NARRATIVE_ROLE_POLICIES).map((policy) => [policy.level, policy.facet]),
    [
      ["L1", "long_term_preference"],
      ["L2", "stage_state"],
      ["L3", "task_domain"],
      ["L4", "transfer_preference"],
      ["L5", "negative_constraint"],
    ],
  );
  assert.deepEqual(NARRATIVE_ROLE_POLICIES.task_domain.allowedScopes, ["task"]);
  assert.equal(NARRATIVE_ROLE_POLICIES.stage_state.requiresExpiryForPublication, true);
  assert.equal(NARRATIVE_ROLE_POLICIES.transfer_preference.inferredPublicationTaskCount, 2);
});

test("candidate cognition is retained without acquiring publication side effects", () => {
  const stageCandidate = item({ facet: "stage_state", scope: "task" });
  const transferCandidate = item({
    facet: "transfer_preference",
    authority: "inferred",
    supportingTaskIds: ["task-1"],
  });

  assert.doesNotThrow(() => applyNarrativePatch(stateWithTasks(), {
    op: "upsert_narrative",
    item: stageCandidate,
  }, NOW));
  assert.throws(() => publishNarrativeItem(stageCandidate, NOW), /cannot be published/u);
  assert.throws(() => publishNarrativeItem(transferCandidate, NOW), /at least 2 tasks/u);
});

test("shared draft revision cannot silently clear a user adoption hold", () => {
  const before = item({ adoptionHold: { reason: "先留着，会上再定", sourceIds: ["raw-origin"] } });
  const next = { ...before, statement: "Remaining part of the draft", revision: (before.revision ?? 1) + 1 };
  assert.doesNotThrow(() => assertNarrativeItemReplacement(before, next, "supersede", stateWithTasks()));
  assert.throws(() => assertNarrativeItemReplacement(before, { ...next, adoptionHold: undefined }, "supersede", stateWithTasks()), /adoption hold/u);
});

test("L2 publication requires a TTL and expires deterministically", () => {
  const published = publishNarrativeItem(item({
    facet: "stage_state",
    scope: "application",
    scopeId: "coding",
    expiresAt: NOW + 1_000,
  }), NOW);
  assert.equal(isNarrativeItemEffective(published, makeContext({ now: NOW + 999 })), true);
  assert.equal(isNarrativeItemEffective(published, makeContext({ now: NOW + 1_000 })), false);
});

test("L3 publication binds to one task and freezes when that task closes", () => {
  const task = makeTask();
  const published = publishNarrativeItem(item({
    facet: "task_domain",
    scope: "task",
    scopeId: task.id,
    supportingTaskIds: [task.id],
  }), NOW);
  const context = makeContext({ taskId: task.id, now: NOW });
  assert.equal(isNarrativeItemEffective(published, context, [task]), true);
  assert.equal(isNarrativeItemEffective(published, context, [{ ...task, status: "completed" }]), false);
  assert.equal(isNarrativeItemEffective(published, makeContext({ taskId: "other", now: NOW }), [task]), false);
});

test("inferred L4 needs multiple task evidence while explicit L4 does not", () => {
  assert.throws(
    () => publishNarrativeItem(item({
      facet: "transfer_preference",
      authority: "inferred",
      supportingTaskIds: ["task-1", "task-1"],
    }), NOW),
    /at least 2 tasks/u,
  );
  assert.doesNotThrow(() => publishNarrativeItem(item({
    facet: "transfer_preference",
    authority: "inferred",
    supportingTaskIds: ["task-1", "task-2"],
  }), NOW));
  assert.doesNotThrow(() => publishNarrativeItem(item({
    facet: "transfer_preference",
    authority: "explicit",
  }), NOW));
});

test("definition negation stays attached to its assertion and is not materialized as L5", () => {
  const preference = publishNarrativeItem(item({
    facet: "long_term_preference",
    statement: "Prefer concise answers",
    exclusions: [{
      kind: "definitional",
      statement: "Avoid unnecessary verbosity",
      axis: "answer_detail",
    }],
  }), NOW);
  assert.deepEqual(definitionalExclusions(preference), ["Avoid unnecessary verbosity"]);
  assert.equal(preference.facet, "long_term_preference");
});

test("L5 can be revoked without deleting its evidence or changing its statement", () => {
  const constraint = publishNarrativeItem(item({
    facet: "negative_constraint",
    statement: "Do not use metaphors",
  }), NOW);
  const revoked = revokeNarrativeItem(constraint, NOW + 1);
  assert.equal(revoked.status, "revoked");
  assert.equal(revoked.revokedAt, NOW + 1);
  assert.deepEqual(revoked.sourceIds, constraint.sourceIds);
  assert.equal(revoked.statement, constraint.statement);
});

test("publishing a replacement stales only the targeted version", () => {
  const state = stateWithTasks();
  const original = publishNarrativeItem(item({ id: "original" }), NOW);
  const unrelated = publishNarrativeItem(item({ id: "unrelated", statement: "Prefer direct answers" }), NOW);
  applyNarrativePatch(state, { op: "upsert_narrative", item: original }, NOW);
  applyNarrativePatch(state, { op: "upsert_narrative", item: unrelated }, NOW);
  const replacement = publishNarrativeItem(item({
    id: "replacement",
    statement: "Prefer concise answers unless detail is requested",
    supersedes: original.id,
  }), NOW + 1);
  applyNarrativePatch(state, { op: "upsert_narrative", item: replacement }, NOW + 1);

  assert.equal(state.items.find((candidate) => candidate.id === original.id)?.status, "stale");
  assert.equal(state.items.find((candidate) => candidate.id === unrelated.id)?.status, "published");
  assert.equal(state.items.find((candidate) => candidate.id === replacement.id)?.status, "published");
});

test("MemoryEngine exposes only published effective roles to a normal Prompt view", () => {
  const document = createEmptyMemoryDocument("user-1", NOW);
  const raw = makeUnit({ id: "raw-role", level: "raw", sourceIds: ["observation-role"] });
  document.units.push(raw);
  const published = publishNarrativeItem(item({ id: "published", sourceIds: [raw.id] }), NOW);
  const candidate = item({ id: "candidate", statement: "Unconfirmed preference", sourceIds: [raw.id] });
  const engine = new MemoryEngine(new JsonFileStore("unused-role-test"), { now: () => NOW });
  engine.applyPatches(document, [
    { op: "upsert_narrative", item: published },
    { op: "upsert_narrative", item: candidate },
  ]);

  const view = engine.buildView(document, {
    context: makeContext({ now: NOW }),
    queries: [],
    visibleSourceIds: [],
  });
  assert.deepEqual(view.narrative.map((entry) => entry.id), [published.id]);
});

const NOW = 1_700_000_000_000;

function item(overrides: Partial<NarrativeItem> = {}): NarrativeItem {
  return {
    id: "candidate-role",
    facet: "long_term_preference",
    statement: "Prefer concise answers",
    confidence: 0.9,
    authority: "inferred",
    sourceIds: ["source-1"],
    supportingTaskIds: [],
    scope: "entity",
    status: "candidate",
    exclusions: [],
    evidenceStatus: "aligned",
    createdAt: NOW,
    updatedAt: NOW,
    ...overrides,
  };
}

function makeTask(overrides: Partial<TaskState> = {}): TaskState {
  return {
    id: "task-1",
    application: "coding",
    title: "Role task",
    status: "active",
    narrativeRole: "mainline",
    summary: "Testing role memory",
    epochId: "epoch-1",
    sourceIds: ["source-1"],
    updatedAt: NOW,
    ...overrides,
  };
}

function stateWithTasks() {
  const document = createEmptyMemoryDocument("user-1", NOW);
  document.narrative.tasks.push(makeTask(), makeTask({ id: "task-2", epochId: "epoch-2" }));
  return document.narrative;
}
