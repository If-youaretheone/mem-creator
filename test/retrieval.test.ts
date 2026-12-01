import assert from "node:assert/strict";
import test from "node:test";

import {
  filterByScope,
  normalizeQuery,
  selectEvidence,
} from "../src/core/retrieval.js";
import { makeUnit } from "./helpers.js";

test("normalizeQuery emits English words and Chinese bigrams", () => {
  assert.deepEqual(normalizeQuery("TypeScript 缓存命中"), ["typescript", "缓存", "存命", "命中"]);
});

test("scope filtering keeps entity memory across sessions but isolates session memory", () => {
  const global = makeUnit({ id: "mu_global", scope: "entity", sessionId: "old-session" });
  const current = makeUnit({
    id: "mu_current",
    scope: "session",
    scopeId: "current-session",
    sessionId: "current-session",
  });
  const other = makeUnit({
    id: "mu_other",
    scope: "session",
    scopeId: "other-session",
    sessionId: "other-session",
  });

  const result = filterByScope([global, current, other], {
    application: "coding",
    sessionId: "current-session",
    now: 1_700_000_000_001,
  });
  assert.deepEqual(result.map((unit) => unit.id), ["mu_global", "mu_current"]);
});

test("retrieval excludes expired and stale units and ranks exact text first", () => {
  const now = 2_000;
  const exact = makeUnit({ id: "mu_exact", content: "Use pnpm for package installs", updatedAt: 100 });
  const partial = makeUnit({ id: "mu_partial", content: "pnpm workspace", updatedAt: 1_900 });
  const stale = makeUnit({ id: "mu_stale", content: "Use pnpm", status: "stale" });
  const expired = makeUnit({ id: "mu_expired", content: "Use pnpm", expiresAt: now });

  const result = selectEvidence([partial, stale, exact, expired], { text: "use pnpm", now }, 10);
  assert.deepEqual(result.map((unit) => unit.id), ["mu_exact", "mu_partial"]);
});

test("task scoped memories do not cross task boundaries", () => {
  const taskA = makeUnit({ id: "mu_a", scope: "task", scopeId: "task-a", taskId: "task-a" });
  const taskB = makeUnit({ id: "mu_b", scope: "task", scopeId: "task-b", taskId: "task-b" });
  const result = filterByScope([taskA, taskB], { taskId: "task-a" });
  assert.deepEqual(result.map((unit) => unit.id), ["mu_a"]);
});

test("raw observations require an explicit retrieval opt-in", () => {
  const raw = makeUnit({ id: "mu_raw", level: "raw", content: "historical detail" });
  assert.equal(selectEvidence([raw], { text: "historical" }).length, 0);
  assert.equal(selectEvidence([raw], { text: "historical", includeRaw: true }).length, 1);
});
