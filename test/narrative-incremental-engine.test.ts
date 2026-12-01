import assert from "node:assert/strict";
import test from "node:test";
import { collectIncrementalImpact, type IncrementalDependency, type IncrementalReader } from "../src/protocol/narrative-incremental-engine.js";
import type { SpecRef } from "../src/protocol/narrative-spec-types.js";

const ref = (id: string): SpecRef => ({ kind: "story-node", id, revision: 1, hash: `sha256:${"a".repeat(64)}` });
const snapshot = { identity: { entityId: "e", spaceId: "s", taskId: "t" }, baseline: "b1", permissionVersion: "p1", indexVersion: "i1" };
const edge = (from: string, to: string): IncrementalDependency => ({ from: ref(from), to: ref(to), kind: "evidence" });
const budget = { maxNodes: 20, maxEdges: 20 };

function readerFor(edges: IncrementalDependency[], calls: string[] = []): IncrementalReader {
  return { async dependents(_snapshot, target, limit, cursor) {
    calls.push(target.id);
    const found = edges.filter((item) => item.to.id === target.id).sort((a, b) => a.from.id.localeCompare(b.from.id));
    const start = cursor ? Number(cursor) : 0;
    const page = found.slice(start, start + Math.min(1, limit));
    const next = start + page.length;
    return { status: "complete", edges: page, ...(next < found.length ? { nextCursor: String(next) } : {}) };
  } };
}

test("one shared change path traverses a diamond and cycles without depth cutoff", async () => {
  const dependencies = [edge("b", "a"), edge("c", "a"), edge("d", "b"), edge("d", "c"), edge("e", "d"), edge("b", "e")];
  const original = structuredClone(dependencies);
  const calls: string[] = [];
  const ordinary = await collectIncrementalImpact(snapshot, { operation: "add", seeds: [ref("a")] }, budget, readerFor(dependencies, calls));
  const historical = await collectIncrementalImpact(snapshot, { operation: "modify", seeds: [ref("a")] }, budget, readerFor([...dependencies].reverse()));
  assert.equal(ordinary.status, "complete");
  assert.deepEqual(ordinary.affected.map((r) => r.id), ["a", "b", "c", "d", "e"]);
  assert.deepEqual(ordinary, historical);
  assert.equal(ordinary.edges.length, 6);
  assert.ok(calls.length > 0);
  assert.deepEqual(dependencies, original);
  assert.equal(ordinary.costs.modelCalls, 0);
});

test("budget, stale index, denied and unknown never claim complete", async () => {
  const dependencies = [edge("b", "a"), edge("c", "b")];
  const partial = await collectIncrementalImpact(snapshot, { operation: "modify", seeds: [ref("a")] }, { maxNodes: 1, maxEdges: 5 }, readerFor(dependencies));
  assert.equal(partial.stopReason, "budget_exhausted");
  assert.deepEqual(partial.affected.map((r) => r.id), ["a"]);
  for (const status of ["denied", "stale", "unknown"] as const) {
    const result = await collectIncrementalImpact(snapshot, { operation: "modify", seeds: [ref("a")] }, budget, { dependents: async () => ({ status, edges: [edge("secret", "a")] }) });
    assert.equal(result.status, "incomplete");
    if (status === "denied" || status === "stale") assert.equal(JSON.stringify(result).includes("secret"), false);
  }
});

test("an invalid reverse edge or repeating cursor is never accepted as complete", async () => {
  const wrong = await collectIncrementalImpact(snapshot, { operation: "modify", seeds: [ref("a")] }, budget, { dependents: async () => ({ status: "complete", edges: [edge("b", "other")] }) });
  assert.equal(wrong.stopReason, "stale");
  const repeated = await collectIncrementalImpact(snapshot, { operation: "modify", seeds: [ref("a")] }, budget, { dependents: async () => ({ status: "complete", edges: [], nextCursor: "same" }) });
  assert.equal(repeated.stopReason, "stale");
});
