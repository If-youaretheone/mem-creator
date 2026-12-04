import assert from "node:assert/strict";
import test from "node:test";
import { parseNarrativeDependencies } from "../src/protocol/narrative-dependency-input.js";
import { NarrativeContractError } from "../src/protocol/narrative-model-contract.js";
import { collectIncrementalImpact, incrementalSnapshotKey, planChange, type ChangeReader, type IncrementalReview } from "../src/protocol/narrative-incremental-engine.js";
import { baseComponents, compile, identity, options, ref } from "./narrative-spec-fixtures.js";

const materials = () => [
  { ref: ref("a"), text: "旧依据：样例通过可以验收生产。修订：生产验收必须有生产通过证据。" },
  { ref: ref("b"), text: "依据a及样例通过，得出当前生产已可验收。生产实际尚未验证。" },
  { ref: ref("c"), text: "依据b生产可验收的结论，建议今晚发布生产。" },
  { ref: ref("d"), text: "已发生的历史事实：团队昨天讨论过c的今晚发布建议。记录这件事不表示现在赞成发布。" },
  { ref: ref("e"), text: "独立约定：日志采用JSON。" },
  { ref: ref("f"), text: "独立配置：监控采样每分钟一次。" },
];
const declarations = () => materials().map((m, i) => ({ id: m.ref.id, dependsOn: i > 0 && i < 4
  ? [{ id: materials()[i - 1]!.ref.id, kind: i === 1 ? "constraint" : i === 2 ? "causal" : "evidence", support: [{ sourceId: m.ref.id, quote: m.text }] }] : [] }));
const contractError = (e: unknown) => e instanceof NarrativeContractError;

test("self-declared dependencies deterministically build B's from-depends-on-to convention and reverse index", () => {
  const candidate = parseNarrativeDependencies(declarations(), materials());
  assert.equal(candidate.status, "candidate");
  assert.deepEqual(candidate.records.map(({ edge }) => `${edge.from.id}->${edge.to.id}`).sort(), ["b->a", "c->b", "d->c"]);
  assert.deepEqual(candidate.dependencies(ref("b")).map((e) => e.to.id), ["a"]);
  assert.deepEqual(candidate.dependents(ref("a")).map((e) => e.from.id), ["b"]);
  assert.deepEqual(candidate.dependents(ref("e")), []);
  assert.equal("complete" in candidate, false);
  assert.equal("approved" in candidate, false);
  assert.equal("excluded" in candidate, false);
  assert.deepEqual(parseNarrativeDependencies(declarations().reverse(), materials().reverse()).records, candidate.records);
});

test("candidate lookups are pinned to supplied versions and isolated from caller mutation", () => {
  const input = materials();
  const candidate = parseNarrativeDependencies(declarations(), input);
  input[0]!.ref.revision = 99;
  candidate.records[0]!.edge.to.id = "mutated";
  candidate.scopeRefs[0]!.revision = 77;
  candidate.dependents(ref("a"))[0]!.from.id = "mutated-again";
  assert.equal(candidate.dependents(ref("a"))[0]!.from.id, "b");
  assert.throws(() => candidate.dependencies(ref("a", 2)), contractError);
  assert.throws(() => candidate.dependencies({ ...ref("a"), hash: ref("b").hash }), contractError);
  assert.throws(() => candidate.dependencies(ref("outside")), contractError);
});

const malformed: { name: string; change: (r: any[]) => void }[] = [
  { name: "missing explicit empty dependencies", change: (r) => { delete r[0].dependsOn; } },
  { name: "missing supplied node", change: (r) => { r.pop(); } },
  { name: "duplicate node", change: (r) => { r.push(r[0]); } },
  { name: "invented dependent", change: (r) => { r[0].id = "outside"; } },
  { name: "invented dependency", change: (r) => { r[1].dependsOn[0].id = "outside"; } },
  { name: "duplicate edge", change: (r) => { r[1].dependsOn.push(r[1].dependsOn[0]); } },
  { name: "no supporting source", change: (r) => { r[1].dependsOn[0].support = []; } },
  { name: "invented quote", change: (r) => { r[1].dependsOn[0].support[0].quote = "not in the text"; } },
  { name: "invented source ID", change: (r) => { r[1].dependsOn[0].support[0].sourceId = "outside"; } },
  { name: "only cites dependency not dependent", change: (r) => { r[1].dependsOn[0].support = [{ sourceId: "a", quote: materials()[0]!.text }]; } },
  { name: "model completeness assertion", change: (r) => { r[1].complete = true; } },
];
for (const c of malformed) test(`dependency input rejects ${c.name}`, () => {
  const raw = declarations(); c.change(raw);
  assert.throws(() => parseNarrativeDependencies(raw, materials()), contractError);
});

test("legacy or reversed from/to output is rejected rather than silently repaired", () => {
  const legacy = [{ from: "a", to: "b", kind: "constraint" }, { from: "b", to: "c", kind: "causal" }, { from: "c", to: "d", kind: "evidence" }];
  const before = structuredClone(legacy);
  assert.throws(() => parseNarrativeDependencies(legacy, materials()), contractError);
  assert.deepEqual(legacy, before);
});

test("an exact quote validates provenance, not the truth of its claimed dependency", () => {
  const raw = declarations(); raw[1]!.dependsOn[0]!.id = "e";
  const candidate = parseNarrativeDependencies(raw, materials());
  assert.equal(candidate.status, "candidate");
  assert.equal(candidate.dependencies(ref("b"))[0]!.to.id, "e");
  // A trusted semantic/scope review is still needed; the parser must not certify this claim.
  assert.equal("verifyReview" in candidate, false);
});

test("cycles remain explicit candidates; the existing bounded B traversal handles them", async () => {
  const input = [{ ref: ref("a"), text: "a depends on b" }, { ref: ref("b"), text: "b depends on a" }];
  const candidate = parseNarrativeDependencies(input.map((n, i) => ({ id: n.ref.id,
    dependsOn: [{ id: input[1 - i]!.ref.id, kind: "evidence", support: [{ sourceId: n.ref.id, quote: n.text }] }] })), input);
  const snapshot = { identity, baseline: "b1", permissionVersion: "p1", indexVersion: "i1" };
  const result = await collectIncrementalImpact(snapshot, { operation: "modify", seeds: [ref("a")] }, { maxNodes: 3, maxEdges: 3 }, {
    // Fixture reviewed scope only, never an automatic parser completeness claim.
    dependents: async (_s, target) => ({ status: "complete", edges: candidate.dependents(target) }),
  });
  assert.equal(result.status, "complete");
  assert.deepEqual(result.affected.map((r) => r.id), ["a", "b"]);
});

test("candidate indexes reuse B's revision path with scoped fixture reviews, preserve history and avoid unrelated bodies", async () => {
  const candidate = parseNarrativeDependencies(declarations(), materials());
  const executable = await compile(baseComponents());
  const evaluation = options(executable);
  const snapshot = { identity, baseline: "b1", permissionVersion: "p1", indexVersion: "i1" };
  const snapshotKey = incrementalSnapshotKey(snapshot);
  const judged: string[] = [], bodies: string[] = [];
  const approved = new WeakSet<object>();
  const reader: ChangeReader = {
    dependents: async (_s, target) => ({ status: "complete", snapshotKey, edges: candidate.dependents(target) }),
    dependencies: async (_s, target) => ({ status: "complete", snapshotKey, edges: candidate.dependencies(target) }),
    directory: async (_s, target) => ({ status: "complete", snapshotKey, value: { ref: target, identity, state: target.id === "d" ? "historical" : "current", bodyBytes: 200 } }),
    judgment: async (_s, target, inputHash) => {
      judged.push(target.id);
      const review: IncrementalReview = { inputHash, outcome: target.id === "d" ? "unchanged" : "changed", refs: [ref(target.id)], ...(target.id === "d" ? {} : { changedFields: ["meaning"] }) };
      approved.add(review);
      return { status: "complete", snapshotKey, value: { requiresBody: false, review } };
    },
    body: async (_s, target) => { bodies.push(target.id); return { status: "unknown", snapshotKey }; },
    verifyReview: (_s, _target, review) => approved.has(review), verifyIsolation: () => false,
  };
  const change = { operation: "modify" as const, seeds: [ref("a")] };
  const impact = await collectIncrementalImpact(snapshot, change, { maxNodes: 12, maxEdges: 12 }, reader);
  const plan = await planChange(snapshot, change, { executable, options: evaluation }, { maxNodes: 12, maxEdges: 12, maxReads: 100, maxBytes: 100000, maxElapsedMs: 10000 }, reader);
  assert.equal(impact.status, "complete");
  assert.equal(plan.status, "complete");
  assert.deepEqual(impact.affected.map((r) => r.id), ["a", "b", "c", "d"]);
  assert.ok(plan.affected.some((r) => r.ref.id === "d" && r.outcome === "unchanged"));
  assert.ok(!judged.some((id) => id === "e" || id === "f"));
  assert.deepEqual(bodies, []);
  assert.equal(plan.costs.modelCalls, 0);
  const unreviewed = await planChange(snapshot, change, { executable, options: evaluation }, { maxNodes: 12, maxEdges: 12, maxReads: 100, maxBytes: 100000, maxElapsedMs: 10000 }, { ...reader, verifyReview: () => false });
  assert.equal(unreviewed.status, "incomplete");
  const unknown = await collectIncrementalImpact(snapshot, change, { maxNodes: 12, maxEdges: 12 }, { dependents: async () => ({ status: "unknown", edges: [] }) });
  assert.equal(unknown.status, "incomplete");
});
