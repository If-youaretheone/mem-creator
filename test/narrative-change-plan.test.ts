import assert from "node:assert/strict";
import test from "node:test";
import { incrementalSnapshotKey, planChange, type ChangeBudget, type ChangeReader, type ChangeTarget, type IncrementalChange, type IncrementalDependency, type IncrementalReview, type IncrementalSnapshot } from "../src/protocol/narrative-incremental-engine.js";
import { baseComponents, compile, identity, known, options, ref } from "./narrative-spec-fixtures.js";
import { hashSpecJson } from "../src/protocol/narrative-spec-hash.js";

const snapshot: IncrementalSnapshot = { identity, baseline: "b1", permissionVersion: "p1", indexVersion: "i1" };
const budget: ChangeBudget = { maxNodes: 100, maxEdges: 200, maxReads: 500, maxBytes: 1000000, maxElapsedMs: 10000 };
const edge = (from: string, to: string): IncrementalDependency => ({ from: ref(from), to: ref(to), kind: "evidence" });
const change = (operation: IncrementalChange["operation"] = "modify"): IncrementalChange => ({ operation, seeds: [ref("a")] });
async function target(): Promise<ChangeTarget> { const executable = await compile(baseComponents()); return { executable, options: options(executable) }; }
function readerFor(edges: IncrementalDependency[], config: { unchanged?: string[]; bodies?: string[]; invalid?: string[]; fields?: Record<string, string[]>; outputs?: Record<string, IncrementalReview["outputFacts"]> } = {}) {
  const calls = { directory: [] as string[], reverse: [] as string[], forward: [] as string[], judgment: [] as string[], body: [] as string[], hashes: new Map<string, string>() };
  const approved = new WeakSet<object>();
  const review = (id: string, inputHash: IncrementalReview["inputHash"]): IncrementalReview => {
    const value: IncrementalReview = { inputHash, outcome: config.invalid?.includes(id) ? "invalid" : config.unchanged?.includes(id) ? "unchanged" : "changed", refs: [ref(`review-${id}`)], ...(config.fields?.[id] ? { changedFields: config.fields[id] } : {}), ...(config.outputs?.[id] ? { outputFacts: config.outputs[id] } : {}) };
    approved.add(value); return value;
  };
  const reader: ChangeReader = {
    async directory(s, node) { calls.directory.push(node.id); return { status: "complete", snapshotKey: incrementalSnapshotKey(s), value: { ref: node, identity: s.identity, state: "current", bodyBytes: 1000 } }; },
    async dependents(s, node, limit, cursor) {
      calls.reverse.push(node.id);
      const found = edges.filter((e) => e.to.id === node.id); const offset = cursor ? Number(cursor) : 0;
      const page = found.slice(offset, offset + Math.min(limit, 2)); const end = offset + page.length;
      return { status: "complete", snapshotKey: incrementalSnapshotKey(s), edges: page, ...(end < found.length ? { nextCursor: String(end) } : {}) };
    },
    async dependencies(s, node, limit, cursor) {
      calls.forward.push(node.id);
      const found = edges.filter((e) => e.from.id === node.id); const offset = cursor ? Number(cursor) : 0;
      const page = found.slice(offset, offset + Math.min(limit, 2)); const end = offset + page.length;
      return { status: "complete", snapshotKey: incrementalSnapshotKey(s), edges: page, ...(end < found.length ? { nextCursor: String(end) } : {}) };
    },
    async judgment(s, node, inputHash) {
      calls.judgment.push(node.id); calls.hashes.set(node.id, inputHash);
      const needsBody = config.bodies?.includes(node.id) === true;
      return { status: "complete", snapshotKey: incrementalSnapshotKey(s), value: { requiresBody: needsBody, ...(!needsBody ? { review: review(node.id, inputHash) } : {}) } };
    },
    async body(s, node, inputHash) { calls.body.push(node.id); return { status: "complete", snapshotKey: incrementalSnapshotKey(s), value: { text: "Full source only when judgment was insufficient", review: review(node.id, inputHash) } }; },
    verifyReview(_s, _node, value) { return approved.has(value); },
    verifyIsolation(_s, value) { return edges.includes(value); },
  };
  return { reader, calls };
}

test("daily additions and equivalent historical changes use the same multi-layer propagation at prediction depth one", async () => {
  const edges = [edge("b", "a"), edge("c", "b"), edge("d", "c")]; const t = await target();
  const first = readerFor(edges); const second = readerFor([...edges].reverse());
  const daily = await planChange(snapshot, change("add"), t, budget, first.reader);
  const historical = await planChange(snapshot, change("modify"), t, budget, second.reader);
  for (const result of [daily, historical]) {
    assert.equal(result.status, "complete", JSON.stringify(result)); assert.equal(result.next?.status, "action"); assert.equal(result.next?.depth, 1);
    assert.equal(result.propagationStopReason, "complete"); assert.equal(result.predictionStopReason, "converged");
    assert.deepEqual(result.affected.map((n) => n.ref.id), ["a", "b", "c", "d"]);
    assert.equal(result.costs.bodyReads, 0); assert.equal(result.costs.judgmentReads, 3);
    assert.equal(result.costs.nodes, 4); assert.equal(result.costs.edges, 3);
    assert.equal(result.costs.modelCalls + result.costs.inputTokens + result.costs.outputTokens, 0);
    assert.equal(result.costs.physicalReads, null);
    assert.ok(result.costs.directoryBytes > 0 && result.costs.relationBytes > 0 && result.costs.judgmentBytes > 0);
  }
  assert.deepEqual(daily.affected, historical.affected); assert.deepEqual(first.calls.judgment, second.calls.judgment);
});

test("diamond paths merge before review; a direct path overrides an unchanged intermediate path", async () => {
  const edges = [edge("b", "a"), edge("c", "b"), edge("c", "a"), edge("d", "b")];
  const { reader, calls } = readerFor(edges, { unchanged: ["b"] });
  const result = await planChange(snapshot, change(), await target(), budget, reader);
  assert.equal(result.status, "complete");
  assert.deepEqual(calls.judgment, ["b", "c"]); // d is safely cut off; c has an independent changed input.
  assert.equal(result.affected.find((r) => r.ref.id === "d")?.outcome, "unchanged");
  assert.equal(calls.judgment.filter((id) => id === "c").length, 1);
  const diamond = readerFor([edge("b", "a"), edge("c", "a"), edge("d", "b"), edge("d", "c")]);
  const all = await planChange(snapshot, change(), await target(), budget, diamond.reader);
  assert.equal(all.status, "complete"); assert.deepEqual(diamond.calls.judgment, ["b", "c", "d"]);
});

test("confirmed field isolation screens at relation level; summaries and unsigned claims cannot exclude", async () => {
  const isolated = { ...edge("b", "a"), usesFields: { fields: ["amount"], complete: true, refs: [ref("coverage")] } };
  const input = { ...change(), details: [{ target: ref("a"), fields: ["title"], sources: [ref("correction")] }] };
  const fixture = readerFor([isolated]);
  const result = await planChange(snapshot, input, await target(), budget, fixture.reader);
  assert.equal(result.status, "complete"); assert.deepEqual(fixture.calls.directory, ["a"]); assert.equal(result.costs.judgmentReads, 0);
  const unsigned = readerFor([isolated]); unsigned.reader.verifyIsolation = () => false;
  const conservative = await planChange(snapshot, input, await target(), budget, unsigned.reader);
  assert.equal(conservative.status, "complete"); assert.deepEqual(unsigned.calls.judgment, ["b"]);
  const unknown = readerFor([{ ...isolated, usesFields: { ...isolated.usesFields, complete: false } }]);
  await planChange(snapshot, input, await target(), budget, unknown.reader);
  assert.deepEqual(unknown.calls.judgment, ["b"]);
});

test("judgment is read first, then only the necessary body; candidate facts feed the next step without writing", async () => {
  const t = await target(); t.factBindings = { ready: ref("b") };
  const fixture = readerFor([edge("b", "a"), edge("c", "b")], { bodies: ["b"], outputs: { b: { ready: known(false, "new-evidence") } } });
  const original = structuredClone(t.options.facts);
  const result = await planChange(snapshot, change(), t, budget, fixture.reader);
  assert.equal(result.status, "complete"); assert.equal(result.next?.status, "pending");
  assert.deepEqual(fixture.calls.body, ["b"]); assert.equal(result.costs.bodyReads, 1); assert.ok(result.costs.bodyBytes > 0);
  assert.deepEqual(t.options.facts, original);
  const missing = readerFor([edge("b", "a")]);
  assert.equal((await planChange(snapshot, change(), t, budget, missing.reader)).propagationStopReason, "changed_target_fact_requires_mapping");
});

test("cycles, invalid bases, unverified or stale reviews stop propagation and suppress prediction", async () => {
  const cyclic = readerFor([edge("b", "a"), edge("c", "b"), edge("b", "c")]);
  const cycle = await planChange(snapshot, change(), await target(), budget, cyclic.reader);
  assert.equal(cycle.propagationStopReason, "cyclic_dependencies_require_review"); assert.equal(cycle.next, undefined); assert.equal(cycle.status, "incomplete"); assert.deepEqual(cyclic.calls.judgment, []);
  assert.deepEqual(cycle.unprocessed.map((r) => r.id), ["b", "c"]);
  const invalid = readerFor([edge("b", "a")], { invalid: ["b"] });
  const bad = await planChange(snapshot, change(), await target(), budget, invalid.reader);
  assert.equal(bad.propagationStopReason, "invalid_basis"); assert.equal(bad.next, undefined);
  for (const verify of [false, true]) {
    const fixture = readerFor([edge("b", "a")]);
    if (!verify) fixture.reader.verifyReview = () => false;
    else fixture.reader.judgment = async (s) => ({ status: "complete", snapshotKey: incrementalSnapshotKey(s), value: { requiresBody: false, review: { inputHash: hashSpecJson("old-input"), outcome: "unchanged", refs: [ref("old")] } } });
    const result = await planChange(snapshot, change(), await target(), budget, fixture.reader);
    assert.equal(result.propagationStopReason, "semantic_review_required"); assert.equal(result.next, undefined);
  }
});

test("unknown, denied, cross-scope and stale indices do not leak payloads or act like no dependency", async () => {
  for (const status of ["unknown", "denied", "stale"] as const) {
    const fixture = readerFor([]);
    fixture.reader.dependents = async (s) => ({ status, snapshotKey: incrementalSnapshotKey(s), edges: [edge("secret-node", "a")], nextCursor: "private-cursor" });
    const result = await planChange(snapshot, change(), await target(), budget, fixture.reader);
    assert.equal(result.status, "incomplete"); assert.equal(result.next, undefined); assert.equal(JSON.stringify(result).includes("secret-node"), false);
    assert.equal(JSON.stringify(result).includes("private-cursor"), false);
  }
  const stale = readerFor([]); stale.reader.dependents = async () => ({ status: "complete", snapshotKey: hashSpecJson("old-snapshot"), edges: [] });
  assert.equal((await planChange(snapshot, change(), await target(), budget, stale.reader)).propagationStopReason, "stale_reader_snapshot");
  const cross = readerFor([]); cross.reader.directory = async (s, node) => ({ status: "complete", snapshotKey: incrementalSnapshotKey(s), value: { ref: node, identity: { ...identity, entityId: "other" }, state: "current", bodyBytes: 0 } });
  assert.equal((await planChange(snapshot, change(), await target(), budget, cross.reader)).propagationStopReason, "invalid_directory");
  const denied = readerFor([]); const t = await target(); t.options.authorization.canEvaluate = false;
  assert.equal((await planChange(snapshot, change(), t, budget, denied.reader)).propagationStopReason, "authorization_required"); assert.deepEqual(denied.calls.directory, []);
});

test("all traversal and disclosure budgets, cancellation and paging faults remain incomplete", async () => {
  for (const [field, limit, reason] of [["maxNodes", 0, "budget_exhausted"], ["maxEdges", 0, "budget_exhausted"], ["maxReads", 0, "read_budget"], ["maxBytes", 0, "byte_budget"], ["maxElapsedMs", 0, "time_budget"]] as const) {
    const fixture = readerFor([edge("b", "a")]);
    const result = await planChange(snapshot, change(), await target(), { ...budget, [field]: limit }, fixture.reader);
    assert.equal(result.status, "incomplete", field); assert.equal(result.propagationStopReason, reason, field); assert.equal(result.next, undefined);
  }
  const aborted = await target(); const controller = new AbortController(); controller.abort(); aborted.options.signal = controller.signal;
  assert.equal((await planChange(snapshot, change(), aborted, budget, readerFor([]).reader)).propagationStopReason, "aborted");
  const cursor = readerFor([]); cursor.reader.dependents = async (s) => ({ status: "complete", snapshotKey: incrementalSnapshotKey(s), edges: [], nextCursor: "same" });
  assert.equal((await planChange(snapshot, change(), await target(), budget, cursor.reader)).propagationStopReason, "stale");
  const mismatch = readerFor([edge("b", "a")]); mismatch.reader.dependencies = async (s) => ({ status: "complete", snapshotKey: incrementalSnapshotKey(s), edges: [] });
  assert.equal((await planChange(snapshot, change(), await target(), budget, mismatch.reader)).propagationStopReason, "inconsistent_forward_index");
});

test("empty change solves the current step without graph reads; old target snapshots do not run", async () => {
  const fixture = readerFor([]); const t = await target();
  const result = await planChange(snapshot, { operation: "none", seeds: [] }, t, budget, fixture.reader);
  assert.equal(result.status, "complete"); assert.equal(result.next?.depth, 1); assert.equal(result.costs.indexReads, 0);
  assert.deepEqual(fixture.calls.directory, []);
  assert.equal((await planChange({ ...snapshot, baseline: "b2" }, change(), t, budget, fixture.reader)).propagationStopReason, "stale_target_snapshot");
  assert.equal((await planChange({ ...snapshot, permissionVersion: "p2" }, change(), t, budget, fixture.reader)).status, "incomplete");
});

test("independent replays preserve outputs and paths; incremental reviews match a full known-dependency check", async () => {
  const edges = [edge("b", "a"), edge("c", "a"), edge("d", "b"), edge("d", "c"), edge("e", "d")];
  const t = await target(); let first;
  for (let i = 0; i < 6; i++) {
    const fixture = readerFor(i % 2 ? [...edges].reverse() : edges);
    const result = await planChange(snapshot, change(), t, budget, fixture.reader);
    assert.equal(result.status, "complete");
    assert.deepEqual(result.affected.map((a) => a.ref.id), ["a", "b", "c", "d", "e"]);
    const normalized = { affected: result.affected, next: result.next, calls: fixture.calls.judgment };
    if (first) assert.deepEqual(normalized, first); else first = normalized;
  }
});

test("cycles through a changed seed cannot be treated as an acyclic new baseline", async () => {
  for (const edges of [[edge("b", "a"), edge("a", "b")], [edge("a", "a")]]) {
    const fixture = readerFor(edges);
    const result = await planChange(snapshot, change(), await target(), budget, fixture.reader);
    assert.equal(result.propagationStopReason, "cyclic_dependencies_require_review");
    assert.equal(result.next, undefined);
    assert.ok(result.unprocessed.some((ref) => ref.id === "a"));
    assert.deepEqual(fixture.calls.judgment, []);
  }
});

test("interrupted disclosure preserves all discovered unreviewed nodes and bound reader faults propagate", async () => {
  for (const limits of [{ maxNodes: 1 }, { maxReads: 2 }]) {
    const fixture = readerFor([edge("b", "a")]);
    const result = await planChange(snapshot, change(), await target(), { ...budget, ...limits }, fixture.reader);
    assert.equal(result.status, "incomplete");
    assert.deepEqual(result.unprocessed.map((ref) => ref.id), ["a", "b"]);
    assert.equal(result.costs.nodes, 1);
    assert.equal(result.next, undefined);
  }
  const pages = readerFor([]); let cursor = 0;
  pages.reader.dependents = async (s) => ({ status: "complete", snapshotKey: incrementalSnapshotKey(s), edges: [], nextCursor: String(++cursor) });
  const bounded = await planChange(snapshot, change(), await target(), { ...budget, maxPages: 2 }, pages.reader);
  assert.equal(bounded.status, "incomplete"); assert.equal(bounded.costs.relationReads, 2);
  const fixture = readerFor([]);
  fixture.reader.directory = async () => { throw new Error("reader failure"); };
  const t = await target();
  await assert.rejects(planChange(snapshot, change(), t, budget, fixture.reader), /reader failure/u);
});

test("changed seed evidence requires a trusted new fact mapping; conflicting updates never use last writer", async () => {
  const t = await target(); t.options.facts = { ready: known(true, "a") };
  const missing = await planChange(snapshot, change(), t, budget, readerFor([]).reader);
  assert.equal(missing.propagationStopReason, "changed_target_fact_requires_mapping"); assert.equal(missing.next, undefined);
  for (const operation of ["add", "modify"] as const) {
    const fixture = readerFor([], { outputs: { a: { ready: known(false, "replacement") } } });
    const mapped = await planChange(snapshot, change(operation), t, budget, fixture.reader);
    assert.equal(mapped.status, "complete"); assert.equal(mapped.next?.status, "pending");
    assert.deepEqual(fixture.calls.judgment, ["a"]);
  }
  const multiple = await target(); multiple.options.facts = { ready: { ...known(true), refs: [ref("b"), ref("c")] } };
  const fixture = readerFor([edge("b", "a"), edge("c", "a")], { outputs: { b: { ready: known(false, "new-b") }, c: { ready: known(true, "new-c") } } });
  const collision = await planChange(snapshot, change(), multiple, budget, fixture.reader);
  assert.equal(collision.propagationStopReason, "conflicting_target_fact_updates"); assert.equal(collision.next, undefined);
});

test("changing a confirmed source blocks its old executable and rule snapshots fail before reading", async () => {
  const t = await target(); const source = t.executable.spec.sourceMap[0]!.span;
  const fixture = readerFor([]);
  const result = await planChange(snapshot, { operation: "modify", seeds: [{ kind: "source", id: source.id, revision: source.revision, hash: source.hash }] }, t, budget, fixture.reader);
  assert.equal(result.propagationStopReason, "changed_spec_requires_confirmation"); assert.equal(result.next, undefined);
  for (const updated of [{ ...t.options.snapshot, ruleIndexVersion: "i2" }, { ...t.options.snapshot, sourceHashes: [] }, { ...t.options.snapshot, ruleIndexStatus: "unknown" as const }]) {
    const noRead = readerFor([]);
    const stale = await planChange(snapshot, change(), { ...t, options: { ...t.options, snapshot: updated } }, budget, noRead.reader);
    assert.equal(stale.status, "incomplete"); assert.deepEqual(noRead.calls.directory, []);
  }
});

test("the target facts and grants are fixed before asynchronous reads", async () => {
  const t = await target(); const fixture = readerFor([]); const original = fixture.reader.directory; const limits = { ...budget };
  fixture.reader.directory = async (...args) => {
    t.options.facts = { ready: known(false) };
    t.options.authorization.canEvaluate = false;
    limits.maxReads = 0;
    return original(...args);
  };
  const result = await planChange(snapshot, change(), t, limits, fixture.reader);
  assert.equal(result.next?.status, "action"); assert.equal(result.next?.action?.actionId, "accept");
});

test("unchanged diamond chains retain only local provenance without multiplying old evidence", async () => {
  const edges = [edge("b", "a")];
  let parents = ["b"];
  for (let i = 0; i < 10; i++) {
    const children = [`c${i}x`, `c${i}y`];
    for (const child of children) for (const parent of parents) edges.push(edge(child, parent));
    parents = children;
  }
  const fixture = readerFor(edges, { unchanged: ["b"] });
  const result = await planChange(snapshot, change(), await target(), budget, fixture.reader);
  assert.equal(result.status, "complete"); assert.deepEqual(fixture.calls.judgment, ["b"]);
  assert.ok(result.affected.every((node) => node.refs.length <= 2));
  assert.ok(result.costs.indexEntries <= edges.length + 1);
});

test("a forward relation missing from the reverse index cannot be hidden by another valid path", async () => {
  const fixture = readerFor([edge("b", "a"), edge("c", "b")]); const original = fixture.reader.dependencies;
  fixture.reader.dependencies = async (...args) => {
    const page = await original(...args);
    return args[1].id === "c" ? { ...page, edges: [...page.edges, edge("c", "a")] } : page;
  };
  const result = await planChange(snapshot, change(), await target(), budget, fixture.reader);
  assert.equal(result.propagationStopReason, "inconsistent_reverse_index"); assert.equal(result.next, undefined);
});

test("malformed or empty changed-field proofs cannot screen downstream effects", async () => {
  for (const invalid of [{ outcome: "unrecognized" }, { changedFields: [] }, { changedFields: [""] }, { refs: [] }]) {
    const fixture = readerFor([edge("b", "a")]);
    fixture.reader.judgment = async (s, _node, inputHash) => ({ status: "complete", snapshotKey: incrementalSnapshotKey(s), value: { requiresBody: false, review: { inputHash, outcome: "changed", refs: [ref("proof")], ...invalid } as IncrementalReview } });
    fixture.reader.verifyReview = () => true;
    const result = await planChange(snapshot, change(), await target(), budget, fixture.reader);
    assert.equal(result.propagationStopReason, "semantic_review_required"); assert.equal(result.next, undefined);
    assert.deepEqual(result.unprocessed.map((ref) => ref.id), ["b"]);
  }
});
