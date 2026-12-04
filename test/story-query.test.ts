import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, rm, stat, symlink, writeFile } from "node:fs/promises";
import path from "node:path";
import { promisify } from "node:util";
import { pathToFileURL } from "node:url";
import test from "node:test";
import { createStoryQueryPlan } from "../src/protocol/story-query-schema.js";
import { executePersistedStoryQuery, executeStoryQuery } from "../src/protocol/story-query-engine.js";
import { applyStoryQueryIndexDelta, buildStoryQueryIndex, queryStoryQueryIndex, type StoryQueryIndexedOwner, type StoryQueryRouteIndex } from "../src/protocol/story-query-index.js";
import { matchStoryQueryText, storyTextBackendOrder } from "../src/protocol/story-query-text.js";
import { canonicalSpecJson, hashSpecBytes, hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { storyClaimRef, storyVersionHash, validateStoryWorkspace } from "../src/protocol/story-workspace-schema.js";
import { compileStoryQueryProfile, compileStoryQueryProfileFromProtocol, selectStoryQueryRoutes } from "../src/protocol/story-query-profile.js";
import { projectStoryQueryIntent } from "../src/protocol/story-query-intent.js";
import type { ProtocolDecision } from "../src/protocol/MemoryProtocol.js";
import type { StoryQueryBudget, StoryQueryCondition, StoryQueryTemplate, StoryQueryUnderstanding } from "../src/protocol/story-query-types.js";
import { budget as storyReadBudget, fixture } from "./story-workspace-fixtures.js";

async function projectionV2PageFile(storeRoot: string, entityId: string, key: string): Promise<string> {
  const entityHash = createHash("sha256").update(entityId).digest("hex");
  const base = path.join(storeRoot, "story-projections", entityHash, "merkle-v2");
  const currentRoot = JSON.parse(await readFile(path.join(storeRoot, `${entityHash}.json`), "utf8")) as { storyProjection: { pageMerkleRoot: string } };
  const readNode = async (hash: string) => JSON.parse(await readFile(path.join(base, "nodes", `${hash}.json`), "utf8")) as Record<string, unknown>;
  const keyHash = hashSpecJson(key).slice("sha256:".length);
  const rootNode = await readNode(currentRoot.storyProjection.pageMerkleRoot);
  let children = rootNode.children as Record<string, string>;
  let leaf: Record<string, unknown> | undefined;
  for (let depth = 1; depth <= 3; depth++) {
    const branch = await readNode(children[keyHash[depth - 1]!]!);
    children = branch.children as Record<string, string>;
    if (depth === 3) leaf = await readNode(children[keyHash[3]!]!);
  }
  const pageHash = (leaf!.pages as Record<string, string>)[key]!;
  return path.join(base, "pages", `${pageHash}.json`);
}
import { JsonFileStore } from "../src/storage/JsonFileStore.js";
import { StoryWorkspaceReader } from "../src/protocol/story-workspace-reader.js";
import type { SpecDigest, SpecRef } from "../src/protocol/narrative-spec-types.js";

const ref = (id: string): SpecRef => ({ kind: "rule", id, revision: 1, hash: hashSpecJson(id) as SpecDigest });
const budget: StoryQueryBudget = { maxConditions: 8, maxPatternsPerCondition: 8, maxPatternBytes: 256, maxInputBytes: 8192, maxOutputBytes: 4096, maxTimeMs: 3000 };
const understanding: StoryQueryUnderstanding = { operation: "revise", identity: { entityId: "entity", spaceId: "plain", taskId: "task" }, changeRefs: [ref("change")], protocolRuleRefs: [ref("protocol")], terms: ["权限", "授权"] };
const condition = (role: StoryQueryCondition["role"], patterns: string[], id: string = role): StoryQueryCondition => ({ id, role, mode: "literal", patterns, fields: ["text"], sourceRefs: [ref("protocol")] });

test("story query plan is generated from understood intent and protocol template without user query syntax", () => {
  const template: StoryQueryTemplate = { id: "revise-template", protocolRef: ref("protocol"), operation: "revise", conditions: [condition("hint", ["能力", "胜任"], "capability-hint")], sourceRefs: [ref("protocol")] };
  const plan = createStoryQueryPlan({ understanding, snapshot: "commit-1", template, budget });
  assert.equal(plan.generated, "protocol_template");
  assert.deepEqual(plan.seeds, understanding.changeRefs);
  assert.deepEqual(plan.conditions.map((item) => item.id), ["capability-hint"]);
  assert.deepEqual(plan.costs, { planningCalls: 0, inputTokens: 0, outputTokens: 0 });
  assert.throws(() => createStoryQueryPlan({ understanding, snapshot: "commit-1", template: { ...template, conditions: [{ ...condition("necessary", ["能力"]), sourceRefs: [] }] }, budget }));
  assert.throws(() => createStoryQueryPlan({ understanding, snapshot: "commit-1", template: { ...template, conditions: [{ ...condition("necessary", ["能力"]), sourceRefs: [ref("unbound")] }] }, budget }));
  const manual = createStoryQueryPlan({ understanding, snapshot: "commit-1", advancedConditions: [{ ...condition("necessary", ["内部条件"]), sourceRefs: [] }], budget });
  assert.equal(manual.generated, "advanced_manual");
  assert.equal(manual.conditions[0]?.role, "hint");
});

test("literal matching treats shell syntax as plain text and preserves normalized Chinese matches", async () => {
  const literal = condition("hint", ["能力; $(whoami)"]);
  const result = await matchStoryQueryText({ condition: literal, rows: [
    { ref: ref("one"), field: "text", text: "缺少能力; $(whoami) 才不能执行" },
    { ref: ref("two"), field: "text", text: "有能力但不匹配" },
  ], budget });
  assert.equal(result.status, "complete");
  assert.deepEqual(result.matchedRefs.map((item) => item.id), ["one"]);
  assert.ok(["rg", "grep", "powershell", "literal_fallback"].includes(result.costs.engine));
});

test("text misses never exclude a candidate, including source-bound necessary conditions", async () => {
  const candidateRefs = [ref("hit"), ref("miss")];
  const template: StoryQueryTemplate = { id: "t", protocolRef: ref("protocol"), operation: "revise",
    conditions: [condition("necessary", ["权限"], "permission-required"), condition("hint", ["授权"], "authorization-hint")], sourceRefs: [ref("protocol")] };
  const result = await executeStoryQuery({ understanding, snapshot: "commit-1", template, candidateRefs,
    rows: [
      { ref: ref("hit"), field: "text", text: "权限不足" },
      { ref: ref("miss"), field: "text", text: "能力不足" },
    ], candidateCoverage: "closed", budget });
  assert.equal(result.coverage, "closed");
  assert.deepEqual(result.candidates.map((item) => item.id).sort(), ["hit", "miss"]);
  assert.deepEqual(result.excluded, []);
  assert.deepEqual(result.unresolved.map((item) => item.ref.id).sort(), ["hit", "miss"]);
  assert.ok(result.unresolved.every((item) => item.reason.endsWith("not_matched")));
});

test("an unmatched hint cannot eliminate a candidate and open input coverage stays open", async () => {
  const template: StoryQueryTemplate = { id: "t", protocolRef: ref("protocol"), operation: "revise", conditions: [condition("hint", ["能力"])], sourceRefs: [ref("protocol")] };
  const result = await executeStoryQuery({ understanding, snapshot: "commit-1", template, candidateRefs: [ref("miss")],
    rows: [{ ref: ref("miss"), field: "text", text: "尚不足以承担工作" }], candidateCoverage: "open", budget, rgPath: "missing-rg-binary" });
  assert.equal(result.coverage, "open");
  assert.deepEqual(result.candidates.map((item) => item.id), ["miss"]);
  assert.deepEqual(result.unresolved.map((item) => item.reason), ["hint_hint_not_matched"]);
});

test("advanced manual conditions are search hints and cannot prove an impact exclusion", async () => {
  const result = await executeStoryQuery({ understanding, snapshot: "commit-1", advancedConditions: [{ ...condition("necessary", ["specific phrase"]), sourceRefs: [] }],
    candidateRefs: [ref("candidate")], rows: [{ ref: ref("candidate"), field: "text", text: "different wording" }], candidateCoverage: "closed", budget, rgPath: "missing-rg-binary" });
  assert.deepEqual(result.candidates.map((item) => item.id), ["candidate"]);
  assert.deepEqual(result.excluded, []);
  assert.deepEqual(result.unresolved.map((item) => item.reason), ["hint_necessary_not_matched"]);
});

test("regex fails closed when ripgrep is unavailable; it does not reinterpret via JavaScript regex", async () => {
  const regex = { ...condition("hint", ["能力.*权限"]), mode: "regex" as const };
  const result = await matchStoryQueryText({ condition: regex, rows: [{ ref: ref("one"), field: "text", text: "能力之后有权限" }], budget, rgPath: "missing-rg-binary" });
  assert.equal(result.status, "capability_unavailable");
  assert.deepEqual(result.matchedRefs, []);
});

test("text search selects platform-native fallback commands without changing query syntax", () => {
  assert.deepEqual(storyTextBackendOrder("win32"), ["powershell", "rg"]);
  assert.deepEqual(storyTextBackendOrder("linux"), ["grep", "rg"]);
  assert.deepEqual(storyTextBackendOrder("darwin"), ["grep", "rg"]);
});

test("Windows PowerShell fallback matches UTF-8 text and common regex syntax", async () => {
  const regex = { ...condition("hint", ["能力|权限"]), mode: "regex" as const };
  const result = await matchStoryQueryText({ condition: regex, rows: [{ ref: ref("one"), field: "text", text: "能力或权限" }], budget,
    platform: "win32", backendPaths: { rg: "missing-rg-binary", powershell: "powershell.exe" } });
  if (process.platform !== "win32") return;
  assert.equal(result.status, "complete");
  assert.deepEqual(result.matchedRefs.map((item) => item.id), ["one"]);
  assert.equal(result.costs.engine, "powershell");
});

test("POSIX grep is the selected backend when ripgrep is absent and keeps query text out of the shell", async () => {
  const literal = condition("hint", ["能力; $(whoami)"]);
  const result = await matchStoryQueryText({ condition: literal, rows: [
    { ref: ref("one"), field: "text", text: "能力; $(whoami)" },
    { ref: ref("two"), field: "text", text: "能力 only" },
  ], budget, platform: "linux", backendPaths: { rg: "missing-rg-binary" } });
  if (process.platform === "win32" || !result.costs.engine) return;
  assert.equal(result.status, "complete");
  assert.deepEqual(result.matchedRefs.map((item) => item.id), ["one"]);
  assert.equal(result.costs.engine, "grep");
});

test("query execution forwards platform backend selection to its text matcher", async () => {
  const template: StoryQueryTemplate = { id: "t", protocolRef: ref("protocol"), operation: "revise",
    conditions: [condition("hint", ["权限"])], sourceRefs: [ref("protocol")] };
  const result = await executeStoryQuery({ understanding, snapshot: "commit-1", template, candidateRefs: [ref("candidate")],
    rows: [{ ref: ref("candidate"), field: "text", text: "权限" }], candidateCoverage: "closed", budget,
    platform: "linux", backendPaths: { rg: "missing-rg-binary", grep: process.platform === "win32" ? "missing-grep-binary" : "grep" } });
  if (process.platform === "win32") return;
  assert.equal(result.text[0]?.costs.engine, "grep");
});

test("Windows backend timeout waits for process exit before temporary input cleanup", async () => {
  if (process.platform !== "win32") return;
  const result = await matchStoryQueryText({ condition: condition("hint", ["权限"]), rows: [
    { ref: ref("one"), field: "text", text: "权限" },
  ], budget: { ...budget, maxTimeMs: 1 }, platform: "win32", backendPaths: { rg: "missing-rg-binary", powershell: "powershell.exe" } });
  assert.equal(result.status, "incomplete");
  assert.equal(result.reason, "time_budget_exhausted");
});

test("1000-row text screening prioritizes 25 exact hits without treating the other 975 as unaffected", async () => {
  const candidateRefs = Array.from({ length: 1000 }, (_, index) => ref(`node-${String(index).padStart(4, "0")}`));
  const rows = candidateRefs.map((candidate, index) => ({ ref: candidate, field: "text" as const,
    text: index < 25 ? `修订触及条件-${index}` : `其他内容-${index}` }));
  const result = await executeStoryQuery({ understanding: { ...understanding, terms: ["修订触及条件"] }, snapshot: "large-fixture",
    candidateRefs, rows, candidateCoverage: "closed", budget: { ...budget, maxInputBytes: 2 * 1024 * 1024, maxOutputBytes: 64 * 1024 } });
  assert.equal(result.status, "complete");
  assert.equal(result.coverage, "closed");
  assert.equal(result.candidates.length, 1000);
  assert.equal(result.prioritizedRefs.length, 25);
  assert.deepEqual(result.excluded, []);
  assert.equal(result.unresolved.length, 975);
});

test("structured necessary selectors reduce 1000 owners to the indexed 25 without reading their text", () => {
  const owners: StoryQueryIndexedOwner[] = Array.from({ length: 1000 }, (_, index) => ({
    ordinal: index + 1,
    ref: ref(`selector-node-${String(index).padStart(4, "0")}`),
    facetValues: { lane: [index < 25 ? "changed" : "unrelated"] },
    fieldCoverage: { lane: "complete" },
  }));
  const route: StoryQueryRouteIndex = { routeId: "lane-change", ownerOrdinals: owners.map((owner) => owner.ordinal),
    registeredOrdinals: owners.map((owner) => owner.ordinal), notApplicableOrdinals: [], unknownOrdinals: [], closed: true, proofRefs: [ref("protocol") ] };
  const index = buildStoryQueryIndex({ snapshot: "snapshot-1", owners, routeCoverage: [route] });
  const result = queryStoryQueryIndex(index, [{ routeId: "lane-change", necessarySelectors: [
    { expression: { op: "eq", facetId: "lane", value: "changed" }, sourceRefs: [ref("protocol")] },
  ] }], "snapshot-1");
  assert.equal(result.candidates.length, 25);
  assert.equal(result.unresolved.length, 0);
  assert.equal(result.excludedWithProof.length, 1);
  assert.deepEqual(result.excludedWithProof[0] && [result.excludedWithProof[0].ordinalStart, result.excludedWithProof[0].ordinalEnd, result.excludedWithProof[0].count], [26, 1000, 975]);
  assert.equal(result.coverage, "closed");
  assert.equal(result.costs.ownersVisited, 1000);
  assert.equal(result.costs.postingKeysRead, 1);
  assert.equal(result.costs.postingEntriesRead, 25);
  assert.equal(result.excludedWithProof[0]?.sourceRefs.some((source) => source.id === "protocol"), true);
});

test("incomplete selector fields stay unresolved and never enter the exclusion set", () => {
  const owners: StoryQueryIndexedOwner[] = [
    { ordinal: 1, ref: ref("known-match"), facetValues: { lane: ["changed"] }, fieldCoverage: { lane: "complete" } },
    { ordinal: 2, ref: ref("known-no-match"), facetValues: { lane: ["unrelated"] }, fieldCoverage: { lane: "complete" } },
    { ordinal: 3, ref: ref("missing-facet"), facetValues: {}, fieldCoverage: { lane: "missing" } },
    { ordinal: 4, ref: ref("partial-facet"), facetValues: { lane: ["unrelated"] }, fieldCoverage: { lane: "partial" } },
  ];
  const route: StoryQueryRouteIndex = { routeId: "lane-change", ownerOrdinals: [1, 2, 3, 4], registeredOrdinals: [1, 2, 3, 4],
    notApplicableOrdinals: [], unknownOrdinals: [], closed: true, proofRefs: [ref("coverage-review")] };
  const index = buildStoryQueryIndex({ snapshot: "snapshot-2", owners, routeCoverage: [route] });
  const result = queryStoryQueryIndex(index, [{ routeId: "lane-change", necessarySelectors: [
    { expression: { op: "eq", facetId: "lane", value: "changed" }, sourceRefs: [ref("protocol")] },
  ] }], "snapshot-2");
  assert.deepEqual(result.candidates.map((item) => item.id), ["known-match"]);
  assert.deepEqual(result.excludedWithProof.map((item) => [item.ordinalStart, item.ordinalEnd]), [[2, 2]]);
  assert.deepEqual(result.unresolved.map((item) => item.ref?.id).sort(), ["missing-facet", "partial-facet"]);
  assert.equal(result.coverage, "closed");
});

test("route coverage gaps and profile snapshot mismatch fail closed", () => {
  const owner: StoryQueryIndexedOwner = { ordinal: 1, ref: ref("owner"), facetValues: { lane: ["other"] }, fieldCoverage: { lane: "complete" } };
  const index = buildStoryQueryIndex({ snapshot: "snapshot-3", owners: [owner], routeCoverage: [] });
  const result = queryStoryQueryIndex(index, [{ routeId: "missing-route", necessarySelectors: [
    { expression: { op: "eq", facetId: "lane", value: "changed" }, sourceRefs: [ref("protocol")] },
  ] }], "snapshot-3");
  assert.equal(result.coverage, "open");
  assert.deepEqual(result.candidates, []);
  assert.equal(result.excludedWithProof.length, 0);
  assert.deepEqual(result.unresolved.flatMap((item) => item.ref ? [item.ref.id] : []), ["owner"]);
  assert.throws(() => queryStoryQueryIndex(index, [], "other-snapshot"), /stale/u);
});

test("query index deltas replace only the changed owner facets and never reuse deleted ordinals", () => {
  const first: StoryQueryIndexedOwner = { ordinal: 1, ref: ref("changing"), facetValues: { lane: ["old"] }, fieldCoverage: { lane: "complete" } };
  const second: StoryQueryIndexedOwner = { ordinal: 2, ref: ref("stable"), facetValues: { lane: ["old"] }, fieldCoverage: { lane: "complete" } };
  const route: StoryQueryRouteIndex = { routeId: "lane", ownerOrdinals: [1, 2], registeredOrdinals: [1, 2], notApplicableOrdinals: [], unknownOrdinals: [], closed: true, proofRefs: [ref("coverage")] };
  const index = buildStoryQueryIndex({ snapshot: "snapshot-4", owners: [first, second], routeCoverage: [route] });
  const updated = applyStoryQueryIndexDelta(index, { upsert: [{ ...first, facetValues: { lane: ["new"] } }] });
  const oldPostingResult = queryStoryQueryIndex(updated, [{ routeId: "lane", necessarySelectors: [
    { expression: { op: "eq", facetId: "lane", value: "old" }, sourceRefs: [ref("protocol")] },
  ] }], "snapshot-4");
  assert.deepEqual(oldPostingResult.candidates.map((item) => item.id), ["stable"]);
  assert.deepEqual(oldPostingResult.excludedWithProof.map((item) => [item.ordinalStart, item.ordinalEnd]), [[1, 1]]);
  const newPosting = updated.postings.get(JSON.stringify(["lane", "new"]));
  assert.equal(newPosting?.has(1), true);
  assert.throws(() => applyStoryQueryIndexDelta(updated, { upsert: [{ ...first, ordinal: 2, ref: ref("ordinal-theft") }] }), /reuses an ordinal/u);
  const removed = applyStoryQueryIndexDelta(updated, { remove: [first.ref] });
  assert.equal(removed.retiredOrdinals.has(1), true);
  assert.throws(() => applyStoryQueryIndexDelta(removed, { upsert: [{ ...first, ref: ref("new-owner") }] }), /retired ordinal/u);
});

test("selector collection operators preserve three-valued logic", () => {
  const owners: StoryQueryIndexedOwner[] = [
    { ordinal: 1, ref: ref("a"), facetValues: { lane: ["changed"], kind: ["decision"] }, fieldCoverage: { lane: "complete", kind: "complete" } },
    { ordinal: 2, ref: ref("b"), facetValues: { lane: ["changed"], kind: ["event"] }, fieldCoverage: { lane: "complete", kind: "complete" } },
    { ordinal: 3, ref: ref("c"), facetValues: { lane: ["other"], kind: ["decision"] }, fieldCoverage: { lane: "complete", kind: "complete" } },
    { ordinal: 4, ref: ref("d"), facetValues: {}, fieldCoverage: { lane: "missing" } },
  ];
  const route: StoryQueryRouteIndex = { routeId: "route", ownerOrdinals: [1, 2, 3, 4], registeredOrdinals: [1, 2, 3, 4],
    notApplicableOrdinals: [], unknownOrdinals: [], closed: true, proofRefs: [ref("coverage")] };
  const index = buildStoryQueryIndex({ snapshot: "snapshot-5", owners, routeCoverage: [route] });
  const result = queryStoryQueryIndex(index, [{ routeId: "route", necessarySelectors: [
    { expression: { op: "all", items: [
      { op: "in", facetId: "lane", values: ["changed", "other"] },
      { op: "not", item: { op: "eq", facetId: "kind", value: "event" } },
    ] }, sourceRefs: [ref("protocol")] },
  ] }], "snapshot-5");
  assert.deepEqual(result.candidates.map((item) => item.id), ["a", "c"]);
  assert.deepEqual(result.excludedWithProof.map((item) => [item.ordinalStart, item.ordinalEnd]), [[2, 2]]);
  assert.deepEqual(result.unresolved.map((item) => item.ref?.id), ["d"]);
});

test("an owner is excluded only when every applicable route proves it irrelevant", () => {
  const owners: StoryQueryIndexedOwner[] = [
    { ordinal: 1, ref: ref("shared"), facetValues: { a: ["no"], b: ["yes"] }, fieldCoverage: { a: "complete", b: "complete" } },
    { ordinal: 2, ref: ref("excluded-both"), facetValues: { a: ["no"], b: ["no"] }, fieldCoverage: { a: "complete", b: "complete" } },
  ];
  const all = [1, 2];
  const routes: StoryQueryRouteIndex[] = ["route-a", "route-b"].map((routeId) => ({ routeId, ownerOrdinals: all, registeredOrdinals: all,
    notApplicableOrdinals: [], unknownOrdinals: [], closed: true, proofRefs: [ref("coverage")] }));
  const index = buildStoryQueryIndex({ snapshot: "snapshot-multi-route", owners, routeCoverage: routes });
  const result = queryStoryQueryIndex(index, [
    { routeId: "route-a", necessarySelectors: [{ expression: { op: "eq", facetId: "a", value: "yes" }, sourceRefs: [ref("protocol-a")] }] },
    { routeId: "route-b", necessarySelectors: [{ expression: { op: "eq", facetId: "b", value: "yes" }, sourceRefs: [ref("protocol-b")] }] },
  ], "snapshot-multi-route");
  assert.deepEqual(result.candidates.map((item) => item.id), ["shared"]);
  assert.deepEqual(result.excludedWithProof.map((item) => [item.ordinalStart, item.ordinalEnd]), [[2, 2]]);
});

test("selector query plans reject malformed or ungrounded necessary predicates", () => {
  const owner: StoryQueryIndexedOwner = { ordinal: 1, ref: ref("owner"), facetValues: { lane: ["changed"] }, fieldCoverage: { lane: "complete" } };
  const route: StoryQueryRouteIndex = { routeId: "route", ownerOrdinals: [1], registeredOrdinals: [1], notApplicableOrdinals: [], unknownOrdinals: [], closed: true, proofRefs: [ref("coverage")] };
  const index = buildStoryQueryIndex({ snapshot: "snapshot-schema", owners: [owner], routeCoverage: [route] });
  assert.throws(() => queryStoryQueryIndex(index, [{ routeId: "route", necessarySelectors: [{ expression: { op: "eq", facetId: "lane", value: "changed" }, sourceRefs: [] }] }], "snapshot-schema"), /sourceRefs/u);
  assert.throws(() => queryStoryQueryIndex(index, [{ routeId: "route", necessarySelectors: [{ expression: { op: "execute", facetId: "lane", value: "changed" }, sourceRefs: [ref("protocol")] }] } as never], "snapshot-schema"), /op is invalid/u);
  assert.throws(() => queryStoryQueryIndex(index, [{ routeId: "route", necessarySelectors: [{ expression: { op: "eq", facetId: "lane", value: Number.NaN }, sourceRefs: [ref("protocol")] }] }], "snapshot-schema"), /finite/u);
});

test("protocol query profile hashing is stable and necessary conditions stay source-bound", () => {
  const draft = { protocolRef: ref("protocol"), sourceRefs: [ref("protocol"), ref("supplement")], compilerVersion: "profile-v1", unsupportedSourceRefs: [], routes: [
    { routeId: "route", appliesToFacet: "material.kind", appliesToValues: ["fact"], sourceRefs: [ref("protocol")], necessarySelectors: [
      { expression: { op: "eq" as const, facetId: "claim.authority", value: "explicit" }, sourceRefs: [ref("supplement")] },
    ] },
  ] };
  const first = compileStoryQueryProfile(draft);
  const second = compileStoryQueryProfile({ ...draft, sourceRefs: [...draft.sourceRefs].reverse() });
  assert.equal(first.profileHash, second.profileHash);
  assert.throws(() => compileStoryQueryProfile({ ...draft, routes: [{ ...draft.routes[0]!, necessarySelectors: [
    { expression: { op: "eq", facetId: "claim.authority", value: "explicit" }, sourceRefs: [ref("unbound-source")] },
  ] }] }), /outside the source map/u);
});

test("minimum protocol profile conversion preserves every source and leaves unrecognized prose unsupported", () => {
  const protocol = ref("natural-protocol"); const supplement = ref("author-supplement");
  const uncompiled = compileStoryQueryProfileFromProtocol({ protocolRef: protocol, compilerVersion: "conservative-source-map-v1",
    sources: [{ ref: protocol, text: "当证据不足时先探明，不以样例替代生产证据。" }, { ref: supplement, text: "作者补充：先列出最重要的反例。" }] });
  assert.equal(uncompiled.coverage, "partial");
  assert.deepEqual(uncompiled.profile.sourceRefs.map(canonicalSpecJson).sort(), [canonicalSpecJson(protocol), canonicalSpecJson(supplement)].sort());
  assert.deepEqual(uncompiled.profile.unsupportedSourceRefs.map(canonicalSpecJson).sort(), [canonicalSpecJson(protocol), canonicalSpecJson(supplement)].sort());
  assert.deepEqual(uncompiled.profile.routes, []);
  const explicitlyMapped = compileStoryQueryProfileFromProtocol({ protocolRef: protocol, compilerVersion: "conservative-source-map-v1",
    sources: [{ ref: protocol, text: "只允许已核验的事实材料进入该路线。" }, { ref: supplement, text: "作者补充：先列出最重要的反例。" }],
    authorMappedRoutes: [{ routeId: "verified-facts", sourceRefs: [protocol], appliesToFacet: "material.kind", appliesToValues: ["fact"],
      necessarySelectors: [{ expression: { op: "eq", facetId: "claim.authority", value: "explicit" }, sourceRefs: [protocol] }] }] });
  assert.equal(explicitlyMapped.coverage, "partial");
  assert.deepEqual(explicitlyMapped.profile.routes.map((route) => route.routeId), ["verified-facts"]);
  assert.deepEqual(explicitlyMapped.unsupportedSourceRefs, [supplement]);
});

test("query intent selects source-bound routes and keeps unknown activation routes open", () => {
  const protocol = ref("protocol");
  const profile = compileStoryQueryProfile({ protocolRef: protocol, sourceRefs: [protocol], compilerVersion: "intent-routes-v1", unsupportedSourceRefs: [], routes: [
    { routeId: "revision-of-fact", sourceRefs: [protocol], appliesToFacet: "material.kind", appliesToValues: ["fact"],
      activation: { sourceRefs: [protocol], operations: ["revise"], targetKinds: ["fact"], facets: [{ facetId: "claim.nature", values: ["interpretation"] }] },
      necessarySelectors: [{ expression: { op: "eq", facetId: "claim.authority", value: "explicit" }, sourceRefs: [protocol] }] },
    { routeId: "advance-protocol", sourceRefs: [protocol], appliesToFacet: "material.kind", appliesToValues: ["story-node"],
      activation: { sourceRefs: [protocol], operations: ["advance"], targetKinds: ["story-node"] },
      necessarySelectors: [{ expression: { op: "eq", facetId: "material.current", value: true }, sourceRefs: [protocol] }] },
  ] });
  const intent = { identity: { entityId: "user", spaceId: "plain", taskId: "task" }, operation: "revise" as const, profileHash: profile.profileHash,
    targetRefs: [{ ...ref("fact-target"), kind: "fact" as const }], facetTransitions: [{ facetId: "claim.nature", value: "interpretation", observationIds: ["obs"], confidence: 1 }], textHints: [], unknowns: [] };
  const selected = selectStoryQueryRoutes(profile, intent);
  assert.deepEqual(selected.routes.map((route) => route.routeId), ["revision-of-fact"]);
  assert.deepEqual(selected.uncertainRouteIds, []);
  const missingTarget = selectStoryQueryRoutes(profile, { ...intent, targetRefs: [] });
  assert.deepEqual(missingTarget.routes.map((route) => route.routeId), ["revision-of-fact"]);
  assert.deepEqual(missingTarget.uncertainRouteIds, ["revision-of-fact"]);
  const mismatchedFacet = selectStoryQueryRoutes(profile, { ...intent, facetTransitions: [{ facetId: "claim.nature", value: "fact", observationIds: ["obs"], confidence: 1 }] });
  assert.deepEqual(mismatchedFacet.routes, []);
});

test("persistent selector query refuses to combine posting pages from different commits", async () => {
  let call = 0;
  const result = await executePersistedStoryQuery({ maxCandidates: 50, verifyRoute: () => true,
    routes: [{ routeId: "route", appliesTo: { facetId: "material.kind", value: "fact" }, necessarySelectors: [
      { expression: { op: "eq", facetId: "claim.authority", value: "explicit" }, sourceRefs: [ref("protocol")] },
    ] }],
    readFacet: async (facetId, _values, options) => {
      call++;
      return { status: "complete", coverage: "closed", snapshot: { commitId: call === 1 ? "commit-a" : "commit-b", authorityHash: "a".repeat(64), projectionHash: "b".repeat(64), workspaceRevision: 1 },
        ownerCount: options?.expectedOwnerCount ?? 1000, matchedCount: options?.countOnly ? 1000 : 1, unmatchedCount: 999,
        entries: options?.countOnly ? [] : [{ ordinal: 1, ref: ref("candidate"), identity: understanding.identity }],
        costs: { rootBytes: 1, pageReads: 1, pageBytes: 10, parsedBytes: 10, postingEntries: options?.countOnly ? 0 : 1 } };
    },
  });
  assert.equal(result.status, "incomplete");
  assert.equal(result.coverage, "open");
  assert.deepEqual(result.candidates, []);
  assert.equal(result.excludedCount, 0);
  assert.ok(result.unresolved.some((item) => item.reason === "query_snapshot_changed"));
});

test("query intent projection reuses a validated decision and remains deterministic without transcript reprocessing", () => {
  const f = fixture();
  const sourceRef: SpecRef = { kind: "source", id: f.source.id, revision: f.source.revision, hash: f.source.hash };
  const profile = compileStoryQueryProfile({ protocolRef: sourceRef, sourceRefs: [sourceRef], compilerVersion: "intent-v1", unsupportedSourceRefs: [],
    routes: [{ routeId: "axis-route", sourceRefs: [sourceRef], appliesToFacet: "material.kind", appliesToValues: ["fact"], necessarySelectors: [
      { expression: { op: "eq", facetId: "ddp.axis", value: "delivery" }, sourceRefs: [sourceRef] },
    ] }] });
  const decision = { review: { intent: "memory_lookup", includeEvidence: false, confidence: 1 }, retrievalQueries: [{ text: "最近的交付阻塞" }],
    protocolObservation: { protocolId: "ddp", sourceIds: ["observation-1"], status: "observed", coordinates: [
      { axis: "ddp.axis", value: "delivery", sourceIndexes: [0], confidence: 0.9 },
      { axis: "unmapped.axis", value: "unknown", sourceIndexes: [0], confidence: 0.9 },
    ], evidence: [], breakpoints: [], unknowns: [], suggestions: [], confidence: 0.9 } } as unknown as ProtocolDecision;
  const input = { decision, document: f.document, identity: { entityId: f.document.entityId, spaceId: "plain", taskId: "task" }, observationId: "observation-1", profile };
  const first = projectStoryQueryIntent(input);
  const second = projectStoryQueryIntent(input);
  assert.deepEqual(first, second);
  assert.equal(first.operation, "find");
  assert.equal(first.profileHash, profile.profileHash);
  assert.deepEqual(first.facetTransitions.map((transition) => transition.facetId), ["ddp.axis"]);
  assert.deepEqual(first.unknowns.map((unknown) => unknown.reason), ["protocol_observation_axis_unmapped:unmapped.axis"]);
  assert.deepEqual(first.textHints.map((hint) => hint.text), ["最近的交付阻塞"]);
});

test("persisted query intent selects its route, reads reverse dependencies and wakes watched values", async (t) => {
  const root = await mkdtemp(path.resolve("logs/story-query-intent-routes-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const f = fixture();
  const dependent = structuredClone(f.a);
  dependent.id = "dependent-fact"; dependent.logicalId = dependent.id; dependent.nature = "historical_event"; dependent.text = "历史节点";
  dependent.evidence = { ...structuredClone(f.a.evidence), authority: "inferred" };
  dependent.hash = storyVersionHash(dependent);
  f.story.facts.push(dependent);
  const target = storyClaimRef(f.a);
  f.story.dependencies.scope.push(storyClaimRef(dependent));
  f.story.dependencies.edges.push({ from: storyClaimRef(dependent), to: target, kind: "causal", use: "current_basis" });
  f.syncStory();
  const sourceRef: SpecRef = { kind: "source", id: f.source.id, revision: f.source.revision, hash: f.source.hash };
  const profile = compileStoryQueryProfile({ protocolRef: sourceRef, sourceRefs: [sourceRef], compilerVersion: "intent-routes-v1", unsupportedSourceRefs: [],
    routes: [{ routeId: "revise-fact", sourceRefs: [sourceRef], appliesToFacet: "material.kind", appliesToValues: ["fact"],
      activation: { sourceRefs: [sourceRef], operations: ["revise"], targetKinds: ["fact"] }, watchFacets: ["claim.nature"], necessarySelectors: [
        { expression: { op: "eq", facetId: "claim.authority", value: "inferred" }, sourceRefs: [sourceRef] }] }] });
  f.w.queryProfiles = [profile];
  await f.approveDependencies();
  const store = new JsonFileStore(path.join(root, "data"));
  await store.save(f.document.entityId, f.document);
  store.load = async () => { throw new Error("full authority load forbidden in query intent"); };
  store.loadIndex = async () => { throw new Error("full authority index forbidden in query intent"); };
  const identity = { entityId: f.document.entityId, spaceId: "plain", taskId: "task" };
  const reader = new StoryWorkspaceReader(store, { ...f.context, verifyQueryProfile: (candidate) => candidate.profileHash === profile.profileHash });
  const intent = { identity, operation: "revise" as const, profileHash: profile.profileHash, targetRefs: [target],
    facetTransitions: [{ facetId: "claim.nature", value: "historical_event", observationIds: ["current-observation"], confidence: 1 }],
    textHints: [], unknowns: [] };
  const result = await reader.queryIntent({ identity, intent, profileHash: profile.profileHash, maxCandidates: 20, maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024 });
  assert.equal(result.status, "incomplete"); // Candidate discovery is not a no-impact decision.
  assert.equal(result.coverage, "open");
  assert.equal(result.excludedCount, 0);
  assert.deepEqual(result.seeds, [target]);
  assert.deepEqual(result.dependencyEdges.map((edge) => edge.from.id), [dependent.id]);
  assert.equal(result.candidates.some((candidate) => candidate.id === dependent.id), true);
  assert.equal(result.costs.relationPages, 6);
  assert.equal(result.costs.relationEdges, 1);
  assert.equal(result.costs.watchEntries, 1);
  assert.ok(result.unresolved.some((entry) => entry.reason === "transitive_impact_deferred_to_shared_change_reader"));
  assert.ok(result.costs.postingBytes + result.costs.relationBytes <= 128 * 1024,
    "profile, selector, watch, and reverse-relation reads must share one byte budget");

  const candidateCapped = await reader.queryIntent({ identity, intent: { ...intent, targetRefs: [target, dependent] }, profileHash: profile.profileHash,
    maxCandidates: 1, maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024 });
  assert.equal(candidateCapped.coverage, "open");
  assert.equal(candidateCapped.excludedCount, 0);
  assert.equal(candidateCapped.candidates.length, 1);
  assert.ok(candidateCapped.unresolvedRefs.some((ref) => ref.id === target.id || ref.id === dependent.id),
    "candidate overflow refs must remain explicitly unresolved rather than disappear");
  assert.ok([...candidateCapped.candidates, ...candidateCapped.unresolvedRefs].some((ref) => ref.id === target.id));
  assert.ok([...candidateCapped.candidates, ...candidateCapped.unresolvedRefs].some((ref) => ref.id === dependent.id));
  assert.ok(candidateCapped.costs.postingBytes + candidateCapped.costs.relationBytes <= 128 * 1024);

  const byteCapped = await reader.queryIntent({ identity, intent, profileHash: profile.profileHash,
    maxCandidates: 20, maxPageBytes: 32 * 1024, maxTotalBytes: 1 });
  assert.equal(byteCapped.coverage, "open");
  assert.equal(byteCapped.excludedCount, 0);

  const mismatched = await reader.queryIntent({ identity, intent: { ...intent, operation: "advance" }, profileHash: profile.profileHash,
    maxCandidates: 20, maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024 });
  assert.equal(mismatched.coverage, "open");
  assert.equal(mismatched.excludedCount, 0);
  assert.ok(mismatched.unresolved.some((entry) => entry.reason === "no_profile_route_applies"));

  const unmapped = await reader.queryIntent({ identity, intent: { ...intent, facetTransitions: [{ ...intent.facetTransitions[0]!, facetId: "unmapped.axis" }] },
    profileHash: profile.profileHash, maxCandidates: 20, maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024 });
  assert.equal(unmapped.coverage, "open");
  assert.equal(unmapped.excludedCount, 0);
  assert.ok(unmapped.unresolved.some((entry) => entry.reason.includes("watch_facet_unmapped")));
});

test("story-query CLI runs a read-only local query against the committed projection", async (t) => {
  const repo = process.cwd();
  await mkdir(path.resolve("logs"), { recursive: true });
  const root = await mkdtemp(path.resolve("logs/story-query-cli-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const f = fixture(); await f.approveDependencies();
  const store = new JsonFileStore(path.join(root, "data"));
  await store.save(f.document.entityId, f.document);
  const manifestPath = path.join(root, "data", `${createHash("sha256").update(f.document.entityId).digest("hex")}.json`);
  const before = await readFile(manifestPath, "utf8");
  await writeFile(path.join(root, "config.toml"), '[memory]\nentity_id="story-user"\nroot="data"\nprotocol="plain"\n', "utf8");
  await symlink(path.join(repo, "src"), path.join(root, "src"), "junction");
  await symlink(path.join(repo, "node_modules"), path.join(root, "node_modules"), "junction");
  const cli = path.join(repo, "src/inspect/cli.ts");
  const tsx = pathToFileURL(path.join(repo, "node_modules/tsx/dist/loader.mjs")).href;
  const result = await promisify(execFile)(process.execPath, ["--import", tsx, cli, "--view", "story-query", "--space", "plain", "--task", "task", "--term", "暂缓"],
    { cwd: root, env: { ...process.env, MEM_MODULE_ENTITY_ID: "story-user", MEM_MODULE_PROTOCOL: "plain" } });
  const parsed = JSON.parse(result.stdout) as { status: string; execution?: { coverage: string; candidates: unknown[]; prioritizedRefs: unknown[] } };
  assert.equal(parsed.status, "complete");
  assert.equal(parsed.execution?.coverage, "open");
  assert.ok((parsed.execution?.candidates.length ?? 0) > 0);
  assert.ok((parsed.execution?.prioritizedRefs.length ?? 0) > 0);
  assert.equal(await readFile(manifestPath, "utf8"), before);
});

test("JsonFileStore selector postings are persistent, Merkle-bound, scope-local and do not load the authority document", async (t) => {
  const root = await mkdtemp(path.resolve("logs/story-query-postings-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const f = fixture(); await f.approveDependencies();
  const store = new JsonFileStore(path.join(root, "data"));
  await store.save(f.document.entityId, f.document);
  store.load = async () => { throw new Error("full load forbidden in selector lookup"); };
  store.loadIndex = async () => { throw new Error("full index load forbidden in selector lookup"); };
  const identity = { entityId: f.document.entityId, spaceId: "plain", taskId: "task" };
  const result = await store.readStoryQueryFacet!(f.document.entityId, identity, "material.kind", ["fact"], 32 * 1024, 256 * 1024);
  assert.equal(result.status, "complete");
  assert.equal(result.coverage, "closed");
  assert.equal(result.ownerCount > 0, true);
  assert.equal(result.entries.length, f.story.facts.length);
  assert.ok(result.entries.every((entry) => entry.ref.kind === "fact" && entry.identity.taskId === "task"));
  assert.equal(result.costs.postingEntries, result.entries.length);
  assert.ok(result.costs.pageReads >= 2); // manifest + only the matching facet's posting page(s)
  const reader = new StoryWorkspaceReader(store, f.context);
  const trustedRead = await reader.readFacetPosting(identity, "material.kind", ["fact"], 32 * 1024, 256 * 1024);
  assert.equal(trustedRead.status, "complete");
  assert.equal(trustedRead.entries.length, result.entries.length);
  const qualificationContext = await store.readStoryQualificationContext!(identity.entityId, identity, 32 * 1024, 256 * 1024);
  assert.equal(qualificationContext.status, "complete");
  assert.equal(qualificationContext.space?.id, identity.spaceId);
  assert.equal("storyVersions" in (qualificationContext.space?.state.storyWorkspace ?? {}), false);
  assert.equal(qualificationContext.rawSources?.length, f.document.rawSources.length);
  assert.equal(qualificationContext.costs.pageReads, 6);
  const permissionLimited = new StoryWorkspaceReader(store, { ...f.context, canReadMaterial: (_identity, material) => material.id !== result.entries[0]!.ref.id })
    .readFacetPosting(identity, "material.kind", ["fact"], 32 * 1024, 256 * 1024);
  const limitedRead = await permissionLimited;
  assert.equal(limitedRead.status, "incomplete");
  assert.equal(limitedRead.coverage, "open");
  assert.equal(limitedRead.ownerCount, 0);
  assert.equal(limitedRead.unmatchedCount, 0);
  const miss = await store.readStoryQueryFacet!(f.document.entityId, identity, "material.kind", ["not-a-material-kind"], 32 * 1024, 256 * 1024);
  assert.equal(miss.status, "complete");
  assert.equal(miss.coverage, "closed");
  assert.deepEqual(miss.entries, []);
  await store.update(f.document.entityId, (document) => { document.processedEventIds.push("unrelated-session-event"); });
  const afterUnrelatedWrite = await store.readStoryQueryFacet!(f.document.entityId, identity, "material.kind", ["fact"], 32 * 1024, 256 * 1024);
  assert.equal(afterUnrelatedWrite.status, "complete");
  assert.equal(afterUnrelatedWrite.snapshot?.projectionHash, result.snapshot?.projectionHash);
  const otherTask = await store.readStoryQueryFacet!(f.document.entityId, { ...identity, taskId: "other-task" }, "material.kind", ["fact"], 32 * 1024, 256 * 1024);
  assert.equal(otherTask.status, "unavailable");
  assert.equal(otherTask.coverage, "open");
  const scopeKey = JSON.stringify([identity.entityId, identity.spaceId, identity.taskId]);
  const valueKey = JSON.stringify("fact");
  const postingKey = `query-posting:${hashSpecJson([scopeKey, "material.kind", valueKey]).slice("sha256:".length)}:0`;
  const postingPath = await projectionV2PageFile(path.join(root, "data"), identity.entityId, postingKey);
  const wrapper = JSON.parse(await readFile(postingPath, "utf8")) as { payload: { entries: Array<{ ordinal: number }> } };
  wrapper.payload.entries[0]!.ordinal++;
  await writeFile(postingPath, JSON.stringify(wrapper), "utf8");
  const corrupted = await store.readStoryQueryFacet!(f.document.entityId, identity, "material.kind", ["fact"], 32 * 1024, 256 * 1024);
  assert.equal(corrupted.status, "stale");
  assert.equal(corrupted.coverage, "open");
  assert.deepEqual(corrupted.entries, []);
});

test("qualification projection generation changes when source provenance changes", async (t) => {
  const root = await mkdtemp(path.resolve("logs/story-query-qualification-generation-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const f = fixture(); await f.approveDependencies();
  const store = new JsonFileStore(path.join(root, "data"));
  await store.save(f.document.entityId, f.document);
  const identity = { entityId: f.document.entityId, spaceId: "plain", taskId: "task" };
  const first = await store.readStoryQualificationContext!(identity.entityId, identity, 64 * 1024, 256 * 1024);
  assert.equal(first.status, "complete");
  await store.update(identity.entityId, (document) => { document.rawSources[0]!.origin.timestamp += 1; });
  const second = await store.readStoryQualificationContext!(identity.entityId, identity, 64 * 1024, 256 * 1024);
  assert.equal(second.status, "complete");
  assert.notEqual(second.snapshot?.projectionHash, first.snapshot?.projectionHash);
  assert.equal(second.rawSources?.[0]?.origin.timestamp, first.rawSources?.[0]?.origin.timestamp! + 1);
});

test("material update atomically publishes a coherent query generation; failed publication preserves the old generation", async (t) => {
  const root = await mkdtemp(path.resolve("logs/story-query-index-publication-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const f = fixture(); await f.approveDependencies();
  const store = new JsonFileStore(path.join(root, "data")); await store.save(f.document.entityId, f.document);
  const identity = { entityId: f.document.entityId, spaceId: "plain" };
  const readSources = () => store.readStoryQueryFacet!(identity.entityId, identity, "material.kind", ["source"], 32 * 1024, 128 * 1024, { countOnly: true });
  const before = await readSources();
  assert.equal(before.status, "complete");
  assert.equal(before.matchedCount, 1);
  const entityHash = createHash("sha256").update(identity.entityId).digest("hex");
  const payloadDir = path.join(root, "data", "story-projections", entityHash, "merkle-v2", "pages");
  const priorPayloadFiles = await readdir(payloadDir);
  const appendSource = (document: typeof f.document) => {
    const workspace = document.narrativeSpaces.find((space) => space.id === "plain")!.state.storyWorkspace!;
    const added = { ...structuredClone(f.source), id: "incremental-source", logicalId: "incremental-source", text: "新来源", hash: hashSpecBytes("新来源") };
    workspace.sources.push(added);
    document.narrative.storyWorkspace = workspace;
  };
  await assert.rejects(store.update(identity.entityId, (document) => appendSource(document), () => { throw new Error("injected before root publication"); }));
  const afterAbort = await readSources();
  assert.equal(afterAbort.snapshot?.commitId, before.snapshot?.commitId);
  assert.equal(afterAbort.matchedCount, 1);
  await store.update(identity.entityId, (document) => appendSource(document));
  const afterCommit = await readSources();
  assert.equal(afterCommit.status, "complete");
  assert.equal(afterCommit.coverage, "closed");
  assert.equal(afterCommit.matchedCount, 2);
  assert.notEqual(afterCommit.snapshot?.projectionHash, before.snapshot?.projectionHash);
  const nextPayloadFiles = await readdir(payloadDir);
  const newPayloadFiles = nextPayloadFiles.filter((file) => !priorPayloadFiles.includes(file));
  assert.ok(newPayloadFiles.length > 0, "the committed IndexDelta must persist changed projection payloads");
  assert.ok(newPayloadFiles.length < priorPayloadFiles.length,
    `a single source addition must reuse unchanged content-addressed pages; wrote ${newPayloadFiles.length} new payloads from ${priorPayloadFiles.length} existing pages`);
  const currentRoot = JSON.parse(await readFile(path.join(root, "data", `${entityHash}.json`), "utf8")) as { storyProjection: { queryIndexFormatVersion: number } };
  assert.equal(currentRoot.storyProjection.queryIndexFormatVersion, 2);
});

test("persistent IndexDelta replays idempotently after interrupted backfill and keeps the old root readable until commit", async (t) => {
  const root = await mkdtemp(path.resolve("logs/story-query-indexdelta-replay-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  class InterruptingStore extends JsonFileStore {
    failAfterWrites: number | undefined;
    projectionWrites = 0;
    protected override async writeProjectionFile(filePath: string, contents: string): Promise<void> {
      try { await stat(filePath); return; } catch (error) {
        if (!(typeof error === "object" && error !== null && "code" in error && error.code === "ENOENT")) throw error;
      }
      this.projectionWrites++;
      if (this.failAfterWrites !== undefined && this.projectionWrites === this.failAfterWrites) {
        this.failAfterWrites = undefined;
        throw new Error("injected projection-index interruption");
      }
      await super.writeProjectionFile(filePath, contents);
    }
  }
  const f = fixture(); await f.approveDependencies();
  const dataDir = path.join(root, "data");
  const store = new InterruptingStore(dataDir); await store.save(f.document.entityId, f.document);
  const identity = { entityId: f.document.entityId, spaceId: "plain" };
  const readSources = (reader: JsonFileStore) => reader.readStoryQueryFacet!(identity.entityId, identity, "material.kind", ["source"], 32 * 1024, 256 * 1024, { countOnly: true });
  const before = await readSources(store);
  assert.equal(before.status, "complete"); assert.equal(before.matchedCount, 1);
  const next = await store.load(f.document.entityId);
  const workspace = next.narrativeSpaces.find((space) => space.id === "plain")!.state.storyWorkspace!;
  const added = { ...structuredClone(f.source), id: "interrupted-index-source", logicalId: "interrupted-index-source", text: "可恢复的新来源", hash: hashSpecBytes("可恢复的新来源") };
  workspace.sources.push(added); next.narrative.storyWorkspace = workspace;
  store.projectionWrites = 0; store.failAfterWrites = 4;
  await assert.rejects(store.save(f.document.entityId, next), /injected projection-index interruption/u);
  const afterAbort = await readSources(store);
  assert.equal(afterAbort.status, "complete");
  assert.equal(afterAbort.snapshot?.commitId, before.snapshot?.commitId);
  assert.equal(afterAbort.matchedCount, 1);

  // A new process/store resumes by replaying deterministic content-addressed
  // writes. Already completed pages are reused and the manifest is not visible
  // until the single current-root publication succeeds.
  const restarted = new JsonFileStore(dataDir);
  await restarted.save(f.document.entityId, next);
  const afterResume = await readSources(restarted);
  assert.equal(afterResume.status, "complete");
  assert.equal(afterResume.matchedCount, 2);
  assert.notEqual(afterResume.snapshot?.commitId, before.snapshot?.commitId);
  const entityHash = createHash("sha256").update(identity.entityId).digest("hex");
  const rootRecord = JSON.parse(await readFile(path.join(dataDir, `${entityHash}.json`), "utf8")) as { storyProjection: { queryIndexFormatVersion: number } };
  assert.equal(rootRecord.storyProjection.queryIndexFormatVersion, 2);
});

test("persistent postings perform a 1000-to-25 facet screen with only the manifest and matching posting page", async (t) => {
  const root = await mkdtemp(path.resolve("logs/story-query-1000-"));
  t.after(() => rm(root, { recursive: true, force: true }));
  const f = fixture();
  const premiseSources = [0, 1].map((index) => ({ ...structuredClone(f.source), id: `premise-source-${index}`, logicalId: `premise-source-${index}`,
    hash: hashSpecBytes(`premise-${index}`), text: `premise-${index}` }));
  f.w.sources.push(...premiseSources);
  f.spec.sourceMap = [...f.spec.sourceMap, { id: "mapping-premise-protocol", span: { id: premiseSources[0]!.id, revision: premiseSources[0]!.revision, hash: premiseSources[0]!.hash,
    start: 0, end: Buffer.byteLength(premiseSources[0]!.text), fragmentHash: premiseSources[0]!.hash }, status: "mapped", componentIds: ["rule"], rationale: "second protocol fixture source" }];
  const { hash: _oldSpecHash, ...specBody } = f.spec;
  f.spec.hash = hashSpecJson(specBody) as typeof f.spec.hash;
  const protocolConfirmation = f.w.confirmations.find((confirmation) => confirmation.purpose === "protocol_semantics")!;
  protocolConfirmation.candidateHash = f.spec.hash;
  protocolConfirmation.sourceHashes = [...new Set([...protocolConfirmation.sourceHashes, premiseSources[0]!.hash])];
  f.trust(protocolConfirmation);
  const specProposal = f.w.proposals.find((proposal) => proposal.candidate.id === f.spec.id)!;
  specProposal.candidate = structuredClone(f.spec);
  f.w.receipts.find((receipt) => receipt.headId === f.spec.id)!.candidateHash = f.spec.hash;
  const natures = ["fact", "interpretation", "historical_event"] as const;
  const bases = ["explicit_statement", "observed_pattern", "causal_inference", "cross_task_abstraction", "negative_feedback"] as const;
  const claims = Array.from({ length: 1000 }, (_, index) => {
    const claim = structuredClone(f.a);
    claim.id = `claim-${String(index).padStart(4, "0")}`;
    claim.logicalId = claim.id;
    claim.text = "x";
    claim.nature = natures[Math.floor(index / bases.length) % natures.length]!;
    claim.evidence = { observationRefs: [], materialRefs: [{ kind: "source", id: f.source.id, revision: f.source.revision, hash: f.source.hash }], authority: index < 25 ? "explicit" : "inferred",
      formationBasis: bases[index % bases.length]!, confirmationRefs: [] };
    claim.judgment = { premises: premiseSources.slice(0, Math.floor(index / (natures.length * bases.length)) % 3).map((source): SpecRef => ({ kind: "source", id: source.id, revision: source.revision, hash: source.hash })),
      conclusion: "x", boundary: "x", changeConditions: [] };
    claim.hash = storyVersionHash(claim);
    return claim;
  });
  const protocolRef: SpecRef = { kind: "source", id: f.source.id, revision: f.source.revision, hash: f.source.hash };
  const scenarioRows = new Map<string, string[]>();
  for (const claim of claims) {
    const key = `${claim.nature}|${claim.evidence.formationBasis}|${claim.judgment.premises.length}`;
    const rows = scenarioRows.get(key) ?? []; rows.push(claim.id); scenarioRows.set(key, rows);
  }
  const scenarios = [...scenarioRows.entries()].slice(0, 20);
  const queryProfiles = [compileStoryQueryProfile({ protocolRef, sourceRefs: [protocolRef], compilerVersion: "test-v1", unsupportedSourceRefs: [],
    routes: [{ routeId: "explicit-claim", sourceRefs: [protocolRef], appliesToFacet: "material.kind", appliesToValues: ["fact"],
      necessarySelectors: [{ expression: { op: "eq" as const, facetId: "claim.authority", value: "explicit" }, sourceRefs: [protocolRef] }] }] }),
  ...scenarios.map(([key], index) => {
    const [nature, basis, premiseCount] = key.split("|");
    if (index % 2 === 1) {
      const secondProtocolRef: SpecRef = { kind: "source", id: premiseSources[0]!.id, revision: premiseSources[0]!.revision, hash: premiseSources[0]!.hash };
      return compileStoryQueryProfile({ protocolRef: secondProtocolRef, sourceRefs: [secondProtocolRef], compilerVersion: "acceptance-general-partition-v1", unsupportedSourceRefs: [],
        routes: [{ routeId: `scene-${index}`, sourceRefs: [secondProtocolRef], appliesToFacet: "claim.nature", appliesToValues: [nature!], necessarySelectors: [
          { expression: { op: "eq" as const, facetId: "claim.formationBasis", value: basis! }, sourceRefs: [secondProtocolRef] },
        ] }] });
    }
    return compileStoryQueryProfile({ protocolRef, sourceRefs: [protocolRef], compilerVersion: "acceptance-v1", unsupportedSourceRefs: [],
      routes: [{ routeId: `scene-${index}`, sourceRefs: [protocolRef], appliesToFacet: "material.kind", appliesToValues: ["fact"], necessarySelectors: [
        { expression: { op: "eq" as const, facetId: "claim.nature", value: nature! }, sourceRefs: [protocolRef] },
        { expression: { op: "eq" as const, facetId: "claim.formationBasis", value: basis! }, sourceRefs: [protocolRef] },
        { expression: { op: "eq" as const, facetId: "claim.premiseCount", value: Number(premiseCount) }, sourceRefs: [protocolRef] },
      ] }] });
  }), compileStoryQueryProfile({ protocolRef, sourceRefs: [protocolRef], compilerVersion: "multi-route-v1", unsupportedSourceRefs: [], routes: [
    { routeId: "facts", sourceRefs: [protocolRef], appliesToFacet: "material.kind", appliesToValues: ["fact"], necessarySelectors: [
      { expression: { op: "eq" as const, facetId: "claim.authority", value: "explicit" }, sourceRefs: [protocolRef] }] },
    { routeId: "current-story-node", sourceRefs: [protocolRef], appliesToFacet: "material.kind", appliesToValues: ["story-node"], necessarySelectors: [
      { expression: { op: "eq" as const, facetId: "material.current", value: true }, sourceRefs: [protocolRef] }] },
  ] }), compileStoryQueryProfile({ protocolRef, sourceRefs: [protocolRef], compilerVersion: "exists-v1", unsupportedSourceRefs: [], routes: [
    { routeId: "claims-with-authority", sourceRefs: [protocolRef], appliesToFacet: "material.kind", appliesToValues: ["fact"], necessarySelectors: [
      { expression: { op: "exists" as const, facetId: "claim.authority" }, sourceRefs: [protocolRef] }] },
  ] }), compileStoryQueryProfile({ protocolRef, sourceRefs: [protocolRef], compilerVersion: "negative-v1", unsupportedSourceRefs: [], routes: [
    { routeId: "not-explicit", sourceRefs: [protocolRef], appliesToFacet: "material.kind", appliesToValues: ["fact"], necessarySelectors: [
      { expression: { op: "not" as const, item: { op: "eq" as const, facetId: "claim.authority", value: "explicit" } }, sourceRefs: [protocolRef] }] },
  ] }), compileStoryQueryProfile({ protocolRef, sourceRefs: [protocolRef], compilerVersion: "missing-exists-v1", unsupportedSourceRefs: [], routes: [
    { routeId: "story-node-authority", sourceRefs: [protocolRef], appliesToFacet: "material.kind", appliesToValues: ["story-node"], necessarySelectors: [
      { expression: { op: "exists" as const, facetId: "claim.authority" }, sourceRefs: [protocolRef] }] },
  ] })];
  f.w.queryProfiles = queryProfiles;
  f.story.facts = claims;
  f.story.dependencies.scope = claims.map(storyClaimRef);
  f.syncStory();
  try { validateStoryWorkspace(f.w, { entityId: f.document.entityId, spaceId: "plain", taskIds: new Set(["task"]) }); }
  catch (error) { assert.fail(error instanceof Error ? error.message : String(error)); }
  await f.approveDependencies();
  const store = new JsonFileStore(path.join(root, "data"));
  await store.save(f.document.entityId, f.document);
  const entityHash = createHash("sha256").update(f.document.entityId).digest("hex");
  const currentRoot = JSON.parse(await readFile(path.join(root, "data", `${entityHash}.json`), "utf8")) as { authority: { file: string } };
  const fullAuthorityBytesForTest = Buffer.byteLength(await readFile(path.join(root, "data", "authority", entityHash, currentRoot.authority.file), "utf8"));
  store.load = async () => { throw new Error("full authority load forbidden"); };
  store.loadIndex = async () => { throw new Error("full authority index forbidden"); };
  const identity = { entityId: f.document.entityId, spaceId: "plain", taskId: "task" };
  const result = await store.readStoryQueryFacet!(identity.entityId, identity, "claim.authority", ["explicit"], 32 * 1024, 128 * 1024);
  assert.equal(result.status, "complete");
  assert.equal(result.coverage, "closed");
  assert.equal(result.ownerCount, 1000); // This facet applies to claims, not the owning story node.
  assert.equal(result.entries.length, 25);
  assert.equal(result.unmatchedCount, 975);
  assert.equal(result.costs.postingEntries, 25);
  assert.equal(result.costs.pageReads, 12); // Five authenticated radix-index pages for each payload page.
  assert.deepEqual(result.entries.map((entry) => entry.ref.id).sort(), claims.slice(0, 25).map((claim) => claim.id).sort());
  const reader = new StoryWorkspaceReader(store, { ...f.context, verifyQueryProfile: (profile) => {
    const activeSpec = f.w.specVersions.find((spec) => spec.id === f.w.heads.specId);
    const mapped = activeSpec?.sourceMap.some((mapping) => mapping.status === "mapped" && mapping.span.id === profile.protocolRef.id &&
      mapping.span.revision === profile.protocolRef.revision && mapping.span.hash === profile.protocolRef.hash) === true;
    const mappedHashes = [...new Set((activeSpec?.sourceMap ?? []).filter((mapping) => mapping.status === "mapped").map((mapping) => mapping.span.hash))].sort();
    return mapped && activeSpec !== undefined && f.w.heads.specId === f.spec.id && f.w.confirmations.some((confirmation) =>
      confirmation.purpose === "protocol_semantics" && confirmation.candidateHash === activeSpec.hash && JSON.stringify([...confirmation.sourceHashes].sort()) === JSON.stringify(mappedHashes) &&
      f.context.verifyConfirmation(confirmation, identity));
  } });
  const persistedProfile = await store.readStoryQueryProfile!(identity.entityId, identity, queryProfiles[0]!.profileHash, 32 * 1024, 128 * 1024);
  assert.equal(persistedProfile.status, "complete");
  assert.equal(persistedProfile.profile?.profileHash, queryProfiles[0]!.profileHash);
  const query = await reader.queryNecessaryRoutes({ identity, maxCandidates: 100, maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024,
    profileHash: queryProfiles[0]!.profileHash });
  assert.equal(query.status, "complete");
  assert.equal(query.coverage, "closed");
  assert.equal(query.candidates.length, 25);
  assert.equal(query.excludedCount, 975); // The query universe is the 1000 claims covered by this facet.
  assert.equal(query.costs.postingCalls, 2); // one count-only route-applicability read plus one matching facet read
  assert.equal(query.costs.postingEntries, 25);
  const permissionReader = new StoryWorkspaceReader(store, { ...f.context, canReadMaterial: (_identity, material) => material.id !== claims[0]!.id,
    verifyQueryProfile: () => true });
  const permissionChallenge = await permissionReader.queryNecessaryRoutes({ identity, profileHash: queryProfiles[0]!.profileHash, maxCandidates: 100,
    maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024 });
  assert.ok(permissionChallenge.status === "incomplete" || permissionChallenge.status === "unavailable");
  assert.equal(permissionChallenge.coverage, "open");
  assert.equal(permissionChallenge.excludedCount, 0);
  const multiRoute = await reader.queryNecessaryRoutes({ identity, profileHash: queryProfiles.at(-4)!.profileHash, maxCandidates: 100,
    maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024 });
  assert.equal(multiRoute.status, "complete");
  assert.equal(multiRoute.coverage, "closed");
  assert.equal(multiRoute.candidates.length, 26);
  assert.equal(multiRoute.excludedCount, 975);
  assert.equal(multiRoute.candidates.some((candidate) => candidate.kind === "story-node"), true);
  const existsQuery = await reader.queryNecessaryRoutes({ identity, profileHash: queryProfiles.at(-3)!.profileHash, maxCandidates: 1100,
    maxPageBytes: 32 * 1024, maxTotalBytes: 2 * 1024 * 1024 });
  assert.equal(existsQuery.status, "complete", JSON.stringify(existsQuery));
  assert.equal(existsQuery.candidates.length, 1000);
  assert.equal(existsQuery.excludedCount, 0);
  const overBudgetPresence = await reader.queryNecessaryRoutes({ identity, profileHash: queryProfiles.at(-3)!.profileHash, maxCandidates: 1100,
    maxPageBytes: 32 * 1024, maxTotalBytes: 64 * 1024 });
  assert.equal(overBudgetPresence.coverage, "open");
  assert.equal(overBudgetPresence.excludedCount, 0);
  assert.ok(overBudgetPresence.status === "incomplete" || overBudgetPresence.status === "unavailable",
    "a truncated all-values presence posting must fail open rather than appear closed");
  const negativeQuery = await reader.queryNecessaryRoutes({ identity, profileHash: queryProfiles.at(-2)!.profileHash, maxCandidates: 1100,
    maxPageBytes: 32 * 1024, maxTotalBytes: 2 * 1024 * 1024 });
  assert.equal(negativeQuery.status, "complete");
  assert.equal(negativeQuery.candidates.length, 975);
  assert.equal(negativeQuery.excludedCount, 25);
  const missingField = await reader.queryNecessaryRoutes({ identity, profileHash: queryProfiles.at(-1)!.profileHash, maxCandidates: 10,
    maxPageBytes: 32 * 1024, maxTotalBytes: 128 * 1024 });
  assert.equal(missingField.coverage, "open");
  assert.equal(missingField.excludedCount, 0);
  assert.ok(missingField.unresolved.some((item) => item.reason.includes("exists_presence_coverage_open")));
  const intentQuery = await reader.queryIntent({ identity, profileHash: queryProfiles[0]!.profileHash, maxCandidates: 100, maxPageBytes: 32 * 1024,
    maxTotalBytes: 128 * 1024, intent: { identity, operation: "find", profileHash: queryProfiles[0]!.profileHash, targetRefs: [],
      facetTransitions: [], textHints: [{ text: "x", observationIds: ["current-observation"] }], unknowns: [] } });
  assert.equal(intentQuery.status, "complete");
  assert.deepEqual(intentQuery.candidates, query.candidates);
  const mismatchedIntent = await reader.queryIntent({ identity, profileHash: queryProfiles[0]!.profileHash, maxCandidates: 100, maxPageBytes: 32 * 1024,
    maxTotalBytes: 128 * 1024, intent: { identity: { ...identity, taskId: "another-task" }, operation: "find", profileHash: queryProfiles[0]!.profileHash,
      targetRefs: [], facetTransitions: [], textHints: [], unknowns: [] } });
  assert.equal(mismatchedIntent.coverage, "open");
  assert.equal(mismatchedIntent.excludedCount, 0);
  const qualification = await reader.readMaterials({ identity, refs: query.candidates, purpose: "current_basis", layer: "directory",
    budget: { ...storyReadBudget, maxRefs: 100, maxQualificationNodes: 2000 } });
  assert.equal(qualification.status, "complete", `qualification failed after initial screen: ${JSON.stringify({ uncovered: qualification.uncovered,
    materials: qualification.materials.map((material) => [material.ref.id, material.status, material.qualification]) })}`);
  assert.equal(qualification.materials.length, query.candidates.length);
  assert.equal(qualification.projectionSnapshot?.commitId, query.snapshot?.commitId);
  assert.ok(qualification.costs.physical.measured);
  assert.ok(qualification.costs.physical.bytes < fullAuthorityBytesForTest);
  assert.equal(qualification.materials.every((material) => material.qualification?.status === "eligible"), true);
  const projectedCandidates = await reader.readScreeningRows(identity, query.candidates, 32 * 1024, 128 * 1024);
  assert.equal(projectedCandidates.status, "complete");
  assert.equal(projectedCandidates.snapshot?.commitId, query.snapshot?.commitId);
  assert.equal(projectedCandidates.snapshot?.commitId, qualification.projectionSnapshot?.commitId);
  assert.equal(new Set(projectedCandidates.rows.map((row) => row.ref.id)).size, query.candidates.length);
  assert.equal(projectedCandidates.costs.pageReads, query.candidates.length * 6);
  assert.ok(projectedCandidates.costs.pageBytes < claims.reduce((total, claim) => total + Buffer.byteLength(JSON.stringify(claim)), 0));

  // Freeze twenty common cases and keep their oracle out of the query call.
  // Each case needs thirteen facts for fine screening; its three necessary
  // structural facets conservatively return the full 22–23-owner bucket.
  let efficientScenes = 0;
  const sceneMetrics: Array<{ index: number; profile: string; owners: number; candidates: number; excluded: number; oracleNeeded: number }> = [];
  for (const [index, [key, ids]] of scenarios.entries()) {
    const profile = queryProfiles[index + 1]!;
    const screened = await reader.queryNecessaryRoutes({ identity, profileHash: profile.profileHash, maxCandidates: 256, maxPageBytes: 32 * 1024, maxTotalBytes: 1024 * 1024 });
    const candidateIds = new Set(screened.candidates.map((candidate) => candidate.id));
    const oracleNeeded = ids.slice(0, 13); // independent fixture oracle, never passed to query
    assert.equal(oracleNeeded.every((id) => candidateIds.has(id)), true, `scene ${index} lost a fine-screen-required claim: ${JSON.stringify({ key, result: screened, missing: oracleNeeded.filter((id) => !candidateIds.has(id)) })}`);
    assert.equal(screened.excludedCount / screened.scopeOwnerCount >= 0.8, true, `scene ${index} did not meet the initial-screen efficiency target: ${JSON.stringify({ key, profile: profile.protocolRef.id, status: screened.status, coverage: screened.coverage, candidates: screened.candidates.length, excluded: screened.excludedCount, scopeOwnerCount: screened.scopeOwnerCount, unresolved: screened.unresolved })}`);
    assert.equal(screened.excludedCount + screened.candidates.length, screened.scopeOwnerCount, `scene ${index} scope partition does not conserve owner count`);
    const localScreen = await reader.readScreeningRows(identity, screened.candidates, 32 * 1024, 1024 * 1024);
    assert.equal(localScreen.status, "complete", `scene ${index} could not read candidate screening projection`);
    assert.equal(localScreen.snapshot?.commitId, screened.snapshot?.commitId, `scene ${index} mixed query and fine-screen snapshots`);
    assert.equal(new Set(localScreen.rows.map((row) => row.ref.id)).size, screened.candidates.length,
      `scene ${index} loaded screening text outside the candidate set`);
    assert.equal(localScreen.rows.some((row) => oracleNeeded.includes(row.ref.id)), true,
      `scene ${index} omitted all oracle-required material from local fine-screen reads`);
    sceneMetrics.push({ index, profile: profile.protocolRef.id === protocolRef.id ? "selector-profile-A" : "selector-profile-B",
      owners: screened.scopeOwnerCount, candidates: screened.candidates.length, excluded: screened.excludedCount, oracleNeeded: oracleNeeded.length });
    if (screened.excludedCount / screened.scopeOwnerCount >= 0.8) efficientScenes++;
  }
  assert.equal(scenarios.length, 20);
  assert.equal(efficientScenes / scenarios.length >= 0.8, true);
  const secondProtocol = fixture();
  secondProtocol.source.text = "先验证事实，再形成结论。材料按性质、形成依据和前提数量分类；只有三项均满足本轮条件的材料才进入候选，字段缺失时必须保留未决。阶段规则只适用于已核对的项目材料。";
  secondProtocol.source.hash = hashSpecBytes(secondProtocol.source.text);
  secondProtocol.spec.protocolId = "second-protocol";
  secondProtocol.spec.protocolVersion = "2";
  secondProtocol.spec.sourceMap = secondProtocol.spec.sourceMap.map((mapping) => ({ ...mapping, span: { ...mapping.span,
    hash: secondProtocol.source.hash, fragmentHash: secondProtocol.source.hash, end: Buffer.byteLength(secondProtocol.source.text) } }));
  const { hash: _oldHash, ...secondSpecBody } = secondProtocol.spec;
  secondProtocol.spec.hash = hashSpecJson(secondSpecBody) as typeof secondProtocol.spec.hash;
  secondProtocol.document.narrativeSpaces[0]!.protocolId = "second-protocol";
  const secondConfirmation = secondProtocol.w.confirmations.find((record) => record.purpose === "protocol_semantics")!;
  secondConfirmation.candidateHash = secondProtocol.spec.hash;
  secondConfirmation.sourceHashes = [secondProtocol.source.hash];
  secondProtocol.trust(secondConfirmation);
  secondProtocol.w.proposals.find((proposal) => proposal.candidate.id === secondProtocol.spec.id)!.candidate = structuredClone(secondProtocol.spec);
  secondProtocol.w.receipts.find((receipt) => receipt.headId === secondProtocol.spec.id)!.candidateHash = secondProtocol.spec.hash;
  const secondProtocolRef: SpecRef = { kind: "source", id: secondProtocol.source.id, revision: secondProtocol.source.revision, hash: secondProtocol.source.hash };
  secondProtocol.w.sources.push(...premiseSources.map((source) => structuredClone(source)));
  const secondClaims = new Map<string, typeof claims[number]>();
  secondProtocol.story.facts = claims.map((claim) => {
    const copy = structuredClone(claim);
    copy.id = `second-${claim.id}`; copy.logicalId = copy.id;
    copy.evidence.materialRefs = [secondProtocolRef];
    copy.judgment.premises = premiseSources.slice(0, claim.judgment.premises.length).map((source): SpecRef => ({ kind: "source", id: source.id, revision: source.revision, hash: source.hash }));
    copy.hash = storyVersionHash(copy);
    secondClaims.set(claim.id, copy);
    return copy;
  });
  const secondProtocolProfiles = scenarios.map(([key], index) => {
    const [nature, basis, premiseCount] = key.split("|");
    return compileStoryQueryProfile({ protocolRef: secondProtocolRef, sourceRefs: [secondProtocolRef], compilerVersion: "independent-protocol-matrix-v1",
      unsupportedSourceRefs: [], routes: [{ routeId: `independent-scene-${index}`, sourceRefs: [secondProtocolRef], appliesToFacet: "material.kind", appliesToValues: ["fact"],
        necessarySelectors: [
          { expression: { op: "eq" as const, facetId: "claim.nature", value: nature! }, sourceRefs: [secondProtocolRef] },
          { expression: { op: "eq" as const, facetId: "claim.formationBasis", value: basis! }, sourceRefs: [secondProtocolRef] },
          { expression: { op: "eq" as const, facetId: "claim.premiseCount", value: Number(premiseCount) }, sourceRefs: [secondProtocolRef] },
        ] }] });
  });
  secondProtocol.w.queryProfiles = secondProtocolProfiles;
  secondProtocol.syncStory();
  await secondProtocol.approveDependencies();
  validateStoryWorkspace(secondProtocol.w, { entityId: secondProtocol.document.entityId, spaceId: "plain", taskIds: new Set(["task"]) });
  const secondStore = new JsonFileStore(path.join(root, "second-protocol-data"));
  await secondStore.save(secondProtocol.document.entityId, secondProtocol.document);
  const secondIdentity = { entityId: secondProtocol.document.entityId, spaceId: "plain", taskId: "task" };
  const secondReader = new StoryWorkspaceReader(secondStore, { ...secondProtocol.context, verifyQueryProfile: (candidate) => candidate.protocolRef.id === secondProtocol.source.id &&
    candidate.protocolRef.hash === secondProtocol.source.hash && secondProtocol.w.confirmations.some((record) => record.purpose === "protocol_semantics" &&
      record.candidateHash === secondProtocol.spec.hash && secondProtocol.context.verifyConfirmation(record, secondIdentity)) });
  const secondSceneMetrics: Array<{ index: number; owners: number; candidates: number; excluded: number; oracleNeeded: number }> = [];
  for (const [index, [key, ids]] of scenarios.entries()) {
    const profile = secondProtocolProfiles[index]!;
    const screened = await secondReader.queryNecessaryRoutes({ identity: secondIdentity, profileHash: profile.profileHash, maxCandidates: 256,
      maxPageBytes: 32 * 1024, maxTotalBytes: 1024 * 1024 });
    const candidateIds = new Set(screened.candidates.map((candidate) => candidate.id));
    const oracleNeeded = ids.slice(0, 13).map((id) => secondClaims.get(id)!.id);
    assert.equal(screened.status, "complete", `independent protocol scene ${index} did not close: ${JSON.stringify(screened)}`);
    assert.equal(oracleNeeded.every((id) => candidateIds.has(id)), true, `independent protocol scene ${index} lost a required candidate`);
    assert.equal(screened.scopeOwnerCount, 1000);
    assert.equal(screened.excludedCount + screened.candidates.length, 1000);
    assert.equal(screened.excludedCount / screened.scopeOwnerCount >= 0.8, true);
    const localScreen = await secondReader.readScreeningRows(secondIdentity, screened.candidates, 32 * 1024, 1024 * 1024);
    assert.equal(localScreen.status, "complete");
    assert.equal(localScreen.snapshot?.commitId, screened.snapshot?.commitId);
    secondSceneMetrics.push({ index, owners: screened.scopeOwnerCount, candidates: screened.candidates.length, excluded: screened.excludedCount, oracleNeeded: oracleNeeded.length });
  }
  const repeat = await secondReader.queryNecessaryRoutes({ identity: secondIdentity, profileHash: secondProtocolProfiles[0]!.profileHash, maxCandidates: 256,
    maxPageBytes: 32 * 1024, maxTotalBytes: 1024 * 1024 });
  assert.deepEqual(repeat.candidates, (await secondReader.queryNecessaryRoutes({ identity: secondIdentity, profileHash: secondProtocolProfiles[0]!.profileHash, maxCandidates: 256,
    maxPageBytes: 32 * 1024, maxTotalBytes: 1024 * 1024 })).candidates);
  const independentPermissionReader = new StoryWorkspaceReader(secondStore, { ...secondProtocol.context,
    canReadMaterial: (_identity, material) => material.id !== secondClaims.get(scenarios[0]![1][0]!)!.id, verifyQueryProfile: () => true });
  const permissionQuery = await independentPermissionReader.queryNecessaryRoutes({ identity: secondIdentity, profileHash: secondProtocolProfiles[0]!.profileHash, maxCandidates: 256,
    maxPageBytes: 32 * 1024, maxTotalBytes: 1024 * 1024 });
  assert.equal(permissionQuery.coverage, "open"); assert.equal(permissionQuery.excludedCount, 0);
  const exhausted = await secondReader.queryNecessaryRoutes({ identity: secondIdentity, profileHash: secondProtocolProfiles[0]!.profileHash, maxCandidates: 256,
    maxPageBytes: 32 * 1024, maxTotalBytes: 1 });
  assert.equal(exhausted.coverage, "open"); assert.equal(exhausted.excludedCount, 0);
  process.stdout.write(`D-A persistent frozen scenario metrics ${JSON.stringify({ efficientScenes, totalScenes: scenarios.length, recall: "100%", falseExclusions: 0,
    pipeline: { candidates: query.candidates.length, qualificationReads: qualification.costs.physical.reads, qualificationBytes: qualification.costs.physical.bytes,
      fullAuthorityBytes: fullAuthorityBytesForTest, screeningPages: projectedCandidates.costs.pageReads, screeningBytes: projectedCandidates.costs.pageBytes,
      allFromCommit: query.snapshot?.commitId === qualification.projectionSnapshot?.commitId && query.snapshot?.commitId === projectedCandidates.snapshot?.commitId },
    secondProtocol: { scenes: secondSceneMetrics.length, recall: "100%", falseExclusions: 0, repeatStable: true, permissionOpen: permissionQuery.coverage === "open",
      byteBudgetOpen: exhausted.coverage === "open", sceneMetrics: secondSceneMetrics }, sceneMetrics })}\n`);
});

