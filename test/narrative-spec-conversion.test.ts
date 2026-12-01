import assert from "node:assert/strict";
import test from "node:test";
import { canonicalSpecJson, hashSpecBytes, hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { confirmSpecCandidate, convertSpecCandidate } from "../src/protocol/narrative-spec-conversion.js";
import { readSpecSources } from "../src/protocol/narrative-spec-sources.js";
import type { ConvertSpecInput } from "../src/protocol/narrative-spec-conversion.js";
import type { SpecSource, SpecSourceMapping } from "../src/protocol/narrative-spec-types.js";

const scope = { id: "example", description: "Only the declared scenario" };
const identity = { entityId: "person", spaceId: "space" };
function source(id: string, text: string, kind: SpecSource["kind"] = "protocol"): SpecSource {
  return { id, logicalId: id, revision: 1, hash: hashSpecBytes(text), text, kind, scope, createdAt: 1 };
}
function mapping(item: SpecSource, id: string, target: string): SpecSourceMapping {
  return { id, status: "mapped", span: { id: item.id, revision: item.revision, hash: item.hash, start: 0,
    end: Buffer.byteLength(item.text), fragmentHash: item.hash }, componentIds: [target], rationale: "explicit statement" };
}
function fixture(): ConvertSpecInput {
  const prose = source("prose", "先验证样例，再决定下一步。");
  return { identity, scope, sources: [prose], candidate: { protocolId: "fictional", protocolVersion: "1", scope,
    components: [{ id: "first", kind: "principle", content: { action: "verify" } }] }, mappings: [mapping(prose, "m1", "first")] };
}
async function approve(input: ConvertSpecInput) {
  const first = convertSpecCandidate(input);
  assert.ok(first.candidateHash);
  const result = await confirmSpecCandidate({ candidateHash: first.candidateHash, sourceHashes: first.sourceHashes,
    scope, decision: "approved", credential: "trusted", createdAt: 1,
    authenticate: async (credential) => credential === "trusted" ? { reviewerId: "author" } : undefined });
  assert.equal(result.status, "confirmed");
  if (result.status !== "confirmed") throw new Error("unreachable");
  return result.confirmation;
}

test("canonical hashing rejects lossy values and preserves meaningful order", () => {
  assert.equal(hashSpecJson({ b: 2, a: 1 }), hashSpecJson({ a: 1, b: 2 }));
  assert.notEqual(hashSpecJson([1, 2]), hashSpecJson([2, 1]));
  for (const bad of [undefined, NaN, Infinity, { x: undefined }, [undefined], new Date(), "\ud800", Array(1)]) {
    assert.throws(() => canonicalSpecJson(bad));
  }
});

test("prose and independently organized supplementary material require authenticated review", async () => {
  const first = fixture();
  assert.equal(convertSpecCandidate(first).status, "incomplete");
  const confirmation = await approve(first);
  assert.equal(convertSpecCandidate({ ...first, confirmations: [confirmation] }).status, "incomplete");
  assert.equal(convertSpecCandidate({ ...first, confirmations: [confirmation], verifyConfirmation: () => true }).status, "complete");
  const intro = source("intro", "先选择方向。");
  const supplement = source("supplement", "如证据不足，先获取证据。", "supplement");
  const second: ConvertSpecInput = { identity, scope, sources: [intro, supplement],
    candidate: { protocolId: "different", protocolVersion: "1", scope, components: [
      { id: "direction", kind: "principle", content: "choose" }, { id: "probe", kind: "action", content: { object: "evidence", nature: "collect", preconditions: [], authorization: [], changeConditions: [] } }] },
    mappings: [mapping(intro, "m1", "direction"), mapping(supplement, "m2", "probe")] };
  const otherConfirmation = await approve(second);
  assert.equal(convertSpecCandidate({ ...second, confirmations: [otherConfirmation], verifyConfirmation: () => true }).status, "complete");
  const changed = { ...first, candidate: { ...first.candidate, components: [{ id: "first", kind: "principle" as const, content: "expanded" }] } };
  assert.equal(convertSpecCandidate({ ...changed, confirmations: [confirmation], verifyConfirmation: () => true }).status, "incomplete");
  assert.equal((await confirmSpecCandidate({ candidateHash: confirmation.candidateHash, sourceHashes: confirmation.sourceHashes,
    scope, decision: "approved", credential: "model-id", createdAt: 1, authenticate: async () => undefined })).status, "denied");
});

test("mapping rejects ungrounded rules, incorrect UTF-8 spans and unsupported meaning", () => {
  const base = fixture();
  const extra = { ...base, candidate: { ...base.candidate, components: [...base.candidate.components, { id: "extra", kind: "rule" as const, content: true }] } };
  assert.ok(convertSpecCandidate(extra).diagnostics.some((d) => d.code === "unsourced_component"));
  const original = base.mappings[0]!;
  const badSpan = { ...base, mappings: [{ ...original, span: { ...original.span, start: 1 } }] };
  assert.ok(convertSpecCandidate(badSpan).diagnostics.some((d) => d.code === "invalid_span"));
  const unsupported = { ...base, mappings: [{ ...original, status: "unsupported" as const, componentIds: [] }] };
  assert.equal(convertSpecCandidate(unsupported).status, "unsupported");
  const conflict = { ...base, mappings: [{ ...original, status: "conflict" as const, componentIds: [] }] };
  assert.equal(convertSpecCandidate(conflict).status, "conflict");
  const example = source("example", "A single example", "example");
  assert.ok(convertSpecCandidate({ ...base, sources: [example], mappings: [mapping(example, "x", "first")] }).diagnostics.some((d) => d.code === "unsourced_component"));
});

test("examples supplement authority and invalid states cannot pass review", async () => {
  const base = fixture();
  const example = source("example", "A single example", "example");
  const input = { ...base, sources: [...base.sources, example], mappings: [...base.mappings, mapping(example, "example-map", "first")] };
  const confirmation = await approve(input);
  assert.equal(convertSpecCandidate({ ...input, confirmations: [confirmation], verifyConfirmation: () => true }).status, "complete");
  const bad = { ...input, mappings: [{ ...input.mappings[0]!, status: "unexpected" as SpecSourceMapping["status"], componentIds: [] }, input.mappings[1]!] };
  assert.ok(convertSpecCandidate(bad).diagnostics.some((d) => d.code === "invalid_mapping_status"));
  assert.equal(convertSpecCandidate({ ...input, confirmations: [confirmation, { ...confirmation, decision: "rejected" }], verifyConfirmation: () => true }).status, "incomplete");
});

test("equivalent candidate from prose and separate materials is reviewed against each source set", async () => {
  const one = fixture();
  const lead = source("lead", "目标：先验证。 ");
  const detail = source("detail", "对象是样例。", "supplement");
  const two: ConvertSpecInput = { ...one, sources: [lead, detail], mappings: [mapping(lead, "a", "first"), mapping(detail, "b", "first")] };
  assert.deepEqual(one.candidate, two.candidate);
  assert.deepEqual(convertSpecCandidate(one).normalizedCandidate, convertSpecCandidate(two).normalizedCandidate);
  const a = await approve(one);
  const b = await approve(two);
  const verifyConfirmation = () => true;
  assert.equal(convertSpecCandidate({ ...one, confirmations: [a], verifyConfirmation }).status, "complete");
  assert.equal(convertSpecCandidate({ ...two, confirmations: [b], verifyConfirmation }).status, "complete");
  assert.equal(convertSpecCandidate({ ...two, confirmations: [a], verifyConfirmation }).status, "incomplete");
  assert.equal(convertSpecCandidate({ ...one, candidate: null } as unknown as ConvertSpecInput).status, "incomplete");
});

test("read-only source retrieval distinguishes denial, missing, stale and valid snapshot", async () => {
  const item = source("s", "正文");
  const ref = { id: item.id, revision: item.revision, hash: item.hash };
  let reads = 0;
  const provider = { read: async () => { reads++; return item; } };
  const request = { identity, sources: [ref], provider, access: { canRead: () => false } };
  assert.equal((await readSpecSources(request)).status, "denied");
  assert.equal(reads, 0);
  assert.equal((await readSpecSources({ ...request, access: { canRead: () => true }, provider: { read: async () => undefined } })).status, "unavailable");
  assert.equal((await readSpecSources({ ...request, access: { canRead: () => true }, provider: { read: async () => ({ ...item, text: "修改" }) } })).status, "stale");
  const result = await readSpecSources({ ...request, access: { canRead: () => true } });
  assert.equal(result.status, "ok");
  if (result.status === "ok") { result.sources[0]!.text = "local copy"; assert.equal(item.text, "正文"); }
});

test("review binds identity, scope, source, mapping and decision; unclear remains distinct from not applicable", async () => {
  const base = fixture();
  const confirmation = await approve(base);
  const verified = { confirmations: [confirmation], verifyConfirmation: () => true };
  const mutations: ConvertSpecInput[] = [
    { ...base, identity: { ...identity, entityId: "other" } },
    { ...base, mappings: [{ ...base.mappings[0]!, rationale: "changed" }] },
    { ...base, sources: [{ ...base.sources[0]!, revision: 2 }] },
    { ...base, scope: { ...scope, description: "changed" } },
  ];
  for (const changed of mutations) assert.notEqual(convertSpecCandidate({ ...changed, ...verified }).status, "complete");
  const original = base.mappings[0]!;
  const extra = source("note", "附加说明");
  const notApplicable: SpecSourceMapping = { ...mapping(extra, "note-map", "first"), status: "not_applicable", componentIds: [] };
  const supported = { ...base, sources: [...base.sources, extra], mappings: [original, notApplicable] };
  const reviewed = await approve(supported);
  assert.equal(convertSpecCandidate({ ...supported, confirmations: [reviewed], verifyConfirmation: () => true }).status, "complete");
  const unclear = { ...supported, mappings: [original, { ...notApplicable, status: "unclear" as const }] };
  assert.ok(convertSpecCandidate(unclear).diagnostics.some((d) => d.code === "unclear"));
  assert.notEqual(convertSpecCandidate({ ...base, ...verified, verifyConfirmation: () => false }).status, "complete");
});

test("malformed external structures are rejected while verifier faults are not swallowed", async () => {
  const base = fixture();
  for (const malformed of [null, {}, { ...base, mappings: [null] }, { ...base, sources: [{ ...base.sources[0], text: 3 }] }]) {
    assert.equal(convertSpecCandidate(malformed as ConvertSpecInput).status, "incomplete");
  }
  const confirmation = await approve(base);
  assert.throws(() => convertSpecCandidate({ ...base, confirmations: [confirmation], verifyConfirmation: () => { throw new TypeError("verifier fault"); } }), /verifier fault/);
});

test("unrepresentable rules cannot become complete even with review", async () => {
  const base = fixture();
  const item = base.sources[0]!;
  const candidate = { ...base.candidate, components: [
    { id: "r", kind: "rule" as const, content: { phaseId: "missing", when: { op: "javascript", code: "true" }, derive: {}, actionIds: [] } }
  ] };
  const input = { ...base, candidate, mappings: [mapping(item, "rule", "r")] };
  const confirmation = await approve(input);
  const report = convertSpecCandidate({ ...input, confirmations: [confirmation], verifyConfirmation: () => true });
  assert.equal(report.status, "unsupported");
});

test("finite rule references must resolve to declared domain, phase and action", async () => {
  const base = fixture();
  const components = [
    { id: "v", kind: "variable" as const, content: { domain: ["ready", "waiting"] } },
    { id: "p", kind: "phase" as const, content: { order: 0 } },
    { id: "a", kind: "action" as const, content: { object: "evidence", nature: "check", preconditions: [], authorization: [], changeConditions: [] } },
    { id: "r", kind: "rule" as const, content: { phaseId: "p", when: { op: "eq", variableId: "v", value: "ready" }, derive: { v: "waiting" }, actionIds: ["a"] } }
  ];
  const input = { ...base, candidate: { ...base.candidate, components }, mappings: components.map((c, i) => mapping(base.sources[0]!, `m${i}`, c.id)) };
  const confirmation = await approve(input);
  assert.equal(convertSpecCandidate({ ...input, confirmations: [confirmation], verifyConfirmation: () => true }).status, "complete");
  const invalid = { ...input, candidate: { ...input.candidate, components: components.map((c) => c.id === "r" ? { ...c, content: { phaseId: "p", when: { op: "eq", variableId: "v", value: "unknown" }, derive: {}, actionIds: ["a"] } } : c) } };
  assert.equal(convertSpecCandidate(invalid).status, "unsupported");
});

test("read-only source provider rejects malformed data and over-limit sources", async () => {
  const item = source("s", "正文");
  const ref = { id: item.id, revision: item.revision, hash: item.hash };
  const request = { identity, sources: [ref], access: { canRead: () => true }, provider: { read: async () => item } };
  assert.equal((await readSpecSources({ ...request, provider: { read: async () => ({ ...item, text: "\ud800" }) } })).status, "invalid_input");
  assert.equal((await readSpecSources({ ...request, provider: { read: async () => ({ ...item, text: "x".repeat(65537) }) } })).status, "limit_exceeded");
  assert.equal((await readSpecSources({ ...request, sources: [{ ...ref, revision: 0 }] })).status, "invalid_input");
  await assert.rejects(readSpecSources({ ...request, provider: { read: async () => { throw new Error("provider fault"); } } }), /provider fault/);
});
