import assert from "node:assert/strict";
import test from "node:test";
import { readFile } from "node:fs/promises";
import path from "node:path";
import { bindNarrativeInterface, NarrativeContractError, parseNarrativeModelOutput, type NarrativeInterfaceAliases } from "../src/protocol/narrative-model-contract.js";
import { parseNarrativeDependencies } from "../src/protocol/narrative-dependency-input.js";
import { hashSpecBytes, hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { compileConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import { evaluateSpec } from "../src/protocol/narrative-spec-evaluator.js";
import { verifySpec } from "../src/protocol/narrative-spec-verifier.js";
import { checkStory, type NarrativeStoryMaterial } from "../src/protocol/narrative-story-readiness.js";
import type { ConvertSpecInput } from "../src/protocol/narrative-spec-conversion.js";
import type { SpecValue } from "../src/protocol/narrative-spec-types.js";
import { approved, identity, known, options, ref } from "./narrative-spec-fixtures.js";
import { approveReview, withFormal } from "./narrative-review-fixtures.js";

// Optional replay of archived 2026-11-15 responses. No LLM client, network or memory store.
// Ordinary regression uses the independent minimal fixtures in the contract tests.
const initialDir = process.env.MEM_MODULE_NARRATIVE_REPLAY_INITIAL;
const diagnosticDir = process.env.MEM_MODULE_NARRATIVE_REPLAY_DIAGNOSTIC;
type Values = Record<string, SpecValue>;
interface Oracle {
  id: string; sources: string[][]; domains: Record<string, SpecValue[]>; actions: string[];
  truthTable: { values: Values; expected: string }[];
}
const readJson = async <T>(dir: string, name: string): Promise<T> => JSON.parse(await readFile(path.join(dir, name), "utf8")) as T;
const scope = { id: "fictional-feasibility", description: "Isolated finite fictional project; no real publication or author approval" };
const errorKind = (kind: NarrativeContractError["kind"]) => (e: unknown) => e instanceof NarrativeContractError && e.kind === kind;
const vocabulary = (p: Oracle) => ({ variables: p.domains, actionIds: p.actions, phases: [{ id: "decision", order: 0 }] });
const sourceIds = (texts: string[]) => texts.map((_, i) => `s${i}`);
function conversion(p: Oracle, raw: unknown): ConvertSpecInput {
  const texts = p.sources[0]!;
  const parsed = parseNarrativeModelOutput(raw, sourceIds(texts));
  const sources = texts.map((text, i) => ({ id: `s${i}`, logicalId: `s${i}`, revision: 1, text, hash: hashSpecBytes(text), scope,
    kind: i ? "supplement" as const : "protocol" as const, createdAt: 1 }));
  return { identity, scope, sources, candidate: { protocolId: p.id, protocolVersion: "experimental-1", scope, components: parsed.components },
    mappings: parsed.mappings.map((m, i) => {
      const s = sources.find((s) => s.id === m.sourceId)!;
      return { id: `m${i}`, status: m.status, componentIds: m.componentIds, rationale: m.rationale,
        span: { id: s.id, revision: 1, hash: s.hash, start: 0, end: Buffer.byteLength(s.text), fragmentHash: s.hash } };
    }) };
}

test("offline replay of saved feasibility responses preserves successes and rejects historical failures", {
  skip: !initialDir || !diagnosticDir,
}, async (t) => {
  for (const dir of [initialDir!, diagnosticDir!]) {
    assert.match(path.relative(path.resolve("logs"), path.resolve(dir)), /^narrative-feasibility-[^\\/]+$/);
  }
  const { oracle } = await readJson<{ oracle: Oracle[] }>(diagnosticDir!, "manifest.json");
  assert.deepEqual(oracle.map((p) => p.id), ["evidence", "recovery"]);
  const evidence = oracle[0]!;
  const compiled = new Map<string, Awaited<ReturnType<typeof replay>>>();
  async function replay(p: Oracle, dir: string, aliases?: NarrativeInterfaceAliases) {
    const { value: raw } = await readJson<{ value: unknown }>(dir, `map-${p.id}-0-0.response.json`);
    const before = hashSpecJson(raw);
    const input = conversion(p, raw);
    const binding = bindNarrativeInterface(input.candidate.components, vocabulary(p), aliases);
    assert.notEqual(compileConfirmedSpec(input).status, "ready", "Parsing cannot grant approval");
    const confirmed = await approved(input); // Test-only receipt, never a real author approval.
    const result = compileConfirmedSpec(confirmed);
    assert.equal(result.status, "ready");
    if (result.status !== "ready") throw new Error("unreachable");
    for (const row of p.truthTable) {
      const facts = binding.facts(Object.fromEntries(Object.entries(row.values).map(([key, v]) => [key, known(v)])));
      const outcome = evaluateSpec(result.executable, options(result.executable, facts));
      assert.equal(outcome.action?.actionId, binding.action(row.expected), JSON.stringify(row.values));
    }
    assert.equal(verifySpec(confirmed, withFormal(result.executable)).status, "qualified");
    assert.equal(hashSpecJson(raw), before, "Never modify an archived model candidate");
    return { spec: result.executable, binding };
  }

  await t.test("two diagnostic maps: 24 unchanged truth rows and finite C checks pass", async () => {
    for (const p of oracle) compiled.set(p.id, await replay(p, diagnosticDir!));
    assert.equal(oracle.reduce((sum, p) => sum + p.truthTable.length, 0), 24);
  });
  await t.test("initial self-consistent map: explicit aliases pass 18 rows; exact canonical binding rejects it", async () => {
    const { value: raw } = await readJson<{ value: unknown }>(initialDir!, "map-evidence-0-0.response.json");
    const input = conversion(evidence, raw);
    assert.throws(() => bindNarrativeInterface(input.candidate.components, vocabulary(evidence)), errorKind("binding"));
    await replay(evidence, initialDir!, { variables: { target: "v_target", production: "v_production", sample: "v_sample" },
      actions: Object.fromEntries(evidence.actions.map((id) => [id, `a_${id.replaceAll("-", "_")}`])), phases: { decision: "p_decision" } });
    assert.equal(evidence.truthTable.length, 18);
  });
  await t.test("seven unresolved maps fail reference validation before A", async () => {
    let rejected = 0;
    for (const p of oracle) for (const variant of [0, 1]) for (const repeat of [0, 1]) {
      if (p.id === "evidence" && variant === 0 && repeat === 0) continue;
      const { value: raw } = await readJson<{ value: unknown }>(initialDir!, `map-${p.id}-${variant}-${repeat}.response.json`);
      assert.throws(() => parseNarrativeModelOutput(raw, sourceIds(p.sources[variant]!)), errorKind("reference"));
      rejected++;
    }
    assert.equal(rejected, 7);
  });
  await t.test("ambiguous response missing componentIds is a structure failure, not semantic unsupported", async () => {
    const { value: raw } = await readJson<{ value: unknown }>(initialDir!, "negative-ambiguous.response.json");
    assert.throws(() => parseNarrativeModelOutput(raw, ["s0", "s1", "s2", "s3", "s4"]), errorKind("structure"));
  });
  await t.test("legacy reversed edges are rejected without silent reversal", async () => {
    const { value: raw } = await readJson<{ value: { edges: unknown } }>(diagnosticDir!, "revision.response.json");
    const before = hashSpecJson(raw);
    assert.throws(() => parseNarrativeDependencies(raw.edges, ["a", "b", "c", "d", "e", "f"].map((id) => ({ ref: ref(id), text: id }))), errorKind("structure"));
    assert.equal(hashSpecJson(raw), before);
  });
  await t.test("four saved fact responses retain action/readiness checks and negative controls", async () => {
    const rows: { id: string; protocol: string; values: Values }[] = [
      { id: "sample-is-not-production-2", protocol: "evidence", values: { target: "production", sample: "pass", production: "unknown" } },
      { id: "production-failed", protocol: "evidence", values: { target: "production", sample: "pass", production: "fail" } },
      { id: "revoke-evidence", protocol: "evidence", values: { target: "production", sample: "pass", production: "unknown" } },
      { id: "broad-with-rollback", protocol: "recovery", values: { impact: "broad", rollback: "verified" } },
    ];
    for (const row of rows) {
      const filename = `facts-${row.id}`;
      const { value: raw } = await readJson<{ value: { facts: Record<string, { presence: string; value: SpecValue; quote: string }>; sections: Record<string, string> } }>(initialDir!, `${filename}.response.json`);
      const request = await readJson<{ messages: { content: string }[] }>(initialDir!, `${filename}.request.json`);
      const observation = (JSON.parse(request.messages[1]!.content) as { observation: string }).observation;
      const extracted = Object.fromEntries(Object.entries(raw.facts).map(([key, f]) => {
        assert.equal(f.presence, "known"); assert.ok(f.quote.length && observation.includes(f.quote)); return [key, f.value];
      }));
      assert.deepEqual(extracted, row.values);
      const p = oracle.find((p) => p.id === row.protocol)!;
      const { spec, binding } = compiled.get(p.id)!;
      const facts = binding.facts(Object.fromEntries(Object.entries(extracted).map(([id, v]) => [id, known(v, filename)])));
      const expected = p.truthTable.find((r) => hashSpecJson(r.values) === hashSpecJson(row.values))!.expected;
      assert.equal(evaluateSpec(spec, options(spec, facts)).action?.actionId, binding.action(expected));
      const source = ref(filename);
      const section = (key: string) => {
        assert.ok(raw.sections[key]?.trim());
        return { status: "known" as const, value: { summary: raw.sections[key]!, refs: [source] } };
      };
      const context = withFormal(spec);
      const story: NarrativeStoryMaterial = { identity, specHash: spec.spec.hash, revision: context.snapshot.taskRevision,
        sections: { outline: section("outline"), archetype: section("archetype"), chapters: section("chapters"), continuation: section("continuation") },
        facts, dependencies: { status: "complete", refs: [source] } };
      const readiness = { ...context, currentRefs: [source], materialApproval: approveReview(context, "story-material", story) };
      assert.equal(checkStory(spec, story, readiness).ready, true);
      assert.equal(checkStory(spec, story, { ...readiness, materialApproval: undefined }).ready, false);
      assert.equal(checkStory(spec, story, { ...readiness, currentRefs: [] }).ready, false);
    }
  });
  t.diagnostic("Offline replay only: 0 model/network calls; 24 canonical + 18 explicit-alias truth rows, 4 fact/readiness cases; original failures preserved.");
});
