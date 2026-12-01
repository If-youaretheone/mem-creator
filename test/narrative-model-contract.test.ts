import assert from "node:assert/strict";
import test from "node:test";
import { bindNarrativeInterface, NarrativeContractError, parseNarrativeModelOutput, type NarrativeInterfaceAliases } from "../src/protocol/narrative-model-contract.js";
import { hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { compileConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import { evaluateSpec } from "../src/protocol/narrative-spec-evaluator.js";
import { action, approved, baseComponents, eq, inputFor, known, options, phase, rule, variable } from "./narrative-spec-fixtures.js";
import type { SpecComponent } from "../src/protocol/narrative-spec-types.js";

const vocabulary = { variables: { ready: [true, false] }, actionIds: ["accept"], phases: [{ id: "p", order: 0 }] };
const output = (components: SpecComponent[] = baseComponents()) => ({ components,
  mappings: [{ sourceId: "s0", status: "mapped", componentIds: components.map((c) => c.id), rationale: "Finite fixture source supports the listed components" }], issues: [] });
const contractError = (kind: NarrativeContractError["kind"]) => (e: unknown) => e instanceof NarrativeContractError && e.kind === kind;

test("model contract binds facts and expected actions without changing the candidate or granting approval", async () => {
  const raw = output();
  const before = hashSpecJson(raw);
  const parsed = parseNarrativeModelOutput(raw, ["s0"]);
  const binding = bindNarrativeInterface(parsed.components, vocabulary);
  const input = inputFor(parsed.components);
  assert.notEqual(compileConfirmedSpec(input).status, "ready");
  const compiled = compileConfirmedSpec(await approved(input));
  assert.equal(compiled.status, "ready");
  if (compiled.status !== "ready") throw new Error("unreachable");
  const result = evaluateSpec(compiled.executable, options(compiled.executable, binding.facts({ ready: known(true) })));
  assert.equal(result.action?.actionId, binding.action("accept"));
  assert.equal(hashSpecJson(raw), before);
  assert.deepEqual(binding.facts({}), {});
  assert.throws(() => binding.facts({ readiness: known(true) }), contractError("binding"));
  assert.throws(() => binding.action("a_accept"), contractError("binding"));
});

test("explicit complete aliases bind a historical vocabulary; no guessing or candidate rewrite", () => {
  const raw = output([variable("v_ready"), phase("p_decision"), action("a_accept"), rule("r", eq("v_ready", true), ["a_accept"], { phaseId: "p_decision" })]);
  const parsed = parseNarrativeModelOutput(raw, ["s0"]);
  const before = hashSpecJson(parsed);
  assert.throws(() => bindNarrativeInterface(parsed.components, vocabulary), contractError("binding"));
  const binding = bindNarrativeInterface(parsed.components, vocabulary, {
    variables: { ready: "v_ready" }, actions: { accept: "a_accept" }, phases: { p: "p_decision" },
  });
  assert.deepEqual(binding.facts({ ready: false }), { v_ready: false });
  assert.equal(binding.action("accept"), "a_accept");
  assert.equal(hashSpecJson(parsed), before);
  const invalidAliases: NarrativeInterfaceAliases[] = [
    { variables: {}, actions: { accept: "a_accept" }, phases: { p: "p_decision" } },
    { variables: { ready: "v_ready", extra: "v_ready" }, actions: { accept: "a_accept" } },
    { variables: { ready: "missing" }, actions: { accept: "a_accept" } },
    { variables: { ready: "v_ready" }, actions: { accept: "v_ready" } },
  ];
  for (const aliases of invalidAliases) assert.throws(() => bindNarrativeInterface(parsed.components, vocabulary, aliases), contractError("binding"));
});

test("interface binding rejects collisions, domain mismatches, extra IDs and phase-order mismatches", () => {
  const components = baseComponents();
  assert.throws(() => bindNarrativeInterface(components, { ...vocabulary, variables: { ready: [true] } }), contractError("binding"));
  assert.throws(() => bindNarrativeInterface([...components, variable("other")], vocabulary), contractError("binding"));
  assert.throws(() => bindNarrativeInterface([...components, action("accept")], vocabulary), contractError("binding"));
  assert.throws(() => bindNarrativeInterface(components, { ...vocabulary, phases: [{ id: "p", order: 1 }] }), contractError("binding"));
  assert.throws(() => bindNarrativeInterface(components, { ...vocabulary, actionIds: ["accept", "accept"] }), contractError("binding"));
  assert.throws(() => bindNarrativeInterface([variable("v")], { variables: { a: [true, false], b: [true, false] }, actionIds: [] }, {
    variables: { a: "v", b: "v" }, actions: {},
  }), contractError("binding"));
});

// Minimal reproductions of observed failures, independent of ignored experiment logs.
const malformed: { name: string; kind: NarrativeContractError["kind"]; change: (raw: any) => void }[] = [
  { name: "missing componentIds", kind: "structure", change: (r) => { delete r.mappings[0].componentIds; } },
  { name: "missing issues", kind: "structure", change: (r) => { delete r.issues; } },
  { name: "invented approval", kind: "structure", change: (r) => { r.approved = true; } },
  { name: "missing action preconditions", kind: "structure", change: (r) => { delete r.components[2].content.preconditions; } },
  { name: "probe without variables", kind: "structure", change: (r) => { r.components[2].content.exit = "probe"; } },
  { name: "numeric finite value", kind: "structure", change: (r) => { r.components[0].content.domain = [1, 2]; } },
  { name: "empty ID", kind: "structure", change: (r) => { r.components[0].id = " "; } },
  { name: "unsupported expression operator", kind: "structure", change: (r) => { r.components[3].content.when = { op: "sum", variableId: "ready" }; } },
  { name: "wrong phase reference", kind: "reference", change: (r) => { r.components[3].content.phaseId = "p_decision"; } },
  { name: "wrong probe reference", kind: "reference", change: (r) => { r.components[2].content.probes = ["v_ready"]; } },
  { name: "action used as phase", kind: "reference", change: (r) => { r.components[3].content.phaseId = "accept"; } },
  { name: "undeclared condition variable", kind: "reference", change: (r) => { r.components[3].content.when.variableId = "v_ready"; } },
  { name: "out-of-domain assignment", kind: "reference", change: (r) => { r.components[3].content.derive = { ready: "yes" }; } },
  { name: "unknown action reference", kind: "reference", change: (r) => { r.components[3].content.actionIds = ["a_accept"]; } },
  { name: "duplicate component ID", kind: "reference", change: (r) => { r.components.push(r.components[0]); } },
  { name: "invented source", kind: "reference", change: (r) => { r.mappings[0].sourceId = "not-supplied"; } },
  { name: "duplicate source mapping", kind: "reference", change: (r) => { r.mappings.push(r.mappings[0]); } },
  { name: "missing source coverage", kind: "reference", change: (r) => { r.mappings = []; } },
  { name: "unmapped component", kind: "reference", change: (r) => { r.mappings[0].componentIds.pop(); } },
  { name: "nonmapped status with components", kind: "structure", change: (r) => { r.mappings[0].status = "unclear"; } },
  { name: "mapped with empty components", kind: "structure", change: (r) => { r.mappings[0].componentIds = []; } },
  { name: "lossy undefined field", kind: "structure", change: (r) => { r.issues.push(undefined); } },
];
for (const c of malformed) test(`model contract rejects ${c.name} before semantic review`, () => {
  const raw = output(); c.change(raw);
  assert.throws(() => parseNarrativeModelOutput(raw, ["s0"]), contractError(c.kind));
});

test("bounded expressions and boolean preconditions are checked without model calls", () => {
  const raw = output();
  let expression: unknown = eq("ready", true);
  for (let i = 0; i < 34; i++) expression = { op: "not", term: expression };
  (raw.components[3]!.content as Record<string, unknown>).when = expression;
  assert.throws(() => parseNarrativeModelOutput(raw, ["s0"]), contractError("structure"));
  const enumeration = output([variable("state", ["yes", "no"]), phase(), action("go", { preconditions: ["state"] })]);
  assert.throws(() => parseNarrativeModelOutput(enumeration, ["s0"]), contractError("reference"));
});

for (const status of ["unclear", "conflict", "unsupported", "not_applicable", "example"] as const) {
  test(`semantic ${status} is a valid model result with explicit empty componentIds`, () => {
    const raw = { components: [], mappings: [{ sourceId: "s0", status, componentIds: [], rationale: "The source cannot supply an executable judgment" }], issues: [] };
    assert.equal(parseNarrativeModelOutput(raw, ["s0"]).mappings[0]!.status, status);
  });
}

test("host source bindings are checked separately; no extra missing-field repair is performed", () => {
  assert.throws(() => parseNarrativeModelOutput(output(), ["s0", "s0"]), contractError("binding"));
  assert.throws(() => parseNarrativeModelOutput(output(), [" s0"]), contractError("binding"));
  const raw = { components: [{ id: "principle", kind: "principle" }], mappings: [], issues: [] };
  assert.throws(() => parseNarrativeModelOutput(raw, []), contractError("structure"));
});
