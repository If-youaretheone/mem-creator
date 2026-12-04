import assert from "node:assert/strict";
import test from "node:test";
import { evaluateSpec } from "../src/protocol/narrative-spec-evaluator.js";
import { compileConfirmedSpec, type ConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import { hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import type { SpecComponent } from "../src/protocol/narrative-spec-types.js";
import { action, approved, baseComponents, compile, eq, identity, inputFor, known, options, phase, ref, rule, unknown, variable } from "./narrative-spec-fixtures.js";

test("A confirmation compiles immutable executable data; unconfirmed, forged and changed inputs cannot run", async () => {
  const input = inputFor(baseComponents());
  assert.equal(compileConfirmedSpec(input).status, "incomplete");
  const trusted = await approved(input);
  const compiled = compileConfirmedSpec(trusted);
  assert.equal(compiled.status, "ready");
  if (compiled.status !== "ready") return;
  const spec = compiled.executable;
  assert.throws(() => { spec.spec.actions[0]!.object = "tampered"; }, TypeError);
  assert.equal(evaluateSpec(structuredClone(spec), options(spec)).stopReason, "confirmation_required");
  assert.equal(evaluateSpec({} as ConfirmedSpec, options(spec)).stopReason, "confirmation_required");
  assert.equal(compileConfirmedSpec({ ...trusted, identity: { ...identity, entityId: "other" } }).status, "incomplete");
  assert.equal(compileConfirmedSpec({ ...trusted, sources: trusted.sources.map((s) => ({ ...s, revision: 2 })) }).status, "incomplete");
  assert.equal(compileConfirmedSpec({ ...trusted, verifyConfirmation: () => false }).status, "incomplete");
  const rejected = { ...trusted, confirmations: trusted.confirmations!.map((c) => ({ ...c, decision: "rejected" as const })), verifyConfirmation: () => true };
  assert.equal(compileConfirmedSpec(rejected).status, "incomplete");
});

test("one-step convergence returns actionable provenance, conditions, snapshot and zero model/I-O costs", async () => {
  const spec = await compile(baseComponents());
  const request = options(spec);
  const baseline = { ...request, facts: structuredClone(request.facts), snapshot: structuredClone(request.snapshot), budget: { ...request.budget } };
  const result = evaluateSpec(spec, request);
  assert.equal(result.status, "action");
  assert.equal(result.depth, 1);
  assert.equal(result.stopReason, "converged");
  assert.deepEqual(result.action, { actionId: "accept", object: "production evidence", nature: "verify", preconditions: [], authorization: [], changeConditions: ["goal changes", "evidence changes"], ruleIds: ["accept-rule"] });
  assert.deepEqual(result.snapshot, request.snapshot);
  assert.ok(result.evidence.some((r) => r.kind === "source"));
  assert.ok(result.evidence.some((r) => r.id === "observation"));
  assert.equal(result.costs.states, 1); assert.equal(result.costs.edges, 0);
  assert.deepEqual(result.hypothetical, []);
  assert.equal(result.costs.modelCalls + result.costs.inputTokens + result.costs.outputTokens + result.costs.physicalReads + result.costs.physicalReadBytes, 0);
  assert.deepEqual(request, baseline);
  request.budget.maxDepth = 10;
  assert.equal(evaluateSpec(spec, request).costs.states, 1);
});

test("two differently authored ideologies execute through the same generic finite engine", async () => {
  const production = await compile(baseComponents());
  const recovery = await compile([variable("reversible"), phase(), action("safe", { object: "rollback plan", nature: "prepare" }), action("wait", { exit: "pending" }), rule("safe-rule", eq("reversible", true), ["safe"]), rule("wait-rule", eq("reversible", false), ["wait"])], true);
  assert.equal(evaluateSpec(production, options(production)).action?.actionId, "accept");
  assert.equal(evaluateSpec(recovery, options(recovery, { reversible: known(true) })).action?.actionId, "safe");
  assert.equal(evaluateSpec(recovery, options(recovery, { reversible: known(false) })).status, "pending");
  assert.equal(recovery.sourceHashes.length, 2);
  assert.equal(production.spec.protocolId === recovery.spec.protocolId, false);
});

test("all phase rules share fixed inputs; next phase sees derived results and order is immaterial", async () => {
  const components = [variable("ready"), variable("classified"), phase(), phase("q", 1), action("accept"),
    rule("derive", eq("ready", true), [], { derive: { classified: true } }),
    rule("same-phase", eq("classified", false), ["accept"]),
    rule("later-phase", eq("classified", true), ["accept"], { phaseId: "q" })];
  const a = await compile(components); const b = await compile([...components].reverse());
  for (const spec of [a, b]) {
    const result = evaluateSpec(spec, options(spec, { ready: known(true), classified: known(false) }));
    assert.equal(result.status, "action");
    assert.deepEqual(result.action?.ruleIds, ["later-phase", "same-phase"]);
  }
  const conflict = await compile([...baseComponents(), rule("clash-a", eq("ready", true), [], { derive: { ready: false } }), rule("clash-b", eq("ready", true), [], { derive: { ready: true } })]);
  assert.equal(evaluateSpec(conflict, options(conflict)).status, "conflict");
  const explicitPriority = await compile([variable("ready"), phase(), action("a"), action("b"), rule("a-rule", eq("ready", true), ["a"], { priority: 2 }), rule("b-rule", eq("ready", true), ["b"], { priority: 1 })]);
  assert.equal(evaluateSpec(explicitPriority, options(explicitPriority)).action?.actionId, "a");
});

test("unknown competing rules block action; only an explicitly authorized covering probe may proceed", async () => {
  const components = [variable("ready"), variable("goal"), phase(), action("accept"), action("probe", { exit: "probe", probes: ["ready"], authorization: ["read-production"] }), rule("accept-rule", eq("ready", true), ["accept"]), rule("probe-rule", eq("goal", true), ["probe"])];
  const spec = await compile(components);
  const request = options(spec, { ready: unknown(), goal: known(true) });
  assert.equal(evaluateSpec(spec, request).stopReason, "authorization_required");
  request.authorization.grants = ["read-production"];
  const probe = evaluateSpec(spec, request);
  assert.equal(probe.status, "probe"); assert.equal(probe.action?.actionId, "probe"); assert.deepEqual(probe.missing, ["ready"]);
  const partial = await compile([variable("ready"), variable("goal"), phase(), action("a"), action("b"), rule("a-rule", eq("goal", true), ["a"]), rule("b-rule", eq("ready", true), ["b"])]);
  assert.equal(evaluateSpec(partial, options(partial, { goal: known(true), ready: unknown() })).status, "incomplete");
  request.facts = { ready: { identity, presence: { status: "conflict", reason: "contradictory sources", refs: [ref("bad")] }, refs: [] }, goal: known(true) };
  assert.equal(evaluateSpec(spec, request).status, "conflict");
});

test("unknown derivations cannot disappear between phases; not applicable needs provenance", async () => {
  const spec = await compile([variable("ready"), variable("classified"), phase(), phase("q", 1), action("a"), rule("derive", eq("ready", true), [], { derive: { classified: true } }), rule("use", eq("classified", true), ["a"], { phaseId: "q" })]);
  assert.equal(evaluateSpec(spec, options(spec, { ready: unknown() })).status, "incomplete");
  const na = { identity, presence: { status: "not_applicable" as const, reason: "Author excludes this case", refs: [ref("exclusion")] }, refs: [] };
  assert.equal(evaluateSpec(spec, options(spec, { ready: na })).status, "incomplete");
  assert.equal(evaluateSpec(spec, options(spec, { ready: { ...na, presence: { ...na.presence, reason: "" } } })).stopReason, "invalid_fact_provenance");
});

function comparisonComponents(): SpecComponent[] {
  return [variable("state", ["initial", "good", "bad", "middle"]), phase(), action("a"), action("b"), action("preferred"), action("other"),
    rule("choose", eq("state", "initial"), ["a", "b"]), rule("good-rule", eq("state", "good"), ["preferred"]), rule("bad-rule", eq("state", "bad"), ["other"]),
    { id: "a-next", kind: "transition", content: { actionId: "a", when: eq("state", "initial"), assign: { state: "good" } } },
    { id: "b-next", kind: "transition", content: { actionId: "b", when: eq("state", "initial"), assign: { state: "bad" } } },
    { id: "prefer", kind: "selection", content: { when: eq("state", "initial"), actionIds: ["a", "b"], preferSuccessorActionIds: ["preferred"] } }];
}

test("confirmed comparison covers all branches at depth two, with temporary hypotheses only", async () => {
  const spec = await compile(comparisonComponents());
  const request = options(spec, { state: known("initial") }); request.budget.maxDepth = 8;
  const original = structuredClone(request.facts);
  const result = evaluateSpec(spec, request);
  assert.equal(result.status, "action"); assert.equal(result.action?.actionId, "a");
  assert.equal(result.depth, 2); assert.equal(result.costs.states, 3); assert.equal(result.costs.edges, 2);
  assert.equal(result.stopReason, "comparison_converged");
  assert.equal(result.hypothetical.length, 2); assert.deepEqual(request.facts, original);
  assert.ok(result.evidence.some((r) => r.id === "s0"));
  const attempt = options(spec, { state: { ...known("good"), hypothetical: true } });
  assert.equal(evaluateSpec(spec, attempt).stopReason, "invalid_fact_provenance");
});

test("no comparison, incomplete transitions, unknown branches and depth one never invent a winner", async () => {
  const original = comparisonComponents();
  const spec = await compile(original);
  assert.equal(evaluateSpec(spec, options(spec, { state: known("initial") })).stopReason, "depth_budget");
  const noComparison = await compile(original.filter((c) => c.kind !== "selection"));
  const req = options(noComparison, { state: known("initial") }); req.budget.maxDepth = 10;
  const unresolved = evaluateSpec(noComparison, req);
  assert.equal(unresolved.status, "pending"); assert.equal(unresolved.stopReason, "comparison_required"); assert.equal(unresolved.costs.edges, 0);
  const missing = await compile(original.filter((c) => c.id !== "b-next"));
  const a = options(missing, { state: known("initial") }); a.budget.maxDepth = 2;
  assert.equal(evaluateSpec(missing, a).stopReason, "transition_coverage_unknown");
  const withUnknown = await compile([...original.filter((c) => c.id !== "b-next"), variable("external"), { id: "b-next", kind: "transition", content: { actionId: "b", when: eq("external", true), assign: { state: "bad" } } }]);
  const b = options(withUnknown, { state: known("initial") }); b.budget.maxDepth = 2;
  assert.equal(evaluateSpec(withUnknown, b).stopReason, "unknown_transition");
  const multiple = await compile([...original, { id: "a-alternative", kind: "transition", content: { actionId: "a", when: eq("state", "initial"), assign: { state: "bad" } } }]);
  const c = options(multiple, { state: known("initial") }); c.budget.maxDepth = 2;
  const checked = evaluateSpec(multiple, c);
  assert.equal(checked.status, "incomplete"); assert.equal(checked.costs.edges, 3); assert.equal(checked.action, undefined);
});

test("a third layer is possible only after both necessary paths have been checked", async () => {
  const original = comparisonComponents().map((c) => c.id === "a-next" ? { ...c, content: { actionId: "a", when: eq("state", "initial"), assign: { state: "middle" } } } : c);
  const spec = await compile([...original, action("middle-action"), rule("middle-rule", eq("state", "middle"), ["middle-action"]),
    { id: "middle-next", kind: "transition", content: { actionId: "middle-action", when: eq("state", "middle"), assign: { state: "good" } } },
    { id: "other-next", kind: "transition", content: { actionId: "other", when: eq("state", "bad"), assign: { state: "bad" } } }]);
  const req = options(spec, { state: known("initial") }); req.budget.maxDepth = 6;
  const result = evaluateSpec(spec, req);
  assert.equal(result.status, "action"); assert.equal(result.action?.actionId, "a"); assert.equal(result.depth, 3);
});

test("snapshot, permissions, rule completeness, source and fact changes invalidate reuse", async () => {
  const spec = await compile(baseComponents()); const req = options(spec); const key = evaluateSpec(spec, req).cacheKey;
  for (const snapshot of [ { ...req.snapshot, specHash: hashSpecJson("stale") }, { ...req.snapshot, sourceHashes: [] }, { ...req.snapshot, identity: { ...identity, taskId: "other" } } ]) assert.equal(evaluateSpec(spec, { ...req, snapshot }).stopReason, "stale_snapshot");
  for (const status of ["unknown", "stale"] as const) assert.equal(evaluateSpec(spec, { ...req, snapshot: { ...req.snapshot, ruleIndexStatus: status } }).status, "incomplete");
  assert.equal(evaluateSpec(spec, { ...req, authorization: { ...req.authorization, version: "p2" } }).stopReason, "authorization_required");
  for (const changed of [ { ...req, facts: { ready: known(false) } }, { ...req, snapshot: { ...req.snapshot, taskRevision: "b2" } }, { ...req, snapshot: { ...req.snapshot, ruleIndexVersion: "i2" } }, { ...req, budget: { ...req.budget, maxStates: 2 } } ]) assert.notEqual(evaluateSpec(spec, changed).cacheKey, key);
  assert.equal(evaluateSpec(spec, options(spec, { ready: { ...known(true), identity: { ...identity, entityId: "other" } } })).stopReason, "invalid_fact_provenance");
  assert.equal(evaluateSpec(spec, options(spec, { ready: { ...known(true), refs: [] } })).stopReason, "invalid_fact_provenance");
  assert.equal(evaluateSpec(spec, options(spec, { ready: known("not-in-domain") })).status, "unsupported");
  assert.equal(evaluateSpec(spec, options(spec, { ready: { ...known(true), freshness: "stale" } })).status, "incomplete");
});

test("each independent budget and cancellation exits without an action or false proof", async () => {
  const spec = await compile(comparisonComponents());
  const req = options(spec, { state: known("initial") }); req.budget.maxDepth = 2;
  const cases = [ ["maxDepth", 0, "depth_budget"], ["maxStates", 0, "state_budget"], ["maxEdges", 0, "edge_budget"], ["maxRules", 0, "rule_budget"], ["maxBytes", 0, "byte_budget"], ["maxElapsedMs", 0, "time_budget"] ] as const;
  for (const [field, limit, reason] of cases) {
    const result = evaluateSpec(spec, { ...req, budget: { ...req.budget, [field]: limit } });
    assert.equal(result.status, "incomplete", field); assert.equal(result.stopReason, reason); assert.equal(result.action, undefined); assert.ok(result.uncovered.length);
  }
  const controller = new AbortController(); controller.abort();
  assert.equal(evaluateSpec(spec, { ...req, signal: controller.signal }).stopReason, "aborted");
  assert.throws(() => evaluateSpec(spec, { ...req, budget: { ...req.budget, maxRules: NaN } }), RangeError);
});

test("preconditions and explicit exits are evaluated; unsupported semantics cannot compile", async () => {
  const components = [variable("ready"), variable("allowed"), phase(), action("accept", { preconditions: ["allowed"] }), rule("r", eq("ready", true), ["accept"])];
  const spec = await compile(components);
  assert.equal(evaluateSpec(spec, options(spec, { ready: known(true) })).status, "incomplete");
  assert.equal(evaluateSpec(spec, options(spec, { ready: known(true), allowed: known(true) })).status, "action");
  const out = await compile([variable("ready"), phase(), action("exit", { exit: "out_of_scope" }), rule("r", eq("ready", true), ["exit"])]);
  assert.equal(evaluateSpec(out, options(out)).status, "out_of_scope");
  const boundary = await approved(inputFor([...baseComponents(), { id: "boundary", kind: "boundary", content: { meaning: "not executable in first language" } }]));
  assert.equal(compileConfirmedSpec(boundary).status, "unsupported");
  const malformed = await approved(inputFor([...baseComponents(), { id: "bad-transition", kind: "transition", content: { actionId: "accept", when: eq("ready", true), assign: { ready: "invalid" } } }]));
  assert.equal(compileConfirmedSpec(malformed).status, "unsupported");
  const duplicatePhase = await approved(inputFor([...baseComponents(), phase("q", 0)]));
  assert.equal(compileConfirmedSpec(duplicatePhase).status, "unsupported");
  const unknownField = await approved(inputFor(baseComponents().map((c) => c.kind === "action" ? { ...c, content: { ...(c.content as object), chooseByName: true } } : c)));
  assert.equal(compileConfirmedSpec(unknownField).status, "unsupported");
  const unknownExpression = await approved(inputFor(baseComponents().map((c) => c.kind === "rule" ? { ...c, content: { ...(c.content as object), when: { ...eq("ready", true), exception: "undeclared" } } } : c)));
  assert.equal(compileConfirmedSpec(unknownExpression).status, "unsupported");
});
