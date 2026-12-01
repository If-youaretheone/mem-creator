import assert from "node:assert/strict";
import test from "node:test";
import { verifySpec } from "../src/protocol/narrative-spec-verifier.js";
import { reviewFiniteSpec } from "../src/protocol/narrative-spec-formal.js";
import { hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import type { SpecComponent } from "../src/protocol/narrative-spec-types.js";
import { approveReview, finiteDomain, reviewFixture, reviewOptions, storyFixture, withFormal } from "./narrative-review-fixtures.js";
import { action, approved, baseComponents, eq, inputFor, phase, rule, variable } from "./narrative-spec-fixtures.js";

const covered = () => [...baseComponents(), action("probe", { exit: "probe", probes: ["ready"] }), rule("not-ready", eq("ready", false), ["probe"])];
const loopComponents = (): SpecComponent[] => [variable("state", ["a", "b", "done"]), phase(), action("step"), action("exit"),
  rule("moving", { op: "in", variableId: "state", values: ["a", "b"] }, ["step"]), rule("done", eq("state", "done"), ["exit"]),
  { id: "ab", kind: "transition", content: { actionId: "step", when: eq("state", "a"), assign: { state: "b" } } },
  { id: "ba", kind: "transition", content: { actionId: "step", when: eq("state", "b"), assign: { state: "a" } } }];

test("C1 local layers stay separate and never promote an unrequested formal review", async () => {
  const { input, spec } = await reviewFixture(covered());
  const request = reviewOptions(spec);
  const result = verifySpec(input, request);
  assert.equal(result.status, "local_checked");
  assert.equal(result.checks.conversion.status, "pass"); assert.equal(result.checks.static.status, "pass");
  assert.equal(result.checks.semantic.status, "pass"); assert.equal(result.checks.formal.status, "not_requested");
  assert.equal(result.taskReady, false); assert.equal(result.formal, undefined);
  assert.equal(result.scope.id, input.scope.id); assert.deepEqual(result.snapshot, request.snapshot);
  const direct = reviewFiniteSpec(spec, request);
  assert.equal(direct.status, "not_requested"); assert.equal(direct.costs.states, 0);
  assert.ok(Object.values(direct.properties).every((c) => c.status === "not_requested"));
});

test("C1 aggregation requires a trusted policy and all mandatory checks", async () => {
  const { input, spec } = await reviewFixture(covered()); const request = reviewOptions(spec);
  assert.equal(verifySpec(input, { ...request, policyApproval: undefined }).status, "incomplete");
  assert.equal(verifySpec(input, { ...request, policyApproval: structuredClone(request.policyApproval) }).status, "incomplete");
  request.policy = { required: ["conversion", "static", "semantic", "formal"] };
  request.policyApproval = approveReview(request, "review-policy", request.policy);
  const result = verifySpec(input, request);
  assert.equal(result.status, "incomplete"); assert.equal(result.checks.formal.status, "not_requested");
  request.policy = { required: [] }; request.policyApproval = approveReview(request, "review-policy", request.policy);
  assert.equal(verifySpec(input, request).status, "incomplete");
});

test("C2 full small domain covers different action/probe exits and reports exact proof boundary/costs", async () => {
  const { input, spec } = await reviewFixture(covered()); const request = withFormal(spec);
  const baseline = JSON.stringify(input); const result = verifySpec(input, request);
  assert.equal(result.status, "qualified"); assert.equal(result.formal?.fullyExplored, true);
  assert.equal(result.formal?.preview?.valuationStatesUpper, "2");
  assert.equal(result.formal?.costs.assignmentsVisited, 2); assert.equal(result.formal?.costs.states, 2);
  assert.ok(Object.values(result.formal!.properties).every((c) => c.status === "pass"));
  assert.equal(result.formal?.proofBoundary, "confirmed_finite_model_only");
  assert.equal(result.formal?.checkerVersion, result.checkerVersion);
  assert.deepEqual(result.formal?.snapshot, request.snapshot); assert.deepEqual(result.formal?.scope, request.scope);
  assert.equal(result.formal?.domainHash, hashSpecJson(request.domain));
  for (const field of ["modelCalls", "inputTokens", "outputTokens", "physicalReads", "physicalReadBytes"] as const) assert.equal(result.formal?.costs[field], 0);
  assert.equal(result.taskReady, false); assert.equal(JSON.stringify(input), baseline);
  assert.equal("nodes" in result.formal!, false); assert.equal("predictedStory" in result.formal!, false);
});

test("two independently authored ideologies use the generic verifier, not a DDP-specific schema", async () => {
  const production = await reviewFixture(covered());
  const recovery = await reviewFixture([variable("reversible"), phase(), action("recover", { object: "rollback plan", nature: "prepare" }), action("hold", { exit: "pending" }),
    rule("recoverable", eq("reversible", true), ["recover"]), rule("not-recoverable", eq("reversible", false), ["hold"])], true);
  for (const { input, spec } of [production, recovery]) {
    assert.equal(verifySpec(input, withFormal(spec)).status, "qualified");
  }
  assert.notEqual(production.spec.spec.protocolId, recovery.spec.spec.protocolId);
  assert.equal(recovery.input.sources.length, 2);
});

test("a complete-domain gap fails with a concrete valuation; unvisited space is never called empty", async () => {
  const { input, spec } = await reviewFixture(baseComponents());
  const result = verifySpec(input, withFormal(spec));
  assert.equal(result.status, "fail");
  const counterexample = result.formal!.properties.coverage.issues.find((i) => i.code === "coverage_gap");
  assert.deepEqual((counterexample?.witness as { values: unknown }).values, { ready: false });
  assert.equal(result.formal!.fullyExplored, true);
  const request = withFormal(spec); request.budget!.maxAssignments = 1;
  const stopped = verifySpec(input, request);
  assert.equal(stopped.status, "local_checked"); assert.equal(stopped.formal?.status, "incomplete");
  assert.equal(stopped.formal?.costs.states, 0); assert.equal(stopped.formal?.fullyExplored, false);
  assert.ok(stopped.formal?.uncovered.length);
});

test("conflicting finite derivations and sources are separately diagnosed with evidence", async () => {
  const { input, spec } = await reviewFixture([...covered(), rule("one", eq("ready", true), [], { derive: { ready: true } }), rule("two", eq("ready", true), [], { derive: { ready: false } })]);
  const result = verifySpec(input, withFormal(spec));
  assert.equal(result.formal?.properties.consistency.status, "fail");
  assert.ok(result.formal!.properties.consistency.issues[0]!.refs.some((r) => r.kind === "rule"));
  const conflicting = { ...input, mappings: input.mappings.map((m) => ({ ...m, status: "conflict" as const, componentIds: [] })) };
  const bad = verifySpec(conflicting, reviewOptions(spec));
  assert.equal(bad.checks.conversion.status, "fail"); assert.ok(bad.checks.conversion.issues.some((i) => i.code === "conflict"));
});

test("confirmed internal cycle fails with a repeatable path; external rollback or waiting is legal", async () => {
  const { input, spec } = await reviewFixture(loopComponents());
  const internal = withFormal(spec, { actionModes: { step: "internal", exit: "external" } });
  const result = verifySpec(input, internal);
  assert.equal(result.formal?.properties.termination.status, "fail");
  const cycle = result.formal!.properties.termination.issues.find((i) => i.code === "internal_infinite_cycle");
  assert.deepEqual(cycle?.witness, [{ from: { state: "a" }, transitionId: "ab" }, { from: { state: "b" }, transitionId: "ba" }]);
  assert.equal(verifySpec(input, withFormal(spec)).formal?.properties.termination.status, "pass");
  const waiting = await reviewFixture([variable("ready"), phase(), action("wait", { exit: "pending" }), action("go"), rule("hold", eq("ready", false), ["wait"]), rule("go-rule", eq("ready", true), ["go"])]);
  assert.equal(verifySpec(waiting.input, withFormal(waiting.spec)).status, "qualified");
});

test("a possible but unconfirmed loop is incomplete rather than a proved infinite execution", async () => {
  const { input, spec } = await reviewFixture(loopComponents());
  for (const extra of [{ actionModes: { step: "unknown" as const, exit: "external" as const } },
    { actionModes: { step: "internal" as const, exit: "external" as const }, internalTransitions: "unknown" as const }]) {
    const result = verifySpec(input, withFormal(spec, extra));
    assert.equal(result.formal?.properties.termination.status, "incomplete");
    assert.equal(result.formal?.properties.termination.issues.some((i) => i.code === "internal_infinite_cycle"), false);
  }
});

test("finite internal progress terminates and uses derived phase facts to evaluate transitions", async () => {
  const components = loopComponents().filter((c) => c.id !== "ba");
  components.push({ id: "bd", kind: "transition", content: { actionId: "step", when: eq("state", "b"), assign: { state: "done" } } });
  const { input, spec } = await reviewFixture(components);
  const result = verifySpec(input, withFormal(spec, { actionModes: { step: "internal", exit: "external" } }));
  assert.equal(result.status, "qualified"); assert.equal(result.formal?.costs.edges, 2);
  const derived = await reviewFixture([variable("stage", ["raw", "normalized", "exit"]), phase(), phase("q", 1), action("normalize"), action("finish"),
    rule("derive", eq("stage", "raw"), [], { derive: { stage: "normalized" } }), rule("run", eq("stage", "normalized"), ["normalize"], { phaseId: "q" }),
    rule("stop", eq("stage", "exit"), ["finish"], { phaseId: "q" }),
    { id: "to-exit", kind: "transition", content: { actionId: "normalize", when: eq("stage", "normalized"), assign: { stage: "exit" } } }]);
  const report = verifySpec(derived.input, withFormal(derived.spec, { actionModes: { normalize: "internal", finish: "external" } }));
  assert.equal(report.status, "qualified"); assert.equal(report.formal?.costs.edges, 2);
});

test("internal transitions leaving a selected subdomain or missing successors do not prove termination", async () => {
  const { input, spec } = await reviewFixture(loopComponents());
  const request = withFormal(spec, { domains: { state: ["a", "done"] }, actionModes: { step: "internal", exit: "external" } });
  assert.ok(verifySpec(input, request).formal!.properties.termination.issues.some((i) => i.code === "internal_transition_leaves_domain"));
  const missing = await reviewFixture(loopComponents().filter((c) => c.id !== "ab"));
  const result = verifySpec(missing.input, withFormal(missing.spec, { actionModes: { step: "internal", exit: "external" } }));
  assert.equal(result.formal?.properties.termination.status, "incomplete");
  assert.ok(result.formal?.properties.termination.issues.some((i) => i.code === "missing_internal_successor"));
});

test("ambiguous next steps need confirmed selection; different inputs need not share a terminal action", async () => {
  const { input, spec } = await reviewFixture([...covered(), action("other"), rule("other-rule", eq("ready", true), ["other"])]);
  const result = verifySpec(input, withFormal(spec));
  assert.equal(result.formal?.properties.nextStepConvergence.status, "fail");
  assert.ok(result.formal?.properties.nextStepConvergence.issues.some((i) => i.code === "unresolved_choice"));
  const two = await reviewFixture([variable("ready"), phase(), action("a"), action("b", { object: "other", nature: "pause" }), rule("a-rule", eq("ready", true), ["a"]), rule("b-rule", eq("ready", false), ["b"])]);
  assert.equal(verifySpec(two.input, withFormal(two.spec)).status, "qualified");
});

test("empty legal domains and all-pending models cannot receive vacuous qualification", async () => {
  const { input, spec } = await reviewFixture(covered());
  const empty = withFormal(spec, { legalWhen: { op: "all", terms: [eq("ready", true), eq("ready", false)] } });
  const result = verifySpec(input, empty);
  assert.equal(result.status, "fail"); assert.equal(result.formal?.costs.legalStates, 0);
  assert.ok(result.formal?.issues.some((i) => i.code === "empty_domain"));
  const allPending = await reviewFixture([variable("ready"), phase(), action("wait", { exit: "pending" }), rule("all", { op: "in", variableId: "ready", values: [true, false] }, ["wait"])]);
  const pending = verifySpec(allPending.input, withFormal(allPending.spec));
  assert.equal(pending.status, "fail"); assert.ok(pending.formal?.properties.coverage.issues.some((i) => i.code === "representative_not_actionable"));
  assert.equal(verifySpec(input, withFormal(spec, { representatives: [] })).formal?.status, "incomplete");
});

test("domain authorization is bound to every constraint and cannot be cloned or silently broadened", async () => {
  const { input, spec } = await reviewFixture(covered()); const request = withFormal(spec);
  assert.equal(verifySpec(input, { ...request, domainApproval: structuredClone(request.domainApproval) }).formal?.status, "incomplete");
  request.domain = { ...request.domain!, domains: { ready: [false] } };
  assert.ok(verifySpec(input, request).formal?.issues.some((i) => i.code === "domain_confirmation_required"));
  const invalid = withFormal(spec, { domains: { ready: ["undeclared"] } });
  assert.ok(verifySpec(input, invalid).formal?.issues.some((i) => i.code === "invalid_finite_domain"));
});

test("formal budgets, cancellation and elapsed time are global, never reset for each valuation", async () => {
  const { input, spec } = await reviewFixture(covered());
  for (const [field, value] of [["maxStates", 1], ["maxRules", 3], ["maxBytes", 0], ["maxElapsedMs", 0]] as const) {
    const request = withFormal(spec); request.budget![field] = value;
    const report = verifySpec(input, request);
    assert.equal(report.formal?.status, "incomplete", field); assert.equal(report.formal?.fullyExplored, false, field);
    assert.ok(report.formal?.uncovered.length, field);
  }
  const controller = new AbortController(); controller.abort();
  const request = withFormal(spec); request.signal = controller.signal;
  assert.equal(verifySpec(input, request).status, "incomplete");
  assert.ok(reviewFiniteSpec(spec, request).issues.some((i) => i.code === "aborted"));
  let ticks = 0; request.signal = undefined; request.now = () => ++ticks; request.budget!.maxElapsedMs = 3;
  assert.ok(verifySpec(input, request).formal?.issues.some((i) => i.code === "time_budget"));
  request.budget!.maxRules = NaN;
  assert.throws(() => verifySpec(input, request), RangeError);
});

test("partial optional checks and cancellation never produce a reusable passing review", async () => {
  const { input, spec } = await reviewFixture(covered());
  const request = withFormal(spec); request.budget!.maxAssignments = 1;
  const partial = verifySpec(input, request);
  assert.equal(partial.status, "local_checked"); assert.equal(partial.formal?.status, "incomplete");
  assert.equal(partial.reusable, false);
  const materials = reviewOptions(spec); materials.checks = [...materials.checks!, "readiness"];
  const unready = verifySpec(input, materials);
  assert.equal(unready.status, "local_checked"); assert.equal(unready.checks.readiness.status, "incomplete");
  assert.equal(unready.reusable, false);
  const controller = new AbortController(); controller.abort();
  assert.equal(verifySpec(input, { ...reviewOptions(spec), signal: controller.signal }).status, "incomplete");
});

test("legality predicates narrow a declared finite scope and reject unknown executable semantics", async () => {
  const { input, spec } = await reviewFixture(baseComponents());
  const request = withFormal(spec, { legalWhen: eq("ready", true) });
  const result = verifySpec(input, request);
  assert.equal(result.status, "qualified"); assert.equal(result.formal?.costs.assignmentsVisited, 2);
  assert.equal(result.formal?.costs.legalStates, 1); assert.equal(result.formal?.preview?.valuationStatesUpper, "2");
  for (const legalWhen of [{ ...eq("ready", true), exception: "missing semantics" },
    { op: "not", term: eq("ready", false), unless: true }, { op: "any", terms: [eq("ready", true)], mode: "future" }]) {
    const bad = withFormal(spec, { legalWhen: legalWhen as never });
    const report = verifySpec(input, bad);
    assert.equal(report.formal?.status, "unsupported"); assert.equal(report.formal?.costs.states, 0);
    assert.equal(report.reusable, false);
  }
  const extra = withFormal(spec); extra.domain = { ...extra.domain!, undocumented: "unknown" } as never;
  extra.domainApproval = approveReview(extra, "finite-domain", extra.domain);
  assert.equal(verifySpec(input, extra).formal?.status, "unsupported");
});

test("malformed finite declarations and inherited variable names cannot bypass validation", async () => {
  const { input, spec } = await reviewFixture(covered());
  for (const legalWhen of [null, false, eq("constructor", true), eq("toString", true), { op: "in", variableId: "ready", values: null }]) {
    const request = withFormal(spec, { legalWhen: legalWhen as never });
    const result = verifySpec(input, request);
    assert.equal(result.formal?.status, "unsupported"); assert.equal(result.formal?.costs.states, 0);
    assert.ok(result.formal?.issues.some((i) => i.code === "unsupported_domain_predicate"));
    assert.equal(result.reusable, false);
  }
  for (const extra of [{ domains: null }, { actionModes: null }, { representatives: null },
    { domains: { ready: "not-an-array" } }, { representatives: [null] }]) {
    const request = withFormal(spec, extra as never);
    const result = reviewFiniteSpec(spec, request);
    assert.equal(result.status, "incomplete"); assert.equal(result.costs.states, 0);
    assert.ok(result.issues.some((i) => i.code === "invalid_finite_domain" || i.code === "invalid_representative"));
  }
});

test("confirmed comparisons use the shared limited-lookahead evaluator, not an independent choice algorithm", async () => {
  const { input, spec } = await reviewFixture([variable("state", ["initial", "good", "bad"]), phase(),
    action("a"), action("b"), action("preferred"), action("other"),
    rule("start", eq("state", "initial"), ["a", "b"]), rule("good-rule", eq("state", "good"), ["preferred"]), rule("bad-rule", eq("state", "bad"), ["other"]),
    { id: "a-next", kind: "transition", content: { actionId: "a", when: eq("state", "initial"), assign: { state: "good" } } },
    { id: "b-next", kind: "transition", content: { actionId: "b", when: eq("state", "initial"), assign: { state: "bad" } } },
    { id: "prefer", kind: "selection", content: { when: eq("state", "initial"), actionIds: ["a", "b"], preferSuccessorActionIds: ["preferred"] } }]);
  const request = withFormal(spec);
  const short = verifySpec(input, request);
  assert.equal(short.formal?.properties.nextStepConvergence.status, "incomplete"); assert.equal(short.reusable, false);
  request.budget!.maxDepth = 2;
  const full = verifySpec(input, request);
  assert.equal(full.status, "qualified"); assert.equal(full.formal?.costs.states, 5); assert.equal(full.formal?.costs.edges, 2);
});

test("self-loops and edge exhaustion retain concrete scope and bound counterexample retention", async () => {
  const { input, spec } = await reviewFixture([variable("state", ["a", "b", "done"]), phase(), action("step"), action("exit"),
    rule("moving", { op: "in", variableId: "state", values: ["a", "b"] }, ["step"]), rule("done", eq("state", "done"), ["exit"]),
    { id: "aa", kind: "transition", content: { actionId: "step", when: eq("state", "a"), assign: { state: "a" } } },
    { id: "bb", kind: "transition", content: { actionId: "step", when: eq("state", "b"), assign: { state: "b" } } }]);
  const request = withFormal(spec, { actionModes: { step: "internal", exit: "external" } }); request.budget!.maxCounterexamples = 1;
  const report = verifySpec(input, request);
  assert.equal(report.formal?.properties.termination.status, "fail");
  assert.equal(report.formal?.properties.termination.issues.length, 1); assert.equal(report.formal?.omittedCounterexamples, 1);
  assert.deepEqual(report.formal?.properties.termination.issues[0]?.witness, [{ from: { state: "a" }, transitionId: "aa" }]);
  request.budget!.maxCounterexamples = 0;
  const noWitness = verifySpec(input, request);
  assert.equal(noWitness.formal?.properties.termination.status, "fail"); assert.equal(noWitness.formal?.issues.length, 0);
  assert.equal(noWitness.formal?.omittedCounterexamples, 2); assert.equal(noWitness.reusable, false);
  request.budget!.maxCounterexamples = 8; request.budget!.maxEdges = 1;
  const interrupted = verifySpec(input, request);
  assert.equal(interrupted.formal?.status, "incomplete"); assert.equal(interrupted.formal?.fullyExplored, false);
  assert.ok(interrupted.formal?.issues.some((i) => i.code === "edge_budget")); assert.equal(interrupted.reusable, false);
});

test("direct formal calls also reject copied executables and invalid scope or permissions", async () => {
  const { spec } = await reviewFixture(covered()); const request = withFormal(spec);
  assert.ok(reviewFiniteSpec(structuredClone(spec), request).issues.some((i) => i.code === "confirmation_required"));
  for (const altered of [{ ...request, scope: { ...request.scope, id: "other" } },
    { ...request, authorization: { ...request.authorization, canEvaluate: false } }]) {
    const report = reviewFiniteSpec(spec, altered);
    assert.equal(report.status, "incomplete"); assert.equal(report.costs.states, 0); assert.equal(report.fullyExplored, false);
  }
});

test("huge combinations are previewed using bigint without constructing or inspecting future nodes", async () => {
  const components = [phase(), action("go"), ...Array.from({ length: 32 }, (_, i) => variable(`v${i}`, Array.from({ length: 16 }, (_, n) => `s${n}`))), rule("always-first", eq("v0", "s0"), ["go"])];
  const { input, spec } = await reviewFixture(components);
  const report = verifySpec(input, withFormal(spec));
  assert.equal(report.formal?.preview?.valuationStatesUpper, (16n ** 32n).toString());
  assert.equal(report.formal?.costs.states, 0); assert.equal(report.formal?.costs.assignmentsVisited, 0);
  assert.ok(report.formal?.issues.some((i) => i.code === "combination_upper_exceeds_budget"));
});

test("authorization, stale versions, missing sources, unsupported language and legacy are distinct", async () => {
  const { input, spec } = await reviewFixture(covered()); const request = reviewOptions(spec);
  const denied = verifySpec(input, { ...request, authorization: { ...request.authorization, canEvaluate: false } });
  assert.ok(denied.checks.conversion.issues.some((i) => i.code === "authorization_required"));
  const stale = verifySpec(input, { ...request, snapshot: { ...request.snapshot, specHash: hashSpecJson("old") } });
  assert.ok(stale.checks.static.issues.some((i) => i.code === "stale_snapshot"));
  for (const status of ["stale", "unknown"] as const) assert.ok(verifySpec(input, { ...request, snapshot: { ...request.snapshot, ruleIndexStatus: status } }).checks.static.issues.some((i) => i.code === `${status}_rule_index`));
  assert.ok(verifySpec({ ...input, sources: [] }, request).checks.conversion.issues.some((i) => i.code === "missing_sources"));
  const unsupported = await approved(inputFor([...covered(), { id: "future", kind: "boundary", content: { meaning: "not implemented" } }]));
  assert.equal(verifySpec(unsupported, request).checks.static.status, "unsupported");
  assert.equal(verifySpec({ legacy: true }, request).status, "legacy_unreviewed");
  assert.equal(verifySpec({ ...input, verifyConfirmation: () => false }, request).checks.semantic.status, "incomplete");
});

test("qualified protocol and task readiness are independent; required readiness must pass", async () => {
  const { input, spec } = await reviewFixture(covered()); const request = withFormal(spec);
  const materials = storyFixture(spec, { ready: true });
  request.checks = [...request.checks!, "readiness"];
  request.story = materials.story; request.readiness = materials.request;
  assert.equal(verifySpec(input, request).taskReady, true);
  request.policy = { required: ["conversion", "static", "semantic", "formal", "readiness"] };
  request.policyApproval = approveReview(request, "review-policy", request.policy);
  request.story = undefined;
  const report = verifySpec(input, request);
  assert.equal(report.status, "incomplete"); assert.equal(report.formal?.status, "pass"); assert.equal(report.taskReady, false);
});

test("report identity is deterministic and isolates sources, permissions, scope, budget and reviewer revocation", async () => {
  const { input, spec } = await reviewFixture(covered()); const request = withFormal(spec);
  const original = verifySpec(input, request);
  assert.deepEqual(verifySpec(input, request), original);
  assert.equal(original.reusable, true);
  for (const changed of [ { ...request, budget: { ...request.budget!, maxStates: 10 } },
    { ...request, snapshot: { ...request.snapshot, taskRevision: "new" } },
    { ...request, scope: { ...request.scope, id: "other" } },
    { ...request, authorization: { ...request.authorization, grants: ["other"] } },
    { ...request, verifyApproval: () => false } ]) assert.notEqual(verifySpec(input, changed).cacheKey, original.cacheKey);
  const changed = verifySpec({ ...input, sources: input.sources.map((s) => ({ ...s, revision: 2 })) }, request);
  assert.notEqual(changed.cacheKey, original.cacheKey); assert.equal(changed.reusable, false);
});
