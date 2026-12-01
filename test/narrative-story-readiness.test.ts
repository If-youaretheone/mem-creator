import assert from "node:assert/strict";
import test from "node:test";
import { checkStory, STORY_MATERIAL_SECTIONS } from "../src/protocol/narrative-story-readiness.js";
import type { ConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import type { SpecPresence, SpecRef } from "../src/protocol/narrative-spec-types.js";
import { evaluateSpec } from "../src/protocol/narrative-spec-evaluator.js";
import { hashSpecJson } from "../src/protocol/narrative-spec-hash.js";
import { approveReview, reviewFixture, storyFixture } from "./narrative-review-fixtures.js";
import { action, baseComponents, eq, known, phase, ref, rule, unknown, variable } from "./narrative-spec-fixtures.js";

test("four fixed sections, current evidence and confirmed dependencies yield a deterministic read-only ready report", async () => {
  const { spec } = await reviewFixture(baseComponents());
  const { story, request } = storyFixture(spec, { ready: true });
  const before = JSON.stringify(story);
  const report = checkStory(spec, story, request);
  assert.equal(report.status, "pass"); assert.equal(report.ready, true);
  assert.equal(report.evaluation?.action?.actionId, "accept");
  assert.equal(report.evaluation?.depth, 1); assert.equal(report.evaluation?.resolvedFacts, undefined);
  assert.deepEqual(report, checkStory(spec, story, request));
  assert.equal(JSON.stringify(story), before); assert.equal(report.storyHash, hashSpecJson(story));
  assert.deepEqual(report.scope, request.scope); assert.deepEqual(report.snapshot, request.snapshot);
  for (const key of ["modelCalls", "inputTokens", "outputTokens", "physicalReads", "physicalReadBytes"] as const)
    assert.equal(report.evaluation?.costs[key], 0);
  assert.equal("predictedStory" in report, false);
});

test("missing story and each missing, unknown, conflicted or empty section remain distinct", async () => {
  const { spec } = await reviewFixture(baseComponents());
  const { request } = storyFixture(spec, { ready: true });
  assert.deepEqual(checkStory(spec, undefined, request).uncovered, [...STORY_MATERIAL_SECTIONS]);
  for (const name of STORY_MATERIAL_SECTIONS) {
    for (const mode of ["missing", "unknown", "conflict", "empty"] as const) {
      const { story, request: current } = storyFixture(spec, { ready: true });
      const sections = story.sections as Record<string, SpecPresence<{ summary: string; refs: readonly SpecRef[] }>>;
      if (mode === "missing") delete sections[name];
      else if (mode === "empty") sections[name] = { status: "known", value: { summary: " ", refs: [ref("material")] } };
      else sections[name] = { status: mode, reason: "Evidence needs review", refs: [ref("material")] };
      current.materialApproval = approveReview(current, "story-material", story);
      const result = checkStory(spec, story, current);
      assert.equal(result.status, mode === "conflict" ? "fail" : "incomplete", `${name}/${mode}`);
      assert.equal(result.ready, false); assert.ok(result.uncovered.includes(name));
      assert.equal(result.evaluation, undefined);
    }
  }
});

test("N/A needs reason, evidence and trusted approval bound to the complete current material", async () => {
  const { spec } = await reviewFixture(baseComponents()); const { story, request } = storyFixture(spec, { ready: true });
  const sections = story.sections as Record<string, SpecPresence<{ summary: string; refs: readonly SpecRef[] }>>;
  sections.chapters = { status: "not_applicable", reason: "New task has no completed chapters", refs: [ref("material")] };
  assert.ok(checkStory(spec, story, request).issues.some((i) => i.code === "unconfirmed_not_applicable"));
  request.materialApproval = approveReview(request, "story-material", story);
  assert.equal(checkStory(spec, story, request).ready, true);
  assert.equal(checkStory(spec, story, { ...request, materialApproval: structuredClone(request.materialApproval) }).ready, false);
  sections.chapters = { status: "not_applicable", reason: " ", refs: [ref("material")] };
  request.materialApproval = approveReview(request, "story-material", story);
  assert.ok(checkStory(spec, story, request).issues.some((i) => i.code === "missing_reason"));
  sections.chapters = { status: "not_applicable", reason: "No chapters yet", refs: [] };
  request.materialApproval = approveReview(request, "story-material", story);
  assert.ok(checkStory(spec, story, request).issues.some((i) => i.code === "unavailable_or_stale_reference"));
});

test("dependency unknown, stale, unconfirmed and incomplete evidence never become an empty complete set", async () => {
  const { spec } = await reviewFixture(baseComponents());
  for (const mode of ["unknown", "stale", "unconfirmed", "missing-evidence"] as const) {
    const { story, request } = storyFixture(spec, { ready: true });
    if (mode === "unknown" || mode === "stale") story.dependencies.status = mode;
    if (mode === "missing-evidence") story.dependencies.refs = [];
    request.materialApproval = mode === "unconfirmed" ? undefined : approveReview(request, "story-material", story);
    const result = checkStory(spec, story, request);
    assert.equal(result.status, "incomplete", mode); assert.ok(result.uncovered.includes("dependencies"));
  }
});

test("identity, protocol, task, rule-index and source-version changes invalidate the baseline", async () => {
  const { spec } = await reviewFixture(baseComponents());
  for (const change of ["entity", "task", "revision", "spec", "source", "index"] as const) {
    const { story, request } = storyFixture(spec, { ready: true });
    if (change === "entity") story.identity = { ...story.identity, entityId: "other" };
    if (change === "task") story.identity = { ...story.identity, taskId: "other" };
    if (change === "revision") story.revision = "old";
    if (change === "spec") story.specHash = hashSpecJson("old");
    if (change === "source") request.snapshot = { ...request.snapshot, sourceHashes: [hashSpecJson("old")] };
    if (change === "index") request.snapshot = { ...request.snapshot, ruleIndexStatus: "stale" };
    const result = checkStory(spec, story, request);
    assert.equal(result.ready, false, change); assert.equal(result.status, "incomplete");
    assert.equal(result.evaluation, undefined);
  }
});

test("references must be readable and match kind, revision and content hash", async () => {
  const { spec } = await reviewFixture(baseComponents());
  for (const currentRefs of [[], [ref("material", 2)], [{ ...ref("material"), hash: hashSpecJson("changed") }], [{ ...ref("material"), kind: "rule" as const }]]) {
    const { story, request } = storyFixture(spec, { ready: true });
    const result = checkStory(spec, story, { ...request, currentRefs });
    assert.equal(result.ready, false); assert.ok(result.issues.some((i) => i.code === "unavailable_or_stale_reference"));
    assert.equal(result.evaluation, undefined);
  }
});

test("denied permission and forged executables expose no material evaluation or evidence", async () => {
  const { spec } = await reviewFixture(baseComponents()); const { story, request } = storyFixture(spec, { ready: true });
  for (const authorization of [{ ...request.authorization, canEvaluate: false }, { ...request.authorization, version: "old" }]) {
    const report = checkStory(spec, story, { ...request, authorization });
    assert.equal(report.ready, false); assert.equal(report.evaluation, undefined);
    assert.ok(report.issues.some((i) => i.code === "authorization_required"));
    assert.ok(report.issues.every((i) => !i.refs.length));
  }
  const forged = checkStory(structuredClone(spec) as ConfirmedSpec, story, request);
  assert.equal(forged.ready, false); assert.equal(forged.issues[0]?.code, "confirmation_required");
});

test("unknown, conflicted, hypothetical, stale and unproven facts cannot silently authorize an action", async () => {
  const { spec } = await reviewFixture(baseComponents());
  const cases = [{ ...unknown("material") }, { ...unknown("material"), presence: { status: "conflict" as const, reason: "Disputed", refs: [ref("material")] } },
    { ...known(true, "material"), hypothetical: true }, { ...known(true, "material"), freshness: "stale" as const },
    { ...known(true, "material"), refs: [] }, { ...known(true, "material"), identity: { entityId: "other", spaceId: "s", taskId: "t" } }];
  for (const fact of cases) {
    const { story, request } = storyFixture(spec, { ready: true }); story.facts = { ready: fact };
    request.materialApproval = approveReview(request, "story-material", story);
    const report = checkStory(spec, story, request);
    assert.equal(report.ready, false, JSON.stringify(fact)); assert.notEqual(report.status, "pass");
  }
});

test("an explicit probe may be ready with missing facts; waiting and scope exits are independently usable", async () => {
  const probing = await reviewFixture([variable("ready"), variable("open"), phase(), action("inspect", { exit: "probe", probes: ["ready"] }), action("accept"),
    rule("inspect-rule", eq("open", true), ["inspect"]), rule("accept-rule", eq("ready", true), ["accept"])]);
  const { story, request } = storyFixture(probing.spec, { ready: true, open: true });
  story.facts = { ...story.facts, ready: unknown("material") };
  request.materialApproval = approveReview(request, "story-material", story);
  const probe = checkStory(probing.spec, story, request);
  assert.equal(probe.ready, true); assert.equal(probe.evaluation?.status, "probe");
  assert.deepEqual(probe.evaluation?.missing, ["ready"]);
  for (const exit of ["pending", "out_of_scope"] as const) {
    const { spec } = await reviewFixture([variable("ready"), phase(), action("hold", { exit }), rule("hold-rule", eq("ready", true), ["hold"])]);
    const data = storyFixture(spec, { ready: true });
    assert.equal(checkStory(spec, data.story, data.request).ready, true);
    assert.equal(checkStory(spec, data.story, data.request).evaluation?.status, exit);
  }
});

test("missing action grants, unsupported facts and no applicable exit preserve their separate diagnostics", async () => {
  const { spec } = await reviewFixture([variable("ready"), phase(), action("accept", { authorization: ["publish"] }), rule("accept-rule", eq("ready", true), ["accept"])]);
  const { story, request } = storyFixture(spec, { ready: true });
  assert.equal(checkStory(spec, story, request).evaluation?.stopReason, "authorization_required");
  assert.equal(checkStory(spec, story, request).ready, false);
  request.authorization = { ...request.authorization, grants: ["publish"] };
  request.materialApproval = approveReview(request, "story-material", story);
  assert.equal(checkStory(spec, story, request).ready, true);
  story.facts = { ready: known("undeclared", "material") }; request.materialApproval = approveReview(request, "story-material", story);
  assert.equal(checkStory(spec, story, request).status, "unsupported");
  story.facts = { ready: known(false, "material") }; request.materialApproval = approveReview(request, "story-material", story);
  const missing = checkStory(spec, story, request);
  assert.equal(missing.ready, false); assert.equal(missing.evaluation?.stopReason, "no_applicable_exit");
});

test("missing budget, budget exhaustion, cancellation and wall-clock expiration never report ready", async () => {
  const { spec } = await reviewFixture(baseComponents());
  for (const mode of ["missing", "states", "rules", "bytes", "time", "abort"] as const) {
    const { story, request } = storyFixture(spec, { ready: true });
    if (mode === "missing") delete request.budget;
    else if (mode === "states") request.budget!.maxStates = 0;
    else if (mode === "rules") request.budget!.maxRules = 0;
    else if (mode === "bytes") request.budget!.maxBytes = 0;
    else if (mode === "time") request.budget!.maxElapsedMs = 0;
    else { const controller = new AbortController(); controller.abort(); request.signal = controller.signal; }
    const report = checkStory(spec, story, request);
    assert.equal(report.status, "incomplete", mode); assert.equal(report.ready, false);
    if (mode === "missing") assert.equal(report.issues[0]?.code, "budget_unconfigured");
    else assert.match(report.evaluation!.stopReason, /budget|aborted/u);
  }
});

test("resolved phase facts are explicitly opt-in and never include hypothetical successor values", async () => {
  const { spec } = await reviewFixture([variable("ready"), phase(), phase("q", 1), action("go"),
    rule("derive", eq("ready", false), [], { derive: { ready: true } }), rule("go-rule", eq("ready", true), ["go"], { phaseId: "q" })]);
  const { story, request } = storyFixture(spec, { ready: false });
  const ordinary = evaluateSpec(spec, { ...request, facts: story.facts, budget: request.budget! });
  const expanded = evaluateSpec(spec, { ...request, facts: story.facts, budget: request.budget!, includeResolvedFacts: true });
  assert.equal(ordinary.resolvedFacts, undefined);
  assert.deepEqual(expanded.resolvedFacts?.ready?.presence, { status: "known", value: true });
  assert.equal(expanded.hypothetical.length, 0);
  assert.deepEqual(story.facts.ready?.presence, { status: "known", value: false });
});
