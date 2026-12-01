import assert from "node:assert/strict";
import { compileConfirmedSpec, type ConfirmedSpec } from "../src/protocol/narrative-spec-runtime.js";
import { narrativeReviewBinding, type NarrativeReviewApproval, type NarrativeReviewContext } from "../src/protocol/narrative-review-types.js";
import type { VerifySpecOptions } from "../src/protocol/narrative-spec-verifier.js";
import type { NarrativeFiniteDomain } from "../src/protocol/narrative-spec-formal.js";
import type { NarrativeStoryMaterial, StoryReadinessOptions } from "../src/protocol/narrative-story-readiness.js";
import type { SpecComponent, SpecValue } from "../src/protocol/narrative-spec-types.js";
import { approved, inputFor, known, options, ref } from "./narrative-spec-fixtures.js";

const approvals = new WeakSet<object>();
export function approveReview(context: NarrativeReviewContext, kind: string, subject: unknown): NarrativeReviewApproval {
  const approval: NarrativeReviewApproval = { bindingHash: narrativeReviewBinding(context, kind, subject), reviewerId: "fixture-author", decision: "approved", createdAt: 1 };
  approvals.add(approval);
  return approval;
}
export function reviewOptions(spec: ConfirmedSpec): VerifySpecOptions {
  const evaluation = options(spec);
  const result: VerifySpecOptions = { snapshot: evaluation.snapshot, scope: spec.spec.scope, authorization: evaluation.authorization,
    checks: ["conversion", "static", "semantic"], policy: { required: ["conversion", "static", "semantic"] },
    verifyApproval: (a) => approvals.has(a), now: () => 0,
    budget: { maxDepth: 1, maxAssignments: 100, maxCounterexamples: 8, maxStates: 1000, maxEdges: 3000, maxRules: 100000, maxBytes: 10000000, maxElapsedMs: 10000 } };
  result.policyApproval = approveReview(result, "review-policy", result.policy);
  return result;
}
export function finiteDomain(spec: ConfirmedSpec, extra: Partial<NarrativeFiniteDomain> = {}): NarrativeFiniteDomain {
  return { domains: Object.fromEntries(spec.spec.variables.map((v) => [v.id, v.domain])),
    actionModes: Object.fromEntries(spec.spec.actions.map((a) => [a.id, "external" as const])), internalTransitions: "complete",
    representatives: [Object.fromEntries(spec.spec.variables.map((v) => [v.id, v.domain[0]!]))], ...extra };
}
export function withFormal(spec: ConfirmedSpec, extra: Partial<NarrativeFiniteDomain> = {}): VerifySpecOptions {
  const result = reviewOptions(spec);
  result.checks = ["conversion", "static", "semantic", "formal"];
  result.explicitFormalRequest = true;
  result.domain = finiteDomain(spec, extra);
  result.domainApproval = approveReview(result, "finite-domain", result.domain);
  return result;
}
export async function reviewFixture(components: SpecComponent[], split = false) {
  const input = await approved(inputFor(components, split));
  const compiled = compileConfirmedSpec(input);
  assert.equal(compiled.status, "ready", JSON.stringify(compiled.report));
  if (compiled.status !== "ready") throw new Error("unreachable");
  return { input, spec: compiled.executable };
}
export function storyFixture(spec: ConfirmedSpec, values: Record<string, SpecValue>): { story: NarrativeStoryMaterial; request: StoryReadinessOptions } {
  const source = ref("material");
  const section = () => ({ status: "known" as const, value: { summary: "A bounded fictional material with current evidence", refs: [source] } });
  const base = reviewOptions(spec);
  const story: NarrativeStoryMaterial = { identity: base.snapshot.identity, specHash: spec.spec.hash, revision: base.snapshot.taskRevision,
    sections: { outline: section(), archetype: section(), chapters: section(), continuation: section() },
    facts: Object.fromEntries(Object.entries(values).map(([id, v]) => [id, known(v, "material")])), dependencies: { status: "complete", refs: [source] } };
  const request: StoryReadinessOptions = { ...base, currentRefs: [source], budget: base.budget };
  request.materialApproval = approveReview(request, "story-material", story);
  return { story, request };
}
