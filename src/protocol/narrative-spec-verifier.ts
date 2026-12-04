import { convertSpecCandidate, type ConvertSpecInput } from "./narrative-spec-conversion.js";
import { hashSpecJson } from "./narrative-spec-hash.js";
import { compileConfirmedSpec } from "./narrative-spec-runtime.js";
import { reviewFiniteSpec, type FormalReviewOptions, type FormalReviewReport } from "./narrative-spec-formal.js";
import { checkStory, type NarrativeStoryMaterial, type StoryReadinessOptions, type StoryReadinessReport } from "./narrative-story-readiness.js";
import { hasReviewApproval, NARRATIVE_REVIEW_CHECKER, reviewCheck, reviewContextIssue, reviewIssue, type NarrativeCheckDimension, type NarrativeCheckResult, type NarrativeReviewApproval, type NarrativeReviewIssue } from "./narrative-review-types.js";
import type { SpecConversionReport, SpecDigest } from "./narrative-spec-types.js";

export interface NarrativeReviewPolicy {
  required: readonly NarrativeCheckDimension[];
}
export interface VerifySpecOptions extends FormalReviewOptions {
  checks?: readonly NarrativeCheckDimension[];
  policy?: NarrativeReviewPolicy;
  policyApproval?: NarrativeReviewApproval;
  story?: NarrativeStoryMaterial;
  readiness?: Pick<StoryReadinessOptions, "currentRefs" | "materialApproval" | "budget">;
}
export interface SpecVerificationReport {
  status: "qualified" | "local_checked" | "fail" | "incomplete" | "unsupported" | "legacy_unreviewed";
  checkerVersion: string;
  scope: VerifySpecOptions["scope"];
  snapshot: VerifySpecOptions["snapshot"];
  cacheKey: SpecDigest;
  /** No cache is implemented here. Only complete qualified/local results are eligible for caller reuse. */
  reusable: boolean;
  policy: NarrativeCheckResult;
  checks: Readonly<Record<NarrativeCheckDimension, NarrativeCheckResult>>;
  conversion?: SpecConversionReport;
  formal?: FormalReviewReport;
  readiness?: StoryReadinessReport;
  taskReady: boolean;
  boundary: "declared_scope_only";
}
const dimensions: NarrativeCheckDimension[] = ["conversion", "static", "formal", "semantic", "readiness"];

/** Layered protocol review, separately from any particular task's material readiness. */
export function verifySpec(input: ConvertSpecInput | { legacy: true }, options: VerifySpecOptions): SpecVerificationReport {
  const requested = new Set<NarrativeCheckDimension>(options.checks ?? ["conversion", "static", "semantic", "readiness", ...(options.explicitFormalRequest ? ["formal" as const] : [])]);
  const checks = Object.fromEntries(dimensions.map((d) => [d, reviewCheck("not_requested")])) as Record<NarrativeCheckDimension, NarrativeCheckResult>;
  let policy = reviewCheck("incomplete", [reviewIssue("policy_confirmation_required", "Review aggregation requires a pre-agreed, scope-bound trusted policy")]);
  let conversion: SpecConversionReport | undefined;
  let formal: FormalReviewReport | undefined;
  let readiness: StoryReadinessReport | undefined;
  const finish = (status: SpecVerificationReport["status"]): SpecVerificationReport => {
    const cacheKey = hashSpecJson({ checkerVersion: NARRATIVE_REVIEW_CHECKER, evaluatorVersion: "narrative-evaluator/1", snapshot: options.snapshot,
      scope: options.scope, authorization: options.authorization, checks: [...requested].sort(), explicitFormalRequest: options.explicitFormalRequest ?? false,
      budget: options.budget ?? null, domain: options.domain ?? null, domainApproval: options.domainApproval ?? null,
      policy: options.policy ?? null, policyApproval: options.policyApproval ?? null, conversion: conversion ?? null,
      story: options.story ?? null, readiness: options.readiness ? { currentRefs: options.readiness.currentRefs,
        materialApproval: options.readiness.materialApproval ?? null, budget: options.readiness.budget ?? null } : null,
      outcomes: checks, policyOutcome: policy });
    return structuredClone({ status, checkerVersion: NARRATIVE_REVIEW_CHECKER, scope: options.scope, snapshot: options.snapshot, cacheKey,
      reusable: (status === "qualified" || status === "local_checked") && !options.signal?.aborted &&
        [...requested].every((dimension) => checks[dimension].status === "pass" || checks[dimension].status === "not_applicable" ||
          (dimension === "formal" && !options.explicitFormalRequest && checks.formal.status === "not_requested")),
      policy, checks, ...(conversion ? { conversion } : {}), ...(formal ? { formal } : {}), ...(readiness ? { readiness } : {}), taskReady: readiness?.ready ?? false, boundary: "declared_scope_only" });
  };
  if (!options.authorization.canEvaluate || options.authorization.version !== options.snapshot.permissionVersion) {
    for (const d of requested) checks[d] = reviewCheck("incomplete", [reviewIssue("authorization_required", "Review is denied under the current permission envelope")]);
    return finish("incomplete");
  }
  if (options.signal?.aborted) {
    for (const d of requested) checks[d] = reviewCheck("incomplete", [reviewIssue("aborted", "Review was cancelled before executing the requested checks")], [d]);
    return finish("incomplete");
  }
  if ("legacy" in input) {
    for (const d of requested) checks[d] = reviewCheck("incomplete", [reviewIssue("legacy_unreviewed", "No new specification was enabled; retain the existing protocol path")]);
    return finish("legacy_unreviewed");
  }
  const subjectIssues = (report: SpecConversionReport): NarrativeReviewIssue[] => report.diagnostics.map((d) => reviewIssue(d.code, d.detail, d.subject));
  conversion = convertSpecCandidate(input);
  const compiled = compileConfirmedSpec(input);
  const conversionStatus = conversion.status === "complete" ? "pass" : conversion.status === "conflict" ? "fail" : conversion.status;
  if (requested.has("conversion")) checks.conversion = reviewCheck(conversionStatus, subjectIssues(conversion), conversion.status === "complete" ? [] : ["conversion_scope"]);
  if (requested.has("static")) checks.static = compiled.status === "ready" ? reviewCheck("pass") :
    reviewCheck(compiled.status === "conflict" ? "fail" : compiled.status, subjectIssues(compiled.report), ["executable_model"]);
  if (requested.has("semantic")) checks.semantic = conversion.status === "complete" ? reviewCheck("pass") :
    reviewCheck(conversion.status === "conflict" ? "fail" : "incomplete", [reviewIssue("semantic_confirmation_not_complete", "Source coverage and fidelity require a current authenticated A-batch confirmation"), ...subjectIssues(conversion)], ["author_confirmed_fidelity"]);
  if (compiled.status === "ready") {
    const contextIssue = reviewContextIssue(compiled.executable, options);
    if (contextIssue) {
      for (const d of requested) checks[d] = reviewCheck("incomplete", [contextIssue], ["current_baseline"]);
      return finish("incomplete");
    }
    if (requested.has("formal") && options.explicitFormalRequest) { formal = reviewFiniteSpec(compiled.executable, options); checks.formal = formal; }
    if (requested.has("readiness")) {
      readiness = checkStory(compiled.executable, options.story, { ...options, currentRefs: options.readiness?.currentRefs ?? [],
        materialApproval: options.readiness?.materialApproval, budget: options.readiness?.budget });
      checks.readiness = readiness;
    }
  } else {
    for (const d of ["formal", "readiness"] as const) if (requested.has(d) && (d !== "formal" || options.explicitFormalRequest))
      checks[d] = reviewCheck("incomplete", [reviewIssue("executable_unavailable", "The source candidate is not a current confirmed executable")], [d]);
  }
  const required = options.policy?.required ?? [];
  if (options.policy && required.length > 0 && new Set(required).size === required.length && required.every((d) => dimensions.includes(d)) &&
      ["conversion", "static", "semantic"].every((d) => required.includes(d as NarrativeCheckDimension)) && hasReviewApproval(options, "review-policy", options.policy, options.policyApproval)) policy = reviewCheck("pass");
  if (policy.status !== "pass") return finish("incomplete");
  const necessary = required.map((d) => checks[d]);
  if (necessary.some((c) => c.status === "fail") || checks.formal.status === "fail") return finish("fail");
  if (necessary.some((c) => c.status === "unsupported")) return finish("unsupported");
  if (necessary.some((c) => c.status !== "pass" && c.status !== "not_applicable")) return finish("incomplete");
  // C does not invent N/A results. Every N/A in readiness was bound to its material approval.
  if (checks.formal.status !== "pass" || !formal?.fullyExplored) return finish("local_checked");
  return finish("qualified");
}
