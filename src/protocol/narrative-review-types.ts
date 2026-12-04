import { hashSpecJson } from "./narrative-spec-hash.js";
import type { EvaluationSnapshot, EvaluationOptions } from "./narrative-spec-evaluator.js";
import type { ConfirmedSpec } from "./narrative-spec-runtime.js";
import type { SpecDigest, SpecRef, SpecScope } from "./narrative-spec-types.js";

export const NARRATIVE_REVIEW_CHECKER = "narrative-review/1";
export type NarrativeCheckStatus = "pass" | "fail" | "incomplete" | "unsupported" | "not_applicable" | "not_requested";
export type NarrativeCheckDimension = "conversion" | "static" | "formal" | "semantic" | "readiness";
export interface NarrativeReviewIssue {
  code: string;
  detail: string;
  subject?: string;
  refs: readonly SpecRef[];
  /** A finite abstract valuation or a cycle of valuations, never predicted story prose. */
  witness?: unknown;
}
export interface NarrativeCheckResult {
  status: NarrativeCheckStatus;
  issues: readonly NarrativeReviewIssue[];
  uncovered: readonly string[];
}
/** Supplied and verified by a trusted caller, never inferred from a model's reviewer ID. */
export interface NarrativeReviewApproval {
  bindingHash: SpecDigest;
  reviewerId: string;
  decision: "approved" | "rejected";
  createdAt: number;
}
export interface NarrativeReviewContext {
  snapshot: EvaluationSnapshot;
  scope: SpecScope;
  authorization: EvaluationOptions["authorization"];
  verifyApproval?: (approval: NarrativeReviewApproval) => boolean;
}
export const reviewIssue = (code: string, detail: string, subject?: string, refs: readonly SpecRef[] = [], witness?: unknown): NarrativeReviewIssue => ({
  code, detail, ...(subject === undefined ? {} : { subject }), refs, ...(witness === undefined ? {} : { witness }),
});
export const reviewCheck = (status: NarrativeCheckStatus, issues: readonly NarrativeReviewIssue[] = [], uncovered: readonly string[] = []): NarrativeCheckResult => ({ status, issues, uncovered });

/** Hash includes the complete subject, scope and current permission/source/version envelope. */
export function narrativeReviewBinding(context: NarrativeReviewContext, kind: string, subject: unknown): SpecDigest {
  return hashSpecJson({ checkerVersion: NARRATIVE_REVIEW_CHECKER, kind, snapshot: context.snapshot, scope: context.scope, authorization: context.authorization, subject });
}
export function hasReviewApproval(context: NarrativeReviewContext, kind: string, subject: unknown, approval?: NarrativeReviewApproval): boolean {
  return !!approval && approval.decision === "approved" && !!approval.reviewerId.trim() && Number.isFinite(approval.createdAt) &&
    approval.bindingHash === narrativeReviewBinding(context, kind, subject) && context.verifyApproval?.(approval) === true;
}
export function reviewContextIssue(executable: ConfirmedSpec, context: NarrativeReviewContext): NarrativeReviewIssue | undefined {
  const { snapshot, authorization } = context;
  if (!authorization.canEvaluate || authorization.version !== snapshot.permissionVersion) return reviewIssue("authorization_required", "Current review authorization is unavailable");
  if (hashSpecJson(executable.identity) !== hashSpecJson(snapshot.identity) || executable.spec.hash !== snapshot.specHash ||
      hashSpecJson([...executable.sourceHashes].sort()) !== hashSpecJson([...snapshot.sourceHashes].sort()) ||
      hashSpecJson(executable.spec.scope) !== hashSpecJson(context.scope) || !snapshot.taskRevision || !snapshot.permissionVersion || !snapshot.ruleIndexVersion)
    return reviewIssue("stale_snapshot", "Identity, source, spec, scope or version no longer matches the reviewed baseline");
  if (snapshot.ruleIndexStatus !== "complete") return reviewIssue(`${snapshot.ruleIndexStatus}_rule_index`, "Current rule index is not confirmed complete");
  return undefined;
}
