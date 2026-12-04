import { evaluateSpec, isValidSpecRef, specRefKey, type EvaluationBudget, type EvaluationFact, type EvaluationResult } from "./narrative-spec-evaluator.js";
import { hashSpecJson } from "./narrative-spec-hash.js";
import { isConfirmedSpec, type ConfirmedSpec } from "./narrative-spec-runtime.js";
import { hasReviewApproval, NARRATIVE_REVIEW_CHECKER, reviewCheck, reviewContextIssue, reviewIssue, type NarrativeCheckResult, type NarrativeReviewApproval, type NarrativeReviewContext, type NarrativeReviewIssue } from "./narrative-review-types.js";
import type { SpecDigest, SpecIdentity, SpecPresence, SpecRef } from "./narrative-spec-types.js";

export const STORY_MATERIAL_SECTIONS = ["outline", "archetype", "chapters", "continuation"] as const;
export type StoryMaterialSection = typeof STORY_MATERIAL_SECTIONS[number];
export interface NarrativeStoryMaterial {
  identity: SpecIdentity;
  specHash: SpecDigest;
  revision: string;
  /** Fixed slots; absence and a confirmed non-applicability have different meanings. */
  sections: Readonly<Record<StoryMaterialSection, SpecPresence<{ summary: string; refs: readonly SpecRef[] }>>>;
  facts: Readonly<Record<string, EvaluationFact>>;
  dependencies: { status: "complete" | "unknown" | "stale"; refs: readonly SpecRef[] };
}
export interface StoryReadinessOptions extends NarrativeReviewContext {
  /** Caller-loaded, permission-filtered current reference catalog. No discovery or I/O here. */
  currentRefs: readonly SpecRef[];
  materialApproval?: NarrativeReviewApproval;
  budget?: EvaluationBudget;
  now?: () => number;
  signal?: AbortSignal;
}
export interface StoryReadinessReport extends NarrativeCheckResult {
  ready: boolean;
  checkerVersion: string;
  snapshot: NarrativeReviewContext["snapshot"];
  scope: NarrativeReviewContext["scope"];
  storyHash?: SpecDigest;
  evaluation?: EvaluationResult;
}

/** Checks caller-supplied task materials only; no memory, model, file or host operations. */
export function checkStory(executable: ConfirmedSpec, story: NarrativeStoryMaterial | undefined, options: StoryReadinessOptions): StoryReadinessReport {
  const finish = (check: NarrativeCheckResult, evaluation?: EvaluationResult): StoryReadinessReport => structuredClone({ ...check,
    ready: check.status === "pass", checkerVersion: NARRATIVE_REVIEW_CHECKER, snapshot: options.snapshot, scope: options.scope,
    ...(story ? { storyHash: hashSpecJson(story) } : {}), ...(evaluation ? { evaluation } : {}),
  });
  if (!isConfirmedSpec(executable)) return finish(reviewCheck("incomplete", [reviewIssue("confirmation_required", "A current authenticated executable is required")]));
  const contextIssue = reviewContextIssue(executable, options);
  if (contextIssue) return finish(reviewCheck("incomplete", [contextIssue]));
  if (!story) return finish(reviewCheck("incomplete", [reviewIssue("missing_story", "Task materials have not been supplied")], [...STORY_MATERIAL_SECTIONS]));
  if (!story.identity.taskId || hashSpecJson(story.identity) !== hashSpecJson(options.snapshot.identity) || story.specHash !== executable.spec.hash || story.revision !== options.snapshot.taskRevision)
    return finish(reviewCheck("incomplete", [reviewIssue("stale_story", "Story identity, revision or specification differs from the fixed task baseline")]));
  const issues: NarrativeReviewIssue[] = [];
  const uncovered: string[] = [];
  let failed = false;
  const catalog = new Set(options.currentRefs.filter(isValidSpecRef).map(specRefKey));
  const checkRefs = (refs: readonly SpecRef[], subject: string) => {
    if (!refs.length || refs.some((r) => !isValidSpecRef(r) || !catalog.has(specRefKey(r)))) {
      issues.push(reviewIssue("unavailable_or_stale_reference", "Necessary evidence is absent, unreadable or no longer current", subject));
      uncovered.push(subject);
    }
  };
  const approved = hasReviewApproval(options, "story-material", story, options.materialApproval);
  for (const name of STORY_MATERIAL_SECTIONS) {
    const section = story.sections[name];
    if (!section) { issues.push(reviewIssue("missing_section", "The fixed material slot is absent", name)); uncovered.push(name); continue; }
    if (section.status === "known") {
      if (!section.value.summary.trim()) { issues.push(reviewIssue("empty_section", "An empty section is not a complete material", name)); uncovered.push(name); }
      checkRefs(section.value.refs, name);
    } else {
      checkRefs(section.refs, name);
      if (!section.reason.trim()) issues.push(reviewIssue("missing_reason", "Non-known material requires a reason", name));
      if (section.status === "conflict") failed = true;
      if (section.status !== "not_applicable" || !approved) {
        issues.push(reviewIssue(section.status === "not_applicable" ? "unconfirmed_not_applicable" : section.status, section.reason, name, section.refs));
        uncovered.push(name);
      }
    }
  }
  checkRefs(story.dependencies.refs, "dependencies");
  if (story.dependencies.status !== "complete" || !approved) {
    issues.push(reviewIssue(story.dependencies.status === "complete" ? "unconfirmed_dependencies" : `${story.dependencies.status}_dependencies`, "Dependency completeness needs a current, scope-bound trusted review", "dependencies"));
    uncovered.push("dependencies");
  }
  for (const [id, fact] of Object.entries(story.facts)) {
    checkRefs([...fact.refs, ...(fact.presence.status === "known" ? [] : fact.presence.refs)], id);
  }
  if (issues.length) return finish(reviewCheck(failed ? "fail" : "incomplete", issues, [...new Set(uncovered)].sort()));
  if (!options.budget) return finish(reviewCheck("incomplete", [reviewIssue("budget_unconfigured", "Readiness evaluation requires an explicit budget")], ["evaluation"]));
  const evaluation = evaluateSpec(executable, { snapshot: options.snapshot, authorization: options.authorization, facts: story.facts, budget: options.budget,
    ...(options.now ? { now: options.now } : {}), ...(options.signal ? { signal: options.signal } : {}) });
  if (evaluation.action && ["action", "probe", "pending", "out_of_scope"].includes(evaluation.status)) return finish(reviewCheck("pass"), evaluation);
  return finish(reviewCheck(evaluation.status === "conflict" ? "fail" : evaluation.status === "unsupported" ? "unsupported" : "incomplete",
    [reviewIssue(evaluation.stopReason, "Current materials cannot yet determine the protocol-authorized next step", undefined, evaluation.evidence)], evaluation.uncovered.length ? evaluation.uncovered : evaluation.missing), evaluation);
}
