import { NarrativeContractError } from "../src/protocol/narrative-model-contract.js";

export type FeasibilityStatus = "passed" | "model_output_failure" | "transport_failure" | "test_binding_failure" | "core_failure" | "blocked" | "not_run";
export interface FeasibilityCheck { id: string; stage: string }
export interface FeasibilityOutcome extends FeasibilityCheck {
  status: FeasibilityStatus;
  reason?: string;
  [detail: string]: unknown;
}
/** Context decides ownership: a bad promised model ID is not a bad oracle fact key. */
export function feasibilityFailure(error: unknown, boundary: "model_output" | "test_binding" | "core"): Pick<FeasibilityOutcome, "status" | "reason"> {
  if (error instanceof NarrativeContractError) return {
    status: boundary === "test_binding" ? "test_binding_failure" : boundary === "core" ? "core_failure" : "model_output_failure",
    reason: `${error.kind}: ${error.message}`,
  };
  return { status: "core_failure", reason: error instanceof Error ? error.name : "UnknownError" };
}
export function summarizeFeasibility(outcomes: readonly FeasibilityOutcome[], required: readonly FeasibilityCheck[]) {
  const key = (v: FeasibilityCheck) => JSON.stringify([v.id, v.stage]);
  if (!required.length || new Set(required.map(key)).size !== required.length) throw new TypeError("An acceptance matrix must be nonempty and unique");
  const seen = new Map<string, FeasibilityOutcome>();
  for (const outcome of outcomes) {
    if (!required.some((r) => key(r) === key(outcome))) throw new TypeError(`Outcome outside acceptance matrix: ${key(outcome)}`);
    if (seen.has(key(outcome))) throw new TypeError(`Duplicate experiment outcome: ${key(outcome)}`);
    seen.set(key(outcome), outcome);
  }
  const missing = required.filter((r) => !seen.has(key(r))).map((r): FeasibilityOutcome => ({ ...r, status: "not_run", reason: "No recorded result" }));
  const all = [...outcomes, ...missing];
  const counts: Record<FeasibilityStatus, number> = { passed: 0, model_output_failure: 0, transport_failure: 0, test_binding_failure: 0, core_failure: 0, blocked: 0, not_run: 0 };
  all.forEach((o) => counts[o.status]++);
  const failed = counts.model_output_failure + counts.transport_failure + counts.test_binding_failure + counts.core_failure;
  return { status: failed ? "failed" as const : counts.blocked || counts.not_run ? "incomplete" as const : "passed" as const,
    counts, missing, requiredChecks: required.length, recordedChecks: outcomes.length };
}

/** Collection mode saves failures without converting them into acceptance. */
export function requireFeasibilityAcceptance(summary: ReturnType<typeof summarizeFeasibility>, collectionOnly = false): void {
  if (!collectionOnly && summary.status !== "passed") throw new Error("Feasibility acceptance did not pass; see the categorized summary. Collection alone is not acceptance.");
}
