import { isDeepStrictEqual } from "node:util";
import { InvalidMemoryOperationError } from "./errors.js";
import { assertNarrativeItemUpdate, narrativeBaselineMatches } from "./narrative-roles.js";
import type { CandidateDecisionRecord, NarrativeItem, NarrativeState } from "./types.js";

/** Read-only prerequisites shared by binding and live decisions. Rejection has
 * no adoption prerequisites; an expired draft may still be rejected. */
export function assertCandidateDecisionEligibility(before: NarrativeItem, state: NarrativeState,
  action: "confirm" | "reject", now: number): void {
  if (before.status !== "candidate") throw new InvalidMemoryOperationError("Only an undecided candidate may be bound");
  if (action !== "confirm") return;
  if (before.expiresAt !== undefined && before.expiresAt <= now) {
    throw new InvalidMemoryOperationError("Expired candidate cannot be confirmed");
  }
  if (before.supersedes !== undefined && state.items.some((item) => item.id === before.supersedes && item.status === "published")) {
    throw new InvalidMemoryOperationError("Confirming this candidate would modify an effective memory; use correction instead");
  }
  if (before.scope === "task" && !state.tasks.some((task) => task.id === before.scopeId &&
      (task.status === "active" || task.status === "paused"))) {
    throw new InvalidMemoryOperationError("Candidate Task is not active or paused");
  }
}

/** The snapshot guard and append-only record are applied together, never as two writes. */
export function applyCandidateDecision(state: NarrativeState, decision: CandidateDecisionRecord): boolean {
  const records = state.candidateDecisions ?? [];
  const existing = records.find((entry) => entry.id === decision.id);
  if (existing !== undefined) {
    if (!isDeepStrictEqual(existing, decision)) {
      throw new InvalidMemoryOperationError("Candidate decision ID conflicts with an existing record");
    }
    return false;
  }
  if (records.some((entry) => entry.before.id === decision.before.id &&
    (entry.before.revision ?? 1) === (decision.before.revision ?? 1))) {
    throw new InvalidMemoryOperationError("Candidate revision already has a decision");
  }
  const item = state.items.find((entry) => entry.id === decision.before.id);
  if (item === undefined || !isDeepStrictEqual(item, decision.before)) {
    throw new InvalidMemoryOperationError("Candidate changed after selection; inspect its current revision");
  }
  assertCandidateDecision(decision, state);
  assertNarrativeItemUpdate(item, decision.after, state);
  state.items[state.items.indexOf(item)] = structuredClone(decision.after);
  (state.candidateDecisions ??= []).push(structuredClone(decision));
  return true;
}

export function assertCandidateDecision(decision: CandidateDecisionRecord, state: NarrativeState, live = true): void {
  const { before, after } = decision;
  const expected = {
    ...before,
    status: decision.action === "confirm" && decision.adoptedReplacement === undefined ? "published" : "revoked",
    ...(decision.action === "confirm" && decision.adoptedReplacement === undefined ? { authority: "confirmed" } : { revokedAt: decision.createdAt }),
    sourceIds: [...new Set([...before.sourceIds, ...decision.sourceIds])],
    updatedAt: decision.createdAt,
  };
  if (before.status !== "candidate" || decision.actorKind !== "primary" ||
      !isDeepStrictEqual(after, expected) || decision.sourceIds.length === 0) {
    throw new InvalidMemoryOperationError("Invalid candidate-only user decision");
  }
  if (decision.action === "confirm" && live) {
    assertCandidateDecisionEligibility(before, state, decision.action, decision.createdAt);
    if (before.replacement !== undefined && (decision.adoptedReplacement === undefined ||
        decision.adoptedReplacement.itemId !== before.replacement.target.itemId ||
        !narrativeBaselineMatches(state.items.find((item) => item.id === decision.adoptedReplacement!.itemId), decision.adoptedReplacement) ||
        !state.transitions.some((transition) => transition.profileItemId === before.replacement!.target.itemId &&
          narrativeBaselineMatches(transition.before.item, before.replacement!.target) &&
          narrativeBaselineMatches(transition.after.item, decision.adoptedReplacement!)))) {
      throw new InvalidMemoryOperationError("A held replacement must atomically correct its original rule before retiring the draft");
    }
  }
  if (decision.adoptedReplacement !== undefined && (decision.action !== "confirm" || before.replacement === undefined)) {
    throw new InvalidMemoryOperationError("Only a replacement adoption may carry an effective target");
  }
}
