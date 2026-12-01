import type { TurnLifecycle, TurnLifecycleCause, TurnLifecycleOutcome, TurnRecord } from "./types.js";

/** Adapter/control evidence, never a classification of user language. */
export interface TurnTermination {
  outcome: Exclude<TurnLifecycleOutcome, "completed">;
  cause: TurnLifecycleCause;
  supersededBy?: string;
  /** Consumed answer identity; this never replaces durable origin/answer authentication. */
  clarificationAnswerId?: string;
}

export function terminatedLifecycle(reason: unknown, observedAt: number): TurnLifecycle {
  let termination: TurnTermination = { outcome: "aborted", cause: "unknown" };
  if (typeof reason === "object" && reason !== null && "outcome" in reason && "cause" in reason &&
      ["aborted", "superseded", "failed", "unknown"].includes(String(reason.outcome)) &&
      ["host_error", "user_cancel", "new_turn", "session_switch", "dispose", "preparation_failure", "unknown"].includes(String(reason.cause))) {
    termination = reason as TurnTermination;
  } else {
    // Compatibility for existing internal callers. Do not infer causes from arbitrary error text.
    switch (reason) {
      case "superseded": termination = { outcome: "superseded", cause: "new_turn" }; break;
      case "Session boundary": termination = { outcome: "aborted", cause: "session_switch" }; break;
      case "Host plugin disposed": termination = { outcome: "aborted", cause: "dispose" }; break;
      case "error": termination = { outcome: "failed", cause: "host_error" }; break;
    }
  }
  return { outcome: termination.outcome, cause: termination.cause, observedAt, commitStatus: "not_started",
    ...(typeof termination.supersededBy === "string" && termination.supersededBy.length > 0
      ? { supersededBy: termination.supersededBy } : {}) };
}

/** Read-only compatibility; legacy labels alone do not prove a semantic commit. */
export function readTurnLifecycle(turn: TurnRecord | undefined): TurnLifecycle | undefined {
  if (turn === undefined) return undefined;
  if (turn.lifecycle !== undefined) return { ...turn.lifecycle };
  return { outcome: turn.status === "finished" ? "completed" : turn.status === "aborted" ? "aborted" : "unknown",
    cause: "unknown", observedAt: turn.finishedAt ?? turn.createdAt,
    commitStatus: turn.status === "aborted" ? "not_started" : turn.status === "prepared" ? "prepared" : "unknown" };
}

/** Only the consumed answer may retain an available transfer during supersession. */
export function preservesClarificationTransfer(recovery: import("./types.js").TurnPreparationRecord,
  reason: unknown): boolean {
  const binding = recovery.clarification;
  if (binding?.transfer?.status !== "available" || binding.effects === undefined || binding.answerId === undefined) return false;
  if (reason === "continued by answer") return true;
  if (typeof reason !== "object" || reason === null) return false;
  const termination = reason as Partial<TurnTermination>;
  return termination.outcome === "superseded" && termination.cause === "new_turn" &&
    typeof termination.supersededBy === "string" && termination.supersededBy.length > 0 &&
    termination.clarificationAnswerId === binding.answerId;
}

/** Only executable preparation is cleared. Raw, diagnostics and actual receipts remain. */
export function clearPendingTurnEffects(recovery: import("./types.js").TurnPreparationRecord,
  preserveClarificationTransfer = false): void {
  delete recovery.decision; delete recovery.groundedDecision;
  delete recovery.routing; delete recovery.linked; delete recovery.routingEffects;
  delete recovery.continuation;
  if (!preserveClarificationTransfer && recovery.clarification !== undefined) {
    // A claimed capsule belongs to its child. Late parent cleanup cannot revoke it.
    if (recovery.clarification.transfer?.status !== "claimed") delete recovery.clarification.effects;
    if (recovery.clarification.transfer?.status === "available")
      recovery.clarification.transfer = { ...recovery.clarification.transfer, status: "cancelled" };
  }
}

/** Settle only the claim owned by this child, in the child's durable transaction.
 * Late cleanup of the parent cannot revoke another turn's executable capsule. */
export function settleClarificationClaim(session: import("./types.js").SessionState,
  child: import("./types.js").TurnPreparationRecord, status: "applied" | "cancelled" | "invalidated"): void {
  for (const parent of session.preparations ?? []) {
    const binding = parent.clarification, transfer = binding?.transfer;
    const claimant = transfer?.claimedBy;
    if (transfer?.status !== "claimed" || claimant?.userMessageId !== child.userMessageId ||
        claimant.spaceId !== child.spaceId || claimant.turnId !== child.turnId || claimant.inputHash !== child.inputHash) continue;
    binding!.transfer = { ...transfer, status };
    delete binding!.effects;
  }
}
