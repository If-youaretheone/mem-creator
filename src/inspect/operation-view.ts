import { hashContent } from "../core/memory-tape.js";
import { exactReferences, candidateDecisionStillMatches } from "../core/candidate-access.js";
import { narrativeCandidateReason } from "../core/narrative-roles.js";
import { itemEffectiveState } from "../core/state-projection.js";
import { validateTurnFinishRecovery } from "../storage/schema.js";
import { readTurnLifecycle } from "../core/turn-lifecycle.js";
import { isOperationOutcomes } from "../protocol/operation-outcomes.js";
import type { Application, MemoryDocument, MemoryOperationTraceEntry, RuntimeAuditRecord, TurnPreparationRecord,
  TurnRecord, TurnRecoveryPayload } from "../core/types.js";

export interface OperationAccess { application: Application; sessionId: string }
const record = (value: unknown): value is Record<string, any> =>
  value !== null && typeof value === "object" && !Array.isArray(value);

export function readOperationPayload(payload: TurnRecoveryPayload | undefined): { status: "valid" | "invalid" | "missing"; value?: any } {
  if (payload === undefined) return { status: "missing" };
  if (typeof payload.json !== "string" || hashContent(payload.json) !== payload.hash) return { status: "invalid" };
  try { return { status: "valid", value: JSON.parse(payload.json) }; }
  catch { return { status: "invalid" }; }
}

/** A live, permission-checked observation, separate from a historical commit receipt. No content/Raw expansion. */
export function currentMemoryState(document: MemoryDocument, spaceId: string, itemId: string, now: number, access?: OperationAccess) {
  const unknown = { status: "unknown", itemId, observedAt: now, reason: "unavailable_or_withheld" };
  const space = document.narrativeSpaces.find((entry) => entry.id === spaceId);
  const item = space?.state.items.find((entry) => entry.id === itemId);
  if (space === undefined || item === undefined) return unknown;
  const task = item.scope === "task" ? space.state.tasks.find((entry) => entry.id === item.scopeId) : undefined;
  if (access !== undefined && (item.scope === "application" && item.scopeId !== access.application ||
    item.scope === "task" && (task === undefined || task.application !== access.application ||
      task.visibility === "session" && task.ownerSessionId !== access.sessionId))) return unknown;
  return { status: "verified", itemId: item.id, revision: item.revision ?? 1, storedStatus: item.status,
    effectiveState: itemEffectiveState(item, now, space.state.tasks),
    ...(item.status === "candidate" ? { candidateReason: narrativeCandidateReason(item) } : {}),
    scope: item.scope, ...(item.scopeId === undefined ? {} : { scopeId: item.scopeId }),
    ...(item.scope === "task" ? { taskId: item.scopeId } : {}), observedAt: now };
}

/** Exact object lookup is not intent recognition or permission to mutate it. */
export function referencedMemoryStates(document: MemoryDocument, spaceId: string, content: string, now: number, access: OperationAccess) {
  const refs = exactReferences(content);
  return (document.narrativeSpaces.find((entry) => entry.id === spaceId)?.state.items ?? [])
    .filter((item) => refs.has(item.id)).map((item) => currentMemoryState(document, spaceId, item.id, now, access))
    .filter((state) => state.status === "verified");
}

export function legacyCandidateReceipt(value: unknown): Record<string, unknown> | undefined {
  if (!record(value) || !record(value.candidateDecision)) return undefined;
  const receipt = value.candidateDecision;
  if (!["confirm", "reject"].includes(receipt.action)) return undefined;
  return { ...receipt, operation: `${receipt.action}_candidate` };
}

/** Derived display only: never repairs, replays or changes a persisted lifecycle. */
export function operationOutcome(document: MemoryDocument, preparation: TurnPreparationRecord, turn: TurnRecord | undefined,
  result: Record<string, any> | undefined, trace: MemoryOperationTraceEntry[], integrity: string, audits: readonly RuntimeAuditRecord[]) {
  const sessionId = document.sessions.find((session) => session.preparations?.includes(preparation))?.sessionId;
  const recovery = readOperationPayload(turn?.recovery);
  if (recovery.status === "valid") {
    try { validateTurnFinishRecovery(turn!.recovery, "turn.recovery", document.entityId, preparation.spaceId, sessionId,
      { turnId: preparation.turnId, userMessageId: preparation.userMessageId,
        protocolId: preparation.protocolId, protocolVersion: preparation.protocolVersion }); }
    catch { recovery.status = "invalid"; }
  }
  const checkpointInvalid = integrity === "invalid" || recovery.status === "invalid";
  const hostCompletedAt = preparation.hostCompletedAt;
  const lifecycle = readTurnLifecycle(turn);
  const host = hostCompletedAt !== undefined ? { status: "succeeded", completedAt: hostCompletedAt,
    ...(turn?.status === "aborted" ? { laterTurnStatus: "aborted" } : {}) } :
    { status: lifecycle?.cause === "host_error" ? "failed" : lifecycle?.outcome === "superseded" ? "superseded" :
      lifecycle?.outcome === "aborted" ? "aborted" : "unknown" };
  const auditFailure = [...audits].reverse().find((entry) => entry.status === "failed" && entry.kind === "error");
  const last = trace.at(-1);
  const stopped = [...trace].reverse().find((entry) => entry.status === "failed" || entry.status === "blocked");
  const processing = { status: checkpointInvalid ? "unknown" : lifecycle?.commitStatus === "committed" ? "finished" :
    (turn?.status === "finished" ? "finished" :
    lifecycle?.outcome === "failed" ? "failed" :
      lifecycle?.outcome === "superseded" ? "superseded" : turn?.status ?? "unknown"),
    ...(last === undefined ? {} : { lastStage: last.stage, lastCode: last.code }),
    ...(auditFailure?.metadata?.phase === undefined ? {} : { failurePhase: auditFailure.metadata.phase }),
    ...(stopped === undefined ? {} : { stoppedStage: stopped.stage, reasonCode: stopped.code }) };
  const state = document.narrativeSpaces.find((entry) => entry.id === preparation.spaceId)?.state;
  const historical = state?.candidateDecisions?.find((entry) => entry.id === result?.decisionId &&
    entry.before.id === result?.itemId && (entry.before.revision ?? 1) === result?.revision &&
    `${entry.action}_candidate` === result?.operation);
  const validResult = result !== undefined && ["create_candidate", "confirm_candidate", "reject_candidate", "integrate_memory"].includes(result.operation) &&
    ["prepared", "applied", "unchanged", "already_applied", "failed", "not_formed", "needs_clarification", "denied", "unknown"].includes(result.status);
  const historicalEarlyCommit = historical !== undefined && historical.turnId === preparation.turnId &&
    historical.observationId === preparation.userMessageId;
  const persistedCandidateReceipt = validResult && (["applied", "already_applied"].includes(result.status) || historicalEarlyCommit) &&
    (historical !== undefined || ["create_candidate", "integrate_memory"].includes(result.operation) && typeof result.requestId === "string" &&
      (turn?.status === "finished" || preparation.immediateApplied === true));
  // The persisted lifecycle survives cleanup of the finish snapshot. Neither a
  // legacy finished label nor this transaction evidence proves a specific rule write.
  const lifecycleCommit = turn?.lifecycle?.outcome === "completed" && turn.lifecycle.commitStatus === "committed";
  // A committed shared transaction may contain denied/failed/unknown request
  // leaves. Request fulfillment does not veto the independently persisted
  // transaction fact; only an impossible still-prepared receipt conflicts.
  const committedLifecycleEvidence = lifecycleCommit && turn?.status === "finished" &&
    (result === undefined || validResult && (result.outcomeVersion === 1 && isOperationOutcomes(result.outcomes)
      ? !result.outcomes.some((entry) => entry.purpose === "request" && entry.status === "prepared")
      : ["applied", "already_applied", "unchanged", "failed", "denied", "not_formed", "needs_clarification", "unknown"].includes(result.status)));
  const structuralCommit = turn?.status === "finished" &&
    (turn.lifecycle === undefined ? result === undefined && recovery.status === "valid" : committedLifecycleEvidence);
  const commit = { status: checkpointInvalid ? "unknown" : persistedCandidateReceipt ?
    (result!.status === "already_applied" ? "already_applied" : "committed") :
    turn?.lifecycle?.commitStatus === "unknown" || turn?.lifecycle?.commitStatus === "committed" &&
      result?.outcomeVersion === 1 && isOperationOutcomes(result.outcomes) && result.outcomes.some((entry) =>
        entry.purpose === "request" && entry.status === "prepared") ? "unknown" :
    structuralCommit && validResult && result.status === "unchanged" ? "no_change" : structuralCommit ? "committed" :
    validResult && result.status === "unchanged" && turn?.status === "finished" ? "no_change" :
    turn?.lifecycle?.commitStatus === "failed" ? "failed" :
    turn?.status === "aborted" || turn?.lifecycle?.cause === "preparation_failure" ? "not_committed" :
    lifecycle?.commitStatus === "prepared" ? "pending" :
    lifecycle?.commitStatus === "not_started" ? "not_committed" :
    validResult && ["denied", "not_formed", "needs_clarification"].includes(result.status) ? "not_committed" :
    turn?.status === "prepared" && (result === undefined || result.status === "prepared") ? "pending" : "unknown",
    ...(checkpointInvalid ? {} : persistedCandidateReceipt ? { evidence: historical === undefined ? "saved_result" : "candidate_decision_ledger" } :
      structuralCommit ? { evidence: lifecycleCommit ? "persisted_turn_lifecycle" : "finished_turn_transaction" } : {}) };
  const payload = recovery.value;
  const application = payload?.decision?.pendingCandidate?.context?.application ?? payload?.routingEffects?.context?.application ??
    auditFailure?.metadata?.application ??
    document.units.find((unit) => unit.level === "raw" && unit.turnId === preparation.turnId &&
      unit.sessionId === sessionId && unit.sourceIds.includes(preparation.userMessageId) &&
      (unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === preparation.spaceId)?.application;
  const patches = record(payload) ? [payload.routingEffects?.patches, payload.immediatePatches, payload.stagedPatches,
    payload.deferredRoutingPatches, payload.decision?.pendingCandidate?.patches].flatMap((list) => Array.isArray(list) ? list : []) : [];
  const effects = checkpointInvalid ? [] : patches.filter(record).flatMap((patch) => {
    const object = patch.task ?? patch.segment ?? patch.checkpoint ?? patch.event ?? patch.relation ?? patch.item ?? patch.decision?.after;
    if (!record(object) || typeof object.id !== "string" || typeof patch.op !== "string") return [];
    return [{ operation: patch.op, objectId: object.id, ...(typeof object.taskId === "string" ? { taskId: object.taskId } : {}),
      ...(typeof object.revision === "number" ? { revision: object.revision } : {}),
      ...(patch.op === "decide_candidate" ? { decisionId: patch.decision.id } : {}) }];
  });
  return { integrity: checkpointInvalid ? "invalid" : integrity,
    finishRecoveryIntegrity: recovery.status, host, processing, commit,
    ...(lifecycle === undefined ? {} : { lifecycle }),
    ...(application === undefined ? {} : { application }), effects, effectsMeaning: "Recorded preparation targets, not independently a commit receipt or an exhaustive mutation log.",
    effectsCompleteness: recovery.status === "valid" && !checkpointInvalid ? "partial" : "unknown",
    notification: preparation.notification ?? { status: "not_recorded" },
    ...(Array.isArray(result?.items) ? { currentTargets: result.items.filter((item: any) => record(item) && typeof item.itemId === "string")
      .map((item: any) => currentMemoryState(document, preparation.spaceId, item.itemId, Date.now())) } : {}),
    ...(typeof result?.itemId !== "string" ? {} : { currentTarget: currentMemoryState(document, preparation.spaceId, result.itemId, Date.now()),
      ...(historical === undefined ? {} : { historicalDecision: { decisionId: historical.id, action: historical.action,
        itemId: historical.before.id, revision: historical.before.revision ?? 1, committedStatus: historical.after.status,
        currentStateMatches: state?.items.some((item) => item.id === historical.after.id && candidateDecisionStillMatches(item, historical)) ?? false } }) }) };
}
