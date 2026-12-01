import { hashContent } from "../core/memory-tape.js";
import { InvalidMemoryOperationError, type TurnPreparationPhase } from "../core/errors.js";
import type {
  MemoryDocument,
  MemoryOperationTraceEntry,
  MemoryPatch,
  TaskRelationReadResult,
  TurnPreparationRecord,
  TurnRecoveryPayload,
} from "../core/types.js";
import type { ProtocolDecision } from "../protocol/MemoryProtocol.js";
import type { PreparedTurn, TurnInput } from "./types.js";

/** Envelope/owner authentication is separate from current head and answer semantics. */
export function assertTransferIdentity(parent: TurnPreparationRecord): void {
  const binding = parent.clarification, transfer = binding?.transfer;
  if (binding?.effects === undefined || transfer === undefined ||
      !["available", "claimed"].includes(transfer.status)) {
    throw new InvalidMemoryOperationError("Clarification transfer is no longer executable");
  }
  // Unclaimed legacy capsules are upgraded only by the strict claim boundary.
  // Legacy claimed records cannot establish a claimant's executable identity.
  if (transfer.packageHash === undefined && transfer.status === "available") return;
  const capsule = decodeRecovery<{ operationOutcomes?: Array<{ entryId: string }> }>(binding.effects);
  const entries = (capsule.operationOutcomes ?? []).map((entry) => entry.entryId).sort();
  if (transfer.packageHash !== binding.effects.hash || transfer.parentTurnId !== parent.turnId ||
      transfer.parentInputHash !== parent.inputHash || JSON.stringify(transfer.entryIds) !== JSON.stringify(entries)) {
    throw new InvalidMemoryOperationError("Clarification transfer package or parent identity mismatch");
  }
}

export function inputFingerprint(input: TurnInput, spaceId: string): string {
  const c = input.context;
  return hashContent(JSON.stringify([
    c.entityId, c.sessionId, c.turnId, spaceId, c.application,
    c.taskId ?? null, c.actorId ?? null, c.actorKind ?? null,
    c.purpose, c.parentSessionId ?? null, c.recipientId ?? null,
    c.narrativeProtocolId ?? null, c.narrativeProtocolVersion ?? null, c.timezone ?? null,
    input.userObservation.id, input.userObservation.role, input.userObservation.kind,
    input.userObservation.content, input.userObservation.timestamp, input.transcript,
    ...(input.userObservation.metadata?.clarificationOrigin === undefined ? [] : [input.userObservation.metadata.clarificationOrigin]),
  ]));
}

/** A synthetic answer can only replace the exact request that consumed it. */
export function validateClarificationAnswer(document: MemoryDocument, input: TurnInput): void {
  const origin = input.userObservation.metadata?.clarificationOrigin as import("./types.js").ClarificationOrigin | undefined;
  if (origin === undefined) return;
  const session = document.sessions.find((entry) => entry.sessionId === input.context.sessionId);
  const spaceId = input.context.narrativeSpaceId ?? document.defaultNarrativeSpaceId;
  const record = session?.preparations?.find((entry) => entry.userMessageId === origin.requestId && entry.spaceId === spaceId);
  const binding = record?.clarification;
  const answerPreparation = session?.preparations?.find((entry) => entry.userMessageId === input.userObservation.id && entry.spaceId === spaceId);
  const executable = "kind" in origin.target && origin.target.kind === "operations";
  if (record !== undefined && (executable || binding?.transfer !== undefined)) assertTransferIdentity(record);
  const claimant = binding?.transfer?.claimedBy;
  const originalSources = document.units.filter((unit) => unit.level === "raw" && unit.status === "active" &&
    record?.sourceIds.includes(unit.id) && unit.sourceIds.includes(origin.requestId) &&
    unit.sessionId === input.context.sessionId && unit.turnId === origin.turnId &&
    unit.application === origin.context.application && unit.metadata?.observationRole === "user")
    .sort((left, right) => Number(left.metadata?.chunkIndex) - Number(right.metadata?.chunkIndex));
  const originalSourceValid = originalSources.length > 0 && originalSources.every((unit, index) =>
    (unit.expiresAt === undefined || unit.expiresAt > input.context.now) &&
    unit.metadata?.chunkIndex === index && unit.metadata?.chunkCount === originalSources.length) &&
    originalSources.map((unit) => unit.content).join("") === origin.request;
  if (record?.turnId !== origin.turnId || record.inputHash !== origin.inputHash ||
      binding?.callId !== origin.callId || binding.originHash !== hashContent(JSON.stringify(origin)) ||
      binding.answerId !== input.userObservation.id || binding.answerHash !== hashContent(input.userObservation.content) ||
      executable && answerPreparation !== undefined && (binding.transfer?.status !== "claimed" ||
        claimant?.userMessageId !== input.userObservation.id || claimant.spaceId !== spaceId ||
        claimant.turnId !== input.context.turnId || claimant.inputHash !== inputFingerprint(input, spaceId) ||
        claimant.continuationHash === undefined || claimant.continuationHash !== answerPreparation.continuation?.hash) ||
      origin.context.entityId !== input.context.entityId || origin.context.sessionId !== input.context.sessionId ||
      origin.context.narrativeSpaceId !== input.context.narrativeSpaceId || origin.context.application !== input.context.application ||
      origin.context.taskId !== input.context.taskId ||
      (["actorId", "actorKind", "parentSessionId", "recipientId", "narrativeProtocolId", "narrativeProtocolVersion", "timezone"] as const)
        .some((key) => origin.context[key] !== input.context[key]) ||
      !originalSourceValid ||
      ![origin.requestId, input.userObservation.id].includes(session?.preparationHead?.userMessageId ?? "")) {
    throw new InvalidMemoryOperationError("Clarification answer has no matching current request, target or scope binding");
  }
}

export function preparationRecord(document: MemoryDocument, input: TurnInput): TurnPreparationRecord {
  const session = document.sessions.find((entry) => entry.sessionId === input.context.sessionId);
  const spaceId = input.context.narrativeSpaceId ?? document.defaultNarrativeSpaceId;
  const record = session?.preparations?.find((entry) =>
    entry.userMessageId === input.userObservation.id && entry.spaceId === spaceId,
  );
  const space = document.narrativeSpaces.find((entry) => entry.id === spaceId);
  if (record === undefined || record.turnId !== input.context.turnId ||
    record.inputHash !== inputFingerprint(input, spaceId) ||
    record.protocolId !== space?.protocolId || record.protocolVersion !== space?.protocolVersion) {
    throw new InvalidMemoryOperationError("Recovery identity or input does not match the saved preparation");
  }
  if (session?.preparationHead?.userMessageId !== record.userMessageId ||
    session.preparationHead.spaceId !== spaceId) {
    throw new InvalidMemoryOperationError("A newer input superseded this preparation; old effects cannot be replayed");
  }
  return record;
}

export function encodeRecovery(value: unknown): TurnRecoveryPayload {
  const json = JSON.stringify(value);
  return { json, hash: hashContent(json) };
}

export function decodeRecovery<T>(payload: TurnRecoveryPayload): T {
  if (hashContent(payload.json) !== payload.hash) {
    throw new InvalidMemoryOperationError("Recovery checkpoint integrity check failed");
  }
  return JSON.parse(payload.json) as T;
}

/** Old records remain readable; only execution of an unclassified decision is refused. */
export function assertEventRecoveryCompatibility(value: unknown): void {
  if (value === null || typeof value !== "object") return;
  if (Array.isArray(value)) {
    value.forEach(assertEventRecoveryCompatibility);
    return;
  }
  const record = value as Record<string, unknown>;
  if (record.op === "upsert_event" && typeof record.event === "object" && record.event !== null) {
    const event = record.event as Record<string, unknown>;
    if (event.kind === "decision" && event.eventContractVersion !== 2) {
      throw new InvalidMemoryOperationError("Legacy pending decision effects cannot be replayed; prepare a new request");
    }
  }
  Object.values(record).forEach(assertEventRecoveryCompatibility);
}

export interface StoredRead extends Omit<TaskRelationReadResult, "units"> {
  unitIds: string[];
}
export type StoredDecision = Omit<ProtocolDecision, "disclosedEvidence" | "linkedTaskReads"> & {
  disclosedEvidenceIds?: string[];
  linkedTaskReads?: StoredRead[];
};

export function storeRead(read: TaskRelationReadResult): StoredRead {
  const { units, ...rest } = read;
  return { ...rest, unitIds: units.map((unit) => unit.id) };
}

export function storeDecision(decision: ProtocolDecision): StoredDecision {
  const { disclosedEvidence, linkedTaskReads, ...rest } = decision;
  return {
    ...rest,
    ...(disclosedEvidence === undefined ? {} : { disclosedEvidenceIds: disclosedEvidence.map((unit) => unit.id) }),
    ...(linkedTaskReads === undefined ? {} : { linkedTaskReads: linkedTaskReads.map(storeRead) }),
  };
}

/**
 * Add durable ordering metadata without changing the semantic meaning of a
 * trace. The sequence is a location aid; errorType/detail remain separate
 * diagnostic hints and must not be read as a proven root cause.
 */
export function normalizeOperationTrace(
  trace: readonly MemoryOperationTraceEntry[] | undefined,
  timestamp: number,
): MemoryOperationTraceEntry[] | undefined {
  if (trace === undefined || trace.length === 0) return undefined;
  return trace.map((entry, index) => ({
    ...entry,
    sequence: entry.sequence ?? index + 1,
    timestamp: entry.timestamp ?? timestamp,
  }));
}

export function traceFromDecision(decision: ProtocolDecision): MemoryOperationTraceEntry[] | undefined {
  return decision.operationTrace ?? decision.memoryOperationResult?.trace ??
    decision.candidateDecision?.trace ?? decision.candidateFormation?.trace;
}

export function traceStageForPreparationPhase(phase: TurnPreparationPhase): MemoryOperationTraceEntry["stage"] {
  switch (phase) {
    case "save_observation": return "observation";
    case "understand":
    case "resolve_references": return "signal_understanding";
    case "route": return "routing";
    case "linked_task": return "linked_task";
    case "ground_comparison": return "ground_comparison";
    case "apply_decision": return "candidate_commit";
    case "build_view":
    case "compose": return "projection";
    case "save_turn": return "turn_persistence";
    case "audit": return "audit";
    default: return "intent";
  }
}

export interface FinishRecovery {
  review?: import("./types.js").MemoryReviewView;
  protocolPreconditions?: import("./protocol-effects.js").ProtocolPrecondition[];
  routingEffects?: import("./routing-effects.js").PendingRoutingEffects;
  immediatePatches?: MemoryPatch[];
  commands?: import("../core/types.js").MemoryCommand[];
  decision: StoredDecision;
  stagedPatches: MemoryPatch[];
  deferredRoutingPatches: MemoryPatch[];
}

export function finishRecovery(prepared: PreparedTurn): TurnRecoveryPayload {
  return encodeRecovery({
    ...(prepared.review?.scope.kind === "ambiguous" ? { review: prepared.review } : {}),
    ...(prepared.protocolPreconditions === undefined ? {} : { protocolPreconditions: prepared.protocolPreconditions }),
    ...(prepared.routingEffects === undefined ? {} : { routingEffects: prepared.routingEffects }),
    ...(prepared.immediatePatches === undefined ? {} : { immediatePatches: prepared.immediatePatches }),
    ...(prepared.stagedCommands === undefined ? {} : { commands: prepared.stagedCommands }),
    decision: storeDecision(prepared.decision),
    stagedPatches: prepared.stagedPatches,
    deferredRoutingPatches: prepared.deferredRoutingPatches,
  } satisfies FinishRecovery);
}
