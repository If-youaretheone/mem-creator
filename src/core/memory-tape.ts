import { createHash } from "node:crypto";
import { eventDependenciesValid, eventSourcesAvailable } from "./decision-events.js";

import { InvalidMemoryOperationError, MemoryNotFoundError } from "./errors.js";
import { invalidateNarrativeBySources } from "./narrative.js";
import { getNarrativeStates } from "./narrative-spaces.js";
import { narrativeBaselineMatches, isNarrativeItemEffective } from "./narrative-roles.js";
import type {
  CorrectResult,
  ForgetResult,
  MemoryDocument,
  MemorySelector,
  MemoryUnit,
  Observation,
  RawSourceAttempt,
  RawSourceAttemptStatus,
  RawSourceIntegration,
  RawSourceIntegrationStatus,
  RawSourceRecoveryReport,
  RawSourceRecoveryReasonCode,
  RawSourceRegistration,
  SessionState,
  TurnContext,
  TurnRecord,
} from "./types.js";

export type TokenEstimator = (text: string) => number;

export interface SplitObservationOptions {
  maxTokens: number;
  estimateTokens?: TokenEstimator;
}

export interface ReplaceUnitOptions {
  now: number;
  id?: string;
  estimateTokens?: TokenEstimator;
  sourceIds?: string[];
  context?: TurnContext;
}

export function estimateTokens(text: string): number {
  const normalized = text.trim();
  if (normalized.length === 0) return 0;
  const parts = normalized.match(/[\p{Script=Han}]|[\p{L}\p{N}_]+|[^\s]/gu) ?? [];
  return parts.reduce((total, part) => {
    if (/^[\p{L}\p{N}_]+$/u.test(part) && !/^[\p{Script=Han}]$/u.test(part)) {
      return total + Math.max(1, Math.ceil(part.length / 4));
    }
    return total + 1;
  }, 0);
}

export function hashContent(content: string): string {
  return createHash("sha256").update(content, "utf8").digest("hex");
}

function observationSourceHash(observation: Observation, spaceId: string, protocolId: string, protocolVersion: string): string {
  return hashContent(JSON.stringify({
    id: observation.id,
    role: observation.role,
    kind: observation.kind,
    content: observation.content,
    context: {
      entityId: observation.context.entityId,
      sessionId: observation.context.sessionId,
      turnId: observation.context.turnId,
      taskId: observation.context.taskId,
      application: observation.context.application,
      narrativeSpaceId: spaceId,
      narrativeProtocolId: protocolId,
      narrativeProtocolVersion: protocolVersion,
    },
    timestamp: observation.timestamp,
  }));
}

/** Recomputes the registration hash from the persisted source and Raw chunks. */
export function rawSourceHash(
  source: RawSourceRegistration,
  units: readonly MemoryUnit[],
  entityId: string,
): string {
  const ordered = [...units].sort((left, right) => Number(left.metadata?.chunkIndex ?? Number.MAX_SAFE_INTEGER) -
    Number(right.metadata?.chunkIndex ?? Number.MAX_SAFE_INTEGER) || left.id.localeCompare(right.id));
  return hashContent(JSON.stringify({
    id: source.sourceId,
    role: source.origin.role,
    kind: source.origin.kind,
    content: ordered.map((unit) => unit.content).join(""),
    context: {
      entityId,
      sessionId: source.origin.sessionId,
      turnId: source.origin.turnId,
      taskId: source.origin.taskId,
      application: source.origin.application,
      narrativeSpaceId: source.origin.narrativeSpaceId,
      narrativeProtocolId: source.origin.protocolId,
      narrativeProtocolVersion: source.origin.protocolVersion,
    },
    timestamp: source.origin.timestamp,
  }));
}

export function splitObservation(
  observation: Observation,
  options: SplitObservationOptions,
): MemoryUnit[] {
  if (options.maxTokens < 1 || !Number.isInteger(options.maxTokens)) {
    throw new InvalidMemoryOperationError("maxTokens must be a positive integer");
  }
  if (observation.content.length === 0) return [];

  const estimator = options.estimateTokens ?? estimateTokens;
  const chunks = splitText(observation.content, options.maxTokens, estimator);
  return chunks.map((content, chunkIndex): MemoryUnit => ({
    id: deterministicUnitId(observation.id, chunkIndex),
    entityId: observation.context.entityId,
    application: observation.context.application,
    scope: observation.context.taskId === undefined ? "session" : "task",
    scopeId: observation.context.taskId ?? observation.context.sessionId,
    sessionId: observation.context.sessionId,
    turnId: observation.context.turnId,
    ...(observation.context.taskId === undefined ? {} : { taskId: observation.context.taskId }),
    content,
    tokenCount: estimator(content),
    contentHash: hashContent(content),
    level: "raw",
    sourceIds: [observation.id],
    confidence: 1,
    status: "active",
    createdAt: observation.timestamp,
    updatedAt: observation.timestamp,
    metadata: chunkMetadata(observation, chunkIndex, chunks.length),
  }));
}

export function appendUnits(document: MemoryDocument, units: readonly MemoryUnit[]): void {
  const existingById = new Map(document.units.map((unit) => [unit.id, unit]));
  for (const unit of units) {
    if (unit.entityId !== document.entityId) {
      throw new InvalidMemoryOperationError(`Unit '${unit.id}' belongs to a different entity`);
    }
    const existing = existingById.get(unit.id);
    if (existing !== undefined) {
      if (existing.contentHash !== unit.contentHash) {
        throw new InvalidMemoryOperationError(`Unit ID '${unit.id}' already exists with different content`);
      }
      continue;
    }
    document.units.push(unit);
    existingById.set(unit.id, unit);
  }
}

/**
 * Register an Observation and its Raw chunks in the same entity transaction as
 * appendUnits.  The ledger is the only authority for source order and replay
 * state; unit array order and event de-duplication are deliberately ignored.
 */
export function registerRawSource(
  document: MemoryDocument,
  observation: Observation,
  units: readonly MemoryUnit[],
  options: { narrativeSpaceId?: string; protocolId?: string; protocolVersion?: string } = {},
): RawSourceRegistration {
  const spaceId = options.narrativeSpaceId ?? observation.context.narrativeSpaceId ?? document.defaultNarrativeSpaceId;
  const protocolId = options.protocolId ?? observation.context.narrativeProtocolId ?? spaceId;
  const protocolVersion = options.protocolVersion ?? observation.context.narrativeProtocolVersion ?? "1";
  const sourceHash = observationSourceHash(observation, spaceId, protocolId, protocolVersion);
  const existing = document.rawSources.find((source) => source.sourceId === observation.id);
  // Preserve the semantic chunk order.  Unit IDs are deterministic, but
  // lexical ID order is not the same as chunk order once an observation has
  // ten or more chunks ("...-10" sorts before "...-2").
  const rawUnitIds = [...units]
    .sort((left, right) => Number(left.metadata?.chunkIndex ?? Number.MAX_SAFE_INTEGER) -
      Number(right.metadata?.chunkIndex ?? Number.MAX_SAFE_INTEGER) || left.id.localeCompare(right.id))
    .map((unit) => unit.id);
  if (existing !== undefined) {
    if (existing.sourceHash !== sourceHash || existing.origin.sessionId !== observation.context.sessionId ||
        existing.origin.turnId !== observation.context.turnId ||
        JSON.stringify([...existing.rawUnitIds].sort()) !== JSON.stringify(rawUnitIds)) {
      throw new InvalidMemoryOperationError(`Raw source '${observation.id}' was registered with conflicting identity`);
    }
    ensureRawSourceIntegration(existing, spaceId, observation.timestamp);
    return existing;
  }
  if (!Number.isInteger(document.nextRawSourcePosition) || document.nextRawSourcePosition < 1) {
    document.nextRawSourcePosition = 1;
  }
  const position = document.nextRawSourcePosition++;
  const source: RawSourceRegistration = {
    sourceId: observation.id,
    sourcePosition: position,
    replayRoot: observation.role === "user" && observation.kind === "message",
    rawUnitIds,
    sourceHash,
    origin: {
      sessionId: observation.context.sessionId,
      turnId: observation.context.turnId,
      application: observation.context.application,
      narrativeSpaceId: spaceId,
      protocolId,
      protocolVersion,
      ...(observation.context.taskId === undefined ? {} : { taskId: observation.context.taskId }),
      role: observation.role,
      kind: observation.kind,
      timestamp: observation.timestamp,
    },
    transcriptRefs: [{ messageId: observation.id, role: observation.role, sourceIds: rawUnitIds }],
    integrations: [{ spaceId, status: "pending", updatedAt: observation.timestamp }],
  };
  document.rawSources.push(source);
  return source;
}

export function ensureRawSourceIntegration(
  source: RawSourceRegistration,
  spaceId: string,
  now = Date.now(),
): RawSourceIntegration {
  const existing = source.integrations.find((integration) => integration.spaceId === spaceId);
  if (existing !== undefined) return existing;
  const integration: RawSourceIntegration = { spaceId, status: "pending", updatedAt: now };
  source.integrations.push(integration);
  return integration;
}

export function updateRawSourceIntegration(
  document: MemoryDocument,
  sourceId: string,
  spaceId: string,
  update: Pick<RawSourceIntegration, "status"> & Partial<Pick<RawSourceIntegration, "attemptId" | "attemptTurnId" | "resultRef" | "runnerLeaseId">>,
  now = Date.now(),
): RawSourceIntegration {
  const source = document.rawSources.find((entry) => entry.sourceId === sourceId);
  if (source === undefined) throw new InvalidMemoryOperationError(`Raw source '${sourceId}' was not registered`);
  const integration = ensureRawSourceIntegration(source, spaceId, now);
  integration.status = update.status;
  integration.updatedAt = now;
  if (update.attemptId !== undefined) integration.attemptId = update.attemptId;
  if (update.attemptTurnId !== undefined) integration.attemptTurnId = update.attemptTurnId;
  if (update.resultRef !== undefined) integration.resultRef = update.resultRef;
  if (update.status === "processing" && update.runnerLeaseId !== undefined) integration.runnerLeaseId = update.runnerLeaseId;
  else if (update.status !== "processing") delete integration.runnerLeaseId;
  if (["processing", "integrated", "partial", "failed_safe", "blocked", "unknown"].includes(update.status)) {
    updateRawAttempt(integration, update.status as RawSourceAttemptStatus, now, update.resultRef, undefined, update.runnerLeaseId);
  }
  return integration;
}

function updateRawAttempt(
  integration: RawSourceIntegration,
  status: RawSourceAttemptStatus,
  now: number,
  resultRef?: string,
  reason?: string,
  runnerLeaseId?: string,
): void {
  if (integration.attemptId === undefined || integration.attemptTurnId === undefined) return;
  const attempts = integration.attempts ??= [];
  const current = attempts.find((attempt) => attempt.attemptId === integration.attemptId);
  const next: RawSourceAttempt = current === undefined
    ? { attemptId: integration.attemptId, attemptTurnId: integration.attemptTurnId, status, startedAt: now, updatedAt: now,
      ...(resultRef === undefined ? {} : { resultRef }), ...(reason === undefined ? {} : { reason }) }
    : { ...current, status, updatedAt: now,
      ...(resultRef === undefined ? {} : { resultRef }), ...(reason === undefined ? {} : { reason }) };
  if (runnerLeaseId !== undefined) next.runnerLeaseId = runnerLeaseId;
  else if (status !== "processing") delete next.runnerLeaseId;
  if (current === undefined) attempts.push(next);
  else attempts[attempts.indexOf(current)] = next;
}

/** Starts a durable Raw replay attempt. The caller must already hold the selection lock. */
export function beginRawSourceAttempt(
  integration: RawSourceIntegration,
  attemptId: string,
  attemptTurnId: string,
  now = Date.now(),
): RawSourceIntegration {
  if (integration.status !== "pending") {
    throw new InvalidMemoryOperationError(`Raw source integration is not pending: ${integration.status}`);
  }
  integration.status = "processing";
  integration.attemptId = attemptId;
  integration.attemptTurnId = attemptTurnId;
  integration.updatedAt = now;
  updateRawAttempt(integration, "processing", now);
  return integration;
}

export type RawSourceSelection =
  | { status: "no_work"; reason: "no_replay_root" | "legacy_unordered" }
  | { status: "blocked"; source: RawSourceRegistration; integration: RawSourceIntegration; reason: string }
  | { status: "ready"; source: RawSourceRegistration; integration: RawSourceIntegration };

/** Produces a bounded, read-only report for the earliest replay root in one space. */
export function inspectRawSourceRecovery(
  document: MemoryDocument,
  spaceId: string,
  capabilities: { atomicEntityPublication: boolean; entityUpdatesSerialized: boolean; writerScope: "single_instance" | "unknown"; processLeaseRecovery?: boolean } | undefined,
  requestedSourceId?: string,
  requestedAttemptId?: string,
  leaseStatus?: import("../storage/MemoryStore.js").MemoryStoreEntityLeaseStatus,
): RawSourceRecoveryReport {
  const base = { entityId: document.entityId, spaceId };
  let selection = selectNextRawSource(document, spaceId);
  if (requestedSourceId !== undefined) {
    const requestedSource = document.rawSources.find((entry) => entry.sourceId === requestedSourceId);
    const requestedIntegration = requestedSource?.integrations.find((entry) => entry.spaceId === spaceId);
    if (requestedSource !== undefined && requestedIntegration?.status === "integrated") {
      // A targeted readback may return an earlier committed receipt after the
      // discovery head has advanced. It never grants authority to claim work.
      selection = { status: "ready", source: requestedSource, integration: requestedIntegration };
    } else if (selection.status === "no_work" || selection.source.sourceId !== requestedSourceId) {
      return { ...base, classification: "unknown", reasonCode: "attempt_not_current_head", blocksFollowingSources: true,
        ...(selection.status === "no_work" ? {} : { sourceId: selection.source.sourceId,
          ...(selection.source.sourcePosition === undefined ? {} : { sourcePosition: selection.source.sourcePosition }),
          integrationStatus: selection.integration.status,
          ...(selection.integration.attemptId === undefined ? {} : { attemptId: selection.integration.attemptId }),
          ...(selection.integration.attemptTurnId === undefined ? {} : { attemptTurnId: selection.integration.attemptTurnId }),
          ...(selection.integration.resultRef === undefined ? {} : { resultRef: selection.integration.resultRef }) }) };
    }
  }
  if (selection.status === "no_work") {
    const classification = selection.reason === "legacy_unordered" ? "legacy_unordered" : "no_work";
    return { ...base, classification, reasonCode: selection.reason, blocksFollowingSources: classification === "legacy_unordered" };
  }
  const source = selection.source;
  const integration = source.integrations.find((entry) => entry.spaceId === spaceId);
  const report = (classification: RawSourceRecoveryReport["classification"], reasonCode: RawSourceRecoveryReasonCode): RawSourceRecoveryReport => ({
    ...base, classification, reasonCode, blocksFollowingSources: classification !== "integrated" && classification !== "no_work",
    sourceId: source.sourceId, ...(source.sourcePosition === undefined ? {} : { sourcePosition: source.sourcePosition }),
    ...(integration === undefined ? {} : { integrationStatus: integration.status }),
    ...(integration?.attemptId === undefined ? {} : { attemptId: integration.attemptId }),
    ...(integration?.attemptTurnId === undefined ? {} : { attemptTurnId: integration.attemptTurnId }),
    ...(integration?.runnerLeaseId === undefined ? {} : { runnerLeaseId: integration.runnerLeaseId }),
    ...(integration?.resultRef === undefined ? {} : { resultRef: integration.resultRef }),
  });
  if (requestedAttemptId !== undefined && integration?.attemptId !== requestedAttemptId) {
    return report("unknown", "attempt_not_current_head");
  }
  if (source.sourcePosition === undefined || !source.replayRoot) return report("legacy_unordered", "source_not_orderable");
  if (integration === undefined) return report("blocked", "integration_missing");
  if (selection.status === "blocked" && integration.status === "pending") return report("blocked", "host_completion_unproven");
  const space = document.narrativeSpaces.find((entry) => entry.id === spaceId);
  if (space === undefined) return report("unknown", "space_missing");
  if (source.origin.narrativeSpaceId !== spaceId || source.origin.protocolId !== space.protocolId ||
      source.origin.protocolVersion !== space.protocolVersion) return report("blocked", "source_protocol_mismatch");
  const units = source.rawUnitIds.map((id) => document.units.find((unit) => unit.id === id));
  if (units.length === 0 || units.some((unit) => unit === undefined)) return report("blocked", "raw_source_incomplete");
  const rawUnits = units as MemoryUnit[];
  const chunkCount = rawUnits[0]?.metadata?.chunkCount;
  if (typeof chunkCount !== "number" || chunkCount !== rawUnits.length ||
      rawUnits.some((unit) => unit.level !== "raw" || unit.status !== "active" || unit.metadata?.chunkCount !== chunkCount ||
        typeof unit.metadata?.chunkIndex !== "number" || unit.metadata.chunkIndex < 0 || unit.metadata.chunkIndex >= chunkCount ||
        !unit.sourceIds.includes(source.sourceId)) ||
      new Set(rawUnits.map((unit) => unit.metadata?.chunkIndex)).size !== chunkCount) {
    return report("blocked", "raw_chunk_metadata_invalid");
  }
  if (rawSourceHash(source, rawUnits, document.entityId) !== source.sourceHash) return report("blocked", "source_hash_mismatch");
  for (const reference of source.transcriptRefs) {
    if (reference.sourceIds.length === 0 || reference.sourceIds.some((unitId) => {
      const unit = document.units.find((entry) => entry.id === unitId);
      return unit === undefined || unit.level !== "raw" || unit.status !== "active" || !unit.sourceIds.includes(reference.messageId);
    })) return report("blocked", "transcript_reference_incomplete");
  }
  const turnRef = integration.resultRef ?? integration.attemptTurnId;
  const session = document.sessions.find((entry) => entry.sessionId === source.origin.sessionId);
  const matchingTurns = turnRef === undefined ? [] : (session?.turns ?? []).filter((turn) =>
    turn.turnId === turnRef && turn.userMessageId === source.sourceId && turn.narrativeSpaceId === spaceId);
  if (integration.attemptId !== undefined) {
    if (integration.attemptTurnId === undefined) return report("unknown", "attempt_identity_incomplete");
    const ownerAttempts = integration.attempts?.filter((attempt) => attempt.attemptId === integration.attemptId) ?? [];
    if (ownerAttempts.length !== 1 || ownerAttempts[0]?.attemptTurnId !== integration.attemptTurnId ||
        ownerAttempts[0]?.status !== integration.status ||
        (integration.status === "processing" && ownerAttempts[0]?.runnerLeaseId !== integration.runnerLeaseId)) {
      return report("unknown", "attempt_ledger_conflict");
    }
  } else if (integration.status === "processing" || integration.attempts?.some((attempt) =>
    attempt.status === "processing" || attempt.status === "integrated" || attempt.status === "partial" || attempt.status === "unknown")) {
    return report("unknown", "attempt_owner_missing");
  }
  if (integration.status === "integrated") {
    // Replay persists its completion turn in the original session under the
    // same userMessageId as the source and can replace the original host turn
    // in the legacy one-turn-per-message projection. The atomic integrated
    // owner + committed attempt turn is therefore the receipt proof here.
    if ((integration.attemptTurnId !== undefined && integration.resultRef !== undefined &&
          integration.attemptTurnId !== integration.resultRef) ||
        matchingTurns.length !== 1 || matchingTurns[0]?.status !== "finished" ||
        matchingTurns[0]?.lifecycle?.outcome !== "completed" || matchingTurns[0]?.lifecycle.commitStatus !== "committed") {
      return report("unknown", "integrated_receipt_unverified");
    }
    return report("integrated", "committed_turn_receipt_verified");
  }
  if (integration.status === "processing") {
    if (integration.attemptId === undefined || integration.attemptTurnId === undefined) return report("unknown", "attempt_identity_incomplete");
    if (integration.resultRef !== undefined && integration.resultRef !== integration.attemptTurnId) {
      return report("unknown", "attempt_ledger_conflict");
    }
    const attempts = integration.attempts?.filter((attempt) => attempt.attemptId === integration.attemptId) ?? [];
    if (attempts.length !== 1 || attempts[0]?.attemptTurnId !== integration.attemptTurnId || attempts[0]?.status !== "processing") {
      return report("unknown", "attempt_ledger_conflict");
    }
    if (matchingTurns.length === 1 && matchingTurns[0]?.purpose === "memory_formation" &&
        matchingTurns[0]?.lifecycle?.outcome === "completed" && matchingTurns[0]?.lifecycle.commitStatus === "committed" &&
        rawUnits.every((unit) => matchingTurns[0]!.sourceIds.includes(unit.id))) {
      return report("integrated", "committed_attempt_turn_receipt_verified");
    }
    if (matchingTurns.length > 0) {
      return report("unknown", "processing_conflicts_with_turn_receipt");
    }
    const ownerLeaseId = attempts[0]?.runnerLeaseId;
    if (capabilities?.processLeaseRecovery && ownerLeaseId !== undefined && leaseStatus?.status === "terminated" && leaseStatus.leaseId === ownerLeaseId) {
      return { ...report("interrupted_safe", "terminated_runner_verified"), sourceHash: source.sourceHash };
    }
    if (!capabilities?.atomicEntityPublication || !capabilities.entityUpdatesSerialized || capabilities.writerScope !== "single_instance") {
      return report("unknown", "store_reconciliation_capability_unavailable");
    }
    if (leaseStatus?.status === "active" && ownerLeaseId === leaseStatus.leaseId) {
      return report("unknown", "runner_process_still_alive");
    }
    // A timeout, missing lease, or unrelated lease cannot prove that the runner stopped.
    if (ownerLeaseId === undefined || leaseStatus?.status === "absent" || leaseStatus?.status === "unknown" ||
        leaseStatus?.status === "terminated") return report("unknown", "runner_lease_evidence_missing");
    return report("unknown", "attempt_liveness_unproven");
  }
  if (integration.status === "pending") {
    if (!hasDurableHostCompletionEvidence(document, source, spaceId)) {
      return report("blocked", "host_completion_unproven");
    }
    if ((integration.attempts?.length ?? 0) > 0) return report("unknown", "pending_attempt_history_unresolved");
    return report("ready", "source_eligibility_verified");
  }
  if (integration.status === "failed_safe") return report("failed_safe", "failed_safe_requires_readback");
  if (integration.status === "partial") return report("partial", "partial_result_requires_resolution");
  if (integration.status === "blocked") return report("blocked", "integration_blocked");
  if (integration.status === "unknown") return report("unknown", "explicit_readback_required");
  return report("legacy_unordered", "source_not_orderable");
}

/** Read-only startup/timeout scan. It never changes a stop point or grants a new owner. */
export function listRawSourceRecoveryCandidates(
  document: MemoryDocument,
  spaceId: string,
  now: number,
  staleAfterMs: number,
): Array<{ sourceId: string; spaceId: string; status: RawSourceIntegrationStatus; attemptId: string; updatedAt: number; reason: string }> {
  if (!Number.isFinite(staleAfterMs) || staleAfterMs < 0) {
    throw new InvalidMemoryOperationError("staleAfterMs must be a non-negative finite number");
  }
  return document.rawSources.flatMap((source) => {
    const integration = source.integrations.find((entry) => entry.spaceId === spaceId);
    if (integration?.attemptId === undefined) return [];
    const staleProcessing = integration.status === "processing" && now - integration.updatedAt >= staleAfterMs;
    const unknown = integration.status === "unknown";
    if (!staleProcessing && !unknown) return [];
    return [{ sourceId: source.sourceId, spaceId, status: integration.status, attemptId: integration.attemptId,
      updatedAt: integration.updatedAt, reason: unknown ? "explicit_readback_required" : "processing_attempt_is_stale" }];
  });
}

/** Selects exactly one source; it never sorts by timestamps or unit order. */
export function selectNextRawSource(document: MemoryDocument, spaceId: string): RawSourceSelection {
  if (document.rawSources.some((source) => source.sourcePosition === undefined &&
      source.integrations.some((integration) => integration.spaceId === spaceId && integration.status === "legacy_unordered"))) {
    return { status: "no_work", reason: "legacy_unordered" };
  }
  const candidates = document.rawSources
    .filter((source) => source.replayRoot)
    .sort((left, right) => (left.sourcePosition ?? Number.MAX_SAFE_INTEGER) - (right.sourcePosition ?? Number.MAX_SAFE_INTEGER));
  const legacy = candidates.find((source) => source.sourcePosition === undefined);
  if (legacy !== undefined) return { status: "no_work", reason: "legacy_unordered" };
  for (const source of candidates) {
    const integration = source.integrations.find((entry) => entry.spaceId === spaceId);
    if (integration === undefined) {
      return { status: "blocked", source, integration: { spaceId, status: "blocked", updatedAt: 0 }, reason: "source is not registered for target space" };
    }
    if (integration.status === "pending") {
      const pending = integration;
      if (hasDurableHostCompletionEvidence(document, source, spaceId)) return { status: "ready", source, integration: pending };
      return { status: "blocked", source, integration: pending, reason: "source has no durable host-completion evidence" };
    }
    if (["processing", "partial", "failed_safe", "blocked", "unknown"].includes(integration.status)) {
      return { status: "blocked", source, integration, reason: `source is ${integration.status}` };
    }
    if (integration.status === "integrated") continue;
  }
  return { status: "no_work", reason: "no_replay_root" };
}

/**
 * Host completion is an authenticated persisted fact, not a marker supplied
 * by a caller.  The reference must resolve to the original user turn in the
 * original session and target space, and that turn must have crossed the host
 * completion boundary.  A failed/unknown commit is deliberately excluded;
 * those sources remain stop points for a later recovery policy.
 */
export function hasDurableHostCompletionEvidence(
  document: MemoryDocument,
  source: RawSourceRegistration,
  spaceId: string,
): boolean {
  if (source.hostEvidenceRef === undefined) return false;
  const session = document.sessions.find((entry) => entry.sessionId === source.origin.sessionId);
  const turn = session?.turns.find((entry) => entry.turnId === source.hostEvidenceRef);
  return turn?.userMessageId === source.sourceId && turn.narrativeSpaceId === spaceId &&
    turn.status === "finished" && turn.lifecycle?.outcome === "completed" &&
    (turn.lifecycle.commitStatus === "committed" || turn.lifecycle.commitStatus === "prepared");
}

export function activeUnits(
  document: MemoryDocument,
  selector: MemorySelector = {},
  now = Date.now(),
): MemoryUnit[] {
  return document.units.filter(
    (unit) => unit.status === "active" && !isExpired(unit, now) && unitRuleDependenciesValid(document, unit, now) && matchesSelector(unit, selector),
  );
}

export function unitRuleDependenciesValid(document: MemoryDocument, unit: MemoryUnit, now: number): boolean {
  return (unit.eventDependencies ?? []).every((ref) => {
    const space = document.narrativeSpaces.find((entry) => entry.id === ref.spaceId && entry.status === "active");
    const event = space?.state.events.find((entry) => entry.id === ref.eventId);
    const task = space?.state.tasks.find((entry) => entry.id === event?.taskId);
    return space !== undefined && task?.application === unit.application &&
      (unit.scope === "task" && unit.scopeId === task.id || unit.scope === "session" && unit.taskId === task.id) &&
      (task.visibility !== "session" || task.ownerSessionId === unit.sessionId) &&
      eventDependenciesValid(space.state, [ref], (entry) => eventSourcesAvailable(document, entry, now));
  }) && (unit.ruleDependencies ?? []).every((ref) => {
    const space = document.narrativeSpaces.find((entry) => entry.id === ref.spaceId && entry.status === "active");
    const item = space?.state.items.find((entry) => entry.id === ref.itemId);
    const task = item?.scope === "task" ? space?.state.tasks.find((entry) => entry.id === item.scopeId) : undefined;
    if (task !== undefined && task.application !== unit.application) return false;
    return narrativeBaselineMatches(item, ref) && item !== undefined &&
      isNarrativeItemEffective(item, { application: unit.application, taskId: unit.taskId ??
        (unit.scope === "task" ? unit.scopeId : undefined), now } as TurnContext, space?.state.tasks, space?.mode === "profile");
  });
}

export function findDependents(
  document: MemoryDocument,
  sourceIds: readonly string[],
): MemoryUnit[] {
  const pending = new Set(sourceIds);
  const found = new Map<string, MemoryUnit>();
  let changed = true;
  while (changed) {
    changed = false;
    for (const unit of document.units) {
      if (unit.status !== "active" || found.has(unit.id)) continue;
      if (unit.sourceIds.some((sourceId) => pending.has(sourceId))) {
        found.set(unit.id, unit);
        pending.add(unit.id);
        changed = true;
      }
    }
  }
  return [...found.values()];
}

export function invalidateDependents(
  document: MemoryDocument,
  sourceIds: readonly string[],
  now = Date.now(),
): string[] {
  const dependents = findDependents(document, sourceIds);
  for (const unit of dependents) {
    unit.status = "stale";
    unit.updatedAt = now;
  }
  return dependents.map((unit) => unit.id);
}

export function deleteUnits(
  document: MemoryDocument,
  selector: MemorySelector,
  now = Date.now(),
): ForgetResult {
  requireRestrictiveSelector(selector);
  const selected = document.units.filter(
    (unit) => unit.status !== "deleted" && matchesSelector(unit, selector),
  );
  const selectedIds = selected.map((unit) => unit.id);
  for (const unit of selected) {
    unit.status = "deleted";
    unit.updatedAt = now;
  }

  const staleUnitIds = invalidateDependents(document, selectedIds, now).filter(
    (unitId) => !selectedIds.includes(unitId),
  );
  const staleNarrativeIds = getNarrativeStates(document).flatMap(({ state }) =>
    invalidateNarrativeBySources(state, [...selectedIds, ...staleUnitIds], now)
  );
  return { deletedUnitIds: selectedIds, staleUnitIds, staleNarrativeIds };
}

export function replaceUnitContent(
  document: MemoryDocument,
  unitId: string,
  content: string,
  options: ReplaceUnitOptions,
): CorrectResult {
  if (content.trim().length === 0) {
    throw new InvalidMemoryOperationError("Replacement content cannot be empty");
  }
  const previous = document.units.find((unit) => unit.id === unitId);
  if (previous === undefined || previous.status !== "active") {
    throw new MemoryNotFoundError(`Active memory unit '${unitId}' was not found`);
  }
  const replacementId = options.id ?? `mu_${hashContent(`${unitId}\0${content}\0${options.now}`).slice(0, 24)}`;
  if (document.units.some((unit) => unit.id === replacementId)) {
    throw new InvalidMemoryOperationError(`Replacement unit ID '${replacementId}' already exists`);
  }

  previous.status = "stale";
  previous.updatedAt = options.now;
  const staleUnitIds = invalidateDependents(document, [previous.id], options.now).filter(
    (id) => id !== previous.id,
  );
  const staleNarrativeIds = getNarrativeStates(document).flatMap(({ state }) =>
    invalidateNarrativeBySources(state, [previous.id, ...staleUnitIds], options.now)
  );
  const replacement: MemoryUnit = {
    ...previous,
    id: replacementId,
    application: options.context?.application ?? previous.application,
    sessionId: options.context?.sessionId ?? previous.sessionId,
    turnId: options.context?.turnId ?? previous.turnId,
    taskId: options.context?.taskId,
    content,
    tokenCount: (options.estimateTokens ?? estimateTokens)(content),
    contentHash: hashContent(content),
    sourceIds: options.sourceIds === undefined ? [...previous.sourceIds] : [...options.sourceIds],
    status: "active",
    createdAt: options.now,
    updatedAt: options.now,
    supersedes: previous.id,
    metadata: previous.metadata === undefined ? undefined : { ...previous.metadata },
  };
  document.units.push(replacement);
  return {
    previousUnitId: previous.id,
    replacementUnit: replacement,
    staleUnitIds,
    staleNarrativeIds,
  };
}

export function getOrCreateSession(document: MemoryDocument, sessionId: string): SessionState {
  const existing = document.sessions.find((session) => session.sessionId === sessionId);
  if (existing !== undefined) return existing;
  const session: SessionState = {
    sessionId,
    narrativeSpaceId: document.defaultNarrativeSpaceId,
    focus: { currentRole: "mainline" },
    turns: [],
  };
  document.sessions.push(session);
  return session;
}

export function findTurnRecord(
  session: SessionState,
  userMessageId: string,
  narrativeSpaceId?: string,
): TurnRecord | undefined {
  return session.turns.find((turn) =>
    turn.userMessageId === userMessageId &&
    (narrativeSpaceId === undefined ||
      (turn.narrativeSpaceId ?? "plain") === narrativeSpaceId)
  );
}

export function saveTurnRecord(session: SessionState, turn: TurnRecord): void {
  const index = session.turns.findIndex(
    (existing) =>
      (existing.narrativeSpaceId ?? "plain") === (turn.narrativeSpaceId ?? "plain") &&
      (existing.turnId === turn.turnId || existing.userMessageId === turn.userMessageId),
  );
  if (index === -1) session.turns.push(turn);
  else session.turns[index] = turn;
}

export function applyCompaction(
  document: MemoryDocument,
  sourceIds: readonly string[],
  derivedUnits: readonly MemoryUnit[],
  now = Date.now(),
): void {
  const sourceSet = new Set(sourceIds);
  for (const unit of document.units) {
    if (unit.status === "active" && sourceSet.has(unit.id)) {
      unit.status = "stale";
      unit.updatedAt = now;
    }
  }
  appendUnits(document, derivedUnits);
}

export function isExpired(unit: MemoryUnit, now: number): boolean {
  return unit.expiresAt !== undefined && unit.expiresAt <= now;
}

function deterministicUnitId(observationId: string, chunkIndex: number): string {
  return `mu_${hashContent(`${observationId}\0${chunkIndex}`).slice(0, 24)}`;
}

function chunkMetadata(
  observation: Observation,
  chunkIndex: number,
  chunkCount: number,
): Record<string, unknown> {
  const source = observation.metadata ?? {};
  const provenance: Record<string, unknown> = {};
  for (const key of [
    "host",
    "hostMessageId",
    "agent",
    "callId",
    "tool",
    "providerId",
    "modelId",
  ]) {
    const value = source[key];
    if (value !== undefined) provenance[key] = value;
  }
  return {
    ...provenance,
    ...(chunkIndex === 0 ? source : {}),
    observationRole: observation.role,
    observationKind: observation.kind,
    chunkIndex,
    chunkCount,
  };
}

function splitText(text: string, maxTokens: number, estimator: TokenEstimator): string[] {
  if (estimator(text) <= maxTokens) return [text];
  const codePoints = Array.from(text);
  const chunks: string[] = [];
  let offset = 0;
  while (offset < codePoints.length) {
    let low = offset + 1;
    let high = codePoints.length;
    let best = offset;
    while (low <= high) {
      const middle = Math.floor((low + high) / 2);
      const candidate = codePoints.slice(offset, middle).join("");
      if (estimator(candidate) <= maxTokens) {
        best = middle;
        low = middle + 1;
      } else {
        high = middle - 1;
      }
    }
    if (best === offset) {
      throw new InvalidMemoryOperationError("Token estimator cannot fit a single character in maxTokens");
    }
    const boundary = chooseNaturalBoundary(codePoints, offset, best);
    chunks.push(codePoints.slice(offset, boundary).join(""));
    offset = boundary;
  }
  return chunks;
}

function chooseNaturalBoundary(codePoints: readonly string[], start: number, maximum: number): number {
  if (maximum === codePoints.length) return maximum;
  const minimum = start + Math.floor((maximum - start) * 0.6);
  for (let index = maximum; index > minimum; index -= 1) {
    const previous = codePoints[index - 1];
    if (previous !== undefined && /[\s。！？；.!?;]/u.test(previous)) return index;
  }
  return maximum;
}

function matchesSelector(unit: MemoryUnit, selector: MemorySelector): boolean {
  if (selector.ids !== undefined && !selector.ids.includes(unit.id)) return false;
  if (
    selector.sourceIds !== undefined &&
    !unit.sourceIds.some((sourceId) => selector.sourceIds?.includes(sourceId) === true)
  ) return false;
  if (selector.application !== undefined && unit.application !== selector.application) return false;
  if (selector.sessionId !== undefined && unit.sessionId !== selector.sessionId) return false;
  if (selector.turnId !== undefined && unit.turnId !== selector.turnId) return false;
  if (selector.taskId !== undefined && unit.taskId !== selector.taskId) return false;
  if (selector.levels !== undefined && !selector.levels.includes(unit.level)) return false;
  if (selector.facets !== undefined && (unit.facet === undefined || !selector.facets.includes(unit.facet))) return false;
  return true;
}

function requireRestrictiveSelector(selector: MemorySelector): void {
  const hasRestriction = Object.values(selector).some((value) =>
    Array.isArray(value) ? value.length > 0 : value !== undefined,
  );
  if (!hasRestriction) {
    throw new InvalidMemoryOperationError("Refusing to delete memory without a selector");
  }
}
