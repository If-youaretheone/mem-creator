import { randomUUID } from "node:crypto";
import { findTurnRecord, getOrCreateSession, hashContent, listRawSourceRecoveryCandidates, saveTurnRecord, updateRawSourceIntegration } from "../core/memory-tape.js";
import { InvalidMemoryOperationError, TurnCancelledError, preparationError, type TurnPreparationPhase } from "../core/errors.js";
import { getLatestCheckpoint } from "../core/narrative.js";
import { eventSourcesAvailable } from "../core/decision-events.js";
import { sameNarrativeMeaning } from "../core/narrative-formation.js";
import { assertLifecycleCommit } from "../protocol/narrative-lifecycle.js";
import { clearPendingTurnEffects, settleClarificationClaim, preservesClarificationTransfer, readTurnLifecycle, terminatedLifecycle } from "../core/turn-lifecycle.js";
import { isNarrativeItemEffective, narrativeItemEffectiveState, narrativeMutationBaseline, narrativeBaselineMatches } from "../core/narrative-roles.js";
import { initialTaskEpochId, structuralTaskId } from "../core/task-identity.js";
import {
  cloneMemoryReadState,
  createInvocationMemoryRead,
  finalizeMemoryReadState,
  updateInvocationMemoryReadDisclosure,
} from "../core/memory-read.js";
import {
  bindNarrativePatches,
  getNarrativeSpace,
  getNarrativeState,
  projectNarrativeSpace,
  resolveNarrativeSpaceId,
} from "../core/narrative-spaces.js";
import {
  createSpaceNarrativeRef,
  expirePendingProbeRecords,
  materializePendingProbeProposal,
  visiblePendingProbeRecords,
} from "../core/narrative-assessments.js";
import type { MemoryEngine, RawSourceReplayContext, RawSourceReplayExecution, RawSourceReplayResult } from "../core/MemoryEngine.js";
import type {
  MemoryCommand,
  MemoryDocument,
  InvocationMemoryRead,
  NarrativeItemReadSelection,
  MemoryReadState,
  MemoryPatch,
  MemoryUnit,
  MemoryView,
  Observation,
  PromptFrame,
  Probe,
  RuntimeAuditRecord,
  SegmentRecord,
  ConsolidationResult,
  TaskState,
  TaskRelationRecord,
  TaskRelationReadResult,
  TurnContext,
  TurnRecord,
  TurnLifecycle,
  MemoryOperationResult,
  MemoryOperationOutcome,
  CandidateDecisionReceipt,
} from "../core/types.js";
import type { TokenTracker } from "../TokenTracker.js";
import type {
  MemoryProtocol,
  HostClarificationRequest,
  HostClarificationResolution,
  ProtocolCurrentSignalInput,
  ProtocolDecision,
  ProtocolDiagnostics,
  GroundedComparisonResult,
} from "../protocol/MemoryProtocol.js";
import { validateHostClarificationResolution } from "../protocol/host-clarification.js";
import type { PendingOperationsTarget } from "../protocol/composed-operations.js";
import { materializeProtocolObservationEvent } from "../protocol/semantic-decision.js";
import { buildCandidateDecisionCatalog } from "../protocol/candidate-decision.js";
import type {
  InvocationInput,
  MemoryReviewView,
  PreparedTurn,
  PromptProjection,
  TurnInput,
  TurnOutput,
  TurnResult,
  ClarificationOrigin,
  TransferredCommitQualification,
  TransferredCommitReconciliation,
} from "./types.js";
import { PromptComposer } from "./PromptComposer.js";
import { pendingCandidateEffect, validateCandidateEffect } from "./candidate-effects.js";
import { captureProtocolPreconditions, validateProtocolPreconditions, validateProtocolEffectOwners, resolveProtocolWriteConflicts, formationEffects, normalizeFormationEffects, protocolEffectKey, type ProtocolPrecondition } from "./protocol-effects.js";
import { effectHistoryBaseline, committedEffectHistory } from "./effect-history.js";
import { formationRequestTarget, indexedOperationStatus, indexOperationEffects, memoryCommandKey, requestFulfillment, resolveOperationEligibility, settleOperationResult, validateOperationIndex } from "../protocol/operation-outcomes.js";
import { applyRoutingEffects, captureRoutingEffects, indexRoutingOperationEffects, type PendingRoutingEffects } from "./routing-effects.js";
import {
  assertEventRecoveryCompatibility, decodeRecovery, encodeRecovery, finishRecovery, inputFingerprint,
  normalizeOperationTrace, traceFromDecision, traceStageForPreparationPhase,
  preparationRecord, storeDecision, storeRead, validateClarificationAnswer, assertTransferIdentity,
  type FinishRecovery, type StoredDecision, type StoredRead,
} from "./turn-recovery.js";
import {
  collectVisibleFrameIds,
  collectVisibleHostTurns,
  getContextTasks,
  resolveVisibilityDirective,
} from "./visibility.js";
import { validateTurnFinishRecovery } from "../storage/schema.js";
import { closedSegmentLiveViolation, closedSegmentSourceViolation, closedSegmentTargetViolation, sameStoredValue } from "./closed-segment-effects.js";
import {
  createOperationContinuation,
  decodeOperationContinuation,
  mergeOperationContinuation,
  restoreOperationContinuation,
  type OperationContinuation,
} from "./operation-continuation.js";
import { parseAuthenticatedClarificationOriginTarget, parseTypedClarificationTarget } from "./question-targets.js";
import { finalizePendingOperations } from "../protocol/composed-operations.js";
import { assertRegisteredQuestionTarget } from "./question-targets.js";

// Reject inside the entity's update queue to skip publication atomically. A
// snapshot check alone races, and returning from mutate still saves the file.
const unchangedTurnState = Symbol("unchanged turn state");
function ignoreUnchangedTurnState(error: unknown): undefined {
  if (error !== unchangedTurnState) throw error;
}

export interface PromptFlowControllerOptions {
  engine: MemoryEngine;
  protocol: MemoryProtocol;
  composer: PromptComposer;
  processedEventLimit?: number;
  tokenTracker?: TokenTracker;
  now?: () => number;
  onConsolidation?: (context: TurnContext, segmentId: string, result: ConsolidationResult) => Promise<void>;
}

export class PromptFlowController {
  private readonly engine: MemoryEngine;
  private readonly protocol: MemoryProtocol;
  private readonly composer: PromptComposer;
  private readonly processedEventLimit: number;
  private readonly tokenTracker: TokenTracker | undefined;
  private readonly now: () => number;
  private readonly preparedTurns = new Map<string, Promise<PreparedTurn>>();
  private readonly preparationInputs = new Map<string, string>();
  private readonly currentTurns = new Map<string, PreparedTurn>();
  private readonly supersededPreparations = new WeakSet<PreparedTurn>();
  private readonly refreshingTurns = new WeakMap<PreparedTurn, Promise<PreparedTurn>>();
  private readonly executions = new Map<string, { input: TurnInput; controller: AbortController }>();
  private readonly finishingTurns = new Map<string, Promise<TurnResult>>();
  private readonly pendingCommits = new Map<string, Promise<void>>();
  private readonly pendingConsolidations = new Map<string, Promise<void>>();
  private readonly transferredCommitCandidates = new WeakMap<PreparedTurn, TransferredCommitQualification>();
  /** The reference is intentionally ephemeral: durable fields never create a new host authorization. */
  private readonly transferredCommitQualifications = new WeakMap<PreparedTurn, TransferredCommitQualification>();
  private readonly onConsolidation: PromptFlowControllerOptions["onConsolidation"];

  constructor(options: PromptFlowControllerOptions) {
    this.engine = options.engine;
    this.protocol = options.protocol;
    this.composer = options.composer;
    this.processedEventLimit = options.processedEventLimit ?? 1_000;
    this.tokenTracker = options.tokenTracker;
    this.now = options.now ?? Date.now;
    this.onConsolidation = options.onConsolidation;
  }

  prepareTurn(input: TurnInput): Promise<PreparedTurn> {
    const key = turnKey(
      input.context.sessionId,
      input.userObservation.id,
      input.context.narrativeSpaceId,
    );
    const existing = this.preparedTurns.get(key);
    const fingerprint = inputFingerprint(input, input.context.narrativeSpaceId ?? "");
    if (existing !== undefined) {
      if (this.preparationInputs.get(key) !== fingerprint) {
        return Promise.reject(preparationError(new InvalidMemoryOperationError("Turn identity reused for different input"), {
          phase: "save_observation", sessionId: input.context.sessionId,
          turnId: input.context.turnId, userObservationId: input.userObservation.id,
        }));
      }
      return existing;
    }
    this.invalidateSession(input.context.sessionId, true,
      { outcome: "superseded", cause: "new_turn", supersededBy: input.context.turnId,
        ...(input.userObservation.metadata?.clarificationOrigin === undefined ? {} :
          { clarificationAnswerId: input.userObservation.id }) });
    const externalSignal = input.signal;
    const controller = new AbortController();
    input = { ...input, signal: controller.signal };
    const execution = { input, controller };
    this.executions.set(input.context.sessionId, execution);
    const abort = () => {
      void this.abortInput(input, externalSignal?.reason).catch(() => undefined);
    };
    if (externalSignal?.aborted) abort();
    else externalSignal?.addEventListener("abort", abort, { once: true });
    controller.signal.addEventListener("abort", () => externalSignal?.removeEventListener("abort", abort), { once: true });
    const progress: { phase: TurnPreparationPhase; spaceId?: string; contextTaskId?: string } = { phase: "open" };
    const pending = this.prepareTurnInternal(input, progress).then((prepared) => {
      this.assertExecution(input);
      prepared.signal = controller.signal;
      if (this.executions.get(input.context.sessionId) === execution) {
        this.currentTurns.set(input.context.sessionId, prepared);
      }
      return prepared;
    }).catch(async (error: unknown) => {
      if (this.executions.get(input.context.sessionId) === execution) {
        this.invalidateSession(input.context.sessionId, false);
      }
      const failure = preparationError(error, {
        phase: progress.phase,
        sessionId: input.context.sessionId,
        turnId: input.context.turnId,
        userObservationId: input.userObservation.id,
        ...((progress.spaceId ?? input.context.narrativeSpaceId) === undefined ? {} :
          { spaceId: progress.spaceId ?? input.context.narrativeSpaceId }),
      });
      await this.persistPreparationFailureTrace(input, progress.phase, failure);
      await this.appendAuditRecords(input.context.entityId, [{
        id: `prepare_failure_${hashContent(`${key}\0${this.now()}\0${progress.phase}`).slice(0, 24)}`,
        kind: "error", status: "failed", timestamp: this.now(),
        sessionId: input.context.sessionId, turnId: input.context.turnId,
        ...(progress.spaceId === undefined ? {} : { narrativeSpaceId: progress.spaceId }),
        errorType: failure.diagnostic.errorType,
        metadata: { operation: "prepare_turn", application: input.context.application, ...failure.diagnostic,
          ...(progress.contextTaskId === undefined ? {} : { contextTaskId: progress.contextTaskId }) },
      }]);
      throw failure;
    });
    this.preparedTurns.set(key, pending);
    this.preparationInputs.set(key, fingerprint);
    return pending;
  }

  /** Reconsider one uncommitted user turn using newly available host evidence.
   * The original observation, authority, owner and routing baseline are retained.
   * This replaces a pending plan; it never edits host history or commits effects. */
  refreshTurn(prepared: PreparedTurn, transcript: TurnInput["transcript"]): Promise<PreparedTurn> {
    const refreshing = this.refreshingTurns.get(prepared);
    if (refreshing !== undefined) return refreshing;
    const pending = this.refreshTurnInternal(prepared, transcript).finally(() => {
      this.refreshingTurns.delete(prepared);
    });
    this.refreshingTurns.set(prepared, pending);
    return pending;
  }

  private async refreshTurnInternal(prepared: PreparedTurn, transcript: TurnInput["transcript"]): Promise<PreparedTurn> {
    this.assertExecution(prepared);
    const sessionId = prepared.context.sessionId;
    const execution = this.executions.get(sessionId)!;
    const original = execution.input;
    const key = turnKey(sessionId, original.userObservation.id, original.context.narrativeSpaceId);
    if (this.currentTurns.get(sessionId) !== prepared || this.finishingTurns.has(key)) {
      throw new TurnCancelledError("Only the current uncommitted preparation can be refreshed");
    }
    const input: TurnInput = { ...original, transcript: structuredClone(transcript) };
    if (inputFingerprint(input, original.context.narrativeSpaceId ?? "") === this.preparationInputs.get(key)) return prepared;
    if (!hasNewTurnEvidence(original, transcript)) return prepared;
    const progress: { phase: TurnPreparationPhase; spaceId?: string; contextTaskId?: string } = { phase: "save_observation" };
    let replaced = false;
    try {
      const eligible = await this.updateTurn(original, (document) => {
        const recovery = preparationRecord(document, original);
        // A registered/answered clarification has an authenticated input hash.
        // It must finish via its own continuation, never through implicit refresh.
        if (original.userObservation.metadata?.clarificationOrigin !== undefined ||
            recovery.clarification !== undefined || recovery.continuation !== undefined ||
            recovery.immediateApplied === true || recovery.hostCompletedAt !== undefined) return false;
        const session = getOrCreateSession(document, sessionId);
        const index = session.preparations!.indexOf(recovery);
        session.preparations![index] = {
          userMessageId: recovery.userMessageId, turnId: recovery.turnId,
          spaceId: recovery.spaceId, protocolId: recovery.protocolId, protocolVersion: recovery.protocolVersion,
          inputHash: inputFingerprint(input, recovery.spaceId), sourceIds: [...recovery.sourceIds],
          ...(recovery.initialTaskId === undefined ? {} : { initialTaskId: recovery.initialTaskId }),
        };
        // Only the pending preparation payload is replaced. Raw sources and
        // committed task/role/event state remain intact.
        session.turns = session.turns.filter((turn) =>
          turn.userMessageId !== recovery.userMessageId || turn.narrativeSpaceId !== recovery.spaceId);
        return true;
      });
      if (!eligible) return prepared;
      replaced = true;
      this.assertExecution(original);
      this.supersededPreparations.add(prepared);
      this.currentTurns.delete(sessionId);
      execution.input = input;
      this.preparationInputs.set(key, inputFingerprint(input, original.context.narrativeSpaceId ?? ""));
      const next = await this.prepareTurnInternal(input, progress);
      this.assertExecution(input);
      next.signal = execution.controller.signal;
      this.currentTurns.set(sessionId, next);
      this.preparedTurns.set(key, Promise.resolve(next));
      return next;
    } catch (error) {
      if (!replaced) throw error;
      const failure = preparationError(error, {
        phase: progress.phase, sessionId, turnId: input.context.turnId,
        userObservationId: input.userObservation.id,
        ...(progress.spaceId === undefined ? {} : { spaceId: progress.spaceId }),
      });
      if (this.executions.get(sessionId) === execution) this.invalidateSession(sessionId, false);
      await this.persistPreparationFailureTrace(input, progress.phase, failure);
      throw failure;
    }
  }

  /**
   * Keep the last observable preparation stage durable even when preparation
   * terminates before a decision or operation result exists. This is best
   * effort: the original preparation error must remain authoritative if this
   * diagnostic checkpoint cannot be written.
   */
  private async persistPreparationFailureTrace(
    input: TurnInput,
    phase: TurnPreparationPhase,
    failure: ReturnType<typeof preparationError>,
  ): Promise<void> {
    try {
      await this.engine.update(input.context.entityId, (document) => {
        const session = getOrCreateSession(document, input.context.sessionId);
        const spaceId = resolveNarrativeSpaceId(document, input.context.narrativeSpaceId);
        const turn = findTurnRecord(session, input.userObservation.id, spaceId);
        if (turn?.status === "finished" || turn?.status === "aborted") return;
        let revokedTransfer = false;
        // Supersession may preserve a consumed transfer before answer validation.
        // Revoke by durable answer identity, never the rejected origin's requestId.
        for (const parent of session.preparations ?? []) {
          const binding = parent.clarification;
          if (parent.spaceId === spaceId && binding?.answerId === input.userObservation.id &&
              (binding.transfer?.status === "available" || binding.transfer?.status === "claimed" &&
                binding.transfer.claimedBy?.userMessageId === input.userObservation.id && binding.transfer.claimedBy.spaceId === spaceId)) {
            delete binding.effects;
            binding.transfer = { ...binding.transfer, status: "cancelled" };
            revokedTransfer = true;
          }
        }
        if (!session.preparations?.some((entry) => entry.userMessageId === input.userObservation.id && entry.spaceId === spaceId)) return;
        const recovery = preparationRecord(document, input);
        let existing: ReturnType<typeof normalizeOperationTrace>;
        if (recovery.operationTrace !== undefined) {
          try {
            existing = decodeRecovery<ReturnType<typeof normalizeOperationTrace>>(recovery.operationTrace);
          } catch {
            // Keep the newly observed failure useful even if an older trace is corrupt.
            existing = undefined;
          }
        }
        const trace = normalizeOperationTrace([
          ...(existing ?? []),
          {
            stage: traceStageForPreparationPhase(phase),
            status: "failed" as const,
            code: `preparation_${phase}_failed`,
            errorType: failure.diagnostic.errorType,
            detail: failure.message,
          },
        ], this.now());
        if (trace !== undefined) recovery.operationTrace = encodeRecovery(trace);
        if (recovery.operationResult !== undefined) {
          const receipt = decodeRecovery<MemoryOperationResult>(recovery.operationResult);
          recovery.operationResult = encodeRecovery(settleOperationResult({ ...receipt, status: "failed",
            reasonCode: "preparation_failed", reason: "Preparation failed; no business effects were committed.", trace },
          "failed", "preparation_failed", "Preparation failed before business commit.", traceStageForPreparationPhase(phase)));
        }
        if (revokedTransfer) clearPendingTurnEffects(recovery);
        const failedTurn = {
          ...(turn ?? { turnId: input.context.turnId, userMessageId: input.userObservation.id,
            narrativeSpaceId: recovery.spaceId, sourceIds: [...recovery.sourceIds], frameSnapshot: [],
            status: "prepared" as const, createdAt: this.now() }),
          lifecycle: { outcome: "failed" as const, cause: "preparation_failure" as const, observedAt: this.now(), commitStatus: "not_started" as const },
        };
        // Persist diagnostics independently of the save_turn path that just failed.
        // The store still validates this entire diagnostic transaction.
        if (turn === undefined) session.turns.push(failedTurn);
        else session.turns[session.turns.indexOf(turn)] = failedTurn;
      });
    } catch {
      // A checkpoint failure must never replace the original preparation error.
    }
  }

  private persistDecisionTrace(
    recovery: ReturnType<typeof preparationRecord>,
    decision: ProtocolDecision,
  ): void {
    const trace = normalizeOperationTrace(traceFromDecision(decision), this.now());
    if (trace !== undefined) recovery.operationTrace = encodeRecovery(trace);
  }

  /** Invalidation is synchronous; durable terminal recording follows without delaying cancellation. */
  invalidateSession(sessionId: string, terminal = true, reason?: unknown): void {
    const execution = this.executions.get(sessionId);
    if (execution !== undefined) {
      execution.controller.abort(reason ?? new TurnCancelledError("Turn execution is no longer active"));
      this.executions.delete(sessionId);
      if (terminal) void this.persistAbortedInput(execution.input, reason).catch(() => undefined);
    }
    this.currentTurns.delete(sessionId);
    for (const key of this.preparedTurns.keys()) {
      if (key.startsWith(`${sessionId}\0`)) {
        this.preparedTurns.delete(key);
        this.preparationInputs.delete(key);
      }
    }
  }

  private assertExecution(turn: TurnInput | PreparedTurn): void {
    const execution = this.executions.get(turn.context.sessionId);
    if ((!("userObservation" in turn) && this.supersededPreparations.has(turn)) ||
        turn.signal?.aborted || execution === undefined || execution.controller.signal !== turn.signal ||
        execution.input.context.turnId !== turn.context.turnId) {
      throw new TurnCancelledError("Turn execution is no longer active");
    }
  }

  /** The second check rolls back an async callback that lost ownership while awaiting I/O. */
  private updateTurn<T>(turn: TurnInput | PreparedTurn, mutate: (document: MemoryDocument) => T | Promise<T>, allowFinished = false): Promise<T> {
    return this.engine.update(turn.context.entityId, async (document) => {
      this.assertExecution(turn);
      validateClarificationAnswer(document, this.executions.get(turn.context.sessionId)!.input);
      const messageId = "userObservation" in turn ? turn.userObservation.id : turn.userObservationId;
      const session = getOrCreateSession(document, turn.context.sessionId);
      const spaceId = resolveNarrativeSpaceId(document, turn.context.narrativeSpaceId);
      const record = findTurnRecord(session, messageId, spaceId);
      if (record?.status === "aborted") throw new TurnCancelledError("Aborted turn cannot resume");
      if (record?.status === "finished" && !allowFinished) throw new TurnCancelledError("Finished turn cannot produce new effects");
      if (session.preparationHead !== undefined && (
        session.preparationHead.userMessageId !== messageId || session.preparationHead.spaceId !== spaceId
      ) && !("userObservation" in turn && !session.preparations?.some((entry) => entry.userMessageId === messageId && entry.spaceId === spaceId))) {
        throw new TurnCancelledError("Superseded preparation cannot write");
      }
      const result = await mutate(document);
      this.assertExecution(turn);
      return result;
    }, () => this.assertExecution(turn));
  }

  /** Routing runs on an owned working copy; only its replay contract is durable. */
  private updateRouting<T>(input: TurnInput, mutate: (document: MemoryDocument) => T | Promise<T>): Promise<T> {
    return this.updateTurn(input, async (live) => {
      const recovery = preparationRecord(live, input);
      const working = this.engine.cloneDocument(live);
      const previous = recovery.routingEffects === undefined ? undefined :
        decodeRecovery<PendingRoutingEffects>(recovery.routingEffects);
      if (previous !== undefined) applyRoutingEffects(this.engine, working, previous);
      const session = getOrCreateSession(working, input.context.sessionId);
      const spaceId = resolveNarrativeSpaceId(working, input.context.narrativeSpaceId);
      if (session.narrativeSpaceId !== spaceId) {
        session.currentTaskId = undefined; session.activeSegmentId = undefined; session.epochId = undefined;
        session.focus = { currentRole: "mainline" }; session.narrativeSpaceId = spaceId;
      }
      const result = await mutate(working);
      const nextRecovery = preparationRecord(working, input);
      const space = getNarrativeSpace(working, spaceId);
      const routing = nextRecovery.routing === undefined ? undefined :
        decodeRecovery<{ frozenSegment?: SegmentRecord; deferredRoutingPatches?: MemoryPatch[] }>(nextRecovery.routing);
      const linked = nextRecovery.linked === undefined ? undefined :
        decodeRecovery<{ relations: TaskRelationRecord[]; reads: StoredRead[] }>(nextRecovery.linked);
      const relationIds = unique([...(previous?.relations.map((entry) => entry.id) ?? []),
        ...(linked?.relations.map((entry) => entry.id) ?? []), ...(linked?.reads.map((entry) => entry.relationId) ?? [])]);
      const relations = space.state.taskRelations.filter((entry) => relationIds.includes(entry.id));
      const taskIds = unique([...(previous?.access.map((entry) => entry.taskId) ?? []),
        ...(input.context.taskId === undefined ? [] : [input.context.taskId]),
        ...(session.currentTaskId === undefined ? [] : [session.currentTaskId]),
        ...(routing?.deferredRoutingPatches?.flatMap((patch) => patch.op === "set_focus"
          ? [patch.focus.currentThreadId, patch.focus.mainThreadId].filter((id): id is string => id !== undefined) : []) ?? []),
        ...relations.flatMap((entry) => [entry.linkedTaskId, entry.sourceTaskId])]);
      for (const id of taskIds) {
        const task = space.state.tasks.find((entry) => entry.id === id);
        if (task === undefined) throw new InvalidMemoryOperationError(`Routing dependency '${id}' is unavailable`);
        const accessError = reviewTaskAccessError(task, input.context);
        if (accessError !== undefined) throw new InvalidMemoryOperationError(accessError);
      }
      const effects = captureRoutingEffects(live, working, input.context, input.userObservation.id,
        { taskIds, relationIds }, routing?.frozenSegment?.id);
      recovery.routingEffects = encodeRecovery(effects);
      if (nextRecovery.routing !== undefined) recovery.routing = nextRecovery.routing;
      if (nextRecovery.linked !== undefined) recovery.linked = nextRecovery.linked;
      return result;
    });
  }

  private async routingDocument(input: TurnInput): Promise<MemoryDocument> {
    const document = this.engine.cloneDocument(await this.engine.openSnapshot(input.context));
    const recovery = preparationRecord(document, input);
    if (recovery.routingEffects !== undefined) {
      applyRoutingEffects(this.engine, document, decodeRecovery<PendingRoutingEffects>(recovery.routingEffects));
    }
    return document;
  }

  async abortInput(input: TurnInput, error: unknown): Promise<void> {
    const execution = this.executions.get(input.context.sessionId);
    // An old host event must never revoke a newer execution, including same-input retries.
    if (execution !== undefined && execution.input.context.turnId === input.context.turnId &&
        (input.signal === undefined || input.signal === execution.controller.signal)) {
      this.invalidateSession(input.context.sessionId, false, error);
    }
    await this.persistAbortedInput(input, error);
  }

  private async persistAbortedInput(input: TurnInput, reason?: unknown): Promise<void> {
    await this.engine.update(input.context.entityId, (document) => {
      const session = getOrCreateSession(document, input.context.sessionId);
      const spaceId = resolveNarrativeSpaceId(document, input.context.narrativeSpaceId);
      const existing = findTurnRecord(session, input.userObservation.id, spaceId);
      if (existing?.status === "finished") throw unchangedTurnState;
      const lifecycle = terminatedLifecycle(reason, this.now());
      if (existing?.status === "aborted" && ((existing.lifecycle?.cause ?? "unknown") !== "unknown" || lifecycle.cause === "unknown")) throw unchangedTurnState;
      const recovery = session.preparations?.find((entry) => entry.userMessageId === input.userObservation.id && entry.spaceId === spaceId);
      const eventId = `observation:${input.userObservation.id}`;
      const sourceIds = this.engine.markEventProcessed(document, eventId, this.processedEventLimit)
        ? this.engine.appendObservation(document, input.userObservation).map((unit) => unit.id)
        : recovery?.sourceIds ?? existing?.sourceIds ?? [];
      this.engine.applyPatches(document, [{ op: "save_turn", sessionId: input.context.sessionId, turn: {
        ...existing,
        turnId: input.context.turnId, userMessageId: input.userObservation.id,
        narrativeSpaceId: spaceId, sourceIds, frameSnapshot: existing?.frameSnapshot ?? [],
        status: "aborted", lifecycle, createdAt: existing?.createdAt ?? this.now(), finishedAt: this.now(),
        recovery: undefined,
      } }]);
      if (recovery !== undefined) {
        const receipt = recovery.operationResult === undefined ? undefined : decodeRecovery<MemoryOperationResult>(recovery.operationResult);
        if (receipt !== undefined) recovery.operationResult = encodeRecovery(settleOperationResult({ ...receipt,
          status: lifecycle.outcome === "failed" ? "failed" : "denied", reasonCode: `host_${lifecycle.outcome}`,
          reason: "Host execution terminated; this turn's pending memory effects were not committed." },
          lifecycle.outcome === "failed" ? "failed" : "denied", `host_${lifecycle.outcome}`,
          "Host execution terminated before commit.", "turn_persistence"));
        settleClarificationClaim(session, recovery, preservesClarificationTransfer(recovery, reason) ? "invalidated" : "cancelled");
        clearPendingTurnEffects(recovery, preservesClarificationTransfer(recovery, reason));
      }
    }).catch(ignoreUnchangedTurnState);
  }

  async prepareInvocation(input: InvocationInput): Promise<PromptProjection | undefined> {
    const prepared = this.currentTurns.get(input.context.sessionId);
    if (prepared === undefined) return undefined;
    const executionSpaceId = input.context.executionSpaceId
      ?? prepared.context.narrativeSpaceId;
    if (executionSpaceId !== prepared.context.narrativeSpaceId) {
      throw new Error(
        `Invocation space '${executionSpaceId ?? ""}' does not match prepared turn space ` +
        `'${prepared.context.narrativeSpaceId ?? ""}'`,
      );
    }
    const document = this.engine.cloneDocument(await this.engine.openSnapshot(prepared.context));
    if (prepared.routingEffects !== undefined) applyRoutingEffects(this.engine, document, prepared.routingEffects);
    if (this.currentTurns.get(input.context.sessionId) !== prepared) return undefined;
    const visibleTurns = collectVisibleHostTurns(
      document,
      prepared.visibility,
      input.hostMessageIds,
      executionSpaceId,
    );
    const stableFrames = prepared.frames.filter((frame) => frame.stability === "stable");
    const epochFrames = prepared.frames.filter((frame) => frame.stability === "epoch");
    const tailFrames = prepared.frames.filter((frame) => frame.stability === "turn");
    const context = {
      ...input.context,
      executionSpaceId,
      ...(prepared.taskId === undefined ? {} : { taskId: prepared.taskId }),
      ...(prepared.segmentId === undefined ? {} : { segmentId: prepared.segmentId }),
      epochId: prepared.epochId,
    };
    const space = getNarrativeSpace(document, executionSpaceId);
    const memoryRead = createInvocationMemoryRead(
      prepared.memoryRead ?? finalizeMemoryReadState(
        undefined,
        prepared.frames,
        prepared.frames,
        {
          spaceId: space.id,
          protocolId: space.protocolId,
          protocolVersion: space.protocolVersion,
          hostVisibleSourceIds: visibleTurns.flatMap((turn) => turn.sourceIds),
        },
      ),
      context,
      [...stableFrames, ...epochFrames, ...tailFrames].map((frame) => frame.id),
    );
    return {
      context,
      visibleTaskIds: [...prepared.visibility.visibleTaskIds],
      contextTaskIds: [...prepared.visibility.contextTaskIds],
      historyTaskIds: [...prepared.visibility.historyTaskIds],
      visibleTurnIds: visibleTurns.map((turn) => turn.turnId),
      visibleSourceIds: visibleTurns.flatMap((turn) => turn.sourceIds),
      stableFrames,
      epochFrames,
      tailFrames,
      memoryRead,
      cacheKey: hashContent([
        input.context.actorId,
        executionSpaceId ?? "",
        prepared.taskId ?? prepared.purpose,
        prepared.epochId,
        input.context.visibilityKey,
        ...prepared.visibility.contextTaskIds,
        ...prepared.visibility.historyTaskIds,
        ...epochFrames.map((frame) => frame.contentHash),
      ].join("\0")),
    };
  }

  /** Host adapters explicitly re-enter with fresh success evidence, never on startup. */
  async recoverTurn(prepared: PreparedTurn, output: TurnOutput): Promise<TurnResult> {
    if (output.finishReason !== "complete") throw new InvalidMemoryOperationError("Recovery requires fresh host completion evidence");
    const document = await this.engine.openSnapshot(prepared.context);
    const session = document.sessions.find((entry) => entry.sessionId === prepared.context.sessionId);
    const record = session && findTurnRecord(session, prepared.userObservationId, prepared.context.narrativeSpaceId);
    // Returning a durable receipt is read-only, even after the original execution
    // has ended. Only an unfinished effect needs live execution ownership.
    if (record?.status === "finished") return this.savedTurnResult(prepared, document);
    this.assertExecution(prepared);
    if (record?.status !== "prepared") throw new TurnCancelledError("Only a live prepared turn may recover");
    const saved = this.savedPreparation(prepared, document);
    validateTurnFinishRecovery(record.recovery, "turn.recovery", document.entityId, saved.spaceId, session!.sessionId, saved);
    assertEventRecoveryCompatibility(decodeRecovery(record.recovery!));
    if (record.recovery?.hash !== finishRecovery(prepared).hash) throw new InvalidMemoryOperationError("Recovery effects differ from the durable preparation");
    // finish rechecks sources, permissions, versions and head in its atomic transaction.
    return this.finishTurn(prepared, output);
  }

  /**
   * Reconcile only a transferred child whose original completion returned
   * unknown. This is deliberately separate from finish/recover: a durable
   * claimed child is not, by itself, fresh host authorization.
   */
  async reconcileTransferredCommit(prepared: PreparedTurn): Promise<TransferredCommitReconciliation> {
    const qualification = this.transferredCommitQualifications.get(prepared);
    if (qualification === undefined) {
      return { status: "rejected", reason: "No internal transferred-commit reconciliation qualification" };
    }

    let document: MemoryDocument;
    try {
      document = await this.engine.openSnapshot(prepared.context);
    } catch (error) {
      return this.unknownTransferredReconciliation(prepared, qualification,
        `Read-only reconciliation is unavailable: ${error instanceof Error ? error.message : String(error)}`);
    }

    const inspected = this.inspectTransferredCommit(document, prepared, qualification);
    if (inspected.kind === "rejected") return { status: "rejected", reason: inspected.reason };
    if (inspected.kind === "receipt") {
      this.transferredCommitQualifications.delete(prepared);
      return { status: "receipt", result: this.savedTurnResult(prepared, document) };
    }
    if (inspected.kind === "invalidated") {
      this.transferredCommitQualifications.delete(prepared);
      return { status: "invalidated", result: this.savedTurnResult(prepared, document) };
    }
    if (inspected.kind === "unknown") {
      return this.unknownTransferredReconciliation(prepared, qualification, inspected.reason);
    }

    const capabilities = this.engine.reconciliationCapabilities();
    if (capabilities === undefined || !capabilities.atomicEntityPublication ||
        !capabilities.entityUpdatesSerialized || capabilities.writerScope !== "single_instance") {
      return this.unknownTransferredReconciliation(prepared, qualification,
        "The store cannot prove an atomic, single-writer entity reconciliation boundary");
    }

    const pending = prepared.decision.pendingCandidate?.result ?? prepared.decision.memoryOperationResult;
    if (pending === undefined) {
      return this.unknownTransferredReconciliation(prepared, qualification,
        "Transferred child has no durable operation result to settle");
    }
    const failed = settleOperationResult({
      ...pending,
      status: "failed",
      reason: "The transferred child commit was proven not to have published business effects; its claim was invalidated.",
      reasonCode: pending.operation === "integrate_memory" ? "formation_persistence_failed" : "candidate_persistence_failed",
      trace: normalizeOperationTrace([
        ...(pending.trace ?? []),
        { stage: qualification.commitStage, status: "failed", code: "commit_unverified",
          detail: "Reconciliation proved that the transferred child transaction was not published." },
      ], this.now()),
    }, "failed", "commit_unverified", "The transferred child transaction was not published; submit a new request.", qualification.commitStage);

    try {
      await this.engine.update(prepared.context.entityId, (current) => {
        const currentInspection = this.inspectTransferredCommit(current, prepared, qualification);
        if (currentInspection.kind !== "claimed") throw new Error("Transferred child changed during reconciliation");
        const session = current.sessions.find((entry) => entry.sessionId === prepared.context.sessionId)!;
        const child = session.preparations!.find((entry) =>
          entry.userMessageId === prepared.userObservationId && entry.turnId === prepared.context.turnId &&
          entry.spaceId === currentInspection.spaceId)!;
        const turn = findTurnRecord(session, prepared.userObservationId, currentInspection.spaceId);
        if (turn === undefined) throw new Error("Transferred child turn disappeared during reconciliation");
        turn.lifecycle = { outcome: "completed", cause: "unknown", observedAt: this.now(), commitStatus: "failed" };
        delete turn.recovery;
        settleClarificationClaim(session, child, "invalidated");
        clearPendingTurnEffects(child);
        child.operationResult = encodeRecovery(failed);
        child.operationTrace = encodeRecovery(failed.trace);
      });
    } catch (error) {
      try {
        const afterFailure = await this.engine.openSnapshot(prepared.context);
        const state = this.inspectTransferredCommit(afterFailure, prepared, qualification);
        if (state.kind === "receipt") {
          this.transferredCommitQualifications.delete(prepared);
          return { status: "receipt", result: this.savedTurnResult(prepared, afterFailure) };
        }
        if (state.kind === "invalidated") {
          this.transferredCommitQualifications.delete(prepared);
          return { status: "invalidated", result: this.savedTurnResult(prepared, afterFailure) };
        }
      } catch { /* Keep unknown when neither update acknowledgement nor readback is available. */ }
      return this.unknownTransferredReconciliation(prepared, qualification,
        `Cleanup acknowledgement is unavailable: ${error instanceof Error ? error.message : String(error)}`);
    }

    try {
      const verified = await this.engine.openSnapshot(prepared.context);
      const finalState = this.inspectTransferredCommit(verified, prepared, qualification);
      if (finalState.kind === "invalidated") {
        this.transferredCommitQualifications.delete(prepared);
        return { status: "invalidated", result: this.savedTurnResult(prepared, verified) };
      }
      if (finalState.kind === "receipt") {
        this.transferredCommitQualifications.delete(prepared);
        return { status: "receipt", result: this.savedTurnResult(prepared, verified) };
      }
    } catch (error) {
      return this.unknownTransferredReconciliation(prepared, qualification,
        `Cleanup result cannot be read: ${error instanceof Error ? error.message : String(error)}`);
    }
    return this.unknownTransferredReconciliation(prepared, qualification,
      "Transferred child reconciliation did not reach a terminal durable state");
  }

  /** True only while this controller holds the ephemeral qualification created by an unknown transferred finish. */
  hasPendingTransferredCommitReconciliation(prepared: PreparedTurn): boolean {
    return this.transferredCommitQualifications.has(prepared);
  }

  /** Remove only the ephemeral permission to inspect an old transferred commit. */
  revokeTransferredCommitReconciliation(prepared: PreparedTurn): void {
    this.transferredCommitQualifications.delete(prepared);
  }

  async registerHostClarification(prepared: PreparedTurn, callId: string, question: string): Promise<ClarificationOrigin | undefined> {
    this.assertExecution(prepared);
    const document = await this.engine.openSnapshot(prepared.context);
    const saved = this.clarificationPreparation(prepared, document);
    if (saved.clarification?.origin !== undefined) {
      const origin = decodeRecovery<ClarificationOrigin>(saved.clarification.origin);
      origin.target = parseAuthenticatedClarificationOriginTarget(origin.target);
      if (origin.callId !== callId || origin.question !== question ||
          hashContent(JSON.stringify(origin)) !== saved.clarification.originHash) {
        throw new InvalidMemoryOperationError("Another question already owns this clarification");
      }
      return this.bindClarification(prepared, callId, question);
    }
    if (prepared.purpose === "memory_review") {
      return prepared.review?.scope.kind === "ambiguous" ? this.registerClarification(prepared, callId, question) : undefined;
    }
    if (this.protocol.resolveHostClarification === undefined || prepared.context.actorKind === "subagent") return undefined;
    const original = this.executions.get(prepared.context.sessionId)!.input;
    const input = { ...original, document: projectNarrativeSpace(document, prepared.context.narrativeSpaceId),
      observation: { ...original.userObservation, context: prepared.context } };
    const requests = (prepared.decision.operationOutcomes ?? [])
      .filter((entry) => entry.purpose === "request" &&
        (entry.status === "needs_clarification" && prepared.decision.pendingClarifications?.some((pending) => pending.entryId === entry.entryId) ||
         entry.status === "unknown" && entry.clarificationTarget !== undefined))
      .map((entry): HostClarificationRequest => {
        const pending = prepared.decision.pendingClarifications?.find((pending) => pending.entryId === entry.entryId);
        const target = pending?.target ?? entry.clarificationTarget;
        return { entryId: entry.entryId, originPaths: [...entry.originPaths], kind: entry.kind, action: entry.action,
          purpose: entry.purpose, status: entry.status, reasonCode: entry.reasonCode, reason: entry.reason,
          ...(pending === undefined ? {} : { question: pending.question }),
          ...(target === undefined ? {} : { target }),
        };
      });
    if (requests.length === 0) return undefined;
    this.assertClarificationIndex(prepared, document, saved.spaceId);
    let resolution: HostClarificationResolution;
    try {
      resolution = validateHostClarificationResolution(
        await this.protocol.resolveHostClarification({ ...input, signal: prepared.signal }, question, requests),
        new Set(requests.map((entry) => entry.entryId)));
      this.assertExecution(prepared);
    } catch (error) {
      await this.appendAuditRecords(prepared.context.entityId, auditFromDiagnostics(prepared.context, {
        purpose: "signal_understanding", status: "failed", errorType: error instanceof Error ? error.name : "UnknownError",
        details: { stage: "host_question_binding", callId, message: String(error) },
      }, this.now()).map((audit) => ({ ...audit, id: `${audit.id}:question:${callId}` })));
      throw error;
    }
    await this.appendAuditRecords(prepared.context.entityId, auditFromDiagnostics(prepared.context, {
      purpose: "signal_understanding", status: "ok", details: { stage: "host_question_binding", callId, binding: resolution.binding, entryIds: resolution.entryIds, reason: resolution.reason },
    }, this.now()).map((audit) => ({ ...audit, id: `${audit.id}:question:${callId}` })));
    if (resolution.binding !== "bound") return undefined;
    const pending = resolution.entryIds.map((entryId) => {
      const existing = prepared.decision.pendingClarifications?.find((entry) => entry.entryId === entryId);
      const target = existing?.target ?? prepared.decision.operationOutcomes!.find((entry) => entry.entryId === entryId)!.clarificationTarget;
      return { entryId, question, ...(target === undefined ? {} : { target }) };
    });
    return this.bindClarification(prepared, callId, question, { kind: "operations", entries: pending });
  }

  async registerClarification(prepared: PreparedTurn, callId: string, question: string): Promise<ClarificationOrigin> {
    if (prepared.purpose === "memory_review" && prepared.review?.scope.kind === "ambiguous") {
      return this.bindClarification(prepared, callId, question);
    }
    // This explicit module entry consumes compiler-verified pending identities;
    // matching question text alone never authorizes the host entry above.
    const entries = (prepared.decision.pendingClarifications ?? []).filter((pending) =>
      prepared.decision.operationOutcomes?.some((entry) => entry.entryId === pending.entryId &&
        entry.purpose === "request" && entry.status === "needs_clarification"));
    if (entries.length > 0) {
      const combined = entries.length === 1 ? entries[0]!.question : entries.map((entry, i) => `${i + 1}. ${entry.question}`).join("\n");
      if (question !== combined) throw new InvalidMemoryOperationError("Module question does not match its pending identities");
      return this.bindClarification(prepared, callId, question, { kind: "operations", entries: entries.map((entry) => ({
        entryId: entry.entryId!, question: entry.question, ...(entry.target === undefined ? {} : { target: entry.target }),
      })) });
    }
    throw new InvalidMemoryOperationError("No supported unresolved memory clarification");
  }

  private async bindClarification(prepared: PreparedTurn, callId: string, question: string,
    target?: PendingOperationsTarget): Promise<ClarificationOrigin> {
    if (!callId || !question) throw new InvalidMemoryOperationError("Clarification requires callId and question");
    const result = await this.updateTurn(prepared, (document) => {
      const saved = this.clarificationPreparation(prepared, document);
      this.assertClarificationIndex(prepared, document, saved.spaceId);
      if (saved.clarification?.origin !== undefined) {
        const origin = decodeRecovery<ClarificationOrigin>(saved.clarification.origin);
        origin.target = parseAuthenticatedClarificationOriginTarget(origin.target);
        if (origin.callId !== callId || origin.question !== question || saved.clarification.originHash !== hashContent(JSON.stringify(origin))) {
          throw new InvalidMemoryOperationError("Another question already owns this clarification");
        }
        origin.target = parseAuthenticatedClarificationOriginTarget(origin.target);
        this.assertQuestionTargetsCurrent(prepared, document, saved.spaceId, origin.target);
        return { origin, decision: prepared.decision };
      }
      const session = getOrCreateSession(document, prepared.context.sessionId);
      const turn = findTurnRecord(session, prepared.userObservationId, saved.spaceId);
      if (turn?.status !== "prepared" || turn.recovery === undefined) throw new InvalidMemoryOperationError("Question requires a live prepared turn");
      const next = structuredClone(prepared.decision);
      if (target !== undefined) {
        validateHostClarificationResolution({ binding: "bound", entryIds: target.entries.map((entry) => entry.entryId), reason: "validated binding" },
          new Set((next.operationOutcomes ?? []).filter((entry) => entry.purpose === "request" &&
            (entry.status === "needs_clarification" && next.pendingClarifications?.some((pending) => pending.entryId === entry.entryId) ||
             entry.status === "unknown" && entry.clarificationTarget !== undefined)).map((entry) => entry.entryId)));
        for (const selected of target.entries) {
          const entry = next.operationOutcomes!.find((entry) => entry.entryId === selected.entryId)!;
          const frozen = next.pendingClarifications?.find((pending) => pending.entryId === entry.entryId)?.target ?? entry.clarificationTarget;
          if (JSON.stringify(frozen) !== JSON.stringify(selected.target)) {
            throw new InvalidMemoryOperationError("Question target differs from its registered request");
          }
          if (entry.status === "unknown") {
            entry.status = "needs_clarification"; entry.reasonCode = "host_clarification_bound"; entry.reason = selected.question;
            delete entry.clarificationTarget;
            (next.pendingClarifications ??= []).push({ kind: "operation", ...selected });
          }
        }
        this.assertQuestionTargetsCurrent(prepared, document, saved.spaceId, target);
        finalizePendingOperations(next);
        if (next.memoryOperationResult !== undefined) {
          next.memoryOperationResult = { ...next.memoryOperationResult, outcomes: next.operationOutcomes,
            status: indexedOperationStatus(next.operationOutcomes!), fulfillment: requestFulfillment(next.operationOutcomes),
            clarifications: next.pendingClarifications };
        }
      } else if (!(prepared.purpose === "memory_review" && prepared.review?.scope.kind === "ambiguous")) {
        throw new InvalidMemoryOperationError("Question has no authenticated pending identities");
      } else {
        this.assertQuestionTargetsCurrent(prepared, document, saved.spaceId, prepared.review.scope);
      }
      const original = this.executions.get(prepared.context.sessionId)!.input;
      const canonicalTarget = target === undefined
        ? parseAuthenticatedClarificationOriginTarget(prepared.review!.scope)
        : parseAuthenticatedClarificationOriginTarget(target);
      if (!("kind" in canonicalTarget && canonicalTarget.kind === "operations") &&
          !(prepared.purpose === "memory_review" && prepared.review?.scope.kind === "ambiguous")) {
        throw new InvalidMemoryOperationError("Question target is not an owner-bound clarification target");
      }
      const origin: ClarificationOrigin = {
        requestId: prepared.userObservationId, turnId: prepared.context.turnId,
        inputHash: saved.inputHash, callId, question, request: original.userObservation.content,
        context: { ...structuredClone(prepared.context), now: original.userObservation.timestamp },
        target: structuredClone(canonicalTarget),
      };
      saved.clarification = { callId, originHash: hashContent(JSON.stringify(origin)), origin: encodeRecovery(origin) };
      saved.decision = encodeRecovery(storeDecision(next));
      if (saved.groundedDecision !== undefined) saved.groundedDecision = encodeRecovery(storeDecision(next));
      if (next.memoryOperationResult !== undefined) saved.operationResult = encodeRecovery(next.memoryOperationResult);
      turn.recovery = finishRecovery({ ...prepared, decision: next });
      return { origin, decision: next };
    });
    prepared.decision = result.decision;
    return result.origin;
  }

  async consumeClarification(prepared: PreparedTurn, answer: Observation): Promise<void> {
    // Repeated delivery after supersession is a read-only acknowledgement, never
    // a second production/claim. Authenticate the exact same package and answer.
    const snapshot = await this.engine.openSnapshot(prepared.context);
    const prior = this.savedPreparation(prepared, snapshot);
    if (prior.clarification?.answerId !== undefined) {
      this.assertConsumedClarification(prior, prepared, answer);
      return;
    }
    await this.updateTurn(prepared, (document) => {
      const saved = this.savedPreparation(prepared, document);
      if (saved.clarification?.answerId !== undefined) {
        this.assertConsumedClarification(saved, prepared, answer);
        throw unchangedTurnState;
      }
      const origin = answer.metadata?.clarificationOrigin as ClarificationOrigin | undefined;
      const binding = saved.clarification;
      if (origin === undefined || binding === undefined || binding.originHash !== hashContent(JSON.stringify(origin)) ||
          answer.id !== `opencode-question-${binding.callId}-answer` ||
          binding.answerId !== undefined && (binding.answerId !== answer.id || binding.answerHash !== hashContent(answer.content))) {
        throw new InvalidMemoryOperationError("Clarification answer does not belong to this request");
      }
      origin.target = parseAuthenticatedClarificationOriginTarget(origin.target);
      const turn = findTurnRecord(getOrCreateSession(document, prepared.context.sessionId), prepared.userObservationId, saved.spaceId);
      if (turn?.status !== "prepared" || turn.recovery?.hash !== finishRecovery(prepared).hash)
        throw new InvalidMemoryOperationError("Clarification transfer lacks the durable preparation payload");
      binding.answerId = answer.id;
      binding.answerHash = hashContent(answer.content);
      if ("kind" in origin.target && origin.target.kind === "operations" && binding.effects === undefined) {
        binding.effects = encodeRecovery(createOperationContinuation(prepared, saved.routing, saved.linked));
        const capsule = decodeRecovery<OperationContinuation>(binding.effects);
        binding.transfer = { status: "available", packageHash: binding.effects.hash,
          parentTurnId: saved.turnId, parentInputHash: saved.inputHash,
          entryIds: (capsule.operationOutcomes ?? []).map((entry) => entry.entryId).sort() };
      }
    }).catch(ignoreUnchangedTurnState);
  }

  private assertConsumedClarification(saved: import("../core/types.js").TurnPreparationRecord,
    prepared: PreparedTurn, answer: Observation): void {
    const binding = saved.clarification!;
    const origin = answer.metadata?.clarificationOrigin as ClarificationOrigin | undefined;
    if (origin === undefined || binding.originHash !== hashContent(JSON.stringify(origin)) ||
        binding.answerId !== answer.id || binding.answerHash !== hashContent(answer.content)) {
      throw new InvalidMemoryOperationError("Conflicting repeated clarification answer or transfer payload");
    }
    if (!("kind" in origin.target && origin.target.kind === "operations") && binding.transfer === undefined) return; // Read-only ambiguous review, no execution capsule.
    assertTransferIdentity(saved);
    const capsule = decodeOperationContinuation(decodeRecovery<OperationContinuation>(binding.effects!));
    if (encodeRecovery(createOperationContinuation(prepared, capsule.routing, capsule.linked)).hash !== binding.effects!.hash)
      throw new InvalidMemoryOperationError("Conflicting repeated clarification transfer payload");
  }

  async finishTurn(prepared: PreparedTurn, output: TurnOutput): Promise<TurnResult> {
    await this.refreshingTurns.get(prepared);
    if (this.supersededPreparations.has(prepared)) throw new TurnCancelledError("Preparation was replaced by a same-turn refresh");
    // A durable success is a receipt, not a new execution. In particular, an
    // acknowledgement lost before restart must not append the retried output.
    const document = await this.engine.openSnapshot(prepared.context);
    // A refresh can start while the snapshot is being read. Never finish its
    // old plan, even if completion and the next model step arrive together.
    await this.refreshingTurns.get(prepared);
    if (this.supersededPreparations.has(prepared)) throw new TurnCancelledError("Preparation was replaced by a same-turn refresh");
    const session = document.sessions.find((entry) => entry.sessionId === prepared.context.sessionId);
    const record = session === undefined ? undefined : findTurnRecord(
      session, prepared.userObservationId, prepared.context.narrativeSpaceId,
    );
    if (record?.status === "finished") return this.savedTurnResult(prepared, document);
    if (record?.status === "aborted") throw new TurnCancelledError("Aborted or superseded turn cannot resume");
    const transfer = session?.preparations?.find((entry) => entry.userMessageId === prepared.userObservationId &&
      entry.spaceId === prepared.context.narrativeSpaceId)?.clarification?.transfer;
    if (output.finishReason === "complete" && transfer !== undefined)
      throw new InvalidMemoryOperationError("Parent handed off its effects through a clarification transfer and cannot commit");
    if (output.finishReason === "error" || output.finishReason === "aborted") {
      for (const observation of output.observations) await this.recordObservation(prepared, observation);
      await this.abortTurn(prepared, output.finishReason);
      return this.savedTurnResult(prepared, await this.engine.openSnapshot(prepared.context));
    }
    const sessionId = prepared.context.sessionId;
    const key = turnKey(sessionId, prepared.userObservationId, prepared.context.narrativeSpaceId);
    const existing = this.finishingTurns.get(key);
    if (existing !== undefined) return existing;
    const task = this.finishTurnInternal(prepared, output);
    this.finishingTurns.set(key, task);
    const settled = task.then(() => undefined, () => undefined);
    this.pendingCommits.set(sessionId, settled);
    try {
      return await task;
    } finally {
      if (this.pendingCommits.get(sessionId) === settled) this.pendingCommits.delete(sessionId);
      this.finishingTurns.delete(key);
      if (output.finishReason !== "tool") {
        this.preparedTurns.delete(key);
        this.preparationInputs.delete(key);
        if (this.currentTurns.get(sessionId) === prepared) this.currentTurns.delete(sessionId);
      }
    }
  }

  /**
   * Explicit D-A replay entry.  The engine owns source ordering and attempt
   * fencing; this adapter owns the same protocol understanding and effect
   * application primitives used by the normal current-signal path.  It is
   * intentionally caller-driven and never runs from reads, startup or hooks.
   */
  async replayNextRawSource(entityId: string, spaceId: string): Promise<RawSourceReplayResult> {
    return this.engine.replayNextRawSource(entityId, spaceId, async (replay) =>
      this.runRawSourceReplay(replay));
  }

  /** Read-only Raw recovery APIs; neither entry can claim or execute work. */
  async discoverRawSourceRecovery(entityId: string, spaceId: string) {
    return this.engine.discoverRawSourceRecovery(entityId, spaceId);
  }

  async reconcileRawSourceAttempt(entityId: string, spaceId: string, sourceId: string, attemptId: string) {
    return this.engine.reconcileRawSourceAttempt(entityId, spaceId, sourceId, attemptId);
  }

  /** Explicit resume path; authorization is revalidated and claimed by the engine before invoking the shared replay runner. */
  async resumeRawSource(
    entityId: string,
    spaceId: string,
    sourceId: string,
    expectedAttemptId: string,
    proof: import("../core/types.js").RawSourceRecoveryProof,
  ) {
    return this.engine.resumeRawSource(entityId, spaceId, sourceId, expectedAttemptId, proof,
      (replay) => this.runRawSourceReplay(replay));
  }

  /** Read-only startup/timeout scan; it never claims or mutates a source. */
  async listRawSourceRecoveryCandidates(
    context: TurnContext,
    staleAfterMs: number,
  ): Promise<Array<{ sourceId: string; spaceId: string; status: string; attemptId: string; updatedAt: number; reason: string }>> {
    const document = await this.engine.openSnapshot(context);
    return listRawSourceRecoveryCandidates(document, resolveNarrativeSpaceId(document, context.narrativeSpaceId), this.now(), staleAfterMs);
  }

  /** Read-only startup/timeout scan for abandoned Segment consolidation attempts. */
  async listConsolidationRecoveryCandidates(
    context: TurnContext,
    staleAfterMs: number,
  ): Promise<Array<{ segmentId: string; spaceId: string; status: string; attemptId: string; updatedAt: number; reason: string }>> {
    if (!Number.isFinite(staleAfterMs) || staleAfterMs < 0) {
      throw new InvalidMemoryOperationError("staleAfterMs must be a non-negative finite number");
    }
    const document = await this.engine.openSnapshot(context);
    const spaceId = resolveNarrativeSpaceId(document, context.narrativeSpaceId);
    const state = getNarrativeState(document, spaceId);
    return state.segments.flatMap((segment) => {
      const attempt = segment.consolidationAttempt;
      if (segment.status !== "consolidating" || attempt === undefined) return [];
      const staleProcessing = attempt.status === "processing" && this.now() - attempt.updatedAt >= staleAfterMs;
      const unknown = attempt.status === "unknown";
      if (!staleProcessing && !unknown) return [];
      return [{ segmentId: segment.id, spaceId, status: attempt.status, attemptId: attempt.attemptId,
        updatedAt: attempt.updatedAt, reason: unknown ? "explicit_readback_required" : "processing_attempt_is_stale" }];
    });
  }

  private async runRawSourceReplay(replay: RawSourceReplayContext): Promise<RawSourceReplayExecution> {
    const space = getNarrativeSpace(replay.document, replay.spaceId);
    if (space.status !== "active") return { status: "blocked" };
    if (replay.source.origin.protocolId !== space.protocolId ||
        replay.source.origin.protocolVersion !== space.protocolVersion) return { status: "blocked" };
    const orderedUnits = [...replay.units].sort((left, right) =>
      Number(left.metadata?.chunkIndex ?? 0) - Number(right.metadata?.chunkIndex ?? 0));
    const content = orderedUnits.map((unit) => unit.content).join("");
    const unitsById = new Map(replay.document.units.map((unit) => [unit.id, unit]));
    // Transcript references are provenance, not optional prompt decoration.
    // Never silently replace an unavailable referenced message with an empty
    // string, which would let replay understand a different conversation.
    for (const reference of replay.source.transcriptRefs) {
      for (const unitId of reference.sourceIds) {
        const unit = unitsById.get(unitId);
        if (unit === undefined || unit.level !== "raw" || unit.status !== "active" ||
            !unit.sourceIds.includes(reference.messageId)) {
          return { status: "blocked" };
        }
      }
    }
    const context: TurnContext = {
      entityId: replay.document.entityId,
      sessionId: replay.source.origin.sessionId,
      turnId: replay.attemptTurnId,
      application: replay.source.origin.application,
      purpose: "reflect",
      narrativeSpaceId: replay.spaceId,
      narrativeProtocolId: space.protocolId,
      narrativeProtocolVersion: space.protocolVersion,
      ...(replay.source.origin.taskId === undefined ? {} : { taskId: replay.source.origin.taskId }),
      now: this.now(),
    };
    const observation: Observation = {
      id: replay.source.sourceId,
      role: replay.source.origin.role,
      kind: replay.source.origin.kind,
      content,
      timestamp: replay.source.origin.timestamp,
      context,
    };
    const transcript = {
      messages: replay.source.transcriptRefs.map((ref) => ({
        messageId: ref.messageId,
        role: ref.role,
        text: ref.sourceIds.map((sourceId) => unitsById.get(sourceId)?.content ?? "").join(""),
        sourceIds: [...ref.sourceIds],
        timestamp: replay.source.origin.timestamp,
      })),
      visibleSourceIds: [...new Set(replay.source.transcriptRefs.flatMap((ref) => ref.sourceIds))],
    };
    const cognition = await this.protocol.understand({
      kind: "current_signal",
      signal: undefined,
      document: projectNarrativeSpace(replay.document, replay.spaceId),
      observation,
      transcript,
      discloseEvidence: async (sourceIds) => (await this.engine.expandStoredEvidence(replay.document, sourceIds)).units,
    });
    if (cognition.kind !== "current_signal" || cognition.decision.diagnostics?.status === "failed") {
      return { status: "failed_safe" };
    }
    const decision = cognition.decision;
    normalizeFormationEffects(decision);
    finalizePendingOperations(decision);
    resolveProtocolWriteConflicts(decision, replay.spaceId, (command) => command.op === "correct" ? [command.unitId] :
      command.selector.ids ?? this.engine.forget(this.engine.cloneDocument(replay.document), command.selector).deletedUnitIds);
    if ((decision.pendingClarifications?.length ?? 0) > 0 || decision.clarification !== undefined ||
        decision.memoryOperationResult?.status === "needs_clarification") return { status: "partial" };
    // These outputs require a host interaction or a separate routing/candidate
    // authorization.  D-A does not guess that authorization during Raw
    // replay; it leaves the source as a durable stop point for a later stage.
    if (decision.pendingCandidate !== undefined || decision.review !== undefined ||
        decision.linkedTask !== undefined || decision.transition !== undefined && decision.transition.kind !== "stay") {
      return { status: "blocked" };
    }
    validateProtocolEffectOwners(decision);
    const allPatches = [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])];
    if (allPatches.some((patch) => ["upsert_task", "set_focus", "upsert_segment", "publish_checkpoint",
      "unpublish_checkpoint", "remove_checkpoint", "upsert_task_relation"].includes(patch.op))) {
      return { status: "blocked" };
    }
    const patches = bindNarrativePatches(allPatches, replay.spaceId);
    const commands = [...(decision.commands ?? [])];
    return {
      status: "integrated",
      resultRef: replay.attemptTurnId,
      commit: (document) => {
        const liveSpace = getNarrativeSpace(document, replay.spaceId);
        if (liveSpace.protocolId !== space.protocolId || liveSpace.protocolVersion !== space.protocolVersion) {
          throw new InvalidMemoryOperationError("Replay protocol identity changed before commit");
        }
        const liveSource = document.rawSources.find((entry) => entry.sourceId === replay.source.sourceId);
        if (liveSource === undefined || JSON.stringify(liveSource.rawUnitIds) !== JSON.stringify(replay.source.rawUnitIds) ||
            liveSource.sourceHash !== replay.source.sourceHash) {
          throw new InvalidMemoryOperationError("Replay source changed before commit");
        }
        this.engine.applyPatches(document, patches);
        this.engine.applyCommands(document, commands);
        const session = getOrCreateSession(document, replay.source.origin.sessionId);
        saveTurnRecord(session, {
          turnId: replay.attemptTurnId,
          userMessageId: replay.source.sourceId,
          purpose: "memory_formation",
          narrativeSpaceId: replay.spaceId,
          sourceIds: [...replay.source.rawUnitIds],
          frameSnapshot: [],
          status: "finished",
          lifecycle: { outcome: "completed", cause: "unknown", observedAt: this.now(), commitStatus: "committed" },
          createdAt: this.now(),
          finishedAt: this.now(),
        });
      },
    };
  }

  async abortTurn(prepared: PreparedTurn, error: unknown): Promise<void> {
    if (this.supersededPreparations.has(prepared)) throw new TurnCancelledError("Preparation was replaced by a same-turn refresh");
    const execution = this.executions.get(prepared.context.sessionId);
    if (execution?.controller.signal === prepared.signal) this.invalidateSession(prepared.context.sessionId, false, error);
    await this.engine.update(prepared.context.entityId, (document) => {
      const session = getOrCreateSession(document, prepared.context.sessionId);
      const existing = findTurnRecord(
        session,
        prepared.userObservationId,
        prepared.context.narrativeSpaceId,
      );
      if (existing?.status === "finished") throw unchangedTurnState;
      const lifecycle = terminatedLifecycle(error, this.now());
      if (existing?.status === "aborted" && ((existing.lifecycle?.cause ?? "unknown") !== "unknown" || lifecycle.cause === "unknown")) throw unchangedTurnState;
      this.engine.applyPatches(document, [{
        op: "save_turn",
        sessionId: prepared.context.sessionId,
        turn: { ...turnRecord(prepared, "aborted", existing?.createdAt, this.now()), lifecycle,
          sourceIds: unique([...(existing?.sourceIds ?? []), ...prepared.sourceIds]) },
      }]);
      const recovery = session.preparations?.find((entry) =>
        entry.userMessageId === prepared.userObservationId && entry.spaceId === prepared.context.narrativeSpaceId,
      );
      if (recovery !== undefined) {
        const receipt = recovery.operationResult === undefined ? prepared.decision.memoryOperationResult : decodeRecovery<MemoryOperationResult>(recovery.operationResult);
        if (receipt !== undefined) recovery.operationResult = encodeRecovery(settleOperationResult({ ...receipt,
          status: lifecycle.outcome === "failed" ? "failed" : "denied", reasonCode: `host_${lifecycle.outcome}`,
          reason: "Host execution terminated before memory commit." }, lifecycle.outcome === "failed" ? "failed" : "denied",
          `host_${lifecycle.outcome}`, "Host execution terminated before memory commit.", "turn_persistence"));
        settleClarificationClaim(session, recovery, preservesClarificationTransfer(recovery, error) ? "invalidated" : "cancelled");
        clearPendingTurnEffects(recovery, preservesClarificationTransfer(recovery, error));
      }
    }).catch(ignoreUnchangedTurnState);
    this.preparedTurns.delete(turnKey(
      prepared.context.sessionId,
      prepared.userObservationId,
      prepared.context.narrativeSpaceId,
    ));
    this.preparationInputs.delete(turnKey(prepared.context.sessionId, prepared.userObservationId, prepared.context.narrativeSpaceId));
    if (this.currentTurns.get(prepared.context.sessionId) === prepared) {
      this.currentTurns.delete(prepared.context.sessionId);
    }
  }

  getPreparedTurn(
    sessionId: string,
    messageId: string,
    narrativeSpaceId?: string,
  ): Promise<PreparedTurn> | undefined {
    return this.preparedTurns.get(turnKey(sessionId, messageId, narrativeSpaceId));
  }

  async awaitPendingCommit(sessionId: string): Promise<void> {
    await this.pendingCommits.get(sessionId);
  }

  async awaitConsolidation(segmentId: string): Promise<void> {
    await Promise.all([...this.pendingConsolidations].filter(([key]) => JSON.parse(key)[2] === segmentId).map(([, pending]) => pending));
  }

  async recordObservation(prepared: PreparedTurn, observation: Observation): Promise<string[]> {
    const sourceIds = await this.engine.update(prepared.context.entityId, (document) => {
      const eventId = `observation:${observation.id}`;
      if (!this.engine.markEventProcessed(document, eventId, this.processedEventLimit)) return [];
      return this.engine.appendObservation(document, {
        ...observation,
        context: prepared.purpose === "task" && prepared.taskId !== undefined &&
          getNarrativeState(document, prepared.context.narrativeSpaceId).tasks.some((task) => task.id === prepared.taskId)
          ? { ...observation.context, taskId: prepared.taskId }
          : omitTaskContext(observation.context),
      }).map((unit) => unit.id);
    });
    // Fact persistence is independent of semantic advancement. Cancellation during
    // file I/O must not publish the segment/turn updates alongside these facts.
    if (sourceIds.length === 0 || prepared.signal?.aborted) return sourceIds;
    try {
      await this.updateTurn(prepared, (document) => {
        const narrative = getNarrativeState(document, prepared.context.narrativeSpaceId);
        const segment = prepared.purpose === "task" && prepared.routingEffects === undefined
          ? narrative.segments.find((candidate) => candidate.id === prepared.segmentId)
          : undefined;
        if (segment !== undefined) {
          this.engine.applyPatches(document, bindNarrativePatches([{
            op: "upsert_segment",
            segment: {
              ...segment,
              sourceIds: unique([...segment.sourceIds, ...sourceIds]),
              updatedAt: this.now(),
            },
          }], prepared.context.narrativeSpaceId ?? document.defaultNarrativeSpaceId));
        }
        const session = getOrCreateSession(document, prepared.context.sessionId);
        const turn = findTurnRecord(
          session,
          prepared.userObservationId,
          prepared.context.narrativeSpaceId,
        );
        if (turn !== undefined) {
          this.engine.applyPatches(document, [{
            op: "save_turn",
            sessionId: prepared.context.sessionId,
            turn: { ...turn, sourceIds: unique([...turn.sourceIds, ...sourceIds]) },
          }]);
        }
      });
    } catch (error: unknown) {
      if (!(error instanceof TurnCancelledError) && !prepared.signal?.aborted) throw error;
    }
    return sourceIds;
  }

  async closeSegment(
    prepared: PreparedTurn,
    status: "suspended" | "completed" | "compressed" = "completed",
  ): Promise<string | undefined> {
    if (!isTaskPrepared(prepared)) return undefined;
    const frozen = await this.updateTurn(prepared, (document) => {
      const session = getOrCreateSession(document, prepared.context.sessionId);
      if (findTurnRecord(session, prepared.userObservationId, prepared.context.narrativeSpaceId)?.status !== "finished") {
        throw new InvalidMemoryOperationError("Only a successfully committed turn can close its segment");
      }
      const narrative = getNarrativeState(document, prepared.context.narrativeSpaceId);
      const segment = narrative.segments.find((candidate) => candidate.id === prepared.segmentId);
      if (segment === undefined || segment.status !== "active") return undefined;
      const result = freezeSegment(segment, prepared.context.turnId, this.now());
      this.engine.applyPatches(document, [{
        op: "upsert_segment",
        spaceId: prepared.context.narrativeSpaceId,
        segment: result,
      }]);
      if (status === "completed") {
        const task = narrative.tasks.find((candidate) => candidate.id === prepared.taskId);
        if (task !== undefined) {
          this.engine.applyPatches(document, [{
            op: "upsert_task",
            spaceId: prepared.context.narrativeSpaceId,
            task: { ...task, status: "completed", activeSegmentId: undefined, updatedAt: this.now() },
          }]);
        }
      }
      return result;
    }, true);
    if (frozen === undefined) return undefined;
    this.scheduleConsolidation(
      { ...prepared.context, now: this.now() },
      frozen,
      status,
    );
    return frozen.id;
  }

  async closeSessionSegment(
    context: TurnContext,
    status: "suspended" | "completed" | "compressed" = "suspended",
  ): Promise<string | undefined> {
    const execution = this.executions.get(context.sessionId);
    if (execution !== undefined) await this.abortInput(execution.input, "Session boundary");
    await this.awaitPendingCommit(context.sessionId);
    const result = await this.engine.update(context.entityId, (document) => {
      const narrative = getNarrativeState(document, context.narrativeSpaceId);
      const session = document.sessions.find((candidate) => candidate.sessionId === context.sessionId);
      const segment = session?.activeSegmentId === undefined
        ? undefined
        : narrative.segments.find((candidate) => candidate.id === session.activeSegmentId);
      if (session === undefined || segment === undefined || segment.status !== "active") throw unchangedTurnState;
      const completed = session.turns.filter((turn) => turn.segmentId === segment.id && turn.status === "finished");
      const lastTurn = completed.at(-1);
      if (lastTurn === undefined) throw unchangedTurnState;
      const endTurnId = lastTurn.turnId;
      const frozen = freezeSegment(segment, endTurnId, this.now());
      const unfinishedSources = new Set(session.turns.filter((turn) => turn.segmentId === segment.id && turn.status !== "finished")
        .flatMap((turn) => turn.sourceIds));
      frozen.sourceIds = frozen.sourceIds.filter((id) => !unfinishedSources.has(id));
      const task = narrative.tasks.find((candidate) => candidate.id === segment.taskId);
      this.engine.applyPatches(document, [{
        op: "upsert_segment",
        spaceId: context.narrativeSpaceId,
        segment: frozen,
      }]);
      return {
        frozen,
        context: {
          ...context,
          turnId: endTurnId,
          taskId: segment.taskId,
          application: task?.application ?? context.application,
          now: this.now(),
        },
      };
    }).catch(ignoreUnchangedTurnState);
    if (result === undefined) return undefined;
    this.scheduleConsolidation(result.context, result.frozen, status);
    return result.frozen.id;
  }

  async rotateEpoch(prepared: PreparedTurn): Promise<PreparedTurn> {
    if (!isTaskPrepared(prepared)) return prepared;
    this.assertExecution(prepared);
    const input = this.executions.get(prepared.context.sessionId)!.input;
    const next = await this.updateTurn(prepared, (live) => {
      const record = findTurnRecord(getOrCreateSession(live, prepared.context.sessionId), prepared.userObservationId,
        prepared.context.narrativeSpaceId);
      if (record?.status !== "prepared" || record.recovery?.hash !== finishRecovery(prepared).hash) {
        throw new InvalidMemoryOperationError("Epoch rotation requires the current executable preparation");
      }
      const document = this.engine.cloneDocument(live);
      if (prepared.routingEffects !== undefined) applyRoutingEffects(this.engine, document, prepared.routingEffects);
      const spaceId = resolveNarrativeSpaceId(document, prepared.context.narrativeSpaceId);
      validateProtocolPreconditions(document, spaceId, prepared.protocolPreconditions ?? []);
      const narrative = getNarrativeState(document, spaceId);
      const task = narrative.tasks.find((candidate) => candidate.id === prepared.taskId);
      // Profile turns have no narrative Task to rotate.
      if (task === undefined) return prepared;
      const epochId = `epoch_${hashContent(`${task.id}\0compress\0${prepared.epochId}`).slice(0, 24)}`;
      task.epochId = epochId;
      const session = getOrCreateSession(document, prepared.context.sessionId);
      session.epochId = epochId;
      const previous = prepared.routingEffects;
      const routingEffects = captureRoutingEffects(live, document, input.context, prepared.userObservationId, {
        taskIds: previous?.access.map((entry) => entry.taskId) ?? [task.id],
        relationIds: previous?.relations.map((entry) => entry.id) ?? [],
      }, previous?.frozenSegmentId);
      const withEpoch = (patches: MemoryPatch[]) => patches.map((patch): MemoryPatch =>
        patch.op === "upsert_task" && patch.task.id === task.id ? { ...patch, task: { ...patch.task, epochId } } : patch);
      const immediatePatches = withEpoch(prepared.immediatePatches ?? []);
      const stagedPatches = withEpoch(prepared.stagedPatches);
      const working = this.engine.cloneDocument(document);
      this.engine.applyPatches(working, rebaseNarrativePatches(working, immediatePatches, spaceId));
      this.engine.applyCommands(working, prepared.stagedCommands ?? []);
      this.engine.applyPatches(working, stagedPatches);
      const recaptured = captureProtocolPreconditions(document, working);
      const preconditionKey = (entry: ProtocolPrecondition) => JSON.stringify([entry.spaceId, entry.collection, entry.id]);
      const recapturedKeys = new Set(recaptured.map(preconditionKey));
      const rotated: PreparedTurn = { ...prepared, epochId, routingEffects, immediatePatches, stagedPatches,
        // Untouched formation sources still constrain the effect after compaction.
        protocolPreconditions: [...recaptured, ...(prepared.protocolPreconditions ?? [])
          .filter((entry) => !recapturedKeys.has(preconditionKey(entry)))] };
      this.savedPreparation(prepared, live).routingEffects = encodeRecovery(routingEffects);
      record.epochId = epochId;
      record.recovery = finishRecovery(rotated);
      return rotated;
    });
    this.currentTurns.set(prepared.context.sessionId, next);
    this.preparedTurns.set(turnKey(prepared.context.sessionId, prepared.userObservationId, prepared.context.narrativeSpaceId), Promise.resolve(next));
    return next;
  }

  async recordPromptInjection(
    prepared: PreparedTurn,
    input: {
      invocationId?: string;
      visibilityKey?: string;
      frameIds: string[];
      promptHash: string;
      estimatedTokens: number;
      visibleTaskIds?: string[];
      contextTaskIds?: string[];
      historyTaskIds?: string[];
      messageProjection?: {
        inputMessageIds: string[];
        projectedMessageIds: string[];
        removedMessageIds: string[];
      };
      memoryRead?: InvocationMemoryRead;
    },
  ): Promise<void> {
    const identity = input.invocationId ?? "legacy-turn";
    const record: RuntimeAuditRecord = {
      id: auditId(prepared.context.sessionId, prepared.context.turnId, "prompt", identity),
      kind: "prompt_injection",
      status: "ok",
      sessionId: prepared.context.sessionId,
      turnId: prepared.context.turnId,
      ...(input.invocationId === undefined ? {} : { invocationId: input.invocationId }),
      ...(prepared.taskId === undefined ? {} : { taskId: prepared.taskId }),
      ...(prepared.segmentId === undefined ? {} : { segmentId: prepared.segmentId }),
      epochId: prepared.epochId,
      ...(input.visibilityKey === undefined ? {} : { visibilityKey: input.visibilityKey }),
      ...((input.memoryRead?.actorId ?? prepared.context.actorId) === undefined
        ? {}
        : { actorId: input.memoryRead?.actorId ?? prepared.context.actorId }),
      ...((input.memoryRead?.actorKind ?? prepared.context.actorKind) === undefined
        ? {}
        : { actorKind: input.memoryRead?.actorKind ?? prepared.context.actorKind }),
      ...(prepared.context.narrativeSpaceId === undefined
        ? {}
        : { narrativeSpaceId: prepared.context.narrativeSpaceId }),
      frameIds: [...input.frameIds],
      visibleTaskIds: [...(input.visibleTaskIds ?? prepared.visibility.visibleTaskIds)],
      contextTaskIds: [...(input.contextTaskIds ?? prepared.visibility.contextTaskIds)],
      historyTaskIds: [...(input.historyTaskIds ?? prepared.visibility.historyTaskIds)],
      memoryUnitIds: prepared.view.evidence.map((unit) => unit.id),
      ...(input.messageProjection === undefined ? {} : {
        messageProjection: {
          inputMessageIds: [...input.messageProjection.inputMessageIds],
          projectedMessageIds: [...input.messageProjection.projectedMessageIds],
          removedMessageIds: [...input.messageProjection.removedMessageIds],
        },
      }),
      promptHash: input.promptHash,
      estimatedTokens: input.estimatedTokens,
      ...(input.memoryRead === undefined
        ? {}
        : { memoryRead: updateInvocationMemoryReadDisclosure(input.memoryRead, input.frameIds) }),
      timestamp: this.now(),
      metadata: { sampleCount: 1, firstPromptHash: input.promptHash },
    };
    await this.engine.update(prepared.context.entityId, (document) => {
      this.engine.applyPatches(document, [{ op: "append_audit", record }]);
    });
  }

  private async prepareTurnInternal(input: TurnInput,
    progress: { phase: TurnPreparationPhase; spaceId?: string; contextTaskId?: string }): Promise<PreparedTurn> {
    if (input.context.entityId !== input.userObservation.context.entityId ||
      input.context.sessionId !== input.userObservation.context.sessionId ||
      input.context.turnId !== input.userObservation.context.turnId) {
      throw new InvalidMemoryOperationError("Observation and preparation must have the same owner and turn identity");
    }
    const suppliedOrigin = input.userObservation.metadata?.clarificationOrigin as ClarificationOrigin | undefined;
    if (suppliedOrigin !== undefined) {
      // Reject non-owner retrieval resolutions before opening or mutating the
      // session. Legacy shapes are adapted only by the protocol boundary.
      const target = parseAuthenticatedClarificationOriginTarget(suppliedOrigin.target);
      input.userObservation = { ...input.userObservation, metadata: {
        ...input.userObservation.metadata, clarificationOrigin: { ...suppliedOrigin, target },
      } };
    }
    // Provision the requested protocol space before the first transactional update.
    // New entities start with only the default plain space; without this open step,
    // a non-default protocol such as DDP fails before its first LLM call.
    await this.engine.open(input.context);
    progress.phase = "await_commit";
    await this.awaitPendingCommit(input.context.sessionId);
    progress.phase = "save_observation";
    const eventId = `observation:${input.userObservation.id}`;
    const snapshot = await this.updateTurn(input, (document) => {
      const spaceId = resolveNarrativeSpaceId(document, input.context.narrativeSpaceId);
      const space = getNarrativeSpace(document, spaceId);
      const session = getOrCreateSession(document, input.context.sessionId);
      validateClarificationAnswer(document, input);
      const savedPreparation = session.preparations?.find((entry) =>
        entry.userMessageId === input.userObservation.id && entry.spaceId === spaceId,
      );
      const existing = findTurnRecord(session, input.userObservation.id, spaceId);
      if (existing?.status === "finished" || existing?.status === "aborted") {
        throw new InvalidMemoryOperationError("A terminal turn cannot be prepared again");
      }
      if (savedPreparation !== undefined) preparationRecord(document, input);
      else {
        const origin = input.userObservation.metadata?.clarificationOrigin as ClarificationOrigin | undefined;
        const parent = origin === undefined ? undefined : session.preparations?.find((entry) =>
          entry.userMessageId === origin.requestId && entry.spaceId === spaceId);
        // A validated answer can carry the profile prompt's synthetic Task.
        // Keep the parent's proven absence of a real Task, rather than promote
        // that presentation identifier into the answer's authorization baseline.
        const profileAnswer = origin?.context.taskId === `profile:${input.context.sessionId}` &&
          parent !== undefined && parent.initialTaskId === undefined && parent.routingEffects === undefined;
        const initialTaskId = profileAnswer ? undefined : input.context.taskId ??
          (session.narrativeSpaceId === spaceId ? session.focus.currentThreadId ?? session.currentTaskId : undefined);
        (session.preparations ??= []).push({
          userMessageId: input.userObservation.id, turnId: input.context.turnId,
          spaceId, protocolId: space.protocolId, protocolVersion: space.protocolVersion,
          inputHash: inputFingerprint(input, spaceId), sourceIds: [],
          ...(initialTaskId === undefined ? {} : { initialTaskId }),
        });
        session.preparationHead = { userMessageId: input.userObservation.id, spaceId };
      }
      const recovery = preparationRecord(document, input);
      if (savedPreparation === undefined) {
        const origin = input.userObservation.metadata?.clarificationOrigin as ClarificationOrigin | undefined;
        const previous = origin === undefined ? undefined : session.preparations?.find((entry) =>
          entry.userMessageId === origin.requestId && entry.spaceId === spaceId);
        if (previous?.clarification?.effects !== undefined && previous.clarification.transfer?.status === "available") {
          assertTransferIdentity(previous);
          const continuation = decodeOperationContinuation(decodeRecovery<OperationContinuation>(previous.clarification.effects), "clarification.effects");
          if (continuation.routingEffects !== undefined) continuation.routingEffects = {
            ...continuation.routingEffects, context: { ...input.context, narrativeSpaceId: spaceId },
            userObservationId: input.userObservation.id,
          };
          recovery.continuation = encodeRecovery(continuation);
          recovery.routing = continuation.routing;
          recovery.linked = continuation.linked;
          if (continuation.routingEffects !== undefined) recovery.routingEffects = encodeRecovery(continuation.routingEffects);
          previous.clarification.transfer = { status: "claimed", packageHash: previous.clarification.effects.hash,
            parentTurnId: previous.turnId, parentInputHash: previous.inputHash,
            entryIds: (continuation.operationOutcomes ?? []).map((entry) => entry.entryId).sort(),
            claimedBy: { userMessageId: input.userObservation.id, spaceId, turnId: recovery.turnId,
              inputHash: recovery.inputHash, continuationHash: recovery.continuation.hash } };
        } else if (previous?.clarification?.effects !== undefined) {
          throw new InvalidMemoryOperationError("Clarification continuation was already claimed or cancelled");
        }
      }
      let rawSourceIds: string[] = [];
      if (savedPreparation !== undefined) {
        rawSourceIds = [...recovery.sourceIds];
      } else if (this.engine.markEventProcessed(document, eventId, this.processedEventLimit)) {
        rawSourceIds = this.engine.appendObservation(document, input.userObservation).map((unit) => unit.id);
      } else {
        rawSourceIds = document.units
          .filter((unit) => unit.level === "raw" && unit.sourceIds.includes(input.userObservation.id) &&
            unit.sessionId === input.context.sessionId && unit.turnId === input.context.turnId)
          .map((unit) => unit.id);
        if (rawSourceIds.length === 0) throw new InvalidMemoryOperationError("Observation ID is already owned by another turn");
      }
      if (recovery.continuation !== undefined) {
        const retained = decodeOperationContinuation(decodeRecovery<OperationContinuation>(recovery.continuation), "recovery.continuation").sourceIds;
        rawSourceIds = [...new Set([...retained, ...rawSourceIds])];
      }
      recovery.sourceIds = [...rawSourceIds];
      return {
        document: this.engine.cloneDocument(document),
        existing: existing?.lifecycle?.cause === "preparation_failure" && existing.recovery === undefined ? undefined : existing,
        rawSourceIds,
        spaceId,
        mode: space.mode,
        recovery: structuredClone(recovery),
      };
    });

    // Diagnostic provenance only. Freeze the pre-understanding context already
    // saved by the existing recovery record; never infer the operation target
    // from whatever Session focus happens to exist when an async call fails.
    progress.spaceId = snapshot.spaceId;
    progress.contextTaskId = snapshot.recovery.initialTaskId;
    input = {
      ...input,
      context: { ...input.context, narrativeSpaceId: snapshot.spaceId },
      userObservation: {
        ...input.userObservation,
        context: { ...input.userObservation.context, narrativeSpaceId: snapshot.spaceId },
      },
    };

    if (snapshot.existing?.status === "prepared") {
      const temporary = await this.routingDocument(input);
      const savedDecision = snapshot.recovery.groundedDecision ?? snapshot.recovery.decision;
      if (savedDecision !== undefined) {
        await this.restoreDecision(temporary, decodeRecovery<StoredDecision>(savedDecision));
      }
      const restored = restoredPrepared(input, snapshot.existing);
      await this.updateTurn(input, (document) => {
        const session = getOrCreateSession(document, input.context.sessionId);
        const turn = findTurnRecord(session, input.userObservation.id, snapshot.spaceId);
        if (turn?.lifecycle?.cause === "preparation_failure") turn.lifecycle = {
          outcome: "unknown", cause: "unknown", observedAt: this.now(), commitStatus: "prepared",
        };
      });
      return restored;
    }

    // Understanding sees the requested space, while the persisted baseline is
    // kept intact for the eventual commit (including a failed space switch).
    const signalDocument = snapshot.recovery.routingEffects === undefined ? this.engine.cloneDocument(snapshot.document) : await this.routingDocument(input);
    this.engine.applyPatches(signalDocument, expirePendingProbeRecords(
      getNarrativeState(signalDocument, snapshot.spaceId), input.context.now,
    ).map((probe): MemoryPatch => ({ op: "upsert_probe", spaceId: snapshot.spaceId, probe })));
    const signalSession = getOrCreateSession(signalDocument, input.context.sessionId);
    if (signalSession.narrativeSpaceId !== snapshot.spaceId) {
      signalSession.narrativeSpaceId = snapshot.spaceId;
      signalSession.currentTaskId = undefined;
      signalSession.activeSegmentId = undefined;
      signalSession.epochId = undefined;
      signalSession.focus = { currentRole: "mainline" };
    }
    const protocolInput: ProtocolCurrentSignalInput = {
      signal: input.signal,
      kind: "current_signal",
      document: projectNarrativeSpace(signalDocument, snapshot.spaceId),
      observation: input.userObservation,
      transcript: input.transcript,
      discloseEvidence: async (sourceIds) =>
        (await this.engine.expandStoredEvidence(snapshot.document, sourceIds)).units,
    };
    progress.phase = "understand";
    let decision: ProtocolDecision;
    if (snapshot.recovery.decision !== undefined) {
      decision = await this.restoreDecision(snapshot.document, decodeRecovery<StoredDecision>(snapshot.recovery.decision));
    } else {
      const cognition = await this.protocol.understand(protocolInput);
      this.assertExecution(input);
      if (cognition.kind !== "current_signal") throw new Error("Protocol returned the wrong cognition result");
      progress.phase = "resolve_references";
      decision = this.resolveNaturalTaskReferences(signalDocument, input, cognition.decision);
      // Legacy custom protocol output is adapted once, before persistence,
      // continuation merging and any routing/projection consume this decision.
      normalizeFormationEffects(decision);
      decision = this.preserveFormationAnswerTaskBoundary(decision, input);
      if (snapshot.recovery.continuation !== undefined) {
        const continuation = decodeOperationContinuation(decodeRecovery<OperationContinuation>(snapshot.recovery.continuation), "recovery.continuation");
        const previous = restoreOperationContinuation(continuation);
        decision = mergeOperationContinuation(previous, decision);
      }
      await this.updateTurn(input, (document) => {
        const recovery = preparationRecord(document, input);
        recovery.decision = encodeRecovery(storeDecision(decision));
        this.persistDecisionTrace(recovery, decision);
      });
    }

    if (decision.diagnostics?.status === "failed") {
      await this.updateTurn(input, (document) => {
        // Keep the diagnostic trace, but let an authorized retry understand anew.
        delete preparationRecord(document, input).decision;
      });
      await this.appendAuditRecords(input.context.entityId, auditFromDiagnostics(input.context, decision.diagnostics, this.now()));
      const error = new Error("Current signal understanding is unavailable");
      error.name = decision.diagnostics.errorType ?? "Error";
      throw preparationError(error, {
        phase: "understand", sessionId: input.context.sessionId, turnId: input.context.turnId,
        userObservationId: input.userObservation.id, spaceId: snapshot.spaceId,
      });
    }

    // Reconcile compiler ownership before routing/projection or provisional
    // application. Custom protocol entrances use the same preparation contract.
    resolveProtocolWriteConflicts(decision, snapshot.spaceId, (command) => command.op === "correct" ? [command.unitId] :
      command.selector.ids ?? this.engine.forget(this.engine.cloneDocument(snapshot.document), command.selector).deletedUnitIds);
    finalizePendingOperations(decision);
    const clarificationOrigin = input.userObservation.metadata?.clarificationOrigin as ClarificationOrigin | undefined;
    if (clarificationOrigin !== undefined &&
        decision.operationOutcomes === undefined &&
        !("kind" in clarificationOrigin.target && clarificationOrigin.target.kind === "operations")) {
      const target = clarificationOrigin.target;
      const formationContinuation = "kind" in target && target.kind === "formation";
      const operationContinuation = "kind" in target && target.kind === "operation";
      if (operationContinuation ? decision.linkedTask !== undefined ||
          decision.transition !== undefined && decision.transition.kind !== "stay" :
          formationContinuation ? decision.review !== undefined ||
          decision.linkedTask !== undefined || (decision.commands?.length ?? 0) > 0 ||
          decision.transition !== undefined && decision.transition.kind !== "stay" :
          "action" in target && target.action !== undefined ? decision.candidateDecision?.action !== target.action : decision.review === undefined) {
        throw new InvalidMemoryOperationError("Unresolved clarification cannot authorize another operation or ordinary Task routing");
      }
      if (formationContinuation && decision.candidateDecision === undefined) {
        // An answer resumes formation, never the quoted business operation.
        await this.settleCandidateFormation(input, decision, input.context, progress, await this.engine.openSnapshot(input.context));
        return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress, true);
      }
      if (operationContinuation && decision.candidateDecision === undefined && decision.review === undefined) {
        await this.settleCandidateFormation(input, decision, input.context, progress, snapshot.document);
        return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress, true);
      }
    }
    const exactCandidate = this.indexedCandidateDecision(decision);
    if (decision.operationOutcomes !== undefined ? exactCandidate !== undefined : decision.candidateDecision !== undefined) {
      await this.prepareCandidateDecision(input, decision, exactCandidate);
      return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress);
    }

    const memoryOnlyOperation = decision.operationOutcomes !== undefined
      ? decision.operationOutcomes.some((entry) => entry.kind === "clarification" || entry.kind === "lifecycle" ||
          entry.kind === "role" && ["confirm", "reject"].includes(entry.action))
      : decision.clarification !== undefined || decision.candidateDecision !== undefined || decision.candidateFormation?.lifecycle !== undefined;
    if (snapshot.recovery.routing === undefined && memoryOnlyOperation &&
        !decision.operationOutcomes?.some((entry) => entry.kind === "task" && entry.effectKeys.length > 0) &&
        decision.linkedTask === undefined) {
      await this.settleCandidateFormation(input, decision, input.context, progress, snapshot.document);
      return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress, true);
    }

    if (decision.review !== undefined) {
      return this.prepareMemoryReview(input, decision, snapshot.rawSourceIds, progress);
    }

    if (snapshot.mode === "profile") {
      await this.settleCandidateFormation(input, decision, input.context, progress, await this.engine.openSnapshot(input.context));
      return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress);
    }

    if (decision.operationOutcomes?.some((entry) => entry.kind === "task" && entry.reasonCode === "routing_unresolved") ||
        (decision.operationOutcomes === undefined ? decision.candidateFormation?.status === "needs_clarification" :
          (decision.pendingClarifications?.length ?? 0) > 0) &&
        !decision.operationOutcomes?.some((entry) => entry.kind === "task" && entry.effectKeys.length > 0)) {
      // With no accepted routing operation, a memory-only question keeps the
      // established focus. A separately accepted new Task uses normal routing
      // below; unresolved role formation must neither erase nor reject it.
      await this.settleCandidateFormation(input, decision, input.context, progress, snapshot.document);
      return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress, true);
    }

    const memoryAnswerTarget = (input.userObservation.metadata?.clarificationOrigin as {
      target?: { kind?: string; action?: string };
    } | undefined)?.target;
    if (memoryAnswerTarget?.kind === "formation" || ["confirm", "reject"].includes(memoryAnswerTarget?.action ?? "")) {
      await this.settleCandidateFormation(input, decision, input.context, progress, snapshot.document);
      return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress, true);
    }

    // Absence is part of the saved baseline; do not substitute the routed focus on retry.
    const initialGroundingTaskId = snapshot.recovery.initialTaskId;
    progress.phase = "route";
    const routing = await this.applyRouting(input, decision, snapshot.rawSourceIds);
    const taskOutcome = decision.operationOutcomes?.find((entry) => entry.kind === "task");
    if (taskOutcome !== undefined) {
      const routed = taskOutcome.purpose === "support" || taskOutcome.effectKeys.length > 0 ||
        decision.transition?.toTaskId === routing.task.id ||
        taskOutcome.action === "resume" && decision.transition?.toTaskId === routing.task.id;
      taskOutcome.status = routed ? "prepared" : "denied";
      taskOutcome.reasonCode = routed ? "routing_verified" : "routing_not_accepted";
      taskOutcome.reason = routed ? "The selected Task was verified in the provisional routing transaction; commit still requires host success." :
        "The requested routing action was not accepted; the existing focus is not proof that it happened.";
      taskOutcome.refs = [{ kind: "task", id: routing.task.id, change:
        getNarrativeState(snapshot.document, snapshot.spaceId).tasks.some((task) => task.id === routing.task.id) ? "unchanged" : "created" }];
    }
    this.assertExecution(input);
    const routedContext: TurnContext = {
      ...input.context,
      taskId: routing.task.id,
    };
    let persisted = await this.routingDocument(input);
    progress.phase = "linked_task";
    const linkedTaskResult = await this.applyLinkedTaskIntent(input, decision, routing.task.id);
    const linkedOutcome = decision.operationOutcomes?.find((entry) => entry.kind === "linked_task");
    if (linkedOutcome !== undefined && decision.linkedTask !== undefined) {
      linkedOutcome.action = decision.linkedTask.action;
      const found = decision.linkedTask.action === "create" ? linkedTaskResult.relations.length > 0 :
        linkedTaskResult.reads.length > 0 && linkedTaskResult.reads.every((read) => read.status === "found");
      linkedOutcome.status = found ? (decision.linkedTask.action === "read" ? "unchanged" : "prepared") :
        linkedTaskResult.probes.length > 0 ? "needs_clarification" : "denied";
      linkedOutcome.reasonCode = found ? "linked_task_verified" : "linked_task_unresolved";
      linkedOutcome.reason = found ? "The relation operation was verified against the routed Task." :
        linkedTaskResult.probes.map((probe) => probe.question).join("\n") || "The requested source relation could not be resolved.";
      linkedOutcome.refs = linkedTaskResult.relations.map((relation) => ({ kind: "relation", id: relation.id, change:
        getNarrativeState(snapshot.document, snapshot.spaceId).taskRelations.some((old) => old.id === relation.id) ? "updated" : "created" }));
    }
    if (
      linkedTaskResult.relations.length > 0 ||
      linkedTaskResult.reads.length > 0 ||
      linkedTaskResult.probes.length > 0 ||
      linkedTaskResult.warnings.length > 0
    ) {
      decision = {
        ...decision,
        ...(linkedTaskResult.relations.length === 0 ? {} : { linkedTaskRelations: linkedTaskResult.relations }),
        ...(linkedTaskResult.reads.length === 0 ? {} : { linkedTaskReads: linkedTaskResult.reads }),
        // The indexed linked operation owns these exact compiler questions.
        // Its pending projection delivers them; independent Probes stay intact.
        probes: mergeProbes(decision.probes ?? [], linkedOutcome === undefined ? linkedTaskResult.probes : []),
        warnings: [...(decision.warnings ?? []), ...linkedTaskResult.warnings],
      };
      persisted = await this.routingDocument(input);
    }
    finalizePendingOperations(decision);
    if (taskOutcome !== undefined && resolveOperationEligibility(decision.operationOutcomes!).blockedEntryIds.includes(taskOutcome.entryId)) {
      // Source resolution can invalidate the explicit Task/relation atomic
      // group after provisional routing. Withdraw its replay checkpoints,
      // then prepare independent operations against the unchanged live focus.
      await this.updateTurn(input, (document) => {
        const recovery = preparationRecord(document, input);
        delete recovery.routingEffects;
        delete recovery.routing;
        delete recovery.linked;
        delete recovery.groundedDecision;
      });
      const live = await this.engine.openSnapshot(input.context);
      await this.settleCandidateFormation(input, decision, input.context, progress, live);
      return this.prepareProfileTurn(input, decision, snapshot.rawSourceIds, progress, true);
    }
    if (snapshot.recovery.groundedDecision !== undefined) {
      decision = await this.restoreDecision(persisted, decodeRecovery<StoredDecision>(snapshot.recovery.groundedDecision));
    } else if (
      snapshot.recovery.continuation === undefined &&
      decision.diagnostics?.status !== "failed" &&
      (decision.operationOutcomes !== undefined ? !decision.operationOutcomes.some((entry) =>
        entry.kind === "role" && ["confirm", "reject"].includes(entry.action)) : decision.candidateDecision === undefined) &&
      this.protocol.groundComparison !== undefined
    ) {
      const details = decision.diagnostics?.details;
      const replayAttempted = decision.diagnostics?.children?.some((child) =>
        child.details?.stage === "grounded_comparison_replay" ||
        child.details?.stage === "grounded_comparison",
      ) ?? false;
      progress.phase = "ground_comparison";
      const grounded = await this.protocol.groundComparison({
        signal: input.signal,
        document: persisted,
        context: routedContext,
        observation: {
          ...input.userObservation,
          context: routedContext,
        },
        transcript: input.transcript,
        discloseEvidence: async (sourceIds) =>
          (await this.engine.expandStoredEvidence(persisted, sourceIds)).units,
        initialTaskId: initialGroundingTaskId,
        ...(typeof details?.comparisonStatus === "string"
          ? { initialComparisonStatus: details.comparisonStatus as import("../protocol/MemoryProtocol.js").NarrativeComparisonStatus }
          : {}),
        ...(typeof details?.comparisonRoleCount === "number"
          ? { initialComparisonRoleCount: details.comparisonRoleCount }
          : {}),
        ...(Array.isArray(details?.initialRoleIds) && details.initialRoleIds.every((id) => typeof id === "string")
          ? { initialRoleIds: details.initialRoleIds as string[], initialRoleCatalogComplete: details.initialRoleCatalogComplete === true } : {}),
        replayAttempted,
      });
      this.assertExecution(input);
      if (grounded.diagnostics?.status === "failed") {
        decision.diagnostics = { ...decision.diagnostics, status: "failed", children: [
          ...(decision.diagnostics?.children ?? []), grounded.diagnostics,
        ] };
        await this.updateTurn(input, (document) => this.persistDecisionTrace(preparationRecord(document, input), decision));
        throw new InvalidMemoryOperationError("Required grounded comparison failed; this preparation cannot commit sibling effects");
      }
      decision = mergeGroundedComparisonDecision(decision, grounded);
    }
    if (snapshot.recovery.groundedDecision === undefined) {
      await this.updateTurn(input, (document) => {
        const recovery = preparationRecord(document, input);
        recovery.groundedDecision = encodeRecovery(storeDecision(decision));
        this.persistDecisionTrace(recovery, decision);
      });
    }

    // DDP observation is produced before routing, but its story event must be
    // bound to the task selected by this turn.  Re-materialize here when the
    // pre-routing pass could not resolve a task (the normal first-turn case).
    // This keeps the existing event contract and avoids creating a second task
    // or a protocol-specific persistence path.
    const protocolEventPatches = (decision.stagedPatches ?? []).filter((patch) =>
      patch.op === "upsert_event" && patch.event.summary.startsWith("[ddp observation]"),
    );
    const protocolEventBoundToCurrentTask = protocolEventPatches.some((patch) =>
      patch.op === "upsert_event" && patch.event.taskId === routing.task.id,
    );
    if (
      decision.protocolObservation !== undefined &&
      getNarrativeSpace(persisted, routedContext.narrativeSpaceId).mode === "narrative" &&
      !protocolEventBoundToCurrentTask
    ) {
      const protocolEventPatches = materializeProtocolObservationEvent(
        {
          ...decision.protocolObservation,
          resolvedEventIds: decision.protocolObservation.resolvedEventIds ?? [],
        },
        {
          document: persisted,
          observation: {
            ...input.userObservation,
            context: routedContext,
          },
        },
        decision.stagedPatches ?? [],
        decision.transition ?? { kind: "stay" },
      );
      if (protocolEventPatches.length > 0) {
        decision = {
          ...decision,
          stagedPatches: [
            ...(decision.stagedPatches ?? []).filter((patch) =>
              !(patch.op === "upsert_event" && patch.event.summary.startsWith("[ddp observation]")),
            ),
            ...bindNarrativePatches(
              protocolEventPatches,
              routedContext.narrativeSpaceId ?? persisted.defaultNarrativeSpaceId,
            ),
          ],
        };
      }
    }
    const routedSpaceId = routedContext.narrativeSpaceId ?? persisted.defaultNarrativeSpaceId;
    decision = {
      ...decision,
      stagedPatches: (decision.stagedPatches ?? []).map((patch) => {
        if (patch.op !== "upsert_event" || !patch.event.summary.startsWith("[ddp observation]")) {
          return patch;
        }
        return bindNarrativePatches([patch], routedSpaceId)[0] ?? patch;
      }),
    };
    const observationOutcome = decision.operationOutcomes?.find((entry) => entry.kind === "protocol_observation");
    if (observationOutcome !== undefined) {
      observationOutcome.effectKeys = [];
      observationOutcome.refs = [];
      observationOutcome.status = "not_required";
      observationOutcome.reasonCode = "no_observation_effect";
      indexOperationEffects(observationOutcome, (decision.stagedPatches ?? []).filter((patch) =>
        patch.op === "upsert_event" && patch.event.summary.startsWith("[ddp observation]")), persisted);
    }
    await this.settleCandidateFormation(input, decision, routedContext, progress, await this.routingDocument(input));
    progress.phase = "build_view";
    persisted = await this.routingDocument(input);
    const effects = this.prepareProtocolEffects(input, decision, persisted);
    const { working, immediatePatches, stagedCommands, protocolPreconditions } = effects;
    const deferredPatches = effects.stagedPatches;
    // Exact Raw disclosed by a narrative traversal is invocation-scoped. Add
    // it only to the cloned working document so the common view/prompt path
    // can project it; it is deliberately excluded from all persistence paths.
    for (const unit of decision.disclosedEvidence ?? []) {
      if (!working.units.some((candidate) => candidate.id === unit.id)) {
        working.units.push({ ...unit, taskId: unit.taskId ?? routing.task.id });
      }
    }
    const disclosedRawIds = unique(
      (decision.disclosedEvidence ?? [])
        .filter((unit) => unit.level === "raw")
        .map((unit) => unit.id),
    );
    decision.profileRead = closeProfileReadSelection(decision.profileRead, decision, working, routedContext, true);
    const visibility = resolveVisibilityDirective(
      working,
      routedContext,
      routing.task.id,
      decision.visibility,
    );
    const view = this.engine.buildView(working, {
      context: routedContext,
      queries: [
        ...(decision.retrievalQueries ?? []),
        ...(disclosedRawIds.length === 0 ? [] : [{
          ids: disclosedRawIds,
          includeRaw: true,
          application: routedContext.application,
          sessionId: routedContext.sessionId,
          taskId: routing.task.id,
          narrativeSpaceId: routedContext.narrativeSpaceId,
          now: routedContext.now,
        }]),
      ],
      visibleSourceIds: input.transcript.visibleSourceIds,
      ...(decision.profileRead === undefined ? {} : { narrativeSelection: decision.profileRead }),
    });
    view.task = getNarrativeState(working, routedContext.narrativeSpaceId).tasks.find((task) => task.id === routing.task.id) ?? routing.task;
    if (
      view.checkpoint === undefined &&
      routing.frozenSegment?.taskId === routing.task.id &&
      routing.frozenSegment.sessionId !== input.context.sessionId
    ) {
      view.evidence = routing.frozenSegment.sourceIds.flatMap((sourceId) => {
        const unit = working.units.find((candidate) => candidate.id === sourceId && candidate.status === "active");
        return unit === undefined
          ? []
          : [{ ...unit, metadata: { ...unit.metadata, recoveryEpoch: true } }];
      });
    }
    view.probes = mergeProbes(view.probes, decision.probes ?? []);
    this.settleReadOutcomes(decision);
    await this.settleCandidateFormation(input, decision, routedContext, progress, persisted);
    const hostMessageIds = input.transcript.messages.map((message) => message.messageId);
    const visibleFrameIds = collectVisibleFrameIds(
      working,
      visibility,
      hostMessageIds,
      routedContext.narrativeSpaceId,
    );
    const narrative = getNarrativeState(working, routedContext.narrativeSpaceId);
    const inheritedFrames = getContextTasks(
      working,
      visibility,
      routedContext.narrativeSpaceId,
    ).flatMap((task) =>
      this.composer.buildInheritedTaskFrames(
        task,
        getLatestCheckpoint(narrative, task.id, routedContext.now,
          (event) => eventSourcesAvailable(working, event, routedContext.now)),
        routedContext.narrativeSpaceId ?? working.defaultNarrativeSpaceId,
      )
    ).filter((frame) => !visibleFrameIds.has(frame.id));
    progress.phase = "compose";
    const viewFrameCandidates = this.composer.buildPromptFrameCandidates(view, decision);
    const frameCandidates = [...viewFrameCandidates, ...inheritedFrames];
    const generatedFrames = this.composer.applyTokenBudget([
      ...this.composer.buildPromptFrames(view, decision),
      ...inheritedFrames,
    ], this.composer.requiredReadRefKeys(view));
    const epochFrameKey = hashEpochFrames(generatedFrames);
    const previousEpochFrames = findPublishedEpochFrames(
      persisted,
      input.context.sessionId,
      routing.task.id,
      routing.task.epochId,
      input.context.narrativeSpaceId,
      epochFrameKey,
    );
    const frames = previousEpochFrames.length === 0
      ? generatedFrames
      : [
          ...generatedFrames.filter((frame) => frame.stability === "stable"),
          ...previousEpochFrames,
          ...generatedFrames.filter((frame) => frame.stability === "turn"),
        ];
    const space = getNarrativeSpace(working, routedContext.narrativeSpaceId);
    const memoryRead = finalizeMemoryReadState(
      view.memoryRead,
      frameCandidates,
      frames,
      {
        spaceId: space.id,
        protocolId: space.protocolId,
        protocolVersion: space.protocolVersion,
        hostVisibleSourceIds: input.transcript.visibleSourceIds,
      },
    );
    const prepared: PreparedTurn = {
      id: preparedId(input.context.sessionId, input.userObservation.id),
      purpose: "task",
      context: routedContext,
      userObservationId: input.userObservation.id,
      taskId: routing.task.id,
      segmentId: routing.segment.id,
      epochId: routing.task.epochId,
      epochFrameKey,
      sourceIds: [...snapshot.rawSourceIds],
      decision,
      view,
      frames,
      frameSnapshot: frames.map(clonePromptFrame),
      memoryRead,
      visibility,
      stagedPatches: deferredPatches,
      deferredRoutingPatches: routing.deferredRoutingPatches,
      routingEffects: decodeRecovery<PendingRoutingEffects>(preparationRecord(persisted, input).routingEffects!),
      immediatePatches,
      stagedCommands,
      protocolPreconditions,
      preparedAt: this.now(),
    };
    const transferQualification = this.transferredCommitQualification(persisted, prepared);
    if (transferQualification !== undefined) this.transferredCommitCandidates.set(prepared, transferQualification);

    const auditRecords = auditFromDiagnostics(routedContext, decision.diagnostics, this.now(), prepared);
    progress.phase = "save_turn";
    await this.updateTurn(input, (document) => {
      preparationRecord(document, input);
      const patches: MemoryPatch[] = [{
        op: "save_turn",
        sessionId: input.context.sessionId,
        turn: turnRecord(prepared, "prepared", prepared.preparedAt),
      }];
      this.engine.applyPatches(document, patches);
    });
    progress.phase = "audit";
    await this.appendAuditRecords(input.context.entityId, auditRecords);
    this.recordSignalUsage(prepared);
    return prepared;
  }

  /** Persist preparation only. The candidate waits for matching host success. */
  private async settleCandidateFormation(
    input: TurnInput,
    decision: ProtocolDecision,
    context: TurnContext,
    progress: { phase: TurnPreparationPhase },
    persisted: MemoryDocument,
  ): Promise<void> {
    if (decision.operationOutcomes !== undefined) finalizePendingOperations(decision);
    const pending = decision.pendingClarifications ?? [];
    const plan = decision.candidateFormation ?? (decision.operationOutcomes !== undefined ? {
      operation: "integrate_memory" as const, status: pending.length > 0 ? "needs_clarification" as const : "not_formed" as const,
      reason: pending.length > 0 ? pending.map((entry) => entry.question).join("\n") : "Consult indexed operation outcomes.",
      ...(pending.length === 0 ? {} : { clarifications: pending, notifyUser: true }),
    } : decision.clarification !== undefined ? {
      operation: "integrate_memory" as const, status: "needs_clarification" as const,
      reason: decision.clarification.question, notifyUser: true, clarifications: [decision.clarification],
    } : undefined);
    if (plan === undefined) return;
    if (decision.memoryOperationResult !== undefined) {
      if (decision.operationOutcomes !== undefined) {
        decision.memoryOperationResult = { ...decision.memoryOperationResult, outcomeVersion: 1,
          outcomes: decision.operationOutcomes, status: indexedOperationStatus(decision.operationOutcomes),
          fulfillment: requestFulfillment(decision.operationOutcomes), clarifications: decision.pendingClarifications };
        await this.updateTurn(input, (document) => {
          const recovery = preparationRecord(document, input);
          recovery.operationResult = encodeRecovery(decision.memoryOperationResult!);
          recovery.decision = encodeRecovery(storeDecision(decision));
        });
      }
      return;
    }
    const space = getNarrativeSpace(persisted, context.narrativeSpaceId);
    const base = {
      operation: plan.operation,
      ...(plan.lifecycle === undefined ? {} : { lifecycle: { action: plan.lifecycle.action,
        ...(plan.lifecycle.retainedStatement === undefined ? {} : { partial: true }),
        scope: plan.lifecycle.selector?.scope, scopeId: plan.lifecycle.selector?.scopeId,
        ...(plan.lifecycle.selector?.facet === undefined ? {} : { facet: plan.lifecycle.selector.facet }) } }),
      requestId: hashContent(`${input.context.entityId}\0${input.context.sessionId}\0${input.context.turnId}\0${input.userObservation.id}`),
      entityId: input.context.entityId,
      spaceId: space.id, protocolId: space.protocolId, protocolVersion: space.protocolVersion,
      ...(context.taskId === undefined ? {} : { taskId: context.taskId }),
      notifyUser: plan.notifyUser === true,
    };
    const items = [...new Map([...(plan.items ?? []), ...formationEffects(decision).flatMap((patch) => {
      const item = patch.op === "upsert_narrative" || patch.op === "replace_narrative" ? patch.item :
        patch.op === "decide_candidate" ? patch.decision.after : undefined;
      const verified = plan.items?.find((entry) => entry.itemId === item?.id);
      return item === undefined ? [] : [{ ...verified, itemId: item.id, revision: item.revision ?? 1, status: item.status,
        ...(item.scopeId === undefined ? {} : { scopeId: item.scopeId }) }];
    })].map((item) => [item.itemId, item])).values()];
    const item = items[0];
    const result: MemoryOperationResult = {
      ...base,
      ...(decision.operationOutcomes === undefined ? {} : { outcomeVersion: 1 as const, outcomes: decision.operationOutcomes }),
      status: decision.operationOutcomes !== undefined ? indexedOperationStatus(decision.operationOutcomes) :
        decision.candidateDecision?.status === "already_applied" ? "already_applied" :
        plan.status === "ready" && (item !== undefined || plan.lifecycle !== undefined) ? "prepared" :
        plan.status === "needs_clarification" ? "needs_clarification" : plan.status === "failed" ? "failed" :
          decision.candidateFormation === undefined ? "unchanged" : "not_formed",
      ...(item === undefined ? plan.lifecycle === undefined ? {} : { items } : { itemId: item.itemId, revision: item.revision, items }),
      reason: plan.status === "ready" ? "See individual operations: prepared effects await host success; reads and no-change outcomes do not evidence a rule save." : plan.reason,
      ...(plan.reasonCode === undefined ? {} : { reasonCode: plan.reasonCode }),
      ...(plan.trace === undefined && decision.operationTrace === undefined ? {} : { trace: plan.trace ?? decision.operationTrace }),
      ...(plan.ambiguities === undefined ? {} : { ambiguities: plan.ambiguities }),
      ...(decision.operationOutcomes === undefined ? {} : { fulfillment: requestFulfillment(decision.operationOutcomes) }),
      ...(plan.clarifications === undefined ? {} : { clarifications: plan.clarifications }),
    };
    // Formation, including held drafts, keeps one owner in the ordinary protocol effects.
    decision.memoryOperationResult = result;
    progress.phase = "apply_decision";
    await this.updateTurn(input, (document) => {
      const recovery = preparationRecord(document, input);
      recovery.operationResult = encodeRecovery(result);
      recovery.decision = encodeRecovery(storeDecision(decision));
      this.persistDecisionTrace(recovery, decision);
    });
  }

  /** Read completion is established by its actual view path, never by a later write. */
  private settleReadOutcomes(decision: ProtocolDecision, performed = true): void {
    for (const entry of decision.operationOutcomes ?? []) {
      if (entry.kind === "read" && entry.action !== "review" && entry.status === "prepared") {
        entry.status = performed ? "unchanged" : "not_required";
        entry.reasonCode = performed ? "read_completed" : "read_not_executed";
        entry.reason = performed ? "The requested read completed in the current view; an empty result is also a completed read." :
          "This exact candidate operation uses its guarded target; a general memory view was not executed.";
      }
    }
  }

  /** Identify the narrow exact-candidate path from its indexed owner and payload.
   * Held replacement adoption and compound writes keep the shared formation path. */
  private indexedCandidateDecision(decision: ProtocolDecision): MemoryOperationOutcome | undefined {
    const requests = decision.operationOutcomes?.filter((entry) => entry.purpose === "request" && entry.kind !== "read");
    if (requests?.length !== 1) return undefined;
    const entry = requests[0]!;
    if (entry.kind !== "role" || !["confirm", "reject"].includes(entry.action) ||
        entry.originPaths.some((path) => path.startsWith("roleProposals["))) return undefined;
    const effects = [...decision.patches ?? [], ...decision.stagedPatches ?? [], ...decision.pendingCandidate?.patches ?? []]
      .filter((patch) => entry.effectKeys.includes(protocolEffectKey(patch)));
    return entry.effectKeys.length === 0 || entry.effectKeys.length === 1 && effects.length === 1 &&
      effects[0]!.op === "decide_candidate" && effects[0]!.decision.action === entry.action ? entry : undefined;
  }

  private async prepareCandidateDecision(input: TurnInput, decision: ProtocolDecision, indexed?: MemoryOperationOutcome): Promise<void> {
    const patch = indexed === undefined ? undefined : [...decision.patches ?? [], ...decision.stagedPatches ?? []]
      .find((effect) => effect.op === "decide_candidate" && indexed.effectKeys.includes(protocolEffectKey(effect)));
    const record = patch?.op === "decide_candidate" ? patch.decision : undefined;
    // Optional old receipt fields are display metadata only. The current owner,
    // state and selected executable target come from the index and payload.
    const receipt: CandidateDecisionReceipt = indexed === undefined ? decision.candidateDecision! : {
      ...decision.candidateDecision, action: indexed.action as "confirm" | "reject",
      status: indexed.status === "unchanged" ? "already_applied" : indexed.status === "prepared" ? "prepared" :
        indexed.status === "needs_clarification" ? "needs_clarification" : "denied", reason: indexed.reason,
      ...(record === undefined ? {} : { itemId: record.before.id, revision: record.before.revision ?? 1,
        taskId: record.before.scope === "task" ? record.before.scopeId : undefined, decisionId: record.id }),
    };
    decision.candidateDecision = receipt;
    const document = await this.engine.open(input.context);
    const space = getNarrativeSpace(document, input.context.narrativeSpaceId);
    const session = getOrCreateSession(document, input.context.sessionId);
    const focusTaskId = input.context.taskId ?? (session.narrativeSpaceId === space.id
      ? session.focus.currentThreadId ?? session.currentTaskId : undefined);
    const context = { ...input.context, taskId: focusTaskId };
    const result: MemoryOperationResult = {
      ...receipt, operation: `${receipt.action}_candidate`,
      ...(decision.operationOutcomes === undefined ? {} : { status: indexedOperationStatus(decision.operationOutcomes),
        fulfillment: requestFulfillment(decision.operationOutcomes) }),
      ...(decision.operationOutcomes === undefined ? {} : { outcomeVersion: 1 as const, outcomes: decision.operationOutcomes }),
      requestId: hashContent(`${context.entityId}\0${context.sessionId}\0${context.turnId}\0${input.userObservation.id}`),
      entityId: context.entityId, spaceId: space.id, protocolId: space.protocolId, protocolVersion: space.protocolVersion,
      notifyUser: true,
    };
    if (decision.operationOutcomes === undefined && receipt.status === "denied" && /cancelled/u.test(receipt.reason)) {
      result.status = "not_formed";
      result.reasonCode = "formation_cancelled";
    }
    if (result.status === "prepared") {
      const keys = indexed === undefined ? undefined : new Set(indexed.effectKeys);
      const patches = keys === undefined ? decision.patches ?? [] :
        [...decision.patches ?? [], ...decision.stagedPatches ?? []].filter((effect) => keys.has(protocolEffectKey(effect)));
      decision.pendingCandidate = pendingCandidateEffect(document, context, input.userObservation.id,
        bindNarrativePatches(patches, space.id), result);
      if (keys !== undefined) {
        decision.patches = decision.patches?.filter((effect) => !keys.has(protocolEffectKey(effect)));
        decision.stagedPatches = decision.stagedPatches?.filter((effect) => !keys.has(protocolEffectKey(effect)));
      }
    }
    // Never route a decision through the immediate patch entry.
    if (indexed === undefined) decision.patches = [];
    decision.memoryOperationResult = result;
    await this.updateTurn(input, (live) => {
      const recovery = preparationRecord(live, input);
      recovery.operationResult = encodeRecovery(result);
      recovery.decision = encodeRecovery(storeDecision(decision));
      this.persistDecisionTrace(recovery, decision);
    });
  }

  private async restoreRead(document: MemoryDocument, saved: StoredRead): Promise<TaskRelationReadResult> {
    const { unitIds, ...read } = saved;
    if (read.status !== "found") return { ...read, units: [] };
    const current = await this.engine.readTaskRelation(document, {
      relationId: read.relationId, linkedTaskId: read.linkedTaskId,
      narrativeSpaceId: read.refs[0]?.narrativeSpaceId,
    });
    if (current.status !== "found" || current.sourceTaskId !== read.sourceTaskId ||
      read.refs.some((ref) => !current.refs.some((entry) => entry.kind === ref.kind && entry.itemId === ref.itemId))) {
      throw new InvalidMemoryOperationError("Saved source disclosure is no longer authorized");
    }
    const units = current.units
      .filter((unit) => unitIds.includes(unit.id) && unit.status === "active");
    if (units.length !== unitIds.length) {
      throw new InvalidMemoryOperationError("Saved source evidence is no longer available");
    }
    return { ...read, units };
  }

  private async restoreDecision(document: MemoryDocument, saved: StoredDecision): Promise<ProtocolDecision> {
    const { disclosedEvidenceIds, linkedTaskReads, ...decision } = saved;
    assertEventRecoveryCompatibility(decision);
    normalizeFormationEffects(decision);
    const evidence = disclosedEvidenceIds === undefined ? undefined
      : (await this.engine.expandStoredEvidence(document, disclosedEvidenceIds)).units
          .filter((unit) => disclosedEvidenceIds.includes(unit.id) && unit.status === "active");
    if (evidence !== undefined && evidence.length !== disclosedEvidenceIds?.length) {
      throw new InvalidMemoryOperationError("Saved comparison evidence is no longer available");
    }
    return {
      ...decision,
      ...(evidence === undefined ? {} : { disclosedEvidence: evidence }),
      ...(linkedTaskReads === undefined ? {} : {
        linkedTaskReads: await Promise.all(linkedTaskReads.map((read) => this.restoreRead(document, read))),
      }),
    };
  }

  /** Resolve human Task names at the deterministic gateway boundary. The LLM
   * may suggest a name, but only the current entity/space candidate index can
   * turn it into an executable ID. */
  private resolveNaturalTaskReferences(
    document: MemoryDocument,
    input: TurnInput,
    decision: ProtocolDecision,
  ): ProtocolDecision {
    const context = input.context;
    const discoveryOrder = document.entityPolicy?.taskDiscoveryOrder ?? "ask_first";
    const resolve = (reference: string) => {
      const normalizedReference = reference.trim().toLocaleLowerCase();
      const space = getNarrativeSpace(document, context.narrativeSpaceId);
      // ask_first still permits an exact identity supplied by the user/model,
      // but does not perform fuzzy candidate discovery before clarification.
      // Existing relations are handled separately and always take precedence.
      if (discoveryOrder === "ask_first") {
        const exact = space.state.tasks.filter((task) =>
          task.application === context.application &&
          (task.id.toLocaleLowerCase() === normalizedReference ||
            task.title.toLocaleLowerCase() === normalizedReference) &&
          (task.visibility !== "session" || task.ownerSessionId === context.sessionId) &&
          task.status !== "completed",
        );
        if (exact.length === 1) {
          return {
            status: "resolved" as const,
            providerId: "entity-policy-exact",
            taskId: exact[0]!.id,
            candidates: [],
          };
        }
        return {
          status: exact.length > 1 ? "ambiguous" as const : "unresolved" as const,
          providerId: "entity-policy-ask-first",
          candidates: [],
          reason: "Entity policy requires clarification before non-exact Task discovery",
        };
      }
      const request = {
      entityId: context.entityId,
      narrativeSpaceId: context.narrativeSpaceId,
      reference,
      query: {
        application: context.application,
        sessionId: context.sessionId,
        text: reference,
        limit: 20,
      },
      };
      const result = this.engine.resolveTaskCandidateReference(document, request);
      // A short natural reference is executable when the authorized catalog
      // contains exactly one lexical candidate. Multiple candidates remain a
      // Probe; the gateway never guesses between similarly named Tasks.
      if (result.status === "ambiguous" && result.candidates.length === 1) {
        return { ...result, status: "resolved" as const, taskId: result.candidates[0]?.id };
      }
      return result;
    };
    let next = decision;
    if (decision.taskReference !== undefined && decision.transition?.toTaskId === undefined) {
      const result = resolve(decision.taskReference);
      if (result.status === "resolved" && result.taskId !== undefined) {
        next = {
          ...next,
          transition: {
            ...(decision.transition ?? { kind: "switch" as const, action: "open" as const, cut: "before_current" as const }),
            kind: "switch",
            action: decision.transition?.action ?? "open",
            toTaskId: result.taskId,
            cut: decision.transition?.cut ?? "before_current",
          },
        };
      }
    }
    if (decision.linkedTask !== undefined) {
      const intent = decision.linkedTask;
      const ids = [...intent.sourceTaskIds];
      for (const reference of intent.sourceTaskReferences ?? []) {
        const result = resolve(reference);
        if (result.status === "resolved" && result.taskId !== undefined) ids.push(result.taskId);
      }
      const relationIds = [...(intent.relationIds ?? [])];
      const space = getNarrativeSpace(document, context.narrativeSpaceId);
      for (const reference of intent.relationReferences ?? []) {
        const normalized = reference.trim().toLocaleLowerCase();
        const matches = space.state.taskRelations.filter((relation) => {
          if (relation.status !== "active") return false;
          if (relation.id.toLocaleLowerCase() === normalized) return true;
          const linked = space.state.tasks.find((task) => task.id === relation.linkedTaskId);
          const source = space.state.tasks.find((task) => task.id === relation.sourceTaskId);
          return linked?.title.toLocaleLowerCase() === normalized ||
            source?.title.toLocaleLowerCase() === normalized;
        });
        if (matches.length === 1) relationIds.push(matches[0]!.id);
      }
      next = {
        ...next,
        linkedTask: {
          ...intent,
          // A new ordinary Task that cites a source is a relation creation
          // request. Reading is reserved for an already established relation.
          ...(intent.action === "read" &&
            (ids.length > 0 || (intent.sourceTaskReferences?.length ?? 0) > 0) &&
            !this.hasActiveRelationForCurrentTask(document, input.context, intent)
            ? { action: "create" as const }
            : {}),
          sourceTaskIds: [...new Set(ids)],
          ...(relationIds.length === 0 ? {} : { relationIds: [...new Set(relationIds)] }),
        },
      };
    }
    return next;
  }

  private preserveFormationAnswerTaskBoundary(decision: ProtocolDecision, input: TurnInput): ProtocolDecision {
    const target = (input.userObservation.metadata?.clarificationOrigin as { target?: { kind?: string; action?: string } } | undefined)
      ?.target;
    if (target?.kind !== "formation" && !["confirm", "reject"].includes(target?.action ?? "")) return decision;
    const taskOutcome = decision.operationOutcomes?.find((entry) => entry.kind === "task");
    const withoutTaskEffects = (patches: MemoryPatch[] | undefined) => patches?.filter((patch) =>
      patch.op !== "upsert_task" && patch.op !== "set_focus");
    if (taskOutcome !== undefined) {
      taskOutcome.status = "not_required";
      taskOutcome.reasonCode = "memory_answer_preserves_focus";
      taskOutcome.reason = "A formation clarification answer does not create or switch a Task.";
      taskOutcome.effectKeys = [];
      taskOutcome.refs = [];
    }
    return {
      ...decision,
      patches: withoutTaskEffects(decision.patches),
      stagedPatches: withoutTaskEffects(decision.stagedPatches) ?? [],
      transition: { kind: "stay" },
    };
  }

  private hasActiveRelationForCurrentTask(
    document: MemoryDocument,
    context: TurnContext,
    intent: NonNullable<ProtocolDecision["linkedTask"]>,
  ): boolean {
    const space = getNarrativeSpace(document, context.narrativeSpaceId);
    const session = document.sessions.find((candidate) => candidate.sessionId === context.sessionId);
    const currentTaskId = context.taskId ?? session?.focus.currentThreadId ?? session?.currentTaskId;
    if (currentTaskId === undefined) return false;
    return space.state.taskRelations.some((relation) =>
      relation.status === "active" &&
      relation.linkedTaskId === currentTaskId &&
      (intent.relationIds?.includes(relation.id) === true ||
        intent.sourceTaskIds.includes(relation.sourceTaskId)),
    );
  }

  private prepareProtocolEffects(input: TurnInput, decision: ProtocolDecision, base: MemoryDocument) {
    const capsule = preparationRecord(base, input).continuation;
    const inherited = capsule === undefined ? undefined : decodeOperationContinuation(decodeRecovery<OperationContinuation>(capsule), "recovery.continuation");
    if (inherited?.protocolPreconditions !== undefined) {
      validateProtocolPreconditions(base, resolveNarrativeSpaceId(base, input.context.narrativeSpaceId), inherited.protocolPreconditions);
    }
    // Grounded comparison may add effects after initial routing. Reuse the
    // same reconciliation at the final preparation boundary, before applying
    // any payload; later assembly must not bypass the shared write contract.
    resolveProtocolWriteConflicts(decision, resolveNarrativeSpaceId(base, input.context.narrativeSpaceId), (command) =>
      command.op === "correct" ? [command.unitId] : command.selector.ids ??
        this.engine.forget(this.engine.cloneDocument(base), command.selector).deletedUnitIds);
    if (decision.operationOutcomes !== undefined) {
      const keys = validateProtocolEffectOwners(decision);
      for (const key of [
        ...(decision.commands ?? []).map(memoryCommandKey),
        ...(decision.pendingProbeProposals ?? []).map((proposal) => JSON.stringify(["pending_probe", proposal.id])),
      ]) {
        if (keys.has(key)) throw new InvalidMemoryOperationError(`Duplicate executable effect '${key}'`);
        keys.add(key);
      }
      const routing = preparationRecord(base, input).routingEffects;
      if (routing !== undefined) {
        for (const key of indexRoutingOperationEffects(decision, decodeRecovery<PendingRoutingEffects>(routing))) keys.add(key);
      }
      validateOperationIndex(decision.operationOutcomes, keys);
    }
    const working = this.engine.cloneDocument(base);
    const spaceId = resolveNarrativeSpaceId(base, input.context.narrativeSpaceId);
    const immediatePatches = bindNarrativePatches([
      ...expirePendingProbeRecords(getNarrativeState(working, spaceId), input.context.now)
        .map((probe): MemoryPatch => ({ op: "upsert_probe", probe })),
      ...(decision.patches ?? []),
    ], spaceId);
    if (filterStaleProbeResolutionPatches(working, immediatePatches, spaceId).length !== immediatePatches.length) {
      throw new InvalidMemoryOperationError("Accepted Probe resolution changed before preparation");
    }
    for (const patch of [...immediatePatches, ...(decision.stagedPatches ?? [])]) {
      if (patch.op !== "upsert_choice" || getNarrativeState(base, patch.spaceId ?? spaceId).choices.some((choice) => choice.id === patch.choice.id)) continue;
      const rawIds = new Set([...patch.choice.selectedRefs, ...patch.choice.rejectedRefs]
        .flatMap((ref) => ref.kind === "raw" ? [ref.id] : []));
      const transferred = [...inherited?.immediatePatches ?? [], ...inherited?.stagedPatches ?? []]
        .some((saved) => saved.op === "upsert_choice" && JSON.stringify(saved) === JSON.stringify(patch));
      if ((!transferred && patch.choice.turnId !== input.context.turnId) || !base.units.some((unit) => rawIds.has(unit.id) &&
          unit.level === "raw" && unit.status === "active" && unit.sessionId === input.context.sessionId &&
          unit.turnId === patch.choice.turnId && unit.metadata?.observationRole === "user" &&
          (transferred || unit.sourceIds.includes(input.userObservation.id)))) {
        throw new InvalidMemoryOperationError("A new Choice requires this turn's actual user answer");
      }
    }
    this.engine.applyPatches(working, rebaseNarrativePatches(working, immediatePatches, spaceId));
    const stagedCommands: NonNullable<PreparedTurn["stagedCommands"]> = [];
    for (const [index, command] of (decision.commands ?? []).entries()) {
      const commandKey = memoryCommandKey(command);
      const owners = (decision.operationOutcomes ?? []).filter((entry) => entry.effectKeys.includes(commandKey));
      if (command.op === "forget") {
        // Resolve the selector now; later host facts must not widen its target set.
        const result = this.engine.forget(working, command.selector);
        const resolved: MemoryCommand = { op: "forget", selector: { ids: result.deletedUnitIds } };
        if (result.deletedUnitIds.length > 0) stagedCommands.push(resolved);
        for (const owner of owners) {
          owner.effectKeys = owner.effectKeys.filter((key) => key !== commandKey);
          if (result.deletedUnitIds.length > 0) owner.effectKeys.push(memoryCommandKey(resolved));
          else { owner.status = "unchanged"; owner.reasonCode = "memory_already_absent"; owner.reason = "No active unit matched the frozen selector."; }
          owner.refs = result.deletedUnitIds.map((id) => ({ kind: "unit", id, change: "updated" }));
        }
      } else {
        const prepared = { ...command, replacementId: command.replacementId ?? `mu_${hashContent(
          `${spaceId}\0${input.context.sessionId}\0${input.context.turnId}\0correct\0${index}`,
        ).slice(0, 24)}` };
        this.engine.applyCommands(working, [prepared]);
        stagedCommands.push(prepared);
        for (const owner of owners) owner.refs = [
          { kind: "unit", id: command.unitId, change: "updated" },
          { kind: "unit", id: prepared.replacementId, change: "created" },
        ];
      }
    }
    // The index must name the frozen executable commands, not their pre-resolution selectors.
    decision.commands = stagedCommands;
    if (decision.operationOutcomes !== undefined) {
      const keys = validateProtocolEffectOwners(decision);
      for (const command of stagedCommands) {
        const key = memoryCommandKey(command);
        if (keys.has(key)) throw new InvalidMemoryOperationError(`Duplicate executable effect '${key}'`);
        keys.add(key);
      }
      for (const proposal of decision.pendingProbeProposals ?? []) keys.add(JSON.stringify(["pending_probe", proposal.id]));
      const routing = preparationRecord(base, input).routingEffects;
      if (routing !== undefined) {
        for (const key of indexRoutingOperationEffects(decision, decodeRecovery<PendingRoutingEffects>(routing))) keys.add(key);
      }
      validateOperationIndex(decision.operationOutcomes, keys);
    }
    const stagedPatches = bindNarrativePatches((decision.stagedPatches ?? []).filter((patch) => !isRoutingPatch(patch)), spaceId);
    this.engine.applyPatches(working, stagedPatches);
    const formationPreconditions = (decision.formationSources ?? []).map((source) => ({
      collection: "items" as const, id: source.itemId, spaceId, hash: source.hash,
    }));
    validateProtocolPreconditions(base, spaceId, formationPreconditions);
    return { working, immediatePatches, stagedCommands, stagedPatches,
      protocolPreconditions: [...captureProtocolPreconditions(base, working), ...formationPreconditions, ...inherited?.protocolPreconditions ?? []] };
  }

  private async prepareProfileTurn(
    input: TurnInput,
    decision: ProtocolDecision,
    rawSourceIds: string[],
    progress: { phase: TurnPreparationPhase },
    formationOnly = false,
  ): Promise<PreparedTurn> {
    progress.phase = "build_view";
    const candidateAnswer = ["confirm", "reject"].includes((input.userObservation.metadata?.clarificationOrigin as {
      target?: { action?: string };
    } | undefined)?.target?.action ?? "");
    const candidateOnly = decision.operationOutcomes !== undefined ? this.indexedCandidateDecision(decision) !== undefined :
      decision.candidateDecision !== undefined && (candidateAnswer || decision.pendingCandidate !== undefined ||
        (decision.patches?.length ?? 0) === 0 && (decision.stagedPatches?.length ?? 0) === 0 &&
        (decision.candidateFormation?.items?.length ?? 0) === 0);
    const base = await this.engine.openSnapshot(input.context);
    const session = base.sessions.find((entry) => entry.sessionId === input.context.sessionId);
    const taskId = candidateOnly ? undefined : formationOnly
      ? input.context.taskId ?? session?.focus.currentThreadId ?? session?.currentTaskId
      : input.context.taskId ?? `profile:${input.context.sessionId}`;
    const segmentId = candidateOnly || formationOnly ? undefined : `profile-segment:${input.context.sessionId}`;
    const epochId = `profile-epoch:${input.context.sessionId}`;
    const context: TurnContext = candidateOnly || taskId === undefined ? omitTaskContext(input.context) : { ...input.context, taskId };
    for (const entry of decision.operationOutcomes ?? []) {
      if (entry.kind === "task" && entry.effectKeys.length === 0 && entry.purpose === "support" &&
          ["prepared", "unchanged", "not_required"].includes(entry.status)) {
        entry.status = "not_required"; entry.reasonCode = "routing_not_required";
        entry.reason = "This memory-only path preserves the established Task focus.";
      }
    }
    const persisted = await this.engine.openSnapshot(context);
    const { working, stagedPatches, immediatePatches, stagedCommands, protocolPreconditions } =
      this.prepareProtocolEffects(input, decision, persisted);
    decision.profileRead = closeProfileReadSelection(decision.profileRead, decision, working, context);
    const view: MemoryView = candidateOnly
      ? { narrative: [], evidence: [], constraints: [], probes: [], withheldCount: 0 }
      : this.engine.buildView(working, {
      context,
      queries: (decision.retrievalQueries ?? []).map((query) => ({
        ...query,
        narrativeSpaceId: context.narrativeSpaceId,
      })),
      visibleSourceIds: input.transcript.visibleSourceIds,
      ...(decision.profileRead === undefined ? {} : { narrativeSelection: decision.profileRead }),
    });
    view.probes = mergeProbes(view.probes, decision.probes ?? []);
    this.settleReadOutcomes(decision, !candidateOnly);
    await this.settleCandidateFormation(input, decision, context, progress, persisted);
    const visibility = {
      contextTaskIds: [],
      historyTaskIds: taskId === undefined ? [] : [taskId],
      visibleTaskIds: taskId === undefined ? [] : [taskId],
    };
    progress.phase = "compose";
    const frameCandidates = this.composer.buildPromptFrameCandidates(view, decision);
    const frames = this.composer.applyTokenBudget(
      this.composer.buildPromptFrames(view, decision),
      this.composer.requiredReadRefKeys(view),
    );
    const space = getNarrativeSpace(working, context.narrativeSpaceId);
    const memoryRead = finalizeMemoryReadState(
      view.memoryRead,
      frameCandidates,
      frames,
      {
        spaceId: space.id,
        protocolId: space.protocolId,
        protocolVersion: space.protocolVersion,
        hostVisibleSourceIds: input.transcript.visibleSourceIds,
      },
    );
    const prepared: PreparedTurn = {
      id: preparedId(input.context.sessionId, input.userObservation.id),
      ...((input.userObservation.metadata?.clarificationOrigin as { target?: { kind?: string } } | undefined)?.target?.kind === "formation"
        ? { clarificationAnswerTarget: "formation" as const } :
        ["confirm", "reject"].includes((input.userObservation.metadata?.clarificationOrigin as { target?: { action?: string } } | undefined)
          ?.target?.action ?? "") ? { clarificationAnswerTarget: "candidate" as const } : {}),
      purpose: candidateOnly ? "candidate_decision" : formationOnly ? "memory_formation" : "task",
      context,
      userObservationId: input.userObservation.id,
      taskId,
      segmentId,
      epochId,
      sourceIds: [...rawSourceIds],
      decision,
      view,
      frames,
      frameSnapshot: frames.map(clonePromptFrame),
      memoryRead,
      visibility,
      stagedPatches,
      immediatePatches,
      stagedCommands,
      protocolPreconditions,
      deferredRoutingPatches: [],
      preparedAt: this.now(),
    };
    const transferQualification = this.transferredCommitQualification(persisted, prepared);
    if (transferQualification !== undefined) this.transferredCommitCandidates.set(prepared, transferQualification);
    const auditRecords = auditFromDiagnostics(context, decision.diagnostics, this.now(), prepared);
    progress.phase = "save_turn";
    await this.updateTurn(input, (document) => {
      preparationRecord(document, input);
      const patches: MemoryPatch[] = [{
        op: "save_turn",
        sessionId: input.context.sessionId,
        turn: turnRecord(prepared, "prepared", prepared.preparedAt),
      }];
      this.engine.applyPatches(document, patches);
    });
    progress.phase = "audit";
    await this.appendAuditRecords(input.context.entityId, auditRecords);
    this.recordSignalUsage(prepared);
    return prepared;
  }

  private async prepareMemoryReview(
    input: TurnInput,
    decision: ProtocolDecision,
    rawSourceIds: string[],
    progress: { phase: TurnPreparationPhase },
  ): Promise<PreparedTurn> {
    progress.phase = "build_view";
    const request = decision.review;
    if (request === undefined) throw new Error("Memory review preparation requires a review request");
    const { immediatePatches, stagedPatches, stagedCommands, protocolPreconditions } =
      this.prepareProtocolEffects(input, decision, await this.engine.openSnapshot(input.context));
    const index = await this.engine.openIndex(input.context);
    const visibleCatalog = this.engine.findTaskCandidates(index, {
      application: input.context.application,
      sessionId: input.context.sessionId,
      narrativeSpaceId: input.context.narrativeSpaceId,
      limit: 64,
    }).filter((entry) => reviewTaskVisible(entry.task, input.context));
    const visibleTaskIds = new Set(visibleCatalog.map((entry) => entry.task.id));
    const scope: MemoryReviewView["scope"] = request.taskReference === undefined
      ? { kind: "cross_task", taskIds: [...visibleTaskIds] }
      : (() => {
          const resolution = this.engine.resolveTaskCandidateReference(index, {
            entityId: input.context.entityId,
            narrativeSpaceId: input.context.narrativeSpaceId,
            query: {
              application: input.context.application,
              sessionId: input.context.sessionId,
              taskIds: [...visibleTaskIds],
              text: request.taskReference,
              limit: 20,
            },
            reference: request.taskReference,
          });
          if (resolution.status === "resolved" && resolution.taskId !== undefined) {
            return { kind: "resolved", taskIds: [resolution.taskId] } as const;
          }
          if (resolution.status === "ambiguous") {
            return { kind: "ambiguous", candidates: resolution.candidates } as const;
          }
          return { kind: "not_found" } as const;
        })();
    const executableTaskIds = scope.kind === "resolved" || scope.kind === "cross_task"
      ? scope.taskIds
      : [];

    const tasks = request.intent === "historical_task_review" && executableTaskIds.length > 0
      ? this.engine.findTaskCandidates(index, {
          application: input.context.application,
          sessionId: input.context.sessionId,
          narrativeSpaceId: input.context.narrativeSpaceId,
          ...(request.asOf === undefined ? {} : { asOf: request.asOf }),
          statuses: request.statuses ?? ["active", "paused"],
          limit: 64,
        }).filter((entry) => executableTaskIds.includes(entry.task.id))
      : [];
    const occurrences = request.intent === "historical_task_review" || executableTaskIds.length === 0
      ? []
      : this.engine.queryNarrativeEventOccurrences(index, {
          taskIds: executableTaskIds,
          narrativeSpaceId: input.context.narrativeSpaceId,
          ...(request.query === undefined ? {} : { text: request.query }),
          ...(request.occurredWithin === undefined
            ? {}
            : { occurredWithin: request.occurredWithin }),
          limit: 50,
        });
    const memoryUnits = request.intent === "memory_lookup" && request.query !== undefined && executableTaskIds.length > 0
      ? this.engine.search(index, {
          text: request.query,
          application: input.context.application,
          sessionId: input.context.sessionId,
          narrativeSpaceId: input.context.narrativeSpaceId,
          includeRaw: false,
          now: input.context.now,
          limit: 20,
        }).filter((unit) =>
          reviewUnitVisible(unit, visibleTaskIds, input.context) &&
          (unit.taskId === undefined || executableTaskIds.includes(unit.taskId))
        )
      : [];
    let evidence: MemoryUnit[] = [];
    if (request.includeEvidence) {
      const occurrenceSources = occurrences.flatMap(({ event }) => event.sourceIds);
      const sourceIds = unique(occurrenceSources.length > 0
        ? occurrenceSources
        : [
            ...tasks.flatMap((entry) => [
              ...entry.task.sourceIds,
              ...(entry.latestCheckpoint?.sourceIds ?? []),
            ]),
            ...memoryUnits.flatMap((unit) => unit.sourceIds),
          ]);
      if (sourceIds.length > 0) {
        evidence = (await this.engine.expandStoredEvidence(index, sourceIds)).units;
      }
    }
    const result: MemoryReviewView["result"] = request.intent === "historical_task_review"
      ? { kind: "task_status", entries: tasks }
      : request.intent === "timeline_review"
        ? { kind: "event_occurrences", occurrences }
        : { kind: "memory_lookup", occurrences, units: memoryUnits };
    const review: MemoryReviewView = {
      intent: request.intent,
      ...(request.taskReference === undefined ? {} : { taskReference: request.taskReference }),
      ...(request.query === undefined ? {} : { query: request.query }),
      ...(request.asOf === undefined ? {} : { asOf: request.asOf }),
      scope,
      result,
      evidence,
    };
    const reviewOutcome = decision.operationOutcomes?.find((entry) => entry.kind === "read" && entry.action === "review");
    if (reviewOutcome !== undefined) {
      reviewOutcome.status = scope.kind === "ambiguous" ? "needs_clarification" : scope.kind === "not_found" ? "denied" : "unchanged";
      reviewOutcome.reasonCode = `review_${scope.kind}`;
      reviewOutcome.reason = scope.kind === "ambiguous" ? "The review target requires clarification." :
        scope.kind === "not_found" ? "The requested review target was not found." : "The review completed against its resolved scope.";
    }
    await this.settleCandidateFormation(input, decision, omitTaskContext(input.context), progress, index);
    const view = {
      narrative: [],
      evidence,
      constraints: [],
      probes: [],
      withheldCount: 0,
    };
    const space = getNarrativeSpace(index, input.context.narrativeSpaceId);
    const baseMemoryRead: MemoryReadState = {
      spaceId: space.id,
      protocolId: space.protocolId,
      protocolVersion: space.protocolVersion,
      hostVisibleSourceIds: [...input.transcript.visibleSourceIds],
      eligible: [],
      candidates: [],
      selected: [],
      withheld: [],
      depth: "profile",
      completeness: {
        candidateCatalog: scope.kind === "ambiguous" ? "partial" : "complete",
        rawEvidence: request.includeEvidence ? "complete" : "not_requested",
        requiredContent: "complete",
      },
    };
    progress.phase = "compose";
    const baseFrameCandidates = this.composer.buildPromptFrameCandidates(
      { ...view, evidence: [] },
      { ...decision, probes: [] },
    );
    const reviewFrames = this.composer.buildMemoryReviewFrames(review, space.id);
    const frameCandidates = [...baseFrameCandidates, ...reviewFrames];
    const frames = this.composer.applyTokenBudget([
      ...this.composer.buildPromptFrames(
        { ...view, evidence: [] },
        { ...decision, probes: [] },
      ),
      ...reviewFrames,
    ]);
    const memoryRead = finalizeMemoryReadState(
      baseMemoryRead,
      frameCandidates,
      frames,
      {
        spaceId: space.id,
        protocolId: space.protocolId,
        protocolVersion: space.protocolVersion,
        hostVisibleSourceIds: input.transcript.visibleSourceIds,
      },
    );
    const selectedTaskIds = unique([
      ...tasks.map((entry) => entry.task.id),
      ...occurrences.map((entry) => entry.task.id),
      ...memoryUnits.flatMap((unit) => unit.taskId === undefined ? [] : [unit.taskId]),
    ]);
    const visibility = {
      contextTaskIds: selectedTaskIds,
      historyTaskIds: [],
      visibleTaskIds: selectedTaskIds,
    };
    const epochId = `review_${hashContent(`${input.context.sessionId}\0${request.intent}`).slice(0, 24)}`;
    const prepared: PreparedTurn = {
      id: preparedId(input.context.sessionId, input.userObservation.id),
      purpose: "memory_review",
      context: omitTaskContext(input.context),
      userObservationId: input.userObservation.id,
      epochId,
      sourceIds: [...rawSourceIds],
      decision,
      view,
      frames,
      frameSnapshot: frames.map(clonePromptFrame),
      memoryRead,
      visibility,
      stagedPatches,
      immediatePatches,
      stagedCommands,
      protocolPreconditions,
      deferredRoutingPatches: [],
      review,
      preparedAt: this.now(),
    };
    const transferQualification = this.transferredCommitQualification(index, prepared);
    if (transferQualification !== undefined) this.transferredCommitCandidates.set(prepared, transferQualification);
    const auditRecords = auditFromDiagnostics(prepared.context, decision.diagnostics, this.now(), prepared);
    progress.phase = "save_turn";
    await this.updateTurn(input, (document) => {
      preparationRecord(document, input);
      const patches: MemoryPatch[] = [{
        op: "save_turn",
        sessionId: input.context.sessionId,
        turn: turnRecord(prepared, "prepared", prepared.preparedAt),
      }];
      this.engine.applyPatches(document, patches);
    });
    progress.phase = "audit";
    await this.appendAuditRecords(input.context.entityId, auditRecords);
    this.recordSignalUsage(prepared);
    return prepared;
  }

  private async applyRouting(
    input: TurnInput,
    decision: ProtocolDecision,
    rawSourceIds: string[],
  ): Promise<{
    task: TaskState;
    segment: SegmentRecord;
    frozenSegment?: SegmentRecord;
    deferredRoutingPatches: MemoryPatch[];
  }> {
    return this.updateRouting(input, (document) => {
      const recovery = preparationRecord(document, input);
      if (recovery.routing !== undefined) return decodeRecovery<{
        task: TaskState; segment: SegmentRecord; frozenSegment?: SegmentRecord;
        deferredRoutingPatches: MemoryPatch[];
      }>(recovery.routing);
      const spaceId = resolveNarrativeSpaceId(document, input.context.narrativeSpaceId);
      const narrative = getNarrativeState(document, spaceId);
      const session = getOrCreateSession(document, input.context.sessionId);
      const previousTaskId = session.focus.currentThreadId ?? session.currentTaskId;
      const previousSegment = session.activeSegmentId === undefined
        ? undefined
        : narrative.segments.find((segment) => segment.id === session.activeSegmentId);
      const transition = decision.transition ?? { kind: "stay" as const };
      const routingPatches = (decision.stagedPatches ?? []).filter(isRoutingPatch);
      const deferFocus = transition.kind === "switch" && transition.cut === "after_current";
      const deferredRoutingPatches = deferFocus
        ? routingPatches.filter((patch) => patch.op === "set_focus")
        : [];
      this.engine.applyPatches(
        document,
        bindNarrativePatches(
          routingPatches.filter((patch) => !(deferFocus && patch.op === "set_focus")),
          spaceId,
        ),
      );

      let taskId = deferFocus
        ? previousTaskId
        : transition.toTaskId ?? input.context.taskId ?? session.focus.currentThreadId ?? session.currentTaskId;
      let task = taskId === undefined
        ? undefined
        : narrative.tasks.find((candidate) => candidate.id === taskId);
      const explicitTaskId = deferFocus
        ? undefined
        : transition.toTaskId ?? input.context.taskId;
      if (explicitTaskId !== undefined && task === undefined) {
        throw new InvalidMemoryOperationError(
          `Task '${explicitTaskId}' was not found in the current narrative space; refusing focus fallback or implicit task creation`,
        );
      }
      if (explicitTaskId !== undefined && task !== undefined) {
        const accessError = reviewTaskAccessError(task, input.context);
        if (accessError !== undefined) throw new InvalidMemoryOperationError(accessError);
      }
      if (task === undefined) {
        task = createStructuralTask(input, this.now());
        taskId = task.id;
        this.engine.applyPatches(document, bindNarrativePatches([
          { op: "upsert_task", task },
          {
            op: "set_focus",
            sessionId: input.context.sessionId,
            focus: { mainThreadId: task.id, currentThreadId: task.id, currentRole: "mainline" },
          },
        ], spaceId));
      }

      let frozenSegment: SegmentRecord | undefined;
      const switchesBeforeCurrent = transition.kind === "switch" && !deferFocus;
      const taskActiveSegmentId = task.activeSegmentId;
      const handoffSegment = taskActiveSegmentId === undefined
        ? undefined
        : narrative.segments.find((candidate) =>
            candidate.id === taskActiveSegmentId && candidate.sessionId !== input.context.sessionId
          );
      const segmentToFreeze = previousSegment ?? handoffSegment;
      if (switchesBeforeCurrent && segmentToFreeze?.status === "active") {
        frozenSegment = freezeSegment(segmentToFreeze, input.context.turnId, this.now());
        const previousTask = previousTaskId === undefined
          ? undefined
          : narrative.tasks.find((candidate) => candidate.id === previousTaskId);
        this.engine.applyPatches(document, bindNarrativePatches([
          { op: "upsert_segment", segment: frozenSegment },
          ...(previousTask === undefined || previousTask.status === "completed"
            ? []
            : [{
                op: "upsert_task" as const,
                task: { ...previousTask, status: "paused" as const, updatedAt: this.now() },
              }]),
        ], spaceId));
      } else if (
        switchesBeforeCurrent &&
        previousSegment === undefined &&
        handoffSegment !== undefined &&
        ["frozen", "consolidating", "failed"].includes(handoffSegment.status)
      ) {
        frozenSegment = handoffSegment;
      }

      let segment = !switchesBeforeCurrent && previousSegment?.taskId === task.id
        ? previousSegment
        : undefined;
      if (segment === undefined || segment.status !== "active") {
        segment = createSegment(task, input.context, this.now());
      }
      segment = {
        ...segment,
        sourceIds: unique([...segment.sourceIds, ...rawSourceIds]),
        updatedAt: this.now(),
      };
      task = { ...task, activeSegmentId: segment.id, updatedAt: this.now() };
      session.activeSegmentId = segment.id;
      session.epochId = task.epochId;
      this.engine.applyPatches(document, bindNarrativePatches([
        { op: "upsert_task", task },
        { op: "upsert_segment", segment },
      ], spaceId));
      const taskScopedUnits = document.units.filter((unit) =>
        unit.turnId === input.context.turnId && unit.metadata?.requestedScope === "task"
      );
      this.engine.applyPatches(document, taskScopedUnits.map((unit): MemoryPatch => ({
        op: "update_unit",
        unitId: unit.id,
        changes: { scope: "task", scopeId: task.id, taskId: task.id },
      })));
      // Relation creation belongs to the routing transaction.  A valid linked
      // Task must never be committed first and related later, otherwise a
      // failed/omitted relation leaves an indistinguishable orphan Task.
      const linkedIntent = decision.linkedTask;
      const relationSourceIds = linkedIntent?.action === "create"
        ? [...new Set(linkedIntent.sourceTaskIds)]
        : [];
      const allRelationSourcesExist = relationSourceIds.length > 0 && relationSourceIds.every((sourceTaskId) =>
        narrative.tasks.some((candidate) => candidate.id === sourceTaskId),
      );
      if (linkedIntent !== undefined && allRelationSourcesExist) {
        for (const sourceTaskId of relationSourceIds) {
          this.engine.createTaskRelation(document, {
            linkedTaskId: task.id,
            sourceTaskId,
            narrativeSpaceId: spaceId,
            ...(linkedIntent.relationKind === undefined ? {} : {
              relationKind: linkedIntent.relationKind,
            }),
          });
        }
      }
      const result = {
        task,
        segment,
        deferredRoutingPatches,
        ...(frozenSegment === undefined ? {} : { frozenSegment }),
      };
      recovery.routing = encodeRecovery(result);
      return result;
    });
  }

  /** Execute a model-disclosed relation intent against the already-routed Task. */
  private async applyLinkedTaskIntent(
    input: TurnInput,
    decision: ProtocolDecision,
    linkedTaskId: string,
  ): Promise<{
    relations: TaskRelationRecord[];
    reads: TaskRelationReadResult[];
    probes: Probe[];
    warnings: string[];
  }> {
    const intent = decision.linkedTask;
    if (intent === undefined) return { relations: [], reads: [], probes: [], warnings: [] };
    const spaceId = input.context.narrativeSpaceId;
    const result = await this.updateRouting(input, async (document) => {
      const recovery = preparationRecord(document, input);
      if (recovery.linked !== undefined) {
        const saved = decodeRecovery<{
          relations: TaskRelationRecord[]; reads: StoredRead[]; probes: Probe[]; warnings: string[];
        }>(recovery.linked);
        return { ...saved, reads: await Promise.all(saved.reads.map((read) => this.restoreRead(document, read))) };
      }
      const complete = (result: { relations: TaskRelationRecord[]; reads: TaskRelationReadResult[]; probes: Probe[]; warnings: string[] }) => {
        recovery.linked = encodeRecovery({ ...result, reads: result.reads.map(storeRead) });
        return result;
      };
      const space = getNarrativeSpace(document, spaceId);
      const probes: Probe[] = [];
      const warnings: string[] = [];
      const sourceTaskIds = [...new Set(intent.sourceTaskIds)];
      const taskTitle = (taskId: string): string =>
        space.state.tasks.find((task) => task.id === taskId)?.title ?? taskId;
      const availableTitles = space.state.tasks
        .filter((task) => task.id !== linkedTaskId && task.status !== "completed")
        .map((task) => task.title)
        .slice(0, 8);
      const clarify = (question: string, warning: string) => {
        probes.push({
          id: `linked-task:${hashContent(`${input.userObservation.id}\0${intent.action}\0${question}`).slice(0, 24)}`,
          question,
          reason: "The requested related work could not be grounded in the current narrative space.",
          confidence: Math.max(0.5, Math.min(1, intent.confidence)),
        });
        warnings.push(warning);
      };
      const existingRelations = () => space.state.taskRelations.filter((relation) =>
        relation.status === "active" &&
        relation.linkedTaskId === linkedTaskId &&
        (intent.relationIds?.includes(relation.id) === true ||
          sourceTaskIds.includes(relation.sourceTaskId)),
      );
      if (intent.action === "create") {
        if (sourceTaskIds.length === 0) {
          const choices = availableTitles.length === 0 ? "" : ` 当前可关联的工作包括：${availableTitles.join("、")}。`;
          clarify(
            `你希望这项新工作关联哪项已有工作？${choices}`,
            "Linked Task creation was deferred because no source Task was resolved.",
          );
          return complete({ relations: [], reads: [], probes, warnings });
        }
        const missing = sourceTaskIds.filter((sourceTaskId) =>
          sourceTaskId === linkedTaskId || !space.state.tasks.some((task) => task.id === sourceTaskId),
        );
        if (missing.length > 0) {
          const missingTitles = missing.map(taskTitle).join(", ");
          const choices = availableTitles.length === 0 ? "" : ` 可用工作包括：${availableTitles.join("、")}。`;
          clarify(
            `我还不能确定要把哪些现有工作关联到这项工作。请指出具体工作名称或进展。${choices}`,
            `Linked Task relation was not created because source Task(s) were not found: ${missingTitles}.`,
          );
          return complete({ relations: [], reads: [], probes, warnings });
        }
        const currentTask = space.state.tasks.find((task) => task.id === linkedTaskId);
        if (currentTask !== undefined && (
          intent.title !== undefined || intent.summary !== undefined || intent.goal !== undefined ||
          intent.constraints !== undefined || intent.decisions !== undefined
        )) {
          this.engine.applyPatches(document, [{
            op: "upsert_task",
            spaceId: space.id,
            task: {
              ...currentTask,
              ...(intent.title === undefined ? {} : { title: intent.title }),
              ...(intent.summary === undefined ? {} : { summary: intent.summary }),
              ...(intent.goal === undefined ? {} : { goal: intent.goal }),
              ...(intent.constraints === undefined ? {} : { constraints: [...intent.constraints] }),
              ...(intent.decisions === undefined ? {} : { decisions: [...intent.decisions] }),
              updatedAt: this.now(),
            },
          }]);
        }
        const relations = sourceTaskIds.map((sourceTaskId) =>
          this.engine.createTaskRelation(document, {
            linkedTaskId,
            sourceTaskId,
            narrativeSpaceId: space.id,
            ...(intent.relationKind === undefined ? {} : { relationKind: intent.relationKind }),
          }),
        );
        // Establishing an edge is not a request to disclose or import its source.
        return complete({ relations, reads: [], probes, warnings });
      }
      let relations = existingRelations();
      // A linked Task with exactly one active source can be read naturally
      // without forcing the model to repeat an internal relation/source ID.
      // Multiple sources remain ambiguous and must be clarified explicitly.
      if (
        relations.length === 0 &&
        sourceTaskIds.length === 0 &&
        (intent.relationIds === undefined || intent.relationIds.length === 0)
      ) {
        const candidates = space.state.taskRelations.filter((relation) =>
          relation.status === "active" && relation.linkedTaskId === linkedTaskId,
        );
        if (candidates.length === 1) {
          relations = candidates;
        } else if (candidates.length > 1) {
          clarify(
            "当前工作关联了多项来源。你希望读取或同步哪一项？请补充来源工作的名称。",
            "Linked Task relation was ambiguous because multiple active sources matched.",
          );
          return complete({ relations: [], reads: [], probes, warnings });
        }
      }
      if (relations.length === 0) {
        const requested = intent.relationIds?.join(", ") || sourceTaskIds.map(taskTitle).join(", ");
        clarify(
          `我没有找到可以读取的关联工作${requested === "" ? "" : `（${requested}）`}。请告诉我具体要关联的工作。`,
          `Linked Task ${intent.action} requested, but no matching active relation was found.`,
        );
        return complete({ relations: [], reads: [], probes, warnings });
      }
      const reads: TaskRelationReadResult[] = [];
      for (const relation of relations) {
        if (intent.action === "synchronize") {
          await this.engine.synchronizeTaskRelation(document, {
            relationId: relation.id,
            linkedTaskId,
            narrativeSpaceId: space.id,
          });
        }
        const read = await this.engine.readTaskRelation(document, {
          relationId: relation.id,
          linkedTaskId,
          narrativeSpaceId: space.id,
        });
        reads.push(read);
      }
      return complete({ relations: [], reads, probes, warnings });
    });
    return result;
  }

  private async finishTurnInternal(prepared: PreparedTurn, output: TurnOutput): Promise<TurnResult> {
    if (output.finishReason === "tool") {
      this.assertExecution(prepared);
      for (const observation of output.observations) await this.recordObservation(prepared, observation);
      return this.turnResult(prepared, []);
    }
    let commitStage: "turn_persistence" | "routing" | "protocol_commit" | "candidate_commit" = "turn_persistence";
    let hostCompletedAt: number | undefined;
    let preparedOperationResultHash: string | undefined;
    let operationResult = prepared.decision.memoryOperationResult;
    let failedLifecycleEntryId: string | undefined;
    let result;
    try {
      {
        // Host facts survive a later semantic/storage failure. This marker alone
        // never authorizes background replay or a cancelled/superseded execution.
        for (const observation of output.observations) await this.recordObservation(prepared, observation);
        await this.updateTurn(prepared, (document) => {
          const recovery = this.savedPreparation(prepared, document);
          if (recovery.clarification?.transfer !== undefined)
            throw new InvalidMemoryOperationError("Parent handed off its effects through a clarification transfer and cannot complete");
          // Bind reconciliation to the durable pre-commit result at the same
          // point that establishes this finish attempt's host checkpoint.
          preparedOperationResultHash = recovery.operationResult?.hash;
          recovery.hostCompletedAt ??= this.now();
          hostCompletedAt = recovery.hostCompletedAt;
          const session = getOrCreateSession(document, prepared.context.sessionId);
          const turn = findTurnRecord(session, prepared.userObservationId, recovery.spaceId);
          if (turn !== undefined) turn.lifecycle = {
            outcome: "completed", cause: "unknown", observedAt: hostCompletedAt, commitStatus: "prepared",
          };
        });
      }
      commitStage = prepared.routingEffects !== undefined ? "routing" :
        prepared.decision.pendingCandidate !== undefined ? "candidate_commit" : "protocol_commit";
      result = await this.updateTurn(prepared, (document) => {
        const spaceId = resolveNarrativeSpaceId(document, prepared.context.narrativeSpaceId);
        const narrative = getNarrativeState(document, spaceId);
        const session = getOrCreateSession(document, prepared.context.sessionId);
        const existing = findTurnRecord(session, prepared.userObservationId, spaceId);
        if (existing?.status === "finished" || existing?.status === "aborted") {
          return { alreadyFinished: true as const, sourceIds: existing.sourceIds };
        }
        if (session.preparationHead !== undefined && (
          session.preparationHead.userMessageId !== prepared.userObservationId ||
          session.preparationHead.spaceId !== spaceId
        )) {
          throw new InvalidMemoryOperationError("A superseded turn cannot commit its pending effects");
        }
        const recovery = this.assertHostCommit(document, prepared);
        const outcomes = prepared.decision.operationOutcomes;
        if (outcomes !== undefined) {
          const eligibility = resolveOperationEligibility(outcomes);
          const blocked = new Set(eligibility.blockedEntryIds);
          const eligible = new Set(eligibility.submitEligibleEntryIds);
          const executableKeys = new Set([
            ...(prepared.immediatePatches ?? []), ...prepared.stagedPatches,
            ...(prepared.decision.pendingCandidate?.patches ?? []),
          ].map(protocolEffectKey));
          if (prepared.routingEffects !== undefined) {
            for (const patch of prepared.routingEffects.patches) executableKeys.add(protocolEffectKey(patch));
            if (JSON.stringify(prepared.routingEffects.sessionBefore) !== JSON.stringify(prepared.routingEffects.sessionAfter)) {
              executableKeys.add(protocolEffectKey({ op: "set_focus", spaceId: prepared.routingEffects.context.narrativeSpaceId,
                sessionId: prepared.routingEffects.context.sessionId, focus: prepared.routingEffects.sessionAfter.focus }));
            }
          }
          for (const command of prepared.stagedCommands ?? []) executableKeys.add(memoryCommandKey(command));
          for (const entry of outcomes) {
            if (blocked.has(entry.entryId) && entry.effectKeys.some((key) => executableKeys.has(key))) {
              throw new InvalidMemoryOperationError(`Blocked operation '${entry.entryId}' still owns an executable effect`);
            }
            if (entry.status === "prepared" && entry.effectKeys.length > 0 && !eligible.has(entry.entryId)) {
              throw new InvalidMemoryOperationError(`Prepared operation '${entry.entryId}' is outside the submit-eligible dependency closure`);
            }
          }
        }
        const clarificationTarget = recovery.clarification?.origin === undefined ? undefined :
          parseAuthenticatedClarificationOriginTarget(decodeRecovery<ClarificationOrigin>(recovery.clarification.origin).target);
        const formationAnswer = prepared.clarificationAnswerTarget !== undefined || recovery.clarification?.answerId !== undefined &&
          clarificationTarget !== undefined && "kind" in clarificationTarget && clarificationTarget.kind === "formation";
        const historyBefore = effectHistoryBaseline(document);
        const committedPatches: MemoryPatch[] = [];
        const applyCommittedPatches = (patches: MemoryPatch[]) => {
          this.engine.applyPatches(document, patches);
          committedPatches.push(...patches);
        };
        if (recovery?.clarification?.origin !== undefined && recovery.clarification.answerId === undefined) {
          const target = clarificationTarget;
          const selected = target !== undefined && "kind" in target && target.kind === "operations"
            ? new Set(target.entries.map((entry) => entry.entryId)) : new Set<string>();
          if (prepared.decision.operationOutcomes === undefined || prepared.decision.operationOutcomes.some((entry) =>
              selected.has(entry.entryId) && ["prepared", "applied"].includes(entry.status))) {
            throw new InvalidMemoryOperationError("Host memory clarification has no answer; guessed effects cannot commit");
          }
        }
        if (prepared.routingEffects !== undefined) {
          const pending = prepared.routingEffects;
          const requiredRelation = prepared.decision.linkedTask;
          const preparedRelations = [...pending.relations, ...pending.patches.flatMap((patch) =>
            patch.op === "upsert_task_relation" ? [patch.relation] : [])];
          if (requiredRelation?.action === "create" &&
              (requiredRelation.sourceTaskIds.length === 0 || requiredRelation.sourceTaskIds.some((sourceTaskId) =>
                !preparedRelations.some((relation) => relation.linkedTaskId === prepared.taskId &&
                  relation.sourceTaskId === sourceTaskId && relation.status === "active")))) {
            throw new InvalidMemoryOperationError("Required Task relation remains unresolved; no routing effects were committed");
          }
          // Common host-success and current-user evidence checks were performed above.
          // Routing still owns its payload identity and baseline validation.
          if (pending.context.sessionId !== prepared.context.sessionId ||
            pending.context.turnId !== prepared.context.turnId || pending.userObservationId !== prepared.userObservationId ||
            pending.context.entityId !== prepared.context.entityId || pending.context.narrativeSpaceId !== spaceId ||
            recovery.routingEffects?.hash !== encodeRecovery(pending).hash) {
            throw new InvalidMemoryOperationError("Routing commit lacks matching preparation, user evidence or host completion");
          }
          applyRoutingEffects(this.engine, document, pending);
          committedPatches.push(...pending.patches, { op: "set_focus", spaceId,
            sessionId: pending.context.sessionId, focus: pending.sessionAfter.focus });
        }
        // Keep structural/semantic commit failures separate from candidate validation.
        if (prepared.decision.pendingCandidate === undefined) commitStage = "protocol_commit";
        validateProtocolPreconditions(document, spaceId, prepared.protocolPreconditions ?? []);
        if (prepared.decision.operationOutcomes === undefined && prepared.decision.candidateFormation?.lifecycle !== undefined &&
            prepared.decision.candidateFormation.status === "ready") {
          assertLifecycleCommit(document, prepared.context, prepared.decision.candidateFormation.lifecycle);
        }
        for (const check of prepared.decision.lifecycleChecks ?? []) {
          if (prepared.decision.operationOutcomes?.some((entry) => entry.entryId === check.entryId &&
              ["prepared", "unchanged"].includes(entry.status))) {
            try { assertLifecycleCommit(document, prepared.context, check.lifecycle); }
            catch (error) { failedLifecycleEntryId = check.entryId; throw error; }
          }
        }
        // Another Session may have committed the same exact meaning since
        // preparation. Reject the stale creation atomically; a new request can
        // understand and reinforce that real object instead of duplicating it.
        for (const proposed of formationEffects(prepared.decision).flatMap((patch) =>
          patch.op === "upsert_narrative" && !narrative.items.some((item) => item.id === patch.item.id) ? [patch.item] : [])) {
          if (narrative.items.some((item) => item.id !== proposed.id &&
              (item.status === "candidate" || item.status === "published") && sameNarrativeMeaning(item, proposed))) {
            throw new InvalidMemoryOperationError("The same memory was committed after preparation; send the request again to use its current state.");
          }
        }
        if (prepared.immediatePatches !== undefined) {
          const patches = formationAnswer ? prepared.immediatePatches.filter((patch) =>
            patch.op !== "upsert_task" && patch.op !== "set_focus") : prepared.immediatePatches;
          if (filterStaleProbeResolutionPatches(document, patches, spaceId).length !== patches.length) {
            throw new InvalidMemoryOperationError("Accepted Probe resolution changed before commit; no effect committed");
          }
          applyCommittedPatches(rebaseNarrativePatches(document, patches, spaceId));
        }
        this.engine.applyCommands(document, prepared.stagedCommands ?? []);
        const outputSourceIds: string[] = [];
        for (const observation of output.observations) {
          const eventId = `observation:${observation.id}`;
          if (this.engine.markEventProcessed(document, eventId, this.processedEventLimit)) {
            outputSourceIds.push(...this.engine.appendObservation(document, {
              ...observation,
              context: prepared.purpose === "task" && prepared.taskId !== undefined
                ? { ...observation.context, taskId: prepared.taskId }
                : omitTaskContext(observation.context),
            }).map((unit) => unit.id));
          }
        }
        if (
          output.finishReason === "complete" &&
          prepared.decision.pendingProbeProposals !== undefined
        ) {
          const probePatches: MemoryPatch[] = [];
          for (const proposal of prepared.decision.pendingProbeProposals) {
              const probe = materializePendingProbeProposal(
                document,
                prepared.context,
                proposal,
                this.now(),
              );
              if (probe !== undefined) {
                probePatches.push({
                  op: "upsert_probe",
                  spaceId,
                  probe,
                });
              }
              else throw new InvalidMemoryOperationError("Accepted Probe proposal became unavailable before commit");
          }
          applyCommittedPatches(probePatches);
        }
        if (
          output.finishReason === "complete"
        ) {
          const stagedPatches = formationAnswer ? prepared.stagedPatches.filter((patch) =>
            patch.op !== "upsert_task" && patch.op !== "set_focus") : prepared.stagedPatches;
          applyCommittedPatches(bindNarrativePatches(stagedPatches, spaceId));
        }
        const factIds = document.units.filter((unit) => unit.level === "raw" &&
          unit.sessionId === prepared.context.sessionId && unit.turnId === prepared.context.turnId &&
          (existing?.sourceIds.includes(unit.id) || outputSourceIds.includes(unit.id))).map((unit) => unit.id);
        if (prepared.routingEffects !== undefined && prepared.taskId !== undefined) {
          for (const unit of document.units.filter((unit) => factIds.includes(unit.id))) {
            unit.taskId = prepared.taskId;
            if (unit.scope === "task" || unit.metadata?.requestedScope === "task") {
              unit.scope = "task"; unit.scopeId = prepared.taskId;
            }
          }
        }
        const segment = prepared.purpose === "task"
          ? narrative.segments.find((candidate) => candidate.id === prepared.segmentId)
          : undefined;
        if (segment !== undefined) {
          applyCommittedPatches(bindNarrativePatches([{
            op: "upsert_segment",
            segment: {
              ...segment,
              sourceIds: unique([...segment.sourceIds, ...factIds, ...outputSourceIds]),
              updatedAt: this.now(),
            },
          }], spaceId));
        }
        const status = "finished";
        applyCommittedPatches([{
          op: "save_turn",
          sessionId: prepared.context.sessionId,
          turn: {
            ...turnRecord(prepared, status, existing?.createdAt, this.now()),
            sourceIds: unique([...(existing?.sourceIds ?? []), ...factIds, ...outputSourceIds]),
          },
        }]);
        if (prepared.decision.pendingCandidate !== undefined) {
          commitStage = "candidate_commit";
          const pending = prepared.decision.pendingCandidate;
          if (pending.context.sessionId !== prepared.context.sessionId ||
            pending.context.turnId !== prepared.context.turnId || pending.userObservationId !== prepared.userObservationId) {
            throw new InvalidMemoryOperationError("Candidate commit lacks matching host completion");
          }
          if (pending.patches.some((patch) => patch.op === "decide_candidate" && patch.decision.before.scope === "task")) {
            const currentTaskId = session.narrativeSpaceId === spaceId
              ? session.focus.currentThreadId ?? session.currentTaskId ?? recovery.initialTaskId
              : recovery.initialTaskId;
            if (pending.context.taskId !== recovery.initialTaskId || pending.context.taskId !== currentTaskId) {
              throw new InvalidMemoryOperationError("Candidate decision requires the unchanged current Task; switch before deciding");
            }
          }
          validateCandidateEffect(document, pending, this.now());
          applyCommittedPatches(pending.patches);
          operationResult = {
            ...pending.result, status: "applied",
            reason: pending.result.operation === "create_candidate" ? "Candidate saved; it remains unconfirmed." :
              pending.result.operation === "confirm_candidate" ? "Candidate confirmed and published." : "Candidate rejected and retained as history.",
            reasonCode: pending.result.operation === "create_candidate" ? "candidate_persisted" : "candidate_decision_applied",
            trace: normalizeOperationTrace([
              ...(pending.result.trace ?? []),
              { stage: "turn_persistence", status: "completed", code: "host_completed" },
              { stage: "candidate_commit", status: "completed", code: "candidate_committed" },
            ], this.now()),
          };
          operationResult = settleOperationResult(operationResult, "committed", "candidate_committed", "Candidate effects committed after host success.", "candidate_commit");
          recovery.operationResult = encodeRecovery(operationResult);
          recovery.operationTrace = encodeRecovery(operationResult.trace);
          delete recovery.notification;
        }
        const operationReceipt = prepared.decision.memoryOperationResult;
        if (prepared.decision.pendingCandidate === undefined && operationReceipt !== undefined &&
            (prepared.decision.operationOutcomes !== undefined || operationReceipt.status === "prepared") &&
            ["integrate_memory", "create_candidate"].includes(operationReceipt.operation)) {
          const receipt = operationReceipt;
          const items = (receipt.items ?? []).map((expected) => {
            const actual = narrative.items.find((item) => item.id === expected.itemId);
            if (actual === undefined || (actual.revision ?? 1) !== expected.revision || actual.status !== expected.status) {
              throw new InvalidMemoryOperationError("Formation object did not match its committed effect");
            }
            return { ...expected, itemId: actual.id, revision: actual.revision ?? 1, status: actual.status,
              effectiveState: narrativeItemEffectiveState(actual, this.now(), narrative.tasks),
              ...(actual.scopeId === undefined ? {} : { scopeId: actual.scopeId }) };
          });
          if (items.length === 0 && receipt.lifecycle === undefined && receipt.outcomeVersion !== 1) throw new InvalidMemoryOperationError("Formation has no committed object");
          const unchanged = items.every((item) => item.change === "unchanged") && !(receipt.outcomes?.some((entry) => entry.status === "prepared"));
          const evidenceOnly = items.length > 0 && items.every((item) => item.change === "evidence_only" || item.change === "unchanged");
          const formationCommitted = prepared.decision.candidateFormation !== undefined && items.length > 0;
          operationResult = { ...receipt, items, status: unchanged ? "unchanged" : "applied",
            reason: items.length === 0 && receipt.lifecycle === undefined ? receipt.reason : receipt.lifecycle !== undefined ? unchanged
              ? "Verified current state; the selected memory was already deleted or the exact scope had no actionable L1-L5 memory. Raw and history retained."
              : receipt.lifecycle.partial === true
                ? "Partial forgetting committed as a new version; only the remaining meaning loads with its original adoption state. Raw, Tasks and full version history retained."
                : "Logical deletion committed; selected L1-L5 memory no longer loads. Raw, Tasks and history retained." :
              unchanged ? "Verified the existing memory; no memory object changed." :
              evidenceOnly ? "Existing memory retained; only supporting evidence was added." :
                items.length > 0 ? "Memory integration committed; each object retains the reported status." :
                  "Accepted supporting operations committed; consult each requested operation's result for any uncompleted memory change.",
            reasonCode: !formationCommitted
              ? receipt.reasonCode ?? (unchanged ? "operations_unchanged" : "operations_committed")
              : unchanged ? "formation_unchanged" : "formation_persisted",
            trace: normalizeOperationTrace([...(receipt.trace ?? []),
              { stage: "turn_persistence", status: "completed", code: "host_completed" },
              { stage: "protocol_commit", status: "completed", code: !formationCommitted
                ? unchanged ? "operations_unchanged" : "operations_committed"
                : unchanged ? "formation_unchanged" : "formation_committed" }], this.now()) };
          operationResult = settleOperationResult(operationResult, "committed", "effects_committed", "Accepted effects committed after host success.", "protocol_commit");
          recovery!.operationResult = encodeRecovery(operationResult);
          recovery!.operationTrace = encodeRecovery(operationResult.trace);
          delete recovery!.notification;
        }
        if (prepared.decision.pendingCandidate === undefined && operationResult?.status === "needs_clarification" &&
            operationResult.outcomes?.some((entry) => entry.kind === "role" && entry.status === "prepared" &&
              entry.effectKeys.length > 0)) {
          operationResult = settleOperationResult({ ...operationResult, status: "applied",
            reason: "Accepted formation operations committed after host success; unresolved candidate operations remain pending." },
            "committed", "effects_committed", "Accepted formation operations committed after host success.", "protocol_commit");
          recovery!.operationResult = encodeRecovery(operationResult);
          recovery!.operationTrace = encodeRecovery(operationResult.trace);
        }
        if (recovery !== undefined) {
          if (operationResult?.outcomeVersion === 1) {
            operationResult = settleOperationResult(operationResult, "committed", "effects_committed", "Host completed; accepted operations settled.", "protocol_commit");
            operationResult.status = indexedOperationStatus(operationResult.outcomes!);
            recovery.operationResult = encodeRecovery(operationResult);
          }
          // Completed turns retain identity, not executable preparation snapshots.
          settleClarificationClaim(session, recovery, "applied");
          clearPendingTurnEffects(recovery);
        }
        let frozenSegment = prepared.routingEffects?.frozenSegmentId === undefined ? undefined :
          narrative.segments.find((entry) => entry.id === prepared.routingEffects?.frozenSegmentId);
        if (
          prepared.purpose === "task" &&
          output.finishReason === "complete" &&
          prepared.decision.transition?.kind === "switch" &&
          prepared.decision.transition.cut === "after_current" &&
          segment !== undefined
        ) {
          frozenSegment = freezeSegment(segment, prepared.context.turnId, this.now());
          applyCommittedPatches(bindNarrativePatches([
            { op: "upsert_segment", segment: frozenSegment },
            ...prepared.deferredRoutingPatches,
          ], spaceId));
          const routedSession = getOrCreateSession(document, prepared.context.sessionId);
          routedSession.activeSegmentId = undefined;
        }
        this.engine.reconcileDerived(document);
        if (recovery !== undefined) recovery.effectHistory = committedEffectHistory(historyBefore, document, recovery,
          operationResult?.outcomes ?? prepared.decision.operationOutcomes ?? [], committedPatches, prepared.stagedCommands);
        if (output.finishReason === "complete") {
          const sourceIds = new Set(document.units
            .filter((unit) => unit.level === "raw" && unit.sessionId === prepared.context.sessionId &&
              unit.turnId === prepared.context.turnId && unit.sourceIds.includes(prepared.userObservationId))
            .flatMap((unit) => unit.sourceIds));
          const sourceStatus = operationResult?.status === "unknown" ? "unknown" as const :
            operationResult?.status === "needs_clarification" ? "partial" as const :
              operationResult?.status === "failed" ? "failed_safe" as const : "integrated" as const;
          for (const sourceId of sourceIds) {
            const source = document.rawSources.find((entry) => entry.sourceId === sourceId);
            if (source?.replayRoot === true) {
              source.hostEvidenceRef = recovery?.turnId ?? prepared.context.turnId;
              updateRawSourceIntegration(document, sourceId, spaceId, {
                status: sourceStatus,
                attemptTurnId: prepared.context.turnId,
                resultRef: recovery?.turnId,
              }, this.now());
            }
          }
        }
        return {
          alreadyFinished: false as const,
          sourceIds: outputSourceIds,
          lifecycle: readTurnLifecycle(findTurnRecord(session, prepared.userObservationId, spaceId)),
          effectHistory: recovery?.effectHistory,
          ...(frozenSegment === undefined ? {} : { frozenSegment }),
        };
      }, true);
    } catch (error) {
      // A lost storage acknowledgement must not turn durable success into failure.
      let saved: MemoryDocument;
      try { saved = await this.engine.openSnapshot(prepared.context); }
      catch {
        const qualification = this.transferredCommitCandidates.get(prepared);
        if (qualification !== undefined) {
          this.transferredCommitQualifications.set(prepared, {
            ...qualification, commitStage, hostCompletedAt, preparedOperationResultHash,
          });
        }
        const pending = prepared.decision.pendingCandidate?.result ?? prepared.decision.memoryOperationResult;
        const unknown = pending === undefined ? undefined : settleOperationResult({ ...pending, status: "unknown",
          reasonCode: "commit_unverified", reason: "Commit acknowledgement and read-only reconciliation are unavailable. Do not replay." },
          "unknown", "commit_unverified", "Read-only reconciliation is required before any retry.", commitStage);
        return { ...this.turnResult(prepared, []), ...(unknown === undefined ? {} : { operationResult: unknown }),
          lifecycle: { outcome: "unknown", cause: "unknown", observedAt: this.now(), commitStatus: "unknown" } };
      }
      const savedSession = saved.sessions.find((entry) => entry.sessionId === prepared.context.sessionId);
      if (savedSession !== undefined && findTurnRecord(savedSession, prepared.userObservationId, prepared.context.narrativeSpaceId)?.status === "finished") {
        return this.savedTurnResult(prepared, saved);
      }
      this.assertExecution(prepared);
      const pendingResult = prepared.decision.pendingCandidate?.result ?? prepared.decision.memoryOperationResult;
      if (error instanceof InvalidMemoryOperationError &&
          error.message === "Required Task relation remains unresolved; no routing effects were committed" &&
          pendingResult !== undefined) {
        const failed = settleOperationResult({ ...pendingResult, status: "failed", reason: error.message,
          reasonCode: "formation_persistence_failed", trace: normalizeOperationTrace([
            ...(pendingResult.trace ?? []),
            { stage: commitStage, status: "failed", code: "formation_persistence_failed", detail: error.message },
          ], this.now()) }, "failed", "commit_failed", error.message, commitStage);
        await this.updateTurn(prepared, (document) => {
          const recovery = this.savedPreparation(prepared, document);
          this.recordCommitFailure(document, prepared);
          recovery.operationResult = encodeRecovery(failed);
          recovery.operationTrace = encodeRecovery(failed.trace);
          delete recovery.notification;
        });
        return { ...this.savedTurnResult(prepared, await this.engine.openSnapshot(prepared.context)), operationResult: failed };
      }
      if (pendingResult === undefined || prepared.decision.operationOutcomes === undefined && pendingResult.status !== "prepared") {
        await this.updateTurn(prepared, (document) => {
          const recovery = this.savedPreparation(prepared, document);
          this.recordCommitFailure(document, prepared);
          recovery.operationTrace = encodeRecovery(normalizeOperationTrace([
            ...(recovery.hostCompletedAt === undefined ? [] :
              [{ stage: "turn_persistence" as const, status: "completed" as const, code: "host_completed" }]),
            { stage: commitStage, status: "failed", code: commitStage === "routing" ? "routing_persistence_failed" :
                commitStage === "turn_persistence" ? "turn_persistence_failed" : "protocol_persistence_failed",
              errorType: error instanceof Error ? error.name : "UnknownError",
              detail: error instanceof Error ? error.message : String(error) },
          ], this.now()));
        });
        throw error;
      }
      const failed: MemoryOperationResult = settleOperationResult({
        ...pendingResult, status: "failed",
        ...(pendingResult.outcomes === undefined ? {} : { outcomes: pendingResult.outcomes.map((entry) => {
          const staleLifecycle = entry.entryId === failedLifecycleEntryId && entry.status === "unchanged";
          // A protocol precondition is captured over the complete accepted
          // transaction snapshot. If its target changed, unchanged claims from
          // that same snapshot are no longer verified either.
          const staleProtocolTarget = error instanceof InvalidMemoryOperationError &&
            error.message.startsWith("Protocol target '") && error.message.endsWith(" changed after preparation") &&
            entry.purpose === "request" && entry.status === "unchanged";
          if (!staleLifecycle && !staleProtocolTarget) return entry;
          return { ...entry, status: "failed" as const, stage: commitStage,
            reasonCode: staleLifecycle ? "lifecycle_baseline_changed" : "protocol_baseline_changed",
            reason: staleLifecycle ? "The scope changed after preparation; the no-change result is no longer verified."
              : "A protocol target changed after preparation; the no-change result is no longer verified.",
          };
        }) }),
        reason: error instanceof InvalidMemoryOperationError ? error.message : "Memory commit failed after the host completed; the prepared effect was not applied.",
        reasonCode: pendingResult.operation === "integrate_memory" ? "formation_persistence_failed" : "candidate_persistence_failed",
        trace: normalizeOperationTrace([
          ...(pendingResult.trace ?? []),
          ...(savedSession?.preparations?.find((entry) => entry.userMessageId === prepared.userObservationId &&
            entry.spaceId === prepared.context.narrativeSpaceId)?.hostCompletedAt === undefined ? [] :
            [{ stage: "turn_persistence" as const, status: "completed" as const, code: "host_completed" }]),
          { stage: commitStage, status: "failed", code: pendingResult.operation === "integrate_memory" ? "formation_persistence_failed" : "candidate_persistence_failed", errorType: error instanceof Error ? error.name : "UnknownError" },
        ], this.now()),
      }, "failed", "commit_failed", "No completed commit was found; accepted effects did not commit.", commitStage);
      // Ordinary turns retain original-turn recovery. A failed transferred claim
      // is invalidated; it never advertises the ordinary recovery capability.
      await this.updateTurn(prepared, (document) => {
        const recovery = this.savedPreparation(prepared, document);
        this.recordCommitFailure(document, prepared);
        recovery.operationResult = encodeRecovery(failed);
        recovery.operationTrace = encodeRecovery(failed.trace);
        delete recovery.notification;
      });
      const originalTurn = savedSession && findTurnRecord(savedSession, prepared.userObservationId, prepared.context.narrativeSpaceId);
      return { ...this.savedTurnResult(prepared, await this.engine.openSnapshot(prepared.context)), operationResult: failed,
        ...(originalTurn?.status === "prepared" && !(error instanceof InvalidMemoryOperationError) &&
            !savedSession?.preparations?.some((entry) => entry.userMessageId === prepared.userObservationId &&
              entry.spaceId === prepared.context.narrativeSpaceId && entry.continuation !== undefined)
          ? { commitRecovery: "revalidate_original_turn" as const } : {}) };
    }
    if (result.alreadyFinished) return this.savedTurnResult(prepared, await this.engine.open(prepared.context));
    // Once committed, cancellation can stop later work but cannot erase its receipt.
    if (result.frozenSegment !== undefined) {
      this.scheduleConsolidation(prepared.context, result.frozenSegment,
        prepared.decision.transition?.cut === "after_current" || result.frozenSegment.branchRole === "aside" ? "completed" : "suspended");
    }
    const committedUnitIds = (output.finishReason === "complete" ? prepared.stagedPatches : [])
      .filter((patch): patch is Extract<MemoryPatch, { op: "add_unit" }> => patch.op === "add_unit")
      .map((patch) => patch.unit.id);
    // Return the same JSON-shaped receipt that is stored for replay.  Optional
    // fields with `undefined` values are omitted by encodeRecovery; exposing
    // them only on the first response would make an idempotent replay differ
    // despite having the same committed effects.
    const replayableOperationResult = operationResult === undefined ? undefined :
      decodeRecovery<MemoryOperationResult>(encodeRecovery(operationResult));
    return { ...this.turnResult(prepared, committedUnitIds), lifecycle: result.lifecycle,
      ...(result.effectHistory === undefined ? {} : { effectHistory: result.effectHistory }),
      ...(replayableOperationResult === undefined ? {} : { operationResult: replayableOperationResult }) };
  }

  /** Shared transaction gate for routing, protocol/L1-L5, formation and candidate effects.
   * Execution/head checks run in updateTurn, including immediately before durable save. */
  private assertHostCommit(document: MemoryDocument, prepared: PreparedTurn) {
    const space = getNarrativeSpace(document, prepared.context.narrativeSpaceId);
    const session = getOrCreateSession(document, prepared.context.sessionId);
    const turn = findTurnRecord(session, prepared.userObservationId, space.id);
    const recovery = this.savedPreparation(prepared, document);
    if (recovery.clarification?.transfer !== undefined || turn?.status !== "prepared" || turn.lifecycle?.outcome !== "completed" ||
        recovery.hostCompletedAt === undefined || recovery.turnId !== prepared.context.turnId ||
        recovery.protocolId !== space.protocolId || recovery.protocolVersion !== space.protocolVersion || space.status !== "active" ||
        turn.recovery?.hash !== finishRecovery(prepared).hash ||
        !document.units.some((unit) => unit.level === "raw" && unit.status === "active" &&
          unit.sessionId === prepared.context.sessionId && unit.turnId === prepared.context.turnId &&
          unit.sourceIds.includes(prepared.userObservationId) && unit.metadata?.observationRole === "user" &&
          recovery.sourceIds.includes(unit.id))) {
      throw new InvalidMemoryOperationError("Effect commit lacks matching preparation, user evidence or host completion");
    }
    return recovery;
  }

  private recordCommitFailure(document: MemoryDocument, prepared: PreparedTurn): void {
    const recovery = this.savedPreparation(prepared, document);
    const session = getOrCreateSession(document, prepared.context.sessionId);
    const turn = findTurnRecord(session, prepared.userObservationId, recovery.spaceId);
    if (turn !== undefined) turn.lifecycle = { outcome: recovery.hostCompletedAt === undefined ? "unknown" : "completed",
      cause: "unknown", observedAt: this.now(), commitStatus: "failed" };
    if (recovery.hostCompletedAt !== undefined) {
      const sourceIds = new Set(document.units
        .filter((unit) => unit.level === "raw" && unit.sessionId === prepared.context.sessionId &&
          unit.turnId === prepared.context.turnId && unit.sourceIds.includes(prepared.userObservationId))
        .flatMap((unit) => unit.sourceIds));
      for (const sourceId of sourceIds) {
        const source = document.rawSources.find((entry) => entry.sourceId === sourceId);
        if (source?.replayRoot === true) updateRawSourceIntegration(document, sourceId, recovery.spaceId, {
          status: "failed_safe", attemptTurnId: prepared.context.turnId,
        }, this.now());
      }
    }
    if (recovery.continuation !== undefined) {
      settleClarificationClaim(session, recovery, "invalidated");
      clearPendingTurnEffects(recovery);
      if (turn !== undefined) delete turn.recovery;
    }
  }

  private transferredCommitQualification(document: MemoryDocument, prepared: PreparedTurn): TransferredCommitQualification | undefined {
    const spaceId = resolveNarrativeSpaceId(document, prepared.context.narrativeSpaceId);
    const session = document.sessions.find((entry) => entry.sessionId === prepared.context.sessionId);
    const child = session?.preparations?.find((entry) =>
      entry.userMessageId === prepared.userObservationId && entry.turnId === prepared.context.turnId && entry.spaceId === spaceId);
    if (child === undefined || child.continuation === undefined) return undefined;
    const continuation = child.continuation;
    const parent = session?.preparations?.find((entry) => {
      const transfer = entry.clarification?.transfer;
      const claimant = transfer?.claimedBy;
      return transfer?.status === "claimed" && transfer.packageHash !== undefined &&
        transfer.parentTurnId !== undefined && transfer.parentInputHash !== undefined &&
        claimant?.userMessageId === prepared.userObservationId && claimant.spaceId === spaceId &&
        claimant.turnId === prepared.context.turnId && claimant.inputHash === child.inputHash &&
        claimant.continuationHash === continuation.hash;
    });
    const transfer = parent?.clarification?.transfer;
    if (transfer === undefined || parent === undefined || transfer.packageHash === undefined ||
        transfer.parentTurnId === undefined || transfer.parentInputHash === undefined) return undefined;
    return {
      entityId: document.entityId,
      sessionId: prepared.context.sessionId,
      spaceId,
      childTurnId: prepared.context.turnId,
      childUserMessageId: prepared.userObservationId,
      parentTurnId: transfer.parentTurnId,
      parentInputHash: transfer.parentInputHash,
      packageHash: transfer.packageHash,
      continuationHash: continuation.hash,
      childInputHash: child.inputHash,
      commitStage: prepared.routingEffects !== undefined ? "routing" :
        prepared.decision.pendingCandidate !== undefined ? "candidate_commit" : "protocol_commit",
    };
  }

  private inspectTransferredCommit(
    document: MemoryDocument,
    prepared: PreparedTurn,
    qualification: TransferredCommitQualification,
  ): { kind: "rejected"; reason: string } | { kind: "unknown"; reason: string } |
    { kind: "receipt" | "invalidated" | "claimed"; spaceId: string } {
    if (document.entityId !== qualification.entityId || prepared.context.entityId !== qualification.entityId ||
        prepared.context.sessionId !== qualification.sessionId || prepared.context.turnId !== qualification.childTurnId ||
        prepared.userObservationId !== qualification.childUserMessageId) {
      return { kind: "rejected", reason: "Transferred child entity/session/turn identity differs" };
    }
    const spaceId = resolveNarrativeSpaceId(document, prepared.context.narrativeSpaceId);
    if (spaceId !== qualification.spaceId) return { kind: "rejected", reason: "Transferred child narrative-space identity differs" };
    const session = document.sessions.find((entry) => entry.sessionId === qualification.sessionId);
    if (session === undefined) return { kind: "rejected", reason: "Transferred child session is unavailable" };
    const child = session.preparations?.find((entry) =>
      entry.userMessageId === prepared.userObservationId && entry.turnId === prepared.context.turnId && entry.spaceId === spaceId);
    if (child === undefined || child.inputHash !== qualification.childInputHash) {
      return { kind: "rejected", reason: "Transferred child preparation identity differs" };
    }
    const parent = session.preparations?.find((entry) =>
      entry.turnId === qualification.parentTurnId && entry.inputHash === qualification.parentInputHash && entry.spaceId === spaceId);
    const transfer = parent?.clarification?.transfer;
    const claimant = transfer?.claimedBy;
    if (parent === undefined || transfer === undefined || claimant === undefined ||
        transfer.packageHash !== qualification.packageHash || transfer.parentTurnId !== qualification.parentTurnId ||
        transfer.parentInputHash !== qualification.parentInputHash || claimant.userMessageId !== prepared.userObservationId ||
        claimant.spaceId !== spaceId || claimant.turnId !== prepared.context.turnId ||
        claimant.inputHash !== qualification.childInputHash || claimant.continuationHash !== qualification.continuationHash) {
      return { kind: "rejected", reason: "Transferred parent/claim identity differs" };
    }
    const turn = findTurnRecord(session, prepared.userObservationId, spaceId);
    if (turn === undefined) return { kind: "rejected", reason: "Transferred child turn is unavailable" };
    if (transfer.status === "applied" && turn.status === "finished" && turn.lifecycle?.outcome === "completed" &&
        turn.lifecycle.commitStatus === "committed" && child.operationResult !== undefined) {
      return { kind: "receipt", spaceId };
    }
    if (transfer.status === "invalidated" && turn.lifecycle?.commitStatus === "failed" &&
        child.operationResult !== undefined && turn.recovery === undefined) {
      return { kind: "invalidated", spaceId };
    }
    if (transfer.status !== "claimed") return { kind: "unknown", reason: "Transferred claim is not in a reconcilable claimed state" };
    if (session.preparationHead?.userMessageId !== prepared.userObservationId || session.preparationHead.spaceId !== spaceId) {
      return { kind: "unknown", reason: "A newer preparation has replaced the transferred child head" };
    }
    if (qualification.hostCompletedAt === undefined) return { kind: "unknown", reason: "Transferred child has no qualified host-completion checkpoint" };
    if (child.continuation?.hash !== qualification.continuationHash) return { kind: "unknown", reason: "Transferred child continuation hash changed after preparation" };
    if (child.operationResult?.hash !== qualification.preparedOperationResultHash) return { kind: "unknown", reason: "Transferred child prepared result hash changed after preparation" };
    if (child.effectHistory !== undefined) return { kind: "unknown", reason: "Transferred child already has effect history without a terminal transfer receipt" };
    if (turn.status !== "prepared" || turn.lifecycle?.outcome !== "completed" ||
        turn.lifecycle.observedAt !== qualification.hostCompletedAt || turn.lifecycle.commitStatus !== "prepared" ||
        child.hostCompletedAt !== qualification.hostCompletedAt) {
      return { kind: "unknown", reason: "Transferred child host-completion checkpoint changed after preparation" };
    }
    if (turn.recovery?.hash !== finishRecovery(prepared).hash) return { kind: "unknown", reason: "Transferred child finish-recovery hash changed after preparation" };
    return { kind: "claimed", spaceId };
  }

  private unknownTransferredReconciliation(
    prepared: PreparedTurn,
    qualification: TransferredCommitQualification,
    reason: string,
  ): Extract<TransferredCommitReconciliation, { status: "unknown" }> {
    const pending = prepared.decision.pendingCandidate?.result ?? prepared.decision.memoryOperationResult;
    const operationResult = pending === undefined ? undefined : settleOperationResult({
      ...pending,
      status: "unknown",
      reasonCode: "commit_unverified",
      reason,
    }, "unknown", "commit_unverified", reason, qualification.commitStage);
    return {
      status: "unknown",
      result: {
        ...this.turnResult(prepared, []),
        ...(operationResult === undefined ? {} : { operationResult }),
        lifecycle: { outcome: "unknown", cause: "unknown", observedAt: this.now(), commitStatus: "unknown" },
      },
      reason,
    };
  }

  private savedPreparation(prepared: PreparedTurn, document: MemoryDocument) {
    const recovery = document.sessions.find((session) => session.sessionId === prepared.context.sessionId)?.preparations?.find((entry) =>
      entry.userMessageId === prepared.userObservationId && entry.turnId === prepared.context.turnId &&
      entry.spaceId === resolveNarrativeSpaceId(document, prepared.context.narrativeSpaceId));
    if (recovery === undefined) throw new InvalidMemoryOperationError("Candidate operation preparation is unavailable");
    return recovery;
  }

  /** Reuse preparation/routing guards; binding cannot create fresh execution authority. */
  private assertQuestionTargetsCurrent(prepared: PreparedTurn, document: MemoryDocument, spaceId: string, target: unknown): void {
    const saved = this.savedPreparation(prepared, document);
    const view = this.engine.cloneDocument(document);
    if (saved.routingEffects !== undefined) applyRoutingEffects(this.engine, view, decodeRecovery<PendingRoutingEffects>(saved.routingEffects));
    const original = this.executions.get(prepared.context.sessionId)!.input;
    const session = view.sessions.find((entry) => entry.sessionId === prepared.context.sessionId);
    const focus = session?.narrativeSpaceId === spaceId ? session.focus.currentThreadId ?? session.currentTaskId : undefined;
    // Profile prompts may carry a virtual Task, and exact-candidate prompts
    // omit Task presentation fields. Neither changes the authorized Task.
    // Routing has already authenticated its original session and effects on
    // the clone; otherwise use the invocation's frozen initial context.
    const taskId = saved.routingEffects === undefined ? saved.initialTaskId : focus;
    if (taskId !== focus) throw new InvalidMemoryOperationError("Question Task focus changed after preparation");
    const context = { ...prepared.context, taskId, now: this.now(), narrativeSpaceId: spaceId };
    if (taskId !== undefined && !getNarrativeSpace(view, spaceId).state.tasks.some((task) => task.id === taskId &&
        task.application === context.application && (task.visibility !== "session" || task.ownerSessionId === context.sessionId))) {
      throw new InvalidMemoryOperationError("Question Task is no longer accessible");
    }
    if (prepared.purpose === "memory_review" && prepared.review?.scope.kind === "ambiguous") {
      if (JSON.stringify(target) !== JSON.stringify(prepared.review.scope)) throw new InvalidMemoryOperationError("Review question scope differs from preparation");
      return;
    }
    let operations = target as PendingOperationsTarget | undefined;
    // Old singleton envelopes require the same unique durable pending fact.
    // Missing baselines are never reconstructed from the current document.
    if (operations?.kind !== "operations") {
      const entries = prepared.decision.pendingClarifications ?? [];
      if (entries.length !== 1 || JSON.stringify(entries[0]!.target) !== JSON.stringify(target) || entries[0]!.entryId === undefined) {
        throw new InvalidMemoryOperationError("Legacy question has no unique registered frozen target");
      }
      operations = { kind: "operations", entries: [{ ...entries[0]!, entryId: entries[0]!.entryId! }] };
    }
    if (!Array.isArray(operations.entries) || operations.entries.length === 0 ||
        new Set(operations.entries.map((entry) => entry.entryId)).size !== operations.entries.length) {
      throw new InvalidMemoryOperationError("Question has invalid registered entries");
    }
    for (const selected of operations.entries) {
      const entry = prepared.decision.operationOutcomes?.find((entry) => entry.entryId === selected.entryId);
      const frozen = prepared.decision.pendingClarifications?.find((pending) => pending.entryId === selected.entryId)?.target ?? entry?.clarificationTarget;
      if (entry === undefined || entry.purpose !== "request" || !["unknown", "needs_clarification"].includes(entry.status) ||
          JSON.stringify(frozen) !== JSON.stringify(selected.target)) throw new InvalidMemoryOperationError("Question differs from its registered pending request");
      assertRegisteredQuestionTarget(view, context, original.userObservation.content, entry, selected.target);
    }
  }

  private assertClarificationIndex(prepared: PreparedTurn, document: MemoryDocument, spaceId: string): void {
    const session = getOrCreateSession(document, prepared.context.sessionId);
    const turn = findTurnRecord(session, prepared.userObservationId, spaceId);
    if (turn?.status !== "prepared" || turn.recovery === undefined) throw new InvalidMemoryOperationError("Question requires a live prepared turn");
    const durable = decodeRecovery<FinishRecovery>(turn.recovery).decision;
    if (JSON.stringify([durable.operationOutcomes, durable.pendingClarifications]) !==
        JSON.stringify([prepared.decision.operationOutcomes, prepared.decision.pendingClarifications])) {
      throw new InvalidMemoryOperationError("Question index differs from its durable preparation");
    }
  }

  private clarificationPreparation(prepared: PreparedTurn, document: MemoryDocument) {
    this.assertExecution(prepared);
    const original = this.executions.get(prepared.context.sessionId)!.input;
    const saved = preparationRecord(document, original);
    const space = getNarrativeSpace(document, prepared.context.narrativeSpaceId);
    const session = document.sessions.find((entry) => entry.sessionId === prepared.context.sessionId)!;
    const turn = findTurnRecord(session, prepared.userObservationId, saved.spaceId);
    if (space.id !== saved.spaceId || space.status !== "active" || turn?.status !== "prepared" ||
        turn.memoryRead !== undefined && (turn.memoryRead.spaceId !== space.id || turn.memoryRead.protocolId !== space.protocolId ||
          turn.memoryRead.protocolVersion !== space.protocolVersion) ||
        turn.taskId !== prepared.taskId || turn.taskId !== prepared.context.taskId || turn.purpose !== prepared.purpose ||
        prepared.userObservationId !== original.userObservation.id || saved.clarification?.answerId !== undefined ||
        (["entityId", "application", "sessionId", "turnId", "actorId", "actorKind", "parentSessionId", "recipientId",
          "narrativeProtocolId", "narrativeProtocolVersion", "timezone"] as const)
          .some((key) => prepared.context[key] !== original.context[key])) {
      throw new InvalidMemoryOperationError("Question requires its current unconsumed preparation and Task context");
    }
    if (saved.routingEffects !== undefined) {
      applyRoutingEffects(this.engine, this.engine.cloneDocument(document), decodeRecovery<PendingRoutingEffects>(saved.routingEffects));
    }
    return saved;
  }

  private savedTurnResult(prepared: PreparedTurn, document: MemoryDocument): TurnResult {
    const session = document.sessions.find((entry) => entry.sessionId === prepared.context.sessionId);
    const lifecycle = readTurnLifecycle(session && findTurnRecord(session, prepared.userObservationId, prepared.context.narrativeSpaceId));
    const saved = document.sessions.find((session) => session.sessionId === prepared.context.sessionId)?.preparations?.find((entry) =>
      entry.userMessageId === prepared.userObservationId && entry.turnId === prepared.context.turnId &&
      entry.spaceId === resolveNarrativeSpaceId(document, prepared.context.narrativeSpaceId))?.operationResult;
    const history = document.sessions.find((session) => session.sessionId === prepared.context.sessionId)?.preparations?.find((entry) =>
      entry.userMessageId === prepared.userObservationId && entry.turnId === prepared.context.turnId &&
      entry.spaceId === resolveNarrativeSpaceId(document, prepared.context.narrativeSpaceId))?.effectHistory;
    return { ...this.turnResult(prepared, []), ...(lifecycle === undefined ? {} : { lifecycle }),
      ...(history === undefined ? {} : { effectHistory: structuredClone(history) }),
      ...(saved === undefined ? {} : { operationResult: (() => { const receipt = decodeRecovery<MemoryOperationResult>(saved);
        return receipt.outcomeVersion === 1 && receipt.outcomes !== undefined
          ? { ...receipt, status: indexedOperationStatus(receipt.outcomes), fulfillment: requestFulfillment(receipt.outcomes) }
          : { ...receipt, fulfillment: "unknown" as const }; })() }) };
  }

  async operationNotification(prepared: PreparedTurn, status?: "delivered" | "failed"): Promise<boolean> {
    if (status === undefined) {
      // Lookup is a projection read.  `open` is a lifecycle API that may
      // provision a space and move session focus; notification lookup has no
      // authority to do either.
      return this.savedPreparation(prepared, await this.engine.openSnapshot(prepared.context)).notification?.status === "delivered";
    }
    await this.engine.update(prepared.context.entityId, (document) => {
      const recovery = this.savedPreparation(prepared, document);
      if (recovery.notification?.status !== "delivered") recovery.notification = { status, timestamp: this.now() };
    });
    return status === "delivered";
  }

  private scheduleConsolidation(
    context: TurnContext,
    frozen: SegmentRecord,
    closeStatus: "suspended" | "completed" | "compressed",
  ): void {
    const key = JSON.stringify([context.entityId, context.narrativeSpaceId ?? "plain", frozen.id]);
    if (this.pendingConsolidations.has(key)) return;
    const pending = (async () => {
      let result: ConsolidationResult | undefined;
      try { result = await this.consolidateSegment(context, frozen, closeStatus); }
      catch {
        // A write can have succeeded before its acknowledgement failed. Read back,
        // never relabel a persisted success or implicitly replay the model call.
        try {
          const saved = await this.engine.open(context);
          result = getNarrativeState(saved, context.narrativeSpaceId).segments.find((s) => s.id === frozen.id)?.consolidation;
        } catch { /* The host must still hear that persistence is unverified. */ }
        result ??= { status: "unknown", phase: "storage", reason: "storage_unverified", timestamp: this.now() };
        await this.appendAuditRecords(context.entityId, [this.consolidationResultAudit(context, frozen, result)]);
      }
      if (result !== undefined) {
        try { await this.onConsolidation?.({ ...context, taskId: frozen.taskId, sessionId: frozen.sessionId }, frozen.id, result); }
        catch (error) { await this.appendAuditRecords(context.entityId, [this.consolidationAudit(context, frozen, "notification", "notification_failed", error)]); }
      }
    })().finally(() => this.pendingConsolidations.delete(key));
    this.pendingConsolidations.set(key, pending);
  }

  private async consolidateSegment(
    context: TurnContext,
    frozen: SegmentRecord,
    closeStatus: "suspended" | "completed" | "compressed",
  ): Promise<ConsolidationResult | undefined> {
    const attemptId = `consolidation_${randomUUID()}`;
    let startResult: ConsolidationResult | undefined;
    const snapshot = await this.engine.update(context.entityId, (document) => {
      const current = document.narrativeSpaces.find((space) => space.id ===
        (context.narrativeSpaceId ?? document.defaultNarrativeSpaceId))?.state.segments.find(
        (segment) => segment.id === frozen.id,
      );
      // Replaying routing must not re-run an already attempted closed chapter.
      // Interrupted consolidation requires its own recovery, never an implicit model retry.
      const reason = current === undefined ? "segment_missing" :
        current.status !== "frozen" ? "segment_not_frozen" :
        !sameStoredValue(current, frozen) ? "segment_changed" :
        closedSegmentSourceViolation(document, context, current, this.now());
      if (reason !== undefined) {
        // An already settled chapter is not a new failed attempt.
        if (current?.consolidation === undefined) startResult = this.settleConsolidation(document, context, frozen,
          { status: "discarded", phase: "start", reason, timestamp: this.now() }, false);
        return undefined;
      }
      if (current === undefined) return undefined;
      const consolidating = { ...current, status: "consolidating" as const, consolidationAttempt: {
        attemptId,
        owner: {
          entityId: context.entityId,
          spaceId: context.narrativeSpaceId ?? document.defaultNarrativeSpaceId,
          sessionId: context.sessionId,
          turnId: context.turnId,
        },
        closeStatus,
        status: "processing" as const,
        startedAt: this.now(),
        updatedAt: this.now(),
      }, updatedAt: this.now() };
      this.engine.applyPatches(document, [{
        op: "upsert_segment",
        spaceId: context.narrativeSpaceId,
        segment: consolidating,
      }]);
      return this.engine.cloneDocument(document);
    });
    if (snapshot === undefined) return startResult;
    const segment = getNarrativeState(snapshot, context.narrativeSpaceId).segments.find(
      (candidate) => candidate.id === frozen.id,
    );
    if (segment === undefined) return;
    let phase = "empty_sources";
    let publicationRejected = false;
    try {
      const observations = observationsForSegment(snapshot, segment, context);
      if (observations.length === 0) {
        return await this.engine.update(context.entityId, (document) => {
          const invalid = this.consolidationInvalidation(document, snapshot, context, segment, "empty_sources");
          if (invalid !== undefined) return invalid;
          const narrative = getNarrativeState(document, context.narrativeSpaceId);
          const task = narrative.tasks.find((candidate) => candidate.id === segment.taskId);
          const published = narrative.checkpoints.find((checkpoint) => checkpoint.id === task?.publishedCheckpointId);
          const baseline = getNarrativeState(snapshot, context.narrativeSpaceId);
          if (published?.segmentId === segment.id &&
            (task?.publishedCheckpointId !== baseline.tasks.find((candidate) => candidate.id === segment.taskId)?.publishedCheckpointId ||
              !sameStoredValue(published, baseline.checkpoints.find((candidate) => candidate.id === published.id)))) {
            return this.settleConsolidation(document, context, segment,
              { status: "discarded", phase: "empty_sources", reason: "checkpoint_changed", timestamp: this.now() }, false);
          }
          this.engine.applyPatches(document, [{
            op: "upsert_segment",
            spaceId: context.narrativeSpaceId,
            segment: { ...segment, status: "consolidated", checkpointId: undefined, updatedAt: this.now() },
          }]);
          if (task !== undefined && published?.segmentId === segment.id) {
            this.engine.applyPatches(document, [{
              op: "unpublish_checkpoint",
              spaceId: context.narrativeSpaceId,
              taskId: task.id,
              checkpointId: published.id,
            }]);
          }
          return this.settleConsolidation(document, context, segment,
            { status: "committed", phase: "empty_sources", reason: "no_sources", timestamp: this.now(), publication: "none" }, true);
        });
      }
      phase = "cognition";
      const cognition = await this.protocol.understand({
        kind: "closed_segment",
        document: this.engine.cloneDocument(snapshot),
        context: { ...context, sessionId: segment.sessionId, taskId: segment.taskId, now: this.now() },
        segment: structuredClone(segment),
        observations,
        closeStatus,
      });
      if (cognition.kind !== "closed_segment") throw new Error("Protocol returned the wrong cognition result");
      const auditRecords = auditFromDiagnostics(
        { ...context, taskId: segment.taskId },
        cognition.result.diagnostics,
        this.now(),
        { taskId: segment.taskId, segmentId: segment.id, epochId: segment.epochId },
      );
      if (
        cognition.result.diagnostics?.status === "failed" ||
        cognition.result.diagnostics?.status === "skipped"
      ) {
        const result = await this.engine.update(context.entityId, (document) => {
          const invalid = this.consolidationInvalidation(document, snapshot, context, segment, "failure_cleanup");
          if (invalid !== undefined) return invalid;
          this.engine.applyPatches(document, [{
            op: "upsert_segment",
            spaceId: context.narrativeSpaceId,
            segment: { ...segment, status: "failed", updatedAt: this.now() },
          }]);
          return this.settleConsolidation(document, context, segment,
            { status: "failed", phase: "cognition", reason: "model_failed", timestamp: this.now() }, true);
        });
        await this.appendAuditRecords(context.entityId, auditRecords);
        this.recordCognitionUsage(context, cognition.result.diagnostics);
        return result;
      }
      phase = "publication";
      const ownershipViolation = closedSegmentPatchViolation(
        cognition.result.patches as readonly MemoryPatch[],
        segment,
      );
      if (ownershipViolation !== undefined) {
        publicationRejected = true;
        throw new Error(`closed_segment ownership violation: ${ownershipViolation}`);
      }
      const result = await this.engine.update(context.entityId, (document) => {
        const invalid = this.consolidationInvalidation(document, snapshot, context, segment, "publication");
        if (invalid !== undefined) return invalid;
        const violation = closedSegmentTargetViolation(document, snapshot, context, segment, cognition.result.patches);
        if (violation !== undefined) { publicationRejected = true; throw new Error(`closed_segment ownership violation: ${violation}`); }
        const boundPatches = bindNarrativePatches(cognition.result.patches, getNarrativeSpace(snapshot, context.narrativeSpaceId).id)
          .map((patch): MemoryPatch => patch.op === "upsert_segment" && patch.segment.id === segment.id
            ? { ...patch, segment: { ...patch.segment, consolidationAttempt: segment.consolidationAttempt } }
            : patch);
        this.engine.applyPatches(document, boundPatches);
        // Settle against the same reconciled state that will actually be stored.
        this.engine.reconcileDerived(document);
        const state = getNarrativeState(document, context.narrativeSpaceId);
        const saved = state.segments.find((entry) => entry.id === segment.id);
        if (saved?.status !== "consolidated") { publicationRejected = true; throw new Error("closed_segment result missing terminal segment"); }
        const checkpoint = state.checkpoints.find((entry) => entry.id === saved.checkpointId);
        if (saved.checkpointId !== undefined && checkpoint === undefined) { publicationRejected = true; throw new Error("closed_segment result missing checkpoint"); }
        if (checkpoint?.status === "stale") { publicationRejected = true; throw new Error("closed_segment result checkpoint unavailable"); }
        const published = state.tasks.find((entry) => entry.id === segment.taskId)?.publishedCheckpointId;
        return this.settleConsolidation(document, context, segment, {
          status: "committed", phase: "publication", reason: checkpoint === undefined ? "no_checkpoint" : "saved",
          timestamp: this.now(), ...(checkpoint === undefined ? {} : { checkpointId: checkpoint.id }),
          publication: checkpoint === undefined ? "none" : published === checkpoint.id ? "current" : "not_current",
        }, true);
      });
      await this.appendAuditRecords(context.entityId, auditRecords);
      this.recordCognitionUsage(context, cognition.result.diagnostics);
      return result;
    } catch (error: unknown) {
      // Recheck a potentially ambiguous publication before attempting cleanup.
      if (phase === "publication") {
        const saved = await this.engine.open(context);
        const current = getNarrativeState(saved, context.narrativeSpaceId).segments.find((entry) => entry.id === segment.id);
        const committed = current?.consolidation;
        // A terminal result is proof only for the attempt that produced it.
        // Another valid owner may have settled the Segment while this write's
        // acknowledgement was lost; accepting that result would report this
        // attempt as committed and skip the normal stale-owner audit path.
        if (committed?.status === "committed" &&
          committed.attemptId === segment.consolidationAttempt?.attemptId &&
          current?.consolidationAttempt?.attemptId === segment.consolidationAttempt?.attemptId) return committed;
        if (!publicationRejected) return await this.engine.update(context.entityId, (document) => {
          const invalid = this.consolidationInvalidation(document, snapshot, context, segment, "failure_cleanup");
          if (invalid !== undefined) return invalid;
          return this.settleConsolidation(document, context, segment,
            { status: "unknown", phase: "storage", reason: "storage_unverified", timestamp: this.now() }, true);
        });
      }
      return await this.engine.update(context.entityId, (document) => {
        const invalid = this.consolidationInvalidation(document, snapshot, context, segment, "failure_cleanup");
        if (invalid !== undefined) return invalid;
        this.engine.applyPatches(document, [{ op: "upsert_segment", spaceId: context.narrativeSpaceId,
          segment: { ...segment, status: "failed", updatedAt: this.now() } },
          { op: "append_audit", record: this.consolidationAudit(context, segment, phase, "consolidation_failed", error) }]);
        return this.settleConsolidation(document, context, segment,
          { status: "failed", phase, reason: error instanceof Error ? error.message : "consolidation_failed", timestamp: this.now() }, true);
      });
    }
  }

  private consolidationInvalidation(document: MemoryDocument, snapshot: MemoryDocument, context: TurnContext,
    segment: SegmentRecord, phase: string): ConsolidationResult | undefined {
    const reason = closedSegmentLiveViolation(document, snapshot, context, segment, this.now());
    if (reason === undefined) return undefined;
    return this.settleConsolidation(document, context, segment,
      { status: "discarded", phase, reason, timestamp: this.now() }, false);
  }

  private settleConsolidation(document: MemoryDocument, context: TurnContext, segment: SegmentRecord,
    result: ConsolidationResult, ownsSegment: boolean): ConsolidationResult {
    const current = getNarrativeState(document, context.narrativeSpaceId).segments.find((entry) => entry.id === segment.id);
    const attemptId = current?.consolidationAttempt?.attemptId ?? segment.consolidationAttempt?.attemptId;
    const settled = result.attemptId === undefined && attemptId !== undefined ? { ...result, attemptId } : result;
    if (ownsSegment && current !== undefined) {
      current.consolidation = settled;
      if (current.consolidationAttempt !== undefined && current.consolidationAttempt.attemptId === attemptId) {
        current.consolidationAttempt = { ...current.consolidationAttempt,
          status: settled.status, updatedAt: settled.timestamp, reason: settled.reason };
      }
      if (current.status === "consolidating" && settled.status === "failed") current.status = "failed";
    }
    this.engine.applyPatches(document, [{ op: "append_audit", record: this.consolidationResultAudit(context, segment, settled) }]);
    return settled;
  }

  private consolidationResultAudit(context: TurnContext, segment: SegmentRecord, result: ConsolidationResult): RuntimeAuditRecord {
    return { ...this.consolidationAudit(context, segment, result.phase, result.reason),
      kind: "consolidation",
      id: auditId(segment.sessionId, segment.endTurnId ?? context.turnId, "closed_segment_result", segment.id),
      status: result.status === "committed" ? "ok" : result.status === "discarded" ? "skipped" : "failed",
      metadata: { phase: result.phase, reasonCode: result.reason,
        ...(result.status === "failed" ? { message: result.reason } : {}), consolidationResult: result } };
  }

  async consolidationNotification(context: TurnContext, segmentId: string, expected: ConsolidationResult, status: "delivered" | "failed"): Promise<void> {
    await this.engine.update(context.entityId, (document) => {
      const audit = [...(document.audits ?? [])].reverse().find((entry) => entry.kind === "consolidation" &&
        entry.segmentId === segmentId && (entry.narrativeSpaceId ?? document.defaultNarrativeSpaceId) ===
          (context.narrativeSpaceId ?? document.defaultNarrativeSpaceId));
      // A lost claim leaves its settlement in audit only. Acknowledging that
      // notification must not touch the segment now owned by another attempt.
      const results = [getNarrativeState(document, context.narrativeSpaceId).segments.find((entry) => entry.id === segmentId)?.consolidation,
        audit?.metadata?.consolidationResult as ConsolidationResult | undefined];
      for (const result of results) {
        if (result !== undefined && result.status === expected.status && result.timestamp === expected.timestamp &&
          result.reason === expected.reason && result.notification?.status !== "delivered") result.notification = { status, timestamp: this.now() };
      }
    });
  }

  /**
   * Reconciles a background consolidation which stopped before its durable
   * result was known. Reclaim requires the exact attempt owner and returns the
   * Segment to frozen so a new attempt can be scheduled; terminate records a
   * terminal failure and never invokes the protocol again.
   */
  async recoverConsolidation(
    context: TurnContext,
    segmentId: string,
    expectedAttemptId: string,
    action: { action: "reclaim" | "terminate"; reason: string },
  ): Promise<"reclaimed" | "terminated"> {
    const outcome = await this.engine.update(context.entityId, (document) => {
      const state = getNarrativeState(document, context.narrativeSpaceId);
      const segment = state.segments.find((entry) => entry.id === segmentId);
      if (segment === undefined) throw new InvalidMemoryOperationError(`Segment '${segmentId}' was not found`);
      const attempt = segment.consolidationAttempt;
      if (attempt === undefined || attempt.attemptId !== expectedAttemptId ||
          attempt.owner.entityId !== context.entityId ||
          attempt.owner.spaceId !== (context.narrativeSpaceId ?? document.defaultNarrativeSpaceId) ||
          attempt.owner.sessionId !== context.sessionId ||
          attempt.owner.turnId !== context.turnId) {
        throw new InvalidMemoryOperationError("Consolidation recovery does not own the current attempt");
      }
      if (segment.status !== "consolidating" || !["processing", "unknown"].includes(attempt.status)) {
        throw new InvalidMemoryOperationError("Consolidation attempt is not recoverable");
      }
      if (action.action === "reclaim") {
        segment.status = "frozen";
        delete segment.consolidation;
        segment.consolidationAttempt = { ...attempt, status: "reclaimed", updatedAt: this.now(), reason: action.reason };
        segment.updatedAt = this.now();
        this.engine.applyPatches(document, [{ op: "append_audit", record: this.consolidationAudit(
          context, segment, "recovery", "reclaimed", undefined,
        ) }]);
        return { outcome: "reclaimed" as const, segment: structuredClone(segment) };
      }
      const result: ConsolidationResult = {
        status: "failed", phase: "recovery", reason: action.reason, timestamp: this.now(), attemptId: expectedAttemptId,
      };
      segment.status = "failed";
      segment.consolidation = result;
      segment.consolidationAttempt = { ...attempt, status: "terminated", updatedAt: result.timestamp, reason: action.reason };
      segment.updatedAt = result.timestamp;
      this.engine.applyPatches(document, [{ op: "append_audit", record: this.consolidationResultAudit(context, segment, result) }]);
      return { outcome: "terminated" as const, segment: structuredClone(segment) };
    });
    if (outcome.outcome === "reclaimed") {
      this.scheduleConsolidation({ ...context, taskId: outcome.segment.taskId, now: this.now() }, outcome.segment,
        outcome.segment.consolidationAttempt?.closeStatus ?? "suspended");
    }
    return outcome.outcome;
  }

  private consolidationAudit(context: TurnContext, segment: SegmentRecord, phase: string, reason: string,
    error?: unknown): RuntimeAuditRecord {
    return { id: auditId(context.sessionId, context.turnId, "closed_segment_boundary", `${segment.id}:${phase}:${reason}`),
      kind: "error", status: error === undefined ? "skipped" : "failed", sessionId: context.sessionId,
      turnId: context.turnId, taskId: segment.taskId, segmentId: segment.id, epochId: segment.epochId,
      narrativeSpaceId: context.narrativeSpaceId, purpose: "segment_understanding", timestamp: this.now(),
      ...(error instanceof Error ? { errorType: error.name } : {}),
      metadata: { phase, reasonCode: reason, ...(error === undefined ? {} : { message: error instanceof Error ? error.message : String(error) }) } };
  }

  private async appendAuditRecords(
    entityId: string,
    records: readonly RuntimeAuditRecord[],
  ): Promise<void> {
    if (records.length === 0) return;
    try {
      await this.engine.update(entityId, (document) => {
        this.engine.applyPatches(document, records.map((record) => ({
          op: "append_audit" as const,
          record,
        })));
      });
    } catch {
      // Auditing is observational and must not make functional state unavailable.
    }
  }

  private turnResult(prepared: PreparedTurn, committedUnitIds: string[]): TurnResult {
    return {
      ...(prepared.decision.memoryOperationResult === undefined ? {} : { operationResult: prepared.decision.memoryOperationResult }),
      turnId: prepared.context.turnId,
      committedUnitIds,
      usage: {
        signal: prepared.decision.diagnostics,
        stablePrefixHash: this.composer.hashStablePrefix(prepared.frames),
        promptTokens: this.composer.estimatePromptTokens(prepared.frames),
      },
    };
  }

  private recordSignalUsage(prepared: PreparedTurn): void {
    this.recordCognitionUsage(prepared.context, prepared.decision.diagnostics);
    this.tokenTracker?.recordPrompt({
      sessionId: prepared.context.sessionId,
      turnId: prepared.context.turnId,
      ...(prepared.context.actorId === undefined ? {} : { actorId: prepared.context.actorId }),
      ...(prepared.context.actorKind === undefined ? {} : { actorKind: prepared.context.actorKind }),
      estimatedTokens: this.composer.estimatePromptTokens(prepared.frames),
      stablePrefixHash: this.composer.hashStablePrefix(prepared.frames),
    });
  }

  private recordCognitionUsage(context: TurnContext, diagnostics: ProtocolDiagnostics | undefined): void {
    if (diagnostics === undefined) return;
    if (
      diagnostics.usage !== undefined &&
      diagnostics.model !== undefined &&
      diagnostics.durationMs !== undefined &&
      diagnostics.purpose !== undefined
    ) {
      this.tokenTracker?.recordLlm({
        sessionId: context.sessionId,
        turnId: context.turnId,
        ...(context.actorId === undefined ? {} : { actorId: context.actorId }),
        ...(context.actorKind === undefined ? {} : { actorKind: context.actorKind }),
        purpose: diagnostics.purpose,
        model: diagnostics.model,
        usage: diagnostics.usage,
        durationMs: diagnostics.durationMs,
      });
    }
    diagnostics.children?.forEach((child) => this.recordCognitionUsage(context, child));
  }
}

function closedSegmentPatchViolation(
  patches: readonly MemoryPatch[],
  segment: SegmentRecord,
): string | undefined {
  const terminal = patches.filter((patch) => patch.op === "upsert_segment");
  if (terminal.length !== 1) return "result must contain one terminal Segment state";
  if (terminal[0]?.op === "upsert_segment" && terminal[0].segment.status === "failed" && patches.length !== 1) {
    return "failed Segment result cannot contain archival effects";
  }
  const sourceIds = new Set(segment.sourceIds);
  const checkpointIds = new Set(patches.flatMap((patch) =>
    patch.op === "upsert_checkpoint" &&
      patch.checkpoint.taskId === segment.taskId &&
      patch.checkpoint.segmentId === segment.id
      ? [patch.checkpoint.id]
      : []
  ));
  for (const patch of patches) {
    if (patch.op === "add_unit") {
      if (patch.unit.level === "raw" || patch.unit.taskId !== segment.taskId) {
        return `${patch.op} escaped the sealed task or attempted to create Raw`;
      }
      if (patch.unit.sourceIds.some((sourceId) => !sourceIds.has(sourceId))) {
        return `${patch.op} cited evidence outside the sealed source range`;
      }
      continue;
    }
    if (patch.op === "upsert_event") {
      if (patch.event.taskId !== segment.taskId || patch.event.segmentId !== segment.id) {
        return `${patch.op} targeted another Task or Segment`;
      }
      if (patch.event.sourceIds.some((sourceId) => !sourceIds.has(sourceId))) {
        return `${patch.op} cited evidence outside the sealed source range`;
      }
      continue;
    }
    if (patch.op === "upsert_checkpoint") {
      if (patch.checkpoint.taskId !== segment.taskId || patch.checkpoint.segmentId !== segment.id) {
        return `${patch.op} targeted another Task or Segment`;
      }
      if (
        patch.checkpoint.sourceIds.length !== segment.sourceIds.length ||
        patch.checkpoint.sourceIds.some((sourceId) => !sourceIds.has(sourceId))
      ) {
        return `${patch.op} changed the sealed source range`;
      }
      continue;
    }
    if (patch.op === "publish_checkpoint") {
      if (patch.taskId !== segment.taskId || !checkpointIds.has(patch.checkpointId)) {
        return `${patch.op} did not reference this result's Task-local Checkpoint`;
      }
      continue;
    }
    if (patch.op === "upsert_segment") {
      const candidate = patch.segment;
      if (
        candidate.id !== segment.id ||
        candidate.taskId !== segment.taskId ||
        candidate.sessionId !== segment.sessionId ||
        candidate.branchRole !== segment.branchRole ||
        candidate.epochId !== segment.epochId ||
        candidate.startTurnId !== segment.startTurnId ||
        candidate.endTurnId !== segment.endTurnId ||
        candidate.returnToTaskId !== segment.returnToTaskId ||
        candidate.createdAt !== segment.createdAt ||
        candidate.frozenAt !== segment.frozenAt ||
        candidate.sourceIds.length !== segment.sourceIds.length ||
        candidate.sourceIds.some((sourceId) => !sourceIds.has(sourceId)) ||
        (candidate.status !== "consolidated" && candidate.status !== "failed")
      ) {
        return `${patch.op} changed immutable Segment state`;
      }
      continue;
    }
    return `forbidden patch '${patch.op}'`;
  }
  return undefined;
}

function createStructuralTask(input: TurnInput, now: number): TaskState {
  const title = input.userObservation.content.trim().slice(0, 120) || "Current conversation";
  const id = structuralTaskId(input.context.sessionId, input.userObservation.id);
  return {
    id,
    epochId: initialTaskEpochId(id),
    application: input.context.application,
    title,
    status: "active",
    narrativeRole: "mainline",
    goal: title,
    constraints: [],
    decisions: [],
    summary: title,
    visibility: input.context.actorKind === "subagent" ? "session" : "application",
    ownerSessionId: input.context.sessionId,
    ...(input.context.actorId === undefined ? {} : { actorId: input.context.actorId }),
    ...(input.context.actorKind === undefined ? {} : { actorKind: input.context.actorKind }),
    sourceIds: [input.userObservation.id],
    updatedAt: now,
  };
}

function createSegment(task: TaskState, context: TurnContext, now: number): SegmentRecord {
  return {
    id: `segment_${hashContent(`${task.id}\0${context.sessionId}\0${context.turnId}`).slice(0, 24)}`,
    taskId: task.id,
    sessionId: context.sessionId,
    branchRole: task.narrativeRole,
    status: "active",
    epochId: task.epochId,
    startTurnId: context.turnId,
    sourceIds: [],
    ...(task.returnToTaskId === undefined ? {} : { returnToTaskId: task.returnToTaskId }),
    createdAt: now,
    updatedAt: now,
  };
}

function freezeSegment(segment: SegmentRecord, endTurnId: string, now: number): SegmentRecord {
  return {
    ...segment,
    status: "frozen",
    endTurnId,
    frozenAt: now,
    updatedAt: now,
  };
}

function observationsForSegment(
  document: MemoryDocument,
  segment: SegmentRecord,
  context: TurnContext,
): Observation[] {
  const units = segment.sourceIds.flatMap((sourceId) => {
    const unit = document.units.find((candidate) => candidate.id === sourceId && candidate.status === "active");
    return unit === undefined ? [] : [unit];
  });
  const groups = new Map<string, typeof units>();
  for (const unit of units) {
    const observationId = unit.sourceIds[0] ?? unit.id;
    const group = groups.get(observationId) ?? [];
    group.push(unit);
    groups.set(observationId, group);
  }
  return [...groups.entries()].map(([id, group]) => {
    const ordered = [...group].sort((left, right) =>
      Number(left.metadata?.chunkIndex ?? 0) - Number(right.metadata?.chunkIndex ?? 0)
    );
    const first = ordered[0];
    if (first === undefined) throw new Error(`Segment source '${id}' is empty`);
    const role = first.metadata?.observationRole;
    const kind = first.metadata?.observationKind;
    return {
      id,
      role: role === "assistant" || role === "tool" || role === "system" ? role : "user",
      kind: kind === "tool_result" || kind === "tool_error" || kind === "feedback" ? kind : "message",
      content: ordered.map((unit) => unit.content).join(""),
      timestamp: first.createdAt,
      context: {
        ...context,
        sessionId: first.sessionId ?? segment.sessionId,
        turnId: first.turnId ?? segment.startTurnId,
        taskId: segment.taskId,
        now: first.createdAt,
      },
      metadata: first.metadata,
    };
  });
}

function isRoutingPatch(patch: MemoryPatch): boolean {
  return patch.op === "set_focus" ||
    (patch.op === "upsert_task" && patch.routing !== false);
}

/**
 * Routing advances the narrative state version before immediate comparison
 * effects are committed. Refresh only the live NarrativeRef envelope; Raw
 * refs and object identity remain unchanged.
 */
function rebaseNarrativePatches(
  document: MemoryDocument,
  patches: readonly MemoryPatch[],
  spaceId: string,
): MemoryPatch[] {
  const stateVersion = getNarrativeState(document, spaceId).version;
  const rebaseRef = (ref: import("../core/types.js").NarrativeRef) => {
    if (ref.kind === "raw") return ref;
    try {
      return createSpaceNarrativeRef(document, spaceId, ref.kind, ref.id);
    } catch {
      return ref;
    }
  };
  const rebaseRefs = (refs: readonly import("../core/types.js").NarrativeRef[]) =>
    refs.map(rebaseRef);
  const space = getNarrativeSpace(document, spaceId);
  return patches.map((patch) => {
    if (patch.op === "upsert_assessment") {
      if (space.state.assessments.some((assessment) => assessment.id === patch.assessment.id)) {
        return patch;
      }
      return {
        ...patch,
        assessment: {
          ...patch.assessment,
          comparedStateVersion: stateVersion,
          currentRefs: rebaseRefs(patch.assessment.currentRefs),
          relatedRefs: rebaseRefs(patch.assessment.relatedRefs),
          ...(patch.assessment.evidenceRefs === undefined
            ? {}
            : { evidenceRefs: rebaseRefs(patch.assessment.evidenceRefs) }),
          witnesses: patch.assessment.witnesses.map((witness) => ({
            ...witness,
            leftRefs: rebaseRefs(witness.leftRefs),
            rightRefs: rebaseRefs(witness.rightRefs),
          })),
        },
      };
    }
    if (patch.op === "upsert_probe") {
      if (space.state.probes.some((probe) => probe.id === patch.probe.id)) {
        return patch;
      }
      return {
        ...patch,
        probe: { ...patch.probe, candidateRefs: rebaseRefs(patch.probe.candidateRefs) },
      };
    }
    if (patch.op === "upsert_choice") {
      if (space.state.choices.some((choice) => choice.id === patch.choice.id)) {
        return patch;
      }
      return {
        ...patch,
        choice: {
          ...patch.choice,
          selectedRefs: rebaseRefs(patch.choice.selectedRefs),
          rejectedRefs: rebaseRefs(patch.choice.rejectedRefs),
        },
      };
    }
    return patch;
  });
}

/**
 * A second process can prepare an answer from the same pending Probe after a
 * first process has already committed it. Reconcile only the resolution
 * patches against the live state; all other patches from the current turn
 * retain their normal validation and execution path.
 */
function filterStaleProbeResolutionPatches(
  document: MemoryDocument,
  patches: readonly MemoryPatch[],
  spaceId: string,
): MemoryPatch[] {
  const space = getNarrativeSpace(document, spaceId);
  return patches.filter((patch) => {
    if (patch.op === "upsert_choice" && patch.choice.probeId !== undefined) {
      const existingChoice = space.state.choices.find((choice) => choice.id === patch.choice.id);
      // The first committed Choice owns this turn/source identity. Do not
      // let a later model retry rewrite its wording or references.
      if (existingChoice !== undefined) return false;
      const probe = space.state.probes.find((candidate) => candidate.id === patch.choice.probeId);
      return probe === undefined || probe.status === "pending";
    }
    if (patch.op === "upsert_probe") {
      const existingProbe = space.state.probes.find((probe) => probe.id === patch.probe.id);
      if (existingProbe !== undefined &&
          existingProbe.status !== "pending" &&
          patch.probe.status === "pending") {
        return false;
      }
      if (existingProbe !== undefined &&
          existingProbe.status !== "pending" &&
          existingProbe.resolutionChoiceId !== patch.probe.resolutionChoiceId) {
        return false;
      }
    }
    if (patch.op === "upsert_assessment") {
      const existingAssessment = space.state.assessments.find(
        (assessment) => assessment.id === patch.assessment.id,
      );
      if (existingAssessment !== undefined &&
          existingAssessment.status !== "active" &&
          patch.assessment.status === "active") {
        return false;
      }
      if (existingAssessment !== undefined &&
          existingAssessment.status !== "active" &&
          existingAssessment.resolutionChoiceId !== patch.assessment.resolutionChoiceId) {
        return false;
      }
    }
    return true;
  });
}

function turnRecord(
  prepared: PreparedTurn,
  status: TurnRecord["status"],
  createdAt = prepared.preparedAt,
  finishedAt?: number,
): TurnRecord {
  return {
    turnId: prepared.context.turnId,
    userMessageId: prepared.userObservationId,
    purpose: prepared.purpose,
    narrativeSpaceId: prepared.context.narrativeSpaceId,
    ...(prepared.taskId === undefined ? {} : { taskId: prepared.taskId }),
    ...(prepared.segmentId === undefined ? {} : { segmentId: prepared.segmentId }),
    ...(prepared.purpose === "task" ? { epochId: prepared.epochId } : {}),
    ...(prepared.epochFrameKey === undefined ? {} : { epochFrameKey: prepared.epochFrameKey }),
    sourceIds: [...prepared.sourceIds],
    frameSnapshot: prepared.frameSnapshot.map(clonePromptFrame),
    ...(prepared.memoryRead === undefined
      ? {}
      : { memoryRead: cloneMemoryReadState(prepared.memoryRead) }),
    visibilitySnapshot: {
      contextTaskIds: [...prepared.visibility.contextTaskIds],
      historyTaskIds: [...prepared.visibility.historyTaskIds],
      visibleTaskIds: [...prepared.visibility.visibleTaskIds],
    },
    status,
    lifecycle: status === "prepared"
      ? { outcome: "unknown", cause: "unknown", observedAt: createdAt, commitStatus: "prepared" }
      : status === "finished"
      ? { outcome: "completed", cause: "unknown", observedAt: finishedAt ?? createdAt, commitStatus: "committed" } as TurnLifecycle
      : terminatedLifecycle(undefined, finishedAt ?? createdAt),
    createdAt,
    ...(finishedAt === undefined ? {} : { finishedAt }),
    ...(status === "prepared" ? { recovery: finishRecovery(prepared) } : {}),
  };
}

function restoredPrepared(input: TurnInput, turn: TurnRecord): PreparedTurn {
  if (turn.recovery === undefined) {
    throw new InvalidMemoryOperationError("Legacy prepared turn has no durable pending effects; refusing an incomplete recovery");
  }
  const recovery = decodeRecovery<FinishRecovery>(turn.recovery);
  const { linkedTaskReads: _storedReads, disclosedEvidenceIds: _evidenceIds, ...decision } = recovery.decision;
  const purpose = turn.purpose ?? "task";
  if (purpose === "memory_review" || purpose === "candidate_decision" || purpose === "memory_formation") {
    const visibility = turn.visibilitySnapshot ?? {
      contextTaskIds: [],
      historyTaskIds: [],
      visibleTaskIds: [],
    };
    return {
      id: preparedId(input.context.sessionId, input.userObservation.id),
      purpose,
      context: purpose === "memory_formation" && turn.taskId !== undefined
        ? { ...input.context, taskId: turn.taskId } : omitTaskContext(input.context),
      ...(purpose === "memory_formation" && turn.taskId !== undefined ? { taskId: turn.taskId } : {}),
      userObservationId: input.userObservation.id,
      epochId: `review_${hashContent(`${input.context.sessionId}\0restored`).slice(0, 24)}`,
      sourceIds: [...turn.sourceIds],
      decision,
      ...(recovery.review === undefined ? {} : { review: recovery.review }),
      view: { narrative: [], evidence: [], constraints: [], probes: [], withheldCount: 0 },
      frames: turn.frameSnapshot.map(clonePromptFrame),
      frameSnapshot: turn.frameSnapshot.map(clonePromptFrame),
      ...(turn.memoryRead === undefined ? {} : { memoryRead: cloneMemoryReadState(turn.memoryRead) }),
      visibility,
      stagedPatches: recovery.stagedPatches,
      deferredRoutingPatches: recovery.deferredRoutingPatches,
      ...(recovery.protocolPreconditions === undefined ? {} : { protocolPreconditions: recovery.protocolPreconditions }),
      ...(recovery.routingEffects === undefined ? {} : { routingEffects: recovery.routingEffects }),
      ...(recovery.immediatePatches === undefined ? {} : { immediatePatches: recovery.immediatePatches }),
      ...(recovery.commands === undefined ? {} : { stagedCommands: recovery.commands }),
      preparedAt: turn.createdAt,
    };
  }
  if (turn.taskId === undefined || turn.segmentId === undefined || turn.epochId === undefined) {
    throw new Error(`Task turn '${turn.turnId}' is missing its task binding`);
  }
  const visibility = turn.visibilitySnapshot ?? {
    contextTaskIds: [],
    historyTaskIds: [turn.taskId],
    visibleTaskIds: [turn.taskId],
  };
  return {
    id: preparedId(input.context.sessionId, input.userObservation.id),
    purpose,
    context: { ...input.context, taskId: turn.taskId },
    userObservationId: input.userObservation.id,
    taskId: turn.taskId,
    segmentId: turn.segmentId,
    epochId: turn.epochId,
    ...(turn.epochFrameKey === undefined ? {} : { epochFrameKey: turn.epochFrameKey }),
    sourceIds: [...turn.sourceIds],
    decision,
    view: { narrative: [], evidence: [], constraints: [], probes: [], withheldCount: 0 },
    frames: turn.frameSnapshot.map(clonePromptFrame),
    frameSnapshot: turn.frameSnapshot.map(clonePromptFrame),
    ...(turn.memoryRead === undefined ? {} : { memoryRead: cloneMemoryReadState(turn.memoryRead) }),
    visibility: {
      contextTaskIds: [...visibility.contextTaskIds],
      historyTaskIds: [...visibility.historyTaskIds],
      visibleTaskIds: [...visibility.visibleTaskIds],
    },
    stagedPatches: recovery.stagedPatches,
    deferredRoutingPatches: recovery.deferredRoutingPatches,
    ...(recovery.protocolPreconditions === undefined ? {} : { protocolPreconditions: recovery.protocolPreconditions }),
    ...(recovery.routingEffects === undefined ? {} : { routingEffects: recovery.routingEffects }),
    ...(recovery.immediatePatches === undefined ? {} : { immediatePatches: recovery.immediatePatches }),
    ...(recovery.commands === undefined ? {} : { stagedCommands: recovery.commands }),
    preparedAt: turn.createdAt,
  };
}

function isTaskPrepared(
  prepared: PreparedTurn,
): prepared is PreparedTurn & { purpose: "task"; taskId: string; segmentId: string } {
  return prepared.purpose === "task" &&
    prepared.taskId !== undefined &&
    prepared.segmentId !== undefined;
}

function omitTaskContext(context: TurnContext): TurnContext {
  const { taskId: _taskId, ...withoutTask } = context;
  return withoutTask;
}

function reviewTaskVisible(task: TaskState, context: TurnContext): boolean {
  if (task.application !== context.application) return false;
  if (task.visibility === "session" && task.ownerSessionId !== context.sessionId) return false;
  if (context.actorKind === "subagent") return task.ownerSessionId === context.sessionId;
  return true;
}

function reviewTaskAccessError(task: TaskState, context: TurnContext): string | undefined {
  if (task.application !== context.application) {
    return `Task '${task.id}' belongs to another application`;
  }
  if (task.visibility === "session" && task.ownerSessionId !== context.sessionId) {
    return `Task '${task.id}' is not visible from this session`;
  }
  if (context.actorKind === "subagent" && task.ownerSessionId !== context.sessionId) {
    return `Subagent cannot access task '${task.id}' from another session`;
  }
  return undefined;
}

function reviewUnitVisible(
  unit: MemoryDocument["units"][number],
  visibleTaskIds: ReadonlySet<string>,
  context: TurnContext,
): boolean {
  if (unit.application !== context.application && unit.scope !== "entity") return false;
  if (context.actorKind === "subagent") {
    if (unit.scope === "session") return unit.scopeId === context.sessionId;
    if (unit.scope === "task") return unit.scopeId !== undefined && visibleTaskIds.has(unit.scopeId);
    return unit.facet === "negative_constraint" || unit.facet === "long_term_preference";
  }
  if (unit.scope === "entity") return true;
  if (unit.scope === "application") return unit.scopeId === context.application;
  if (unit.scope === "session") return unit.scopeId === context.sessionId;
  return unit.scopeId !== undefined && visibleTaskIds.has(unit.scopeId);
}

function unique(values: readonly string[]): string[] {
  return [...new Set(values)];
}

function closeProfileReadSelection(
  selection: NarrativeItemReadSelection | undefined,
  decision: ProtocolDecision,
  document: MemoryDocument,
  context: TurnContext,
  includeRoutedTaskRules = false,
): NarrativeItemReadSelection | undefined {
  if (selection === undefined || selection.status === "ambiguous") return selection;
  const requiredIds: string[] = [];
  for (const directive of decision.projectionDirectives ?? []) {
    if (directive.kind === "hold_unresolved_ooc") {
      requiredIds.push(...directive.relatedNarrativeItemIds);
    } else if (directive.kind === "suppress_conflicting_roles") {
      requiredIds.push(...directive.suppressedNarrativeItemIds);
    } else {
      requiredIds.push(...directive.effectiveNarrativeItemIds);
    }
  }
  for (const patch of [...(decision.patches ?? []), ...(decision.stagedPatches ?? [])]) {
    if (patch.op === "upsert_narrative" || patch.op === "replace_narrative") {
      requiredIds.push(patch.item.id);
    }
  }
  const state = getNarrativeState(document, context.narrativeSpaceId);
  // A routed Task's own published rules are mandatory context.  The first
  // understanding pass may run before Task routing and therefore cannot list
  // task-scoped roles in its profile selection.  Carrying that incomplete
  // selection into the final Task prompt would make an already decided rule
  // disappear (and can cause the host model to ask for it again).  Add only
  // effective rules owned by the current Task; candidates and other Tasks
  // remain governed by the ordinary selection/visibility rules.
  if (includeRoutedTaskRules && context.taskId !== undefined) {
    requiredIds.push(...state.items
      .filter((item) => item.scope === "task" && item.scopeId === context.taskId &&
        isNarrativeItemEffective(item, context, state.tasks))
      .map((item) => item.id));
  }
  requiredIds.push(...visiblePendingProbeRecords(state, context).flatMap((probe) =>
    probe.candidateRefs.flatMap((ref) => ref.kind === "item" ? [ref.id] : [])
  ));
  const selectedItemIds = unique([...selection.selectedItemIds, ...requiredIds]);
  return {
    ...selection,
    candidateItemIds: unique([...selection.candidateItemIds, ...selectedItemIds]),
    selectedItemIds,
  };
}

function mergeProbes(persisted: readonly Probe[], current: readonly Probe[]): Probe[] {
  const merged = new Map<string, Probe>();
  for (const probe of persisted) merged.set(probe.id, probe);
  for (const probe of current) merged.set(probe.id, probe);
  return [...merged.values()];
}

function mergeGroundedComparisonDecision(
  decision: ProtocolDecision,
  grounded: GroundedComparisonResult,
): ProtocolDecision {
  if (
    grounded.comparison === undefined &&
    (grounded.patches?.length ?? 0) === 0 &&
    (grounded.probes?.length ?? 0) === 0 &&
    (grounded.pendingProbeProposals?.length ?? 0) === 0 &&
    (grounded.projectionDirectives?.length ?? 0) === 0 &&
    (grounded.warnings?.length ?? 0) === 0 &&
    grounded.diagnostics === undefined
  ) {
    return decision;
  }

  const comparison = grounded.comparison;
  const comparisonRoleIds = comparison === undefined
    ? []
    : comparison.status === "resolved_ooc"
      ? comparison.witnesses.flatMap((witness) => witness.leftRefIds)
      : comparison.relatedRefIds;
  const priorDiagnostics = decision.diagnostics;
  const groundedDiagnostics = grounded.diagnostics;
  const diagnostics = groundedDiagnostics === undefined
    ? priorDiagnostics
    : {
        ...(priorDiagnostics ?? {
          status: "ok" as const,
          purpose: "signal_understanding" as const,
        }),
        details: {
          ...(priorDiagnostics?.details ?? {}),
          ...(comparison === undefined
            ? {}
            : {
                comparisonStatus: comparison.status,
                comparisonRoleCount: [...new Set(comparisonRoleIds)].length,
              }),
          ...(groundedDiagnostics.details ?? {}),
        },
        children: [
          ...(priorDiagnostics?.children ?? []),
          groundedDiagnostics,
        ],
      };
  return {
    ...decision,
    ...(grounded.operationOutcomes === undefined ? {} : { operationOutcomes: [
      ...(decision.operationOutcomes ?? []), ...grounded.operationOutcomes.map((entry) => ({ ...entry,
        entryId: `grounded_${entry.entryId}`, originPaths: entry.originPaths.map((path) => `grounded.${path}`),
        ...(entry.parentEntryId === undefined ? {} : { parentEntryId: `grounded_${entry.parentEntryId}` }),
        ...(entry.dependsOn === undefined ? {} : { dependsOn: entry.dependsOn.map((id) => `grounded_${id}`) }),
        ...(entry.atomicGroup === undefined ? {} : { atomicGroup: `grounded_${entry.atomicGroup}` }) })),
    ] }),
    patches: [...(decision.patches ?? []), ...(grounded.patches ?? [])],
    probes: mergeProbes(decision.probes ?? [], grounded.probes ?? []),
    ...(grounded.pendingProbeProposals === undefined
      ? {}
      : {
          pendingProbeProposals: [
            ...(decision.pendingProbeProposals ?? []),
            ...grounded.pendingProbeProposals,
          ],
        }),
    projectionDirectives: [
      ...(decision.projectionDirectives ?? []),
      ...(grounded.projectionDirectives ?? []),
    ],
    warnings: [
      ...(decision.warnings ?? []),
      ...(grounded.warnings ?? []),
    ],
    ...(diagnostics === undefined ? {} : { diagnostics }),
  };
}

function hashEpochFrames(frames: readonly import("../core/types.js").PromptFrame[]): string {
  const epochFrames = frames
    .filter((frame) => frame.stability === "epoch")
    .map((frame) => ({
      id: frame.id,
      kind: frame.kind,
      priority: frame.priority,
      contentHash: frame.contentHash,
    }));
  return `epoch_${hashContent(JSON.stringify(epochFrames)).slice(0, 24)}`;
}

function findPublishedEpochFrames(
  document: MemoryDocument,
  sessionId: string,
  taskId: string,
  epochId: string,
  narrativeSpaceId?: string,
  epochFrameKey?: string,
) {
  const session = document.sessions.find((candidate) => candidate.sessionId === sessionId);
  for (const turn of session?.turns ?? []) {
    if (
      turn.taskId !== taskId ||
      turn.epochId !== epochId ||
      (epochFrameKey !== undefined && turn.epochFrameKey !== epochFrameKey) ||
      (turn.narrativeSpaceId ?? document.defaultNarrativeSpaceId) !==
        (narrativeSpaceId ?? document.defaultNarrativeSpaceId)
    ) continue;
    const frames = turn.frameSnapshot.filter((frame) => frame.stability === "epoch");
    if (frames.length > 0) return frames.map(clonePromptFrame);
  }
  return [];
}

function clonePromptFrame(frame: PromptFrame): PromptFrame {
  return {
    ...frame,
    sourceIds: [...frame.sourceIds],
    ...(frame.readRefs === undefined
      ? {}
      : { readRefs: frame.readRefs.map((ref) => ({ ...ref })) }),
  };
}

function turnKey(sessionId: string, messageId: string, narrativeSpaceId?: string): string {
  return `${sessionId}\0${narrativeSpaceId ?? "plain"}\0${messageId}`;
}

function hasNewTurnEvidence(input: TurnInput, transcript: TurnInput["transcript"]): boolean {
  const observation = input.userObservation;
  const metadata = observation.metadata;
  const hostIds = new Set([
    ...(Array.isArray(metadata?.hostMessageIds) ? metadata.hostMessageIds.filter((id): id is string => typeof id === "string") : []),
    ...(typeof metadata?.hostMessageId === "string" ? [metadata.hostMessageId] : []),
  ]);
  const evidence = (value: TurnInput["transcript"]) => {
    const reverseIndex = [...value.messages].reverse().findIndex((message) => message.role === "user" &&
      (hostIds.has(message.messageId) || message.messageId === observation.id ||
        message.sourceIds.includes(observation.id)));
    if (reverseIndex < 0) return [];
    const start = value.messages.length - reverseIndex - 1;
    // A historical reduction, synthetic head, or later user message is not
    // new evidence for this observation and cannot change its authority.
    const following = value.messages.slice(start + 1);
    const nextUser = following.findIndex((message) => message.role === "user");
    return (nextUser < 0 ? following : following.slice(0, nextUser))
      .filter((message) => message.role === "assistant" || message.role === "tool");
  };
  const previous = new Map(evidence(input.transcript).map((message) =>
    [message.messageId, JSON.stringify([message.role, message.text, message.sourceIds])]));
  return evidence(transcript).some((message) =>
    previous.get(message.messageId) !== JSON.stringify([message.role, message.text, message.sourceIds]));
}

function preparedId(sessionId: string, messageId: string): string {
  return `prepared_${hashContent(`${sessionId}\0${messageId}`).slice(0, 24)}`;
}

function auditFromDiagnostics(
  context: TurnContext,
  diagnostics: ProtocolDiagnostics | undefined,
  timestamp: number,
  routing?: { taskId?: string; segmentId?: string; epochId?: string },
): RuntimeAuditRecord[] {
  if (diagnostics === undefined || diagnostics.purpose === undefined) return [];
  const current: RuntimeAuditRecord = {
    id: auditId(context.sessionId, context.turnId, "llm", `${diagnostics.purpose}:${routing?.segmentId ?? "none"}`),
    kind: "llm",
    status: diagnostics.status,
    sessionId: context.sessionId,
    turnId: context.turnId,
    ...(routing?.taskId === undefined ? {} : { taskId: routing.taskId }),
    ...(routing?.segmentId === undefined ? {} : { segmentId: routing.segmentId }),
    ...(routing?.epochId === undefined ? {} : { epochId: routing.epochId }),
    ...(context.actorId === undefined ? {} : { actorId: context.actorId }),
    ...(context.actorKind === undefined ? {} : { actorKind: context.actorKind }),
    ...(context.narrativeSpaceId === undefined
      ? {}
      : { narrativeSpaceId: context.narrativeSpaceId }),
    purpose: diagnostics.purpose,
    ...(diagnostics.model === undefined ? {} : { model: diagnostics.model }),
    ...(diagnostics.usage === undefined ? {} : { usage: diagnostics.usage }),
    ...(diagnostics.durationMs === undefined ? {} : { durationMs: diagnostics.durationMs }),
    ...(diagnostics.errorType === undefined ? {} : { errorType: diagnostics.errorType }),
    // Persist provenance at the common audit boundary. Index-only readers do
    // not have Raw, and must not infer an application's identity from a Task
    // or from another audit that happens to share a turn.
    metadata: { ...diagnostics.details, application: context.application },
    timestamp,
  };
  const children = diagnostics.children?.flatMap((child) =>
    auditFromDiagnostics(context, child, timestamp, routing),
  ) ?? [];
  return [current, ...children];
}

function auditId(sessionId: string, turnId: string, kind: string, identity: string): string {
  return `audit_${hashContent(`${sessionId}\0${turnId}\0${kind}\0${identity}`).slice(0, 24)}`;
}
