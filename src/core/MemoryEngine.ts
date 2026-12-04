import { randomUUID } from "node:crypto";
import { eventDependenciesValid, eventMeaningHash, eventSourcesAvailable, isCurrentDecisionRecord,
  resolveCurrentDecisions, resolveDecisionRefs } from "./decision-events.js";

import { InvalidMemoryOperationError, MemoryNotFoundError } from "./errors.js";
import {
  appendUnits,
  deleteUnits,
  getOrCreateSession,
  hashContent,
  registerRawSource,
  rawSourceHash,
  inspectRawSourceRecovery,
  hasDurableHostCompletionEvidence,
  listRawSourceRecoveryCandidates,
  selectNextRawSource,
  updateRawSourceIntegration,
  replaceUnitContent,
  saveTurnRecord,
  splitObservation,
  unitRuleDependenciesValid,
  type TokenEstimator,
} from "./memory-tape.js";
import {
  applyNarrativeFocus,
  applyNarrativePatch,
  getFocusedTask,
  getLatestCheckpoint,
  resolveCurrentRuleRefs,
  checkpointDependenciesValid,
} from "./narrative.js";
import { isNarrativeItemEffective, narrativeBehaviorHash } from "./narrative-roles.js";
import { renderNarrativeEventSummary } from "./timeline.js";
import {
  cloneMemoryDocument,
  ensureNarrativeSpace,
  getNarrativeSpace,
  getNarrativeState,
  resolveNarrativeSpaceId,
} from "./narrative-spaces.js";
import {
  assertAssessmentWrite,
  assessmentEvidenceFreshness,
  assertChoiceWrite,
  assertProbeWrite,
  projectProbeRecord,
  visiblePendingProbeRecords,
} from "./narrative-assessments.js";
import {
  createMemoryReadEntry,
  createMemoryReadRef,
  createUnitMemoryReadRef,
  mergeMemoryReadEntries,
  memoryReadRefKey,
} from "./memory-read.js";
import {
  expandEvidence,
  filterByScope,
  findCurrentPlot,
  findTaskCandidates,
  findUnfinishedTasksAt,
  queryNarrativeEventOccurrences,
  queryNarrativeEvents,
  rawBelongsToTask,
  resolveTaskCandidateReferences,
  resolveTaskReference,
  selectLocalEvidence,
  type CurrentPlot,
  type EvidenceExpansion,
  type NarrativeEventQuery,
  type NarrativeEventOccurrence,
  type TaskCatalogEntry,
  type TaskCatalogQuery,
  type TaskReferenceResolution,
} from "./retrieval.js";
import {
  LocalRetrievalProvider,
  LocalTaskCandidateProvider,
  sameEntityOnlyPolicy,
  type EntityAccessPolicy,
  type RetrievalProvider,
  type RetrievalRequest,
  type RetrievalResult,
  type QualifiedRef,
  type TaskCandidateProvider,
  type TaskCandidateRequest,
  type TaskCandidateResolutionRequest,
  type TaskCandidateResolutionResult,
  type TaskCandidateResult,
} from "./retrieval-contract.js";
import type {
  CorrectResult,
  ForgetResult,
  MemoryCommand,
  MemoryDocument,
  EntityMemoryPolicy,
  MemoryPatch,
  MemoryQuery,
  MemoryReadEntry,
  MemoryReadState,
  MemoryReadWithheld,
  MemorySelector,
  MemoryUnit,
  MemoryView,
  MemoryViewRequest,
  RawSourceRecoveryReport,
  RawSourceRecoveryProof,
  TaskStoryIndex,
  TaskRelationReadRequest,
  TaskRelationReadResult,
  TaskRelationRecord,
  TaskRelationReadableKind,
  TaskRelationSyncRequest,
  TaskRelationSyncResult,
  TaskState,
  NarrativeItem,
  Observation,
  TurnContext,
} from "./types.js";
import { checkpointEffectiveState, itemEffectiveState, probeEffectiveState, taskVisible, taskReadProjection,
  assessmentReadProjection, checkpointReadProjection, probeReadProjection, storyCompleteness } from "./state-projection.js";
import type { NarrativeEvent } from "./types.js";
import type { MemoryStore, MemoryStoreReconciliationCapabilities } from "../storage/MemoryStore.js";
import { validateMemoryDocument } from "../storage/schema.js";

export interface MemoryEngineOptions {
  maxUnitTokens?: number;
  estimateTokens?: TokenEstimator;
  now?: () => number;
  createId?: () => string;
  retrievalProvider?: RetrievalProvider;
  taskCandidateProvider?: TaskCandidateProvider;
  entityAccessPolicy?: EntityAccessPolicy;
}

export interface RawSourceReplayContext {
  source: import("./types.js").RawSourceRegistration;
  units: MemoryUnit[];
  document: MemoryDocument;
  spaceId: string;
  attemptId: string;
  attemptTurnId: string;
}

export interface RawSourceReplayExecution {
  status: "integrated" | "partial" | "failed_safe" | "blocked" | "unknown";
  resultRef?: string;
  /** Optional effects prepared by the shared runner; applied with settlement. */
  commit?: (document: MemoryDocument) => void;
}

export type RawSourceReplayResult =
  | { status: "no_work"; reason: "no_replay_root" | "legacy_unordered" }
  | { status: "blocked"; sourceId?: string; reason: string }
  | { status: RawSourceReplayExecution["status"]; sourceId: string; attemptId: string; resultRef?: string };

class RecoveryClaimRejected extends Error {
  constructor(readonly reason: string) { super(reason); }
}

export class MemoryEngine {
  private readonly transactions = new WeakSet<MemoryDocument>();
  private readonly maxUnitTokens: number;
  private readonly estimateTokens: TokenEstimator | undefined;
  private readonly now: () => number;
  private readonly createId: () => string;
  private readonly retrievalProvider: RetrievalProvider;
  private readonly taskCandidateProvider: TaskCandidateProvider;
  private readonly entityAccessPolicy: EntityAccessPolicy;

  constructor(
    private readonly store: MemoryStore,
    options: MemoryEngineOptions = {},
  ) {
    this.maxUnitTokens = options.maxUnitTokens ?? 500;
    if (!Number.isInteger(this.maxUnitTokens) || this.maxUnitTokens < 1) {
      throw new InvalidMemoryOperationError("maxUnitTokens must be a positive integer");
    }
    this.estimateTokens = options.estimateTokens;
    this.now = options.now ?? Date.now;
    this.createId = options.createId ?? randomUUID;
    this.retrievalProvider = options.retrievalProvider ?? new LocalRetrievalProvider();
    this.taskCandidateProvider = options.taskCandidateProvider ?? new LocalTaskCandidateProvider();
    this.entityAccessPolicy = options.entityAccessPolicy ?? sameEntityOnlyPolicy;
  }

  async open(context: TurnContext): Promise<MemoryDocument> {
    const document = await this.store.load(context.entityId);
    normalizeSessionSegmentReferences(document);
    const session = getOrCreateSession(document, context.sessionId);
    const requestedSpaceId = context.narrativeSpaceId ?? document.defaultNarrativeSpaceId;
    const provisioned = ensureNarrativeSpace(document, requestedSpaceId, {
      protocolId: context.narrativeProtocolId ?? requestedSpaceId,
      protocolVersion: context.narrativeProtocolVersion ?? "1",
      mode: requestedSpaceId === document.defaultNarrativeSpaceId
        ? undefined
        : "narrative",
      now: context.now,
    });
    if (provisioned.created) await this.store.save(context.entityId, document);
    const spaceId = resolveNarrativeSpaceId(document, requestedSpaceId);
    if (session.narrativeSpaceId !== undefined && session.narrativeSpaceId !== spaceId) {
      session.currentTaskId = undefined;
      session.activeSegmentId = undefined;
      session.epochId = undefined;
      session.focus = { currentRole: "mainline" };
    }
    session.narrativeSpaceId = spaceId;
    return document;
  }

  async openIndex(context: TurnContext): Promise<MemoryDocument> {
    const loaded = this.store.loadIndex === undefined
      ? await this.store.load(context.entityId)
      : await this.store.loadIndex(context.entityId);
    // Stores are allowed to return a cached/shared object.  Index and
    // snapshot readers must still be detached so compatibility normalization
    // cannot mutate the authority document through a read path.
    const document = this.cloneDocument(loaded);
    normalizeSessionSegmentReferences(document);
    return document;
  }

  /** Read facts and committed routing without provisioning or moving a session. */
  async openSnapshot(context: TurnContext): Promise<MemoryDocument> {
    const document = this.cloneDocument(await this.store.load(context.entityId));
    normalizeSessionSegmentReferences(document);
    return document;
  }

  /**
   * Reconciliation is intentionally limited to the writer guarantees exposed
   * by the concrete store. The absence of a declaration means that a claimed
   * child cannot be safely classified as not-written.
   */
  reconciliationCapabilities(): MemoryStoreReconciliationCapabilities | undefined {
    return this.store.reconciliationCapabilities;
  }

  /** Read-only, one-entity/one-space recovery discovery. Never claims or executes a source. */
  async discoverRawSourceRecovery(entityId: string, spaceId: string): Promise<RawSourceRecoveryReport> {
    return this.inspectRawSourceRecovery(entityId, spaceId);
  }

  /** Read-only attempt readback. A stale/mismatched attempt can never authorize a new owner. */
  async reconcileRawSourceAttempt(
    entityId: string,
    spaceId: string,
    sourceId: string,
    attemptId: string,
  ): Promise<RawSourceRecoveryReport> {
    const report = await this.inspectRawSourceRecovery(entityId, spaceId, sourceId, attemptId);
    if (report.sourceId !== sourceId || report.attemptId !== attemptId) {
      return { entityId, spaceId, classification: "unknown", reasonCode: "attempt_not_current_head", blocksFollowingSources: true,
        sourceId: report.sourceId, ...(report.sourcePosition === undefined ? {} : { sourcePosition: report.sourcePosition }),
        ...(report.sourceHash === undefined ? {} : { sourceHash: report.sourceHash }),
        ...(report.integrationStatus === undefined ? {} : { integrationStatus: report.integrationStatus }),
        ...(report.attemptId === undefined ? {} : { attemptId: report.attemptId }),
        ...(report.attemptTurnId === undefined ? {} : { attemptTurnId: report.attemptTurnId }),
        ...(report.runnerLeaseId === undefined ? {} : { runnerLeaseId: report.runnerLeaseId }),
        ...(report.resultRef === undefined ? {} : { resultRef: report.resultRef }) };
    }
    return report;
  }

  private async inspectRawSourceRecovery(
    entityId: string,
    spaceId: string,
    requestedSourceId?: string,
    requestedAttemptId?: string,
  ): Promise<RawSourceRecoveryReport> {
    const capabilities = this.reconciliationCapabilities();
    try {
      const loaded = await this.store.load(entityId);
      const document = validateMemoryDocument(this.cloneDocument(loaded), entityId);
      const leaseStatus = await this.store.inspectEntityLease?.(entityId);
      return inspectRawSourceRecovery(document, spaceId, capabilities, requestedSourceId, requestedAttemptId, leaseStatus);
    } catch {
      return { entityId, spaceId, classification: "unknown", reasonCode: "entity_read_or_validation_failed", blocksFollowingSources: true };
    }
  }

  /** Update the entity-scoped ordering used for relation-external Task discovery. */
  async setEntityPolicy(entityId: string, policy: EntityMemoryPolicy): Promise<void> {
    if (policy.taskDiscoveryOrder !== "ask_first" && policy.taskDiscoveryOrder !== "search_first") {
      throw new InvalidMemoryOperationError(
        "taskDiscoveryOrder must be ask_first or search_first",
      );
    }
    await this.store.update(entityId, (document) => {
      document.entityPolicy = { taskDiscoveryOrder: policy.taskDiscoveryOrder };
    });
  }

  appendObservation(document: MemoryDocument, observation: Observation): MemoryUnit[] {
    if (document.entityId !== observation.context.entityId) {
      throw new InvalidMemoryOperationError("Observation and memory document belong to different entities");
    }
    const units = splitObservation(observation, {
      maxTokens: this.maxUnitTokens,
      ...(this.estimateTokens === undefined ? {} : { estimateTokens: this.estimateTokens }),
    });
    appendUnits(document, units);
    registerRawSource(document, observation, units, {
      narrativeSpaceId: observation.context.narrativeSpaceId ?? document.defaultNarrativeSpaceId,
      protocolId: observation.context.narrativeProtocolId,
      protocolVersion: observation.context.narrativeProtocolVersion,
    });
    return units;
  }

  appendObservations(document: MemoryDocument, observations: readonly Observation[]): MemoryUnit[] {
    return observations.flatMap((observation) => this.appendObservation(document, observation));
  }

  cloneDocument(document: MemoryDocument): MemoryDocument {
    return cloneMemoryDocument(document);
  }

  isEventProcessed(document: MemoryDocument, eventId: string): boolean {
    return document.processedEventIds.includes(eventId);
  }

  markEventProcessed(document: MemoryDocument, eventId: string, limit = 1_000): boolean {
    if (!Number.isInteger(limit) || limit < 1) {
      throw new InvalidMemoryOperationError("processed event limit must be a positive integer");
    }
    if (this.isEventProcessed(document, eventId)) return false;
    document.processedEventIds.push(eventId);
    if (document.processedEventIds.length > limit) {
      document.processedEventIds.splice(0, document.processedEventIds.length - limit);
    }
    return true;
  }

  search(document: MemoryDocument, query: MemoryQuery): MemoryUnit[] {
    return selectLocalEvidence(document, query);
  }

  /** Unified retrieval entry point; search() remains the legacy local selector. */
  async retrieve(document: MemoryDocument, request: RetrievalRequest): Promise<RetrievalResult> {
    const access = this.entityAccessPolicy.authorize(request, document.entityId);
    if (access.status !== "allowed") {
      return {
        status: access.status,
        providerId: this.retrievalProvider.id,
        refs: [],
        units: [],
        reason: access.reason,
      };
    }
    return this.retrievalProvider.retrieve(document, request);
  }

  /**
   * Create a normal Task which may read one source Task. The relation is
   * written in the same patch batch, so callers never observe a half-created
   * linked Task. The source remains immutable through this relation.
   */
  createLinkedTask(
    document: MemoryDocument,
    request: {
      sourceTaskId: string;
      narrativeSpaceId?: string;
      title: string;
      summary?: string;
      relationKind?: TaskRelationRecord["relationKind"];
      readScope?: TaskRelationReadableKind[];
      task?: Partial<Pick<TaskState, "application" | "goal" | "constraints" | "decisions" | "narrativeRole">>;
    },
  ): { task: TaskState; relation: TaskRelationRecord } {
    const space = getNarrativeSpace(document, request.narrativeSpaceId);
    requireNarrativeMaterialization(document, space.id, "create_linked_task");
    const source = space.state.tasks.find((candidate) => candidate.id === request.sourceTaskId);
    if (source === undefined) {
      throw new MemoryNotFoundError(`Source Task '${request.sourceTaskId}' was not found in '${space.id}'`);
    }
    if (request.title.trim().length === 0) {
      throw new InvalidMemoryOperationError("A linked Task requires a non-empty title");
    }
    const now = this.now();
    const task: TaskState = {
      id: this.createId(),
      application: request.task?.application ?? source.application,
      title: request.title,
      status: "active",
      narrativeRole: request.task?.narrativeRole ?? "aside",
      ...(request.task?.goal === undefined ? {} : { goal: request.task.goal }),
      ...(request.task?.constraints === undefined ? {} : { constraints: [...request.task.constraints] }),
      ...(request.task?.decisions === undefined ? {} : { decisions: [...request.task.decisions] }),
      summary: request.summary ?? "",
      epochId: this.createId(),
      sourceIds: [],
      updatedAt: now,
    };
    const relation: TaskRelationRecord = {
      id: this.createId(),
      linkedTaskId: task.id,
      sourceTaskId: source.id,
      relationKind: request.relationKind ?? "reference",
      entityId: document.entityId,
      spaceId: space.id,
      protocolId: space.protocolId,
      readScope: {
        kinds: [...new Set(request.readScope ?? ["task", "segment", "checkpoint", "event", "item", "raw"])] as TaskRelationReadableKind[],
      },
      readCursor: relationReadCursor(space.state, source.id),
      permissions: { read: true, appendToLinked: true, appendToSource: false },
      status: "active",
      createdAt: now,
      updatedAt: now,
    };
    // Validate both patches on a clone before mutating the caller's document.
    const candidate = this.cloneDocument(document);
    this.applyPatches(candidate, [
      { op: "upsert_task", spaceId: space.id, task },
      { op: "upsert_task_relation", spaceId: space.id, relation },
    ]);
    this.applyPatches(document, [
      { op: "upsert_task", spaceId: space.id, task },
      { op: "upsert_task_relation", spaceId: space.id, relation },
    ]);
    return { task, relation };
  }

  /** Attach an already-routed current Task to one source Task without creating another Task. */
  createTaskRelation(
    document: MemoryDocument,
    request: {
      linkedTaskId: string;
      sourceTaskId: string;
      narrativeSpaceId?: string;
      relationKind?: TaskRelationRecord["relationKind"];
      readScope?: TaskRelationReadableKind[];
    },
  ): TaskRelationRecord {
    const space = getNarrativeSpace(document, request.narrativeSpaceId);
    requireNarrativeMaterialization(document, space.id, "create_task_relation");
    if (request.linkedTaskId === request.sourceTaskId) {
      throw new InvalidMemoryOperationError("A Task relation cannot link a Task to itself");
    }
    const linked = space.state.tasks.find((task) => task.id === request.linkedTaskId);
    const source = space.state.tasks.find((task) => task.id === request.sourceTaskId);
    if (linked === undefined) {
      throw new MemoryNotFoundError(`Linked Task '${request.linkedTaskId}' was not found in '${space.id}'`);
    }
    if (source === undefined) {
      throw new MemoryNotFoundError(`Source Task '${request.sourceTaskId}' was not found in '${space.id}'`);
    }
    const existing = space.state.taskRelations.find((relation) =>
      relation.status === "active" &&
      relation.linkedTaskId === linked.id &&
      relation.sourceTaskId === source.id,
    );
    if (existing !== undefined) return structuredClone(existing);
    const now = this.now();
    const relation: TaskRelationRecord = {
      id: this.createId(),
      linkedTaskId: linked.id,
      sourceTaskId: source.id,
      relationKind: request.relationKind ?? "reference",
      entityId: document.entityId,
      spaceId: space.id,
      protocolId: space.protocolId,
      readScope: {
        kinds: [...new Set(request.readScope ?? ["task", "segment", "checkpoint", "event", "item", "raw"])] as TaskRelationReadableKind[],
      },
      readCursor: relationReadCursor(space.state, source.id),
      permissions: { read: true, appendToLinked: true, appendToSource: false },
      status: "active",
      createdAt: now,
      updatedAt: now,
    };
    const patch: MemoryPatch = { op: "upsert_task_relation", spaceId: space.id, relation };
    const candidate = this.cloneDocument(document);
    this.applyPatches(candidate, [patch]);
    this.applyPatches(document, [patch]);
    return relation;
  }

  /** Read a relation's source projection without changing source or cursor state. */
  async readTaskRelation(
    document: MemoryDocument,
    request: TaskRelationReadRequest,
  ): Promise<TaskRelationReadResult> {
    const space = getNarrativeSpace(document, request.narrativeSpaceId);
    const relation = space.state.taskRelations.find((candidate) => candidate.id === request.relationId);
    const empty = (status: TaskRelationReadResult["status"], reason: string): TaskRelationReadResult => ({
      status,
      relationId: request.relationId,
      events: [], segments: [], checkpoints: [], items: [], transitions: [],
      assessments: [], probes: [], choices: [], units: [], refs: [], reason,
    });
    if (relation === undefined) return empty("unavailable", "Task relation was not found in the requested space");
    if (relation.entityId !== document.entityId || relation.spaceId !== space.id || relation.protocolId !== space.protocolId) {
      return empty("denied", "Task relation belongs to a different entity, space, or protocol");
    }
    if (relation.status !== "active" || relation.permissions.read !== true) {
      return empty("denied", `Task relation is ${relation.status} or not readable`);
    }
    if (request.linkedTaskId !== undefined && request.linkedTaskId !== relation.linkedTaskId) {
      return empty("denied", "Requested linked Task does not match the relation");
    }
    const state = space.state;
    const source = state.tasks.find((task) => task.id === relation.sourceTaskId);
    const linked = state.tasks.find((task) => task.id === relation.linkedTaskId);
    if (source === undefined || linked === undefined) return empty("unavailable", "Relation endpoint Task is missing");
    const allowed = new Set(relation.readScope.kinds);
    const sourceIsVisible = taskVisible(source, linked.application, linked.ownerSessionId ?? "");
    const now = Date.now();
    const events = allowed.has("event")
      ? state.events
          .filter((event) => event.taskId === source.id && event.status === "active" && sourceIsVisible)
          .sort((left, right) => left.publishedAt - right.publishedAt || left.id.localeCompare(right.id))
      : [];
    const segments = allowed.has("segment") ? state.segments.filter((segment) => segment.taskId === source.id) : [];
    const checkpoints = allowed.has("checkpoint") ? state.checkpoints.filter((checkpoint) => checkpoint.taskId === source.id &&
      checkpointReadProjection(checkpoint, state, document, now).freshness === "fresh") : [];
    const items = allowed.has("item") ? state.items.filter((item) => item.scope === "task" && item.scopeId === source.id && itemEffectiveState(item, now, state.tasks) === "effective") : [];
    const transitions = allowed.has("transition") ? state.transitions.filter((transition) => transition.taskId === source.id && transition.status === "active") : [];
    const assessments = allowed.has("assessment") ? state.assessments.filter((assessment) => assessment.taskId === source.id &&
      assessmentReadProjection(assessment, assessmentEvidenceFreshness(document, state, assessment, now)).freshness === "fresh") : [];
    const probes = allowed.has("probe") ? state.probes.filter((probe) => probe.taskId === source.id &&
      probeReadProjection(probe, now).effectiveState === "pending") : [];
    const choices = allowed.has("choice") ? state.choices.filter((choice) => choice.taskId === source.id && choice.status === "active") : [];
    const sourceIds = [
      ...(allowed.has("task") ? source.sourceIds : []),
      ...events.flatMap((entry) => entry.sourceIds),
      ...segments.flatMap((entry) => entry.sourceIds),
      ...checkpoints.flatMap((entry) => entry.sourceIds),
      ...items.flatMap((entry) => entry.sourceIds),
      ...transitions.flatMap((entry) => entry.sourceIds),
      ...assessments.flatMap((entry) => entry.sourceIds),
      ...probes.flatMap((entry) => entry.sourceIds),
      ...choices.flatMap((entry) => entry.sourceIds),
    ];
    const expanded = allowed.has("raw") || allowed.has("memory")
      ? (await this.expandStoredEvidence(document, sourceIds)).units.filter((unit) =>
          allowed.has(unit.level === "raw" ? "raw" : "memory") &&
          (unit.level !== "raw" || rawBelongsToTask(document, unit, source.id, space.id)),
        )
      : [];
    const refs = relationRefs(space.id, space.protocolId, space.protocolVersion, relation, {
      task: allowed.has("task") ? source : undefined,
      events, segments, checkpoints, items, transitions, assessments, probes, choices, units: expanded,
    });
    const found = refs.length > 0;
    const taskProjection = allowed.has("task") && allowed.has("event")
      ? taskReadProjection(source, state, now, document)
      : undefined;
    const relationCompleteness = !sourceIsVisible
      ? { status: "unavailable" as const, reason: "source Task is outside the linked Task visibility boundary", nextAction: "retry_read" as const }
      : allowed.has("event") && taskProjection?.eventConsistency === "partial"
        ? { status: "partial" as const, reason: "source current decision evidence is incomplete", nextAction: "continue" as const }
        : { status: "complete" as const };
    return {
      status: found ? "found" : "empty",
      relationId: relation.id,
      linkedTaskId: relation.linkedTaskId,
      sourceTaskId: relation.sourceTaskId,
      sourceStateVersion: state.version,
      ...(allowed.has("task") ? { task: structuredClone(source) } : {}),
      events: structuredClone(events), segments: structuredClone(segments), checkpoints: structuredClone(checkpoints),
      items: structuredClone(items), transitions: structuredClone(transitions), assessments: structuredClone(assessments),
      probes: structuredClone(probes), choices: structuredClone(choices), units: structuredClone(expanded), refs,
      ...(taskProjection === undefined ? {} : { taskProjection }),
      objectProjections: {
        ...(allowed.has("checkpoint") ? { checkpoints: checkpoints.map((entry) => ({ id: entry.id, ...checkpointReadProjection(entry, state, document, now) })) } : {}),
        ...(allowed.has("assessment") ? { assessments: assessments.map((entry) => ({ id: entry.id,
          ...assessmentReadProjection(entry, assessmentEvidenceFreshness(document, state, entry, now)) })) } : {}),
        ...(allowed.has("probe") ? { probes: probes.map((entry) => ({ id: entry.id, ...probeReadProjection(entry, now) })) } : {}),
      },
      completeness: relationCompleteness,
      nextCursor: {
        sourceStateVersion: state.version,
        ...(events.at(-1) === undefined ? {} : { eventId: events.at(-1)!.id }),
        ...(segments.at(-1) === undefined ? {} : { segmentId: segments.at(-1)!.id }),
        ...(checkpoints.at(-1) === undefined ? {} : { checkpointId: checkpoints.at(-1)!.id }),
      },
    };
  }

  /** Append unseen source Events to the linked Task and advance the cursor atomically. */
  async synchronizeTaskRelation(
    document: MemoryDocument,
    request: TaskRelationSyncRequest,
  ): Promise<TaskRelationSyncResult> {
    if (typeof request.linkedTaskId !== "string" || request.linkedTaskId.trim().length === 0) {
      return {
        status: "denied",
        relationId: request.relationId,
        appendedEvents: [],
        reason: "A linked Task identity is required to request relation synchronization",
      };
    }
    const read = await this.readTaskRelation(document, request);
    const empty = (status: TaskRelationSyncResult["status"], reason?: string): TaskRelationSyncResult => ({
      status,
      relationId: request.relationId,
      appendedEvents: [],
      ...(reason === undefined ? {} : { reason }),
    });
    if (read.status === "denied" || read.status === "unavailable" || read.status === "unsupported") {
      return empty(read.status === "unsupported" ? "unavailable" : read.status, read.reason);
    }
    if (read.linkedTaskId === undefined || read.sourceTaskId === undefined || read.nextCursor === undefined) {
      return empty("unavailable", "Relation read did not return its endpoints and cursor");
    }
    const space = getNarrativeSpace(document, request.narrativeSpaceId);
    const relation = space.state.taskRelations.find((candidate) => candidate.id === request.relationId);
    if (relation === undefined) return empty("unavailable", "Task relation disappeared during synchronization");
    const consumed = new Set(space.state.events.flatMap((event) =>
      event.relationOrigin?.relationId === relation.id && event.relationOrigin.direction === "source_to_linked"
        ? [event.relationOrigin.eventId]
        : [],
    ));
    const cursorEventId = relation.readCursor.eventId;
    let eventsAfterCursor: NarrativeEvent[];
    if (cursorEventId === undefined) {
      if (relation.readCursor.sourceStateVersion !== 0) {
        return empty("unavailable", "Task relation has no event anchor for its existing source-state cursor");
      }
      eventsAfterCursor = read.events;
    } else {
      const cursorIndex = read.events.findIndex((event) => event.id === cursorEventId);
      if (cursorIndex === -1) {
        return empty("unavailable", "Task relation event cursor no longer resolves in the source history");
      }
      eventsAfterCursor = read.events.slice(cursorIndex + 1);
    }
    const unseen = eventsAfterCursor.filter((event) => !consumed.has(event.id));
    if (unseen.length === 0) {
      return {
        status: "empty",
        relationId: relation.id,
        linkedTaskId: relation.linkedTaskId,
        sourceTaskId: relation.sourceTaskId,
        appendedEvents: [],
        readCursor: structuredClone(relation.readCursor),
      };
    }
    const now = this.now();
    const imported: NarrativeEvent[] = unseen.map((event) => ({
      ...structuredClone(event),
      ...(event.kind === "decision" ? { eventContractVersion: 2 as const, decisionUse: "historical" as const } : {}),
      supersedesEventId: undefined,
      attribution: undefined,
      id: this.createId(),
      taskId: relation.linkedTaskId,
      segmentId: undefined,
      checkpointId: undefined,
      publishedAt: now,
      relationOrigin: {
        relationId: relation.id,
        taskId: relation.sourceTaskId,
        eventId: event.id,
        direction: "source_to_linked",
      },
    }));
    const existingEventIds = new Set(space.state.events.map((event) => event.id));
    if (imported.some((event) => existingEventIds.has(event.id))) {
      throw new InvalidMemoryOperationError("Task relation sync cannot overwrite an existing narrative Event");
    }
    const updatedRelation: TaskRelationRecord = {
      ...structuredClone(relation),
      readCursor: structuredClone(read.nextCursor),
      updatedAt: now,
    };
    const patches: MemoryPatch[] = [
      ...imported.map((event) => ({ op: "upsert_event" as const, spaceId: space.id, event })),
      { op: "upsert_task_relation", spaceId: space.id, relation: updatedRelation },
    ];
    const candidate = this.cloneDocument(document);
    this.applyPatches(candidate, patches);
    this.applyPatches(document, patches);
    return {
      status: imported.length > 0 ? "synchronized" : "empty",
      relationId: relation.id,
      linkedTaskId: relation.linkedTaskId,
      sourceTaskId: relation.sourceTaskId,
      appendedEvents: imported,
      readCursor: structuredClone(updatedRelation.readCursor),
    };
  }

  /** Source writes are unavailable in the current single-agent relation contract. */
  authorizeTaskRelationSourceAppend(
    _document: MemoryDocument,
    _request: { relationId: string; linkedTaskId: string; narrativeSpaceId?: string },
  ): TaskRelationRecord {
    throw new InvalidMemoryOperationError(
      "A linked Task cannot authorize writes to its source Task in the current single-agent contract",
    );
  }

  /** Compatibility guard for the future multi-agent source-append extension. */
  appendTaskRelationProgressToSource(
    _document: MemoryDocument,
    _request: {
      relationId: string;
      linkedTaskId: string;
      summary: string;
      sourceIds: string[];
      kind?: NarrativeEvent["kind"];
      narrativeSpaceId?: string;
    },
  ): NarrativeEvent {
    throw new InvalidMemoryOperationError(
      "A linked Task cannot append progress to its source Task in the current single-agent contract",
    );
  }

  /** Discover lightweight Task candidates without changing session focus or disclosing evidence. */
  discoverTaskCandidates(
    document: MemoryDocument,
    request: TaskCandidateRequest,
  ): TaskCandidateResult {
    const access = this.entityAccessPolicy.authorize(request, document.entityId);
    if (access.status !== "allowed") {
      return {
        status: access.status,
        providerId: this.taskCandidateProvider.id,
        candidates: [],
        reason: access.reason,
      };
    }
    return this.taskCandidateProvider.discover(document, request);
  }

  /** Resolve a candidate reference without disclosing any candidate content. */
  resolveTaskCandidateReference(
    document: MemoryDocument,
    request: TaskCandidateResolutionRequest,
  ): TaskCandidateResolutionResult {
    const discovered = this.discoverTaskCandidates(document, request);
    if (discovered.status !== "found") {
      return {
        status: discovered.status === "empty" ? "not_found" : discovered.status,
        providerId: discovered.providerId,
        candidates: [],
        ...(discovered.reason === undefined ? {} : { reason: discovered.reason }),
      };
    }
    const resolution = resolveTaskCandidateReferences(discovered.candidates, request.reference);
    return {
      status: resolution.kind,
      providerId: discovered.providerId,
      ...(resolution.kind === "resolved" ? { taskId: resolution.taskIds[0] } : {}),
      candidates: resolution.kind === "ambiguous" ? resolution.candidates : [],
    };
  }

  findTaskCandidates(document: MemoryDocument, query: TaskCatalogQuery = {}): TaskCatalogEntry[] {
    return findTaskCandidates(document, query);
  }

  findCurrentPlot(
    document: MemoryDocument,
    taskId: string,
    eventLimit?: number,
    narrativeSpaceId?: string,
  ): CurrentPlot | undefined {
    return findCurrentPlot(document, taskId, eventLimit, narrativeSpaceId);
  }

  queryNarrativeEvents(
    document: MemoryDocument,
    query: NarrativeEventQuery = {},
  ): NarrativeEvent[] {
    return queryNarrativeEvents(document, query);
  }

  queryNarrativeEventOccurrences(
    document: MemoryDocument,
    query: NarrativeEventQuery = {},
  ): NarrativeEventOccurrence[] {
    return queryNarrativeEventOccurrences(document, query);
  }

  resolveTaskReference(
    catalog: readonly TaskCatalogEntry[],
    reference: string,
  ): TaskReferenceResolution {
    return resolveTaskReference(catalog, reference);
  }

  findUnfinishedTasksAt(
    document: MemoryDocument,
    at: number,
    options: Pick<TaskCatalogQuery, "application" | "sessionId" | "narrativeSpaceId"> = {},
  ) {
    return findUnfinishedTasksAt(document, at, options);
  }

  async expandStoredEvidence(
    document: MemoryDocument,
    sourceIds: readonly string[],
  ): Promise<EvidenceExpansion> {
    const initial = expandEvidence(document, sourceIds);
    if (initial.missingSourceIds.length === 0) return initial;
    if (this.store.loadEvidence !== undefined) {
      const raw = await this.store.loadEvidence(document.entityId, initial.missingSourceIds);
      return expandEvidence({ units: [...document.units, ...raw] }, sourceIds);
    }
    const complete = await this.store.load(document.entityId);
    return expandEvidence(complete, sourceIds);
  }

  /** Exact inspection reads do not recursively load an entire provenance tree. */
  async readStoredSource(document: MemoryDocument, sourceId: string): Promise<MemoryUnit[]> {
    const matches = (unit: MemoryUnit): boolean => unit.id === sourceId ||
      unit.level === "raw" && unit.sourceIds.includes(sourceId);
    const indexed = document.units.filter(matches);
    if (indexed.length > 0) return indexed;
    if (this.store.loadEvidence !== undefined) {
      return (await this.store.loadEvidence(document.entityId, [sourceId])).filter(matches);
    }
    return (await this.store.load(document.entityId)).units.filter(matches);
  }

  buildView(document: MemoryDocument, request: MemoryViewRequest): MemoryView {
    if (document.entityId !== request.context.entityId) {
      throw new InvalidMemoryOperationError("Memory view cannot cross entity boundaries");
    }
    const space = getNarrativeSpace(document, request.context.narrativeSpaceId);
    const narrative = space.state;
    const session = getOrCreateSession(document, request.context.sessionId);
    const task = space.mode === "profile"
      ? undefined
      : resolveViewTask(narrative, session, request.context);
    const readContext = task === undefined
      ? request.context
      : { ...request.context, taskId: task.id };
    const evidenceById = new Map<string, MemoryUnit>();
    const evidenceCandidatesById = new Map<string, MemoryUnit>();
    const alreadyVisibleEvidenceIds = new Set<string>();
    let candidateCatalogPartial = false;
    const rawEvidenceRequested = request.queries.some((query) => query.includeRaw === true);
    for (const query of request.queries) {
      const contextualQuery: MemoryQuery = {
        ...query,
        application: readContext.application,
        sessionId: readContext.sessionId,
        narrativeSpaceId: readContext.narrativeSpaceId,
        ...(readContext.taskId === undefined ? {} : { taskId: readContext.taskId }),
        now: readContext.now,
      };
      const matches = this.search(document, contextualQuery);
      if (query.limit !== undefined && matches.length >= query.limit) candidateCatalogPartial = true;
      for (const unit of matches) {
        evidenceCandidatesById.set(unit.id, unit);
        const repeatsVisibleRawSource =
          unit.level === "raw" &&
          unit.sourceIds.some((sourceId) => request.visibleSourceIds.includes(sourceId));
        if (repeatsVisibleRawSource) alreadyVisibleEvidenceIds.add(unit.id);
        else evidenceById.set(unit.id, unit);
      }
    }

    const visibleNarrative = narrative.items.filter(
      (item) => narrativeVisible(item, readContext, narrative.tasks, space.mode === "profile"),
    );
    const visibleNarrativeIds = new Set(visibleNarrative.map((item) => item.id));
    const requestedCandidateNarrativeIds = new Set(request.narrativeSelection?.candidateItemIds ?? []);
    const requestedSelectedNarrativeIds = new Set(request.narrativeSelection?.selectedItemIds ?? []);
    const narrativeSelectionValid = [...requestedCandidateNarrativeIds, ...requestedSelectedNarrativeIds]
      .every((id) => visibleNarrativeIds.has(id)) &&
      [...requestedSelectedNarrativeIds].every((id) => requestedCandidateNarrativeIds.has(id));
    const resolvedNarrativeSelection = request.narrativeSelection?.status === "resolved" &&
      request.narrativeSelection.catalogCompleteness === "complete" &&
      narrativeSelectionValid;
    const candidateNarrativeIds = new Set(
      resolvedNarrativeSelection
        ? request.narrativeSelection?.candidateItemIds ?? []
        : visibleNarrative.map((item) => item.id),
    );
    const selectedNarrativeIds = new Set(
      resolvedNarrativeSelection
        ? request.narrativeSelection?.selectedItemIds ?? []
        : visibleNarrative.map((item) => item.id),
    );
    const selectedNarrative = visibleNarrative.filter((item) => selectedNarrativeIds.has(item.id));
    const evidence = [...evidenceById.values()];
    const contextualUnits = filterByScope(document.units.filter((unit) =>
      (unit.level === "raw" ||
      (unit.metadata?.narrativeSpaceId ?? document.defaultNarrativeSpaceId) === space.id) &&
      unitRuleDependenciesValid(document, unit, readContext.now)
    ), {
      application: readContext.application,
      sessionId: readContext.sessionId,
      ...(readContext.taskId === undefined ? {} : { taskId: readContext.taskId }),
      now: readContext.now,
    }).filter((unit) =>
      task === undefined || unit.level !== "raw" || rawBelongsToTask(document, unit, task.id, space.id)
    );
    const selectedIds = new Set(evidence.map((unit) => unit.id));
    const withheldCount = contextualUnits.filter((unit) => !selectedIds.has(unit.id)).length;
    const savedCheckpoint = task === undefined ? undefined : getLatestCheckpoint(narrative, task.id, readContext.now,
      (event) => eventSourcesAvailable(document, event, readContext.now));
    const checkpoint = savedCheckpoint === undefined || !eventDependenciesValid(narrative, savedCheckpoint.eventDependencies ?? [],
      (event) => eventSourcesAvailable(document, event, readContext.now)) ? undefined : {
      ...savedCheckpoint,
      decisionRefs: resolveDecisionRefs(narrative, savedCheckpoint.decisionRefs ?? [],
        (event) => eventSourcesAvailable(document, event, readContext.now)).map((event) => ({ eventId: event.id })),
      ruleRefs: (savedCheckpoint.ruleRefs ?? []).map((ref) => ({
        itemId: resolveCurrentRuleRefs(narrative, [ref], readContext)[0]?.id ?? ref.itemId,
      })),
    };
    const pendingProbeRecords = visiblePendingProbeRecords(narrative, readContext)
      .filter((probe) => task !== undefined && probe.taskId === task.id);
    const story = task === undefined
      ? undefined
      : buildTaskStoryIndex(narrative, task.id, checkpoint, pendingProbeRecords, document, readContext.now);
    const taskProjection = task === undefined ? undefined : taskReadProjection(task, narrative, readContext.now, document);
    const itemEntries = visibleNarrative.map((item) => createMemoryReadEntry(
      createMemoryReadRef(
        "item",
        item.id,
        space.id,
        narrativeBehaviorHash(item),
      ),
      "scope_visible",
      item.facet === "negative_constraint",
    ));
    const candidateItemEntries = itemEntries
      .filter((entry) => candidateNarrativeIds.has(entry.ref.id))
      .map((entry): MemoryReadEntry => ({
        ...entry,
        reasons: [...entry.reasons, "protocol_candidate"],
      }));
    const selectedItemEntries = itemEntries
      .filter((entry) => selectedNarrativeIds.has(entry.ref.id))
      .map((entry): MemoryReadEntry => ({
        ...entry,
        required: true,
        reasons: [...entry.reasons, "protocol_selected"],
      }));
    const taskEntries = task === undefined ? [] : [createMemoryReadEntry(
      createMemoryReadRef(
        "task",
        task.id,
        space.id,
        `${task.title}\0${task.status}\0${task.narrativeRole}\0${task.epochId}`,
      ),
      "current_task",
      true,
    )];
    const checkpointEntries = checkpoint === undefined ? [] : [createMemoryReadEntry(
      createMemoryReadRef(
        "checkpoint",
        checkpoint.id,
        space.id,
        `${checkpoint.status}\0${checkpoint.summary}\0${checkpoint.nextStep ?? ""}\0${checkpoint.updatedAt}\0${JSON.stringify(checkpoint.ruleRefs)}\0${JSON.stringify(checkpoint.ruleDependencies)}\0${JSON.stringify(checkpoint.eventDependencies)}\0${JSON.stringify(checkpoint.decisionRefs)}`,
      ),
      "latest_checkpoint",
    )];
    const probeEntries = pendingProbeRecords.map((probe) => createMemoryReadEntry(
      createMemoryReadRef(
        "probe",
        probe.id,
        space.id,
        `${probe.status}\0${probe.question}\0${probe.createdAt}\0${probe.resolvedAt ?? ""}`,
      ),
      "pending_probe",
      probe.delivery === "blocking",
    ));
    const storyEntries = story === undefined ? [] : [
      ...story.events.map((event) => createMemoryReadEntry(
        createMemoryReadRef(
          "event",
          event.id,
          space.id,
          `${eventMeaningHash(event)}\0${event.publishedAt}`,
        ),
        "current_task",
        true,
      )),
      ...story.assessments.map((assessment) => createMemoryReadEntry(
        createMemoryReadRef(
          "assessment",
          assessment.id,
          space.id,
          `${assessment.kind}\0${assessment.status}\0${assessment.taskId ?? ""}\0${assessment.createdAt}`,
        ),
        "current_task",
        true,
      )),
      ...story.choices.map((choice) => createMemoryReadEntry(
        createMemoryReadRef(
          "choice",
          choice.id,
          space.id,
          `${choice.status}\0${choice.decision}\0${choice.taskId ?? ""}\0${choice.createdAt}`,
        ),
        "current_task",
        true,
      )),
    ];
    const contextualUnitEntries = contextualUnits.map((unit) => createMemoryReadEntry(
      createUnitMemoryReadRef(unit, space.id),
      "scope_visible",
    ));
    const queryCandidateEntries = [...evidenceCandidatesById.values()].map((unit) => createMemoryReadEntry(
      createUnitMemoryReadRef(unit, space.id),
      "retrieval_query",
    ));
    const selectedEntries = mergeMemoryReadEntries([
      ...selectedItemEntries,
      ...taskEntries,
      ...checkpointEntries,
      ...probeEntries,
      ...storyEntries,
      ...evidence.map((unit) => createMemoryReadEntry(
        createUnitMemoryReadRef(unit, space.id),
        "retrieval_query",
      )),
    ]);
    const candidateEntries = mergeMemoryReadEntries([
      ...candidateItemEntries,
      ...taskEntries,
      ...checkpointEntries,
      ...probeEntries,
      ...storyEntries,
      ...queryCandidateEntries,
    ]);
    const candidateKeys = new Set(candidateEntries.map((entry) => memoryReadRefKey(entry.ref)));
    const withheld: MemoryReadWithheld[] = [
      ...itemEntries
        .filter((entry) => !selectedNarrativeIds.has(entry.ref.id))
        .map((entry): MemoryReadWithheld => ({ entry, reason: "not_selected" })),
      ...contextualUnitEntries
        .filter((entry) => !candidateKeys.has(memoryReadRefKey(entry.ref)))
        .map((entry): MemoryReadWithheld => ({ entry, reason: "not_selected" })),
      ...queryCandidateEntries
        .filter((entry) => alreadyVisibleEvidenceIds.has(entry.ref.id))
        .map((entry): MemoryReadWithheld => ({ entry, reason: "already_visible" })),
    ];
    const memoryRead: MemoryReadState = {
      spaceId: space.id,
      protocolId: space.protocolId,
      protocolVersion: space.protocolVersion,
      hostVisibleSourceIds: [...new Set(request.visibleSourceIds)],
      eligible: mergeMemoryReadEntries([
        ...itemEntries,
        ...taskEntries,
        ...checkpointEntries,
        ...probeEntries,
        ...storyEntries,
        ...contextualUnitEntries,
        ...queryCandidateEntries,
      ]),
      candidates: candidateEntries,
      selected: selectedEntries,
      withheld,
      depth: selectedEntries.some((entry) => entry.ref.kind === "raw")
        ? "raw"
        : taskEntries.length > 0 || checkpointEntries.length > 0 || probeEntries.length > 0 || storyEntries.length > 0
          ? "story_index"
          : "profile",
      completeness: {
        candidateCatalog: request.narrativeSelection?.status === "ambiguous" ||
            (request.narrativeSelection !== undefined &&
              request.narrativeSelection.catalogCompleteness === "complete" &&
              !narrativeSelectionValid)
          ? "ambiguous"
          : candidateCatalogPartial || request.narrativeSelection?.catalogCompleteness === "partial"
            ? "partial"
            : "complete",
        rawEvidence: rawEvidenceRequested
          ? candidateCatalogPartial ? "partial" : "complete"
          : "not_requested",
        requiredContent: "complete",
      },
    };
    return {
      narrative: selectedNarrative.filter((item) => item.facet !== "negative_constraint"),
      ...(task === undefined ? {} : { task: { ...task, ruleRefs: selectedNarrative.map((item) => ({ itemId: item.id })),
        readProjection: taskProjection } }),
      ...(checkpoint === undefined ? {} : { checkpoint }),
      ...(story === undefined ? {} : { story }),
      evidence,
      constraints: selectedNarrative.filter((item) => item.facet === "negative_constraint"),
      probes: pendingProbeRecords.map(projectProbeRecord),
      withheldCount,
      memoryRead,
    };
  }

  applyPatches(document: MemoryDocument, patches: readonly MemoryPatch[]): void {
    for (const patch of patches) {
      switch (patch.op) {
        case "add_unit":
          appendUnits(document, [patch.unit]);
          break;
        case "update_unit": {
          const unit = document.units.find((candidate) => candidate.id === patch.unitId);
          if (unit === undefined) throw new MemoryNotFoundError(`Memory unit '${patch.unitId}' was not found`);
          if (
            patch.changes.id !== undefined ||
            patch.changes.entityId !== undefined ||
            patch.changes.content !== undefined ||
            patch.changes.contentHash !== undefined
          ) {
            throw new InvalidMemoryOperationError("Identity and content changes must use correction semantics");
          }
          Object.assign(unit, patch.changes, { updatedAt: this.now() });
          break;
        }
        case "delete_unit":
          deleteUnits(document, { ids: [patch.unitId] }, this.now());
          break;
        case "upsert_narrative":
          requireActiveNarrativeSpace(document, patch.spaceId, patch.op);
          requireTraceableNarrativeItem(document, getNarrativeSpace(document, patch.spaceId), patch.item);
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "decide_candidate":
          requireActiveNarrativeSpace(document, patch.spaceId, patch.op);
          requireTraceableNarrativeItem(document, getNarrativeSpace(document, patch.spaceId), patch.decision.after);
          if (!patch.decision.sourceIds.every((id) => document.units.some((unit) =>
            unit.id === id && unit.level === "raw" && unit.status === "active" &&
            unit.turnId === patch.decision.turnId && unit.sourceIds.includes(patch.decision.observationId) &&
            unit.metadata?.observationRole === "user"))) {
            throw new InvalidMemoryOperationError("Candidate decision requires the current user Raw evidence");
          }
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "replace_narrative":
          requireActiveNarrativeSpace(document, patch.spaceId, patch.op);
          requireTraceableNarrativeItem(document, getNarrativeSpace(document, patch.spaceId), patch.item);
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "remove_narrative":
          requireActiveNarrativeSpace(document, patch.spaceId, patch.op);
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "upsert_task":
        case "upsert_segment":
        case "upsert_checkpoint":
        case "publish_checkpoint":
        case "unpublish_checkpoint":
        case "remove_checkpoint":
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "upsert_event":
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          requirePublishableEvent(document, getNarrativeState(document, patch.spaceId), patch.event);
          if (isCurrentDecisionRecord(patch.event)) {
            const space = getNarrativeSpace(document, patch.spaceId);
            if (patch.event.attribution!.protocolId !== space.protocolId || patch.event.attribution!.protocolVersion !== space.protocolVersion ||
              !eventSourcesAvailable(document, patch.event, this.now())) throw new InvalidMemoryOperationError("Current decision has invalid protocol identity or unavailable evidence");
          }
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "remove_event":
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "upsert_transition":
          requireActiveNarrativeSpace(document, patch.spaceId, patch.op);
          requireTraceableNarrativeTransition(
            document,
            getNarrativeSpace(document, patch.spaceId),
            patch.transition,
          );
          applyNarrativePatch(getNarrativeState(document, patch.spaceId), patch, this.now());
          break;
        case "upsert_assessment": {
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          const space = getNarrativeSpace(document, patch.spaceId);
          assertAssessmentWrite(document, space, patch.assessment);
          applyNarrativePatch(space.state, patch, this.now());
          break;
        }
        case "upsert_probe": {
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          const space = getNarrativeSpace(document, patch.spaceId);
          assertProbeWrite(document, space, patch.probe);
          applyNarrativePatch(space.state, patch, this.now());
          break;
        }
        case "upsert_choice": {
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          const space = getNarrativeSpace(document, patch.spaceId);
          assertChoiceWrite(document, space, patch.choice);
          applyNarrativePatch(space.state, patch, this.now());
          break;
        }
        case "upsert_task_relation": {
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          const space = getNarrativeSpace(document, patch.spaceId);
          assertTaskRelationWrite(document, space, patch.relation);
          applyNarrativePatch(space.state, patch, this.now());
          break;
        }
        case "set_focus":
          requireNarrativeMaterialization(document, patch.spaceId, patch.op);
          {
            const session = getOrCreateSession(document, patch.sessionId);
            session.narrativeSpaceId = resolveNarrativeSpaceId(document, patch.spaceId);
            applyNarrativeFocus(session, patch.focus);
          }
          break;
        case "save_turn":
          saveTurnRecord(getOrCreateSession(document, patch.sessionId), {
            ...patch.turn,
            narrativeSpaceId: patch.turn.narrativeSpaceId ?? document.defaultNarrativeSpaceId,
          });
          break;
        case "append_audit": {
          const audits = document.audits ??= [];
          const existingIndex = audits.findIndex((record) => record.id === patch.record.id);
          if (existingIndex === -1) audits.push(patch.record);
          else if (
            patch.record.kind === "prompt_injection" &&
            audits[existingIndex]?.kind === "prompt_injection"
          ) {
            audits[existingIndex] = mergePromptAudit(audits[existingIndex], patch.record);
          }
          const limit = patch.limit ?? 5_000;
          if (audits.length > limit) audits.splice(0, audits.length - limit);
          break;
        }
      }
    }
    if (!this.transactions.has(document)) this.reconcileDerived(document);
  }

  /** Reconcile once all effects of the existing transaction have been applied. */
  reconcileDerived(document: MemoryDocument): void {
    const now = this.now();
    for (const space of document.narrativeSpaces) {
      for (const checkpoint of space.state.checkpoints) {
        if (checkpoint.status !== "stale" && !checkpointDependenciesValid(space.state, checkpoint, now,
          (event) => eventSourcesAvailable(document, event, now))) {
          checkpoint.status = "stale";
          checkpoint.updatedAt = this.now();
        }
      }
    }
    for (const unit of document.units) {
      if (unit.status === "active" && !unitRuleDependenciesValid(document, unit, this.now())) {
        unit.status = "stale";
        unit.updatedAt = this.now();
      }
    }
  }

  applyCommands(document: MemoryDocument, commands: readonly MemoryCommand[]): void {
    for (const command of commands) {
      if (command.op === "forget") this.forget(document, command.selector);
      else this.correct(document, command.unitId, command.content, {
        replacementId: command.replacementId,
        sourceIds: command.sourceIds,
        context: command.context,
      });
    }
  }

  forget(document: MemoryDocument, selector: MemorySelector): ForgetResult {
    return deleteUnits(document, selector, this.now());
  }

  correct(
    document: MemoryDocument,
    unitId: string,
    content: string,
    provenance: { sourceIds?: string[]; context?: TurnContext; replacementId?: string } = {},
  ): CorrectResult {
    return replaceUnitContent(document, unitId, content, {
      now: this.now(),
      id: provenance.replacementId ?? `mu_${hashContent(this.createId()).slice(0, 24)}`,
      ...(provenance.sourceIds === undefined ? {} : { sourceIds: provenance.sourceIds }),
      ...(provenance.context === undefined ? {} : { context: provenance.context }),
      ...(this.estimateTokens === undefined ? {} : { estimateTokens: this.estimateTokens }),
    });
  }

  async commit(document: MemoryDocument): Promise<void> {
    this.reconcileDerived(document);
    validateMemoryDocument(document, document.entityId);
    await this.store.save(document.entityId, document);
  }

  async update<T>(
    entityId: string,
    mutate: (document: MemoryDocument) => T | Promise<T>,
    beforeCommit?: () => void,
  ): Promise<T> {
    return this.store.update(entityId, async (document) => {
      this.transactions.add(document);
      try {
        const result = await mutate(document);
        this.reconcileDerived(document);
        normalizeSessionSegmentReferences(document);
        validateMemoryDocument(document, entityId);
        return result;
      } finally {
        this.transactions.delete(document);
      }
    }, beforeCommit);
  }

  async recordObservation(observation: Observation): Promise<MemoryUnit[]> {
    return this.update(observation.context.entityId, (document) =>
      this.appendObservation(document, observation),
    );
  }

  /**
   * Explicit, one-source replay primitive. It claims the earliest eligible
   * source durably before invoking the caller and never retries or skips a
   * stop point. The caller is responsible for running the shared
   * current_signal compiler/commit boundary; this method only owns provenance,
   * ordering and the per-space attempt state.
   */
  async replayNextRawSource(
    entityId: string,
    spaceId: string,
    runner: (context: RawSourceReplayContext) => Promise<RawSourceReplayExecution>,
    options: { attemptId?: string; attemptTurnId?: string } = {},
  ): Promise<RawSourceReplayResult> {
    if (this.store.withEntityLease !== undefined) {
      try {
        return await this.store.withEntityLease(entityId, async (lease) => {
          const result = await this.replayNextRawSourceWithLease(entityId, spaceId, runner, options, lease.leaseId);
          if (result.status === "unknown" && result.sourceId !== undefined && result.attemptId !== undefined &&
              await this.isUnresolvedProcessingOwner(entityId, result.sourceId, spaceId, result.attemptId, lease.leaseId)) {
            lease.retainOnRelease = true;
          }
          return result;
        });
      } catch {
        return { status: "blocked", reason: "Entity runner lease is active or cannot be safely acquired" };
      }
    }
    return this.replayNextRawSourceWithLease(entityId, spaceId, runner, options);
  }

  private async replayNextRawSourceWithLease(
    entityId: string,
    spaceId: string,
    runner: (context: RawSourceReplayContext) => Promise<RawSourceReplayExecution>,
    options: { attemptId?: string; attemptTurnId?: string },
    runnerLeaseId?: string,
  ): Promise<RawSourceReplayResult> {
    const attemptId = options.attemptId ?? this.createId();
    const attemptTurnId = options.attemptTurnId ?? `replay_${this.createId()}`;
    const claimed = await this.update(entityId, (document) => {
      const selection = selectNextRawSource(document, spaceId);
      if (selection.status !== "ready") return selection;
      const source = document.rawSources.find((entry) => entry.sourceId === selection.source.sourceId);
      if (source === undefined) return { status: "blocked" as const, source: selection.source, integration: selection.integration, reason: "source disappeared during claim" };
      const units = source.rawUnitIds.map((id) => document.units.find((unit) => unit.id === id));
      if (units.some((unit) => unit === undefined)) {
        return { status: "blocked" as const, source, integration: selection.integration, reason: "Raw source chunks are incomplete" };
      }
      const chunks = (units as MemoryUnit[]).map((unit) => ({
        unit,
        index: typeof unit.metadata?.chunkIndex === "number" ? unit.metadata.chunkIndex : undefined,
        count: typeof unit.metadata?.chunkCount === "number" ? unit.metadata.chunkCount : undefined,
      }));
      const expectedCount = chunks[0]?.count;
      if (expectedCount === undefined || chunks.some((chunk) => chunk.count !== expectedCount) ||
          expectedCount !== chunks.length ||
          new Set(chunks.map((chunk) => chunk.index)).size !== expectedCount ||
          chunks.some((chunk) => chunk.index === undefined || chunk.index < 0 || chunk.index >= expectedCount)) {
        return { status: "blocked" as const, source, integration: selection.integration, reason: "Raw source chunk metadata is incomplete" };
      }
      if (rawSourceHash(source, units as MemoryUnit[], document.entityId) !== source.sourceHash) {
        return { status: "blocked" as const, source, integration: selection.integration, reason: "Raw source hash no longer matches its registered identity" };
      }
      const integration = updateRawSourceIntegration(document, source.sourceId, spaceId, {
        status: "processing", attemptId, attemptTurnId, ...(runnerLeaseId === undefined ? {} : { runnerLeaseId }),
      }, this.now());
      return { status: "claimed" as const, source: structuredClone(source), units: units as MemoryUnit[], integration: structuredClone(integration) };
    });
    if (claimed.status === "no_work") return claimed;
    if (claimed.status === "blocked") return { status: "blocked", sourceId: claimed.source.sourceId, reason: claimed.reason };
    if (claimed.status !== "claimed") return { status: "blocked", reason: "Replay claim did not produce a source" };
    return this.executeClaimedRawSource(entityId, spaceId, claimed.source, claimed.units, attemptId, attemptTurnId, runner);
  }

  /** Explicitly resumes only a durably failed-safe owner; all proof fields are rechecked inside the claim update. */
  async resumeRawSource(
    entityId: string,
    spaceId: string,
    sourceId: string,
    expectedAttemptId: string,
    proof: RawSourceRecoveryProof,
    runner: (context: RawSourceReplayContext) => Promise<RawSourceReplayExecution>,
  ): Promise<RawSourceReplayResult> {
    if (this.store.withEntityLease === undefined || this.store.reconciliationCapabilities?.processLeaseRecovery !== true) {
      return { status: "blocked", sourceId, reason: "Store does not provide a process-recoverable entity lease" };
    }
    try {
      return await this.store.withEntityLease(entityId, async (lease) => {
        const result = await this.resumeRawSourceWithLease(entityId, spaceId, sourceId, expectedAttemptId, proof, runner, lease);
        if (result.status === "unknown" && result.attemptId !== undefined &&
            await this.isUnresolvedProcessingOwner(entityId, sourceId, spaceId, result.attemptId, lease.leaseId)) {
          lease.retainOnRelease = true;
        }
        return result;
      });
    } catch {
      return { status: "blocked", sourceId, reason: "Entity runner lease is active or cannot be safely acquired" };
    }
  }

  private async isUnresolvedProcessingOwner(entityId: string, sourceId: string, spaceId: string, attemptId: string, leaseId: string): Promise<boolean> {
    try {
      const document = await this.store.load(entityId);
      const integration = document.rawSources.find((entry) => entry.sourceId === sourceId)?.integrations.find((entry) => entry.spaceId === spaceId);
      return integration?.status === "processing" && integration.attemptId === attemptId && integration.runnerLeaseId === leaseId;
    } catch {
      // Retain the lease on read failure: releasing it could erase the only
      // process-liveness evidence for a still-processing attempt.
      return true;
    }
  }

  private async resumeRawSourceWithLease(
    entityId: string,
    spaceId: string,
    sourceId: string,
    expectedAttemptId: string,
    proof: RawSourceRecoveryProof,
    runner: (context: RawSourceReplayContext) => Promise<RawSourceReplayExecution>,
    lease: import("../storage/MemoryStore.js").MemoryStoreEntityLease,
  ): Promise<RawSourceReplayResult> {
    const capabilities = this.reconciliationCapabilities();
    if (!capabilities?.atomicEntityPublication || !capabilities.entityUpdatesSerialized || capabilities.writerScope !== "single_instance" ||
        capabilities.processLeaseRecovery !== true) {
      return { status: "blocked", sourceId, reason: "Store writer capability does not permit a recovery claim" };
    }
    if (proof === null || typeof proof !== "object" ||
        (proof.kind !== "persisted_failed_safe" && proof.kind !== "terminated_runner_lease") || proof.attemptId !== expectedAttemptId ||
        !Number.isSafeInteger(proof.sourcePosition) || proof.sourcePosition < 1 || typeof proof.sourceHash !== "string" || proof.sourceHash.length === 0) {
      return { status: "blocked", sourceId, reason: "Recovery proof is malformed or does not match the expected attempt" };
    }
    if (proof.kind === "terminated_runner_lease" && (proof.runnerLeaseId === undefined || proof.runnerLeaseId !== lease.abandonedLeaseId)) {
      return { status: "blocked", sourceId, reason: "Recovery lease proof does not match the terminated owner" };
    }
    const attemptId = this.createId();
    const attemptTurnId = `replay_${this.createId()}`;
    let claimed: { status: "claimed"; source: import("./types.js").RawSourceRegistration; units: MemoryUnit[] };
    try {
      claimed = await this.update(entityId, (document) => {
        const selection = selectNextRawSource(document, spaceId);
        if (selection.status === "no_work") throw new RecoveryClaimRejected(selection.reason);
        if (selection.source.sourceId !== sourceId || selection.status !== "blocked") {
          throw new RecoveryClaimRejected("Requested source is not the current stop point");
        }
        const source = document.rawSources.find((entry) => entry.sourceId === sourceId);
        const integration = source?.integrations.find((entry) => entry.spaceId === spaceId);
        const recoveryAttempt = integration?.attempts?.find((attempt) => attempt.attemptId === expectedAttemptId);
        const eligibleOwner = proof.kind === "persisted_failed_safe"
          ? integration?.status === "failed_safe"
          : integration?.status === "processing" && recoveryAttempt?.runnerLeaseId === proof.runnerLeaseId &&
            lease.abandonedLeaseId === proof.runnerLeaseId;
        if (source === undefined || integration === undefined || source.sourcePosition !== proof.sourcePosition ||
            source.sourceHash !== proof.sourceHash || !eligibleOwner ||
            integration.attemptId !== expectedAttemptId || integration.resultRef !== undefined) {
          throw new RecoveryClaimRejected("Persisted source or failed-safe owner changed after reconciliation");
        }
        const leaseStatus = lease.abandonedLeaseId === undefined ? { status: "active" as const, leaseId: lease.leaseId }
          : { status: "terminated" as const, leaseId: lease.abandonedLeaseId };
        const report = inspectRawSourceRecovery(document, spaceId, capabilities, sourceId, expectedAttemptId, leaseStatus);
        const reportEligible = proof.kind === "persisted_failed_safe" ? report.classification === "failed_safe"
          : report.classification === "interrupted_safe";
        if (!reportEligible || !hasDurableHostCompletionEvidence(document, source, spaceId)) {
          throw new RecoveryClaimRejected(`Recovery evidence is not closed: ${report.reasonCode}`);
        }
        const priorAttemptTurn = document.sessions.find((entry) => entry.sessionId === source.origin.sessionId)?.turns.find((turn) =>
          turn.turnId === integration.attemptTurnId && turn.userMessageId === sourceId && turn.narrativeSpaceId === spaceId);
        if (priorAttemptTurn?.lifecycle?.outcome === "completed" && priorAttemptTurn.lifecycle.commitStatus === "committed") {
          throw new RecoveryClaimRejected("Prior attempt has a committed turn receipt");
        }
        if (integration.attempts?.some((attempt) => attempt.attemptId === attemptId || attempt.attemptTurnId === attemptTurnId)) {
          throw new RecoveryClaimRejected("Generated recovery attempt identity already exists");
        }
        const units = source.rawUnitIds.map((id) => document.units.find((unit) => unit.id === id));
        if (units.length === 0 || units.some((unit) => unit === undefined)) {
          throw new RecoveryClaimRejected("Raw source chunks are incomplete");
        }
        updateRawSourceIntegration(document, sourceId, spaceId, { status: "processing", attemptId, attemptTurnId, runnerLeaseId: lease.leaseId }, this.now());
        return { status: "claimed" as const, source: structuredClone(source), units: units as MemoryUnit[] };
      });
    } catch (error) {
      if (error instanceof RecoveryClaimRejected) return { status: "blocked", sourceId, reason: error.reason };
      const latest = await this.inspectRawSourceRecovery(entityId, spaceId, sourceId, attemptId);
      if (latest.classification === "integrated") return { status: "integrated", sourceId, attemptId, resultRef: latest.resultRef };
      return { status: "unknown", sourceId, attemptId };
    }
    return this.executeClaimedRawSource(entityId, spaceId, claimed.source, claimed.units, attemptId, attemptTurnId, runner);
  }

  private async executeClaimedRawSource(
    entityId: string,
    spaceId: string,
    source: import("./types.js").RawSourceRegistration,
    units: MemoryUnit[],
    attemptId: string,
    attemptTurnId: string,
    runner: (context: RawSourceReplayContext) => Promise<RawSourceReplayExecution>,
  ): Promise<RawSourceReplayResult> {
    let execution: RawSourceReplayExecution;
    try {
      const document = await this.openSnapshot({ entityId, sessionId: source.origin.sessionId,
        turnId: source.origin.turnId, application: source.origin.application,
        purpose: "reflect", narrativeSpaceId: spaceId, now: this.now() });
      execution = await runner({ source, units, document, spaceId, attemptId, attemptTurnId });
    } catch {
      try {
        await this.update(entityId, (document) => {
          const integration = document.rawSources.find((entry) => entry.sourceId === source.sourceId)?.integrations.find((entry) => entry.spaceId === spaceId);
          if (integration?.status === "processing" && integration.attemptId === attemptId) {
            updateRawSourceIntegration(document, source.sourceId, spaceId, { status: "failed_safe", attemptId, attemptTurnId }, this.now());
          }
        });
      } catch {
        return { status: "unknown", sourceId: source.sourceId, attemptId };
      }
      return { status: "failed_safe", sourceId: source.sourceId, attemptId };
    }
    if (!["integrated", "partial", "failed_safe", "blocked", "unknown"].includes(execution.status)) execution = { status: "failed_safe" };
    try {
      await this.update(entityId, (document) => {
        const integration = document.rawSources.find((entry) => entry.sourceId === source.sourceId)?.integrations.find((entry) => entry.spaceId === spaceId);
        if (integration === undefined || integration.status !== "processing" || integration.attemptId !== attemptId) {
          throw new InvalidMemoryOperationError("Raw replay attempt lost ownership before settlement");
        }
        execution.commit?.(document);
        updateRawSourceIntegration(document, source.sourceId, spaceId, {
          status: execution.status, attemptId, attemptTurnId, ...(execution.resultRef === undefined ? {} : { resultRef: execution.resultRef }),
        }, this.now());
      });
    } catch {
      const readback = await this.inspectRawSourceRecovery(entityId, spaceId, source.sourceId, attemptId);
      if (readback.classification === "integrated") return { status: "integrated", sourceId: source.sourceId, attemptId, resultRef: readback.resultRef };
      return { status: "unknown", sourceId: source.sourceId, attemptId };
    }
    return { status: execution.status, sourceId: source.sourceId, attemptId,
      ...(execution.resultRef === undefined ? {} : { resultRef: execution.resultRef }) };
  }

  /** Returns recovery candidates without claiming or mutating any source. */
  async listRawSourceRecoveryCandidates(
    entityId: string,
    spaceId: string,
    now: number,
    staleAfterMs: number,
  ): Promise<Array<{ sourceId: string; spaceId: string; status: import("./types.js").RawSourceIntegrationStatus; attemptId: string; updatedAt: number; reason: string }>> {
    const document = await this.store.load(entityId);
    if (document === undefined) return [];
    return listRawSourceRecoveryCandidates(document, spaceId, now, staleAfterMs);
  }
}

function requirePublishableEvent(
  document: MemoryDocument,
  narrative: import("./types.js").NarrativeState,
  event: NarrativeEvent,
): void {
  if (!narrative.tasks.some((task) => task.id === event.taskId)) {
    throw new InvalidMemoryOperationError(
      `Narrative event '${event.id}' references missing task '${event.taskId}'`,
    );
  }
  const knownUnitIds = new Set(document.units.map((unit) => unit.id));
  const knownObservationIds = new Set(document.units.flatMap((unit) => unit.sourceIds));
  const missing = event.sourceIds.filter((sourceId) =>
    !knownUnitIds.has(sourceId) && !knownObservationIds.has(sourceId)
  );
  if (missing.length > 0) {
    throw new InvalidMemoryOperationError(
      `Narrative event '${event.id}' references missing sources: ${missing.join(", ")}`,
    );
  }
}

function normalizeSessionSegmentReferences(document: MemoryDocument): void {
  for (const session of document.sessions) {
    const narrative = getNarrativeState(document, session.narrativeSpaceId);
    const segments = new Map(narrative.segments.map((segment) => [segment.id, segment]));
    if (session.activeSegmentId === undefined) continue;
    const segment = segments.get(session.activeSegmentId);
    if (segment?.status !== "active" || segment.sessionId !== session.sessionId) {
      session.activeSegmentId = undefined;
    }
  }
}

function buildTaskStoryIndex(
  narrative: MemoryDocument["narrative"],
  taskId: string,
  checkpoint: MemoryDocument["narrative"]["checkpoints"][number] | undefined,
  pendingProbes: readonly MemoryDocument["narrative"]["probes"][number][],
  document: MemoryDocument,
  now: number,
): TaskStoryIndex {
  // A published checkpoint is the compact boundary for the events it names.
  // Keep only later events in the live story index so the same history is not
  // injected once as a checkpoint and again as individual event lines.
  const checkpointEventIds = new Set(checkpoint?.eventIds ?? []);
  const decisions = resolveCurrentDecisions(narrative, taskId, (event) => eventSourcesAvailable(document, event, now));
  const currentIds = new Set(decisions.current.map((event) => event.id));
  const events = narrative.events
    .filter((event) =>
      event.taskId === taskId &&
      event.status === "active" &&
      eventSourcesAvailable(document, event, now) &&
      (currentIds.has(event.id) || !checkpointEventIds.has(event.id)) &&
      (!isCurrentDecisionRecord(event) || currentIds.has(event.id)),
    )
    .sort((left, right) => left.publishedAt - right.publishedAt || left.id.localeCompare(right.id));
  const assessments = narrative.assessments
    .filter((assessment) => assessment.taskId === taskId && assessment.status === "active" &&
      assessmentReadProjection(assessment, assessmentEvidenceFreshness(document, narrative,
        assessment, now)).freshness === "fresh")
    .sort((left, right) => left.createdAt - right.createdAt || left.id.localeCompare(right.id));
  const probes = pendingProbes
    .filter((probe) => probe.taskId === taskId)
    .sort((left, right) => left.createdAt - right.createdAt || left.id.localeCompare(right.id));
  const choices = narrative.choices
    .filter((choice) => choice.taskId === taskId && choice.status === "active")
    .sort((left, right) => left.createdAt - right.createdAt || left.id.localeCompare(right.id));
  return {
    currentDecisionRefs: decisions.current.map((event) => ({ eventId: event.id })),
    events,
    ...(checkpoint === undefined ? {} : { checkpoint }),
    assessments,
    probes,
    choices,
    evidenceSourceIds: [...new Set([
      ...events.flatMap((event) => event.sourceIds),
      ...(checkpoint?.sourceIds ?? []),
      ...assessments.flatMap((assessment) => assessment.sourceIds),
      ...probes.flatMap((probe) => probe.sourceIds),
      ...choices.flatMap((choice) => choice.sourceIds),
    ])],
    completeness: decisions.completeness,
    ...(decisions.completeness === "partial" ? { completenessReason: "one or more current decision sources are unavailable" } : {}),
    readCompleteness: storyCompleteness(decisions.completeness,
      decisions.completeness === "partial" ? "one or more current decision sources are unavailable" : undefined),
    purpose: "current",
    effectiveState: narrative.tasks.find((task) => task.id === taskId)?.status === "active" ? "active" : "task_frozen",
    freshness: decisions.completeness === "complete" ? "fresh" : "unknown",
  } as TaskStoryIndex;
}

function resolveViewTask(
  narrative: MemoryDocument["narrative"],
  session: ReturnType<typeof getOrCreateSession>,
  context: TurnContext,
): MemoryDocument["narrative"]["tasks"][number] | undefined {
  if (context.taskId !== undefined) {
    const task = narrative.tasks.find((candidate) => candidate.id === context.taskId);
    if (task === undefined) {
      throw new InvalidMemoryOperationError(
        `Memory view references missing task '${context.taskId}' in the current narrative space`,
      );
    }
    const accessError = viewTaskAccessError(task, context);
    if (accessError !== undefined) throw new InvalidMemoryOperationError(accessError);
    return task;
  }

  const focused = getFocusedTask(narrative, session);
  return focused !== undefined && viewTaskAccessError(focused, context) === undefined ? focused : undefined;
}

function viewTaskAccessError(
  task: MemoryDocument["narrative"]["tasks"][number],
  context: TurnContext,
): string | undefined {
  if (task.application !== context.application) {
    return `Memory view cannot access task '${task.id}' from another application`;
  }
  if (task.visibility === "session" && task.ownerSessionId !== context.sessionId) {
    return `Memory view cannot access session task '${task.id}' from another session`;
  }
  if (
    context.actorKind === "subagent" &&
    (task.ownerSessionId !== context.sessionId ||
      (task.actorId !== undefined && task.actorId !== context.actorId))
  ) {
    return `Subagent cannot access task '${task.id}' owned by another session or actor`;
  }
  return undefined;
}

function mergePromptAudit(
  existing: NonNullable<MemoryDocument["audits"]>[number],
  incoming: NonNullable<MemoryDocument["audits"]>[number],
): NonNullable<MemoryDocument["audits"]>[number] {
  const previousSamples = numericMetadata(existing.metadata, "sampleCount") ?? 1;
  const firstEstimatedTokens = numericMetadata(existing.metadata, "firstEstimatedTokens")
    ?? existing.estimatedTokens
    ?? incoming.estimatedTokens
    ?? 0;
  const previousMinimum = numericMetadata(existing.metadata, "minEstimatedTokens")
    ?? existing.estimatedTokens
    ?? incoming.estimatedTokens
    ?? 0;
  const previousMaximum = numericMetadata(existing.metadata, "maxEstimatedTokens")
    ?? existing.estimatedTokens
    ?? incoming.estimatedTokens
    ?? 0;
  const latestTokens = incoming.estimatedTokens ?? previousMaximum;
  return {
    ...incoming,
    metadata: {
      ...existing.metadata,
      ...incoming.metadata,
      sampleCount: previousSamples + 1,
      firstPromptHash: existing.metadata?.firstPromptHash ?? existing.promptHash,
      firstEstimatedTokens,
      minEstimatedTokens: Math.min(previousMinimum, latestTokens),
      maxEstimatedTokens: Math.max(previousMaximum, latestTokens),
    },
  };
}

function numericMetadata(
  metadata: Record<string, unknown> | undefined,
  key: string,
): number | undefined {
  const value = metadata?.[key];
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function narrativeVisible(
  item: NarrativeItem,
  context: TurnContext,
  tasks: MemoryDocument["narrative"]["tasks"],
  allowLogicalTaskReferences = false,
): boolean {
  if (!isNarrativeItemEffective(item, context, tasks, allowLogicalTaskReferences)) return false;
  if (context.actorKind === "subagent") {
    if (item.scope === "task") return context.taskId !== undefined && item.scopeId === context.taskId;
    return item.facet === "negative_constraint" || item.facet === "long_term_preference";
  }
  return true;
}

function requireTraceableNarrativeItem(
  document: MemoryDocument,
  space: import("./types.js").NarrativeSpace,
  item: NarrativeItem,
): void {
  if (item.evidenceStatus === "legacy_unverified") return;
  const knownSourceIds = new Set([
    ...document.units.map((unit) => unit.id),
    ...document.units.flatMap((unit) => unit.sourceIds),
  ]);
  const missingSources = item.sourceIds.filter((sourceId) => !knownSourceIds.has(sourceId));
  if (item.sourceIds.length === 0 || missingSources.length > 0) {
    throw new InvalidMemoryOperationError(
      `Narrative item '${item.id}' must reference existing sources` +
      (missingSources.length === 0 ? "" : `: ${missingSources.join(", ")}`),
    );
  }
  const taskIds = new Set(space.state.tasks.map((task) => task.id));
  const missingTasks = item.supportingTaskIds.filter((taskId) => !taskIds.has(taskId));
  if (space.mode !== "profile" && missingTasks.length > 0) {
    throw new InvalidMemoryOperationError(
      `Narrative item '${item.id}' references missing supporting tasks: ${missingTasks.join(", ")}`,
    );
  }
  if (
    space.mode !== "profile" &&
    item.status === "published" &&
    item.facet === "task_domain" &&
    !taskIds.has(item.scopeId ?? "")
  ) {
    throw new InvalidMemoryOperationError(
      `Task-domain narrative item '${item.id}' references missing task '${item.scopeId ?? ""}'`,
    );
  }
}

function requireTraceableNarrativeTransition(
  document: MemoryDocument,
  space: import("./types.js").NarrativeSpace,
  transition: import("./types.js").NarrativeTransition,
): void {
  const knownSourceIds = new Set([
    ...document.units.map((unit) => unit.id),
    ...document.units.flatMap((unit) => unit.sourceIds),
  ]);
  const missingSources = transition.sourceIds.filter((sourceId) => !knownSourceIds.has(sourceId));
  if (transition.sourceIds.length === 0 || missingSources.length > 0) {
    throw new InvalidMemoryOperationError(
      `Narrative transition '${transition.id}' must reference existing sources` +
      (missingSources.length === 0 ? "" : `: ${missingSources.join(", ")}`),
    );
  }
  if (!space.state.items.some((item) => item.id === transition.profileItemId)) {
    throw new InvalidMemoryOperationError(
      `Narrative transition '${transition.id}' references missing profile item '${transition.profileItemId}'`,
    );
  }
  if (
    space.mode !== "profile" && transition.taskId !== undefined &&
    !space.state.tasks.some((task) => task.id === transition.taskId)
  ) {
    throw new InvalidMemoryOperationError(
      `Narrative transition '${transition.id}' references missing task '${transition.taskId}'`,
    );
  }
}

function sourceStateVersion(state: MemoryDocument["narrative"], taskId: string): number {
  return state.tasks.some((task) => task.id === taskId) ? state.version : 0;
}

function relationReadCursor(
  state: MemoryDocument["narrative"],
  taskId: string,
): TaskRelationRecord["readCursor"] {
  const events = state.events
    .filter((event) => event.taskId === taskId && event.status === "active")
    .sort((left, right) => left.publishedAt - right.publishedAt || left.id.localeCompare(right.id));
  const lastEvent = events.at(-1);
  return {
    sourceStateVersion: sourceStateVersion(state, taskId),
    ...(lastEvent === undefined ? {} : { eventId: lastEvent.id }),
  };
}

function relationRefs(
  spaceId: string,
  protocolId: string,
  protocolVersion: string,
  relation: TaskRelationRecord,
  values: {
    task?: TaskState;
    events: readonly NarrativeEvent[];
    segments: readonly import("./types.js").SegmentRecord[];
    checkpoints: readonly import("./types.js").NarrativeCheckpoint[];
    items: readonly NarrativeItem[];
    transitions: readonly import("./types.js").NarrativeTransition[];
    assessments: readonly import("./types.js").NarrativeAssessment[];
    probes: readonly import("./types.js").ProbeRecord[];
    choices: readonly import("./types.js").NarrativeChoice[];
    units: readonly MemoryUnit[];
  },
): QualifiedRef[] {
  const refs: QualifiedRef[] = [];
  const add = (kind: QualifiedRef["kind"], itemId: string): void => {
    refs.push({ entityId: relation.entityId, narrativeSpaceId: spaceId, protocolId, protocolVersion, kind, itemId });
  };
  if (values.task !== undefined) add("task", values.task.id);
  for (const value of values.events) add("event", value.id);
  for (const value of values.segments) add("segment", value.id);
  for (const value of values.checkpoints) add("checkpoint", value.id);
  for (const value of values.items) add("item", value.id);
  for (const value of values.transitions) add("transition", value.id);
  for (const value of values.assessments) add("assessment", value.id);
  for (const value of values.probes) add("probe", value.id);
  for (const value of values.choices) add("choice", value.id);
  for (const value of values.units) add("unit", value.id);
  return refs;
}

function requireNarrativeMaterialization(
  document: MemoryDocument,
  spaceId: string | undefined,
  operation: string,
): void {
  const space = getNarrativeSpace(document, spaceId);
  if (space.status !== "active" || space.mode !== "narrative") {
    throw new InvalidMemoryOperationError(
      `Narrative operation '${operation}' is unavailable in '${space.id}' (${space.mode}/${space.status})`,
    );
  }
}

function assertTaskRelationWrite(
  document: MemoryDocument,
  space: import("./types.js").NarrativeSpace,
  relation: import("./types.js").TaskRelationRecord,
): void {
  if (relation.entityId !== document.entityId) {
    throw new InvalidMemoryOperationError(
      `Task relation '${relation.id}' belongs to entity '${relation.entityId}', not '${document.entityId}'`,
    );
  }
  if (relation.spaceId !== space.id) {
    throw new InvalidMemoryOperationError(
      `Task relation '${relation.id}' belongs to space '${relation.spaceId}', not '${space.id}'`,
    );
  }
  if (relation.protocolId !== space.protocolId) {
    throw new InvalidMemoryOperationError(
      `Task relation '${relation.id}' belongs to protocol '${relation.protocolId}', not '${space.protocolId}'`,
    );
  }
  if (relation.permissions.read !== true || relation.permissions.appendToLinked !== true) {
    throw new InvalidMemoryOperationError(
      "A Task relation must allow reading and append-only updates to the linked Task",
    );
  }
  if (relation.linkedTaskId === relation.sourceTaskId) {
    throw new InvalidMemoryOperationError("A Task relation cannot link a Task to itself");
  }
  if (!space.state.tasks.some((task) => task.id === relation.linkedTaskId)) {
    throw new InvalidMemoryOperationError(
      `Task relation '${relation.id}' references missing linked Task '${relation.linkedTaskId}'`,
    );
  }
  if (!space.state.tasks.some((task) => task.id === relation.sourceTaskId)) {
    throw new InvalidMemoryOperationError(
      `Task relation '${relation.id}' references missing source Task '${relation.sourceTaskId}'`,
    );
  }
  if (relation.permissions.appendToSource !== false) {
    throw new InvalidMemoryOperationError(
      "Appending to a source Task is not enabled by the current relation contract",
    );
  }
}

function requireActiveNarrativeSpace(
  document: MemoryDocument,
  spaceId: string | undefined,
  operation: string,
): void {
  const space = getNarrativeSpace(document, spaceId);
  if (space.status !== "active") {
    throw new InvalidMemoryOperationError(
      `Narrative operation '${operation}' is unavailable in '${space.id}' (${space.status})`,
    );
  }
}
